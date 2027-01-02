// ReSTIR GI's output gathered over neighbours and time on its own grid, before the shading pass upsamples it
// (Sunscar, 11 Nov 2026).
//
// Two things arrive per GI texel each frame, both one ray's worth:
//
// - the bounce off what the ray hit (`gi_in`: rgb, with the surface's camera distance in alpha), a reservoir's
//   estimate, noisy in blotches that neighbours and frames share;
// - the sky's share (`sky_in`): the environment's radiance along the ray, and the same again if the ray left the
//   scene; for a thin leaf, on alternate rays, the open sky its far side receives (restir_gi.wgsl `sky_out`).
//
// Shown as they come, they are the "black splotches": 15-30 pixel blobs on every surface the sky lights. Here each is
// first averaged over the 3 x 3 texels round it (nine rays a frame instead of one; the sky's ratio is exact, with no
// noise, wherever nothing is in the way), then with the same place a frame ago, found by moving this texel's surface
// point through last frame's camera (the world holds still), for up to `sky_frames` and `bounce_frames` frames.
//
// A place with no history of its own (a silhouette texel that traced the far side last frame, ground a trunk has just
// uncovered, the edge the camera is turning towards) borrows: first from the texels beside where it was that lie in
// the same region of space, then from that region further out, then from whatever stood there unless it hid the place
// from much nearer, credited with a few frames only so its own rays soon outweigh the loan. What is left with nothing asks this frame's rays from far round it, and its frame count says how
// many answered: the shading pass leans on its fallback for the rest.
//
// The bounce is bounded before it is averaged, by the two rules `gi_despeckle.wgsl` held (this is that pass, grown):
// no texel may exceed SPECK_RATIO times the second brightest of its same-surface neighbourhood, nor FIREFLY_RATIO
// times its mean.
//
// Out, three layers: 0 = bounce rgb and this frame's distance (0: nothing traced); 1 = the sky's four sums (near
// side num and den, far side num and count); 2 = the number of frames behind them, in red.

struct AccumulateParams {
    /// Camera-relative: inverse(projection x the view's rotation alone), this frame, without the frame's jitter.
    inv_view_proj: mat4x4<f32>,
    /// Last frame's projection x view rotation, for points relative to last frame's camera.
    prev_view_proj: mat4x4<f32>,
    /// This frame's camera less last frame's.
    camera_step: vec3<f32>,
    /// 0: no history (first frame, resize, the pass switched back on).
    history_valid: f32,
    /// 1 / the full resolution.
    inv_resolution: vec2<f32>,
    /// GI grid step in full-resolution pixels.
    scale: f32,
    frame: u32,
    /// Most frames the sky's share averages.
    sky_frames: f32,
    /// Most frames the bounce averages: fewer while the lights change.
    bounce_frames: f32,
    _pad: vec2<f32>,
}

@group(0) @binding(0) var gi_in: texture_2d<f32>;
@group(0) @binding(1) var sky_in: texture_2d<f32>;
@group(0) @binding(2) var history: texture_2d_array<f32>;
@group(0) @binding(3) var gi_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var<uniform> acc: AccumulateParams;
/// Where each pixel's surface stood in the last picture, as now to then in uv (velocity.wgsl).
@group(0) @binding(5) var velocity_tex: texture_2d<f32>;

const SPECK_RATIO: f32 = 1.25;
const FIREFLY_RATIO: f32 = 2.5;
/// `SOMNIUM_GI_SPECK_STEP=<2..4>` (light_switches.rs, sunscar-engine 4 Dec 2026, for the lead's 14:54 look at e72): the
/// bound-and-average reads a second ring of 8 texels this many texels out. ReSTIR GI's spatial pass hands one lucky sample
/// to every neighbour within 10 texels, so a blotch is 4 to 6 texels wide and a 3 x 3 sits wholly inside it: the speck
/// and firefly rules then find nothing brighter than the rest to cut. Against the ground round it they do, and the
/// wider average is an edge-stopped blur (the same-surface distance test is its edge stop). 1, the default: no ring.
const SPECK_STEP: i32 = 1;
/// Frames a texel is credited with when its history is a loan from whatever stood beside it on screen: enough to
/// start smooth, few enough that its own rays outweigh the loan within a quarter of a second.
const BORROWED_FRAMES: f32 = 4.0;

/// How far out a place without a history looks for its own region, in texels, round after round; the last asks whatever
/// stood there. His hand at half a metre hides 60 texels of road: at every quick turn the road took over the hand's
/// light where it had been, and its print faded for a dozen frames (the yard, 2 Jan 2027).
const BORROW_REACH: array<i32, 5> = array<i32, 5>(1, 4, 12, 32, 1);
/// What stood nearer than this share of the place's distance hid it, and its light is no guess at the place's.
const HID_IT: f32 = 0.7;

/// The switch of restir_gi.wgsl, the same words: under a roof the light comes through a window few rays find, and 64 frames
/// of nine rays still stood as blotches on every wall. There the kept light is read a little blurred, every frame again,
/// from four places round it on the same surface: over its memory that is a wide soft filter for the price of eight reads.
/// Shadows by the furniture soften by some twelve pixels at most. Off, or out of doors, nothing changes.
const GI_SKY_TRACED: bool = false;
const ROOM_BLUR: f32 = 0.16;
const ROOM_BLUR_TEXELS: f32 = 3.5;
const ROOM_BLUR_SKY: f32 = 0.06;

/// A texel's bounce and its surface's distance; the sign of the distance says whose surface it is (`OWN_FRAMES`).
fn gi_light(at: vec2<i32>) -> vec4<f32> {
    let t = textureLoad(gi_in, at, 0);
    return vec4<f32>(t.rgb, abs(t.a));
}

/// The player's own body (restir_gi.wgsl writes its distance below zero) goes where the eye goes: a frame ago it stood at
/// the same place in the picture, not where a point of the still world stood. Looked for there, its light came from twelve
/// pixels beside at an easy turn, and the blotches crawled over the hand that holds the sword (2 Jan 2027). Its light does
/// change as he turns, so it is kept for a quarter of a second, not for a whole one.
const OWN_FRAMES: f32 = 16.0;

fn sky_seen(sums: vec4<f32>) -> f32 {
    return saturate(sums.x / max(sums.y, 1.0e-6));
}

fn accumulate_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

/// Within the upsample's depth weight of 0.1 (shading.wgsl `gi_upsample`): the same surface.
fn same_surface(dist: f32, other: f32) -> bool {
    return other > 0.0 && abs(other - dist) < 2.3026 * (dist * 0.025 + 0.05);
}

/// The same region of space: within 8% of the distance and 30 cm. Wider than a surface on purpose. How much sky a
/// place sees changes over metres, not over the gap between two leaves of one crown, and a crown's texels are all
/// at slightly different depths: held to one surface they would never gather anything.
fn same_region(dist: f32, other: f32) -> bool {
    return other > 0.0 && abs(other - dist) < 0.08 * min(dist, other) + 0.3;
}

/// Two places at equal steps either side of one lie on its plane: over a flat face the reciprocal of the distance runs
/// even across the picture, over a fold it does not. A window's reveal is as far away as the wall beside it and full of
/// sky; without this its light spread on the wall as a white rim (rm2, 29 Dec 2026).
fn one_plane(dist: f32, a: f32, b: f32) -> bool {
    return a > 0.0 && b > 0.0 && abs(dist / a + dist / b - 2.0) < 0.004;
}

/// Where a GI texel sits on the full-resolution picture: the middle of its block, not the pixel it traced this frame
/// (restir_gi.wgsl `gi_full_coord`, which walks the block), and with no jitter. A camera that holds still then finds
/// each texel's history exactly on a texel: nothing is resampled, so nothing blurs however long the history.
fn texel_pixel(g: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(g) + 0.5) * max(acc.scale, 1.0);
}

/// How far the surface a GI texel traced has come since the last picture, now to then in uv. For his own body: a swung blade
/// was looked up at its own pixel, where the road had been, and one picture's rays stood on it as rust (2 Jan 2027).
fn texel_moved(g: vec2<i32>) -> vec2<f32> {
    let s = max(u32(acc.scale), 1u);
    let traced = vec2<u32>(g) * s + vec2<u32>(acc.frame % s, (acc.frame / s) % s);
    return textureLoad(velocity_tex, vec2<i32>(min(traced, textureDimensions(velocity_tex) - vec2<u32>(1u))), 0).xy;
}

/// This frame's rays from further round a place, on the same region and the same body: their sums and how many.
struct Around {
    bounce: vec3<f32>,
    count: f32,
    sky: vec4<f32>,
}

/// Rings `first` up to `end` of eight places each, 3, 6 and 12 texels out.
fn rays_around(g: vec2<i32>, dims: vec2<i32>, dist: f32, mine: bool, ceiling: f32, first: i32, end: i32) -> Around {
    var sum = Around(vec3<f32>(0.0), 0.0, vec4<f32>(0.0));
    for (var k = first * 8; k < end * 8; k = k + 1) {
        let angle = 0.7853982 * (f32(k % 8) + f32(k / 8) / 3.0);
        let at = g + vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * f32(3u << u32(k / 8))));
        if any(at < vec2<i32>(0)) || any(at >= dims) {
            continue;
        }
        let t = textureLoad(gi_in, at, 0);
        if (t.a < 0.0) == mine && same_region(dist, abs(t.a)) {
            sum.bounce += t.rgb * min(1.0, ceiling / max(accumulate_luma(t.rgb), 1.0e-6));
            sum.sky += textureLoad(sky_in, at, 0);
            sum.count += 1.0;
        }
    }
    return sum;
}

@compute @workgroup_size(8, 8, 1)
fn accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(gi_in));
    let g = vec2<i32>(gid.xy);
    if g.x >= dims.x || g.y >= dims.y {
        return;
    }
    let c = gi_light(g);
    if c.a <= 0.0 {
        textureStore(gi_out, g, 0, vec4<f32>(0.0));
        textureStore(gi_out, g, 1, vec4<f32>(0.0));
        textureStore(gi_out, g, 2, vec4<f32>(0.0));
        return;
    }

    // ── This frame: the neighbourhood's bounce, bounded and averaged; its sky sums, added ─────────────────────
    // `near` holds the same-surface texels' bounce with their luminance in alpha (the first is this texel's own).
    var near: array<vec4<f32>, 17>;
    near[0] = vec4<f32>(c.rgb, accumulate_luma(c.rgb));
    var count = 1;
    var sky = textureLoad(sky_in, g, 0);
    var sky_n = 1.0;
    // Under a roof the nine keep to one plane; out of doors a crown's texels are at every depth and must gather.
    let before_sky = textureLoad(history, g, 1, 0);
    let indoors = GI_SKY_TRACED && acc.history_valid > 0.5 && before_sky.x < 0.35 * before_sky.y;
    for (var k = 0; k < 9; k = k + 1) {
        if k == 4 {
            continue;
        }
        let at = g + vec2<i32>(k % 3, k / 3) - vec2<i32>(1);
        if any(at < vec2<i32>(0)) || any(at >= dims) {
            continue;
        }
        let t = gi_light(at);
        if indoors {
            let over = clamp(2 * g - at, vec2<i32>(0), dims - 1);
            if !one_plane(c.a, t.a, gi_light(over).a) {
                continue;
            }
        }
        if same_surface(c.a, t.a) {
            near[count] = vec4<f32>(t.rgb, accumulate_luma(t.rgb));
            count = count + 1;
        }
        if same_region(c.a, t.a) {
            sky += textureLoad(sky_in, at, 0);
            sky_n += 1.0;
        }
    }
    if indoors {
        // Few rays find the way out of a room. One that does stood nine texels wide for a dozen frames: pale squares winking on
        // every dark floor and wall (ol_old22, 1 Jan 2027). Its light is right, its place is luck: this frame's sums are
        // gathered from two rings further out as well, in pairs either side so that they keep to this plane, another turn
        // each frame and texel.
        let spin = fract(52.9829189 * fract(dot(vec2<f32>(g) + 5.588238 * f32(acc.frame % 64u), vec2<f32>(0.06711056, 0.00583715))));
        for (var k = 0; k < 8; k = k + 1) {
            let angle = 3.1415927 * (f32(k % 4) + 0.5 * f32(k / 4) + spin) / 4.0;
            let to = vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * select(3.0, 6.0, k > 3)));
            let there = g + to;
            let over = g - to;
            if any(min(there, over) < vec2<i32>(0)) || any(max(there, over) >= dims) {
                continue;
            }
            let da = gi_light(there).a;
            let db = gi_light(over).a;
            if one_plane(c.a, da, db) && same_region(c.a, da) {
                sky += textureLoad(sky_in, there, 0) + textureLoad(sky_in, over, 0);
                sky_n += 2.0;
            }
        }
    }
    if SPECK_STEP > 1 {
        // The ring further out: the bounce only (the sky's ratio is exact already and keeps its 3 x 3).
        for (var k = 0; k < 9; k = k + 1) {
            if k == 4 {
                continue;
            }
            let at = g + (vec2<i32>(k % 3, k / 3) - vec2<i32>(1)) * SPECK_STEP;
            if any(at < vec2<i32>(0)) || any(at >= dims) {
                continue;
            }
            let t = gi_light(at);
            if same_surface(c.a, t.a) {
                near[count] = vec4<f32>(t.rgb, accumulate_luma(t.rgb));
                count = count + 1;
            }
        }
    }
    var brightest = 0.0;
    var second = 0.0;
    var total = 0.0;
    for (var k = 0; k < count; k = k + 1) {
        let l = near[k].a;
        total += l;
        if l > brightest {
            second = brightest;
            brightest = l;
        } else {
            second = max(second, l);
        }
    }
    var ceiling = FIREFLY_RATIO * total / f32(count) + 1.0e-6;
    if count > 1 {
        ceiling = min(ceiling, SPECK_RATIO * second + 1.0e-6);
    }
    let mine = textureLoad(gi_in, g, 0).a < 0.0;
    if mine {
        // By all the places his light is averaged over: nine dark ones would cut down the rings round them too, and that
        // stood as blotches on his hand.
        let all_round = rays_around(g, dims, c.a, mine, 1.0e30, 0, 2);
        ceiling = FIREFLY_RATIO * (total + accumulate_luma(all_round.bounce)) / (f32(count) + all_round.count) + 1.0e-6;
    }
    var bounce = vec3<f32>(0.0);
    for (var k = 0; k < count; k = k + 1) {
        bounce += near[k].rgb * min(1.0, ceiling / max(near[k].a, 1.0e-6));
    }
    bounce = bounce / f32(count);
    sky = sky / sky_n;
    if mine {
        // He keeps a quarter of a second only, and nine rays a frame then stood as blotches on his fingers: two rings more.
        let more = rays_around(g, dims, c.a, mine, ceiling, 0, 2);
        bounce = (bounce * sky_n + more.bounce) / (sky_n + more.count);
        sky = (sky * sky_n + more.sky) / (sky_n + more.count);
        sky_n += more.count;
    }
    var frames = 0.0;

    // ── Last frame: the same place ─────────────────────────────────────────────────────────────────────────
    if acc.history_valid > 0.5 {
        let ndc = texel_pixel(g) * acc.inv_resolution * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
        // Reversed depth: 1 is the near plane, and a point on it gives the pixel's ray.
        let ray = acc.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
        let before = normalize(ray.xyz / ray.w) * c.a + acc.camera_step;
        let clip = acc.prev_view_proj * vec4<f32>(before, 1.0);
        let own = mine;
        if own || clip.w > 1.0e-4 {
            let uv = select(clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5, texel_pixel(g) * acc.inv_resolution + texel_moved(g), own);
            let expected = select(length(before), c.a, own);
            // In GI texels by the grid's step, not by `dims`: the grid rounds up, so its last texel overhangs.
            let at = uv / (acc.inv_resolution * max(acc.scale, 1.0)) - 0.5;
            var old_bounce = vec3<f32>(0.0);
            var old_sky = vec4<f32>(0.0);
            var old_frames = 0.0;
            var weight = 0.0;
            if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
                // The four texels round where it was, each if it holds this region.
                let base = vec2<i32>(floor(at));
                let f = at - floor(at);
                for (var k = 0; k < 4; k = k + 1) {
                    let d = vec2<i32>(k & 1, k >> 1);
                    let tap = clamp(base + d, vec2<i32>(0), dims - 1);
                    let a = textureLoad(history, tap, 0, 0);
                    if !same_region(expected, a.a) {
                        continue;
                    }
                    let w = mix(1.0 - f.x, f.x, f32(d.x)) * mix(1.0 - f.y, f.y, f32(d.y)) + 1.0e-3;
                    old_bounce += a.rgb * w;
                    old_sky += textureLoad(history, tap, 1, 0) * w;
                    old_frames += textureLoad(history, tap, 2, 0).r * w;
                    weight += w;
                }
            }
            // Not there (a silhouette texel that traced the far side last frame, road his hand has just uncovered): the
            // texels beside it that hold this region lend theirs, then those further out. Failing that, whatever stood
            // there does, for a few frames' credit: not what hid the place, and never anything else to his own body.
            let nearest = clamp(vec2<i32>(round(at)), vec2<i32>(0), dims - 1);
            var borrowed = false;
            for (var round_index = 0; round_index < 5; round_index = round_index + 1) {
                if weight >= 0.25 || (round_index > 0 && weight > 0.0) {
                    break;
                }
                let anything = round_index == 4;
                if anything && own {
                    break;
                }
                for (var k = 0; k < 9; k = k + 1) {
                    let step = (vec2<i32>(k % 3, k / 3) - vec2<i32>(1)) * BORROW_REACH[round_index];
                    let tap = clamp(nearest + step, vec2<i32>(0), dims - 1);
                    let a = textureLoad(history, tap, 0, 0);
                    if a.a <= 0.0 || (anything && a.a < HID_IT * expected) || (!anything && !same_region(expected, a.a)) {
                        continue;
                    }
                    old_bounce += a.rgb;
                    old_sky += textureLoad(history, tap, 1, 0);
                    old_frames += textureLoad(history, tap, 2, 0).r;
                    weight += 1.0;
                    borrowed = round_index > 0;
                }
            }
            if weight > 0.0 {
                frames = old_frames / weight;
                if borrowed {
                    frames = min(frames, BORROWED_FRAMES);
                } else if own {
                    frames = min(frames, OWN_FRAMES);
                }
                old_bounce = old_bounce / weight;
                old_sky = old_sky / weight;
                weight = 1.0;
                let roof = 1.0 - smoothstep(0.1, 0.35, old_sky.x / max(old_sky.y, 1.0e-6));
                if GI_SKY_TRACED && roof > 0.0 && !borrowed {
                    // Another turn each frame and each texel, so no star of four points shows.
                    let turn = 6.2831853 * fract(52.9829189 * fract(dot(vec2<f32>(g) + 5.588238 * f32(acc.frame % 64u), vec2<f32>(0.06711056, 0.00583715))));
                    let arm = ROOM_BLUR_TEXELS * vec2<f32>(cos(turn), sin(turn));
                    var soft_bounce = old_bounce;
                    var soft_sky = old_sky;
                    var soft = 1.0;
                    for (var k = 0; k < 2; k = k + 1) {
                        let to = vec2<i32>(round(select(arm, vec2<f32>(-arm.y, arm.x), k == 1)));
                        let there = nearest + to;
                        let over = nearest - to;
                        if any(min(there, over) < vec2<i32>(0)) || any(max(there, over) >= dims) {
                            continue;
                        }
                        let a = textureLoad(history, there, 0, 0);
                        let b = textureLoad(history, over, 0, 0);
                        let a_sky = textureLoad(history, there, 1, 0);
                        let b_sky = textureLoad(history, over, 1, 0);
                        // A post two centimetres proud of the wall passes for its plane, but it sees the sky: what sees
                        // far more or less of it than this place does is another face, and its light stays there (g22a).
                        let step = max(abs(sky_seen(a_sky) - sky_seen(old_sky)), abs(sky_seen(b_sky) - sky_seen(old_sky)));
                        if one_plane(expected, a.a, b.a) && same_surface(expected, a.a) && step < ROOM_BLUR_SKY {
                            soft_bounce += a.rgb + b.rgb;
                            soft_sky += a_sky + b_sky;
                            soft += 2.0;
                        }
                    }
                    old_bounce = mix(old_bounce, soft_bounce / soft, ROOM_BLUR * roof);
                    old_sky = mix(old_sky, soft_sky / soft, ROOM_BLUR * roof);
                }
                let keep_sky = 1.0 - 1.0 / min(frames + 1.0, max(acc.sky_frames, 1.0));
                let keep_bounce = 1.0 - 1.0 / min(frames + 1.0, max(acc.bounce_frames, 1.0));
                sky = mix(sky, old_sky / weight, keep_sky);
                bounce = mix(bounce, old_bounce / weight, keep_bounce);
            }
        }
    }

    if frames <= 0.0 {
        // Nobody knew this place: the middle of what his arm hid, his blade where nothing of him was. The open sky that
        // stood in lay as pale squares on shaded ground and flashed blue along the blade (the yard, 2 Jan 2027). This
        // frame's rays round it know better, three rings of eight on the same region and the same body.
        let more = rays_around(g, dims, c.a, mine, ceiling, select(0, 2, mine), 3);
        bounce = (bounce * sky_n + more.bounce) / (sky_n + more.count);
        sky = (sky * sky_n + more.sky) / (sky_n + more.count);
        sky_n += more.count;
        frames = min(sky_n * 0.25, BORROWED_FRAMES);
    }

    textureStore(gi_out, g, 0, vec4<f32>(bounce, c.a));
    textureStore(gi_out, g, 1, sky);
    textureStore(gi_out, g, 2, vec4<f32>(min(frames + 1.0, max(acc.sky_frames, acc.bounce_frames)), 0.0, 0.0, 0.0));
}
