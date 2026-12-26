// The fragmented sun (Sunscar; sunscar-sky, 12 Nov 2026; the forms of `design/sky/SYNTHESIS.md` part A). The Lid broke:
// its wreck rings the world, and a cloud of it hangs sunward, so the sun is always seen through lanes of its plates and
// dust. Everything here is lit as a thing in space lit by a star, not painted on: across the disc a lane is backlit and
// black; beside the disc only its dust shows, by forward scattering, so the lane glows as a streak that fades over a few
// degrees from the sun.
//
// Three forms, by `variant` (the clock's `sun_wreck`, or `SOMNIUM_SUN_FORM`):
//   0 the cut sun (the default): a disc 1.0 degree wide cut into three or four pieces by two drifting lanes, a third
//     thin one clipping its limb now and then; about 30% of it hidden. The light is the whole sun's.
//   1 five shards: the Heart, 0.55 degrees wide with 53% of the light, and four lesser pieces in a 2 degree circle.
//   2 the true-size sun: a 32 arcminute disc crossed by two bars 4 and 5 arcminutes wide that take 30% of its light
//     (the light itself is cut to match: 56,000 of 80,000 lux).
//   3 the broken sun photographed (sunscar-weather, 4 Dec 2026; the developer: form 1 "looks cartoonish"): a Heart
//     0.62 degrees wide and five lesser pieces of unequal size strewn unevenly within 2.5 degrees, each a sun's
//     surface, so each sits at the HDR ceiling and a camera shows it white (postprocess SUN_CLIP); their edges are torn,
//     not cut, and every piece throws the glare a lens throws round a sun (`piece_glare`), so the light runs between
//     them and fades into the sky instead of pieces of paper lying on it.
// The directional light stays one light from the disc's centre, its size the form's disc (so the shadows' penumbra
// follows it). The lanes drift; they never flicker.
//
// Coordinates: the tangent plane round the sun, in degrees, its axes held to the celestial pole, so the wreck turns
// slowly through the day as anything fixed on the sky does.

fn sun_hash2(p: vec2<f32>) -> f32 {
    let q = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}

/// Henyey-Greenstein, per steradian.
fn sun_hg(cos_theta: f32, g: f32) -> f32 {
    let d = max(1.0 + g * g - 2.0 * g * cos_theta, 1e-7);
    return (1.0 - g * g) / (4.0 * 3.14159265 * d * sqrt(d));
}

/// Crystals in the air round the sun (sky, 26 Dec 2026), lit by `beside` lux: what a ray `ray` gathers from them. A prism
/// of 60 degrees bends light by no less than its least angle, 22 degrees for ice and 37 for glass, and most by just that: so
/// a ring, sharp and red inside, fading outward. Ice plates float level, so ice brightens it into two false suns at the
/// sun's own height, further out the higher it stands. `amount`: above 0 ice, below 0 glass.
fn crystal_ring(ray: vec3<f32>, sun: vec3<f32>, beside: vec3<f32>, amount: f32) -> vec3<f32> {
    if amount == 0.0 || amount > 1.5 || sun.y < -0.02 || ray.y < -0.02 {
        return vec3<f32>(0.0);
    }
    let ice = amount > 0.0;
    let least = select(vec3<f32>(36.6, 37.3, 38.2), vec3<f32>(21.6, 21.95, 22.5), ice);
    let away = degrees(acos(clamp(dot(ray, sun), -1.0, 1.0)));
    let out = vec3<f32>(away) - least;
    let around = atan2(ray.y - sun.y, dot(ray, normalize(vec3<f32>(-sun.z, 0.0, sun.x) + vec3<f32>(1e-5, 0.0, 0.0))));
    let uneven = 0.8 + 0.12 * sin(around * 3.0 + 1.3) + 0.08 * sin(around * 7.0 + 0.4) + 0.25 * smoothstep(0.7, 1.0, sin(around));
    let width = select(5.0, 3.2, ice);
    var light = smoothstep(vec3<f32>(-0.55), vec3<f32>(0.35), out) * exp(-max(out, vec3<f32>(0.0)) / width) * uneven * 1.1;
    // The prisms send almost nothing inside the least angle: the sky within the ring is a little darker than beyond it.
    light += 0.10 * smoothstep(0.0, 6.0, out.g) * exp(-max(out.g, 0.0) / 22.0);
    if ice && sun.y < 0.8 {
        let flat_ray = normalize(ray.xz + vec2<f32>(1e-5, 0.0));
        let flat_sun = normalize(sun.xz + vec2<f32>(1e-5, 0.0));
        let turn = degrees(acos(clamp(dot(flat_ray, flat_sun), -1.0, 1.0))) * sqrt(max(1.0 - sun.y * sun.y, 0.01));
        let rise = degrees(asin(clamp(ray.y, -1.0, 1.0)) - asin(clamp(sun.y, -1.0, 1.0)));
        let past = vec3<f32>(turn) - least * (1.0 + 0.35 * sun.y * sun.y);
        let mock = smoothstep(vec3<f32>(-0.7), vec3<f32>(0.25), past) * (0.8 * exp(-max(past, vec3<f32>(0.0)) / 0.9)
            + 0.2 * exp(-max(past, vec3<f32>(0.0)) / 5.0));
        light += 14.0 * mock * exp(-rise * rise / 0.5) * (1.0 - smoothstep(0.55, 0.8, sun.y));
        // And the plates' faces mirror it all round the sky at its height, faintly.
        light += 0.22 * exp(-rise * rise / 0.12) * smoothstep(1.0, 8.0, turn);
    }
    if !ice {
        // Splinters that fall lying flat throw the sun up and down, not aside: a faint band of light stands through it.
        let flat_ray = normalize(ray.xz + vec2<f32>(1e-5, 0.0));
        let flat_sun = normalize(sun.xz + vec2<f32>(1e-5, 0.0));
        let turn = degrees(acos(clamp(dot(flat_ray, flat_sun), -1.0, 1.0))) * sqrt(max(1.0 - sun.y * sun.y, 0.01));
        let rise = degrees(asin(clamp(ray.y, -1.0, 1.0)) - asin(clamp(sun.y, -1.0, 1.0)));
        light += 0.9 * exp(-turn * turn / 7.0) * exp(-abs(rise) / 14.0) * (1.0 - smoothstep(0.75, 0.95, sun.y));
    }
    return beside * light * abs(amount) * 0.06 * smoothstep(-0.02, 0.05, ray.y);
}

fn hem_noise(at: vec2<f32>) -> f32 {
    let cell = floor(at);
    let f = at - cell;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(sun_hash2(cell), sun_hash2(cell + vec2<f32>(1.0, 0.0)), u.x),
        mix(sun_hash2(cell + vec2<f32>(0.0, 1.0)), sun_hash2(cell + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

/// Where curtain `k` hangs `along` km to one side: km out.
fn hem_fold(along: f32, k: f32, seconds: f32) -> f32 {
    let wide = hem_noise(vec2<f32>(along / 330.0 + seconds * 0.013, k * 7.3 + seconds * 0.017));
    let near = hem_noise(vec2<f32>(along / 115.0 - seconds * 0.035, k * 3.1 + 40.0 + seconds * 0.03));
    let fine = hem_noise(vec2<f32>(along / 40.0 + seconds * 0.06, k * 5.7 + 90.0));
    return 430.0 + 250.0 * k + 340.0 * (wide - 0.5) + 120.0 * (near - 0.5) + 16.0 * (fine - 0.5);
}

/// The red night (sky, 26 Dec 2026): the broken conduits' charge lights the air a hundred kilometres up, in curtains
/// that hang low on the side away from the sun, where ibl_gen.wgsl lays the same light softly for the land. Each is a
/// thin upright sheet, so the ray meets it at points, not in a volume: every crossing is found along a short way and
/// lit by its height there: violet at the foot, oxygen's green over it, its red high above, brightest where the sheet
/// is seen along itself.
fn night_hem(ray: vec3<f32>, sun: vec3<f32>, seconds: f32, amount: f32) -> vec3<f32> {
    let sunward = normalize(sun.xz + vec2<f32>(1e-4, 0.0));
    let out = -dot(ray.xz, sunward);
    let side = smoothstep(0.12, 0.6, out / max(length(ray.xz), 1e-3));
    if amount <= 0.0 || ray.y < 0.0 || ray.y > 0.66 || side <= 0.0 {
        return vec3<f32>(0.0);
    }
    let across = dot(ray.xz, vec2<f32>(-sunward.y, sunward.x));
    var light = vec3<f32>(0.0);
    for (var k = 0.0; k < 4.0; k += 1.0) {
        // The sheet wanders within 240 km of its own distance: along that much of the ray.
        let first = (190.0 + 250.0 * k) / out;
        let pace = 40.0 / out;
        var last = first * out - hem_fold(first * across, k, seconds);
        for (var i = 1.0; i <= 12.0; i += 1.0) {
            let far = first + pace * i;
            let gap = far * out - hem_fold(far * across, k, seconds);
            if gap * last < 0.0 {
                let d = far - pace * gap / (gap - last);
                let up = d * ray.y + d * d / 12742.0;
                let along = d * across;
                // How squarely the ray goes through it.
                let square = clamp(abs(gap - last) / pace, 0.24, 1.0);
                let rays = hem_noise(vec2<f32>(along / (7.0 + 4.0 * k) + seconds * 0.25, k * 9.0)) * 0.6 + hem_noise(vec2<f32>(along / (19.0 + 6.0 * k) - seconds * 0.17, k * 9.0 + 3.0)) * 0.7;
                let lively = 0.25 + 1.5 * smoothstep(0.35, 0.8, hem_noise(vec2<f32>(along / 160.0 + seconds * 0.06, k * 4.0 + seconds * 0.05)));
                let tall = 0.6 + 0.9 * rays;
                let foot = smoothstep(94.0, 104.0, up);
                let green = foot * exp(-max(up - 104.0, 0.0) / (17.0 * tall));
                let red = smoothstep(108.0, 165.0, up) * exp(-max(up - 165.0, 0.0) / (44.0 * tall));
                let violet = smoothstep(88.0, 97.0, up) * (1.0 - smoothstep(97.0, 108.0, up)) * lively;
                light += (vec3<f32>(0.13, 1.0, 0.36) * green * 0.9 + vec3<f32>(1.0, 0.055, 0.085) * red * 0.95 + vec3<f32>(0.55, 0.22, 1.0) * violet * 0.35)
                    * (rays * rays * 1.5 + 0.12) * lively / square;
            }
            last = gap;
        }
    }
    // A red veil stands over them, and the thick air low down takes the green first.
    let veil = vec3<f32>(1.0, 0.06, 0.09) * 0.16 * exp(-pow((ray.y - 0.27) / 0.14, 2.0));
    let air = exp(-vec3<f32>(0.03, 0.055, 0.10) / (ray.y + 0.03));
    return (light + veil) * side * air * amount * (1.0 - smoothstep(0.30, 0.66, ray.y));
}

/// One lane of the wreck: (cover 0..1, dust 0..1) at `p` (degrees from the sun). `angle` its direction, `offset` its
/// centre line's distance from the sun and `width` its opaque core, degrees; `ragged` how far its edges wander (a share
/// of the width); `reach` how far its dust trails on its two sides (degrees, along +/- its direction).
fn wreck_lane(p: vec2<f32>, angle: f32, offset: f32, width: f32, ragged: f32, reach: vec2<f32>, px: f32,
              seed: f32) -> vec2<f32> {
    let along = vec2<f32>(cos(angle), sin(angle));
    let across = vec2<f32>(-along.y, along.x);
    let a = dot(p, along);
    let wander = width * ragged * (0.6 * sin(a * 23.0 + seed * 7.0) + 0.4 * sin(a * 61.0 + seed * 13.0));
    let s = abs(dot(p, across) - offset - wander);
    let half_width = width * 0.5;
    let aa = max(px, 0.002);
    let cover = 1.0 - smoothstep(half_width - aa, half_width + width * 0.25 + aa, s);
    // Its dust beside the disc: a soft glow some three times the core's width, smooth (the edges' wander is the
    // plates', not the dust's), trailing off along the lane, further on one side than the other.
    let soft = abs(dot(p, across) - offset) / (width * 3.0);
    let trail = exp(-abs(a) / select(reach.y, reach.x, a > 0.0));
    let dust = exp(-soft * soft) * trail;
    return vec2<f32>(cover, dust);
}

/// The cut sun's lanes and the true-size sun's bars at `p`: (cover, dust weighted by each lane's dust), `t` minutes.
fn wreck_lanes(p: vec2<f32>, variant: i32, t: f32, px: f32) -> vec2<f32> {
    if variant == 2 {
        // Two members of the Lid's frame, straight-edged: 5 and 4 arcminutes wide, nearly square to each other.
        let a = wreck_lane(p, 0.35 + 0.03 * sin(t / 13.0), 0.07 + 0.05 * sin(t / 9.0 + 1.0), 0.083, 0.02,
                           vec2<f32>(2.0, 0.5), px, 1.0);
        let b = wreck_lane(p, -1.05 + 0.02 * sin(t / 17.0), -0.06 + 0.04 * sin(t / 11.0 + 2.0), 0.067, 0.02,
                           vec2<f32>(0.4, 0.4), px, 2.0);
        return vec2<f32>(1.0 - (1.0 - a.x) * (1.0 - b.x), a.y + 0.2 * b.y);
    }
    // Two lanes of plates and dust crossing at sixty degrees; where they cross drifts in and out of the disc, so it is
    // in three pieces or four. A thin third lane sways past the limb.
    let a = wreck_lane(p, 0.42 + 0.05 * sin(t / 9.0), 0.16 + 0.12 * sin(t / 7.0 + 1.0), 0.14, 0.16,
                       vec2<f32>(3.5, 0.6), px, 3.0);
    let b = wreck_lane(p, -0.62 + 0.04 * sin(t / 13.0), -0.20 + 0.10 * sin(t / 11.0 + 2.0), 0.11, 0.18,
                       vec2<f32>(0.5, 0.9), px, 4.0);
    let c = wreck_lane(p, 1.35 + 0.03 * sin(t / 19.0), 0.56 + 0.14 * sin(t / 5.0 + 4.0), 0.045, 0.25,
                       vec2<f32>(0.8, 0.8), px, 5.0);
    let cover = 1.0 - (1.0 - a.x) * (1.0 - b.x) * (1.0 - c.x);
    return vec2<f32>(cover, a.y + 0.25 * b.y);
}

/// The share of a disc of `radius` degrees the lanes leave open, by 61 fixed points over it (a sunflower spiral): the
/// disc is brightened by its inverse, so it gives the light it stands for.
fn wreck_open_share(radius: f32, variant: i32, t: f32) -> f32 {
    var open = 0.0;
    for (var i = 0; i < 61; i = i + 1) {
        let fi = f32(i) + 0.5;
        let a = fi * 2.3999632;
        let at = vec2<f32>(cos(a), sin(a)) * sqrt(fi / 61.0) * radius;
        open += 1.0 - wreck_lanes(at, variant, t, 0.002).x;
    }
    return max(open / 61.0, 0.3);
}

/// A shard of the sun in the five-shard form: 1 inside, 0 outside (antialiased over `px` degrees), at `p` degrees from
/// the group's centre. A disc of `radius` at `at` cut by two straight breaks, so its edge is part round, part broken.
fn sun_shard(p: vec2<f32>, at: vec2<f32>, radius: f32, cut: vec2<f32>, px: f32) -> f32 {
    let q = p - at;
    let round = 1.0 - smoothstep(radius - px, radius + px, length(q));
    let n1 = vec2<f32>(cos(cut.x), sin(cut.x));
    let n2 = vec2<f32>(cos(cut.y), sin(cut.y));
    let b1 = 1.0 - smoothstep(-px, px, dot(q, n1) - radius * 0.55);
    let b2 = 1.0 - smoothstep(-px, px, dot(q, n2) - radius * 0.7);
    return round * b1 * b2;
}

/// The five shards (form 1), each the sun's own surface brightness: the Heart 0.55 degrees wide, and four lesser
/// pieces (16, 13, 10 and 8% of the light) inside a 2 degree circle, slowly turning about it. Coverage 0..1.
fn five_shards(p: vec2<f32>, t: f32, px: f32) -> f32 {
    var lit = sun_shard(p, vec2<f32>(0.0), 0.275, vec2<f32>(0.6, 2.9), px);
    let turn = t / 40.0;
    lit = max(lit, sun_shard(p, vec2<f32>(cos(0.7 + turn), sin(0.7 + turn)) * 0.66, 0.17, vec2<f32>(2.2, 4.4), px));
    lit = max(lit, sun_shard(p, vec2<f32>(cos(2.3 + turn), sin(2.3 + turn)) * 0.78, 0.152, vec2<f32>(5.1, 0.9), px));
    lit = max(lit, sun_shard(p, vec2<f32>(cos(3.8 + turn), sin(3.8 + turn)) * 0.6, 0.133, vec2<f32>(1.4, 3.6), px));
    lit = max(lit, sun_shard(p, vec2<f32>(cos(5.2 + turn), sin(5.2 + turn)) * 0.86, 0.12, vec2<f32>(3.0, 5.7), px));
    return lit;
}

/// One piece of form 3 at `q` degrees from its centre: (coverage 0..1, degrees outside its edge, 0 inside). A disc of
/// `radius` torn by three slow ripples of its rim and broken once along a straight line; `seed` makes each its own.
/// The rim is soft over at least 0.012 degrees, about a pixel at 55 degrees, so the edge never shimmers.
// Form 3's blend by the sun's height, set by fragmented_sun: 0 s7c's form (a high sun), 1 s7e2b's (a low sun).
var<private> SUN_E: f32 = 1.0;

fn broken_piece(q: vec2<f32>, radius: f32, seed: f32, px: f32) -> vec3<f32> {
    // A shard: an irregular convex polygon of five to seven sides, uneven in angle and reach, its corners
    // rounded by a smooth max, stretched one way (no four-fold sparkle, no point; the lead 20:25).
    let ca = cos(seed * 2.9);
    let sa = sin(seed * 2.9);
    let qr = vec2<f32>(q.x * ca + q.y * sa, (q.y * ca - q.x * sa) * 1.35);
    let th = atan2(qr.y, qr.x);
    let n = 5 + i32(floor(fract(seed * 0.618) * 3.0));
    let sector = 6.2831853 / f32(n);
    let k = 0.1 * radius;
    var acc = 0.0;
    for (var i = 0; i < n; i = i + 1) {
        let fi = f32(i);
        let h1 = fract(sin(seed * 12.9898 + fi * 78.233) * 43758.5453);
        let h2 = fract(sin(seed * 39.3468 + fi * 11.135) * 24634.6345);
        let phi = seed * 3.0 + (fi + 0.36 * (h1 - 0.5)) * sector;
        let apo = radius * cos(0.5 * sector) * (0.86 + 0.28 * h2);
        acc += exp(min((dot(qr, vec2<f32>(cos(phi), sin(phi))) - apo) / k, 80.0));
    }
    let ragged = radius * (0.035 * sin(7.0 * th + seed) + 0.018 * sin(17.0 * th + seed * 2.0));
    let w = max(px, 0.012);
    let d = min(k * log(acc) - ragged, length(qr) - px);
    // A soft rim, some 0.12 degrees (a lens never draws a cut-out; the lead 19:22).
    let edge = mix(max(w * 1.2, 0.025 + 0.06 * radius), max(w * 1.5, 0.04 + 0.1 * radius), SUN_E);
    let hotc = smoothstep(0.0, 0.5 * radius, -d);
    let core = 0.74 + 0.26 * hotc;
    return vec3<f32>((1.0 - smoothstep(-edge, edge, d)) * core, max(d - edge, 0.0), hotc);
}

/// A lens's glare round a piece of sun, as a share of its surface's radiance, `d` degrees outside its edge: soft over
/// some 0.15 degrees, then falling about as 1/theta^2, so neighbours' glares merge and the far sky stays the sky's.
fn piece_glare(d: f32) -> f32 {
    return 0.55 * exp(-d / 0.05) + 0.4 / (1.0 + (d / 0.12) * (d / 0.12));
}

/// The broken sun photographed (form 3). `p` degrees from the light's direction, `t` minutes, `s` the span's scale
/// (1 at 12). (white share 0..1 of the surface, glare share). One round body 1.5 degrees across: its limb clean on
/// one side, three bites out of the other (the wreck in front); what came off it lies on one trail to the bitten side,
/// sizes falling off. All in the sun's tangent frame, turning slowly and rigidly.
fn broken_sun(p: vec2<f32>, t: f32, s: f32, px: f32, low: f32) -> vec4<f32> {
    let turn = 0.6 + t / 40.0;
    let u = vec2<f32>(cos(turn), sin(turn));
    let v = vec2<f32>(-u.y, u.x);
    let w = max(px, 0.012);
    // The body: a disc less three bites on the trail's side.
    let big = 0.75 * s;
    var d = length(p) - big;
    var hot = 0.0;
    var notch = 0.0;
    var bite_at = array<vec3<f32>, 3>(vec3<f32>(-0.42, 1.15, 0.5), vec3<f32>(0.38, 1.12, 0.4), vec3<f32>(1.05, 1.2, 0.34));
    for (var k = 0; k < 3; k++) {
        let b = bite_at[k];
        let ang = turn + b.x;
        let q = p - vec2<f32>(cos(ang), sin(ang)) * big * b.y;
        let phi = atan2(q.y, q.x);
        let rb = big * b.z * (1.0 + 0.16 * sin(3.0 * phi + f32(k) * 2.1) + 0.08 * sin(7.0 * phi + f32(k) * 3.7)
            + 0.04 * sin(17.0 * phi + f32(k) * 1.3));
        d = max(d, rb - length(q));
        // (c) inside the notch, where the disc was: dark orange, hotter toward the bite's rim, patchy round it.
        let e = rb - length(q);
        let aa = max(1.2 * px, 0.02 * s);
        let inn = smoothstep(-aa, aa, e);
        notch = max(notch, inn);
        hot = max(hot, inn * (0.3 + 0.7 * exp(-max(e, 0.0) / (0.06 * s))) * (0.7 + 0.3 * sin(13.0 * phi + f32(k) * 2.3)));
    }
    // Only where the disc was: the clean limb keeps no orange.
    let was_disc = 1.0 - smoothstep(big - 0.02 * s, big + 0.04 * s, length(p));
    hot *= was_disc;
    notch *= was_disc;
    let edge = max(w * 1.5, 0.08);
    let inside = 1.0 - smoothstep(-edge, edge, d);
    let lu = clamp(length(p) / big, 0.0, 1.0);
    // (a) Limb darkening under the clip at the rim, a bloom that starts where it ends.
    var white = inside * (0.8 + 0.2 * sqrt(1.0 - lu * lu));
    let dd0 = max(d, 0.0);
    // A low sun's near glare clips at its warm hue: held back there, or it rings red.
    let near_c = 0.95 * (1.0 - 0.65 * low) * exp(-dd0 / (0.3 * s)) * (1.0 - 0.6 * notch);
    let near_e = 0.7 * (1.0 - 0.85 * low) * exp(-dd0 / (0.25 * s)) * (1.0 - notch)
        + 0.32 * (1.0 - low) * exp(-dd0 / (1.1 * s)) * (1.0 - notch);
    var glare = (mix(near_c, near_e, SUN_E) + 0.7 * piece_glare(2.0 * dd0 / s) * (1.0 - 0.85 * notch)) * (1.0 - inside);
    // The sky's glow through the gap: over the ring, well under the disc (the panel read 0.45 as no gap at all).
    glare = max(glare, 0.08 * notch * SUN_E);
    // Warmth 0 white .. 1 the limb's colour: the glare none at noon (no orange ring), the limb a little.
    var warmth = mix(mix(mix(0.3, 0.15, low), 0.15 + 0.85 * smoothstep(0.45, 1.0, lu), inside),
        mix(0.15 * low, 0.05 + 0.3 * smoothstep(0.3, 1.0, lu), inside), SUN_E);
    // The trail: along u, a little off it either way, sizes by a power law.
    var along_c = array<f32, 9>(1.95, 2.3, 2.95, 3.05, 3.8, 4.35, 5.15, 5.4, 6.2);
    var aside_c = array<f32, 9>(0.3, -0.38, 0.06, -0.72, 0.55, -0.12, 0.82, -0.52, 0.16);
    var size_c = array<f32, 9>(0.3, 0.085, 0.2, 0.05, 0.14, 0.07, 0.11, 0.045, 0.15);
    var along_e = array<f32, 9>(1.95, 2.2, 2.75, 3.3, 3.45, 4.4, 4.9, 5.7, 6.1);
    var aside_e = array<f32, 9>(0.35, -0.55, 0.15, -0.9, 0.7, -0.3, 1.05, -0.75, 0.4);
    var size_e = array<f32, 9>(0.2, 0.08, 0.18, 0.065, 0.12, 0.09, 0.07, 0.1, 0.06);
    for (var i = 0; i < 9; i++) {
        let al = mix(along_c[i], along_e[i], SUN_E);
        let sz = mix(size_c[i], size_e[i], SUN_E);
        let centre = (u * al + v * (mix(aside_c[i], aside_e[i], SUN_E) + 0.025 * al * al)) * s;
        let r = sz * s;
        let piece = broken_piece(p - centre, r, f32(i) * 1.37 + 0.4, px);
        // Each piece under the disc, no two alike: some lit faces, some in their own shade.
        // A low sun's bright sky would swallow them: lifted toward the disc as it sinks, still under it.
        let h1 = fract(sin(f32(i) * 91.7 + 3.1) * 43758.5453);
        let h2 = fract(sin(f32(i) * 27.3 + 1.7) * 24634.6345);
        let trail = 1.0 - 0.15 * smoothstep(2.0, 6.2, al);
        let bri = mix(mix(0.64 + 0.28 * h1, 0.9, 0.5 * low), mix(0.66 + 0.26 * h1, 0.88, 0.5 * low) * trail, SUN_E);
        white = max(white, piece.x * bri);
        let pw = mix(mix(0.3 + 0.4 * h2, 1.0, 1.0 - piece.z), (0.15 + 0.35 * h2) * (0.5 + 0.5 * (1.0 - piece.z)), SUN_E);
        warmth = mix(warmth, pw, smoothstep(0.0, 0.5, piece.x));
        // (a) each piece its own tight bloom, by its size and light, at half s6b's reach.
        let dd = piece.y / s;
        // s7e2b's glow round, from the piece's centre: by its ragged outline a small piece's glow was a four-point star.
        let dr = max(length(p - centre) - 0.6 * r, 0.0) / s;
        let amp = bri * (0.45 + 0.4 * sqrt(sz / 0.36)) * (1.0 - 0.6 * low * SUN_E);
        let hr = 0.5 * sz + 0.04;
        let g_c = 0.6 * exp(-dd / (0.15 * sz + 0.015)) + 0.08 / (1.0 + (dd / hr) * (dd / hr));
        let g_e = 0.85 * exp(-dr / (0.25 * sz + 0.02)) + 0.1 / (1.0 + (dr / hr) * (dr / hr));
        glare += amp * mix(g_c, g_e, SUN_E) * (1.0 - piece.x);
    }
    glare *= 1.0 - SUN_E * smoothstep(2.5 * s, 8.0 * s, length(p));
    return vec4<f32>(white, glare, hot, warmth);
}

/// How far the disc is lifted so it stays at least `floor_lum` (cd/m2): sky_detail's disc is drawn thousands of
/// times under the sun's true radiance, which is fine against a noon sky but sinks into a sunset sky that is drawn
/// true, where the real disc still outshines it a hundredfold and the pieces read best. Shading passes a floor only
/// for a low sun.
fn low_sun_lift(disc: vec3<f32>, floor_lum: f32) -> f32 {
    let l = dot(disc, vec3<f32>(0.2126, 0.7152, 0.0722));
    return clamp(floor_lum / max(l, 1e-3), 1.0, 2000.0);
}

/// The sun seen along `dir` through the Lid's wreck. `sun_dir` its centre; `radius` the form's disc, radians; `lux` its
/// light on the ground per channel (the air's colour in it); `beside` its light above the air, dimmed by the air along
/// this ray (the lanes are in space); `pole` the celestial pole; `time` seconds; `variant` 0..2; `span_deg` the five
/// shards' span on the sky (0 or 2: the 12 Nov design's two degrees). Radiance, cd/m2.
fn fragmented_sun(dir: vec3<f32>, sun_dir: vec3<f32>, radius: f32, lux: vec3<f32>, beside: vec3<f32>, pole: vec3<f32>,
                  time: f32, variant: i32, floor_lum: f32, span_deg: f32) -> vec3<f32> {
    // Form 4 is a pass of its own (`star.wgsl`), laid over this sky.
    if variant == 4 {
        return vec3<f32>(0.0);
    }
    let c = dot(dir, sun_dir);
    // Nothing reaches past seven degrees (form 3's trail and glare: nine).
    if c < select(0.99254, 0.98769, variant == 3) {
        return vec3<f32>(0.0);
    }
    let east = normalize(cross(pole, sun_dir) + vec3<f32>(1e-5, 0.0, 0.0));
    let north = cross(sun_dir, east);
    let off = dir - sun_dir * c;
    let p = vec2<f32>(dot(off, east), dot(off, north)) * 57.29578;
    let px = max(length(fwidth(dir)) * 57.29578, 1e-5);
    let t = time / 60.0;
    let r = length(p);
    let disc_deg = radius * 57.29578;

    var light = vec3<f32>(0.0);
    var lanes = vec2<f32>(0.0);
    if variant == 3 {
        // Each piece is the sun's surface, some 10^9 cd/m2: far over what the HDR target holds, so it is written at
        // the ceiling (60,000) in the colour the air leaves the sun, and postprocess's SUN_CLIP shows that white. The
        // glare is a share of the ceiling. Behind the horizon or a cloud the composite dims it under the clip.
        let s = select(1.0, span_deg / 12.0, span_deg > 0.0);
        let sun_lum = dot(lux, vec3<f32>(0.2126, 0.7152, 0.0722));
        let tint = lux / max(sun_lum, 1e-3) * smoothstep(0.0, 200.0, sun_lum);
        // The surface at the ceiling while the sun is high; as the air takes its light (a low sun) it falls under the
        // ceiling and takes the air's colour, so its limb and bites show; still at least half the floor over the sky.
        let share = clamp(sun_lum / 50000.0, 0.0, 1.0);
        let level_hi = min(max(60000.0 * share * share, 0.4 * floor_lum), 60000.0);
        // A low sun warms and dims: as the air takes its light the surface falls under the clip, where the sky round
        // it allows, and takes a deeper air colour.
        // By the sun's height (3 to 24 degrees): s7 keyed this on the light's share, which a 16:51 sun still passes.
        let warm = 1.0 - smoothstep(0.05, 0.4, sun_dir.y);
        let level = mix(level_hi, max(level_hi, 58000.0), warm);
        // s7c over a 20-degree sun, s7e2b under 8 (the fourth panel: s7c won noon 9-0, s7e2b the low sun 6-0).
        SUN_E = 1.0 - smoothstep(0.139, 0.342, sun_dir.y);
        let tint_c = tint * mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.68, 0.38), warm);
        let tint_w = mix(tint, vec3<f32>(1.0, 0.7, 0.34), warm);
        // No step anywhere: all of it fades out between 6.8 and 8.5 degrees.
        let fade = 1.0 - smoothstep(6.8 * s, 8.5 * s, r);
        if r < 8.6 * s {
            let b = broken_sun(p, t, s, px, warm);
            // The glare in the light's own colour, as the sky's aureole is; only the surface takes the low sun's gold
            // (a gold glare tonemaps to a pink annulus).
            let surf = clamp(b.x / max(b.x + b.y, 1e-4), 0.0, 1.0);
            let face = mix(mix(tint, vec3<f32>(1.0, 0.96, 0.88), warm), tint_w, clamp(2.5 * b.w, 0.0, 1.0));
            let c = mix(tint, face, surf) * mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.9, 0.75), b.w * (1.0 - warm));
            let cn = c / max(max(c.r, c.g), max(c.b, 1e-4));
            // A warm surface's luminance falls under its brightest channel: raised so the low sun's surface still fills
            // the clip (the clip keys on luminance); never the glare, never past the HDR target.
            let lift = min(70000.0, 56000.0 / max(dot(cn, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.3));
            let lv = mix(level, max(level, lift), surf);
            let c_c = tint_c * mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.84, 0.62), b.w);
            let l_c = c_c / max(max(c_c.r, c_c.g), max(c_c.b, 1e-4)) * level;
            light += mix(l_c, cn * lv, SUN_E) * min(b.x + b.y, 1.0) * fade;
            light += vec3<f32>(1.0, 0.33, 0.07) * smoothstep(0.0, 200.0, sun_lum) * level * 0.5 * b.z * fade;
        }
        light += beside * 0.0006 * exp(-r / 1.5) * sun_hg(c, 0.95) * fade;
    } else if variant == 1 {
        // The shards keep sky_detail's sun (0.6 cd/m2 per lux for a 0.2667 degree disc) spread over their area, about
        // 1.9 times the Heart's, so the glare they throw is the whole sun's.
        // At a larger span (`s` times the design's) the pieces cover s * s the sky, each dimmed by as much: the glare
        // they throw is still the whole sun's.
        let s = select(1.0, span_deg * 0.5, span_deg > 0.0);
        if r < 1.1 * s {
            let shard = lux * (0.6 * 0.2667 * 0.2667 / (0.275 * 0.275 * 1.89 * s * s));
            light += shard * low_sun_lift(shard, floor_lum) * five_shards(p / s, t, px / s);
        }
        // The dust they shine through, a soft halo fading over a degree and a half.
        light += beside * 0.0006 * exp(-r / 1.5) * sun_hg(c, 0.95);
    } else {
        lanes = wreck_lanes(p, variant, t, px);
        if r < disc_deg + 2.0 * px {
            // Limb darkening (the sun's own, Eddington's grey: 0.4 + 0.6 mu), normalised to the disc's mean; the disc
            // keeps sky_detail's sun spread over this form's disc, brightened by what the lanes leave.
            let rr = r / disc_deg;
            let mu = sqrt(max(1.0 - rr * rr, 0.0));
            let limb = (0.4 + 0.6 * mu) / 0.8;
            let edge = 1.0 - smoothstep(disc_deg - px, disc_deg + px, r);
            let spread = 0.6 * (0.2667 / disc_deg) * (0.2667 / disc_deg);
            let disc = lux * spread / wreck_open_share(disc_deg, variant, t);
            light += disc * low_sun_lift(disc, floor_lum) * limb * edge * (1.0 - lanes.x);
        }
        // Beside the disc the lanes' dust glows by forward scattering (large grains: g 0.95, so a streak falls tenfold
        // from one degree to six). Over the disc it is nothing against the disc and is left out.
        let tau = select(0.001, 0.0005, variant == 2);
        light += beside * tau * lanes.y * sun_hg(c, 0.95) * smoothstep(disc_deg, disc_deg + 0.15, r);
    }
    // fp16 targets end at 65,504.
    return min(light, vec3<f32>(60000.0));
}

/// The debris ring (the halo road): the Lid's fallen plates and their dust, swept into an orbit round the world in its
/// equatorial plane, from 1.55 to 2.7 world radii out. Seen from the ground at the clock's latitude it is a broad arch
/// across the sky on the side of the celestial equator, its outer edge running a few degrees under the sun's daily path.
/// It is lit by the sun wherever the world's shadow does not fall on it: at dusk the whole arch glows, lit from below the
/// horizon; by night the shadow cuts a dark gap in it opposite the sun. Its dust throws light mostly far forward, so by
/// day the sky hides it but for the arc beside the sun, which glitters where plates turn their faces to it.
/// Radiance, cd/m2, before our own air. `pole` the celestial pole; `sun_dir` toward the sun; `lux` the sun's light above
/// the air (rgb); `time` seconds.
fn debris_ring(dir: vec3<f32>, sun_dir: vec3<f32>, pole: vec3<f32>, lux: vec3<f32>, time: f32) -> vec3<f32> {
    // In world radii: the eye on the surface, the world's centre one radius below it.
    let centre = vec3<f32>(0.0, -1.0, 0.0);
    let toward_plane = dot(dir, pole);
    if abs(toward_plane) < 1e-4 {
        return vec3<f32>(0.0);
    }
    let t = dot(centre, pole) / toward_plane;
    if t <= 0.0 {
        return vec3<f32>(0.0);
    }
    let hit = dir * t - centre;
    let radius = length(hit);
    let inner = 1.55;
    let outer = 2.7;
    if radius < inner || radius > outer {
        return vec3<f32>(0.0);
    }
    // The world's shadow: a cylinder of one radius behind it, away from the sun (the sun is far: its rays are parallel).
    let along_sun = dot(hit, sun_dir);
    let off_axis = length(hit - sun_dir * along_sun);
    let lit = 1.0 - (1.0 - smoothstep(0.97, 1.03, off_axis)) * step(along_sun, 0.0);
    // Its density: a broad band, full to near its outer edge, a soft gap three-fifths out and faint lanes where the
    // plates' orbits crowd and clear; no hard stripes.
    let u = (radius - inner) / (outer - inner);
    let body = smoothstep(0.0, 0.15, u) * (1.0 - smoothstep(0.9, 1.0, u));
    let lanes = 0.85 + 0.15 * sin(u * 29.0 + 1.3) * sin(u * 9.0 + 0.4);
    let gap = 1.0 - 0.55 * exp(-pow((u - 0.63) / 0.04, 2.0));
    let tau = 3.0e-4 * body * lanes * gap;
    // Dust and plates: most of the light far forward (grains and flakes, g 0.97), a tenth broadly (g 0.6).
    let cos_scatter = dot(dir, sun_dir);
    let phase = 0.9 * sun_hg(cos_scatter, 0.97) + 0.1 * sun_hg(cos_scatter, 0.6);
    let slant = max(abs(toward_plane), 0.05);
    var light = lux * tau * phase / slant * lit;
    // Plates turning their faces to the sun: a glint a few times the dust round it, seen only near the sun, where the
    // forward light is strong; each turns in some seconds.
    let e1 = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), pole) + vec3<f32>(0.0, 0.0, 1e-5));
    let e2 = cross(pole, e1);
    let around = atan2(dot(hit, e2), dot(hit, e1));
    // Cells about a pixel across (0.02 by 0.035 degrees seen from the ground), one in two hundred a plate.
    let cell = vec2<f32>(floor(around * 3000.0), floor(u * 600.0));
    let h = sun_hash2(cell + vec2<f32>(5.0, 11.0));
    if h > 0.995 {
        let spin = pow(0.5 + 0.5 * sin(time * (0.4 + 0.8 * sun_hash2(cell)) + h * 50.0), 16.0);
        light += lux * tau * 12.0 * sun_hg(cos_scatter, 0.97) / slant * spin * lit;
    }
    return light;
}
