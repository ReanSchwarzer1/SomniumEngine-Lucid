// Linear HDR sprites; texture alpha, depth, lifetime and colour are independent.
enable wgpu_binding_array;
//!if LOCAL_SHADOWS
enable wgpu_ray_query;
//!endif
//!include "plume.wgsl"
//!include "sky_star.wgsl"
struct ParticleView {
    view_proj: mat4x4<f32>,
    camera_right: vec3<f32>, _pad0: f32,
    camera_up: vec3<f32>, _pad1: f32,
    camera_pos: vec3<f32>, _pad2: f32,
}
// The sun as the global pool holds it (`DirectionalLight`, its first 448 bytes; a prefix binds the same buffer).
struct ParticleSun {
    direction: vec3<f32>, _pad0: f32,
    color: vec3<f32>, _pad1: f32,
    view_proj: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    shadow_map_size: f32,
    ibl_intensity: f32,
    _pad2: vec2<f32>,
    moon_direction: vec3<f32>,
    moon_intensity: f32,
    _eye: array<vec4<f32>, 3>,
    planet_direction: vec4<f32>,  // toward it, angular radius; w 0: none
    planet_light: vec4<f32>,      // its light on the ground, lux
    _planet_surface: vec4<f32>,
    planet_sun: vec4<f32>,        // y: the clouds' shadow is cast toward the planet
}
struct GpuParticle {
    position: vec3<f32>, size: f32,
    color: vec4<f32>,
    tip_tint: vec3<f32>, aspect: f32,
    uv_rect: vec4<f32>,
    rotation: f32, texture_index: i32, flags: u32, flutter: f32,
}
@group(0) @binding(0) var<uniform> pview: ParticleView;
@group(0) @binding(1) var<storage, read> particles: array<GpuParticle>;
@group(0) @binding(2) var sprite_sampler: sampler;
@group(1) @binding(4) var textures: binding_array<texture_2d<f32>>;
@group(1) @binding(6) var<storage, read> sun: ParticleSun;
// The scene's lamps as the global pool holds them (global_pool.wgsl; cluster.rs is the source of both).
struct SpriteLamp {
    at: vec3<f32>, range: f32,
    color: vec3<f32>, kind: u32,
    axis: vec3<f32>, cos_outer: f32,
    cos_inner: f32, radius: f32, _pad: vec2<f32>,
}
struct SpriteLampCell { first: u32, count: u32 }
struct SpriteLampGrid { width: u32, height: u32, slices: u32, tile: u32, near: f32, far: f32, mode: u32, lamps: u32 }
@group(1) @binding(7) var<storage, read> lamps: array<SpriteLamp>;
@group(1) @binding(8) var<storage, read> lamp_list: array<u32>;
@group(1) @binding(9) var<storage, read> lamp_cells: array<SpriteLampCell>;
@group(1) @binding(10) var<storage, read> lamp_grid: SpriteLampGrid;
// The light round a lit sprite (Sunscar, 27 Nov 2026): the sun's shadow cascades, the sky's light cube and the
// clouds' ground shadow, as the water and the rain bind them. `sky_on.x` is 0 until the renderer binds the real
// ones (the pass's own tests), and then the old fill holds.
@group(2) @binding(0) var shadow_atlas: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;
@group(2) @binding(2) var env_cube: texture_cube<f32>;
@group(2) @binding(3) var env_sampler: sampler;
@group(2) @binding(4) var cloud_shadow_tex: texture_2d<f32>;
@group(2) @binding(5) var<uniform> cloud_shadow_params: vec4<f32>;
@group(2) @binding(6) var<uniform> sky_on: vec4<f32>;
@group(2) @binding(8) var scene_depth: texture_depth_2d;
// The auto exposure's reading: [0] its multiplier, [1] the adapted EV100, a frame old.
@group(2) @binding(9) var<storage, read> metered: array<f32>;
//!if LOCAL_SHADOWS
// `SOMNIUM_SMOKE_ROOFED=1` (lane engine, 26 Dec 2026): smoke asks the scene itself for its sun and sky. Under the traced
// sun the cascades hold no opaque casters, and the sky's cube knows no roof: a hearth's smoke stood in a dark hall as a
// solid white beam, lit as in an open field.
@group(2) @binding(7) var smoke_accel: acceleration_structure;
fn way_open(origin: vec3<f32>, dir: vec3<f32>, reach: f32) -> f32 {
    var rq: ray_query;
    // 0x5: force opaque and stop at the first hit; mask 0x1: opaque casters, as the sun's own ray.
    rayQueryInitialize(&rq, smoke_accel, RayDesc(0x5u, 0x1u, 0.02, reach, origin, dir));
    rayQueryProceed(&rq);
    return select(0.0, 1.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
}
// How far over a fire something stops its smoke, m.
fn roof_over(origin: vec3<f32>) -> f32 {
    var rq: ray_query;
    // What hangs within a metre of the fire is a pot, a spit, a grate or the throat of its flue, never a roof: smoke goes round
    // it. Taken for a roof, a pot spread the smoke in a fan metres wide.
    rayQueryInitialize(&rq, smoke_accel, RayDesc(0x1u, 0x1u, 1.0, 30.0, origin, vec3<f32>(0.0, 1.0, 0.0)));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    return select(1.0e6, hit.t, hit.kind != RAY_QUERY_INTERSECTION_NONE);
}
//!endif
// `SOMNIUM_SMOKE_PLUME` (light_switches.rs; lane engine, 26 Dec 2026): a smoke drawn as one body (bit 10; plume.wgsl).
// Its record: `position` its origin, `size` half its width at birth, `colour` its albedo and optical depth, `tip_tint` its
// fire's candela, `aspect` 1 under a possible roof, `uv_rect` wind xz, rise, life; `rotation` its seed, `flutter` its
// clock, `texture_index` the segment.
const PLUME: u32 = 1024u;
const PLUME_SEGMENTS: f32 = 24.;
fn plume_of(p: GpuParticle, ceiling: f32) -> Plume {
    return Plume(p.position, p.size, p.uv_rect.xy, p.uv_rect.z, p.uv_rect.w, p.flutter, p.rotation, ceiling);
}
fn plume_vertex(p: GpuParticle, iid: u32, uv: vec2<f32>) -> Out {
    var ceiling = 1.0e6;
    //!if LOCAL_SHADOWS
    if p.aspect > .5 { ceiling = roof_over(p.position); }
    //!endif
    let plume = plume_of(p, ceiling);
    // Short lengths near the fire, where it bends most and is seen closest.
    let f = (f32(p.texture_index) + 1. - uv.y) / PLUME_SEGMENTS;
    let age = plume.life * f * (.35 + .65 * f);
    let side = uv.x * 2. - 1.;
    let here = plume_point(plume, age);
    let corner = plume_corner(plume, here, side, pview.camera_pos);
    var out: Out;
    out.world = corner.xyz;
    out.position = pview.view_proj * vec4(corner.xyz, 1.);
    out.view_dir = corner.xyz - pview.camera_pos;
    out.open = vec2(1.);
    //!if LOCAL_SHADOWS
    let lean = (corner.xyz - here.at) / max(here.wide * PLUME_REACH, .01);
    out.open.y = way_open(here.at, normalize(vec3(0., 1.2, 0.) + lean), 60.);
    if dot(sun.color, vec3(1.)) > 0. { out.open.x = way_open(here.at, normalize(sun.direction), 2000.); }
    //!endif
    out.colour = p.color; out.tip = p.tip_tint; out.flags = p.flags; out.texture_index = -1;
    out.plume = vec4(side * here.wide * PLUME_REACH, here.wide, age, corner.w);
    out.whose = vec2(f32(iid), ceiling);
    return out;
}
// What a room lets in of the sky, through its windows and doors.
const ROOM_SKY: f32 = 0.03;
// How much of the sun reaches a point: one tap of its cascade (smoke is soft; a 3x3 filter buys nothing here).
fn sun_seen(world: vec3<f32>, depth: f32) -> f32 {
    var c = 3u;
    if depth < sun.cascade_splits.x { c = 0u; } else if depth < sun.cascade_splits.y { c = 1u; } else if depth < sun.cascade_splits.z { c = 2u; }
    let clip = sun.view_proj[c] * vec4<f32>(world, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 || ndc.z < 0.0 { return 1.0; }
    let offsets = array<vec2<f32>, 4>(vec2(0.0, 0.0), vec2(0.5, 0.0), vec2(0.0, 0.5), vec2(0.5, 0.5));
    return textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv * 0.5 + offsets[c], ndc.z);
}
// `SOMNIUM_DAY_FLAMES` (light_switches.rs; lane engine, 25 Dec 2026): a sprite that gives light keeps this share of the
// sky's luminance as its gain, at most 800, never under 1. A flame is drawn at about 6 cd/m2, right for a night's
// exposure; a real one gives thousands, so by day a hearth indoors showed its smoke and no fire (town-rooms). 0: off.
const DAY_FLAMES: f32 = 0.0;
// `SOMNIUM_SMOKE_BY_FIRE` (light_switches.rs; lane engine, 26 Dec 2026): the planet's or the moon's own light reaches a
// lit sprite as the sun's does. The sky's light alone left every smoke black by night. Off: as before.
const SMOKE_BY_NIGHT: bool = false;
// `SOMNIUM_SOFT_PUFFS` (light_switches.rs; lane engine, 26 Dec 2026): a lit puff with no picture of its own (the falls' and
// brooks' spray, dust, mist) is torn by noise, fades where it meets rock or water and where the eye stands in it. As plain
// discs the spray stood by the brooks as white capsules and has been off since 12 Nov.
const SOFT_PUFFS: bool = false;
// The share of a beam that a puff scatters into the eye (Henyey-Greenstein, forward).
fn puff_phase(cosine: f32) -> f32 {
    let g = 0.5;
    let denom = 1. + g*g - 2.*g*cosine;
    return (1. - g*g) / (12.566371 * max(denom * sqrt(max(denom, 1e-6)), 1e-6));
}
const UV: array<vec2<f32>,6> = array<vec2<f32>,6>(vec2(0.,1.),vec2(1.,1.),vec2(1.,0.),vec2(0.,1.),vec2(1.,0.),vec2(0.,0.));
struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) tip: vec3<f32>,
    @location(3) @interpolate(flat) texture_index: i32,
    @location(4) @interpolate(flat) flags: u32,
    @location(5) local_uv: vec2<f32>,
    @location(6) @interpolate(flat) uv_rect: vec4<f32>,
    @location(7) @interpolate(flat) flutter: f32,
    @location(8) view_dir: vec3<f32>,
    @location(9) world: vec3<f32>,
    // How open the way is to the sun and to the sky, 0 to 1.
    @location(10) open: vec2<f32>,
    // A smoke of one body: metres across, half width, age, the eye's way through it; which one, and its ceiling.
    @location(11) plume: vec4<f32>,
    @location(12) @interpolate(flat) whose: vec2<f32>,
}
// A flame tongue's turbulence (bit 4).
// Of whole numbers, on integers: with sin() the card's compiler gave one lattice point two values, seen from its two cells,
// and every torn puff was hard squares (lane vfx's film k1, 29 Dec 2026).
fn flame_hash(p: vec2<f32>) -> f32 {
    let c = bitcast<vec2<u32>>(vec2<i32>(p));
    var h = c.x * 1664525u + c.y * 22695477u + 2654435761u;
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return f32((h ^ (h >> 16u)) >> 8u) / 16777216.0;
}
fn flame_noise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3. - 2. * f);
    return mix(mix(flame_hash(i), flame_hash(i + vec2(1., 0.)), u.x), mix(flame_hash(i + vec2(0., 1.)), flame_hash(i + vec2(1., 1.)), u.x), u.y);
}
// ── Sunscar's fire, 19 Nov 2026 (design/fire/FIRE.md) ─────────────────────────────────────────────────────────────
// A blackbody from 800 to 2,200 K in steps of 100 K (Planck through the CIE 1931 observer; the game's
// tools/fire/fire_book.py): its colour in linear Rec.709 at unit luminance, and its luminance's log2 in cd/m2.
const BB_RGB = array<vec3<f32>, 15>(vec3(4.8649, -0.0386, -0.0919), vec3(4.5980, 0.0410, -0.0942), vec3(4.3193, 0.1240, -0.0953), vec3(4.0502, 0.2039, -0.0944), vec3(3.7996, 0.2780, -0.0911), vec3(3.5704, 0.3456, -0.0854), vec3(3.3626, 0.4065, -0.0771), vec3(3.1751, 0.4612, -0.0663), vec3(3.0060, 0.5101, -0.0532), vec3(2.8535, 0.5539, -0.0379), vec3(2.7157, 0.5931, -0.0206), vec3(2.5909, 0.6283, -0.0016), vec3(2.4776, 0.6599, 0.0190), vec3(2.3745, 0.6883, 0.0410), vec3(2.2805, 0.7139, 0.0641));
const BB_LOG2_CD = array<f32, 15>(-6.9350, -2.3061, 1.4390, 4.5328, 7.1324, 9.3481, 11.2593, 12.9251, 14.3900, 15.6883, 16.8471, 17.8877, 18.8274, 19.6802, 20.4576);
// A candle's foot glows blue (CH and C2 near 431 and 516 nm): linear Rec.709 at unit luminance.
const BLUE_FOOT = vec3<f32>(0.53, 0.88, 3.53);
// The book's encoding (fire_book.py): R and a small book's B are log2(Y / peak) over 16 stops; motion +-12 px.
const BOOK_STOPS = 16.0;
const BOOK_MOTION_PX = 12.0;
// A flame's card is never drawn smaller than this, pixels tall: past it, it is a soft point of its own whole light.
const FAR_PX = 2.5;

fn blackbody_rgb(t: f32) -> vec3<f32> {
    let x = clamp((t - 800.) / 100., 0., 13.999);
    let i = u32(floor(x));
    return max(mix(BB_RGB[i], BB_RGB[i + 1u], fract(x)), vec3(0.));
}
fn blackbody_cd(t: f32) -> f32 {
    let x = clamp((t - 800.) / 100., 0., 13.999);
    let i = u32(floor(x));
    return exp2(mix(BB_LOG2_CD[i], BB_LOG2_CD[i + 1u], fract(x)));
}
// A fire's own light as an eye fixed on it sees it: when the camera exposes darker than FIRE_EYE_EV (the auto exposure's EV
// in use, [1]), the fire's own pixels are taken down by the difference; its light on the world is never changed. A night at
// EV -2 against EV 8 keeps a flame's core white, its edges yellow and orange and its tips red instead of one white blob.
// By day the other way: the books peak at 1,800 cd/m2 through one thin sheet, a wood fire's own is 5,000 to 20,000 through
// all of them, so against sunlit ground its flames were a smudge (s12). They may brighten by FIRE_DAY stops, no more.
const FIRE_EYE_EV: f32 = 8.0;
const FIRE_DAY: f32 = 2.6;
fn fire_eye() -> f32 { return exp2(min(metered[1] - FIRE_EYE_EV, FIRE_DAY)); }
// How far in front of what it meets this fragment is, along the eye's ray, as a 0..1 fade over `reach` metres.
fn soft_depth(in: Out, reach: f32) -> f32 {
    let far = length(in.view_dir);
    return saturate(far * (in.position.z / max(textureLoad(scene_depth, vec2<i32>(in.position.xy), 0), 1e-9) - 1.) / reach);
}
fn book_decode(code: f32) -> f32 {
    return select(0., exp2((code - 1.) * BOOK_STOPS), code > 1.5 / 255.);
}
fn book_texel(index: i32, frame: u32, band0: u32, cols: u32, cell: vec2<f32>, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let origin = vec2(f32(frame % cols), f32(frame / cols + band0)) * cell;
    return textureSampleLevel(textures[index], sprite_sampler, origin + clamp(uv, vec2(.002), vec2(.998)) * cell, lod);
}
// The coal bed's lumps: cells in space, not on a plane, so they keep their shape on a slope and on a log.
struct Coal { away: vec3<f32>, edge: f32, id: f32 } // from the lump's middle; to its neighbour, 0 in the gap
fn coal_hash(p: vec3<f32>) -> vec3<f32> {
    return fract(sin(vec3(dot(p, vec3(127.1, 311.7, 74.7)), dot(p, vec3(269.5, 183.3, 246.1)), dot(p, vec3(113.5, 271.9, 124.6)))) * 43758.5453);
}
fn coal_cells(p: vec3<f32>) -> Coal {
    let i = floor(p);
    var d1 = 8.0; var d2 = 8.0; var out = Coal(vec3(0.), 0., 0.);
    for (var n = 0; n < 27; n++) {
        let c = i + vec3(f32(n % 3), f32(n / 3 % 3), f32(n / 9)) - 1.;
        let h = coal_hash(c); let v = p - (c + 0.1 + 0.8 * h); let d = length(v);
        if d < d1 { d2 = d1; d1 = d; out.away = v; out.id = fract(h.x * 7. + h.y); } else if d < d2 { d2 = d; }
    }
    out.edge = d2 - d1;
    return out;
}
fn coal_noise(p: vec3<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3. - 2. * f);
    var sum = 0.;
    for (var n = 0; n < 8; n++) {
        let c = vec3(f32(n & 1), f32((n >> 1u) & 1), f32(n >> 2u));
        let w = mix(1. - u, u, c); sum += coal_hash(i + c).x * w.x * w.y * w.z;
    }
    return sum;
}

// ── The game's own sheets (bit 11; Sunscar, lane vfx, 28 Dec 2026): four free corners in the world and a pattern by its
// number in bits 12 to 14 (pass/particle.rs `Sheet`, `GpuParticle::sheet`). `position` and `tip_tint` are the old end's two
// corners, `uv_rect.xyz` and (`uv_rect.w`, `rotation`, `flutter`) the new end's; `size` and `aspect` are the pattern's own
// two numbers, `a` and `b`. Nothing but a game sends one.
const SHEET: u32 = 2048u;
struct Seen { rgb: vec3<f32>, a: f32, covers: f32 }
// A billow's or a thread's roughness, about 0 to 1: slopes at a lattice's points, four sizes, each turned against the last.
fn billow(p: vec2<f32>) -> f32 {
    var q = p; var n = .5; var gain = .62;
    for (var o = 0; o < 4; o++) { n += gain * slope_noise(q); gain *= .55; q = mat2x2(1.66, 1.2, -1.2, 1.66) * q + 5.3; }
    return n;
}
// The lamps on a sprite (Sunscar, lane vfx, 28 Dec 2026): every lit sheet takes them, and a lit puff that asks with bit 15.
// Nothing but a game sends either, so every other picture is as before. Without them ice by a fire at night was black.
// A lamp behind a wall is not shaded here; the lists are cut to a lamp's range.
const LAMPS: u32 = 32768u;
const MOST_LAMPS: u32 = 8u;
struct Lamplight { light: vec3<f32>, way: vec3<f32> } // lux of a face turned to it; the way to it
fn lamps_here(in: Out) -> SpriteLampCell {
    if lamp_grid.lamps == 0u { return SpriteLampCell(0u, 0u); }
    let depth = dot(in.view_dir, cross(pview.camera_up, pview.camera_right));
    let slice = select(0u, min(u32(f32(lamp_grid.slices) * log(max(depth, lamp_grid.near) / lamp_grid.near) / log(lamp_grid.far / lamp_grid.near)),
        lamp_grid.slices - 1u), depth > lamp_grid.near);
    let tile = min(vec2<u32>(in.position.xy) / lamp_grid.tile, vec2(lamp_grid.width, lamp_grid.height) - 1u);
    let cell = lamp_cells[tile.x + tile.y * lamp_grid.width + slice * lamp_grid.width * lamp_grid.height];
    return SpriteLampCell(cell.first, min(cell.count, MOST_LAMPS));
}
fn lamplight(which: u32, world: vec3<f32>) -> Lamplight {
    let l = lamps[lamp_list[which]];
    let off = l.at - world; let far = length(off); let way = off / max(far, 1e-4);
    // Area lamps carry their own light on surfaces; a sprite leaves them out, as the fog does.
    if l.kind > 1u || far >= l.range { return Lamplight(vec3(0.), way); }
    let r = far / l.range; let fade = saturate(1. - r * r * r * r);
    // Held finite near the flame itself: an effect's own lamp stands among its sprites.
    var falls = fade * fade / max(far * far, max(l.radius * l.radius, .04));
    if l.kind == 1u { falls *= smoothstep(l.cos_outer, l.cos_inner, dot(-way, normalize(l.axis))); }
    return Lamplight(l.color * falls, way);
}
// How the scene lights a solid scrap or a bare blade: the sun by its shadows and the clouds, the sky and the land round it.
// `gloss` 0 to 1 is how much of it is a mirror's.
fn sheet_light(in: Out, albedo: vec3<f32>, gloss: f32) -> vec3<f32> {
    let v = normalize(in.view_dir); let l = normalize(sun.direction);
    var n = normalize(cross(dpdx(in.view_dir), dpdy(in.view_dir)) + vec3(0., 1e-12, 0.));
    if dot(n, v) > 0. { n = -n; }
    var seen = 1.;
    if sky_on.x > .5 {
        seen = sun_seen(in.world, length(in.view_dir)) * in.open.x;
        if cloud_shadow_params.w > 0. {
            seen *= textureSampleLevel(cloud_shadow_tex, env_sampler, (in.world.xz - cloud_shadow_params.xy) / max(cloud_shadow_params.z, 1.) * .5 + .5, 0.).r;
        }
    }
    let r = reflect(v, n);
    // A scrap is thin: light comes through it too.
    var light = albedo * sun.color * (seen * (.75 * max(dot(n, l), 0.) + .25 * max(-dot(n, l), 0.)) * .3183099 * (1. - gloss));
    light += sun.color * (gloss * seen * .9 * pow(max(dot(r, l), 0.), 90.));
    if sky_on.x > .5 {
        let open = mix(ROOM_SKY, 1., in.open.y) * sun.ibl_intensity;
        let round = mix(textureSampleLevel(env_cube, env_sampler, vec3(0., -1., 0.), 6.).rgb, textureSampleLevel(env_cube, env_sampler, vec3(0., 1., 0.), 6.).rgb, .5 + .5 * n.y);
        light += (albedo * round * (1. - gloss) + textureSampleLevel(env_cube, env_sampler, r, 3.).rgb * gloss) * open;
    } else { light += albedo * sun.color * (.08 * sun.ibl_intensity); }
    let near = lamps_here(in);
    for (var i = 0u; i < near.count; i++) {
        let lamp = lamplight(near.first + i, in.world); let faces = dot(n, lamp.way);
        light += lamp.light * (albedo * ((.75 * max(faces, 0.) + .25 * max(-faces, 0.)) * .3183099 * (1. - gloss))
            + gloss * .9 * pow(max(dot(r, lamp.way), 0.), 90.));
    }
    return light;
}
fn sheet(in: Out) -> Fragment {
    let kind = (in.flags >> 12u) & 7u; let lit = (in.flags & 8u) != 0u;
    let a = in.plume.x; let b = in.plume.y; let u = in.local_uv.x; let v = in.local_uv.y;
    let q = in.local_uv * 2. - 1.; let r = length(q); let far = length(in.view_dir);
    var s = Seen(in.colour.rgb, 0., 1.);
    if kind == 0u {
        // A ribbon: soft across, `a` of its strength left at its old end.
        s.a = pow(max(1. - abs(q.y), 0.), max(b, .1)) * mix(a, 1., u) * soft_depth(in, .05);
    } else if kind == 1u {
        // A blade's blur: threads along its way where the edge caught light, most at the tip, `a` of it left at its old end.
        let threads = .55 + .45 * flame_noise(vec2(v * in.plume.w * 90., 7.)) + .3 * (flame_noise(vec2(v * in.plume.w * 260., 3.)) - .5);
        s.a = mix(a, 1., u) * smoothstep(0., .6, v) * (1. - smoothstep(.97, 1., v)) * threads * soft_depth(in, .03);
        if lit { s.rgb = sheet_light(in, in.colour.rgb, b); }
    } else if kind == 2u {
        // A ring, broken along its way; with `a` 0 a soft disc.
        let across = (r - a) / max(b, .01);
        let broken = select(1., .35 + 1.3 * saturate(billow(q / max(r, .01) * 1.7 + a * 1.3) - .2), a > 0.);
        s.a = exp(-across * across) * broken * saturate((1. - r) * 6.) * soft_depth(in, .02);
    } else if kind == 3u {
        // A ward: what one sees of it is its rim, uneven and moving, and where it was struck; its middle stays clear.
        let turn = q / max(r, .01);
        let round = billow(turn * 1.4 + vec2(a * .21, -a * .13));
        let rim = exp(-pow((r - .95) / .012, 2.)) * smoothstep(.35, 1., round) + .1 * pow(min(r / .95, 1.), 12.) * round * step(r, .95);
        let ridge = 1. - abs(billow(q * 1.9 + vec2(a * .16, a * -.11)) - .5) * 9.;
        let threads = (.002 + .07 * exp(-b * 6.) * exp(-pow((r - b * 2.4) / .3, 2.))) * pow(saturate(ridge), 3.) * step(r, .95);
        let front = (r - b * 3.2) / .035;
        let struck = .3 * exp(-front * front) * exp(-b * 9.) * (.3 + round) + .5 * exp(-r * r * 40.) * exp(-b * 22.);
        s.a = (rim + threads + struck * step(r, .97)) * soft_depth(in, .08);
    } else if kind == 4u {
        // A billow of burning gas: thick and hottest within, thin and cooler toward its torn edge; the light of a black
        // body at its heat, so its colours are a flame's own.
        let at = q + .55 * vec2(slope_noise(q * 1.3 + b * 7.3), slope_noise(q * 1.3 - b * 5.1 + 9.));
        let n = billow(at * 1.55 + vec2(b * 3.7, -b * 9.1));
        let thick = saturate((1. - r * r) * 1.35 + (n - .5) * 1.5 - in.colour.z);
        // Its edge is always cooler than its middle: one cooled under 1,000 K had a rim brighter than itself, pink by day.
        let kelvin = mix(min(1120., a - 150.), a, smoothstep(.05, 1., thick * (.35 + .8 * saturate(n))));
        s.rgb = blackbody_rgb(kelvin) * (in.colour.x * blackbody_cd(kelvin) / blackbody_cd(a));
        s.a = in.colour.w * smoothstep(0., .3, thick) * smoothstep(1., .8, r) * soft_depth(in, .25 * in.plume.z);
        // Thin gas hides nothing behind it: by day a flame has no dark rim.
        s.covers = in.colour.y * smoothstep(0., .6, thick);
    } else if kind == 6u {
        // An aura, the broken star's own (sky_star.wgsl, `star_live`): veils that leave the thing, stretch, thin out and are
        // lost in the air, over a glare that breathes. `a` its clock, `b` how hard it streams (0 to 1). The thing's radius is
        // a third of the card's half.
        let p = q * 3.; let rr = length(p); let ray = p / max(rr, 1e-3);
        let beat = .6 * star_noise(vec3(a * 2.6, 3., 1.)) + .4 * star_noise(vec3(a * 6.1, 9., 4.));
        let up = max(rr - .85, 0.); let climb = log(max(rr, .3)) * 1.7;
        let drift = vec3(star_noise(vec3(ray * 1.7, climb - a * .9)), star_noise(vec3(ray * 1.7 + 5., climb - a * 1.1)), 0.);
        let veil = star_ridge(vec3(ray * 2.8 + .45 * drift.xy, climb - a * .8), 5);
        let gust = .62 + .8 * star_noise(vec3(ray * 1.5 + .3 * drift.xy, climb * .6 - a * .6));
        let left = .85 * exp(-up / .12) + (.35 + .75 * b) * exp(-up / (.28 + .5 * b));
        let share = saturate(1.9 * veil - .5) * saturate(gust) * left * mix(.10, 1., smoothstep(.55, 1.05, rr)) * (1. + .5 * beat);
        // White fire at its foot, then its own colour, then what is left of that colour as it goes out.
        let own = in.colour.rgb / max(max(in.colour.r, in.colour.g), max(in.colour.b, 1e-6));
        let hue = mix(mix(mix(own, sqrt(own), .45), own, smoothstep(0., .25, up)), own * own, smoothstep(.35, 1.6, up));
        let glare = (.10 * exp(-up / .10) + .08 * exp(-up / .30) + .04 * exp(-up / .8)) * (1. + .3 * beat);
        let fade = 1. - smoothstep(1.7, 2.95, rr);
        s.rgb = max(in.colour.r, max(in.colour.g, in.colour.b)) * (hue * share + own * glare * (.4 + .6 * b)) * fade;
        s.a = soft_depth(in, .06);
        // Where it is thick it hides what is behind it, or a sunlit wall would wash it out.
        s.covers = saturate(share * 1.1) * fade * .7;
    } else {
        // A chip: a solid scrap with split ends, cut sharp at a pixel.
        let ends = 1. - abs(q.x) - a * .5 * flame_noise(vec2(v * 7. + b * 13., a * 9.));
        let side = 1. - abs(q.y) - a * .35 * flame_noise(vec2(u * 5. + a * 7., b * 5.));
        let d = min(ends, side); let w = max(fwidth(d), 1e-4);
        s.a = saturate(d / w + .5);
        if lit { s.rgb = sheet_light(in, in.colour.rgb * (.75 + .5 * flame_noise(vec2(u * 3., v * 23. + a * 9.))), b); }
    }
    // Bit 16, magic: as strong to the eye at every exposure. A fire is held to FIRE_DAY, or noon would swell a camp fire.
    var eye = select(fire_eye(), exp2(metered[1] - FIRE_EYE_EV), (in.flags & 65536u) != 0u);
    if kind == 3u && sky_on.x > .5 {
        // By day a ward's rim glints at twice the sky's own light, or nobody would see it stand before a sunlit wall.
        let sky = .5 * (textureSampleLevel(env_cube, env_sampler, vec3(0., 1., 0.), 6.).rgb + textureSampleLevel(env_cube, env_sampler, vec3(0., -1., 0.), 6.).rgb) * sun.ibl_intensity;
        let grey = vec3(.2126, .7152, .0722);
        eye = max(eye, 2. * dot(sky, grey) / max(dot(s.rgb, grey), 1e-3) * saturate(dot(s.rgb, grey) / 200.));
    }
    if !lit { s.rgb *= eye; }
    // What stands before the eye itself does not fill the picture.
    s.a *= smoothstep(.1, .4, far);
    if kind != 4u { s.a = saturate(s.a * in.colour.a); }
    var out: Fragment;
    out.colour = vec4(max(s.rgb, vec3(0.)) * s.a, select(s.a * s.covers, 0., (in.flags & 1u) != 0u));
    out.reactive = vec4(saturate(s.a), 0., 0., 0.);
    return out;
}

// One pixel's angle, radians: the view-projection's second row is as long as the projection's own.
fn pixel_angle() -> f32 {
    let row = vec3(pview.view_proj[0].y, pview.view_proj[1].y, pview.view_proj[2].y);
    return 2. / max(length(row) * f32(textureDimensions(scene_depth).y), 1.);
}

@vertex fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> Out {
    let p = particles[iid]; let uv = UV[vid];
    if (p.flags & PLUME) != 0u { return plume_vertex(p, iid, uv); }
    var out: Out;
    var corner: vec3<f32>;
    out.flutter = p.flutter;
    if (p.flags & 32u) != 0u {
        // A flame's card (bit 5): it stands on its bed, turns to face the eye about the vertical, and as the eye rises
        // over the fire tilts toward it, up to 40 degrees, where the book's 40-degree view takes over; its top leans
        // with the wind.
        let w = p.size; let h = p.size * p.aspect; let bed_v = p.tip_tint.x;
        let to_eye = pview.camera_pos - p.position;
        let flat_len = length(to_eye.xz);
        var f = vec3(0., 0., 1.);
        if flat_len > 1.0e-4 { f = vec3(to_eye.x, 0., to_eye.z) / flat_len; }
        let has_down = p.tip_tint.z > .5;
        let tilt = select(0., clamp(atan2(to_eye.y, max(flat_len, 1.0e-4)), 0., .6981317), has_down);
        let right = vec3(f.z, 0., -f.x);
        let up = cos(tilt) * vec3(0., 1., 0.) - sin(tilt) * f;
        // A card smaller than FAR_PX pixels grows about its light's centre to that size, its light spread over the
        // larger card (the fragment's far blob), so a far lamp is a steady point of its own light, never a sprite
        // that falls between pixels and blinks under FSR (photoreal's glints draw only the 256 nearest lamps).
        let centre_y = .35 * h * bed_v;
        let seen = h / max((pview.view_proj * vec4(p.position + up * centre_y, 1.)).w * pixel_angle(), 1.0e-6);
        let grow = max(1., FAR_PX / max(seen, 1.0e-4));
        let x = (uv.x - .5) * w * grow;
        let y = centre_y + ((bed_v - uv.y) * h - centre_y) * grow;
        let rise = clamp(y / max(h * bed_v, 1.0e-4), 0., 1.);
        corner = p.position + right * x + up * y + vec3(p.color.z, 0., p.color.w) * rise * rise;
        out.flutter = tilt / .6981317;
        out.plume = vec4(p.rotation, p.flutter, grow, 0.);
    } else if (p.flags & 64u) != 0u {
        // A bed of coals (bit 6) lies on whatever stands there, the mound and the logs' feet: a square facing the eye,
        // wide enough for the whole of it, whose fragments find the surface behind them (`fs_main`).
        corner = p.position + (pview.camera_right * (uv.x - .5) + pview.camera_up * (.5 - uv.y)) * p.size * 1.5;
    } else if (p.flags & SHEET) != 0u {
        // A sheet of the game's own (bit 11), between its four corners.
        let last = vec3(p.uv_rect.w, p.rotation, p.flutter);
        corner = mix(mix(p.position, p.tip_tint, uv.y), mix(p.uv_rect.xyz, last, uv.y), uv.x);
        out.plume = vec4(p.size, p.aspect, length(p.uv_rect.xyz - p.position), length(p.tip_tint - p.position));
    } else if (p.flags & 128u) != 0u {
        // A spark (bit 7): the streak it draws in its shutter, from where it was to where it is, as wide as it is.
        let travel = p.uv_rect.xyz * p.uv_rect.w;
        let to_eye = normalize(pview.camera_pos - p.position);
        var along = travel;
        if length(along) < p.size * .25 { along = pview.camera_up * p.size * .25; }
        let side = normalize(cross(along, to_eye)) * p.size * .5;
        let dir = normalize(along);
        corner = p.position - along * uv.y + dir * p.size * .5 * (1. - 2. * uv.y) + side * (uv.x * 2. - 1.);
    } else {
        let xy = vec2((uv.x - .5) * p.size, (.5 - uv.y) * p.size * p.aspect);
        let c = cos(p.rotation); let s = sin(p.rotation);
        let offset = vec2(c*xy.x-s*xy.y,s*xy.x+c*xy.y);
        var right = pview.camera_right; var up = pview.camera_up;
        if (p.flags & 2u) != 0u {
            let horizontal = vec3(right.x, 0., right.z);
            right = horizontal / max(length(horizontal),0.00001);
            if length(horizontal) < 0.00001 { right = vec3(1.,0.,0.); }
            up = vec3(0.,1.,0.);
        }
        corner = p.position + right*offset.x + up*offset.y;
        out.plume = vec4(p.rotation, p.size, 0., 0.);
    }
    out.position = pview.view_proj * vec4(corner,1.);
    if (p.flags & 32u) != 0u {
        // Seen from above, the flames of the near half of the bed stand in front of the card: it is tested as if so much
        // nearer, or the bed's floor hides them and the fire hangs on the far rim.
        out.position.z *= out.position.w / max(out.position.w - .25 * p.size * out.flutter, .01);
    }
    if (p.flags & 64u) != 0u {
        // Its own depth for the fragment, then nearer than anything it may lie on, or the logs would hide it.
        out.plume = vec4(out.position.z, p.position - pview.camera_pos);
        out.flutter = p.size;
        out.position.z *= out.position.w / max(out.position.w - p.size, out.position.w * .2);
    }
    out.view_dir = corner - pview.camera_pos;
    out.world = corner;
    out.open = vec2(1.);
    //!if LOCAL_SHADOWS
    if (p.flags & 8u) != 0u {
        // Four rays to a puff, one a corner, so what is open fades across it.
        let side = select((corner - p.position) / max(p.size, .01), vec3(0.), (p.flags & SHEET) != 0u);
        out.open.y = way_open(p.position, normalize(vec3(0., 1.2, 0.) + side), 60.);
        if dot(sun.color, vec3(1.)) > 0. {
            out.open.x = way_open(mix(p.position, corner, .5), normalize(sun.direction), 2000.);
        }
    }
    //!endif
    out.uv = p.uv_rect.xy + uv*p.uv_rect.zw;
    out.local_uv = uv; out.colour = p.color; out.tip = p.tip_tint;
    out.uv_rect = p.uv_rect;
    if (p.flags & SHEET) != 0u { out.tip = vec3(1.); out.uv_rect = vec4(0.); out.flutter = 0.; }
    out.texture_index = p.texture_index; out.flags = p.flags;
    return out;
}
struct Fragment {
    @location(0) colour: vec4<f32>,
    @location(1) reactive: vec4<f32>,
}
@fragment fn fs_main(in: Out) -> Fragment {
    var out: Fragment;
    // Derivatives first, in uniform control flow: a book's level of detail.
    let duv_x = dpdx(in.local_uv);
    let duv_y = dpdy(in.local_uv);
    if (in.flags & 32u) != 0u && in.texture_index >= 0 {
        // A flame's card from its simulated book (bit 5): frame A carried forward along its motion and frame B back,
        // blended; luminance from R, colour from the temperature in G through a blackbody, at the book's peak
        // luminance scaled to its lamp; the 40-degree band blended in as the eye rises; faded where it meets the
        // pan or the wick.
        let frames = max(u32(in.tip.y + .5), 1u);
        let down0 = u32(in.tip.z + .5);
        let cols = max(u32(in.uv_rect.z + .5), 1u);
        let rows = max(u32(in.uv_rect.w + .5), 1u);
        let fa = u32(in.uv_rect.x + .5) % frames;
        let fb = (fa + 1u) % frames;
        let t = in.uv_rect.y;
        let dims = vec2<f32>(textureDimensions(textures[in.texture_index]));
        let cell = vec2(1. / f32(cols), 1. / f32(rows + down0));
        let frame_px = dims * cell;
        let footprint = max(length(duv_x * frame_px), length(duv_y * frame_px));
        let small = (in.flags & 512u) != 0u;
        // An open fire's book is read a little soft (its finest curls showed as fuzz), a candle's sharp.
        let lod = max(log2(max(footprint, 1.0e-4)), 0.) + select(.8, 0., small);
        let down = clamp(in.flutter, 0., 1.) * select(0., 1., down0 > 0u);
        var y = 0.; var yt = 0.; var blue = 0.;
        for (var band = 0u; band < 2u; band++) {
            let share = select(1. - down, down, band == 1u);
            if share <= .001 { continue; }
            let band0 = select(0u, down0, band == 1u);
            var mv = vec2(0.);
            if !small {
                let m = book_texel(in.texture_index, fa, band0, cols, cell, in.local_uv, lod);
                mv = (m.ba - .5) * 2. * BOOK_MOTION_PX / frame_px;
            }
            let a = book_texel(in.texture_index, fa, band0, cols, cell, in.local_uv - mv * t, lod);
            let b = book_texel(in.texture_index, fb, band0, cols, cell, in.local_uv + mv * (1. - t), lod);
            let ya = book_decode(a.r) * (1. - t); let yb = book_decode(b.r) * t;
            y += (ya + yb) * share;
            yt += (ya * (800. + 1400. * a.g) + yb * (800. + 1400. * b.g)) * share;
            if small && in.local_uv.y > .4 { blue += (book_decode(a.b) * (1. - t) + book_decode(b.b) * t) * share; }
        }
        if small {
            // The books keep the blue as a plain block over the wick: a real foot is a cup, narrowing to it.
            let cup = mix(.26, .07, smoothstep(.84, .99, in.local_uv.y));
            blue *= 1. - smoothstep(cup - .07, cup + .02, abs(in.local_uv.x - .5));
        }
        let temperature = yt / max(y, 1.0e-12);
        if !small {
            // Folds: the brighter than its surroundings (three mips up) the brighter still, the darker the darker. A real
            // flame is thin sheets, bright along their folds with clear gaps between tongues; the simulation is a soft cloud.
            let band0 = select(0u, down0, down > .5);
            let round = book_decode(book_texel(in.texture_index, fa, band0, cols, cell, in.local_uv, lod + 3.).r);
            y *= .5 * clamp(pow(y / max(round, 1.0e-7), 1.5), 0., 4.);
        }
        var gain = in.colour.x * clamp(in.colour.y, 0., 1.) * fire_eye()
            * soft_depth(in, .06);
        if (in.flags & 256u) != 0u {
            // No bed under it (bit 8: in the air, or on a man's clothes): the book's straight foot over its coals would
            // hang there as a cut edge. It gathers out of nothing over its lowest fifth, later at its sides, unevenly.
            let side = (in.local_uv.x - .5) * 2.;
            let high = (in.tip.x - in.local_uv.y) / max(in.tip.x, .01);
            let rag = flame_noise(vec2(in.local_uv.x * 9., in.uv_rect.x * .7 + in.uv_rect.y * .7)) - .5;
            gain *= smoothstep(0., .22, high - .45 * side * side + .12 * rag);
        }
        var rgb = (y * blackbody_rgb(temperature) + blue * BLUE_FOOT) * gain;
        // Far (bit 5 grown, `plume.z`): the card's whole light, its mean over its peak (`plume.x`) at this frame's power
        // (`plume.y`), as a soft blob over the grown card, so a point's light is the flame's at any distance.
        let grow = in.plume.z;
        if grow > 1.001 {
            let c = vec2(.5, in.tip.x * .65);
            let q = (in.local_uv - c) / .18;
            let blob = exp(-.5 * dot(q, q)) / .2036;
            let far = in.plume.x * in.plume.y / (grow * grow) * blob;
            rgb = mix(rgb, far * blackbody_rgb(select(1750., 1800., small)) * gain, smoothstep(1., 2., grow));
            y = mix(y, far, smoothstep(1., 2., grow));
        }
        out.colour = vec4(max(rgb, vec3(0.)), 0.);
        // Fast-moving light: as reactive as it is bright, so FSR does not smear a tongue's last place.
        out.reactive = vec4(clamp(log2(max(y, 1.0e-6)) / 8. + 1., 0., 1.) * clamp(in.colour.y, 0., 1.), 0., 0., 0.);
        return out;
    }
    if (in.flags & 64u) != 0u {
        // A bed of coals (bit 6): what stands in it, taken from the scene's depth, turned to embers, char and ash. On the
        // mound lumps of charcoal, lit in their gaps, under a film of ash; on the logs over it a crazed black char that
        // glows only at their feet and ends raggedly where the flame no longer reaches them.
        let hot = in.colour.x; let fade = clamp(in.colour.y, 0., 1.); let seed = in.colour.z; let clock = in.colour.w;
        let px = vec2<i32>(in.position.xy);
        // The eye's ray to the plane one metre off, even across the picture; all from the eye, for a place in the world is
        // only good to 2 mm this far out.
        let ray = in.view_dir * in.position.w;
        let hit = ray * (in.plume.x / max(textureLoad(scene_depth, px, 0), 1e-9));
        // The surface's slope from the nearer neighbour on each axis, or a log's edge would tilt the coals beside it.
        let dx = dpdx(ray); let dy = dpdy(ray);
        let right = (ray + dx) * (in.plume.x / max(textureLoad(scene_depth, px + vec2(1, 0), 0), 1e-9)) - hit;
        let left = hit - (ray - dx) * (in.plume.x / max(textureLoad(scene_depth, px - vec2(1, 0), 0), 1e-9));
        let below = (ray + dy) * (in.plume.x / max(textureLoad(scene_depth, px + vec2(0, 1), 0), 1e-9)) - hit;
        let above = hit - (ray - dy) * (in.plume.x / max(textureLoad(scene_depth, px - vec2(0, 1), 0), 1e-9));
        var normal = normalize(cross(select(above, below, dot(below, below) < dot(above, above)),
            select(left, right, dot(right, right) < dot(left, left))) + vec3(0., 1e-9, 0.));
        if dot(normal, hit) > 0. { normal = -normal; }
        let at = hit - in.plume.yzw;
        let reach = in.flutter * .5;
        let radius = length(at.xz) / reach;
        let high = at.y / reach;
        let place = at + seed * vec3(3.1, 1.7, 2.3);
        let grain = coal_noise(place / .004);
        let crumb = coal_noise(place / .011);
        let broad = coal_noise(place / .05);
        let rag = crumb * .6 + broad * .4;
        let on_log = smoothstep(.08, .16, high);
        // A log scorches over a hand's breadth before it is char. Below the coals only what faces up is bed: not the bowl.
        let coverage = (1. - smoothstep(0., mix(.1, .45, on_log), radius - .93 - .14 * rag + .43 * on_log))
            * (1. - smoothstep(0., .4, high - 1.2 - .5 * rag)) * smoothstep(-.6, -.5, high)
            * max(smoothstep(.15, .35, normal.y), smoothstep(-.03, .03, high));
        // Lumps of 3.5 cm, their edges broken; the char on a log cracks finer.
        let lump = coal_cells(place / .035 + (vec3(broad, crumb, grain) - .5) * vec3(.7, .5, .3));
        let whole = smoothstep(0., .32, lump.edge);
        // Each lump is round: its sides turn away from its middle, its gaps are deep.
        let side = lump.away - normal * dot(lump.away, normal);
        let turned = normalize(normal + side * (1.5 - .6 * on_log) + (vec3(crumb, grain, broad) - .5) * .5);
        // Ash: a dull grey powder, crumbled, on what faces up, thick toward the rim where the fire has been.
        let ash = smoothstep(.45, .66, .4 * broad + .35 * crumb + .25 * grain + .22 * smoothstep(.3, 1., radius) - .06)
            * smoothstep(.2, .75, turned.y) * (1. - .75 * on_log);
        // The middle glows in patches, most where lumps touch; the rim is dying.
        let draught = 1. - smoothstep(.35, 1.15, radius + .8 * (coal_noise(place / .09) - .5));
        let patchy = smoothstep(.4, .8, .45 * crumb + .45 * lump.id + .3 * draught);
        let breath = 1. + .05 * sin(clock * .45 * 6.2831853 + lump.id * 6.2831853) + .03 * sin(clock * 1.7 + lump.id * 40.);
        let glow = draught * mix(1., patchy, .35 + .65 * whole) * (.55 + .45 * grain) * (1. - .75 * ash) * (1. - smoothstep(.04, .3, high));
        let temperature = mix(760., hot + 90., glow) * breath;
        var rgb = blackbody_rgb(temperature) * (.9 * glow * blackbody_cd(temperature) * fade * fire_eye());
        let albedo = mix(vec3(.036, .033, .031) * (.7 + .6 * grain), vec3(.175, .172, .17) * (.65 + .7 * crumb), ash);
        let to_flame = normalize(vec3(0., reach * .7, 0.) - at);
        var light = vec3(1., .5, .17) * (900. * fade * fire_eye() * (.15 + .85 * max(dot(turned, to_flame), 0.)) * (1. - .5 * min(radius, 1.)));
        if sky_on.x > 0.5 {
            let up = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb;
            var sun_in = 1.;
            var sky_in = 1.;
            //!if LOCAL_SHADOWS
            // Under a roof the coals take the room's light, as the smoke does: they lay in a dark hearth as a white-blue
            // lump. Three ways at a slant, for one straight up goes out by the flue.
            let from_coals = pview.camera_pos + hit + vec3(0., .05, 0.);
            sun_in = way_open(from_coals, normalize(sun.direction), 2000.);
            sky_in = mix(ROOM_SKY, 1., (way_open(from_coals, vec3(.766, .643, 0.), 60.) + way_open(from_coals, vec3(-.383, .643, .663), 60.)
                + way_open(from_coals, vec3(-.383, .643, -.663), 60.)) / 3.);
            //!endif
            light += sun.color * (max(dot(turned, normalize(sun.direction)), 0.) * sun_seen(pview.camera_pos + hit, length(hit)) * sun_in)
                + up * (3.14159265 * sun.ibl_intensity * (.5 + .5 * turned.y) * sky_in);
        }
        rgb += albedo * light * (.3183099 * mix(.25, 1., whole));
        out.colour = vec4(rgb * coverage, coverage);
        out.reactive = vec4(coverage, 0., 0., 0.);
        return out;
    }
    if (in.flags & SHEET) != 0u { return sheet(in); }
    var sprite = vec4(1.);
    // Lit and a flame at once (bits 3 and 4): the smoke of a fire, a torn puff whose `uv_rect` holds the light its own
    // fire throws on it (somnium_core particle.rs), in cd/m2 for a white puff.
    let by_fire = (in.flags & 24u) == 24u;
    // One body of smoke: its coverage, what it scatters of the sun, how much of the sky it shows.
    let is_plume = (in.flags & PLUME) != 0u;
    let veil = SOFT_PUFFS && (in.flags & 152u) == 8u && !is_plume && in.texture_index < 0;
    var body = vec3(1.);
    if is_plume {
        let p = particles[u32(in.whose.x)];
        let plume = plume_of(p, in.whose.y);
        body = plume_light(plume, plume_way(plume, in.plume.z), in.plume.x / in.plume.y, in.plume.z, in.world, in.plume.w,
            in.colour.a, pview.camera_pos, normalize(sun.direction));
        // Soft where it meets a wall or the ground, and where the eye stands in it (reversed Z).
        let far = length(in.view_dir);
        let wall = far * in.position.z / max(textureLoad(scene_depth, vec2<i32>(in.position.xy), 0), 1e-9);
        sprite.a = body.x * saturate((wall - far) / (in.plume.y * .7)) * saturate(far / (in.plume.y + .3) - .3);
    } else if (in.flags & 128u) != 0u {
        // A spark's streak (bit 7): soft across, brightest at its head, fading toward its tail.
        let across = 1. - abs(in.local_uv.x * 2. - 1.);
        sprite.a = across * across * mix(1., .35, in.local_uv.y) * soft_depth(in, .1);
    } else if in.texture_index >= 0 {
        // Bend the textured silhouette, with zero displacement at the wick.
        // Sampling is clamped to this atlas cell, never its neighbour.
        let height = 1. - in.local_uv.y;
        let uv = vec2(select(in.local_uv.x, 1. - in.local_uv.x, (in.flags & 4u) != 0u), in.local_uv.y);
        let warped = uv - vec2(in.flutter * height * height, 0.);
        let sample_uv = in.uv_rect.xy + clamp(warped, vec2(.001), vec2(.999)) * in.uv_rect.zw;
        sprite = textureSampleLevel(textures[in.texture_index],sprite_sampler,sample_uv,0.);
        if any(warped < vec2(0.)) || any(warped > vec2(1.)) { sprite.a = 0.; }
        // Shared standalone asset textures are RGBA8 UNORM; colour input is sRGB.
        sprite = vec4(pow(max(sprite.rgb,vec3(0.)),vec3(2.2)),sprite.a);
    } else if (in.flags & 16u) != 0u && !by_fire {
        // A flame's tongue (bit 4; Sunscar, 13 Nov 2026): round at its base, drawn to a point at its tip, bent by its
        // flutter with the base pinned as a textured flame's is, torn by turbulence that rises through it, its tip
        // licking up and down, white-yellow along its axis low down and orange-red at its edges. `uv_rect` carries
        // the tongue's seed and age (somnium_core particle.rs), so no two tongues burn alike.
        let seed = in.uv_rect.x;
        let age = in.uv_rect.y;
        let h = 1. - in.local_uv.y;
        let n1 = flame_noise(vec2(in.local_uv.x * 3. + seed * 7.1, h * 2.5 - age * 3.2));
        let n2 = flame_noise(vec2(in.local_uv.x * 7. - seed * 3.3, h * 5. - age * 5.7));
        let x = in.local_uv.x - .5 - in.flutter * h * h - ((n1 - .5) * .24 + (n2 - .5) * .1) * h;
        let tip = .74 + .24 * flame_noise(vec2(seed * 11. + 3., age * 4.5));
        let hh = h / tip;
        let half = .46 * sqrt(clamp(hh * 3.5, 0., 1.)) * pow(clamp((1. - hh) / .72, 0., 1.), .85) * (.8 + .4 * n1);
        // Torn at the top: the noise eats the tongue from its tip down, so it ends in wisps that break away.
        let tear = smoothstep(.3, .62, n1 * .6 + n2 * .4 + (1. - hh) * .55);
        let edge = (1. - smoothstep(half * .35, half + .001, abs(x))) * step(hh, 1.) * tear;
        let core = (1. - smoothstep(0., half * .55 + .001, abs(x))) * (1. - smoothstep(.15, .75, hh));
        let hot = mix(vec3(1., .5, .26), vec3(1.45, 1.4, 1.55), core);
        sprite = vec4(hot * (.75 + .5 * n2), edge);
    } else if by_fire || veil {
        // A puff of smoke, torn by three sizes of noise and never the disc it is drawn on; no two alike (`uv_rect.w`).
        // A veil's seed is its own turn, which its spin moves on: it changes shape as it hangs.
        let seed = select(in.uv_rect.w * 17.3, in.plume.x * 6., veil) + 40.;
        let at = in.local_uv - .5;
        let q = at * vec2(1., -1.);
        var n = .55 * flame_noise(q * 3. + vec2(seed, -seed)) + .3 * flame_noise(q * 7. + vec2(-seed, seed * 1.7))
            + .15 * flame_noise(q * 15. + vec2(seed * 2.1, seed));
        if veil {
            // Rounder: slopes at the lattice's points, not heights, whose cells showed as squares in thin mist.
            n = .5 + .62 * slope_noise(q * 2.3 + vec2(seed, -seed)) + .4 * slope_noise(q * mat2x2(3.7, 2.9, -2.9, 3.7) + vec2(-seed, seed * 1.7))
                + .24 * slope_noise(q * mat2x2(3.1, 9.2, -9.2, 3.1) + seed);
        }
        let inside = max(1. - 4. * dot(at, at), 0.);
        sprite.a = inside * smoothstep(.36, select(.72, 1., veil), n + .22 * inside);
        if veil { sprite.a *= soft_depth(in, .4 * in.plume.y) * saturate(length(in.view_dir) / (.7 * in.plume.y + .3) - .3); }
    } else {
        sprite.a = 1. - smoothstep(.2,.5,distance(in.local_uv,vec2(.5)));
    }
    let alpha = clamp(select(in.colour.a, 1., is_plume) * sprite.a,0.,1.);
    let tint = select(mix(vec3(1.),in.tip,smoothstep(.12,.72,1.-in.local_uv.y)), vec3(1.), by_fire || is_plume);
    var rgb = max(in.colour.rgb * tint * sprite.rgb,vec3(0.)) * alpha;
    if (in.flags & 128u) != 0u {
        // A spark is the fire's own light too, at its own luminance.
        rgb *= fire_eye();
    } else if DAY_FLAMES > 0.0 && (in.flags & 9u) == 1u && sky_on.x > 0.5 {
        let up = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb;
        let down = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, -1.0, 0.0), 6.0).rgb;
        let sky = dot(0.5 * (up + down), vec3<f32>(0.2126, 0.7152, 0.0722)) * sun.ibl_intensity;
        // A flame drawn brighter already (`SOMNIUM_LAMP_FLAMES`) takes that much less.
        let peak = max(in.colour.r, max(in.colour.g, in.colour.b));
        rgb *= clamp(sky * DAY_FLAMES / max(peak / 6.0, 1.0), 1.0, 800.0);
    }
    // Lit (bit 3: smoke, dust, mist): the colour is an albedo, lit by the sun through a forward-scattering phase
    // and by the sky's fill (the engine's 0.08 cd/m2 per lux of sun, scaled as the IBL is), so a column of
    // chimney smoke reads in the scene's own light at any exposure (Sunscar, 6 Nov 2026).
    if (in.flags & 8u) != 0u {
        let v = normalize(in.view_dir);
        let l = normalize(sun.direction);
        let phase = select(puff_phase(dot(v, l)), body.y, is_plume);
        var own_fire = select(vec3<f32>(0.0), in.uv_rect.rgb, by_fire);
        if is_plume {
            // Its fire below it, as a fire has a size.
            let p = particles[u32(in.whose.x)];
            let off = in.world - p.position;
            own_fire = in.tip / (12.566371 * (dot(off, off) + 12. * p.size * p.size));
        }
        if (in.flags & LAMPS) != 0u && !is_plume {
            let near = lamps_here(in);
            for (var i = 0u; i < near.count; i++) {
                let lamp = lamplight(near.first + i, in.world);
                // Light goes round and round in a thick white dust before it leaves, and dies in soot at once.
                own_fire += lamp.light * (puff_phase(dot(v, lamp.way)) + .3 * rgb);
            }
        }
        if sky_on.x > 0.5 {
            // The sun where the cascades and the clouds let it through; the sky and the land all round as the fill
            // (a scattering puff sees the whole sphere; the cube scaled as the surfaces' IBL is). So spray at a low
            // sun no longer glows in a shaded lane, and smoke at night is lit by the night sky, not black.
            let world = in.world;
            var seen = sun_seen(world, length(in.view_dir)) * in.open.x;
            var clouds = 1.0;
            if cloud_shadow_params.w > 0.0 {
                let cuv = (world.xz - cloud_shadow_params.xy) / max(cloud_shadow_params.z, 1.0) * 0.5 + 0.5;
                clouds = textureSampleLevel(cloud_shadow_tex, env_sampler, cuv, 0.0).r;
                seen *= clouds;
            }
            var by_night = vec3<f32>(0.0);
            if SMOKE_BY_NIGHT {
                // The two lights of the night as shading.wgsl gives them to the ground.
                let toward = normalize(sun.moon_direction + vec3<f32>(0.0, 1e-6, 0.0));
                if sun.planet_direction.w > 0.0 {
                    by_night = sun.planet_light.rgb * select(1.0, clouds, sun.planet_sun.y > 0.5);
                } else {
                    let dark = saturate(1.0 - dot(sun.color, vec3<f32>(0.2126, 0.7152, 0.0722)) / 10.0);
                    by_night = vec3<f32>(0.55, 0.72, 1.0) * sun.moon_intensity * dark;
                }
                by_night *= puff_phase(dot(v, toward));
            }
            let up = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb;
            let down = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, -1.0, 0.0), 6.0).rgb;
            let sky_open = mix(ROOM_SKY, 1.0, in.open.y);
            rgb *= sun.color * (phase * seen) + (0.5 * (up + down) * sun.ibl_intensity + by_night) * sky_open * body.z + own_fire;
        } else {
            rgb *= sun.color * phase + sun.color * (0.08 * sun.ibl_intensity) + own_fire;
        }
    }
    out.colour = vec4(rgb,select(alpha,0.,(in.flags & 1u) != 0u));
    // Texture alpha and scene depth decide actual visible coverage. Empty sprite
    // corners leave static history intact, including for additive flame sprites.
    // As strong as the sprite is (AMD's guidance: the alpha it is composited with), not all-or-nothing: a ground-mist
    // disc at 5% marked its whole six metres fully reactive, and under it FSR showed each raw jittered frame, so the
    // trunks shimmered and thin leaves blinked in and out (18 Oct 2026). TAA never read this, which is why it held.
    out.reactive = vec4(alpha,0.,0.,0.);
    return out;
}
