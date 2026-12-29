// The broken star's pass (`pass/star.rs`; Sunscar, 25-26 Dec 2026; `TimeOfDay.sun_wreck` 4). Its body and the torn piece
// are dear and change over minutes, so they are drawn into a sheet of their own, one small tile a frame. Each frame lays
// the sheet on the sky with all that moves drawn live over it: the boiling core, the ring, the energy that streams off,
// the glare. That is after shading has drawn the sky and before the clouds, which so cover it, as the land does. Nothing
// here lights the land.

//!include "sky_star.wgsl"
//!include "fog_beyond.wgsl"

struct StarView {
    /// Camera-relative, jittered as the frame is (TAA resolves its edges).
    view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    /// Seconds.
    time: f32,
    sun_dir: vec3<f32>,
    /// The body's width on the sky, degrees.
    size_deg: f32,
    /// The light the air leaves the sun, its brightest channel 1.
    tint: vec3<f32>,
    /// The rocks' field from end to end, degrees.
    span_deg: f32,
    rocks: f32,
    bolts: f32,
    /// The sheet's size, texels.
    sheet: vec2<f32>,
    /// The exposure set by hand, and whether the eye's own (`metered`) stands in its place.
    exposure: f32,
    auto_exposure: f32,
    /// 0 a calm day's star .. 1 a storm's (`STAR_RAGE`).
    rage: f32,
    pad: f32,
}

struct VolumetricRange {
    a: vec4<f32>,
    b: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: StarView;
@group(0) @binding(1) var sheet_tex: texture_2d<f32>;
@group(0) @binding(2) var sheet_samp: sampler;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var env_cube: texture_cube<f32>;
@group(0) @binding(5) var env_samp: sampler;
@group(0) @binding(6) var volumetrics: texture_3d<f32>;
@group(0) @binding(7) var volumetric_samp: sampler;
@group(0) @binding(8) var<uniform> volumetric_range: VolumetricRange;
/// `[0]`: what the last frame's light was multiplied by.
@group(0) @binding(9) var<storage, read> metered: array<f32, 2>;
/// What streams off it (`fs_fire`).
@group(0) @binding(10) var fire_tex: texture_2d<f32>;

/// Half the fire's sheet and the star's quad, body radii, and the sheet's side, texels.
const REACH: f32 = 4.5;
/// Half the quad of a raging star: the ember air reaches past its fire, as far as a storm's tear lets the eye see.
const REACH_RAGE: f32 = 9.0;
const FIRE_SIDE: f32 = 512.0;
/// The sheet's middle and half its size, body radii: the body and the torn piece, no more.
const SHEET_AT: vec2<f32> = vec2<f32>(0.62, -0.22);
const SHEET_HALF: vec2<f32> = vec2<f32>(1.80, 1.26);

@vertex
fn vs_sheet(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(select(-1.0, 3.0, vid == 1u), select(-1.0, 3.0, vid == 2u), 0.0, 1.0);
}

@fragment
fn fs_sheet(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let p = SHEET_AT + (at.xy / view.sheet * 2.0 - 1.0) * vec2<f32>(1.0, -1.0) * SHEET_HALF;
    let s = star_ray(p, view.time / 60.0);
    // Each ray's light is held, or one hot texel whitens its neighbours and the edge crawls. Premultiplied.
    return vec4<f32>(min(s.light, vec3<f32>(9.0)), s.cover);
}

@fragment
fn fs_fire(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let p = (at.xy / FIRE_SIDE * 2.0 - 1.0) * vec2<f32>(1.0, -1.0) * REACH;
    // Past its reach there is nothing, and close in the body's own pixels draw it (`fs_main`).
    let r = length(p);
    if r > 4.4 || r < 0.94 {
        return vec4<f32>(0.0);
    }
    STAR_RAGE = clamp(view.rage, 0.0, 1.0);
    let fire = star_fire(p, view.time, star_reach_wide(), star_beat(view.time), star_day(), 0.0);
    return vec4<f32>(min(fire, vec3<f32>(9.0)), 1.0);
}

/// 0 a high sun .. 1 one near the horizon.
fn star_low() -> f32 {
    return 1.0 - smoothstep(0.03, 0.30, view.sun_dir.y);
}

fn star_day() -> f32 {
    return 0.85 * (1.0 - star_low());
}

/// The ring's half width, body radii.
fn star_reach_wide() -> f32 {
    return view.span_deg / max(view.size_deg, 0.1);
}

struct VOut {
    @builtin(position) clip: vec4<f32>,
    /// Body radii from its middle, x right, y up.
    @location(0) p: vec2<f32>,
    @location(1) ray: vec3<f32>,
    /// The sky's luminance beside it, cd/m2.
    @location(2) @interpolate(flat) sky: f32,
    /// That sky itself.
    @location(3) @interpolate(flat) plain: vec3<f32>,
    /// The core's beat.
    @location(4) @interpolate(flat) beat: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
    let corner = vec2<f32>(select(-1.0, 1.0, vid == 1u || vid > 3u), select(-1.0, 1.0, vid == 2u || vid == 3u || vid == 5u));
    let right = normalize(cross(view.sun_dir, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
    let up = cross(right, view.sun_dir);
    var out: VOut;
    out.p = corner * select(REACH, REACH_RAGE, view.rage > 0.0);
    // On the plane a unit away the body's radius is its half width's tangent.
    let unit = tan(radians(0.5 * view.size_deg));
    out.ray = view.sun_dir + (right * out.p.x + up * out.p.y) * unit;
    // A direction, not a point: at infinity whatever the projection's far plane.
    out.clip = view.view_proj * vec4<f32>(out.ray, 0.0);
    out.clip.z = 0.5 * out.clip.w;
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let left = textureSampleLevel(env_cube, env_samp, normalize(view.sun_dir - 0.40 * right + 0.08 * up), 2.0).rgb;
    let beside = textureSampleLevel(env_cube, env_samp, normalize(view.sun_dir + 0.40 * right + 0.08 * up), 2.0).rgb;
    out.sky = 0.5 * dot(left + beside, luma);
    out.plain = 0.5 * (left + beside);
    STAR_RAGE = clamp(view.rage, 0.0, 1.0);
    out.beat = star_beat(view.time);
    return out;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    // How wide a pixel is here, body radii.
    let px = max(length(vec4<f32>(dpdx(in.p), dpdy(in.p))) * 0.7071, 1e-5);
    let along_x = dpdx(in.p);
    let along_y = dpdy(in.p);
    // Reversed depth: 0 is the sky.
    if textureLoad(scene_depth, vec2<i32>(in.clip.xy), 0) > 0.0 {
        discard;
    }
    // The sheet over the pixel's own breadth: four taps, enough to four texels a pixel.
    // ponytail: no mips; a view that shows the body under some 80 pixels wide would want them.
    var s = vec4<f32>(0.0);
    let on_sheet = in.p - SHEET_AT;
    if abs(on_sheet.x) < SHEET_HALF.x && abs(on_sheet.y) < SHEET_HALF.y {
        for (var k = 0; k < 4; k = k + 1) {
            let q = on_sheet + along_x * (f32(k & 1) - 0.5) * 0.5 + along_y * (f32((k >> 1u) & 1) - 0.5) * 0.5;
            s += 0.25 * textureSampleLevel(sheet_tex, sheet_samp, q / SHEET_HALF * vec2<f32>(0.5, -0.5) + 0.5, 0.0);
        }
    }
    let low = star_low();
    // As bright to the eye at every hour, and always the brightest thing in its sky.
    let exposure = select(view.exposure, metered[0], view.auto_exposure > 0.5);
    let level = clamp(mix(STAR_LEVEL, STAR_LEVEL_RAGE, clamp(view.rage, 0.0, 1.0)) / max(exposure, 1e-9), 2.0 * in.sky, 34.0 * in.sky);
    STAR_RAGE = clamp(view.rage, 0.0, 1.0);
    // What streams off it comes from its own sheet, but where the body cuts it, its edge is drawn as fine as the screen.
    let r = length(in.p);
    var fire = vec3<f32>(0.0);
    if r > REACH {
        // Past its fire there is the air alone.
    } else if s.a > 0.003 || dot(in.p, in.p) < 1.10 {
        fire = star_fire(in.p, view.time, star_reach_wide(), in.beat, star_day(), s.a);
    } else {
        fire = textureSampleLevel(fire_tex, sheet_samp, in.p / REACH * vec2<f32>(0.5, -0.5) + 0.5, 0.0).rgb;
    }
    var lived = Star(vec3<f32>(0.0), 0.0);
    if r <= REACH {
        lived = star_live_over(in.p, Star(s.rgb, s.a), view.time, star_reach_wide(), i32(view.rocks), px, star_day(), in.beat, fire);
    }
    var light = min(lived.light, vec3<f32>(9.0));
    // A raging star's bolts are seen by day too.
    let bolts = max(low, 1.6 * STAR_RAGE);
    if view.bolts > 0.5 && bolts > 0.0 && dot(in.p, in.p) < 20.0 {
        light += vec3<f32>(1.0, 0.70, 0.42) * star_bolts(in.p, view.time, i32(view.bolts), px) * 0.12 * bolts * (1.0 - 0.8 * lived.cover);
    }
    // By day a calm one is white to the eye; a raging one burns in the colour it gives the land, and deeper (th2, 29 Dec:
    // lit gold all round it, its own body stood silver brown).
    light *= level * mix(mix(vec3<f32>(1.0), view.tint, 0.6 * low), pow(view.tint, vec3<f32>(1.4)), STAR_RAGE * (1.0 - low));
    // Some of the day's air stands before it: not all of the sky is hidden. By night no star shines through it.
    // A raging one burns through all of it.
    var cover = lived.cover * mix(mix(0.82, 0.95, low), 0.98, STAR_RAGE);
    // Low down the air lies thicker in front of it.
    let dir = normalize(in.ray);
    let air = mix(mix(0.55, 0.90, STAR_RAGE), 1.0, smoothstep(-0.02, 0.14, dir.y));
    light *= air;
    cover *= air;
    // A fog with a top (a valley's, a dust storm's, a whiteout) hides it as shading lets it hide the sky.
    if volumetric_range.a.x > 0.0 && volumetric_range.b.x > volumetric_range.a.w {
        let slices = f32(textureDimensions(volumetrics).z);
        let uv = in.clip.xy / vec2<f32>(textureDimensions(scene_depth));
        let through = textureSampleLevel(volumetrics, volumetric_samp, vec3<f32>(uv, 1.0 - 0.5 / slices), 0.0).a
            * exp(-fog_depth_beyond(dir, 1.0e6));
        // A raging one burns through dust as a coal, red for the way it comes.
        let burns = pow(max(through, 1e-6), mix(1.0, 0.38, STAR_RAGE));
        light *= burns * mix(vec3<f32>(1.0), vec3<f32>(1.0, 0.45, 0.20), 1.0 - smoothstep(0.0, 0.7, burns));
        cover *= burns;
    }
    // The air's own glare round the sun is brighter than this body: left whole it bleached it to a pale moon in a haze
    // (s10sun, 28 Dec). It is held back toward the sky beside it, most by the body, and not at all where the quad ends.
    // Round a raging one nearly all of it goes, or its flares are lost in white.
    let fades = 1.0 - smoothstep(mix(0.9, 1.4, STAR_RAGE), mix(4.4, 8.8, STAR_RAGE), r);
    let calm = mix(0.80, 0.94, STAR_RAGE) * mix(fades, fades * fades, STAR_RAGE) * (1.0 - cover);
    // And the air there is lit by its fire: a sullen ember sky, never a calm day's blue.
    light += in.plain * mix(vec3<f32>(1.0), vec3<f32>(0.92, 0.50, 0.32), STAR_RAGE) * calm;
    cover += calm;
    // The target holds no more than 65,504, and its sky is under this already.
    return vec4<f32>(min(light, vec3<f32>(40000.0)), cover);
}

/// The middle of its face, after the exposure.
const STAR_LEVEL: f32 = 0.95;
/// A raging one's: lower, so that its fire keeps its colour and only what is white-hot is white.
const STAR_LEVEL_RAGE: f32 = 0.62;
