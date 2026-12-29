//!include "spot_cookie.wgsl"
// MORROWIND-C: composition is declared here rather than assembled by a
// `format!` of `include_str!` calls at this pass's construction site. The
// resolver (`somnium_shader`) emits each module once, in this order, and
// hoists every `enable` above everything.
//!include "atmosphere.wgsl"
//!include "froxel_depth.wgsl"
//!if LOCAL_SHADOWS
enable wgpu_ray_query;
/// `SOMNIUM_FOG_TRACED=1` only (pass/volumetric.rs): the scene's TLAS, for `fog_traced_visibility`.
@group(0) @binding(17) var fog_accel: acceleration_structure;
//!endif

// Somnium Engine — Froxel volumetrics: aerial perspective + fog (24U, 25I).
//
// Concatenated after atmosphere.wgsl, whose density, extinction, phase and LUT
// helpers this reuses — the point being that the sky, the environment cubemap
// and this all integrate the *same* atmosphere, so they cannot disagree about
// what the air is made of.
//
// ## What this is
//
// A 3-D table indexed by (screen x, screen y, distance from camera). Each texel
// holds the light scattered *into* the view ray between the camera and that
// distance, plus how much of the original surface radiance survives the trip.
// Shading then needs one texture fetch per pixel to apply both:
//
//     colour = colour * transmittance + inscattering
//
// ## Why one volume for two features
//
// **25I aerial perspective** and **24U volumetric fog** are the same integral.
// They differ only in what is scattering — the atmosphere's Rayleigh and Mie
// terms, or a fog medium the artist places — and in whether the sun's
// contribution at each step is shadow-tested. Building them as one march means
// distant hills desaturate and a light shaft crosses the valley by the same
// code, and there is no second place for the medium to be defined.
//
// ## References
//
// - `bevy_pbr/src/atmosphere/aerial_view_lut.wgsl` — the 3-D LUT layout, the
//   log-space storage, and the analytic per-segment integration.
// - `bevy_pbr/src/volumetric_fog/volumetric_fog.wgsl` — shadow-sampled
//   in-scattering for shafts, and the Henyey-Greenstein asymmetry parameter.

// Mirror of `shadow/mod.rs::GpuDirectionalLight` (320 bytes), which
// `shading.wgsl` also declares. This is a separate pipeline with its own
// module, so it needs its own declaration — the layout is what must agree, and
// the Rust struct is the single source both mirror. Only the cascade matrices,
// splits and atlas size are read here.
struct DirectionalLight {
    direction: vec3<f32>,
    _pad0: f32,
    color: vec3<f32>,
    _pad1: f32,
    view_proj: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    shadow_map_size: f32,
    ibl_intensity: f32,
    sun_angular_radius: f32,
    _pad2_z: f32,
    moon_direction: vec3<f32>,
    moon_intensity: f32,
}

struct VolumetricParams {
    inv_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    camera_pos: vec3<f32>,
    /// Distance the volume spans. Beyond it, the last slice is held.
    max_distance: f32,
    sun_direction: vec3<f32>,
    /// Fog extinction per metre. 0 disables the fog medium entirely, leaving
    /// pure atmospheric aerial perspective.
    fog_density: f32,
    sun_illuminance: vec3<f32>,
    /// Henyey-Greenstein asymmetry. 0 is isotropic; positive scatters forward,
    /// which is what makes a shaft brighten as you look toward the sun.
    fog_asymmetry: f32,
    /// Height in metres over which fog density falls to 1/e. 0 = uniform.
    fog_height_falloff: f32,
    /// World height the fog density is measured at.
    fog_base_height: f32,
    /// Non-zero shadow-tests each step, which is what draws light shafts.
    shafts_enabled: u32,
    /// Visibility contrast of shadowed in-scatter. 0 disables the shadow
    /// modulation and 1 applies the full shadow-map visibility.
    shaft_intensity: f32,
    /// Phase 24U temporal reprojection.
    prev_view_proj: mat4x4<f32>,
    /// Zero on the first frame or after a resize, where the history describes
    /// a different volume.
    history_valid: f32,
    /// Per-frame offset of the sample position within each step.
    jitter: f32,
    frame: u32,
    grain_enabled: u32,
    /// How far the sun's shadow map also hides skylight from the fog, 0..1.
    fog_sky_occlusion: f32,
    /// Scale on the sky light the fog scatters (1 as the sky gives it), apart from the sun's and the lamps'.
    fog_skylight: f32,
    /// World height where the fog stops, softly over `fog_top_softness` metres; at or under `fog_base_height`, none.
    fog_top_height: f32,
    fog_top_softness: f32,
    /// 1 when the clouds' sky-light capture (`cloud_sky_tex`) holds a marched deck: the sky light the air and the fog
    /// scatter then comes through it. 0 leaves the clear sky's (the multiscatter LUT) as it was.
    cloud_sky: f32,
    /// 1: `sun_illuminance` is the sun above the air (a running day clock): the multiscatter table is read for a set
    /// sun as its light falls (`sample_multiscatter_twilight`).
    above_air: f32,
    /// The aerosols' factor (`atmosphere_aerosol`, set from it at the top of `main`).
    aerosol: f32,
    _cloud_pad2: f32,
    /// The planet over the horizon: toward it, w 1 by night (the clouds' shadow field is then cast toward it); its
    /// light above the air (rgb, lux), w 1 when there is one.
    planet_direction: vec4<f32>,
    planet_light: vec4<f32>,
    /// What the fog scatters of the light it meets, by colour (rgb): white is water, ochre is dust. The sky's light
    /// comes to it through more of the same air than the sun's, so it takes the colour twice.
    fog_tint: vec4<f32>,
    /// Sheets of thicker and thinner air on the wind: how far the wind has carried them (xyz, metres), and how deep
    /// they are (w, 0..1; 0 is even fog, and costs nothing).
    fog_drift: vec4<f32>,
}

@group(0) @binding(0) var<uniform> vol: VolumetricParams;
@group(0) @binding(1) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(2) var multiscatter_lut: texture_2d<f32>;
@group(0) @binding(3) var lut_sampler: sampler;
@group(0) @binding(4) var volume_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var<storage, read> vol_light: DirectionalLight;
@group(0) @binding(6) var vol_shadow_atlas: texture_depth_2d;
/// Phase 24U: the previous frame's volume, for temporal reprojection.
@group(0) @binding(7) var vol_history: texture_3d<f32>;
@group(0) @binding(8) var vol_history_sampler: sampler;
@group(0) @binding(9) var grain_masks: texture_2d_array<f32>;

// TOWN-FOG: the clustered local lights, as `global_pool.wgsl` declares them
// (the Rust `cluster.rs` structs are the single source both mirror), so
// street lamps and lanterns scatter in the fog instead of only the sun.
struct VolLocalLight {
    position_ws: vec3<f32>,
    range: f32,
    color: vec3<f32>,
    light_type: u32,
    direction_ws: vec3<f32>,
    spot_cos_outer: f32,
    spot_cos_inner: f32,
    radius: f32,
    _pad1: f32,
    _pad2: f32,
}
struct VolClusterOffset {
    offset: u32,
    count: u32,
}
struct VolClusterParams {
    grid_width: u32,
    grid_height: u32,
    num_slices: u32,
    tile_size: u32,
    near: f32,
    far: f32,
    shading_mode: u32,
    num_local_lights: u32,
}
@group(0) @binding(10) var<storage, read> vol_lights: array<VolLocalLight>;
@group(0) @binding(11) var<storage, read> vol_light_indices: array<u32>;
@group(0) @binding(12) var<storage, read> vol_cluster_offsets: array<VolClusterOffset>;
@group(0) @binding(13) var<storage, read> vol_cluster: VolClusterParams;

// The clouds (Sunscar, 6 Nov 2026). The fog was lit by the full sun and the clear sky's blue whatever the deck did,
// while the ground under it had the clouds' shadow and their grey sky light: under an overcast every hill past a
// kilometre wore a bright blue veil the land under it could not have, and read cobalt.
/// The clouds' capture of the sky (clouds.wgsl `cloud_env`): in-scattered light and transmittance per direction.
@group(0) @binding(14) var cloud_sky_tex: texture_cube<f32>;
/// The world-XZ field of how much sun reaches the ground through the deck (clouds.wgsl `cloud_shadow`), last frame's.
@group(0) @binding(15) var cloud_shadow_tex: texture_2d<f32>;
/// `[centre_x, centre_z, extent_metres, strength]`; strength 0: no clouds, the field is not read.
@group(0) @binding(16) var<uniform> cloud_shadow_params: vec4<f32>;

/// How much sun reaches this air through the deck. Past the field's edge its edge holds: the volume reaches ~1 km,
/// well inside the field, so this only guards a short field (shading's `cloud_shadow_at` fades to the field's mean).
fn cloud_sun_at(p: vec3<f32>) -> f32 {
    if cloud_shadow_params.w <= 0.0 {
        return 1.0;
    }
    let local = clamp((p.xz - cloud_shadow_params.xy) / max(cloud_shadow_params.z, 1.0), vec2<f32>(-1.0), vec2<f32>(1.0));
    return clamp(textureSampleLevel(cloud_shadow_tex, lut_sampler, local * 0.5 + 0.5, 0.0).r, 0.0, 1.0);
}

/// The sky light through the deck, as (mean transmittance, mean in-scatter) over the upper hemisphere: the zenith and
/// rings at 50 and 15 degrees, a solid-angle-even enough spread for a light that only sets a tint and a level.
fn cloud_sky_mean() -> vec4<f32> {
    var t = 0.0;
    var s = vec3<f32>(0.0);
    let c0 = textureSampleLevel(cloud_sky_tex, lut_sampler, vec3<f32>(0.0, 1.0, 0.0), 0.0);
    t += c0.a;
    s += c0.rgb;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let a = f32(i) * 0.7853982;
        let el = select(0.2617994, 0.8726646, i % 2u == 0u);
        let d = vec3<f32>(cos(a) * cos(el), sin(el), sin(a) * cos(el));
        let c = textureSampleLevel(cloud_sky_tex, lut_sampler, d, 0.0);
        t += c.a;
        s += c.rgb;
    }
    return vec4<f32>(s / 9.0, clamp(t / 9.0, 0.0, 1.0));
}

/// Lights read per froxel step; the cluster list is already culled to the cell.
const VOL_MAX_LOCAL: u32 = 12u;
/// Artistic gain on local-light scattering. Physically 1; the height-falloff
/// medium is a bulk average, and the damp air round a lamp in a sea fog is what
/// the eye reads, so the halos are lifted until they read at street distance.
const VOL_LOCAL_GAIN: f32 = 3.0;
/// A light that reaches this far (metres) is lightning, not a lamp: it takes no lamp's gain, and the rain between dims it.
/// With the lamps' gain and nothing between, one flash made a night's whole sky an even grey day (th2, 29 Dec 2026).
const VOL_SKY_LIGHT: f32 = 5000.0;
const VOL_SKY_LIGHT_THROUGH: f32 = 1200.0;

/// In-scattered radiance per unit fog density from the local lights of the
/// cluster containing `world_pos`, seen along `ray_dir`.
fn local_inscatter(world_pos: vec3<f32>, ray_dir: vec3<f32>, uv: vec2<f32>, view_depth: f32) -> vec3<f32> {
    if vol_cluster.num_local_lights == 0u {
        return vec3<f32>(0.0);
    }
    let grid = vec2<f32>(f32(vol_cluster.grid_width), f32(vol_cluster.grid_height));
    let tile = min(vec2<u32>(uv * grid), vec2<u32>(vol_cluster.grid_width - 1u, vol_cluster.grid_height - 1u));
    var slice = 0u;
    if view_depth >= vol_cluster.far {
        slice = vol_cluster.num_slices - 1u;
    } else if view_depth > vol_cluster.near {
        slice = min(u32(f32(vol_cluster.num_slices) * log(view_depth / vol_cluster.near)
            / log(vol_cluster.far / vol_cluster.near)), vol_cluster.num_slices - 1u);
    }
    let cell = vol_cluster_offsets[tile.x + tile.y * vol_cluster.grid_width
        + slice * vol_cluster.grid_width * vol_cluster.grid_height];
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < min(cell.count, VOL_MAX_LOCAL); i = i + 1u) {
        let l = vol_lights[vol_light_indices[cell.offset + i]];
        if l.light_type > 1u {
            continue; // area lights: their surfaces carry them; the fog skips them
        }
        let to_l = l.position_ws - world_pos;
        let dist = length(to_l);
        if dist >= l.range {
            continue;
        }
        // Inverse square with the same smooth cut as surface shading, held
        // finite inside the bulb's own glow so the halo has no hot pinpoint.
        let r = dist / l.range;
        let fade = saturate(1.0 - r * r * r * r);
        let d = max(dist, 0.35);
        var atten = fade * fade / (d * d);
        if l.light_type == 0u && l.range >= VOL_SKY_LIGHT {
            atten *= exp(-dist / VOL_SKY_LIGHT_THROUGH) / VOL_LOCAL_GAIN;
        }
        let dir = to_l / max(dist, 1e-4);
        if l.light_type == 1u {
            atten *= spot_shape(l.direction_ws, -dir, l.spot_cos_outer, l.spot_cos_inner, l._pad2);
        }
        sum += l.color * atten * hg_phase(dot(ray_dir, dir), vol.fog_asymmetry);
    }
    return sum * VOL_LOCAL_GAIN;
}

/// Steps taken per slice. Each slice integrates its own segment, so total step
/// count is this times the slice count.
const VOL_STEPS_PER_SLICE: u32 = 2u;
/// Guards the analytic integration's division when a medium barely absorbs.
const VOL_MIN_EXTINCTION: f32 = 1e-7;

/// Henyey-Greenstein phase function — how much light scatters toward `cos_theta`.
///
/// The atmosphere's Mie term already uses this shape; a fog medium wants it too,
/// with an artist-facing asymmetry so a shaft can be tuned to bloom toward the
/// sun without changing the density.
fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * 3.14159265 * max(denom * sqrt(max(denom, 1e-6)), 1e-6));
}

/// Hard, single-tap sun visibility for one point in the volume.
///
/// Deliberately **not** the PCSS path `shading.wgsl` uses. That one exists to
/// make a surface's shadow edge look right — blocker search, Vogel filtering,
/// cascade blending — and costs 40 taps. A froxel needs a yes/no answer at a
/// tenth of the screen's resolution, and the volume's own filtering smooths the
/// result. Copying the surface path here would be both slower and wrong.
fn volume_sun_visibility(world_pos: vec3<f32>, view_depth: f32) -> f32 {
    var cascade = 3u;
    if view_depth < vol_light.cascade_splits.x { cascade = 0u; }
    else if view_depth < vol_light.cascade_splits.y { cascade = 1u; }
    else if view_depth < vol_light.cascade_splits.z { cascade = 2u; }

    let clip = vol_light.view_proj[cascade] * vec4<f32>(world_pos, 1.0);
    if clip.w <= 0.0 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))
        || ndc.z < 0.0 || ndc.z > 1.0
    {
        return 1.0;
    }

    let offsets = array<vec2<f32>, 4>(
        vec2(0.0, 0.0), vec2(0.5, 0.0), vec2(0.0, 0.5), vec2(0.5, 0.5),
    );
    let atlas = uv * 0.5 + offsets[cascade];
    let texel = vec2<i32>(atlas * vol_light.shadow_map_size);
    let stored = textureLoad(vol_shadow_atlas, texel, 0);
    // Air has no surface to bias against, so a plain epsilon is enough.
    return select(1.0, 0.0, stored < ndc.z - 0.0015);
}

/// `SOMNIUM_FOG_TRACED=1` (light_switches.rs, 4 Dec 2026). Under the traced sun the cascades hold no opaque casters
/// (renderer.rs, `rays_shade_opaque`), so `volume_sun_visibility` saw none and the air in a hall was lit as if it stood
/// in open sun. Within cascade 2's reach one opaque-only ray toward the sun answers for them; the leaves stay the
/// cascades'. One answer per sample is enough: the jitter and the history blend below smooth it as they smooth the
/// atlas tap. Without the define, 1.
fn fog_traced_visibility(world_pos: vec3<f32>, view_depth: f32) -> f32 {
    //!if LOCAL_SHADOWS
    if FOG_SUN_TRACED && (FOG_TRACED_FAR || view_depth < vol_light.cascade_splits.z) {
        var rq: ray_query;
        // 0x5: force opaque and stop at the first hit; mask 0x1: opaque casters (raytrace.rs), as the sun's own ray.
        rayQueryInitialize(&rq, fog_accel, RayDesc(0x5u, 0x1u, 0.05, 4000.0, world_pos, normalize(vol_light.direction)));
        rayQueryProceed(&rq);
        if rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE {
            return 0.0;
        }
    }
    //!endif
    return 1.0;
}

/// `SOMNIUM_FOG_TRACED=1`: the TLAS is bound for it or for FOG_SKY_TRACED; each answers only to its own switch.
const FOG_SUN_TRACED: bool = false;
/// `SOMNIUM_FOG_TRACED_FAR=1` (sunscar-engine 4 Dec 2026, the film sheet's finding 6): the sun's ray above asks for every
/// fog sample, not only within cascade 2's split (46.4 m of a 1,200 m volume). Past it the cascades hold only cut-outs and
/// small casters (to 100 m) and nothing at all beyond, so a building threw no shaft there. At most 48 x 27 x 64 x 2 rays a
/// frame. The switch sets FOG_SUN_TRACED too.
const FOG_TRACED_FAR: bool = false;
/// `SOMNIUM_FOG_SKY_TRACED=1` (light_switches.rs, 4 Dec 2026, B5). The air's sky light (Rayleigh and Mie times the
/// multiscatter LUT) took no visibility at all, and the fog's took the sun's shadow as a stand-in: in a hall whose
/// walls were truly dark (B1) ten metres of air under an open sky's light was as bright as the walls, a blue-grey
/// veil. Within cascade 2's reach both take one cosine ray up instead (`fog_sky_visibility`); the jitter and the
/// history blend smooth it as they smooth the rest.
const FOG_SKY_TRACED: bool = false;

/// Whether one cosine-weighted ray about +Y from the sample escapes (300 m, opaque casters, as GI's sky ray). Without
/// the TLAS, `fallback`.
fn fog_sky_visibility(world_pos: vec3<f32>, fallback: f32, seed: u32) -> f32 {
    var seen = fallback;
    //!if LOCAL_SHADOWS
    var h = seed * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    let u1 = f32(h & 0xffffu) / 65536.0;
    let u2 = f32(h >> 16u) / 65536.0;
    let r = sqrt(u1);
    let phi = 6.28318530718 * u2;
    let d = vec3<f32>(r * cos(phi), sqrt(max(1.0 - u1, 0.0)), r * sin(phi));
    var rq: ray_query;
    rayQueryInitialize(&rq, fog_accel, RayDesc(0x5u, 0x1u, 0.05, 300.0, world_pos, d));
    rayQueryProceed(&rq);
    seen = select(0.0, 1.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
    //!endif
    return seen;
}

/// Fog density at a world height, with an exponential falloff so it pools in
/// valleys rather than filling the sky.
fn fog_density_at(world_y: f32) -> f32 {
    if vol.fog_density <= 0.0 {
        return 0.0;
    }
    if vol.fog_height_falloff <= 0.0 {
        return vol.fog_density;
    }
    let h = max(world_y - vol.fog_base_height, 0.0);
    var d = vol.fog_density * exp(-h / vol.fog_height_falloff);
    // Valley fog: a flat top, the ridges standing clear above it.
    if vol.fog_top_height > vol.fog_base_height {
        d *= 1.0 - smoothstep(vol.fog_top_height, vol.fog_top_height + vol.fog_top_softness, world_y);
    }
    return d;
}

fn sheet_hash(c: vec3<f32>) -> f32 {
    let k = vec3<u32>(vec3<i32>(c));
    var h = k.x * 1664525u + k.y * 22695477u + k.z * 1103515245u;
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return f32((h ^ (h >> 16u)) >> 8u) / 16777216.0;
}

fn sheet_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let e = vec2<f32>(0.0, 1.0);
    return mix(mix(mix(sheet_hash(i), sheet_hash(i + e.yxx), u.x), mix(sheet_hash(i + e.xyx), sheet_hash(i + e.yyx), u.x), u.y),
               mix(mix(sheet_hash(i + e.xxy), sheet_hash(i + e.yxy), u.x), mix(sheet_hash(i + e.xyy), sheet_hash(i + e.yyy), u.x), u.y), u.z);
}

/// Dust does not fill the air evenly: it comes in sheets and rolls a few tens of metres across, carried by the wind and
/// thickest low down. Each size fades where the volume's slices are too long to hold it.
fn fog_sheets(p: vec3<f32>, t: f32) -> f32 {
    let q = p - vol.fog_drift.xyz;
    var n = (sheet_noise(q * vec3<f32>(0.011, 0.023, 0.011)) - 0.5) * 1.5;
    n += (sheet_noise(q * vec3<f32>(0.047, 0.09, 0.047) + 17.0) - 0.5) * 1.1 * (1.0 - smoothstep(150.0, 400.0, t));
    n += (sheet_noise(q * vec3<f32>(0.19, 0.33, 0.19) + 41.0) - 0.5) * 0.7 * (1.0 - smoothstep(30.0, 90.0, t));
    return max(1.0 + vol.fog_drift.w * n, 0.08);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    atmosphere_aerosol = vol.aerosol;
    let dims = textureDimensions(volume_out);
    if gid.x >= dims.x || gid.y >= dims.y {
        return;
    }

    // Ray for this froxel column, from the camera through the pixel centre.
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims.xy);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    // Reversed-Z (Sunscar, 6 Nov 2026): depth 1 is the near plane and 0 infinity, where a perspective's point has
    // w = 0 and its xyz is the ray's direction (taken undivided, an orthographic view's far plane less its near).
    let near = vol.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let far = vol.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    let ray_dir = normalize(far.xyz - near.xyz / near.w * far.w);

    let sun_dir = normalize(vol.sun_direction);
    let cos_theta = dot(ray_dir, sun_dir);
    let rayleigh = rayleigh_phase(cos_theta);
    let mie = mie_phase(cos_theta);
    let fog_phase = hg_phase(cos_theta, vol.fog_asymmetry);

    // The atmosphere functions work in planet-centred coordinates; the scene is
    // metres about the origin, so the camera sits at the planet's surface.
    let world_origin = vec3<f32>(0.0, GROUND_RADIUS + vol.camera_pos.y * 0.001, 0.0);

    let slices = dims.z;
    let grain_coord = vec2<i32>(i32(gid.x) & 63, i32(gid.y) & 63);
    let grain_jitter = textureLoad(grain_masks, grain_coord, i32(vol.frame & 63u), 0).g;
    let sample_jitter = select(vol.jitter, grain_jitter, vol.grain_enabled != 0u);
    var prev_t = 0.0;
    var inscatter = vec3<f32>(0.0);
    var throughput = vec3<f32>(1.0);

    // The sky light the air and the fog scatter, through the deck: the clear sky's (multiscatter LUT) where the deck
    // lets it through, and the clouds' own light. The clouds fill the upper half of the sphere an isotropic scatterer
    // sees, so half their mean; per unit of sun, as the LUT's is.
    var sky_through = 1.0;
    var sky_clouds = vec3<f32>(0.0);
    if vol.cloud_sky > 0.5 {
        let mean = cloud_sky_mean();
        sky_through = mean.a;
        sky_clouds = 0.5 * mean.rgb / max(vol.sun_illuminance, vec3<f32>(1e-3));
    }

    for (var slice = 0u; slice < slices; slice = slice + 1u) {
        for (var step = 0u; step < VOL_STEPS_PER_SLICE; step = step + 1u) {
            // Position within the slice, offset by a per-frame jitter (24U).
            //
            // A fixed midpoint samples the same points every frame, so a thin
            // medium is either always hit or always missed and the error is a
            // *stationary* pattern — banding that sits still while the camera
            // moves, which is the most visible kind. Moving the sample each
            // frame turns that bias into noise, and the temporal blend below
            // averages it away. This is the half of the technique that lets the
            // step count come down; reprojection alone would only smear.
            // Jitter the two ordered strata, never wrap them with fract(). The
            // wrapped form can put step 1 before step 0, making dt negative;
            // negative extinction amplifies light and erases shafts.
            let frac = (f32(step) + clamp(sample_jitter, 0.001, 0.999))
                / f32(VOL_STEPS_PER_SLICE);
            let t = froxel_t((f32(slice) + frac) / f32(slices), vol.max_distance);
            let dt = t - prev_t;
            prev_t = t;

            let world_pos = vol.camera_pos + ray_dir * t;

            // ── Atmosphere (25I) ────────────────────────────────────────────
            // Altitude in the atmosphere model's units (km above the ground).
            let sample_r = GROUND_RADIUS + max(world_pos.y, 0.0) * 0.001;
            let altitude = sample_r - GROUND_RADIUS;
            let density = atmosphere_density(altitude);
            let extinction_air = atmosphere_extinction(altitude) * 0.001;
            // **Units.** The atmosphere model is in kilometres — its
            // extinction is km⁻¹ and its scale heights are 8 km and 1.2 km —
            // while the scene marches in metres. Converting the air terms to
            // per-metre here keeps one unit for the whole integral; leaving it
            // out makes the air a thousand times denser, which reads as fog
            // going opaque within a metre of the camera.
            const KM_PER_M: f32 = 0.001;
            let scatter_rayleigh = RAYLEIGH_SCATTERING * density.x * KM_PER_M;
            let scatter_mie = vec3<f32>(MIE_SCATTERING * atmosphere_aerosol * density.y * KM_PER_M);

            let mu_sun = sun_dir.y;
            // Phase 25M. `atmosphere.wgsl` and `atmosphere_lut.wgsl` both guard
            // their sun transmittance with this; the froxel volume did not, and
            // it is the one place the omission was visible. Below the horizon
            // the LUT lookup clamps to its last valid row — the reddest one,
            // because at grazing angles Rayleigh has taken everything but red
            // out — so every froxel went on being lit by the reddest possible
            // sunlight instead of by none. That is the red frame.
            var sun_transmittance = vec3<f32>(0.0);
            if !ray_hits_ground(sample_r, mu_sun) {
                sun_transmittance = sample_transmittance(
                    transmittance_lut, lut_sampler, sample_r, mu_sun);
            }
            // The multiply scattered sky stays after sunset: its table carries the planet's shadow itself, so a sun
            // under the horizon reads the twilight's light, not the reddest grazing row. Under the light on the ground
            // (no day clock) a set sun's light is zero and this is nothing, as before.
            var multiscatter = sample_multiscatter(multiscatter_lut, lut_sampler, sample_r, mu_sun);
            if vol.above_air > 0.5 {
                multiscatter = sample_multiscatter_twilight(multiscatter_lut, lut_sampler, sample_r, mu_sun);
            }

            var sun_vis = 1.0;
            var sky_vis = 1.0;
            if vol.shafts_enabled != 0u || vol.fog_sky_occlusion > 0.0 {
                // Cascade splits are camera/view depth, not radial ray length.
                // They only match at screen centre; using t selected a wrong
                // cascade toward the edges and made shafts appear absent.
                let view_depth = max(-(vol.view * vec4<f32>(world_pos, 1.0)).z, 0.0);
                let shadow_vis = volume_sun_visibility(world_pos, view_depth)
                    * fog_traced_visibility(world_pos, view_depth);
                // "Shaft amount" is contrast, not a global light multiplier.
                // Multiplying all lit froxels made the enabled image globally
                // brighter; auto exposure then normalized that shift and made
                // the actual occlusion pattern appear inert. Keep unoccluded
                // single scattering unchanged and only remove direct light in
                // shadowed fog. Values above one mean full contrast so old
                // scenes using the former 1.5 default remain sensible.
                if vol.shafts_enabled != 0u {
                    sun_vis = mix(1.0, shadow_vis, saturate(vol.shaft_intensity));
                }
                // Skylight has no shadow map, but air under a roof or a dense
                // canopy is also in the sun's shadow. Without this the fog in
                // a closed room glowed with the whole sky (the Forest lodge).
                sky_vis = mix(1.0, shadow_vis, saturate(vol.fog_sky_occlusion));
            }
            // FOG_SKY_TRACED (B5): within cascade 2's reach the air and the fog see the sky by one ray up.
            var air_sky_vis = 1.0;
            if FOG_SKY_TRACED {
                let sky_depth = max(-(vol.view * vec4<f32>(world_pos, 1.0)).z, 0.0);
                if sky_depth < vol_light.cascade_splits.z {
                    let seed = (gid.x + gid.y * 64u + (slice * VOL_STEPS_PER_SLICE + step) * 4096u) ^ (vol.frame * 2654435761u);
                    air_sky_vis = fog_sky_visibility(world_pos, sky_vis, seed);
                    sky_vis = air_sky_vis;
                }
            }
            sun_vis *= cloud_sun_at(world_pos);
            multiscatter = multiscatter * sky_through + sky_clouds;

            var step_scatter = (scatter_rayleigh * rayleigh + scatter_mie * mie)
                * sun_transmittance * sun_vis
                + (scatter_rayleigh + scatter_mie) * multiscatter * air_sky_vis;

            // ── Fog medium and shafts (24U) ─────────────────────────────────
            var fog = fog_density_at(world_pos.y);
            if vol.fog_drift.w > 0.0 && fog > 0.0 {
                fog *= fog_sheets(world_pos, t);
            }
            let tint = vol.fog_tint.rgb;
            var extinction = extinction_air;
            if fog > 0.0 {
                // Fog scatters greyly: a water-droplet medium is not
                // wavelength-selective the way Rayleigh is.
                //
                // Phase TSUSHIMA-D: but it is *lit* by the whole sky, not only
                // by the sun, and until this line it was lit by the sun alone.
                // The air terms two lines up have carried a `multiscatter`
                // skylight term since they were written; the fog medium never
                // did, and on the shipped maps the fog is the dominant
                // scatterer by roughly fifty to one — its optical depth over a
                // few hundred metres is ~0.24 against Rayleigh's ~0.004.
                //
                // So the whole distance cue was a sun-lit grey wash. Distant
                // ground desaturated toward grey and got *darker*, when the
                // thing everyone recognises as aerial perspective is ground
                // going *blue and lighter* as it recedes. A grey scatterer lit
                // by blue skylight scatters blue; that is the entire fix, and
                // it is the same term the air already uses, so the two media
                // now agree about what is illuminating them.
                step_scatter += tint * fog * fog_phase * sun_vis * sun_transmittance
                    + tint * tint * fog * multiscatter * sky_vis * vol.fog_skylight;
                extinction += vec3<f32>(fog);
            }

            // Local lights scatter in the fog medium only (the air's Rayleigh
            // term is negligible over a street), in their own radiance units,
            // so they join after the sun's illuminance scale.
            var local_scatter = vec3<f32>(0.0);
            if fog > 0.0 {
                let local_depth = max(-(vol.view * vec4<f32>(world_pos, 1.0)).z, 0.0);
                local_scatter = tint * fog * local_inscatter(world_pos, ray_dir, uv, local_depth);
            }

            // Analytic integration of the segment rather than a Riemann sum:
            // the closed form is exact for a constant medium over the step and
            // stops thin media from being under-counted at low step counts.
            let step_transmittance = exp(-extinction * dt);
            let integrated = (step_scatter - step_scatter * step_transmittance)
                / max(extinction, vec3<f32>(VOL_MIN_EXTINCTION));
            let integrated_local = (local_scatter - local_scatter * step_transmittance)
                / max(extinction, vec3<f32>(VOL_MIN_EXTINCTION));
            // The planet over the horizon lights the air and the fog as a second sun does: its light through the air
            // above the sample, its glow on the air, and by night the clouds' shadow cast toward it. No shafts.
            var integrated_planet = vec3<f32>(0.0);
            if vol.planet_light.w > 0.5 {
                let planet_dir = normalize(vol.planet_direction.xyz + vec3<f32>(0.0, 1e-6, 0.0));
                var through_air = vec3<f32>(0.0);
                if !ray_hits_ground(sample_r, planet_dir.y) {
                    through_air = sample_transmittance(transmittance_lut, lut_sampler, sample_r, planet_dir.y);
                }
                if vol.planet_direction.w > 0.5 {
                    through_air *= cloud_sun_at(world_pos);
                }
                let glow = sample_multiscatter_twilight(multiscatter_lut, lut_sampler, sample_r, planet_dir.y) * sky_through;
                let cos_p = dot(ray_dir, planet_dir);
                var planet_scatter = (scatter_rayleigh * rayleigh_phase(cos_p) + scatter_mie * mie_phase(cos_p)) * through_air
                    + (scatter_rayleigh + scatter_mie) * glow * air_sky_vis;
                if fog > 0.0 {
                    planet_scatter += tint * fog * hg_phase(cos_p, vol.fog_asymmetry) * through_air
                        + tint * tint * fog * glow * sky_vis * vol.fog_skylight;
                }
                planet_scatter *= vol.planet_light.rgb;
                integrated_planet = (planet_scatter - planet_scatter * step_transmittance)
                    / max(extinction, vec3<f32>(VOL_MIN_EXTINCTION));
            }
            inscatter += throughput * (integrated * vol.sun_illuminance + integrated_local + integrated_planet);
            throughput *= step_transmittance;
        }

        // Log space, so the hardware's linear filtering between slices
        // interpolates an exponential quantity correctly rather than cutting
        // the corner off every curve (bevy_solari's aerial LUT does the same).
        let mean_transmittance = dot(throughput, vec3<f32>(1.0 / 3.0));
        var value = vec4<f32>(log(max(inscatter, vec3<f32>(1e-6))), mean_transmittance);

        // ── Temporal reprojection (Phase 24U) ────────────────────────────────
        // Where this froxel's centre was in the previous frame's volume. The
        // froxel grid is attached to the camera, so a froxel does not keep its
        // identity across a move — reprojecting through world space is what
        // makes the history mean the same piece of air.
        if vol.history_valid > 0.5 {
            let slice_t = froxel_t((f32(slice) + 0.5) / f32(slices), vol.max_distance);
            // Camera-relative, as `prev_view_proj` takes it (it carries the camera's step).
            let centre_ws = ray_dir * slice_t;
            let prev_clip = vol.prev_view_proj * vec4<f32>(centre_ws, 1.0);
            if prev_clip.w > 0.0 {
                let prev_ndc = prev_clip.xy / prev_clip.w;
                let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
                let prev_w = froxel_w(slice_t, vol.max_distance);
                if all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0))
                    && prev_w <= 1.0 {
                    let history = textureSampleLevel(
                        vol_history, vol_history_sampler,
                        vec3<f32>(prev_uv, prev_w), 0.0);
                    // A small new-frame weight: the volume is cheap to be wrong
                    // about for a frame and expensive to have crawl. 0.05 is
                    // ~20 frames of accumulation, which at 60 Hz is a third of
                    // a second — below the threshold where a fog change reads
                    // as lag.
                    value = mix(history, value, 0.05);
                }
            }
        }

        textureStore(
            volume_out,
            vec3<i32>(i32(gid.x), i32(gid.y), i32(slice)),
            value,
        );
    }
}
