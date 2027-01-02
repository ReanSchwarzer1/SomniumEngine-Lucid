//!include "spot_cookie.wgsl"
//!include "snow.wgsl"
//!if DEEP_SNOW
//!include "snow_deep.wgsl"
//!endif
//!include "standing_water.wgsl"
//!if GROUND_BLEND
//!include "ground_blend.wgsl"
//!endif
// MORROWIND-C: composition is declared here rather than assembled by a
// `format!` of `include_str!` calls at this pass's construction site. The
// resolver (`somnium_shader`) emits each module once, in this order, and
// hoists every `enable` above everything.
//!include "sky_eye.wgsl"
//!include "sky_planet.wgsl"
//!include "sky_sun.wgsl"
//!include "global_pool.wgsl"
//!include "grass_pool.wgsl"
//!include "brdf.wgsl"
//!include "sampling.wgsl"
//!include "atmosphere.wgsl"
//!include "hextile.wgsl"
//!include "terrain_material.wgsl"
//!include "terrain_morph.wgsl"
//!include "froxel_depth.wgsl"
//!include "clipmap_shade.wgsl"
//!include "wind.wgsl"
//!if LOCAL_SHADOWS
enable wgpu_ray_query;
@group(1) @binding(29) var local_shadow_accel: acceleration_structure;
//!endif

/// `SOMNIUM_LAMP_MEMORY` (light_switches.rs): each lamp costs a ray on every pixel its light meets, and a room by night
/// has five (12 of a frame's 29 ms in the wreckers' hull, 29 Dec 2026). At N a pixel keeps whether each lamp reached
/// it, finds that again where last frame's camera saw the same point, and traces each lamp every Nth frame, 0 = always.
/// All pixels of a 16 x 16 tile trace the same lamps: where neighbours took turns, each group the card shades together
/// still waited for every lamp's ray, and nothing was gained.
/// A lamp that moved or just came, a point not seen before and all within 2 m of the eye are traced as ever.
const LAMP_MEMORY: u32 = 0u;

/// What `ShadingPass::remember_lamps` writes, then two frames of one word a pixel: bits 0 to 15 the lamps' slots that
/// reach it, 16 to 31 its distance (`lamp_depth_code`; 0 = nothing kept).
struct LampMemory {
    /// The camera-relative point of now to last frame's clip space (velocity.wgsl `prev_view_proj`).
    prev_view_proj: mat4x4<f32>,
    size: vec2<u32>,
    frame: u32,
    valid: u32,
    _pad: array<vec4<u32>, 3>,
    /// By the lamp's place in `local_lights`: its slot, of which no two lamps that meet share one; + 32: it was not
    /// there last frame, trace it; 16: none, trace it always.
    slots: array<u32, 256>,
    words: array<u32>,
}
//!if LOCAL_SHADOWS
@group(1) @binding(38) var<storage, read_write> lamp_memory: LampMemory;

fn lamp_word(pixel: vec2<u32>, last_frame: bool) -> u32 {
    let second = ((lamp_memory.frame & 1u) == 1u) != last_frame;
    return pixel.y * lamp_memory.size.x + pixel.x + select(0u, lamp_memory.size.x * lamp_memory.size.y, second);
}

/// 2,048 steps for each doubling of the distance; never 0.
fn lamp_depth_code(metres: f32) -> u32 {
    return u32(clamp(log2(max(metres, 1.0)) * 2048.0 + 1.0, 1.0, 65535.0));
}
//!endif

/// What the pixel that saw `p` last frame kept, 0 where nothing did.
fn lamps_before(p: vec3<f32>) -> u32 {
    //!if LOCAL_SHADOWS
    let clip = lamp_memory.prev_view_proj * vec4<f32>(p - view.camera_pos, 1.0);
    if lamp_memory.valid == 0u || clip.w < 2.0 { return 0u; }
    let at = (clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5) * vec2<f32>(lamp_memory.size);
    if any(at < vec2<f32>(0.0)) || any(at >= vec2<f32>(lamp_memory.size)) { return 0u; }
    let word = lamp_memory.words[lamp_word(vec2<u32>(at), true)];
    // Within 2 %: a floor's next pixel at 40 m, not another wall.
    if abs(i32(word >> 16u) - i32(lamp_depth_code(clip.w))) > 58 { return 0u; }
    // Where the lamps differ next to it the word may be the neighbour's: a saw's teeth 2 cm before a lit wall took the
    // wall's and sparkled as the picture turned (29 Dec 2026). Every edge of a thing or of a shadow is traced.
    let last = lamp_memory.size - vec2<u32>(1u);
    let here = vec2<u32>(at);
    let beside = lamp_memory.words[lamp_word(vec2<u32>(min(here.x + 1u, last.x), here.y), true)];
    let before = lamp_memory.words[lamp_word(vec2<u32>(max(here.x, 1u) - 1u, here.y), true)];
    let above = lamp_memory.words[lamp_word(vec2<u32>(here.x, max(here.y, 1u) - 1u), true)];
    let below = lamp_memory.words[lamp_word(vec2<u32>(here.x, min(here.y + 1u, last.y)), true)];
    if (((word ^ beside) | (word ^ before) | (word ^ above) | (word ^ below)) & 0xffffu) != 0u { return 0u; }
    return word;
    //!endif
    return 0u;
}

/// A lamp's bit in a pixel's word, 0 for one without a slot, and whether its ray is to be traced this frame.
struct LampTurn {
    bit: u32,
    ask: bool,
}

fn lamp_turn(light: u32, pixel: vec2<u32>, before: u32) -> LampTurn {
    //!if LOCAL_SHADOWS
    let given = lamp_memory.slots[light];
    let slot = given & 31u;
    if slot < 16u {
        let tile = pixel / 16u;
        return LampTurn(1u << slot, before == 0u || given > 31u
            || (slot + tile.x + 2u * tile.y + lamp_memory.frame) % max(LAMP_MEMORY, 1u) == 0u);
    }
    //!endif
    return LampTurn(0u, true);
}

/// `SOMNIUM_LAMP_SOFT=<0..1>` (light_switches.rs; lane engine, 29 Dec 2026): the least radius in metres a lamp's shadow
/// takes its softness from; a lamp whose own radius is larger keeps its own. Each pixel's one ray aims at another point
/// of the flame each frame, and TAA gathers them. It counts frames by the lamps' memory (SOMNIUM_LAMP_MEMORY): without that
/// the grain stands still. 0: every ray to the centre, a knife's edge, and nothing changes.
const LAMP_SOFT: f32 = 0.0;

/// A point of the disc of `radius` about `at` that faces `p`, this pixel's for this frame.
fn lamp_aim(p: vec3<f32>, at: vec3<f32>, radius: f32, pixel: vec2<f32>, light_idx: u32) -> vec3<f32> {
    let to = normalize(at - p);
    let side = normalize(cross(to, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(to.y) > 0.9)));
    var frame = light_idx * 7u;
    //!if LOCAL_SHADOWS
    frame += lamp_memory.frame;
    //!endif
    let turn = interleaved_gradient_noise(pixel, frame) * 6.2831853;
    // The distance steps on by its own number: by the turn's, a pixel's points lay on one spiral and TAA kept its error as a weave.
    let out = radius * sqrt(fract(interleaved_gradient_noise(pixel.yx + vec2<f32>(37.0, 17.0), 0u) + f32(frame % 1024u) * 0.7548776662));
    return at + (side * cos(turn) + cross(to, side) * sin(turn)) * out;
}

/// Direct practical shadows use the same built scene as indirect transport.
/// One ray to the lamp's centre, for every lamp whose light here can be seen
/// (`lamp_seen`). Finite-source penumbrae need a dedicated filter.
fn practical_visibility(p: vec3<f32>, geometric_normal: vec3<f32>, emitter: vec3<f32>) -> f32 {
    //!if LOCAL_SHADOWS
    if (cluster_params.shading_mode & 16u) != 0u {
        let origin = p + geometric_normal * 0.012;
        let delta = emitter - origin;
        let distance = length(delta);
        if distance > 0.10 {
            var rq: ray_query;
            // Stop 6 cm short of the centre so the diffuser/enclosure does not
            // shadow its own authored source. This is a world-space fixture
            // tolerance, not a distance-dependent leak across room partitions.
            rayQueryInitialize(&rq, local_shadow_accel,
                RayDesc(0x4u, 0x5u, 0.008, distance - 0.06, origin, delta / distance));   // 0x4: cut-out casters
            rayQueryProceed(&rq);
            return select(0.0, 1.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
        }
    }
    //!endif
    return 1.0;
}

/// Whether a lamp's light here is worth a ray: no light too faint to see, and no NaN. 1e-7 is 2e-5 on screen at the
/// darkest exposure (EV100 -8), far under one 8-bit step.
fn lamp_seen(lit: vec3<f32>) -> bool {
    return dot(lit, vec3<f32>(0.2126, 0.7152, 0.0722)) > 1.0e-7;
}

/// One lamp's unshadowed light at `p`, and the point its shadow ray aims at. Zero where it cannot reach: out of
/// range, outside its cone, behind the surface (a zero BRDF must not pay for a shadow ray). Point and spot lamps on
/// skin are not here: their ray also answers the skin's scattering, so they keep their own path in the light loop.
///
/// A1, 16 October 2026: the light loop used to trace inside each lamp type's own branch (tube, rect, disc, point).
/// Working out every type's light here and tracing once, after, took the Town's shading from 21.1 to 16.1 ms
/// (measured, the picture the same; the same rays are traced). A bounded many-light pick (two exact rays and one
/// reservoir ray) was tried on top and measured no faster: no level has more than four lamps that matter on any
/// spot. If one ever does, that is the next step (`dev records`, A1).
struct LampLight {
    lit: vec3<f32>,
    at: vec3<f32>,
}

fn lamp_light(ll: GpuLocalLight, surface: Surface, p: vec3<f32>, strand: vec3<f32>, hair: bool) -> LampLight {
    var out: LampLight;
    out.at = ll.position_ws;
    if ll.light_type == 4u {
        let axis = normalize(ll.direction_ws);
        let half_len = max(ll._pad1, 0.05);
        let q = closest_on_segment(p, ll.position_ws - axis * half_len, ll.position_ws + axis * half_len);
        let to_l = q - p;
        let dist_t = length(to_l);
        let Lt = to_l / max(dist_t, 1e-4);
        if dist_t > ll.range || dot(surface.normal, Lt) <= 0.0 {
            return out;
        }
        let angular = atan(max(ll.radius, 0.01) / max(dist_t, 1e-3));
        let facing = max(length(cross(Lt, axis)), 0.15);
        out.lit = evaluate_brdf_area(surface, Lt, angular) * ll.color * facing
            * smooth_distance_attenuation(dist_t, ll.range, ll.radius);
        out.at = q;
        return out;
    }

    let light_vec = ll.position_ws - p;
    let dist = length(light_vec);
    if dist > ll.range {
        return out;
    }
    let L = light_vec / dist;
    if ll.light_type == 2u {
        let half_x = max(ll._pad1, 0.05);
        let half_y = max(ll._pad2, 0.05);
        let irr = ltc_quad_diffuse(p, surface.normal, ll.position_ws, normalize(ll.direction_ws), half_x, half_y);
        if irr <= 0.0 {
            return out;
        }
        let area = 4.0 * half_x * half_y;
        let angular = atan(sqrt(area / 3.14159265) / max(dist, 1e-3));
        out.lit = evaluate_brdf_area_lobe(surface, L, angular) * ll.color * area_irradiance_scale(irr, area, dist, ll.range);
        return out;
    }
    if ll.light_type == 3u {
        let r = max(ll.radius, 0.05);
        let irr = ltc_disc_diffuse(p, surface.normal, ll.position_ws, normalize(ll.direction_ws), r);
        if irr <= 0.0 {
            return out;
        }
        let angular = atan(r / max(dist, 1e-3));
        // Match the area of the inscribed eight-sided integration
        // polygon so the authored flux stays constant with radius.
        let area = 2.82842712 * r * r;
        out.lit = evaluate_brdf_area_lobe(surface, L, angular) * ll.color * area_irradiance_scale(irr, area, dist, ll.range);
        return out;
    }
    var atten_val = smooth_distance_attenuation(dist, ll.range, ll.radius);
    if ll.light_type == 1u {
        atten_val *= spot_shape(ll.direction_ws, -L, ll.spot_cos_outer, ll.spot_cos_inner, ll._pad2);
    }
    if atten_val <= 0.0 || dot(surface.normal, L) <= 0.0 {
        return out;
    }
    // Phase 24V: the light's angular radius as seen from here. A 5 cm bulb
    // one metre away subtends far more than a point, and that is what stops
    // its highlight being a single pixel on anything polished.
    let angular = atan(max(ll.radius, 0.0) / max(dist, 1e-3));
    out.lit = evaluate_brdf_area(surface, L, angular) * ll.color * atten_val;
    if hair {
        out.lit += hair_strand(surface, strand, L) * ll.color * atten_val;
    }
    return out;
}

/// `SOMNIUM_ROOM_MIRROR=1` (light_switches.rs; lane engine, 29 Dec 2026): still water, ice and polished metal under a roof
/// mirror the room. They mirrored the sky alone, by the share of it they see, and a cave's pool was a flat black patch
/// (places-deep's lv3). One ray, for smooth pixels that see little sky only; what it hits is lit by the lamps that reach
/// this pixel, each behind its own shadow ray, and by the light gathered here.
/// ponytail: the lamps of the pool's cell, not of the place hit: a lamp that lights only the far wall is missing there.
const ROOM_MIRROR: bool = false;
/// `SOMNIUM_MIRROR_BOUNCE=1` (light_switches.rs; lane engine, 2 Jan 2027): where the scene hides the sky a surface mirrors
/// the scene's own light (`gi_bounce_seen`).
const MIRROR_BOUNCE: bool = false;

fn room_mirror(surface: Surface, p: vec3<f32>, face: vec3<f32>, gathered: vec3<f32>, first: u32, count: u32) -> vec3<f32> {
    //!if LOCAL_SHADOWS
    let dir = reflect(-surface.view_dir, surface.normal);
    var rq: ray_query;
    rayQueryInitialize(&rq, local_shadow_accel, RayDesc(0x1u, 0x5u, 0.01, 60.0, p + face * 0.012, dir));
    rayQueryProceed(&rq);
    let found = rayQueryGetCommittedIntersection(&rq);
    if found.kind == RAY_QUERY_INTERSECTION_NONE {
        return textureSampleLevel(env_cube, env_sampler, dir, surface.roughness * ENV_MAX_MIP).rgb * light.ibl_intensity;
    }
    let inst = instances[found.instance_custom_data];
    let mat = materials[inst.material_id];
    let base = inst.index_offset + found.primitive_index * 3u;
    let a = vertices[inst.vertex_offset + indices[base]];
    let b = vertices[inst.vertex_offset + indices[base + 1u]];
    let c = vertices[inst.vertex_offset + indices[base + 2u]];
    let w = vec3<f32>(1.0 - found.barycentrics.x - found.barycentrics.y, found.barycentrics);
    let n_own = vec3<f32>(a.norm_x, a.norm_y, a.norm_z) * w.x + vec3<f32>(b.norm_x, b.norm_y, b.norm_z) * w.y
        + vec3<f32>(c.norm_x, c.norm_y, c.norm_z) * w.z;
    var hit: Surface;
    hit.normal = normalize((inst.model * vec4<f32>(n_own, 0.0)).xyz);
    hit.normal = select(hit.normal, -hit.normal, dot(hit.normal, dir) > 0.0);
    hit.albedo = select(mat.base_color.rgb, vec3<f32>(0.3), mat.terrain_index >= 0);
    if mat.albedo_map >= 0 && mat.terrain_index < 0 {
        let uv = vec2<f32>(a.u, a.v) * w.x + vec2<f32>(b.u, b.v) * w.y + vec2<f32>(c.u, c.v) * w.z;
        hit.albedo *= textureSampleLevel(textures[mat.albedo_map], default_sampler, uv, 2.0).rgb;
    }
    hit.roughness = 1.0;
    hit.metallic = 0.0;
    hit.view_dir = -dir;
    hit.f0 = vec3<f32>(0.02);
    hit.occlusion = 1.0;
    hit.bent_normal = hit.normal;
    let at = p + face * 0.012 + dir * found.t;
    var lit = vec3<f32>(mat.emissive_r, mat.emissive_g, mat.emissive_b) + hit.albedo * gathered;
    for (var i = 0u; i < count; i++) {
        let ll = local_lights[light_index_list[first + i]];
        if max(ll.color.x, max(ll.color.y, ll.color.z)) <= 0.0 { continue; }
        let lamp = lamp_light(ll, hit, at, hit.normal, false);
        if lamp_seen(lamp.lit) { lit += lamp.lit * practical_visibility(at, hit.normal, lamp.at); }
    }
    return lit;
    //!else
    return vec3<f32>(0.0);
    //!endif
}

/// Whether light from `emitter` reaches `p` once whatever lies within `reach`
/// metres of `p` on the way is taken as passed through (skin, `skin_scatter`).
///
/// Light enters skin and comes out a centimetre or two away, so the part of a
/// face just past the shadow edge is lit by what went in on the lit side, and
/// an ear is lit through. The same ray that shadows a practical answers both
/// if it starts `reach` along: where the head between `p` and the light is
/// thinner than that, nothing is left to hit; behind a whole skull there is.
/// Without ray tracing nothing is known about thickness and the answer is no.
fn skin_visibility(p: vec3<f32>, emitter: vec3<f32>, reach: f32) -> f32 {
    //!if LOCAL_SHADOWS
    if (cluster_params.shading_mode & 16u) != 0u {
        let delta = emitter - p;
        let distance = length(delta);
        if distance > reach + 0.07 {
            var rq: ray_query;
            rayQueryInitialize(&rq, local_shadow_accel,
                RayDesc(0x4u, 0x5u, reach, distance - 0.06, p, delta / distance));   // 0x4: cut-out casters
            rayQueryProceed(&rq);
            return select(0.0, 1.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
        }
        return 1.0;
    }
    //!endif
    return 0.0;
}

// Somnium Engine — Visibility Buffer Shading Pass
// Phase 12: Clustered Local Lights + Cel-Shading Mode

@group(1) @binding(0) var vis_buffer:      texture_2d<u32>;
@group(1) @binding(1) var default_sampler: sampler;
@group(1) @binding(2) var shadow_atlas:    texture_depth_2d;
@group(1) @binding(3) var shadow_sampler:  sampler_comparison;
// Phase 19: prefiltered environment cubemap. Mip i holds radiance convolved
// for roughness i / ENV_MAX_MIP.
@group(1) @binding(4) var env_cube:    texture_cube<f32>;
@group(1) @binding(5) var env_sampler: sampler;
// Phase 24I: `rgb` = bent normal in [0,1], `a` = screen-space visibility.
@group(1) @binding(6) var gtao_tex: texture_2d<f32>;
// Phase 24X: scene depth, for the contact-shadow march.
@group(1) @binding(7) var scene_depth: texture_depth_2d;
// Phase 24K: traced sun visibility. `.a` is 0 when ReSTIR did not run, which
// is how the shader knows to fall back to the shadow map.
@group(1) @binding(8) var restir_vis: texture_2d<f32>;
// Phases 24U/25I: froxel volumetrics. rgb = log in-scattering to this depth,
// a = surviving transmittance. See pass/volumetric.rs.
@group(1) @binding(9) var volumetrics: texture_3d<f32>;
@group(1) @binding(10) var volumetric_sampler: sampler;
// a: x metres the volume spans (0 when volumetrics are switched off), y the height fog's density, z its falloff, w
// its base. b: x the fog's flat top (at or under the base: none), y the metres it fades over, z the aerosols' factor
// (`atmosphere_aerosol`, set from it at the top of `fs_main`), w how much of the fog is a dust storm's (0: none).
struct VolumetricRange {
    a: vec4<f32>,
    b: vec4<f32>,
}
@group(1) @binding(11) var<uniform> volumetric_range: VolumetricRange;

/// The height fog's optical depth along `dir` from the volume's range on for `beyond` metres: its exponential
/// integrated exactly, and only under its flat top where it has one (valley fog: a ridge above the top stands clear,
/// and so does the sky over it). With no top this is the integral it always was.
fn fog_depth_beyond(dir: vec3<f32>, beyond: f32) -> f32 {
    let fog = volumetric_range.a.y;
    if fog <= 0.0 || beyond <= 0.0 {
        return 0.0;
    }
    let falloff = max(volumetric_range.a.z, 1.0);
    let base = volumetric_range.a.w;
    let top = volumetric_range.b.x + 0.5 * volumetric_range.b.y;
    let y0 = view.camera_pos.y + dir.y * volumetric_range.a.x;
    var enters = 0.0;
    var leaves = beyond;
    if volumetric_range.b.x > base {
        if abs(dir.y) > 1e-5 {
            let crossing = (top - y0) / dir.y;
            if dir.y > 0.0 {
                leaves = min(leaves, max(crossing, 0.0));
            } else {
                enters = max(crossing, 0.0);
            }
        } else if y0 > top {
            return 0.0;
        }
    }
    let run = leaves - enters;
    if run <= 0.0 {
        return 0.0;
    }
    let start = fog * exp(-max(y0 + dir.y * enters - base, 0.0) / falloff);
    let k = clamp(dir.y * run / falloff, -20.0, 20.0);
    return start * select(run * (1.0 - exp(-k)) / k, run, abs(k) < 1e-3);
}
// Phase 24L: traced indirect diffuse, as `gi_accumulate.wgsl` leaves it on the GI grid, in three layers (one
// binding: this stage already holds the device's 16 sampled textures).
// 0: `rgb` the light the scene bounces onto the surface (incoming: the GI pass does not know this surface's albedo
//    and must not, or it would be applied twice), `a` the traced surface's camera distance. 0 there is "nothing
//    traced", which an unsupported device and a switched-off pass both produce, and it sends `evaluate_ibl` back to
//    the cubemap alone.
// 1: the sky's share as two sums (`r` over `g`), and the open sky a thin leaf's far side receives (`b` over `a`).
// 2: the frames behind the estimate, in red.
@group(1) @binding(12) var restir_gi: texture_2d_array<f32>;
// Phase 24M/N/O/P/Q: world cache + scene specular / path tracer (2D) and the
// clipmapped volume (cache rgb, SDF in alpha). Dummy 1×1 targets when off.
@group(1) @binding(13) var lighting_aux: texture_2d<f32>;
@group(1) @binding(14) var world_volume: texture_3d<f32>;
@group(1) @binding(15) var<uniform> lighting_extra: vec4<f32>;
// x = flags (bit0 cache, 1 specular, 2 path tracer, 3 sdf, 4 probes)
// y = cache intensity, z = cell size metres, w = volume half-extent cells
@group(1) @binding(16) var<storage, read> sh_probes: array<vec4<f32>>;
/// CONTROL-M: a world-XZ field of how much sun reaches the ground through the
/// cloud layer. One scalar per column, sampled by every surface the sun lights
/// — terrain, water and meshes alike — so a cloud's shadow crosses a beach onto
/// the sea without either surface knowing what a cloud is.
@group(1) @binding(17) var cloud_shadow_tex: texture_2d<f32>;
/// `[centre_x, centre_z, extent_metres, strength]`. Strength zero means the
/// pass is off and the texture must not be read; that is what keeps a disabled
/// cloud pass free rather than merely cheap.
@group(1) @binding(18) var<uniform> cloud_shadow_params: vec4<f32>;
/// CONTROL-N: `[wet_diffuse, wet_specular, puddles, standing water]`. The last is Sunscar weather's (11 Nov 2026;
/// `standing_water.wgsl`): its whole part over 100 is how much water has collected on level ground (0..1), its
/// fraction how hard it is raining on it (0..1, the rings). Zero unless a game sets it.
///
/// All zero when no weather is driving, and `apply_wetness` returns
/// immediately in that case — so a scene with no Weather component shades
/// bit-identically to how it did before this binding existed.
@group(1) @binding(19) var<uniform> weather: vec4<f32>;

/// Phase CONTROL-O: one deferred decal. Mirrors `pass::decal::GpuDecal`.
struct Decal {
    inv_transform: mat4x4<f32>,
    position_ws: vec3<f32>,
    radius: f32,
    base_color: vec4<f32>,
    albedo_map: i32,
    normal_map: i32,
    orm_map: i32,
    priority: i32,
    angle_fade_cos: f32,
    normal_strength: f32,
    roughness: f32,
    /// 1 multiplies the surface albedo by the decal colour; 0 replaces it.
    blend: f32,
}

@group(1) @binding(20) var<storage, read> decals: array<Decal>;
/// Per-froxel `(offset, count)` into `decal_indices`. The froxel *geometry* is
/// the light grid's, read from `cluster_params`, so a pixel that has already
/// worked out its froxel for lighting reuses the answer here.
@group(1) @binding(21) var<storage, read> decal_offsets: array<ClusterOffset>;
@group(1) @binding(22) var<storage, read> decal_indices: array<u32>;
/// `[count, 0, 0, 0]`. Zero skips the whole path, so a scene with no decals
/// pays one uniform read.
@group(1) @binding(23) var<uniform> decal_params: vec4<u32>;

// MORROWIND-Z: software-sparse shadow cache. The params buffer keeps this path
// disabled until allocation, page raster, and sampling are all live.
struct VirtualShadowParams {
    geometry: vec4<u32>, // pages/axis, page texels, atlas texels, clip levels
    budget: vec4<u32>, // physical pages, render budget, enabled, CSM fallback
}
@group(1) @binding(24) var virtual_shadow_atlas: texture_depth_2d;
@group(1) @binding(25) var virtual_shadow_sampler: sampler_comparison;
@group(1) @binding(26) var<storage, read> virtual_shadow_pages: array<u32>;
@group(1) @binding(27) var<uniform> virtual_shadow: VirtualShadowParams;
@group(1) @binding(28) var<uniform> grain_words: array<vec4<u32>, 1024>;
// Vertex paint (`vertex_paint.rs`): word 0 = start of the per-instance handle
// table (0 = nothing painted), word 1 = preview mode, words 2..5 = the editor
// brush (centre, radius) as f32 bits, then per painted mesh a slot: a
// `PAINT_SLOT_HEADER` of layer settings and one RGBA8 mask per vertex. A
// channel with a layer material blends that material in; without one it is
// the built-in weathering (R dirt, G rust, B wetness, A blood).
@group(1) @binding(30) var<storage, read> vertex_paint: array<u32>;

//!if VERTEX_TANGENTS
// A tangent word a vertex of the geometry pool (geometry.rs `vertex_tangents`): bit 31 says the vertex has one,
// bits 0-29 hold it. One zero word in all unless SOMNIUM_VERTEX_TANGENTS=1, and then only as far as the static
// meshes reach in the pool: a vertex past the buffer has none.
@group(1) @binding(37) var<storage, read> vertex_tangents: array<u32>;

/// The inverse of geometry.rs `encode_tangent`: octahedral, 15 bits an axis, in the mesh's own space.
fn decode_vertex_tangent(word: u32) -> vec3<f32> {
    let e = vec2<f32>(f32(word & 0x7fffu), f32((word >> 15u) & 0x7fffu)) / 32767.0 * 2.0 - 1.0;
    let z = 1.0 - abs(e.x) - abs(e.y);
    let fold = max(-z, 0.0);
    return normalize(vec3<f32>(e.x + select(fold, -fold, e.x >= 0.0), e.y + select(fold, -fold, e.y >= 0.0), z));
}
//!endif

// While the path tracer runs (path mode bit, 29 Oct 2026): each pixel's finished surface, so it traces the bounced
// light from exactly the material lit here (path_tracer.wgsl `pt_raster_surface`). Albedo and metallic; the shading
// normal and roughness; the material's own occlusion (negative: the light is baked into the surface, trace nothing)
// and the fog's transmittance.
@group(1) @binding(31) var path_surface_albedo: texture_storage_2d<rgba16float, write>;
@group(1) @binding(32) var path_surface_normal: texture_storage_2d<rgba16float, write>;
@group(1) @binding(33) var path_surface_extra: texture_storage_2d<rgba16float, write>;

/// Sun visibility through the cloud layer at a world position.
///
/// Returns 1 — no shadow at all — when the cloud pass is off or the strength is zero. Past the field (centred on the
/// camera, `extent` each way) the land takes the field's mean, faded in over half an extent from the edge: not the
/// edge texel clamped (that smears one column across the horizon as a shadow wall), and not 1 either. Under an
/// overcast, 1 lit everything past 4 km in full sun, a hard bright ring round a dark middle (Sunscar, 7 Nov 2026).
fn cloud_shadow_at(world_pos: vec3<f32>) -> f32 {
    let strength = cloud_shadow_params.w;
    if strength <= 0.0 {
        return 1.0;
    }
    let extent = max(cloud_shadow_params.z, 1.0);
    let local = (world_pos.xz - cloud_shadow_params.xy) / extent;
    let near = clamp(textureSampleLevel(cloud_shadow_tex, default_sampler,
        clamp(local, vec2<f32>(-1.0), vec2<f32>(1.0)) * 0.5 + 0.5, 0.0).r, 0.0, 1.0);
    let past = max(abs(local.x), abs(local.y)) - 1.0;
    if past <= 0.0 {
        return near;
    }
    // The field's mean over a 4 x 4 grid: the same for every pixel of a frame, so the far land is shaded as evenly as
    // the deck covers it on average, and moves with it.
    var mean = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let g = (vec2<f32>(f32(i & 3), f32(i >> 2)) + 0.5) / 4.0;
        mean += textureSampleLevel(cloud_shadow_tex, default_sampler, g, 0.0).r;
    }
    return mix(near, clamp(mean / 16.0, 0.0, 1.0), saturate(past * 2.0));
}

/// CONTROL-N: what rain does to a surface, following Lagarde's *Water drop 3b*.
///
/// Three effects, one authored material channel (`porosity`) and two driven
/// scalars, applied in place on the shading surface:
///
/// 1. **Albedo darkens non-linearly.** `albedo^(1 + k)` rather than
///    `albedo * (1 - k)`. A multiply darkens white as hard as black; water does
///    not — a wet white wall stays nearly white while wet asphalt goes almost
///    to pitch. The exponent form has that behaviour for free and it cannot
///    push a channel out of `0..1`.
/// 2. **Specular rises and roughness falls.** A water film is a smooth
///    dielectric layer over the surface, so `f0` moves toward water's 0.02 and
///    the microfacet roughness collapses toward it. Driven by the *specular*
///    scalar, which recovers before the diffuse one.
/// 3. **Standing water flattens the normal.** The accumulated-water term
///    interpolates the shading normal toward straight up, with a mirror-flat
///    puddle as the limit case. No separate puddle material, no second texture
///    set — §6.3's rule, and the reason porosity is what scales all of it.
///
/// A sealed surface (`porosity = 0`) is untouched by every one of these, which
/// is why a car parked in the rain does not go matte with the pavement.
fn apply_wetness(surface: ptr<function, Surface>, porosity: f32) {
    let wet_diffuse = weather.x;
    let wet_specular = weather.y;
    if wet_diffuse <= 0.001 && wet_specular <= 0.001 {
        return;
    }
    let uptake = clamp(porosity, 0.0, 1.0);

    // 1. Non-linear darkening. Capped at a doubling of the exponent, which is
    //    roughly the darkest a real porous surface gets.
    let darkening = 1.0 + uptake * wet_diffuse;
    (*surface).albedo = pow(max((*surface).albedo, vec3<f32>(0.0)), vec3<f32>(darkening));

    // 2. Water's own Fresnel, and a smoother microfacet distribution. Both are
    //    scaled by uptake: a sealed surface already has its own film.
    let film = uptake * wet_specular;
    (*surface).f0 = mix((*surface).f0, max((*surface).f0, vec3<f32>(0.02)), film);
    (*surface).roughness = mix((*surface).roughness, (*surface).roughness * 0.25, film)
        + 0.0;
    (*surface).roughness = clamp((*surface).roughness, 0.015, 1.0);

    // 3. Standing water. Independent of porosity — a puddle sits on top of a
    //    sealed surface just as happily as on a porous one.
    let puddle = clamp(weather.z, 0.0, 1.0);
    if puddle > 0.001 {
        (*surface).normal = normalize(mix(
            (*surface).normal, vec3<f32>(0.0, 1.0, 0.0), puddle * wet_specular));
        (*surface).roughness = mix((*surface).roughness, 0.02, puddle * wet_specular);
    }
}

/// An orthonormal rotation that takes paint breakup noise off the world axes.
const PAINT_ROT = mat3x3<f32>(
    vec3<f32>(0.8, 0.36, -0.48),
    vec3<f32>(-0.6, 0.48, -0.64),
    vec3<f32>(0.0, 0.8, 0.6),
);

/// Words of layer settings at the start of a paint slot (`vertex_paint.rs`
/// `SLOT_HEADER_WORDS`): four material ids, four tilings, four packed
/// parameter words, four breakup-noise frequencies, four more packed words
/// (stain, de-tile).
const PAINT_SLOT_HEADER: u32 = 20u;
const PAINT_NO_LAYER: u32 = 0xffffffffu;

/// This instance's paint slot, or 0 when it is unpainted. The top bit of the word is not the slot's: it keeps the draw
/// out of the retro picture (`vertex_paint.rs` `OUTSIDE_RETRO`, read by the post-process).
fn vertex_paint_slot(instance_id: u32) -> u32 {
    let table = vertex_paint[0];
    if table == 0u {
        return 0u;
    }
    // Word 11: the table's length when instance batches sit past it (`vertex_paint.rs`), else 0.
    let covered = vertex_paint[11];
    if covered != 0u && instance_id >= covered {
        return 0u;
    }
    return vertex_paint[table + instance_id] & 0x7fffffffu;
}

/// The interpolated vertex-paint mask of this pixel's triangle.
fn vertex_paint_mask(slot: u32, i0: u32, i1: u32, i2: u32, bary: vec3<f32>) -> vec4<f32> {
    let base = slot + PAINT_SLOT_HEADER;
    return unpack4x8unorm(vertex_paint[base + i0]) * bary.x
        + unpack4x8unorm(vertex_paint[base + i1]) * bary.y
        + unpack4x8unorm(vertex_paint[base + i2]) * bary.z;
}

/// One read of a painted layer's material.
struct PaintLayer {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
    metallic: f32,
    occlusion: f32,
    height: f32,
}

/// A layer material read on one world plane. `t_axis` and `b_axis` are the
/// world directions the plane's U and its image-up run along, which is the
/// tangent frame the normal map was authored in.
///
/// `detiled` reads every map twice at noise-picked offsets and blends them
/// (`detile_uv`), so an organic texture's blotches stop landing on a lattice
/// across a long wall. It is per layer because it is wrong for anything with
/// courses or joints: two offsets of a brick bond ghost through each other.
fn paint_layer_plane(
    m: Material,
    uv: vec2<f32>,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
    t_axis: vec3<f32>,
    b_axis: vec3<f32>,
    n: vec3<f32>,
    detiled: bool,
) -> PaintLayer {
    var out: PaintLayer;
    var dt: Detile;
    if detiled {
        dt = detile_uv(uv);
    }
    out.albedo = m.base_color.rgb;
    if m.albedo_map >= 0 {
        if detiled {
            let a = textureSampleGrad(textures[m.albedo_map], default_sampler, dt.a, ddx, ddy).rgb;
            let b = textureSampleGrad(textures[m.albedo_map], default_sampler, dt.b, ddx, ddy).rgb;
            // The darker read wins the seam, as for a de-tiled base material.
            dt.t = smoothstep(0.2, 0.8, dt.f - 0.1 * dot(a - b, vec3<f32>(1.0)));
            out.albedo *= mix(a, b, dt.t);
        } else {
            out.albedo *= textureSampleGrad(textures[m.albedo_map], default_sampler, uv, ddx, ddy).rgb;
        }
    }
    out.roughness = max(m.roughness, 0.05);
    out.metallic = m.metallic;
    out.occlusion = 1.0;
    if m.metallic_roughness_map >= 0 {
        let arm = sample_material_map(m.metallic_roughness_map, uv, dt, detiled, ddx, ddy, true);
        out.roughness = max(arm.g, 0.05);
        out.metallic = arm.b;
        // A packed AO/roughness/metal map: one read serves both slots.
        if m.occlusion_map == m.metallic_roughness_map {
            out.occlusion = arm.r;
        }
    }
    if m.occlusion_map >= 0 && m.occlusion_map != m.metallic_roughness_map {
        out.occlusion = sample_material_map(m.occlusion_map, uv, dt, detiled, ddx, ddy, true).r;
    }
    out.normal = n;
    if m.normal_map >= 0 {
        let t = sample_material_map(m.normal_map, uv, dt, detiled, ddx, ddy, true).xyz * 2.0 - 1.0;
        out.normal = n * max(t.z, 0.05) + (t_axis * t.x + b_axis * t.y) * m.normal_scale;
    }
    // Height around the map's own mean, like the surface's (see `fs_main`).
    // Without a height map the albedo stands in: mortar, cracks and soil are
    // darker than what stands proud of them often enough to shape an edge.
    out.height = 0.5;
    if m.height_map >= 0 {
        out.height += sample_material_map(m.height_map, uv, dt, detiled, ddx, ddy, true).r
            - textureSampleLevel(textures[m.height_map], default_sampler, uv, 7.0).r;
    } else if m.albedo_map >= 0 {
        let mean = m.base_color.rgb * textureSampleLevel(textures[m.albedo_map], default_sampler, uv, 7.0).rgb;
        out.height += dot(out.albedo - mean, vec3<f32>(0.5));
    }
    return out;
}

fn paint_layer_add(sum: ptr<function, PaintLayer>, s: PaintLayer, w: f32) {
    (*sum).albedo += s.albedo * w;
    (*sum).normal += s.normal * w;
    (*sum).roughness += s.roughness * w;
    (*sum).metallic += s.metallic * w;
    (*sum).occlusion += s.occlusion * w;
    (*sum).height += s.height * w;
}

/// A layer material projected in world space at `tiling` repeats per metre,
/// so one material keeps one texel density on every mesh whatever its UVs.
/// A flat wall or floor reads one plane; only a surface turned between axes
/// reads a second or third (weights below 0.12 are dropped, not sampled).
fn paint_layer(
    m: Material,
    tiling: f32,
    p: vec3<f32>,
    pdx: vec3<f32>,
    pdy: vec3<f32>,
    n: vec3<f32>,
    detiled: bool,
) -> PaintLayer {
    let an = abs(n);
    var w = an * an;
    w = w * w;
    w = w / (w.x + w.y + w.z);
    w = max(w - vec3<f32>(0.12), vec3<f32>(0.0));
    w = w / (w.x + w.y + w.z);
    var sum: PaintLayer;
    sum.albedo = vec3<f32>(0.0);
    sum.normal = vec3<f32>(0.0);
    sum.roughness = 0.0;
    sum.metallic = 0.0;
    sum.occlusion = 0.0;
    sum.height = 0.0;
    // Image-up is +Y on walls, so stains and courses stay upright.
    if w.y > 0.0 {
        paint_layer_add(&sum, paint_layer_plane(m, p.xz * tiling, pdx.xz * tiling, pdy.xz * tiling,
            vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), n, detiled), w.y);
    }
    if w.x > 0.0 {
        let flip = vec2<f32>(tiling, -tiling);
        paint_layer_add(&sum, paint_layer_plane(m, p.zy * flip, pdx.zy * flip, pdy.zy * flip,
            vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), n, detiled), w.x);
    }
    if w.z > 0.0 {
        let flip = vec2<f32>(tiling, -tiling);
        paint_layer_add(&sum, paint_layer_plane(m, p.xy * flip, pdx.xy * flip, pdy.xy * flip,
            vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), n, detiled), w.z);
    }
    sum.normal = normalize(sum.normal);
    return sum;
}

/// How much of a layer shows where `cover` of it is painted, the surface
/// under it stands `h_base` high and the layer `h_layer` (both 0..1).
///
/// The classic height blend: each side's height is offset by its share of the
/// paint and the taller one wins within a band. At `contrast` 0 the band is
/// as wide as the heights and this is a plain fade; toward 1 the heights
/// decide, so half-painted mud lies in the joints of a cobble and leaves the
/// stones proud, and the edge of a patch follows the texture instead of the
/// mesh's vertices.
fn paint_height_blend(cover: f32, h_base: f32, h_layer: f32, contrast: f32) -> f32 {
    let depth = 1.0 - 0.94 * contrast;
    let a = h_base * contrast + (1.0 - cover);
    let b = h_layer * contrast + cover;
    let top = max(a, b) - depth;
    let wa = max(a - top, 0.0);
    let wb = max(b - top, 0.0);
    // Pinned at the ends: unpainted is none of it, fully painted all of it.
    return max(wb / max(wa + wb, 1.0e-5) * smoothstep(0.0, 0.06, cover), smoothstep(0.94, 1.0, cover));
}

/// How much of a layer shows where its painted amount is `m` and the breakup
/// noise is `n` (~0.2..0.8). Full paint covers everything; half paint leaves
/// blotches where the noise is low, the way grime and rust really gather,
/// instead of a smooth gradient that betrays the vertex spacing.
fn paint_coverage(m: f32, n: f32) -> f32 {
    return saturate((m * 1.25 - n) * 4.0);
}

/// Blend the painted layer materials over the surface, in channel order.
///
/// Each channel that has a material in its slot header is a full PBR layer:
/// albedo, normal, roughness, metal, occlusion and height replace the
/// surface's by the blend weight. A layer set to *stain* instead keeps the
/// surface's own colour pattern, normal and relief and takes only the
/// layer's tone and some of its roughness: grime on wood grain, soot on
/// paint, a tide mark on a panel. The weight is the painted amount, limited
/// to the layer's slope range, broken up by world-space noise where it is
/// part-painted (so a low-poly wall's two rows of vertices still give ragged
/// patches), then sharpened against the height maps. `height` carries the
/// surface height from one layer to the next. Returns, per channel, whether
/// it was a material layer; the rest are left to `apply_vertex_weathering`.
fn apply_vertex_layers(
    surface: ptr<function, Surface>,
    slot: u32,
    mask: vec4<f32>,
    p: vec3<f32>,
    pdx: vec3<f32>,
    pdy: vec3<f32>,
    geo_normal: vec3<f32>,
    base_height: f32,
) -> vec4<f32> {
    var is_layer = vec4<f32>(0.0);
    var height = base_height;
    for (var c = 0u; c < 4u; c++) {
        let material_id = vertex_paint[slot + c];
        if material_id == PAINT_NO_LAYER {
            continue;
        }
        is_layer[c] = 1.0;
        let params = unpack4x8unorm(vertex_paint[slot + 8u + c]);
        let slope_lo = params.y * 2.0 - 1.0;
        let slope_hi = params.z * 2.0 - 1.0;
        var cover = mask[c]
            * smoothstep(slope_lo - 0.1, slope_lo + 0.05, geo_normal.y)
            * (1.0 - smoothstep(slope_hi - 0.05, slope_hi + 0.1, geo_normal.y));
        // The least cover at which the height blend can show any of this
        // layer over a surface standing `height` high. In
        // `paint_height_blend` the layer's side clears the band only when
        // cover > contrast * (0.94 + h_base - h_layer) / 2, and a layer's
        // mean-centred height stays under 1.15. Below that its maps need
        // not be read at all, and most of a patchy mask is below it.
        let floor_cover = max(0.004, 0.5 * params.x * (height - 0.21));
        let spread = 4.0 * cover * (1.0 - cover) * params.w;
        // The breakup noise tops out near 0.85: +0.84 * spread.
        if cover + 0.84 * spread < floor_cover {
            continue;
        }
        // Each layer gets its own noise, so two part-painted layers do not
        // land in the same blotches.
        let noise = weather_fbm(PAINT_ROT * p * bitcast<f32>(vertex_paint[slot + 12u + c])
            + vec3<f32>(f32(c) * 19.7));
        cover = saturate(cover + (noise - 0.5) * 2.4 * spread);
        if cover < floor_cover {
            continue;
        }
        // x: stain (0 replaces the surface, 1 only tones it); y: de-tile.
        let extra = unpack4x8unorm(vertex_paint[slot + 16u + c]);
        let layer = paint_layer(materials[material_id], bitcast<f32>(vertex_paint[slot + 4u + c]),
            p, pdx, pdy, geo_normal, extra.y > 0.5);
        let w = paint_height_blend(cover, height, layer.height, params.x);
        // A mid-grey layer leaves a stained surface as it was; its darks
        // darken and its lights (lime, dust) lift a little.
        let stained = (*surface).albedo * min(layer.albedo * 2.2, vec3<f32>(1.6));
        (*surface).albedo = mix((*surface).albedo, mix(layer.albedo, stained, extra.x), w);
        // What a stain leaves alone: the surface's own shape.
        let shape = w * (1.0 - extra.x);
        (*surface).normal = normalize(mix((*surface).normal, layer.normal, shape));
        (*surface).roughness = mix((*surface).roughness, layer.roughness, w * (1.0 - 0.5 * extra.x));
        (*surface).metallic = mix((*surface).metallic, layer.metallic, shape);
        // The layer's occlusion replaces the material's own, not GTAO's
        // share of `occlusion`.
        let occlusion = mix(micro_occlusion, layer.occlusion, shape);
        (*surface).occlusion = (*surface).occlusion / max(micro_occlusion, 0.05) * occlusion;
        micro_occlusion = occlusion;
        height = mix(height, layer.height, shape);
    }
    return is_layer;
}

/// Layer the built-in painted weathering over the material, before `f0` is
/// derived. `mask` has the channels that carry a layer material zeroed.
///
/// Values are measured albedos: soot and grime 0.06-0.12, settled dust
/// ~0.2, iron oxide from
/// orange (0.42, 0.17, 0.06) to dark scale (0.13, 0.06, 0.035), fresh blood
/// (0.20, 0.01, 0.01) drying to (0.075, 0.018, 0.012). Wetness darkens the
/// way `apply_wetness` does (Lekner & Dorf: the exponent rises with absorbed
/// water) and smooths the microsurface toward a water film.
fn apply_vertex_weathering(surface: ptr<function, Surface>, mask: vec4<f32>, p: vec3<f32>) {
    if max(max(mask.x, mask.y), max(mask.z, mask.w)) < 0.004 {
        return;
    }
    let broad = weather_fbm(p * 3.1);
    let fine = weather_noise(p * 21.0);
    // Coverage edges need noise off the value-noise lattice: sharpened, an
    // axis-aligned octave turns into visible squares. Rotated fbm does not.
    let speck = weather_fbm(PAINT_ROT * p * 7.0);

    // Grime gathers in specks and smears, not clouds: part of its breakup is
    // the fine noise, so a light coat reads as dirt rather than a stain.
    let dirt = paint_coverage(mask.x, mix(broad, speck, 0.4));
    if dirt > 0.0 {
        // Dust settles pale on what faces up; grime and soot stay dark on
        // walls and undersides.
        let up = saturate((*surface).normal.y);
        let grime = mix(vec3<f32>(0.085, 0.072, 0.056), vec3<f32>(0.24, 0.21, 0.17), up * 0.85)
            * (0.8 + 0.4 * fine);
        (*surface).albedo = mix((*surface).albedo, grime, dirt * 0.85);
        (*surface).roughness = mix((*surface).roughness, 0.92, dirt);
        (*surface).metallic = mix((*surface).metallic, 0.0, dirt);
    }

    let rust = paint_coverage(mask.y, mix(broad, speck, 0.45));
    if rust > 0.0 {
        let oxide = mix(vec3<f32>(0.42, 0.17, 0.06), vec3<f32>(0.13, 0.06, 0.035), fine);
        (*surface).albedo = mix((*surface).albedo, oxide, rust);
        (*surface).roughness = mix((*surface).roughness, 0.86, rust);
        (*surface).metallic = mix((*surface).metallic, 0.0, rust);
    }

    let blood = paint_coverage(mask.w, mix(speck, broad, 0.3));
    if blood > 0.0 {
        let dried = smoothstep(0.35, 0.75, broad);
        let stain = mix(vec3<f32>(0.20, 0.012, 0.01), vec3<f32>(0.075, 0.018, 0.012), dried);
        (*surface).albedo = mix((*surface).albedo, stain, blood);
        (*surface).roughness = mix((*surface).roughness, mix(0.22, 0.62, dried), blood);
        (*surface).metallic = mix((*surface).metallic, 0.0, blood);
    }

    // Water wicks: no blotching, just the painted gradient.
    let wet = saturate(mask.z);
    if wet > 0.0 {
        (*surface).albedo = pow(max((*surface).albedo, vec3<f32>(0.0)), vec3<f32>(1.0 + 0.8 * wet));
        (*surface).roughness = clamp(mix((*surface).roughness, 0.07, wet * 0.9), 0.015, 1.0);
    }
}

/// Editor preview of the raw mask: 1 = all channels (dirt brown, rust orange,
/// wet blue, blood red), 2..5 = one channel as grey.
fn vertex_paint_preview(mask: vec4<f32>, mode: u32) -> vec3<f32> {
    if mode >= 2u && mode <= 5u {
        return vec3<f32>(mask[mode - 2u]);
    }
    let base = vec3<f32>(0.06);
    return base
        + mask.x * vec3<f32>(0.45, 0.32, 0.18)
        + mask.y * vec3<f32>(0.9, 0.42, 0.08)
        + mask.z * vec3<f32>(0.1, 0.35, 0.9)
        + mask.w * vec3<f32>(0.85, 0.02, 0.05);
}

/// Phase CONTROL-O: project this froxel's decals onto the surface.
///
/// A deferred decal is a box. A pixel is inside one when its position, taken
/// into the decal's own space, lies within the unit cube — which is one
/// matrix multiply and three comparisons, and is why the *inverse* transform is
/// what the buffer carries.
///
/// Two fades, both necessary:
///
/// - **Edge fade** toward the box's faces, so a decal does not end on a hard
///   line at the limit of its own volume.
/// - **Angle fade** against the decal's own -Y axis. Without it a projection
///   aimed at the floor smears down every wall inside its box, which is the
///   characteristic failure of naïve deferred decals and the reason
///   `angle_fade_cos` is authored rather than fixed.
///
/// Applied in ascending priority so the highest-priority decal is applied last
/// and wins; the CPU sorts, so the shader does not have to.
fn apply_decals(surface: ptr<function, Surface>, world_pos: vec3<f32>, froxel: u32) {
    let count = decal_params.x;
    if count == 0u {
        return;
    }
    let bucket = decal_offsets[froxel];
    if bucket.count == 0u {
        return;
    }
    let geometric_normal = (*surface).normal;

    for (var i = 0u; i < bucket.count; i = i + 1u) {
        let index = decal_indices[bucket.offset + i];
        if index >= count {
            continue;
        }
        let decal = decals[index];

        let local = (decal.inv_transform * vec4<f32>(world_pos, 1.0)).xyz;
        if any(abs(local) > vec3<f32>(0.5)) {
            continue;
        }

        // The decal projects along its own -Y, so its UVs are the other two
        // axes and its facing is +Y in decal space taken back to the world.
        // `inv_transform` maps world to decal space; its 3x3 is S^-1 R^T, so
        // the transpose (its rows) carries a decal axis back out as R S^-1.
        // Multiplying a direction by the inverse itself instead returned world
        // up *in decal space*, which only equals the decal's +Y for decals
        // turned about the vertical: every wall decal failed the facing test
        // below and never drew, unless its wall happened to face -Z.
        let inv = decal.inv_transform;
        let axis = normalize(vec3<f32>(inv[0].y, inv[1].y, inv[2].y));
        let facing = dot(geometric_normal, axis);
        if facing <= decal.angle_fade_cos {
            continue;
        }
        let angle_weight = smoothstep(
            decal.angle_fade_cos, min(decal.angle_fade_cos + 0.25, 1.0), facing);

        // Edge fade: strongest at the centre of the box, zero at its faces.
        let edge = (vec3<f32>(0.5) - abs(local)) * 2.0;
        let edge_weight = smoothstep(0.0, 0.35, min(edge.x, min(edge.y, edge.z)));

        let uv = local.xz + vec2<f32>(0.5);
        var colour = decal.base_color;
        if decal.albedo_map >= 0 {
            colour *= textureSampleLevel(
                textures[decal.albedo_map], default_sampler, uv, 0.0);
        }
        let alpha = clamp(colour.a * angle_weight * edge_weight, 0.0, 1.0);
        if alpha <= 0.001 {
            continue;
        }

        // Wetness and grime darken what is there; paint and patches replace it.
        let decal_albedo = select(colour.rgb, (*surface).albedo * colour.rgb, decal.blend > 0.5);
        (*surface).albedo = mix((*surface).albedo, decal_albedo, alpha);
        (*surface).roughness = mix((*surface).roughness, decal.roughness, alpha);
        if decal.orm_map >= 0 {
            let orm = textureSampleLevel(
                textures[decal.orm_map], default_sampler, uv, 0.0);
            (*surface).roughness = mix((*surface).roughness, orm.g, alpha);
            (*surface).metallic = mix((*surface).metallic, orm.b, alpha);
        }
        if decal.normal_map >= 0 && decal.normal_strength > 0.0 {
            let tangent_normal =
                textureSampleLevel(textures[decal.normal_map], default_sampler, uv, 0.0).xyz
                * 2.0 - 1.0;
            // Built against the decal's own frame rather than the surface's:
            // a decal's normal map describes the decal, and re-deriving a
            // tangent basis from the surface would rotate it with whatever it
            // happened to land on.
            let n = axis;
            let t = normalize(vec3<f32>(inv[0].x, inv[1].x, inv[2].x));
            let b = cross(n, t);
            let mapped = normalize(t * tangent_normal.x + n * tangent_normal.z + b * tangent_normal.y);
            (*surface).normal = normalize(mix(
                (*surface).normal, mapped, alpha * decal.normal_strength));
        } else if decal.roughness < 0.1 {
            // A mirror-smooth decal with no relief of its own is a liquid
            // film: standing water fills the joints and lies level, so it
            // reflects as one sheet instead of scattering off every cobble.
            (*surface).normal = normalize(mix((*surface).normal, axis, alpha));
        }
    }
}

/// Highest mip index of the environment map (must match `IblPass::MIP_COUNT - 1`).
const ENV_MAX_MIP: f32 = 5.0;

/// `SOMNIUM_GI_CONTACT=1` (light_switches.rs, 4 Dec 2026): GTAO darkens the traced bounce by half (`gathered_light`).
/// The sky's share is bounded by `traced.contact` already; but in a room that bound never bites (a share of a twentieth
/// is under any contact), so where little sky comes in GTAO multiplies it: a table stands on its shadow. Off, nothing changes.
const GI_CONTACT_BOUNCE: bool = false;
/// `SOMNIUM_NIGHT_TRACED=1`: by night (the sun more than 6 degrees under, renderer.rs's restir record) the traced
/// ray goes to the planet or the moon and the night's light takes its shadow; without it that light came through
/// every roof and wall. Off, nothing changes.
const NIGHT_TRACED: bool = false;
/// `SOMNIUM_FROM_EYE` (light_switches.rs; lane engine, 27 Dec 2026, after lane player's patch): the corners of all that is
/// not terrain are taken from the eye with the origins subtracted FIRST. In world metres 15 km out f32 has steps of 1 mm,
/// and a face looked at from half a metre snapped to that grid. Visibility, shading, velocity and transparent draw the
/// same point by the same sum. Terrain keeps the old one: its tiles meet on one rounding. Off, nothing changes.
const FROM_EYE: bool = false;
/// Of `SOMNIUM_FROM_EYE`'s sums, always on for one thing alone: the player's own body (instance.rs `FIRST_PERSON`, 2 Jan 2027).
const FIRST_PERSON: u32 = 0x800u;

/// `SOMNIUM_CALM_GLINTS` (light_switches.rs; lane program, 31 Dec 2026): polished metal's glint is widened by how far its
/// normal turns from this pixel to the next (Tokuyoshi and Kaplanyan 2019, "Improved Geometric Specular Antialiasing").
/// A blade's ground edge is narrower than a pixel: the sun caught it in one picture and missed it in the next, a row of
/// white dots that jumped along the edge of a sword held still. Off, nothing changes.
const CALM_GLINTS: bool = false;

/// `SOMNIUM_NIGHT_FILL=<0..16>` (light_switches.rs; lane engine, 26 Dec 2026), beside NIGHT_TRACED: where the ray to the
/// planet is blocked, the sky's light comes this many times stronger again. The ring spans the whole sky and no single
/// ray stands for it, so walls in shadow fell to black. It goes through the traced sky's share: a closed room stays dark.
const NIGHT_FILL: f32 = 0.0;
var<private> night_fill: f32 = 1.0;
/// `SOMNIUM_IMPOSTOR_LEAF_FRESNEL=1` (sunscar-foliage-render, 17 Dec 2026): a cut-out the wind bends, a far tree's
/// impostor, takes the leaf card's bounded Fresnel too (`brdf_leaf_card` in fs_main). Off, nothing changes.
const IMPOSTOR_LEAF_FRESNEL: bool = false;
/// `SOMNIUM_IMPOSTOR_CROWN_SHADE=<density>` (22 Dec 2026): how thick a far tree's crown is to the sun, 0 for off. At the
/// card itself its own crossed cards stand in the shadow map's way, and a crown's edge thrown down an upright flat card
/// is drawn out into dark streaks. So the map is asked from outside the crown, where only other things shade it, and the
/// crown shades itself as one soft ellipsoid (`impostor_crown`).
const IMPOSTOR_CROWN_SHADE: f32 = 0.0;
/// `SOMNIUM_IMPOSTOR_CROWN_SKY=1` (lane engine, 29 Dec 2026), with IMPOSTOR_CROWN_SHADE: seen towards the sun a wood of far
/// trees was flat grey discs (c296): their cards let no sun through and took the sky's light alike from top to foot. The
/// crown's thin edge lets the sun through, and the sky falls through the crown from above: light on top, dark beneath.
const IMPOSTOR_CROWN_SKY: bool = false;
/// `SOMNIUM_STEADY_STREAKS=1` (lane engine, 25 Dec 2026): rain streaks, the damp line and a far face's beds take their
/// pattern from the place alone. Off, they measure along the wall from the world's origin, 7,500 m off in the city: a
/// triangle whose normal leans 0.001 more than its neighbour's shifted its streaks by 7 m, so they broke at its edges.
const STEADY_STREAKS: bool = false;
/// `SOMNIUM_LIVING_FACES=1` (lane engine, 28 Dec 2026, after lane player's list): hair takes the sky along its strands
/// (`hair_sky`), and an eye has a clear wet coat over its iris (`eye_coat`). Off, hair in the shade is a dull mat and an
/// eye has one roughness for the iris and the tear film over it.
const LIVING_FACES: bool = false;

/// For `at` on a far tree's impostor, `to_sun` a unit vector: x, metres towards the sun until it is clear of the crown's
/// cards; y, how much crown lies on the way, in crown radii (1 from its middle, 2 right through). Every impostor card is
/// one upright rectangle in two triangles, each with the rectangle's diagonal for its longest edge, and the cards cross
/// at its middle, so any one triangle gives the crown's centre and size (all 58 files, 22 Dec 2026).
fn impostor_crown(at: vec3<f32>, p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, to_sun: vec3<f32>) -> vec2<f32> {
    var a = p0;
    var b = p1;
    if distance(p1, p2) > distance(a, b) { a = p1; b = p2; }
    if distance(p2, p0) > distance(a, b) { a = p2; b = p0; }
    let half = (b - a) * 0.5;
    let from_centre = at - (a + b) * 0.5;
    // The sphere through the cards' corners holds them all.
    let along = dot(from_centre, to_sun);
    let clear = sqrt(max(along * along + dot(half, half) - dot(from_centre, from_centre), 0.0)) - along;
    // The ellipsoid within the rectangle turned about its upright: a chord of the unit sphere once scaled.
    let radii = max(vec3<f32>(length(half.xz), abs(half.y), length(half.xz)), vec3<f32>(0.1));
    let q = from_centre / radii;
    let d = normalize(to_sun / radii);
    let m = dot(q, d);
    let root = sqrt(max(m * m + 1.0 - dot(q, q), 0.0));
    return vec2<f32>(max(clear, 0.0), max(root - m, 0.0) - max(-root - m, 0.0));
}

// Pipeline overrides. The compact PSO (Island, hex/POM off, ReSTIR sun)
// sets these false so DXC deletes PCSS/contact/clipmap/debug from the
// shader. Runtime `shading_mode` bits cannot do that.
override enable_pcss: bool = true;
override enable_contact: bool = true;
override enable_clipmap: bool = true;

/// Phase TSUSHIMA-F1: how hard micro-shadowing is allowed to bite.
///
/// Unity HDRP exposes the same control and ships it at zero, leaving artists
/// to dial it up; the technique is a look, not a law. Measured here at 1.0 it
/// removed 39% of terrain radiance at an 8-degree sun — most of which was the
/// wrong AO being fed in, but not all of it, because at a grazing sun `N.L` is
/// small over the whole landscape and this term is a function of `N.L`.
override micro_shadow_opacity: f32 = 1.0;

/// Phase TSUSHIMA-E: screen-space geometric specular antialiasing.
///
/// A pipeline override rather than a `shading_mode` bit because, unlike the F
/// terms, this one is two derivative instructions on a vector — cheap, but
/// derivatives are the one thing worth being able to compile out entirely.
override enable_specular_aa: bool = true;

/// Tokuyoshi & Kaplanyan's published constants: sigma^2 = 1/(2*pi), kappa = 0.18.
const SPEC_AA_SIGMA2: f32 = 0.15915494;
const SPEC_AA_KAPPA: f32 = 0.18;

/// Occlusion at the scale micro-shadowing is actually about: **the material's
/// own AO map, and nothing else.**
///
/// Not GTAO, and not TSUSHIMA-C's sky visibility. This took two goes to get
/// right and the second failure is the instructive one.
///
/// `micro_shadow` is a **hard cutoff** — `saturate(N.L + 2ao^2 - 1)`. Feeding a
/// hard cutoff a screen-space quantity means every wobble in GTAO's estimate
/// becomes a *visible edge in direct sunlight*, and feeding it an interpolated
/// vertex normal means the cutoff traces the mesh triangulation. Together they
/// produced exactly that: dark blotches following GTAO, and triangular facets
/// following the mesh, both worst on open sunlit hillsides where there is no
/// micro-relief to justify either.
///
/// The material AO is the right input because it is what the term was designed
/// against: a texture-scale record of relief below the pixel footprint, which
/// is the only thing "micro-shadowing" is meant to describe. GTAO belongs to
/// the ambient term, where it already is.
var<private> micro_occlusion: f32 = 1.0;
override enable_debug: bool = true;

// Phase DOOM-B ablation. 0 = normal; 1 sky, 2 mesh, 3 foliage, 4 terrain shade
// and everything else returns black. `SOMNIUM_SHADE_ABLATE` drives it and the
// codes match `pass::shading::ablate`.
//
// This deliberately produces a wrong image. It exists because DOOM-A proved the
// shading pass runs exactly one fragment per pixel, so its 25.8 ms on Coastal
// ground is entirely per-pixel cost — and the only way to attribute that cost to
// a class of pixel is to run one class at a time and time it. §17.7 measured 25D
// the same way, through a debug shader, for the same reason: there was no other
// instrument that could answer the question.
//
// It measures *execution* cost, not occupancy cost. A class that early-outs here
// still contributes its registers to the pipeline's high-water mark, so the sum
// of the ablated timings will come out *below* the un-ablated total. That gap is
// the occupancy tax, and it is the part DOOM-C's separate pipelines recover on
// top of the execution savings.
override shade_ablate: u32 = 0u;

/// The one kind of surface this pipeline shades, by the codes below, or 0 for all (pass/surface_kind.rs): the depth test
/// gives it no other pixel. What stands beside one, in the four the card works on together, may be of another kind: it
/// runs this kind's code for its derivatives and is never written.
override shade_kind: u32 = 0u;

// Whether this pipeline writes the surface for the path tracer (29 Oct 2026). False in the depth split's near and
// aerial pipelines (shading.rs `make_pipeline`): they rely on early-Z to skip the half of the screen the other owns,
// and a storage write anywhere in the shader makes the driver test depth late, so both would shade every pixel. The
// split never runs under the tracer (renderer.rs), so the writes are dead code there and the compiler drops them.
override path_surface: bool = true;

const ABLATE_OFF:     u32 = 0u;
const ABLATE_SKY:     u32 = 1u;
const ABLATE_MESH:    u32 = 2u;
const ABLATE_FOLIAGE: u32 = 3u;
const ABLATE_TERRAIN: u32 = 4u;

/// Scale applied to image-based ambient (Phase 25M-2).
///
/// Set to 1.0 (physically correct). Screen-space ambient occlusion (GTAO),
/// ReSTIR GI, and Lagarde specular occlusion now handle the shadowing of sky
/// light in creases and occluded regions, so the old 0.35 scale-back fudge
/// is no longer required.


/// Parallax-occlusion mapping for a mesh material with a height map.
///
/// Marches the height field along the view ray below the surface and returns
/// the UV where the ray meets it. Built on the triangle's own world-space
/// `dP/du` and `dP/dv`, not the shading TBN, so it is independent of the
/// normal-map handedness convention and `depth_m` is a real depth in metres
/// whatever the mesh's UV density.
///
/// `view_ws` points from the surface to the eye. Heights are white = high, so
/// the relief carves down to `depth_m` below the triangle's plane. Returns
/// `uv` unchanged when the view is edge-on or the step would be degenerate.
fn parallax_uv(
    map: i32,
    uv: vec2<f32>,
    view_ws: vec3<f32>,
    normal: vec3<f32>,
    dpdu: vec3<f32>,
    dpdv: vec3<f32>,
    depth_m: f32,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
) -> vec2<f32> {
    let vn = dot(view_ws, normal);
    if vn <= 0.02 {
        return uv;
    }
    let lateral = view_ws - normal * vn;
    // Where a full-depth descent along the view ray lands, in UV.
    let travel = -lateral * (depth_m / max(vn, 0.12));
    let full = vec2<f32>(
        dot(travel, dpdu) / max(dot(dpdu, dpdu), 1.0e-12),
        dot(travel, dpdv) / max(dot(dpdv, dpdv), 1.0e-12),
    );
    if dot(full, full) < 1.0e-12 {
        return uv;
    }
    // Grazing views need more layers; head-on views barely move. Bounded for
    // cost: streets and walls within 30 m all run this.
    let steps = mix(18.0, 6.0, clamp(vn, 0.0, 1.0));
    let step_uv = full / steps;
    let layer_step = 1.0 / steps;
    var cur = uv;
    var layer = 0.0;
    var depth = 1.0 - textureSampleGrad(textures[map], default_sampler, cur, ddx, ddy).r;
    for (var i = 0; i < 20; i = i + 1) {
        if layer >= depth || layer >= 1.0 {
            break;
        }
        cur = cur + step_uv;
        layer = layer + layer_step;
        depth = 1.0 - textureSampleGrad(textures[map], default_sampler, cur, ddx, ddy).r;
    }
    // Refine between the last two samples by intersecting their depth segments.
    let prev = cur - step_uv;
    let after = depth - layer;
    let before = (1.0 - textureSampleGrad(textures[map], default_sampler, prev, ddx, ddy).r) - (layer - layer_step);
    let w = clamp(after / (after - before + 1.0e-6), 0.0, 1.0);
    return mix(cur, prev, w);
}

/// Interior mapping, for a window whose colour map is the room behind it as
/// seen through a pinhole `2 * depth_m` in front of the glass, framing the
/// window exactly (the Town's shop windows, rendered in Blender). The view ray
/// carries on through the glass into a box `depth_m` deep whose mouth is the
/// UV square; wherever it meets the box (back wall, side walls, floor or
/// ceiling) that point is projected back through the pinhole into the image,
/// so every face of the room is the rendered room, in perspective, from any
/// angle. (An orthographic back-wall image painted the box's other faces with
/// its blurred edge colour: a band that slid up and down over the shelves as
/// the camera moved.) Returns the UV to read and a brightness (1: the image
/// carries the room's own light).
fn interior_uv(
    uv: vec2<f32>,
    view_ws: vec3<f32>,
    normal: vec3<f32>,
    dpdu: vec3<f32>,
    dpdv: vec3<f32>,
    depth_m: f32,
) -> vec3<f32> {
    let vn = dot(view_ws, normal);
    if vn <= 1.0e-3 {
        return vec3<f32>(uv, 1.0);
    }
    // UV per metre along the ray, which runs from the eye on into the room.
    let s = vec2<f32>(
        dot(-view_ws, dpdu) / max(dot(dpdu, dpdu), 1.0e-12),
        dot(-view_ws, dpdv) / max(dot(dpdv, dpdv), 1.0e-12),
    );
    let t_back = depth_m / vn;
    let wall = select(vec2<f32>(0.0), vec2<f32>(1.0), s > vec2<f32>(0.0));
    let t_side = select(vec2<f32>(1.0e9), (wall - uv) / s, abs(s) > vec2<f32>(1.0e-9));
    let t = min(t_back, min(t_side.x, t_side.y));
    let hit = clamp(uv + s * t, vec2<f32>(0.0), vec2<f32>(1.0));
    let z = clamp(t * vn, 0.0, depth_m); // metres behind the glass
    let pinhole = 2.0 * depth_m;
    let img = vec2<f32>(0.5) + (hit - vec2<f32>(0.5)) * (pinhole / (pinhole + z));
    return vec3<f32>(clamp(img, vec2<f32>(0.001), vec2<f32>(0.999)), 1.0);
}

/// Perspective-correct barycentric at an NDC sample (Phase 25N).
fn vis_barycentric(
    ndc0: vec2<f32>, ndc1: vec2<f32>, ndc2: vec2<f32>,
    c0w: f32, c1w: f32, c2w: f32,
    sample_ndc: vec2<f32>,
) -> vec3<f32> {
    let det = (ndc1.y - ndc2.y) * (ndc0.x - ndc2.x) + (ndc2.x - ndc1.x) * (ndc0.y - ndc2.y);
    let w0 = ((ndc1.y - ndc2.y) * (sample_ndc.x - ndc2.x) + (ndc2.x - ndc1.x) * (sample_ndc.y - ndc2.y)) / det;
    let w1 = ((ndc2.y - ndc0.y) * (sample_ndc.x - ndc2.x) + (ndc0.x - ndc2.x) * (sample_ndc.y - ndc2.y)) / det;
    let w2 = 1.0 - w0 - w1;
    var bary = vec3<f32>(w0 / c0w, w1 / c1w, w2 / c2w);
    return bary / (bary.x + bary.y + bary.z);
}

/// Barycentrics of where the camera ray through `sample_ndc` meets the plane of the triangle `p0 p1 p2` (world
/// space, or from the eye: `origin` is where the eye stands in it). For gradients: `vis_barycentric` divides each vertex by its w, and a long triangle with a vertex near or
/// behind the eye (a 7.9 m corridor wall panel reaching past the player, 16 Oct) puts that vertex at an enormous NDC,
/// so the difference between two neighbouring pixels' barycentrics was rounding noise: a mip chosen afresh per row
/// and column, a plaid on the Office's entry wall. The ray form has no such division. `None` when the ray runs
/// along the plane.
fn ray_barycentric(p0: vec3<f32>, p1: vec3<f32>, p2: vec3<f32>, origin: vec3<f32>, sample_ndc: vec2<f32>) -> vec4<f32> {
    // From the eye itself, with a camera-relative direction: every ray of a perspective view starts at the eye
    // (this runs only for a vertex within a metre of the eye's plane, which an orthographic view never has), and
    // `inv_view_proj`'s columns cancel 15 km out (at x -15408: 154087.6 against -154103.0, ulp 2^-6), so a
    // direction built through it snapped every 21.6 px at 2560 wide: the "blocky ground" (Sunscar, 5 Nov 2026).
    // Depth 1 is the near plane (reversed-Z): a point on the ray, camera-relative, so the ray's direction.
    let on_ray = view.inv_view_proj_rel * vec4<f32>(sample_ndc, 1.0, 1.0);
    let dir = on_ray.xyz / on_ray.w;
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pv = cross(dir, e2);
    let det = dot(e1, pv);
    if abs(det) < 1e-20 {
        return vec4<f32>(0.0);
    }
    let tv = origin - p0;
    let u = dot(tv, pv) / det;
    let v = dot(dir, cross(tv, e1)) / det;
    return vec4<f32>(1.0 - u - v, u, v, 1.0);
}

/// Analytic fit to the split-sum BRDF integration term (Karis' mobile
/// approximation, via Lazarov). Avoids shipping and binding a 2-D LUT for what
/// is a smooth two-parameter function.
fn env_brdf_approx(f0: vec3<f32>, roughness: f32, n_dot_v: f32) -> vec3<f32> {
    // Phase TSUSHIMA-F: the fit itself moved to `brdf.wgsl` as `env_brdf_ab`,
    // because `ab` is what the multiple-scattering terms need and this
    // function used to compute it one line before discarding it.
    let ab = env_brdf_ab(roughness, n_dot_v);
    return f0 * ab.x + ab.y;
}

/// Light transmitted through a thin, two-sided surface (Phase 24S/25M-2).
///
/// Frostbite's approximation (Barré-Brisebois & Bouchard). A real subsurface
/// solve is out of scope, but the visual signature of translucency is
/// specific and cheap to reproduce: light leaving the *far* side of a thin
/// surface, spread by scattering, brightest when the viewer looks almost
/// straight into the source through the material.
///
/// This is what the foliage has been missing all along. Leaves lit only by
/// reflection stay flat and dark no matter how correct their albedo is —
/// which is exactly the symptom the grass has shown since Phase 17. A backlit
/// leaf glowing green is most of what makes vegetation read as alive.
fn transmitted_light(
    surface: Surface,
    light_dir: vec3<f32>,
    light_color: vec3<f32>,
    transmission: f32,
) -> vec3<f32> {
    if transmission <= 0.0 {
        return vec3<f32>(0.0);
    }

    // UE's two-sided foliage model: ordinary reflection remains on the front,
    // while a wrapped and energy-bounded lobe carries light through the back.
    // There is intentionally no constant ambient term; that old term produced
    // albedo-tinted glow even when no light crossed the leaf.
    const WRAP: f32 = 0.5;
    let back_wrap = saturate((-dot(surface.normal, light_dir) + WRAP)
        / ((1.0 + WRAP) * (1.0 + WRAP)));
    let view_scatter = pow(saturate(dot(surface.view_dir, -light_dir)), 4.0);
    let scatter = mix(0.35, 1.0, view_scatter);

    return light_color * surface.albedo * transmission * back_wrap * scatter;
}

/// What scattering under skin adds to a direct light's diffuse term
/// (`Material.subsurface`, glTF extras `somnium_subsurface`).
///
/// A real subsurface solve gathers light over an area of the surface; this
/// pass shades one point. What that solve looks like at one point is known,
/// though (Penner's pre-integrated skin): the light does not stop at the
/// shadow edge but runs past it, red furthest, because red travels furthest
/// through flesh. So the diffuse term is wrapped round the terminator by a
/// different amount for each colour, and this returns the wrapped term less
/// the plain one: nothing where the surface faces the light, a reddening band
/// at and past the edge. Unshadowed; the caller asks `skin_visibility`.
fn skin_scatter(surface: Surface, light_dir: vec3<f32>, scatter: f32) -> vec3<f32> {
    let n_dot_l = dot(surface.normal, light_dir);
    let wrap = vec3<f32>(0.60, 0.24, 0.12) * scatter;
    let wrapped = saturate((vec3<f32>(n_dot_l) + wrap) / (vec3<f32>(1.0) + wrap));
    let kd = (vec3<f32>(1.0) - surface.f0) * (1.0 - surface.metallic);
    return surface.albedo * kd * (wrapped - vec3<f32>(saturate(n_dot_l))) * (0.8 / 3.14159265);
}

/// The colour a strand gives to what it throws back: its own, at full strength.
fn hair_hue(albedo: vec3<f32>) -> vec3<f32> {
    return albedo / max(max(albedo.r, max(albedo.g, albedo.b)), 0.02);
}

/// The highlight that runs across hair (`Material.flags & 16u`, glTF extras
/// `somnium_hair`).
///
/// Hair is drawn as cards, and a card's normal says nothing of the thousand
/// cylinders painted on it. What a head of hair is known by is the band of
/// light that lies across the strands, and that depends on the strand's
/// direction, not on a surface normal (Kajiya and Kay). `strand` is that
/// direction: the card's `uv.y`, root to tip. Two bands, as hair has
/// (Marschner): a narrow white one off the strand's surface, shifted toward
/// the tip, and a wider one in the hair's own colour from light that went
/// through the strand, shifted toward the root. Added to the card's ordinary
/// shading; unshadowed, like every lobe here.
fn hair_strand(surface: Surface, strand: vec3<f32>, light_dir: vec3<f32>) -> vec3<f32> {
    let h = normalize(light_dir + surface.view_dir);
    let off_surface = normalize(strand + surface.normal * 0.10);
    let through = normalize(strand - surface.normal * 0.22);
    let a = dot(off_surface, h);
    let b = dot(through, h);
    let white = pow(sqrt(max(1.0 - a * a, 0.0)), 110.0);
    let coloured = pow(sqrt(max(1.0 - b * b, 0.0)), 40.0);
    // Hair is lit further round than a wall is: light gets in between strands.
    let lit = saturate(dot(surface.normal, light_dir) * 0.65 + 0.35);
    return (vec3<f32>(0.020) * white + surface.albedo * 0.45 * coloured) * lit;
}

/// The same two bands from the sky, which has no one direction: what a strand mirrors is a cone round it, read from the
/// rough levels of the sky's cube. The factors are `hair_strand`'s lobes summed over that cone. Call it after
/// `evaluate_ibl`, which notes how much of the sky is seen here (`gi_sky_seen`).
fn hair_sky(surface: Surface, strand: vec3<f32>) -> vec3<f32> {
    let v = surface.view_dir;
    // A strand is a cylinder: the side of it that faces the eye, whatever way its card lies.
    let across = normalize(v - strand * dot(v, strand) + surface.normal * 0.05);
    let sheen = normalize(reflect(-v, normalize(across + strand * 0.10)) + surface.normal * 0.5);
    let through = normalize(reflect(-v, normalize(across - strand * 0.22)) + surface.normal);
    let sky = textureSampleLevel(env_cube, env_sampler, sheen, 0.55 * ENV_MAX_MIP).rgb * 0.019 * mix(vec3<f32>(1.0), hair_hue(surface.albedo), 0.6)
        + textureSampleLevel(env_cube, env_sampler, through, 0.8 * ENV_MAX_MIP).rgb * surface.albedo * 0.7;
    return sky * light.ibl_intensity * surface.occlusion * gi_sky_seen;
}

/// The tear film and cornea over an iris: smooth (the mesh's own normal, not the iris' relief) and clear.
/// Index 1.38, so 2.5 % seen straight on.
fn eye_coat(surface: Surface, smooth_normal: vec3<f32>) -> Surface {
    var coat = surface;
    coat.normal = smooth_normal;
    coat.albedo = vec3<f32>(0.0);
    coat.metallic = 0.0;
    coat.f0 = vec3<f32>(0.0255);
    coat.roughness = 0.05;
    return coat;
}

/// Where on the eye's sheet the look through the cornea (index 1.336) meets the iris, a flat disc `CORNEA_DEEP` mm under
/// the middle and nothing under at its rim. The sheet: pupil at .5, .5, one mm of the ball 1/34 of uv. `v`: to the eye, in the
/// frame tangent (+u), bitangent (-v), smooth normal. That normal leans off the gaze by one radian in `CORNEA_LEAN` mm;
/// the disc does not lean with it, or a round ball would show its pupil smaller, where a real cornea shows it larger.
const CORNEA_DEEP: f32 = 2.0;
const CORNEA_LEAN: f32 = 7.8;
fn cornea_uv(uv: vec2<f32>, v: vec3<f32>) -> vec2<f32> {
    let p = (uv - vec2<f32>(0.5)) * vec2<f32>(34.0, -34.0);
    let r = length(p);
    if r >= 6.1 { return uv; }
    let e = p / max(r, 1.0e-4);
    let c = cos(r / CORNEA_LEAN);
    let s = sin(r / CORNEA_LEAN);
    let q = -v.xy / 1.336;
    let z = sqrt(1.0 - dot(q, q));
    let o = dot(q, e);
    let shift = (q + e * (c * o - s * z - o)) / max(c * z + s * o, 0.4) * CORNEA_DEEP * (1.0 - r * r / 37.21);
    return uv + shift * vec2<f32>(1.0, -1.0) / 34.0;
}

/// The light an eye always has in it (`Material.flags & 8u`, glTF extras
/// `somnium_eye`).
///
/// A cornea is a wet, nearly perfect mirror, and a face reads as alive by the
/// one small bright reflection in each eye. Under the lamps a room actually
/// has, which are overhead, that reflection falls on the upper lid or nowhere,
/// and the eyes go dead: which is why a film keeps a small lamp by the lens
/// for nothing but this. So does this: a lamp that is not in the scene, up
/// and to the side of the viewer, seen only as its reflection in an eye, and
/// as bright as the eye's own surroundings (`surround`, the ambient light
/// leaving it) so that it is a glint in a lit room and nearly nothing in a
/// dark one.
fn eye_glint(surface: Surface, smooth_normal: vec3<f32>, surround: vec3<f32>) -> vec3<f32> {
    let side = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), surface.view_dir) + vec3<f32>(1.0e-4, 0.0, 0.0));
    // A little above and beside the line of sight: higher, and its reflection falls under the upper lid.
    let lamp = normalize(surface.view_dir * 0.92 + vec3<f32>(0.0, 0.16, 0.0) + side * 0.30);
    let h = normalize(lamp + surface.view_dir);
    // The tear film's own normal, as `eye_coat`: on the iris' relief the one light broke into glitter.
    let n_dot_h = saturate(dot(smooth_normal, h));
    let level = dot(surround, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec3<f32>(1.0, 0.98, 0.95) * pow(n_dot_h, 350.0) * (level * 40.0 + 0.01);
}

/// The sky in the wet coat. Not by `evaluate_ibl_specular`: at the coat's roughness three quarters of that came from the
/// cube's sharpest level, which is the bare sky without its clouds and with the sun in it (ibl.rs `set_cloud_capture`).
/// Under a grey deck both eyes were blue-white mirrors, and with the sun behind him their corners were white. Level 1 has
/// the clouds; what stands far over the sky's mean is the sun, whose image `eye_coat` takes beside this, with its shadow.
fn eye_sky(surface: Surface, smooth_normal: vec3<f32>) -> vec3<f32> {
    let n_dot_v = max(dot(smooth_normal, surface.view_dir), 1e-4);
    let sky = textureSampleLevel(env_cube, env_sampler, reflect(-surface.view_dir, smooth_normal), 1.0).rgb;
    let mean = textureSampleLevel(env_cube, env_sampler, smooth_normal, ENV_MAX_MIP).rgb;
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let held = min(1.0, 3.0 * dot(mean, luma) / max(dot(sky, luma), 1e-4));
    return sky * env_brdf_approx(vec3<f32>(0.0255), 0.05, n_dot_v)
        * (held * specular_occlusion(n_dot_v, surface.occlusion, 0.05) * gi_sky_seen);
}

/// What an eye mirrors besides the sun: `eye_glint`; living, the sky in its wet coat and the light by the lens as a
/// photograph shows it. `place`: where on the ball this pixel lies, mm from the pupil along the tangent and up the
/// bitangent. The lamp stands on the side the eye looks to, further off the lens the more the eye is seen from aside, so
/// its image stays on the cornea to 60 degrees. It is small and round with an edge, and as bright on the iris as on the
/// pupil, for a mirror does not ask what lies behind it: by the light round about, not by what the pixel sends back.
fn eye_mirror(surface: Surface, smooth_normal: vec3<f32>, tbn: mat3x3<f32>, place: vec2<f32>, surround: vec3<f32>) -> vec3<f32> {
    if !LIVING_FACES {
        return eye_glint(surface, smooth_normal, surround);
    }
    // The sky's cube has no land in it: an eye that looks level mirrored the bright horizon where houses, trees and ground
    // stand, and under a white deck both eyes were silver. Land is taken as a seventh of the sky; the brow hides what is high.
    let up = reflect(-surface.view_dir, smooth_normal).y;
    let open = mix(0.15, 1.0, smoothstep(0.05, 0.35, up)) * (1.0 - 0.85 * smoothstep(0.5, 0.85, up));
    let coat = eye_sky(surface, smooth_normal) * (light.ibl_intensity * open);
    let r = length(place);
    if r >= 6.1 {
        return coat;
    }
    let e = place / max(r, 1.0e-4);
    let lean = r / CORNEA_LEAN;
    let gaze = smooth_normal * cos(lean) - (tbn[0] * e.x + tbn[1] * e.y) * sin(lean);
    let side = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), surface.view_dir) + vec3<f32>(1.0e-4, 0.0, 0.0));
    let aside = dot(gaze, side);
    let lamp = normalize(surface.view_dir * 0.92 + vec3<f32>(0.0, 0.16, 0.0)
        + side * (clamp((aside + 0.15) * 8.0, -1.0, 1.0) * mix(0.30, 0.67, smoothstep(0.45, 0.85, abs(aside)))));
    let sky = textureSampleLevel(env_cube, env_sampler, smooth_normal, ENV_MAX_MIP).rgb * light.ibl_intensity;
    let falls = dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722)) * surface.occlusion * gi_sky_seen;
    return coat + vec3<f32>(1.0, 0.98, 0.95) * (smoothstep(0.9973, 0.9984, dot(smooth_normal, normalize(lamp + surface.view_dir)))
        * (1.0 - smoothstep(5.6, 6.1, r)) * falls * 3.2);
}

/// Specular occlusion from baked AO (Lagarde & de Rousiers).
///
/// Ambient occlusion describes hemispherical visibility, so applying it
/// unchanged to a mirror-like reflection is wrong. This narrows it by view
/// angle and roughness: grazing, rough surfaces in a crevice lose most of
/// their reflection, while a smooth surface facing you keeps its highlight.
///
/// This is what was making foliage read blue-grey. Grass albedo is a dark
/// olive, so the 4% Fresnel sheen of an unoccluded sky reflection was a large
/// fraction of the blade's final colour, and the sky is blue.
fn specular_occlusion(n_dot_v: f32, ao: f32, roughness: f32) -> f32 {
    return saturate(pow(n_dot_v + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

// ── Authored weathering (TOWN-W) ─────────────────────────────────────────────
//
// A tiled scan repeats and stays as clean as the day it was photographed. Real
// masonry, render and painted timber are uneven in colour across a whole wall,
// streaked where rain runs off ledges, dark and damp at the foot, and grimy on
// every upward face. `Material.weathering` (0..1, glTF material extras
// `somnium_weathering`) adds those in *world* space, so the variation runs
// across neighbouring meshes and never repeats with the texture. 0 leaves the
// scan untouched, which is every material that does not ask for it.
/// Value noise over the lattice hash `fract(q.x * q.y * q.z * (q.x + q.y + q.z))`, where each part of `q` depends on
/// its own axis alone: two values an axis serve all eight corners.
fn weather_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = fract(i * 0.3183099 + vec3<f32>(0.71, 0.113, 0.419)) * 17.0;
    let b = fract((i + 1.0) * 0.3183099 + vec3<f32>(0.71, 0.113, 0.419)) * 17.0;
    // The four corners of a z face: (0,0), (1,0), (0,1), (1,1).
    let x = vec4<f32>(a.x, b.x, a.x, b.x);
    let y = vec4<f32>(a.y, a.y, b.y, b.y);
    let near = fract(x * y * a.z * (x + y + a.z));
    let far = fract(x * y * b.z * (x + y + b.z));
    let face = mix(near, far, u.z);
    let edge = mix(face.xy, face.zw, u.y);
    return mix(edge.x, edge.y, u.x);
}

fn weather_fbm(p: vec3<f32>) -> f32 {
    return 0.5 * weather_noise(p) + 0.3 * weather_noise(p * 2.03 + 11.0) + 0.2 * weather_noise(p * 4.07 + 23.0);
}

/// Texture de-tiling (material `detile`), after Quilez, "Texture repetition",
/// technique 3. A low-frequency noise over UV picks one of eight offsets per
/// region; every map is read at its region's offset and at the next one's and
/// the two are blended across the band where the noise steps, so a scan's
/// stains and blotches stop repeating in a grid. Offsets are constant within a
/// region, so the plain UV's gradients stay valid. `t` is refined from the
/// albedo pair (the blend favours the darker read, which hides the seam) and
/// then shared by every map so they stay registered.
struct Detile {
    a: vec2<f32>,
    b: vec2<f32>,
    f: f32,
    t: f32,
}

fn detile_uv(uv: vec2<f32>) -> Detile {
    let l = weather_noise(vec3<f32>(uv * 0.45, 0.5)) * 8.0;
    let i = floor(l);
    var d: Detile;
    d.a = uv + sin(vec2<f32>(3.0, 7.0) * i);
    d.b = uv + sin(vec2<f32>(3.0, 7.0) * (i + 1.0));
    d.f = l - i;
    d.t = smoothstep(0.2, 0.8, d.f);
    return d;
}

/// One material map at `uv`: de-tiled, with analytic gradients, or implicit.
fn sample_material_map(
    map: i32,
    uv: vec2<f32>,
    d: Detile,
    detiled: bool,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
    analytic: bool,
) -> vec4<f32> {
    if detiled {
        let a = textureSampleGrad(textures[map], default_sampler, d.a, ddx, ddy);
        let b = textureSampleGrad(textures[map], default_sampler, d.b, ddx, ddy);
        return mix(a, b, d.t);
    }
    if analytic {
        return textureSampleGrad(textures[map], default_sampler, uv, ddx, ddy);
    }
    return textureSample(textures[map], default_sampler, uv);
}

/// Apply `amount` of weathering to `surface` at `world_pos`, facing `normal`
/// (geometric, world space), `local_height` metres above its object's origin
/// (grounded assets sit on it, so this is height above their foot), with
/// `crevice` the scan's own occlusion.
// ── Far ground (Sunscar, 7 Nov 2026) ─────────────────────────────────────────
//
// A backdrop or far stand-in's colour comes in texels 16-64 m wide, so from 2-6 km a hillside drew as one smooth wash
// and its shading as the 32-64 m mesh alone: clay, not ground. Real slopes at that range show scree fans, turf and
// rock in patches, and gullies and ribs in their light. This adds both, in world space so they hold still: value
// noise at 8, 24, 72 and 216 m, each scale only where it spans several pixels (it fades in with distance so it never
// aliases), shifting the albedo by up to about a fifth and tilting the shading normal by the same relief.
//
// `own_relief`: the cell brought its own normal map (the baked far relief, tools: far_nm), which `surface.normal`
// holds already. The generated tilt is the stand-in for that map, so it stays off there: two reliefs laid over each
// other light a slope by neither. The colour's noise is kept: the map says nothing about colour.

fn far_ground_hash(c: vec2<i32>) -> f32 {
    var h = u32(c.x) * 374761393u + u32(c.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0xffffu) / 65535.0;
}

fn far_ground_noise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = far_ground_hash(i);
    let b = far_ground_hash(i + vec2<i32>(1, 0));
    let c = far_ground_hash(i + vec2<i32>(0, 1));
    let d = far_ground_hash(i + vec2<i32>(1, 1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn apply_far_ground(
    surface: ptr<function, Surface>, world_pos: vec3<f32>, distance: f32, geo_normal: vec3<f32>, own_relief: bool,
) {
    // Metres a pixel spans there (about 1 mrad at 1440p after FSR), and a scale shows once it is 4+ pixels wide.
    let footprint = max(distance * 0.001, 0.01);
    // On a steep face noise in x and z stands in columns down the wall: there it fades, and strata run across instead.
    let steep = far_ground_steep(geo_normal);
    let scales = array<f32, 4>(8.0, 24.0, 72.0, 216.0);
    let colour_amp = array<f32, 4>(0.07, 0.08, 0.08, 0.06);
    var tone = 0.0;
    var grad = vec2<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let s = scales[k];
        let w = saturate((s / footprint - 4.0) / 4.0);
        if w <= 0.0 {
            continue;
        }
        let p = world_pos.xz / s + vec2<f32>(f32(k) * 17.3, f32(k) * 7.1);
        let n0 = far_ground_noise(p);
        let e = 0.25;
        let nx = far_ground_noise(p + vec2<f32>(e, 0.0));
        let nz = far_ground_noise(p + vec2<f32>(0.0, e));
        tone += w * colour_amp[k] * (2.0 * n0 - 1.0);
        // Relief 12% of the scale: d(height)/dx = 0.12 s dn/(e s) = 0.12 dn / e.
        grad += w * 0.12 * vec2<f32>(nx - n0, nz - n0) / e;
    }
    let dry = far_ground_noise(world_pos.xz / 55.0 + vec2<f32>(3.7, 9.1));
    // Along the face, horizontally (as `apply_weathering`): beds 4 m high that wander over 60 m.
    let along = world_pos.x * geo_normal.z - world_pos.z * geo_normal.x;
    var beds = far_ground_noise(vec2<f32>(along / 60.0, world_pos.y / 4.0));
    if STEADY_STREAKS {
        // The beds seen from the south and from the west, each fixed in the world, blended by the way the face looks.
        let facing = geo_normal.xz * geo_normal.xz;
        beds = mix(far_ground_noise(vec2<f32>(world_pos.x / 60.0, world_pos.y / 4.0)),
            far_ground_noise(vec2<f32>(world_pos.z / 60.0 + 31.7, world_pos.y / 4.0)),
            smoothstep(0.35, 0.65, facing.x / max(facing.x + facing.y, 1.0e-6)));
    }
    let strata = 0.12 * (2.0 * beds - 1.0);
    let level = 1.0 - steep;
    (*surface).albedo = (*surface).albedo * (1.0 + tone * level + strata * steep)
        * mix(vec3<f32>(1.0), vec3<f32>(1.06, 1.0, 0.9), saturate(dry * 2.0 - 1.0) * saturate(30.0 / footprint) * level);
    if !own_relief {
        let n = (*surface).normal;
        (*surface).normal = normalize(vec3<f32>(n.x - grad.x * level, n.y, n.z - grad.y * level));
    }
}

/// How steep far ground is, 0 to 1 from 1 - |n.y| = 0.4 to 0.7 (about 53 to 73 degrees): its top-down colour map
/// streaks there.
fn far_ground_steep(geo_normal: vec3<f32>) -> f32 {
    return smoothstep(0.4, 0.7, 1.0 - abs(geo_normal.y));
}

//!if TERRAIN_FAR_DETAIL
/// How much of the scans' slope the far ground keeps in the sun's light: where the ground itself lies nearly edge on to it, a
/// slope of a few degrees flips a fleck between lit and black, and a hill reads as pressed leather. It darkens there, no more.
fn far_gap_tilt(ground: vec3<f32>) -> f32 {
    return mix(0.33, 1.0, smoothstep(0.10, 0.45, dot(ground, normalize(light.direction))));
}

/// `SOMNIUM_FAR_GROUND_DETAIL=1` (`shading_mode` bit 4096; 17 Dec 2026), with the terrain's far-detail rail at 2:
/// far ground wears the tiles' second band of far detail (`terrain_far_detail_band`), so the grain the tiles carry
/// to their edge at 800 m does not stop at a line there. A stand-in has no splat: of the first terrain material's
/// layers it takes the scan whose own colour is nearest `base`, its colour before `apply_far_ground`. Read at the
/// tiles' own origin, scale and frame (`far_xz`), the pattern runs on across the join where the two agree.
/// It fades on a steep face as the tiles' does (`far_detail_level`), and where one repeat of the scan is under 16
/// pixels wide, gone at 8 (3.4 to 6.9 km for a 4 m scan), so the backdrop's ranges keep their baked colour.
// ponytail: slot 0 of `terrain_materials`, whichever tile holds it, and the nearest colour instead of a baked layer
// index; a stand-in that names its ground set and carries its strongest layer is the real fix, if this wins its pair.
fn apply_far_ground_detail(
    surface: ptr<function, Surface>, base: vec3<f32>, far_xz: vec2<f32>, far_ddx: vec2<f32>, far_ddy: vec2<f32>,
    distance: f32, geo_normal: vec3<f32>, height: f32,
) {
    let rail = terrain_materials[0].strata.w;
    if rail <= 1.0 {
        return;
    }
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let base_l = max(dot(base, lum), 1.0e-3);
    var layer = 0u;
    var nearest = 1.0e9;
    for (var i = 0u; i < 32u; i = i + 1u) {
        if terrain_materials[0].albedo_maps[i / 4u][i % 4u] < 0 {
            continue;
        }
        let own = max(terrain_materials[0].layer_albedo[i].rgb, vec3<f32>(0.02));
        let own_l = dot(own, lum);
        let hue = base / base_l - own / own_l;
        let level = (base_l - own_l) / (base_l + own_l);
        let apart = dot(hue, hue) + level * level;
        if apart < nearest {
            nearest = apart;
            layer = i;
        }
    }
    if nearest > 1.0e8 {
        return;
    }
    if rail > FAR_GAP {
        let pair = vec2<u32>(layer, layer);
        let gap = terrain_far_gap(
            terrain_materials[0], 0u, pair, pair, 0.0, vec3<f32>(far_xz.x, height, far_xz.y), far_ddx, far_ddy,
            geo_normal, 1.0);
        (*surface).albedo = (*surface).albedo * (gap.albedo_gain * gap.albedo_gain);
        (*surface).occlusion = (*surface).occlusion * gap.occlusion;
        (*surface).normal = resolve_surfgrad((*surface).normal, gap.grad * far_gap_tilt((*surface).normal));
        return;
    }
    let tiling = terrain_materials[0].layer_tiling[layer / 4u][layer % 4u] * FAR_DETAIL_SCALE.y;
    let repeat_px = 1.0 / max(tiling * max(distance * 0.001, 0.01), 1.0e-6);
    let weight = smoothstep(FAR_DETAIL_START.y, FAR_DETAIL_FULL.y, distance) * min(rail - 1.0, 1.0)
        * far_detail_level(geo_normal) * saturate((repeat_px - 8.0) / 8.0);
    if weight <= 0.0 {
        return;
    }
    let tangent = terrain_stable_tangent(geo_normal);
    let band = terrain_far_detail_band(
        terrain_materials[0], 0u, layer, far_xz, far_ddx, far_ddy,
        enable_hex && terrain_materials[0].hex_tiling != 0u, tangent, cross(geo_normal, tangent),
        FAR_DETAIL_SCALE.y, weight);
    // The tiles multiply the gain in before they square their blend; this colour is already linear.
    (*surface).albedo = (*surface).albedo * (band.albedo_gain * band.albedo_gain);
    (*surface).occlusion = (*surface).occlusion * band.occlusion;
    (*surface).normal = resolve_surfgrad((*surface).normal, band.grad);
}

//!endif
/// A scanned cliff wears one picture over 17 to 30 metres (a texel is a thumb wide), so at arm's length it was blurred clay
/// (both judges of the Spine Falls, 1 Jan 2027). There the land's own cliff stone (layer 14 of the first tile's ground set)
/// gives the grain back: its lightness against its own mean and its slope, read through space on the planes the face lies
/// nearest to, one repeat in two metres. Rock asks for it by a red glow of 0.00005, which is never lit.
// ponytail: slot 0 of `terrain_materials`, whichever tile holds it; a set named by the rock if two countries' stones should differ.
fn rock_grain(surface: ptr<function, Surface>, world: vec3<f32>, geo_normal: vec3<f32>, away: f32) {
    let amount = 1.0 - smoothstep(5.0, 14.0, away);
    if amount <= 0.0 || terrain_materials[0].albedo_maps[3u][2u] < 0 {
        return;
    }
    var w = abs(geo_normal);
    w = w * w * w * w;
    w = w / max(w.x + w.y + w.z, 1.0e-4);
    let foot = max(away, 0.3) * 0.00036;
    let close = 1.0 - smoothstep(3.0, 8.0, away);
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let mean = max(dot(terrain_materials[0].layer_albedo[14u].rgb, lum), 1.0e-3);
    var light = 0.0;
    var lit = 0.0;
    var grad = vec3<f32>(0.0);
    for (var a = 0u; a < 3u; a = a + 1u) {
        if w[a] < 0.06 {
            light += w[a];
            lit += w[a];
            continue;
        }
        var at = world.zy;
        var along = vec3<f32>(0.0, 0.0, 1.0);
        var rise = vec3<f32>(0.0, 1.0, 0.0);
        if a == 1u {
            at = world.xz;
            along = vec3<f32>(1.0, 0.0, 0.0);
            rise = vec3<f32>(0.0, 0.0, 1.0);
        } else if a == 2u {
            at = world.xy;
            along = vec3<f32>(1.0, 0.0, 0.0);
        }
        let s = terrain_sample_layer(terrain_materials[0], 0u, 14u, at * 0.5, vec2<f32>(foot, 0.0), vec2<f32>(0.0, foot), false);
        var l = clamp(dot(s.albedo, lum) / mean, 0.4, 2.0);
        grad += w[a] * ts_to_surfgrad(s.normal_ts, along, rise);
        // And once more four times finer for what a hand could touch: the first repeat's own texel is a millimetre, but
        // its stone has hardly anything smaller than a fist in it.
        if close > 0.0 {
            let fine = terrain_sample_layer(terrain_materials[0], 0u, 14u, at * 1.9 + vec2<f32>(0.37, 0.11),
                vec2<f32>(foot * 3.8, 0.0), vec2<f32>(0.0, foot * 3.8), false);
            l *= mix(1.0, clamp(dot(fine.albedo, lum) / mean, 0.5, 1.7), 0.6 * close);
            grad += w[a] * 0.6 * close * ts_to_surfgrad(fine.normal_ts, along, rise);
        }
        light += w[a] * l;
        lit += w[a] * s.occlusion;
    }
    (*surface).albedo = (*surface).albedo * mix(1.0, light, amount);
    (*surface).occlusion = (*surface).occlusion * mix(1.0, lit, 0.7 * amount);
    (*surface).normal = resolve_surfgrad((*surface).normal, grad * (0.8 * amount));
}

fn apply_weathering(
    surface: ptr<function, Surface>,
    amount: f32,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    local_height: f32,
    crevice: f32,
) {
    let vertical = 1.0 - abs(normal.y);
    // Along a vertical face, horizontally: streaks and the damp line follow it.
    let along = world_pos.x * normal.z - world_pos.z * normal.x;
    // Uneven colour across the whole surface, a few metres a blotch.
    let macro_v = weather_fbm(world_pos * 0.22);
    // Rain streaks: narrow across the wall, long down it, in runs.
    // Each term's noise is worked out only where its mask is over a five-hundredth, under one 8-bit step of the result.
    var streak = 0.0;
    var damp = 0.0;
    if vertical > 0.002 {
        var narrow_at = vec3<f32>(along * 7.0, world_pos.y * 0.5, 3.7);
        var run_at = vec3<f32>(along * 1.9, world_pos.y * 0.12, 9.1);
        var damp_at = vec3<f32>(along * 1.3, 0.0, 5.3);
        if STEADY_STREAKS {
            // Upright threads standing in the world: a wall of any heading cuts them into the same streaks.
            narrow_at = vec3<f32>(world_pos.x * 7.0, world_pos.y * 0.5, world_pos.z * 7.0);
            run_at = vec3<f32>(world_pos.x * 1.9 + 9.1, world_pos.y * 0.12, world_pos.z * 1.9);
            damp_at = vec3<f32>(world_pos.x * 1.3 + 5.3, 0.0, world_pos.z * 1.3);
        }
        streak = smoothstep(0.3, 0.62, weather_noise(narrow_at) * weather_noise(run_at) * 1.6) * vertical;
        // Rising damp: dark to a ragged line 0.3-0.9 m above the foot.
        if local_height > -0.7 && local_height < 0.9 {
            let line = 0.3 + 0.6 * weather_noise(damp_at);
            damp = (1.0 - smoothstep(line * 0.45, line, local_height)) * vertical
                // Below the foot the damp ends too; hard, that was a line along every wall whose origin stands over its base.
                * select(step(-0.25, local_height), smoothstep(-0.7, -0.1, local_height), STEADY_STREAKS);
        }
    }
    // Grime and moss where dirt settles: ledges, sills, copings, treads.
    let up = saturate(normal.y);
    var moss = 0.0;
    if up > 0.002 {
        moss = up * smoothstep(0.42, 0.72, weather_fbm(world_pos * 2.3 + 17.0));
    }

    var albedo = (*surface).albedo * mix(1.0, 0.8 + 0.4 * macro_v, amount);
    albedo *= 1.0 - amount * (0.26 * streak + 0.34 * damp);
    albedo = mix(albedo, albedo * vec3<f32>(0.52, 0.6, 0.36), amount * 0.55 * moss);
    albedo *= mix(1.0, 0.78 + 0.22 * crevice, amount);
    (*surface).albedo = albedo;
    (*surface).roughness = clamp(
        (*surface).roughness + amount * (0.06 * streak - 0.14 * damp + (0.5 - macro_v) * 0.08),
        0.05, 1.0);
}

/// Lambert irradiance of a quad (Phase 24R). Linearly Transformed Cosines
/// reduce to this closed form for the diffuse lobe; specular still uses the
/// existing area BRDF with an equivalent angular radius.
fn ltc_quad_diffuse(
    pos: vec3<f32>,
    n: vec3<f32>,
    center: vec3<f32>,
    light_n: vec3<f32>,
    half_x: f32,
    half_y: f32,
) -> f32 {
    // Local -Z is the emitting normal, not the receiving side of the panel.
    if dot(light_n, pos - center) <= 0.0 {
        return 0.0;
    }
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if abs(dot(light_n, up)) > 0.95 {
        up = vec3<f32>(1.0, 0.0, 0.0);
    }
    let t = normalize(cross(up, light_n));
    let b = cross(light_n, t);
    let v0 = center + t * half_x + b * half_y;
    let v1 = center - t * half_x + b * half_y;
    let v2 = center - t * half_x - b * half_y;
    let v3 = center + t * half_x - b * half_y;
    let p0 = normalize(v0 - pos);
    let p1 = normalize(v1 - pos);
    let p2 = normalize(v2 - pos);
    let p3 = normalize(v3 - pos);
    let pts = array<vec3<f32>, 4>(p0, p1, p2, p3);
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        let a = pts[i];
        let c = pts[(i + 1) % 4];
        let h = acos(clamp(dot(a, c), -1.0, 1.0));
        let x = cross(a, c);
        let xl = length(x);
        if xl > 1e-6 {
            sum += h * dot(x / xl, n);
        }
    }
    // These corners wind around light_n. Seen from an illuminated receiver,
    // the projected edge integral has the opposite orientation.
    return max(-sum, 0.0) * 0.5 / 3.14159265;
}

fn ltc_disc_diffuse(
    pos: vec3<f32>,
    n: vec3<f32>,
    center: vec3<f32>,
    light_n: vec3<f32>,
    radius: f32,
) -> f32 {
    if dot(light_n, pos - center) <= 0.0 {
        return 0.0;
    }
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if abs(dot(light_n, up)) > 0.95 {
        up = vec3<f32>(1.0, 0.0, 0.0);
    }
    let t = normalize(cross(up, light_n));
    let b = cross(light_n, t);
    var prev = vec3<f32>(0.0);
    var sum = 0.0;
    let sides = 8;
    for (var i = 0; i <= sides; i++) {
        let a = 6.2831853 * f32(i % sides) / f32(sides);
        let v = center + (t * cos(a) + b * sin(a)) * radius;
        let p = normalize(v - pos);
        if i > 0 {
            let h = acos(clamp(dot(prev, p), -1.0, 1.0));
            let x = cross(prev, p);
            let xl = length(x);
            if xl > 1e-6 {
                sum += h * dot(x / xl, n);
            }
        }
        prev = p;
    }
    return max(-sum, 0.0) * 0.5 / 3.14159265;
}

fn closest_on_segment(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
    return a + ab * t;
}

// GPU local colours retain the shared flux/(4*pi) convention. A one-sided
// uniform emitter has radiance flux/(pi*area); the normalized LTC integral
// already includes solid angle, distance and receiver cosine. Only the finite
// range fade remains. Applying point attenuation here would fall off as d^-4.
fn area_irradiance_scale(integral: f32, area: f32, dist: f32, range: f32) -> f32 {
    let ratio = dist / max(range, 0.0001);
    let ratio2 = ratio * ratio;
    let cutoff = clamp(1.0 - ratio2 * ratio2, 0.0, 1.0);
    return integral * (12.5663706 / max(area, 0.0001)) * cutoff * cutoff;
}

fn sh_irradiance(n: vec3<f32>, base: u32) -> vec3<f32> {
    let c1 = 0.429043;
    let c2 = 0.511664;
    let c3 = 0.743125;
    let c4 = 0.886227;
    let c5 = 0.247708;
    let l00 = sh_probes[base + 0u].rgb;
    let l1m1 = sh_probes[base + 1u].rgb;
    let l10 = sh_probes[base + 2u].rgb;
    let l11 = sh_probes[base + 3u].rgb;
    let l2m2 = sh_probes[base + 4u].rgb;
    let l2m1 = sh_probes[base + 5u].rgb;
    let l20 = sh_probes[base + 6u].rgb;
    let l21 = sh_probes[base + 7u].rgb;
    let l22 = sh_probes[base + 8u].rgb;
    let x = n.x;
    let y = n.y;
    let z = n.z;
    return c1 * l22 * (x * x - y * y)
        + c3 * l20 * z * z
        + c4 * l00
        - c5 * l20
        + 2.0 * c1 * (l2m2 * x * y + l21 * x * z + l2m1 * y * z)
        + 2.0 * c2 * (l11 * x + l1m1 * y + l10 * z);
}

fn world_volume_uvw(pos: vec3<f32>) -> vec3<f32> {
    let cell = max(lighting_extra.z, 0.25);
    let half_cells = max(lighting_extra.w, 1.0);
    let origin = floor(view.camera_pos / cell) * cell;
    return ((pos - origin) / cell + vec3<f32>(half_cells)) / (half_cells * 2.0);
}

fn sample_sh_probes(pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let uvw = clamp(world_volume_uvw(pos), vec3<f32>(0.0), vec3<f32>(1.0));
    // Probes sit at texel centres (gid + 0.5) / 4, so uvw 0.125 → index 0.
    let g = clamp(uvw * 4.0 - 0.5, vec3<f32>(0.0), vec3<f32>(3.0));
    let i0 = vec3<u32>(floor(g));
    let i1 = min(i0 + vec3<u32>(1u), vec3<u32>(3u));
    let f = g - vec3<f32>(i0);
    let b000 = (i0.x + i0.y * 4u + i0.z * 16u) * 9u;
    let b100 = (i1.x + i0.y * 4u + i0.z * 16u) * 9u;
    let b010 = (i0.x + i1.y * 4u + i0.z * 16u) * 9u;
    let b110 = (i1.x + i1.y * 4u + i0.z * 16u) * 9u;
    let b001 = (i0.x + i0.y * 4u + i1.z * 16u) * 9u;
    let b101 = (i1.x + i0.y * 4u + i1.z * 16u) * 9u;
    let b011 = (i0.x + i1.y * 4u + i1.z * 16u) * 9u;
    let b111 = (i1.x + i1.y * 4u + i1.z * 16u) * 9u;
    let x00 = mix(sh_irradiance(n, b000), sh_irradiance(n, b100), f.x);
    let x10 = mix(sh_irradiance(n, b010), sh_irradiance(n, b110), f.x);
    let x01 = mix(sh_irradiance(n, b001), sh_irradiance(n, b101), f.x);
    let x11 = mix(sh_irradiance(n, b011), sh_irradiance(n, b111), f.x);
    let y0 = mix(x00, x10, f.y);
    let y1 = mix(x01, x11, f.y);
    return mix(y0, y1, f.z);
}

fn sh_probe_volume_weight(pos: vec3<f32>) -> f32 {
    let uvw = world_volume_uvw(pos);
    let g = uvw * 4.0 - 0.5;
    // Coverage is horizontal. Terrain height crossing a narrow Y extent must
    // not draw contour rings; Y still selects/clamps the vertical probes.
    let edge = min(min(g.x, g.z), min(3.0 - g.x, 3.0 - g.z));
    // Fade through the outer probe cell instead of clamping its lighting over
    // the whole world. Clamped edge probes produced visible horizontal bands
    // on Island terrain outside the 4x4x4 camera-relative volume.
    return smoothstep(-0.25, 0.5, edge);
}

/// What the traced GI says about a pixel (`gi_upsample`).
struct TracedLight {
    /// Light the scene bounces onto the surface, before the surface's own albedo.
    bounce: vec3<f32>,
    /// The share of the environment's light that gets past the scene to the surface: 1 in the open, 0 in a closed
    /// room.
    sky: f32,
    /// How far to take the estimate over the untraced fallback: 0 where nothing was traced, rising to 1 over the
    /// first `GI_SETTLED_FRAMES` frames a place has been in view.
    trust: f32,
    /// The screen-space visibility the sky's share is held under (`screen_occlusion`; 1 on a thin leaf).
    contact: f32,
    /// The sky's light that comes through a thin leaf from its far side, as a share of the open sky overhead: what
    /// the far side sees of the sky, times what the leaf lets through. 0 on anything that is not a leaf.
    through: f32,
    /// The sky's share the settled texels round the pixel found, whatever surface they lie on: what the untraced
    /// fallback is held under. 1 where nothing was traced.
    around: f32,
}

/// No traced estimate: the sky under the surface's occlusion, as on a device without ray query.
fn untraced_light() -> TracedLight {
    return TracedLight(vec3<f32>(0.0), 1.0, 0.0, 1.0, 0.0, 1.0);
}

/// Frames in view after which a place's traced estimate stands alone. Under that it is a handful of rays, and what
/// shows is part the untraced fallback, which is smooth.
const GI_SETTLED_FRAMES: f32 = 4.0;

/// The traced GI at a pixel. It arrives on a coarser grid (restir_gi.rs `GI_SCALE`), already averaged over
/// neighbours and frames (`gi_accumulate.wgsl`): each texel holds the bounce, the sky's two sums, the frames behind
/// them, and the camera distance of the surface it traced (0: none).
///
/// Bilinear over the four texels round the pixel, each also asked that its surface be as far from the camera as
/// this pixel's, so indirect light is smooth across a surface and does not bleed across a silhouette. A pixel none
/// of the four vouches for (a blade of grass before a far hill, when no texel traced the blade this frame) takes
/// their plain bilinear mean: the light around it is a better guess than none, and it does not flicker as the
/// texels' traced pixels walk on and off the blade.
///
/// Four taps of three layers. It was sixteen with a Gaussian falloff, and that footprint was the denoiser; the
/// averaging now happens once per GI texel, and per screen pixel it was 11 of a dense wood's 19.6 ms of shading.
///
/// The upsample does not know the material: `contact` is passed through to the result, and `leaf` (what a thin leaf
/// lets through, 0 for anything else) scales the far side's sky into `through`.
fn gi_upsample(pixel: vec2<f32>, dist: f32, contact: f32, leaf: f32) -> TracedLight {
    let gdims = vec2<i32>(textureDimensions(restir_gi));
    // The grid's step is whole and the grid rounds up, so the ratio of the two sizes falls a little short of it.
    let grid_step = round(vec2<f32>(textureDimensions(vis_buffer)) / vec2<f32>(gdims));
    let gp = pixel / grid_step - 0.5;
    let g0 = vec2<i32>(floor(gp));
    let f = gp - floor(gp);
    var bounce = vec3<f32>(0.0);
    var sky = vec4<f32>(0.0);
    var frames = 0.0;
    var wsum = 0.0;
    // Beside a thin post the jitter lets a texel see now the post, now the ground behind it: its memory starts anew
    // each frame, it never settles, and the fallback was the whole sky, 8 m under ground too: a row of blue dots
    // along the post (oldland's vault, 2 Jan 2027). Its settled neighbours know how much sky there is.
    var near_sky = vec2<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let d = vec2<i32>(k & 1, k >> 1);
        let at = clamp(g0 + d, vec2<i32>(0), gdims - 1);
        let t = textureLoad(restir_gi, at, 0, 0);
        if t.a <= 0.0 {
            continue;
        }
        let wb = mix(1.0 - f.x, f.x, f32(d.x)) * mix(1.0 - f.y, f.y, f32(d.y));
        let wd = exp(-abs(t.a - dist) / (dist * 0.025 + 0.05));
        let w = (wb + 0.002) * (wd + 1.0e-4);
        bounce += t.rgb * w;
        let sums = textureLoad(restir_gi, at, 1, 0);
        let age = textureLoad(restir_gi, at, 2, 0).r;
        sky += sums * w;
        frames += age * w;
        wsum += w;
        let settled = saturate(age / GI_SETTLED_FRAMES);
        near_sky += sums.xy * (settled * settled);
    }
    if wsum <= 0.0 {
        return untraced_light();
    }
    // The ratio of the averaged sums, not the average of ratios: a texel whose rays met a dim part of the sky
    // weighs as little as they did. No sums at all is a black sky, and the share of nothing may as well be 1.
    let share = select(1.0, saturate(sky.x / max(sky.y, 1.0e-6)), sky.y > 1.0e-6);
    // The far side's sums are there only on a leaf; without them nothing comes through.
    let far_side = select(0.0, sky.z / max(sky.w, 1.0e-6), sky.w > 1.0e-6);
    // Where none has settled, by what this frame's rays found: a guess, but the open sky is no guess under a tree.
    let around = select(1.0, saturate(near_sky.x / max(near_sky.y, 1.0e-6)), near_sky.y > 1.0e-6);
    return TracedLight(bounce / wsum, share, saturate(frames / wsum / GI_SETTLED_FRAMES), contact, leaf * far_side, around);
}

/// The terrain bake's sky visibility at this pixel (1 off terrain). `surface.occlusion` carries it for the sky light;
/// a traced GI estimate already sees the canopy and the near ground, so it takes the bake back out rather than count
/// the same crowns twice (Sunscar, 6 Nov 2026).
var<private> baked_sky_vis: f32 = 1.0;
/// How much of the sky the traced GI saw here against the unshadowed sky, past what the bake already says (1 when
/// nothing was traced, or in the open). The sky's reflection takes it as the diffuse sky does: under a canopy the
/// leaves and the litter stop mirroring a sky they cannot see (Sunscar, 6 Nov 2026).
var<private> gi_sky_seen: f32 = 1.0;
/// The scene's light in what the surface mirrors, for the sky it hides (`MIRROR_BOUNCE`; 0 untraced). The bounce went
/// into the matte part only, of which a metal has none: under trees steel mirrored the gaps and nothing else, and was
/// blue as enamel (the lead, 2 Jan 2027).
/// ponytail: the light from all sides, not from the mirrored one; a ray a pixel (`room_mirror`) would know the side.
var<private> gi_bounce_seen: vec3<f32> = vec3<f32>(0.0);
/// GTAO's visibility at this pixel, as it was folded into `surface.occlusion` (1 until it is). The traced sky light
/// takes it out again and holds the sky to the lesser of its own share and this, not to their product: the rays
/// that measured the share met the occluders GTAO sees, and counting them twice blackened creases and crowns.
var<private> screen_occlusion: f32 = 1.0;

/// The diffuse light a surface gathers that no light source sends it directly: the sky's, and what the scene
/// bounces. `sky` is the environment's irradiance about the surface (the cube's roughest mip, the scene's intensity
/// in it). The result is weighed by the surface's albedo, and by nothing else: its occlusion is in it.
///
/// Untraced, it is the sky under the surface's occlusion: the material's, GTAO's, the terrain's bake.
///
/// Traced, the sky comes by the share of it the rays found open (`TracedLight.sky`), which is smooth because it is
/// a ratio averaged over neighbours and frames and exact where nothing is in the way, and the scene's bounce is
/// added. Until 11 Nov 2026 the reservoir carried the sky as well, one noisy sample of a whole dome per texel, and
/// under a cloud deck its blotches were the picture ("black splotches"). The bake comes back out (the rays saw the
/// same crowns), GTAO bounds the sky's share instead of multiplying it, and only the material's own occlusion,
/// which no ray sees, multiplies both.
///
/// A thin leaf adds what comes through it from its far side (`TracedLight.through`), measured against the sky
/// overhead and not against the leaf's own normal: a leaf that hangs face down over the ground shows the sky above
/// it, by as much as it lets through.
fn gathered_light(surface: Surface, traced: TracedLight, open_sky: vec3<f32>) -> vec3<f32> {
//!if DEEP_SNOW
    let sky = snow_sky(open_sky * night_fill);
//!else
    let sky = open_sky * night_fill;
//!endif
    let untraced = sky * surface.occlusion;
    gi_bounce_seen = vec3<f32>(0.0);
    if traced.trust <= 0.0 {
        return untraced;
    }
    let fine = surface.occlusion / (max(screen_occlusion, 0.004) * max(baked_sky_vis, 0.05));
    // `untraced` has the bake in it already, and the rays behind `around` met the same crowns.
    let around = saturate(traced.around / max(baked_sky_vis, 0.05));
//!if GROUND_BLEND
    // A blended mesh's band shades as the ground: its share of the sky, for the light it gathers and the sky it
    // reflects, opens toward the ground's (ground_blend.wgsl).
    gi_sky_seen = mix(around, saturate(mix(traced.sky, 1.0, ground_blend_open) / max(baked_sky_vis, 0.05)), traced.trust);
//!else
    gi_sky_seen = mix(around, saturate(traced.sky / max(baked_sky_vis, 0.05)), traced.trust);
//!endif
    var bounce = traced.bounce;
    var share = min(traced.sky, traced.contact);
    if GI_CONTACT_BOUNCE {
        bounce *= mix(1.0, traced.contact, 0.5);
        share *= mix(traced.contact, 1.0, smoothstep(0.1, 0.3, traced.sky));
    }
    if MIRROR_BOUNCE {
        // A smooth thing in a dark room has it from its own ray (`room_mirror`).
        let by_ray = select(0.0, saturate(1.0 - gi_sky_seen * 2.0) * (1.0 - smoothstep(0.15, 0.3, surface.roughness)), ROOM_MIRROR);
        gi_bounce_seen = bounce * (traced.trust * (1.0 - by_ray));
    }
//!if GROUND_BLEND
    var gathered = sky * mix(share, 1.0, ground_blend_open) + bounce;
//!else
    var gathered = sky * share + bounce;
//!endif
    if traced.through > 0.0 {
        gathered += textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), ENV_MAX_MIP).rgb
            * (light.ibl_intensity * traced.through);
    }
    return mix(untraced * around, gathered * fine, traced.trust);
}

fn evaluate_ibl_diffuse(surface: Surface, traced_diffuse: TracedLight) -> vec3<f32> {
    let n = surface.normal;

    // Diffuse: the roughest mip approximates a cosine-convolved irradiance
    // map. Not a true convolution, but close enough visually and it saves a
    // whole extra prefilter chain.
    // Bent normal rather than the surface normal: it points along the average
    // *unoccluded* direction, so a surface in a crevice gathers light from the
    // opening instead of from the wall beside it. This is the part of GTAO that
    // changes the colour of indirect light rather than only its amount.
    let gather_n = normalize(mix(n, surface.bent_normal, 0.75));
    let irradiance = textureSampleLevel(env_cube, env_sampler, gather_n, ENV_MAX_MIP).rgb;
    let kd = (vec3<f32>(1.0) - surface.f0) * (1.0 - surface.metallic);
    // Traced, the sky comes by the share of it the rays found open: the floor of a wood gets the sky its canopy
    // lets through, and the bounce off the scene with it.
    return gathered_light(surface, traced_diffuse, irradiance * light.ibl_intensity) * surface.albedo * kd;
}

/// Bound a specular reflection against the sky it is reflecting.
///
/// The environment cube is the atmosphere's own radiance, clamped at 60,000 —
/// and near the sun it reaches that clamp. A surface whose reflection vector
/// lands on that spike returns 60,000 from a single pixel, while its
/// neighbours a fraction of a degree away return a few thousand. That is a
/// firefly, and it is exactly what the shipped maps show: terrain mean 1421,
/// p99.9 4277, and **eighteen pixels sitting on 60,000 exactly**.
///
/// The sun is *also* added analytically by `evaluate_brdf_area`, with the
/// area-light treatment that gives it a real angular size. So its appearance
/// in the reflection cube is a double count as well as an aliasing source, and
/// bounding it here loses nothing that is not already accounted for.
///
/// The bound is relative to the cube's own roughest mip — the average sky
/// radiance — so it needs no absolute constant and stays correct at dusk, at
/// night and under cloud, when 60,000 would be meaningless. Headroom opens up
/// as roughness falls, because a near-mirror legitimately *does* return far
/// more than the average, and closes on rough ground, which cannot.
///
/// Luminance-scaled rather than per-channel clamped: clamping channels
/// independently shifts the highlight's hue toward whichever one did not clip.
fn clamp_specular_radiance(radiance: vec3<f32>, sky_mean: vec3<f32>, roughness: f32) -> vec3<f32> {
    let lum = dot(radiance, vec3<f32>(0.2126, 0.7152, 0.0722));
    let mean = max(dot(sky_mean, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    // 8x the sky's mean on rough ground, 256x for a mirror.
    let headroom = mix(8.0, 256.0, smoothstep(0.30, 0.0, roughness));
    let ceiling = mean * headroom;
    if lum <= ceiling {
        return radiance;
    }
    return radiance * (ceiling / max(lum, 1e-4));
}


fn evaluate_ibl_specular(surface: Surface) -> vec3<f32> {
    let n = surface.normal;
    let v = surface.view_dir;
    let n_dot_v = max(dot(n, v), 1e-4);
    let r = reflect(-v, n);
    let mip = surface.roughness * ENV_MAX_MIP;
    let sky_mean = textureSampleLevel(env_cube, env_sampler, n, ENV_MAX_MIP).rgb;
    let prefiltered = clamp_specular_radiance(
        textureSampleLevel(env_cube, env_sampler, r, mip).rgb, sky_mean, surface.roughness);
    let specular = prefiltered * env_brdf_approx(surface.f0, surface.roughness, n_dot_v);
    let spec_ao  = specular_occlusion(n_dot_v, surface.occlusion, surface.roughness);

    if MIRROR_BOUNCE {
        // The caller puts in the sky's intensity, which the scene's own light does not take.
        return specular * spec_ao * gi_sky_seen + gi_bounce_seen / max(light.ibl_intensity, 1.0e-6)
            * env_brdf_approx(surface.f0, surface.roughness, n_dot_v) * spec_ao;
    }
    return specular * spec_ao * gi_sky_seen;
}

/// Multiple-scattering IBL, Fdez-Agüera (JCGT 8(1), 2019).
///
/// No new LUT and no new parameter: built entirely from the `ab` pair
/// `env_brdf_ab` already returns. `Ems` is the energy the single-scatter term
/// failed to account for, `FmsEms` is the geometric series that puts it back,
/// and `kD` is what is *left* for diffuse once both specular terms have taken
/// their share.
///
/// That coupling is the reason this replaces `evaluate_ibl`'s body rather than
/// adding a term to it. The old split computed a diffuse lobe and a specular
/// lobe independently and lost the energy that should have passed between
/// them; you cannot recover that by adding something to the outside.
fn evaluate_ibl_ms(surface: Surface, traced_diffuse: TracedLight) -> vec3<f32> {
    let n = surface.normal;
    let v = surface.view_dir;
    let n_dot_v = max(dot(n, v), 1e-4);
    let ab = env_brdf_ab(surface.roughness, n_dot_v);

    // Roughness-dependent Fresnel: a rough surface's grazing response never
    // reaches the mirror value, and plain Schlick here is what gives rough
    // dielectrics a bright rim they should not have.
    let fr = max(vec3<f32>(1.0 - surface.roughness), surface.f0) - surface.f0;
    let k_s = surface.f0 + fr * pow(1.0 - n_dot_v, 5.0);

    let r = reflect(-v, n);
    let sky_mean = textureSampleLevel(env_cube, env_sampler, n, ENV_MAX_MIP).rgb;
    let radiance = clamp_specular_radiance(
        textureSampleLevel(env_cube, env_sampler, r, surface.roughness * ENV_MAX_MIP).rgb,
        sky_mean,
        surface.roughness,
    );

    // The environment control scales the sky, not traced transport from the
    // sun or local lamps. Lowering outdoor sky fill must not extinguish a
    // hospital's practical-light bounce.
    let gather_n = normalize(mix(n, surface.bent_normal, 0.75));
    // Under its occlusion already, and traced where it can be (`gathered_light`). It notes how much sky the traced
    // GI saw, which the reflection below reads.
    let irradiance = gathered_light(surface, traced_diffuse,
        textureSampleLevel(env_cube, env_sampler, gather_n, ENV_MAX_MIP).rgb * light.ibl_intensity);

    let fss_ess = k_s * ab.x + ab.y;
    let ems = 1.0 - (ab.x + ab.y);
    let f_avg = surface.f0 + (vec3<f32>(1.0) - surface.f0) / 21.0;
    let fms_ems = ems * fss_ess * f_avg / (vec3<f32>(1.0) - f_avg * ems);
    let k_d = surface.albedo * (vec3<f32>(1.0) - fss_ess - fms_ems)
        * (1.0 - surface.metallic);

    let spec_ao = specular_occlusion(n_dot_v, surface.occlusion, surface.roughness);
    return fss_ess * (radiance * light.ibl_intensity * gi_sky_seen + gi_bounce_seen) * spec_ao
        + (fms_ems + k_d) * irradiance;
}

fn evaluate_ibl(surface: Surface, traced_diffuse: TracedLight) -> vec3<f32> {
    if brdf_multiscatter {
        return evaluate_ibl_ms(surface, traced_diffuse);
    }
    // Occlusion applies to indirect light only. The sun already has shadow
    // maps, and multiplying it by AO as well double-darkens lit surfaces.
    // Diffuse first: it notes how much sky the traced GI saw, which the specular then reads.
    let diffuse = evaluate_ibl_diffuse(surface, traced_diffuse);
    return diffuse + evaluate_ibl_specular(surface) * light.ibl_intensity;
}

// ─── Vertex shader ───────────────────────────────────────────────────────────

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) in_vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32((in_vertex_index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(in_vertex_index & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, tile_params.split_depth, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

// ─── Tile vertex shader (Phase DOOM-C) ───────────────────────────────────────
//
// One instanced quad per classified tile, replacing the fullscreen triangle
// when binned shading is on. The fragment shader below is unchanged and unaware
// — it reads `clip_pos.xy` for its pixel and `uv` for its ray, and both come out
// the same as they did from the fullscreen path, which is what makes the parity
// gate meaningful rather than a comparison of two rewrites.

struct TileParams {
    tiles_x: u32,
    tile_size: u32,
    /// First tile of this bin's slice of `tile_list`.
    bin_offset: u32,
    /// Viewport width in pixels, for the NDC conversion.
    width: u32,
    height: u32,
    /// Phase DOOM-E: clip-space depth of the aerial split, which `vs_main`
    /// emits so the depth test can decide which half of the screen this
    /// pipeline covers. Zero on the un-split path, which has no depth
    /// attachment and ignores it.
    split_depth: f32,
    _pad1: u32,
    _pad2: u32,
}

@group(3) @binding(0) var<storage, read> tile_list: array<u32>;
@group(3) @binding(1) var<uniform> tile_params: TileParams;

@vertex
fn vs_tile(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let tile = tile_list[tile_params.bin_offset + instance_index];
    let tx = tile % tile_params.tiles_x;
    let ty = tile / tile_params.tiles_x;

    // Two triangles covering the tile. Written out rather than derived from bit
    // tricks on the vertex index: the fullscreen triangle above can afford to
    // be clever because it has three vertices and one job, and a wrong corner
    // here would show up as a shifted tile, which is a slow thing to debug.
    var corners = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u),
        vec2<u32>(1u, 0u),
        vec2<u32>(0u, 1u),
        vec2<u32>(0u, 1u),
        vec2<u32>(1u, 0u),
        vec2<u32>(1u, 1u),
    );
    let corner = corners[vertex_index];

    let px = vec2<f32>(
        f32((tx + corner.x) * tile_params.tile_size),
        f32((ty + corner.y) * tile_params.tile_size),
    );
    // Not clamped to the viewport: a tile on the right or bottom edge is
    // partly outside it, and the rasterizer discards those pixels for free.
    // Clamping instead would shrink the quad and leave the edge unshaded.
    let uv = px / vec2<f32>(f32(tile_params.width), f32(tile_params.height));

    var out: VertexOutput;
    out.clip_pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

// ─── Shadow helpers ──────────────────────────────────────────────────────────

// Returns the cascade index (0..3) for a given positive view-space depth.
fn get_cascade_index(view_depth: f32) -> u32 {
    if view_depth < light.cascade_splits.x { return 0u; }
    if view_depth < light.cascade_splits.y { return 1u; }
    if view_depth < light.cascade_splits.z { return 2u; }
    return 3u;
}

// Maps a per-cascade UV in [0,1] into the corresponding atlas quadrant UV.
fn atlas_uv(cascade: u32, uv: vec2<f32>) -> vec2<f32> {
    let offsets = array<vec2<f32>, 4>(
        vec2(0.0, 0.0),
        vec2(0.5, 0.0),
        vec2(0.0, 0.5),
        vec2(0.5, 0.5),
    );
    return uv * 0.5 + offsets[cascade];
}

// ── Shadows (Phase 24H) ─────────────────────────────────────────────────────
//
// Replaces a fixed 3x3 PCF kernel. Three problems with that: the penumbra was
// always the same width regardless of how far the caster was from the receiver,
// which is the single clearest tell that a shadow is not real; cascade
// boundaries showed as hard lines where filter width changed; and constant
// depth bias traded acne for peter-panning with no setting that avoided both.

/// Sample count for the blocker search and for the filter itself.
///
/// The search can afford to be coarser: it only needs an average depth, while
/// the filter's samples are visible as noise if too few.
const SHADOW_BLOCKER_SAMPLES: i32 = 16;
/// Shadow texels to push the sample along the surface normal (Phase 25L).
///
/// Tunable in one place because it is the whole acne/peter-panning trade: too
/// small and a heightfield stipples itself black, too large and shadows detach
/// from what casts them. `SOMNIUM_SHADOW_OFFSET` overrides it at runtime for
/// finding the knee.
const SHADOW_NORMAL_OFFSET_TEXELS: f32 = 1.5;
const SHADOW_FILTER_SAMPLES: i32 = 24;

/// Average depth of occluders above this point, or -1 if there are none.
///
/// The first half of PCSS: how far away the blocker is determines how wide its
/// penumbra should be, which is why a contact point is sharp and the same
/// object's shadow is soft metres away.
fn blocker_search(
    atlas_coord: vec2<f32>,
    cascade: u32,
    compare_depth: f32,
    search_radius: f32,
    rotation: f32,
) -> f32 {
    var blocker_sum = 0.0;
    var blocker_count = 0.0;

    for (var i = 0; i < SHADOW_BLOCKER_SAMPLES; i = i + 1) {
        let offset = vogel_disk_sample(u32(i), u32(SHADOW_BLOCKER_SAMPLES), rotation)
            * search_radius;
        let uv = atlas_coord + offset;
        // Clamp into this cascade's quadrant: straying outside samples a
        // neighbouring cascade's depths, which are unrelated.
        let quadrant_min = atlas_uv(cascade, vec2<f32>(0.0));
        let quadrant_max = atlas_uv(cascade, vec2<f32>(1.0));
        let clamped = clamp(uv, quadrant_min, quadrant_max);

        // textureLoad rather than a sampled fetch: the blocker search wants the
        // raw stored depth, and the only sampler bound to the atlas is a
        // comparison sampler, which returns a pass/fail result instead.
        let texel = vec2<i32>(clamped * light.shadow_map_size);
        let depth = textureLoad(shadow_atlas, texel, 0);
        if depth < compare_depth {
            blocker_sum += depth;
            blocker_count += 1.0;
        }
    }

    if blocker_count < 0.5 {
        return -1.0;
    }
    return blocker_sum / blocker_count;
}

/// Whether it is the player's own body (`FIRST_PERSON`). It is in no traced scene, so only its own shadow in the nearest
/// cascade shades it, and the epsilon that is right for the ground (5 cm) let the sun through between his fingers.
var<private> cascade_receiver_own: bool = false;
/// Metres of that epsilon on him: two texels of the nearest cascade. `body_march` has what is nearer.
const OWN_SHADOW_BIAS_M: f32 = 0.012;

//!if CASCADE_SUN
/// How many taps look for a caster above a point (the first on the point itself), and how many weigh its shadow
/// (`cascade_penumbra_shadow`).
const CASCADE_PENUMBRA_BLOCKER_SAMPLES: i32 = 9;
const CASCADE_PENUMBRA_FILTER_SAMPLES: i32 = 12;
/// The tallest gap between a caster and its receiver that the search allows for, in metres.
const CASCADE_PENUMBRA_MAX_GAP: f32 = 30.0;
/// The widest search and the widest filter, in shadow texels; and the narrowest filter, which keeps a contact crisp.
/// Three texels at most: at ten (the 22:42 pair of 17 Dec 2026) twelve taps left a stipple in every soft shadow of
/// a still, which has no frames to average over, and a crown ten metres up lost its dapples to a grey smudge.
const CASCADE_PENUMBRA_MAX_TEXELS: f32 = 3.0;
const CASCADE_PENUMBRA_MIN_TEXELS: f32 = 0.5;

/// Whether the surface being shaded is a thin two-sided card (material flag 1): its cascade sample goes to the sun's
/// side (`sample_shadow_cascade`).
var<private> cascade_receiver_thin: bool = false;

/// Metres of light-space depth in a cascade's box: `ndc.z` is `dot(row 2, world)`, and for an orthographic box that
/// row is one over its depth long. Two kilometres and more (`CASTER_DEPTH_EXTENSION` on both sides of the slab).
fn cascade_depth_metres(cascade: u32) -> f32 {
    let m = light.view_proj[cascade];
    return 1.0 / max(length(vec3<f32>(m[0].z, m[1].z, m[2].z)), 1.0e-9);
}

/// A cascade shadow with the sun's own penumbra (17 Dec 2026; `shading_mode` bit 10, `SOMNIUM_CASCADE_PENUMBRA=1`).
///
/// Under the traced sun the cascades hold what its rays leave out: leaf and grass cards, anything under a metre
/// across, posed bodies. PCSS is off there (its 16 + 24 taps on every pixel were the cost the traced sun took
/// away), so their shadow was one compare, as sharp from a canopy twelve metres up as from a weed, beside traced
/// shadows that soften with distance. Blind judges named it: "leaf shadows uniformly hard-edged". The sun is a
/// disc, and the edge of a shadow is as wide as the gap between caster and receiver times the disc's angle
/// (`light.sun_angular_radius`, which follows the sun's form): 9 mm for each metre under a whole sun.
///
/// PCSS's width was no help: `(receiver - blocker) / blocker` is the similar-triangles ratio of a light at a
/// finite distance, and on an orthographic cascade two kilometres deep it comes to a fiftieth of a texel for a
/// canopy twelve metres up, so its filter sat at its one-texel floor whatever the gap. Here the gap is in metres,
/// and so is the width.
///
/// Nine loads find the casters; where there are none the point is lit and nothing more is read.
fn cascade_penumbra_shadow(
    atlas_coord: vec2<f32>,
    cascade: u32,
    compare_depth: f32,
    texel_world: f32,
    rotation: f32,
) -> f32 {
    let texel_size = 1.0 / light.shadow_map_size;
    // Metres of penumbra radius for each metre between caster and receiver.
    let spread = tan(light.sun_angular_radius);
    let reach = clamp(CASCADE_PENUMBRA_MAX_GAP * spread / texel_world, 1.5, CASCADE_PENUMBRA_MAX_TEXELS);
    let quadrant_min = atlas_uv(cascade, vec2<f32>(0.0));
    let quadrant_max = atlas_uv(cascade, vec2<f32>(1.0));

    var blocker_sum = 0.0;
    var blockers = 0.0;
    for (var i = 0; i < CASCADE_PENUMBRA_BLOCKER_SAMPLES; i = i + 1) {
        // The first tap on the point itself: a twig one texel wide is missed by a ring of eight around it.
        var offset = vec2<f32>(0.0);
        if i > 0 {
            offset = vogel_disk_sample(u32(i - 1), u32(CASCADE_PENUMBRA_BLOCKER_SAMPLES - 1), rotation)
                * (reach * texel_size);
        }
        let at = clamp(atlas_coord + offset, quadrant_min, quadrant_max);
        let depth = textureLoad(shadow_atlas, vec2<i32>(at * light.shadow_map_size), 0);
        if depth < compare_depth {
            blocker_sum += depth;
            blockers += 1.0;
        }
    }
    if blockers == 0.0 {
        return 1.0;
    }

    let gap = (compare_depth - blocker_sum / blockers) * cascade_depth_metres(cascade);
    let radius = clamp(gap * spread / texel_world, CASCADE_PENUMBRA_MIN_TEXELS, reach) * texel_size;
    var lit = 0.0;
    for (var i = 0; i < CASCADE_PENUMBRA_FILTER_SAMPLES; i = i + 1) {
        let offset = vogel_disk_sample(u32(i), u32(CASCADE_PENUMBRA_FILTER_SAMPLES), rotation) * radius;
        // An explicit level: the blocker test above is not uniform control flow, and the atlas has one level.
        lit += textureSampleCompareLevel(
            shadow_atlas, shadow_sampler, clamp(atlas_coord + offset, quadrant_min, quadrant_max), compare_depth);
    }
    return lit / f32(CASCADE_PENUMBRA_FILTER_SAMPLES);
}

//!endif
/// Percentage-closer soft shadows for one cascade.
fn sample_shadow_cascade(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    cascade: u32,
    pixel: vec2<f32>,
) -> f32 {
    // Normal-offset bias: push the sample along the surface normal rather than
    // along depth. Depth bias has to grow with slope to stop acne, and by the
    // time it is large enough on a grazing surface it has detached the shadow
    // from its caster. Offsetting in the plane of the surface sidesteps both.
    // A depth-space bias, not a world-space normal offset.
    //
    // Two previous attempts offset the sample position along the normal by a
    // "world texel size" recovered from the cascade matrix. That recovery is
    // wrong: column 0 of `proj * view` mixes the x, y and depth scales, so its
    // length is not the cascade's world width, and the resulting offset was far
    // enough to walk the sample out of the shadow entirely. Measured directly,
    // the shadow map holds the caster and reports occlusion correctly at the
    // un-offset position — it was only ever the offset that lost it.
    //
    // **Phase 25L: the recovery was taking the wrong vector.** A depth epsilon
    // alone is a constant in NDC, and a cascade's NDC-to-world scale varies by
    // orders of magnitude across the four — so an epsilon tuned to stop acne in
    // cascade 3 detaches shadows in cascade 0, and one tuned for cascade 0 does
    // nothing further out. On the CDLOD dataset, whose relief is metre-scale
    // against a shadow texel covering several metres, that showed as the surface
    // stippled black wherever a texel's stored depth belonged to a neighbouring
    // ridge rather than to this fragment.
    //
    // The fix the earlier attempts wanted is a **world-space** offset of one
    // shadow texel, and it needs the cascade's world-per-NDC scale. `ndc.x` is
    // `dot(row0, world)`, so the gradient of NDC with respect to world position
    // is **row** 0 of the matrix, and world units per NDC unit is the reciprocal
    // of its length. The previous attempts took *column* 0, which for
    // `proj * view` mixes the x, y and depth scales and is not that gradient —
    // which is exactly why the offset came out far enough to walk the sample
    // out of the shadow.
    //
    // glam is column-major, so row 0 is the `.x` of each of the first three
    // columns.
    let m = light.view_proj[cascade];
    let row0 = vec3<f32>(m[0].x, m[1].x, m[2].x);
    let world_per_ndc = 1.0 / max(length(row0), 1e-9);
    // Each cascade occupies one quadrant of the atlas, so its own resolution is
    // half the atlas dimension, spanning 2 NDC units.
    let texel_world = 2.0 * world_per_ndc / (light.shadow_map_size * 0.5);

//!if CASCADE_SUN
    // A thin card lit from behind is offset to its sun side (with the epsilon in metres below): its frame faces the
    // eye, so the offset put the sample behind the card, in the card's own shadow, and the light through a leaf
    // went out. The old epsilon is deeper than any card, which is the only reason it never showed.
    let sun_ward = dot(normal, normalize(light.direction));
    let flip = light.shadow_bias_m > 0.0 && cascade_receiver_thin && sun_ward < 0.0;
    let offset_normal = select(normal, -normal, flip);
    let n_dot_l = saturate(select(sun_ward, -sun_ward, flip));
//!else
    let offset_normal = normal;
    let n_dot_l = saturate(dot(normal, normalize(light.direction)));
//!endif
    // Offset along the surface normal, widened at grazing angles where one
    // texel spans more depth. Offsetting in the plane of the surface rather
    // than along depth is what avoids the acne/peter-panning trade entirely.
    //
    // Phase 25M-2B: quadratic ramp — the old linear `(1 + 2*(1-NdotL))` was
    // too mild for the large texel sizes of outer cascades at grazing angles.
    let grazing = 1.0 - n_dot_l;
    let offset_pos = world_pos
        + offset_normal * texel_world * max(1.0, 4.0 * grazing * grazing) * SHADOW_NORMAL_OFFSET_TEXELS;
    let light_clip = light.view_proj[cascade] * vec4<f32>(offset_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
    let atlas_coord = atlas_uv(cascade, uv);
    // Phase 25M-2: the grazing-angle term belongs to the world-space
    // geometric-normal offset above, not to a mixed-unit depth expression.
    // Keep only a small residual depth epsilon. `texel_world` is measured in
    // metres and cannot be multiplied directly into an NDC depth bias; doing
    // so made the offset explode at grazing angles. The world-space normal
    // offset above is the dimensionally correct grazing-angle treatment.
    // **17 Dec 2026: the epsilon in metres (`light.shadow_bias_m`, `SOMNIUM_CASCADE_BIAS_M`; 0 keeps the constant).**
    // The constant is an NDC depth, and the cascade's box grew a kilometre on both sides for low-sun terrain casters
    // (`CASTER_DEPTH_EXTENSION`): 0.0002 of it is 0.4 m in the nearest cascade and 0.9 m in the last. Nothing in a
    // cascade shadowed a receiver nearer than that along the ray, so at a high sun no stone, weed, grass tuft or
    // foot threw a shadow at all, and a crown's leaves shadowed nothing within 0.4 m. The contact march used to
    // hide it; under the traced sun the march is off and the cascades hold exactly the small things. The caster
    // side's slope-scaled raster bias and the normal offset above are what stop acne; the epsilon left over is
    // for what they do not see, never less than a texel of this cascade and never more than the old constant.
//!if CASCADE_SUN
    var compare_depth = ndc.z - 0.0002;
    if light.shadow_bias_m > 0.0 {
        let bias = select(light.shadow_bias_m, min(light.shadow_bias_m, OWN_SHADOW_BIAS_M), cascade_receiver_own);
        compare_depth = ndc.z - min(max(bias, texel_world) / cascade_depth_metres(cascade), 0.0002);
    }
//!else
    let compare_depth = ndc.z - 0.0002;
//!endif

    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || compare_depth > 1.0 {
        return 1.0;
    }

    let texel_size = 1.0 / light.shadow_map_size;
    let rotation = interleaved_gradient_noise(pixel, u32(light.shadow_map_size) % 64u)
        * 6.28318530;

//!if CASCADE_SUN
    // Bit 10 of shading_mode: the shadow takes the sun's penumbra. A uniform bit, so the frame without it runs the
    // one compare below and none of this.
    if (cluster_params.shading_mode & 1024u) != 0u {
        return cascade_penumbra_shadow(atlas_coord, cascade, compare_depth, texel_world, rotation);
    }
//!endif

    // Bit 1 of shading_mode: PCSS. Off is a single comparison so shadows still
    // exist without the 16+24 tap filter. `enable_pcss` is the compile-time
    // kill: a runtime bit still leaves the loops in the shader.
    if !enable_pcss || (cluster_params.shading_mode & 2u) == 0u {
        return textureSampleCompare(
            shadow_atlas, shadow_sampler, atlas_coord, compare_depth);
    }

    // Search radius scales with the sun's angular size: a larger source casts
    // wider penumbrae, so it has to look further for blockers.
    let search_radius = max(light.sun_angular_radius * 40.0, 2.0) * texel_size;
    let blocker_depth = blocker_search(
        atlas_coord, cascade, compare_depth, search_radius, rotation);

    // No blocker found: fully lit, and no filtering needed.
    if blocker_depth < 0.0 {
        return 1.0;
    }

    // Penumbra width from the similar-triangles relation: the further the
    // blocker is above the receiver, the wider its shadow's soft edge.
    let penumbra = (compare_depth - blocker_depth) / max(blocker_depth, 1e-4);
    let filter_radius = clamp(
        penumbra * light.sun_angular_radius * 400.0,
        1.0,
        16.0,
    ) * texel_size;

    var shadow = 0.0;
    let quadrant_min = atlas_uv(cascade, vec2<f32>(0.0));
    let quadrant_max = atlas_uv(cascade, vec2<f32>(1.0));
    for (var i = 0; i < SHADOW_FILTER_SAMPLES; i = i + 1) {
        let offset = vogel_disk_sample(u32(i), u32(SHADOW_FILTER_SAMPLES), rotation)
            * filter_radius;
        let clamped = clamp(atlas_coord + offset, quadrant_min, quadrant_max);
        shadow += textureSampleCompare(
            shadow_atlas, shadow_sampler, clamped, compare_depth);
    }
    return shadow / f32(SHADOW_FILTER_SAMPLES);
}

/// Sparse-page lookup for the main opaque/terrain path.
///
/// Returns -1 when the page is absent. The caller then samples the resident
/// CSM atlas, making a page-budget miss a coarse shadow rather than a flash of
/// unshadowed geometry.
fn sample_virtual_shadow(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_depth: f32,
) -> f32 {
    if virtual_shadow.budget.z == 0u {
        return -1.0;
    }
    let side = virtual_shadow.geometry.x;
    let page_texels = virtual_shadow.geometry.y;
    let atlas_texels = virtual_shadow.geometry.z;
    let levels = virtual_shadow.geometry.w;
    if side == 0u || page_texels == 0u || atlas_texels == 0u || levels == 0u {
        return -1.0;
    }

    let level = min(get_cascade_index(view_depth), levels - 1u);
    // The physical-page raster uses the same normal-offset convention as CSM.
    let receiver = world_pos + normal * 0.01;
    let clip = light.view_proj[level] * vec4<f32>(receiver, 1.0);
    if abs(clip.w) <= 1e-6 {
        return -1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 {
        return -1.0;
    }

    let virtual_texel = min(vec2<u32>(uv * f32(side)), vec2<u32>(side - 1u));
    let table_index = level * side * side + virtual_texel.y * side + virtual_texel.x;
    let physical = virtual_shadow_pages[table_index];
    if physical == 0xffffffffu {
        return select(1.0, -1.0, virtual_shadow.budget.w != 0u);
    }

    let physical_side = atlas_texels / page_texels;
    let tile = vec2<u32>(physical % physical_side, physical / physical_side);
    let local = fract(uv * f32(side));
    // Keep hardware bilinear filtering half a texel inside this tile so it
    // cannot read an unrelated neighbour from the physical pool.
    let half_texel = 0.5 / f32(page_texels);
    let page_uv = clamp(local, vec2<f32>(half_texel), vec2<f32>(1.0 - half_texel));
    let atlas_uv = (vec2<f32>(tile) + page_uv) / f32(physical_side);
    return textureSampleCompare(
        virtual_shadow_atlas,
        virtual_shadow_sampler,
        atlas_uv,
        ndc.z - 0.0002,
    );
}

// ── Contact shadows (Phase 24X) ─────────────────────────────────────────────
//
// A shadow map cannot resolve contact. Its texels cover centimetres at best,
// and the normal-offset bias from 24H deliberately pushes samples off the
// surface, which erases exactly the darkening where two surfaces meet — a
// trunk against soil, a leaf on the leaf beneath it. Those small dark contacts
// are a large part of why objects read as resting on a surface rather than
// hovering above it.
//
// This marches a short ray through the depth buffer toward the light and looks
// for anything crossing it. Parameters follow Bend Studio's screen-space
// shadows; the wavefront scheduling that makes their version fast is not ported
// here, only the sampling behaviour.

/// Steps along the ray. Short by design — this fills the gap the shadow map
/// leaves at contact range, and anything longer is the shadow map's job.
const CONTACT_STEPS: i32 = 12;
/// World-space length of the march.
const CONTACT_LENGTH: f32 = 0.35;
/// How far behind a depth sample still counts as the same surface.
///
/// Without a thickness limit every thin object casts an infinitely deep
/// shadow volume behind itself, because the march cannot tell a thin leaf from
/// a wall extending away from the camera.
const CONTACT_THICKNESS: f32 = 0.05;

/// `Instance._padding` of a draw that casts no contact shadow (Rust: `instance::NO_CONTACT_SHADOW`).
const NO_CONTACT_SHADOW: u32 = 0x80000000u;

/// Whether what the visibility buffer holds at `uv` may cast a contact shadow.
fn casts_contact_shadow(uv: vec2<f32>) -> bool {
    let dims = vec2<i32>(textureDimensions(vis_buffer));
    let texel = min(vec2<i32>(uv * vec2<f32>(dims)), dims - vec2<i32>(1));
    let vis = textureLoad(vis_buffer, texel, 0).x;
    return vis == 0u || instances[vis - 1u]._padding != NO_CONTACT_SHADOW;
}

fn contact_shadow(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    light_dir: vec3<f32>,
    pixel: vec2<f32>,
) -> f32 {
    // CPU atmospheric transmittance is authoritative for whether direct
    // sunlight still exists; an elevation threshold creates a twilight step.
    if max(light.color.r, max(light.color.g, light.color.b)) <= 1.0e-6 {
        return 1.0;
    }

    let step_world = CONTACT_LENGTH / f32(CONTACT_STEPS);

    // Phase 25L: start the march off the surface, along the normal.
    //
    // The march compares its own depth against the depth buffer, and its first
    // steps are still *on* the surface it started from. On ground seen at a
    // grazing angle — which terrain always is — those steps land within
    // `CONTACT_THICKNESS` of the stored depth, so the surface shadows itself as
    // a fine stipple over everything. Offsetting by one step's worth of world
    // space is below the scale this term exists to resolve and costs nothing.
    let start = world_pos + normal * step_world;

    // Jitter the start so the march's step pattern becomes noise rather than
    // visible banding; TAA then resolves it.
    let jitter = interleaved_gradient_noise(pixel, u32(light.shadow_map_size) % 64u);

    var occluded = 0.0;
    for (var i = 1; i <= CONTACT_STEPS; i = i + 1) {
        let t = (f32(i) + jitter) * step_world;
        let sample_pos = start + light_dir * t;

        let clip = view.view_proj * vec4<f32>(sample_pos, 1.0);
        if clip.w <= 0.0 {
            break;
        }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
            break;
        }

        // Compare the ray's depth against what the depth buffer actually holds
        // at that pixel. Closer stored depth means geometry sits between this
        // point and the light.
        let texel = vec2<i32>(uv * vec2<f32>(textureDimensions(scene_depth)));
        let scene_z = textureLoad(scene_depth, texel, 0);
        // Sky (reversed-Z's cleared 0) is at infinity: nothing there to stand between this point and the light.
        if scene_z <= 0.0 {
            continue;
        }

        // `CONTACT_THICKNESS` is metres. Comparing it to `ndc.z` made the
        // accepted slab grow dramatically with distance because perspective
        // depth is nonlinear; on landscape terrain, unrelated neighbouring
        // triangles then counted as 5 cm blockers and stamped large polygonal
        // shadows across the ground. Reconstruct the sampled surface and do
        // the thickness test in view-space metres instead.
        let scene_ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, scene_z, 1.0);
        let scene_world_h = view.inv_view_proj_rel * scene_ndc;
        let scene_world = scene_world_h.xyz / scene_world_h.w + view.camera_pos;
        let ray_view_depth = -(view.view * vec4<f32>(sample_pos, 1.0)).z;
        let scene_view_depth = -(view.view * vec4<f32>(scene_world, 1.0)).z;
        let diff = ray_view_depth - scene_view_depth;

        // The upper bound is what stops a surface far behind the ray from
        // registering as an occluder. Draws the CPU marked (generated grass,
        // `exclude_from_contact_shadows`) occlude nothing here; looked up only
        // on a hit, so a frame without them pays nothing.
        if diff > 0.0 && diff < CONTACT_THICKNESS && casts_contact_shadow(uv) {
            // Fade with distance so the shadow ends softly instead of stopping
            // at a hard ring where the march runs out.
            occluded = max(occluded, 1.0 - f32(i) / f32(CONTACT_STEPS));
        }
    }

    // Contrast, following Bend's parameter of the same name: contacts are
    // small and a linear falloff reads as haze rather than as shadow.
    return saturate(1.0 - occluded * 4.0);
}

/// `SOMNIUM_BODY_MARCH=1` (light_switches.rs; lane engine, 29 Dec 2026, after lane faces' page): on skin, hair and eyes
/// near the eye a short march to the sun through the depth buffer. A body drawn by its bones is in no traced scene, and
/// the nearest shadow map has 5 mm a texel and lets the first 5 cm go, so the sun shone through his head: no shadow of
/// the nose, red blotches in the shade. Off, nothing changes.
const BODY_MARCH: bool = false;
const BODY_MARCH_STEPS: i32 = 16;
/// Metres; past it the shadow map hears again.
const BODY_MARCH_LENGTH: f32 = 0.08;
/// Metres behind what the picture shows that still count as inside it: half a head, so that a ray through his own
/// head is a hit and not a way out behind it.
const BODY_MARCH_THICK: f32 = 0.12;

/// 0 where his own head, hair or hand stands in the sun's way, 1 where nothing does or past four metres from the eye.
/// All of it relative to the camera: fifteen kilometres out a world metre has steps of 1 mm.
fn body_march(at: vec3<f32>, normal: vec3<f32>, light_dir: vec3<f32>, view_depth: f32, pixel: vec2<f32>) -> f32 {
    let gone = smoothstep(3.0, 4.0, view_depth);
    if gone >= 1.0 || max(light.color.r, max(light.color.g, light.color.b)) <= 1.0e-6 {
        return 1.0;
    }
    var frame = 0u;
    //!if LOCAL_SHADOWS
    frame = lamp_memory.frame;
    //!endif
    let jitter = interleaved_gradient_noise(pixel, frame);
    let start = at - view.camera_pos + normal * 0.0012;
    let dims = vec2<f32>(textureDimensions(scene_depth));
    for (var i = 0; i < BODY_MARCH_STEPS; i = i + 1) {
        // Dense at the skin, where a lid or a lip throws its shadow.
        let t = BODY_MARCH_LENGTH * pow((f32(i) + jitter) / f32(BODY_MARCH_STEPS), 1.5) + 0.0015;
        let ray = start + light_dir * t;
        // The camera itself lies at (0, 0, near, 0) in clip space: x, y and w of a point relative to it need no translation.
        let clip = view.view_proj * vec4<f32>(ray, 0.0);
        if clip.w <= 0.0 {
            break;
        }
        let ndc = clip.xy / clip.w;
        if any(abs(ndc) >= vec2<f32>(1.0)) {
            break;
        }
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        let z = textureLoad(scene_depth, vec2<i32>(uv * dims), 0);
        if z <= 0.0 {
            continue;
        }
        let seen = view.inv_view_proj_rel * vec4<f32>(ndc, z, 1.0);
        let diff = (view.view * vec4<f32>(seen.xyz / seen.w - ray, 0.0)).z;
        if diff > 0.0012 + 0.15 * t && diff < BODY_MARCH_THICK {
            return gone;
        }
    }
    return 1.0;
}

/// Shadow factor in [0,1]; 1.0 = fully lit.
///
/// Blends across the cascade boundary rather than switching at it. An abrupt
/// switch shows as a line across the ground where filter width and resolution
/// change together, and it is far more obvious in motion than in a still.
fn sample_shadow(world_pos: vec3<f32>, normal: vec3<f32>, view_depth: f32, pixel: vec2<f32>) -> f32 {
    let sparse = sample_virtual_shadow(world_pos, normal, view_depth);
    if sparse >= 0.0 {
        var result = sparse;
        if enable_contact && (cluster_params.shading_mode & 4u) != 0u {
            result = min(result, contact_shadow(world_pos, normal, normalize(light.direction), pixel));
        }
        return result;
    }
    let cascade = get_cascade_index(view_depth);
    let near = select(light.cascade_splits[cascade - 1u], 0.0, cascade == 0u);
    let far = light.cascade_splits[cascade];

    var shadow = sample_shadow_cascade(world_pos, normal, cascade, pixel);

    // Contact shadows only ever darken. The shadow map is authoritative for
    // everything at its own scale; this fills in below that scale.
    // Bit 2 of shading_mode: contact march. Default on.
    if enable_contact && (cluster_params.shading_mode & 4u) != 0u {
        shadow = min(shadow, contact_shadow(world_pos, normal, normalize(light.direction), pixel));
    }

    // Blend over the last 10% of the cascade's range.
    //
    // The `max(band, 1e-4)` here was hiding a degenerate case rather than
    // handling it. When `far - near` collapses, dividing by 1e-4 sends
    // `into_band` to a huge positive number, `saturate` pins it to 1, and the
    // mix returns the *next* cascade outright — which does not cover this
    // fragment, so its lookup falls outside and early-returns "lit". Every
    // shadow in the visibility-buffer path was being blended away to nothing
    // this way, while terrain and water kept theirs because neither blends
    // cascades at all. Guard the band instead of dividing by an epsilon.
    let band = (far - near) * 0.1;
    if band > 1e-3 && cascade < 3u {
        let into_band = (view_depth - (far - band)) / band;
        if into_band > 0.0 {
            let next = sample_shadow_cascade(world_pos, normal, cascade + 1u, pixel);
            return mix(shadow, next, saturate(into_band));
        }
    }
    return shadow;
}

// ─── Clustered lighting helpers ──────────────────────────────────────────────

// UE4/5 physically-based inverse-square attenuation with smooth cutoff.
//
// Held finite inside the emitter: a surface closer to a lamp than its bulb
// radius cannot receive more than the bulb's own surface irradiance. The old
// 1 cm floor gave a fixture's housing ~10,000x the light of the room around it,
// so every practical whose Light sits on its own lamp blew out white and bloomed
// into a large splotch in a dark, high-exposure interior.
fn smooth_distance_attenuation(dist: f32, range: f32, radius: f32) -> f32 {
    let ratio = dist / range;
    let ratio2 = ratio * ratio;
    let ratio4 = ratio2 * ratio2;
    let factor = saturate(1.0 - ratio4);
    let floor_r = max(radius, 0.08);
    return (factor * factor) / max(dist * dist, floor_r * floor_r);
}

// Exponential depth slice (matches CPU side)
fn compute_depth_slice(view_depth: f32) -> u32 {
    let near = cluster_params.near;
    let far = cluster_params.far;
    if view_depth <= near { return 0u; }
    if view_depth >= far { return cluster_params.num_slices - 1u; }
    let log_ratio = log(far / near);
    let slice = u32(f32(cluster_params.num_slices) * log(view_depth / near) / log_ratio);
    return min(slice, cluster_params.num_slices - 1u);
}

// ─── Fragment shader ─────────────────────────────────────────────────────────

@fragment
//!if EARLY_DEPTH
@early_depth_test(force)
//!endif
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    atmosphere_aerosol = volumetric_range.b.z;
    let pixel_coords = vec2<i32>(in.clip_pos.xy);
    // Published for the terrain material's stochastic filtering, which needs a
    // screen-space dither index. See `terrain_screen_pixel`.
    terrain_screen_pixel = vec2<u32>(in.clip_pos.xy);
    micro_occlusion = 1.0;
    // Phase TSUSHIMA-F. Set once per pixel, read by `brdf.wgsl`, which cannot
    // reach `cluster_params` itself because it is composed into roots that do
    // not bind the cluster grid.
    brdf_multiscatter = (cluster_params.shading_mode & 64u) != 0u;
    brdf_rough_diffuse = (cluster_params.shading_mode & 128u) != 0u;
    brdf_micro_shadow = (cluster_params.shading_mode & 256u) != 0u;

    // Phase DOOM-C: the screen UV is *derived* from the fragment coordinate,
    // not taken from the interpolator.
    //
    // Both vertex shaders produce the same UV analytically, but not to the last
    // bit: interpolating across a triangle that spans the whole screen and
    // interpolating across an 8-pixel quad give answers a ULP or two apart. That
    // is invisible almost everywhere and decisive at a threshold — a mip level,
    // a hex-tile cell edge, a parallax step count — so the binned path differed
    // from the fullscreen one on 12 684 terrain pixels until this line existed.
    // `clip_pos.xy` is the pixel centre and is exact in both, so this is the
    // only formulation the two paths can agree on.
    let screen_uv = in.clip_pos.xy / vec2<f32>(textureDimensions(vis_buffer));
    let vis_texel    = textureLoad(vis_buffer, pixel_coords, 0).rg;
    let vis_data     = vis_texel.x;

    // ── Sky / background ────────────────────────────────────────────────────
    if shade_kind == ABLATE_SKY || vis_data == 0u {
        if (shade_ablate != ABLATE_OFF && shade_ablate != ABLATE_SKY) || (shade_kind != ABLATE_OFF && shade_kind != ABLATE_SKY) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        let ndc = (screen_uv * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
        // Camera-relative: the difference below is the same, without the absolute inverse's 2^-6 steps.
        // Reversed-Z (Sunscar, 6 Nov 2026): depth 1 is the near plane and 0 infinity, where a perspective's point
        // has w = 0 and its xyz is the ray's direction (undivided, an orthographic view's far plane less its near).
        let near_plane = view.inv_view_proj_rel * vec4<f32>(ndc, 1.0, 1.0);
        let far_plane  = view.inv_view_proj_rel * vec4<f32>(ndc, 0.0, 1.0);
        let ray_dir    = normalize(far_plane.xyz - near_plane.xyz / near_plane.w * far_plane.w);

        // Phase 24C: sample the environment cubemap rather than evaluating a
        // second sky here. That cubemap is now generated by a real atmospheric
        // ray-march (`ibl_gen.wgsl`), and sharing it means the background, the
        // ambient light and the reflections cannot disagree — before this there
        // were three separate gradients maintained by hand.
        let sky = textureSampleLevel(env_cube, env_sampler, ray_dir, 0.0).rgb;

        // Sharp detail at screen resolution, not cubemap resolution.
        let sun_dir = normalize(light.direction);
        let sun_illuminance = dot(light.color, vec3<f32>(0.2126, 0.7152, 0.0722));
        // Phase 25M-2D: physical moon direction from the simplified lunar
        // orbital model in sun.rs, not the old `-sun_dir` full-moon hack.
        let moon_dir = normalize(light.moon_direction);
        let moon_strength = saturate(1.0 - sun_illuminance / 10.0);
        // Under a sky lit above the air (a running day clock) the stars are always there, dimmed only by the air toward
        // the horizon: the day's sky outshines them, and they come out as the twilight fades, not at the sun's last ray.
        // There the stars are also twelve times sky_detail's: its brightest were some forty times under a first-
        // magnitude star's radiance in a pixel, and vanished on a planet-lit sky; the day's sky still hides them all.
        let star_strength = select(moon_strength, star_extinction(ray_dir.y) * 12.0, light.sky_above_air > 0.5);
        // The sun seen through the Lid's wreck (`sun_form.y`): in place of the whole disc, the form's disc cut by the
        // wreck's lanes, with their dust beside it (`sky_sun.wgsl`). The disc keeps sky_detail's brightness in the colour
        // the air left it; what lies beside it is in space, lit by the sun above the air and dimmed by the air along this
        // ray, so it stays lit after the ground's sunset.
        let wreck = light.sun_form.y > 0.5;
        var detail = sky_detail(ray_dir, sun_dir, select(sun_illuminance, 0.0, wreck), moon_dir, moon_strength, star_strength);
//!if DEEP_SNOW
        // A ring of crystals round the sun (sky_sun.wgsl), the sky and it together held under fp16's end.
        detail = min(detail + crystal_ring(ray_dir, sun_dir, light.sun_above.rgb * view_extinction_rgb(sun_dir.y), snow_params.p5.w),
            max(vec3<f32>(60000.0) - sky, detail));
        // A red night's curtains (sky_sun.wgsl), cd/m2: past 2 the same number is theirs. Nothing by day.
        detail += night_hem(ray_dir, sun_dir, view.time, (snow_params.p5.w - 2.0) * 0.22);
//!endif
        // The debris ring orbits far nearer than the planet, so it lies in front of it; the stars and the sun behind.
        var ring = vec3<f32>(0.0);
        if wreck {
            // The celestial pole: the clock's true north (turned by its north offset, `sun_form.z`), raised by the
            // latitude.
            let latitude = radians(light.sun_above.w);
            let north = light.sun_form.z;
            let pole = vec3<f32>(sin(north) * cos(latitude), sin(latitude), cos(north) * cos(latitude));
            let beside = light.sun_above.rgb * view_extinction_rgb(ray_dir.y);
            // In its last ten degrees the disc is kept at least twenty times the sky beside it (`low_sun_lift`), and at
            // any height at least four times it: a wide span of shards (`sun_wreck_span_deg`) spreads the sun so thin
            // that they would read grey on the blue (sunscar-weather, 27 Nov).
            let low_sun = 1.0 - smoothstep(0.03, 0.17, sun_dir.y);
            let floor_lum = max(20.0 * low_sun, 4.0) * dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722));
            detail += fragmented_sun(ray_dir, sun_dir, light.sun_angular_radius, light.color, beside, pole,
                view.time, i32(light.sun_form.x), floor_lum, light.sun_form.w);
            // Form 3 writes its pieces at the fp16 ceiling, so the sky and the sun together are held under it: past
            // 65,504 the target holds infinity (sunscar-weather, 4 Dec).
            if i32(light.sun_form.x) == 3 {
                detail = min(detail, max(vec3<f32>(60000.0) - sky, vec3<f32>(0.0)));
            }
            // The wreck's debris ring across the sky: lit by the sun from below the horizon at dusk, cut by the
            // world's shadow by night, outshone by day.
            ring = debris_ring(ray_dir, sun_dir, pole, beside, view.time);
        }
        // The eye in the sky (somnium.SkyEye): drawn here, behind the cloud
        // composite, where fog does not reach.
        let eye = sky_eye(ray_dir, normalize(light.eye_direction), light.eye_tan_half_width, light.eye_color,
                          light.eye_intensity, light.eye_shape, view.time);
        // The planet over the horizon (somnium.SkyPlanet): behind the air, which dims and reddens it and lays the
        // day's blue in front of it; in front of the stars and the sun's disc, which it hides.
        var planet = vec4<f32>(0.0);
        if light.planet_direction.w > 0.0 {
            planet = sky_planet(ray_dir, normalize(light.planet_direction.xyz), light.planet_direction.w, sun_dir,
                                light.planet_sun.x, light.planet_light.w, light.planet_surface);
            // An eye adapted to the night ground still sees the planet's face, as one sees the Moon's seas; a camera
            // exposed for that ground would show a white disc some eleven stops over it. So as the sun goes down the
            // disc is drawn up to 7.5 stops under its radiance (a fifth of it with the sun 3 degrees down, 1/180 from 8
            // on). Its light on the world (`planet_light`) is not changed.
            let night_eye = exp2(-7.5 * (1.0 - smoothstep(-0.139, 0.0, sun_dir.y)));
            // By day it reads as a daytime moon does, its sunlit face some 40% over the sky round it. Its true radiance
            // is a few per cent of the day sky's (the albedo the night's light needs: 1 lux after dusk), so by day the
            // drawn face is lifted to that share of the sky here, its pattern, phase and terminator kept and its dark
            // part still the sky's colour. As the sky darkens the lift falls to nothing and the true radiance is
            // drawn. The light it casts is never changed.
            let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
            let face = max(light.planet_light.w * light.planet_sun.x / 3.14159265
                           * dot(view_extinction_rgb(ray_dir.y), luma), 1e-4);
            let lift = max(0.5 * dot(sky, luma) / face, 1.0);
            planet = vec4<f32>(planet.rgb * view_extinction_rgb(ray_dir.y) * lift * night_eye, planet.a);
        }

        var background = (sky + detail * (1.0 - planet.a) + planet.rgb + ring) * (1.0 - eye.a) + eye.rgb;
        // Valley fog (a fog with a flat top) lies between the eye and the sky as it lies between the eye and a ridge:
        // from inside it the sky is gone, and comes back as the eye looks up through less of it. The sky's own march
        // has the air in it and not this fog; without this the sky stood clear and blue over a wall of fog (w9
        // stills, 11 Nov 2026). Only a fog with a top: one without is every scene before this, left as it was.
        if volumetric_range.a.x > 0.0 && volumetric_range.b.x > volumetric_range.a.w {
            let slices = f32(textureDimensions(volumetrics).z);
            let far = textureSampleLevel(volumetrics, volumetric_sampler, vec3<f32>(screen_uv, 1.0 - 0.5 / slices), 0.0);
            let lit = exp(far.rgb);
            background = background * far.a + lit;
            // And on past the volume's range to the fog's top, in the colour the volume found it.
            let through = exp(-fog_depth_beyond(ray_dir, 1.0e6));
            background = background * through + lit / max(1.0 - far.a, 0.05) * (1.0 - through);
        }
        return vec4<f32>(background, 1.0);
    }

    // ── PBR surface ─────────────────────────────────────────────────────────
    // Phase 15C: 16/16 split (see visibility.wgsl for the packing).
    // Separate channels, no packing. See visibility.wgsl.
    let instance_id = vis_texel.x - 1u;
    let prim_id     = vis_texel.y;

    let instance = instances[instance_id];
    var material = materials[instance.material_id];
    // In a program for one kind, what no surface of that kind has is set to nothing, and the compiler leaves its code out.
    let is_ground = shade_kind == ABLATE_TERRAIN || (shade_kind == ABLATE_OFF && material.terrain_index >= 0);
    if shade_kind == ABLATE_TERRAIN {
        // As renderer.rs registers a terrain's material.
        material.terrain_index = max(material.terrain_index, 0);
        material.flags = 0u;
        material.alpha_cutoff = 0.0;
        material.transmission = 0.0;
        material.subsurface = 0.0;
        material.emissive_map = -1;
        material.height_map = -1;
        material.weathering = 0.0;
        material.wind_bend = 0.0;
    } else if shade_kind == ABLATE_MESH {
        material.terrain_index = -1;
        material.flags &= ~MATERIAL_GRASS;
        material.alpha_cutoff = 0.0;
    } else if shade_kind == ABLATE_FOLIAGE {
        material.terrain_index = -1;
    }

    // Phase DOOM-B ablation. Placed after the material fetch — which is the
    // earliest point the class is known — and before the triangle setup, so an
    // excluded pixel pays two buffer loads and nothing else. The same three
    // tests `census.wgsl` uses, deliberately: a census and an ablation that
    // disagreed about what "terrain" means would produce a cost table nobody
    // could use.
    if shade_ablate != ABLATE_OFF {
        var pixel_class = ABLATE_MESH;
        if is_ground {
            pixel_class = ABLATE_TERRAIN;
        } else if material.alpha_cutoff > 0.0 {
            pixel_class = ABLATE_FOLIAGE;
        }
        if pixel_class != shade_ablate {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
    }

    var i0 = 0u;
    var i1 = 0u;
    var i2 = 0u;
    var v0: Vertex;
    var v1: Vertex;
    var v2: Vertex;
    var p0: vec3<f32>;
    var p1: vec3<f32>;
    var p2: vec3<f32>;
    var r0: vec3<f32>;
    var r1: vec3<f32>;
    var r2: vec3<f32>;
    var exact = false;
    // An eye always takes its corners from the camera: its triangles are .6 mm wide, the world's grid out here .5 mm, and
    // looked at closely the ball stood in steps, whose edges drew upright pale dashes across it (Caelan, 29 Dec 2026).
    let from_eye = FROM_EYE || instance._padding == FIRST_PERSON || (LIVING_FACES && (material.flags & 8u) != 0u);
    // GPU grass (grass_pool.wgsl): the grass instance's triangle is a blade's, rebuilt as the grass draw built it,
    // in world space with its wind; its colour and root shade are the blade's own.
    let is_grass = grass_material(material);
    // How much of a cut-out card snow hides (snow_deep.wgsl): it lets no light through there. 0 without DEEP_SNOW.
    var card_snow = 0.0;
    var grass_tint = vec3<f32>(1.0);
    var grass_root_ao = 0.0;
    /// The slope a blade stands on (`GRASS_FAR`), and how far its light goes by it: not near, wholly from 40 m.
    var grass_ground = vec3<f32>(0.0, 1.0, 0.0);
    var grass_far = 0.0;
    // `SOMNIUM_GRASS_REAL` (grass.rs): each blade lit by its own state. The grass material keeps this in the float
    // other materials use for their blend height: grass is foliage, which never blends into the ground.
    let grass_real = is_grass && material.ground_blend > 0.5;
    var grass_head = 0.0;
    // How green the blade is, 0 straw to 1 fresh leaf (the table's fresh green has (g - r) / g near 0.44).
    var grass_green = 0.0;
    // A per-blade number in 0..1, from its root.
    var grass_rand = 0.5;
    if is_grass {
        let blade = grass_pool_tri(instance.vertex_offset, prim_id, material, view.wind_time.x);
        v0 = blade.v[0];
        v1 = blade.v[1];
        v2 = blade.v[2];
        p0 = vec3<f32>(v0.pos_x, v0.pos_y, v0.pos_z);
        p1 = vec3<f32>(v1.pos_x, v1.pos_y, v1.pos_z);
        p2 = vec3<f32>(v2.pos_x, v2.pos_y, v2.pos_z);
        grass_tint = blade.colour;
        grass_root_ao = blade.root_ao;
        if GRASS_FAR && grass_real {
            grass_far = smoothstep(10.0, 40.0, distance(blade.root, view.camera_pos));
            grass_ground = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), blade.ground, grass_far));
        }
        grass_head = blade.head;
        grass_green = saturate((blade.colour.g - blade.colour.r) / max(blade.colour.g, 1e-4) / 0.4);
        grass_rand = f32(grass_leaf_hash(u32(abs(blade.root.x) * 97.0) ^ (u32(abs(blade.root.z) * 89.0) * 3u)) & 255u)
            / 255.0;
    } else {
        i0 = indices[instance.index_offset + prim_id * 3u + 0u];
        i1 = indices[instance.index_offset + prim_id * 3u + 1u];
        i2 = indices[instance.index_offset + prim_id * 3u + 2u];

        v0 = vertices[instance.vertex_offset + i0];
        v1 = vertices[instance.vertex_offset + i1];
        v2 = vertices[instance.vertex_offset + i2];

        // The terrain morph the visibility pass applied (terrain_morph.wgsl): the triangle as it was rasterised.
        let m0 = terrain_morph(vec3<f32>(v0.pos_x, v0.pos_y, v0.pos_z), i0, instance.vertex_offset, instance._padding,
                               instance.model, view.camera_pos);
        let m1 = terrain_morph(vec3<f32>(v1.pos_x, v1.pos_y, v1.pos_z), i1, instance.vertex_offset, instance._padding,
                               instance.model, view.camera_pos);
        let m2 = terrain_morph(vec3<f32>(v2.pos_x, v2.pos_y, v2.pos_z), i2, instance.vertex_offset, instance._padding,
                               instance.model, view.camera_pos);
        p0 = (instance.model * vec4<f32>(m0, 1.0)).xyz;
        p1 = (instance.model * vec4<f32>(m1, 1.0)).xyz;
        p2 = (instance.model * vec4<f32>(m2, 1.0)).xyz;
        // The triangle the visibility pass rasterised, wind included (visibility.wgsl):
        // reconstructing the rest pose would shade a leaf where it is not drawn.
        if !is_ground {
            let pivot = instance.model[3].xyz;
            let s0 = wind_offset(p0, pivot, material.wind_bend, material.wind_flutter, view.wind_time.x, view.wind, view.camera_pos);
            let s1 = wind_offset(p1, pivot, material.wind_bend, material.wind_flutter, view.wind_time.x, view.wind, view.camera_pos);
            let s2 = wind_offset(p2, pivot, material.wind_bend, material.wind_flutter, view.wind_time.x, view.wind, view.camera_pos);
            p0 += s0;
            p1 += s1;
            p2 += s2;
            if from_eye {
                let o = pivot - view.camera_pos;
                r0 = (instance.model * vec4<f32>(m0, 0.0)).xyz + o + s0;
                r1 = (instance.model * vec4<f32>(m1, 0.0)).xyz + o + s1;
                r2 = (instance.model * vec4<f32>(m2, 0.0)).xyz + o + s2;
                exact = true;
            }
        }
    }
    // The corners as everything below takes them: in world metres, or from the eye (`seen_from` = zero).
    let seen_from = select(view.camera_pos, vec3<f32>(0.0), from_eye);
    if !exact {
        let o = view.camera_pos - seen_from;
        r0 = p0 - o;
        r1 = p1 - o;
        r2 = p2 - o;
    }

    // Camera-relative, as the visibility pass rasterised them (depth_tie.wgsl `depth_tie_clip`): a world position
    // kilometres from the origin keeps only millimetres in f32, and projecting it whole stepped the barycentrics,
    // and with them everything they interpolate (Sunscar, 31 Oct 2026: blocky ground at the feet 15 km out).
    let eye_clip = vec4<f32>(0.0, 0.0, view.wind_time.zw);
    let c0 = view.view_proj * vec4<f32>(r0 - seen_from, 0.0) + eye_clip;
    let c1 = view.view_proj * vec4<f32>(r1 - seen_from, 0.0) + eye_clip;
    let c2 = view.view_proj * vec4<f32>(r2 - seen_from, 0.0) + eye_clip;

    let ndc0 = c0.xy / c0.w;
    let ndc1 = c1.xy / c1.w;
    let ndc2 = c2.xy / c2.w;

    let target_ndc = (screen_uv * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
    var bary = vis_barycentric(ndc0, ndc1, ndc2, c0.w, c1.w, c2.w, target_ndc);
    // In world space where screen space loses it: a vertex within a metre of the eye's plane, or behind it
    // (`ray_barycentric`). Its neighbours below follow.
    let near_eye = min(c0.w, min(c1.w, c2.w)) < 1.0;
    if near_eye {
        let rc = ray_barycentric(r0, r1, r2, seen_from, target_ndc);
        if rc.w > 0.0 {
            bary = rc.xyz;
        }
    }

    let uv0 = vec2<f32>(v0.u, v0.v);
    let uv1 = vec2<f32>(v1.u, v1.v);
    let uv2 = vec2<f32>(v2.u, v2.v);
    var uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    var paint_slot = 0u;
    var paint_mask = vec4<f32>(0.0);
    // A slot whose masks are the surface's light, baked into its vertices as a PS2 game baked it
    // (`VertexPaintComponent::baked_light`, slot word 16 bit 16): 0.5 is the texture as painted, 1 twice as bright.
    var baked = false;
    var baked_light = vec3<f32>(0.0);
    // Grass has no paint, and its instance lies past the paint table.
    if !is_ground && !is_grass {
        paint_slot = vertex_paint_slot(instance_id);
        if paint_slot != 0u {
            baked = ((vertex_paint[paint_slot + 16u] >> 16u) & 1u) != 0u;
            let mask = vertex_paint_mask(paint_slot, i0, i1, i2, bary);
            if baked {
                baked_light = mask.rgb * 2.0;
            } else {
                // Header word 6 fades all paint toward the bare material (`VertexPaintPool::fade`).
                paint_mask = mask * (1.0 - saturate(bitcast<f32>(vertex_paint[6])));
            }
        }
    }

    // Phase 25N: analytic UV gradients. Implicit dpdx across a vis-buffer
    // 2×2 quad straddles unrelated triangles, so foliage mips jump per pixel.
    // Evaluate this triangle's barycentric at the neighbouring pixels instead.
    //
    // The neighbour reconstructs used to run even when Analytic Mips was off
    // (the result was then zeroed). That is two extra vis-buffer barycentrics
    // on every terrain pixel for a feature terrain does not use.
    var uv_ddx = vec2<f32>(0.0);
    var uv_ddy = vec2<f32>(0.0);
    var paint_pos_ddx = vec3<f32>(0.0);
    var paint_pos_ddy = vec3<f32>(0.0);
    let analytic_grad = (cluster_params.shading_mode & 8u) != 0u;
    if analytic_grad {
        let pixel = 1.0 / vec2<f32>(textureDimensions(vis_buffer));
        var bary_x = vis_barycentric(ndc0, ndc1, ndc2, c0.w, c1.w, c2.w, target_ndc + vec2<f32>(2.0 * pixel.x, 0.0));
        var bary_y = vis_barycentric(ndc0, ndc1, ndc2, c0.w, c1.w, c2.w, target_ndc + vec2<f32>(0.0, -2.0 * pixel.y));
        if near_eye {
            let rx = ray_barycentric(r0, r1, r2, seen_from, target_ndc + vec2<f32>(2.0 * pixel.x, 0.0));
            let ry = ray_barycentric(r0, r1, r2, seen_from, target_ndc + vec2<f32>(0.0, -2.0 * pixel.y));
            if rx.w > 0.0 && ry.w > 0.0 {
                bary_x = rx.xyz;
                bary_y = ry.xyz;
            }
        }
        uv_ddx = ((uv0 * bary_x.x + uv1 * bary_x.y + uv2 * bary_x.z) - uv) * view.lod_scale;
        uv_ddy = ((uv0 * bary_y.x + uv1 * bary_y.y + uv2 * bary_y.z) - uv) * view.lod_scale;
        // World-position gradients for the world-projected paint layers,
        // only where a layer can show.
        if paint_slot != 0u {
            let here = r0 * bary.x + r1 * bary.y + r2 * bary.z;
            paint_pos_ddx = ((r0 * bary_x.x + r1 * bary_x.y + r2 * bary_x.z) - here) * view.lod_scale;
            paint_pos_ddy = ((r0 * bary_y.x + r1 * bary_y.y + r2 * bary_y.z) - here) * view.lod_scale;
        }
        // The PS2 picture (`retro`, bit 512): textures two mip levels coarser than the screen asks for (its 128 to 256
        // texel maps), a whole level with no blend to the next (the bands show, as they did: it filtered within one
        // level), the same along both screen axes (no anisotropic filtering then). Sized by the albedo map.
        // On the way there (bits 16 to 23: how far in) they coarsen gradually and only snap to whole levels at the end.
        // A surface with baked light is a PS2 level's own (its maps already 64 to 256 texels): whole levels, not coarser.
        if (cluster_params.shading_mode & 512u) != 0u && material.albedo_map >= 0 {
            let amount = f32((cluster_params.shading_mode >> 16u) & 255u) / 255.0;
            let coarser = select(2.0, 0.0, baked);
            let size = vec2<f32>(textureDimensions(textures[material.albedo_map], 0));
            let along_x = length(uv_ddx * size);
            let along_y = length(uv_ddy * size);
            let footprint = max(along_x, along_y);
            if footprint > 0.0 && min(along_x, along_y) > 0.0 {
                var level = log2(footprint) + coarser * amount;
                if amount > 0.99 {
                    level = round(log2(footprint)) + coarser;
                }
                let texels = exp2(max(level, 0.0));
                uv_ddx *= mix(along_x, texels, amount) / along_x;
                uv_ddy *= mix(along_y, texels, amount) / along_y;
            }
        }
    }

    let normal_interp = normalize(
        vec3<f32>(v0.norm_x, v0.norm_y, v0.norm_z) * bary.x +
        vec3<f32>(v1.norm_x, v1.norm_y, v1.norm_z) * bary.y +
        vec3<f32>(v2.norm_x, v2.norm_y, v2.norm_z) * bary.z
    );
    var geo_normal = normalize((instance.model * vec4<f32>(normal_interp, 0.0)).xyz);

    // Hard-surface meshes bias along their real triangle plane. Terrain is the
    // important exception: its central-difference vertex normals describe one
    // continuous height field, while the per-face normal jumps at every fan
    // triangle. Using that discontinuous normal for receiver bias made the
    // shadow term reproduce the topology as large dark triangles. Terrain
    // therefore uses the smooth geometric normal; normal maps remain excluded.
    let face_cross = cross(r1 - r0, r2 - r0);
    var shadow_normal = geo_normal;
    if !is_ground && dot(face_cross, face_cross) > 1.0e-16 {
        shadow_normal = normalize(face_cross);
        if dot(shadow_normal, geo_normal) < 0.0 {
            shadow_normal = -shadow_normal;
        }
    }

    let hit_point = r0 * bary.x + r1 * bary.y + r2 * bary.z + (view.camera_pos - seen_from);
    // The same point in the mesh's own space: a terrain's coordinates come from it (`terrain_xz`, below).
    let local_hit = vec3<f32>(v0.pos_x, v0.pos_y, v0.pos_z) * bary.x
        + vec3<f32>(v1.pos_x, v1.pos_y, v1.pos_z) * bary.y
        + vec3<f32>(v2.pos_x, v2.pos_y, v2.pos_z) * bary.z;

    let dbg = select(0.0, light._pad2_z, enable_debug);
    // Source texels per world metre, independent of camera distance, render
    // resolution and mip selection. Evaluate before lighting/normal maps.
    if dbg > 34.5 && dbg < 35.5 {
        var density = 0.0;
        if is_ground {
            // Terrain UVs address splats, not layer textures. Report nominal
            // authored density of the dominant painted layer, including when
            // the visible colour comes from a clipmap. This is deliberately
            // not a claim about cache residency or cliff-projection stretch.
            let terrain_index = u32(material.terrain_index);
            let tm = terrain_materials[terrain_index];
            let splats = terrain_fetch_splats(tm, terrain_index, uv,
                dpdx(hit_point.xz) * tm.inv_world_size,
                dpdy(hit_point.xz) * tm.inv_world_size);
            let pick = terrain_pick_painted(splats, tm, hit_point.xz - tm.terrain_origin);
            let map = terrain_layer_albedo_map(tm, terrain_index, pick.layer.x);
            if map >= 0 && pick.weight.x > 0.0 {
                let dims = vec2<f32>(textureDimensions(textures[map], 0));
                density = sqrt(dims.x * dims.y) * abs(terrain_layer_tiling(tm, terrain_index, pick.layer.x));
            }
        } else if material.albedo_map >= 0 {
            let world_area = length(face_cross);
            let du = uv1 - uv0;
            let dv = uv2 - uv0;
            let uv_area = abs(du.x * dv.y - du.y * dv.x);
            if world_area > 1.0e-12 && uv_area > 1.0e-12 {
                let dims = vec2<f32>(textureDimensions(textures[material.albedo_map], 0));
                // Both areas omit 1/2, which cancels. Model scaling is already
                // in face_cross; rectangular maps and mirrored UVs are valid.
                density = sqrt(uv_area * dims.x * dims.y / world_area);
            }
        }
        if density <= 0.0 {
            return vec4<f32>(0.18, 0.18, 0.18, 1.0);
        }
        // Continuous logarithmic scale: each colour stop doubles resolution.
        let stops = array<vec3<f32>, 5>(
            vec3<f32>(0.02, 0.08, 1.0), vec3<f32>(0.0, 1.0, 1.0),
            vec3<f32>(0.05, 1.0, 0.02), vec3<f32>(1.0, 1.0, 0.0),
            vec3<f32>(1.0, 0.02, 0.01));
        let level = clamp(log2(density / 128.0), 0.0, 4.0);
        let band = min(u32(level), 3u);
        return vec4<f32>(mix(stops[band], stops[band + 1u], level - f32(band)), 1.0);
    }

    // Phase 17D: a double-sided surface can be seen from behind, where its
    // authored normal points away and every lighting term comes out dark. Flip
    // it toward the viewer. Only for materials flagged double-sided — doing it
    // unconditionally would light the inside of closed geometry.
    // Phase 25M-2: face the material frame toward the viewer and handle light
    // arriving from the back with the explicit two-sided transmission lobe.
    // Keep the material frame tied to the visible face. Back lighting is an
    // explicit transmission lobe; it must not flip normals as the sun sets.
    let view_dir_early = normalize(view.camera_pos - hit_point);
    if (material.flags & 1u) != 0u && dot(geo_normal, view_dir_early) < 0.0 {
        geo_normal = -geo_normal;
        shadow_normal = -shadow_normal;
    }
//!if CASCADE_SUN
    cascade_receiver_thin = (material.flags & 1u) != 0u;
//!endif

    // TBN matrix (derived from edge vectors + UV deltas, no vertex tangents)
    let edge0 = r1 - r0;
    let edge1 = r2 - r0;
    let duv0  = uv1 - uv0;
    let duv1  = uv2 - uv0;

    // Degenerate UVs have to be detected, not nudged past.
    //
    // This read `1.0 / (tbn_det + 1e-7)`, which does not rescue a degenerate
    // triangle — it manufactures a huge `inv_det`, and when the numerator is
    // also near zero `normalize` returns NaN. A NaN normal reflects whatever
    // the environment map holds, so on foliage it came out as flat facets of
    // sky blue scattered through the canopy, across bark, and streaked down
    // grass blades. Packed foliage atlases produce exactly this: collinear or
    // duplicated UVs on cards, and mirrored islands that flip the determinant.
    //
    // Adding an epsilon is also wrong for a *negative* determinant near
    // -1e-7, where it pushes the denominator toward zero rather than away.
    let tbn_det = duv0.x * duv1.y - duv1.x * duv0.y;
    var tangent = vec3<f32>(0.0);
    var tbn_valid = abs(tbn_det) > 1.0e-12;
    if tbn_valid {
        let raw_tangent = (edge0 * duv1.y - edge1 * duv0.y) / tbn_det;
        if dot(raw_tangent, raw_tangent) > 1.0e-16 {
            tangent = normalize(raw_tangent);
            // Gram-Schmidt can also collapse, when the tangent is parallel to
            // the normal.
            let ortho = tangent - dot(tangent, geo_normal) * geo_normal;
            if dot(ortho, ortho) > 1.0e-12 {
                tangent = normalize(ortho);
            } else {
                tbn_valid = false;
            }
        } else {
            tbn_valid = false;
        }
    }
    if !tbn_valid {
        // A stable arbitrary frame. The normal map is skipped below when the
        // frame is arbitrary, since applying one to a meaningless tangent is
        // how the garbage got in.
        let up = select(
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(1.0, 0.0, 0.0),
            abs(geo_normal.y) > 0.99,
        );
        tangent = normalize(cross(up, geo_normal));
    }
//!if VERTEX_TANGENTS
    // Per-vertex tangents (SOMNIUM_VERTEX_TANGENTS=1, `shading_mode` bit 2048). The frame above is the triangle's
    // own, so it turns at every edge inside a UV island (1 to 4 degrees at the median on the cliff scans, 20 and
    // more at the worst edges) and a grazing sun draws the triangles on the rock; the map was baked against a
    // tangent that varies across the surface. Where all three corners carry one, the tangent is theirs,
    // interpolated like the normal. A corner without (a mirror line, terrain, grass, a posed body) keeps the
    // triangle's frame for the whole triangle, and so does far ground below.
    if (cluster_params.shading_mode & 2048u) != 0u && tbn_valid && !is_grass {
        let held = arrayLength(&vertex_tangents);
        let corner = vec3<u32>(i0, i1, i2) + vec3<u32>(instance.vertex_offset);
        if all(corner < vec3<u32>(held)) {
            let word0 = vertex_tangents[corner.x];
            let word1 = vertex_tangents[corner.y];
            let word2 = vertex_tangents[corner.z];
            if (word0 & word1 & word2 & 0x80000000u) != 0u {
                let own_space = decode_vertex_tangent(word0) * bary.x + decode_vertex_tangent(word1) * bary.y
                    + decode_vertex_tangent(word2) * bary.z;
                let in_world = (instance.model * vec4<f32>(own_space, 0.0)).xyz;
                let on_surface = in_world - dot(in_world, geo_normal) * geo_normal;
                if dot(on_surface, on_surface) > 1.0e-12 {
                    tangent = normalize(on_surface);
                }
            }
        }
    }
//!endif
    // Handedness, from the sign of the UV determinant.
    //
    // A mirrored UV island has the opposite determinant to its neighbours, and
    // mirroring is routine on bark and other trunk-like meshes because it
    // halves the texture needed for a symmetric surface. Without this sign the
    // bitangent points the wrong way there, which inverts the normal map's
    // green channel and tilts the shading normal away from the light. It shows
    // as hard-edged patches that follow UV seams rather than anything in the
    // geometry — dark navy where the wrongly-tilted normal picks up sky
    // instead of sun.
    //
    // glTF's v runs down the image, so an unmirrored island on a front-facing
    // (counter-clockwise) triangle has a NEGATIVE determinant, and the map's
    // green (+Y, up the image) is -dP/dv = cross(N, T) there. Sunscar, 30 Oct
    // 2026: this read `* handedness`, which inverted green on every island
    // (a raking sun lit stones from below; the DirectX-green copy of the same
    // scan looked right). The forward passes' screen-derivative frames
    // (`transparent.wgsl`, `preview_studio.wgsl`) already agree with this one.
    // Far ground (flag 64: the stand-ins and backdrop, whose UV is their own plan x, z): one continuous frame, the
    // tile's +x laid onto the shading normal's plane. The edge frame above changes at every triangle, 28-44 deg
    // across a quad's diagonal on a cliff, so a baked far normal map (tools: far_nm, 17 Dec 2026) could only be
    // right for one of each pair. Far ground has no mirrored UVs, so the handedness below still holds.
    if (material.flags & 64u) != 0u {
        let far_x = vec3<f32>(1.0, 0.0, 0.0) - geo_normal.x * geo_normal;
        if dot(far_x, far_x) > 1.0e-6 {
            tangent = normalize(far_x);
        }
    }
    let handedness = select(-1.0, 1.0, tbn_det >= 0.0);
    let bitangent = cross(geo_normal, tangent) * -handedness;
    let tbn       = mat3x3<f32>(tangent, bitangent, geo_normal);

    // Parallax occlusion: every map below is sampled at the displaced UV.
    // Faded out past 30 m, where the relief is sub-pixel and the march is waste.
    // A negative depth is a window onto a room (interior mapping): no fade,
    // since the room is the window's whole content at any distance.
    var interior_shade = 1.0;
    if material.height_depth < 0.0 && abs(tbn_det) > 1.0e-12 {
        let dpdu = (edge0 * duv1.y - edge1 * duv0.y) / tbn_det;
        let dpdv = (edge1 * duv0.x - edge0 * duv1.x) / tbn_det;
        let room = interior_uv(uv, view_dir_early, geo_normal, dpdu, dpdv, -material.height_depth);
        uv = room.xy;
        interior_shade = room.z;
    } else if material.height_map >= 0 && material.height_depth > 0.0 && abs(tbn_det) > 1.0e-12
        && distance(hit_point, view.camera_pos) < 30.0 {
        let dpdu = (edge0 * duv1.y - edge1 * duv0.y) / tbn_det;
        let dpdv = (edge1 * duv0.x - edge0 * duv1.x) / tbn_det;
        uv = parallax_uv(material.height_map, uv, view_dir_early, geo_normal, dpdu, dpdv,
            material.height_depth, uv_ddx, uv_ddy);
    }
    // After the gradients: they stay those of the unshifted place, right to a factor of two.
    var eye_place = vec2<f32>(99.0);
    if LIVING_FACES && (material.flags & 8u) != 0u && abs(tbn_det) > 1.0e-12 {
        eye_place = (uv - vec2<f32>(0.5)) * vec2<f32>(34.0, -34.0);
        uv = cornea_uv(uv, view_dir_early * tbn);
    }

    // PBR surface setup
    var surface: Surface;
    surface.albedo    = material.base_color.rgb;
    surface.normal    = geo_normal;
    // A grass blade is lit partly as the ground under it is: its own normal lies near the horizontal, so under a
    // high sky a sward of them read grey and dull beside the tufts and the photographs (fr_gg_1, 19 Nov). After the
    // two-sided flip, tilted toward up: some near the eye, where each blade's own shape reads, most far off, where
    // the sward is a surface (Ghost of Tsushima blends toward the clump's normal with distance).
    if is_grass {
        let tilt = mix(0.45, 0.85, smoothstep(5.0, 40.0, distance(hit_point, view.camera_pos)));
        surface.normal = normalize(mix(geo_normal, grass_ground, tilt));
    }
    // De-tiling needs the analytic gradients: implicit ones jump at every
    // region's offset and would pick the finest mip along the seams.
    let detiled = material.detile > 0.5 && analytic_grad;
    var dt: Detile;
    if detiled {
        dt = detile_uv(uv);
    }
    // Skin's scatter, 0 for everything else. The albedo texture's alpha
    // scales it per texel (an ear more than a brow).
    var skin = material.subsurface;
    // Far ground (flag 64) takes its colour map from above, so on a steep face one texel runs down the whole wall in a
    // streak: there the map is read at level 3 instead, the slope's own tone without the smear (eyes_far21, 27 Nov).
    var far_steep = 0.0;
    var far_steep_albedo = vec3<f32>(1.0);
    if (material.flags & 64u) != 0u && material.albedo_map >= 0 {
        far_steep = far_ground_steep(geo_normal);
        if far_steep > 0.0 {
            far_steep_albedo = textureSampleLevel(textures[material.albedo_map], default_sampler, uv, 3.0).rgb;
        }
    }
//!if DEEP_SNOW
    // A far map says itself where snow lies if its alpha is not full: a map without one is 1 in its last level.
    let far_paints_snow = (material.flags & 64u) != 0u && material.albedo_map >= 0
        && textureSampleLevel(textures[material.albedo_map], default_sampler, uv, 15.0).a < 0.9;
//!endif
    if material.albedo_map >= 0 {
        if detiled {
            let a = textureSampleGrad(textures[material.albedo_map], default_sampler, dt.a, uv_ddx, uv_ddy).rgb;
            let b = textureSampleGrad(textures[material.albedo_map], default_sampler, dt.b, uv_ddx, uv_ddy).rgb;
            dt.t = smoothstep(0.2, 0.8, dt.f - 0.1 * dot(a - b, vec3<f32>(1.0)));
            surface.albedo *= mix(a, b, dt.t);
        } else if analytic_grad {
            let texel = textureSampleGrad(
                textures[material.albedo_map], default_sampler, uv, uv_ddx, uv_ddy);
            surface.albedo *= mix(texel.rgb, far_steep_albedo, far_steep);
            skin *= texel.a;
//!if DEEP_SNOW
            if far_paints_snow { snow_painted = texel.a; }
//!endif
        } else {
            let texel = textureSample(textures[material.albedo_map], default_sampler, uv);
            surface.albedo *= mix(texel.rgb, far_steep_albedo, far_steep);
            skin *= texel.a;
//!if DEEP_SNOW
            if far_paints_snow { snow_painted = texel.a; }
//!endif
        }
    }
    surface.albedo *= interior_shade;
    if is_grass {
        // Dark at the root, bright at the tip: low in the sward a blade sits in the others' shadow for the sun as well
        // as the sky (grass casts none), and its tip catches the light (the lead, 21:42: "one flat tone").
        if grass_real {
            // Deeper at the root (the photographs' sward is dark between its tops, gaps_sheet 3 Dec); a green blade's
            // last fifth browns toward straw; a seed stem's shaft is olive-straw under its head (or flower).
            let along = saturate(uv.y);
            var tint = grass_tint;
            if grass_head > 0.5 {
                // A flower (2) is coloured on its tip's dot only; a seed head from 0.6 up, darker than bleached straw.
                let head_from = select(0.6, 0.91, grass_head > 1.5);
                let top = select(grass_tint * 0.72, grass_tint, grass_head > 1.5);
                tint = mix(mix(vec3<f32>(0.15, 0.13, 0.065), grass_tint, 0.25), top, smoothstep(head_from, head_from + 0.04, along));
            }
            tint = mix(tint, tint * vec3<f32>(1.2, 1.0, 0.62), 0.5 * smoothstep(0.8, 1.0, along) * grass_green);
            surface.albedo *= tint * mix(0.55, 1.2, pow(along, 0.6));
        } else {
            surface.albedo *= grass_tint * mix(0.6, 1.1, pow(saturate(uv.y), 0.6));
        }
    }
    // Foliage remembered alive (`VertexPaintPool::green`, header word 7): withered leaf colour is
    // pulled to a living green at the leaf's own brightness.
    if (material.flags & 2u) != 0u {
        let living = saturate(bitcast<f32>(vertex_paint[7]));
        if living > 0.0 {
            let luma = dot(surface.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            surface.albedo = mix(surface.albedo, vec3<f32>(0.36, 0.86, 0.19) * (luma * 1.6), living);
        }
    }

    surface.occlusion = 1.0;
    surface.roughness = max(material.roughness, 0.05);
    surface.metallic  = material.metallic;
    if material.metallic_roughness_map >= 0 {
        let mr = sample_material_map(material.metallic_roughness_map, uv, dt, detiled, uv_ddx, uv_ddy,
            analytic_grad);
        surface.roughness = max(mr.g, 0.05);
        surface.metallic  = mr.b;
    }
    // A fresh leaf's cuticle is waxier than straw: 0.42 green to 0.78 dry, each blade 0.85x to 1.15x its own (one
    // 0.55 for every blade read as plastic). The foliage floor below still holds it off a mirror at grazing angles.
    if grass_real {
        surface.roughness = mix(0.78, 0.42, grass_green) * mix(0.85, 1.15, grass_rand);
    }
    // Phase 24I: fold screen-space occlusion into the baked term.
    //
    // Multiplied rather than replacing: the two measure different things. A
    // baked map knows about detail too small or too enclosed to appear on
    // screen, while GTAO knows about geometry the map's author never saw —
    // a trunk meeting terrain, one object resting against another. Taking the
    // minimum would discard whichever is more informative at any given pixel.
    let gtao = textureLoad(gtao_tex, pixel_coords, 0);
    surface.occlusion = surface.occlusion * gtao.a;
    screen_occlusion = gtao.a;

    // GTAO works in view space; the gather happens in world space.
    let bent_view = gtao.rgb * 2.0 - 1.0;
    let bent_world = normalize(
        (transpose(view.view) * vec4<f32>(bent_view, 0.0)).xyz);
    // Two horizon slices give weak directional evidence at low occlusion.
    // Fade their normal override with occlusion so sample rotation cannot tint
    // an almost-open wall in bands. Scalar contact visibility remains intact.
    let bent_weight = select(0.0, 1.0 - gtao.a, length(bent_view) > 0.1);
    surface.bent_normal = normalize(mix(geo_normal, bent_world, bent_weight));

    // Occlusion comes from its own texture, never from the metallic-roughness
    // map: glTF leaves that map's red channel undefined, and models that store
    // AO separately (the damaged helmet among them) leave it at zero, which
    // read as occlusion renders pitch black.
    //
    // Foliage leans on this heavily — a grass tuft's interior sits in its own
    // shade, and without it every blade receives full open sky.
    if material.occlusion_map >= 0 {
        let material_occlusion = sample_material_map(material.occlusion_map, uv, dt, detiled, uv_ddx,
            uv_ddy, analytic_grad).r;
        // GTAO and the authored map see different scales. Keep both instead of
        // replacing the screen-space visibility on every mapped material.
        surface.occlusion *= material_occlusion;
        // Phase TSUSHIMA-F1: the *material-scale* half, kept separately.
        micro_occlusion = material_occlusion;
    }
    // A blade in a sward sits in the others' shade, darkest at the root (grass casts no shadow; this is its share).
    if is_grass {
        let blade_occlusion = mix(1.0 - grass_root_ao, 1.0, sqrt(saturate(uv.y)));
        surface.occlusion *= blade_occlusion;
        micro_occlusion = blade_occlusion;
    }

    var normal_variance = 0.0;
    // The PS2 picture has no per-pixel normal mapping: its surfaces are their geometry and their texture.
    if material.normal_map >= 0 && tbn_valid && ((cluster_params.shading_mode >> 16u) & 255u) < 128u {
        let nm_sample = sample_material_map(material.normal_map, uv, dt, detiled, uv_ddx, uv_ddy,
            analytic_grad).rgb;
        let source_normal = nm_sample * 2.0 - vec3<f32>(1.0);
        var tangent_n = source_normal;
        tangent_n = vec3<f32>(tangent_n.xy * material.normal_scale, tangent_n.z);
        // Fine detail too small for the material's own maps (`pool.rs` `detail_flags`): the metal's or the other kind's
        // sheet, laid on the map's normal. It fades with distance by itself: its mips average to a flat normal.
        if (material.flags >> 10u) != 0u && material.height_map >= 0 && analytic_grad {
            let steel = surface.metallic > 0.5;
            let tiles = f32(select(material.flags >> 21u, (material.flags >> 10u) & 2047u, steel));
            if tiles > 0.0 {
                let sheet = textureSampleGrad(textures[material.height_map], default_sampler, uv * tiles,
                    uv_ddx * tiles, uv_ddy * tiles) * 2.0 - 1.0;
                let slope = select(sheet.ba, sheet.rg, steel);
                tangent_n = vec3<f32>(tangent_n.xy + slope, tangent_n.z);
                // A scratch's or a pore's walls are rougher than what lies between them.
                surface.roughness = min(surface.roughness + 0.3 * dot(slope, slope), 1.0);
            }
        }
        surface.normal = normalize(tbn * tangent_n);

        // Phase 24F: specular anti-aliasing. A normal-map texel that averages
        // many differently-oriented normals has a *shorter* vector than a unit
        // one — the shortening measures how much detail the mip threw away.
        // Toksvig's insight is that this recovers the lost variance, which is
        // then folded into roughness so the lobe widens instead of sparkling.
        //
        // Without it, thin or distant detail flickers on every camera move, and
        // TAA fights the flicker rather than resolving it.
        let len = length(tbn * source_normal);
        normal_variance = saturate(1.0 - len * len) * min(material.normal_scale * material.normal_scale, 1.0);
    }

    if CALM_GLINTS {
        // Taken for every pixel (a derivative wants its whole quad), used on metal whose quad lies on one thing.
        let turn_x = dpdx(surface.normal);
        let turn_y = dpdy(surface.normal);
        let one_thing = fwidth(f32(instance_id)) == 0.0;
        if one_thing && surface.metallic > 0.5 {
            // A quarter of the squared turn is a pixel's share of it, twice that the lobe's; never past 0.18.
            normal_variance += min(0.5 * (dot(turn_x, turn_x) + dot(turn_y, turn_y)), 0.18);
        }
    }

    // Widen roughness by the variance the normal map lost to mipping.
    // Squared because roughness is perceptual and alpha is what the BRDF uses.
    if normal_variance > 0.0 {
        let alpha = surface.roughness * surface.roughness;
        surface.roughness = sqrt(sqrt(saturate(alpha * alpha + normal_variance)));
    }

    // Authored weathering; see `apply_weathering`. After the maps and the
    // normal-variance widening, before any path that overrides the surface.
    if material.weathering > 0.0 {
        let up_axis = instance.model[1].xyz;
        let local_height = dot(hit_point - instance.model[3].xyz, up_axis)
            / max(dot(up_axis, up_axis), 1.0e-6);
        // The same fade that takes paint back takes the authored weathering back with it.
        apply_weathering(&surface, material.weathering * (1.0 - saturate(bitcast<f32>(vertex_paint[6]))),
            hit_point, geo_normal, local_height, micro_occlusion);
    }
    // Far ground; see `apply_far_ground`.
    if (material.flags & 64u) != 0u {
//!if TERRAIN_FAR_DETAIL
        let far_base = surface.albedo;
//!endif
        // The same test as the normal map's own read above: a map that was not read gives no relief.
        apply_far_ground(&surface, hit_point, length(hit_point - view.camera_pos), geo_normal,
            material.normal_map >= 0 && tbn_valid && ((cluster_params.shading_mode >> 16u) & 255u) < 128u);
//!if TERRAIN_FAR_DETAIL
        if (cluster_params.shading_mode & 4096u) != 0u {
            // In the tiles' own coordinates (`terrain_xz`), so a scan lies where the tile beside it laid it.
            let far_xz = hit_point.xz - terrain_materials[0].terrain_origin;
            apply_far_ground_detail(&surface, far_base, far_xz, dpdx(far_xz), dpdy(far_xz),
                length(hit_point - view.camera_pos), geo_normal, hit_point.y);
        }
//!endif
    }

    // ── Foliage: curved card normals (Phase 17E, re-gated in TSUSHIMA-J) ─────
    //
    // A leaf or blade drawn as a flat card shares one normal across its whole
    // width, so it lights as a flat plate — the tell that vegetation is
    // cardboard rather than a plant. Real leaves are curved, and a curved
    // surface fans its normals across its width.
    //
    // Ported from `SpartanEngine-master/data/shaders/g_buffer.hlsl`, its
    // "foliage curved normals": rotate the normal about the axis running along
    // the card by an angle taken from how far across the card's *width* the
    // pixel sits. Spartan carries a `width_percent` vertex attribute for this.
    // Somnium substitutes `uv.x`, and that substitution is only valid when the
    // material really is painted on cards whose UV runs 0..1 across one blade.
    //
    // # Why the gate is `FOLIAGE_CARD` and not `FOLIAGE`
    //
    // It was `FOLIAGE` for six phases, and every scanned plant in the palette
    // sets `FOLIAGE`. None of them are cards. A Poly Haven grass tuft is
    // seventeen modelled clusters sharing one *atlas*, so `uv.x` is the blade's
    // address in the texture — not a position across it — and neighbouring
    // blades whose art sits at opposite ends of the sheet were being bent up to
    // 120 degrees apart from one another. The result was a ground plane of
    // scattered normals: blotchy under a low sun, a sheet of white specular
    // sparkle under a moon, and wrong at every distance in between, which is
    // why no lighting change ever made it better.
    //
    // The flag is authored rather than detected because geometry cannot answer
    // it. A crossed-quad billboard *is* a card and has the same normal spread
    // as a modelled tuft that is not one.
    if (material.flags & 4u) != 0u {
        // ±60° across the card, matching the reference's 120° span.
        let curve = clamp((uv.x - 0.5) * 2.0943951, -1.5707963, 1.5707963);
        // The axis along the card's length: perpendicular to both the face
        // normal and the direction the UV's x runs in.
        let axis_raw = cross(surface.normal, tangent);
        if dot(axis_raw, axis_raw) > 1.0e-12 {
            let axis = normalize(axis_raw);
            let c = cos(curve);
            let s = sin(curve);
            // Rodrigues' rotation of the normal about that axis.
            surface.normal = normalize(
                surface.normal * c
                + cross(axis, surface.normal) * s
                + axis * dot(axis, surface.normal) * (1.0 - c)
            );
        }
    }

    // Phase 25M-2: foliage roughness floor (night wet/metallic fix).
    //
    // Leaves are not mirrors — their waxy cuticle is rough, and at grazing
    // angles the micro-roughness of surface irregularities dominates.
    // Without this floor the environment specular (which is all that remains
    // at night when diffuse goes to zero) makes grass read as wet metal.
    if (material.flags & 2u) != 0u {
        let foliage_ndv = abs(dot(surface.normal, view_dir_early));
        let foliage_roughness_floor = mix(0.6, 0.35, foliage_ndv);
        surface.roughness = max(surface.roughness, foliage_roughness_floor);
    }
    // A leaf card is any two-sided cut-out (as `thin_leaf` below; the foliage flag marks a sidecar mask only), and
    // with IMPOSTOR_LEAF_FRESNEL any cut-out the wind bends: a far tree's impostor, one-sided cards standing for a
    // whole crown (every impostor material in the game's assets, and no other one-sided cut-out, carries
    // `somnium_wind_bend`). With plain Schlick their up-tilted crown normals, seen towards the sun, took about 0.05
    // of its light, colourless, against 0.005 for the leaves' own green: the white rim on top of every far crown
    // that six of six judges named (render's 19:36 panel at the Play start, 17 Dec 2026). Debug view 48 keeps the
    // plain Fresnel on it, to compare in one exe.
    brdf_leaf_card = ((material.flags & 1u) != 0u || (IMPOSTOR_LEAF_FRESNEL && material.wind_bend > 0.0))
        && material.alpha_cutoff > 0.0 && dbg != 48.0;
    // Far off one leaf's normal stands for many leaves at every angle, and together they are rough (DRY_GROUND, brdf.wgsl):
    // grass 25 m away, tilted up and as glossy as a near blade, flashed white against the sun (gl2, 29 Dec 2026).
    if DRY_GROUND && surface.metallic < 0.5 && (is_grass || (material.flags & 3u) != 0u || material.wind_bend > 0.0) {
        surface.roughness = max(surface.roughness, 0.92 * smoothstep(8.0, 25.0, distance(hit_point, view.camera_pos)));
    }

    // ── Terrain (Phase 25A-2) ────────────────────────────────────────────────
    //
    // The only material branch terrain needs. Everything above it — decoding
    // the visibility buffer, fetching the triangle, interpolating position,
    // normal and UV — is the shared path, because chunks are in the global
    // vertex pool and carry an ordinary `vertex_offset`. Everything below it is
    // shared too, which is what finally gives terrain GTAO, contact shadows,
    // traced sun visibility, IBL and correct cascade blending, and what stops
    // the next lighting change having to be written twice.
    if is_ground {
        // Derivatives of world position, which the hex-tiled layer sampling
        // needs explicitly. Taken here rather than inside the material because
        // that is where the terrain UVs are derived from.
        let tm_idx = u32(material.terrain_index);
        // Terrain coordinates from the vertices' own tile-local positions, turned and scaled by the model but not
        // moved by it (its translation is the terrain's origin): a world position 13-17 km from the origin holds
        // only 1-2 mm in f32, a texel or two of a ground layer, and subtracting the origin afterwards can't give
        // those digits back (Sunscar, 31 Oct 2026: blocky texels at the feet on every layer).
        let terrain_xz = (instance.model * vec4<f32>(local_hit, 0.0)).xz
            + (instance.model[3].xz - terrain_materials[tm_idx].terrain_origin);
        // Plus the step of the origin: `terrain_xz` starts again at every tile, so a 2x2 quad across a border read a
        // footprint a kilometre wide and drew the tile's mean colour, a pale line along every border. Inside a tile
        // the origin's step is exactly zero and costs no digit.
        let world_ddx = dpdx(terrain_xz) + dpdx(terrain_materials[tm_idx].terrain_origin);
        let world_ddy = dpdy(terrain_xz) + dpdy(terrain_materials[tm_idx].terrain_origin);
        let face_ddx_y = dpdx(hit_point.y);
        let face_ddy_y = dpdy(hit_point.y);
        var terrain: TerrainSurface;
        // `enable_live_terrain` is checked first and is a pipeline override, so
        // when the clipmap owns every queued terrain the live branch is
        // statically dead and `evaluate_terrain_material` is dropped from the
        // module. The `clipmap_enabled` test below is a storage read the
        // compiler cannot prove uniform: it branches correctly at runtime, but
        // it cannot delete either body, and occupancy is the union of both.
        if !enable_live_terrain {
            terrain = evaluate_clipmap_material(
                terrain_materials[tm_idx], tm_idx, hit_point, geo_normal, uv, world_ddx, world_ddy);
        } else if enable_clipmap && terrain_materials[tm_idx].clipmap_enabled != 0u {
            terrain = evaluate_clipmap_material(
                terrain_materials[tm_idx], tm_idx, hit_point, geo_normal, uv, world_ddx, world_ddy);
        } else {
            if CLIFF_TRUE && dot(face_cross, face_cross) > 1.0e-16 {
                terrain_face = vec4<f32>(normalize(face_cross) * select(-1.0, 1.0, face_cross.y >= 0.0), 1.0);
                terrain_face_dy = vec2<f32>(face_ddx_y, face_ddy_y);
            }
            // Under a melting snow the ground's smoothed relief rounds the snow's edge (snow_deep.wgsl).
            terrain_soft_wanted = snow_params.p0.x > 0.5 && snow_params.p6.w > 0.0 && snow_params.p7.z > 0.0
                && snow_params.p7.w < 0.3 && distance(hit_point, view.camera_pos) < 60.0;
            terrain = evaluate_terrain_material(
                tm_idx, hit_point, terrain_xz, geo_normal, uv, world_ddx, world_ddy);
        }
        surface.albedo = terrain.albedo;
        surface.roughness = terrain.roughness;
        surface.metallic = 0.0;
        surface.normal = terrain.normal;
        // Phase 25K: the material's own occlusion, folded into the screen-space
        // term the same way a glTF occlusion map is — the two know different
        // things, and GTAO cannot see detail below a pixel.
        surface.occlusion = surface.occlusion * terrain.occlusion;
        // Phase TSUSHIMA-F1: the terrain material's own AO, on its own. See
        // `micro_occlusion` for why GTAO must not be in here.
        micro_occlusion = terrain.occlusion;
        terrain_taps = terrain.taps;
        terrain_discarded = terrain.discarded;
        terrain_selected_rgb = terrain.selected_rgb;
        terrain_weight_rgb = terrain.weight_rgb;
        terrain_parallax_shadow_factor = terrain.parallax_shadow;

        // ── The relief normal that survives distance (TSUSHIMA-E) ──────────
        //
        // Coarse LODs skip vertices, so past the near field the shading normal
        // is a *point sample* of the heightfield's normal field every eighth
        // cell — aliased, not filtered. This replaces it with the properly
        // averaged normal at the pixel's own footprint, and puts the variance
        // that averaging discarded back as roughness.
        //
        // Cross-faded in over the same range TSUSHIMA-B hands over at, because
        // it is the same boundary for the same reason: inside it the mesh is
        // fine enough that its own normals are already the right answer.
        {
            let tm_e = terrain_materials[tm_idx];
            if tm_e.relief_map >= 0 {
                let d = distance(hit_point, view.camera_pos);
                let w = smoothstep(tm_e.relief_takeover * 0.5, tm_e.relief_takeover, d);
                // Read only where it shows: near ground has no use for it.
                if w > 0.0 {
                    let splat_ddx = world_ddx * tm_e.inv_world_size;
                    let splat_ddy = world_ddy * tm_e.inv_world_size;
                    let relief = terrain_relief_normal(tm_e, uv, splat_ddx, splat_ddy);
                    // Blend the *shading* normal only. `resolve_surfgrad` has
                    // already resolved the layer normal maps against
                    // `geo_normal`, and the geometric normal itself still
                    // drives shadow bias and the surface-gradient frame — this
                    // must not disturb either.
                    surface.normal = normalize(mix(surface.normal, relief.xyz, w));
                    surface.roughness = mix(
                        surface.roughness,
                        widen_roughness_toksvig(surface.roughness, relief.w),
                        w,
                    );
                }
            }
        }

//!if TERRAIN_FAR_DETAIL
        // The far detail's normal (`terrain_far_detail_band`) rides on whichever normal won above: past
        // `relief_takeover` that is the relief normal, which knows nothing under a metre. Skipped whole with the
        // rail off, so the old path's normal is not even renormalised.
        if terrain_materials[tm_idx].strata.w > 0.0 {
            let tilt = select(1.0, far_gap_tilt(surface.normal), terrain_materials[tm_idx].strata.w > FAR_GAP);
            surface.normal = resolve_surfgrad(surface.normal, terrain.far_grad * tilt);
        }
//!endif

        // ── Baked terrain visibility (Phases TSUSHIMA-B, TSUSHIMA-C) ────────
        //
        // Applied here rather than inside either material function, because
        // both quantities are properties of the heightfield and not of the
        // material. Putting them here means the live path, the clipmap path
        // and the virtual-texture path all get them from one call site
        // instead of three that would drift.
        let tm = terrain_materials[tm_idx];

        // B. Folded into the same channel the relief self-shadow uses, so
        // there is one definition of "how much direct sun reaches here" and
        // `shadow_factor` below picks up both without knowing about either.
        //
        // Cross-faded against the cascades over the last cascade's range
        // rather than replacing them. Inside 100 m the cascades are strictly
        // better — they see meshes, and the horizon map only ever sees
        // terrain, so a rock casting onto the ground exists in one and not
        // the other. Past it they see nothing at all.
        let horizon_takeover = smoothstep(70.0, 100.0, distance(hit_point, view.camera_pos));
        if horizon_takeover > 0.0 {
            let horizon = terrain_horizon_shadow(
                tm, uv, normalize(light.direction), light.sun_angular_radius);
            terrain_parallax_shadow_factor =
                terrain_parallax_shadow_factor * mix(1.0, horizon, horizon_takeover);
        }

        // C. A **product** against the occlusion already accumulated, not a
        // `min`.
        //
        // The plan called this one either way and said to measure it, so it
        // was measured. `min` was tried first, on the argument that two
        // occlusion terms describing the same hemisphere should not both
        // apply. It is nearly invisible: it can only bite where baked sky
        // visibility is *lower* than GTAO's answer, which on this terrain is
        // the floor of a deep valley and 1.4% of visible pixels — a mean
        // absolute change of 0.17 against a terrain radiance of 1440.
        //
        // The product is right because the two terms are very nearly
        // independent. GTAO searches a few metres and cannot see a ridge line;
        // the bake sees the ridge line and has no idea a boulder is sitting
        // next to you. They occlude different parts of the sky, and the
        // fraction of sky surviving two independent occluders is the product
        // of the two fractions. `min` is the correct composition only when one
        // term's occluders are a superset of the other's, which is exactly
        // what these two are not.
        let sky_vis = terrain_sky_visibility(tm, uv);

        // ── Ground that knows where the water went (TSUSHIMA-H2) ───────────
        //
        // The macro octaves in `terrain_material.wgsl` are noise: variance at
        // the right scales, meaning nothing. This is the term that makes the
        // difference between noise and a landscape — one band of the tint
        // driven by something the ground actually is. Sheltered ground holds
        // water and the organic matter that comes with it and reads damp and
        // green; open ground drains, bleaches and reads dry.
        //
        // Driven from C's bake rather than from slope, because slope cannot
        // tell a valley floor from a plain and sky visibility can: they have
        // the same normal and very different drainage.
        //
        // It lives here, not in `evaluate_terrain_material`, for the reason
        // the block below states about B and C — `sky_vis` is already in hand
        // at this one call site, and putting the tint in the material would
        // mean a *second* fetch of the same texture in the live path and a
        // third copy of the rule in the clipmap and virtual-texture paths.
        // The cost of that placement is that the tint is a multiply on linear
        // albedo rather than on the perceptual value the octaves use, which is
        // a reparametrisation of the strength and nothing more.
        //
        // The remap is not `1 - sky_vis`, and its lower edge is not the map's
        // *minimum* either. TSUSHIMA-C measured 0.47 to 1.00 with a mean of
        // 0.93, and the first cut read that as "the useful band is 0.99 down to
        // 0.78". That was reading the range instead of the distribution: 0.47
        // is one valley floor, almost every visible pixel sits within a few
        // hundredths of 1.0, and a remap stretched to the minimum leaves the
        // term multiplying by two percent over the whole frame. Measured, it
        // moved 1,604 of 705,355 terrain pixels.
        //
        // The upper edge is exactly 1.0 so genuinely open ground is the exact
        // identity, and the lower edge sits just below the mean, which is where
        // the pixels that differ from open ground actually are.
        let sheltered = smoothstep(1.0, 0.88, sky_vis) * tm.macro_octave_strength.w;
        // Luminance ~0.94, so this is mostly a hue shift and only slightly a
        // darkening. C already darkens sheltered ground through `occlusion`
        // below, and that is a transport term; this one is what the ground is
        // made of. Both are true, but stacking two full-strength darkenings on
        // the same pixels would read as a painted-on shadow.
        surface.albedo = surface.albedo * mix(vec3(1.0), vec3(0.88, 0.97, 0.78), sheltered);
//!if GROUND_BLEND
        ground_blend_debug = vec3<f32>(sheltered,
            log2(max(max(length(world_ddx), length(world_ddy)), 1.0e-5) * 1000.0) / 10.0, f32(tm_idx) / 64.0);
//!endif

        surface.occlusion = surface.occlusion * sky_vis;
        baked_sky_vis = sky_vis;
        // The landscape-scale bent normal, **composed with** the contact-scale
        // one GTAO already wrote rather than replacing it. The two see
        // different occluders — GTAO sees the boulder a metre away and cannot
        // see the valley wall, the bake sees the valley wall and cannot see
        // the boulder — so overwriting one with the other throws away half the
        // answer. Summing two unit directions and renormalising is the cheap
        // composition of their two visibility cones, and it degrades correctly:
        // where one is unoccluded it is vertical and contributes nothing but
        // height.
        //
        // `evaluate_ibl_diffuse` already gathers along `surface.bent_normal`
        // at a 0.75 mix and needs no change at all, which is why this term
        // costs so little to add. Pulled a quarter of the way back toward the
        // geometric normal so a deep valley still shades as ground rather than
        // as a wall.
        if terrain_sky_bent.y > 0.0 {
            let composed = normalize(surface.bent_normal + terrain_sky_bent);
            surface.bent_normal = normalize(mix(composed, geo_normal, 0.25));
        }
    }


    surface.view_dir = normalize(view.camera_pos - hit_point);
    // Vertex paint goes under the decals: a decal is placed over a surface,
    // and the surface is what got dirty.
    if !is_ground {
        // The paint brush cursor: where the brush sphere cuts a surface.
        let ring_radius = bitcast<f32>(vertex_paint[5]);
        if ring_radius > 0.0 {
            let centre = vec3<f32>(bitcast<f32>(vertex_paint[2]), bitcast<f32>(vertex_paint[3]), bitcast<f32>(vertex_paint[4]));
            if abs(distance(hit_point, centre) - ring_radius) < max(ring_radius * 0.035, 0.006) {
                return vec4<f32>(10.0, 7.0, 1.0, 1.0);
            }
        }
        if vertex_paint[1] != 0u {
            return vec4<f32>(vertex_paint_preview(paint_mask, vertex_paint[1]), 1.0);
        }
        if paint_slot != 0u {
            if !analytic_grad {
                paint_pos_ddx = dpdx(hit_point);
                paint_pos_ddy = dpdy(hit_point);
            }
            // What the layers height-blend against: the material's own
            // relief where it has a height map, else its brightness, in both
            // cases as the difference from its local mean (a coarse mip).
            // The blend compares heights across materials, and a map that
            // sits near white all over (a flat floor) would otherwise out-top
            // every layer until it was painted solid.
            var base_height = 0.5;
            if analytic_grad {
                if material.height_map >= 0 {
                    base_height += textureSampleGrad(
                        textures[material.height_map], default_sampler, uv, uv_ddx, uv_ddy).r
                        - textureSampleLevel(textures[material.height_map], default_sampler, uv, 7.0).r;
                } else if material.albedo_map >= 0 {
                    let mean = material.base_color.rgb
                        * textureSampleLevel(textures[material.albedo_map], default_sampler, uv, 7.0).rgb;
                    base_height += dot(surface.albedo - mean, vec3<f32>(0.5));
                }
            }
            let layered = apply_vertex_layers(&surface, paint_slot, paint_mask, hit_point,
                paint_pos_ddx, paint_pos_ddy, geo_normal, base_height);
            apply_vertex_weathering(&surface, paint_mask * (vec4<f32>(1.0) - layered), hit_point);
        }
    }
    // CONTROL-O. Before `f0` is derived, because a decal changes base colour
    // and metallic and `f0` is a function of both — deriving it first and
    // then painting over the albedo would leave a decal with the surface's
    // Fresnel response instead of its own.
    if decal_params.x > 0u {
        let decal_view_pos = view.view * vec4<f32>(hit_point, 1.0);
        let decal_tile = vec2<u32>(in.clip_pos.xy) / vec2(cluster_params.tile_size);
        let decal_slice = compute_depth_slice(max(-decal_view_pos.z, 0.0));
        let decal_froxel = decal_tile.x
            + decal_tile.y * cluster_params.grid_width
            + decal_slice * cluster_params.grid_width * cluster_params.grid_height;
        apply_decals(&surface, hit_point, decal_froxel);
    }

//!if GROUND_BLEND
    // Meshes blending into the ground under them (ground_blend.wgsl; sunscar-photoreal, 11 Nov 2026): after paint and
    // decals, before f0, wetness and snow. Off unless the material or the scene gives a blend height; never for cut-outs,
    // foliage, hair, far ground (flags 2, 4, 16, 32, 64) or skin. The scene's height skips whatever sways: a plant's
    // trunk carries its wind bend (`somnium_wind_bend`), and its root flare is geometry (the lead, 11 Nov); a material's
    // own height still applies. ponytail: instances carry no moving/static flag, so the scene's default suits a world
    // of static meshes; anything that moves near the ground (first-person arms, a carried lamp) sets
    // somnium_ground_blend -1.
    if !is_ground && ground_blend.params.x > 0.0 && material.alpha_cutoff <= 0.0
        && (material.flags & 118u) == 0u && material.subsurface <= 0.0 {
        let scene_m = select(ground_blend.params.y, 0.0, material.wind_bend > 0.0);
        let blend_m = select(scene_m, material.ground_blend, material.ground_blend != 0.0)
            * length(instance.model[0].xyz) * ground_blend.params.z;
        if blend_m > 0.0 {
            surface = apply_ground_blend(surface, hit_point, geo_normal, blend_m);
        }
    }
//!endif
    surface.f0       = mix(vec3<f32>(0.04), surface.albedo, surface.metallic);
    // Under the wet coat no air touches the iris: it has no mirror of its own (two made every pupil grey under a pale sky).
    if LIVING_FACES && (material.flags & 8u) != 0u { surface.f0 = vec3<f32>(0.0); }
    // What a head of hair throws back has the hair's own colour: a strand is a rod of tinted glass, and a wall's plain
    // mirror on its cards made red hair grey in the sun. The white band across the strands is `hair_strand`'s.
    if (material.flags & 16u) != 0u {
        surface.f0 *= hair_hue(surface.albedo);
        surface.roughness = max(surface.roughness, 0.7);
    }
    if is_ground {
        surface.f0 = surface.f0 + vec3<f32>(terrain_wet_f0);
    } else {
        // CONTROL-N. Meshes only: terrain already has XV-H's own wetness
        // path, driven by the same weather state one level up, and applying
        // both would darken the ground twice.
//!if GROUND_BLEND
        // A blended band's share is the ground's, whose albedo comes wet from the terrain's own material: the mesh's
        // wetness on top darkened it twice, a third darker than the ground beside it in a dry noon (the looks keep
        // the ground damp: MESH_BLENDING.md, step 0's albedo view).
        apply_wetness(&surface, material.porosity * (1.0 - ground_blend_w));
//!else
        apply_wetness(&surface, material.porosity);
//!endif
    }

    // Water standing on level ground, and rain's rings on it (standing_water.wgsl; Sunscar weather, 11 Nov 2026):
    // terrain only, after its wetness. Off unless a game sets it.
    if weather.w > 0.0 && is_ground {
        surface = apply_standing_water(surface, hit_point, geo_normal, terrain_wetness_factor,
                                       floor(weather.w) / 100.0, fract(weather.w), view.time);
        if sw_pool > 0.5 {
            // A pool mirrors the land beyond it as often as the sky, and the sky light knows only the sky: pools in
            // front of a hillside shone like snow (w9 stills). One ray the way the pool looks: where land or a wall
            // stands within a kilometre and a half, it mirrors that, about a quarter of the sky's light.
            let toward = reflect(-surface.view_dir, vec3<f32>(0.0, 1.0, 0.0));
            let open = practical_visibility(hit_point, vec3<f32>(0.0, 1.0, 0.0), hit_point + toward * 1500.0);
            surface.occlusion = min(surface.occlusion, mix(0.28, 1.0, open));
        }
    }
    if !is_ground && material.emissive_map < 0 && material.emissive_r > 0.0 && material.emissive_r < 0.0003 {
        rock_grain(&surface, hit_point, geo_normal, distance(hit_point, view.camera_pos));
    }
    // Snow lying on the finished surface (snow.wgsl; sunscar-photoreal, 6 Nov 2026): before specular antialiasing
    // and f0, after terrain, decals and wetness. Off unless a scene has a SnowCover.
    // Never on cut-out cards (leaves, needles, grass, billboards): a card's normal stands for a whole spray, so snow
    // whitened each upward card edge to edge and a crown read as "solid pale quads" (the developer, 11 Nov,
    // notes/dev_20261111/02_leaf_cards.png). Bark and branches keep it; leaves and grass tips stand out of a snowfall.
    // Far ground keeps its own baked snow (snow.wgsl's `snow_far_ground`).
//!if DEEP_SNOW
    // The winter country's snow (snow_deep.wgsl); the same as below wherever that is not.
    // Never on what a living body is or wears (`MATERIAL_FLAG_WORN`): he moves, and is warm.
    if snow_params.p0.x > 0.5 && (material.flags & 512u) == 0u {
        // Fires melt it (`snow_melted`), and what glows itself is too hot for it.
        snow_pixel = in.clip_pos.xy;
        snow_glows = select(0.0, 1.0, material.emissive_map < 0 && material.emissive_r > 0.5);
        // Stone that falling water keeps wet holds none: its material says so with a glow of 0.0002 in blue, which no eye sees.
        snow_spray = select(0.0, saturate(material.emissive_b * 5000.0), material.emissive_map < 0 && material.emissive_b < 0.0003);
        if distance(hit_point.xz, view.camera_pos.xz) < snow_params.p5.z {
            // Nearer than winter's map: what the text without it does, and nothing more.
            if material.alpha_cutoff <= 0.0 && (snow_far_ground || (material.flags & 64u) == 0u) {
                surface = apply_snow(surface, hit_point, geo_normal);
            }
        } else if is_grass {
            // What stands out of the snow is winter's straw, rimed.
            let rime = snow_deep(hit_point);
            let straw = dot(surface.albedo, vec3<f32>(0.3, 0.6, 0.1)) * vec3<f32>(1.25, 1.06, 0.78);
            surface.albedo = mix(surface.albedo, mix(mix(straw, surface.albedo, snow_dye), snow_colour() * 0.9, 0.3), rime);
            card_snow = rime * 0.6;
        } else if material.alpha_cutoff > 0.0 {
            card_snow = snow_on_card(hit_point, geo_normal, surface.normal, surface.view_dir,
                                     dot(surface.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)));
            // The leaves and twigs between are wet and dark.
            surface.albedo = mix(surface.albedo * mix(1.0, 0.62, snow_deep(hit_point)), snow_colour(), card_snow);
            surface.roughness = mix(surface.roughness, 0.75, card_snow);
        } else {
            snow_water = (material.flags & 256u) != 0u;
            surface = apply_snow_deep(surface, hit_point, geo_normal, shadow_normal, is_ground,
                                      (material.flags & 64u) != 0u,
                                      select(0.0, snow_way(terrain_selected_rgb, terrain_weight_rgb), is_ground));
            // Soot is black felt: at a low sun it has no gloss. (With it the charcoal by the fire mountain was half as bright as
            // the sand: b12soot.) Nor has any other ground as rough as it.
            if snow_dye > 0.0 && snow_params.p7.z <= 0.0 && snow_params.p7.w < 0.3 && surface.roughness > 0.85 {
                brdf_leaf_card = true;
            }
        }
    }
//!else
    if snow_params.p0.x > 0.5 && material.alpha_cutoff <= 0.0 && (material.flags & 512u) == 0u
        && (snow_far_ground || (material.flags & 64u) == 0u) {
        surface = apply_snow(surface, hit_point, geo_normal);
    }
//!endif
    // ── Geometric specular antialiasing (TSUSHIMA-E) ─────────────────────────
    //
    // Tokuyoshi & Kaplanyan, I3D 2019. The filter kernel comes from the
    // screen-space derivatives of the shading normal, and turns normal
    // variance the pixel cannot resolve into roughness it can — which is the
    // only correct answer to a specular lobe narrower than a pixel.
    //
    // KAPPA clamps how far it may go. Without the clamp a silhouette edge —
    // where the normal derivative is enormous and meaningless — turns the
    // surface fully rough in a one-pixel band.
    //
    // **Position is the whole correctness argument, and the first version got
    // it wrong.** It sat above the terrain branch, which then overwrote
    // `surface.normal` and `surface.roughness` outright — so every terrain
    // pixel computed the filter and threw it away, and the relief normal and
    // decals overwrote it again after that. The comment there claimed it ran
    // "after every other write", which was the intent and not the code.
    //
    // It runs after terrain, relief, decals and mesh wetness: the last point
    // where anything writes the normal or roughness. Wetness must precede this
    // filter because it narrows roughness and can replace the shading normal.
    // Deriving f0 first is safe: it depends on albedo/metallic, not roughness.
    // `dpdx` is also well defined here, which it would not
    // be inside the terrain branch — that is a storage read the compiler
    // cannot prove uniform, and a derivative taken in non-uniform control flow
    // is undefined.
    //
    // `specular_aa_runs_after_every_normal_and_roughness_writer` pins the
    // ordering so this cannot silently regress again.
    if enable_specular_aa {
        let dndx = dpdx(surface.normal);
        let dndy = dpdy(surface.normal);
        let variance = SPEC_AA_SIGMA2 * (dot(dndx, dndx) + dot(dndy, dndy));
        let kernel = min(2.0 * variance, SPEC_AA_KAPPA);
        let alpha = surface.roughness * surface.roughness;
        surface.roughness = sqrt(sqrt(saturate(alpha * alpha + kernel)));
    }

    // ── Shadow factor ────────────────────────────────────────────────────────
    // View-space depth: positive Z distance from camera.
    let view_pos   = view.view * vec4<f32>(hit_point, 1.0);
    let view_depth = -view_pos.z; // right-handed: Z is negative in front of camera

    // Phase 24K: prefer the traced result where it exists. It has no cascades,
    // no depth bias and no peter-panning, and its penumbra comes from the sun's
    // actual angular size rather than from a filter chosen to look about right.
    //
    // Bit 4 is a *uniform* "ReSTIR wrote this frame". Branching on
    // `textureLoad(restir_vis).a` instead compiled both paths into every
    // wavefront: DXC flattens varying texture-alpha tests, so PCSS's 16
    // blocker loads + 24 compares (and the 12-step contact march inside
    // `sample_shadow`) still ran on every terrain pixel. That is why turning
    // hex/POM off did not move Shading ms — those were not the 40 ms.
    // A blended band stands for the ground beside its foot, and is lit as that ground: where its ground point is seen
    // (ground_blend.wgsl), the sun's visibility is looked up there, as its sky and its gathered light already are. At
    // the face the contact march grazes along the wall and the cascades see the wall's own depth, which left the band
    // 5% under the soil's sun beside it (19 Nov). Over the band's top edge (weight under a half) the face keeps its own.
    var sun_at = hit_point;
    var sun_normal = shadow_normal;
    var sun_depth = view_depth;
    var sun_pixel = in.clip_pos.xy;
    var traced = textureLoad(restir_vis, pixel_coords, 0);
    // A far tree's impostor, by the same marks as `brdf_leaf_card`: a one-sided cut-out the wind bends.
    var crown_light = 1.0;
    var crown_sky = 1.0;
    var crown_through = 0.0;
    if IMPOSTOR_CROWN_SHADE > 0.0 && (material.flags & 1u) == 0u && material.alpha_cutoff > 0.0 && material.wind_bend > 0.0 {
        let to_sun = normalize(light.direction);
        let crown = impostor_crown(hit_point, p0, p1, p2, to_sun);
        sun_at += to_sun * crown.x;
        crown_light = exp(-IMPOSTOR_CROWN_SHADE * crown.y);
        if IMPOSTOR_CROWN_SKY {
            crown_sky = 1.25 * exp(-0.45 * impostor_crown(hit_point, p0, p1, p2, vec3<f32>(0.0, 1.0, 0.0)).y);
            crown_through = 0.3;
        }
    }
//!if GROUND_BLEND
    if ground_blend_seen > 0.0 && ground_blend_w > 0.5 {
        sun_at = ground_blend_point;
        sun_normal = ground_blend_normal;
        sun_depth = -(view.view * vec4<f32>(ground_blend_point, 1.0)).z;
        sun_pixel = ground_blend_pixel;
        // Never brighter than the face itself: under a rock's overhang the ground point lies out in the sun, and the
        // ledge that took its light shone as a pale strip in the shade (26 Dec 2026, the rock over the chapel).
        traced = min(traced, textureLoad(restir_vis, vec2<i32>(ground_blend_pixel), 0));
    }
//!endif
    var shadow_factor: f32;
    cascade_receiver_own = instance._padding == FIRST_PERSON;
    if (cluster_params.shading_mode & 16u) != 0u {
        // Hybrid (Sunscar, 6 Nov 2026): the traced sun covers opaque casters (TLAS mask 0x1); the cascades hold only
        // what it does not: cut-out leaf and grass cards (alpha-tested in the shadow pass, so light dapples through
        // them at a fraction of an alpha-tested ray's cost) and whatever is left out of the traced scene, as ground
        // cover is (`rays_shade_opaque`, renderer.rs). Faded out over the last cascade's last 15%.
        let raster = sample_shadow(sun_at, sun_normal, sun_depth, sun_pixel);
        let reach = smoothstep(0.85, 1.0, sun_depth / max(light.cascade_splits.w, 1.0));
        shadow_factor = traced.r * mix(raster, 1.0, reach) * terrain_parallax_shadow_factor;
    } else {
        shadow_factor = sample_shadow(sun_at, sun_normal, sun_depth, sun_pixel)
            * terrain_parallax_shadow_factor;
    }
    shadow_factor *= crown_light;
    if GRASS_FAR && grass_far > 0.0 {
        // The hill itself stands in the sun's way where its face is turned from it.
        shadow_factor *= mix(1.0, smoothstep(-0.05, 0.05, dot(grass_ground, normalize(light.direction))), grass_far);
    }
    var body_lit = 1.0;
    if BODY_MARCH && (material.subsurface > 0.0 || (material.flags & 24u) != 0u || cascade_receiver_own) {
        body_lit = body_march(hit_point, geo_normal, normalize(light.direction), view_depth, in.clip_pos.xy);
        // A lock lets a third of the light through: between two strands lies the hair's deep colour, never black.
        if (material.flags & 16u) != 0u { body_lit = mix(0.35, 1.0, body_lit); }
        shadow_factor = min(shadow_factor, body_lit);
    }
    // Phase TSUSHIMA-F1: micro-shadowing. Folded in here for the same reason
    // the relief self-shadow is — one definition of how much direct light
    // reaches this point, which every direct term below then reads without
    // having to know what went into it.
    //
    // Uses `surface.occlusion`, which by this point carries GTAO, the
    // material's own AO and (on terrain) TSUSHIMA-C's sky visibility. That
    // last one is arguably wrong: sky visibility is a landscape-scale
    // quantity and micro-shadowing is about relief below the pixel footprint,
    // so a valley floor now gets a little direct-light occlusion for a reason
    // that has nothing to do with micro-relief. It is small, it is in the
    // right direction, and separating the two means carrying a second
    // occlusion channel through the whole pass — noted rather than done.
    // Deliberately **not** on foliage.
    //
    // Micro-shadowing describes relief below the pixel footprint, and it reads
    // the material's AO map to find it. On a solid surface that map is exactly
    // that. On foliage it is not: a grass tuft's occlusion map encodes the
    // shade of the tuft's own *interior* at card scale — the shader says so
    // where it samples it — and it is already doing its job on the ambient
    // term. Feeding it to a hard cutoff on direct light darkens foliage a
    // second time for a reason that has nothing to do with micro-relief, and
    // at a grazing sun, where `N.L` is small over everything, that is most of
    // the foliage's direct lighting gone. What is left is the translucency and
    // ambient terms, which is why it reads as a flat uniform wash rather than
    // as lit grass.
    //
    // This is the third correction to what this term is fed — sky visibility,
    // then GTAO, now foliage AO. The pattern is the same every time: a hard
    // cutoff is only as well behaved as the field it thresholds, and every
    // occlusion channel in this renderer measures something different.
    if brdf_micro_shadow && (material.flags & 2u) == 0u {
        let ms_ndl = saturate(dot(surface.normal, normalize(light.direction)));
        shadow_factor = shadow_factor
            * micro_shadow(ms_ndl, micro_occlusion, micro_shadow_opacity);
    }

    // CONTROL-M. Folded into `shadow_factor` rather than applied separately,
    // so every consumer of the sun's visibility — direct, transmitted and the
    // cel path — picks it up from one place and none of them can be missed.
    shadow_factor *= cloud_shadow_at(hit_point);

    // 9 = albedo, 10 = shading normal, 11 = terrain_index as a flag.
    // Material-path probes: a surface that renders black is either unlit or
    // untextured, and only looking at the channels separately tells which.
    if dbg > 8.5 && dbg < 9.5 {
        return vec4<f32>(surface.albedo, 1.0);
    }
    if dbg > 9.5 && dbg < 10.5 {
        return vec4<f32>(surface.normal * 0.5 + 0.5, 1.0);
    }
    if dbg > 10.5 && dbg < 11.5 {
        if is_ground {
            return vec4<f32>(0.0, 1.0, 0.0, 1.0);
        }
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }

    // 8 = the occlusion actually reaching the surface, greyscale.
    //
    // Added while chasing why toggling GTAO changed nothing on terrain: the
    // ambient-only view read exactly zero there, which is what an occlusion of
    // 0 produces, and only a direct look at the term could say whether that was
    // GTAO's answer or a texture nobody had written.
    if dbg > 7.5 && dbg < 8.5 {
        return vec4<f32>(vec3<f32>(surface.occlusion), 1.0);
    }

    // 12 = terrain layer taps as a fraction of the 36-tap worst case
    // (Phase XV-D). Written straight to the HDR target before exposure, so the
    // capture harness's mean terrain luminance times TERRAIN_MAX_TAPS *is* the
    // mean taps per pixel — which is how the detail budget gets a number
    // instead of a claim.
    if dbg > 11.5 && dbg < 12.5 {
        return vec4<f32>(vec3<f32>(f32(terrain_taps) / TERRAIN_MAX_TAPS), 1.0);
    }
    // 32 = clipmap albedo (Phase DF). Same as mode 9 on terrain when the
    // cache is on; black on non-terrain so a missed bind is obvious.
    if dbg > 31.5 && dbg < 32.5 {
        return vec4<f32>(surface.albedo, 1.0);
    }
    // 33 = clipmap ring index, 0 = finest.
    if dbg > 32.5 && dbg < 33.5 {
        return vec4<f32>(vec3<f32>(terrain_clipmap_ring), 1.0);
    }
    // 34 = which stage of the clipmap stack produced the pixel. Flat colours,
    // not a ramp: the question is categorical, and a ramp is what made mode 33
    // unable to separate the outermost ring from no ring at all.
    if dbg > 33.5 && dbg < 34.5 {
        let src = terrain_clipmap_source;
        if src < -0.5 { return vec4<f32>(0.05, 0.05, 0.05, 1.0); }  // not clipmap
        if src < 0.5 { return vec4<f32>(0.10, 0.80, 0.25, 1.0); }   // detail ring
        if src < 1.5 { return vec4<f32>(0.20, 0.45, 1.00, 1.0); }   // macro ring
        if src < 2.5 { return vec4<f32>(1.00, 0.15, 0.10, 1.0); }   // macro-map fallback
        return vec4<f32>(1.00, 0.95, 0.10, 1.0);                    // constant colour
    }

    // 13 = terrain chunk LOD. Rust places lod+1 in the instance padding only
    // while this debug view is active; zero means a non-terrain instance.
    if dbg > 12.5 && dbg < 13.5 {
        let lod = instance._padding;
        if lod == 0u { return vec4<f32>(0.08, 0.08, 0.08, 1.0); }
        let palette = array<vec3<f32>, 5>(
            vec3<f32>(0.10, 0.85, 0.25), vec3<f32>(0.20, 0.55, 1.00),
            vec3<f32>(0.85, 0.75, 0.10), vec3<f32>(1.00, 0.35, 0.08),
            vec3<f32>(0.75, 0.12, 0.85)
        );
        return vec4<f32>(palette[min(lod - 1u, 4u)] * 4.0, 1.0);
    }
    // 14 = analytic triangle edges reconstructed from visibility barycentrics.
    if dbg > 13.5 && dbg < 14.5 {
        let edge = 1.0 - smoothstep(0.005, 0.025, min(bary.x, min(bary.y, bary.z)));
        return vec4<f32>(vec3<f32>(edge * 4.0), 1.0);
    }
    // 15/16 = interpolated geometric normal / actual receiver-bias normal.
    if dbg > 14.5 && dbg < 15.5 {
        return vec4<f32>(geo_normal * 0.5 + 0.5, 1.0);
    }
    if dbg > 15.5 && dbg < 16.5 {
        return vec4<f32>(shadow_normal * 0.5 + 0.5, 1.0);
    }
    // 17 = screen-space contact-shadow factor before cascade composition.
    if dbg > 16.5 && dbg < 17.5 {
        let contact = contact_shadow(hit_point, shadow_normal, normalize(light.direction), in.clip_pos.xy);
        return vec4<f32>(vec3<f32>(contact), 1.0);
    }
    // 18 = splat weight discarded by strongest-four (XV-D).
    if dbg > 17.5 && dbg < 18.5 {
        return vec4<f32>(vec3<f32>(terrain_discarded * 4.0), 1.0);
    }
    // 19 = first three selected layer indices, 0..1 over layers 0–15.
    if dbg > 18.5 && dbg < 19.5 {
        return vec4<f32>(terrain_selected_rgb, 1.0);
    }
    // 20 = raw strongest-four weights of the first three selected layers.
    if dbg > 19.5 && dbg < 20.5 {
        return vec4<f32>(terrain_weight_rgb, 1.0);
    }
    // 21 = dominant selected-layer albedo (solo).
    if dbg > 20.5 && dbg < 21.5 {
        return vec4<f32>(terrain_dominant_albedo, 1.0);
    }
    // 22 = cliff projection blend.
    if dbg > 21.5 && dbg < 22.5 {
        return vec4<f32>(vec3<f32>(terrain_cliff_blend_dbg), 1.0);
    }
    // 23 = wetness factor (moisture affinity × global wetness).
    if dbg > 22.5 && dbg < 23.5 {
        return vec4<f32>(vec3<f32>(terrain_wetness_factor), 1.0);
    }

    // Lighting debug (SOMNIUM_SHADOW_DEBUG): 1 = shadow factor.
    if dbg > 0.5 && dbg < 1.5 {
        return vec4<f32>(vec3<f32>(shadow_factor), 1.0);
    }
    // 6 = final shadow_factor in hue, immune to exposure.
    //   green = shadowed (< 0.5), red = lit (>= 0.5)
    if dbg > 5.5 && dbg < 6.5 {
        if shadow_factor < 0.5 { return vec4<f32>(0.0, 4.0, 0.0, 1.0); }
        return vec4<f32>(4.0, 0.0, 0.0, 1.0);
    }
    // 5 = blocker_search verdict at this fragment, in hue.
    //   red   = search found no blocker (PCSS early-returns lit)
    //   green = search found one (a shadow should appear here)
    if dbg > 4.5 && dbg < 5.5 {
        let c = get_cascade_index(view_depth);
        let lc = light.view_proj[c] * vec4<f32>(hit_point, 1.0);
        let nd = lc.xyz / lc.w;
        let cuv = vec2<f32>(nd.x * 0.5 + 0.5, 1.0 - (nd.y * 0.5 + 0.5));
        if any(cuv < vec2<f32>(0.0)) || any(cuv > vec2<f32>(1.0)) {
            return vec4<f32>(0.0, 0.0, 4.0, 1.0);
        }
        let ac = atlas_uv(c, cuv);
        let ts = 1.0 / light.shadow_map_size;
        let sr = max(light.sun_angular_radius * 40.0, 2.0) * ts;
        let bd = blocker_search(ac, c, nd.z - 0.0005, sr, 0.0);
        if bd < 0.0 { return vec4<f32>(4.0, 0.0, 0.0, 1.0); }
        return vec4<f32>(0.0, 4.0, 0.0, 1.0);
    }
    // 4 = shadow-map plumbing, in hue so it survives exposure and tonemapping.
    //   red   = cascade uv outside [0,1] or compare_depth > 1 (early-out to lit)
    //   green = in range, and the atlas holds a nearer depth (should be shadow)
    //   blue  = in range, nothing nearer (correctly lit)
    if dbg > 3.5 && dbg < 4.5 {
        let c = get_cascade_index(view_depth);
        let lc = light.view_proj[c] * vec4<f32>(hit_point, 1.0);
        let nd = lc.xyz / lc.w;
        let cuv = vec2<f32>(nd.x * 0.5 + 0.5, 1.0 - (nd.y * 0.5 + 0.5));
        if any(cuv < vec2<f32>(0.0)) || any(cuv > vec2<f32>(1.0)) || nd.z > 1.0 {
            return vec4<f32>(4.0, 0.0, 0.0, 1.0);
        }
        let ac = atlas_uv(c, cuv);
        let d = textureLoad(shadow_atlas, vec2<i32>(ac * light.shadow_map_size), 0);
        if d < nd.z - 0.0005 {
            return vec4<f32>(0.0, 4.0, 0.0, 1.0);
        }
        return vec4<f32>(0.0, 0.0, 4.0, 1.0);
    }

    // ── Shading ───────────────────────────────────────────────────────────────
    var result: vec3<f32>;
    // The path tracer's mode (path_tracer.rs): this pass keeps the direct light and the glow, and the tracer adds the
    // bounced light after it, traced from this pixel's surface (written at the end) in place of the ambient here.
    let path_traced = (bitcast<u32>(lighting_extra.x) & 4u) != 0u;

    if (cluster_params.shading_mode & 1u) == 1u {
        // ── Cel-shading path ─────────────────────────────────────────────────
        let NdotL = max(dot(surface.normal, normalize(light.direction)), 0.0);

        // Quantize into 3 discrete bands
        var cel_factor: f32;
        if NdotL > 0.7 { cel_factor = 1.0; }
        else if NdotL > 0.3 { cel_factor = 0.55; }
        else { cel_factor = 0.2; }

        // Apply shadow
        cel_factor *= shadow_factor;

        // Rim highlight (silhouette edge glow)
        let NdotV = max(dot(surface.normal, surface.view_dir), 0.0);
        let rim = 1.0 - NdotV;
        let rim_factor = rim * rim * rim * rim;
        let rim_color = surface.albedo * 0.4;

        // Directional light contribution
        result = surface.albedo * light.color * cel_factor + rim_color * rim_factor;

        // Local lights with cel treatment
        if cluster_params.num_local_lights > 0u {
            let frag_coord_cel = vec2<u32>(in.clip_pos.xy);
            let tile_cel = frag_coord_cel / vec2(cluster_params.tile_size);
            let depth_slice_cel = compute_depth_slice(view_depth);
            let grid_w_cel = cluster_params.grid_width;
            let grid_h_cel = cluster_params.grid_height;
            let froxel_idx_cel = tile_cel.x + tile_cel.y * grid_w_cel + depth_slice_cel * grid_w_cel * grid_h_cel;

            let cluster_cel = cluster_offsets[froxel_idx_cel];
            for (var j = 0u; j < cluster_cel.count; j++) {
                let ll_idx = light_index_list[cluster_cel.offset + j];
                let ll = local_lights[ll_idx];

                let lv = ll.position_ws - hit_point;
                let d = length(lv);
                if d > ll.range { continue; }

                let Ll = lv / d;
                var atten = smooth_distance_attenuation(d, ll.range, ll.radius);
                if ll.light_type == 1u {
                    atten *= spot_shape(ll.direction_ws, -Ll, ll.spot_cos_outer, ll.spot_cos_inner, ll._pad2);
                }

                let local_NdotL = max(dot(surface.normal, Ll), 0.0);
                var local_cel: f32;
                if local_NdotL > 0.7 { local_cel = 1.0; }
                else if local_NdotL > 0.3 { local_cel = 0.55; }
                else { local_cel = 0.2; }

                result += surface.albedo * ll.color * local_cel * atten;
            }
        }

        // Cel shading keeps a flat ambient on purpose: environment reflections
        // would fight the deliberately flat, banded look.
        result += 0.03 * surface.albedo;
    } else {
        // ── PBR path (existing) ──────────────────────────────────────────────
        let light_dir   = normalize(light.direction);
        let light_color = light.color;

        // Phase 25M-2 (UE5 pattern): Directional Moonlight.
        // In UE5, when the sun drops below the horizon, the moon acts as a secondary
        // directional light (AtmosphereLightIndex 1), illuminating terrain and foliage from
        // `moon_direction` with a cool blue tint (~0.15 lux).
        var moonlight = vec3<f32>(0.0);
        let sun_illuminance = dot(light.color, vec3<f32>(0.2126, 0.7152, 0.0722));
        let moon_strength = saturate(1.0 - sun_illuminance / 10.0);

        if light.planet_direction.w > 0.0 {
            // The planet over the horizon takes the moon's slot: its own light through the air, in its own colour,
            // by day as by night (outshone by day), and a disc degrees wide, not half of one.
            moonlight = evaluate_brdf_area(surface, normalize(light.moon_direction), light.planet_direction.w)
                * light.planet_light.rgb;
            // By night the clouds' shadow on the land is cast toward the planet (`planet_sun.y`): a deck dims it.
            if light.planet_sun.y > 0.5 {
                moonlight *= cloud_shadow_at(hit_point);
            }
        } else if moon_strength > 0.0 && light.moon_intensity > 0.0 {
            let moon_dir = normalize(light.moon_direction);
            let moon_color = vec3<f32>(0.55, 0.72, 1.0) * light.moon_intensity * moon_strength;

            // The BRDF already contains N.L. The previous extra
            // multiply squared the front-face response, while its attempted
            // double-sided factor could not revive a back face after the BRDF
            // had already returned zero. Treat the moon as the same apparent
            // disc size as the sun and keep its sub-pixel specular peaks under
            // the direct-lobe energy bound as well.
            moonlight = evaluate_brdf_area(surface, moon_dir, light.sun_angular_radius) * moon_color;

            // Do not add the thin-leaf transmission lobe here. Unlike the sun,
            // the moon has no directional shadow receiver yet, so transmission
            // would make every isolated back-facing grass texel glow through
            // terrain and neighbouring blades. Reflected moonlight remains.
        }
        // NIGHT_TRACED: the traced ray went to this light (the same test as renderer.rs's restir record).
        if NIGHT_TRACED && (cluster_params.shading_mode & 16u) != 0u && light.direction.y < -0.1045 {
            moonlight *= traced.r;
            night_fill = 1.0 + NIGHT_FILL * (1.0 - saturate(traced.r));
        }

        // Direct sunlight + directional moonlight
        // Phase TSUSHIMA-H: the sun's lobe is bounded before it is scaled by
        // the sun's illuminance, so the ceiling is a fraction of the light
        // actually arriving rather than an absolute number that would mean
        // something different at noon and at dusk.
        var direct_light = evaluate_brdf_area(surface, light_dir, light.sun_angular_radius)
            * light_color * shadow_factor + moonlight;

//!if DEEP_SNOW
        // Fallen glass, and snow a little, throws the sun back in sparks (snow_deep.wgsl), held well under fp16's end.
        direct_light += min(light_color * shadow_factor * snow_glitter(hit_point, geo_normal, surface.view_dir, light_dir),
            vec3<f32>(30000.0));
//!endif

        // The light ramp (`PostProcessComponent::light_ramp`, the top byte of `shading_mode`; 0 skips it): the sun's
        // N.L times its shadow is replaced by a soft ramp of itself, so a lit face comes up fast and flat and the
        // terminator is a narrow soft band, as a painter would place it. Only the sun's direct term changes; GI,
        // reflections and every shadow stay physical, which keeps the look between photo-real and painted.
        let ramp_amount = f32((cluster_params.shading_mode >> 24u) & 255u) / 255.0;
        if ramp_amount > 0.0 {
            let lit = saturate(dot(surface.normal, light_dir)) * shadow_factor;
            let ramped = smoothstep(0.02, 0.35, lit);
            let gain = mix(1.0, min(ramped / max(lit, 0.05), 4.0), ramp_amount);
            direct_light = (direct_light - moonlight) * gain + moonlight;
        }

        // Transmitted sunlight follows the same atmospheric fade as every
        // other direct term, with no independent elevation threshold.
        var transmitted = vec3<f32>(0.0);
        if sun_illuminance > 1.0e-6 {
            // A grass blade (with the variation on) passes light through its own face, not the up-tilted normal it is
            // lit by (which hid a low sun behind it), and by its state: a fresh leaf 1.2x the material's, straw 0.5x
            // (the table's translucency: green 0.35, dead 0.15).
            // The first form is every other surface's, word for word (shaders_validate reads it for the shadow factor).
            transmitted = transmitted_light(
                surface, light_dir, light_color, material.transmission) * shadow_factor;
            if crown_through > 0.0 { transmitted += transmitted_light(surface, light_dir, light_color, crown_through) * shadow_factor; }
            if grass_real {
                var blade_surface = surface;
                blade_surface.normal = geo_normal;
                transmitted = transmitted_light(blade_surface, light_dir, light_color,
                    material.transmission * mix(0.5, 1.2, grass_green)) * shadow_factor;
            }
            if skin > 0.0 {
                // Facing the sun the ordinary shadow term stands; at and past
                // the edge the surface shadows itself, and how much of itself
                // is in the way is the question.
                var through = shadow_factor;
                if dot(surface.normal, light_dir) < 0.2 {
                    through = skin_visibility(hit_point, hit_point + light_dir * 400.0, 0.02 * skin);
                    // A body drawn by its bones is in no traced scene, and there every shadow on its own face glowed: the
                    // shadow maps hold it, asked from as far along the light as the scatter reaches.
                    through = min(through, sample_shadow(hit_point + light_dir * (0.02 * skin), sun_normal, sun_depth, sun_pixel) * crown_light);
                    through = min(through, body_lit);
                    // The ray and the maps know no clouds: under a deck his jaw, lips and nose glowed in the whole sun.
                    through *= cloud_shadow_at(hit_point);
                }
                transmitted += skin_scatter(surface, light_dir, skin) * light_color * through;
                // Skin shines twice: the broad sheen the map's roughness gives, and a thin film of oil over it, sharper and
                // weaker. Without the second every face is wax (design/PLAYER_CHARACTER.md, wish 1). By the sun only.
                var film = surface;
                film.albedo = vec3<f32>(0.0);
                film.roughness = max(surface.roughness * 0.55, 0.2);
                transmitted += evaluate_brdf_area(film, light_dir, light.sun_angular_radius) * light_color * (shadow_factor * 0.3 * skin);
            }
            if (material.flags & 16u) != 0u {
                transmitted += hair_strand(surface, bitangent, light_dir) * light_color * shadow_factor;
            }
            if LIVING_FACES && (material.flags & 8u) != 0u {
                transmitted += evaluate_brdf_area(eye_coat(surface, geo_normal), light_dir, light.sun_angular_radius)
                    * light_color * shadow_factor;
            }
            transmitted *= 1.0 - card_snow;
        }

        // A thin leaf takes the sky's share as traced: in a crown GTAO is dark with the very leaves the rays met, and
        // held under it the crowns went black. A leaf here is any two-sided cut-out. The foliage flag will not do:
        // it marks a sidecar mask, and a grown tree's leaves are cut out by their glTF's own alpha mode.
        let thin_leaf = (material.flags & 1u) != 0u && material.alpha_cutoff > 0.0;
        var gi_texel = gi_upsample(in.clip_pos.xy, length(hit_point - view.camera_pos),
            select(screen_occlusion, 1.0, thin_leaf), select(0.0, material.transmission, thin_leaf));
//!if GROUND_BLEND
        // A blended band gathers what its ground point's own pixel gathered (ground_blend.wgsl): the face's rays saw
        // the sky and the bounce of a wall, not of the ground at its foot.
        if ground_blend_seen > 0.0 {
            let g = gi_upsample(ground_blend_pixel, ground_blend_dist, ground_blend_contact, 0.0);
            gi_texel = TracedLight(mix(gi_texel.bounce, g.bounce, ground_blend_w), mix(gi_texel.sky, g.sky, ground_blend_w),
                mix(gi_texel.trust, g.trust, ground_blend_w), mix(gi_texel.contact, g.contact, ground_blend_w),
                gi_texel.through, mix(gi_texel.around, g.around, ground_blend_w));
        }
//!endif
        // Skin has pores and down and throws no mirror's rim at its edge: the sky behind a cheek drew a bright line along
        // every jaw. And what a head of hair mirrors has the hair's own colour: the plain sky in its cards was grey hair.
        var seen = surface;
        if material.subsurface > 0.0 {
            seen.roughness = mix(surface.roughness, 1.0, pow(1.0 - saturate(dot(surface.normal, surface.view_dir)), 2.0));
        }
        var ambient = evaluate_ibl(seen, gi_texel) * crown_sky;
        if (material.flags & 8u) != 0u {
            ambient += eye_mirror(surface, geo_normal, tbn, eye_place, ambient);
        }
        if LIVING_FACES && (material.flags & 16u) != 0u { ambient += hair_sky(surface, bitangent); }
        let extra_flags = bitcast<u32>(lighting_extra.x);
        let vol_uvw = world_volume_uvw(hit_point);
        let vol_sample = textureSampleLevel(world_volume, volumetric_sampler, vol_uvw, 0.0);
        if (extra_flags & 16u) != 0u {
            let kd = (vec3<f32>(1.0) - surface.f0) * (1.0 - surface.metallic);
            let gather_n = normalize(mix(surface.normal, surface.bent_normal, 0.75));
            // Probe misses carry no environment energy, so this is only the
            // bounced diffuse term. Base diffuse/specular IBL remains intact.
            let probe_diffuse = max(sample_sh_probes(hit_point, gather_n), vec3<f32>(0.0))
                * surface.albedo * kd * surface.occlusion;
            ambient += probe_diffuse * light.ibl_intensity
                * sh_probe_volume_weight(hit_point);
        } else if (extra_flags & 1u) != 0u {
            let kd = (vec3<f32>(1.0) - surface.f0) * (1.0 - surface.metallic);
            ambient += vol_sample.rgb * surface.albedo * kd * lighting_extra.y * surface.occlusion;
        }
        // SDF owns volume alpha; the world cache writes occupancy there, so
        // the two cannot run as one field. Cache-on skips the cone-trace.
        if (extra_flags & 8u) != 0u && (extra_flags & 1u) == 0u {
            // March in cell units: a 0.15 m first step saturates against 2 m
            // voxels and the cone never occludes. Start inside the first cell
            // so a cube on the ground actually darkens the terrain around it.
            let cell = max(lighting_extra.z, 0.25);
            var sdf_ao = 1.0;
            var march = cell * 0.4;
            for (var s = 0u; s < 6u; s++) {
                let p = hit_point + geo_normal * march;
                let d = textureSampleLevel(world_volume, volumetric_sampler, world_volume_uvw(p), 0.0).a;
                sdf_ao = min(sdf_ao, saturate(d / max(march * 0.5, 1e-3)));
                march *= 1.55;
            }
            ambient *= sdf_ao;
            direct_light *= mix(1.0, sdf_ao, 0.45);
        }
        if (extra_flags & 2u) != 0u {
            let aux_uv = (vec2<f32>(pixel_coords) + 0.5) / vec2<f32>(textureDimensions(vis_buffer));
            let spec_gi = textureSampleLevel(lighting_aux, default_sampler, aux_uv, 0.0);
//!if GROUND_BLEND
            // A blended band reflects the sky along its own normal, not the face's traced mirror (ground_blend.wgsl).
            let spec_w = spec_gi.a * saturate(1.0 - surface.roughness) * (1.0 - ground_blend_w);
//!else
            let spec_w = spec_gi.a * saturate(1.0 - surface.roughness);
//!endif
            let n_dot_v = max(dot(surface.normal, surface.view_dir), 1e-4);
            let traced_spec = spec_gi.rgb
                * env_brdf_approx(surface.f0, surface.roughness, n_dot_v)
                * specular_occlusion(n_dot_v, surface.occlusion, surface.roughness);
            let baseline_spec = evaluate_ibl_specular(surface) * light.ibl_intensity;
            // Replace only the environment specular lobe. The old whole-
            // ambient mix discarded diffuse illumination and treated raw hit
            // radiance as an already-evaluated BRDF, bleaching boats/terrain.
            ambient += (traced_spec - baseline_spec) * spec_w;
        }
        // Traced instead (`path_traced`): the light bounced off the scene's surfaces and their reflections come from the
        // path tracer, added after this pass. The sky's light stays the raster's, its fill and its reflection, under
        // GTAO and specular occlusion as here, and the eyes keep their glint (29 Oct): the game's rooms are lit by it,
        // and a traced sky reaches a room only through its windows, which left the Town's houses fog and their metal
        // and glossy things without the sky they reflect.
        if path_traced {
            ambient = evaluate_ibl(seen, untraced_light());
            if (material.flags & 8u) != 0u {
                ambient += eye_mirror(surface, geo_normal, tbn, eye_place, ambient);
            }
        }

        // Local lights (clustered)
        var local_light_contrib = vec3<f32>(0.0);
        if cluster_params.num_local_lights > 0u {
            let frag_coord = vec2<u32>(in.clip_pos.xy);
            let tile = frag_coord / vec2(cluster_params.tile_size);
            let depth_slice_pbr = compute_depth_slice(view_depth);
            let grid_w = cluster_params.grid_width;
            let grid_h = cluster_params.grid_height;
            let froxel_idx = tile.x + tile.y * grid_w + depth_slice_pbr * grid_w * grid_h;

            let cluster_data = cluster_offsets[froxel_idx];
            let hair = (material.flags & 16u) != 0u;
            var lamps_kept = 0u;
            var lamps_known = 0u;
            // Reading and writing it cost 1.5 ms of a frame: under three lamps a ray each is cheaper.
            let remember = LAMP_MEMORY > 0u && cluster_data.count > 2u;
            if remember {
                lamps_known = lamps_before(hit_point);
            }
            for (var i = 0u; i < cluster_data.count; i++) {
                let light_idx = light_index_list[cluster_data.offset + i];
                let ll = local_lights[light_idx];
                if max(ll.color.x, max(ll.color.y, ll.color.z)) <= 0.0 { continue; }

                if skin > 0.0 && ll.light_type != 2u && ll.light_type != 3u && ll.light_type != 4u {
                    // Skin keeps an exact ray per point or spot lamp: the same ray answers its scattering.
                    let light_vec = ll.position_ws - hit_point;
                    let dist = length(light_vec);
                    if dist > ll.range { continue; }
                    let L = light_vec / dist;
                    var atten_val = smooth_distance_attenuation(dist, ll.range, ll.radius);
                    if ll.light_type == 1u {
                        atten_val *= spot_shape(ll.direction_ws, -L, ll.spot_cos_outer, ll.spot_cos_inner, ll._pad2);
                    }
                    if atten_val <= 0.0 { continue; }
                    let angular = atan(max(ll.radius, 0.0) / max(dist, 1e-3));
                    let facing = dot(surface.normal, L);
                    var reaches = 0.0;
                    if facing > 0.0 {
                        var lit_p = evaluate_brdf_area(surface, L, angular) * ll.color * atten_val;
                        if hair {
                            lit_p += hair_strand(surface, bitangent, L) * ll.color * atten_val;
                        }
                        reaches = practical_visibility(hit_point, shadow_normal, ll.position_ws);
                        local_light_contrib += lit_p * reaches;
                    }
                    if facing > -0.6 * skin {
                        // Skin: the light runs on past the shadow edge. See
                        // `skin_scatter`; rect, disc and tube lights do not have it.
                        if facing < 0.2 {
                            reaches = skin_visibility(hit_point, ll.position_ws, 0.02 * skin);
                        }
                        local_light_contrib += skin_scatter(surface, L, skin) * ll.color * atten_val * reaches;
                    }
                    continue;
                }

                let lamp = lamp_light(ll, surface, hit_point, bitangent, hair);
                var turn = LampTurn(0u, true);
                if remember { turn = lamp_turn(light_idx, frag_coord, lamps_known); }
                // One ray in the text for both ways: with three the pass took 2 ms more wherever a lamp shone.
                var reaches = select(0.0, 1.0, (lamps_known & turn.bit) != 0u);
                let seen = lamp_seen(lamp.lit);
                if seen && turn.ask {
                    var at = lamp.at;
                    if LAMP_SOFT > 0.0 && ll.light_type != 4u {
                        at = lamp_aim(hit_point, at, max(ll.radius, LAMP_SOFT), in.clip_pos.xy, light_idx);
                    }
                    reaches = practical_visibility(hit_point, shadow_normal, at);
                }
                if seen { local_light_contrib += lamp.lit * reaches; }
                if reaches > 0.5 { lamps_kept |= turn.bit; }
            }
            //!if LOCAL_SHADOWS
            if remember && all(frag_coord < lamp_memory.size) {
                // Skin's lamps go their own way above and keep nothing.
                lamp_memory.words[lamp_word(frag_coord, false)] =
                    select(lamps_kept | (lamp_depth_code(view_depth) << 16u), 0u, skin > 0.0);
            }
            //!endif
        }

        if ROOM_MIRROR && surface.roughness < 0.3 && gi_sky_seen < 0.5 && skin <= 0.0
            && (cluster_params.shading_mode & 16u) != 0u && (material.flags & 24u) == 0u {
            var first = 0u;
            var count = 0u;
            if cluster_params.num_local_lights > 0u {
                let tile = vec2<u32>(in.clip_pos.xy) / vec2(cluster_params.tile_size);
                let cell = cluster_offsets[tile.x + tile.y * cluster_params.grid_width
                    + compute_depth_slice(view_depth) * cluster_params.grid_width * cluster_params.grid_height];
                first = cell.offset;
                count = cell.count;
            }
            let much = (1.0 - gi_sky_seen * 2.0) * (1.0 - smoothstep(0.15, 0.3, surface.roughness));
            ambient += room_mirror(surface, hit_point, shadow_normal, gi_texel.bounce, first, count) * much
                * env_brdf_approx(surface.f0, surface.roughness, max(dot(surface.normal, surface.view_dir), 1e-4));
        }

        // Phase 24T: self-emitted light. Independent of every light in the
        // scene by definition — a screen is just as bright in a dark room.
        var emissive = vec3<f32>(material.emissive_r, material.emissive_g, material.emissive_b);
        // A glow under 0.0003 is a word to this shader (wet rock, a rock's grain), not a light.
        if material.emissive_map < 0 && max(emissive.x, max(emissive.y, emissive.z)) < 0.0003 {
            emissive = vec3<f32>(0.0);
        }
        if material.emissive_map >= 0 {
            if analytic_grad {
                emissive *= textureSampleGrad(
                    textures[material.emissive_map], default_sampler, uv, uv_ddx, uv_ddy).rgb;
            } else {
                emissive *= textureSample(
                    textures[material.emissive_map], default_sampler, uv).rgb;
            }
        }
        emissive *= interior_shade;

        if volumetric_range.b.w > 0.0 {
            // In a dust storm there is no sun and no clear sky over the ground, only dust that glows from all sides: what
            // sees the sky is lit by that, evenly and in its colour. (By the captured sky the sand at one's feet lay
            // white and clean in brown air: the lead, 25 Dec 2026.) A room keeps its lamps and its bounced light.
            let last = textureSampleLevel(volumetrics, volumetric_sampler,
                vec3<f32>(screen_uv, 1.0 - 0.5 / f32(textureDimensions(volumetrics).z)), 0.0);
            let glow = exp(last.rgb) / max(1.0 - last.a, 0.05);
            let w = 0.85 * volumetric_range.b.w * gi_sky_seen;
            ambient = mix(ambient, 1.35 * glow * surface.albedo * surface.occlusion * (0.85 + 0.15 * surface.normal.y), w);
            direct_light *= 1.0 - w;
            transmitted *= 1.0 - w;
        }
        result = direct_light + transmitted + local_light_contrib + ambient + emissive;
        if baked {
            // The PS2's way: the light baked into the vertices, the lamps that move (a lighter), what glows; no sun,
            // sky, bounce or traced light. Then its fog: linear with distance toward one colour (header words 8 to 10,
            // `VertexPaintPool::fog`), the end of the drawn world.
            result = surface.albedo * baked_light + local_light_contrib + emissive;
            let fog_start = bitcast<f32>(vertex_paint[8]);
            let fog_end = bitcast<f32>(vertex_paint[9]);
            if fog_end > fog_start {
                let packed = vertex_paint[10];
                let fog_colour = vec3<f32>(f32(packed & 1023u), f32((packed >> 10u) & 1023u), f32((packed >> 20u) & 1023u)) / 1023.0;
                let far = saturate((distance(hit_point, view.camera_pos) - fog_start) / (fog_end - fog_start));
                // What glows (lamp glass, a lit window: baked at twice as painted) carries through the fog as a light
                // does, faint at the end of the drawn world, so a lamp's halo has its lamp.
                let glow = saturate(max(baked_light.r, max(baked_light.g, baked_light.b)) - 1.0);
                result = mix(result, fog_colour, far * (1.0 - 0.75 * glow));
            }
        }

        // 7 = which term actually lights this fragment, in hue.
        //   green = sun dominates, red = ambient dominates
        //   blue  = the surface reads as metallic (kD would be ~0)
        if dbg > 6.5 && dbg < 7.5 {
            let ld = dot(direct_light, vec3<f32>(0.2126, 0.7152, 0.0722));
            let la = dot(ambient, vec3<f32>(0.2126, 0.7152, 0.0722));
            if surface.metallic > 0.5 { return vec4<f32>(0.0, 0.0, 4.0, 1.0); }
            if ld > la { return vec4<f32>(0.0, 4.0, 0.0, 1.0); }
            return vec4<f32>(4.0, 0.0, 0.0, 1.0);
        }

        // 2 = sun only, 3 = ambient only. Isolates which term a surface's
        // brightness actually comes from.
        if dbg > 1.5 && dbg < 2.5 {
            result = direct_light;
        } else if dbg > 2.5 && dbg < 3.5 {
            result = ambient;
        }
    }

    // ── Cascade debug overlay (controlled by _padding repurposed as a flag) ──
    // When view._padding == 1.0 (set from Rust via set_cascade_debug), tint by cascade.
    if view._padding > 0.5 {
        let cascade = get_cascade_index(view_depth);
        let tints = array<vec3<f32>, 4>(
            vec3(1.0, 0.3, 0.3), // cascade 0 → red
            vec3(0.3, 1.0, 0.3), // cascade 1 → green
            vec3(0.3, 0.3, 1.0), // cascade 2 → blue
            vec3(1.0, 1.0, 0.3), // cascade 3 → yellow
        );
        result = mix(result, tints[cascade], 0.5);
    }

    // The terrain brush ring, after lighting because it is an editor overlay
    // rather than a material property (Phase 25A-2).
    if is_ground {
        result = terrain_brush_overlay(u32(material.terrain_index), hit_point, result);
    }

    // ── Aerial perspective and fog (Phases 25I, 24U) ─────────────────────────
    //
    // One fetch applies both: distant surfaces lose contrast into the sky's own
    // colour, and any fog medium adds its in-scattering along the way. Applied
    // here, at the end of the shared shading path, it reaches **terrain, meshes
    // and foliage alike** — which is the payoff of 25A-2 putting terrain in this
    // pass rather than its own.
    //
    // The sky is not touched: it returned far above, and its radiance already
    // came from a full march through the same atmosphere. Applying this to it
    // as well would count the air twice.
    // The path tracer's bounced light is added after this pass, through the same transmittance (written below), so
    // the fog lies over it as over this (17 Oct: a traced picture composited after the fog wiped the fog out).
    var fog_transmittance = 1.0;
    if volumetric_range.a.x > 0.0 {
        let dist = length(hit_point - view.camera_pos);
        let slices = f32(textureDimensions(volumetrics).z);

        // Each texel is the integral over its *whole* slice, so sampling at a
        // slice boundary needs the previous slice's centre — hence the half
        // slice offset (bevy's aerial_view_lut sampling does the same).
        let w = saturate(froxel_w(dist, volumetric_range.a.x) - 0.5 / slices);
        let sample = textureSampleLevel(
            volumetrics, volumetric_sampler, vec3<f32>(screen_uv, w), 0.0);

        // Anything nearer than the first slice centre clamps to that slice, so
        // without this fade the full first-slice scattering would be applied
        // right at the camera — fog appearing on the lens.
        let fade = saturate(dist / froxel_t(1.0 / slices, volumetric_range.a.x));
        let inscatter = exp(sample.rgb) * fade;
        let transmittance = mix(1.0, sample.a, fade);

        let dust = volumetric_range.b.w;
        var dust_light = vec3<f32>(0.0);
        if dust > 0.0 {
            // A dust storm lies on near things too: what the wind lifts off the ground stands thickest round the eye, and
            // the volume's even air left a rock at eight metres clear while the town behind it drowned.
            let last = textureSampleLevel(volumetrics, volumetric_sampler, vec3<f32>(screen_uv, 1.0 - 0.5 / slices), 0.0);
            dust_light = exp(last.rgb) / max(1.0 - last.a, 0.05);
            result = mix(dust_light, result, exp(-0.34 * dust * (1.0 - exp(-dist / 6.0))));
        }
        result = result * transmittance + inscatter;
        fog_transmittance = transmittance;

        // Aerial perspective past the volume's range. Its last slice held from there on, so a ridge 5 km out had
        // the haze of one at the range, and the far view read as cut-outs (ENGINE_AUDIT E21, E52: real ridges grow
        // paler and bluer layer by layer). The rest of the ray loses its light to the air (the atmosphere's own
        // Rayleigh and Mie extinction at the eye's height) and to the height fog (its exponential, integrated
        // exactly), and gains the sky's colour toward that horizon, the limit long air scatters toward.
        let beyond = dist - volumetric_range.a.x;
        if beyond > 0.0 {
            let dir = (hit_point - view.camera_pos) / max(dist, 1e-3);
            let h_km = max(view.camera_pos.y, 0.0) * 0.001;
            let air = (RAYLEIGH_SCATTERING * exp(-h_km / RAYLEIGH_SCALE_H)
                + vec3<f32>(MIE_EXTINCTION * atmosphere_aerosol * exp(-h_km / MIE_SCALE_H))) * 0.001;
            let fog_depth = fog_depth_beyond(dir, beyond);
            let depth = air * beyond + vec3<f32>(fog_depth);
            let air_t = exp(-depth);
            let horizon = normalize(vec3<f32>(dir.x, max(dir.y, 0.02), dir.z));
            // With clouds, mip 1: the first mip the clouds' capture is laid over (mip 0 is the bare sky the
            // background draws under them), so the far land fades to the horizon the deck leaves, not the clear
            // sky's blue behind it (Sunscar, 6 Nov 2026).
            let sky_mip = select(0.0, 1.0, cloud_shadow_params.w > 0.0);
            var sky = textureSampleLevel(env_cube, env_sampler, horizon, sky_mip).rgb;
            if volumetric_range.b.x > volumetric_range.a.w {
                // Valley fog: what the far land fades into is the fog as the volume found it along this ray (its
                // light over what it hid), by the fog's share of the depth; the air's share still goes to the sky.
                let source = exp(sample.rgb) / max(1.0 - sample.a, 0.05);
                sky = mix(sky, source, saturate(fog_depth / max(dot(depth, vec3<f32>(1.0 / 3.0)), 1e-6)));
                // In a dust storm the air's share is lit by the dust as well. The sky captured over the storm is so
                // much brighter that its one part in a hundred drew every far hill as a pale shape in the dust.
                sky = mix(sky, dust_light, dust * (1.0 - exp(-fog_depth)));
            }
            result = result * air_t + sky * (vec3<f32>(1.0) - air_t);
            fog_transmittance *= dot(air_t, vec3<f32>(0.2126, 0.7152, 0.0722));
        }
    }

    // The surface lit here, for the path tracer (`path_traced`). A surface whose light is baked into it
    // (`VertexPaint.baked_light`) is marked to receive nothing: its light is the bake, as above. Only in pipelines
    // built with `path_surface` (all but the depth split's, below).
    if path_surface {
        if path_traced {
            textureStore(path_surface_albedo, pixel_coords, vec4<f32>(surface.albedo, surface.metallic));
            textureStore(path_surface_normal, pixel_coords, vec4<f32>(surface.normal, surface.roughness));
            textureStore(path_surface_extra, pixel_coords,
                vec4<f32>(select(micro_occlusion, -1.0, baked), fog_transmittance, 0.0, 0.0));
        }
    }

    // 36: what the traced GI says, as numbers for a linear capture to read (`.somcap`), not a picture: red the sky's
    // share, green how far the estimate is trusted, blue the bounce against the sky's own light. It has no menu
    // entry; a proof run asks for it by number (editor script `view=36`).
    if dbg > 35.5 && dbg < 36.5 {
        let gi = gi_upsample(in.clip_pos.xy, length(hit_point - view.camera_pos), 1.0, 0.0);
        let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
        let sky = dot(textureSampleLevel(env_cube, env_sampler, surface.normal, ENV_MAX_MIP).rgb, luma)
            * light.ibl_intensity;
        return vec4<f32>(gi.sky, gi.trust, dot(gi.bounce, luma) / max(sky, 1.0e-6), 1.0);
    }
    // 37: the leaf's side of it, the same way. Red what the material lets through, green 1 on a thin leaf (two-sided
    // and cut out), blue the open sky its far side receives (0 to 1, before the material's share).
    if dbg > 36.5 && dbg < 37.5 {
        let leaf = (material.flags & 1u) != 0u && material.alpha_cutoff > 0.0;
        let gi = gi_upsample(in.clip_pos.xy, length(hit_point - view.camera_pos), 1.0, 1.0);
        return vec4<f32>(material.transmission, select(0.0, 1.0, leaf), gi.through, 1.0);
    }

//!if GROUND_BLEND
    // 58 (38 until e85, where 38 and 39 became the traced sun's ray modes): the blended band, as numbers for a linear capture (`.somcap`): red its weight w, green how far its sky and
    // occlusion opened toward the ground's (ground_blend.wgsl; 0 off the band, and 0 where the ground point is seen),
    // blue 1 where its ground point shows on screen and lends it its light.
    if dbg > 57.5 && dbg < 58.5 {
        return vec4<f32>(ground_blend_w, ground_blend_open, ground_blend_seen, 1.0);
    }
    // 59 (39 until e85): the band against the ground beside it (ground_blend.wgsl `ground_blend_debug`): red the sheltered share of
    // the ground's tint, green the texture footprint's longer side (log2 mm / 10), blue the terrain's index / 64.
    if dbg > 58.5 && dbg < 59.5 {
        return vec4<f32>(ground_blend_debug, 1.0);
    }
//!else
    if dbg > 57.5 && dbg < 59.5 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
//!endif
    // 47: the tree renderer's levels (pass/tree.rs with SOMNIUM_TREE_DEBUG=1; the tag is bits 1..3 of the instance's
    // share word): stored levels red (the coarsest), orange, yellow, green, cyan, blue; a walked tree's far-mesh
    // pieces magenta, its full mesh white. Everything the tree pass did not draw stays as lit.
    if dbg > 46.5 && dbg < 47.5 {
        let word = instance._padding;
        if (word & 0x40000000u) != 0u && ((word >> 4u) & 1023u) == 0u {
            var tint = array<vec3<f32>, 8>(vec3<f32>(1.0, 0.1, 0.1), vec3<f32>(1.0, 0.5, 0.05),
                vec3<f32>(1.0, 0.95, 0.1), vec3<f32>(0.15, 0.9, 0.15), vec3<f32>(0.1, 0.9, 0.9),
                vec3<f32>(0.15, 0.3, 1.0), vec3<f32>(1.0, 0.1, 0.9), vec3<f32>(1.0, 1.0, 1.0));
            // The level's colour at the pixel's own lit brightness: the frame is exposed for the lit world round the
            // trees, so a colour of fixed brightness came out black (fr_tree2_*_levels, 3 Dec).
            return vec4<f32>(tint[(word >> 1u) & 7u] * (2.0 * dot(result, vec3<f32>(0.2126, 0.7152, 0.0722))), 1.0);
        }
    }

    // Phase 24AB: lighting debug views (24–31). 0–23 remain the existing
    // material / terrain / shadow probes.
    if dbg > 23.5 && dbg < 31.5 {
        let luma = dot(result, vec3<f32>(0.2126, 0.7152, 0.0722));
        if dbg < 24.5 {
            let t = saturate(log2(luma + 1.0) / 10.0);
            return vec4<f32>(t, 0.2 * (1.0 - t), 1.0 - t, 1.0) * 4.0;
        }
        if dbg < 25.5 {
            let gi = gi_upsample(in.clip_pos.xy, length(hit_point - view.camera_pos), 1.0, 0.0);
            return vec4<f32>(gi.bounce * 4.0, 1.0);
        }
        if dbg < 26.5 {
            let tile = vec2<u32>(in.clip_pos.xy) / vec2(cluster_params.tile_size);
            let slice = compute_depth_slice(view_depth);
            let idx = tile.x + tile.y * cluster_params.grid_width
                + slice * cluster_params.grid_width * cluster_params.grid_height;
            let n = f32(cluster_offsets[idx].count) / 8.0;
            return vec4<f32>(n, 0.15, 1.0 - saturate(n), 1.0) * 4.0;
        }
        if dbg < 27.5 {
            let vol_dbg = textureSampleLevel(
                world_volume, volumetric_sampler, world_volume_uvw(hit_point), 0.0);
            return vec4<f32>(vol_dbg.rgb * 4.0, 1.0);
        }
        if dbg < 28.5 {
            return vec4<f32>(textureSampleLevel(lighting_aux, default_sampler, screen_uv, 0.0).rgb * 4.0, 1.0);
        }
        if dbg < 29.5 {
            let vol_dbg = textureSampleLevel(
                world_volume, volumetric_sampler, world_volume_uvw(hit_point), 0.0);
            return vec4<f32>(vec3<f32>(vol_dbg.a * 0.1), 1.0);
        }
        if dbg < 30.5 {
            let mip = length(uv_ddx) * 64.0;
            return vec4<f32>(mip, mip * 0.4, 0.1, 1.0) * 4.0;
        }
        return vec4<f32>(textureSampleLevel(lighting_aux, default_sampler, screen_uv, 0.0).rgb, 1.0);
    }

    // Clamp below Rgba16Float's finite limit of 65 504. A GGX highlight on a
    // near-mirror surface under a 100 000 lux sun overshoots it, and the
    // resulting Inf poisons anything downstream that divides — TAA's tone-map
    // step turns it into NaN. Prevented here as well as guarded there.
    // A NaN must be dropped before the clamp, as bloom does: GPUs give `min`'s
    // other operand for NaN, so `min(NaN, 60000)` left as the brightest value the
    // format holds, and bloom spread it (16 Oct: the likely cause of an
    // intermittent white glow on the Town's far ridge at the player start).
    let finite = select(vec3<f32>(0.0), result, result == result);
    return vec4<f32>(min(finite, vec3<f32>(60000.0)), 1.0);
}
