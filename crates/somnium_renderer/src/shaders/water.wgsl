//!include "froxel_depth.wgsl"
//!include "cloud_sun.wgsl"
// Somnium Engine — finite lake surface and physically coherent optics (IV-D/E).
//
// Gerstner dispersion/query parity follows the published GPU Gems water pattern;
// resource/query ownership was cross-checked against Wicked Engine wiOcean and
// bevy_water (MIT / Apache-2.0). The WGSL and integration are original.

struct View {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view_matrix: mat4x4<f32>,
    camera_pos: vec3<f32>,
    _padding: f32,
    time: f32,
    _pad1: vec2<f32>,
    _wind: vec4<f32>,
    _wind_time: vec4<f32>,
    // global_pool.wgsl `View.inv_view_proj_rel`, offset 256.
    inv_view_proj_rel: mat4x4<f32>,
}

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

struct WaterFrameData {
    current_view_proj: mat4x4<f32>,
    previous_view_proj: mat4x4<f32>,
    current_time: f32,
    previous_time: f32,
    history_valid: f32,
    /// Phase CONTROL-N: rain-ripple strength, 0..1. Zero leaves the surface
    /// exactly as Phase IV left it, which is what "off by default" means here.
    rain_ripple: f32,
}

/// Concentric rain rings on a water surface.
///
/// Not a texture and not a particle: a sum of two travelling radial waves per
/// cell of a jittered grid, which is enough to read as rain at any distance
/// and costs no sampler. The rings are *slope*, returned as an XZ perturbation
/// for the surface normal, because a rain ripple is a normal-map effect —
/// displacing the surface by a millimetre would be invisible and cost a
/// vertex-stage change.
fn rain_ripple_slope(world_xz: vec2<f32>, time: f32, strength: f32) -> vec2<f32> {
    if strength <= 0.001 {
        return vec2<f32>(0.0);
    }
    // Half-metre cells: about the spacing of visible impacts in heavy rain,
    // and small enough that the grid never reads as a grid.
    let cell_size = 0.5;
    let grid = world_xz / cell_size;
    let cell = floor(grid);
    var slope = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let neighbour = cell + vec2<f32>(f32(i), f32(j));
            // Per-cell hash gives the impact its own position and its own
            // moment, so drops do not all land on the beat.
            let h = fract(sin(dot(neighbour, vec2<f32>(127.1, 311.7))) * 43758.5453);
            let h2 = fract(sin(dot(neighbour, vec2<f32>(269.5, 183.3))) * 43758.5453);
            let centre = (neighbour + vec2<f32>(h, h2)) * cell_size;
            let delta = world_xz - centre;
            let r = length(delta);
            // Each impact lives for one second and its ring expands outward.
            let age = fract(time * 1.7 + h);
            let radius = age * 0.55;
            let ring = exp(-abs(r - radius) * 26.0) * (1.0 - age);
            if ring > 0.001 && r > 1e-4 {
                slope += normalize(delta) * ring
                    * sin((r - radius) * 90.0) * strength * 0.35;
            }
        }
    }
    return slope;
}

struct WaterMaterial {
    deep_color: vec4<f32>,
    shallow_color: vec4<f32>,
    edge_color: vec4<f32>,
    absorption_roughness: vec4<f32>,
    scattering_anisotropy: vec4<f32>,
    bounds: vec4<f32>,
    surface_params: vec4<f32>,
    wave_dir_a: vec2<f32>,
    wave_dir_b: vec2<f32>,
    wave_params: vec4<f32>,
    simulation_params: vec4<f32>,
    volume_params: vec4<f32>,
    wake_origin_direction: vec4<f32>,
    wake_params: vec4<f32>,
    // Per cascade: inverse tile length in x and y, then the displacement and
    // normal weights that cascade contributes.
    cascade_scales: array<vec4<f32>, 3>,
}

struct Instance {
    model: mat4x4<f32>,
    _pad: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> view: View;
@group(0) @binding(1) var depth_texture: texture_depth_2d;
@group(0) @binding(2) var<storage, read> light: DirectionalLight;
@group(0) @binding(3) var shadow_atlas: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
@group(0) @binding(5) var env_cube: texture_cube<f32>;
@group(0) @binding(6) var env_sampler: sampler;
@group(0) @binding(7) var scene_color: texture_2d<f32>;
@group(0) @binding(8) var<uniform> frame: WaterFrameData;
@group(0) @binding(9) var reflection_tex: texture_2d_array<f32>;
@group(0) @binding(10) var reflection_sampler: sampler;
struct VirtualShadowParams {
    geometry: vec4<u32>,
    budget: vec4<u32>,
}
@group(0) @binding(11) var virtual_shadow_atlas: texture_depth_2d;
@group(0) @binding(12) var virtual_shadow_sampler: sampler_comparison;
@group(0) @binding(13) var<storage, read> virtual_shadow_pages: array<u32>;
@group(0) @binding(14) var<uniform> virtual_shadow: VirtualShadowParams;
// The froxel fog, as shading.wgsl applies it to opaque surfaces: rgb = log
// in-scattering to this depth, a = transmittance; range.x = metres, 0 = off.
@group(0) @binding(15) var volumetrics: texture_3d<f32>;
@group(0) @binding(16) var volumetric_sampler: sampler;
@group(0) @binding(17) var<uniform> volumetric_range: vec4<f32>;
/// The clouds' shadow on the ground and its place (cloud_sun.wgsl).
@group(0) @binding(18) var cloud_shadow_tex: texture_2d<f32>;
@group(0) @binding(19) var<uniform> cloud_shadow_params: vec4<f32>;

/// Fog between the camera and the water surface. Water draws after shading
/// fogged everything else, so without this a pond in mist reads as a black
/// cutout. (The refracted bed was already fogged to its own depth; at the
/// clarity woodland water has, the doubled segment is not visible.)
fn apply_volumetric_fog(colour: vec3<f32>, world_pos: vec3<f32>, screen_uv: vec2<f32>) -> vec3<f32> {
    if volumetric_range.x <= 0.0 {
        return colour;
    }
    let dist = length(world_pos - view.camera_pos);
    let slices = f32(textureDimensions(volumetrics).z);
    let w = saturate(froxel_w(dist, volumetric_range.x) - 0.5 / slices);
    let fog = textureSampleLevel(volumetrics, volumetric_sampler, vec3<f32>(screen_uv, w), 0.0);
    let fade = saturate(dist / froxel_t(1.0 / slices, volumetric_range.x));
    return colour * mix(1.0, fog.a, fade) + exp(fog.rgb) * fade;
}

@group(1) @binding(0) var<uniform> material: WaterMaterial;
@group(1) @binding(1) var body_mask: texture_2d<f32>;
@group(1) @binding(2) var body_depth: texture_2d<f32>;
@group(1) @binding(3) var shore_sdf: texture_2d<f32>;

@group(2) @binding(0) var<storage, read> instances: array<Instance>;

@group(3) @binding(0) var tex_base_color: texture_2d<f32>;
@group(3) @binding(1) var tex_normal: texture_2d<f32>;
@group(3) @binding(2) var tex_orm: texture_2d<f32>;
@group(3) @binding(3) var sampler_linear: sampler;
@group(3) @binding(4) var spectrum_displacement_large: texture_2d<f32>;
@group(3) @binding(5) var spectrum_gradient_large: texture_2d<f32>;
@group(3) @binding(6) var spectrum_displacement_small: texture_2d<f32>;
@group(3) @binding(7) var spectrum_gradient_small: texture_2d<f32>;
@group(3) @binding(8) var spectrum_displacement_fine: texture_2d<f32>;
@group(3) @binding(9) var spectrum_gradient_fine: texture_2d<f32>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const ENV_MAX_MIP: f32 = 5.0;
const F0_WATER: vec3<f32> = vec3<f32>(0.02037);

fn body_texel(uv: vec2<f32>, dimensions: vec2<u32>) -> vec2<i32> {
    let limit = vec2<f32>(dimensions - vec2<u32>(1u));
    return vec2<i32>(round(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * limit));
}

fn mask_at(uv: vec2<f32>) -> f32 {
    return textureSample(body_mask, sampler_linear, uv).r;
}

fn depth_at(uv: vec2<f32>) -> f32 {
    let dimensions = textureDimensions(body_depth);
    let coordinate = clamp(
        uv * vec2<f32>(dimensions) - vec2<f32>(0.5),
        vec2<f32>(0.0),
        vec2<f32>(dimensions - vec2<u32>(1u)),
    );
    let lo = vec2<i32>(floor(coordinate));
    let hi = min(lo + vec2<i32>(1), vec2<i32>(dimensions) - vec2<i32>(1));
    let blend = fract(coordinate);
    let row_a = mix(
        textureLoad(body_depth, lo, 0).r,
        textureLoad(body_depth, vec2<i32>(hi.x, lo.y), 0).r,
        blend.x,
    );
    let row_b = mix(
        textureLoad(body_depth, vec2<i32>(lo.x, hi.y), 0).r,
        textureLoad(body_depth, hi, 0).r,
        blend.x,
    );
    return mix(row_a, row_b, blend.y);
}

fn sdf_at(uv: vec2<f32>) -> f32 {
    let dimensions = textureDimensions(shore_sdf);
    let coordinate = clamp(
        uv * vec2<f32>(dimensions) - vec2<f32>(0.5),
        vec2<f32>(0.0),
        vec2<f32>(dimensions - vec2<u32>(1u)),
    );
    let lo = vec2<i32>(floor(coordinate));
    let hi = min(lo + vec2<i32>(1), vec2<i32>(dimensions) - vec2<i32>(1));
    let blend = fract(coordinate);
    let row_a = mix(
        textureLoad(shore_sdf, lo, 0).r,
        textureLoad(shore_sdf, vec2<i32>(hi.x, lo.y), 0).r,
        blend.x,
    );
    let row_b = mix(
        textureLoad(shore_sdf, vec2<i32>(lo.x, hi.y), 0).r,
        textureLoad(shore_sdf, hi, 0).r,
        blend.x,
    );
    return mix(row_a, row_b, blend.y);
}

fn local_coord(uv: vec2<f32>) -> vec2<f32> {
    return mix(material.bounds.xy, material.bounds.zw, uv);
}

fn repeating_texel(p: vec2<f32>, patch_length: f32, dimensions: vec2<u32>) -> vec2<i32> {
    let uv = fract(p / patch_length + vec2<f32>(16.0));
    return vec2<i32>(floor(uv * vec2<f32>(dimensions))) % vec2<i32>(dimensions);
}

fn cubic_weights(a: f32) -> vec4<f32> {
    let a2 = a * a;
    let a3 = a2 * a;
    return vec4<f32>(
        -a3 + 3.0 * a2 - 3.0 * a + 1.0,
        3.0 * a3 - 6.0 * a2 + 4.0,
        -3.0 * a3 + 3.0 * a2 + 3.0 * a + 1.0,
        a3,
    ) / 6.0;
}

// Four-tap cubic B-spline filtering, blended with hardware bilinear according
// to the cascade's world-space texel density. This is the GodotOceanWaves/Atlas
// strategy: cubic filtering stabilizes sparsely sampled distant slopes while
// bilinear preserves resolved close detail.
fn sample_spectrum_bicubic(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let dimensions = vec2<f32>(textureDimensions(tex));
    let texel = 1.0 / dimensions;
    let coordinate = fract(uv) * dimensions + vec2<f32>(0.5);
    let fraction = fract(coordinate);
    let wx = cubic_weights(fraction.x);
    let wy = cubic_weights(fraction.y);
    let gx = vec2<f32>(wx.x + wx.y, wx.z + wx.w);
    let gy = vec2<f32>(wy.x + wy.y, wy.z + wy.w);
    let hx = (vec2<f32>(wx.y, wx.w) / max(gx, vec2<f32>(1e-6))
        + vec2<f32>(-1.5, 0.5) + floor(coordinate.x)) * texel.x;
    let hy = (vec2<f32>(wy.y, wy.w) / max(gy, vec2<f32>(1e-6))
        + vec2<f32>(-1.5, 0.5) + floor(coordinate.y)) * texel.y;
    let blend = vec2<f32>(gx.x / max(gx.x + gx.y, 1e-6),
        gy.x / max(gy.x + gy.y, 1e-6));
    let row0 = mix(
        textureSampleLevel(tex, sampler_linear, vec2<f32>(hx.y, hy.y), 0.0),
        textureSampleLevel(tex, sampler_linear, vec2<f32>(hx.x, hy.y), 0.0),
        blend.x,
    );
    let row1 = mix(
        textureSampleLevel(tex, sampler_linear, vec2<f32>(hx.y, hy.x), 0.0),
        textureSampleLevel(tex, sampler_linear, vec2<f32>(hx.x, hy.x), 0.0),
        blend.x,
    );
    return mix(row0, row1, blend.y);
}

/// Cubic filtering stabilizes a cascade whose texels are larger than a pixel;
/// hardware bilinear is both cheaper and sharper once the map out-resolves the
/// screen. The crossover is the cascade's own texel density, so a coarse map
/// and a fine map each pick the right filter at the same distance.
fn sample_spectrum_filtered(tex: texture_2d<f32>, uv: vec2<f32>, inverse_tile: f32) -> vec4<f32> {
    let texels_per_metre = f32(textureDimensions(tex).x) * inverse_tile;
    let linear = textureSampleLevel(tex, sampler_linear, uv, 0.0);
    let cubic = sample_spectrum_bicubic(tex, uv);
    return mix(cubic, linear, min(1.0, texels_per_metre * 0.1));
}

/// World displacement summed over the cascades that are allowed to move
/// geometry. Channels are `(x, up, z)` straight out of the transform.
fn spectral_displacement(p: vec2<f32>, shore: f32) -> vec3<f32> {
    var displacement = vec3<f32>(0.0);
    let scales_0 = material.cascade_scales[0];
    let scales_1 = material.cascade_scales[1];
    let scales_2 = material.cascade_scales[2];
    displacement += textureSampleLevel(spectrum_displacement_large, sampler_linear,
        p * scales_0.xy, 0.0).xyz * scales_0.z;
    displacement += textureSampleLevel(spectrum_displacement_small, sampler_linear,
        p * scales_1.xy, 0.0).xyz * scales_1.z;
    displacement += textureSampleLevel(spectrum_displacement_fine, sampler_linear,
        p * scales_2.xy, 0.0).xyz * scales_2.z;
    let scale = material.surface_params.z * shore
        * clamp(material.simulation_params.x, 0.0, 1.0);
    return displacement * scale;
}

/// Returns `(slope x, slope z, horizontal stretch, accumulated foam)`. Slope is
/// weighted per cascade; foam is summed, because a texel that is folding in two
/// cascades at once is whiter than one folding in either alone.
fn spectral_gradient(p: vec2<f32>) -> vec4<f32> {
    let scales_0 = material.cascade_scales[0];
    let scales_1 = material.cascade_scales[1];
    let scales_2 = material.cascade_scales[2];
    let large = sample_spectrum_filtered(spectrum_gradient_large, p * scales_0.xy, scales_0.x);
    let medium = sample_spectrum_filtered(spectrum_gradient_small, p * scales_1.xy, scales_1.x);
    let fine = sample_spectrum_filtered(spectrum_gradient_fine, p * scales_2.xy, scales_2.x);
    let blend = clamp(material.simulation_params.x, 0.0, 1.0);
    let grad = (large.xy * scales_0.w + medium.xy * scales_1.w + fine.xy * scales_2.w) * blend;
    let stretch = large.z + medium.z + fine.z;
    // Foam takes no part in the Gerstner/spectral crossfade. The analytic waves
    // produce none at all, so scaling it by the blend would only mean that
    // dialling back the spectrum quietly erases whitecaps that did form.
    let foam = large.a + medium.a + fine.a;
    return vec4<f32>(grad, stretch, foam);
}

struct WaveSample {
    displacement: vec3<f32>,
    normal: vec3<f32>,
    velocity: vec3<f32>,
}

fn safe_dir(v: vec2<f32>) -> vec2<f32> {
    let length_squared = dot(v, v);
    return select(vec2<f32>(1.0, 0.0), v * inverseSqrt(length_squared), length_squared > 1e-8);
}

fn rotate2(p: vec2<f32>, angle: f32) -> vec2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}

struct WakeSample {
    slope: vec2<f32>,
    foam: f32,
}

// Compact Kelvin-wake approximation: the 19.47 degree divergent arms carry
// most of the white water, with a narrower turbulent prop wash on the centre
// line. It is driven by the same CPU vessel position/direction as buoyancy.
fn evaluate_wake(p: vec2<f32>) -> WakeSample {
    let strength = material.wake_params.y;
    if strength <= 0.0001 {
        return WakeSample(vec2<f32>(0.0), 0.0);
    }
    let direction = safe_dir(material.wake_origin_direction.zw);
    let side = vec2<f32>(-direction.y, direction.x);
    let delta = p - material.wake_origin_direction.xy;
    let behind = max(-dot(delta, direction), 0.0);
    let lateral = dot(delta, side);
    let length_limit = max(material.wake_params.z, 8.0);
    let half_width = max(material.wake_params.w, 2.0) + behind * 0.354;
    let longitudinal = smoothstep(0.0, 3.0, behind)
        * (1.0 - smoothstep(length_limit * 0.72, length_limit, behind));
    let cone = 1.0 - smoothstep(half_width * 0.72, half_width, abs(lateral));
    let arm_distance = abs(abs(lateral) - behind * 0.354);
    let arms = 1.0 - smoothstep(0.35, 1.85, arm_distance);
    let wash = exp(-abs(lateral) * 0.42) * exp(-behind * 0.028);
    let phase = sin(behind * 1.05 + abs(lateral) * 1.75 - frame.current_time * 5.2);
    let energy = longitudinal * cone * strength * clamp(material.wake_params.x / 3.0, 0.2, 1.6);
    let slope = (direction * phase * (arms * 0.18 + wash * 0.08)
        + side * sign(lateral) * arms * 0.12) * energy;
    let foam = clamp(energy * (arms * 1.15 + wash * 0.72), 0.0, 1.0);
    return WakeSample(slope, foam);
}

fn evaluate_waves(p: vec2<f32>, time: f32, shore: f32) -> WaveSample {
    let a = safe_dir(material.wave_dir_a);
    let b = safe_dir(material.wave_dir_b);
    let dirs = array<vec2<f32>, 4>(
        a,
        b,
        safe_dir(a + vec2<f32>(-b.y, b.x) * 0.35),
        safe_dir(b - vec2<f32>(-a.y, a.x) * 0.25),
    );
    let wavelengths = array<f32, 4>(
        max(material.wave_params.x, 0.5),
        max(material.wave_params.y, 0.5),
        max(material.wave_params.x, 0.5) * 0.50,
        max(material.wave_params.y, 0.5) * 0.70,
    );
    let weights = array<f32, 4>(0.55, 0.25, 0.13, 0.07);
    let total_amplitude = material.surface_params.z * shore;
    let speed = material.wave_params.z;
    let steepness = clamp(material.wave_params.w, 0.0, 0.95);
    var displacement = vec3<f32>(0.0);
    var dx = vec3<f32>(1.0, 0.0, 0.0);
    var dz = vec3<f32>(0.0, 0.0, 1.0);
    var velocity = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i = i + 1u) {
        let dir = dirs[i];
        let amplitude = total_amplitude * weights[i];
        let k = TAU / wavelengths[i];
        let omega = sqrt(9.81 * k) * speed;
        let phase = k * dot(dir, p) + omega * time;
        let s = sin(phase);
        let c = cos(phase);
        displacement += vec3<f32>(
            steepness * amplitude * dir.x * c,
            amplitude * s,
            steepness * amplitude * dir.y * c,
        );
        dx += vec3<f32>(
            -steepness * amplitude * k * dir.x * dir.x * s,
            amplitude * k * dir.x * c,
            -steepness * amplitude * k * dir.x * dir.y * s,
        );
        dz += vec3<f32>(
            -steepness * amplitude * k * dir.x * dir.y * s,
            amplitude * k * dir.y * c,
            -steepness * amplitude * k * dir.y * dir.y * s,
        );
        velocity += vec3<f32>(
            -steepness * amplitude * dir.x * omega * s,
            amplitude * omega * c,
            -steepness * amplitude * dir.y * omega * s,
        );
    }
    return WaveSample(displacement, normalize(cross(dz, dx)), velocity);
}

fn get_cascade_index(view_depth: f32) -> u32 {
    if view_depth < light.cascade_splits.x { return 0u; }
    if view_depth < light.cascade_splits.y { return 1u; }
    if view_depth < light.cascade_splits.z { return 2u; }
    return 3u;
}

fn atlas_uv(cascade: u32, uv: vec2<f32>) -> vec2<f32> {
    let offsets = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0), vec2<f32>(0.5, 0.0),
        vec2<f32>(0.0, 0.5), vec2<f32>(0.5, 0.5),
    );
    return uv * 0.5 + offsets[cascade];
}

fn sample_shadow(world_pos: vec3<f32>, view_depth: f32) -> f32 {
    let cascade = get_cascade_index(view_depth);
    let clip = light.view_proj[cascade] * vec4<f32>(world_pos, 1.0);
    let ndc = clip.xyz / clip.w;
    let level_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(level_uv < vec2<f32>(0.0)) || any(level_uv > vec2<f32>(1.0)) || ndc.z > 1.0 {
        return 1.0;
    }

    if virtual_shadow.budget.z != 0u {
        let side = virtual_shadow.geometry.x;
        let page_texels = virtual_shadow.geometry.y;
        let atlas_texels = virtual_shadow.geometry.z;
        if side > 0u && page_texels > 0u && atlas_texels > 0u {
            let page = min(vec2<u32>(level_uv * f32(side)), vec2<u32>(side - 1u));
            let table_index = cascade * side * side + page.y * side + page.x;
            let physical = virtual_shadow_pages[table_index];
            if physical != 0xffffffffu {
                let physical_side = atlas_texels / page_texels;
                let tile = vec2<u32>(physical % physical_side, physical / physical_side);
                let half_texel = 0.5 / f32(page_texels);
                let local = clamp(
                    fract(level_uv * f32(side)),
                    vec2<f32>(half_texel),
                    vec2<f32>(1.0 - half_texel),
                );
                let virtual_uv = (vec2<f32>(tile) + local) / f32(physical_side);
                return textureSampleCompare(
                    virtual_shadow_atlas, virtual_shadow_sampler, virtual_uv, ndc.z - 0.0002,
                );
            }
            if virtual_shadow.budget.w == 0u {
                return 1.0;
            }
        }
    }

    let uv = atlas_uv(cascade, level_uv);
    let texel = 1.0 / light.shadow_map_size;
    var result = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            result += textureSampleCompare(
                shadow_atlas, shadow_sampler,
                uv + vec2<f32>(f32(x), f32(y)) * texel, ndc.z,
            );
        }
    }
    return result / 9.0;
}

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    // Camera-relative, then moved out: the absolute inverse snaps to 2^-6 in ndc kilometres from the origin.
    let world = view.inv_view_proj_rel * ndc;
    return world.xyz / world.w + view.camera_pos;
}

fn project_uv(world: vec3<f32>) -> vec3<f32> {
    let clip = frame.current_view_proj * vec4<f32>(world, 1.0);
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

fn view_depth(world: vec3<f32>) -> f32 {
    return -(view.view_matrix * vec4<f32>(world, 1.0)).z;
}

fn edge_confidence(uv: vec2<f32>) -> f32 {
    let edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    return smoothstep(0.0, 0.08, edge);
}

// Portable SSR tier: bounded linear world-space march with depth validation.
// Hidden/off-screen regions intentionally return zero confidence and fall back
// to the prefiltered environment rather than leaving reflection holes.
fn trace_ssr(origin: vec3<f32>, direction: vec3<f32>) -> vec4<f32> {
    var distance_along = 0.35;
    for (var i = 0u; i < 28u; i = i + 1u) {
        distance_along += mix(0.35, 2.5, f32(i) / 27.0);
        let ray_point = origin + direction * distance_along;
        let projected = project_uv(ray_point);
        if projected.z <= 0.0 || projected.z >= 1.0
            || any(projected.xy <= vec2<f32>(0.0)) || any(projected.xy >= vec2<f32>(1.0)) {
            break;
        }
        let dimensions = textureDimensions(depth_texture);
        let coord = body_texel(projected.xy, dimensions);
        let scene_depth = textureLoad(depth_texture, coord, 0);
        // Not the sky (reversed-Z's cleared 0, Sunscar, 6 Nov 2026).
        if scene_depth > 0.0 {
            let scene_world = reconstruct_world(projected.xy, scene_depth);
            let delta = view_depth(ray_point) - view_depth(scene_world);
            let thickness = 0.12 + distance_along * 0.012;
            if delta >= 0.0 && delta < thickness {
                let confidence = edge_confidence(projected.xy)
                    * (1.0 - f32(i) / 28.0);
                let color = textureSampleLevel(scene_color, sampler_linear, projected.xy, 0.0).rgb;
                return vec4<f32>(color, confidence);
            }
        }
    }
    return vec4<f32>(0.0);
}

fn fresnel_schlick(cosine: f32) -> vec3<f32> {
    return F0_WATER + (vec3<f32>(1.0) - F0_WATER) * pow(1.0 - cosine, 5.0);
}

// ── Reference ocean BRDF ──────────────────────────────────────────────────
//
// A rough sea does not behave like the smooth dielectric a plain Schlick term
// describes: at grazing angles the microfacets shadow each other long before
// the surface can act as a mirror. The GodotOceanWaves reference folds that
// into a roughness-dependent Fresnel whose grazing value stays below a tenth
// rather than reaching one, which is what keeps the horizon reading as water
// instead of chrome. The exponent and denominator are an empirical fit.

fn ocean_fresnel(cosine: f32, roughness: f32) -> f32 {
    let exponent = 5.0 * exp(-2.69 * roughness);
    let falloff = pow(1.0 - cosine, exponent) / (1.0 + 22.7 * pow(roughness, 1.5));
    return mix(falloff, 1.0, F0_WATER.x);
}

/// Fresnel for the environment reflection, which is a different quantity from
/// the one above despite sharing a name.
///
/// `ocean_fresnel` deliberately stays below a tenth so a rough sea does not
/// mirror the sun at grazing angles. Applying that same curve to the sky
/// reflection is what makes water read as wet stone: almost all of the colour a
/// viewer calls "sea" is reflected sky, and it has to climb towards a mirror
/// near the horizon. Roughness caps how far it gets, so foam still scatters
/// instead of reflecting.
fn environment_fresnel(cosine: f32, roughness: f32) -> f32 {
    let grazing = max(1.0 - roughness, F0_WATER.x);
    return F0_WATER.x + (grazing - F0_WATER.x) * pow(1.0 - cosine, 5.0);
}

/// Smith height-correlated masking, in the approximate form the reference uses.
/// `alpha` is taken as the roughness directly rather than its square.
fn smith_masking_shadowing(cos_theta: f32, alpha: f32) -> f32 {
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 1e-6));
    let a = cos_theta / max(alpha * sin_theta, 1e-6);
    let a_squared = a * a;
    if a >= 1.6 {
        return 0.0;
    }
    return (1.0 - 1.259 * a + 0.396 * a_squared) / (3.535 * a + 2.181 * a_squared);
}

fn ggx_distribution(cos_theta: f32, alpha: f32) -> f32 {
    let alpha_squared = alpha * alpha;
    let d = 1.0 + (alpha_squared - 1.0) * cos_theta * cos_theta;
    return alpha_squared / max(PI * d * d, 1e-8);
}

/// Direct sun or moon highlight under the reference model. The `+ 0.1` in the
/// denominator is the reference's own guard against the grazing singularity.
fn ocean_specular(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    roughness: f32,
    fresnel: f32,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 2e-5);
    let ndotv = max(dot(n, v), 2e-5);
    if dot(n, l) <= 0.0 {
        return vec3<f32>(0.0);
    }
    let halfway = normalize(l + v);
    let light_mask = smith_masking_shadowing(ndotv, roughness);
    let view_mask = smith_masking_shadowing(ndotl, roughness);
    let distribution = ggx_distribution(dot(n, halfway), roughness);
    let geometry = 1.0 / (1.0 + light_mask + view_mask);
    return radiance * fresnel * distribution * geometry / (4.0 * ndotv + 0.1);
}

fn hg_phase(g: f32, cos_theta: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5));
}

fn direct_specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>, roughness: f32) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    if ndotl <= 0.0 { return vec3<f32>(0.0); }
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let widened = clamp(alpha + light.sun_angular_radius * 0.5, alpha, 1.0);
    let widened2 = widened * widened;
    let denominator = ndoth * ndoth * (widened2 - 1.0) + 1.0;
    let d = widened2 / max(PI * denominator * denominator, 1e-6);
    let k = alpha * 0.5;
    let gv = ndotv / (ndotv * (1.0 - k) + k);
    let gl = ndotl / (ndotl * (1.0 - k) + k);
    let f = fresnel_schlick(vdoth);
    let energy = alpha2 / max(widened2, 1e-8);
    return d * gv * gl * f * radiance * ndotl * energy / max(4.0 * ndotv * ndotl, 1e-4);
}

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) instance_index: u32,
}

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) screen_velocity: vec2<f32>,
    @location(3) wave_height: f32,
    /// The mesh's own normal: falling water's carrier (fall_surface), or a level body's boil in x.
    @location(4) fall: vec3<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let instance = instances[input.instance_index];
    let depth = depth_at(input.uv);
    let shore = smoothstep(0.25, 2.0, depth);
    let p = local_coord(input.uv);
    let current_wave = evaluate_waves(p, frame.current_time, shore);
    let previous_wave = evaluate_waves(p, frame.previous_time, shore);
    let level = select(1.0, 0.0, input.normal.y < -0.5);
    let spectrum_wave = spectral_displacement(p, shore) * level;
    let base_world = (instance.model * vec4<f32>(input.position, 1.0)).xyz;
    let current_world = base_world + (instance.model
        * vec4<f32>(current_wave.displacement * level + spectrum_wave, 0.0)).xyz;
    // Spectral displacement history remains visual-only in this tier; reusing
    // the current sample avoids inventing a false whole-wave motion vector.
    let previous_world = base_world + (instance.model
        * vec4<f32>(previous_wave.displacement * level + spectrum_wave, 0.0)).xyz;
    let current_clip = frame.current_view_proj * vec4<f32>(current_world, 1.0);
    let previous_clip = frame.previous_view_proj * vec4<f32>(previous_world, 1.0);
    let current_ndc = current_clip.xy / current_clip.w;
    let previous_ndc = previous_clip.xy / previous_clip.w;
    var output: VertexOutput;
    output.world_position = current_world;
    output.uv = input.uv;
    output.fall = input.normal;
    // IV-K3: Pass wave height to fragment for SSS calculation.
    output.wave_height = (current_wave.displacement + spectrum_wave).y;
    output.screen_velocity = select(
        vec2<f32>(0.0),
        (previous_ndc - current_ndc) * vec2<f32>(0.5, -0.5),
        frame.history_valid > 0.5 && previous_clip.w > 0.0,
    );
    output.clip_pos = view.view_proj * vec4<f32>(current_world, 1.0);
    return output;
}

struct ShadeOutput {
    @location(0) color: vec4<f32>,
}

struct PrepassOutput {
    @location(0) surface: vec4<f32>,
    @location(1) velocity: vec2<f32>,
    @location(2) roughness: f32,
}

fn guide_normal_toward(encoded: vec2<f32>, toward: vec3<f32>) -> vec3<f32> {
    let xz = encoded * 2.0 - 1.0;
    let y = sqrt(max(1.0 - dot(xz, xz), 0.0));
    let above = normalize(vec3<f32>(xz.x, y, xz.y));
    let below = normalize(vec3<f32>(xz.x, -y, xz.y));
    return select(below, above, dot(above, toward) >= dot(below, toward));
}

/// The layer that holds the light falling on the water (`water_reflection.wgsl` `light_on_water`).
const LIGHT_LAYER: i32 = 5;

fn upsample_rt(
    uv: vec2<f32>,
    coverage: f32,
    current_normal: vec3<f32>,
    current_depth: f32,
    layer: i32,
) -> vec4<f32> {
    let idims = vec2<i32>(textureDimensions(reflection_tex));
    let dims = vec2<f32>(idims);
    if dims.x < 1.5 {
        return vec4<f32>(0.0);
    }
    let pixel = uv * dims - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pixel));
    let frac = fract(pixel);
    var acc = vec4<f32>(0.0);
    var weight = 0.0;
    for (var y = 0; y <= 1; y = y + 1) {
        for (var x = 0; x <= 1; x = x + 1) {
            let coord = clamp(base + vec2<i32>(x, y), vec2<i32>(0), idims - vec2<i32>(1));
            let tap = textureLoad(reflection_tex, coord, layer, 0);
            // Layer 2 is authored by the same half-resolution invocation as
            // the radiance tap. Reject neighbours from another water surface
            // or depth edge instead of bilinearly leaking a dark/bright hit
            // across the shoreline.
            let guide = textureLoad(reflection_tex, coord, 2, 0);
            let guide_normal = guide_normal_toward(guide.rg, current_normal);
            let depth_scale = max(current_depth * 0.025, 0.2);
            let depth_weight = exp(-abs(guide.b - current_depth) / depth_scale);
            let normal_weight = pow(max(dot(guide_normal, current_normal), 0.0), 16.0);
            let bilinear = select(frac.x, 1.0 - frac.x, x == 0) * select(frac.y, 1.0 - frac.y, y == 0);
            // The light's alpha is the sun's share, 1 to 2, not a confidence; 0 there is a tap without water.
            let worth = select(max(tap.a, 0.01), step(0.99, tap.a), layer == LIGHT_LAYER);
            let w = bilinear * depth_weight * normal_weight * worth * coverage;
            acc += tap * w;
            weight += w;
        }
    }
    if weight < 1e-5 {
        return vec4<f32>(0.0);
    }
    return acc / weight;
}

/// Metres of depth difference over which the surface fades into whatever it
/// meets. Roughly a wave's own height: long enough to hide the intersection,
/// short enough that open water is unaffected.
const SHORE_SOFT_METRES: f32 = 0.9;

/// Fade the surface out where it meets opaque geometry.
///
/// **This is what the jagged waterline was.** Coverage deliberately extends the
/// surface 1.5 m *under* the terrain and lets the depth test own the visible
/// intersection, so the shoreline you see is not the SDF contour at all — it is
/// the terrain's rasterised silhouette against a flat plane, and a binary depth
/// test against LOD-reduced terrain gives that silhouette hard, axis-aligned
/// steps. Neither a finer water mesh nor a better shore SDF can touch it,
/// because neither is what draws that edge.
///
/// The standard remedy, and the one every engine applies where transparent
/// geometry meets opaque: fade alpha with the depth difference instead of
/// cutting at it. The step is still there in the depth buffer; it stops being
/// visible because nothing changes abruptly across it.
fn soft_edge(clip_pos: vec4<f32>, world_position: vec3<f32>) -> f32 {
    return clamp(metres_before(clip_pos, world_position) / SHORE_SOFT_METRES, 0.0, 1.0);
}

/// How far this surface stands before what is solid behind it, along the view.
fn metres_before(clip_pos: vec4<f32>, world_position: vec3<f32>) -> f32 {
    let dimensions = textureDimensions(depth_texture);
    let coord = clamp(
        vec2<i32>(clip_pos.xy),
        vec2<i32>(0),
        vec2<i32>(dimensions) - vec2<i32>(1),
    );
    let scene = textureLoad(depth_texture, coord, 0);
    // Nothing behind this pixel: open water against the sky needs no fade, and
    // reconstructing a world position from a cleared depth (reversed-Z's 0) would be nonsense.
    if scene <= 0.0 {
        return 1000.0;
    }
    let uv = (vec2<f32>(coord) + vec2<f32>(0.5)) / vec2<f32>(dimensions);
    return view_depth(reconstruct_world(uv, scene)) - view_depth(world_position);
}

// ── Falling water (the lead, 1 Jan 2027) ─────────────────────────────────────────────────────────────────────────
//
// A level body's shading takes its normal from the waves, so a hanging sheet mirrored the sky: a flat grey curtain. A mesh
// now says that its water falls by its normals, which level water does not read:
//   x = 4 * code + across (-1..1 from edge to edge), code = the sheet's number (0..14, 15 = mist) + 16 * its half width at
//       the lip in quarter metres
//   y = -(1 + metres fallen)   (mist: tenths of its height above the foot)
//   z = seconds since this water left the lip
// What falls keeps its shape while it falls: the picture is drawn in "when did this parcel leave the lip" (z - now), so a
// lump that is a hand long at the lip is metres long at the foot, as in the real thing, and it speeds up by itself.

/// The sheet's own two directions from the screen's steps: along its edge (column 0) and the side away from the cliff (1).
/// Taken from the eye instead, neighbouring triangles of the lip, seen edge-on from below, mirrored sky and ground by turns.
fn fall_frame(across_screen: vec3<f32>, down_screen: vec3<f32>, fall_x: vec3<f32>, fall_y: vec3<f32>) -> mat2x3<f32> {
    let turn = select(-1.0, 1.0, fall_x.x * fall_y.z - fall_y.x * fall_x.z >= 0.0);
    return mat2x3<f32>(turn * (across_screen * fall_y.z - down_screen * fall_x.z), turn * cross(across_screen, down_screen));
}

/// Value noise that fades to its mean where a cell is finer than a pixel.
fn fall_grain(across: f32, phase: f32, per_metre: f32, per_second: f32, seed: f32, pixel: f32) -> f32 {
    return mix(shore_noise(vec2<f32>(across * per_metre + seed * 7.31, phase * per_second + seed * 3.17)), 0.5,
        smoothstep(0.35, 1.0, pixel * per_metre));
}

/// Lumps of water torn loose at the lip: a bright head that runs ahead and a tail left above it; `frayed` tears its outline.
fn fall_comets(across: f32, phase: f32, wide: f32, rate: f32, seed: f32, frayed: f32) -> f32 {
    let c = across / wide;
    var most = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        let column = floor(c) + f32(j);
        let h = shore_hash(vec2<i32>(i32(column), i32(seed) * 57 + 11));
        let aside = c - column - 0.5 - (h.x - 0.5) * 0.7 + frayed * 0.45;
        let run = phase * rate * (0.75 + 0.5 * h.y) + h.x * 19.0 + 1.7 * aside * aside + frayed * 0.55;
        let size = shore_hash(vec2<i32>(i32(column) * 31 + i32(seed), i32(floor(run)))).x;
        let tail = fract(run);
        most = max(most, tail * tail * (1.0 - smoothstep(0.80, 1.0, tail)) * 1.45 * exp(-2.6 * aside * aside) * (0.35 + 0.65 * size));
    }
    return most;
}

/// How much water stands at a point of a sheet, about 0..1.
fn fall_density(across: f32, seconds: f32, fallen: f32, now: f32, sheet: f32, pixel: f32) -> f32 {
    let phase = seconds - now;
    let sway = (shore_noise(vec2<f32>(across * 0.55 + sheet * 5.1, phase * 1.4)) - 0.5) * 1.1 * smoothstep(1.0, 14.0, fallen);
    let a = across + sway;
    let strand = shore_noise(vec2<f32>(a * 0.62 + sheet * 11.3, seconds * 0.35 - now * 0.11 + sheet * 3.7));
    let braid = shore_noise(vec2<f32>(a * 1.9 + sheet * 4.9, seconds * 0.6 - now * 0.23 + sheet * 1.9));
    let coarse = fall_grain(a, phase, 2.7, 4.3, sheet + 1.0, pixel);
    let fine = fall_grain(a, phase, 7.5, 11.0, sheet + 2.0, pixel);
    let drops = fall_grain(a, phase, 23.0, 31.0, sheet + 3.0, pixel);
    // Denser water comes over the lip in surges, which fall as broad arrowheads.
    let surge = shore_noise(vec2<f32>(a * 0.24 + sheet * 3.1, phase * 1.1 + abs(a) * 0.10)) - 0.5;
    return 0.30 * strand + 0.13 * braid + 0.24 * surge
        + 0.26 * fall_comets(a, phase, 0.85, 1.7, sheet, coarse + fine - 1.0)
        + 0.15 * coarse + 0.16 * fine + 0.13 * drops;
}

/// Bubbles lying side by side: 1 on a bubble, 0 between them; each has its own size. Mean about 0.7.
fn fall_bubbles(p: vec2<f32>) -> f32 {
    let cell = vec2<i32>(floor(p));
    var nearest = 9.0;
    for (var k = 0; k < 9; k = k + 1) {
        let at = cell + vec2<i32>(k % 3, k / 3) - vec2<i32>(1);
        let h = shore_hash(at);
        nearest = min(nearest, distance(vec2<f32>(at) + h, p) / (0.55 + 0.9 * fract(h.x * 7.13 + h.y * 3.71)));
    }
    return 1.0 - smoothstep(0.25, 0.85, nearest);
}

/// The fine foam of running water, bubbles of 2 to 10 cm that go with it (`parcel`), drawn long by its speed; 0..1. An
/// octave finer than a pixel is its mean. It goes 4 cm between two frames at 60: the finest is longer than that, or it
/// would flicker in place instead of running.
fn fall_foam(across: f32, parcel: f32, pixel: f32) -> f32 {
    let octave = vec3<f32>(14.0, 31.0, 64.0);               // bubbles a metre
    let seen = vec3<f32>(1.0) - smoothstep(vec3<f32>(0.35), vec3<f32>(1.0), pixel * octave);
    let along = parcel * 2.6 * vec3<f32>(0.55, 0.42, 0.26) * octave;
    let slow = shore_noise(vec2<f32>(across * 3.1 + 4.0, parcel * 6.0)) - 0.5;
    var fine = vec3<f32>(0.7);
    fine.x = fall_bubbles(vec2<f32>(across * octave.x + slow, along.x));
    if seen.y > 0.0 {
        fine.y = fall_bubbles(vec2<f32>(across * octave.y + 3.0 * slow, along.y + 9.0));
    }
    if seen.z > 0.0 {
        fine.z = fall_bubbles(vec2<f32>(across * octave.z, along.z + 5.0));
    }
    return dot(mix(vec3<f32>(0.7), fine, seen), vec3<f32>(0.30, 0.38, 0.32));
}

/// The white water where a fall strikes a pool: cells that well up and are carried off, 0..1. `strength` comes with the mesh.
fn fall_boil(ground: vec2<f32>, strength: f32) -> f32 {
    if strength < 0.01 {
        return 0.0;
    }
    let now = frame.current_time % 600.0;
    let a = shore_noise(ground * 0.8 + vec2<f32>(now * 0.9, -now * 0.6));
    let b = shore_noise(ground * 2.3 + vec2<f32>(-now * 1.1, now * 1.7));
    let c = shore_noise(ground * 6.1 + vec2<f32>(now * 2.3, now * 1.9));
    return smoothstep(0.35, 0.85, strength * 1.25 + (0.5 * a + 0.3 * b + 0.2 * c - 0.5) * 0.9);
}

fn fall_surface(input: VertexOutput, pixel: f32, axes: mat2x3<f32>) -> vec4<f32> {
    let code = round(input.fall.x * 0.25);
    let u = input.fall.x - code * 4.0;
    let sheet = code - 16.0 * floor(code / 16.0);
    let across = u * floor(code / 16.0) * 0.25;
    let fallen = -input.fall.y - 1.0;
    let seconds = input.fall.z;
    let now = frame.current_time % 600.0;
    let depth = view_depth(input.world_position);
    let v = normalize(view.camera_pos - input.world_position);
    let screen_uv = input.clip_pos.xy / vec2<f32>(textureDimensions(depth_texture));
    let soft = soft_edge(input.clip_pos, input.world_position);

    let shadow = sample_shadow(input.world_position, depth)
        * cloud_sun(cloud_shadow_tex, volumetric_sampler, cloud_shadow_params, input.world_position);
    let sun_l = normalize(light.direction);
    let moon_l = normalize(light.moon_direction);
    let sun = light.color * shadow;
    let moon = vec3<f32>(max(light.moon_intensity, 0.0));

    let flat_normal = normalize(axes[1]);
    let sky = (textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), ENV_MAX_MIP).rgb * 0.55
        + textureSampleLevel(env_cube, env_sampler, normalize(flat_normal + vec3<f32>(0.0, 0.45, 0.0)), ENV_MAX_MIP).rgb * 0.45)
        * light.ibl_intensity;
    let white = vec3<f32>(0.86, 0.90, 0.92);

    if sheet > 14.5 {
        // Mist: soft billows that leave the foot upwards and outwards.
        let n = 0.5 * shore_noise(vec2<f32>(across * 0.30 + seconds, fallen * 0.34 - now * 0.34))
            + 0.3 * shore_noise(vec2<f32>(across * 0.85 + seconds * 3.0 - now * 0.15, fallen * 0.95 - now * 0.75))
            + 0.2 * shore_noise(vec2<f32>(across * 2.3 - seconds, fallen * 2.6 - now * 1.6));
        let body = (1.0 - u * u) * (1.0 - u * u) * (1.0 - smoothstep(1.5, 9.5, fallen)) * smoothstep(0.0, 0.6, fallen + 0.2)
            * smoothstep(0.10, 0.80, abs(dot(flat_normal, v)));
        let near_eye = smoothstep(0.5, 5.0, depth);
        let lit = white * (sky + (sun * (0.30 + 2.2 * hg_phase(0.45, dot(-v, sun_l))) + moon * 0.35) / PI);
        return vec4<f32>(min(apply_volumetric_fog(lit, input.world_position, screen_uv), vec3<f32>(60000.0)),
            clamp(0.55 * body * smoothstep(0.20, 0.78, n + 0.20 * body), 0.0, 1.0) * soft * near_eye);
    }

    let parcel = seconds - now;
    let bent = across + 0.26 * sin(parcel * 2.3 + across * 1.7 + sheet) + 0.11 * sin(parcel * 5.9 - across * 3.1);
    // Near by, white water is foam: without its bubbles the white of a brook read as smooth swooshes of paint.
    let close = 1.0 - smoothstep(0.45, 1.3, pixel * 31.0);
    var fine = 0.7;
    if close > 0.0 {
        fine = fall_foam(bent, parcel, pixel);
    }
    let d = fall_density(across, seconds, fallen, now, sheet, pixel) + (fine - 0.7) * 0.22 * close;
    let step = max(0.14, pixel);
    let aside = fall_density(across + step, seconds, fallen, now, sheet, pixel);
    // Whole at the lip, torn into strands as it falls; the edges tear first and each later sheet is thinner.
    let torn = smoothstep(0.5, 18.0, fallen);
    let ragged = shore_noise(vec2<f32>(seconds * 2.1 - now * 1.5 + sheet * 5.0, sheet * 9.0 + sign(u) * 3.0)) - 0.5;
    let edge = smoothstep(0.50, 1.0, abs(u) + 0.5 * ragged * (0.3 + 0.7 * torn));
    let needed = mix(0.0, 0.385, torn) + 0.022 * sheet + 0.55 * edge;
    let thick = smoothstep(needed, needed + 0.42, d);
    var alpha = smoothstep(needed, needed + mix(0.34, 0.17, torn), d) * (1.0 - smoothstep(0.9, 1.0, abs(u)));

    let side = normalize(axes[0]);
    // Above the lip the brook hurries over its bed: long white streaks run with the water between dark, rippled lanes.
    let before = 1.0 - smoothstep(0.2, 1.6, fallen);
    // `grown` (the mesh says it: 0 where the sheet begins, 1 from 1.6 m before the lip): until then the brook's own
    // surface is the water and this sheet only carries its foam, so no seam crosses the stream.
    let grown = clamp(1.0 + min(fallen, 0.0) * 5.0, 0.0, 1.0);
    let run = 0.55 * shore_noise(vec2<f32>(bent * 2.3 + sheet * 3.0, parcel * 1.7)) + 0.45 * shore_noise(vec2<f32>(bent * 6.7, parcel * 4.3));
    let patches = shore_noise(vec2<f32>(across * 0.55 + 7.0, parcel * 0.8 + sheet));
    let amount = run + 0.34 * (patches - 0.5);
    let body = smoothstep(0.44, 0.80, amount);
    let foamed = smoothstep(0.66 - 0.62 * body, 0.90 - 0.50 * body, fine + 0.30 * body) * smoothstep(0.38, 0.52, amount);
    let white_run = before * mix(smoothstep(0.50, 0.74, amount), foamed, close) * smoothstep(0.0, 0.3, grown) * mix(0.55, 1.0, grown);
    // The first metres are still clear water: dark and glassy, white only where it is already torn.
    let clear = (1.0 - smoothstep(0.3, 3.4, fallen + 4.0 * (d - 0.42) * smoothstep(0.0, 2.0, fallen))) * (1.0 - 0.7 * edge) * (1.0 - 0.85 * white_run);
    let n = normalize(flat_normal + vec3<f32>(0.0, 0.22, 0.0) - side * clamp((aside - d) / step * 0.45, -0.8, 0.8) * (1.0 - 0.85 * clear) + side * before * (run - 0.5) * 0.7);
    let lit_side = clamp((dot(n, sun_l) + 0.40) / 1.40, 0.0, 1.0);
    let moon_side = clamp((dot(n, moon_l) + 0.40) / 1.40, 0.0, 1.0);
    let through = hg_phase(0.55, dot(-v, sun_l)) * (1.0 - 0.5 * thick);
    let foam = white * mix(0.30, 1.0, smoothstep(0.34, 0.72, max(d, white_run))) * mix(0.72, 1.0, thick) * mix(1.0, min(0.50 + 0.66 * fine, 1.05), close)
        * (sky * 0.85 + (sun * (lit_side + 1.6 * through) + moon * moon_side) / PI);
    let mirrored = textureSampleLevel(env_cube, env_sampler, reflect(-v, n), 1.5).rgb * light.ibl_intensity;
    let glass = mix(vec3<f32>(0.042, 0.082, 0.076), vec3<f32>(0.034, 0.058, 0.056), before) * (sky + sun * lit_side / PI)
        + mirrored * mix(1.0, 0.30, before) * environment_fresnel(max(abs(dot(n, v)), 0.05), 0.15)
        // A brook is one facet a station: at 0.16 a single one that faced the sun right was a square of glitter.
        + direct_specular(n, v, sun_l, sun, mix(0.16, 0.38, before));
    alpha = max(max(alpha, clear * mix(0.66, 0.93, before) * (1.0 - edge)) * smoothstep(0.35, 1.0, grown), white_run * (1.0 - edge));
    // From under it nobody sees a brook: the run-up over the lip showed its underside against the sky, a curl of glass.
    alpha *= 1.0 - (1.0 - smoothstep(0.0, 0.15, fallen)) * (1.0 - smoothstep(-0.03, 0.02, v.y));
    // At the lip water lies on the rock; further down a nose of rock shows through the veil softly, never as a cut edge.
    let against_rock = smoothstep(0.0, mix(0.12, 0.90, torn), metres_before(input.clip_pos, input.world_position));
    return vec4<f32>(min(apply_volumetric_fog(mix(foam, glass, clear * mix(0.75, 1.0, before)), input.world_position, screen_uv), vec3<f32>(60000.0)),
        clamp(alpha, 0.0, 1.0) * against_rock * smoothstep(0.2, 1.2, depth));
}

@fragment
fn fs_main(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> ShadeOutput {
    let across_screen = dpdx(input.world_position);
    let down_screen = dpdy(input.world_position);
    let fall_axes = fall_frame(across_screen, down_screen, dpdx(input.fall), dpdy(input.fall));
    if input.fall.y < -0.5 {
        return ShadeOutput(fall_surface(input, max(length(across_screen), length(down_screen)), fall_axes));
    }
    // Reconstruct a continuous zero contour from the signed shoreline field.
    // A binary filtered mask still exposes its square texel grid at oblique
    // shorelines; the bilinear SDF contour is stable in world space and gets
    // one derivative-scaled antialiasing band on top.
    let sdf_cells = sdf_at(input.uv);
    let cell_metres = (material.bounds.z - material.bounds.x)
        / f32(max(textureDimensions(shore_sdf).x, 1u));
    let signed_shore_distance = sdf_cells * cell_metres;
    let coverage_width = max(fwidth(signed_shore_distance), cell_metres * 0.35);
    // Extend the surface slightly beneath opaque terrain. Terrain depth owns
    // the visible intersection, as in Unreal's dilated WaterInfo mesh and
    // Wicked Engine's broad ocean surface. This closes sub-cell mask/terrain
    // mismatches without allowing water to draw over dry ground.
    let under_terrain_guard = 1.5;
    let coverage = smoothstep(
        -under_terrain_guard - coverage_width,
        -under_terrain_guard + coverage_width,
        signed_shore_distance,
    );
    if coverage <= 0.001 {
        discard;
    }
    let authored_depth = max(depth_at(input.uv), 0.025);
    let shore = smoothstep(0.25, 2.0, authored_depth);
    let water_coord = local_coord(input.uv);
    let wave = evaluate_waves(water_coord, frame.current_time, shore);
    let metres_per_pixel = max(length(dpdx(water_coord)), length(dpdy(water_coord)));
    let spectrum = spectral_gradient(water_coord);
    let wake = evaluate_wake(water_coord);
    let water_view_depth = view_depth(input.world_position);

    // A displaced vertex surface can keep its large silhouette waves, while
    // its sub-pixel slope energy must migrate into roughness. Otherwise the
    // regular Gerstner bands turn into a distant cross-hatch under highlights.
    let shortest_wave = max(min(material.wave_params.x, material.wave_params.y) * 0.70, 0.5);
    let slope_resolve = 1.0 - smoothstep(shortest_wave * 0.035, shortest_wave * 0.18,
        metres_per_pixel);
    let distance_resolve = 1.0 - smoothstep(120.0, 420.0, water_view_depth);
    // Slope decays exponentially towards the horizon instead of being clipped
    // at a fixed range. Far water is not calm — its waves are simply smaller
    // than a pixel, and flattening the normal is what stops them aliasing into
    // a shimmering band.
    let slope_strength = mix(0.05, 1.0, exp(-water_view_depth * 0.011));
    let spectral_slope = spectrum.xy * slope_strength;
    let spectrum_normal = normalize(vec3<f32>(-spectral_slope.x, 1.0, -spectral_slope.y));
    let wake_normal = normalize(vec3<f32>(-wake.slope.x, 1.0, -wake.slope.y));
    let spectral_weight = clamp(material.simulation_params.x, 0.0, 1.0);
    let combined_wave_normal = normalize(mix(
        normalize(mix(wave.normal, spectrum_normal, spectral_weight)),
        wake_normal,
        clamp(material.wake_params.y * 0.55, 0.0, 0.75),
    ));
    let resolved_wave_normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), combined_wave_normal,
        min(slope_resolve, distance_resolve)));

    let texture_time = frame.current_time;
    // Scale-separated, rotated samples prevent the obvious 16-28 m repeating
    // grid visible in the old material. Fine detail fades first with distance.
    let detail_uv_a = rotate2(water_coord, 0.31) * 0.008
        + vec2<f32>(0.004, 0.003) * texture_time;
    let detail_uv_b = rotate2(water_coord, -0.67) * 0.021
        + vec2<f32>(-0.008, 0.010) * texture_time;
    let detail_uv_c = rotate2(water_coord, 1.13) * 0.057
        + vec2<f32>(0.015, -0.011) * texture_time;
    let normal_a = textureSample(tex_normal, sampler_linear, detail_uv_a).xyz * 2.0 - 1.0;
    let normal_b = textureSample(tex_normal, sampler_linear, detail_uv_b).xyz * 2.0 - 1.0;
    let normal_c = textureSample(tex_normal, sampler_linear, detail_uv_c).xyz * 2.0 - 1.0;
    let detail_normal = normalize(normal_a * 0.52 + normal_b * 0.31 + normal_c * 0.17);
    let tangent = normalize(vec3<f32>(resolved_wave_normal.y, -resolved_wave_normal.x, 0.0));
    let bitangent = normalize(cross(resolved_wave_normal, tangent));
    let mapped = normalize(mat3x3<f32>(tangent, bitangent, resolved_wave_normal) * detail_normal);
    // Move sub-pixel wave energy into roughness with distance instead of
    // letting unresolved normals become a white moiré pattern at the horizon.
    let detail_strength = 0.24 * (1.0 - smoothstep(75.0, 360.0, water_view_depth));
    var n = normalize(mix(resolved_wave_normal, mapped, detail_strength));
    let v = normalize(view.camera_pos - input.world_position);
    if dot(n, v) < 0.0 { n = -n; }
    let ndotv = max(dot(n, v), 1e-4);
    let screen_size = vec2<f32>(textureDimensions(depth_texture));
    let screen_uv = input.clip_pos.xy / screen_size;
    let coord = vec2<i32>(input.clip_pos.xy);
    // Reversed-Z: the sky is 0, and a hair above it keeps the point finite.
    let base_depth = textureLoad(depth_texture, coord, 0);
    let base_has_backdrop = base_depth > 0.0;
    let base_world = reconstruct_world(screen_uv, max(base_depth, 1e-7));

    // Refract, then reject samples that are sky, in front of the surface, or
    // reveal foreground. Invalid displacement falls back to the unperturbed UV.
    let refract_offset = n.xz * (0.010 + 0.022 * shore) / (1.0 + water_view_depth * 0.015);
    let candidate_uv = clamp(screen_uv + refract_offset, vec2<f32>(0.0), vec2<f32>(1.0));
    let candidate_coord = body_texel(candidate_uv, textureDimensions(depth_texture));
    let candidate_depth = textureLoad(depth_texture, candidate_coord, 0);
    let candidate_world = reconstruct_world(candidate_uv, max(candidate_depth, 1e-7));
    let candidate_valid = candidate_depth > 0.0
        && view_depth(candidate_world) > water_view_depth + 0.03;
    let refr_uv = select(screen_uv, candidate_uv, candidate_valid);
    var refracted = textureSampleLevel(scene_color, sampler_linear, refr_uv, 0.0).rgb;
    let rt_refr = upsample_rt(screen_uv, coverage, n, water_view_depth, 1);
    refracted = mix(refracted, rt_refr.rgb, rt_refr.a);

    let backdrop_distance = select(authored_depth, distance(input.world_position, base_world), base_has_backdrop);
    let path_length = clamp(min(backdrop_distance, authored_depth / max(abs(dot(n, v)), 0.18)), 0.0, 60.0);
    let clarity_scale = mix(1.8, 0.45, clamp(material.surface_params.x, 0.0, 1.0));
    let sigma_a = max(material.absorption_roughness.rgb * clarity_scale, vec3<f32>(1e-5));
    let sigma_s = max(material.scattering_anisotropy.rgb * clarity_scale, vec3<f32>(0.0));
    let sigma_t = sigma_a + sigma_s;
    let transmittance = exp(-sigma_t * path_length);

    let sun_l = normalize(light.direction);
    let moon_l = normalize(light.moon_direction);
    // The light on this water by rays, where they are traced: the cascades hold no hill far off and then say "lit", so a
    // river in a valley's shade shone like paint in full sun (the ford below Monargent, Sunscar, 1 Jan 2027).
    let on_water = upsample_rt(screen_uv, coverage, n, water_view_depth, LIGHT_LAYER);
    let traced_light = on_water.a > 0.99;
    let shadow = select(sample_shadow(input.world_position, water_view_depth), on_water.a - 1.0, traced_light)
        * cloud_sun(cloud_shadow_tex, volumetric_sampler, cloud_shadow_params, input.world_position);
    let phase_g = clamp(material.scattering_anisotropy.a, -0.8, 0.8);
    let sun_scatter = light.color * max(dot(n, sun_l), 0.0) * shadow
        * hg_phase(phase_g, dot(-v, sun_l));
    let moon_color = vec3<f32>(max(light.moon_intensity, 0.0));
    let moon_scatter = moon_color * max(dot(n, moon_l), 0.0)
        * hg_phase(phase_g, dot(-v, moon_l));
    let open_sky = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), ENV_MAX_MIP).rgb
        * light.ibl_intensity;
    let env_up = select(open_sky, on_water.rgb, traced_light);
    // Light that entered the water, scattered off what is suspended in it, and
    // came back out. The single-scattering albedo is far more saturated than
    // the absorption tint, which is exactly why a deep sea reads as blue-green
    // rather than black: absorption says what is *removed*, and this says what
    // comes back. It needs no visible bed, so unlike refraction below it
    // survives into open water — without it the surface goes bland the moment
    // it is too deep to see through.
    let single_scatter = (vec3<f32>(1.0) - transmittance)
        * sigma_s / max(sigma_t, vec3<f32>(1e-5))
        * ((sun_scatter + moon_scatter) / PI + env_up);
    // Turbid water (glacial flour, brine, travertine, iron-red springs): light scatters many times before it comes
    // back out, so the body answers sun and sky as a matte surface does, by its diffuse reflectance, and one
    // scattering's phase function no longer says where the light goes. Without this a milky lake had the sky's
    // share of its colour and a twelfth of the sun's, and lay dark beside sunlit ground. `edge_color.a` is the
    // body's turbidity: 0 keeps the single scattering above, as every body had before.
    let turbidity = clamp(material.edge_color.a, 0.0, 1.0);
    var volume_scatter = single_scatter;
    if turbidity > 0.0 {
        // Forward scattering barely turns light: only (1 - g) of it counts towards turning it round (similarity).
        let turned = sigma_s * (1.0 - phase_g);
        // The diffuse reflectance of a deep scattering medium by its albedo (van de Hulst's fit): with
        // s = sqrt(1 - albedo), 0 at albedo 0 and 1 at albedo 1.
        let s = sqrt(sigma_a / max(sigma_a + turned, vec3<f32>(1e-5)));
        let matte = (vec3<f32>(1.0) - s) * (vec3<f32>(1.0) - 0.139 * s) / (vec3<f32>(1.0) + 1.17 * s);
        let lit = env_up + (light.color * shadow * max(dot(n, sun_l), 0.0)
            + moon_color * max(dot(n, moon_l), 0.0)) / PI;
        volume_scatter = mix(single_scatter, (vec3<f32>(1.0) - transmittance) * matte * lit, turbidity);
    }
    let tint = mix(material.shallow_color.rgb, material.deep_color.rgb,
        smoothstep(0.5, max(material.surface_params.y * 6.0, 2.0), authored_depth));
    var transmitted = refracted * tint * transmittance;

    // Light entering the back of a crest and leaving towards the viewer. The
    // term peaks when looking into the sun through a raised wave, which is what
    // gives a backlit swell its green translucency. It is consumed by the
    // diffuse response below rather than added to the refracted path, so it is
    // not counted twice.
    let sss_modifier = vec3<f32>(0.9, 1.15, 0.85);
    // Both terms describe light that has travelled through the water towards
    // the eye, so both are gated on the viewer facing the sun. The reference
    // leaves the second one ungated, which in a physically scaled pipeline lays
    // a constant blue-green wash over the whole sea and goes badly discoloured
    // under a low sun, where the wash is lit by orange light.
    let into_sun = pow(max(dot(sun_l, -v), 0.0), 4.0);
    let sss_height = max(0.0, input.wave_height + 2.5) * into_sun
        * pow(max(0.5 - 0.5 * dot(sun_l, n), 0.0), 3.0);
    let sss_near = 0.5 * pow(ndotv, 2.0) * into_sun;

    let shore_distance = max(sdf_cells, 0.0) * cell_metres;
    let foam_width = max(material.surface_params.y * 8.0, 6.0);
    let foam_noise = clamp(
        textureSample(tex_orm, sampler_linear, detail_uv_b * 0.63).r * 0.65
        + textureSample(tex_normal, sampler_linear, detail_uv_a * 0.47).x * 0.35,
        0.0,
        1.0,
    );
    let breaker_distance = 1.1 + 0.75 * sin(frame.current_time * 0.72
        + dot(water_coord, vec2<f32>(0.071, 0.043)));
    let breaker = 1.0 - smoothstep(0.45, 2.0, abs(shore_distance - breaker_distance));
    let shore_band = 1.0 - smoothstep(0.0, foam_width, shore_distance);
    // Wicked Engine derives shore foam from the difference between water and
    // opaque scene depth. Combine that actual contact signal with the authored
    // SDF band, so residual one-metre terrain facets blend into foam instead of
    // reading as a geometric cut-out.
    let depth_contact = select(
        0.0,
        // Surf piles foam over a wide band; sheltered water (authored roughness
        // under ~0.16) only rims what it touches.
        1.0 - smoothstep(0.04, mix(0.22, 1.35, smoothstep(0.02, 0.16, material.absorption_roughness.w)),
            backdrop_distance),
        base_has_backdrop,
    );
    // Foam at a shore is water thrown about, so it takes waves: a body's swell under 5 cm scales it away. Without
    // this the contact term whitened every pixel of water shallower than a third of a metre, moving or not, and a
    // shallow river lay white as snow from bank to bank (the Vela Canyon's river, Sunscar, 11 Nov 2026).
    let agitation = saturate(material.surface_params.z / 0.05);
    let shore_foam = max(
        shore_band * clamp(0.28 + breaker * 0.82 + foam_noise * 0.38, 0.0, 1.0),
        depth_contact * (0.62 + foam_noise * 0.28),
    ) * agitation;
    // Whitecap coverage. The 0.75 scale and the distance fade are the
    // reference's: foam is a thin film that stops resolving long before the
    // waves carrying it do, so it has to disappear faster than the geometry.
    let crest_foam = smoothstep(0.0, 1.0, spectrum.a * 0.75)
        * exp(-water_view_depth * 0.0075)
        * smoothstep(0.5, 2.0, authored_depth);
    let boil = fall_boil(input.world_position.xz, input.fall.x);
    let foam_amount = clamp(max(max(max(shore_foam, crest_foam), wake.foam), boil), 0.0, 1.0);
    let wet_band = (1.0 - smoothstep(0.0, max(material.surface_params.y * 2.5, 1.5),
        shore_distance)) * (0.35 + foam_amount * 0.65);
    transmitted *= 1.0 - wet_band * 0.16;

    // Foam is a diffuse dielectric scatterer, not a bright emitter. Its colour
    // is a warm off-white well below unity so lit whitecaps land in range
    // rather than clipping the moment the sun hits them.
    let foam_color = mix(vec3<f32>(0.502, 0.412, 0.355), vec3<f32>(0.80, 0.84, 0.86), smoothstep(0.0, 0.3, input.fall.x));

    let roughness_map = 0.5 * (
        textureSample(tex_orm, sampler_linear, detail_uv_a).g
        + textureSample(tex_orm, sampler_linear, detail_uv_b).g * 0.65
        + textureSample(tex_orm, sampler_linear, detail_uv_c).g * 0.35) / 1.5;
    let unresolved_energy = 1.0 - min(slope_resolve, distance_resolve);
    let distance_roughness = unresolved_energy * 0.28;

    // Fresnel is evaluated against the authored base roughness, then roughness
    // itself responds to foam. Doing it in this order matches the reference and
    // keeps the two from chasing each other.
    let base_roughness = clamp(material.absorption_roughness.w, 0.04, 1.0);
    var fresnel_scalar = ocean_fresnel(ndotv, base_roughness);
    // A back-facing water fragment means one of two very different things. Seen
    // from below the surface it is the underside, and past the critical angle
    // it becomes a perfect mirror — the Snell window. Seen from above it is
    // just a wave that choppiness has folded over, and treating that as a
    // mirror turns the fold into a white shard of reflected sky. Only the
    // camera's own position tells the two apart.
    let viewed_from_below = view.camera_pos.y < input.world_position.y;
    if !front_facing && viewed_from_below {
        let eta = 1.333;
        let sin_transmitted_sq = eta * eta * (1.0 - ndotv * ndotv);
        fresnel_scalar = mix(fresnel_scalar, 1.0,
            smoothstep(0.96, 1.02, sin_transmitted_sq));
    }
    // Two different quantities share the name "roughness" here. The authored
    // one above characterises the microfacet distribution and stays fixed. This
    // one only decides how blurred the reflection is, and foam pushes it up
    // because a whitecap scatters the sky rather than mirroring it.
    // Open water keeps the 0.4 floor that hides unresolved chop. A sheltered
    // canal or pond (authored roughness under ~0.16) is calm enough to mirror
    // what stands beside it, so its floor falls with the authored roughness.
    let calm_floor = mix(0.08, 0.4, smoothstep(0.02, 0.16, base_roughness));
    let reflection_roughness = clamp(
        (1.0 - fresnel_scalar) * foam_amount + calm_floor
            + roughness_map * 0.08 + distance_roughness,
        0.04,
        1.0,
    );

    let reflection_dir = reflect(-v, n);
    let environment = textureSampleLevel(env_cube, env_sampler, reflection_dir,
        reflection_roughness * ENV_MAX_MIP).rgb * light.ibl_intensity;
    let ssr = trace_ssr(input.world_position + n * 0.05, reflection_dir);
    let ssr_weight = ssr.a * clamp(material.surface_params.w, 0.0, 1.0);
    let rt = upsample_rt(screen_uv, coverage, n, water_view_depth, 0);
    let rt_strength = clamp(material.volume_params.z, 0.0, 1.0);
    // SSR owns the near field where it is confident. The traced ray fills the
    // rest; the environment cube is the miss. `rt.a` is hit confidence.
    let traced = mix(environment, rt.rgb, rt.a * rt_strength);
    var reflected = mix(traced, ssr.rgb, ssr_weight);

    let debug_mode = material.volume_params.w;
    if debug_mode > 0.5 && debug_mode < 1.5 {
        // VV-A: SSR hit (green), miss (red), brightness is confidence.
        let hit = vec3<f32>(0.08, 0.85, 0.18) * ssr.a;
        let miss = vec3<f32>(0.85, 0.12, 0.10) * (1.0 - ssr.a);
        reflected = hit + miss;
    } else if debug_mode > 1.5 {
        // Source: SSR (blue), RT hit (yellow), environment (magenta).
        let ssr_c = vec3<f32>(0.15, 0.35, 0.95) * ssr_weight;
        let rt_c = vec3<f32>(0.95, 0.82, 0.12) * (1.0 - ssr_weight) * rt.a * rt_strength;
        let env_c = vec3<f32>(0.85, 0.15, 0.75) * (1.0 - ssr_weight) * (1.0 - rt.a * rt_strength);
        reflected = ssr_c + rt_c + env_c;
    }

    // How much of the surface response is reflection rather than everything
    // underneath it. This is the split that decides whether the sea looks like
    // water, so it uses the grazing-mirror curve rather than the suppressed one
    // the direct sun highlight needs.
    let reflectance = environment_fresnel(ndotv, reflection_roughness);
    let submerged = 1.0 - reflectance;

    // Forward scatter through a crest, which only exists when looking towards
    // the sun. Its tint is the water's own, so it belongs with the volume.
    //
    // The reference writes the surrounding diffuse as a bare `0.5 * ndotl`
    // because its light colour is around one. Somnium's sun carries physical
    // intensity, so the same expression would make the sea a mid-grey diffuse
    // reflector and wash it out. Everything here is weighted by an actual
    // albedo and normalised by pi, the convention the rest of the engine's
    // direct lighting already uses.
    let sun_mask = smith_masking_shadowing(max(dot(n, v), 2e-5), base_roughness);
    let scatter_albedo = material.shallow_color.rgb * sss_modifier;
    let crest_glow = scatter_albedo * (sss_height + sss_near) / (1.0 + sun_mask)
        * light.color * shadow / PI;

    // Refraction is the only part that needs the bed to be visible, so it is
    // the only part that fades out with depth. The volume scatter and the crest
    // glow carry open water on their own.
    let shallow_transmission = 1.0 - smoothstep(0.5, 6.0, authored_depth);
    let below_surface = transmitted * shallow_transmission + volume_scatter + crest_glow;

    // Where foam covers the surface it replaces the water body entirely: a
    // whitecap is air and droplets, and nothing below it reaches the eye.
    let sun_ndotl = max(dot(n, sun_l), 0.0);
    let moon_ndotl = max(dot(n, moon_l), 0.0);
    let foam_response = foam_color
        * (env_up + (light.color * shadow * sun_ndotl + moon_color * moon_ndotl) / PI);

    let direct = ocean_specular(n, v, sun_l, light.color * shadow, base_roughness, fresnel_scalar)
        + ocean_specular(n, v, moon_l, moon_color, base_roughness, fresnel_scalar);

    let final_color = mix(below_surface, foam_response, foam_amount) * submerged
        + reflected * reflectance
        + direct;

    if debug_mode > 0.5 {
        return ShadeOutput(vec4<f32>(
            min(reflected, vec3<f32>(60000.0)),
            coverage * soft_edge(input.clip_pos, input.world_position),
        ));
    }

    return ShadeOutput(
        vec4<f32>(
            min(apply_volumetric_fog(final_color, input.world_position, screen_uv), vec3<f32>(60000.0)),
            coverage * soft_edge(input.clip_pos, input.world_position),
        ),
    );
}

@fragment
fn fs_prepass(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> PrepassOutput {
    // Falling water mirrors nothing: it writes no surface for the reflections.
    if input.fall.y < -0.5 {
        discard;
    }
    let sdf_cells = sdf_at(input.uv);
    let cell_metres = (material.bounds.z - material.bounds.x)
        / f32(max(textureDimensions(shore_sdf).x, 1u));
    let signed_shore_distance = sdf_cells * cell_metres;
    let coverage_width = max(fwidth(signed_shore_distance), cell_metres * 0.35);
    let under_terrain_guard = 1.5;
    let coverage = smoothstep(
        -under_terrain_guard - coverage_width,
        -under_terrain_guard + coverage_width,
        signed_shore_distance,
    );
    if coverage <= 0.001 {
        discard;
    }
    let authored_depth = max(depth_at(input.uv), 0.025);
    let shore = smoothstep(0.25, 2.0, authored_depth);
    let water_coord = local_coord(input.uv);
    let wave = evaluate_waves(water_coord, frame.current_time, shore);
    let metres_per_pixel = max(length(dpdx(water_coord)), length(dpdy(water_coord)));
    let spectrum = spectral_gradient(water_coord);
    let wake = evaluate_wake(water_coord);
    let water_view_depth = view_depth(input.world_position);
    let shortest_wave = max(min(material.wave_params.x, material.wave_params.y) * 0.70, 0.5);
    let slope_resolve = 1.0 - smoothstep(shortest_wave * 0.035, shortest_wave * 0.18,
        metres_per_pixel);
    let distance_resolve = 1.0 - smoothstep(120.0, 420.0, water_view_depth);
    let slope_strength = mix(0.05, 1.0, exp(-water_view_depth * 0.011));
    let spectral_slope = spectrum.xy * slope_strength;
    let spectrum_normal = normalize(vec3<f32>(-spectral_slope.x, 1.0, -spectral_slope.y));
    let wake_normal = normalize(vec3<f32>(-wake.slope.x, 1.0, -wake.slope.y));
    let spectral_weight = clamp(material.simulation_params.x, 0.0, 1.0);
    let combined_wave_normal = normalize(mix(
        normalize(mix(wave.normal, spectrum_normal, spectral_weight)),
        wake_normal,
        clamp(material.wake_params.y * 0.55, 0.0, 0.75),
    ));
    let resolved_wave_normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), combined_wave_normal,
        min(slope_resolve, distance_resolve)));
    let texture_time = frame.current_time;
    let detail_uv_a = rotate2(water_coord, 0.31) * 0.008
        + vec2<f32>(0.004, 0.003) * texture_time;
    let detail_uv_b = rotate2(water_coord, -0.67) * 0.021
        + vec2<f32>(-0.008, 0.010) * texture_time;
    let detail_uv_c = rotate2(water_coord, 1.13) * 0.057
        + vec2<f32>(0.015, -0.011) * texture_time;
    let normal_a = textureSample(tex_normal, sampler_linear, detail_uv_a).xyz * 2.0 - 1.0;
    let normal_b = textureSample(tex_normal, sampler_linear, detail_uv_b).xyz * 2.0 - 1.0;
    let normal_c = textureSample(tex_normal, sampler_linear, detail_uv_c).xyz * 2.0 - 1.0;
    let detail_normal = normalize(normal_a * 0.52 + normal_b * 0.31 + normal_c * 0.17);
    let tangent = normalize(vec3<f32>(resolved_wave_normal.y, -resolved_wave_normal.x, 0.0));
    let bitangent = normalize(cross(resolved_wave_normal, tangent));
    let mapped = normalize(mat3x3<f32>(tangent, bitangent, resolved_wave_normal) * detail_normal);
    let detail_strength = 0.24 * (1.0 - smoothstep(75.0, 360.0, water_view_depth));
    var n = normalize(mix(resolved_wave_normal, mapped, detail_strength));
    // CONTROL-N: rain rings, folded into the same normal the waves and the
    // detail map produced. Faded with distance for the same reason the detail
    // normal is: half-metre rings a hundred metres out are sub-pixel noise
    // that TAA then has to fight.
    let ripple_fade = 1.0 - smoothstep(30.0, 160.0, water_view_depth);
    let ripple = rain_ripple_slope(
        input.world_position.xz, frame.current_time, frame.rain_ripple * ripple_fade);
    if any(abs(ripple) > vec2<f32>(1e-5)) {
        n = normalize(n + vec3<f32>(-ripple.x, 0.0, -ripple.y));
    }
    let v = normalize(view.camera_pos - input.world_position);
    if dot(n, v) < 0.0 { n = -n; }
    let ndotv = max(dot(n, v), 1e-4);
    let foam_width = max(material.surface_params.y * 8.0, 6.0);
    let foam_noise = clamp(
        textureSample(tex_orm, sampler_linear, detail_uv_b * 0.63).r * 0.65
        + textureSample(tex_normal, sampler_linear, detail_uv_a * 0.47).x * 0.35,
        0.0,
        1.0,
    );
    let shore_distance = max(sdf_cells, 0.0) * cell_metres;
    let breaker_distance = 1.1 + 0.75 * sin(frame.current_time * 0.72
        + dot(water_coord, vec2<f32>(0.071, 0.043)));
    let breaker = 1.0 - smoothstep(0.45, 2.0, abs(shore_distance - breaker_distance));
    let shore_band = 1.0 - smoothstep(0.0, foam_width, shore_distance);
    let coord = vec2<i32>(input.clip_pos.xy);
    let base_depth = textureLoad(depth_texture, coord, 0);
    let base_has_backdrop = base_depth > 0.0;
    let screen_size = vec2<f32>(textureDimensions(depth_texture));
    let screen_uv = input.clip_pos.xy / screen_size;
    let base_world = reconstruct_world(screen_uv, max(base_depth, 1e-7));
    let backdrop_distance = select(authored_depth, distance(input.world_position, base_world), base_has_backdrop);
    let depth_contact = select(
        0.0,
        // Surf piles foam over a wide band; sheltered water (authored roughness
        // under ~0.16) only rims what it touches.
        1.0 - smoothstep(0.04, mix(0.22, 1.35, smoothstep(0.02, 0.16, material.absorption_roughness.w)),
            backdrop_distance),
        base_has_backdrop,
    );
    // As in the surface's shading above: no swell, no shore foam.
    let shore_foam = max(
        shore_band * clamp(0.28 + breaker * 0.82 + foam_noise * 0.38, 0.0, 1.0),
        depth_contact * (0.62 + foam_noise * 0.28),
    ) * saturate(material.surface_params.z / 0.05);
    let crest_foam = smoothstep(0.0, 1.0, spectrum.a * 0.75)
        * exp(-water_view_depth * 0.0075)
        * smoothstep(0.5, 2.0, authored_depth);
    let boil = fall_boil(input.world_position.xz, input.fall.x);
    let foam_amount = clamp(max(max(max(shore_foam, crest_foam), wake.foam), boil), 0.0, 1.0);
    let roughness_map = 0.5 * (
        textureSample(tex_orm, sampler_linear, detail_uv_a).g
        + textureSample(tex_orm, sampler_linear, detail_uv_b).g * 0.65
        + textureSample(tex_orm, sampler_linear, detail_uv_c).g * 0.35) / 1.5;
    let unresolved_energy = 1.0 - min(slope_resolve, distance_resolve);
    let distance_roughness = unresolved_energy * 0.28;
    let base_roughness = clamp(material.absorption_roughness.w, 0.04, 1.0);
    var fresnel_scalar = ocean_fresnel(ndotv, base_roughness);
    let viewed_from_below = view.camera_pos.y < input.world_position.y;
    if !front_facing && viewed_from_below {
        let eta = 1.333;
        let sin_transmitted_sq = eta * eta * (1.0 - ndotv * ndotv);
        fresnel_scalar = mix(fresnel_scalar, 1.0,
            smoothstep(0.96, 1.02, sin_transmitted_sq));
    }
    // Open water keeps the 0.4 floor that hides unresolved chop. A sheltered
    // canal or pond (authored roughness under ~0.16) is calm enough to mirror
    // what stands beside it, so its floor falls with the authored roughness.
    let calm_floor = mix(0.08, 0.4, smoothstep(0.02, 0.16, base_roughness));
    let reflection_roughness = clamp(
        (1.0 - fresnel_scalar) * foam_amount + calm_floor
            + roughness_map * 0.08 + distance_roughness,
        0.04,
        1.0,
    );
    return PrepassOutput(
        vec4<f32>(n.xz * 0.5 + 0.5, min(water_view_depth, 60000.0), coverage),
        clamp(input.screen_velocity, vec2<f32>(-1.0), vec2<f32>(1.0)),
        reflection_roughness,
    );
}

// ── The banks: wet ground at the waterline, and light nets on the bed (lane engine, 25 Dec 2026) ─────────────────────
//
// Drawn before the scene is copied for refraction, so the water refracts the lit bed and mirrors the wet bank with no
// change of its own. The body's own mesh is drawn once more without a depth test: the mesh runs on under the banks, so at
// every pixel near a shore it says how high the water stands there (a river's level falls along it; a body has no one
// level), and the scene's depth says how high the ground is. What is a little over the water is wet: dark, and it shines
// where the sky is low in it. What is under it takes the sun through moving ripples, by the sun ray traced for that
// pixel, so there are no nets in a wall's shade. Out = scene * a + rgb (`pass/water.rs` `shore_pipeline`).
/// `SOMNIUM_WET_SHORE` (light_switches.rs), 0..1: how wet the band at the waterline is.
const WET_SHORE: f32 = 0.0;
/// `SOMNIUM_WATER_NETS` (light_switches.rs), 0..1: how strong the light nets on the bed are.
const WATER_NETS: f32 = 0.0;
/// The traced sun's visibility, as shading.wgsl's `restir_vis` (r). Its own group: `fs_main` holds the device's 16 textures.
@group(3) @binding(10) var sun_seen: texture_2d<f32>;

/// The most the water's drawn-again mesh is lifted (metres), for a far bank: the eye then meets it before the ground.
const SHORE_LIFT: f32 = 0.3;

struct ShoreOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) lift: f32,
}

@vertex
fn vs_shore(input: VertexInput) -> ShoreOutput {
    let model = instances[input.instance_index].model;
    var world = (model * vec4<f32>(input.position, 1.0)).xyz;
    // Near by, the bank the eye stands on: unlifted, its line of sight meets the ground first and the water behind it.
    let lift = SHORE_LIFT * smoothstep(8.0, 24.0, distance(world.xz, view.camera_pos.xz));
    world.y += lift;
    return ShoreOutput(view.view_proj * vec4<f32>(world, 1.0), world, lift);
}

fn shore_hash(cell: vec2<i32>) -> vec2<f32> {
    var h = (bitcast<u32>(cell.x) * 1597334677u) ^ (bitcast<u32>(cell.y) * 3812015801u);
    h = h * 1597334677u;
    let k = (h ^ (h >> 15u)) * 2246822519u;
    return vec2<f32>(f32(h >> 8u), f32(k >> 8u)) / 16777216.0;
}

fn shore_noise(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(shore_hash(i).x, shore_hash(i + vec2<i32>(1, 0)).x, u.x),
        mix(shore_hash(i + vec2<i32>(0, 1)).x, shore_hash(i + vec2<i32>(1, 1)).x, u.x), u.y);
}

/// How far a point is from the border between its two nearest drifting cells: 0 on the border.
fn cell_border(p: vec2<f32>, t: f32) -> f32 {
    let cell = floor(p);
    var nearest = 9.0;
    var second = 9.0;
    for (var a = -1; a <= 1; a++) {
        for (var b = -1; b <= 1; b++) {
            let at = vec2<f32>(f32(a), f32(b));
            let h = shore_hash(vec2<i32>(cell) + vec2<i32>(a, b));
            let centre = at + 0.5 + 0.42 * vec2<f32>(sin(TAU * h.x + t * (0.8 + 0.5 * h.y)),
                sin(TAU * h.y + t * (0.8 + 0.5 * h.x) + 1.3));
            let d = distance(centre, p - cell);
            second = select(min(second, d), nearest, d < nearest);
            nearest = min(nearest, d);
        }
    }
    return second - nearest;
}

/// The sun on a bed `depth` metres under ripples, against the same sun through flat water: thin bright lines round
/// moving cells, sharp near 0.7-1.2 m, soft in the shallows. Its mean is 1 at every depth (measured), so a bed with
/// nets is as bright as one without.
fn light_net(p: vec2<f32>, depth: f32, t: f32) -> f32 {
    let w = p + 0.10 * vec2<f32>(sin(p.y * 3.1 + t * 0.7), sin(p.x * 2.7 - t * 0.6))
        + 0.05 * vec2<f32>(sin(p.x * 7.3 - t * 1.1), sin(p.y * 6.7 + t * 0.9));
    let deeper = max(depth - 1.2, 0.0);
    let focus = 0.7 * saturate(depth / 0.7) / (1.0 + 0.35 * deeper * deeper);
    let width = 0.30 - 0.19 * focus;
    let broad = exp(-cell_border(w * 1.9, t) / width);
    let turned = vec2<f32>(w.x * 0.8 + w.y * 0.6, w.y * 0.8 - w.x * 0.6) * 3.1 + vec2<f32>(7.0, 3.0);
    let fine = exp(-cell_border(turned, t * 1.25) / (width * 1.3));
    let line = broad * (0.55 + 0.9 * fine) + 0.35 * fine * fine;
    return mix(1.0, line / (0.667 - 0.405 * focus), focus);
}

@fragment
fn fs_shore(input: ShoreOutput) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(input.clip_pos.xy);
    let depth = textureLoad(depth_texture, pixel, 0);
    // Reversed-Z: the sky is 0; the point stays finite there and is thrown away below.
    let ground = reconstruct_world(input.clip_pos.xy / vec2<f32>(textureDimensions(depth_texture)), max(depth, 1e-7));
    let dx = dpdx(ground);
    let dy = dpdy(ground);
    let over = ground.y - (input.world_position.y - input.lift);
    let range = distance(ground, view.camera_pos);
    // Most of a sea's mesh lies behind hills or far out: nothing here for those pixels.
    if depth <= 0.0 || over > 0.6 || over < -5.0 || range > 110.0 {
        discard;
    }
    // Only what stands at the water: a wall between the eye and a far lake is nowhere near the point behind it.
    let near = 1.0 - smoothstep(2.0, 3.5, distance(ground.xz, input.world_position.xz));
    var scale = 1.0;
    var shine = vec3<f32>(0.0);

    // The wet band: up to 8 cm over still water and as far again as its waves wash, on a ragged line. Under the water
    // the ground is as wet, and the water's own shading darkens it from there.
    let reach = (0.08 + clamp(material.surface_params.z, 0.0, 0.08) * 1.5)
        * (0.55 + 0.9 * shore_noise(ground.xz * 1.7) + 0.35 * shore_noise(ground.xz * 7.0));
    let wet = WET_SHORE * near * (1.0 - smoothstep(reach * 0.45, reach, over)) * smoothstep(-0.12, 0.0, over)
        * (1.0 - smoothstep(60.0, 110.0, range));
    // The net's own footprint: past a few centimetres a pixel its lines are gone into their mean, which is 1.
    let blur = max(length(dx.xz), length(dy.xz));
    let sharp = WATER_NETS * (1.0 - smoothstep(0.05, 0.16, blur)) * (1.0 - smoothstep(35.0, 60.0, range));
    // Under water the point behind the surface may lie well off along the line of sight, so no `near` here.
    let sunk = -over;
    let sun = normalize(light.direction);

    if wet <= 0.002 && (sharp <= 0.002 || sunk <= 0.03 || sun.y <= 0.05) {
        discard;
    }
    if wet > 0.002 {
        scale = mix(1.0, 0.5, wet);
        var n = normalize(cross(dy, dx));
        let v = normalize(view.camera_pos - ground);
        if dot(n, v) < 0.0 { n = -n; }
        // Wet grain is not a mirror: a rough film, its edge-on shine bounded.
        let f = 0.02 + 0.98 * pow(1.0 - saturate(dot(n, v)), 5.0) * 0.35;
        let mirrored = reflect(-v, n);
        shine = textureSampleLevel(env_cube, env_sampler, mirrored, 2.5).rgb * light.ibl_intensity
            * f * wet * smoothstep(-0.1, 0.25, mirrored.y);
    }
    if sharp > 0.002 && sunk > 0.03 && sunk <= 5.0 && sun.y > 0.05 {
        // The net belongs to the surface the light came through: back up the sun's ray, bent by the water.
        let bent = sun.xz / 1.333;
        let through = ground.xz + bent / sqrt(1.0 - dot(bent, bent)) * sunk;
        let net = light_net(through, sunk, frame.current_time);
        // Only the sun's share of the bed's light is gathered into lines; the sky's falls evenly.
        let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
        let direct = dot(light.color, luma) * sun.y * textureLoad(sun_seen, pixel, 0).r
            * cloud_sun(cloud_shadow_tex, volumetric_sampler, cloud_shadow_params, ground);
        let sky = dot(textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), ENV_MAX_MIP).rgb, luma)
            * light.ibl_intensity * PI;
        scale *= 1.0 + sharp * (net - 1.0) * direct / max(direct + sky, 1e-6)
            * smoothstep(0.03, 0.12, sunk) * (1.0 - smoothstep(3.0, 5.0, sunk));
    }
    return vec4<f32>(shine, scale);
}
