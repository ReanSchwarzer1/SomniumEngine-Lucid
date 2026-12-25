// Somnium Engine — Phase CONTROL-M: compositing the quarter-res cloud buffer
// over the HDR scene.
//
// ## Why this is a blend rather than a resolve
//
// The march writes premultiplied inscatter in RGB and transmittance in A, so
// the composite is exactly
//
//     hdr = cloud_scatter + hdr * cloud_transmittance
//
// which is a fixed-function blend of `One` and `SrcAlpha`. There is no read of
// the destination, no second full-resolution buffer, and no place for the
// composite to disagree with the march about what the alpha channel means.
//
// ## Why the upsample is a bilateral one
//
// A straight bilinear stretch of a quarter-res buffer bleeds cloud over the
// silhouette of anything in front of it — a mountain ridge grows a halo. The
// four contributing low-res texels are therefore weighted by how well their
// depth agrees with this pixel's, which is the standard fix and the reason the
// composite needs the depth buffer at all.
//
// Epic shipped a regression in exactly this stage in UE 5.6, which is why the
// evidence plan names a fast-camera-with-occlusion capture rather than trusting
// a still.

//!include "sky_eye.wgsl"
//!include "storm.wgsl"

struct CompositeParams {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    /// Cloud layer bottom, metres.
    layer_bottom: f32,
    /// Reciprocal of the low-resolution buffer's size, in texels.
    inv_low_size: vec2<f32>,
    /// Size of the low-resolution buffer, in texels.
    low_size: vec2<f32>,
    /// How strongly depth disagreement rejects a tap. 0 falls back to plain
    /// bilinear, which is the useful A/B when a halo is suspected.
    depth_sigma: f32,
    /// Cloud layer top, metres.
    layer_top: f32,
    _pad0: f32,
    _pad1: f32,
    // The sky eye, which burns through the deck: `eye_through` of it survives
    // where the cloud is opaque (the shading pass drew it under the cloud).
    eye_direction: vec3<f32>,
    eye_tan_half_width: f32,
    eye_color: vec3<f32>,
    eye_intensity: f32,
    eye_shape: vec4<f32>,
    eye_time: f32,
    eye_through: f32,
    _pad2: f32,
    _pad3: f32,
}

@group(0) @binding(0) var<uniform> comp: CompositeParams;
@group(0) @binding(1) var cloud_tex: texture_2d<f32>;
@group(0) @binding(2) var cloud_samp: sampler;
@group(0) @binding(3) var comp_depth: texture_depth_2d;
/// The storm's bodies (`storm.wgsl`): they stand below the layer, in front of ground the layer is behind.
@group(0) @binding(4) var<uniform> comp_storm: Storm;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
    var xs = array<f32, 3>(-1.0, 3.0, -1.0);
    var ys = array<f32, 3>(-1.0, -1.0, 3.0);
    let p = vec2<f32>(xs[vid], ys[vid]);
    var out: VOut;
    out.clip = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

/// Distance along a ray to where it enters the cloud layer (huge if it never does).
fn layer_entry(origin: vec3<f32>, dir: vec3<f32>) -> f32 {
    if origin.y >= comp.layer_bottom && origin.y <= comp.layer_top {
        return 0.0;
    }
    if abs(dir.y) < 1e-4 {
        return 1e30;
    }
    let t0 = (comp.layer_bottom - origin.y) / dir.y;
    let t1 = (comp.layer_top - origin.y) / dir.y;
    let enter = min(t0, t1);
    if max(t0, t1) <= 0.0 {
        return 1e30;
    }
    return max(enter, 0.0);
}

/// Distance along a ray to the nearest storm body's cylinder (huge if it meets none).
fn storm_entry(origin: vec3<f32>, dir: vec3<f32>) -> f32 {
    var nearest = 1e30;
    for (var i = 0u; i < comp_storm.counts.x; i = i + 1u) {
        let v = comp_storm.volumes[i];
        if storm_is_modifier(v) {
            continue;
        }
        let c = storm_cylinder(v, origin, dir);
        if c.y > c.x {
            // Never nearer than a body can veil anything: within forty metres even a downpour's air is clear, and
            // an eye inside a body's cylinder would otherwise lay the far body over every leaf and hand in front of it.
            nearest = min(nearest, max(c.x, 40.0));
        }
    }
    return nearest;
}

/// Whether the march (clouds.wgsl) saw sky anywhere in this low-resolution texel's footprint, by its own five taps.
/// A texel that saw none had its march clamped at the ground: in front of a storm body, or with ground beyond the
/// layer's entry, it holds a part of the cloud, with a transmittance near one.
fn texel_saw_sky(texel: vec2<f32>, depth_dims: vec2<u32>) -> bool {
    let footprint = vec2<f32>(depth_dims) / comp.low_size;
    let corner = texel * footprint;
    var taps = array<vec2<f32>, 5>(vec2(.5, .5), vec2(.1, .1), vec2(.9, .1), vec2(.1, .9), vec2(.9, .9));
    for (var k = 0; k < 5; k = k + 1) {
        let px = min(vec2<i32>(corner + taps[k] * footprint), vec2<i32>(depth_dims) - 1);
        let d = textureLoad(comp_depth, px, 0);
        if d <= 0.0 || d >= 1.0 {
            return true;
        }
    }
    return false;
}

/// The cloud over a sky pixel: the four low-resolution texels round it, blended as a bilinear read blends them,
/// except a texel that is centred on geometry and holds no cloud. Nothing was marched for that one (the geometry was
/// nearer than the clouds), so it is not clear sky, and blending it in let the bare sky through: under a dark deck a
/// bright blue fringe round every crown and in every gap between leaves (w9 stills, 11 Nov 2026). Where no such
/// texel is among the four (open sky, and every clear sky) this is the bilinear read exactly. Nor is a texel whose
/// march stopped at the ground (`texel_saw_sky`): blended into a sky pixel, its part of the cloud let the bare sky
/// through, a bright pixel along every ridge against the storm deck (panel 3, 17 Dec 2026).
fn sky_cloud(uv: vec2<f32>, depth_dims: vec2<u32>) -> vec4<f32> {
    let low = uv * comp.low_size - 0.5;
    let base = floor(low);
    let f = low - base;
    var colour = vec4<f32>(0.0);
    var weight_sum = 0.0;
    // The same, keeping out only the texels nothing was marched for (the 11 Nov rule): the read where no texel near
    // this pixel saw sky (below).
    var colour_marched = vec4<f32>(0.0);
    var weight_marched = 0.0;
    for (var j = 0; j < 2; j = j + 1) {
        for (var i = 0; i < 2; i = i + 1) {
            let clamped = clamp(base + vec2<f32>(f32(i), f32(j)), vec2<f32>(0.0), comp.low_size - 1.0);
            let tap_uv = (clamped + 0.5) * comp.inv_low_size;
            let tap = textureSampleLevel(cloud_tex, cloud_samp, tap_uv, 0.0);
            let tap_depth = textureLoad(comp_depth, vec2<i32>(tap_uv * vec2<f32>(depth_dims)), 0);
            var w = mix(1.0 - f.x, f.x, f32(i)) * mix(1.0 - f.y, f.y, f32(j));
            var w_marched = w;
            if tap_depth > 0.0 && tap_depth < 1.0 {
                let unmarched = tap.a >= 0.9999 && dot(tap.rgb, vec3<f32>(1.0)) <= 0.0;
                if unmarched {
                    w_marched *= 0.001;
                }
                if unmarched || !texel_saw_sky(clamped, depth_dims) {
                    w *= 0.001;
                }
            }
            colour += tap * w;
            weight_sum += w;
            colour_marched += tap * w_marched;
            weight_marched += w_marched;
        }
    }
    if weight_sum < 0.01 {
        // None of the four was marched: a sliver of sky thinner than a low-resolution texel, as the gap between
        // two pieces of far land at the horizon is. It showed the bare sky, bright dashes along the horizon
        // under a dark deck (the summit stills, 12 Nov 2026). Its cloud is its neighbours': the marched texels
        // in the two rings round the four, evenly.
        var ring = vec4<f32>(0.0);
        var found = 0.0;
        var ring_marched = vec4<f32>(0.0);
        var found_marched = 0.0;
        for (var j = -2; j < 4; j = j + 1) {
            for (var i = -2; i < 4; i = i + 1) {
                if i >= 0 && i < 2 && j >= 0 && j < 2 {
                    continue;
                }
                let clamped = clamp(base + vec2<f32>(f32(i), f32(j)), vec2<f32>(0.0), comp.low_size - 1.0);
                let tap_uv = (clamped + 0.5) * comp.inv_low_size;
                let tap = textureSampleLevel(cloud_tex, cloud_samp, tap_uv, 0.0);
                let tap_depth = textureLoad(comp_depth, vec2<i32>(tap_uv * vec2<f32>(depth_dims)), 0);
                let on_land = tap_depth > 0.0 && tap_depth < 1.0;
                if on_land && tap.a >= 0.9999 && dot(tap.rgb, vec3<f32>(1.0)) <= 0.0 {
                    continue;
                }
                ring_marched += tap;
                found_marched += 1.0;
                if on_land && !texel_saw_sky(clamped, depth_dims) {
                    continue;
                }
                ring += tap;
                found += 1.0;
            }
        }
        if found > 0.0 {
            return ring / found;
        }
        // No texel near this pixel saw sky (a pinhole in a canopy, a sliver of horizon far from open sky): the read
        // is the 11 Nov one, where a texel clamped at the ground keeps its part of the cloud and only the texels
        // nothing was marched for stay out (else they diluted it toward the bare sky: the e84 review, item 7).
        if weight_marched >= 0.01 {
            return colour_marched / weight_marched;
        }
        if found_marched > 0.0 {
            return ring_marched / found_marched;
        }
        return colour_marched / max(weight_marched, 1e-6);
    }
    return colour / max(weight_sum, 1e-6);
}

/// The cloud in front of geometry at depth `here`: the four low-resolution texels round the pixel, each weighed by how
/// well its depth agrees.
fn ground_cloud(uv: vec2<f32>, here: f32, depth_dims: vec2<u32>) -> vec4<f32> {
    if comp.depth_sigma <= 0.0 {
        return textureSampleLevel(cloud_tex, cloud_samp, uv, 0.0);
    }
    // The four low-resolution texels this pixel sits between.
    let low = uv * comp.low_size - 0.5;
    let base = floor(low);
    let f = low - base;

    var colour = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var j = 0; j < 2; j = j + 1) {
        for (var i = 0; i < 2; i = i + 1) {
            let texel = base + vec2<f32>(f32(i), f32(j));
            let clamped = clamp(texel, vec2<f32>(0.0), comp.low_size - 1.0);
            let tap_uv = (clamped + 0.5) * comp.inv_low_size;
            let tap = textureSampleLevel(cloud_tex, cloud_samp, tap_uv, 0.0);

            let bilinear = mix(1.0 - f.x, f.x, f32(i)) * mix(1.0 - f.y, f.y, f32(j));
            let tap_depth = textureLoad(
                comp_depth, vec2<i32>(tap_uv * vec2<f32>(depth_dims)), 0);
            // Depth agreement. A tap from behind a ridge contributes nothing,
            // which is what removes the halo.
            let disagreement = abs(tap_depth - here) / comp.depth_sigma;
            let depth_weight = exp(-disagreement * disagreement);

            let w = bilinear * depth_weight + 1e-5;
            colour += tap * w;
            weight_sum += w;
        }
    }
    return colour / max(weight_sum, 1e-5);
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
    let depth_dims = textureDimensions(comp_depth);
    let here = textureLoad(comp_depth, vec2<i32>(in.uv * vec2<f32>(depth_dims)), 0);
    // Sky: the cloud is behind nothing, so a bilinear read of the texels that were marched (`sky_cloud`).
    if here <= 0.0 || here >= 1.0 {
        let cloud = sky_cloud(in.uv, depth_dims);
        if comp.eye_intensity <= 0.0 {
            return cloud;
        }
        let sky_ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
        // Reversed-Z (Sunscar, 6 Nov 2026): depth 1 is the near plane and 0 infinity, where a perspective's point
        // has w = 0 and its xyz is the ray's direction (undivided, an orthographic view's far plane less its near).
        let near_p = comp.inv_view_proj * vec4<f32>(sky_ndc, 1.0, 1.0);
        let far_p = comp.inv_view_proj * vec4<f32>(sky_ndc, 0.0, 1.0);
        let dir = normalize(far_p.xyz - near_p.xyz / near_p.w * far_p.w);
        let eye = sky_eye(dir, normalize(comp.eye_direction), comp.eye_tan_half_width, comp.eye_color,
                          comp.eye_intensity, comp.eye_shape, comp.eye_time);
        // Through the deck: the cloud is darkened where the eye covers the sky
        // behind it, and a share of the eye's light comes through.
        return vec4<f32>(cloud.rgb * (1.0 - eye.a * comp.eye_through) + eye.rgb * comp.eye_through * (1.0 - cloud.a),
                         cloud.a);
    }
    // Geometry nearer than the layer (a leaf, a roof, a ridge below the
    // clouds) has no cloud in front of it.
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let wp = comp.inv_view_proj * vec4<f32>(ndc, here, 1.0);
    // Camera-relative (`inv_view_proj` is, since 5 Nov 2026): already the offset from the eye.
    let to = wp.xyz / wp.w;
    let distance = length(to);
    let toward = to / max(distance, 1e-6);
    if distance <= min(layer_entry(comp.camera_pos, toward), storm_entry(comp.camera_pos, toward)) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return ground_cloud(in.uv, here, depth_dims);
}

// ── Over the water (`SOMNIUM_WATER_CLOUD_OVER=1`, lane engine, 25 Dec 2026) ──────────────────────────────────────────
//
// The water is drawn after the composite and covers the cloud that stands before it: with the eye inside a deck, or a
// dust wall in front of a lake, the water lay clear in the cloud. This lays the same cloud over the water's pixels.

/// The water's first pass (water.wgsl `fs_prepass`): z its view depth in metres, w its coverage.
@group(1) @binding(0) var water_surface: texture_2d<f32>;

/// The camera-relative direction through a point of the screen.
fn ray_through(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near_p = comp.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let far_p = comp.inv_view_proj * vec4<f32>(ndc, 0.0, 1.0);
    return normalize(far_p.xyz - near_p.xyz / near_p.w * far_p.w);
}

@fragment
fn fs_over_water(in: VOut) -> @location(0) vec4<f32> {
    let water = textureLoad(water_surface, vec2<i32>(in.clip.xy), 0);
    if water.a < 0.01 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let toward = ray_through(in.uv);
    let distance = water.z / max(dot(toward, ray_through(vec2<f32>(0.5))), 1e-3);
    let enter = min(layer_entry(comp.camera_pos, toward), storm_entry(comp.camera_pos, toward));
    if distance <= enter {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let depth_dims = textureDimensions(comp_depth);
    let bed = textureLoad(comp_depth, vec2<i32>(in.clip.xy), 0);
    var cloud: vec4<f32>;
    if bed <= 0.0 || bed >= 1.0 {
        cloud = sky_cloud(in.uv, depth_dims);
    } else {
        cloud = ground_cloud(in.uv, bed, depth_dims);
        // The march ran on to the bed under the water, far past it at a flat angle. The water takes the part before
        // it, as through one even cloud.
        let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
        let wp = comp.inv_view_proj * vec4<f32>(ndc, bed, 1.0);
        let part = clamp((distance - enter) / max(length(wp.xyz / wp.w) - enter, 1e-3), 0.0, 1.0);
        let through = pow(clamp(cloud.a, 1e-5, 1.0), part);
        cloud = vec4<f32>(cloud.rgb * (1.0 - through) / max(1.0 - cloud.a, 1e-5), through);
    }
    // Thin water at its rim lets the ground through, and that has its cloud already.
    return vec4<f32>(cloud.rgb * water.a, mix(1.0, cloud.a, water.a));
}
