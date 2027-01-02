//!include "spot_cookie.wgsl"
//!include "global_pool.wgsl"

// The lamps' light on a surface that a traced ray found: one lamp drawn by how much it gives, and one shadow ray.
// The bounce light (`restir_gi.wgsl`) and the water's mirror (`water_reflection.wgsl`) both light their hits here, so a
// wall looks the same in the water as it sends its light into the room (2 Jan 2027: a lamplit wall was black in a
// cistern's water). Who includes this writes `gi_visible(origin, to, t_min)`, the ray against its own scene.

/// Cheap hash-based uniform. Same generator as `restir_di.wgsl`.
fn gi_rand(seed: ptr<function, u32>) -> f32 {
    *seed = *seed * 747796405u + 2891336453u;
    var x = *seed;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return f32((x >> 22u) ^ x) / 4294967295.0;
}

fn gi_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

struct GiLightSample {
    position: vec3<f32>,
    irradiance: vec3<f32>,
}

/// Incident irradiance divided by the uniform emitter-surface PDF. The pool
/// stores flux/(4*pi). A one-sided Lambertian panel therefore contributes
/// 4*color*cos(emitter)*cos(receiver)/distance^2 after cancelling its area.
/// This is sampled area transport, not a second inverse-square applied to LTC.
fn gi_sample_local(ll: GpuLocalLight, p: vec3<f32>, n: vec3<f32>, u: vec2<f32>) -> GiLightSample {
    var emitter_pos = ll.position_ws;
    let is_area = ll.light_type == 2u || ll.light_type == 3u;
    var axis = vec3<f32>(0.0, -1.0, 0.0);
    if ll.light_type != 0u {
        axis = normalize(ll.direction_ws);
    }
    if is_area {
        let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.y) > 0.95);
        let t = normalize(cross(up, axis));
        let b = cross(axis, t);
        var xy = (2.0 * u - 1.0) * vec2<f32>(max(ll._pad1, 0.05), max(ll._pad2, 0.05));
        if ll.light_type == 3u {
            // Same inscribed octagon as the direct-light integrator. Each of
            // eight equal triangles is sampled uniformly in surface area.
            let sector = min(u.x * 8.0, 7.999999);
            let angle = floor(sector) * 0.785398163;
            let a = vec2<f32>(cos(angle), sin(angle));
            let c = vec2<f32>(cos(angle + 0.785398163), sin(angle + 0.785398163));
            xy = sqrt(fract(sector)) * mix(a, c, u.y) * max(ll.radius, 0.05);
        }
        emitter_pos += t * xy.x + b * xy.y;
    } else if ll.light_type == 4u {
        // Retain the renderer's closest-point tube approximation.
        let half_length = max(ll._pad1, 0.05);
        emitter_pos += axis * clamp(dot(p - emitter_pos, axis), -half_length, half_length);
    }
    let delta = emitter_pos - p;
    let distance = length(delta);
    let l = delta / max(distance, 1.0e-4);
    let range_distance = select(distance, length(ll.position_ws - p), is_area);
    let q = range_distance / max(ll.range, 1.0e-4);
    let fade = max(1.0 - q * q * q * q, 0.0);
    // Bounce sources stop brightening inside 25 cm of the emitter. A bounce ray
    // that lands on a lamp's own housing or post sees ~100x the irradiance of
    // the street it lights, so one rare hit per pixel became a gold firefly
    // that temporal reuse could not average while the camera moved. Direct
    // light is untouched; only that near-lamp bounce is held to its 25 cm value.
    let near_sq = 0.0625;
    var attenuation = fade * fade / max(distance * distance, near_sq);
    if is_area {
        attenuation *= 4.0 * max(dot(axis, -l), 0.0);
    } else if ll.light_type == 1u {
        attenuation *= spot_shape(axis, -l, ll.spot_cos_outer, ll.spot_cos_inner, ll._pad2);
    } else if ll.light_type == 4u {
        attenuation *= max(length(cross(l, axis)), 0.15);
    }
    return GiLightSample(emitter_pos, ll.color * (attenuation * max(dot(n, l), 0.0)));
}

/// Lights walked per bounce hit before the walk starts striding (see below).
const GI_LIGHT_WALK: u32 = 128u;

/// Every light that reaches the hit is a candidate, resampled using unoccluded
/// irradiance. Only the survivor needs a visibility ray.
///
/// It used to draw four of the scene's lights at random and scale by count/4.
/// A lamp reaches a few metres, so in an interior of 46 nearly every draw was a
/// lamp that does not reach the hit at all, and the rare draw that did came
/// back twelve times too bright: one bounce in a dozen carried all the light,
/// and the ones that landed beside a lamp were white specks that reuse carried
/// across the screen while the camera moved. Five lights outdoors never showed it.
/// Walking the list costs a range test per light and leaves nothing to chance
/// but which reaching lamp is kept. Past GI_LIGHT_WALK lights it strides from a
/// random start, each light equally likely, and scales by the stride.
fn gi_local_irradiance(p: vec3<f32>, n: vec3<f32>, seed: ptr<function, u32>) -> vec3<f32> {
    let count = cluster_params.num_local_lights;
    if count == 0u { return vec3<f32>(0.0); }
    let walked = min(count, GI_LIGHT_WALK);
    let stride = f32(count) / f32(walked);
    let start = gi_rand(seed) * stride;
    var selected = GiLightSample(p, vec3<f32>(0.0));
    var weight_sum = 0.0;
    for (var i = 0u; i < walked; i++) {
        let index = min(u32(start + f32(i) * stride), count - 1u);
        // Most lights are turned away here on their position, range and type
        // alone, so only those are read until one passes.
        let kind = local_lights[index].light_type;
        let to_light = local_lights[index].position_ws - p;
        var reach = local_lights[index].range;
        if kind == 4u {
            // A tube is lit from the nearest point of its axis, up to half its
            // length nearer than its centre.
            reach += max(local_lights[index]._pad1, 0.05);
        }
        // A point or a spot behind the surface lights nothing. The others have
        // extent and may still show an edge over it.
        if dot(to_light, to_light) >= reach * reach || (kind < 2u && dot(to_light, n) <= 0.0) { continue; }
        let uv = vec2<f32>(gi_rand(seed), gi_rand(seed));
        let candidate = gi_sample_local(local_lights[index], p, n, uv);
        let weight = gi_luma(candidate.irradiance);
        weight_sum += weight;
        if weight > 0.0 && gi_rand(seed) * weight_sum < weight {
            selected = candidate;
        }
    }
    if weight_sum <= 0.0 || !gi_visible(p + n * 0.02, selected.position, 0.02) {
        return vec3<f32>(0.0);
    }
    return selected.irradiance * (weight_sum * stride / gi_luma(selected.irradiance));
}
