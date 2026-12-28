//!include "global_pool.wgsl"

// Mesh against mesh (lane engine, 25 Dec 2026; stage 2 of the blending design): where a rock lies in another, or a wall
// stands on a rock, the hard line where the two models cut each other is mixed away over a hand's breadth.
//
// One screen pass straight after shading. A pixel whose material blends into the ground (`Material::ground_blend` above
// zero) looks about for the nearest pixel of another model that does too, and takes some of the lit colour lying as far
// beyond their seam as it lies before it: half at the seam, from both sides, so the line is gone; none at the band's end.
//
// Only a crease blends: each surface must rise before the other. A flush joint (two houses side by side) and an outline
// (a rock before the cliff behind it) stay sharp, as they are. Terrain is `ground_blend.wgsl`'s; leaves and grass never.
//
// Two pixels are of one model when their instances stand in the same place: every part of a glTF here is placed by one
// matrix (111 of 111 models counted).
// ponytail: a model whose parts have transforms of their own would blend against itself; give it a group id if one comes.

struct MeshBlendParams {
    /// Pixels a metre covers at a metre's distance.
    pixels_per_metre: f32,
    /// Share of a material's blend height that its seam's band is wide.
    share: f32,
    /// This frame's turn of the search, for the temporal pass to gather.
    turn: f32,
    _pad: f32,
}

@group(1) @binding(0) var colour_tex: texture_2d<f32>;
@group(1) @binding(1) var depth_tex: texture_depth_2d;
@group(1) @binding(2) var vis_tex: texture_2d<u32>;
@group(1) @binding(3) var<uniform> params: MeshBlendParams;

/// The widest band, metres, and the farthest it is looked for, pixels.
const BAND_MOST: f32 = 0.25;
const SEARCH_MOST: f32 = 40.0;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

/// The band this pixel's material asks for, metres; 0 for the sky, terrain, leaves, grass and all that never blends.
fn band_of(id: u32) -> f32 {
    if id == 0u {
        return 0.0;
    }
    let material = materials[instances[id - 1u].material_id];
    if material.terrain_index >= 0 || material.alpha_cutoff > 0.0 || material.wind_bend > 0.0 || material.transmission > 0.0 {
        return 0.0;
    }
    return clamp(material.ground_blend * params.share, 0.0, BAND_MOST);
}

fn one_model(a: u32, b: u32) -> bool {
    return all(instances[a - 1u].model[3] == instances[b - 1u].model[3])
        && all(instances[a - 1u].model[0] == instances[b - 1u].model[0]);
}

/// Where a pixel's surface is, from the camera.
fn place(coord: vec2<i32>, size: vec2<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(coord) + 0.5) / size;
    let world = view.inv_view_proj_rel
        * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(textureLoad(depth_tex, coord, 0), 1e-7), 1.0);
    return world.xyz / world.w;
}

/// Which way the surface there faces, by the nearer of its two neighbours on each axis, so an edge does not bend it.
fn facing(coord: vec2<i32>, here: vec3<f32>, size: vec2<f32>) -> vec3<f32> {
    let limit = vec2<i32>(size) - 1;
    let right = place(min(coord + vec2<i32>(1, 0), limit), size) - here;
    let left = here - place(max(coord - vec2<i32>(1, 0), vec2<i32>(0)), size);
    let down = place(min(coord + vec2<i32>(0, 1), limit), size) - here;
    let up = here - place(max(coord - vec2<i32>(0, 1), vec2<i32>(0)), size);
    let x = select(left, right, dot(right, right) < dot(left, left));
    let y = select(up, down, dot(down, down) < dot(up, up));
    let n = normalize(cross(x, y) + vec3<f32>(0.0, 1e-12, 0.0));
    return select(n, -n, dot(n, here) > 0.0);
}

fn seam_hash(cell: vec3<i32>) -> f32 {
    var h = (bitcast<u32>(cell.x) * 1597334677u) ^ (bitcast<u32>(cell.y) * 3812015801u) ^ (bitcast<u32>(cell.z) * 2798796415u);
    h = (h ^ (h >> 15u)) * 2246822519u;
    return f32((h ^ (h >> 13u)) >> 8u) / 16777216.0;
}

/// Smooth noise in space, 0..1: it lies on the stone, so the band's edge does not swim.
fn seam_noise(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    var corner = array<f32, 4>();
    for (var k = 0; k < 4; k++) {
        let c = i + vec3<i32>(0, k & 1, k >> 1u);
        corner[k] = mix(seam_hash(c), seam_hash(c + vec3<i32>(1, 0, 0)), u.x);
    }
    return mix(mix(corner[0], corner[1], u.y), mix(corner[2], corner[3], u.y), u.z);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(position.xy);
    let id = textureLoad(vis_tex, coord, 0).x;
    let own_band = band_of(id);
    if own_band <= 0.0 {
        discard;
    }
    let size = vec2<f32>(textureDimensions(colour_tex));
    let here = place(coord, size);
    let reach = min(own_band * params.pixels_per_metre / max(length(here), 0.05), SEARCH_MOST);
    if reach < 1.5 {
        discard;
    }

    // Eight ways out, four steps each, turned pixel by pixel and frame by frame.
    let speck = fract(52.9829189 * fract(dot(position.xy, vec2<f32>(0.06711056, 0.00583715))) + params.turn);
    let limit = vec2<i32>(size) - 1;
    var seam_at = 1e9;
    var seam_way = vec2<f32>(0.0);
    var other = 0u;
    for (var k = 0; k < 8; k++) {
        let angle = (f32(k) + speck) * 0.78539816;
        let way = vec2<f32>(cos(angle), sin(angle));
        var inside = 0.0;
        for (var i = 0; i < 4; i++) {
            let t = max(reach * (f32(i) + 0.5 + 0.5 * speck) * 0.25, 1.0);
            if t >= seam_at {
                break;
            }
            let there = textureLoad(vis_tex, clamp(coord + vec2<i32>(round(way * t)), vec2<i32>(0), limit), 0).x;
            if there == id {
                inside = t;
                continue;
            }
            if there == 0u || one_model(id, there) || band_of(there) <= 0.0 {
                continue;
            }
            // Between the last step on this model and the first on the other lies the seam: halve to it.
            var near_t = inside;
            var far_t = t;
            for (var h = 0; h < 3; h++) {
                let middle = 0.5 * (near_t + far_t);
                let at = textureLoad(vis_tex, clamp(coord + vec2<i32>(round(way * middle)), vec2<i32>(0), limit), 0).x;
                if at == there { far_t = middle; } else { near_t = middle; }
            }
            if far_t < seam_at {
                seam_at = far_t;
                seam_way = way;
                other = there;
            }
            break;
        }
    }
    if other == 0u {
        discard;
    }

    // As far beyond the seam as this pixel lies before it; at the seam itself where that is another thing already.
    let seam = clamp(coord + vec2<i32>(round(seam_way * seam_at)), vec2<i32>(0), limit);
    var beyond = clamp(coord + vec2<i32>(round(seam_way * (2.0 * seam_at + 0.5))), vec2<i32>(0), limit);
    if textureLoad(vis_tex, beyond, 0).x != other {
        beyond = seam;
    }
    let band = min(own_band, band_of(other)) * (0.45 + 0.55 * seam_noise((here + view.camera_pos) * 9.0));
    let from_seam = distance(place(seam, size), here);
    let there = place(beyond, size);
    let across = there - here;
    let apart = max(length(across), 1e-4);
    // A crease: each lies before the other's face. Flush is 0, an outline is behind.
    let rise = min(dot(across, facing(coord, here, size)), -dot(across, facing(beyond, there, size))) / apart;
    let share = 0.5 * (1.0 - smoothstep(0.0, band, from_seam)) * (1.0 - smoothstep(2.0 * band, 3.0 * band, apart))
        * smoothstep(0.03, 0.2, rise);
    if share <= 0.004 {
        discard;
    }
    let own = textureLoad(colour_tex, coord, 0);
    return vec4<f32>(mix(own.rgb, textureLoad(colour_tex, beyond, 0).rgb, share), own.a);
}
