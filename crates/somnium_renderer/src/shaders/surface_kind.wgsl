//!include "global_pool.wgsl"

// The kind of surface each pixel shows, written as a depth (pass/surface_kind.rs). The codes are shading.wgsl's
// `ABLATE_*`, over eight; the tests are `pc_classify`'s (pixel_class.wgsl).

@group(1) @binding(0) var vis_buffer: texture_2d<u32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {
    let id = textureLoad(vis_buffer, vec2<i32>(at.xy), 0).x;
    if id == 0u {
        return 0.125;
    }
    let m = instances[id - 1u].material_id;
    if materials[m].terrain_index >= 0 {
        return 0.5;
    }
    return select(0.25, 0.375, materials[m].alpha_cutoff > 0.0);
}
