// water_reflection.wgsl's `accumulate` over a real rgba16float history, for tests/water_history.rs: eight pixels of still
// water, each mirroring another daylight, then night.
struct Params { history_valid: f32 }
var<private> params: Params;
@group(0) @binding(0) var velocity_tex: texture_2d<f32>;
@group(0) @binding(1) var history_tex: texture_2d_array<f32>;
@group(0) @binding(2) var default_sampler: sampler;
@group(0) @binding(3) var out_tex: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var<uniform> step: vec4<f32>; // x: 1 by day, y: 1 once there is a history
@compute @workgroup_size(8, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    params.history_valid = step.y;
    let day = array<f32, 8>(5.0, 50.0, 200.0, 300.0, 1000.0, 3000.0, 10000.0, 60000.0);
    let current = vec4<f32>(vec3<f32>(select(0.05, day[id.x], step.x > 0.5)), 1.0);
    let uv = vec2<f32>((f32(id.x) + 0.5) / 8.0, 0.5);
    let r = accumulate(uv, vec2<i32>(id.xy), vec2<i32>(8, 1), 10.0, 0.15, vec3<f32>(0.0, 1.0, 0.0), 0, current, 5.0);
    textureStore(out_tex, vec2<i32>(id.xy), 0, r.color);
    textureStore(out_tex, vec2<i32>(id.xy), 2, vec4<f32>(0.5, 0.5, 10.0, 0.15));
    textureStore(out_tex, vec2<i32>(id.xy), 3, r.moments);
}
