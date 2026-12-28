// The sun's share through the cloud deck at a world point, for the water and what it mirrors (lane engine, 25 Dec 2026):
// the field and the rule of shading.wgsl `cloud_shadow_at`. `params` is `[centre_x, centre_z, extent, strength]`;
// strength 0 (no clouds, or `SOMNIUM_WATER_CLOUD_SUN` unset) is full sun.
fn cloud_sun(field: texture_2d<f32>, samp: sampler, params: vec4<f32>, p: vec3<f32>) -> f32 {
    if params.w <= 0.0 {
        return 1.0;
    }
    let local = (p.xz - params.xy) / max(params.z, 1.0);
    let near = clamp(textureSampleLevel(field, samp,
        clamp(local, vec2<f32>(-1.0), vec2<f32>(1.0)) * 0.5 + 0.5, 0.0).r, 0.0, 1.0);
    let past = max(abs(local.x), abs(local.y)) - 1.0;
    if past <= 0.0 {
        return near;
    }
    var mean = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let g = (vec2<f32>(f32(i & 3), f32(i >> 2)) + 0.5) / 4.0;
        mean += textureSampleLevel(field, samp, g, 0.0).r;
    }
    return mix(near, clamp(mean / 16.0, 0.0, 1.0), clamp(past * 2.0, 0.0, 1.0));
}
