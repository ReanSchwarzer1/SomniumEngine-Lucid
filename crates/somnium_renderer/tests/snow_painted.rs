//! A far map's alpha says where snow lies on it (`snow_deep.wgsl`, `snow_ground_painted`), run on the GPU from the very source.
#[allow(dead_code)]
#[path = "support/gpu.rs"]
mod gpu;

const PLACES: usize = 4096;

/// The text of `fn name` in `source`, whole.
fn function(source: &str, name: &str) -> String {
    let source = source.replace("\r\n", "\n");
    let from = source.find(&format!("\nfn {name}(")).unwrap_or_else(|| panic!("{name} is gone")) + 1;
    source[from..from + source[from..].find("\n}\n").unwrap() + 3].to_owned()
}

/// Bare, half and whole at 4096 places on a slope, a pixel `footprint` metres wide.
fn cover(footprint: f32) -> Vec<[f32; 4]> {
    let (device, queue) = gpu::device();
    let snow = include_str!("../src/shaders/snow.wgsl");
    let mut source = String::from("var<private> snow_painted: f32 = -1.0;\n");
    for name in ["snow_pcg", "snow_cell", "snow_noise_d", "snow_noise", "snow_fade"] {
        source += &function(snow, name);
    }
    source += &function(include_str!("../src/shaders/snow_deep.wgsl"), "snow_ground_painted");
    source += &format!(
        "@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let at = vec3<f32>(f32(id.x % 64u) * 1.7, f32(id.x / 64u), f32(id.x / 64u) * 1.3);
    var c = vec4<f32>(0.0);
    for (var i = 0u; i < 3u; i = i + 1u) {{ snow_painted = f32(i) * 0.5; c[i] = snow_ground_painted(at, {footprint:.3}); }}
    out[id.x] = c;
}}"
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Painted snow"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = (PLACES * 16) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: output.as_entire_binding() }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &binding, &[]);
        pass.dispatch_workgroups(PLACES as u32 / 64, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
    queue.submit([encoder.finish()]);
    let (send, recv) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| send.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    recv.recv().unwrap().unwrap();
    let data = readback.slice(..).get_mapped_range().unwrap();
    bytemuck::cast_slice::<u8, [f32; 4]>(&data).to_vec()
}

#[test]
fn a_far_maps_alpha_lays_none_half_or_all_of_its_snow() {
    for footprint in [0.3, 1.5, 6.0] {
        let all = cover(footprint);
        assert_eq!(all.len(), PLACES);
        let mean = |i: usize| all.iter().map(|c| c[i]).sum::<f32>() / PLACES as f32;
        assert!(mean(0) < 0.02 && (mean(1) - 0.5).abs() < 0.05 && mean(2) > 0.98, "{footprint} m: {} {} {}", mean(0), mean(1), mean(2));
    }
}
