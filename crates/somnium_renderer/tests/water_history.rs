//! The water's memory of what it mirrors, on the card, through the real rgba16float history. Until 27 Dec 2026 it kept
//! the squared luminance, which overflows from 256 on: after a jump from day to night the water went on mirroring the
//! daylight for hundreds of frames (Sunscar's Inverlin: pure white water in the moonlight).
#[allow(dead_code)]
#[path = "support/gpu.rs"]
mod gpu;

fn item<'a>(source: &'a str, prefix: &str) -> &'a str {
    let start = source.find(prefix).unwrap();
    let mut depth = 0;
    for (at, c) in source[start..].char_indices() {
        depth += i32::from(c == '{') - i32::from(c == '}');
        if c == '}' && depth == 0 {
            return &source[start..start + at + 1];
        }
    }
    panic!("unclosed {prefix}");
}

/// The mirrored light of eight still pixels (5 to 60,000 by day) `night` frames after dark, as half floats' bits.
fn mirrored(night: u32) -> Vec<u16> {
    use wgpu::{TextureFormat as F, TextureUsages as U};
    let production = include_str!("../src/shaders/water_reflection.wgsl");
    let mut source: String = ["fn reconstruct_normal_toward(", "struct TemporalResult {", "fn reflect_luma(", "fn temporal_seed(", "fn accumulate("]
        .map(|p| item(production, p).to_owned() + "\n")
        .concat();
    source += include_str!("water_history.wgsl");
    let (device, queue) = gpu::device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
    });
    let texture = |format, usage, depth_or_array_layers| device.create_texture(&wgpu::TextureDescriptor {
        label: None, size: wgpu::Extent3d { width: 8, height: 1, depth_or_array_layers }, mip_level_count: 1, sample_count: 1,
        dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[],
    });
    let turns = [0, 1].map(|_| texture(F::Rgba16Float, U::TEXTURE_BINDING | U::STORAGE_BINDING | U::COPY_SRC, 5));
    let views = [0, 1].map(|i: usize| turns[i].create_view(&Default::default()));
    let still = texture(F::Rg16Float, U::TEXTURE_BINDING, 1).create_view(&Default::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let step = device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let frames = 120 + night;
    for frame in 0..frames {
        let (from, to) = ((frame % 2) as usize, (1 - frame % 2) as usize);
        queue.write_buffer(&step, 0, bytemuck::bytes_of(&[f32::from(u8::from(frame < 120)), f32::from(u8::from(frame > 0)), 0.0, 0.0]));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[
                gpu::view(0, &still), gpu::view(1, &views[from]),
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
                gpu::view(3, &views[to]),
                wgpu::BindGroupEntry { binding: 4, resource: step.as_entire_binding() },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
    }
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 256, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(turns[(frames % 2) as usize].as_image_copy(), wgpu::TexelCopyBufferInfo {
        buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: Some(1) },
    }, wgpu::Extent3d { width: 8, height: 1, depth_or_array_layers: 1 });
    queue.submit([encoder.finish()]);
    let (send, recv) = std::sync::mpsc::channel();
    read.slice(..).map_async(wgpu::MapMode::Read, move |r| send.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    recv.recv().unwrap().unwrap();
    let mapped = read.slice(..).get_mapped_range().unwrap();
    mapped[..64].chunks_exact(8).map(|p| u16::from_le_bytes([p[0], p[1]])).collect()
}

/// Half floats above zero order as their bits: 0x2E66 is 0.1 (the night here is 0.05), 0x4000 is 2.
#[test]
#[ignore = "Requires a graphics adapter; run for changes to the water's history"]
fn water_forgets_the_day_after_a_jump_to_night() {
    assert!(mirrored(0).iter().all(|&l| l > 0x4000), "the day was there to be mirrored");
    let night = mirrored(110);
    assert!(night.iter().all(|&l| l < 0x2E66), "still mirrors the day 110 frames after dark: {night:x?}");
}
