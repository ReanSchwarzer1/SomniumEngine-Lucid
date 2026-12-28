//! Actual particle MRT coverage must respect sprite alpha, depth and empty frames.
use somnium_renderer::{
    pass::particle::{GpuParticle, ParticlePass},
    shaders::Shaders,
};
#[path = "support/gpu.rs"]
mod gpu;

#[test]
#[ignore = "Requires a bindless-capable graphics adapter; run for particle renderer changes"]
fn visible_sprite_coverage_respects_alpha_depth_empty_frames_and_viewports() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = gpu::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = gpu::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TEXTURE_BINDING_ARRAY
            | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let size = 16;
    let sprite = gpu::texture(
        &device,
        4,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    let texels: Vec<u8> = (0..16)
        .flat_map(|i| [255, 255, 255, if i % 4 < 2 { 0 } else { 255 }])
        .collect();
    queue.write_texture(
        sprite.as_image_copy(),
        &texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16),
            rows_per_image: Some(4),
        },
        sprite.size(),
    );
    let sprite_view = sprite.create_view(&Default::default());
    // Lit particles read the sun (particle.wgsl `ParticleSun`, binding 6); unlit ones here, so zeros serve.
    let sun = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 480,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    // And the scene's lamps, 7 to 10: none here (`lamp_grid.lamps` 0).
    let buffer = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let global_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: std::num::NonZeroU32::new(1),
            },
            buffer(7),
            buffer(8),
            buffer(9),
            buffer(10),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let global = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &global_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureViewArray(&[&sprite_view]),
            },
            wgpu::BindGroupEntry { binding: 6, resource: sun.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: sun.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: sun.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: sun.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: sun.as_entire_binding() },
        ],
    });
    let hdr = gpu::texture(
        &device,
        size,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let depth = gpu::texture(
        &device,
        size,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let hdr_view = hdr.create_view(&Default::default());
    let depth_view = depth.create_view(&Default::default());
    let mut pass = ParticlePass::new(&device, &Shaders::new(), &global_layout, None);
    let particle = GpuParticle {
        position: [0.0, 0.0, 0.5],
        size: 1.0,
        color: [1.0; 4],
        tip_tint: [1.0; 3],
        aspect: 1.0,
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        rotation: 0.0,
        texture_index: 0,
        flags: 0,
        flutter: 0.0,
    };
    // Scene depth is reversed-Z (renderer.rs `set_view`): the sprite at 0.5 is in front of 0.25 and behind 0.75.
    let mut frame = |slot, depth_value, particles: &[GpuParticle]| {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(depth_value),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        pass.record(
            &device,
            &queue,
            &mut encoder,
            &hdr_view,
            &depth_view,
            &global,
            glam::Mat4::IDENTITY,
            glam::Mat4::IDENTITY,
            slot,
            [size; 2],
            particles,
        );
        gpu::read_rgba(
            &device,
            &queue,
            encoder,
            pass.reactive_view(slot).unwrap().texture(),
        )
    };
    let visible = frame(0, 0.25, &[particle]);
    let pixel = |image: &[u8], x, y| image[((y * size + x) * 4) as usize];
    assert_eq!(
        pixel(&visible, 10, 8),
        255,
        "opaque half of textured sprite is reactive"
    );
    assert_eq!(
        pixel(&visible, 5, 8),
        0,
        "transparent corners keep static history"
    );
    assert_eq!(pixel(&visible, 1, 1), 0, "outside sprite is not reactive");
    let faint = frame(
        0,
        0.25,
        &[GpuParticle {
            color: [1.0, 1.0, 1.0, 0.05],
            ..particle
        }],
    );
    assert!(
        (10..=16).contains(&pixel(&faint, 10, 8)),
        "a faint sprite (mist) is only as reactive as it is visible, got {}",
        pixel(&faint, 10, 8)
    );
    let mirrored = frame(
        0,
        0.25,
        &[GpuParticle {
            flags: 4,
            ..particle
        }],
    );
    for y in 4..12 {
        for x in 4..12 {
            assert_eq!(
                pixel(&visible, x, y),
                pixel(&mirrored, 15 - x, y),
                "a staged reflection must reverse the actual asymmetric sprite"
            );
        }
    }
    let bent = frame(
        0,
        0.25,
        &[GpuParticle {
            flutter: 0.4,
            ..particle
        }],
    );
    assert_ne!(
        visible, bent,
        "flutter must deform the actual textured silhouette"
    );
    // Coverage follows alpha now, so a sampling step near the base may move it a hair; the silhouette must not.
    for x in 4..12 {
        assert!(
            pixel(&visible, x, 11).abs_diff(pixel(&bent, x, 11)) <= 4,
            "base stays pinned"
        );
    }
    let occluded = frame(1, 0.75, &[particle]);
    assert!(
        occluded.chunks_exact(4).all(|p| p[0] == 0),
        "depth-hidden sprites must not erase scene history"
    );
    let stopped = frame(0, 0.25, &[]);
    assert!(
        stopped.chunks_exact(4).all(|p| p[0] == 0),
        "empty frame clears previous sprite attachment"
    );
    let additive = frame(
        0,
        0.25,
        &[GpuParticle {
            flags: 1,
            ..particle
        }],
    );
    assert_eq!(
        pixel(&additive, 10, 8),
        255,
        "additive colour alpha zero must still mark visible flame"
    );
}
