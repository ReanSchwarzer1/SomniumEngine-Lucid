//! Mesh against mesh: `mesh_blend.wgsl`, one screen pass over the lit picture straight after shading.
//!
//! Off unless `SOMNIUM_MESH_BLEND` is set to the share of a material's own blend height (`somnium_ground_blend`) its
//! seams with other models are wide, up to 2; 0.5 is where to begin. `SOMNIUM_MESH_BLEND_AB=captures` shoots each view off,
//! then on, in one launch, and `=1` alternates blocks of frames for its cost.

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshBlendParams {
    pixels_per_metre: f32,
    share: f32,
    turn: f32,
    _pad: f32,
}

/// The share of the blend height, from the text of `SOMNIUM_MESH_BLEND`; 0 (off) for anything out of range.
fn share_of(text: Option<&str>) -> f32 {
    text.and_then(|t| t.trim().parse::<f32>().ok()).filter(|v| (0.0..=2.0).contains(v)).unwrap_or(0.0)
}

pub struct MeshBlendPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    share: f32,
    frame: u32,
}

impl MeshBlendPass {
    /// `None` without the switch: nothing is built.
    pub fn new(
        device: &wgpu::Device,
        shaders: &crate::shaders::Shaders,
        global_layout: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
    ) -> Option<Self> {
        let share = share_of(std::env::var("SOMNIUM_MESH_BLEND").ok().as_deref());
        if share <= 0.0 {
            return None;
        }
        let texture = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Mesh Blend BGL"),
            entries: &[
                texture(0, wgpu::TextureSampleType::Float { filterable: true }),
                texture(1, wgpu::TextureSampleType::Depth),
                texture(2, wgpu::TextureSampleType::Uint),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh Blend Params"),
            size: std::mem::size_of::<MeshBlendParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mesh Blend Shader"),
            source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("mesh_blend.wgsl").into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Mesh Blend PL"),
            bind_group_layouts: &[Some(global_layout), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Mesh Blend Pipeline"),
            layout: Some(&pl),
            multiview_mask: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            cache: None,
        });
        Some(Self { pipeline, layout, params, share, frame: 0 })
    }

    /// Blend the seams in `hdr`, reading `copy`, which the caller has just filled from it. `projection_y` is the
    /// projection matrix's `[1][1]`.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        global_bind_group: &wgpu::BindGroup,
        hdr_view: &wgpu::TextureView,
        copy_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        vis_view: &wgpu::TextureView,
        projection_y: f32,
        height: u32,
    ) {
        self.frame = self.frame.wrapping_add(1);
        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&MeshBlendParams {
                pixels_per_metre: projection_y.abs() * height as f32 * 0.5,
                share: self.share,
                turn: (self.frame % 64) as f32 * 0.618_034 % 1.0,
                _pad: 0.0,
            }),
        );
        let view = |binding: u32, view| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Mesh Blend BG"),
            layout: &self.layout,
            entries: &[
                view(0, copy_view),
                view(1, depth_view),
                view(2, vis_view),
                wgpu::BindGroupEntry { binding: 3, resource: self.params.as_entire_binding() },
            ],
        });
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Mesh Blend Pass"),
            multiview_mask: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, global_bind_group, &[]);
        rpass.set_bind_group(1, &group, &[]);
        rpass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::{MeshBlendParams, share_of};

    #[test]
    fn it_is_off_unless_asked_in_range() {
        assert_eq!(std::mem::size_of::<MeshBlendParams>(), 16);
        for off in [None, Some(""), Some("0"), Some("-1"), Some("3"), Some("NaN"), Some("yes")] {
            assert_eq!(share_of(off), 0.0, "{off:?}");
        }
        assert_eq!(share_of(Some(" 0.5 ")), 0.5);
    }
}
