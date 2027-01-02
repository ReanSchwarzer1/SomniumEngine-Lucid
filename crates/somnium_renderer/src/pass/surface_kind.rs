//! The kind of surface at each pixel (sky, mesh, plant, ground), written as a depth, so the shading pass draws the screen
//! once a kind, each with a program that holds that kind's code alone (2 Jan 2027).
//!
//! The shading pass is one program for everything a pixel can be, and a pixel pays for all of it: registers, branches,
//! instruction fetches ("what cost 3 ms was not one feature but the size of the shading shader", Dec 2026). Tiles
//! (`classify.rs`) cost more in triangles than they saved. This is Unreal's material depth instead: a full-screen
//! triangle at the kind's own depth, tested for equality, so the card drops every other pixel before the program runs.
//! That needs the test to come first though the program writes the lamps' memory: `EARLY_DEPTH` in shading.wgsl.

/// Shading's `ABLATE_*` codes, 1 to 4, in the order they are drawn.
pub const KINDS: usize = 4;

/// `SOMNIUM_SHADE_KINDS=1`.
pub fn on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SHADE_KINDS").as_deref() == Ok("1"));
    *ON
}

/// The depth surface_kind.wgsl writes for a kind's code. Eighths are exact in a float.
pub fn depth(code: u32) -> f32 {
    code as f32 / 8.0
}

pub struct SurfaceKindPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    target: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

impl SurfaceKindPass {
    /// `None` when it is off, or the card cannot be told to test depth first.
    pub fn new(device: &wgpu::Device, shaders: &crate::shaders::Shaders, global_layout: &wgpu::BindGroupLayout) -> Option<Self> {
        if !on() || !device.features().contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST) {
            return None;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("surface_kind.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("surface_kind.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Surface kind BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Surface kind PL"),
            bind_group_layouts: &[Some(global_layout), Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Surface kind"),
            layout: Some(&pipeline_layout),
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
                targets: &[],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::pass::visibility::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            cache: None,
        });
        Some(Self { pipeline, layout, target: None })
    }

    /// The visibility buffer is a new texture.
    pub fn invalidate(&mut self) {
        self.target = None;
    }

    /// Write the kinds, and give the depth the shading pass tests against.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        global_bind_group: &wgpu::BindGroup,
        vis_view: &wgpu::TextureView,
        (width, height): (u32, u32),
    ) -> &wgpu::TextureView {
        let (view, bind_group) = self.target.get_or_insert_with(|| {
            let view = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Surface kinds"),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: crate::pass::visibility::DEPTH_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Surface kind BG"),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(vis_view) }],
            });
            (view, bind_group)
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Surface kinds"),
            multiview_mask: None,
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, global_bind_group, &[]);
        pass.set_bind_group(1, &*bind_group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        view
    }
}
