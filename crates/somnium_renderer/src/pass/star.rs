//! The broken star (Sunscar, 25-26 Dec 2026; `TimeOfDay.sun_wreck` 4): a body degrees wide torn open to its boiling
//! core, the piece torn from it, and a ring of rocks and dust (`sky_star.wgsl`), drawn on the sky between shading and
//! the clouds.
//!
//! The body and the piece cost milliseconds and change over minutes, so they live in a sheet (one texture) redrawn a
//! tile a frame. What streams off it is soft, so it has a sheet too, coarser than the screen, half of it drawn a frame
//! (29 Dec 2026: drawn at every pixel a raging one cost 1.6 ms); all else that moves is drawn live over both. A frame
//! pays that tile, that half and one quad on the sky, and nothing at
//! all when no clock asks for form 4: the pass is made the first time one does. Shading holds the device's 16 sampled textures already, hence a pass of its own.

/// The star's shape, from the clock (`TimeOfDay`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarShape {
    /// The body's width on the sky, degrees.
    pub size_deg: f32,
    /// The rocks' field from end to end, degrees.
    pub span_deg: f32,
    pub rocks: i32,
    /// How many places a bolt can spring from; about a quarter are alight at a time. 0 none.
    pub bolts: i32,
}

impl Default for StarShape {
    fn default() -> Self {
        Self { size_deg: 10.5, span_deg: 33.0, rocks: 76, bolts: 14 }
    }
}

/// The sheet and its tiles, texels.
const SHEET: (u32, u32) = (1280, 896);
const TILE: (u32, u32) = (80, 64);
const TILES: u32 = (SHEET.0 / TILE.0) * (SHEET.1 / TILE.1);

/// The fire's sheet, texels a side (`FIRE_SIDE`): a half is a frame behind the other, less than a texel of its motion.
const FIRE: u32 = 512;

/// `star.wgsl`'s `StarView`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    time: f32,
    sun_dir: [f32; 3],
    size_deg: f32,
    tint: [f32; 3],
    span_deg: f32,
    rocks: f32,
    bolts: f32,
    sheet: [f32; 2],
    exposure: f32,
    auto_exposure: f32,
    rage: f32,
    pad: f32,
}

/// What a frame hands the pass.
pub struct StarFrame<'a> {
    /// Camera-relative, jittered.
    pub view_proj: glam::Mat4,
    pub camera_pos: glam::Vec3,
    pub time: f32,
    /// 0 a calm day's star .. 1 a storm's: flares, matter thrown off, a face at war.
    pub rage: f32,
    /// Toward the sun.
    pub sun_dir: glam::Vec3,
    /// The sun's light after the air.
    pub light: glam::Vec3,
    /// The exposure set by hand, whether the eye's own stands in its place, and the eye's (`AutoExposurePass`).
    pub exposure: (f32, bool, &'a wgpu::Buffer),
    pub depth: &'a wgpu::TextureView,
    pub env: (&'a wgpu::TextureView, &'a wgpu::Sampler),
    pub fog: (&'a wgpu::TextureView, &'a wgpu::Sampler, &'a wgpu::Buffer),
}

pub struct StarPass {
    sheet_pipeline: wgpu::RenderPipeline,
    sheet_bind: wgpu::BindGroup,
    fire_pipeline: wgpu::RenderPipeline,
    fire: wgpu::TextureView,
    /// The half of the fire's sheet to draw next.
    half: u32,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    sheet: wgpu::TextureView,
    sampler: wgpu::Sampler,
    /// The tile to draw next, and what the sheet holds: the shape and the time of its last tile.
    tile: u32,
    drawn: Option<(StarShape, f32)>,
}

/// Which tiles a frame draws, (first, count): the whole sheet when it holds nothing, another shape, or a time this
/// far from now; else the next one.
fn tiles_due(drawn: Option<(StarShape, f32)>, shape: StarShape, time: f32, next: u32) -> (u32, u32) {
    match drawn {
        Some((s, t)) if s == shape && (time - t).abs() < 5.0 => (next % TILES, 1),
        _ => (0, TILES),
    }
}

impl StarPass {
    pub fn new(device: &wgpu::Device, shaders: &crate::shaders::Shaders, target: wgpu::TextureFormat) -> Self {
        const SHEET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("star.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("star.wgsl").into()),
        });
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let uniform = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None };
        let texture = |view_dimension, sample_type| wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false };
        let light = wgpu::TextureSampleType::Float { filterable: true };
        let sampler = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);
        let sheet_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Star Sheet BGL"),
            entries: &[entry(0, both, uniform)],
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Star BGL"),
            entries: &[
                entry(0, both, uniform),
                entry(1, wgpu::ShaderStages::FRAGMENT, texture(wgpu::TextureViewDimension::D2, light)),
                entry(2, wgpu::ShaderStages::FRAGMENT, sampler),
                entry(3, wgpu::ShaderStages::FRAGMENT, texture(wgpu::TextureViewDimension::D2, wgpu::TextureSampleType::Depth)),
                entry(4, wgpu::ShaderStages::VERTEX, texture(wgpu::TextureViewDimension::Cube, light)),
                entry(5, wgpu::ShaderStages::VERTEX, sampler),
                entry(6, wgpu::ShaderStages::FRAGMENT, texture(wgpu::TextureViewDimension::D3, light)),
                entry(7, wgpu::ShaderStages::FRAGMENT, sampler),
                entry(8, wgpu::ShaderStages::FRAGMENT, uniform),
                entry(
                    9,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                ),
                entry(10, wgpu::ShaderStages::FRAGMENT, texture(wgpu::TextureViewDimension::D2, light)),
            ],
        });
        let pipeline = |label, layout: &wgpu::BindGroupLayout, vs, fs, format, blend| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), buffers: &[], compilation_options: Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: if blend.is_some() { wgpu::ColorWrites::COLOR } else { wgpu::ColorWrites::ALL },
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Star Params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sheet = |label, (width, height)| device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SHEET_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            fire_pipeline: pipeline("Star Fire", &sheet_layout, "vs_sheet", "fs_fire", SHEET_FORMAT, None),
            fire: sheet("Star Fire", (FIRE, FIRE)),
            half: 0,
            sheet_pipeline: pipeline("Star Sheet", &sheet_layout, "vs_sheet", "fs_sheet", SHEET_FORMAT, None),
            sheet_bind: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Star Sheet BG"),
                layout: &sheet_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }],
            }),
            pipeline: pipeline("Star", &layout, "vs_main", "fs_main", target, Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING)),
            layout,
            params,
            sheet: sheet("Star Sheet", SHEET),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("Star Sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            tile: 0,
            drawn: None,
        }
    }

    /// Draw the sheet's next tile, then the star on the sky of `hdr`.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        shape: StarShape,
        frame: &StarFrame<'_>,
    ) {
        // The whole field under the horizon.
        if frame.sun_dir.y < -(0.5 * shape.span_deg.max(shape.size_deg)).to_radians().sin() - 0.05 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let params = Params {
            view_proj: frame.view_proj.to_cols_array_2d(),
            camera_pos: frame.camera_pos.to_array(),
            time: frame.time,
            sun_dir: frame.sun_dir.normalize_or(glam::Vec3::Y).to_array(),
            size_deg: shape.size_deg,
            tint: (frame.light / frame.light.max_element().max(1e-6)).max(glam::Vec3::ZERO).to_array(),
            span_deg: shape.span_deg,
            rocks: shape.rocks as f32,
            bolts: shape.bolts as f32,
            sheet: [SHEET.0 as f32, SHEET.1 as f32],
            exposure: frame.exposure.0,
            auto_exposure: f32::from(u8::from(frame.exposure.1)),
            rage: if frame.rage.is_finite() { frame.rage.clamp(0.0, 1.0) } else { 0.0 },
            pad: 0.0,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));

        let (first, count) = tiles_due(self.drawn, shape, frame.time, self.tile);
        {
            let mut pass = begin(encoder, "Star Sheet", &self.sheet);
            pass.set_pipeline(&self.sheet_pipeline);
            pass.set_bind_group(0, &self.sheet_bind, &[]);
            for i in first..first + count {
                let across = SHEET.0 / TILE.0;
                pass.set_scissor_rect(i % across * TILE.0, i / across * TILE.1, TILE.0, TILE.1);
                pass.draw(0..3, 0..1);
            }
        }
        {
            // Both halves when the sheet holds nothing of this moment.
            let mut pass = begin(encoder, "Star Fire", &self.fire);
            pass.set_pipeline(&self.fire_pipeline);
            pass.set_bind_group(0, &self.sheet_bind, &[]);
            if count == 1 {
                pass.set_scissor_rect(0, self.half * FIRE / 2, FIRE, FIRE / 2);
            }
            pass.draw(0..3, 0..1);
            self.half ^= 1;
        }
        self.tile = (first + count) % TILES;
        self.drawn = Some((shape, frame.time));

        // Every frame's own: the depth and the fog's volume can be rebuilt at the same size.
        let view = |binding, v| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(v) };
        let sampler = |binding, s| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::Sampler(s) };
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Star BG"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                view(1, &self.sheet),
                sampler(2, &self.sampler),
                view(3, frame.depth),
                view(4, frame.env.0),
                sampler(5, frame.env.1),
                view(6, frame.fog.0),
                sampler(7, frame.fog.1),
                wgpu::BindGroupEntry { binding: 8, resource: frame.fog.2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: frame.exposure.2.as_entire_binding() },
                view(10, &self.fire),
            ],
        });
        let mut pass = begin(encoder, "Star", hdr);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..6, 0..1);
    }
}

fn begin<'e>(encoder: &'e mut wgpu::CommandEncoder, label: &str, view: &wgpu::TextureView) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_sheet_a_new_shape_and_a_jump_in_time_draw_it_whole_and_else_one_tile() {
        let shape = StarShape::default();
        assert_eq!(tiles_due(None, shape, 0.0, 9), (0, TILES));
        assert_eq!(tiles_due(Some((shape, 10.0)), shape, 10.02, 9), (9, 1));
        assert_eq!(tiles_due(Some((shape, 10.0)), shape, 10.02, TILES), (0, 1));
        assert_eq!(tiles_due(Some((shape, 10.0)), shape, 400.0, 9), (0, TILES));
        assert_eq!(tiles_due(Some((shape, 10.0)), StarShape { rocks: 3, ..shape }, 10.02, 9), (0, TILES));
        assert_eq!((SHEET.0 % TILE.0, SHEET.1 % TILE.1), (0, 0), "the tiles must cover the sheet");
    }

    #[test]
    fn the_params_are_laid_out_as_the_shader_reads_them() {
        let text = crate::shaders::Shaders::new().source_or_panic("star.wgsl");
        assert!(text.contains(&format!("const FIRE_SIDE: f32 = {FIRE}.0;")));
        for (member, at) in [
            ("camera_pos", std::mem::offset_of!(Params, camera_pos)),
            ("sun_dir", std::mem::offset_of!(Params, sun_dir)),
            ("tint", std::mem::offset_of!(Params, tint)),
            ("bolts", std::mem::offset_of!(Params, bolts)),
            ("sheet", std::mem::offset_of!(Params, sheet)),
            ("auto_exposure", std::mem::offset_of!(Params, auto_exposure)),
        ] {
            let (offset, size) = crate::shaders::wgsl_member_offset(&text, "StarView", member);
            assert_eq!((offset as usize, size as usize), (at, std::mem::size_of::<Params>()), "{member}");
        }
    }
}
