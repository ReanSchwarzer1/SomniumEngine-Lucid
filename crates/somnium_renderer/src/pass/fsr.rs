//! AMD FSR 3 temporal upscaler wrapper (wgpu-ffx).
//!
//! Reconstructs the internal HDR target to display resolution. Replaces
//! Somnium TAA and the bilinear present blit while enabled. RCAS is FSR's
//! backend sharpener, disabled here in favour of bounded output sharpening.
//! Somnium CAS stays off on this path so they do not stack.
//!
//! Input is sanitized linear, pre-exposed HDR. The output pass removes that
//! exposure and bounds sharpening; it does not invert a Karis curve.
//!
//! Frame generation is not here: it needs a DXGI/Vulkan swapchain proxy.

use wgpu_ffx::{
    FsrContext, FsrContextFlags, FsrContextInfo, FsrDispatchFlags, FsrDispatchInfo, FsrView,
    get_jitter_offset, get_jitter_phase_count,
};

use crate::pass::postprocess::HDR_FORMAT;

/// Matches hello_engine / clustered lighting: the fallback when a projection gives no near plane (`fsr_planes`).
const CAMERA_NEAR: f32 = 0.1;
/// The least near plane wgpu-ffx takes for inverted depth (validation.rs `InvertedDepthFarTooLow`).
const FSR_MIN_NEAR: f32 = 0.075;

/// `camera_near` and `camera_far` for Somnium's reversed, infinite scene depth (Sunscar, 6 Nov 2026). With
/// `DEPTH_INVERTED | DEPTH_INFINITE` AMD's convention swaps them: `camera_near` is f32::MAX and `camera_far` is the
/// real near plane, read from the caller's forward projection (`perspective_rh` or its infinite form). wgpu-ffx turns
/// that into view depth = near / depth. It refuses a near under 0.075 m, and the game's is 0.035, so it is held at
/// 0.075 there: every view depth FSR rebuilds is then too far by one factor (2.1), and its depth clip tests view
/// depths as ratios (separation over depth), in which the factor cancels.
fn fsr_planes(proj: glam::Mat4) -> (f32, f32) {
    let near = crate::view::near_plane(proj);
    let near = if near.is_finite() && near > 0.0 { near } else { CAMERA_NEAR };
    (f32::MAX, near.max(FSR_MIN_NEAR))
}

struct FsrGpu {
    context: FsrContext,
    view: FsrView,
    /// FSR writes compressed colour here.
    compressed: wgpu::Texture,
    /// Linear HDR after untonemap; this is what post-process samples.
    output: wgpu::Texture,
    output_view: wgpu::TextureView,
    dilated_depth: wgpu::Texture,
    dilated_motion_vectors: wgpu::Texture,
    reconstructed_previous_depth: wgpu::Buffer,
    sanitized: wgpu::Texture,
    depth_f32: wgpu::Texture,
    /// One-frame dynamic coverage, independent of FSR's accumulated color.
    coverage: [wgpu::Texture; 2],
    reactive_mask: wgpu::Texture,
    /// Scene motion with first-person (reactive) pixels pinned to the screen.
    motion: wgpu::Texture,
    reactive_instances: wgpu::Buffer,
    empty_particle_coverage: wgpu::Texture,
    exposure_buf: wgpu::Buffer,
    sanitize_bgl: wgpu::BindGroupLayout,
    sanitize_pipeline: wgpu::ComputePipeline,
    untonemap_bgl: wgpu::BindGroupLayout,
    untonemap_pipeline: wgpu::ComputePipeline,
    untonemap_bg: wgpu::BindGroup,
    render_size: [u32; 2],
    upscale_size: [u32; 2],
    frame_index: i32,
}

pub struct FsrPass {
    gpu: Option<FsrGpu>,
    device: wgpu::Device,
    /// DLSS, in place of FSR's own rebuilding while it is there.
    dlss: Option<crate::pass::dlss::Dlss>,
    /// It was tried and did not work: not tried again.
    dlss_failed: bool,
    pub enabled: bool,
    pub sharpness: f32,
}

impl FsrPass {
    pub fn new(
        device: &wgpu::Device,
        shaders: &crate::shaders::Shaders,
        queue: &wgpu::Queue,
        render_w: u32,
        render_h: u32,
        display_w: u32,
        display_h: u32,
    ) -> Self {
        // wgpu-ffx needs adapter storage formats, SPIR-V passthrough (GLSL
        // `coherent` on images), r16snorm (Lanczos LUT), and filterable r32float.
        // Requested as `FSR_FEATURES` in `context.rs`.
        let want = std::env::var("SOMNIUM_FSR").as_deref() != Ok("0");
        let supported = device.features().contains(crate::context::FSR_FEATURES);
        if want && !supported {
            tracing::warn!(
                "FSR 3 skipped: device lacks FSR_FEATURES (storage formats, passthrough, r16snorm, filterable r32, clear_texture)"
            );
        }
        let gpu = supported.then(|| {
            alloc_gpu(
                device, shaders, queue, render_w, render_h, display_w, display_h,
            )
        });
        Self {
            gpu,
            device: device.clone(),
            dlss: None,
            dlss_failed: false,
            enabled: want && supported,
            sharpness: 0.8,
        }
    }

    /// Whether this card, its driver and the files beside the program can do DLSS.
    pub fn dlss_offered(&self) -> bool {
        self.gpu.is_some() && crate::pass::dlss::offered(&self.device)
    }

    pub fn dlss_active(&self) -> bool {
        self.dlss.is_some()
    }

    /// DLSS rebuilds the picture where FSR would. Nothing happens where it is not offered. `SOMNIUM_DLSS=1` (a test)
    /// asks for it whatever the game says.
    pub fn set_dlss(&mut self, on: bool) {
        let on = (on || std::env::var("SOMNIUM_DLSS").as_deref() == Ok("1")) && self.dlss_offered();
        if on != self.dlss_active() && !(on && self.dlss_failed) {
            self.dlss = if on { crate::pass::dlss::Dlss::new(&self.device) } else { None };
            self.dlss_failed = on && self.dlss.is_none();
            if let Some(gpu) = &mut self.gpu {
                gpu.frame_index = 0;
            }
        }
    }

    /// Draw-order flags from the current opaque visibility instance buffer.
    pub fn set_reactive_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        flags: &[u32],
    ) {
        let Some(gpu) = &mut self.gpu else {
            return;
        };
        let bytes = (flags.len().max(1) * 4) as u64;
        if gpu.reactive_instances.size() < bytes {
            gpu.reactive_instances = alloc_reactive_instances(device, bytes.next_power_of_two());
        }
        queue.write_buffer(
            &gpu.reactive_instances,
            0,
            if flags.is_empty() {
                bytemuck::bytes_of(&0_u32)
            } else {
                bytemuck::cast_slice(flags)
            },
        );
    }

    pub fn output_view(&self) -> &wgpu::TextureView {
        &self
            .gpu
            .as_ref()
            .expect("FSR output after a successful dispatch")
            .output_view
    }

    pub fn set_enabled(&mut self, on: bool) {
        let on = on && self.gpu.is_some();
        if on != self.enabled {
            if let Some(gpu) = &mut self.gpu {
                gpu.frame_index = 0;
            }
        }
        self.enabled = on;
    }

    /// Clip-space translation for this frame, in NDC.
    ///
    /// FSR's offset is in pixels, +X right / +Y down, and the picture has to move BY it: AMD's
    /// `translate(2x/w, -2y/h) * projection`. This is added to `z_axis`, which `perspective_rh` multiplies by
    /// view z = -w, so the sign turns over (24 Dec 2026: it did not, and the picture moved against the offset
    /// FSR was told, which FSR then doubled instead of taking out. `scene_jitter` has the switch).
    pub fn jitter_ndc(&self, width: u32, height: u32) -> glam::Vec2 {
        if !self.enabled || width == 0 || height == 0 {
            return glam::Vec2::ZERO;
        }
        let [x, y] = self.jitter_pixels();
        fsr_jitter_ndc([x, y], width, height)
    }

    /// What texture gradients are multiplied by while FSR upscales: render width over output width, so textures are
    /// sampled at the output resolution's mip (`lod_scale` in global_pool.wgsl). 1 when FSR is off.
    pub fn lod_scale(&self) -> f32 {
        match &self.gpu {
            Some(gpu) if self.enabled && gpu.upscale_size[0] > 0 => {
                (gpu.render_size[0] as f32 / gpu.upscale_size[0] as f32).min(1.0)
            }
            _ => 1.0,
        }
    }

    fn jitter_pixels(&self) -> [f32; 2] {
        let Some(gpu) = &self.gpu else {
            return [0.0, 0.0];
        };
        let phase =
            get_jitter_phase_count(gpu.render_size[0] as i32, gpu.upscale_size[0] as i32).max(1);
        get_jitter_offset(gpu.frame_index, phase)
    }

    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        render_w: u32,
        render_h: u32,
        display_w: u32,
        display_h: u32,
    ) {
        let Some(gpu) = &mut self.gpu else {
            return;
        };
        let render = clamp_render(render_w, render_h);
        let upscale = clamp_upscale(display_w, display_h);
        if render == gpu.render_size && upscale == gpu.upscale_size {
            return;
        }
        gpu.view.resize(queue, render, upscale);
        if upscale != gpu.upscale_size {
            gpu.compressed = alloc_hdr(device, "FSR Compressed", upscale);
            (gpu.output, gpu.output_view) = alloc_output(device, upscale);
            gpu.untonemap_bg = alloc_untonemap_bind_group(
                device,
                &gpu.untonemap_bgl,
                &gpu.compressed,
                &gpu.output_view,
                &gpu.exposure_buf,
            );
        }
        if render != gpu.render_size {
            gpu.dilated_depth = alloc_r32(device, "FSR Dilated Depth", render);
            gpu.dilated_motion_vectors = alloc_rg16(device, "FSR Dilated Motion", render);
            gpu.reconstructed_previous_depth = alloc_prev_depth(device, render);
            gpu.sanitized = alloc_hdr(device, "FSR Sanitized HDR", render);
            gpu.depth_f32 = alloc_r32(device, "FSR Depth F32", render);
            gpu.coverage = alloc_coverage(device, render);
            gpu.reactive_mask = alloc_r32(device, "FSR Dynamic Reactive Mask", render);
            gpu.motion = alloc_rg16(device, "FSR Camera-Locked Motion", render);
        }
        gpu.render_size = render;
        gpu.upscale_size = upscale;
        gpu.frame_index = 0;
    }

    /// Reconstruct `color` (HDR at render res) into the display-sized output.
    ///
    /// Returns `true` when the dispatch ran. On validation failure the caller
    /// keeps the existing TAA/blit path for this frame.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color: &wgpu::Texture,
        depth: &wgpu::Texture,
        motion_vectors: &wgpu::Texture,
        visibility: &wgpu::TextureView,
        particle_coverage: Option<&wgpu::TextureView>,
        exposure: f32,
        proj: glam::Mat4,
        frame_delta_seconds: f32,
        reset_history: bool,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        let Some(gpu) = &mut self.gpu else {
            return false;
        };

        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        queue.write_buffer(
            &gpu.exposure_buf,
            0,
            bytemuck::bytes_of(&[
                exposure.max(1e-8),
                self.sharpness.clamp(0.0, 1.0),
                f32::from(u8::from(!reset_history && gpu.frame_index != 0)),
                0.0,
            ]),
        );
        let sanitized_view = gpu.sanitized.create_view(&Default::default());
        let depth_f32_view = gpu.depth_f32.create_view(&Default::default());
        let write = (gpu.frame_index as u32 & 1) as usize;
        let previous_coverage = gpu.coverage[1 - write].create_view(&Default::default());
        let current_coverage = gpu.coverage[write].create_view(&Default::default());
        let reactive_mask = gpu.reactive_mask.create_view(&Default::default());
        let motion_view = motion_vectors.create_view(&Default::default());
        let motion_out = gpu.motion.create_view(&Default::default());
        let empty_particles = gpu.empty_particle_coverage.create_view(&Default::default());
        let sanitize_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("FSR Sanitize"),
            layout: &gpu.sanitize_bgl,
            entries: &[
                bind_view(0, &color_view),
                bind_view(1, &sanitized_view),
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gpu.exposure_buf.as_entire_binding(),
                },
                bind_view(3, &depth_view),
                bind_view(4, &depth_f32_view),
                bind_view(5, visibility),
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: gpu.reactive_instances.as_entire_binding(),
                },
                bind_view(7, &previous_coverage),
                bind_view(8, &current_coverage),
                bind_view(9, &reactive_mask),
                bind_view(10, &motion_view),
                bind_view(11, particle_coverage.unwrap_or(&empty_particles)),
                bind_view(12, &motion_out),
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("FSR Sanitize"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gpu.sanitize_pipeline);
            pass.set_bind_group(0, &sanitize_bg, &[]);
            pass.dispatch_workgroups(
                gpu.render_size[0].div_ceil(8),
                gpu.render_size[1].div_ceil(8),
                1,
            );
        }

        let jitter = {
            let phase =
                get_jitter_phase_count(gpu.render_size[0] as i32, gpu.upscale_size[0] as i32)
                    .max(1);
            get_jitter_offset(gpu.frame_index, phase)
        };
        let fov_y = fov_y_from_proj(proj);
        let info = FsrDispatchInfo {
            color: gpu.sanitized.clone(),
            depth: gpu.depth_f32.clone(),
            // fsr_sanitize copies the velocity buffer, which carries hands' and tools' own motion (C2).
            motion_vectors: gpu.motion.clone(),
            exposure: None,
            reactive_mask: Some(gpu.reactive_mask.clone()),
            // The same coverage also invalidates temporal locks. A disappearing
            // actor must not survive as a locked high-frequency scene detail.
            transparency_and_composition: Some(gpu.reactive_mask.clone()),
            dilated_depth: gpu.dilated_depth.clone(),
            dilated_motion_vectors: gpu.dilated_motion_vectors.clone(),
            reconstructed_previous_depth: gpu.reconstructed_previous_depth.clone(),
            output: gpu.compressed.clone(),
            jitter_offset: jitter,
            // Velocity is `prev_uv - current_uv`: motion from current to
            // previous, which is what FSR wants. Scale UV → pixels.
            motion_vector_scale: [gpu.render_size[0] as f32, gpu.render_size[1] as f32],
            render_size: gpu.render_size,
            upscale_size: gpu.upscale_size,
            // The embedded pre-3.1.5 RCAS shader can emit negative values on
            // dark high-contrast scenes (AMD fixed this in FSR 3.1.5). Avoid
            // compounding the backend's low-light failure: run reconstruction
            // only, then apply a bounded, non-negative display-space sharpen
            // in `fsr_untonemap.wgsl` using the same UI control.
            enable_sharpening: false,
            sharpness: 0.0,
            frame_time_delta: (frame_delta_seconds * 1000.0).max(1.0),
            // `fsr_sanitize` writes linear HDR multiplied by this exposure.
            // FSR divides by pre_exposure when evaluating temporal luminance,
            // so the two values must match (AMD's HDR integration contract).
            // EXPERIMENT (C3, 16 Oct 2026): SOMNIUM_FSR_PRE_EXPOSURE_ONE=1 passes 1.0, as Godot does: the colour is already
            // exposure-normalised, and at night the large exposure divides FSR's internal luminance into the range
            // half floats flush to zero, which may be the low-light black band.
            pre_exposure: if pre_exposure_one() { 1.0 } else { exposure.max(1e-8) },
            reset_history: reset_history || gpu.frame_index == 0,
            camera_near: fsr_planes(proj).0,
            camera_far: fsr_planes(proj).1,
            camera_fov_y: fov_y,
            view_space_to_meters_factor: 1.0,
            flags: FsrDispatchFlags::empty(),
        };
        let by_dlss = self.dlss.as_mut().map(|dlss| dlss.record(queue, encoder, &crate::pass::dlss::Inputs {
            color: &gpu.sanitized,
            depth: &gpu.depth_f32,
            motion: &gpu.motion,
            output: &gpu.compressed,
            jitter,
            render: gpu.render_size,
            upscale: gpu.upscale_size,
            frame_ms: info.frame_time_delta,
            reset: info.reset_history,
        }));
        if let Some(Err(why)) = &by_dlss {
            tracing::warn!("DLSS gives up, FSR goes on: {why}");
            (self.dlss, self.dlss_failed) = (None, true);
        }
        let done = if matches!(by_dlss, Some(Ok(()))) { Ok(()) } else { gpu.context.dispatch(&mut gpu.view, encoder, &info) };
        match done {
            Ok(()) => {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("FSR Untonemap"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&gpu.untonemap_pipeline);
                    pass.set_bind_group(0, &gpu.untonemap_bg, &[]);
                    pass.dispatch_workgroups(
                        gpu.upscale_size[0].div_ceil(8),
                        gpu.upscale_size[1].div_ceil(8),
                        1,
                    );
                }
                gpu.frame_index = gpu.frame_index.wrapping_add(1);
                true
            }
            Err(err) => {
                tracing::warn!("FSR dispatch skipped: {err}");
                false
            }
        }
    }
}

fn bind_view<'a>(binding: u32, view: &'a wgpu::TextureView) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn alloc_untonemap_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    compressed: &wgpu::Texture,
    output: &wgpu::TextureView,
    exposure: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("FSR Untonemap"),
        layout,
        entries: &[
            bind_view(0, &compressed.create_view(&Default::default())),
            bind_view(1, output),
            wgpu::BindGroupEntry {
                binding: 2,
                resource: exposure.as_entire_binding(),
            },
        ],
    })
}

fn alloc_gpu(
    device: &wgpu::Device,
    shaders: &crate::shaders::Shaders,
    queue: &wgpu::Queue,
    render_w: u32,
    render_h: u32,
    display_w: u32,
    display_h: u32,
) -> FsrGpu {
    // Somnium feeds linear, exposure-normalised HDR. The HDR permutation is
    // required; treating a nonlinear tone-compressed signal as ordinary color
    // made FSR's luma-instability pass erase dark geometry at night.
    let context = FsrContext::new(FsrContextInfo {
        device: device.clone(),
        // Scene depth is reversed and infinite (renderer.rs `set_view`; planes in `fsr_planes`).
        flags: FsrContextFlags::HIGH_DYNAMIC_RANGE | FsrContextFlags::DEPTH_INVERTED | FsrContextFlags::DEPTH_INFINITE,
    });
    let render = clamp_render(render_w, render_h);
    let upscale = clamp_upscale(display_w, display_h);
    let view = context.create_view(queue, render, upscale);
    let compressed = alloc_hdr(device, "FSR Compressed", upscale);
    let (output, output_view) = alloc_output(device, upscale);
    let dilated_depth = alloc_r32(device, "FSR Dilated Depth", render);
    let dilated_motion_vectors = alloc_rg16(device, "FSR Dilated Motion", render);
    let reconstructed_previous_depth = alloc_prev_depth(device, render);
    let sanitized = alloc_hdr(device, "FSR Sanitized HDR", render);
    let depth_f32 = alloc_r32(device, "FSR Depth F32", render);
    let exposure_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("FSR Exposure"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let (sanitize_bgl, sanitize_pipeline) = alloc_sanitize_pipeline(device, shaders);
    let (untonemap_bgl, untonemap_pipeline) = alloc_untonemap_pipeline(device, shaders);
    let untonemap_bg = alloc_untonemap_bind_group(
        device,
        &untonemap_bgl,
        &compressed,
        &output_view,
        &exposure_buf,
    );
    FsrGpu {
        context,
        view,
        compressed,
        output,
        output_view,
        dilated_depth,
        dilated_motion_vectors,
        reconstructed_previous_depth,
        sanitized,
        depth_f32,
        coverage: alloc_coverage(device, render),
        reactive_mask: alloc_r32(device, "FSR Dynamic Reactive Mask", render),
        motion: alloc_rg16(device, "FSR Camera-Locked Motion", render),
        reactive_instances: alloc_reactive_instances(device, 4),
        empty_particle_coverage: alloc_r32(device, "FSR Empty Sprite Coverage", [1, 1]),
        exposure_buf,
        sanitize_bgl,
        sanitize_pipeline,
        untonemap_bgl,
        untonemap_pipeline,
        untonemap_bg,
        render_size: render,
        upscale_size: upscale,
        frame_index: 0,
    }
}

fn fov_y_from_proj(proj: glam::Mat4) -> f32 {
    let f = proj.y_axis.y;
    if f.abs() < 1.0e-6 {
        45.0_f32.to_radians()
    } else {
        2.0 * (1.0 / f).atan()
    }
}

fn clamp_render(w: u32, h: u32) -> [u32; 2] {
    [w.max(2), h.max(2)]
}

fn clamp_upscale(w: u32, h: u32) -> [u32; 2] {
    [w.max(1), h.max(1)]
}

fn sampled_tex(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn alloc_sanitize_pipeline(
    device: &wgpu::Device,
    shaders: &crate::shaders::Shaders,
) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("FSR Sanitize BGL"),
        entries: &[
            sampled_tex(0, false),
            storage_tex(1, HDR_FORMAT),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            storage_tex(4, wgpu::TextureFormat::R32Float),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            sampled_tex(7, false),
            storage_tex(8, wgpu::TextureFormat::R32Float),
            storage_tex(9, wgpu::TextureFormat::R32Float),
            sampled_tex(10, false),
            sampled_tex(11, false),
            storage_tex(12, wgpu::TextureFormat::Rg16Float),
        ],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("FSR Sanitize"),
        source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("fsr_sanitize.wgsl").into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("FSR Sanitize PL"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("FSR Sanitize"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    (bgl, pipeline)
}

fn alloc_untonemap_pipeline(
    device: &wgpu::Device,
    shaders: &crate::shaders::Shaders,
) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("FSR Untonemap BGL"),
        entries: &[
            sampled_tex(0, false),
            storage_tex(1, HDR_FORMAT),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("FSR Untonemap"),
        source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("fsr_untonemap.wgsl").into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("FSR Untonemap PL"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("FSR Untonemap"),
        layout: Some(&layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    (bgl, pipeline)
}

fn alloc_hdr(device: &wgpu::Device, label: &str, size: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn alloc_output(device: &wgpu::Device, size: [u32; 2]) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = alloc_hdr(device, "FSR Output", size);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    (texture, view)
}

fn alloc_r32(device: &wgpu::Device, label: &str, size: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn alloc_rg16(device: &wgpu::Device, label: &str, size: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn alloc_prev_depth(device: &wgpu::Device, size: [u32; 2]) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("FSR Reconstructed Previous Depth"),
        size: u64::from(size[0]) * u64::from(size[1]) * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn alloc_reactive_instances(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("FSR Reactive Instances"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
fn alloc_coverage(device: &wgpu::Device, size: [u32; 2]) -> [wgpu::Texture; 2] {
    [
        alloc_r32(device, "FSR Dynamic Coverage A", size),
        alloc_r32(device, "FSR Dynamic Coverage B", size),
    ]
}

fn pre_exposure_one() -> bool {
    static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONE.get_or_init(|| std::env::var("SOMNIUM_FSR_PRE_EXPOSURE_ONE").as_deref() == Ok("1"))
}

#[cfg(test)]
#[path = "fsr_tests.rs"]
mod tests;

#[cfg(test)]
mod near_far_tests {
    use super::fsr_planes;

    #[test]
    fn planes_are_amds_inverted_infinite_ones_and_pass_validation() {
        // Inverted and infinite: near at f32::MAX, the real near plane as far.
        let (n, f) = fsr_planes(glam::Mat4::perspective_rh(1.0, 16.0 / 9.0, 0.1, 8000.0));
        assert!(n == f32::MAX && (f - 0.1).abs() < 1.0e-5, "{n} {f}");
        let (_, f) = fsr_planes(glam::Mat4::perspective_infinite_rh(1.0, 1.5, 0.2));
        assert!((f - 0.2).abs() < 1.0e-6, "{f}");
        // The game's 3.5 cm is under wgpu-ffx's least, and held there rather than refused.
        assert_eq!(fsr_planes(glam::Mat4::perspective_rh(1.29, 16.0 / 9.0, 0.035, 80_000.0)), (f32::MAX, super::FSR_MIN_NEAR));
        assert_eq!(fsr_planes(glam::Mat4::IDENTITY), (f32::MAX, super::CAMERA_NEAR));
    }
}

/// What `set_view` adds to `z_axis` so the picture moves by `offset` pixels (+X right, +Y down).
fn fsr_jitter_ndc([x, y]: [f32; 2], width: u32, height: u32) -> glam::Vec2 {
    glam::Vec2::new(-x * 2.0 / width as f32, y * 2.0 / height as f32)
}

#[cfg(test)]
mod jitter_tests {
    #[test]
    fn the_picture_moves_by_the_offset_fsr_is_told() {
        let (w, h) = (1707u32, 960u32);
        let proj = crate::view::reversed_z(glam::Mat4::perspective_rh(1.2, w as f32 / h as f32, 0.035, 20_000.0));
        let j = super::fsr_jitter_ndc([0.3, -0.2], w, h);
        let mut jittered = proj;
        jittered.z_axis.x += j.x;
        jittered.z_axis.y += j.y;
        let pixel = |m: glam::Mat4, p: glam::Vec3| {
            let n = m.project_point3(p);
            glam::Vec2::new((n.x * 0.5 + 0.5) * w as f32, (0.5 - n.y * 0.5) * h as f32)
        };
        for p in [glam::Vec3::new(1.0, 0.7, -10.0), glam::Vec3::new(-300.0, 40.0, -900.0)] {
            let moved = pixel(jittered, p) - pixel(proj, p);
            assert!((moved - glam::Vec2::new(0.3, -0.2)).length() < 1e-2, "{moved:?}");
        }
    }
}
