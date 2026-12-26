//! Froxel volumetrics — aerial perspective and fog (Phases 24U and 25I).
//!
//! Builds a 3-D table of "light scattered into the view ray between the camera
//! and this distance, and how much of the surface behind it survives". The
//! shading pass then applies both with one fetch per pixel.
//!
//! ## Reference Architecture
//!
//! - `example_repo/bevy/bevy-main/crates/bevy_pbr/src/atmosphere/aerial_view_lut.wgsl`
//!   — the 3-D LUT layout, log-space storage, half-slice sampling offset, and
//!   the analytic per-segment integration.
//! - `example_repo/bevy/bevy-main/crates/bevy_pbr/src/volumetric_fog/volumetric_fog.wgsl`
//!   — shadow-sampled in-scattering for shafts and the asymmetry parameter.
//!
//! Bevy keeps these as two separate features: a 3-D LUT for aerial perspective
//! and a screen-space march for fog. Somnium folds them into one volume because
//! they are the same integral over the same ray — see the shader's header — and
//! because a second definition of "what the air is made of" is exactly the
//! duplication Phase 25A-2 spent its length removing.

/// Froxels across the screen and in depth.
///
/// Low resolution is the point: in-scattering is smooth, so it is cheap to
/// integrate coarsely and interpolate. 32³ is the size Bevy and Hillaire both
/// use, and it costs 32 slices × 2 steps = 64 samples per column.
/// 48 x 27 x 64 since 6 Nov 2026 (Sunscar): 32 columns across a 2560 px screen were 80 px wide, the "bands on far
/// hillsides" (ENGINE_AUDIT E42), and 32 even slices were 37.5 m deep; the slices are exponential now
/// (`froxel_depth.wgsl`), 3.7 m deep at the feet.
const VOLUME_SIZE: wgpu::Extent3d = wgpu::Extent3d {
    width: 48,
    height: 27,
    depth_or_array_layers: 64,
};

/// How far the volume reaches, in metres, unless a scene asks otherwise
/// (`PostProcessComponent::fog_range`).
///
/// Past this the last slice is held, so anything further reads as fully
/// fogged. A kilometre covers the default terrain; the sky beyond it is drawn
/// by the atmosphere itself, which already contains the full march.
const DEFAULT_MAX_DISTANCE: f32 = 1200.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VolumetricParams {
    inv_view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    max_distance: f32,
    sun_direction: [f32; 3],
    fog_density: f32,
    sun_illuminance: [f32; 3],
    fog_asymmetry: f32,
    fog_height_falloff: f32,
    fog_base_height: f32,
    shafts_enabled: u32,
    shaft_intensity: f32,
    /// Phase 24U temporal reprojection.
    prev_view_proj: [[f32; 4]; 4],
    history_valid: f32,
    jitter: f32,
    frame: u32,
    grain_enabled: u32,
    fog_sky_occlusion: f32,
    fog_skylight: f32,
    fog_top_height: f32,
    fog_top_softness: f32,
    /// 1: the clouds' sky-light capture holds a deck, and the fog's sky light comes through it.
    cloud_sky: f32,
    /// 1: `sun_illuminance` is the sun above the air (`VolumetricPass::above_air`).
    above_air: f32,
    /// The aerosols' factor (`VolumetricPass::aerosol`).
    aerosol: f32,
    _cloud_pad: f32,
    /// The planet over the horizon (`VolumetricPass::planet`).
    planet_direction: [f32; 4],
    planet_light: [f32; 4],
    /// `VolumetricPass::fog_tint`.
    fog_tint: [f32; 4],
    /// `VolumetricPass::fog_drift`.
    fog_drift: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::VolumetricParams;

    #[test]
    fn params_keep_rust_and_wgsl_uniform_alignment() {
        assert_eq!(std::mem::size_of::<VolumetricParams>() % 16, 0);
    }

    /// The aerosols' factor sits where naga puts `aerosol` in `volumetric.wgsl` (the old padding: the struct keeps its
    /// size), and the froxel march reads it into `atmosphere_aerosol` before anything else.
    #[test]
    fn the_factor_lies_where_the_shader_reads_it() {
        let text = crate::shaders::Shaders::new().source_or_panic("volumetric.wgsl");
        let (aerosol, size) = crate::shaders::wgsl_member_offset(&text, "VolumetricParams", "aerosol");
        assert_eq!(aerosol as usize, std::mem::offset_of!(VolumetricParams, aerosol));
        let (planet, _) = crate::shaders::wgsl_member_offset(&text, "VolumetricParams", "planet_light");
        assert_eq!(planet as usize, std::mem::offset_of!(VolumetricParams, planet_light));
        assert_eq!(size as usize, std::mem::size_of::<VolumetricParams>());
        assert_eq!(text.matches("atmosphere_aerosol = vol.aerosol;").count(), 1);
    }

    /// A weather transition moves the fog a little each frame; a preset change or a new range starts the volume again.
    #[test]
    fn a_small_step_in_the_fog_is_eased_and_a_jump_is_not() {
        let at = |density: f32, base: f32, shafts: u32, range: f32| {
            [density.to_bits(), 0.6_f32.to_bits(), 120.0_f32.to_bits(), base.to_bits(), shafts, 1.5_f32.to_bits(),
             0.0_f32.to_bits(), 1.0_f32.to_bits(), 0.0_f32.to_bits(), 8.0_f32.to_bits(), range.to_bits()]
        };
        let was = at(0.0100, 300.0, 1, 1200.0);
        assert!(super::eased(&was, &at(0.0103, 300.4, 1, 1200.0)));
        assert!(!super::eased(&was, &at(0.0200, 300.0, 1, 1200.0)), "density doubled");
        assert!(!super::eased(&was, &at(0.0100, 340.0, 1, 1200.0)), "the fog moved 40 m");
        assert!(!super::eased(&was, &at(0.0100, 300.0, 0, 1200.0)), "shafts switched");
        assert!(!super::eased(&was, &at(0.0100, 300.0, 1, 2400.0)), "the range changed");
    }

    #[test]
    fn jittered_strata_are_strictly_ordered() {
        for jitter in [0.0_f32, 0.25, 0.618_034, 0.999_999] {
            let j = jitter.clamp(0.001, 0.999);
            let a = j / 2.0;
            let b = (1.0 + j) / 2.0;
            assert!(a < b && a >= 0.0 && b < 1.0);
        }
    }
}

/// Whether one frame's fog settings are a small step from the last's (`VolumetricPass::eased_settings`): the switches
/// and the range the same, every level within a twentieth or a small absolute step (two metres for the heights).
fn eased(last: &[u32; 11], now: &[u32; 11]) -> bool {
    // By index in `record`'s `settings`: 4 the shafts switch, 10 the range; 3 and 8 the base and top heights.
    (0..11).all(|i| {
        let (a, b) = (f32::from_bits(last[i]), f32::from_bits(now[i]));
        match i {
            4 | 10 => last[i] == now[i],
            3 | 8 | 9 => (a - b).abs() <= 2.0,
            _ => (a - b).abs() <= (a.abs() * 0.05).max(1e-5),
        }
    })
}

/// Artist-facing settings for the fog medium.
#[derive(Clone, Copy, Debug)]
pub struct FogSettings {
    /// Extinction per metre. 0 leaves pure atmospheric aerial perspective.
    pub density: f32,
    /// Henyey-Greenstein asymmetry; positive scatters forward.
    pub asymmetry: f32,
    /// Metres over which density falls to 1/e above `base_height`.
    pub height_falloff: f32,
    pub base_height: f32,
    /// World height where the fog stops, over `top_softness` metres: valley fog under a flat top with the ridges
    /// clear (Sunscar, 6 Nov 2026). At or under `base_height` there is no top, the default.
    pub top_height: f32,
    pub top_softness: f32,
    /// Shadow-test each step, which is what draws light shafts.
    pub shafts: bool,
    /// Shadow-visibility contrast. 0 is neutral; 1 applies full occlusion.
    pub shaft_intensity: f32,
    /// How far the sun's shadow map also hides skylight from the fog, 0..=1.
    /// 0 lights the fog with the whole sky everywhere.
    pub sky_occlusion: f32,
    /// Scale on the sky light the fog scatters, apart from the sun's and the lamps' (1 as the sky gives it). Under
    /// 1, a moon can light the ground while the fog away from the lights stays dark.
    pub skylight: f32,
}

impl Default for FogSettings {
    fn default() -> Self {
        Self {
            // A thin haze by default: enough that a kilometre of air reads as
            // distance, far short of weather. Aerial perspective from the
            // atmosphere itself is always present regardless.
            //
            // Retuned in TSUSHIMA-D from 8e-4, and see `PostProcessSettings::
            // fog_density` for why: the old value was chosen against a fog
            // medium lit only by the sun, and once it was also lit by the sky
            // it delivered 60% of terrain radiance on a vista. Kept in step
            // with the core default deliberately — two defaults that disagree
            // is how a scene loads looking different from a fresh one.
            density: 0.0002,
            asymmetry: 0.6,
            height_falloff: 120.0,
            base_height: 0.0,
            top_height: 0.0,
            top_softness: 8.0,
            shafts: true,
            shaft_intensity: 1.5,
            sky_occlusion: 0.0,
            skylight: 1.0,
        }
    }
}

pub struct VolumetricPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    bind_group: Option<wgpu::BindGroup>,
    params: wgpu::Buffer,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    /// Phase 24U. A copy of the volume taken at the end of `record`, rather
    /// than a ping-pong pair, so the view the shading pass binds never changes
    /// and its bind group is built once.
    texture: wgpu::Texture,
    history: wgpu::Texture,
    history_view: wgpu::TextureView,
    grain_view: wgpu::TextureView,
    grain_enabled: bool,
    /// Last frame's camera-relative view-projection and its camera (`record`).
    prev_view_proj: glam::Mat4,
    prev_camera: glam::Vec3,
    history_valid: bool,
    frame: u32,
    last_settings: Option<[u32; 11]>,
    /// Weather eases the fog a little every frame (Sunscar, 11 Nov 2026): with this on, a small step in density,
    /// height or top keeps last frame's volume, which a bit-for-bit change would throw away every frame of a
    /// transition (the fog then never settles and shimmers). Off, any change starts the volume again, as before.
    pub eased_settings: bool,
    pub enabled: bool,
    pub fog: FogSettings,
    pub max_distance: f32,
    /// `sun_illuminance` is the sun above the air (`Renderer::sky_above_air`): the sky's multiply scattered light is
    /// then read for a sun near and under the horizon as it falls (`sample_multiscatter_twilight`).
    pub above_air: bool,
    /// The planet over the horizon, as the cloud pass takes it (`CloudPass::planet`); all zero is none.
    pub planet: [[f32; 4]; 2],
    /// The aerosols' factor on the air's Mie scattering and extinction (`Renderer::aerosol`, as the renderer steps it;
    /// set each frame), 1 as the shader's constants are written.
    pub aerosol: f32,
    /// What the fog scatters of the light it meets, by colour (rgb): 1 is water, the default; ochre is dust.
    pub fog_tint: [f32; 4],
    /// Sheets in the fog: how far the wind has carried them (xyz, metres) and how deep they are (w, 0..1). All zero,
    /// the default, is even fog.
    pub fog_drift: [f32; 4],
    /// `SOMNIUM_FOG_TRACED=1` (light_switches.rs, 4 Dec 2026): the scene's TLAS, bound at 17, so the fog within cascade
    /// 2's reach asks one opaque ray whether the sun reaches it. None, the shader is built without it, as before.
    tlas: Option<wgpu::Tlas>,
}

impl VolumetricPass {
    pub fn new(
        device: &wgpu::Device,
        shaders: &crate::shaders::Shaders,
        grain_view: &wgpu::TextureView,
        tlas: Option<&wgpu::Tlas>,
    ) -> Self {
        // MORROWIND-C: composition is declared in `volumetric.wgsl` and
        // resolved by `somnium_shader`; this site no longer knows the order.
        let tlas = tlas.cloned();
        let defines = if tlas.is_some() { crate::shaders::define::LOCAL_SHADOWS } else { somnium_shader::Defines::NONE };
        let source = shaders
            .source("volumetric.wgsl", defines)
            .unwrap_or_else(|error| panic!("volumetric.wgsl composition failed: {error}"));
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volumetric.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let lut = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mut entries = vec![
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                lut(1),
                lut(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Phase 24U: the previous frame's volume, sampled.
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // TOWN-FOG: clustered local lights (lights, indices, offsets, params).
                storage(10),
                storage(11),
                storage(12),
                storage(13),
                // The clouds: their sky-light capture (a cube), their shadow field and its params (Sunscar, 6 Nov).
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                lut(15),
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ];
        if tlas.is_some() {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 17,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
                count: None,
            });
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Volumetric BGL"),
            entries: &entries,
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Volumetric PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Volumetric Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Volumetric Froxels"),
            size: VOLUME_SIZE,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let history = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Volumetric History"),
            size: VOLUME_SIZE,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let history_view = history.create_view(&wgpu::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Volumetric Sampler"),
            // Clamped on every axis: sampling past the far slice must hold the
            // fully-fogged value rather than wrap around to the camera.
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        Self {
            tlas,
            pipeline,
            layout,
            bind_group: None,
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Volumetric Params"),
                size: std::mem::size_of::<VolumetricParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            view,
            sampler,
            texture,
            history,
            history_view,
            grain_view: grain_view.clone(),
            grain_enabled: crate::pass::grain::enabled_by_default("SOMNIUM_DREAMS_GRAIN"),
            prev_view_proj: glam::Mat4::IDENTITY,
            prev_camera: glam::Vec3::ZERO,
            history_valid: false,
            frame: 0,
            last_settings: None,
            eased_settings: false,
            // `SOMNIUM_VOLUMETRICS=0` switches the whole volume off, which is
            // the A/B both sub-phases are judged by.
            enabled: std::env::var("SOMNIUM_VOLUMETRICS").as_deref() != Ok("0"),
            fog: FogSettings::default(),
            max_distance: DEFAULT_MAX_DISTANCE,
            above_air: false,
            planet: [[0.0; 4]; 2],
            aerosol: 1.0,
            fog_tint: [1.0; 4],
            fog_drift: [0.0; 4],
        }
    }

    /// Select the shared DREAMS froxel-jitter sequence at runtime.
    pub fn set_grain_enabled(&mut self, enabled: bool) {
        if self.grain_enabled != enabled {
            self.history_valid = false;
        }
        self.grain_enabled = enabled;
    }

    /// Bind the atmosphere LUTs and shadow atlas. Cheap to call every frame;
    /// only builds the group once.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_bind_group(
        &mut self,
        device: &wgpu::Device,
        transmittance: &wgpu::TextureView,
        multiscatter: &wgpu::TextureView,
        lut_sampler: &wgpu::Sampler,
        light_buffer: &wgpu::Buffer,
        shadow_atlas: &wgpu::TextureView,
        cluster: &crate::cluster::ClusterGrid,
        cloud_sky: &wgpu::TextureView,
        cloud_shadow: &wgpu::TextureView,
        cloud_shadow_params: &wgpu::Buffer,
    ) {
        if self.bind_group.is_some() {
            return;
        }
        let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(transmittance),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(multiscatter),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(lut_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(shadow_atlas),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.history_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&self.grain_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: cluster.light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: cluster.index_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: cluster.offset_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: cluster.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(cloud_sky),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(cloud_shadow),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: cloud_shadow_params.as_entire_binding(),
                },
            ];
        if let Some(tlas) = &self.tlas {
            entries.push(wgpu::BindGroupEntry { binding: 17, resource: wgpu::BindingResource::AccelerationStructure(tlas) });
        }
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Volumetric BG"),
            layout: &self.layout,
            entries: &entries,
        }));
    }

    /// Distance the volume spans, which shading needs to map depth to a slice.
    pub fn max_distance(&self) -> f32 {
        if self.enabled { self.max_distance } else { 0.0 }
    }

    /// `view_proj` is the forward matrix, kept for next frame's reprojection. `cloud_sky`: the clouds' sky-light
    /// capture holds a marched deck (`CloudPass::sky_light_clouds`).
    /// `inv_view_proj` and `view_proj` are camera-relative (projection x the view's rotation alone): the absolute
    /// inverse snaps every froxel ray to 2^-7 in ndc 13 km from the origin (Sunscar, 5 Nov 2026).
    pub fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        inv_view_proj: glam::Mat4,
        view_proj: glam::Mat4,
        view: glam::Mat4,
        camera_pos: glam::Vec3,
        sun_direction: glam::Vec3,
        sun_illuminance: glam::Vec3,
        cloud_sky: bool,
    ) {
        let Some(bind_group) = self.bind_group.as_ref() else {
            return;
        };
        if !self.enabled {
            // Re-enabling must not blend a volume authored with stale fog or
            // shaft settings back over the first live frame.
            self.history_valid = false;
            self.last_settings = None;
            return;
        }

        let settings = [
            self.fog.density.to_bits(),
            self.fog.asymmetry.to_bits(),
            self.fog.height_falloff.to_bits(),
            self.fog.base_height.to_bits(),
            u32::from(self.fog.shafts),
            self.fog.shaft_intensity.to_bits(),
            self.fog.sky_occlusion.to_bits(),
            self.fog.skylight.to_bits(),
            self.fog.top_height.to_bits(),
            self.fog.top_softness.to_bits(),
            // A new range moves every slice: last frame's volume no longer lines up.
            self.max_distance.to_bits(),
        ];
        if self.last_settings.is_some_and(|last| last != settings && !(self.eased_settings && eased(&last, &settings))) {
            self.history_valid = false;
        }
        self.last_settings = Some(settings);

        queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&VolumetricParams {
                inv_view_proj: inv_view_proj.to_cols_array_2d(),
                view: view.to_cols_array_2d(),
                camera_pos: camera_pos.to_array(),
                max_distance: self.max_distance,
                sun_direction: sun_direction.normalize_or_zero().to_array(),
                fog_density: self.fog.density.max(0.0),
                sun_illuminance: sun_illuminance.to_array(),
                fog_asymmetry: self.fog.asymmetry.clamp(-0.95, 0.95),
                fog_height_falloff: self.fog.height_falloff.max(0.0),
                fog_base_height: self.fog.base_height,
                shafts_enabled: u32::from(self.fog.shafts),
                shaft_intensity: if self.fog.shafts {
                    self.fog.shaft_intensity.max(0.0)
                } else {
                    1.0
                },
                // Moved by the camera's step (small, exact in f32), so it takes this frame's camera-relative points.
                prev_view_proj: (self.prev_view_proj
                    * glam::Mat4::from_translation(camera_pos - self.prev_camera))
                .to_cols_array_2d(),
                history_valid: f32::from(u8::from(self.history_valid)),
                // A low-discrepancy offset rather than a random one: over any
                // short window the samples should spread evenly through the
                // step, and a random sequence clumps. The golden ratio is the
                // cheapest generator with that property.
                jitter: (self.frame as f32 * 0.618_034).fract(),
                frame: self.frame,
                grain_enabled: u32::from(self.grain_enabled),
                fog_sky_occlusion: self.fog.sky_occlusion.clamp(0.0, 1.0),
                fog_skylight: self.fog.skylight.max(0.0),
                fog_top_height: self.fog.top_height,
                fog_top_softness: self.fog.top_softness.max(0.1),
                cloud_sky: f32::from(u8::from(cloud_sky)),
                above_air: f32::from(u8::from(self.above_air)),
                aerosol: self.aerosol,
                _cloud_pad: 0.0,
                planet_direction: self.planet[0],
                planet_light: self.planet[1],
                fog_tint: self.fog_tint,
                fog_drift: self.fog_drift,
            }),
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Volumetric Froxels"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        // One thread per froxel *column*: each walks its own depth, because the
        // integral along a ray is sequential and sharing the throughput across
        // slices is what makes it one pass instead of 32.
        pass.dispatch_workgroups(
            VOLUME_SIZE.width.div_ceil(8),
            VOLUME_SIZE.height.div_ceil(8),
            1,
        );
        drop(pass);

        // Keep this frame for the next one. 32x32x32 RGBA16F is 256 KB, so the
        // copy costs far less than the alternative: a ping-pong pair would make
        // the shading pass rebuild its bind group every frame.
        encoder.copy_texture_to_texture(
            self.texture.as_image_copy(),
            self.history.as_image_copy(),
            VOLUME_SIZE,
        );

        self.prev_view_proj = view_proj;
        self.prev_camera = camera_pos;
        self.history_valid = true;
        self.frame = self.frame.wrapping_add(1);
    }
}
