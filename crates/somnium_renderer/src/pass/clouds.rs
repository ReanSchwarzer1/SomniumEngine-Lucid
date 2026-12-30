//! Phase CONTROL-M: volumetric clouds.
//!
//! # Shape
//!
//! Five GPU resources and five pipelines. Three of the pipelines run rarely —
//! the two noise volumes once per process, the weather map only when an
//! authored parameter changes — and two run per frame: the quarter-resolution
//! march and the world-XZ shadow field.
//!
//! # Where it sits in the frame
//!
//! After the shading pass has drawn the sky and the scene into the HDR target,
//! and **before** the water and transparent passes and before TAA. Two
//! consequences, both deliberate:
//!
//! - The clouds land in the HDR buffer that TAA already resolves, so they
//!   inherit the existing jittered-matrix reprojection. That was the reason for
//!   having no history of their own, and it does not hold where an upscaler
//!   stands in for TAA (FSR has no motion for a sky pixel): the march's few
//!   steps at a quarter of the scene showed as banding that stood still on the
//!   screen. So the clouds keep a history of their own after all
//!   (`cloud_resolve`, 22 Oct 2026), at the march's size, reprojected through
//!   last frame's matrix and clipped to this frame's neighbourhood, with the
//!   ray start moving every frame. `SOMNIUM_CLOUD_HISTORY=0` is the A/B.
//! - Aerial perspective is applied **inside the march**, to the cloud layer, at
//!   the cloud's own transmittance-weighted depth — not once over the composite
//!   afterwards. §6.3 is explicit that the latter is wrong, and the reason is
//!   simple: the scene behind a cloud is further away than the cloud is.
//!
//! # Default off, and why that is not a hedge
//!
//! `enabled` starts false and stays false until the `.somtime` row exists.
//! The engine is GPU-bound and shading-dominated (CR-A, DOOM-B); a 2 ms pass on
//! a 19.9 ms frame is a 10% tax that has to be argued. Tile binning and the
//! aerial terrain pipeline shipped off for the same reason and said so.

use wgpu::util::DeviceExt;

/// Base shape volume resolution. **Somnium's decision** — see the shader's
/// header for why the commonly quoted figure is not cited as a source.
const BASE_SIZE: u32 = 128;
/// Detail erosion volume resolution.
const DETAIL_SIZE: u32 = 32;
/// Weather-map resolution.
const WEATHER_SIZE: u32 = 512;
/// Texels per face of the sky light's cloud cube: the IBL's irradiance and rough specular need no more.
const ENV_SIZE: u32 = 64;
/// Seconds between sky-light cloud captures while nothing about the sky changes (the deck drifts with the wind).
const ENV_REFRESH_SECONDS: f32 = 4.0;
/// While a day clock runs (`sun_moving`), the sky-light capture is marched again once the sun has turned this far
/// from the one it was marched under (cos 0.25 degrees): every 2.5 s at a day an hour, not every frame.
const ENV_MOVING_SUN_COS: f32 = 0.999_990_5;
/// World-XZ cloud shadow resolution.
const SHADOW_SIZE: u32 = 512;
/// Default fraction of the scene resolution the march runs at.
///
/// Overridable per scene through [`CloudSettings::resolution_divisor`] — the
/// authored quality setting. Quarter is the shipped default because it is what
/// the budget in §8 was written against; a user who would rather spend the
/// milliseconds can say so.
pub const MARCH_DIVISOR: u32 = 4;

/// Everything the sky's authoring surface can change, in renderer terms.
///
/// A plain struct rather than a component: `somnium_renderer` must not know
/// what an ECS is, and `SkyComponent` must not know what a bind group is. The
/// engine layer converts one into the other once per frame, which is also
/// where CONTROL-L's cloud-coverage track gets a chance to override the
/// authored coverage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudSettings {
    /// Fraction of the sky with cloud in it.
    pub coverage: f32,
    /// `0` stratus … `1` cumulonimbus.
    pub cloud_type: f32,
    /// Metres from the ground to the bottom of the layer.
    pub altitude: f32,
    /// Layer thickness in metres.
    pub thickness: f32,
    /// Overall density multiplier. Zero is a clear sky and skips the march.
    pub density: f32,
    /// Wind velocity in metres per second, world XZ.
    pub wind: [f32; 2],
    /// Strength of the high-frequency erosion.
    pub detail_strength: f32,
    /// Extra absorption in precipitating columns.
    pub precipitation: f32,
    /// Metres of world per repeat of the weather map.
    pub weather_scale: f32,
    /// Metres of world per repeat of the base shape volume.
    pub shape_scale: f32,
    /// Ambient contribution from the sky.
    pub ambient: f32,
    /// Scale on the light the clouds scatter (default 1: physical, as the sky and the sun are).
    pub brightness: f32,
    /// Henyey–Greenstein forward lobe.
    pub phase_forward: f32,
    /// Henyey–Greenstein backward lobe. Negative.
    pub phase_backward: f32,
    /// Blend between the lobes.
    pub phase_blend: f32,
    /// `0..1` cloud shadow on the ground.
    pub shadow_strength: f32,
    /// Half-extent of the shadow field in metres.
    pub shadow_extent: f32,
    /// Primary march steps.
    pub max_steps: u32,
    /// Light-march steps toward the sun.
    pub light_steps: u32,
    /// Distance in metres at which the march gives up.
    pub max_distance: f32,
    /// Placement seed for the weather field.
    pub seed: u32,
    /// Scene pixels per marched pixel: 1 is full resolution, 4 is quarter.
    ///
    /// The single biggest quality *and* cost knob, and the one the step counts
    /// cannot substitute for: no number of steps fixes a hard-edged cloud
    /// silhouette reconstructed from a buffer a quarter as wide.
    pub resolution_divisor: u32,
    /// Advance the jitter pattern every frame.
    ///
    /// Default **off**. The clouds ride in the buffer TAA resolves, but TAA has
    /// no motion vector for a sky pixel, so it cannot average a pattern that
    /// moves — an advancing offset reads as shimmer rather than as dithering.
    /// On, it is the classic temporal-dither trade and wants a history filter
    /// to be worth it.
    pub temporal_jitter: bool,
}

impl Default for CloudSettings {
    fn default() -> Self {
        Self {
            coverage: 0.45,
            cloud_type: 0.4,
            altitude: 1500.0,
            thickness: 2200.0,
            density: 1.0,
            wind: [12.0, 4.0],
            detail_strength: 0.6,
            precipitation: 0.0,
            weather_scale: 24_000.0,
            shape_scale: 6_000.0,
            ambient: 1.0,
            brightness: 1.0,
            phase_forward: 0.8,
            phase_backward: -0.35,
            phase_blend: 0.4,
            shadow_strength: 0.7,
            shadow_extent: 4_000.0,
            max_steps: 48,
            light_steps: 6,
            max_distance: 60_000.0,
            seed: 1337,
            resolution_divisor: MARCH_DIVISOR,
            temporal_jitter: false,
        }
    }
}

impl CloudSettings {
    /// The subset the weather map is generated from.
    ///
    /// Compared bit-for-bit so a regeneration happens exactly when one of
    /// these changes, and never on a frame where only the wind moved.
    fn weather_key(self) -> [u32; 4] {
        [
            self.coverage.to_bits(),
            self.cloud_type.to_bits(),
            self.precipitation.to_bits(),
            self.seed,
        ]
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NoiseParams {
    coverage: f32,
    cloud_type: f32,
    precipitation: f32,
    seed: f32,
    weather_metres: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CloudParams {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    layer_bottom: f32,
    sun_direction: [f32; 3],
    layer_thickness: f32,
    sun_illuminance: [f32; 3],
    density: f32,
    wind_offset: [f32; 2],
    weather_scale: f32,
    shape_scale: f32,
    detail_strength: f32,
    phase_forward: f32,
    phase_backward: f32,
    phase_blend: f32,
    ambient: f32,
    precipitation: f32,
    jitter_enabled: f32,
    frame: f32,
    max_steps: f32,
    light_steps: f32,
    shadow_extent: f32,
    shadow_strength: f32,
    max_distance: f32,
    volumetric_range: f32,
    brightness: f32,
    horizon_closure: f32,
    heap: f32,
    far_step: f32,
    far_fade: f32,
    /// 1: `sun_illuminance` is the sun above the air (`CloudPass::above_air`).
    above_air: f32,
    /// The planet over the horizon (`CloudPass::planet`).
    planet_direction: [f32; 4],
    planet_light: [f32; 4],
    /// Metres the cloud noise has risen through the layer (`CloudPass::advance_wind`): the field's slow churn.
    churn: f32,
    /// The cut of a thin sky's scraps, 0..1: only heaps, gone as the field fills.
    thin: f32,
    _churn_pad1: f32,
    _churn_pad2: f32,
    /// The air and the height fog past the froxel volume (`CloudPass::haze`).
    haze_a: [f32; 4],
    haze_b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CompositeParams {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    layer_bottom: f32,
    inv_low_size: [f32; 2],
    low_size: [f32; 2],
    depth_sigma: f32,
    layer_top: f32,
    _pad0: f32,
    _pad1: f32,
    eye_direction: [f32; 3],
    eye_tan_half_width: f32,
    eye_color: [f32; 3],
    eye_intensity: f32,
    eye_shape: [f32; 4],
    eye_time: f32,
    eye_through: f32,
    _pad2: f32,
    _pad3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResolveParams {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 3],
    keep: f32,
    layer_bottom: f32,
    layer_top: f32,
    max_distance: f32,
    _pad0: f32,
}

/// Share of last frame's clouds kept each frame: about ten frames to settle,
/// which at the march's size is the noise of ten ray starts averaged.
const HISTORY_KEEP: f32 = 0.9;
/// A camera that moved further than this in one frame was cut, not walked:
/// last frame's sky is somewhere else.
const CUT_METRES: f32 = 30.0;

/// How much of the sky eye survives an opaque cloud deck: it is meant to burn
/// through the storm, not sit politely behind it.
const EYE_THROUGH_CLOUD: f32 = 0.92;

pub struct CloudPass {
    /// The sky eye, drawn again over the cloud so it burns through (set by the
    /// renderer each frame), and the clock its flames run on.
    pub sky_eye: crate::SkyEyeParams,
    pub time: f32,
    /// A day clock is running (`Renderer::sun_moving`): the sky-light capture follows the sun by quarter degrees
    /// (`ENV_MOVING_SUN_COS`) rather than on every change of it.
    pub sun_moving: bool,
    /// `sun_illuminance` is the sun above the air (`Renderer::sky_above_air`): each sample takes its own sun through
    /// the air and the planet's shadow, and the sky's fill follows the twilight (clouds.wgsl `above_air`).
    pub above_air: bool,
    /// The planet over the horizon, as the march takes it: toward it, w 1 by night (its light march, not the sun's);
    /// its light above the air (rgb), w 1 when there is one. All zero: none (the renderer sets it each frame).
    pub planet: [[f32; 4]; 2],
    /// The air and the height fog the ground takes past the froxel volume, for the clouds there (clouds.wgsl
    /// `cloud_air_beyond`): the fog's density, falloff and base and the aerosols' factor; the fog's flat top and the
    /// metres it fades over. The renderer sets it each frame from the volumetric pass's fog, as it sets the ground's.
    pub haze: [[f32; 4]; 2],
    // ── Authoring ────────────────────────────────────────────────────────────
    /// Off until the `.somtime` row exists. See the module header.
    ///
    /// Written every frame from `SkyComponent::enabled`, except when
    /// [`Self::env_override`] says otherwise.
    pub enabled: bool,
    /// Seam 4: `SOMNIUM_CLOUDS` wins over the authored switch, because every
    /// recorded capture in `dev records/` sets its variables and expects them
    /// to hold. `None` when the variable is unset, which is the ordinary case.
    pub env_override: Option<bool>,
    pub settings: CloudSettings,
    /// Storm bodies and lightning for this frame (`storm.rs`; Sunscar weather, 11 Nov 2026). A game sets it; empty
    /// is every scene that asks for none.
    pub storm: crate::pass::storm::Storm,
    /// How far a closed deck is carried down to the horizon, 0..1 (Sunscar weather, 11 Nov 2026). The layer is a flat
    /// slab and the march gives up at its reach, so from open ground a strip of bare bright sky stood between an
    /// overcast and the horizon, in the picture and in the sky light's capture (the far sea faded to white under a
    /// thunderstorm). At 1 a ray within 2.6 degrees of the horizon is marched at 2.6, in both. A game sets it by how
    /// closed its deck is; 0, the default, is every scene before this.
    pub horizon_closure: f32,
    /// How far a cloud of the layer is heaped, 0..1 (Sunscar weather, 11 Nov 2026). The layer's height profile is the
    /// same in every column, so every cloud of a field stood to one height with a level top: white bricks, seen from
    /// the side. At 1 a cloud is as tall as the layer over its middle and a third of that at its edge, on the same
    /// flat base. A game sets it for its cumulus skies; 0, the default, is every scene before this.
    pub heap: f32,
    /// The layer's far field (Sunscar weather, 11 Nov 2026; both 0 by default, which is every scene before this).
    /// `far_step`: the march's step grows to this share of the distance marched (0.02), so its iterations reach the
    /// layer tens of kilometres off, where a cloud is a few pixels; without it the layer ended in a ruled line a few
    /// degrees over the horizon, and a broken sky cost most of its time on far empty air. `far_fade`: metres over
    /// which far cloud thins into the air in front of it (45 km), so a field of cloud fades toward the horizon as
    /// one does, with no line where the march stops.
    pub far_step: f32,
    pub far_fade: f32,
    /// Toft & Bowles' blue-noise ray-start offset, behind a switch so the
    /// evidence plan's with-and-without row is a run rather than a rebuild.
    pub jitter: bool,
    /// Depth rejection strength in the upsample. Zero is plain bilinear, which
    /// is the A/B for a suspected halo.
    pub upsample_depth_sigma: f32,

    // ── Resources ────────────────────────────────────────────────────────────
    base_view: wgpu::TextureView,
    detail_view: wgpu::TextureView,
    weather_view: wgpu::TextureView,
    weather_texture: wgpu::Texture,
    scatter_view: wgpu::TextureView,
    /// World-XZ cloud shadow. Public because the shading pass binds it.
    pub shadow_view: wgpu::TextureView,
    /// `[centre_x, centre_z, extent, strength]`, read by `shading.wgsl`.
    pub shadow_params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    cloud_params: wgpu::Buffer,
    /// `clouds.wgsl`'s `Storm`, and whether it already holds an empty one (then it is not written again).
    storm_params: wgpu::Buffer,
    storm_cleared: bool,
    noise_params: wgpu::Buffer,
    composite_params: wgpu::Buffer,

    // ── Pipelines ────────────────────────────────────────────────────────────
    noise_bind_group: wgpu::BindGroup,
    base_pipeline: wgpu::ComputePipeline,
    detail_pipeline: wgpu::ComputePipeline,
    weather_pipeline: wgpu::ComputePipeline,

    march_layout: wgpu::BindGroupLayout,
    march_bind_group: Option<wgpu::BindGroup>,
    march_pipeline: wgpu::ComputePipeline,
    /// The sky light's clouds (`cloud_env`): a small cube round the camera that the IBL lays over the sky. Its own
    /// layout (the march's bindings 0-7 and the cube at 16), its views, and when it was last marched.
    env_layout: wgpu::BindGroupLayout,
    env_pipeline: wgpu::ComputePipeline,
    env_bind_group: Option<wgpu::BindGroup>,
    env_storage_view: wgpu::TextureView,
    env_view: wgpu::TextureView,
    env_generation: u64,
    env_at: f32,
    /// The sun's light the capture was marched under.
    env_sun: glam::Vec3,
    env_key: Option<(CloudSettings, [f32; 3])>,
    shadow_pipeline: wgpu::ComputePipeline,

    composite_layout: wgpu::BindGroupLayout,
    /// One per history, so the composite reads the one this frame wrote.
    composite_bind_groups: [Option<wgpu::BindGroup>; 2],
    composite_pipeline: wgpu::RenderPipeline,
    /// The clouds over the water (`over_water_pipeline`), only when asked for.
    over_water: Option<(wgpu::BindGroupLayout, wgpu::RenderPipeline)>,

    // ── History (22 Oct 2026; module header) ─────────────────────────────────
    /// Resolved clouds at the march's size, two of them: one written this
    /// frame, from the march and from the other, last frame's.
    history_views: [wgpu::TextureView; 2],
    resolve_layout: wgpu::BindGroupLayout,
    resolve_bind_groups: [Option<wgpu::BindGroup>; 2],
    resolve_pipeline: wgpu::ComputePipeline,
    resolve_params: wgpu::Buffer,
    /// The history this frame writes and the composite reads.
    history_index: usize,
    /// Last frame's view-projection and eye. None when there is nothing to
    /// trust: the first frame, a resize.
    previous: Option<(glam::Mat4, glam::Vec3)>,
    /// Keep the history. `SOMNIUM_CLOUD_HISTORY=0` sends each frame's march
    /// straight to the screen, as before.
    pub history: bool,
    /// The view being recorded is the primary one (set by the renderer per
    /// view). Secondary views run history-free, as TAA and FSR do: a history
    /// belongs to one camera.
    pub primary_view: bool,
    /// The composite straight from this frame's march, for secondary views.
    composite_direct_bind_group: Option<wgpu::BindGroup>,
    /// This frame's composite reads the march directly (a secondary view).
    direct: bool,
    /// Clamped at the edges: the march buffer is the screen, which does not
    /// wrap (the noise sampler's Repeat bled the far edge in).
    composite_sampler: wgpu::Sampler,
    /// The scene size the bind groups were built for: the depth view they bind
    /// follows it even when the march's size does not change.
    scene_size: (u32, u32),

    // ── State ────────────────────────────────────────────────────────────────
    /// Noise volumes are generated once, on the first frame the pass runs.
    noise_ready: bool,
    /// The weather key the current map was generated from.
    weather_key: Option<[u32; 4]>,
    /// CPU mirror of the weather map, so a brush can read what is already
    /// there before it writes. `None` until the first paint: an unpainted sky
    /// costs no megabyte.
    weather_cpu: Option<Vec<[u8; 4]>>,
    /// True once a brush has touched the map, which freezes the generator.
    /// A painted field must not be silently overwritten the next time the
    /// coverage slider moves.
    weather_painted: bool,
    /// Wind displacement accumulated in metres, so the sky keeps drifting the
    /// same way across a pause rather than snapping when time resumes.
    wind_offset: [f32; 2],
    /// Metres the noise has risen through the layer, wrapped at the shape's period (`advance_wind`).
    churn: f32,
    frame: u32,
    march_size: (u32, u32),
}

impl CloudPass {
    #[allow(clippy::too_many_lines)]
    pub fn new(
        device: &wgpu::Device,
        shaders: &crate::shaders::Shaders,
        width: u32,
        height: u32,
    ) -> Self {
        let noise_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds_noise.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("clouds_noise.wgsl").into()),
        });
        // Concatenated after the atmosphere so the clouds read the same LUTs,
        // the same constants and the same sun colour as the sky above them.
        // MORROWIND-C: composition is declared in `clouds.wgsl` and
        // resolved by `somnium_shader`; this site no longer knows the order.
        let march_source = shaders.source_or_panic("clouds.wgsl");
        let march_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds.wgsl"),
            source: wgpu::ShaderSource::Wgsl(march_source.into()),
        });

        // ── Textures ─────────────────────────────────────────────────────────
        let volume = |label, size: u32| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: size,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let base = volume("Cloud Base Noise", BASE_SIZE);
        let detail = volume("Cloud Detail Noise", DETAIL_SIZE);
        let base_view = base.create_view(&wgpu::TextureViewDescriptor::default());
        let detail_view = detail.create_view(&wgpu::TextureViewDescriptor::default());

        let weather = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Cloud Weather Map"),
            size: wgpu::Extent3d {
                width: WEATHER_SIZE,
                height: WEATHER_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                // COPY_DST so a brush can paint into the field without the
                // generator having to run — CONTROL-M's painter, and the
                // reason the map is a texture rather than a formula.
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let weather_view = weather.create_view(&wgpu::TextureViewDescriptor::default());
        let weather_texture = weather;

        let shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Cloud Shadow Field"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow.create_view(&wgpu::TextureViewDescriptor::default());

        let march_size = Self::march_extent(width, height, MARCH_DIVISOR);
        let scatter_view = Self::make_scatter(device, march_size);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Cloud Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let composite_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Cloud Composite Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let cloud_params = uniform("Cloud Params", std::mem::size_of::<CloudParams>() as u64);
        let noise_params = uniform(
            "Cloud Noise Params",
            std::mem::size_of::<NoiseParams>() as u64,
        );
        let composite_params = uniform(
            "Cloud Composite Params",
            std::mem::size_of::<CompositeParams>() as u64,
        );
        // Neutral until the first frame: a shading pass that binds this before
        // the cloud pass has ever run must read "no shadow", not "everything
        // is in shadow".
        let shadow_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cloud Shadow Params"),
            contents: bytemuck::bytes_of(&[0.0_f32, 0.0, 1.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // ── Noise pipelines ──────────────────────────────────────────────────
        let storage_3d = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba8Unorm,
                view_dimension: wgpu::TextureViewDimension::D3,
            },
            count: None,
        };
        let noise_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud Noise BGL"),
            entries: &[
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
                storage_3d(1),
                storage_3d(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let noise_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cloud Noise BG"),
            layout: &noise_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: noise_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&detail_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&weather_view),
                },
            ],
        });
        let noise_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cloud Noise PL"),
            bind_group_layouts: &[Some(&noise_layout)],
            immediate_size: 0,
        });
        let compute = |label: &str, layout: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: if matches!(entry, "march" | "cloud_shadow" | "cloud_resolve" | "cloud_env") {
                    &march_shader
                } else {
                    &noise_shader
                },
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let base_pipeline = compute("Cloud Base Noise", &noise_pl, "base_noise");
        let detail_pipeline = compute("Cloud Detail Noise", &noise_pl, "detail_noise");
        let weather_pipeline = compute("Cloud Weather Map", &noise_pl, "weather_map");

        // ── March pipelines ──────────────────────────────────────────────────
        let tex_3d = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let tex_2d = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let samp = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud March BGL"),
            entries: &[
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
                tex_3d(1),
                tex_3d(2),
                tex_2d(3),
                samp(4),
                tex_2d(5),
                tex_2d(6),
                samp(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                tex_3d(11),
                wgpu::BindGroupLayoutEntry {
                    binding: 17,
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
        let march_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cloud March PL"),
            bind_group_layouts: &[Some(&march_layout)],
            immediate_size: 0,
        });
        let march_pipeline = compute("Cloud March", &march_pl, "march");
        let env_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud Sky Light BGL"),
            entries: &[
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
                tex_3d(1),
                tex_3d(2),
                tex_2d(3),
                samp(4),
                tex_2d(5),
                tex_2d(6),
                samp(7),
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 17,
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
        let env_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cloud Sky Light PL"),
            bind_group_layouts: &[Some(&env_layout)],
            immediate_size: 0,
        });
        let env_pipeline = compute("Cloud Sky Light", &env_pl, "cloud_env");
        let env_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Cloud Sky Light"),
            size: wgpu::Extent3d { width: ENV_SIZE, height: ENV_SIZE, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let env_array = wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        };
        let env_storage_view = env_texture.create_view(&env_array);
        let env_view = env_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let shadow_pipeline = compute("Cloud Shadow", &march_pl, "cloud_shadow");

        // ── History ──────────────────────────────────────────────────────────
        // Its own bindings in the march's module (12 on), so neither layout has
        // to carry the other's.
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud Resolve BGL"),
            entries: &[
                tex_2d(12),
                tex_2d(13),
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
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
        let resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cloud Resolve PL"),
            bind_group_layouts: &[Some(&resolve_layout)],
            immediate_size: 0,
        });
        let resolve_pipeline = compute("Cloud Resolve", &resolve_pl, "cloud_resolve");
        let resolve_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Cloud Resolve Params"),
            size: std::mem::size_of::<ResolveParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let history_views = [Self::make_scatter(device, march_size), Self::make_scatter(device, march_size)];

        // ── Composite ────────────────────────────────────────────────────────
        let composite_layout = Self::composite_layout(device);
        let composite_pipeline = Self::composite_pipeline(device, shaders, &[Some(&composite_layout)], "fs_main");
        let over_water = (std::env::var("SOMNIUM_WATER_CLOUD_OVER").as_deref() == Ok("1"))
            .then(|| Self::over_water_pipeline(device, shaders, &composite_layout));

        Self {
            // §3: "Turning clouds, weather or decals on by default before the
            // profiler says so" is a declared non-goal of the phase.
            enabled: std::env::var("SOMNIUM_CLOUDS").as_deref() == Ok("1"),
            env_override: match std::env::var("SOMNIUM_CLOUDS").as_deref() {
                Ok("1") => Some(true),
                Ok("0") => Some(false),
                _ => None,
            },
            settings: CloudSettings::default(),
            storm: crate::pass::storm::Storm::default(),
            horizon_closure: 0.0,
            heap: 0.0,
            far_step: 0.0,
            far_fade: 0.0,
            storm_params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Cloud Storm"),
                size: std::mem::size_of::<crate::pass::storm::StormGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                // Zeroed: no bodies, no lights.
                mapped_at_creation: false,
            }),
            storm_cleared: true,
            jitter: std::env::var("SOMNIUM_CLOUD_JITTER").as_deref() != Ok("0"),
            upsample_depth_sigma: 0.002,
            sky_eye: crate::SkyEyeParams::default(),
            time: 0.0,
            base_view,
            detail_view,
            weather_view,
            weather_texture,
            scatter_view,
            shadow_view,
            shadow_params,
            sampler,
            cloud_params,
            noise_params,
            composite_params,
            noise_bind_group,
            base_pipeline,
            detail_pipeline,
            weather_pipeline,
            march_layout,
            march_bind_group: None,
            march_pipeline,
            env_layout,
            env_pipeline,
            env_bind_group: None,
            env_storage_view,
            env_view,
            env_generation: 0,
            env_at: 0.0,
            env_sun: glam::Vec3::ZERO,
            env_key: None,
            sun_moving: false,
            above_air: false,
            planet: [[0.0; 4]; 2],
            haze: [[0.0, 1.0, 0.0, 1.0], [0.0; 4]],
            shadow_pipeline,
            composite_layout,
            composite_bind_groups: [None, None],
            composite_pipeline,
            over_water,
            history_views,
            resolve_layout,
            resolve_bind_groups: [None, None],
            resolve_pipeline,
            resolve_params,
            history_index: 0,
            previous: None,
            history: std::env::var("SOMNIUM_CLOUD_HISTORY").as_deref() != Ok("0"),
            primary_view: true,
            composite_direct_bind_group: None,
            direct: false,
            composite_sampler,
            scene_size: (width, height),
            noise_ready: false,
            weather_key: None,
            weather_cpu: None,
            weather_painted: false,
            wind_offset: [0.0, 0.0],
            churn: 0.0,
            frame: 0,
            march_size,
        }
    }

    fn march_extent(width: u32, height: u32, divisor: u32) -> (u32, u32) {
        let divisor = divisor.clamp(1, 8);
        ((width / divisor).max(1), (height / divisor).max(1))
    }

    fn make_scatter(device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Cloud Scatter"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// The quarter-resolution buffer the march writes, in texels.
    pub fn march_size(&self) -> (u32, u32) {
        self.march_size
    }

    /// Rebuild the scene-sized resources. Both bind groups are dropped, so the
    /// next `ensure_bind_groups` rebuilds them against the new views.
    ///
    /// Also the path a **quality change** takes: the divisor is part of the
    /// extent, so raising quality is a resize, and calling this every frame is
    /// free when nothing moved.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let size = Self::march_extent(width, height, self.settings.resolution_divisor);
        if (width, height) != self.scene_size {
            // The depth view the groups bind was made again with the scene.
            self.scene_size = (width, height);
            self.march_bind_group = None;
            self.composite_bind_groups = [None, None];
            self.composite_direct_bind_group = None;
        }
        if size == self.march_size {
            return;
        }
        self.march_size = size;
        self.scatter_view = Self::make_scatter(device, size);
        self.history_views = [Self::make_scatter(device, size), Self::make_scatter(device, size)];
        self.march_bind_group = None;
        self.composite_bind_groups = [None, None];
        self.composite_direct_bind_group = None;
        self.resolve_bind_groups = [None, None];
        self.previous = None;
    }

    /// Forget the history: a new scene's sky owes nothing to the last one's.
    pub fn reset_history(&mut self) {
        self.previous = None;
    }

    /// Bind the atmosphere LUTs, the depth buffer and the froxel volume.
    ///
    /// Cheap to call every frame; only builds the groups once per resize.
    pub fn ensure_bind_groups(
        &mut self,
        device: &wgpu::Device,
        transmittance: &wgpu::TextureView,
        multiscatter: &wgpu::TextureView,
        lut_sampler: &wgpu::Sampler,
        depth: &wgpu::TextureView,
        volumetrics: &wgpu::TextureView,
    ) {
        if self.env_bind_group.is_none() {
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            self.env_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Cloud Sky Light BG"),
                layout: &self.env_layout,
                entries: &[
                    entry(0, self.cloud_params.as_entire_binding()),
                    entry(1, wgpu::BindingResource::TextureView(&self.base_view)),
                    entry(2, wgpu::BindingResource::TextureView(&self.detail_view)),
                    entry(3, wgpu::BindingResource::TextureView(&self.weather_view)),
                    entry(4, wgpu::BindingResource::Sampler(&self.sampler)),
                    entry(5, wgpu::BindingResource::TextureView(transmittance)),
                    entry(6, wgpu::BindingResource::TextureView(multiscatter)),
                    entry(7, wgpu::BindingResource::Sampler(lut_sampler)),
                    entry(16, wgpu::BindingResource::TextureView(&self.env_storage_view)),
                    entry(17, self.storm_params.as_entire_binding()),
                ],
            }));
        }
        if self.march_bind_group.is_none() {
            self.march_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Cloud March BG"),
                layout: &self.march_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.cloud_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.base_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.detail_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.weather_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(transmittance),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(multiscatter),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Sampler(lut_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.scatter_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(volumetrics),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: self.storm_params.as_entire_binding(),
                    },
                ],
            }));
        }
        for index in 0..2 {
            if self.composite_bind_groups[index].is_none() {
                self.composite_bind_groups[index] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Cloud Composite BG"),
                    layout: &self.composite_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.composite_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.history_views[index]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.composite_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: self.storm_params.as_entire_binding(),
                        },
                    ],
                }));
            }
            if self.resolve_bind_groups[index].is_none() {
                self.resolve_bind_groups[index] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Cloud Resolve BG"),
                    layout: &self.resolve_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: wgpu::BindingResource::TextureView(&self.scatter_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: wgpu::BindingResource::TextureView(&self.history_views[1 - index]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 14,
                            resource: wgpu::BindingResource::TextureView(&self.history_views[index]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 15,
                            resource: self.resolve_params.as_entire_binding(),
                        },
                    ],
                }));
            }
        }
        if self.composite_direct_bind_group.is_none() {
            self.composite_direct_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Cloud Composite BG (direct)"),
                layout: &self.composite_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.composite_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.scatter_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.composite_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.storm_params.as_entire_binding(),
                    },
                ],
            }));
        }
    }

    /// Advance the wind. Separate from `record` so a paused editor still shows
    /// a still sky rather than one that jumps when time resumes.
    pub fn advance_wind(&mut self, dt: f32) {
        self.wind_offset[0] += self.settings.wind[0] * dt;
        self.wind_offset[1] += self.settings.wind[1] * dt;
        // Wrapped at the weather map's period so the offset cannot grow until
        // it loses float precision — a sky that goes blocky after an hour.
        let period = self.settings.weather_scale.max(1.0);
        self.wind_offset[0] = self.wind_offset[0].rem_euclid(period);
        self.wind_offset[1] = self.wind_offset[1].rem_euclid(period);
        // The field churns: its noise rises through the layer at an eighth of the wind's speed, so heaps grow and
        // fade as they drift ("the clouds barely change shape", 26 Nov). A storm's sky boils, a calm one hardly
        // moves. Wrapped at the shape's period, where both the shape (1 repeat) and the detail (8) come round whole.
        let speed = (self.settings.wind[0].powi(2) + self.settings.wind[1].powi(2)).sqrt();
        self.churn = (self.churn + 0.125 * speed * dt).rem_euclid(self.settings.shape_scale.max(1.0));
    }

    /// `[centre_x, centre_z, extent, strength]` — what `shading.wgsl` needs to
    /// turn a world position into a cloud-shadow lookup.
    fn shadow_uniform(&self, camera_pos: glam::Vec3) -> [f32; 4] {
        shadow_uniform_for(self.enabled, self.settings, camera_pos)
    }

    /// Generate the noise volumes and, when its inputs changed, the weather
    /// map. Called from `record`; separated only for readability.
    fn ensure_fields(&mut self, encoder: &mut wgpu::CommandEncoder, queue: &wgpu::Queue) {
        let key = self.settings.weather_key();
        // A painted map is authored data. Regenerating it because a slider
        // moved would throw away work with no undo, so the generator stands
        // down once a brush has touched the field.
        let regenerate_weather = !self.weather_painted && self.weather_key != Some(key);
        if self.noise_ready && !regenerate_weather {
            return;
        }
        queue.write_buffer(
            &self.noise_params,
            0,
            bytemuck::bytes_of(&NoiseParams {
                coverage: self.settings.coverage.clamp(0.0, 3.0),
                cloud_type: self.settings.cloud_type.clamp(0.0, 1.0),
                precipitation: self.settings.precipitation.clamp(0.0, 1.0),
                #[allow(clippy::cast_precision_loss)]
                seed: (self.settings.seed % 4096) as f32,
                weather_metres: self.settings.weather_scale,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            }),
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Cloud Fields"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.noise_bind_group, &[]);
        if !self.noise_ready {
            pass.set_pipeline(&self.base_pipeline);
            let g = BASE_SIZE.div_ceil(4);
            pass.dispatch_workgroups(g, g, g);
            pass.set_pipeline(&self.detail_pipeline);
            let g = DETAIL_SIZE.div_ceil(4);
            pass.dispatch_workgroups(g, g, g);
        }
        pass.set_pipeline(&self.weather_pipeline);
        let g = WEATHER_SIZE.div_ceil(8);
        pass.dispatch_workgroups(g, g, 1);
        drop(pass);

        self.noise_ready = true;
        self.weather_key = Some(key);
    }

    /// Which weather-map texel a world XZ position falls in.
    ///
    /// Wrapped, not clamped: the map tiles across the world, so painting near
    /// the seam has to wrap with it or a stroke would pile up at the edge.
    fn weather_texel(&self, world_xz: [f32; 2]) -> [u32; 2] {
        let period = self.settings.weather_scale.max(1.0);
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        {
            let u = (world_xz[0] + self.wind_offset[0]).rem_euclid(period) / period;
            let v = (world_xz[1] + self.wind_offset[1]).rem_euclid(period) / period;
            [
                ((u * WEATHER_SIZE as f32) as u32).min(WEATHER_SIZE - 1),
                ((v * WEATHER_SIZE as f32) as u32).min(WEATHER_SIZE - 1),
            ]
        }
    }

    /// Stamp a soft brush into one channel of the weather map.
    ///
    /// `channel` is 0 coverage, 1 type, 2 precipitation. `delta` is signed, so
    /// the same call erases with a negative value — one gesture, two
    /// directions, which is how every paint tool in this editor already works.
    /// `radius_metres` is world-space, so a brush covers the same ground
    /// whatever the weather scale is.
    ///
    /// Returns the number of texels touched, which is what a caller needs in
    /// order to tell a no-op stroke from a real one.
    pub fn paint_weather(
        &mut self,
        queue: &wgpu::Queue,
        world_xz: [f32; 2],
        radius_metres: f32,
        channel: usize,
        delta: f32,
    ) -> usize {
        if channel > 2 || radius_metres <= 0.0 {
            return 0;
        }
        let period = self.settings.weather_scale.max(1.0);
        #[allow(clippy::cast_precision_loss)]
        let radius_texels = ((radius_metres / period) * WEATHER_SIZE as f32).max(1.0);
        let centre = self.weather_texel(world_xz);

        let map = self.weather_cpu.get_or_insert_with(|| {
            // The GPU map cannot be read back cheaply, so the first stroke
            // starts from a flat field rather than from the generated one and
            // says so by taking ownership: from here the map is authored.
            vec![[0, 0, 0, 255]; (WEATHER_SIZE * WEATHER_SIZE) as usize]
        });

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let r = radius_texels.ceil() as i32;
        let mut touched = 0;
        for dy in -r..=r {
            for dx in -r..=r {
                #[allow(clippy::cast_precision_loss)]
                let distance = f32::sqrt((dx * dx + dy * dy) as f32);
                if distance > radius_texels {
                    continue;
                }
                // Raised cosine falloff, so a stroke has no hard rim. A linear
                // edge shows as a ring the moment two strokes overlap.
                let falloff =
                    0.5 * (1.0 + f32::cos(distance / radius_texels * std::f32::consts::PI));
                #[allow(clippy::cast_possible_wrap)]
                let x = (centre[0] as i32 + dx).rem_euclid(WEATHER_SIZE as i32);
                #[allow(clippy::cast_possible_wrap)]
                let y = (centre[1] as i32 + dy).rem_euclid(WEATHER_SIZE as i32);
                #[allow(clippy::cast_sign_loss)]
                let index = (y as usize) * WEATHER_SIZE as usize + x as usize;
                let current = f32::from(map[index][channel]) / 255.0;
                let next = (current + delta * falloff).clamp(0.0, 1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    map[index][channel] = (next * 255.0 + 0.5) as u8;
                }
                touched += 1;
            }
        }
        if touched == 0 {
            return 0;
        }
        self.weather_painted = true;

        // Upload the whole map rather than a dirty rect. 512 squared at RGBA8
        // is 1 MB, a stroke that crosses the seam produces two disjoint rects,
        // and one full upload per stroke event is measurably nothing next to
        // the march it feeds.
        let map = self.weather_cpu.as_ref().expect("just inserted");
        queue.write_texture(
            self.weather_texture.as_image_copy(),
            bytemuck::cast_slice(map),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WEATHER_SIZE * 4),
                rows_per_image: Some(WEATHER_SIZE),
            },
            wgpu::Extent3d {
                width: WEATHER_SIZE,
                height: WEATHER_SIZE,
                depth_or_array_layers: 1,
            },
        );
        touched
    }

    /// Hand the weather field back to the procedural generator.
    ///
    /// The way out of "I painted the sky and now want the sliders back".
    pub fn clear_painted_weather(&mut self) {
        self.weather_cpu = None;
        self.weather_painted = false;
        self.weather_key = None;
    }

    /// Whether a brush has taken ownership of the weather field.
    pub fn weather_is_painted(&self) -> bool {
        self.weather_painted
    }

    /// March the clouds and rebuild the ground shadow field.
    ///
    /// Writes the shadow uniform unconditionally, including when the pass is
    /// disabled, so the shading pass always reads a truthful "no shadow"
    /// rather than a stale one.
    ///
    /// `inv_view_proj` is camera-relative: inverse(projection x the view's rotation alone). Through the
    /// absolute inverse every ray snapped to 2^-7 in ndc 13 km from the origin, the clouds' ~10 px blocks of
    /// one colour (Sunscar, 5 Nov 2026).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        inv_view_proj: glam::Mat4,
        camera_pos: glam::Vec3,
        sun_direction: glam::Vec3,
        sun_illuminance: glam::Vec3,
        volumetric_range: f32,
    ) {
        queue.write_buffer(
            &self.shadow_params,
            0,
            bytemuck::bytes_of(&self.shadow_uniform(camera_pos)),
        );
        if !self.enabled || self.march_bind_group.is_none() {
            self.previous = None;
            return;
        }
        // Before the bind group is borrowed: `ensure_fields` needs `&mut self`
        // and the borrow checker is right to insist the two do not overlap.
        self.ensure_fields(encoder, queue);
        if !(self.storm.is_empty() && self.storm_cleared) {
            queue.write_buffer(&self.storm_params, 0, bytemuck::bytes_of(&self.storm.pack()));
            self.storm_cleared = self.storm.is_empty();
        }

        let s = &self.settings;
        queue.write_buffer(
            &self.cloud_params,
            0,
            bytemuck::bytes_of(&CloudParams {
                inv_view_proj: inv_view_proj.to_cols_array_2d(),
                camera_pos: camera_pos.to_array(),
                layer_bottom: s.altitude.max(1.0),
                sun_direction: sun_direction.normalize_or_zero().to_array(),
                layer_thickness: s.thickness.max(1.0),
                sun_illuminance: sun_illuminance.to_array(),
                density: s.density.max(0.0),
                wind_offset: self.wind_offset,
                weather_scale: s.weather_scale.max(1.0),
                shape_scale: s.shape_scale.max(1.0),
                detail_strength: s.detail_strength.clamp(0.0, 1.0),
                phase_forward: s.phase_forward.clamp(0.0, 0.95),
                phase_backward: s.phase_backward.clamp(-0.95, 0.0),
                phase_blend: s.phase_blend.clamp(0.0, 1.0),
                ambient: s.ambient.max(0.0),
                precipitation: s.precipitation.clamp(0.0, 1.0),
                // The history settles a ray start that moves every frame, so
                // with it the start always moves. Without it the start moves
                // only when asked, frame-stable otherwise: no shimmer.
                jitter_enabled: f32::from(u8::from(self.jitter || (self.history && self.primary_view))),
                #[allow(clippy::cast_precision_loss)]
                frame: if s.temporal_jitter || (self.history && self.primary_view) {
                    (self.frame % 4096) as f32
                } else {
                    0.0
                },
                #[allow(clippy::cast_precision_loss)]
                max_steps: s.max_steps.clamp(8, 256) as f32,
                #[allow(clippy::cast_precision_loss)]
                light_steps: s.light_steps.clamp(1, 16) as f32,
                shadow_extent: s.shadow_extent.max(1.0),
                shadow_strength: s.shadow_strength.clamp(0.0, 1.0),
                max_distance: s.max_distance.max(1.0),
                volumetric_range,
                brightness: s.brightness.max(0.0),
                horizon_closure: self.horizon_closure.clamp(0.0, 1.0),
                heap: self.heap.clamp(0.0, 1.0),
                far_step: self.far_step.clamp(0.0, 0.2),
                far_fade: self.far_fade.max(0.0),
                above_air: f32::from(u8::from(self.above_air)),
                planet_direction: self.planet[0],
                planet_light: self.planet[1],
                churn: self.churn,
                thin: thin_sky(self.heap, self.settings.coverage.clamp(0.0, 3.0)),
                _churn_pad1: 0.0,
                _churn_pad2: 0.0,
                haze_a: self.haze[0],
                haze_b: self.haze[1],
            }),
        );
        #[allow(clippy::cast_precision_loss)]
        queue.write_buffer(
            &self.composite_params,
            0,
            bytemuck::bytes_of(&CompositeParams {
                inv_view_proj: inv_view_proj.to_cols_array_2d(),
                camera_pos: camera_pos.to_array(),
                layer_bottom: s.altitude.max(1.0),
                layer_top: s.altitude.max(1.0) + s.thickness.max(1.0),
                inv_low_size: [
                    1.0 / self.march_size.0 as f32,
                    1.0 / self.march_size.1 as f32,
                ],
                low_size: [self.march_size.0 as f32, self.march_size.1 as f32],
                depth_sigma: self.upsample_depth_sigma.max(0.0),
                _pad0: 0.0,
                _pad1: 0.0,
                eye_direction: self.sky_eye.direction.normalize_or_zero().to_array(),
                eye_tan_half_width: self.sky_eye.tan_half_width,
                eye_color: self.sky_eye.color.to_array(),
                eye_intensity: self.sky_eye.intensity,
                eye_shape: [self.sky_eye.openness, self.sky_eye.pupil, self.sky_eye.pulse_hz, self.sky_eye.glow],
                eye_time: self.time,
                eye_through: EYE_THROUGH_CLOUD,
                _pad2: 0.0,
                _pad3: 0.0,
            }),
        );

        // A secondary view leaves the primary view's history alone and
        // composites its own march as it comes.
        self.direct = !self.primary_view;
        // This frame writes the other history and reads the one last frame
        // wrote, through last frame's matrix.
        let view_proj = inv_view_proj.inverse();
        let keep = match self.previous {
            Some((_, eye)) if self.history && eye.distance(camera_pos) < CUT_METRES => HISTORY_KEEP,
            _ => 0.0,
        };
        if !self.direct {
            self.history_index ^= 1;
            queue.write_buffer(
                &self.resolve_params,
                0,
                bytemuck::bytes_of(&ResolveParams {
                    inv_view_proj: inv_view_proj.to_cols_array_2d(),
                    // Last frame's camera-relative matrix, moved by the camera's step (small, exact in f32).
                    prev_view_proj: self
                        .previous
                        .map_or(view_proj, |(m, eye)| m * glam::Mat4::from_translation(camera_pos - eye))
                        .to_cols_array_2d(),
                    camera_pos: camera_pos.to_array(),
                    keep,
                    layer_bottom: s.altitude.max(1.0),
                    layer_top: s.altitude.max(1.0) + s.thickness.max(1.0),
                    max_distance: s.max_distance.max(1.0),
                    _pad0: 0.0,
                }),
            );
            self.previous = Some((view_proj, camera_pos));
        }

        let bind_group = self.march_bind_group.as_ref().expect("checked above");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Cloud March"),
            timestamp_writes: None,
        });
        // The sky light's clouds: when the sky changed, and every few seconds as the deck drifts. The IBL reads the
        // cube next frame, once this encoder has run (`sky_light_clouds`).
        // A running clock moves the sun every frame: the capture keeps the sun it was marched under until it has
        // turned a quarter degree, so the key changes then and not on every frame.
        let sun_now = sun_direction.normalize_or_zero();
        let sun_key = match self.env_key {
            Some((_, marched)) if self.sun_moving && glam::Vec3::from(marched).dot(sun_now) >= ENV_MOVING_SUN_COS => marched,
            _ => sun_now.to_array(),
        };
        let env_key = Some((self.settings, sun_key));
        if let Some(env) = self.env_bind_group.as_ref()
            && (self.env_key != env_key || self.env_generation == 0 || super::ibl::light_cut(self.env_sun, sun_illuminance) || !(0.0..ENV_REFRESH_SECONDS).contains(&(self.time - self.env_at)))
        {
            pass.set_bind_group(0, env, &[]);
            pass.set_pipeline(&self.env_pipeline);
            pass.dispatch_workgroups(ENV_SIZE.div_ceil(8), ENV_SIZE.div_ceil(8), 6);
            self.env_key = env_key;
            self.env_at = self.time;
            self.env_sun = sun_illuminance;
            self.env_generation += 1;
        }
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_pipeline(&self.march_pipeline);
        pass.dispatch_workgroups(
            self.march_size.0.div_ceil(8),
            self.march_size.1.div_ceil(8),
            1,
        );
        if let Some(resolve) = self.resolve_bind_groups[self.history_index].as_ref().filter(|_| !self.direct) {
            pass.set_bind_group(0, resolve, &[]);
            pass.set_pipeline(&self.resolve_pipeline);
            pass.dispatch_workgroups(
                self.march_size.0.div_ceil(8),
                self.march_size.1.div_ceil(8),
                1,
            );
            pass.set_bind_group(0, bind_group, &[]);
        }
        pass.set_pipeline(&self.shadow_pipeline);
        let g = SHADOW_SIZE.div_ceil(8);
        pass.dispatch_workgroups(g, g, 1);
        drop(pass);

        self.frame = self.frame.wrapping_add(1);
    }

    /// The sky light's cloud cube (6 layers, `ENV_SIZE` square: in-scattered light and transmittance per direction).
    pub fn sky_light_view(&self) -> &wgpu::TextureView {
        &self.env_view
    }

    /// Which capture the sky light's cube holds, when the clouds are on and one has been marched: the IBL
    /// regenerates when this changes.
    pub fn sky_light_clouds(&self) -> Option<u64> {
        (self.enabled && self.env_generation > 0).then_some(self.env_generation)
    }

    fn composite_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud Composite BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // The storm's bodies: ground they stand in front of takes them (`storm_entry`).
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    }

    fn composite_pipeline(
        device: &wgpu::Device,
        shaders: &crate::shaders::Shaders,
        layouts: &[Option<&wgpu::BindGroupLayout>],
        entry: &str,
    ) -> wgpu::RenderPipeline {
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds_composite.wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                shaders.source_or_panic("clouds_composite.wgsl").into(),
            ),
        });
        let composite_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Cloud Composite PL"),
            bind_group_layouts: layouts,
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Cloud Composite"),
            layout: Some(&composite_pl),
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some(entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format: super::postprocess::HDR_FORMAT,
                    // `dst = scatter + dst * transmittance`, which is the whole
                    // composite. Premultiplied inscatter in RGB and
                    // transmittance in A is what makes it a fixed-function
                    // blend with no destination read.
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::SrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::COLOR,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    /// `SOMNIUM_WATER_CLOUD_OVER=1` (lane engine, 25 Dec 2026): the clouds laid over the water's pixels too, by the
    /// water's own distance (clouds_composite.wgsl `fs_over_water`), and the layout its surface target binds at group 1.
    fn over_water_pipeline(
        device: &wgpu::Device,
        shaders: &crate::shaders::Shaders,
        composite_layout: &wgpu::BindGroupLayout,
    ) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        let water = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Cloud Over Water BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline = Self::composite_pipeline(device, shaders, &[Some(composite_layout), Some(&water)], "fs_over_water");
        (water, pipeline)
    }

    /// Builds the over-water pipeline on a device, for the test that asks for one as the game does.
    #[cfg(test)]
    pub(crate) fn build_over_water(device: &wgpu::Device, shaders: &crate::shaders::Shaders) {
        Self::over_water_pipeline(device, shaders, &Self::composite_layout(device));
    }

    /// Composite the marched buffer over the HDR target.
    ///
    /// Separate from `record` because it must run inside a render pass and
    /// after the shading pass has drawn the sky, while the march wants to be a
    /// compute dispatch that can overlap with whatever precedes it.
    pub fn composite(&self, encoder: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView) {
        self.lay(encoder, hdr, &self.composite_pipeline, None);
    }

    /// The same clouds over the water, once it is drawn: `surface` is what its first pass left. Nothing unless
    /// `SOMNIUM_WATER_CLOUD_OVER=1`.
    pub fn composite_over_water(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        surface: &wgpu::TextureView,
    ) {
        let Some((layout, pipeline)) = &self.over_water else {
            return;
        };
        let water = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cloud Over Water BG"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(surface) }],
        });
        self.lay(encoder, hdr, pipeline, Some(&water));
    }

    fn lay(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        hdr: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        water: Option<&wgpu::BindGroup>,
    ) {
        if !self.enabled {
            return;
        }
        let chosen = if self.direct {
            self.composite_direct_bind_group.as_ref()
        } else {
            self.composite_bind_groups[self.history_index].as_ref()
        };
        let Some(bind_group) = chosen else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Cloud Composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        if let Some(water) = water {
            pass.set_bind_group(1, water, &[]);
        }
        pass.draw(0..3, 0..1);
    }
}

/// `[centre_x, centre_z, extent, strength]`, as a free function so it can be
/// exercised without a GPU device.
fn shadow_uniform_for(enabled: bool, settings: CloudSettings, camera_pos: glam::Vec3) -> [f32; 4] {
    if enabled && settings.shadow_strength > 0.0 {
        [
            camera_pos.x,
            camera_pos.z,
            settings.shadow_extent.max(1.0),
            settings.shadow_strength.clamp(0.0, 1.0),
        ]
    } else {
        // Strength zero is what makes the shading pass ignore the texture
        // entirely, so a disabled cloud pass costs one uniform write.
        [0.0, 0.0, 1.0, 0.0]
    }
}

/// How far `slab_density` cuts a heap where the field's cover is thin: whole in a sky of up to 0.60, nothing from 0.85 and
/// nothing on an unheaped deck.
fn thin_sky(heap: f32, coverage: f32) -> f32 {
    let full = ((coverage - 0.60) / 0.25).clamp(0.0, 1.0);
    heap.clamp(0.0, 1.0) * (1.0 - full * full * (3.0 - 2.0 * full))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_thin_heaped_sky_is_cut() {
        assert_eq!(thin_sky(0.0, 0.45), 0.0);
        assert_eq!(thin_sky(1.0, 0.45), 1.0);
        assert_eq!((thin_sky(1.0, 0.85), thin_sky(1.0, 3.0)), (0.0, 0.0));
        assert!((0..30).all(|i| thin_sky(1.0, 0.1 * i as f32) >= thin_sky(1.0, 0.1 * (i + 1) as f32)));
    }

    #[test]
    fn params_keep_rust_and_wgsl_uniform_alignment() {
        assert_eq!(std::mem::size_of::<CloudParams>() % 16, 0);
        assert_eq!(std::mem::size_of::<NoiseParams>() % 16, 0);
        assert_eq!(std::mem::size_of::<CompositeParams>() % 16, 0);
        assert_eq!(std::mem::size_of::<ResolveParams>() % 16, 0);
    }

    /// The weather map costs a 512² dispatch, so it must regenerate when its
    /// inputs change and never when only the wind moved.
    #[test]
    fn the_weather_key_tracks_only_what_the_map_is_built_from() {
        let base = CloudSettings::default();
        let mut windy = base;
        windy.wind = [90.0, -3.0];
        assert_eq!(base.weather_key(), windy.weather_key());

        let mut cloudier = base;
        cloudier.coverage += 0.01;
        assert_ne!(base.weather_key(), cloudier.weather_key());

        let mut reseeded = base;
        reseeded.seed += 1;
        assert_ne!(base.weather_key(), reseeded.weather_key());
    }

    /// A disabled pass must publish "no shadow", not a stale field: the
    /// shading pass reads this uniform whether or not the clouds ran, and a
    /// stale strength would leave the ground darkened by clouds that are no
    /// longer being drawn.
    #[test]
    fn the_shadow_uniform_is_neutral_unless_the_pass_is_on() {
        let settings = CloudSettings {
            shadow_strength: 1.0,
            shadow_extent: 3000.0,
            ..CloudSettings::default()
        };
        let camera = glam::Vec3::new(120.0, 8.0, -40.0);

        let on = shadow_uniform_for(true, settings, camera);
        assert_eq!(on, [120.0, -40.0, 3000.0, 1.0]);

        let off = shadow_uniform_for(false, settings, camera);
        assert_eq!(off[3], 0.0, "strength zero is what makes shading ignore it");
        assert!(
            off[2] > 0.0,
            "extent must stay positive or the lookup divides by zero"
        );

        let unshadowed = shadow_uniform_for(
            true,
            CloudSettings {
                shadow_strength: 0.0,
                ..settings
            },
            camera,
        );
        assert_eq!(unshadowed[3], 0.0);
    }

    #[test]
    fn the_march_runs_at_a_quarter_of_the_scene() {
        assert_eq!(CloudPass::march_extent(1920, 1080, 4), (480, 270));
        // Never zero, however small the window gets: a zero dispatch is a
        // validation error, not a no-op.
        assert_eq!(CloudPass::march_extent(2, 2, 4), (1, 1));
        // The authored quality setting is what moves it, and it is clamped so
        // no scene value can ask for a target bigger than the screen or for a
        // division by zero.
        assert_eq!(CloudPass::march_extent(1920, 1080, 1), (1920, 1080));
        assert_eq!(CloudPass::march_extent(1920, 1080, 2), (960, 540));
        assert_eq!(CloudPass::march_extent(1920, 1080, 0), (1920, 1080));
        assert_eq!(CloudPass::march_extent(1920, 1080, 99), (240, 135));
    }

    /// The brush stamp, exercised without a device.
    ///
    /// `paint_weather` needs a queue only for the upload; the arithmetic that
    /// decides *what* it writes is this, and it is the half that can be wrong
    /// in a way a screenshot does not show.
    fn stamp(
        map: &mut [[u8; 4]],
        centre: [u32; 2],
        radius_texels: f32,
        channel: usize,
        delta: f32,
    ) -> usize {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let r = radius_texels.ceil() as i32;
        let mut touched = 0;
        for dy in -r..=r {
            for dx in -r..=r {
                #[allow(clippy::cast_precision_loss)]
                let distance = f32::sqrt((dx * dx + dy * dy) as f32);
                if distance > radius_texels {
                    continue;
                }
                let falloff =
                    0.5 * (1.0 + f32::cos(distance / radius_texels * std::f32::consts::PI));
                #[allow(clippy::cast_possible_wrap)]
                let x = (centre[0] as i32 + dx).rem_euclid(WEATHER_SIZE as i32);
                #[allow(clippy::cast_possible_wrap)]
                let y = (centre[1] as i32 + dy).rem_euclid(WEATHER_SIZE as i32);
                #[allow(clippy::cast_sign_loss)]
                let index = (y as usize) * WEATHER_SIZE as usize + x as usize;
                let current = f32::from(map[index][channel]) / 255.0;
                let next = (current + delta * falloff).clamp(0.0, 1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    map[index][channel] = (next * 255.0 + 0.5) as u8;
                }
                touched += 1;
            }
        }
        touched
    }

    #[test]
    fn a_brush_is_strongest_at_its_centre_and_zero_at_its_rim() {
        let mut map = vec![[0_u8, 0, 0, 255]; (WEATHER_SIZE * WEATHER_SIZE) as usize];
        let centre = [100_u32, 100];
        let touched = stamp(&mut map, centre, 8.0, 0, 1.0);
        assert!(touched > 0);

        let at = |x: u32, y: u32| map[(y as usize) * WEATHER_SIZE as usize + x as usize][0];
        assert_eq!(at(100, 100), 255, "the centre takes the full delta");
        assert!(
            at(104, 100) > 0 && at(104, 100) < 255,
            "the middle is partial"
        );
        // The rim is exactly zero, which is what stops two overlapping strokes
        // showing a ring where their edges meet.
        assert_eq!(at(108, 100), 0);
        assert_eq!(at(120, 100), 0, "outside the radius is untouched");
    }

    #[test]
    fn a_negative_delta_erases_what_a_positive_one_painted() {
        let mut map = vec![[0_u8, 0, 0, 255]; (WEATHER_SIZE * WEATHER_SIZE) as usize];
        stamp(&mut map, [40, 40], 6.0, 0, 1.0);
        stamp(&mut map, [40, 40], 6.0, 0, -1.0);
        let at = |x: u32, y: u32| map[(y as usize) * WEATHER_SIZE as usize + x as usize][0];
        assert_eq!(
            at(40, 40),
            0,
            "an equal and opposite stroke returns to zero"
        );
    }

    #[test]
    fn a_brush_only_touches_the_channel_it_was_given() {
        let mut map = vec![[0_u8, 0, 0, 255]; (WEATHER_SIZE * WEATHER_SIZE) as usize];
        stamp(&mut map, [10, 10], 4.0, 2, 1.0);
        let texel = map[10 * WEATHER_SIZE as usize + 10];
        assert_eq!(texel[0], 0, "coverage untouched");
        assert_eq!(texel[1], 0, "type untouched");
        assert_eq!(texel[2], 255, "precipitation painted");
    }

    /// The map tiles across the world, so a stroke at the seam must wrap with
    /// it rather than piling up against an edge that does not exist.
    #[test]
    fn a_stroke_at_the_seam_wraps_instead_of_clamping() {
        let mut map = vec![[0_u8, 0, 0, 255]; (WEATHER_SIZE * WEATHER_SIZE) as usize];
        stamp(&mut map, [0, 0], 4.0, 0, 1.0);
        let at = |x: u32, y: u32| map[(y as usize) * WEATHER_SIZE as usize + x as usize][0];
        assert!(at(0, 0) > 0);
        assert!(
            at(WEATHER_SIZE - 1, 0) > 0,
            "the stroke must appear on the far side of the seam"
        );
        assert!(at(0, WEATHER_SIZE - 1) > 0);
    }

    /// Wind must wrap, or the offset grows until a float cannot represent a
    /// metre and the sky goes blocky after an hour of play.
    #[test]
    fn wind_wraps_at_the_weather_period() {
        let settings = CloudSettings::default();
        let period = settings.weather_scale;
        let mut offset = 0.0_f32;
        for _ in 0..10_000 {
            offset = (offset + settings.wind[0] * 1.0).rem_euclid(period);
        }
        assert!(offset >= 0.0 && offset < period, "offset {offset}");
    }
}
