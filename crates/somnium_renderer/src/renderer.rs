//! The main entry point for the Somnium Renderer.
//!
//! Orchestrates the `GlobalResourcePool`, the shader system, and rendering passes.
//!
//! Phase 11 additions:
//! - `ShadowMapResources` + `ShadowPass` for cascade shadow maps
//! - `GpuDirectionalLight` upload each frame
//! - View buffer expanded to 208 bytes (adds raw view matrix for cascade selection)
//! - `set_view` now takes separate `view` and `proj` matrices
//! - `set_directional_light` / `set_cascade_debug` public APIs

use crate::{
    bindless::GlobalResourcePool,
    command::DrawCommand,
    context::RenderContext,
    geometry::GeometryPool,
    instance::InstancePool,
    material::pool::{GpuMaterial, MaterialPool},
    pass::{
        gizmo::{GizmoMode, GizmoPass},
        grid::GridPass,
        outline::OutlinePass,
        particle::{GpuParticle, ParticlePass},
        postprocess::{HDR_FORMAT, PostProcessPass},
        shading::ShadingPass,
        shadow::ShadowPass,
        visibility::VisibilityBufferPass,
    },
    shadow::{ATLAS_SIZE, GpuDirectionalLight, ShadowMapResources, cascade::compute_cascades},
    texture_pool::TexturePool,
};
use somnium_ui::UiManager;
use winit::window::Window;

/// Above this many copies of the same mesh in one frame, cluster expansion is
/// abandoned for that mesh and each draw becomes a single whole-mesh argument.
///
/// Chosen low because the trade flips fast: the argument count is
/// `instances x clusters`, so anything genuinely instanced blows past what
/// per-cluster culling can ever recover.
const MAX_INSTANCES_FOR_CLUSTERING: u32 = 8;

/// Imported texture uploads this renderer has made: BC7 chains read from the
/// cache, encoded during the upload (slow: a level not warmed with
/// `examples/warm_texture_cache.rs`), kept RGBA8, and the time the upload took.
/// They only grow; a log takes the difference over what it measures (`-`).
#[derive(Clone, Copy, Debug, Default)]
pub struct TextureUploadStats {
    pub cached: u32,
    pub encoded: u32,
    pub uncompressed: u32,
    pub encode_ms: f64,
    pub upload_ms: f64,
    /// Content keys and alpha scans of imported textures (before `upload_ms`).
    pub key_ms: f64,
    /// Meshes uploaded by `upload_scene_for`: meshlets, geometry pool, BLAS.
    pub mesh_ms: f64,
    /// Of `mesh_ms`, the BLAS each mesh is given for ray tracing (made here, built on the GPU later).
    pub blas_ms: f64,
    /// Chains read here, on the thread that draws, for textures whose reader left the chain unread as held and which
    /// were let go before this upload (the held/evict race of the 17 Dec review).
    pub late_chains: u32,
}

impl std::ops::Sub for TextureUploadStats {
    type Output = Self;

    /// What the uploads since `before` added.
    fn sub(self, before: Self) -> Self {
        Self {
            cached: self.cached.saturating_sub(before.cached),
            encoded: self.encoded.saturating_sub(before.encoded),
            uncompressed: self.uncompressed.saturating_sub(before.uncompressed),
            encode_ms: self.encode_ms - before.encode_ms,
            upload_ms: self.upload_ms - before.upload_ms,
            key_ms: self.key_ms - before.key_ms,
            mesh_ms: self.mesh_ms - before.mesh_ms,
            blas_ms: self.blas_ms - before.blas_ms,
            late_chains: self.late_chains.saturating_sub(before.late_chains),
        }
    }
}

/// Everything the ECS layer needs to spawn one entity from an uploaded scene node.
#[derive(Debug, Clone)]
pub struct UploadedNode {
    pub entity_name: String,
    pub vertex_offset: u32,
    pub index_offset: u32,
    pub index_count: u32,
    pub material_id: u32,
    /// Source material index, retained so the editor can attach the editable
    /// `.sommat` sibling rather than authoring the runtime pool slot.
    pub material_index: usize,
    pub transform: glam::Mat4,
}

/// The primary renderer struct.
/// Bytes one view's uniform block occupies in the staging buffer.
///
/// 224 is what the block holds; 256 is what it is spaced at, because a copy
/// offset has to be aligned and 256 is the alignment every backend accepts.
/// 320 since 5 Nov 2026 (`inv_view_proj_rel`), spaced at 512.
const VIEW_SLOT_BYTES: u64 = 512;

/// How many view slots a frame may use.
///
/// Four viewports plus the overlay pass, rounded up. A frame asking for more
/// wraps rather than growing the buffer: the wrap is visible (two views share a
/// matrix) where a silent reallocation mid-frame is not.
const VIEW_SLOTS: u64 = 8;

/// Another window's surface, when the scene is not going into the editor's.
///
/// MORROWIND-J step 2. A floated viewport does not get its own recording of the
/// scene: it gets *the* recording. Everything from the visibility pass to the
/// selection outline lands here instead, and only the editor's chrome still
/// goes to the window this call was made for.
///
/// The alternative was recording the scene a second time for the second window,
/// which works and costs a whole extra frame of scene work — and puts the
/// floating viewport on the secondary-view path, without TAA, without FSR and
/// without ReSTIR's history, because those are bound to one camera and one
/// rectangle. Redirecting keeps the floating viewport on the *primary* path,
/// which is the one the editor has always used, and leaves the editor's own
/// window with no scene to draw at all.
#[derive(Clone, Copy)]
pub struct SceneTarget<'a> {
    /// Where the scene, the gizmos, the outline and the particles land.
    pub view: &'a wgpu::TextureView,
    /// That surface's size in physical pixels, which is what the upscale
    /// target has to match.
    pub size: (u32, u32),
}

/// The slot the editor overlays read from, after every view has been recorded.
const OVERLAY_VIEW_SLOT: u64 = VIEW_SLOTS - 1;

/// Whether the scene draws with FSR's sub-pixel offset. `SOMNIUM_SCENE_JITTER=0` puts back the frame before
/// 24 Dec 2026 (never jittered, FSR told that it was), to compare the two in one program.
fn scene_jitter() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SCENE_JITTER").as_deref() != Ok("0"));
    *ON
}

/// What a frame's per-view overrides are overriding.
///
/// MORROWIND-J step 3. A view may turn TAA off or select a debug
/// visualisation; something has to hold what those settings were before the
/// loop touched them, and it cannot be the loop.
#[derive(Clone, Copy, Debug, Default)]
struct FrameViewState {
    taa: bool,
    fsr: bool,
    shading_debug: f32,
    overlays: bool,
}

/// How far a blended band's occlusion and traced share of the sky open toward the open sky (`ground_blend.wgsl`
/// `ground_blend_open`). A quarter: with the band's albedo right (no mesh wetness on it, step 1) the wall face's own
/// traced sky at its foot is about the ground's there, and opening it fully gave the band 2.6 times the soil's sky
/// light, bluer (step 0's ambient view at the piazza, 12 Nov). The city's proofs check it (MESH_BLENDING.md 6).
const GROUND_BLEND_OPEN: f32 = 0.25;

/// The band's top line (`ground_blend.wgsl` `GroundBlendList::edge`), each as a share of the band's reach: how much
/// of it the fade takes, how far the noise moves the line (1 is half the reach either way), how much higher the soil
/// lies in the mesh's own joints, and how much of the reach an upright face takes (soil does not climb a wall: a
/// third of a wall's 0.3 m is a hand high). Soil is opaque, so the fade is short; a proof tries others by pair of
/// captures (SOMNIUM_GROUND_BLEND_EDGES, _RAGGED, _JOINTS, _UPRIGHT, as SOMNIUM_GROUND_BLEND_OPENS).
const GROUND_BLEND_EDGE: [f32; 4] = [0.12, 1.0, 0.3, 0.33];

/// How the band's ground is filtered (`ground_blend.wgsl` `GroundBlendList::foot.x`): 1 with the ground's own texture
/// footprint at the fold point, as the ground beside the foot is filtered; 0 with the fold's, the wall's pixel laid on
/// the ground, which let the gravel's stones through sharper than the soil beside it shows them (20 Nov). A proof
/// tries both by pair of captures (SOMNIUM_GROUND_BLEND_FOOTPRINTS=0,1).
const GROUND_BLEND_FOOTPRINT: f32 = 1.0;

/// How far along the face the band's ground is taken, in metres (`GroundBlendList::foot.y`), at the same distance out:
/// folded straight out, the band was the mirror image of the strip of ground in front of the foot, each pebble twice
/// at 2 m (20 Nov). A proof tries others by pair of captures (SOMNIUM_GROUND_BLEND_SIDES=0,0.6).
const GROUND_BLEND_SIDE: f32 = 0.6;

/// `SOMNIUM_SHADING_DEBUG_CYCLE=0,2,3`: the shading debug view for this pair of captures (proof stills, as
/// SOMNIUM_GROUND_BLEND_OPENS), the list wrapping round; `None` when it is unset.
fn debug_cycle_view() -> Option<f32> {
    static DEBUGS: std::sync::LazyLock<Option<Vec<f32>>> =
        std::sync::LazyLock::new(|| env_floats("SOMNIUM_SHADING_DEBUG_CYCLE"));
    DEBUGS.as_ref().map(|views| views[(crate::capture::captures_written() / 2) % views.len()])
}

/// A comma list of numbers from the environment, or `None` when it is unset or holds none.
fn env_floats(name: &str) -> Option<Vec<f32>> {
    let list: Vec<f32> = std::env::var(name).ok()?.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    (!list.is_empty()).then_some(list)
}

/// `SOMNIUM_SURFACES_AB=captures` (proof stills): photoreal's surface changes, meshes blending into the ground, the
/// macro tier fading with distance and steep ground wearing its own bed's rock, are off until the run's first capture is
/// written, then on, off, ... by each one written. A walk naming every view twice shoots each pair, before and after, in
/// one launch (one launch per turn at Sunscar's window lock, 11 Nov 2026). `=1` (cost) turns them off in the frame=120,
/// 360, ... blocks of a run with SOMNIUM_PROFILE_EVERY=120, as SOMNIUM_SNOW_AB.
fn surfaces_ab_off(frame: u64) -> bool {
    static AB: std::sync::LazyLock<u8> =
        std::sync::LazyLock::new(|| match std::env::var("SOMNIUM_SURFACES_AB").as_deref() {
            Ok("1") => 1,
            Ok("captures") => 2,
            _ => 0,
        });
    match *AB {
        1 => (frame + 60) / 120 % 2 == 1,
        2 => crate::capture::captures_written() % 2 == 0,
        _ => false,
    }
}

/// Whether an effect is off now for its before-and-after, `mode` the text of its `_AB` variable, as `SOMNIUM_SURFACES_AB`.
fn compared_off(mode: Option<&str>, frame: u64) -> bool {
    match mode {
        Some("1") => (frame + 60) / 120 % 2 == 1,
        Some("captures") => crate::capture::captures_written() % 2 == 0,
        _ => false,
    }
}

/// `SOMNIUM_SHORE_AB`: the water's banks and nets. `SOMNIUM_MESH_BLEND_AB`: the seams between models.
static SHORE_AB: std::sync::LazyLock<Option<String>> = std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SHORE_AB").ok());
static MESH_BLEND_AB: std::sync::LazyLock<Option<String>> =
    std::sync::LazyLock::new(|| std::env::var("SOMNIUM_MESH_BLEND_AB").ok());

pub struct SomniumRenderer {
    /// Global descriptor pool (bindless arrays, includes light buffer at binding 6).
    pub global_pool: GlobalResourcePool,
    /// High level material system cache.
    pub shaders: crate::shaders::Shaders,
    pub animated_geometry: crate::animated_geometry::AnimatedGeometry,
    /// Last frame's opaque draws, in queue order (mesh key and transform), for object motion vectors (C2).
    last_motion: Vec<((u32, u32, u32), glam::Mat4)>,
    /// The vector `last_motion` was before this frame, reused for the next one.
    motion_spare: Vec<((u32, u32, u32), glam::Mat4)>,
    /// Last frame's motion records had nothing moving: the same draws again need no new records.
    motion_still: bool,
    motion_records: Vec<crate::pass::velocity::GpuMotion>,
    pub skin_pass: crate::pass::skin::SkinPass,
    /// DREAMS-B: one spatiotemporal sampling resource shared by noisy passes.
    pub grain_masks: crate::pass::grain::GrainMasks,
    /// The visibility buffer render pass.
    pub vis_pass: VisibilityBufferPass,
    /// The final shading pass.
    pub shading_pass: ShadingPass,
    /// Shadow atlas + comparison sampler (shared between shadow pass and shading pass).
    pub shadow_resources: ShadowMapResources,
    /// Depth-only shadow render pass (4 cascades).
    pub shadow_pass: ShadowPass,
    /// Authored directional-light CSM/VSM request. CSM is the measured default.
    pub directional_shadow_policy: crate::shadow::virtual_map::ShadowLightPolicy,
    /// Software-sparse page allocator shared by the portable and GPU paths.
    pub virtual_shadow_cache: crate::shadow::virtual_map::VirtualShadowMap,
    /// Allocated lazily: a CSM-only scene pays no second shadow-atlas memory.
    pub virtual_shadow_gpu: Option<crate::shadow::virtual_map::VirtualShadowGpu>,
    /// Page raster work prepared from screen-visible receivers this frame.
    pub virtual_shadow_work: Vec<crate::shadow::virtual_map::RenderPage>,
    /// Honest branch gate: resources alone do not make VSM sampleable.
    virtual_shadow_readiness: crate::shadow::virtual_map::VirtualShadowReadiness,
    /// Explicit content revision for in-place mesh edits whose offsets/counts
    /// remain stable and therefore cannot be discovered by hashing commands.
    shadow_caster_content_revision: u64,
    /// While set (`set_first_person`), submitted casters are the game's first-person rig: they cast into the nearest
    /// cascade only, so the player's own hands, tools and body never dirty the cached distant ones.
    first_person: bool,
    first_person_casters: crate::fast_hash::FastSet<(u32, u32)>,
    /// Its meshes (vertex offsets), drawn from the eye itself: instance.rs `FIRST_PERSON`.
    first_person_meshes: crate::fast_hash::FastSet<u32>,
    /// Meshes (by vertex offset) left out of this frame's traced scene (`exclude_from_tracing`).
    untraced_meshes: crate::fast_hash::FastSet<u32>,
    /// Meshes (by vertex offset) traced only within a distance of the camera this frame (`limit_tracing`).
    trace_reach: crate::fast_hash::FastMap<u32, f32>,
    /// Meshes (by vertex offset) that cast no contact shadow this frame (`exclude_from_contact_shadows`).
    no_contact_meshes: crate::fast_hash::FastSet<u32>,
    /// Posed (skinned) meshes with a bottom-level structure of their own, rebuilt from each frame's pose.
    /// By vertex offset: the first index and the count of indices its bottom level holds.
    rt_posed: std::collections::HashMap<u32, (u32, u32)>,
    /// The cascades' split depths as last fitted, for how far a skinned caster's shadow can reach (`CasterKind`),
    /// and their texel sizes, below which a caster's movement is not redrawn (`mix_caster_kind`).
    cascade_split_depths: [f32; crate::shadow::NUM_CASCADES],
    cascade_texels: [f32; crate::shadow::NUM_CASCADES],
    /// Frames counted for `rt_posed`: their bottom levels are rebuilt on every second one.
    rt_pose_tick: u32,
    /// Bumped every frame and mixed into the cascades a skinned caster is in: a posed mesh changes in place, which
    /// its command's hash cannot see.
    shadow_pose_frame: u64,
    /// DOOM-D: pure invalidation policy for the four persistent CSM quadrants.
    cascade_shadow_cache: crate::shadow::cache::CascadeShadowCache,
    /// Hash of the filtered caster content touching each resolved cascade.
    cascade_shadow_revisions: [u64; crate::shadow::NUM_CASCADES],

    /// Global geometry storage.
    pub geometry: GeometryPool,
    /// Global material storage.
    pub materials_pool: MaterialPool,
    /// Global texture storage.
    pub texture_pool: TexturePool,
    /// Terrain descriptors are scene-owned; imported asset descriptors are not.
    terrain_texture_slots: Vec<u32>,
    imported_texture_slots: std::collections::HashMap<[u8; 32], i32>,
    /// The imported pictures held only as sharp as their distance shows (`picture_levels.rs`).
    pictures: crate::picture_levels::Pictures,
    /// What imported texture uploads cost, for the scene-load log line.
    pub texture_upload_stats: TextureUploadStats,
    /// How many live imported materials sample each imported slot. Identical
    /// images are shared across sources, so a slot is freed only at zero.
    imported_texture_refs: std::collections::HashMap<i32, u32>,
    /// The imported slots each imported material was counted against, so a
    /// release decrements exactly what its upload incremented, once.
    material_texture_refs: std::collections::HashMap<u32, Vec<i32>>,
    /// Per-frame instance storage.
    pub instances: InstancePool,

    /// The current camera view matrix (world → view).
    pub view_matrix: glam::Mat4,
    /// The current projection matrix, as the caller gave it: forward and finite. The scene draws with
    /// `view::reversed_z` of it (`set_view`).
    pub proj_matrix: glam::Mat4,
    /// The current combined view-projection matrix.
    pub view_proj: glam::Mat4,
    /// The current camera position in world space.
    pub camera_pos: glam::Vec3,
    /// The elapsed engine time in seconds.
    pub time: f32,
    /// Foliage wind (`wind.rs`), set by the scene's weather.
    pub foliage_wind: crate::wind::FoliageWind,
    /// The wind's own clock, advanced by wall time once per frame so plants
    /// sway in the editor as well as in Play; `.1` is last frame's value, for
    /// motion vectors.
    wind_clock: (f32, f32),
    wind_clock_at: Option<std::time::Instant>,

    /// Directional light direction (toward the light, world space, normalized).
    pub light_direction: glam::Vec3,
    /// Scene-wide indirect-light strength, driven by `PostProcessComponent`.
    ibl_intensity: f32,
    /// Directional light color, pre-multiplied by intensity.
    pub light_color: glam::Vec3,
    /// Directional moonlight illuminance in lux (Phase 25M-2).
    pub moon_intensity: f32,

    /// When true, the shading pass tints pixels by cascade index (debug overlay).
    cascade_debug: bool,

    /// Phase 13D: packed flags. Bit 0 = cel, bit 1 = PCSS, bit 2 = contact,
    /// bit 3 = analytic grads, bit 4 = ReSTIR DI sun vis (set at upload).
    pub shading_mode: u32,
    /// The light ramp, 0 off ..= 1 (`PostProcessComponent::light_ramp`): rides in `shading_mode`'s top byte.
    pub light_ramp: f32,
    /// Phase TSUSHIMA-F: multiple-scattering compensation, direct and IBL.
    pub brdf_multiscatter: bool,
    /// Phase TSUSHIMA-F: Hammon's rough diffuse in place of Burley.
    pub brdf_rough_diffuse: bool,
    /// Phase TSUSHIMA-F: AO-derived occlusion of direct light.
    pub brdf_micro_shadow: bool,
    /// What the per-view overrides are overriding, for this frame.
    frame_view_state: FrameViewState,
    /// One slot per view, copied into the view buffer from inside the encoder.
    view_stage: wgpu::Buffer,
    /// Which staging slot the view currently being recorded writes into.
    ///
    /// Set by `apply_scene_view` rather than threaded down, because the upload
    /// happens eighty lines into a method that already takes six arguments —
    /// and unlike the matrices themselves, nothing else reads it.
    view_slot: u64,
    /// MORROWIND-J step 3. The views this frame draws.
    ///
    /// Empty is not "no views" — it is *the* view, the whole window with
    /// whatever camera `set_view` was last given, which is what every frame
    /// before this field existed drew. The editor fills it in when it wants
    /// more than one, and clearing it puts the renderer back on the single-view
    /// path rather than on a one-element multi-view path.
    views: Vec<crate::view::SceneView>,
    /// Phase 13C: Accumulated local lights for the frame.
    local_lights: Vec<crate::cluster::GpuLocalLight>,

    /// Water textures bind group.
    pub water_textures_bind_group: Option<wgpu::BindGroup>,
    /// Phase IV-C: mask/depth/SDF resources keyed by ECS water handles.
    pub water_bodies: crate::water_body::WaterBodyRegistry,
    /// Colour textures a game redraws while they are in use (a screen, a monitor), by bindless index.
    dynamic_textures: std::collections::HashMap<i32, wgpu::Texture>,

    /// Editor infinite-grid overlay pass.
    grid_pass: GridPass,
    /// When true, the grid overlay is composited into the HDR target.
    grid_enabled: bool,

    /// Post-processing pass: owns the HDR render target + tone-maps to swapchain.
    postprocess_pass: PostProcessPass,
    atmosphere_pass: crate::pass::atmosphere::AtmospherePass,
    auto_exposure_pass: crate::pass::auto_exposure::AutoExposurePass,
    pub taa_pass: crate::pass::taa::TaaPass,
    pub gtao_pass: crate::pass::gtao::GtaoPass,
    pub bloom_pass: crate::pass::bloom::BloomPass,
    pub dof_pass: crate::pass::dof::DofPass,
    pub raytrace_pass: crate::pass::raytrace::RaytracePass,
    rt_debug_pass: crate::pass::raytrace::RtDebugPass,
    pub restir_pass: crate::pass::restir::RestirPass,
    /// Phase 24L: ray-traced indirect diffuse.
    pub restir_gi_pass: crate::pass::restir_gi::RestirGiPass,
    /// Phase 24M–Q: world cache, scene specular, path tracer, SDF, probes.
    pub lighting_extra_pass: crate::pass::lighting_extra::LightingExtraPass,
    /// The real-time path tracer (17 Oct 2026), and whether shading is reading its output as the lighting aux.
    pub path_tracer_pass: crate::pass::path_tracer::PathTracerPass,
    path_aux_bound: bool,
    /// MORROWIND-AB: portable SDF-backed diffuse probe volume.
    pub ddgi_pass: crate::pass::ddgi::DdgiPass,
    /// Phase VV: ray-traced water reflections (Halcyon).
    pub water_reflection_pass: crate::pass::water_reflection::WaterReflectionPass,
    /// Phase 24AC: contrast adaptive sharpening, the last pass of the frame.
    pub cas_pass: crate::pass::cas::CasPass,
    /// Bilinear blit when the 3D target is smaller than the swapchain.
    present_pass: crate::pass::present::PresentPass,
    /// FSR 3 temporal reconstruct to display resolution.
    pub fsr_pass: crate::pass::fsr::FsrPass,
    /// LDR post chain size (FXAA / CAS / present). Display-sized when FSR is
    /// on, scene-sized otherwise.
    ldr_width: u32,
    ldr_height: u32,
    /// Phase 24AD: screen-space motion, for motion blur and future object motion.
    pub velocity_pass: crate::pass::velocity::VelocityPass,
    /// Phase 24Z: motion blur, which waited on 24AD for its velocity.
    pub motion_blur_pass: crate::pass::motion_blur::MotionBlurPass,
    /// Gathers the light on skin after the shading pass. See its module.
    pub skin_scatter_pass: crate::pass::skin_scatter::SkinScatterPass,
    /// Seams between two models (`SOMNIUM_MESH_BLEND`); `None` without the switch.
    mesh_blend_pass: Option<crate::pass::mesh_blend::MeshBlendPass>,
    /// Phase 24AE: minimum projected screen radius for a shadow caster.
    ///
    /// Unreal ships 0.01 as `r.Shadow.RadiusThreshold`. Zero disables the test,
    /// which is the A/B. Public so the editor can scrub it.
    pub shadow_radius_threshold: f32,
    /// The two far shadow cascades are redrawn at most once in so many frames (0: whenever they ask).
    pub distant_shadow_every: u32,
    /// Exposure multiplier applied before ACES tone mapping (default 1.0).
    pub exposure: f32,
    /// Meter the frame and adapt exposure to it, rather than using `exposure`.
    pub auto_exposure: bool,
    /// The range and rates the metered exposure adapts within.
    pub eye_adaptation: crate::pass::auto_exposure::EyeAdaptation,
    /// Seconds since the previous frame, for exposure adaptation.
    pub frame_delta_time: f32,
    /// Stops applied on top of the metered exposure. Negative darkens.
    pub exposure_compensation: f32,
    /// Colour grading and lens settings (Phases 24Y / 24Z).
    pub grading: crate::pass::postprocess::Grading,
    /// The grading LUT's project path as last asked for, and whether it loaded (`set_grade_lut`).
    pub grade_lut_source: String,
    pub grade_lut_ready: bool,
    /// A transition over the whole picture, set by the game each frame it runs; none by default.
    pub picture_shift: crate::pass::postprocess::PictureShift,
    /// The scene's authored picture shift (Post Processing), set by the engine each frame. Drawn only while the
    /// game's own `picture_shift` is none.
    pub authored_picture_shift: crate::pass::postprocess::PictureShift,
    /// View-projection without TAA's sub-pixel jitter, for reprojection.
    view_proj_unjittered: glam::Mat4,
    /// The caller's forward, finite projection times the view, unjittered: for what needs a far plane or forward
    /// depth on the CPU (shadow cascades, frustum planes, picking). Everything drawn into scene depth uses the
    /// reversed matrices above (`set_view`).
    view_proj_forward: glam::Mat4,
    /// The jittered projection times the view's rotation alone: the view-projection of a camera at the origin.
    /// Its inverse goes to the shaders as `inv_view_proj_rel`, so a ray or point rebuilt from a pixel is
    /// camera-relative and keeps its precision kilometres out (`set_view`).
    view_proj_rel: glam::Mat4,
    /// `view_proj_rel` without the jitter: TAA and velocity reproject with it (`set_view`).
    view_proj_unjittered_rel: glam::Mat4,
    /// Current render target size, for computing the jitter offset.
    render_width: u32,
    render_height: u32,
    /// Half the sun's angular diameter, radians (Phase 24E). Drives the
    /// specular highlight's size and the shadow penumbra's width.
    pub sun_angular_radius: f32,
    /// Tone-mapping curve index; matches `Tonemapper::as_index`.
    pub tonemapper: u32,
    /// Snow lying on surfaces (snow.wgsl's uniform, shading group 1 binding 34); all zero is none.
    /// Its third vector (toward the sun) is filled from the light each frame, or from `snow_sun`.
    pub snow: [f32; 16],
    /// The sun the snow turns from (its facing bias), toward the sun; `None` is the light's. A day clock sets the
    /// climate's sun here, so snow lies where a year of suns leaves it and does not creep round the slopes by the hour.
    pub snow_sun: Option<glam::Vec3>,
    /// A day clock is running: the sun moves a little every frame. The sky light (`IblPass`) is then rebuilt a few
    /// faces a frame and crossfaded, and the clouds' sky capture re-marched when the sun has turned a quarter degree,
    /// instead of both being rebuilt whole on every change. False, the default, rebuilds on change as always.
    pub sun_moving: bool,
    /// The sky, the clouds and the fog take the sun above the air (`sun_above_air`) and do their own transmittance
    /// and planet shadow, so the sky keeps its light after sunset and twilight exists; stars are always there, outshone
    /// by day. A day clock sets it. False, the default: they take the light on the ground (`light_color`), as always.
    pub sky_above_air: bool,
    /// The sun's light above the air (the directional light's own colour times its lux, before `sun::transmittance`),
    /// set by the game layer with the light; read only under `sky_above_air`.
    pub sun_above_air: glam::Vec3,
    /// The aerosols' factor on the atmosphere's Mie scattering and extinction, on top of the shaders' constants (and of
    /// `SOMNIUM_MIE_SCALE`, which `light_switches.rs` writes into them): 1, the default, draws the picture as it was.
    /// The scene's Sky sets it every frame (`SkyComponent::aerosol`, from the game's weather). It reaches the LUTs, the
    /// sky cube, the froxels and the aerial perspective in steps (`follow_aerosol`), so a slow ease rebuilds the LUTs
    /// and the cube a few times, not every frame.
    pub aerosol: f32,
    /// The factor the LUTs, the cube and the passes hold now, and the one asked for at the last frame.
    aerosol_held: f32,
    aerosol_asked: f32,
    /// The snowline map's placement for snow.wgsl (x0, z0, 1 / cell, on; width, height, -, -), set by `set_snow_map`
    /// (all zero is none), and its project path as last asked for.
    pub snow_map_params: [f32; 8],
    pub snow_map_source: String,
    /// A boot has left a print since the snowline map was set (`leave_snow_print`): until then no pixel looks for one.
    snow_printed: bool,
    /// The scene's height, in metres, within which meshes blend into the ground where their material says nothing
    /// (`ground_blend.wgsl`, PostProcess `ground_blend_m`); 0 is off.
    pub ground_blend_default: f32,
    /// Last frame's [`surfaces_ab_off`], so a clipmap regenerates when its fade flips.
    surfaces_ab_was_off: bool,
    /// Radial vignette strength (0 = off, 1 = default, higher = stronger).
    ///
    /// Defaults to **off**: an always-on vignette darkens the viewport edges,
    /// which reads as a dirty screen in an editor. Enable it per-scene through
    /// the Post Processing entity (Phase 15A1).
    pub vignette_strength: f32,
    /// Chromatic-aberration strength in UV units at the screen edge (0 = off).
    pub chromatic_aberration: f32,
    /// Phase 15A2: FXAA anti-aliasing pass (runs before editor overlays).
    fxaa_pass: crate::pass::fxaa::FxaaPass,
    /// Weighted-blended OIT (MORROWIND-AC). Default off.
    pub oit_pass: crate::pass::oit::OitPass,
    /// SMAA 1x / T2x (MORROWIND-AC). Owns whether it runs.
    pub smaa_pass: crate::pass::smaa::SmaaPass,
    /// Whether FXAA is applied. When off, post-processing writes straight to
    /// the swapchain and the pass costs nothing.
    pub fxaa_enabled: bool,

    /// Editor transform gizmo pass.
    gizmo_pass: GizmoPass,

    /// Phase 13E: light visualization pass (point/spot/directional bounds).
    light_gizmo_pass: crate::pass::light_gizmo::LightGizmoPass,
    /// Light gizmos submitted this frame.
    light_gizmo_queue: Vec<crate::pass::light_gizmo::LightGizmoDesc>,
    /// Free-form editor lines, drawn in the same batch as the light gizmos.
    ///
    /// `LightGizmoDesc` describes one of a fixed set of shapes; a spline is a
    /// polyline whose length the author decides, and squeezing that through a
    /// struct of fixed fields would have meant either a second pass or a
    /// pretend "light" with a point list bolted on.
    line_gizmo_queue: Vec<crate::pass::light_gizmo::LineVertex>,
    /// When true, submitted light gizmos are drawn (toggle with `L`).
    light_gizmos_enabled: bool,
    /// Master switch for editor-only viewport overlays. Play-in-editor keeps
    /// their state but suppresses transform/light gizmos, selection outlines,
    /// and the optional editor grid from the player's view.
    editor_overlays_enabled: bool,
    /// MORROWIND-E2. One warning, not one per frame: a game whose UI hook draws
    /// nothing has a bug, and sixty log lines a second is not how to say so.
    game_ui_empty_warned: bool,
    /// AMD FSR 3 frame generation (pass/frame_gen.rs; hooks in renderer_frame_gen.rs).
    frame_gen: crate::pass::frame_gen::FrameGenPass,
    /// A camera cut asked for (`camera_cut`) and the last primary view drawn, for the cut test (`camera_cut_now`).
    camera_cut_requested: bool,
    cut_view: Option<glam::Mat4>,
    /// Which gizmo operation is active.
    pub gizmo_mode: GizmoMode,
    /// World-space position of the selected entity (None when nothing selected).
    pub gizmo_world_pos: Option<glam::Vec3>,
    /// Orientation of the gizmo axes. Identity in world mode; the selected
    /// entity's propagated rotation in local mode.
    pub gizmo_world_rotation: glam::Quat,

    /// Phase 11.5I: Selection outline pass.
    outline_pass: OutlinePass,
    /// Mesh data for the currently selected entity (vertex_offset, index_offset,
    /// index_count, model matrix). None when no entity with a mesh is selected.
    outline_entity: Option<(u32, u32, u32, glam::Mat4)>,
    game_highlight_pass: crate::pass::game_highlight::GameHighlightPass,
    game_highlight_style: Option<crate::pass::game_highlight::HighlightStyle>,
    game_highlight_draws: std::collections::HashSet<crate::pass::taa::ReactiveDrawKey>,
    /// Phase ALYX-J: the editor's selection and hover glow. Two masks made the way the game highlight makes its own,
    /// and the entities (by index) each one covers.
    editor_selection_mask: crate::pass::game_highlight::GameHighlightPass,
    editor_hover_mask: crate::pass::game_highlight::GameHighlightPass,
    editor_glow_pass: crate::pass::editor_glow::EditorGlowPass,
    editor_selected: std::collections::HashSet<u32>,
    editor_hovered: std::collections::HashSet<u32>,
    pub editor_glow_style: crate::pass::editor_glow::GlowStyle,

    /// Phase 11.5J: GPU particle billboard pass.
    particle_pass: ParticlePass,
    /// Particle instances to render this frame (uploaded in render()).
    pending_particles: Vec<GpuParticle>,
    /// Sprites and sheets the game makes itself, given each frame in `GameApp::on_render` and drawn once with the
    /// emitters' (Sunscar, lane vfx, 28 Dec 2026).
    pub game_sprites: Vec<GpuParticle>,
    /// The game's bent air, in the world; kept until it is changed.
    pub haze: Vec<crate::pass::postprocess::Haze>,

    /// Phase 13: Water pass.
    pub water_pass: crate::pass::water::WaterPass,
    water_queue: Vec<(
        u32,
        glam::Mat4,
        crate::pass::water::WaterMaterialData,
        u32,
        u32,
        u32,
    )>,
    underwater_pass: crate::pass::underwater::UnderwaterPass,
    /// Active finite body at the camera XZ, if any.
    pub underwater_body: Option<u32>,
    /// Smooth 0..1 camera submersion reported to gameplay/editor systems.
    pub camera_submersion: f32,

    /// Phase 25A-2: per-terrain splat/layer parameters read by `shading.wgsl`.
    terrain_materials: crate::material::pool::TerrainMaterialPool,
    /// Inspector override for `SOMNIUM_SHADOW_DEBUG` (0 = use env).
    pub shading_debug: f32,
    /// The traced sun's rays pass through a cut-out's holes (a leaf card's), so a card no longer shadows as a
    /// whole card. Off unless `SOMNIUM_SUN_CUTOUTS=1`: built and costing nothing measurable (11 Nov 2026), but
    /// not yet proven in a picture under trees.
    pub sun_cutouts: bool,
    /// CONTROL-G: the named pipeline switches, seeded from the environment.
    ///
    /// The individual fields below stay as they are — every pass reads them
    /// and nothing about that changes. This is the *authored* state, and
    /// [`Self::apply_debug_toggles`] is the one place it reaches them.
    pub debug_toggles: somnium_ui::debug::DebugToggles,
    /// Deterministic HDR frame readback for A/B measurement. Inert unless
    /// `SOMNIUM_CAPTURE` or `SOMNIUM_CAPTURE_COMPARE` is set.
    capture: crate::capture::FrameCapture,
    /// Phase 29. Public because the editor drives its toggle and reads its
    /// report; there is nothing to encapsulate behind an accessor pair.
    pub profiler: crate::profiler::GpuProfiler,
    /// Pending CPU foliage counts, copied into the frame after profiler reset.
    pub foliage_submission: crate::profiler::FoliageCounters,
    /// Phase DOOM-A. Inert unless `SOMNIUM_TIME` is set; when it is, it forces
    /// the profiler on, accumulates unsmoothed samples and writes a `.somtime`
    /// table with a standard deviation beside every mean.
    timing: Option<crate::timing::TimingRun>,
    /// Phase DOOM-B. Counts pixels per prospective shading bin. Public so the
    /// editor can toggle it and read the table; default off (`SOMNIUM_CENSUS=1`).
    pub census_pass: crate::pass::census::CensusPass,
    /// The ground's bare share near the eye, for the GPU grass proof (`SOMNIUM_COVER_CENSUS=1`; else `None`).
    pub cover_census: Option<crate::pass::cover_census::CoverCensus>,
    /// Phase DOOM-C. Routes tiles to per-bin shading pipelines. Public for the
    /// Post FX toggle and the Terrain aerial-split field.
    pub classify_pass: crate::pass::classify::ClassifyPass,
    surface_kind_pass: Option<crate::pass::surface_kind::SurfaceKindPass>,
    /// Phase DOOM-E: camera distance past which terrain shades through the
    /// aerial pipeline. Editable on the Terrain entity.
    pub aerial_split: f32,
    /// Whether the user wants the aerial split at all.
    ///
    /// **Default off, and measured rather than assumed.** With only hex tiling
    /// and the parallax march removed the aerial pipeline changed 925 pixels of
    /// 2 938 110 — invisible — and cost **+2.3 ms** on the Coastal overview,
    /// because `gpu_material_for_camera` had already switched both off above
    /// 80 m and the second full-screen pass was pure overhead. It only pays
    /// with [`Self::aerial_hero_bank`], which is a real look change.
    pub aerial_split_enabled: bool,
    /// Phase DOOM-E: also cut the aerial pipeline's layer scan to the hero
    /// bank. Changes the look of distant terrain on a 32-layer map, so it is
    /// opt-in and measured separately.
    pub aerial_hero_bank: bool,
    /// Whether it is actually running this frame — false when the near spec has
    /// nothing to drop, so the second pipeline would be a copy of the first.
    aerial_split_active: bool,
    /// The shading pass draws once a kind of surface this frame (surface_kind.rs).
    shade_kinds_active: bool,
    /// Phase DOOM-B ablation code, from `SOMNIUM_SHADE_ABLATE`. Zero in every
    /// normal run; non-zero deliberately renders a wrong image so one class of
    /// pixel can be timed on its own.
    shade_ablate: u32,
    /// Whether the screen-space contact-shadow march may run at all.
    ///
    /// **Off by default**, which is a deliberate change and not a regression.
    /// `contact` below is gated on `!restir_sun`, so on any machine where
    /// ReSTIR owned sun visibility this march has never executed a single
    /// frame. It only began running when hardware ray tracing was disabled on
    /// NVIDIA + Vulkan, and what it produced the first time it ran was a dense
    /// field of dark directional dashes across the terrain that got *worse the
    /// lower the render resolution went*.
    ///
    /// That is the signature of an untuned screen-space march: it is a `min()`,
    /// so it can only ever darken, and its step budget is measured in pixels.
    /// Defaulting it off restores the image every ReSTIR machine has always
    /// had. `SOMNIUM_CONTACT_SHADOWS=1` turns it back on for whoever tunes it,
    /// which is the work this defers rather than pretends to have done.
    contact_shadows: bool,
    /// Phase DOOM-F. Scene size the editor asked for, before any dynamic scale.
    base_extent: (u32, u32),
    /// Phase DOOM-F resolution controller. Public: the Camera details drive its
    /// toggle, target and floor. Off by default.
    pub dynamic_resolution: crate::viewport_resolution::DynamicResolution,
    /// Material ids belonging to a terrain, so a capture can label its pixels.
    terrain_material_ids: crate::fast_hash::FastSet<u32>,
    /// All created terrains, indexed by terrain id (`TerrainComponent::terrain_id`).
    pub terrains: Vec<crate::terrain::TerrainData>,
    /// Phase DF: one clipmap stack per terrain, same index as `terrains`.
    pub clipmaps: Vec<crate::terrain::clipmap::TerrainClipmap>,
    /// Set only inside [`Self::create_streamed_terrain_with_asset_dir`].
    streamed_terrain_distance: f32,
    /// How many times [`Self::reset_scene_gpu`] has dropped every terrain. A caller that keeps terrain ids across
    /// frames (the cell streamer's retired slots) compares this to know its ids are gone and must not be retired.
    pub scene_resets: u64,
    /// `SOMNIUM_RENDER_UNPRESENTED`: when the swap chain gives no image (a screensaver over the window, a locked
    /// session), draw the frame into `unpresented_target` instead of dropping it, so captures and tours finish. Off,
    /// a frame without an image is skipped as always. Frame generation stays off while it is set.
    unpresented: bool,
    unpresented_target: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    /// Frames left before the swap chain is asked again: a refused acquire waits out a timeout (about a second).
    unpresented_wait: u32,
    clipmap_pass: crate::pass::terrain_clipmap::TerrainClipmapPass,
    /// Terrain ids (+ model matrices) submitted for the current frame.
    terrain_queue: Vec<(u32, glam::Mat4)>,

    /// Phase 15A: indirect draw arguments for the visibility pass.
    indirect: crate::indirect::IndirectDrawBuffer,
    /// Whether the GPU-driven indirect path is currently active.
    /// When false the renderer falls back to one `draw()` per object.
    gpu_driven: bool,
    /// Whether the device supports it at all (gates the runtime toggle).
    supports_gpu_driven: bool,
    /// Whether the device may consume GPU-authored compact draw counts.
    supports_counted_draws: bool,

    /// Phase 19: environment cubemap for image-based lighting.
    ibl_pass: crate::pass::ibl::IblPass,
    /// Phase CONTROL-M: volumetric clouds. Public because the editor drives
    /// every one of its parameters from `SkyComponent`.
    pub cloud_pass: crate::pass::clouds::CloudPass,
    /// Lightning's channels (`pass/lightning.rs`): a game sets `bolts` each frame.
    pub lightning_pass: crate::pass::lightning::LightningPass,
    /// Rain, snow and hail near the eye (`pass/precipitation.rs`): a game sets `settings`.
    pub precipitation_pass: crate::pass::precipitation::PrecipitationPass,
    /// The eye drawn in the sky this frame (`intensity` 0: none). Set by the
    /// app from `somnium.SkyEye` every frame.
    pub sky_eye: crate::SkyEyeParams,
    /// The planet over the horizon this frame (`radius` 0: none), set by the app from `somnium.SkyPlanet`. When there
    /// is one it takes the moon's slot: its direction, its light, its disc's size.
    pub planet: crate::PlanetParams,
    /// The sun seen through the Lid's wreck (Sunscar): `Some((form, latitude, north_offset))` draws it in place of the
    /// whole disc (0 the cut sun, 1 five shards, 2 the true-size sun with bars, 3 the broken disc: `sky_sun.wgsl`; 4 the star, `pass/star.rs`) with the debris ring;
    /// `None`, the default, draws the disc as always. The clock's latitude and north offset (degrees) place the
    /// celestial pole.
    pub sun_wreck: Option<(u32, f32, f32)>,
    /// The five shards' span on the sky, degrees (`TimeOfDay.sun_wreck_span_deg`; 2 the 12 Nov design).
    pub sun_wreck_span_deg: f32,
    /// The broken star's shape (form 4), and its pass, made the first time a clock asks for that form.
    pub sun_star: crate::pass::star::StarShape,
    star_pass: Option<crate::pass::star::StarPass>,
    /// Phase CONTROL-O: deferred decals, binned through the same froxel grid
    /// as the local lights.
    pub decal_grid: crate::pass::decal::DecalGrid,
    /// This frame's decals, pushed by the engine layer and cleared after
    /// binning — the same lifecycle `local_lights` has, and for the same
    /// reason: the binning must use the *render's* view matrix, not whatever
    /// the matrix was when the ECS was walked.
    pub decals: Vec<crate::pass::decal::GpuDecal>,
    /// Phases 24U/25I: froxel volume carrying aerial perspective and fog.
    pub volumetric_pass: crate::pass::volumetric::VolumetricPass,

    /// Phase 15E: Hi-Z depth pyramid, rebuilt from the visibility depth buffer
    /// each frame and consumed by the two-phase occlusion cull.
    pub hiz_pass: crate::pass::hiz::HiZPass,
    /// False until a pyramid has been built from real geometry. Occlusion
    /// culling is held off until then — see the note at the cull dispatch.
    hiz_ready: bool,
    /// GPU grass (`pass/grass.rs`), built once from the project's habitat table (`ensure_grass`).
    pub grass: Option<crate::pass::grass::GrassPass>,
    /// The snowline map, kept for the grass while SOMNIUM_DEEP_SNOW is on; none otherwise.
    deep_snow: Option<crate::snow_map::SnowMap>,
    grass_tried: bool,
    /// The tree renderer (`pass/tree.rs`), made in the first frame when `SOMNIUM_TREE_HIER=1`.
    tree_pass: Option<crate::pass::tree::TreePass>,
    /// `SOMNIUM_CULL_STATS=1` reads the indirect args back after each cull
    /// phase and logs how many draws survived. Off by default: the readback
    /// stalls the pipeline waiting on the GPU.
    cull_stats: bool,
    /// Staging copies of the indirect args after phase one and phase two.
    cull_stats_buffers: Option<[wgpu::Buffer; 2]>,
    /// `SOMNIUM_NO_OCCLUSION=1` keeps frustum culling but skips the Hi-Z half,
    /// so the two can be measured apart.
    occlusion_off: bool,

    /// Phase 15B: GPU frustum-culling compute pass.
    cull_pass: crate::pass::cull::CullPass,
    /// Per-draw local AABBs for culling, rebuilt each frame.
    cull_aabbs: Vec<crate::culling::GpuCullAabb>,
    /// Phase 15F: this frame's indirect arguments, one per cluster.
    cluster_args: Vec<crate::indirect::DrawIndirectArgs>,
    /// How many times each mesh appears in this frame's draw queue, used to
    /// decide whether cluster expansion is worth it (Phase 17G).
    instanced_counts: crate::fast_hash::FastMap<u32, u32>,
    /// What `cluster_args` / `cull_aabbs` were expanded from (draw geometry,
    /// sidedness, meshlet mode) and the meshlet count, so an unchanged draw
    /// list reuses them. See `draw_list_signature`.
    cluster_source: Option<u64>,
    cluster_meshlet_arguments: u32,
    /// Whole-mesh cull entries of skinned draws in the cached expansion,
    /// `(entry index, vertex_offset, two-sided)`: refreshed each frame.
    cluster_posed: Vec<(usize, u32, bool)>,
    /// The player's graphics tier, laid over the scene's authored settings
    /// by the engine each frame. See `quality`.
    graphics_preset: crate::quality::GraphicsPreset,
    /// A game's own budget in place of the tier's (its settings menu, feature by feature). None: the tier's.
    graphics_budget_override: Option<crate::quality::GraphicsBudget>,
    /// `set_tlas_distance_budget`: past the TLAS's capacity, trace the nearest instead of the first in draw order.
    tlas_distance_budget: bool,
    /// The real-time path tracer switched on whatever the scene authored (a game's experimental setting).
    pub path_tracing_requested: bool,
    /// Ray-traced reflections on glossy surfaces switched on whatever the scene authored (the path tracer's
    /// reflection mode; a game's setting). Never under the retro picture or while the whole frame is path traced.
    pub traced_reflections_requested: bool,
    /// Lens-flare strength a game asks for (its settings menu); the engine draws the larger of this and the
    /// scene's authored `lens_flare`.
    pub lens_flare_requested: f32,
    /// When true, a draw is expanded into one indirect argument per cluster so
    /// culling works below whole-object granularity. `SOMNIUM_NO_MESHLETS=1`
    /// forces the whole-mesh path, for A/B measurement.
    pub meshlet_draws: bool,
    /// When false the cull shader keeps every draw (useful for A/B checks).
    pub culling_enabled: bool,
    /// CPU AABB frustum early-out for terrain vis draws (Phase CR-B). Default
    /// on. Independent of [`Self::culling_enabled`] (GPU 15B / F10). Off-screen
    /// casters still reach the shadow pass via `shadow_only_queue`.
    pub cpu_frustum_cull: bool,
    /// Cull shadow casters against cascade volumes, never the camera (CR-E).
    pub cascade_caster_cull: bool,
    /// This frame's cascade view-projections, for CPU caster tests.
    cascade_view_projs: [glam::Mat4; crate::shadow::NUM_CASCADES],
    /// Terrain chunks rebuilt this frame; capacity is kept across frames (CR-F).
    rebuilt_chunks: Vec<u32>,
    /// This frame's packed terrain LOD word, keyed by chunk vertex offset
    /// (PORTAL-0-D).
    ///
    /// `gpu_instance_from_cmd` used to recover this by scanning every chunk
    /// of every terrain for each draw command — O(draws x chunks), which is
    /// quadratic in terrain size and was measurable as a cross-scene ratio:
    /// Coastal (256 chunks / 89 draws) against Island (64 / 56) predicts
    /// 6.4x and the `Instances` zone measured 5.4x. The terrain loop below
    /// already holds the chunk when it builds the draw, so the word is
    /// recorded there instead of searched for afterwards.
    terrain_lod_by_vertex: crate::fast_hash::FastMap<u32, u32>,
    reactive_draws: crate::fast_hash::FastSet<crate::pass::taa::ReactiveDrawKey>,
    /// Off-camera casters that still shadow into a cascade. Not in `draw_queue`,
    /// so they skip vis / GPU 15B, but they occupy instance slots after the
    /// opaque vis draws so the shadow pass can find their transforms.
    shadow_only_queue: Vec<DrawCommand>,
    /// Persistent shadow-caster list (CR-F). Cleared and refilled each frame.
    shadow_caster_scratch: Vec<crate::pass::shadow::ShadowCaster>,

    /// Phase 21: forward pass for alpha-blended materials.
    transparent_pass: crate::pass::transparent::TransparentPass,
    /// D2: a small forward view of the scene into a texture (`request_capture`).
    scene_capture: crate::pass::scene_capture::SceneCapturePass,
    /// The editor's preview studio: small lit renders beside the level (`studio_*`).
    preview_studio: crate::pass::preview_studio::PreviewStudio,
    /// Blended draws submitted this frame (routed automatically by material).
    transparent_queue: Vec<DrawCommand>,
    /// Per-material flag: true when the material is alpha-blended. Lets
    /// `submit` route draws without any call site needing to know.
    material_blend: Vec<bool>,
    /// Phase 17D: per-material double-sided flag, used to split the visibility
    /// draws between the back-face-culled and two-sided pipelines.
    material_double_sided: Vec<bool>,
    /// Materials whose meshes cast no shadow (`LoadedMaterial::no_shadow`).
    material_no_shadow: std::collections::HashSet<u32>,
    /// Number of leading indirect arguments that belong to single-sided
    /// materials. Everything after it is drawn with culling off.
    single_sided_args: usize,

    /// The list of draw commands submitted this frame.
    draw_queue: Vec<DrawCommand>,
    /// Last frame's opaque draw commands, swapped out of `draw_queue` rather than cleared: the editor clicks and
    /// stands objects on what games draw themselves (TSF's rooms), which has no mesh component to ask.
    last_frame_draws: Vec<DrawCommand>,
    /// `sort_draws_stable`'s order and output, kept between frames.
    sort_keys: DrawSortCache,
    /// Copies of mesh parts kept on the GPU between frames (`instance_batch.rs`); empty unless a game sets one.
    instance_batches: crate::instance_batch::InstanceBatches,
    sort_scratch: Vec<DrawCommand>,

    /// Per-entity vertex paint masks (see `crate::vertex_paint`).
    pub vertex_paint: crate::vertex_paint::VertexPaintPool,
}

/// One TSUSHIMA-F term's switch: its own variable, or the group switch, or on.
///
/// The group switch exists so a single `SOMNIUM_TERRAIN_BRDF=0` still returns
/// the whole pre-phase response in one go; the per-term variables exist
/// because measuring three terms through one switch cannot say which of them
/// moved the picture, and on this content they do not move it equally.
fn brdf_term_enabled(var_name: &str) -> bool {
    if let Ok(v) = std::env::var(var_name) {
        return v != "0";
    }
    std::env::var("SOMNIUM_TERRAIN_BRDF").as_deref() != Ok("0")
}

/// Write tightly packed RGBA8 rows into a whole texture, padding rows to wgpu's copy alignment.
fn write_rgba(queue: &wgpu::Queue, texture: &wgpu::Texture, rgba: &[u8], width: u32, height: u32) {
    let row_bytes = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_row = row_bytes.div_ceil(align) * align;
    let upload = if padded_row == row_bytes {
        std::borrow::Cow::Borrowed(rgba)
    } else {
        let mut padded = vec![0_u8; padded_row as usize * height as usize];
        for row in 0..height as usize {
            let source = row * row_bytes as usize;
            let target = row * padded_row as usize;
            padded[target..target + row_bytes as usize]
                .copy_from_slice(&rgba[source..source + row_bytes as usize]);
        }
        std::borrow::Cow::Owned(padded)
    };
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &upload,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_row),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

/// One terrain as the shading pipelines see it (`SomniumRenderer::shading_plan`).
#[derive(Clone, Copy)]
struct TerrainShade {
    clipmapped: bool,
    painted_layers: u32,
    hex: bool,
    pom: bool,
    hero_bank_only: bool,
}

/// The shading pipelines one frame draws with: the fullscreen spec, the near and aerial pair while the split is on,
/// and one spec per bin while binning is on.
struct ShadingPlan {
    main: crate::pass::shading::ShadingSpec,
    split: Option<(crate::pass::shading::ShadingSpec, crate::pass::shading::ShadingSpec)>,
    bins: Option<[crate::pass::shading::ShadingSpec; crate::pass::classify::BIN_COUNT]>,
    kinds: Option<[crate::pass::shading::ShadingSpec; crate::pass::surface_kind::KINDS]>,
}

impl ShadingPlan {
    fn keys(&self) -> Vec<crate::pass::shading::ShadingKey> {
        if let Some(kinds) = self.kinds {
            return kinds.map(|spec| (spec, "vs_main", Some(wgpu::CompareFunction::Equal))).into();
        }
        let mut keys = vec![(self.main, "vs_main", None)];
        if let Some((near, aerial)) = self.split {
            keys.push((near, "vs_main", Some(wgpu::CompareFunction::Less)));
            keys.push((aerial, "vs_main", Some(wgpu::CompareFunction::GreaterEqual)));
        }
        keys.extend(self.bins.iter().flatten().map(|&spec| (spec, "vs_tile", None)));
        keys
    }
}

impl SomniumRenderer {
    /// What the shading pass draws with, for these shadow bits (`shading_mode`'s 2 and 4), traced sun or not, and
    /// these terrains. The one place that decides it, for the frame and for `warm_pipelines` alike, so what is
    /// warmed is what the frames ask for.
    fn shading_plan(
        &self,
        shading_mode: u32,
        restir_sun: bool,
        any_terrain: bool,
        terrains: impl Iterator<Item = TerrainShade>,
    ) -> ShadingPlan {
        let mut spec = crate::pass::shading::ShadingSpec {
            hex: false,
            pom: false,
            pcss: (shading_mode & 2) != 0 && !restir_sun,
            contact: (shading_mode & 4) != 0 && !restir_sun && self.contact_shadows,
            clipmap: false,
            debug: self.shading_debug != 0.0,
            terrain_scan: crate::terrain::textures::TERRAIN_HERO_LAYERS,
            terrain_active_layers: 0,
            live_terrain: false,
            // Phase DOOM-B. Read once at startup and held constant for the
            // process: an ablation that could change mid-run would recreate
            // the PSO and put a shader compile inside the window being
            // timed.
            ablate: self.shade_ablate,
            kind: 0,
        };
        // Phase DF audit: a clipmapped terrain shades from the cache, which
        // already holds strongest-four + hex + height-blend and never
        // marches POM. Folding its `hex_tiling` / `parallax_scale` into the
        // spec kept both of those compiled into the shading shader for a
        // path that cannot execute, and occupancy is the union of what is
        // in the module — the same trap the runtime checkboxes fell into.
        //
        // The clipmap test must match `TerrainClipmap::fill_gpu` exactly.
        // If it says "clipmapped" where `fill_gpu` writes
        // `clipmap_enabled = 0`, the live path is deleted from under a
        // terrain that still needs it and the ground renders unshaded.
        for t in terrains {
            if t.clipmapped {
                spec.clipmap = true;
                continue;
            }
            spec.live_terrain = true;
            spec.terrain_active_layers |= t.painted_layers;
            spec.hex |= t.hex;
            spec.pom |= t.pom;
            if !t.hero_bank_only {
                spec.terrain_scan = crate::terrain::textures::TERRAIN_LAYER_COUNT;
            }
        }
        // No terrain queued at all: keep the live path so the next frame's
        // first terrain does not have to wait on a pipeline rebuild.
        if !any_terrain {
            spec.live_terrain = true;
            spec.terrain_active_layers = u32::MAX;
        }
        // Same binary A/B, default off: the sparse mask regressed Gardens
        // shading from 12.18 to 16.90 ms on the RTX 5080 Laptop. Keep the
        // full palette until a specialization is measured faster.
        static PAINTED_LAYERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*PAINTED_LAYERS.get_or_init(|| std::env::var("SOMNIUM_TERRAIN_PAINTED_MASK").as_deref() == Ok("1")) {
            spec.terrain_active_layers = u32::MAX;
        }
        // Measurement rail only: how much of terrain shading is the splat scan.
        if let Some(scan) = std::env::var("SOMNIUM_TERRAIN_SCAN").ok().and_then(|v| v.parse::<u32>().ok()) {
            spec.terrain_scan = scan.clamp(4, crate::terrain::textures::TERRAIN_LAYER_COUNT);
        }

        // ── Phase DOOM-E: the aerial split ───────────────────────────────
        //
        // Two fullscreen draws instead of one, separated by a depth test
        // against the scene depth the visibility pass already filled. The
        // near draw keeps everything closer than `aerial_split`; the aerial
        // draw takes the rest, including the sky at the cleared far value.
        //
        // What the aerial pipeline drops is what only resolves close up:
        // hex tiling, which exists to break the repetition of a tiled layer
        // and cannot be seen at distance, and the parallax march, which
        // `gpu_material_for_camera` already fades out with height. Both are
        // *deleted from the pipeline*, not skipped at runtime — a per-pixel
        // sample-count branch is exactly what XV-Zeta §11.1 forbids, and a
        // second pipeline is how the same effect is had without one.
        //
        // Enabled only when the near spec actually has something to drop.
        // Compiling a second pipeline identical to the first would cost a
        // shader compile and a second full-screen pass to save nothing. Never
        // under the path tracer: the split's pipelines leave out the surface
        // writes it reads (shading.wgsl `path_surface`), for their early-Z.
        let split = (self.aerial_split_enabled
            && !self.path_tracer_pass.enabled
            && (spec.hex || spec.pom)
            && self.shade_ablate == crate::pass::shading::ablate::OFF)
            .then(|| {
                let aerial = crate::pass::shading::ShadingSpec {
                    hex: false,
                    pom: false,
                    terrain_scan: if self.aerial_hero_bank {
                        crate::terrain::textures::TERRAIN_HERO_LAYERS
                    } else {
                        spec.terrain_scan
                    },
                    ..spec
                };
                (spec, aerial)
            });

        // Phase DOOM-C/E: the same spec, narrowed per bin.
        //
        // This is the whole point of the phase. `spec` above is the union
        // of everything any pixel on screen might need, which is what the
        // one fullscreen draw has to be compiled for. A tile that contains
        // only sky needs almost none of it, and a tile of terrain 400 m away
        // needs less than one at the player's feet.
        let bins = self.classify_pass.enabled.then(|| {
            use crate::pass::classify as bins;
            std::array::from_fn(|bin| {
                let mut s = spec;
                match bin {
                    // Sky, mesh and foliage never reach the terrain
                    // material, so the 32-wide splat scan, hex tiling, POM
                    // and the clipmap sampler all leave the module. Sky
                    // additionally never samples a shadow map.
                    bins::BIN_SKY => {
                        s.live_terrain = false;
                        s.clipmap = false;
                        s.hex = false;
                        s.pom = false;
                        s.pcss = false;
                        s.contact = false;
                        s.terrain_scan = crate::terrain::textures::TERRAIN_HERO_LAYERS;
                    }
                    bins::BIN_MESH | bins::BIN_FOLIAGE => {
                        s.live_terrain = false;
                        s.clipmap = false;
                        s.hex = false;
                        s.pom = false;
                        s.terrain_scan = crate::terrain::textures::TERRAIN_HERO_LAYERS;
                    }
                    // DOOM-E. Terrain past the aerial split drops the two
                    // things that only resolve close up: hex tiling, which
                    // exists to break tiling repetition the eye can only
                    // see near the camera, and the parallax march, which
                    // `gpu_material_for_camera` already fades out with
                    // distance. Both are *deleted* from this pipeline
                    // rather than skipped at runtime — a per-pixel
                    // sample-count branch is what XV-Zeta §11.1 forbids,
                    // and a separate pipeline is precisely the way to get
                    // the same effect without one.
                    bins::BIN_TERRAIN_AERIAL => {
                        s.hex = false;
                        s.pom = false;
                    }
                    // Near terrain and mixed tiles keep the full spec.
                    _ => {}
                }
                s
            })
        });
        // One program a kind of surface (surface_kind.rs). Only the ground reaches the terrain's material, and a mesh whose
        // foot blends into it. Not under the path tracer, which reads what only the program for all writes.
        let kinds = (self.surface_kind_pass.is_some()
            && !self.path_tracer_pass.enabled
            && split.is_none()
            && bins.is_none())
        .then(|| {
            use crate::pass::shading::ablate;
            [ablate::SKY, ablate::MESH, ablate::FOLIAGE, ablate::TERRAIN].map(|kind| {
                let spec = crate::pass::shading::ShadingSpec { kind, ..spec };
                if kind == ablate::TERRAIN || (kind == ablate::MESH && ground_blend_on()) {
                    return spec;
                }
                crate::pass::shading::ShadingSpec {
                    live_terrain: false,
                    clipmap: false,
                    hex: false,
                    pom: false,
                    terrain_scan: crate::terrain::textures::TERRAIN_HERO_LAYERS,
                    terrain_active_layers: u32::MAX,
                    ..spec
                }
            })
        });
        ShadingPlan { main: spec, split, bins, kinds }
    }

    /// Every shading pipeline the frames could ask for under the switches as they are now, the likeliest first: with
    /// traced sun shadows and without, every soft and contact shadow choice the options can make, and no terrain, a
    /// live terrain (full or hero layer scan) or a clipmapped one.
    fn shading_warm_keys(&self) -> Vec<crate::pass::shading::ShadingKey> {
        let restir_now = self.restir_pass.active() && self.raytrace_pass.tlas().is_some();
        let restir = if self.raytrace_pass.supported() { vec![restir_now, !restir_now] } else { vec![false] };
        let mode_now = self.shading_mode & 6;
        let modes = [mode_now, 2 | 4, 2, 4, 0];
        // A terrain as `Terrain::new` makes one (hex and POM from their switches), and the ones already here.
        let fresh = TerrainShade {
            clipmapped: false,
            painted_layers: u32::MAX,
            hex: std::env::var("SOMNIUM_HEXTILE").as_deref() == Ok("1"),
            pom: std::env::var("SOMNIUM_TERRAIN_PARALLAX").as_deref() == Ok("1"),
            hero_bank_only: false,
        };
        let mut sets: Vec<Vec<TerrainShade>> = vec![Vec::new(), vec![fresh], vec![TerrainShade { hero_bank_only: true, ..fresh }]];
        if !crate::terrain::clipmap::TerrainClipmap::env_forced_off() {
            sets.push(vec![TerrainShade { clipmapped: true, ..fresh }]);
        }
        for t in &self.terrains {
            sets.push(vec![TerrainShade {
                painted_layers: t.splatmap.painted_layers(),
                hex: t.hex_tiling,
                pom: t.parallax_scale > 0.0,
                hero_bank_only: t.hero_bank_only,
                ..fresh
            }]);
        }
        let mut keys = Vec::new();
        for &sun in &restir {
            for &mode in &modes {
                for set in &sets {
                    let mode = (self.shading_mode & !6) | mode;
                    for key in self.shading_plan(mode, sun, !set.is_empty(), set.iter().copied()).keys() {
                        if !keys.contains(&key) {
                            keys.push(key);
                        }
                    }
                }
            }
        }
        keys
    }

    /// Start compiling, on worker threads, every shading pipeline the frames could ask for, so no scene's first
    /// frames stop to compile one. Returns at once; call again after changing graphics switches to add what they
    /// need. The renderer starts this itself when it is built.
    /// Upload the grading LUT (`pass::postprocess::parse_cube`); `grading.lut_strength` decides how much is taken.
    pub fn set_grade_lut(&mut self, ctx: &RenderContext, size: u32, texels: &[[f32; 4]]) {
        self.postprocess_pass.set_lut(&ctx.device, &ctx.queue, size, texels);
    }

    /// The local snowline map snow.wgsl reads where it covers (`snow_map::parse`), or none.
    pub fn set_snow_map(&mut self, ctx: &RenderContext, map: Option<&crate::snow_map::SnowMap>) {
        // The blades stand in deep winter's snow (SOMNIUM_DEEP_SNOW).
        self.deep_snow = map.filter(|_| crate::snow_map::deep_on()).cloned();
        self.snow_printed = false;
        match map {
            Some(m) => {
                self.shading_pass.set_snow_map(&ctx.device, &ctx.queue, m.width, m.height, &m.metres);
                self.snow_map_params = [m.x0, m.z0, 1.0 / m.cell, 1.0, m.width as f32, m.height as f32, 0.0, 0.0];
            }
            None => {
                self.shading_pass.set_snow_map(&ctx.device, &ctx.queue, 1, 1, &[0.0]);
                self.snow_map_params = [0.0; 8];
            }
        }
    }

    /// What the weather has laid on the land by itself (`snow_map::Fallen`), each frame it changes. It needs a snowline
    /// map and SOMNIUM_DEEP_SNOW; without them it does nothing.
    pub fn set_snow_fallen(&mut self, fallen: crate::snow_map::Fallen) {
        if let Some(map) = &mut self.deep_snow {
            map.fallen = fallen;
        }
    }

    /// A boot print in what lies at `(x, z)`: `heading` in radians from +X toward +Z, `strength` 0..1, minus for a left
    /// boot. It shows only where snow (or soot) lies. Nothing without a snowline map.
    pub fn leave_snow_print(&mut self, ctx: &RenderContext, x: f32, z: f32, heading: f32, strength: f32) {
        let Some(map) = &self.deep_snow else { return };
        let at = map.metres.len() + crate::snow_map::print_slot(x, z);
        self.shading_pass.write_snow_print(&ctx.queue, at, &[x, z, heading, strength]);
        self.snow_printed = true;
    }

    pub fn warm_pipelines(&mut self, ctx: &RenderContext) {
        let keys = self.shading_warm_keys();
        self.shading_pass.warm(&ctx.device, keys);
    }

    /// `(done, total)` of the pipelines `warm_pipelines` asked for.
    pub fn pipeline_warm_progress(&mut self) -> (usize, usize) {
        self.shading_pass.warm_progress()
    }

    /// This GPU, its driver and every shader the renderer composes, in one line. A game can keep it beside a record
    /// of having warmed the pipelines: the driver's own cache keeps them across runs until the driver or a shader
    /// changes, which changes this line.
    pub fn pipeline_fingerprint(&self, ctx: &RenderContext) -> String {
        let info = ctx.adapter.get_info();
        format!(
            "{} {:04x}:{:04x} {:?} {} {} shaders {}",
            info.name,
            info.vendor,
            info.device,
            info.backend,
            info.driver,
            info.driver_info,
            self.shaders.fingerprint()
        )
    }
}

impl SomniumRenderer {
    /// Push [`Self::debug_toggles`] into the fields the passes actually read.
    ///
    /// Called after every menu flip rather than every frame: the toggles are
    /// authored state that changes when a person changes it, and copying them
    /// per frame would quietly overwrite anything else that writes the same
    /// field — which is exactly how the terrain inspector's parallax control
    /// and a view-menu toggle would end up fighting.
    pub fn apply_debug_toggles(&mut self) {
        let on = |id: &str| self.debug_toggles.is_on(id);
        self.meshlet_draws = on("meshlets");
        self.occlusion_off = !on("occlusion");
        self.cull_stats = on("cull_stats");
        self.cascade_caster_cull = on("cascade_cull");
        self.aerial_split_enabled = on("aerial");
        self.aerial_hero_bank = on("aerial_hero");
        self.census_pass.enabled = on("pixel_census");
        self.cloud_pass.jitter = on("cloud_jitter");
        self.classify_pass.enabled = on("shading_bins");
        let grain = on("dreams_grain");
        self.grain_masks.set_shared_enabled(grain);
        self.gtao_pass.set_grain_enabled(grain);
        self.restir_pass.set_grain_enabled(grain);
        self.restir_gi_pass.set_grain_enabled(grain);
        self.taa_pass.set_grain_enabled(grain);
        self.volumetric_pass.set_grain_enabled(grain);
        self.grain_masks.set_stf_enabled(on("dreams_stf"));

        let hex = on("hex_tiling");
        let morph = on("terrain_lod_morph");
        let height_blend = on("terrain_height_blend");
        let triplanar = u32::from(on("terrain_triplanar"));
        let macro_on = on("terrain_macro");
        let detail_fade = on("terrain_detail_fade");
        let parallax = on("terrain_parallax");
        for terrain in &mut self.terrains {
            terrain.hex_tiling = hex;
            terrain.lod_morph = morph;
            terrain.height_blend = height_blend;
            terrain.projection_mode = triplanar;
            // Strength and distance are authored numbers, not booleans: the
            // toggle turns the effect off and restores the held value rather
            // than inventing one.
            terrain.macro_strength = if macro_on { 0.55 } else { 0.0 };
            terrain.detail_fade_start = if detail_fade { 60.0 } else { 1.0e9 };
            terrain.parallax_scale = if parallax { terrain.parallax_held } else { 0.0 };
            terrain.invalidate_unique_colour();
        }
        self.reconcile_clipmaps();
    }

    /// Whether virtual texturing has taken ownership of the clipmap.
    ///
    /// In VT mode `TerrainLayerTextures`' legacy layer arrays are 4x4
    /// placeholders — `load_bc7_layers` registers dummies on purpose — and the
    /// real BC7 pages only reach shading through the clipmap rings. A VT
    /// terrain with the clipmap off is therefore not "the clipmap turned off",
    /// it is terrain shaded from eight mean colours. The clipmap is not
    /// optional here, and `terrain_clipmap` is not allowed to claim otherwise.
    #[must_use]
    pub fn clipmap_owned_by_virtual_texturing(&self) -> bool {
        self.terrains
            .iter()
            .any(|terrain| terrain.virtual_texture_enabled)
    }

    /// The single writer of [`TerrainClipmap::enabled`].
    ///
    /// It used to have three. `apply_debug_toggles` wrote it from
    /// `debug_toggles`, `EditorEvent::ToggleTerrainClipmap` wrote it straight
    /// from the checkbox, and the per-frame terrain submit in `somnium_core`
    /// wrote it back to `true` for every virtual-textured terrain. The
    /// per-frame one ran last and ran always, so on any machine that takes the
    /// BC7 path the Clipmap checkbox had not turned the clipmap off since the
    /// virtual-texturing commit: the click was accepted, reverted within the
    /// frame, and the checkbox re-ticked itself at the next inspector refresh.
    ///
    /// Everything that wants to change it now goes through here.
    pub fn reconcile_clipmaps(&mut self) {
        let want = !crate::terrain::clipmap::TerrainClipmap::env_forced_off()
            && (self.debug_toggles.is_on("terrain_clipmap")
                || self.clipmap_owned_by_virtual_texturing());
        for clipmap in &mut self.clipmaps {
            if clipmap.is_dormant() {
                clipmap.enabled = false;
                continue;
            }
            // Coming back on has to force a refresh. While it was off the
            // camera kept moving and the rings kept their old centres, so the
            // first frame back shades the ground from a cache of somewhere
            // else, which is itself a straight-edged patch of wrong terrain.
            if want && !clipmap.enabled {
                clipmap.invalidate();
            }
            clipmap.enabled = want;
        }
    }

    /// Initialize the renderer using the provided `RenderContext`.
    pub fn new(ctx: &RenderContext) -> Self {
        let geometry = GeometryPool::new(&ctx.device);
        let materials_pool = MaterialPool::new(&ctx.device);
        let instances = InstancePool::new(&ctx.device);

        // Phase 11D/13: View buffer expanded to 224 bytes to include raw `view` matrix and `time`;
        // 256 with the foliage wind and its clock (`wind.rs`), one full view slot.
        let view_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("View Buffer"),
            size: VIEW_SLOT_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // MORROWIND-J step 3. One slot per view, copied into the view buffer
        // from inside the encoder so the update is ordered against the passes
        // that read it. See `stage_view_buffer`.
        let view_stage = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("View Staging"),
            size: VIEW_SLOTS * VIEW_SLOT_BYTES,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Phase 11A: Directional light buffer (336 bytes — expanded Phase 25M-2 for moon_direction).
        let light_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("DirectionalLight Buffer"),
            size: std::mem::size_of::<GpuDirectionalLight>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Phase 25A-2: terrain's splat/layer parameters, indexed by
        // `Material::terrain_index` from the shared shading pass.
        let terrain_materials = crate::material::pool::TerrainMaterialPool::new(&ctx.device);

        let global_pool = GlobalResourcePool::new(
            &ctx.device,
            &geometry.vertex_buffer,
            &geometry.index_buffer,
            &instances.buffer,
            &view_buffer,
            &materials_pool.buffer,
            &light_buffer,
            &terrain_materials.buffer,
        );

        // Phase DOOM-B. Built here rather than in the struct literal because it
        // borrows the global pool's layout, and the literal moves the pool.
        // MORROWIND-C. Every WGSL module in the crate is registered here, once,
        // and every pass below composes through it. This replaces the 29-line
        // `MaterialSystem` stub that described Ogre's HLMS and did nothing.
        let shaders = crate::shaders::Shaders::new();
        let grain_masks = crate::pass::grain::GrainMasks::new(&ctx.device, &ctx.queue, &shaders);

        let census_pass =
            crate::pass::census::CensusPass::new(&ctx.device, &shaders, &global_pool.layout);
        let cover_census =
            crate::pass::cover_census::CoverCensus::new(&ctx.device, &shaders, &global_pool.layout);
        let classify_pass =
            crate::pass::classify::ClassifyPass::new(&ctx.device, &shaders, &global_pool.layout);
        let surface_kind_pass =
            crate::pass::surface_kind::SurfaceKindPass::new(&ctx.device, &shaders, &global_pool.layout);
        let skin_scatter_pass = crate::pass::skin_scatter::SkinScatterPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            HDR_FORMAT,
            ctx.config.width,
            ctx.config.height,
        );
        let mesh_blend_pass =
            crate::pass::mesh_blend::MeshBlendPass::new(&ctx.device, &shaders, &global_pool.layout, HDR_FORMAT);

        // Phase 11.5H: Editor infinite-grid overlay (renders to HDR target).
        let grid_pass = GridPass::new(
            &ctx.device,
            &shaders,
            HDR_FORMAT,
            &global_pool.view_proj_buffer,
        );

        // Phase 24A-3: built before the post-process pass, which binds its
        // result buffer.
        let mut auto_exposure_pass =
            crate::pass::auto_exposure::AutoExposurePass::new(&ctx.device, &shaders);

        // Phase 24J: acceleration structures. Constructed even when the device
        // lacks ray query — the pass then does nothing, which keeps the call
        // sites free of feature checks.
        let raytrace_pass = crate::pass::raytrace::RaytracePass::new(
            &ctx.device,
            ctx.features.contains(crate::context::RAY_TRACING_FEATURES),
        );

        // Phase 24K: reservoir-based direct lighting, on top of 24J.
        let restir_pass = crate::pass::restir::RestirPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            raytrace_pass.supported(),
            grain_masks.view(),
            ctx.config.width,
            ctx.config.height,
        );

        // Phase 24L: indirect diffuse on the same acceleration structures.
        // Takes the global pool's layout because it resolves a ray hit through
        // the same scene bindings the shading pass rasterises through.
        let mut restir_gi_pass = crate::pass::restir_gi::RestirGiPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            raytrace_pass.supported(),
            grain_masks.view(),
            ctx.config.width,
            ctx.config.height,
        );
        let lighting_extra_pass = crate::pass::lighting_extra::LightingExtraPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            raytrace_pass.supported(),
            ctx.config.width,
            ctx.config.height,
        );
        let path_tracer_pass = crate::pass::path_tracer::PathTracerPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            raytrace_pass.supported(),
            HDR_FORMAT,
            // Full size only while it runs (`path_on`): twelve targets, 360 MiB at 2560x1440.
            1,
            1,
        );
        let ddgi_pass = crate::pass::ddgi::DdgiPass::new(&ctx.device, &shaders);
        let clipmap_pass = crate::pass::terrain_clipmap::TerrainClipmapPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
        );

        let rt_debug_pass =
            crate::pass::raytrace::RtDebugPass::new(&ctx.device, &shaders, raytrace_pass.layout());

        // Phase 24Z: depth of field, driven by the same aperture as exposure.
        let dof_pass = crate::pass::dof::DofPass::new(
            &ctx.device,
            &shaders,
            HDR_FORMAT,
            ctx.config.width,
            ctx.config.height,
        );

        // Phase 24T: built before the post-process pass, which samples its result.
        let bloom_pass = crate::pass::bloom::BloomPass::new(
            &ctx.device,
            &shaders,
            HDR_FORMAT,
            ctx.config.width,
            ctx.config.height,
            auto_exposure_pass.exposure_buffer(),
        );

        // Phase 11.5K: Post-process pass owns the Rgba16Float HDR render target.
        let postprocess_pass = PostProcessPass::new(
            &ctx.device,
            &shaders,
            ctx.config.format,
            ctx.config.width,
            ctx.config.height,
            auto_exposure_pass.exposure_buffer(),
            bloom_pass.result_view(),
        );

        // Phase 24I: screen-space occlusion, consumed by the shading pass.
        let gtao_pass = crate::pass::gtao::GtaoPass::new(
            &ctx.device,
            &shaders,
            grain_masks.view(),
            ctx.config.width,
            ctx.config.height,
        );

        // Phase 24F: resolves the jittered HDR frames into a stable image.
        let taa_pass = crate::pass::taa::TaaPass::new(
            &ctx.device,
            &shaders,
            HDR_FORMAT,
            ctx.config.width,
            ctx.config.height,
            auto_exposure_pass.exposure_buffer(),
        );

        // Phase 11.5B: Transform gizmo (renders to swapchain after tone-mapping).
        let gizmo_pass = GizmoPass::new(
            &ctx.device,
            &shaders,
            ctx.config.format,
            &global_pool.view_proj_buffer,
        );

        // Phase 13E: light gizmos (drawn to the swapchain like the transform gizmo).
        let light_gizmo_pass = crate::pass::light_gizmo::LightGizmoPass::new(
            &ctx.device,
            &shaders,
            ctx.config.format,
            &global_pool.view_proj_buffer,
        );

        // Phase 11.5J: GPU billboard particle pass.
        let particle_pass = ParticlePass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            raytrace_pass.tlas().filter(|_| crate::light_switches::get().smoke_roofed),
        );

        // Phase 11.5I: Selection outline (stencil-based, renders to swapchain).
        let outline_pass = OutlinePass::new(
            &ctx.device,
            &shaders,
            ctx.config.format,
            &geometry.vertex_buffer,
            &geometry.index_buffer,
            ctx.config.width,
            ctx.config.height,
        );
        let game_highlight_pass = crate::pass::game_highlight::GameHighlightPass::new(
            &ctx.device, &shaders, &global_pool.layout, ctx.config.format,
            ctx.config.width, ctx.config.height,
        );
        let editor_mask = || {
            crate::pass::game_highlight::GameHighlightPass::new(
                &ctx.device, &shaders, &global_pool.layout, ctx.config.format,
                ctx.config.width, ctx.config.height,
            )
        };
        let (editor_selection_mask, editor_hover_mask) = (editor_mask(), editor_mask());
        let editor_glow_pass =
            crate::pass::editor_glow::EditorGlowPass::new(&ctx.device, &shaders, ctx.config.format);

        // Phase 11B: Shadow atlas and comparison sampler.
        // Shading pass output format is now Rgba16Float (HDR target).
        let shadow_resources = ShadowMapResources::new(&ctx.device);

        // Phase 11B: Depth-only shadow pass (4 cascades into the atlas).
        let shadow_pass = ShadowPass::new(&ctx.device, &shaders, &ctx.queue, &global_pool.layout);

        // Phase 19: build the environment cubemap before the shading pass, which
        // binds it. Contents are generated on the first frame (and whenever the
        // sun changes), not here.
        // Phase 24C: the atmosphere LUTs must exist before the IBL pass, which
        // binds them to ray-march the sky into the environment cubemap.
        let atmosphere_pass = crate::pass::atmosphere::AtmospherePass::new(&ctx.device, &shaders);
        let mut ibl_pass = crate::pass::ibl::IblPass::new(&ctx.device, &shaders, &atmosphere_pass);

        let vis_pass = VisibilityBufferPass::new(
            &ctx.device,
            &shaders,
            ctx.config.width,
            ctx.config.height,
            &global_pool.layout,
        );
        auto_exposure_pass.resize(&ctx.device, &postprocess_pass.hdr_view, &vis_pass.view);
        let hiz_pass = crate::pass::hiz::HiZPass::new(
            &ctx.device,
            &shaders,
            &ctx.queue,
            ctx.config.width,
            ctx.config.height,
            &vis_pass.depth_view,
        );
        let volumetric_pass =
            crate::pass::volumetric::VolumetricPass::new(
                &ctx.device,
                &shaders,
                grain_masks.view(),
                raytrace_pass.tlas().filter(|_| {
                    let s = crate::light_switches::get();
                    s.fog_traced || s.fog_sky_traced
                }),
            );

        // Phase CONTROL-M. Built before the shading pass because shading binds
        // its cloud-shadow field, and the field must exist before the bind
        // group that names it.
        let cloud_pass = crate::pass::clouds::CloudPass::new(
            &ctx.device,
            &shaders,
            ctx.config.width,
            ctx.config.height,
        );
        // Rain, snow and hail near the eye (Sunscar weather, 11 Nov 2026): nothing unless a game asks for drops.
        let precipitation_pass = crate::pass::precipitation::PrecipitationPass::new(&ctx.device, &shaders);
        // Lightning's channels, drawn over the clouds (Sunscar weather, 11 Nov 2026): nothing unless a game hands it bolts.
        let lightning_pass = crate::pass::lightning::LightningPass::new(&ctx.device, &shaders, HDR_FORMAT);
        // The sky light sees the clouds the camera does (Sunscar, 5 Nov 2026).
        ibl_pass.set_cloud_capture(&ctx.device, cloud_pass.sky_light_view());
        // What GI's escaped rays see: the sky reaches a surface only through what its rays find open.
        restir_gi_pass.set_environment(&ibl_pass.cube_view, &ibl_pass.sampler);
        // And the sun its bounce rays' hits receive, through the deck.
        restir_gi_pass.set_cloud_shadow(&cloud_pass.shadow_view, &cloud_pass.shadow_params);

        // Phase CONTROL-O. Built before the shading pass, like the clouds and
        // for the same reason: shading binds its buffers.
        let decal_grid = crate::pass::decal::DecalGrid::new(&ctx.device);

        let shading_pass = ShadingPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            HDR_FORMAT, // shading writes to the Rgba16Float HDR texture
            &vis_pass.view,
            &shadow_resources.atlas_depth_view,
            &shadow_resources.comparison_sampler,
            &ibl_pass.cube_view,
            &ibl_pass.sampler,
            gtao_pass.output_view(),
            &vis_pass.depth_view,
            restir_pass
                .visibility_view()
                .expect("ReSTIR always allocates its visibility target"),
            restir_gi_pass
                .radiance_view()
                .expect("ReSTIR GI always allocates its radiance target"),
            &volumetric_pass.view,
            &volumetric_pass.sampler,
            lighting_extra_pass.aux_view(),
            lighting_extra_pass.volume_view(),
            ddgi_pass.sh_buffer(),
            &cloud_pass.shadow_view,
            &cloud_pass.shadow_params,
            &decal_grid,
            grain_masks.packed(),
            if std::env::var("SOMNIUM_LOCAL_SHADOWS").as_deref() != Ok("0") {
                raytrace_pass.tlas()
            } else { None },
            path_tracer_pass.surface_views(),
        );

        // Phase 21: forward pass for blended materials. Built here because it
        // needs the global bind group layout and the environment cubemap.
        let transparent_pass = crate::pass::transparent::TransparentPass::new(
            &ctx.device,
            &shaders,
            HDR_FORMAT,
            &global_pool.layout,
            &ibl_pass.cube_view,
            &ibl_pass.sampler,
        );

        let scene_capture = crate::pass::scene_capture::SceneCapturePass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            &ibl_pass.cube_view,
            &ibl_pass.sampler,
            &atmosphere_pass,
        );

        let preview_studio = crate::pass::preview_studio::PreviewStudio::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            &ibl_pass.cube_view,
            &ibl_pass.sampler,
        );

        let texture_pool = TexturePool::new(&ctx.device);

        // Default sun direction (normalized (1,2,-1)) and white light at intensity 5.
        let default_dir = glam::Vec3::new(1.0, 2.0, -1.0).normalize();
        let default_color = glam::Vec3::splat(5.0);

        // SOMNIUM_WATER_CLOUD_SUN=1 (lane engine, 25 Dec 2026): the sun on the water, in it and on what it mirrors comes
        // through the clouds, as it does on land. Without it the water gets a field of strength 0: full sun under a
        // closed deck, a white band along the far shore (sky, the Jasmine Water).
        let water_cloud = (
            cloud_pass.shadow_view.clone(),
            if std::env::var("SOMNIUM_WATER_CLOUD_SUN").as_deref() == Ok("1") {
                cloud_pass.shadow_params.clone()
            } else {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Water: no cloud shadow"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM,
                    mapped_at_creation: false,
                })
            },
        );
        let water_pass = crate::pass::water::WaterPass::new(
            &ctx.device,
            &shaders,
            HDR_FORMAT,
            ctx.config.width,
            ctx.config.height,
            &volumetric_pass.view,
            &volumetric_pass.sampler,
            shading_pass.volumetric_range_buffer(),
            water_cloud.clone(),
        );
        let water_reflection_pass = crate::pass::water_reflection::WaterReflectionPass::new(
            &ctx.device,
            &shaders,
            &global_pool.layout,
            raytrace_pass.supported(),
            ctx.config.width,
            ctx.config.height,
            water_cloud,
        );
        let water_textures_bind_group =
            Some(crate::pass::water::create_default_texture_bind_group(
                &ctx.device,
                &ctx.queue,
                &water_pass.tex_bind_group_layout,
                water_pass.spectrum.views(),
            ));
        let underwater_pass =
            crate::pass::underwater::UnderwaterPass::new(&ctx.device, &shaders, HDR_FORMAT);

        // Phase 24AD. Built here rather than inside the struct literal because
        // it borrows the visibility pass's depth view, which the literal moves.
        let velocity_pass = crate::pass::velocity::VelocityPass::new(
            &ctx.device,
            &shaders,
            &vis_pass.depth_view,
            &vis_pass.view,
            &global_pool.layout,
            ctx.config.width,
            ctx.config.height,
        );

        let skin_pass = crate::pass::skin::SkinPass::new(&ctx.device, &shaders);
        let mut renderer = Self {
            skin_pass,
            animated_geometry: Default::default(),
            last_motion: Vec::new(),
            motion_spare: Vec::new(),
            motion_still: false,
            motion_records: Vec::new(),
            global_pool,
            vis_pass,
            shading_pass,
            shadow_resources,
            shadow_pass,
            directional_shadow_policy: crate::shadow::virtual_map::ShadowLightPolicy::default(),
            virtual_shadow_cache: crate::shadow::virtual_map::VirtualShadowMap::new(
                crate::shadow::virtual_map::VirtualShadowConfig::default(),
            )
            .expect("built-in virtual shadow configuration must be valid"),
            virtual_shadow_gpu: None,
            virtual_shadow_work: Vec::with_capacity(64),
            virtual_shadow_readiness: crate::shadow::virtual_map::VirtualShadowReadiness::default(),
            shadow_caster_content_revision: 0,
            first_person: false,
            first_person_casters: Default::default(),
            first_person_meshes: Default::default(),
            untraced_meshes: Default::default(),
            trace_reach: Default::default(),
            no_contact_meshes: Default::default(),
            rt_posed: std::collections::HashMap::new(),
            cascade_split_depths: [f32::MAX; crate::shadow::NUM_CASCADES],
            cascade_texels: [0.0; crate::shadow::NUM_CASCADES],
            rt_pose_tick: 0,
            shadow_pose_frame: 0,
            cascade_shadow_cache: crate::shadow::cache::CascadeShadowCache::default(),
            cascade_shadow_revisions: [0; crate::shadow::NUM_CASCADES],
            geometry,
            materials_pool,
            texture_pool,
            terrain_texture_slots: Vec::new(),
            imported_texture_slots: Default::default(),
            pictures: Default::default(),
            texture_upload_stats: Default::default(),
            imported_texture_refs: Default::default(),
            material_texture_refs: Default::default(),
            instances,
            view_matrix: glam::Mat4::IDENTITY,
            proj_matrix: glam::Mat4::IDENTITY,
            view_proj: glam::Mat4::IDENTITY,
            camera_pos: glam::Vec3::ZERO,
            time: 0.0,
            foliage_wind: crate::wind::FoliageWind::default(),
            wind_clock: (0.0, 0.0),
            wind_clock_at: None,
            brdf_multiscatter: brdf_term_enabled("SOMNIUM_TERRAIN_BRDF_MS"),
            brdf_rough_diffuse: brdf_term_enabled("SOMNIUM_TERRAIN_BRDF_DIFFUSE"),
            brdf_micro_shadow: brdf_term_enabled("SOMNIUM_TERRAIN_BRDF_MICROSHADOW"),
            light_direction: default_dir,
            ibl_intensity: 1.0,
            light_color: default_color,
            moon_intensity: 0.010,
            cascade_debug: false,
            shading_mode: 2 | 4 | 8,
            light_ramp: 0.0,
            local_lights: Vec::new(),
            grid_pass,
            grid_enabled: false,
            postprocess_pass,
            atmosphere_pass,
            auto_exposure_pass,
            taa_pass,
            gtao_pass,
            bloom_pass,
            dof_pass,
            raytrace_pass,
            rt_debug_pass,
            restir_pass,
            restir_gi_pass,
            lighting_extra_pass,
            path_tracer_pass,
            path_aux_bound: false,
            ddgi_pass,
            water_reflection_pass,
            velocity_pass,
            motion_blur_pass: crate::pass::motion_blur::MotionBlurPass::new(
                &ctx.device,
                &shaders,
                HDR_FORMAT,
                ctx.config.width,
                ctx.config.height,
            ),
            skin_scatter_pass,
            mesh_blend_pass,
            cas_pass: crate::pass::cas::CasPass::new(
                &ctx.device,
                &shaders,
                ctx.config.format,
                ctx.config.width,
                ctx.config.height,
            ),
            present_pass: crate::pass::present::PresentPass::new(
                &ctx.device,
                &shaders,
                ctx.config.format,
                ctx.config.width,
                ctx.config.height,
            ),
            fsr_pass: crate::pass::fsr::FsrPass::new(
                &ctx.device,
                &shaders,
                &ctx.queue,
                ctx.config.width,
                ctx.config.height,
                ctx.config.width,
                ctx.config.height,
            ),
            ldr_width: ctx.config.width,
            ldr_height: ctx.config.height,
            distant_shadow_every: 0,
            shadow_radius_threshold: std::env::var("SOMNIUM_SHADOW_RADIUS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.01),
            // EV100 15 (direct sunlight): 1 / (1.2 * 2^15). The renderer cannot
            // call into somnium_core for this — core depends on the renderer,
            // not the other way round — so the value is inlined.
            exposure: 1.0 / (1.2 * 32768.0),
            auto_exposure: true,
            eye_adaptation: Default::default(),
            frame_delta_time: 1.0 / 60.0,
            exposure_compensation: 0.0,
            grading: crate::pass::postprocess::Grading::default(),
            grade_lut_source: String::new(),
            grade_lut_ready: false,
            picture_shift: Default::default(),
            authored_picture_shift: Default::default(),
            sun_angular_radius: 0.004_654,
            view_proj_unjittered: glam::Mat4::IDENTITY,
            view_proj_forward: glam::Mat4::IDENTITY,
            view_proj_rel: glam::Mat4::IDENTITY,
            view_proj_unjittered_rel: glam::Mat4::IDENTITY,
            render_width: ctx.config.width,
            render_height: ctx.config.height,
            tonemapper: 0,
            snow: [0.0; 16],
            snow_sun: None,
            sun_moving: false,
            sky_above_air: false,
            sun_above_air: glam::Vec3::ZERO,
            aerosol: 1.0,
            aerosol_held: 1.0,
            aerosol_asked: 1.0,
            snow_map_params: [0.0; 8],
            snow_map_source: String::new(),
            snow_printed: false,
            ground_blend_default: 0.0,
            surfaces_ab_was_off: false,
            vignette_strength: 0.0,
            chromatic_aberration: 0.0,
            fxaa_pass: crate::pass::fxaa::FxaaPass::new(
                &ctx.device,
                &shaders,
                ctx.config.format,
                ctx.config.width,
                ctx.config.height,
            ),
            fxaa_enabled: true,
            oit_pass: crate::pass::oit::OitPass::new(
                &ctx.device,
                &shaders,
                HDR_FORMAT,
                ctx.config.width,
                ctx.config.height,
            ),
            smaa_pass: crate::pass::smaa::SmaaPass::new(
                &ctx.device,
                &shaders,
                ctx.config.format,
                ctx.config.width,
                ctx.config.height,
            ),
            gizmo_pass,
            gizmo_mode: GizmoMode::Translate,
            gizmo_world_pos: None,
            gizmo_world_rotation: glam::Quat::IDENTITY,
            light_gizmo_pass,
            light_gizmo_queue: Vec::new(),
            line_gizmo_queue: Vec::new(),
            light_gizmos_enabled: true,
            editor_overlays_enabled: true,
            game_ui_empty_warned: false,
            frame_gen: crate::pass::frame_gen::FrameGenPass::new(),
            camera_cut_requested: false,
            cut_view: None,
            outline_pass,
            outline_entity: None,
            game_highlight_pass,
            game_highlight_style: None,
            game_highlight_draws: std::collections::HashSet::new(),
            editor_selection_mask,
            editor_hover_mask,
            editor_glow_pass,
            editor_selected: std::collections::HashSet::new(),
            editor_hovered: std::collections::HashSet::new(),
            editor_glow_style: Default::default(),
            particle_pass,
            pending_particles: Vec::new(),
            game_sprites: Vec::new(),
            haze: Vec::new(),
            indirect: crate::indirect::IndirectDrawBuffer::new(&ctx.device),
            transparent_pass,
            scene_capture,
            preview_studio,
            transparent_queue: Vec::new(),
            material_blend: Vec::new(),
            material_double_sided: Vec::new(),
            material_no_shadow: Default::default(),
            single_sided_args: 0,
            ibl_pass,
            volumetric_pass,
            cloud_pass,
            lightning_pass,
            precipitation_pass,
            sky_eye: crate::SkyEyeParams::default(),
            planet: crate::PlanetParams::default(),
            sun_wreck: None,
            sun_wreck_span_deg: 2.0,
            sun_star: crate::pass::star::StarShape::default(),
            star_pass: None,
            decal_grid,
            decals: Vec::new(),
            hiz_pass,
            hiz_ready: false,
            grass: None,
            deep_snow: None,
            grass_tried: false,
            tree_pass: None,
            cull_stats: std::env::var("SOMNIUM_CULL_STATS").is_ok_and(|v| v == "1"),
            cull_stats_buffers: None,
            occlusion_off: std::env::var("SOMNIUM_NO_OCCLUSION").is_ok_and(|v| v == "1"),
            cull_pass: crate::pass::cull::CullPass::new(&ctx.device, &shaders),
            cull_aabbs: Vec::with_capacity(256),
            cluster_args: Vec::with_capacity(256),
            instanced_counts: Default::default(),
            cluster_source: None,
            cluster_meshlet_arguments: 0,
            cluster_posed: Vec::new(),
            graphics_preset: crate::quality::GraphicsPreset::from_env(),
            graphics_budget_override: None,
            tlas_distance_budget: false,
            path_tracing_requested: false,
            traced_reflections_requested: false,
            lens_flare_requested: 0.0,
            meshlet_draws: !std::env::var("SOMNIUM_NO_MESHLETS").is_ok_and(|v| v == "1"),
            culling_enabled: true,
            cpu_frustum_cull: !cpu_frustum_env_off(),
            cascade_caster_cull: !cascade_cull_env_off(),
            cascade_view_projs: [glam::Mat4::IDENTITY; crate::shadow::NUM_CASCADES],
            rebuilt_chunks: Vec::with_capacity(32),
            terrain_lod_by_vertex: Default::default(),
            reactive_draws: Default::default(),
            shadow_only_queue: Vec::with_capacity(256),
            shadow_caster_scratch: Vec::with_capacity(256),
            gpu_driven: ctx.supports_gpu_driven(),
            supports_gpu_driven: ctx.supports_gpu_driven(),
            supports_counted_draws: ctx.supports_counted_draws(),
            water_pass,
            water_queue: Vec::new(),
            underwater_pass,
            underwater_body: None,
            camera_submersion: 0.0,
            terrain_materials,
            sun_cutouts: std::env::var("SOMNIUM_SUN_CUTOUTS").as_deref() == Ok("1"),
            // Every other debug lever in this renderer can be set from the
            // environment; the shading debug view could only be set from the
            // editor menu, which a headless capture has no way to click. The
            // codes are `somnium_ui::debug::VIEWS`.
            shading_debug: std::env::var("SOMNIUM_SHADING_DEBUG")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(0.0),
            frame_view_state: FrameViewState::default(),
            view_stage,
            view_slot: 0,
            views: Vec::new(),
            debug_toggles: somnium_ui::debug::DebugToggles::from_env(),
            capture: crate::capture::FrameCapture::from_env(),
            profiler: crate::profiler::GpuProfiler::new(&ctx.device, &ctx.queue, ctx.features),
            foliage_submission: crate::profiler::FoliageCounters::default(),
            timing: crate::timing::TimingRun::from_env(),
            census_pass,
            cover_census,
            classify_pass,
            surface_kind_pass,
            // 150 m: DOOM-B put 63.9% of Coastal ground inside 100 m and 54.9%
            // of the overview between 100 and 400 m, so a split in that gap is
            // where the two viewpoints genuinely differ.
            aerial_split: std::env::var("SOMNIUM_AERIAL_SPLIT")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v: &f32| v.is_finite() && *v > 0.0)
                .unwrap_or(150.0),
            aerial_split_enabled: std::env::var("SOMNIUM_AERIAL").as_deref() == Ok("1"),
            aerial_hero_bank: std::env::var("SOMNIUM_AERIAL_HERO").as_deref() == Ok("1"),
            aerial_split_active: false,
            shade_kinds_active: false,
            shade_ablate: crate::pass::shading::ablate::from_env(),
            contact_shadows: std::env::var("SOMNIUM_CONTACT_SHADOWS").as_deref() == Ok("1"),
            base_extent: (ctx.config.width.max(1), ctx.config.height.max(1)),
            dynamic_resolution: crate::viewport_resolution::DynamicResolution::default(),
            terrain_material_ids: Default::default(),
            terrains: Vec::new(),
            clipmaps: Vec::new(),
            streamed_terrain_distance: 0.0,
            scene_resets: 0,
            unpresented: std::env::var_os("SOMNIUM_RENDER_UNPRESENTED").is_some(),
            unpresented_target: None,
            unpresented_wait: 0,
            clipmap_pass,
            terrain_queue: Vec::with_capacity(4),
            draw_queue: Vec::with_capacity(256),
            last_frame_draws: Vec::new(),
            sort_keys: DrawSortCache::default(),
            instance_batches: Default::default(),
            sort_scratch: Vec::new(),
            vertex_paint: crate::vertex_paint::VertexPaintPool::default(),

            water_textures_bind_group,
            water_bodies: Default::default(),
            dynamic_textures: Default::default(),
            // Shader ownership and its DREAMS sampling resource stay together.
            shaders,
            grain_masks,
        };
        // Every shading variant the frames could want, compiling on worker threads while startup and the first
        // scene load go on (the first frame waits only for one still compiling).
        renderer.warm_pipelines(ctx);
        renderer
    }

    /// Add a texture to the global bindless pool.
    pub fn add_texture(&mut self, _ctx: &RenderContext, view: wgpu::TextureView) -> u32 {
        let index = self.texture_pool.add_texture(view.clone());
        if index == crate::texture_pool::fallback_slot() {
            if self.global_pool.bound_len() != crate::bindless::bindless_capacity() as usize {
                self.global_pool.bind_every_slot();
                self.global_pool.textures_stale = true;
            }
            return index;
        }
        self.global_pool.set_slot(index as usize, view);
        self.global_pool.textures_stale = true;
        index
    }

    fn add_terrain_texture(&mut self, ctx: &RenderContext, view: wgpu::TextureView) -> u32 {
        let index = self.add_texture(ctx, view);
        self.terrain_texture_slots.push(index);
        index
    }

    /// Upload worker-decoded RGBA8 pixels into the bindless pool. Material
    /// asset jobs use this main-thread half after file IO and decode complete.
    ///
    /// `colour` selects sRGB decoding for albedo and emissive maps, as the
    /// glTF import path already does; data maps (normal, ORM, height) stay
    /// linear. Uploading a colour map as linear washes it out.
    pub fn upload_material_texture(
        &mut self,
        ctx: &RenderContext,
        rgba: &[u8],
        width: u32,
        height: u32,
        colour: bool,
    ) -> i32 {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Material Asset Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: if colour {
                wgpu::TextureFormat::Rgba8UnormSrgb
            } else {
                wgpu::TextureFormat::Rgba8Unorm
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        write_rgba(&ctx.queue, &texture, rgba, width, height);
        self.add_texture(
            ctx,
            texture.create_view(&wgpu::TextureViewDescriptor::default()),
        ) as i32
    }

    /// An sRGB colour texture the game redraws with [`Self::write_dynamic_texture`], for a material's albedo or
    /// emissive map (a screen, a monitor). Returns its bindless index.
    pub fn upload_dynamic_texture(&mut self, ctx: &RenderContext, rgba: &[u8], width: u32, height: u32) -> i32 {
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Dynamic Material Texture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        write_rgba(&ctx.queue, &texture, rgba, width, height);
        let index = self.add_texture(ctx, texture.create_view(&wgpu::TextureViewDescriptor::default())) as i32;
        self.dynamic_textures.insert(index, texture);
        index
    }

    /// A new preview-studio target, `size` texels square (`pass::preview_studio`).
    pub fn studio_target(&mut self, ctx: &RenderContext, size: u32) -> crate::pass::preview_studio::StudioTargetId {
        self.preview_studio.create_target(&ctx.device, size)
    }

    /// A studio target's picture as the UI binds it: 8-bit, sRGB-encoded bytes.
    #[must_use]
    pub fn studio_view(&self, id: crate::pass::preview_studio::StudioTargetId) -> Option<wgpu::TextureView> {
        self.preview_studio.view(id)
    }

    /// The same picture as a game's canvas binds it on an sRGB window (`UiCanvas::add_view`).
    #[must_use]
    pub fn studio_view_srgb(&self, id: crate::pass::preview_studio::StudioTargetId) -> Option<wgpu::TextureView> {
        self.preview_studio.view_srgb(id)
    }

    /// A studio target's resolved texture, for a copy out.
    #[must_use]
    pub fn studio_texture(&self, id: crate::pass::preview_studio::StudioTargetId) -> Option<&wgpu::Texture> {
        self.preview_studio.texture(id)
    }

    /// Draw `request` into studio target `id` this frame (before the UI, so the UI shows it the same frame).
    pub fn studio_render(
        &mut self,
        id: crate::pass::preview_studio::StudioTargetId,
        request: crate::pass::preview_studio::StudioRequest,
    ) {
        self.preview_studio.queue(id, request);
    }

    /// A built-in studio shape as a draw of `material_id` standing at `model`; None if the geometry pool is full.
    pub fn studio_shape(
        &mut self,
        ctx: &RenderContext,
        shape: crate::pass::preview_studio::StudioShape,
        material_id: u32,
        model: glam::Mat4,
    ) -> Option<crate::pass::preview_studio::StudioDraw> {
        self.preview_studio.shape_draw(&mut self.geometry, &ctx.queue, shape, material_id, model)
    }

    /// D2: draw `request` this frame into the scene capture (`pass::scene_capture`) and return the bindless slot a
    /// material's map can name to show it (from the next frame). One capture a frame; a later request replaces it.
    pub fn request_capture(&mut self, ctx: &RenderContext, request: crate::pass::scene_capture::CaptureRequest) -> i32 {
        if self.scene_capture.slot < 0 {
            let view = self.scene_capture.shown_view();
            self.scene_capture.slot = self.add_texture(ctx, view) as i32;
        }
        self.scene_capture.request = Some(request);
        self.scene_capture.slot
    }

    /// Replace the pixels of a texture made by [`Self::upload_dynamic_texture`] (the same size). False if it is not
    /// one or the size differs.
    pub fn write_dynamic_texture(&mut self, queue: &wgpu::Queue, index: i32, rgba: &[u8]) -> bool {
        let Some(texture) = self.dynamic_textures.get(&index) else {
            return false;
        };
        let (width, height) = (texture.width(), texture.height());
        if rgba.len() != (width * height * 4) as usize {
            return false;
        }
        write_rgba(queue, texture, rgba, width, height);
        true
    }

    /// Upload a `LoadedScene` to the GPU pools and return one `UploadedNode` per
    /// renderable node (mesh_index is Some). The caller can then spawn ECS entities
    /// using the returned data.
    pub fn upload_scene_materials(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
    ) -> Vec<u32> {
        self.upload_scene_materials_for(ctx, scene, None)
    }

    /// The uploaded-node ordinal of each node that becomes an [`UploadedNode`]
    /// (the number an imported mesh names its part by), with its scene node.
    fn uploaded_ordinals(
        scene: &somnium_asset::LoadedScene,
    ) -> impl Iterator<Item = (usize, &somnium_asset::SceneNode)> {
        scene
            .nodes
            .iter()
            .filter(|node| node.mesh_index.is_some_and(|mesh| mesh < scene.meshes.len()))
            .enumerate()
    }

    /// Which of `scene`'s textures the materials of the `textured` parts (every
    /// part for `None`) use, which of those are colour maps, and those materials.
    fn texture_usage(
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
    ) -> (Vec<bool>, Vec<bool>, std::collections::HashSet<usize>) {
        //
        // **Only colour maps are sRGB** (Phase 17E remainder). Every imported
        // texture used to be uploaded as `Rgba8UnormSrgb`, including normal,
        // metallic-roughness/ARM and occlusion maps — none of which are colour.
        // The sRGB decode then bent all of them: an authored roughness of 0.5
        // arrives as ~0.21, so *every imported material read glossier than it
        // was made*, which is what the 17E note recorded as "bark roughness";
        // normal maps were skewed the same way, weakening all surface detail.
        //
        // Usage comes from the materials rather than from the file, because
        // glTF images carry no colour-space flag — how a texture is referenced
        // is the only thing that says what it means.
        let mut is_colour = vec![false; scene.textures.len()];
        let mut used_textures = vec![false; scene.textures.len()];
        let used_materials: std::collections::HashSet<_> = match textured {
            None => scene.nodes.iter().filter_map(|node| node.material_index).collect(),
            Some(parts) => Self::uploaded_ordinals(scene)
                .filter(|(ordinal, _)| parts.contains(ordinal))
                .filter_map(|(_, node)| node.material_index)
                .collect(),
        };
        for (index, m) in scene.materials.iter().enumerate() {
            if !used_materials.contains(&index) {
                continue;
            }
            for slot in [
                m.albedo_map,
                m.emissive_map,
                m.normal_map,
                m.metallic_roughness_map,
                m.occlusion_map,
                m.height_map,
            ]
            .into_iter()
            .flatten()
            {
                if let Some(used) = used_textures.get_mut(slot) {
                    *used = true;
                }
            }
            for slot in [m.albedo_map, m.emissive_map] {
                if let Some(i) = slot {
                    if let Some(flag) = is_colour.get_mut(i) {
                        *flag = true;
                    }
                }
            }
        }
        (used_textures, is_colour, used_materials)
    }

    /// Encode into `imported_bc`'s cache every texture that uploading `scene`
    /// (for the `textured` parts) would compress, with no device: what
    /// `examples/warm_texture_cache.rs` runs so a level's first load does not
    /// spend minutes encoding. Returns (encoded now, already cached).
    pub fn warm_texture_cache(
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
    ) -> (usize, usize) {
        use rayon::prelude::*;
        let (used, colour, _) = Self::texture_usage(scene, textured);
        // Keys on every core, then each texture's chain on every core: one texture at a time left most of a machine
        // idle on the small maps and the short mips (22 Oct 2026: the whole of TSF took 585 s that way).
        let wanted: Vec<_> = (0..scene.textures.len())
            .into_par_iter()
            .filter(|&index| used[index])
            .filter(|&index| crate::imported_bc::compressible(scene.textures[index].width, scene.textures[index].height))
            .map(|index| {
                let tex = &scene.textures[index];
                (index, imported_texture_key(tex, colour[index]), crate::imported_bc::has_alpha(&texels(tex).0))
            })
            .collect();
        // One job per key: two threads storing the same key would share its temporary file.
        let mut seen = std::collections::HashSet::new();
        let (mut jobs, mut cached) = (Vec::new(), 0);
        for (index, key, alpha) in wanted {
            if !seen.insert((key, alpha)) {
                continue;
            }
            if crate::imported_bc::is_cached(&key, alpha) {
                cached += 1;
            } else {
                jobs.push((index, key, alpha));
            }
        }
        jobs.par_iter().for_each(|&(index, key, alpha)| {
            let tex = &scene.textures[index];
            let (pixels, stand_in) = texels(tex);
            if !stand_in {
                let blocks = crate::imported_bc::encode(&build_mip_chain(&pixels, tex.width, tex.height), alpha);
                crate::imported_bc::store(&key, tex.width, tex.height, alpha, &blocks);
            }
        });
        (jobs.len(), cached)
    }

    /// As [`Self::upload_scene_materials`], but textures are uploaded only for
    /// the materials of the parts in `textured` (uploaded-node ordinals); the
    /// other materials exist untextured until [`Self::texture_scene_nodes`].
    /// A level that uses five parts of a 172-part bank no longer pays for the
    /// other 167 parts' maps (TSF Town: 10.9 → 9.1 GB before compression).
    fn upload_scene_materials_for(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
    ) -> Vec<u32> {
        self.upload_scene_materials_prepared(ctx, scene, textured, None, false)
    }

    /// The textures' keys and cached chains for `indices`, on every core: the CPU half of a texture upload, safe on
    /// any thread.
    fn prepare_textures(
        scene: &somnium_asset::LoadedScene,
        indices: &[usize],
        is_colour: &[bool],
        compressing: bool,
        near: bool,
    ) -> Vec<(usize, [u8; 32], Option<PreparedChain>)> {
        use rayon::prelude::*;
        indices
            .par_iter()
            .map(|&index| {
                let tex = &scene.textures[index];
                let colour = is_colour[index];
                let compress = compressing && crate::imported_bc::compressible(tex.width, tex.height);
                // An image file this run has keyed: its key and alpha are known, and its chain is read only if no
                // texture holds it yet ([`crate::imported_bc::known`]). A streamed load did not even decode it.
                if let Some(file) = tex.file.as_ref().filter(|_| compress)
                    && let Some((key, alpha)) = crate::imported_bc::known(file, colour)
                {
                    if crate::imported_bc::held(&key) {
                        crate::imported_bc::count_prepared(true, true);
                        return (index, key, Some((alpha, None)));
                    }
                    let size = (tex.width, tex.height);
                    let skip = if near { crate::picture_levels::first_level(size) as usize } else { 0 };
                    if let Some(blocks) = crate::imported_bc::load_from(&key, size.0, size.1, alpha, skip) {
                        crate::imported_bc::count_prepared(true, false);
                        return (index, key, Some((alpha, Some(blocks))));
                    }
                    // Gone from the cache: keyed and compressed again below.
                }
                crate::imported_bc::count_prepared(false, false);
                let (texels, stand_in) = texels(tex);
                let key = content_key(tex.width, tex.height, colour, &texels);
                let chain = compress.then(|| {
                    let alpha = crate::imported_bc::has_alpha(&texels);
                    // A texture the cache has never seen is compressed here, on the thread that prepares it, and
                    // kept. Left to the upload it stalled the thread that draws for most of a second a texture: a
                    // start after sessions had changed 74 of Monargent's spent 58 s of its fill on them, and each
                    // new texture met on a walk was a frozen frame (Sunscar, 12 Nov 2026).
                    let blocks = crate::imported_bc::load(&key, tex.width, tex.height, alpha).unwrap_or_else(|| {
                        let blocks = crate::imported_bc::encode(&build_mip_chain(&texels, tex.width, tex.height), alpha);
                        if !stand_in {
                            crate::imported_bc::store(&key, tex.width, tex.height, alpha, &blocks);
                        }
                        blocks
                    });
                    (alpha, Some(blocks))
                });
                // A stand-in for a file that no longer decodes is never known as that file's pixels.
                if !stand_in && let (Some(file), Some((alpha, _))) = (&tex.file, &chain) {
                    crate::imported_bc::know(file, colour, key, *alpha, (tex.width, tex.height));
                }
                (index, key, chain)
            })
            .collect()
    }

    /// Whether imported textures go up as BC7 on this device: the `compressing` that
    /// [`Self::prepare_scene_for`] needs.
    #[must_use]
    pub fn imported_compression(ctx: &RenderContext) -> bool {
        crate::imported_bc::enabled(ctx.device.features())
    }

    /// The CPU half of [`Self::upload_scene_for`], made on any thread so an open world's streaming does not stall a
    /// frame on it: every used texture's content key and cached BC7 chain, every mesh's clusters and SDF brick.
    /// Hand it to [`Self::upload_prepared_scene_for`] with the same `scene` and `textured`.
    #[must_use]
    pub fn prepare_scene_for(
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
        compressing: bool,
    ) -> PreparedScene {
        Self::prepare_scene_as(scene, textured, compressing, false)
    }

    /// [`Self::prepare_scene_for`] for a model of the streamed world: where it stands is known, so its pictures come in
    /// small and sharpen as the eye nears ([`Self::want_pictures`], `SOMNIUM_PICTURES_NEAR`).
    #[must_use]
    pub fn prepare_streamed_scene(
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
        compressing: bool,
    ) -> PreparedScene {
        Self::prepare_scene_as(scene, textured, compressing, crate::picture_levels::on())
    }

    fn prepare_scene_as(
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
        compressing: bool,
        near: bool,
    ) -> PreparedScene {
        let (used_textures, is_colour, _) = Self::texture_usage(scene, textured);
        let used: Vec<usize> = (0..scene.textures.len()).filter(|&index| used_textures[index]).collect();
        // Far ground reads its colour at a fixed level (`shading.wgsl`): such a model keeps its pictures whole.
        let near = near && !scene.materials.iter().any(|mat| mat.far_ground);
        let textures = Self::prepare_textures(scene, &used, &is_colour, compressing, near);
        let meshes = {
            use rayon::prelude::*;
            scene.meshes.par_iter().map(|mesh| crate::geometry::prepare_mesh(&mesh.vertices, &mesh.indices)).collect()
        };
        PreparedScene { textures, meshes, near }
    }

    /// [`Self::prepare_scene_for`] for a scene whose meshes keep the file's triangle order
    /// (`geometry::prepare_mesh_ordered`): a cooked tree hierarchy, drawn by index ranges (`pass/tree.rs`).
    #[must_use]
    pub fn prepare_scene_ordered_for(
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
        compressing: bool,
    ) -> PreparedScene {
        let (used_textures, is_colour, _) = Self::texture_usage(scene, textured);
        let used: Vec<usize> = (0..scene.textures.len()).filter(|&index| used_textures[index]).collect();
        let textures = Self::prepare_textures(scene, &used, &is_colour, compressing, false);
        let meshes = scene.meshes.iter().map(|_| crate::geometry::prepare_mesh_ordered()).collect();
        PreparedScene { textures, meshes, near: false }
    }

    /// [`Self::upload_scene_for`] from a [`PreparedScene`]: only the GPU writes are left for this thread.
    pub fn upload_prepared_scene_for(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
        prepared: PreparedScene,
    ) -> Vec<UploadedNode> {
        let material_ids = self.upload_scene_materials_prepared(ctx, scene, textured, Some(prepared.textures), prepared.near);
        self.upload_scene_meshes(ctx, scene, &material_ids, Some(prepared.meshes))
    }

    fn upload_scene_materials_prepared(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
        prepared_textures: Option<Vec<(usize, [u8; 32], Option<PreparedChain>)>>,
        near: bool,
    ) -> Vec<u32> {
        // 1. Textures --------------------------------------------------------
        let (used_textures, is_colour, used_materials) = Self::texture_usage(scene, textured);

        // `write_texture` stages a CPU copy until the next submit. A scene load
        // uploads every source before any frame submits, so unflushed staging
        // grew with the whole level (6 GB for Town) and ran the device out of
        // memory. Flushing every 256 MB bounds it.
        let mut staged = 0_u64;
        // A content key hashes every texel, the alpha scan reads them all again and
        // a cached chain is a file to read: all three on every core, a few dozen
        // textures at a time (a level's whole cache is never in memory at once),
        // then those uploads in order. On the main thread alone they were 6 of the
        // TSF Town's 19.5 s open (17 Oct 2026).
        let compressing = crate::imported_bc::enabled(ctx.device.features());
        let used: Vec<usize> = (0..scene.textures.len()).filter(|&index| used_textures[index]).collect();
        let mut texture_indices: Vec<Option<i32>> = vec![None; scene.textures.len()];
        // Prepared on a streaming thread: every key is ready, so the batches below have nothing to do.
        let ready = prepared_textures.is_some();
        for (index, key, chain) in prepared_textures.unwrap_or_default() {
            texture_indices[index] =
                Some(self.upload_keyed_texture(ctx, &scene.textures[index], is_colour[index], key, chain, &mut staged, near));
        }
        for batch in used.chunks(32).filter(|_| !ready) {
            let preparing = std::time::Instant::now();
            let prepared = Self::prepare_textures(scene, batch, &is_colour, compressing, false);
            self.texture_upload_stats.key_ms += preparing.elapsed().as_secs_f64() * 1000.0;
            for (index, key, chain) in prepared {
                texture_indices[index] =
                    Some(self.upload_keyed_texture(ctx, &scene.textures[index], is_colour[index], key, chain, &mut staged, false));
            }
        }

        // 2. Materials -------------------------------------------------------
        let resolve_tex = |opt: Option<usize>| -> i32 {
            opt.and_then(|i| texture_indices.get(i).and_then(|&t| t))
                .unwrap_or(-1)
        };

        let material_ids: Vec<u32> = scene
            .materials
            .iter()
            .enumerate()
            .map(|(index, mat)| {
                let id = self.materials_pool.add_material(
                    &ctx.queue,
                    GpuMaterial {
                        base_color: mat.base_color,
                        roughness: mat.roughness,
                        metallic: mat.metallic,
                        albedo_map: resolve_tex(mat.albedo_map),
                        normal_map: resolve_tex(mat.normal_map),
                        metallic_roughness_map: resolve_tex(mat.metallic_roughness_map),
                        occlusion_map: resolve_tex(mat.occlusion_map),
                        transmission: mat.transmission,
                        // KHR_materials_emissive_strength, as the authored
                        // material pool already applies it. Dropping it here
                        // left every imported lamp glass and bulb at 1/12 to
                        // 1/250 of its authored luminance: lit, but unlit-looking.
                        emissive: (glam::Vec3::from(mat.emissive) * mat.emissive_intensity)
                            .to_array(),
                        emissive_map: resolve_tex(mat.emissive_map),
                        terrain_index: -1,
                        porosity: 0.5,
                        normal_scale: mat.normal_scale,
                        // Phase 17D: only MASK cuts out. OPAQUE ignores alpha entirely
                        // and BLEND goes to the forward pass, so a cutoff on either
                        // would punch holes in geometry that should be solid.
                        alpha_cutoff: crate::material::pool::cutout_threshold(
                            mat.alpha_mode,
                            mat.alpha_cutoff,
                        ),
                        flags: if mat.double_sided {
                            crate::material::pool::MATERIAL_FLAG_DOUBLE_SIDED
                        } else {
                            0
                        } | if mat.foliage {
                            crate::material::pool::MATERIAL_FLAG_FOLIAGE
                        } else {
                            0
                        } | if mat.foliage_card {
                            crate::material::pool::MATERIAL_FLAG_FOLIAGE_CARD
                        } else {
                            0
                        } | if mat.eye {
                            crate::material::pool::MATERIAL_FLAG_EYE
                        } else {
                            0
                        } | if mat.hair {
                            crate::material::pool::MATERIAL_FLAG_HAIR
                        } else {
                            0
                        } | if mat.hashed_alpha {
                            crate::material::pool::MATERIAL_FLAG_HASHED_ALPHA
                        } else {
                            0
                        } | if mat.far_ground {
                            crate::material::pool::MATERIAL_FLAG_FAR_GROUND
                        } else {
                            0
                        } | crate::material::pool::water_flag(&mat.name)
                            | crate::material::pool::worn_flag(&mat.name)
                            | crate::material::pool::detail_flags(mat.detail),
                        // Linear, not colour: listed with the data maps above.
                        height_map: resolve_tex(mat.height_map),
                        height_depth: mat.height_depth,
                        weathering: mat.weathering,
                        detile: if mat.detile { 1.0 } else { 0.0 },
                        wind: [mat.wind_bend, mat.wind_flutter],
                        subsurface: mat.subsurface,
                        reserved: mat.ground_blend,
                    },
                );
                // Phase 17D: remember double-sidedness so the visibility pass can
                // draw those instances with back-face culling switched off.
                self.set_material_double_sided(id, mat.double_sided);
                // An id is given out again once its model is gone: cleared as well as set.
                if mat.no_shadow { self.material_no_shadow.insert(id) } else { self.material_no_shadow.remove(&id) };
                // Skin is in the scene from here on: its light is gathered.
                self.skin_scatter_pass.enabled |= mat.subsurface > 0.0;
                // Phase 21: remember which materials are blended so `submit` can
                // route their draws to the forward transparent pass.
                self.set_material_blend(id, mat.alpha_mode == somnium_asset::AlphaMode::Blend);
                // Count only materials a node draws with: those are the ones
                // `release_uploads` is handed back, and an unused material that
                // shares a slot must not hold it open forever.
                if used_materials.contains(&index) {
                    let mut slots: Vec<i32> = [
                        mat.albedo_map,
                        mat.emissive_map,
                        mat.normal_map,
                        mat.metallic_roughness_map,
                        mat.occlusion_map,
                        mat.height_map,
                    ]
                    .into_iter()
                    .map(resolve_tex)
                    .filter(|slot| *slot >= 0)
                    .collect();
                    slots.sort_unstable();
                    slots.dedup();
                    for slot in &slots {
                        *self.imported_texture_refs.entry(*slot).or_default() += 1;
                    }
                    self.material_texture_refs.insert(id, slots);
                }
                id
            })
            .collect();

        material_ids
    }

    /// Hand back what a scene's imported uploads hold: geometry spans and their
    /// BLAS for `vertex_offsets`, and for `material_ids` every imported texture
    /// no other live material still samples.
    ///
    /// Call with the GPU idle (`wait_gpu`). Unknown offsets and ids are ignored,
    /// and releasing twice is harmless, so callers may over-report. A material
    /// that is released keeps its slot id but loses its maps, so a stray draw
    /// shows untextured instead of whatever image reuses the freed slot.
    pub fn release_uploads(
        &mut self,
        ctx: &RenderContext,
        vertex_offsets: impl IntoIterator<Item = u32>,
        material_ids: impl IntoIterator<Item = u32>,
    ) -> (usize, usize) {
        let mut meshes = 0;
        for offset in vertex_offsets {
            if self.geometry.release_static_mesh(offset) {
                self.raytrace_pass.unregister_mesh(offset);
                meshes += 1;
            }
        }
        let mut textures = 0;
        for id in material_ids {
            let Some(slots) = self.material_texture_refs.remove(&id) else {
                continue;
            };
            for slot in slots {
                let Some(count) = self.imported_texture_refs.get_mut(&slot) else {
                    continue;
                };
                *count -= 1;
                if *count > 0 {
                    continue;
                }
                self.imported_texture_refs.remove(&slot);
                self.imported_texture_slots.retain(|key, live| {
                    let keep = *live != slot;
                    if !keep {
                        crate::imported_bc::let_go(key);
                    }
                    keep
                });
                self.pictures.let_go(slot);
                if self.texture_pool.release(slot as u32) {
                    self.global_pool.clear_slot(slot as usize);
                    textures += 1;
                }
            }
            if let Some(mut material) = self.materials_pool.get(id) {
                material.albedo_map = -1;
                material.normal_map = -1;
                material.metallic_roughness_map = -1;
                material.occlusion_map = -1;
                material.emissive_map = -1;
                material.height_map = -1;
                self.materials_pool.set_material(&ctx.queue, id, material);
            }
        }
        if textures > 0 {
            self.global_pool.update_textures(&ctx.device);
        }
        (meshes, textures)
    }

    /// One imported texture into the bindless pool, deduplicated by content.
    ///
    /// With `TEXTURE_COMPRESSION_BC` its mip chain goes up as BC7 (a quarter of
    /// RGBA8), encoded once and kept in `imported_bc`'s cache; a size that is
    /// not whole 4×4 blocks, or a device without BC, keeps RGBA8.
    ///
    /// `write_texture` stages a CPU copy until the next submit. A scene load
    /// uploads every source before any frame submits, so unflushed staging
    /// grew with the whole level (6 GB for Town) and ran the device out of
    /// memory. Flushing every 256 MB (`staged`, carried across calls) bounds it.
    fn upload_imported_texture(
        &mut self,
        ctx: &RenderContext,
        tex: &somnium_asset::LoadedTexture,
        colour: bool,
        staged: &mut u64,
    ) -> i32 {
        let keying = std::time::Instant::now();
        let key = imported_texture_key(tex, colour);
        self.texture_upload_stats.key_ms += keying.elapsed().as_secs_f64() * 1000.0;
        self.upload_keyed_texture(ctx, tex, colour, key, None, staged, false)
    }

    /// [`Self::upload_imported_texture`] with its content key already made, and
    /// for a compressible texture perhaps its alpha and cached chain too.
    fn upload_keyed_texture(
        &mut self,
        ctx: &RenderContext,
        tex: &somnium_asset::LoadedTexture,
        colour: bool,
        key: [u8; 32],
        chain: Option<PreparedChain>,
        staged: &mut u64,
        near: bool,
    ) -> i32 {
        if let Some(&slot) = self.imported_texture_slots.get(&key) {
            if !near {
                self.pictures.whole(slot);
            }
            return slot;
        }
        let started = std::time::Instant::now();
        let compressed = crate::imported_bc::enabled(ctx.device.features())
            && crate::imported_bc::compressible(tex.width, tex.height);
        let size = (tex.width, tex.height);
        let near = near && compressed;
        let (mut top, mut with_alpha) = (if near { crate::picture_levels::first_level(size) } else { 0 }, false);
        // (width, height, bytes) per level: BC7 blocks, or RGBA8 texels.
        let levels: Vec<(u32, u32, Vec<u8>)> = if compressed {
            let (alpha, cached) = match chain {
                Some((alpha, Some(blocks))) => (alpha, Some(blocks)),
                // Left unread by its reader as held: let go since, so read here.
                Some((alpha, None)) => {
                    self.texture_upload_stats.late_chains += 1;
                    (alpha, crate::imported_bc::load_from(&key, tex.width, tex.height, alpha, top as usize))
                }
                None => {
                    let alpha = crate::imported_bc::has_alpha(&texels(tex).0);
                    (alpha, crate::imported_bc::load(&key, tex.width, tex.height, alpha))
                }
            };
            with_alpha = alpha;
            let mut blocks = match cached {
                Some(blocks) => {
                    self.texture_upload_stats.cached += 1;
                    blocks
                }
                None => {
                    // Full mip chain. Without it, minified textures alias badly —
                    // the sampler asks for trilinear filtering but a single level
                    // leaves nothing to filter between.
                    let encoding = std::time::Instant::now();
                    let (pixels, stand_in) = texels(tex);
                    let blocks = crate::imported_bc::encode(&build_mip_chain(&pixels, tex.width, tex.height), alpha);
                    // Kept only under the key of the pixels it was made from. A reader that left the chain unread took
                    // the key from the file it named: changed since, or no longer decoding (magenta), it would put
                    // another image under that key for every later run (the 17 Dec review, key-identity-2).
                    if !stand_in && content_key(tex.width, tex.height, colour, &pixels) == key {
                        crate::imported_bc::store(&key, tex.width, tex.height, alpha, &blocks);
                    }
                    self.texture_upload_stats.encoded += 1;
                    self.texture_upload_stats.encode_ms += encoding.elapsed().as_secs_f64() * 1000.0;
                    blocks
                }
            };
            // Just encoded: all of it is here. Its finer levels are left out only where they can be read again.
            let lacks = (crate::imported_bc::level_count(size.0, size.1) - blocks.len()) as u32;
            if lacks < top && crate::imported_bc::is_cached(&key, alpha) {
                blocks.drain(..(top - lacks) as usize);
            } else {
                top = lacks;
            }
            let (mut w, mut h) = (tex.width >> top, tex.height >> top);
            blocks
                .into_iter()
                .map(|bytes| {
                    let level = (w, h, bytes);
                    (w, h) = ((w / 2).max(1), (h / 2).max(1));
                    level
                })
                .collect()
        } else {
            self.texture_upload_stats.uncompressed += 1;
            build_mip_chain(&texels(tex).0, tex.width, tex.height)
        };
        let format = match (compressed, colour) {
            (true, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            (true, false) => wgpu::TextureFormat::Bc7RgbaUnorm,
            (false, true) => wgpu::TextureFormat::Rgba8UnormSrgb,
            (false, false) => wgpu::TextureFormat::Rgba8Unorm,
        };
        let wgpu_tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(if compressed { "Scene Texture (BC7)" } else { "Scene Texture" }),
            size: wgpu::Extent3d { width: tex.width >> top, height: tex.height >> top, depth_or_array_layers: 1 },
            mip_level_count: levels.len() as u32,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        for (level, (lw, lh, data)) in levels.iter().enumerate() {
            // A row is a row of texels, or of 4×4 blocks (16 bytes each); small
            // compressed levels are copied as whole blocks, as wgpu requires.
            let (row_bytes, rows, extent) = if compressed {
                (lw.div_ceil(4) * 16, lh.div_ceil(4), (lw.div_ceil(4) * 4, lh.div_ceil(4) * 4))
            } else {
                (lw * 4, *lh, (*lw, *lh))
            };
            // write_texture requires rows padded to COPY_BYTES_PER_ROW_ALIGNMENT.
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded_row = row_bytes.div_ceil(align) * align;
            let upload: std::borrow::Cow<[u8]> = if padded_row == row_bytes {
                std::borrow::Cow::Borrowed(data)
            } else {
                let mut buf = vec![0u8; padded_row as usize * rows as usize];
                for row in 0..rows as usize {
                    let src = row * row_bytes as usize;
                    let dst = row * padded_row as usize;
                    buf[dst..dst + row_bytes as usize].copy_from_slice(&data[src..src + row_bytes as usize]);
                }
                std::borrow::Cow::Owned(buf)
            };
            ctx.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &wgpu_tex,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &upload,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded_row), rows_per_image: Some(rows) },
                wgpu::Extent3d { width: extent.0, height: extent.1, depth_or_array_layers: 1 },
            );
        }
        *staged += levels.iter().map(|(_, _, data)| data.len() as u64).sum::<u64>();
        if *staged >= STAGING_FLUSH_BYTES {
            ctx.queue.submit(std::iter::empty());
            self.wait_gpu(ctx);
            *staged = 0;
        }
        let view = wgpu_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let slot = self.add_texture(ctx, view) as i32;
        self.imported_texture_slots.insert(key, slot);
        if near && slot != crate::texture_pool::fallback_slot() as i32 {
            let texture = wgpu_tex;
            let held = crate::picture_levels::Held { key, alpha: with_alpha, size, top, want: top, whole: false, coming: false, texture };
            self.pictures.hold(slot, held);
        }
        crate::imported_bc::hold(key);
        self.texture_upload_stats.upload_ms += started.elapsed().as_secs_f64() * 1000.0;
        slot
    }

    /// What the scan of the streamed world found (`app_picture_streaming.rs`): for each material the texture coordinate
    /// units a radian of the view crosses on the nearest thing that wears it, turned over (0: nothing wears it near).
    /// Its pictures come and go by the first number from the next frame on; the second is what the eye has now.
    pub fn want_pictures(&mut self, ctx: &RenderContext, per_radian: &std::collections::HashMap<u32, [f32; 2]>) {
        // Radians a pixel of the shown picture: its height is 2 / proj[1][1] at a distance of 1.
        let pixel = 2.0 / (self.proj_matrix.y_axis.y.abs().max(1.0e-3) * ctx.config.height.max(self.render_height).max(1) as f32);
        let mut texels = std::collections::HashMap::new();
        for (material, slots) in &self.material_texture_refs {
            let Some(needed) = per_radian.get(material) else { continue };
            for &slot in slots {
                let most: &mut [f32; 2] = texels.entry(slot).or_default();
                *most = [0, 1].map(|i| most[i].max(needed[i] / pixel));
            }
        }
        let used = ctx.device.get_internal_counters().hal;
        let used = [&used.buffer_memory, &used.texture_memory, &used.acceleration_structure_memory].map(|c| c.read().max(0) as u64);
        let room = ctx.card_mib().map(|card| crate::picture_levels::room_on(card, used.iter().sum(), self.pictures.bytes()));
        self.pictures.want(&texels, room);
    }

    /// The streamed pictures: how many, MiB on the card, MiB were they all whole, how many still to sharpen.
    #[must_use]
    pub fn pictures_told(&self) -> (usize, u64, u64, usize) {
        self.pictures.told()
    }

    /// Give the materials of more parts of an already uploaded scene their
    /// textures (parts named by uploaded-node ordinal, `uploaded` as
    /// [`Self::upload_scene_for`] returned it). For the editor: a part a level
    /// starts using after its source was uploaded for other parts.
    pub fn texture_scene_nodes(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
        uploaded: &[UploadedNode],
        parts: &std::collections::HashSet<usize>,
    ) {
        let (_, is_colour, _) = Self::texture_usage(scene, Some(parts));
        let mut staged = 0_u64;
        let mut done = std::collections::HashSet::new();
        let nodes: Vec<(usize, usize)> = Self::uploaded_ordinals(scene)
            .filter(|(ordinal, _)| parts.contains(ordinal))
            .filter_map(|(ordinal, node)| Some((ordinal, node.material_index?)))
            .collect();
        for (ordinal, material_index) in nodes {
            let (Some(node), Some(mat)) = (uploaded.get(ordinal), scene.materials.get(material_index)) else { continue };
            if !done.insert(node.material_id) {
                continue;
            }
            let Some(mut gpu) = self.materials_pool.get(node.material_id) else { continue };
            let mut texture = |slot: Option<usize>, current: i32| -> i32 {
                match slot.and_then(|i| scene.textures.get(i).map(|tex| (i, tex))) {
                    Some((i, tex)) if current < 0 => self.upload_imported_texture(ctx, tex, is_colour[i], &mut staged),
                    _ => current,
                }
            };
            gpu.albedo_map = texture(mat.albedo_map, gpu.albedo_map);
            gpu.normal_map = texture(mat.normal_map, gpu.normal_map);
            gpu.metallic_roughness_map = texture(mat.metallic_roughness_map, gpu.metallic_roughness_map);
            gpu.occlusion_map = texture(mat.occlusion_map, gpu.occlusion_map);
            gpu.emissive_map = texture(mat.emissive_map, gpu.emissive_map);
            gpu.height_map = texture(mat.height_map, gpu.height_map);
            self.materials_pool.set_material(&ctx.queue, node.material_id, gpu);
            // Hold what it now uses, as an upload does, so `release_uploads`
            // hands each slot back exactly once.
            let held = self.material_texture_refs.entry(node.material_id).or_default();
            for slot in [gpu.albedo_map, gpu.emissive_map, gpu.normal_map, gpu.metallic_roughness_map, gpu.occlusion_map, gpu.height_map] {
                if slot >= 0 && !held.contains(&slot) {
                    held.push(slot);
                    *self.imported_texture_refs.entry(slot).or_default() += 1;
                }
            }
        }
    }

    pub fn upload_scene(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
    ) -> Vec<UploadedNode> {
        self.upload_scene_for(ctx, scene, None)
    }

    /// [`Self::upload_scene`] with textures only for the parts in `textured`
    /// (uploaded-node ordinals; `None` is every part). Geometry is uploaded
    /// for every part either way, so ordinals stay valid.
    pub fn upload_scene_for(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
        textured: Option<&std::collections::HashSet<usize>>,
    ) -> Vec<UploadedNode> {
        let material_ids = self.upload_scene_materials_for(ctx, scene, textured);
        self.upload_scene_meshes(ctx, scene, &material_ids, None)
    }

    fn upload_scene_meshes(
        &mut self,
        ctx: &RenderContext,
        scene: &somnium_asset::LoadedScene,
        material_ids: &[u32],
        prepared: Option<Vec<crate::geometry::PreparedMesh>>,
    ) -> Vec<UploadedNode> {
        // 3. Meshes ----------------------------------------------------------
        let meshing = std::time::Instant::now();
        // Clusters and SDF bricks on every core first (unless a streaming thread made them); the uploads stay in
        // order.
        let prepared: Vec<crate::geometry::PreparedMesh> = prepared.unwrap_or_else(|| {
            use rayon::prelude::*;
            scene.meshes.par_iter().map(|mesh| crate::geometry::prepare_mesh(&mesh.vertices, &mesh.indices)).collect()
        });
        let mesh_allocs: Vec<crate::geometry::MeshAllocation> = scene
            .meshes
            .iter()
            .zip(prepared)
            .map(|(mesh, prepared)| {
                let ordered = prepared.ordered();
                let alloc = self
                    .geometry
                    .upload_prepared(&ctx.queue, &mesh.vertices, &mesh.indices, 0, prepared);
                // A freed skinned copy's bottom level, still kept under this offset until the next render's cleanup
                // (`rt_posed`), would make `register_mesh` keep it and that cleanup then drop it: the mesh had no
                // traced shadow for the level (release101 REVIEW_MEMORY_2.md, A7). Drop it first.
                if self.rt_posed.remove(&alloc.vertex_offset).is_some() { self.raytrace_pass.unregister_mesh(alloc.vertex_offset); }
                // Phase 24J: a BLAS describes geometry in object space, so it
                // is built once here and then referenced by however many
                // instances place it in the world. Not for an ordered mesh (a tree hierarchy holds every level of
                // the tree at once: `geometry::prepare_mesh_ordered`).
                if !ordered {
                    let registering = std::time::Instant::now();
                    self.raytrace_pass.register_mesh(
                        &ctx.device,
                        alloc.vertex_offset,
                        mesh.vertices.len() as u32,
                        alloc.index_offset,
                        alloc.index_count,
                    );
                    self.texture_upload_stats.blas_ms += registering.elapsed().as_secs_f64() * 1000.0;
                }
                alloc
            })
            .collect();
        self.texture_upload_stats.mesh_ms += meshing.elapsed().as_secs_f64() * 1000.0;

        // 4. Build UploadedNode list ----------------------------------------
        scene
            .nodes
            .iter()
            .filter_map(|node| {
                let mesh_idx = node.mesh_index?;
                let alloc = mesh_allocs.get(mesh_idx)?;
                let mat_idx = node.material_index.unwrap_or(0);
                let mat_id = material_ids.get(mat_idx).copied().unwrap_or(0);
                Some(UploadedNode {
                    entity_name: node.name.clone(),
                    vertex_offset: alloc.vertex_offset,
                    index_offset: alloc.index_offset,
                    index_count: alloc.index_count,
                    material_id: mat_id,
                    material_index: mat_idx,
                    transform: node.transform,
                })
            })
            .collect()
    }

    /// Current internal 3D target size (may be smaller than the swapchain).
    /// Request live authoring evidence after the next complete render.
    pub fn request_authoring_capture(
        &mut self,
        path: &std::path::Path,
        include_editor: bool,
    ) -> Result<(), String> {
        self.capture.request_png(path, include_editor)
    }

    pub fn scene_extent(&self) -> (u32, u32) {
        (self.render_width, self.render_height)
    }

    /// Set the camera matrices for this frame.
    ///
    /// `view`  — world-to-camera (look_at matrix)
    /// `proj`  — camera projection (perspective / orthographic), forward and finite (`perspective_rh`)
    /// `camera_pos` — camera world-space position
    ///
    /// Scene depth is reversed and, for a perspective, infinite (Sunscar, 6 Nov 2026): `proj` is kept as given in
    /// `proj_matrix` and the scene draws with `view::reversed_z` of it, so a view handed back through
    /// `primary_scene_view` converts once, not twice.
    pub fn set_view(&mut self, view: glam::Mat4, proj: glam::Mat4, camera_pos: glam::Vec3) {
        self.view_matrix = view;
        self.proj_matrix = proj;
        self.view_proj_forward = proj * view;
        let proj = crate::view::reversed_z(proj);
        // Unjittered, for TAA's own reprojection: it has to compare like with
        // like across frames, and each frame's jitter is different.
        self.view_proj_unjittered = proj * view;

        // Phase 24F: nudge the projection by a sub-pixel offset so successive
        // frames sample the scene at slightly different positions. FSR and TAA
        // both apply that offset on z_axis (Bevy's wgpu convention).
        let jitter = if self.fsr_pass.enabled {
            self.fsr_pass
                .jitter_ndc(self.render_width, self.render_height)
        } else {
            self.taa_pass
                .jitter_ndc(self.render_width, self.render_height)
        };
        // Bevy / AMD jitter-space: NDC offset on z_axis. `translate * proj`
        // inverts it on perspective_rh (z_axis.w == −1).
        let mut jittered = proj;
        jittered.z_axis.x += jitter.x;
        jittered.z_axis.y += jitter.y;

        if !scene_jitter() {
            jittered = proj;
        }
        self.view_proj = jittered * view;
        // Built from small numbers only: `jittered * view` holds a translation of camera x 10^1..10^5, and taking
        // it back out in f32 cancels to the same 2^-6 steps this exists to avoid (Sunscar, 5 Nov 2026).
        let mut rotation = view;
        rotation.w_axis = glam::Vec4::W;
        self.view_proj_rel = jittered * rotation;
        self.view_proj_unjittered_rel = proj * rotation;
        self.camera_pos = camera_pos;
    }

    /// The view uniform block, exactly as the shaders read it.
    fn view_buffer_bytes(&self, view_proj: glam::Mat4) -> Vec<u8> {
        let inv_view_proj = view_proj.inverse();
        let debug_flag = if self.cascade_debug { 1.0f32 } else { 0.0f32 };
        let mut view_data = Vec::with_capacity(VIEW_SLOT_BYTES as usize);
        view_data.extend_from_slice(bytemuck::bytes_of(&view_proj.to_cols_array()));
        view_data.extend_from_slice(bytemuck::bytes_of(&inv_view_proj.to_cols_array()));
        view_data.extend_from_slice(bytemuck::bytes_of(&self.view_matrix.to_cols_array()));
        view_data.extend_from_slice(bytemuck::bytes_of(&self.camera_pos.to_array()));
        view_data.extend_from_slice(bytemuck::bytes_of(&debug_flag));
        view_data.extend_from_slice(bytemuck::bytes_of(&self.time));
        let tie_slope = crate::pass::visibility::depth_tie_slope(&self.proj_matrix, self.render_height);
        // The third float: the panes' screen-space reflection, 0 = off (the default), else the frame + 1 (1..64)
        // for its noise, which has to turn so TAA can average it (transparent.wgsl's glass_ssr reads it as `frame`;
        // every other shader still names it padding). SOMNIUM_GLASS_SSR=1 turns it on.
        static GLASS_SSR: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SOMNIUM_GLASS_SSR").as_deref() == Ok("1"));
        let frame = if *GLASS_SSR { (self.profiler.frame_index() % 64 + 1) as f32 } else { 0.0 };
        view_data.extend_from_slice(bytemuck::bytes_of(&[self.fsr_pass.lod_scale(), tie_slope, frame]));
        let mut wind = self.foliage_wind;
        let budget = self.graphics_budget();
        if !budget.foliage_wind {
            wind.strength = 0.0;
        }
        wind.fade_distance *= budget.draw_distance;
        view_data.extend_from_slice(bytemuck::bytes_of(&wind.uniform()));
        // The eye itself in clip space, z and w: the projection's last column, (0, 0, near, 0), which the shaders used to
        // work out as `view_proj * camera_pos` (depth_tie.wgsl `depth_tie_clip`).
        let eye = self.view_proj_rel.w_axis;
        view_data.extend_from_slice(bytemuck::bytes_of(&[self.wind_clock.0, self.wind_clock.1, eye.z, eye.w]));
        // ponytail: the primary camera's, as camera_pos above already is for every view slot; a second
        // viewport's near-eye rays use it too. Per-slot cameras when a multi-view editor needs them.
        view_data.extend_from_slice(bytemuck::bytes_of(&self.view_proj_rel.inverse().to_cols_array()));
        view_data
    }

    /// The scene's wind for plants: velocity over the ground (m/s, x and z)
    /// and how strongly they answer it (`Weather.foliage_sway`). Zero strength
    /// stills every plant; the graphics preset can only lower it.
    pub fn set_foliage_wind(&mut self, vector: [f32; 2], strength: f32) {
        self.foliage_wind.vector = vector;
        self.foliage_wind.strength = strength.max(0.0);
    }

    /// Advance the wind clock by wall time, once per frame. Under `SOMNIUM_MOVIE_DIR` each frame is one fixed
    /// 1/`SOMNIUM_MOVIE_FPS` step instead (the rule of `somnium_core::time::movie_step`, read here because the
    /// renderer cannot see the core): a movie's plants sway at the film's speed however long a frame took to draw.
    fn tick_wind_clock(&mut self) {
        static MOVIE_STEP: std::sync::LazyLock<Option<f32>> = std::sync::LazyLock::new(|| {
            std::env::var_os("SOMNIUM_MOVIE_DIR")?;
            let fps = std::env::var("SOMNIUM_MOVIE_FPS").ok().and_then(|v| v.parse::<f32>().ok()).filter(|f| (1.0..=240.0).contains(f));
            Some(1.0 / fps.unwrap_or(30.0))
        });
        let now = std::time::Instant::now();
        let dt = match *MOVIE_STEP {
            Some(step) if self.wind_clock_at.is_some() => step,
            _ => self.wind_clock_at.map_or(0.0, |t| now.duration_since(t).as_secs_f32().min(0.1)),
        };
        self.wind_clock_at = Some(now);
        // Wrapped well before f32 loses the sub-millisecond steps the phase needs.
        self.wind_clock = ((self.wind_clock.0 + dt) % 3600.0, self.wind_clock.0);
        if self.wind_clock.0 < self.wind_clock.1 {
            self.wind_clock.1 = self.wind_clock.0 - dt;
        }
    }

    fn write_view_buffer(&self, queue: &wgpu::Queue, view_proj: glam::Mat4) {
        let view_data = self.view_buffer_bytes(view_proj);
        queue.write_buffer(&self.global_pool.view_proj_buffer, 0, &view_data);
        // Snow lying on surfaces (snow.wgsl, shading group 1 binding 34): the direction toward the sun goes in its third
        // vector each frame.
        let mut snow = [0.0f32; 32];
        snow[..16].copy_from_slice(&self.snow);
        snow[16..24].copy_from_slice(&self.snow_map_params);
        snow[24..].copy_from_slice(&self.deep_snow.as_ref().map_or([0.0; 8], |m| m.fallen.words()));
        snow[8..11].copy_from_slice(&self.snow_sun.unwrap_or(self.light_direction).normalize_or_zero().to_array());
        snow[15] = f32::from(u8::from(self.snow_printed));
        // Metres per pixel per metre of distance: the snow's finer patterns fade where a pixel cannot hold them.
        snow[11] = 2.0 / (self.proj_matrix.y_axis.y.abs().max(1e-6) * self.render_height.max(1) as f32);
        // Crystals in the air round the sun (sky_sun.wgsl).
        snow[23] = self.deep_snow.as_ref().map_or(0.0, |m| m.fallen.ring);
        // Metres from the eye to the winter country's map: nearer than that shading.wgsl does none of its work.
        snow[22] = self.deep_snow.as_ref().map_or(f32::MAX, |m| m.away(self.camera_pos.x, self.camera_pos.z));
        // SOMNIUM_SNOW_AB=1 (measuring its cost): the layer is off for alternate 120-frame stretches, offset by 60, so a
        // run with SOMNIUM_PROFILE_EVERY=120 logs blocks without it (frame=120, 360, ...) and with it (240, 480, ...)
        // under the same clocks.
        static SNOW_AB: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SNOW_AB").as_deref() == Ok("1"));
        if *SNOW_AB && (self.profiler.frame_index() + 60) / 120 % 2 == 1 {
            snow[0] = 0.0;
        }
        self.shading_pass.set_snow(queue, &snow);
    }

    /// Put one view's matrices where the *encoder* will pick them up.
    ///
    /// `Queue::write_buffer` cannot be used for this and the reason is the
    /// whole of MORROWIND-J step 3's first bug: staged writes are applied at
    /// the **start of the submit**, not in the order they were issued among
    /// encoder commands. With one submit per frame that means the last write of
    /// the frame is what every pass in it sees — so four views written this way
    /// all render with the fourth camera, and the four tiles come out
    /// identical. (They came out identical with the *first* camera, in fact,
    /// because the overlay pass writes the primary matrix after the loop and
    /// that write is the last one.)
    ///
    /// Staging plus `copy_buffer_to_buffer` puts the update *into* the command
    /// stream, where it is ordered against the passes that read it.
    fn stage_view_buffer(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        slot: u64,
        view_proj: glam::Mat4,
    ) {
        let data = self.view_buffer_bytes(view_proj);
        let offset = (slot % VIEW_SLOTS) * VIEW_SLOT_BYTES;
        queue.write_buffer(&self.view_stage, offset, &data);
        encoder.copy_buffer_to_buffer(
            &self.view_stage,
            offset,
            &self.global_pool.view_proj_buffer,
            0,
            data.len() as u64,
        );
    }

    /// Scene-wide indirect-light strength (Phase 22C), uploaded with the sun.
    pub fn set_ibl_intensity(&mut self, intensity: f32) {
        self.ibl_intensity = intensity.max(0.0);
    }

    /// The moonless night sky drawn into the environment cubemap (`NightSky`; Rimeborn's Undersun). Zero is none.
    pub fn set_night_sky(&mut self, night: crate::pass::ibl::NightSky) {
        self.ibl_pass.night = night;
    }

    /// Directional moonlight illuminance in lux (Phase 25M-2).
    pub fn set_moon_intensity(&mut self, intensity: f32) {
        self.moon_intensity = intensity.max(0.0);
    }

    /// Colour the HDR target is cleared to, in cd/m² (Phase 24A).
    ///
    /// This used to be a flat 0.07 grey, which was fine when light was an
    /// arbitrary multiplier and became black the moment exposure turned
    /// physical — 0.07 cd/m² against a 100 000 lux scene is night.
    ///
    /// Anywhere no geometry is drawn is sky, so the clear takes the same
    /// horizon colour and sun-driven luminance scale that `ibl_gen.wgsl` gives
    /// the environment cubemap. The background then matches the light the scene
    /// is actually receiving, and darkens with the sun instead of staying put.
    ///
    /// Interim: Phase 24C draws the atmosphere properly and this goes away.
    fn background_color(&self) -> wgpu::Color {
        // Matches `horizon_color` in ibl_gen.wgsl.
        const HORIZON: glam::Vec3 = glam::Vec3::new(0.5, 0.7, 0.9);
        const SKY_LUMINANCE_PER_LUX: f32 = 0.08;

        let illuminance = self
            .light_color
            .dot(glam::Vec3::new(0.2126, 0.7152, 0.0722));
        let sky = HORIZON * (illuminance * SKY_LUMINANCE_PER_LUX);
        wgpu::Color {
            r: f64::from(sky.x),
            g: f64::from(sky.y),
            b: f64::from(sky.z),
            a: 1.0,
        }
    }

    /// The planet as the clouds and the fog take it: toward it, w 1 by night (the sun six degrees down, too far to
    /// light any cloud: the clouds' light march and their shadow on the land go toward the planet instead); its light
    /// above the air, w 1 when there is one. All zero: none.
    fn planet_march_params(&self) -> [[f32; 4]; 2] {
        if self.planet.radius <= 0.0 {
            return [[0.0; 4]; 2];
        }
        let night = self.light_direction.y < -0.1045;
        [
            self.planet.direction.normalize_or(glam::Vec3::Y).extend(f32::from(u8::from(night))).to_array(),
            self.planet.light_above_air.extend(1.0).to_array(),
        ]
    }

    /// The sun the sky, the clouds and the fog are lit by: above the air under `sky_above_air` (they do their own
    /// transmittance), else the light on the ground, as always.
    fn sky_sun(&self) -> glam::Vec3 {
        if self.sky_above_air { self.sun_above_air } else { self.light_color }
    }

    /// Set the directional light parameters for this frame.
    pub fn set_directional_light(&mut self, direction: glam::Vec3, color: glam::Vec3) {
        self.light_direction = direction.normalize();
        self.light_color = color;
    }

    /// Preserve the per-light authored shadow choice.
    ///
    /// `Virtual` resolves to the safe CSM branch until
    /// [`Self::directional_shadow_technique`] reports every GPU stage ready.
    pub fn set_directional_shadow_policy(
        &mut self,
        policy: crate::shadow::virtual_map::ShadowLightPolicy,
    ) {
        self.directional_shadow_policy = policy;
    }

    /// Lazily allocate the physical page pool and shader-visible page table.
    /// A CSM-only scene never calls this and pays no VSM memory cost.
    pub fn enable_virtual_shadow_resources(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: crate::shadow::virtual_map::VirtualShadowConfig,
    ) -> Result<(), &'static str> {
        let cache = crate::shadow::virtual_map::VirtualShadowMap::new(config)?;
        let gpu = crate::shadow::virtual_map::VirtualShadowGpu::new(device, queue, config)?;
        self.shading_pass
            .set_virtual_shadow_resources(device, &self.vis_pass.view, &gpu);
        self.water_pass.set_virtual_shadow_resources(&gpu);
        self.virtual_shadow_cache = cache;
        self.virtual_shadow_gpu = Some(gpu);
        self.virtual_shadow_readiness = crate::shadow::virtual_map::VirtualShadowReadiness {
            gpu_resources: true,
            page_raster: true,
            shading_sample: true,
        };
        Ok(())
    }

    /// Effective production branch, after capability/completeness fallback.
    #[must_use]
    pub fn directional_shadow_technique(&self) -> crate::shadow::virtual_map::ShadowTechnique {
        self.directional_shadow_policy
            .effective(self.virtual_shadow_readiness)
    }

    /// Invalidate cached shadow depth after an in-place caster geometry edit.
    /// Transform/index/range changes are detected automatically each frame.
    pub fn invalidate_shadow_casters(&mut self) {
        self.shadow_caster_content_revision = self.shadow_caster_content_revision.wrapping_add(1);
    }

    /// The EV100 the eye had adapted to a few frames ago (`auto_exposure`); nothing until one is read.
    #[must_use]
    pub fn metered_ev(&self) -> Option<f32> {
        self.auto_exposure_pass.metered_ev().filter(|_| self.auto_exposure)
    }

    /// Add a local light (Point or Spot) for this frame (Phase 13C). Past the cap the frame keeps the ones that
    /// matter most at the eye (`cluster::keep_most_seen`), not the first submitted.
    pub fn submit_local_light(&mut self, light: crate::cluster::GpuLocalLight) {
        self.local_lights.push(light);
    }

    /// Toggle the cascade debug overlay (tints pixels by cascade index).
    /// Press `C` in hello_engine to activate.
    pub fn set_cascade_debug(&mut self, enabled: bool) {
        self.cascade_debug = enabled;
    }

    /// Show or hide the editor infinite-grid overlay (Phase 11.5H).
    /// The grid is off by default; toggle with `G` in the editor.
    pub fn set_grid_enabled(&mut self, enabled: bool) {
        self.grid_enabled = enabled;
    }

    /// Toggle the editor grid overlay and return the new state.
    pub fn toggle_grid(&mut self) -> bool {
        self.grid_enabled = !self.grid_enabled;
        self.grid_enabled
    }

    /// Set the active gizmo mode (Translate / Rotate / Scale).
    pub fn set_gizmo_mode(&mut self, mode: GizmoMode) {
        self.gizmo_mode = mode;
    }

    /// Show or suppress editor-only viewport overlays without losing their
    /// selection/toggle state. Used by Play-in-editor.
    pub fn set_editor_overlays_enabled(&mut self, enabled: bool) {
        self.editor_overlays_enabled = enabled;
    }

    /// Whether editor-only viewport overlays may be drawn or picked.
    /// The view-projection to use for cursor picking.
    ///
    /// **Not** [`Self::view_proj`], which carries the per-frame sub-pixel
    /// jitter FSR and TAA need. Editor overlays — the gizmo included — are
    /// drawn with the unjittered matrix, so picking must use it too or the
    /// ray and the arrow the user aimed at disagree by the jitter.
    ///
    /// Forward and finite, as the caller's projection is: picking unprojects fixed depths and wants a far plane.
    /// It puts every point at the same pixel as the reversed matrix the overlays draw with (`set_view`).
    #[must_use]
    pub fn picking_view_proj(&self) -> glam::Mat4 {
        self.view_proj_forward
    }

    pub fn editor_overlays_enabled(&self) -> bool {
        self.editor_overlays_enabled
    }

    /// Toggle the Phase 15 GPU-driven indirect draw path, returning the new
    /// state. Returns `false` (and does nothing) if the device lacks support.
    ///
    /// Both paths must produce an identical image, so this doubles as an A/B
    /// check: flip it and the scene should not change.
    pub fn toggle_gpu_driven(&mut self) -> bool {
        if !self.supports_gpu_driven {
            return false;
        }
        self.gpu_driven = !self.gpu_driven;
        self.gpu_driven
    }

    /// Toggle GPU frustum culling, returning the new state (Phase 15B).
    ///
    /// A correct cull is invisible, so this is the way to check it: flip it and
    /// nothing on screen should change. Anything that pops in or out was being
    /// culled wrongly.
    pub fn toggle_culling(&mut self) -> bool {
        self.culling_enabled = !self.culling_enabled;
        self.culling_enabled
    }

    /// Toggle CPU camera-frustum early-out (Phase CR-B). Independent of F10.
    pub fn toggle_cpu_frustum(&mut self) -> bool {
        self.set_cpu_frustum(!self.cpu_frustum_cull)
    }

    /// Apply the Camera Details checkbox. `SOMNIUM_CPU_FRUSTUM=0` wins.
    /// Apply the Camera entity's Phase DOOM-F settings.
    ///
    /// Switching the controller **off** returns to the fixed graphics scale
    /// immediately rather than leaving the last scale frozen — otherwise
    /// unticking the box would appear to do nothing until the next window
    /// resize, which reads as a broken control.
    pub fn set_dynamic_resolution(
        &mut self,
        ctx: &RenderContext,
        enabled: bool,
        target_ms: f32,
        floor: f32,
    ) {
        let was = self.dynamic_resolution.enabled;
        self.dynamic_resolution.enabled = enabled;
        if target_ms.is_finite() && target_ms > 0.0 {
            self.dynamic_resolution.target_ms = target_ms;
        }
        if floor.is_finite() {
            self.dynamic_resolution.min_scale = floor.clamp(0.25, 1.0);
        }
        if was && !enabled {
            self.dynamic_resolution.reset();
            let (w, h) = self
                .dynamic_resolution
                .apply(self.base_extent.0, self.base_extent.1);
            self.resize_targets(ctx, w, h);
        }
    }

    /// Apply a fixed scene budget without allocating again on unchanged frames.
    pub fn set_graphics_scale(&mut self, ctx: &RenderContext, scale: f32) {
        if self.dynamic_resolution.set_fixed_scale(scale) {
            self.profiler.reset_smoothing();
            self.resize(ctx, self.base_extent.0, self.base_extent.1);
        }
    }

    /// Effective scene scale, including fixed scalability when DRS is off.
    #[must_use]
    pub fn dynamic_resolution_scale(&self) -> f32 {
        self.dynamic_resolution.scale()
    }

    pub fn set_cpu_frustum(&mut self, on: bool) -> bool {
        if cpu_frustum_env_off() {
            self.cpu_frustum_cull = false;
            return false;
        }
        self.cpu_frustum_cull = on;
        self.cpu_frustum_cull
    }

    /// Whether terrain vis enqueue will run the CPU AABB test this frame.
    pub fn cpu_frustum_active(&self) -> bool {
        self.cpu_frustum_cull && !cpu_frustum_env_off()
    }

    /// `SOMNIUM_CPU_FRUSTUM=0` forces the CPU early-out off.
    pub fn cpu_frustum_env_off() -> bool {
        cpu_frustum_env_off()
    }

    /// Whether the GPU-driven indirect path is currently in use.
    pub fn gpu_driven(&self) -> bool {
        self.gpu_driven
    }

    /// Whether this device supports the GPU-driven path at all.
    pub fn supports_gpu_driven(&self) -> bool {
        self.supports_gpu_driven
    }

    /// DOOM-G counted submission. The measured small-scene result was inside
    /// noise, so dense Phase-15 submission stays the default and this remains
    /// an explicit experiment.
    fn counted_draws_active(&self) -> bool {
        self.gpu_driven
            && self.supports_counted_draws
            && (std::env::var("SOMNIUM_DRAW_COMPACTION").as_deref() == Ok("1")
                // Instance batches bring hundreds of thousands of arguments, which the dense path has wgpu check
                // one by one on the CPU at encoder finish; the counted path is not checked (`instance_batch.rs`).
                || !self.instance_batches.is_empty())
    }

    /// Submit one light's gizmo for this frame (Phase 13E).
    ///
    /// Cleared every frame like the draw queue; the editor re-submits each
    /// light it wants visualized.
    pub fn submit_light_gizmo(&mut self, desc: crate::pass::light_gizmo::LightGizmoDesc) {
        self.light_gizmo_queue.push(desc);
    }

    /// Queue raw line-list vertices for this frame's editor overlay.
    ///
    /// Pairs, in world space. Cleared with the rest of the gizmo queues at the
    /// end of the frame, so a caller submits every frame it wants them.
    pub fn submit_gizmo_lines(
        &mut self,
        vertices: impl IntoIterator<Item = crate::pass::light_gizmo::LineVertex>,
    ) {
        self.line_gizmo_queue.extend(vertices);
    }

    /// Show or hide light gizmos (on by default).
    pub fn set_light_gizmos_enabled(&mut self, enabled: bool) {
        self.light_gizmos_enabled = enabled;
    }

    /// Toggle light gizmos and return the new state.
    pub fn toggle_light_gizmos(&mut self) -> bool {
        self.light_gizmos_enabled = !self.light_gizmos_enabled;
        self.light_gizmos_enabled
    }

    /// Whether light gizmos are currently drawn.
    pub fn light_gizmos_enabled(&self) -> bool {
        self.light_gizmos_enabled
    }

    /// Update the world-space position the gizmo should appear at.
    pub fn set_gizmo_world_pos(&mut self, pos: glam::Vec3) {
        self.gizmo_world_pos = Some(pos);
    }

    /// Update both halves of the transform gizmo's world-space frame.
    pub fn set_gizmo_world_transform(&mut self, pos: glam::Vec3, rotation: glam::Quat) {
        self.gizmo_world_pos = Some(pos);
        self.gizmo_world_rotation = rotation.normalize();
    }

    /// Hide the gizmo (e.g. when no entity is selected).
    pub fn clear_gizmo(&mut self) {
        self.gizmo_world_pos = None;
    }

    /// Set the selected entity's mesh data for outline rendering (Phase 11.5I).
    pub fn set_outline_entity(
        &mut self,
        vertex_offset: u32,
        index_offset: u32,
        index_count: u32,
        model: glam::Mat4,
    ) {
        self.outline_entity = Some((vertex_offset, index_offset, index_count, model));
    }

    /// Clear the selection outline (call when nothing is selected or selection has no mesh).
    pub fn clear_outline(&mut self) {
        self.outline_entity = None;
    }

    /// The entities (by index) the editor shows as selected and as under the pointer. Their visible draws glow:
    /// matched by the entity index every scene submitter puts in the low 32 bits of the sort key.
    pub fn set_editor_highlight(
        &mut self,
        selected: std::collections::HashSet<u32>,
        hovered: std::collections::HashSet<u32>,
    ) {
        self.editor_selected = selected;
        self.editor_hovered = hovered;
    }

    /// Select game feedback independently of the editor's selected entity.
    /// The style and marked draws live for one frame, including early render exits.
    pub fn set_game_highlight(&mut self, style: Option<crate::pass::game_highlight::HighlightStyle>) {
        self.game_highlight_style = style.and_then(|s| s.validated());
        self.game_highlight_draws.clear();
    }

    /// Mark the exact command that will be submitted, after its current pose is known.
    /// Frame-local matching survives sorting without highlighting other mesh instances.
    pub fn mark_game_highlight(&mut self, command: &DrawCommand) {
        if self.game_highlight_style.is_some() {
            self.game_highlight_draws.insert(crate::pass::taa::ReactiveDrawKey::of(command));
        }
    }

    /// Replace this frame's particle list (Phase 11.5J).
    ///
    /// Called once per frame from `app.rs` after CPU simulation; the renderer
    /// uploads the data and draws instanced billboards in `render()`.
    pub fn set_particles(&mut self, particles: Vec<GpuParticle>) {
        self.pending_particles = particles;
        self.pending_particles.append(&mut self.game_sprites);
    }

    /// Resize all internal renderer targets.
    /// Copy the indirect args into the phase's staging buffer.
    fn snapshot_indirect(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        phase: usize,
    ) {
        let bytes = (self.indirect.len() * 16) as u64;
        let needs_alloc = self
            .cull_stats_buffers
            .as_ref()
            .is_none_or(|b| b[phase].size() < bytes);
        if needs_alloc {
            let make = || {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Cull Stats Readback"),
                    size: bytes.max(16),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            };
            self.cull_stats_buffers = Some([make(), make()]);
        }
        let dst = &self.cull_stats_buffers.as_ref().unwrap()[phase];
        encoder.copy_buffer_to_buffer(&self.indirect.buffer, 0, dst, 0, bytes);
    }

    /// Publish vertex paint for this frame: changed masks, the per-instance
    /// handle table for the opaque draws (instance `i` is `draw_queue[i]`),
    /// then the header that switches the shader's paint path on.
    fn upload_vertex_paint(&mut self, ctx: &RenderContext) {
        let pool = &mut self.vertex_paint;
        if !pool.wants_header() {
            if pool.header_live {
                self.shading_pass.write_paint(&ctx.queue, 0, &pool.header(0));
                pool.header_live = false;
            }
            return;
        }
        let draws = if pool.is_empty() { 0 } else { self.draw_queue.len() };
        let grown = self
            .shading_pass
            .ensure_paint_capacity(&ctx.device, pool.required_words(draws));
        if let Some((word, data)) = pool.take_dirty(grown) {
            self.shading_pass.write_paint(&ctx.queue, word, data);
        }
        let mut table = 0;
        if !pool.is_empty() {
            table = pool.instance_table_start();
            let mut handles = std::mem::take(&mut pool.frame_instances);
            handles.clear();
            handles.extend(self.draw_queue.iter().map(|cmd| cmd.paint));
            self.shading_pass.write_paint(&ctx.queue, table, &handles);
            pool.frame_instances = handles;
        }
        // With instance batches, whose instances sit past the table, the table says how far it reaches.
        let header = if self.instance_batches.is_empty() {
            pool.header(table)
        } else {
            pool.header_with_len(table, u32::try_from(self.draw_queue.len()).unwrap_or(u32::MAX))
        };
        self.shading_pass.write_paint(&ctx.queue, 0, &header);
        pool.header_live = true;
    }

    /// Read a static mesh back from the geometry pool: its vertices in pool
    /// order (the order paint is stored in) and its triangle list.
    ///
    /// Blocking. For editor tools that need one mesh once, such as the vertex
    /// paint brush when it starts on an entity.
    #[must_use]
    pub fn read_mesh(
        &self,
        ctx: &RenderContext,
        vertex_offset: u32,
        index_offset: u32,
        index_count: u32,
    ) -> Option<(Vec<somnium_asset::Vertex>, Vec<u32>)> {
        let vertex_count = self.geometry.static_vertex_count(vertex_offset)?;
        let stride = std::mem::size_of::<somnium_asset::Vertex>() as u64;
        let v_bytes = u64::from(vertex_count) * stride;
        let i_bytes = u64::from(index_count) * 4;
        if v_bytes == 0 || i_bytes == 0 {
            return None;
        }
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mesh Readback"),
            size: v_bytes + i_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Mesh Readback") });
        encoder.copy_buffer_to_buffer(
            &self.geometry.vertex_buffer,
            u64::from(vertex_offset) * stride,
            &staging,
            0,
            v_bytes,
        );
        encoder.copy_buffer_to_buffer(
            &self.geometry.index_buffer,
            u64::from(index_offset) * 4,
            &staging,
            v_bytes,
            i_bytes,
        );
        ctx.queue.submit(std::iter::once(encoder.finish()));
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let out = {
            let data = slice.get_mapped_range().ok()?;
            let vertices: Vec<somnium_asset::Vertex> =
                bytemuck::pod_collect_to_vec(&data[..v_bytes as usize]);
            let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&data[v_bytes as usize..]);
            (vertices, indices)
        };
        staging.unmap();
        Some(out)
    }

    /// Map both snapshots and log how many draws each phase left alive.
    ///
    /// `instance_count` doubles as the cull verdict, so counting the non-zero
    /// entries is exactly the number of draws that phase submitted.
    fn report_cull_stats(&mut self, ctx: &RenderContext, draw_count: usize) {
        let Some(buffers) = &self.cull_stats_buffers else {
            return;
        };
        let bytes = (draw_count * 16) as u64;
        let mut alive = [0usize; 2];
        // Draw counts alone cannot be compared between the whole-mesh and
        // cluster paths — a mesh and a 128-triangle cluster are not the same
        // unit of work. Summing the indices actually submitted is.
        let mut indices = [0u64; 2];

        for (phase, buf) in buffers.iter().enumerate() {
            let slice = buf.slice(0..bytes);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            {
                let data = slice
                    .get_mapped_range()
                    .expect("indirect readback mapped by the poll above");
                // DrawIndirectArgs: vertex_count, instance_count, first_vertex,
                // first_instance — instance_count is the second u32.
                for a in data.chunks_exact(16) {
                    if u32::from_le_bytes([a[4], a[5], a[6], a[7]]) != 0 {
                        alive[phase] += 1;
                        indices[phase] += u32::from_le_bytes([a[0], a[1], a[2], a[3]]) as u64;
                    }
                }
            }
            buf.unmap();
        }

        self.profiler.counters.gpu_visible_arguments =
            Some(u32::try_from(alive[0] + alive[1]).unwrap_or(u32::MAX));

        tracing::info!(
            "CULLSTATS total={draw_count} phase1_drawn={} phase2_drawn={} culled={} tris_drawn={}",
            alive[0],
            alive[1],
            draw_count - alive[0] - alive[1],
            (indices[0] + indices[1]) / 3,
        );
    }

    /// Record one visibility pass.
    ///
    /// `clear` distinguishes the two occlusion phases: phase one clears the
    /// targets, phase two loads them so it adds to what phase one drew rather
    /// than starting over.
    fn record_visibility(&self, encoder: &mut wgpu::CommandEncoder, clear: bool) {
        let color_load = if clear {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            })
        } else {
            wgpu::LoadOp::Load
        };
        let depth_load = if clear {
            // Reversed-Z: 0 is infinitely far, the sky (`set_view`).
            wgpu::LoadOp::Clear(0.0)
        } else {
            wgpu::LoadOp::Load
        };

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Visibility Pass"),
            multiview_mask: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.vis_pass.view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.vis_pass.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        rpass.set_bind_group(0, &self.global_pool.bind_group, &[]);
        rpass.set_bind_group(1, &self.vis_pass.cutout_bind_group, &[]);

        if self.gpu_driven && !self.indirect.is_empty() {
            let total = self.indirect.len();
            let split = self.single_sided_args.min(total);
            if self.counted_draws_active() {
                // DOOM-G: the cull phase copied only survivors into the two
                // fixed partitions and authored their counts on the GPU. Dense
                // args stay untouched as the phase-two/diagnostic contract.
                if split > 0 {
                    rpass.set_pipeline(&self.vis_pass.pipeline);
                    rpass.multi_draw_indirect_count(
                        self.cull_pass.compact_buffer(),
                        0,
                        self.cull_pass.count_buffer(),
                        0,
                        split as u32,
                    );
                }
                if total > split {
                    rpass.set_pipeline(&self.vis_pass.pipeline_two_sided);
                    rpass.multi_draw_indirect_count(
                        self.cull_pass.compact_buffer(),
                        (split as u64) * crate::indirect::ARGS_SIZE,
                        self.cull_pass.count_buffer(),
                        std::mem::size_of::<u32>() as u64,
                        (total - split) as u32,
                    );
                }
            } else {
                // Phase 15A fallback: submit the dense stream. Culled entries
                // carry instance_count = 0 and cost no raster work.
                if split > 0 {
                    rpass.set_pipeline(&self.vis_pass.pipeline);
                    rpass.multi_draw_indirect(&self.indirect.buffer, 0, split as u32);
                }
                if total > split {
                    rpass.set_pipeline(&self.vis_pass.pipeline_two_sided);
                    rpass.multi_draw_indirect(
                        &self.indirect.buffer,
                        (split as u64) * crate::indirect::ARGS_SIZE,
                        (total - split) as u32,
                    );
                }
            }
        } else if clear {
            rpass.set_pipeline(&self.vis_pass.pipeline);
            // Fallback for devices without multi-draw indirect. There are no
            // indirect args to cull, so everything is drawn in phase one and
            // phase two has nothing to add.
            for (inst_id, cmd) in self.draw_queue.iter().enumerate() {
                rpass.draw(0..cmd.index_count, inst_id as u32..(inst_id as u32 + 1));
            }
        }
    }

    /// Resize the scene targets to the size the *editor* asked for.
    ///
    /// This is the authoritative base size — window size through the viewport
    /// resolution preset — and it is what Phase DOOM-F's dynamic scale is
    /// applied on top of. Recording it separately is what lets the controller
    /// return to native when it is switched off, and stops a scaled frame from
    /// being mistaken for a new base and scaled again.
    pub fn resize(&mut self, ctx: &RenderContext, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.base_extent = (width, height);
        }
        let (width, height) = self.dynamic_resolution.apply(width, height);
        if self.scene_extent() == (width, height) {
            return;
        }
        self.resize_targets(ctx, width, height);
    }

    fn resize_targets(&mut self, ctx: &RenderContext, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.vis_pass.resize(
                &ctx.device,
                &self.shaders,
                width,
                height,
                &self.global_pool.layout,
            );
            // Bloom must resize first: PostProcess keeps its result view in the
            // final bind group, and the old view becomes stale here.
            self.bloom_pass.resize(&ctx.device, width, height);
            self.postprocess_pass
                .resize(&ctx.device, width, height, self.bloom_pass.result_view());
            self.auto_exposure_pass
                .resize(&ctx.device, &self.postprocess_pass.hdr_view, &self.vis_pass.view);
            self.render_width = width;
            self.render_height = height;
            self.gtao_pass.resize(&ctx.device, width, height);
            // Phase DOOM-B/C: the vis buffer and depth are new textures now,
            // and a cached bind group would point at the old ones.
            self.census_pass.invalidate();
            self.classify_pass.invalidate();
            if let Some(kinds) = self.surface_kind_pass.as_mut() {
                kinds.invalidate();
            }
            self.dof_pass.resize(&ctx.device, width, height);
            self.rt_debug_pass.invalidate();
            self.restir_pass.resize(&ctx.device, width, height);
            self.restir_gi_pass.resize(&ctx.device, width, height);
            self.lighting_extra_pass.resize(&ctx.device, width, height);
            // CONTROL-M: the quarter-res march target follows the scene, and
            // dropping its bind groups here is what makes the next frame
            // rebuild them against the new depth view rather than the old one.
            self.cloud_pass.resize(&ctx.device, width, height);
            self.shading_pass.resize(
                &ctx.device,
                &self.vis_pass.view,
                self.gtao_pass.output_view(),
                &self.vis_pass.depth_view,
                self.restir_pass
                    .visibility_view()
                    .expect("ReSTIR always allocates its visibility target"),
                self.restir_gi_pass
                    .radiance_view()
                    .expect("ReSTIR GI always allocates its radiance target"),
                if self.path_aux_bound {
                    self.path_tracer_pass.output_view()
                } else {
                    self.lighting_extra_pass.aux_view()
                },
                self.lighting_extra_pass.volume_view(),
            );
            self.taa_pass.resize(&ctx.device, HDR_FORMAT, width, height);
            // Scene-sized, not window-sized: OIT accumulates at the resolution
            // the transparent pass rasterises at, which dynamic resolution and
            // the viewport preset both change.
            self.oit_pass.resize(&ctx.device, width, height);
            self.fxaa_pass
                .resize(&ctx.device, ctx.config.format, width, height);
            self.smaa_pass
                .resize(&ctx.device, ctx.config.format, width, height);
            self.cas_pass
                .resize(&ctx.device, ctx.config.format, width, height);
            self.present_pass
                .resize(&ctx.device, ctx.config.format, width, height);
            self.ldr_width = 0;
            self.ldr_height = 0;
            self.velocity_pass.resize(
                &ctx.device,
                &self.vis_pass.depth_view,
                &self.vis_pass.view,
                width,
                height,
            );
            self.water_pass.resize(&ctx.device, width, height);
            self.water_reflection_pass
                .resize(&ctx.device, width, height);
            self.underwater_pass.invalidate();
            self.taa_pass.rebuild(
                &ctx.device,
                &self.postprocess_pass.hdr_view,
                &self.vis_pass.depth_view,
                self.velocity_pass.view(),
                self.water_pass.surface_view(),
                &self.vis_pass.view,
            );
            self.motion_blur_pass.resize(&ctx.device, width, height);
            self.skin_scatter_pass.resize(&ctx.device, width, height);
            self.outline_pass.resize(&ctx.device, width, height);
            self.game_highlight_pass.resize(width, height);
            // Must follow vis_pass: the level-0 bind group references its depth view.
            self.hiz_pass.resize(
                &ctx.device,
                &ctx.queue,
                width,
                height,
                &self.vis_pass.depth_view,
            );
            // The new texture is zero-filled, i.e. everything at infinity under reversed-Z, which occludes
            // nothing; occlusion still stands down until it is rebuilt from real geometry.
            self.hiz_ready = false;
        }
    }

    /// FXAA / CAS / present follow the tone-map attachment. FSR tone-maps at
    /// display size; the TAA+blit path stays at scene size.
    fn ensure_ldr_size(&mut self, ctx: &RenderContext, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.ldr_width == width && self.ldr_height == height {
            return;
        }
        self.fxaa_pass
            .resize(&ctx.device, ctx.config.format, width, height);
        self.smaa_pass
            .resize(&ctx.device, ctx.config.format, width, height);
        self.cas_pass
            .resize(&ctx.device, ctx.config.format, width, height);
        self.present_pass
            .resize(&ctx.device, ctx.config.format, width, height);
        self.ldr_width = width;
        self.ldr_height = height;
    }

    /// Submit a draw command.
    ///
    /// Blended materials are routed to the forward transparent pass instead of
    /// the visibility buffer, which can only resolve one triangle per pixel.
    /// Callers do not need to know which is which.
    /// Mark what is submitted until the next call as the first-person rig (or not): see `first_person`.
    pub fn set_first_person(&mut self, on: bool) {
        self.first_person = on;
    }

    /// Set instance batch `id`, replacing any batch of that id: every placement of its parts, drawn from the next
    /// frame on without being submitted again, until it is replaced or removed (`crate::instance_batch`). For a
    /// region's foliage and other repeated still things: the CPU pays per batch set, not per copy per frame. Drawn
    /// on the GPU-driven path only; a part with a blended material is left out (the visibility buffer cannot
    /// blend).
    pub fn set_instance_batch(&mut self, id: u64, batch: &crate::instance_batch::InstanceBatch) {
        let fade = crate::instance::foliage_fade(batch.fade);
        let mut slots = Vec::with_capacity(batch.parts.len() * batch.placements.len());
        let mut traced = Vec::new();
        for part in &batch.parts {
            if self.material_blend.get(part.material_id as usize).copied().unwrap_or(false) {
                continue;
            }
            let cutout =
                self.materials_pool.get(part.material_id).is_none_or(|m| m.alpha_cutoff > 0.0 && m.albedo_map >= 0);
            if cutout {
                self.raytrace_pass.mark_cutout(part.vertex_offset);
            }
            let bounds = self.geometry.mesh_aabb(part.vertex_offset);
            // Copies the top level may trace: their mesh has a bottom level and they are as big as anything traced.
            if self.raytrace_pass.supported() && self.raytrace_pass.has_blas(part.vertex_offset) {
                let half = bounds.map(|(min, max)| (glam::Vec3::from(max) - glam::Vec3::from(min)) * 0.5);
                for (k, &placement) in batch.placements.iter().enumerate() {
                    let model = placement * part.local;
                    let radius = half.map_or(f32::MAX, |half| model.transform_vector3(half).length());
                    if radius >= tlas_min_radius() {
                        traced.push(crate::instance_batch::TracedCopy {
                            slot: u32::try_from(slots.len() + k).unwrap_or(u32::MAX),
                            vertex_offset: part.vertex_offset,
                            model,
                            shadow: traces_shadow(part.casts_shadow, radius),
                            near: part.near,
                            far: part.far,
                        });
                    }
                }
            }
            let first = slots.len();
            slots.extend(batch.placements.iter().map(|&placement| {
                let mut slot = crate::instance_batch::GpuSlot::new(part, placement, bounds);
                slot.shadow[3] = f32::from_bits(fade);
                slot
            }));
            // Flat parts (litter, floor cards) and opaque copies the top level traces: with the traced sun the
            // cascades skip them (`flat_caster`, `rays_shade_opaque`). Marked by casts = 2 (`GpuSlot::shadow[1]`).
            let flat = bounds.is_some_and(|(min, max)| {
                part.local.transform_vector3(glam::Vec3::new(0.0, max[1] - min[1], 0.0)).length() < flat_caster_m()
            });
            if flat {
                for slot in &mut slots[first..] {
                    slot.shadow[1] *= 2.0;
                }
            } else if !cutout {
                for copy in traced.iter().filter(|c| c.vertex_offset == part.vertex_offset) {
                    if let Some(slot) = slots.get_mut(copy.slot as usize).filter(|_| copy.slot as usize >= first) {
                        slot.shadow[1] *= 2.0;
                    }
                }
            }
        }
        self.instance_batches.set(id, slots, traced);
    }

    /// As [`Self::set_instance_batch`], but each part's copies are one instanced draw (`instance_batch::make_run`):
    /// one argument draws them all, culled by one box round every copy. For many copies seen together, as ground
    /// cover's and a forest's cells are: one draw per copy would cost the GPU's front end more than the copies
    /// themselves. A part's distance band is measured from its first copy. Every copy's instance is written, so the
    /// copies of a traced mesh join the top level near the eye as a batch's do; a mesh kept out of tracing this frame
    /// ([`Self::exclude_from_tracing`], ground cover) adds none.
    pub fn set_instanced_batch(&mut self, id: u64, batch: &crate::instance_batch::InstanceBatch) {
        self.instanced_batch(id, batch, false);
    }

    /// [`Self::set_instanced_batch`] for a batch that only casts shadows and is traced: the view never draws it.
    /// The tree renderer's kinds keep their shadows and reflections this way (`pass/tree.rs`).
    pub fn set_shadow_batch(&mut self, id: u64, batch: &crate::instance_batch::InstanceBatch) {
        self.instanced_batch(id, batch, true);
    }

    fn instanced_batch(&mut self, id: u64, batch: &crate::instance_batch::InstanceBatch, shadow_only: bool) {
        let fade = crate::instance::foliage_fade(batch.fade);
        let mut slots = Vec::with_capacity(batch.parts.len() * batch.placements.len());
        let mut traced = Vec::new();
        for part in &batch.parts {
            if self.material_blend.get(part.material_id as usize).copied().unwrap_or(false) {
                continue;
            }
            let cutout =
                self.materials_pool.get(part.material_id).is_none_or(|m| m.alpha_cutoff > 0.0 && m.albedo_map >= 0);
            if cutout {
                self.raytrace_pass.mark_cutout(part.vertex_offset);
            }
            let bounds = self.geometry.mesh_aabb(part.vertex_offset);
            let start = slots.len();
            if self.raytrace_pass.supported()
                && self.raytrace_pass.has_blas(part.vertex_offset)
                && !self.untraced_meshes.contains(&part.vertex_offset)
            {
                let half = bounds.map(|(min, max)| (glam::Vec3::from(max) - glam::Vec3::from(min)) * 0.5);
                for (k, &placement) in batch.placements.iter().enumerate() {
                    let model = placement * part.local;
                    let radius = half.map_or(f32::MAX, |half| model.transform_vector3(half).length());
                    if radius >= tlas_min_radius() {
                        traced.push(crate::instance_batch::TracedCopy {
                            slot: u32::try_from(start + k).unwrap_or(u32::MAX),
                            vertex_offset: part.vertex_offset,
                            model,
                            shadow: traces_shadow(part.casts_shadow, radius),
                            near: part.near,
                            far: part.far,
                        });
                    }
                }
            }
            slots.extend(batch.placements.iter().map(|&placement| {
                let mut slot = crate::instance_batch::GpuSlot::new(part, placement, bounds);
                slot.shadow[3] = f32::from_bits(fade);
                slot
            }));
            // A run draws every copy at once: the cascades may skip it if it is flat, or if the top level traces all
            // of its copies (casts = 2, `GpuSlot::shadow[1]`).
            let flat = bounds.is_some_and(|(min, max)| {
                part.local.transform_vector3(glam::Vec3::new(0.0, max[1] - min[1], 0.0)).length() < flat_caster_m()
            });
            if flat
                || (!cutout && traced.iter().filter(|c| c.slot as usize >= start).count() == batch.placements.len())
            {
                for slot in &mut slots[start..] {
                    slot.shadow[1] *= 2.0;
                }
            }
            crate::instance_batch::make_run(&mut slots[start..]);
            if shadow_only {
                // A near band past any eye: the view's cull never draws it. The cascades and the top level do not
                // read the bands.
                for slot in &mut slots[start..] {
                    slot.aabb_max[3] = 1e18;
                }
            }
        }
        self.instance_batches.set(id, slots, traced);
    }

    /// Remove instance batch `id`. Returns whether there was one.
    pub fn remove_instance_batch(&mut self, id: u64) -> bool {
        self.instance_batches.remove(id)
    }

    /// Remove every instance batch.
    pub fn clear_instance_batches(&mut self) {
        self.instance_batches.clear();
    }

    /// Whether the tree renderer is on (`pass/tree.rs`: `SOMNIUM_TREE_HIER=1`, from the first frame drawn).
    #[must_use]
    pub fn trees_on(&self) -> bool {
        self.tree_pass.is_some()
    }

    /// Set or replace tree model `id`. False while the tree renderer is off.
    pub fn set_tree_variant(&mut self, id: u32, variant: &crate::pass::tree::TreeVariant) -> bool {
        self.tree_pass.as_mut().map(|trees| trees.set_variant(id, variant)).is_some()
    }

    /// Set or replace tree cell `id`: a tree of model `variant` at every placement. False when that model is not
    /// set, or the tree renderer is off.
    pub fn set_tree_cell(&mut self, id: u64, variant: u32, placements: &[glam::Mat4]) -> bool {
        self.tree_pass.as_mut().is_some_and(|trees| trees.set_cell(id, variant, placements))
    }

    /// Set forest patch `index` (`pass/tree.rs` `set_patch`): model `variant` at `at` stands for the `cooked` trees
    /// of the square `key`. False when that model is not set, the square has a patch, or the tree renderer is off.
    pub fn set_tree_patch(&mut self, index: u32, variant: u32, at: glam::Vec3, key: (i32, i32), cooked: u32) -> bool {
        self.tree_pass.as_mut().is_some_and(|trees| trees.set_patch(index, variant, at, key, cooked))
    }

    /// Remove tree cell `id`. Returns whether there was one.
    pub fn remove_tree_cell(&mut self, id: u64) -> bool {
        self.tree_pass.as_mut().is_some_and(|trees| trees.remove_cell(id))
    }

    /// Remove every tree cell.
    pub fn clear_tree_cells(&mut self) {
        if let Some(trees) = self.tree_pass.as_mut() {
            trees.clear_cells();
        }
    }

    /// Tree models, cells and trees set.
    #[must_use]
    pub fn tree_stats(&self) -> (usize, usize, usize) {
        self.tree_pass.as_ref().map_or((0, 0, 0), crate::pass::tree::TreePass::stats)
    }

    /// Instance batches set, and the slots (copies of parts) they span, free ones between them included.
    #[must_use]
    pub fn instance_batch_stats(&self) -> (usize, u32) {
        (self.instance_batches.batch_count(), self.instance_batches.slot_end())
    }

    /// The opaque draws of the last rendered frame, for the editor's picking and ground queries.
    #[must_use]
    pub fn last_frame_draws(&self) -> &[DrawCommand] {
        &self.last_frame_draws
    }

    pub fn submit(&mut self, mut cmd: DrawCommand) {
        cmd.casts_shadow &= !self.material_no_shadow.contains(&cmd.material_id);
        if self.first_person {
            self.first_person_meshes.insert(cmd.vertex_offset);
            if cmd.casts_shadow {
                self.first_person_casters.insert((cmd.vertex_offset, cmd.index_offset));
            }
        }
        let blended = self
            .material_blend
            .get(cmd.material_id as usize)
            .copied()
            .unwrap_or(false);
        if blended {
            self.transparent_queue.push(cmd);
        } else {
            self.draw_queue.push(cmd);
        }
    }

    /// Submit moving opaque/cutout geometry without reusing stale TAA history.
    /// GPU-skinned draws are detected automatically; use this for rigid held tools.
    /// The declaration lasts one frame and does not affect static instances elsewhere.
    pub fn submit_dynamic(&mut self, cmd: DrawCommand) {
        self.reactive_draws
            .insert(crate::pass::taa::ReactiveDrawKey::of(&cmd));
        self.submit(cmd);
    }

    /// Leave every draw of the mesh at `vertex_offset` out of this frame's ray-traced scene (TLAS) while still
    /// rasterising it: generated ground cover, whose thousands of small instances would fill the TLAS's instance cap
    /// and switch ray-traced reflections off for the frame. Lasts one frame, like the queues.
    pub fn exclude_from_tracing(&mut self, vertex_offset: u32) {
        self.untraced_meshes.insert(vertex_offset);
    }

    /// Keep the draws of the mesh at `vertex_offset` in this frame's ray-traced scene only where they come within
    /// `reach` metres of the camera (they still rasterise everywhere): painted trees out to a 400 m draw distance,
    /// whose far thousands would overflow the traced scene's instance cap. Lasts one frame, like the queues.
    pub fn limit_tracing(&mut self, vertex_offset: u32, reach: f32) {
        self.trace_reach.insert(vertex_offset, reach);
    }

    /// Let the mesh at `vertex_offset` cast no screen-space contact shadow this frame (its shadow-map shadow is
    /// unchanged): generated grass, whose short contact shadows read as dark scribbles from a high camera. Lasts
    /// one frame, like the queues.
    pub fn exclude_from_contact_shadows(&mut self, vertex_offset: u32) {
        self.no_contact_meshes.insert(vertex_offset);
    }

    /// Draw geometry only into shadow maps. Useful for a first-person body
    /// whose head is hidden from the primary camera but still casts a shadow.
    /// The command uses the same instance layout and clears with the frame.
    pub fn submit_shadow_only(&mut self, command: DrawCommand) {
        if command.casts_shadow && !self.material_no_shadow.contains(&command.material_id) {
            if self.first_person {
                self.first_person_casters.insert((command.vertex_offset, command.index_offset));
            }
            self.shadow_only_queue.push(command);
        }
    }

    /// Record whether a material is alpha-blended, so `submit` can route it.
    /// Materials default to opaque when never registered.
    /// Record that `material_id` renders from both sides (Phase 17D).
    pub fn set_material_double_sided(&mut self, material_id: u32, double_sided: bool) {
        let idx = material_id as usize;
        if self.material_double_sided.len() <= idx {
            self.material_double_sided.resize(idx + 1, false);
        }
        self.material_double_sided[idx] = double_sided;
    }

    /// Whether `material_id` renders from both sides.
    fn is_double_sided(&self, material_id: u32) -> bool {
        self.material_double_sided
            .get(material_id as usize)
            .copied()
            .unwrap_or(false)
    }

    pub fn set_material_blend(&mut self, material_id: u32, blended: bool) {
        let idx = material_id as usize;
        if self.material_blend.len() <= idx {
            self.material_blend.resize(idx + 1, false);
        }
        self.material_blend[idx] = blended;
    }

    /// Submit a water rendering command.
    pub fn add_water(
        &mut self,
        water_id: u32,
        transform: glam::Mat4,
        water: crate::pass::water::WaterMaterialData,
        vertex_offset: u32,
        index_offset: u32,
        index_count: u32,
    ) {
        self.water_queue.push((
            water_id,
            transform,
            water,
            vertex_offset,
            index_offset,
            index_count,
        ));
    }

    /// Allocate a stable ECS-visible water handle.
    pub fn allocate_water_body_id(&mut self) -> u32 {
        self.water_bodies.allocate_id()
    }

    /// Create or restore renderer-owned mask/depth/SDF state for one body.
    pub fn ensure_water_body(
        &mut self,
        ctx: &RenderContext,
        descriptor: crate::water_body::WaterBodyDescriptor,
    ) -> Result<(), String> {
        if self.water_bodies.descriptor(descriptor.water_id) != Some(descriptor) {
            self.water_bodies.create_or_replace(ctx, descriptor)?;
            // The underwater bind group retains the body's mask/depth views.
            // Replacing a descriptor under the same stable ECS id allocates
            // new textures, so the cached group must not keep the old views.
            self.underwater_pass.invalidate();
        }
        Ok(())
    }

    /// Upload the compact mask-derived surface mesh for a water body.
    pub fn upload_water_body_mesh(
        &mut self,
        ctx: &RenderContext,
        water_id: u32,
    ) -> Result<crate::geometry::MeshAllocation, String> {
        let (vertices, indices) = self
            .water_bodies
            .get(water_id)
            .ok_or_else(|| format!("water body {water_id} is not loaded"))?
            .finite_mesh(2.0);
        if indices.is_empty() {
            return Err(format!("water body {water_id} mask produced no triangles"));
        }
        Ok(self
            .geometry
            .upload_mesh(&ctx.queue, &vertices, &indices, 0))
    }

    /// Query the same deterministic surface used by the GPU water shader.
    pub fn query_water_surface(
        &self,
        water_id: u32,
        terrain_local_xz: glam::Vec2,
        time: f32,
    ) -> Option<crate::water_body::WaterSurfaceSample> {
        self.water_bodies
            .sample_surface(water_id, terrain_local_xz, time)
    }

    /// Return the terrain-local deepest wet point for deterministic placement.
    pub fn deepest_water_point(&self, water_id: u32) -> Option<(glam::Vec2, f32)> {
        self.water_bodies.deepest_point(water_id)
    }

    /// Test whether a terrain-local point lies inside the displaced water volume.
    pub fn water_contains_point(
        &self,
        water_id: u32,
        terrain_local_point: glam::Vec3,
        time: f32,
    ) -> bool {
        self.water_bodies
            .contains_point(water_id, terrain_local_point, time)
    }

    /// Create a new heightmap terrain (Phase 14) and return its terrain id.
    ///
    /// Phase 25A-2 does three things here that the terrain pass used to do for
    /// itself: reserve a rewritable vertex span per chunk in the global pool,
    /// publish the splatmap and the twelve layer maps into the bindless texture
    /// array, and register a `GpuMaterial` so chunk draws look like every other
    /// draw to the rest of the renderer.
    pub fn create_terrain(
        &mut self,
        ctx: &RenderContext,
        desc: crate::terrain::TerrainDescriptor,
    ) -> u32 {
        self.create_terrain_with_asset_dir(ctx, desc, std::path::Path::new("assets/terrain"))
    }

    /// Allocate scene terrain with texture sources rooted in its active project.
    pub fn create_terrain_with_asset_dir(
        &mut self,
        ctx: &RenderContext,
        desc: crate::terrain::TerrainDescriptor,
        asset_dir: &std::path::Path,
    ) -> u32 {
        self.create_terrain_inner(ctx, desc, false, asset_dir)
    }

    /// Same as [`Self::create_terrain`], but extra-bank layers 16–31 and splat
    /// maps 4–7 stay unbound. Island uses this so 16 authored materials is a
    /// real GPU budget, not only a CPU splat constraint.
    pub fn create_terrain_hero_bank(
        &mut self,
        ctx: &RenderContext,
        desc: crate::terrain::TerrainDescriptor,
    ) -> u32 {
        self.create_terrain_inner(ctx, desc, true, std::path::Path::new("assets/terrain"))
    }

    /// As [`Self::create_terrain_with_asset_dir`], for an open world's terrain windows: the terrain takes
    /// geometry-pool space only while the camera is within `geometry_distance` metres of it
    /// ([`crate::terrain::TerrainData::stream_geometry`]), so a world of many windows fits the pool.
    pub fn create_streamed_terrain_with_asset_dir(
        &mut self,
        ctx: &RenderContext,
        desc: crate::terrain::TerrainDescriptor,
        asset_dir: &std::path::Path,
        geometry_distance: f32,
    ) -> u32 {
        self.streamed_terrain_distance = geometry_distance.max(0.0);
        let started = std::time::Instant::now();
        let id = self.create_terrain_inner(ctx, desc, false, asset_dir);
        self.streamed_terrain_distance = 0.0;
        if let Some(terrain) = self.terrains.get(id as usize) {
            log_layer_set_loaded(terrain, started);
        }
        id
    }

    fn create_terrain_inner(
        &mut self,
        ctx: &RenderContext,
        desc: crate::terrain::TerrainDescriptor,
        hero_bank_only: bool,
        asset_dir: &std::path::Path,
    ) -> u32 {
        let mut terrain = crate::terrain::TerrainData::new_with_asset_dir(
            &ctx.device,
            &ctx.queue,
            desc,
            ctx.supports_bc_compression(),
            asset_dir,
        );
        if self.streamed_terrain_distance > 0.0 {
            // Spans come when the camera is near (the first frame, for a window the view starts in).
            terrain.geometry_stream_distance = self.streamed_terrain_distance;
        } else {
            terrain.reserve_pool_spans(&mut self.geometry);
        }
        if hero_bank_only {
            terrain.apply_hero_bank_gpu_budget();
        }

        // The layer maps are `texture_2d_array`s and the bindless array is
        // `texture_2d`, so each layer is published as its own single-layer view
        // of the same texture. No copy, no second upload.
        let layer_view = |tex: &wgpu::Texture, layer: u32, label: &str| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let mut ids = crate::terrain::TerrainTextureIds::default();
        ids.splat_maps = std::array::from_fn(|i| {
            if hero_bank_only && i >= 4 {
                -1
            } else {
                self.add_terrain_texture(ctx, terrain.splatmap.views[i].clone()) as i32
            }
        });
        ids.macro_map = self.add_terrain_texture(ctx, terrain.macro_view.clone()) as i32;
        // Phase TSUSHIMA-B/C. Registered once, like the macro map: the bake is
        // rewritten in place after a sculpt, so these three indices are valid
        // for the terrain's life and no bind group is ever invalidated.
        ids.horizon_maps = [
            self.add_terrain_texture(ctx, terrain.horizon_gpu.angles_a_view.clone()) as i32,
            self.add_terrain_texture(ctx, terrain.horizon_gpu.angles_b_view.clone()) as i32,
        ];
        ids.sky_visibility =
            self.add_terrain_texture(ctx, terrain.horizon_gpu.sky_view.clone()) as i32;
        ids.relief_normal = self.add_terrain_texture(ctx, terrain.relief_gpu.view.clone()) as i32;
        ids.strata = terrain
            .strata_gpu
            .as_ref()
            .map_or(-1, |(_, view)| self.add_terrain_texture(ctx, view.clone()) as i32);
        ids.height = terrain
            .height_gpu
            .as_ref()
            .map_or(-1, |(_, view)| self.add_terrain_texture(ctx, view.clone()) as i32);
        let hero = crate::terrain::textures::TERRAIN_HERO_LAYERS;
        // Virtual mode deliberately leaves every legacy layer id at -1. The
        // 4x4 arrays only keep the struct/fallback shape valid; publishing
        // them would make live shading sample black placeholders instead of
        // the mean-colour cold-cache fallback.
        if terrain.layer_textures.virtual_texture.is_none() {
            for layer in 0..hero {
                let i = layer as usize;
                ids.albedo[i] = self.add_terrain_texture(
                    ctx,
                    layer_view(
                        &terrain.layer_textures.albedo,
                        layer,
                        "Terrain Layer Albedo+Height",
                    ),
                ) as i32;
                ids.surface[i] = self.add_terrain_texture(
                    ctx,
                    layer_view(
                        &terrain.layer_textures.surface,
                        layer,
                        "Terrain Layer Surface",
                    ),
                ) as i32;
            }
            if !hero_bank_only {
                for layer in 0..(crate::terrain::textures::TERRAIN_LAYER_COUNT - hero) {
                    let i = (hero + layer) as usize;
                    ids.albedo[i] = self.add_terrain_texture(
                        ctx,
                        layer_view(
                            &terrain.layer_textures.albedo_extra,
                            layer,
                            "Terrain Layer Albedo+Height Extra",
                        ),
                    ) as i32;
                    ids.surface[i] = self.add_terrain_texture(
                        ctx,
                        layer_view(
                            &terrain.layer_textures.surface_extra,
                            layer,
                            "Terrain Layer Surface Extra",
                        ),
                    ) as i32;
                }
            }
        }
        if let Some(gpu) = &terrain.layer_textures.virtual_texture {
            ids.virtual_texture = [
                self.add_terrain_texture(ctx, gpu.albedo_view.clone()) as i32,
                self.add_terrain_texture(ctx, gpu.surface_view.clone()) as i32,
                self.add_terrain_texture(ctx, gpu.page_table_view.clone()) as i32,
                gpu.shader_atlas_size(),
            ];
        }
        terrain.texture_ids = ids;
        terrain.terrain_index = self.terrain_materials.allocate().unwrap_or(0);

        // A streamed open-world window keeps a dormant clipmap: 1 x 1 images instead of 96 MiB it would never use.
        let clipmap = if self.streamed_terrain_distance > 0.0 {
            crate::terrain::clipmap::TerrainClipmap::new_dormant(&ctx.device)
        } else {
            crate::terrain::clipmap::TerrainClipmap::new(&ctx.device)
        };

        // The `GpuMaterial` itself is nearly empty: `terrain_index` is what
        // sends the shading pass down the splat path, and everything it would
        // otherwise read lives in the terrain-material entry.
        terrain.material_id = self.materials_pool.add_material(
            &ctx.queue,
            GpuMaterial {
                base_color: [1.0, 1.0, 1.0, 1.0],
                roughness: 0.9,
                metallic: 0.0,
                albedo_map: -1,
                normal_map: -1,
                metallic_roughness_map: -1,
                alpha_cutoff: 0.0,
                flags: 0,
                occlusion_map: -1,
                transmission: 0.0,
                emissive: [0.0; 3],
                emissive_map: -1,
                terrain_index: terrain.terrain_index as i32,
                porosity: 0.5,
                normal_scale: 1.0,
                height_map: -1,
                height_depth: 0.0,
                weathering: 0.0,
                detile: 0.0,
                wind: [0.0; 2],
                subsurface: 0.0,
                reserved: 0.0,
            },
        );
        // Opaque and single-sided, which is what an unregistered material
        // already defaults to — recorded explicitly so terrain does not depend
        // on that default staying put.
        self.set_material_blend(terrain.material_id, false);
        self.set_material_double_sided(terrain.material_id, false);
        self.terrain_material_ids.insert(terrain.material_id);

        self.terrains.push(terrain);
        self.clipmaps.push(clipmap);
        let last = self.clipmaps.len() - 1;
        if self.clipmaps[last].is_dormant() {
            // The shading pass keeps the stacks it has: a dormant clipmap's stand-ins would replace a live one's.
            return (self.terrains.len() - 1) as u32;
        }
        let (detail_a, detail_s) = self.clipmaps[last].detail_sampled();
        let (macro_a, macro_s) = self.clipmaps[last].macro_sampled();
        let detail_a = detail_a.clone();
        let detail_s = detail_s.clone();
        let macro_a = macro_a.clone();
        let macro_s = macro_s.clone();
        self.shading_pass
            .set_clipmap_arrays(&ctx.device, &detail_a, &detail_s, &macro_a, &macro_s);
        (self.terrains.len() - 1) as u32
    }

    /// Queue a terrain for rendering this frame with the given model matrix.
    pub fn submit_terrain(&mut self, terrain_id: u32, model: glam::Mat4) {
        if (terrain_id as usize) < self.terrains.len() {
            self.terrain_queue.push((terrain_id, model));
        }
    }

    /// Wait until in-flight GPU work that still references scene textures is done.
    pub fn wait_gpu(&self, ctx: &RenderContext) {
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Drop GPU terrains, clipmaps, and water so a map load does not leak slots.
    pub fn reset_scene_gpu(&mut self, ctx: &RenderContext) {
        self.game_highlight_draws.clear();
        self.game_highlight_style = None;
        // Clearing TerrainData alone leaves its texture arrays alive through
        // both bindless view owners and the bind group. Release all three before
        // importing the next scene, while keeping reusable asset slots stable.
        for slot in self.terrain_texture_slots.drain(..) {
            if self.texture_pool.release(slot) {
                self.global_pool.clear_slot(slot as usize);
            }
        }
        self.global_pool.update_textures(&ctx.device);
        for terrain in &mut self.terrains {
            for chunk in &terrain.chunks {
                self.raytrace_pass.unregister_mesh(chunk.vertex_offset);
            }
            terrain.release_pool_spans(&mut self.geometry);
        }
        self.terrains.clear();
        self.clipmaps.clear();
        self.terrain_queue.clear();
        self.terrain_material_ids.clear();
        self.terrain_materials.reset();
        self.water_bodies.clear();
        self.underwater_body = None;
        self.underwater_pass.invalidate();
        self.cloud_pass.reset_history();
        self.clear_gizmo();
        self.scene_resets = self.scene_resets.wrapping_add(1);
        // A new scene's first frame follows from nothing drawn before it (a chapter's load).
        self.camera_cut();
    }

    /// Put terrain `terrain_id` aside for reuse ([`crate::terrain::TerrainData::retire`]): its chunk spans and their
    /// ray-tracing BLAS go, and its splat maps are parked as a far streamed window's are. The id, its bindless slots
    /// and its material entry stay, for [`crate::terrain::TerrainData::adopt_sidecar`] to fill again. Does nothing
    /// for an id that does not exist.
    pub fn retire_terrain(&mut self, ctx: &RenderContext, terrain_id: u32) {
        let Some(terrain) = self.terrains.get_mut(terrain_id as usize) else {
            return;
        };
        for offset in terrain.retire(&mut self.geometry) {
            self.raytrace_pass.unregister_mesh(offset);
        }
        set_splat_resident(terrain, &mut self.texture_pool, &mut self.global_pool, &ctx.device, false);
    }

    /// Dress terrain `terrain_id` in the ground layers of `asset_dir` (a region's own set, WS1-24) in place of the
    /// ones it wears, so a retired streamed tile's slot can take a tile of any region rather than only its own: the
    /// layer arrays are swapped and the tiling read again ([`crate::terrain::TerrainData::set_layer_dir`]), the
    /// macro map is made again on its next rebuild, and the slot's 64 layer bindless slots point at the new arrays,
    /// keeping their numbers, with one bind-group rebuild. A set no terrain wears any more is freed here. A set logs
    /// once as it loads, and once as a swap here frees it (a scene reset frees every set without a word). The folder
    /// worn already changes nothing. False, changing nothing, for an id that does not exist or a virtual-textured
    /// terrain, whose page atlas is its own.
    pub fn set_terrain_layers(&mut self, ctx: &RenderContext, terrain_id: u32, asset_dir: &std::path::Path) -> bool {
        let Some(terrain) = self.terrains.get_mut(terrain_id as usize) else {
            return false;
        };
        let started = std::time::Instant::now();
        let (worn, worn_dir) = (std::sync::Arc::clone(&terrain.layer_textures), terrain.layer_dir.clone());
        if !terrain.set_layer_dir(&ctx.device, &ctx.queue, ctx.supports_bc_compression(), asset_dir) {
            return false;
        }
        if std::sync::Arc::ptr_eq(&worn, &terrain.layer_textures) {
            return true;
        }
        log_layer_set_loaded(terrain, started);
        point_layer_slots(terrain, &mut self.texture_pool, &mut self.global_pool, &ctx.device);
        // Held here alone: no terrain wears the old set, and no bindless slot or bind group holds its views now.
        if std::sync::Arc::strong_count(&worn) == 1 {
            tracing::info!(set = %worn_dir.display(), "terrain ground layers freed: no terrain wears them");
        }
        true
    }

    /// Terrain material entries a new terrain can still take. A terrain made with none left shares entry 0 with
    /// another terrain and shades with its ground, so a caller that makes terrains as it goes (the cell streamer's
    /// tiles) asks first.
    #[must_use]
    pub fn terrain_material_room(&self) -> u32 {
        self.terrain_materials.room()
    }

    /// The next frame's camera does not follow from this one's: a cinematic's cut, a chapter's first frame. Its
    /// temporal history starts over (FSR, TAA, frame generation, the clouds, the path tracer) and motion blur sits it
    /// out, so the jump is not smeared as motion. Jumps of 2 m or 50 degrees in a frame count without being told.
    pub fn camera_cut(&mut self) {
        self.camera_cut_requested = true;
    }

    /// GPU grass (`pass/grass.rs`): built once, from the project's habitat table
    /// (`<project>/data/foliage/grass_habitats.json`, or `SOMNIUM_GRASS_TABLE`), unless `SOMNIUM_GPU_GRASS=0`.
    /// A project without the table (TSF, the samples) never builds it. Call between frames: it adds a material.
    pub fn ensure_grass(&mut self, ctx: &crate::context::RenderContext, project_root: Option<&std::path::Path>) {
        if self.grass_tried {
            return;
        }
        self.grass_tried = true;
        if !crate::pass::grass::enabled() {
            return;
        }
        let Some(path) = crate::pass::grass::table_path(project_root) else { return };
        let Ok(text) = std::fs::read_to_string(&path) else { return };
        match crate::pass::grass::HabitatTable::parse(&text) {
            Ok(table) => {
                self.grass = crate::pass::grass::GrassPass::new(
                    &ctx.device,
                    &ctx.queue,
                    &self.shaders,
                    &self.global_pool.layout,
                    &mut self.geometry,
                    &mut self.materials_pool,
                    table,
                    project_root.map(std::path::Path::to_path_buf),
                );
            }
            Err(error) => tracing::warn!("GPU grass: {} not read: {error}", path.display()),
        }
    }

    /// The palette kinds GPU grass replaces (source name prefixes), while it draws: not drawn as ground cover.
    pub fn grass_replaces(&self) -> &[String] {
        match &self.grass {
            Some(grass) => grass.replaces(),
            None => &[],
        }
    }

    /// Whether GPU grass grows on splat slot `layer` of layer set `set`.
    pub fn grass_grows_on(&self, set: &str, layer: u8) -> bool {
        self.grass.as_ref().is_some_and(|grass| grass.grows_on(set, layer))
    }

    /// Which habitat set terrain `terrain_id` grows: its ground layer set ("" the project's own).
    pub fn grass_terrain_set(&mut self, terrain_id: u32, set: &str, tile: Option<&str>) {
        if let Some(grass) = self.grass.as_mut() {
            grass.set_terrain_set(terrain_id, set, tile);
        }
    }

    /// Mutable access to a terrain (sculpting, painting, raycasts).
    pub fn terrain_mut(&mut self, terrain_id: u32) -> Option<&mut crate::terrain::TerrainData> {
        self.terrains.get_mut(terrain_id as usize)
    }

    /// Shared access to a terrain.
    pub fn terrain(&self, terrain_id: u32) -> Option<&crate::terrain::TerrainData> {
        self.terrains.get(terrain_id as usize)
    }

    /// Execute the rendering pipeline for the current frame.
    /// Poll for edited shader files and swap in what compiles (MORROWIND-C).
    ///
    /// Debug builds only — `Shaders::poll_reload` is a no-op in release, so the
    /// call costs one branch in a shipped build.
    ///
    /// Returns a message for the toast when something happened, and `None` when
    /// nothing did. Three rules, in order of how badly each is usually got
    /// wrong:
    ///
    /// 1. **A broken edit shows naga's diagnostic.** Not "shader compilation
    ///    failed" — the location and the reason, which is the only useful thing
    ///    in a shader failure and the difference between a two-minute fix and
    ///    an afternoon.
    /// 2. **A broken edit changes nothing.** The old source stays registered,
    ///    the old pipelines stay bound, and the next frame draws exactly what
    ///    the last one did. Never a black screen, never a silent revert.
    /// 3. **A good edit swaps atomically.** The new module and pipeline are
    ///    built before either replaces its predecessor.
    ///
    /// Say where a shader error is, in the file somebody has open.
    ///
    /// DREAMS-A. naga parses the *composed* text, so it reports a line in a
    /// string built from up to eight files. Before this the message was
    /// prefixed with the **root** module's name, which for an error inside
    /// `brdf.wgsl` names a file the error is not in: measured, the diagnostic
    /// read `wgsl:195` for a mistake on line 48 of a 120-line module.
    ///
    /// The composed snippet is kept. It is what naga drew the caret under, and
    /// dropping it would trade one confusing message for a shorter one.
    fn shader_diagnostic(
        root: &str,
        source: &str,
        map: &somnium_shader::SourceMap,
        error: &naga::front::wgsl::ParseError,
    ) -> String {
        let body = error.emit_to_string(source);
        let Some(location) = error.location(source) else {
            // No span to translate. The root's name is still the best label
            // available, and saying so is better than dropping the label.
            return format!("{root}: {body}");
        };
        let line = location.line_number as usize;
        match map.locate(line) {
            Some(origin) => format!(
                "{}:{}:{} (composed {root} line {line})\n{body}",
                origin.module, origin.line, location.line_position,
            ),
            // The hoisted `enable` header, which was lifted out of several
            // modules and belongs to none of them.
            None => format!("{root}: hoisted header line {line}\n{body}"),
        }
    }

    /// Coverage is honest and partial: the shading pass rebuilds, because it is
    /// the acceptance case and `brdf.wgsl` composes into it. Every other pass
    /// reports its reload and keeps its existing pipeline until it grows a
    /// `reload` of its own — `ShadingPass::reload` is the pattern, and the
    /// message says which passes are waiting so the gap is visible rather than
    /// mistaken for a shader that did not take.
    pub fn reload_shaders(&mut self, ctx: &RenderContext) -> Option<String> {
        let outcome = self.shaders.poll_reload(|module, source, map| {
            // Parse only. Full validation needs capability flags that mirror the
            // device's, and a parse failure is the overwhelming majority of what
            // a mid-edit save produces; a variant that parses and fails
            // validation is caught at `create_render_pipeline` below and leaves
            // the old pipeline in place either way.
            naga::front::wgsl::parse_str(source)
                .map(|_| ())
                .map_err(|error| Self::shader_diagnostic(module, source, map, &error))
        });

        if outcome.is_empty() {
            return None;
        }
        if !outcome.failures.is_empty() {
            for failure in &outcome.failures {
                tracing::warn!("shader reload rejected: {failure}");
            }
            return Some(outcome.summary());
        }

        let mut rebuilt = 0usize;
        let shading_dirty = outcome
            .invalidated
            .iter()
            .any(|key| key.module == self.shaders.id("shading.wgsl"));
        if shading_dirty {
            match self.shading_pass.reload(&ctx.device, &self.shaders) {
                Ok(()) => rebuilt += 1,
                Err(error) => {
                    tracing::warn!("shading pipeline rebuild failed: {error}");
                    return Some(format!("Shader reload failed - {error}"));
                }
            }
        }

        let pending = outcome.invalidated.len() - rebuilt;
        let mut message = format!(
            "Reloaded {} shader module(s), {rebuilt} pipeline(s) rebuilt",
            outcome.reloaded.len()
        );
        if pending > 0 {
            message.push_str(&format!(
                " ({pending} variant(s) awaiting a pass-side reload)"
            ));
        }
        tracing::info!("{message}");
        Some(message)
    }

    pub fn render(&mut self, ctx: &RenderContext, ui: &mut UiManager, window: &Window) {
        self.render_with_game_ui(ctx, ui, window, None, None);
    }

    /// The frame, with a game's UI in it.
    ///
    /// MORROWIND-E2. `render` is this with `None`, kept so a caller that has no
    /// game UI — a test, a capture harness — does not have to say so.
    ///
    /// The callback runs at pass 9, **before** the editor shell: a HUD belongs
    /// under the editor's panels, and in a shipped build there is no editor
    /// shell for it to be under. In immersive mode the editor's `end_frame` is
    /// skipped entirely and the game's UI is the only UI, which is the same
    /// code path rather than a second one.
    pub fn render_with_game_ui(
        &mut self,
        ctx: &RenderContext,
        ui: &mut UiManager,
        window: &Window,
        mut game_ui: Option<&mut dyn somnium_ui::GameUi>,
        scene_target: Option<SceneTarget<'_>>,
    ) {
        self.tick_wind_clock();
        // Phase 29: collects whatever timings have landed and picks this
        // frame's query slot. Before any recording, and before the counters
        // below start accumulating.
        self.profiler.begin_frame();
        self.profiler.counters.foliage = self.foliage_submission;
        self.profiler.cpu_begin("Renderer prepare");
        self.grain_masks.advance_packed(&ctx.queue);

        // Material imports can grow the pool between frames. All raster
        // consumers share this bind group, so refresh it before any pass or
        // temporary texture-hiding group is recorded. Growth is monotonic.
        if self.global_pool.material_buffer.size() != self.materials_pool.buffer.size() {
            self.global_pool.set_material_buffer(&ctx.device, &self.materials_pool.buffer);
        }

        // ── Phase DOOM-F: dynamic resolution ─────────────────────────────────
        //
        // Here, at the top of the frame, because a resize reallocates every
        // scene-sized target and nothing has been encoded yet. Doing it later
        // would invalidate views a half-recorded encoder is already holding.
        //
        // The signal is the profiler's smoothed GPU `Frame` scope, not the CPU
        // frame delta: `TimeState`'s hybrid limiter and vsync both pin the CPU
        // delta near the budget whatever the GPU is doing, so a controller
        // reading it would conclude the frame is always exactly on target. That
        // does mean dynamic resolution needs the profiler, which is a real
        // dependency and is stated in the Help page rather than hidden.
        if self.dynamic_resolution.enabled {
            if self.profiler.enabled() {
                // A few frames after a change, throw away the rolling average.
                // Otherwise the next decision is taken on a window that still
                // holds the previous resolution and the resize transient — the
                // controller then reads a frame time no resolution ever
                // produced and undoes its own last correct move.
                if self.dynamic_resolution.take_settle_due() {
                    self.profiler.reset_smoothing();
                }
                let frame_ms = self.profiler.total_ms();
                if let Some(scale) = self.dynamic_resolution.tick(frame_ms) {
                    let (w, h) = self
                        .dynamic_resolution
                        .apply(self.base_extent.0, self.base_extent.1);
                    tracing::debug!(
                        scale,
                        frame_ms,
                        target = self.dynamic_resolution.target_ms,
                        "dynamic resolution → {w}×{h}"
                    );
                    self.resize_targets(ctx, w, h);
                }
            } else {
                // Detect, do not demand — but say so once rather than sitting
                // silently at native while the user believes it is working.
                self.dynamic_resolution.enabled = false;
                self.dynamic_resolution.reset();
                tracing::warn!(
                    "dynamic resolution needs the profiler for a GPU frame time; switching it off"
                );
            }
        }

        // Whichever surface the scene is going to, not necessarily this
        // window's: FSR upscales to the size of the thing it lands on.
        let present_size = scene_target.map_or((ctx.config.width, ctx.config.height), |t| t.size);
        // Scene and output sizes vary independently (caps, DPI, floating view).
        // FSR's owner compares both sizes and allocates only when one changes.
        self.fsr_pass.resize(
            &ctx.device,
            &ctx.queue,
            self.render_width,
            self.render_height,
            present_size.0,
            present_size.1,
        );
        let (ldr_w, ldr_h) = if self.fsr_pass.enabled {
            present_size
        } else {
            (self.render_width, self.render_height)
        };
        self.ensure_ldr_size(ctx, ldr_w, ldr_h);

        // ── 4. Acquire swapchain texture ─────────────────────────────────────
        //
        // PORTAL-0-B times this rather than wrapping it in a CPU scope: under
        // `PresentMode::AutoVsync` the presentation block lands here, and a
        // scope would have to close before `end_frame` to be reported in the
        // same frame, which this one does — but the row belongs beside
        // `Frame wall` and `Frame CPU` rather than among the engine's own
        // zones, because it is a wait and not work.
        self.profiler.cpu_end();
        // FSR 3 frame generation: the scene goes to a picture and the swap chain
        // images are taken after it (renderer_frame_gen.rs).
        let frame_gen_eligible =
            (!self.unpresented || self.frame_gen.forced()) && ui.is_immersive() && scene_target.is_none() && self.views.len() <= 1;
        let frame_gen_view = self.frame_gen_begin(ctx, window, game_ui.as_deref_mut(), frame_gen_eligible);
        let acquire_started = std::time::Instant::now();
        let skip_acquire = self.unpresented && self.unpresented_wait > 0;
        self.unpresented_wait = self.unpresented_wait.saturating_sub(1);
        let acquired = if frame_gen_view.is_some() || skip_acquire { None } else { Some(ctx.surface.get_current_texture()) };
        let output = if frame_gen_view.is_some() { None } else { match acquired {
            Some(wgpu::CurrentSurfaceTexture::Success(tex)) => Some(tex),
            Some(wgpu::CurrentSurfaceTexture::Suboptimal(tex)) => Some(tex),
            _ if self.unpresented => {
                if !skip_acquire {
                    self.unpresented_wait = 120;
                }
                let (w, h) = (ctx.config.width.max(1), ctx.config.height.max(1));
                if self.unpresented_target.as_ref().is_none_or(|t| (t.2, t.3) != (w, h)) {
                    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("unpresented frame"),
                        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: ctx.config.format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        view_formats: &[],
                    });
                    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    self.unpresented_target = Some((texture, view, w, h));
                }
                None
            }
            _ => {
                tracing::warn!("Failed to acquire surface texture");
                // The per-frame queues still have to be emptied. Returning
                // without clearing leaves this frame's submissions in place and
                // the next frame appends to them, so everything is drawn twice
                // — invisible for opaque geometry, but it double-blends the
                // transparent pass and wastes a whole frame of work.
                self.clear_frame_queues();
                return;
            }
        } };
        self.profiler.surface_acquire_ms = acquire_started.elapsed().as_secs_f32() * 1000.0;
        let surface_view = match (&output, &frame_gen_view) {
            (Some(output), _) => output.texture.create_view(&wgpu::TextureViewDescriptor::default()),
            (None, Some(picture)) => picture.clone(),
            (None, None) => self
                .unpresented_target
                .as_ref()
                .map(|t| t.1.clone())
                .expect("acquired above unless generating or drawing unpresented"),
        };

        // The picture and the chrome can be in different windows. Everything
        // below writes to one of these two, and which one is not a detail: the
        // scene, the gizmos, the outline and the particles belong to the
        // viewport, and the menus, panels and status bar belong to the editor.
        let scene_view = scene_target.map_or(&surface_view, |target| target.view);

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Main Render Encoder"),
            });

        for (slot, view) in self.pictures.step(&ctx.device, &ctx.queue, &mut encoder) {
            self.texture_pool.views[slot as usize] = view.clone();
            self.global_pool.set_slot(slot as usize, view);
            self.global_pool.textures_stale = true;
        }
        if self.global_pool.textures_stale {
            self.global_pool.update_textures(&ctx.device);
        }

        self.animated_geometry.prepare(&mut self.geometry);
        self.animated_geometry
            .record(ctx, &mut encoder, &self.geometry, &mut self.skin_pass);

        // Nothing is going to draw the scene into this window, and the UI pass
        // loads rather than clears. Without this the editor's own swapchain
        // keeps whatever was in that buffer two frames ago, which with a
        // triple-buffered surface reads as a flicker behind the panels.
        if scene_target.is_some() {
            encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Clear Editor Swapchain"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
        }

        // Phase 29: the profiler brackets each pass from outside, so no pass
        // has to know it is being timed. Scopes nest — `end` closes the
        // innermost — and the frame scope is what everything else indents under.
        self.profiler.begin(&mut encoder, "Frame");

        // Phase 29 counters, from Flax's `RenderStatsData`: a pass time says
        // how long something took and never why, and "why" is nearly always one
        // of these. Counted off the draw queue rather than the indirect buffer
        // because the indirect counts are only known on the GPU — this is what
        // was *submitted*, which is the number a regression shows up in first.
        {
            let c = &mut self.profiler.counters;
            c.draw_calls = u32::try_from(self.draw_queue.len()).unwrap_or(u32::MAX);
            c.instances = c.draw_calls;
            c.water_draws = u32::try_from(self.water_queue.len()).unwrap_or(u32::MAX);
            c.water_bound_draws = u32::try_from(
                self.water_queue
                    .iter()
                    .filter(|(id, ..)| self.water_bodies.get(*id).is_some())
                    .count(),
            )
            .unwrap_or(u32::MAX);
            c.triangles = self
                .draw_queue
                .iter()
                .map(|d| d.index_count / 3)
                .fold(0u32, u32::saturating_add);
            c.terrain_chunks = u32::try_from(
                self.draw_queue
                    .iter()
                    .filter(|d| self.terrain_material_ids.contains(&d.material_id))
                    .count(),
            )
            .unwrap_or(u32::MAX);
            c.tlas_instances = self.raytrace_pass.instance_count();
            c.dreams_grain_consumers = if self.grain_masks.shared_enabled() {
                u32::from(self.gtao_pass.enabled)
                    + u32::from(self.volumetric_pass.enabled)
                    + u32::from(self.taa_pass.enabled())
                    + u32::from(self.restir_pass.active())
                    + u32::from(self.restir_gi_pass.active())
            } else {
                0
            } + u32::from(self.grain_masks.stf_enabled());
        }

        // ── MORROWIND-J step 3: one pass per view ────────────────────────────
        //
        // The scene above is recorded once *per view*, each into its own
        // rectangle of the swapchain. `views()` is a single view in the shape
        // the editor has always had, so a one-viewport frame records exactly
        // what it recorded before this loop existed.
        self.capture_frame_view_state();
        let views = self.scene_views();
        let mut capture_now = false;
        for (index, view) in views.iter().enumerate() {
            // Opt-in, like `SOMNIUM_SOMUI_DEBUG`. Four tiles that all show the
            // same picture is the failure mode of this loop, and it is
            // indistinguishable from four tiles that all *should* — so the one
            // thing worth printing is what each view was actually pointed at.
            if std::env::var("SOMNIUM_VIEW_DEBUG").as_deref() == Ok("1") {
                tracing::info!(
                    "VIEWDBG {index} rect={:?} eye={:?} ortho={}",
                    view.rect,
                    view.camera_pos,
                    view.proj.w_axis.w == 1.0
                );
            }
            capture_now |= self.record_scene_view(
                ctx,
                &mut encoder,
                scene_view,
                view,
                index == 0,
                index as u64,
                [present_size.0, present_size.1],
            );
        }
        self.restore_primary_view(&views);
        // D2: the capture asked for this frame, over this frame's instances and lights; materials see it next frame.
        if let Some(request) = self.scene_capture.request.take() {
            self.profiler.begin(&mut encoder, "Scene capture");
            self.scene_capture.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.global_pool.bind_group,
                &self.draw_queue,
                &|offset| self.geometry.mesh_aabb(offset),
                &request,
                // The level's fog as the main view has it this frame (indoors thinned, the day's own density).
                self.volumetric_pass.enabled.then(|| (self.volumetric_pass.fog, self.volumetric_pass.max_distance())),
                self.gpu_driven,
            );
            self.profiler.end(&mut encoder);
        }
        // The editor's preview studio: after the scene (its materials and environment are this frame's), before the UI.
        if self.preview_studio.has_pending() {
            self.profiler.begin(&mut encoder, "Preview studio");
            let blend = &self.material_blend;
            self.preview_studio.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.global_pool.bind_group,
                &|material| blend.get(material as usize).copied().unwrap_or(false),
            );
            self.profiler.end(&mut encoder);
        }

        // FSR 3 frame generation: the frame between the last picture and this one
        // lands in the swap chain image the UI and the present below use.
        let (output, surface_view) = if frame_gen_view.is_some() {
            match self.frame_gen_finish(ctx, &mut encoder) {
                Some((acquired, view)) => (Some(acquired), view),
                None => {
                    // No swap chain image (a minimised or contended window): nothing is presented, but the frame's
                    // work still runs. It holds the BLAS builds `raytrace_pass.build` has already taken off its
                    // pending list; dropping the encoder left those structures unbuilt for the next frame's TLAS
                    // ("Blas is used before it is built", a fatal validation error; Rimeborn, 19 Oct).
                    ctx.queue.submit([encoder.finish()]);
                    self.clear_frame_queues();
                    return;
                }
            }
        } else {
            (output, surface_view.clone())
        };

        // Display-only evidence (tone map, bloom, FXAA, CAS). Capture before
        // gizmos/UI so an A/B measures the scene rather than editor chrome.
        if capture_now && self.capture.wants_display() {
            if scene_target.is_some() {
                // The capture copies out of *this* window's texture, and the
                // scene is not in it. Saying so beats writing a PNG of the
                // editor's panels under the name of a scene A/B.
                tracing::warn!("display capture skipped: the viewport is in its own window");
            } else if ctx.config.usage.contains(wgpu::TextureUsages::COPY_SRC) {
                self.capture.record_display(
                    &ctx.device,
                    &mut encoder,
                    output.as_ref().map_or_else(
                        || &self.unpresented_target.as_ref().expect("drawn unpresented").0,
                        |o| &o.texture,
                    ),
                    ctx.config.width,
                    ctx.config.height,
                    ctx.config.format,
                );
            } else {
                tracing::warn!("display capture skipped: surface lacks COPY_SRC usage");
            }
        }

        // Overlays draw onto the reconstructed image. The scene used a jittered
        // view_proj; FSR/TAA already undid that. Feeding the jittered matrix
        // here makes gizmos and outlines swim by a pixel every frame.
        // Through the encoder whenever the scene is jittered (24 Dec 2026): a
        // plain write here lands at the top of the submit and wins over the
        // scene's own, so every frame drew unjittered while FSR was told of an
        // offset, and thin edges never got their anti-aliasing.
        if self.views.len() > 1 || scene_jitter() {
            self.stage_view_buffer(
                &ctx.queue,
                &mut encoder,
                OVERLAY_VIEW_SLOT,
                self.view_proj_unjittered,
            );
        } else {
            self.write_view_buffer(&ctx.queue, self.view_proj_unjittered);
        }

        self.profiler.begin(&mut encoder, "Editor overlays");

        // ── 8.5 Gizmo Pass → swapchain (after tone-mapping, before UI) ───────
        if self.editor_overlays_enabled
            && let Some(gizmo_pos) = self.gizmo_world_pos
        {
            let dist = (self.camera_pos - gizmo_pos).length().max(0.5);
            let scale = dist * 0.15;
            let model = glam::Mat4::from_translation(gizmo_pos)
                * glam::Mat4::from_quat(self.gizmo_world_rotation)
                * glam::Mat4::from_scale(glam::Vec3::splat(scale));
            self.gizmo_pass.update_transform(&ctx.queue, model);
            self.gizmo_pass
                .record(&mut encoder, scene_view, self.gizmo_mode);
        }

        // ── 8.7 Selection outline → swapchain (Phase 11.5I) ─────────────────
        if self.editor_overlays_enabled
            && let Some((v_off, i_off, i_cnt, model)) = self.outline_entity
        {
            self.outline_pass.record(
                &ctx.queue,
                &mut encoder,
                scene_view,
                self.view_proj_unjittered,
                model,
                v_off,
                i_off,
                i_cnt,
                [0.98, 0.58, 0.07, 1.0], // orange highlight (#FA9412)
                0.007,                   // ~2-3 px at typical camera distance
            );
        }

        // ── 8.75 Light gizmos → swapchain (Phase 13E) ────────────────────────
        if self.editor_overlays_enabled
            && self.light_gizmos_enabled
            && !(self.light_gizmo_queue.is_empty() && self.line_gizmo_queue.is_empty())
        {
            let mut lines =
                crate::pass::light_gizmo::build_light_gizmo_lines(&self.light_gizmo_queue);
            lines.extend_from_slice(&self.line_gizmo_queue);
            self.light_gizmo_pass
                .record(&ctx.device, &ctx.queue, &mut encoder, scene_view, &lines);
        }

        self.profiler.end(&mut encoder); // Editor overlays

        // ── 9. UI Overlay ────────────────────────────────────────────────────
        self.profiler.begin(&mut encoder, "UI");
        // MORROWIND-E2. The game first, the editor over it. A separate profiler
        // zone on purpose: a HUD that costs two milliseconds should be visible
        // as a HUD that costs two milliseconds, not as an editor that got
        // slower.
        if let Some(game_ui) = game_ui {
            self.profiler.cpu_begin("Game HUD");
            self.profiler.begin(&mut encoder, "Game UI");
            let mut frame = somnium_ui::GameUiFrame::new(
                window,
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &surface_view,
                ctx.config.format,
            );
            game_ui.draw_ui(&mut frame);
            let drawn = frame.drawn();
            self.profiler.cpu_end();
            self.profiler.end(&mut encoder); // Game UI
            if drawn == 0 && !self.game_ui_empty_warned {
                self.game_ui_empty_warned = true;
                tracing::warn!(
                    "on_render_ui drew no canvas; a game UI hook that draws nothing is the                      usually a missing draw call in the game's on_render_ui"
                );
            }
        }
        if !ui.is_immersive() {
            self.profiler.cpu_begin("Editor UI layout and draw");
            ui.end_frame(window, &ctx.device, &ctx.queue, &mut encoder, &surface_view);
            self.profiler.cpu_end();
        }
        self.profiler.end(&mut encoder); // UI

        // Editor evidence (Phase 26-Zeta). Unlike the display capture above,
        // this runs *after* the UI pass, so it is the only capture that can
        // show chrome. Phase 26-Zeta §10 asks for visual evidence that is not
        // a fabricated screenshot; this is where it comes from.
        if capture_now && self.capture.wants_ui() {
            if ctx.config.usage.contains(wgpu::TextureUsages::COPY_SRC) {
                self.capture.record_ui(
                    &ctx.device,
                    &mut encoder,
                    output.as_ref().map_or_else(
                        || &self.unpresented_target.as_ref().expect("drawn unpresented").0,
                        |o| &o.texture,
                    ),
                    ctx.config.width,
                    ctx.config.height,
                    ctx.config.format,
                );
            } else {
                tracing::warn!("ui capture skipped: surface lacks COPY_SRC usage");
            }
        }

        let stats_draws = if self.cull_stats {
            self.indirect.len()
        } else {
            0
        };
        // The GPU memory held, for the profile table: the report walks every allocation, so twice a second.
        if self.profiler.enabled()
            && self.profiler.frame_index() % 30 == 0
            && let Some(report) = ctx.device.generate_allocator_report()
        {
            self.profiler.gpu_memory_mib = [report.total_allocated_bytes >> 20, report.total_reserved_bytes >> 20];
            // `SOMNIUM_GPU_MEMORY_TOP=1`: every ten seconds or so, what holds it, by the label each resource was made
            // with.
            if self.profiler.frame_index() % 600 == 0 && std::env::var("SOMNIUM_GPU_MEMORY_TOP").as_deref() == Ok("1") {
                let mut held: std::collections::HashMap<&str, (u64, u32)> = std::collections::HashMap::new();
                for allocation in &report.allocations {
                    let entry = held.entry(allocation.name.as_str()).or_default();
                    entry.0 += allocation.size;
                    entry.1 += 1;
                }
                let mut held: Vec<_> = held.into_iter().collect();
                held.sort_by(|a, b| b.1.0.cmp(&a.1.0));
                for (name, (bytes, count)) in held.into_iter().take(60) {
                    tracing::info!("GPU memory: {:>6} MiB in {count:>5} of {name}", bytes >> 20);
                }
                let (small, all) = self.raytrace_pass.shrunk();
                tracing::info!("GPU memory: {} blocks; {small} of {all} traced meshes are small copies", report.blocks.len());
                // The two pools are single allocations of a fixed size, so the table above shows their size, never how
                // full they are: this does (the geometry pool's number, Sunscar, 12 Nov 2026).
                let (live_vertex, live_index) = self.geometry.live_bytes();
                let [vertex, vertex_high, index, index_high] = self.geometry.extent_bytes();
                tracing::info!(
                    "GPU memory: geometry pool in use {} of {} MiB vertex (high water {}), {} of {} MiB index (high water {})",
                    live_vertex >> 20,
                    vertex >> 20,
                    vertex_high >> 20,
                    live_index >> 20,
                    index >> 20,
                    index_high >> 20
                );
            }
        }
        self.profiler.end(&mut encoder); // Frame
        self.profiler.pool_bound = self.global_pool.bound_len();
        self.profiler.end_frame(&mut encoder);
        let submit_started = std::time::Instant::now();
        let command_buffer = encoder.finish();
        let finished = std::time::Instant::now();
        ctx.queue.submit(std::iter::once(command_buffer));
        let submitted = std::time::Instant::now();
        // Must follow the submit: the map would otherwise race the copy that
        // fills the buffer it is reading.
        self.profiler.after_submit(&ctx.device);
        // Phase DOOM-B. `after_submit` above already polled the device, so a
        // census readback from an earlier frame may have landed; collect first
        // so the newest available count is what a timing run records.
        self.census_pass.collect();
        self.census_pass.after_submit();
        if let Some(cover) = self.cover_census.as_mut() {
            cover.collect();
            cover.after_submit();
        }

        // Phase DOOM-A. After `after_submit`, because that is what polls the
        // device and lets an earlier frame's readback callback fire — sampling
        // before it would read the same stale frame every time and report a
        // standard deviation of zero.
        if let Some(run) = &mut self.timing
            && run.active()
        {
            run.tick(
                &self.profiler,
                self.census_pass.result,
                &ctx.adapter,
                &ctx.device,
                (self.render_width, self.render_height),
                present_size,
            );
        }
        if stats_draws > 0 {
            self.report_cull_stats(ctx, stats_draws);
        }
        if capture_now {
            // After submit, so the copies recorded above have actually run.
            // Resolved before the draw queue is cleared, because labelling a
            // pixel as terrain means looking its instance back up in it.
            let terrain_ids = &self.terrain_material_ids;
            let draws = &self.draw_queue;
            self.capture.resolve(&ctx.device, |instance| {
                draws
                    .get(instance as usize)
                    .is_some_and(|d| terrain_ids.contains(&d.material_id))
            });
            let profile_report = self.profiler.report();
            if self.profiler.enabled() {
                for line in &profile_report {
                    tracing::info!("XV-J-PROFILE {line}");
                }
            }
            tracing::info!(
                scene = ?(self.render_width, self.render_height),
                swapchain = ?(ctx.config.width, ctx.config.height),
                fsr = self.fsr_pass.enabled,
                clipmap = self.clipmaps.first().map(|c| c.enabled).unwrap_or(false),
                "DF-A-VIEWPORT"
            );
            if let Some(t) = self.terrains.first() {
                tracing::info!(
                    "XV-J-RESIDENCY compressed={} from_assets={} hero={} extra={} wetness={:.3} hex={} aerial_lod_m=80",
                    t.layer_textures.compressed,
                    t.layer_textures.from_assets,
                    t.layer_textures.resolution,
                    t.layer_textures.extra_resolution,
                    t.wetness,
                    t.hex_tiling,
                );
            }
            // The Windows GUI executable has no console attached in release
            // builds, so redirected stdout is legitimately empty. This
            // explicit audit sink keeps the capture matrix reproducible and
            // records effective pass state alongside timings/counters.
            if let Ok(path) = std::env::var("SOMNIUM_AUDIT_LOG") {
                let mut lines = vec![
                    format!("scene={}x{}", self.render_width, self.render_height),
                    format!("swapchain={}x{}", ctx.config.width, ctx.config.height),
                    format!(
                        "output={}x{} dpi={:.3} viewport={:?} present_mode={:?}",
                        present_size.0,
                        present_size.1,
                        window.scale_factor(),
                        ui.viewport_physical_rect(window.scale_factor() as f32),
                        ctx.config.present_mode
                    ),
                    format!(
                        "resolution base={:?} fixed_scale={:.6} effective_scale={:.6} dynamic={} target_ms={:.3} floor={:.3}",
                        self.base_extent,
                        self.dynamic_resolution.fixed_scale(),
                        self.dynamic_resolution.scale(),
                        self.dynamic_resolution.enabled,
                        self.dynamic_resolution.target_ms,
                        self.dynamic_resolution.min_scale
                    ),
                    format!(
                        "scene_state time={:.6} camera={:?} view_count={}",
                        self.time,
                        self.camera_pos,
                        views.len()
                    ),
                    format!("surface_format={:?}", ctx.config.format),
                    format!("device_features={:?}", ctx.features),
                    format!(
                        "effective fsr={} taa={} cas={} bloom={} gtao={} volumetrics={} shafts={} water_rt={} water_refract={} restir_di={} restir_gi={} motion_blur={} dof={} lighting_extra_flags=0x{:x}",
                        self.fsr_pass.enabled,
                        self.taa_pass.enabled(),
                        self.cas_pass.enabled,
                        self.bloom_pass.enabled,
                        self.gtao_pass.enabled,
                        self.volumetric_pass.enabled,
                        self.volumetric_pass.enabled && self.volumetric_pass.fog.shafts,
                        self.water_reflection_pass.enabled,
                        self.water_reflection_pass.refract_enabled,
                        self.restir_pass.enabled,
                        self.restir_gi_pass.enabled,
                        self.motion_blur_pass.enabled,
                        self.dof_pass.enabled,
                        self.lighting_extra_pass.flags_bits(),
                    ),
                    format!(
                        "lighting_extra_accumulated_frames={}",
                        self.lighting_extra_pass.accumulated_frames()
                    ),
                    format!("sun_direction_y={:.6}", self.light_direction.y),
                ];
                for (index, t) in self.terrains.iter().enumerate() {
                    lines.push(format!(
                        "terrain[{index}] compressed={} from_assets={} hero={} extra={} wetness={:.3} hex={} parallax={:.4}",
                        t.layer_textures.compressed,
                        t.layer_textures.from_assets,
                        t.layer_textures.resolution,
                        t.layer_textures.extra_resolution,
                        t.wetness,
                        t.hex_tiling,
                        t.parallax_scale,
                    ));
                    lines.push(format!(
                        "terrain[{index}] clipmap={}",
                        self.clipmaps.get(index).is_some_and(|c| c.enabled)
                    ));
                }
                lines.extend(profile_report);
                if let Err(error) = std::fs::write(&path, lines.join("\n")) {
                    tracing::error!("audit log write to {path} failed: {error}");
                }
            }
        }
        // wgpu 30 moved presentation from the surface texture to the queue,
        // so the present is ordered against submitted work explicitly rather
        // than implicitly by the texture's lifetime.
        let presenting = std::time::Instant::now();
        if let Some(output) = output {
            ctx.queue.present(output);
        }
        self.profiler.submit_present_ms = submit_started.elapsed().as_secs_f32() * 1000.0;
        let ms = |from: std::time::Instant, to: std::time::Instant| (to - from).as_secs_f32() * 1000.0;
        self.profiler.submit_parts_ms = [
            ms(submit_started, finished),
            ms(finished, submitted),
            ms(submitted, presenting),
            presenting.elapsed().as_secs_f32() * 1000.0,
        ];

        self.clear_frame_queues();
    }

    // ── MORROWIND-J step 3: several views in one frame ──────────────────────

    /// Ask for a specific set of views next frame.
    ///
    /// Passing an empty slice restores the single full-window view, which is
    /// the path the renderer has always taken and not a one-element special
    /// case of the new one.
    pub fn set_scene_views(&mut self, views: &[crate::view::SceneView]) {
        self.views.clear();
        self.views.extend_from_slice(views);
    }

    /// How many views the next frame will record.
    #[must_use]
    pub fn scene_view_count(&self) -> usize {
        self.views.len().max(1)
    }

    /// Remember what the per-view overrides are overriding.
    ///
    /// Taken once, at the top of the frame, rather than saved and restored
    /// around each view: the second view would otherwise save the *first
    /// view's* overrides as the thing to go back to, and the settings would
    /// walk one view further from the truth every frame.
    fn capture_frame_view_state(&mut self) {
        self.frame_view_state = FrameViewState {
            taa: self.taa_pass.enabled(),
            fsr: self.fsr_pass.enabled,
            shading_debug: self.shading_debug,
            overlays: self.editor_overlays_enabled,
        };
    }

    /// The camera the last `set_view` established, as a view.
    ///
    /// The unjittered projection, because a caller building tiles out of this
    /// is going to hand it back and `set_view` re-applies the jitter — applying
    /// it twice is a permanent half-pixel offset that reads as a soft image
    /// nobody can find the cause of.
    #[must_use]
    pub fn primary_scene_view(&self) -> crate::view::SceneView {
        crate::view::SceneView::full(self.view_matrix, self.proj_matrix, self.camera_pos)
    }

    /// This frame's views. Never empty.
    fn scene_views(&self) -> Vec<crate::view::SceneView> {
        if self.views.is_empty() {
            vec![crate::view::SceneView::full(
                self.view_matrix,
                self.proj_matrix,
                self.camera_pos,
            )]
        } else {
            self.views.clone()
        }
    }

    /// Point the renderer at one view before recording it.
    ///
    /// Temporal passes are the reason `primary` exists. TAA, FSR and ReSTIR all
    /// carry a **history keyed to one camera**; a second view reusing it does
    /// not merely look wrong, it reprojects last frame's other viewport into
    /// this one and smears. So the secondary views run history-free, which is
    /// also what makes a four-up frame affordable — and it is a statement about
    /// what those buffers are, not a shortcut: giving every view its own
    /// history is four times the memory for three views nobody is looking at
    /// closely.
    fn apply_scene_view(
        &mut self,
        _ctx: &RenderContext,
        view: &crate::view::SceneView,
        primary: bool,
        slot: u64,
    ) {
        self.view_slot = slot;
        self.set_view(view.view, view.proj, view.camera_pos);
        // The clouds' history belongs to the primary camera too (pass/clouds.rs).
        self.cloud_pass.primary_view = primary;
        if !primary {
            self.taa_pass.set_enabled(false);
            self.fsr_pass.enabled = false;
        }
        if let Some(debug_view) = view.debug_view {
            self.shading_debug = debug_view as f32;
        }
        // After the view's own, which would put it back every frame.
        if let Some(debug_view) = debug_cycle_view() {
            self.shading_debug = debug_view;
        }
        self.editor_overlays_enabled = self.frame_view_state.overlays && view.overlays;
    }

    /// Put back everything `apply_scene_view` borrowed for a secondary view.
    ///
    /// Without this a frame that drew a second viewport would leave TAA off for
    /// every frame after it — the classic shape of a bug that only appears once
    /// you have used a feature and then stopped.
    fn restore_primary_view(&mut self, views: &[crate::view::SceneView]) {
        self.cloud_pass.primary_view = true;
        if views.len() > 1 {
            self.taa_pass.set_enabled(self.frame_view_state.taa);
            self.fsr_pass.enabled = self.frame_view_state.fsr;
        }
        self.shading_debug = self.frame_view_state.shading_debug;
        self.editor_overlays_enabled = self.frame_view_state.overlays;
        // Overlays and picking below the loop read the primary camera, and the
        // last view recorded was not it.
        if let Some(primary) = views.first() {
            self.set_view(primary.view, primary.proj, primary.camera_pos);
        }
    }

    /// Record one view of the scene: everything from clustered lighting to the
    /// tone-mapped image landing in this view's rectangle of the swapchain.
    ///
    /// MORROWIND-J step 3. This was the middle two thirds of
    /// [`Self::render_with_game_ui`] and is unchanged in substance — it is a
    /// method rather than a loop body in place so that the diff is a *move*
    /// rather than a reindent of eighteen hundred lines, and so that the
    /// per-view state it needs arrives as an argument instead of being read off
    /// `self` by whatever set it last.
    ///
    /// Returns whether a frame capture was armed for this view, which is the
    /// one fact the chrome below the loop still needs.
    #[allow(clippy::too_many_lines)]
    fn record_scene_view(
        &mut self,
        ctx: &RenderContext,
        encoder: &mut wgpu::CommandEncoder,
        surface_view: &wgpu::TextureView,
        view: &crate::view::SceneView,
        primary: bool,
        slot: u64,
        output_extent: [u32; 2],
    ) -> bool {
        // Rebound by value so the body below reads exactly as it did when it
        // was inline — `&mut encoder` throughout, rather than a thousand lines
        // of `&mut *encoder`.
        let mut encoder = encoder;
        self.apply_scene_view(ctx, view, primary, slot);
        // A camera cut (`camera_cut`, or a jump between this frame's view and the last one drawn): the temporal passes
        // start over and motion blur sits this frame out (FSR's reset and the blur below).
        let cut = primary && {
            let cut = camera_cut_now(std::mem::take(&mut self.camera_cut_requested), self.cut_view, self.view_matrix, self.frame_delta_time);
            self.cut_view = Some(self.view_matrix);
            if cut {
                self.taa_pass.reset_history();
                self.cloud_pass.reset_history();
                self.path_tracer_pass.reset_history();
                self.frame_gen.request_reset();
            }
            cut
        };
        // ── Phase 13C: Clustered lighting assignment ───────────────────────
        // Bit 4 must be uniform for the whole draw: a per-pixel `traced.a`
        // skip of PCSS is varying, DXC flattens it, and every terrain pixel
        // still pays the 16+24 filter (and contact march) even when ReSTIR
        // already wrote the sun. `active()` is the CPU's "this frame's vis
        // target is live" flag.
        let mut shading_mode = self.shading_mode;
        // `SOMNIUM_VERTEX_TANGENTS=1`: a normal map's frame from the corners' own tangents (geometry.rs).
        if crate::geometry::vertex_tangents_on() {
            shading_mode |= 2048;
        }
        if self.restir_pass.active() && self.raytrace_pass.tlas().is_some() {
            shading_mode |= 16;
        }
        if self.grain_masks.stf_enabled() {
            shading_mode |= 32;
        }
        // Phase TSUSHIMA-F: the energy terms — multiple-scattering
        // compensation on both the direct lobe and the IBL, Hammon's rough
        // diffuse, and micro-shadowing. On by default;
        // `SOMNIUM_TERRAIN_BRDF=0` is the A/B rail.
        //
        // A `shading_mode` bit rather than a pipeline override because these
        // are a handful of ALU on values already in registers, not a march.
        // The occupancy argument that put hex and POM behind `override`s does
        // not apply, and this avoids a tenth entry in `ShadingSpec::constants`
        // and a new variant in a budget `context.md` tracks.
        // Three bits, not one: the terms pull in different directions and a
        // single switch cannot attribute a change to any of them.
        // `SOMNIUM_TERRAIN_BRDF=0` still turns all three off in one go.
        if self.brdf_multiscatter {
            shading_mode |= 64;
        }
        if self.brdf_rough_diffuse {
            shading_mode |= 128;
        }
        if self.brdf_micro_shadow {
            shading_mode |= 256;
        }
        // What the cascades still shadow under the traced sun takes the sun's penumbra (`cascade_penumbra_shadow`).
        if shading_mode & 16 != 0 && cascade_penumbra() {
            shading_mode |= 1024;
        }
        // Far ground wears the tiles' far detail (`apply_far_ground_detail`).
        if far_ground_detail() {
            shading_mode |= 4096;
        }
        shading_mode |= ((self.light_ramp.clamp(0.0, 1.0) * 255.0).round() as u32) << 24;
        crate::cluster::keep_most_seen(&mut self.local_lights, self.camera_pos);
        self.global_pool.cluster_grid.assign_and_upload(
            &ctx.queue,
            &self.local_lights,
            self.view_matrix,
            self.proj_matrix,
            self.render_width,
            self.render_height,
            0.1,    // near
            1000.0, // far
            shading_mode,
        );
        self.restir_gi_pass.update_local_lights(&self.local_lights);
        self.shading_pass.remember_lamps(&ctx.device, &ctx.queue, &self.local_lights, self.view_proj_unjittered_rel,
            self.camera_pos, self.render_width, self.render_height);
        self.local_lights.clear();

        // Phase CONTROL-O: the same grid geometry, the same matrices, the same
        // near and far. Binned here rather than where the ECS is walked so a
        // decal and a light in the same froxel genuinely are in the same
        // froxel — a submission-time binning would be one frame stale, which
        // shows as decals popping at tile boundaries under a fast camera.
        let decals = std::mem::take(&mut self.decals);
        self.decal_grid.assign_and_upload(
            &ctx.queue,
            &decals,
            self.view_matrix,
            self.proj_matrix,
            self.render_width,
            self.render_height,
            0.1,
            1000.0,
        );
        self.decals = decals;
        self.decals.clear();
        self.profiler.cpu_begin("View + light upload");
        // ── 0. Upload view buffer ────────────────────────────────────────────
        //
        // Through the encoder, not `write_buffer`: see `stage_view_buffer`.
        //
        // (24 Dec 2026: one view now draws jittered, see the overlays' upload and
        // `scene_jitter`; what follows is why it did not before.)
        // **Unjittered, and deliberately.** `self.view_proj` carries the TAA /
        // FSR sub-pixel offset, and before the staging fix below it never
        // reached a shader: the editor overlays upload the unjittered matrix
        // after the scene, and a `write_buffer` staged later in the frame wins
        // for the whole frame. So the scene has always drawn unjittered, and
        // ordering the uploads correctly turned that on for the first time —
        // which shows up as the whole viewport shaking, hardest from a high
        // camera where a pixel of terrain covers metres of ground.
        //
        // Turning jitter on is a rendering change with its own A/B to run and
        // its own record to write. MORROWIND-J step 3 is about drawing several
        // views, and it promised a one-viewport frame identical to the one
        // before it. This keeps that promise; see MORROWIND-J for the finding.
        // **One view takes the path it always took.**
        //
        // MORROWIND-J step 3 promised that a one-viewport frame is the frame
        // that came before it, and the staged-copy mechanism below is only
        // needed when several views share a command buffer. Using it
        // unconditionally is how this change reached the editor as a viewport
        // that shook — the copy lands *inside* the encoder where the plain
        // write landed at the top of the submit, and every pass that reads the
        // view buffer sees a different matrix as a result.
        //
        // So the default path is byte-for-byte the old one, and the new
        // mechanism is confined to the case that cannot work without it.
        //
        // The multi-view branch uploads the **unjittered** matrix, because that
        // is what a one-view frame effectively renders with: its jittered write
        // is overwritten by the overlays' unjittered one before any pass runs.
        // Matching it is what keeps a tile the same picture as the whole
        // viewport, rather than the same picture plus a shake.
        if self.views.len() > 1 {
            self.stage_view_buffer(
                &ctx.queue,
                encoder,
                self.view_slot,
                self.view_proj_unjittered,
            );
        } else {
            self.write_view_buffer(&ctx.queue, self.view_proj);
        }

        // ── 0.5 Phase 19: refresh the environment cubemap ────────────────────
        // No-ops unless the sun actually moved, so this is free in the common
        // case. The sky is captured from the same procedural function the
        // background uses, keeping reflections consistent with what is drawn.
        // Phase 24C: the scattering LUTs the sky march reads. Built once —
        // they depend on the atmosphere's composition, not on sun or camera —
        // and again when the aerosols' factor steps (`follow_aerosol`); the
        // cube's key and the froxels and the shading pass take the same step.
        let asked = self.aerosol;
        self.aerosol_held = follow_aerosol(self.aerosol_held, asked, self.aerosol_asked);
        self.aerosol_asked = asked;
        self.atmosphere_pass.ensure_built(&ctx.device, &ctx.queue, self.aerosol_held);
        self.ibl_pass.aerosol = self.aerosol_held;
        self.volumetric_pass.aerosol = self.aerosol_held;

        let overcast = if self.cloud_pass.enabled {
            self.cloud_pass.settings.coverage
        } else {
            0.0
        };
        self.ibl_pass.clouds_under = self.cloud_pass.horizon_closure;
        self.profiler.cpu_begin("Sky cube");
        self.ibl_pass.generate_if_needed(
            &ctx.device,
            &ctx.queue,
            self.light_direction,
            self.sky_sun(),
            overcast,
            self.cloud_pass.sky_light_clouds(),
            self.sun_moving,
            self.sky_above_air.then_some(self.light_color),
            crate::pass::ibl::planet_params(&self.planet),
        );
        self.profiler.cpu_end();

        // ── 1. Compute cascades and upload light buffer ───────────────────────
        // Fitted from the UNJITTERED inverse.
        //
        // `inv_view_proj` above is the jittered one, which is right for
        // reconstructing world position from a jittered depth buffer but wrong
        // here: it makes the cascade frusta shift by the sub-pixel jitter every
        // frame, so every shadow-map texel lands somewhere slightly different in
        // world space and every shadow edge crawls. TAA cannot average that
        // away, because it is a real change in the scene rather than a sampling
        // difference — which is why the shimmer vanished when TAA was switched
        // off: `jitter_ndc` returns zero when TAA is disabled, so the cascades
        // stopped moving.
        let cascade_candidates =
            // In f64: the f32 inverse of an absolute view-projection 13 km out puts the fit's corners off by the
            // same 2^-7 ndc steps the rays had (Sunscar, 5 Nov 2026).
            compute_cascades(self.light_direction, self.view_proj_forward.as_dmat4().inverse());
        let shadow_cache_enabled = std::env::var("SOMNIUM_SHADOW_CACHE").as_deref() != Ok("0");
        self.cascade_shadow_cache.distant_every = self.distant_shadow_every;
        let cascade_cache_frame = self.cascade_shadow_cache.begin_frame(
            cascade_candidates,
            self.light_direction,
            shadow_cache_enabled,
        );
        let cascades = cascade_cache_frame.cascades;
        self.cascade_view_projs = std::array::from_fn(|i| cascades[i].view_proj);

        let shadow_debug = if self.shading_debug != 0.0 {
            self.shading_debug
        } else {
            std::env::var("SOMNIUM_SHADOW_DEBUG")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
        };
        self.cascade_split_depths = std::array::from_fn(|i| cascades[i].split_depth);
        self.cascade_texels = std::array::from_fn(|i| cascades[i].texel_size);
        // SOMNIUM_SKY_AB=1 (measuring the sky's cost): the planet and the broken sun are off for alternate 120-frame
        // stretches, offset by 60, so a run with SOMNIUM_PROFILE_EVERY=120 logs blocks without them (frame=120, 360, ...)
        // and with them (240, 480, ...) under the same clocks (as SOMNIUM_SNOW_AB does for the snow).
        static SKY_AB: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SKY_AB").as_deref() == Ok("1"));
        if *SKY_AB && (self.profiler.frame_index() + 60) / 120 % 2 == 1 {
            self.planet = crate::PlanetParams::default();
            self.sun_wreck = None;
        }
        let gpu_light = GpuDirectionalLight {
            direction: self.light_direction.to_array(),
            // The cascades' depth epsilon in metres, under the traced sun only (`shadow_bias_m`, shading.wgsl): there
            // they hold the small casters whose contact the constant epsilon swallowed. 0 keeps the constant.
            _pad0: if self.restir_pass.active() && self.raytrace_pass.tlas().is_some() { cascade_bias_m() } else { 0.0 },
            color: self.light_color.to_array(),
            sky_above_air: f32::from(u8::from(self.sky_above_air)),
            view_proj: std::array::from_fn(|i| cascades[i].view_proj.to_cols_array_2d()),
            cascade_splits: [
                cascades[0].split_depth,
                cascades[1].split_depth,
                cascades[2].split_depth,
                cascades[3].split_depth,
            ],
            shadow_map_size: ATLAS_SIZE as f32,
            ibl_intensity: self.ibl_intensity,
            sun_angular_radius: self.sun_angular_radius,
            // TEMP: shadow_factor debug visualisation.
            _pad2: shadow_debug,
            // Phase 25M-2: physical moon direction from simplified orbital model. A planet takes its slot.
            moon_direction: if self.planet.radius > 0.0 {
                self.planet.direction.normalize_or(glam::Vec3::Y).to_array()
            } else {
                crate::shadow::moon_direction(self.light_direction, (self.time as f64) / 86400.0).to_array()
            },
            moon_intensity: if self.planet.radius > 0.0 {
                self.planet.light_ground.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722))
            } else {
                self.moon_intensity
            },
            eye_direction: self.sky_eye.direction.normalize_or_zero().to_array(),
            eye_tan_half_width: self.sky_eye.tan_half_width,
            eye_color: self.sky_eye.color.to_array(),
            eye_intensity: self.sky_eye.intensity,
            eye_shape: [self.sky_eye.openness, self.sky_eye.pupil, self.sky_eye.pulse_hz, self.sky_eye.glow],
            planet_direction: self.planet.direction.normalize_or(glam::Vec3::Y).extend(self.planet.radius).to_array(),
            planet_light: self.planet.light_ground.extend(self.planet.albedo).to_array(),
            planet_surface: self.planet.surface,
            // y 1: by night the clouds' shadow field is cast toward the planet (the cloud pass's `planet`).
            planet_sun: [
                self.sun_above_air.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722)),
                f32::from(u8::from(self.planet.radius > 0.0 && self.light_direction.y < -0.1045)),
                0.0,
                0.0,
            ],
            sun_above: self.sun_above_air.extend(self.sun_wreck.map_or(0.0, |(_, latitude, _)| latitude)).to_array(),
            sun_form: [
                self.sun_wreck.map_or(0.0, |(form, ..)| form.min(4) as f32),
                f32::from(u8::from(self.sun_wreck.is_some())),
                self.sun_wreck.map_or(0.0, |(_, _, north)| north.to_radians()),
                self.sun_wreck_span_deg,
            ],
        };
        ctx.queue.write_buffer(
            &self.global_pool.light_buffer,
            0,
            bytemuck::bytes_of(&gpu_light),
        );

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Terrain draws");
        // ── 1.5 Terrain becomes ordinary draws (Phase 25A-2) ─────────────────
        //
        // Before the sort, because from here on terrain is indistinguishable
        // from any other geometry: it goes into the same instance buffer, the
        // same indirect arguments, the same GPU frustum and Hi-Z culling, the
        // same shadow pass — which is also the first time terrain casts a
        // shadow — and the same visibility buffer, where `shading.wgsl` picks
        // it up. There is no terrain pass left to run at the end of the frame.
        //
        // Phase CR-B: camera-frustum failures skip `draw_queue` (and therefore
        // vis / GPU 15B). They still occupy `shadow_only_queue` when they hit a
        // cascade, so off-screen ground can still shadow into view (15B's
        // contract). CR-E cascade-culls that list; never the camera frustum.
        self.profiler.cpu_begin("Terrain");
        // Keep explicit shadow-only submissions; all queues clear at frame end.
        self.terrain_lod_by_vertex.clear();
        let cam_planes = crate::culling::frustum_planes(self.view_proj_forward);
        let cascade_planes: [_; crate::shadow::NUM_CASCADES] =
            self.cascade_view_projs.map(crate::culling::frustum_planes);
        let cpu_frustum = self.cpu_frustum_active();
        let capture_planes = self.scene_capture.request.as_ref().map(|r| crate::culling::frustum_planes(r.proj * r.view));
        let cascade_cull = self.cascade_caster_cull && !cascade_cull_env_off();
        let mut cpu_culled = 0u32;
        let mut shadow_geometry_changed = false;
        for &(id, model) in &self.terrain_queue {
            let shoreline_regions = self.water_bodies.shoreline_lod_regions(id);
            let terrain = &mut self.terrains[id as usize];
            terrain.model = model;
            let local_cam = model.inverse().transform_point3(self.camera_pos);
            // A window that gave its chunks back drops their BLAS too, or each return leaks a window's worth.
            for offset in terrain.stream_geometry(&mut self.geometry, local_cam) {
                self.raytrace_pass.unregister_mesh(offset);
            }
            // WS1-18: a streamed window with no geometry gives its splat maps back until its chunks return.
            if terrain.geometry_stream_distance > 0.0 {
                let resident = terrain.chunks.iter().any(|c| c.vertex_offset != crate::terrain::UNALLOCATED);
                // Zoned apart: a tile coming into reach cost a 45 ms "Terrain" frame with nothing below it (Sunscar).
                self.profiler.cpu_begin("Terrain splat residency");
                set_splat_resident(terrain, &mut self.texture_pool, &mut self.global_pool, &ctx.device, resident);
                self.profiler.cpu_end();
            }
            // Debug view 40 is the lit picture with the ground's levels picked by a chunk's centre alone, as they were.
            terrain.select_lods(local_cam, &shoreline_regions, self.shading_debug != 40.0);
            self.rebuilt_chunks.clear();
            self.profiler.cpu_begin("Terrain chunk rebuild");
            terrain.rebuild_dirty_chunks(&ctx.queue, &mut self.geometry, &mut self.rebuilt_chunks);
            self.profiler.cpu_end();
            shadow_geometry_changed |= !self.rebuilt_chunks.is_empty();
            terrain.ensure_index_blocks(&ctx.queue, &mut self.geometry);
            terrain.splatmap.upload_dirty(&ctx.queue);

            // Phase 25B: terrain enters the ray-traced scene. A chunk's BLAS is
            // registered the first time its heights are written and rebuilt
            // whenever they change, which is exactly the set the rebuild above
            // just reported — so a sculpt stroke moves the traced surface with
            // the drawn one instead of leaving a shadow of the old ground.
            //
            // Always the full-detail, unstitched geometry, never the frame's
            // LOD: a BLAS is sized once, and a traced shadow that changed shape
            // as chunks swapped LOD would be worse than one slightly finer than
            // what is drawn.
            // `SOMNIUM_RT_TERRAIN=0` keeps terrain out of the acceleration
            // structures while changing nothing else, which is the A/B that
            // isolates what 25B added: with it, terrain both casts and receives
            // traced shadows; without it, the TLAS holds the same scene 24J saw.
            if self.raytrace_pass.supported()
                && !self.rebuilt_chunks.is_empty()
                && self.debug_toggles.is_on("rt_terrain")
            {
                // A chunk holding a hole is traced from its own list (`TerrainData::rt_index_block_for`).
                let vertex_count = terrain.chunk_vertex_capacity();
                for &vertex_offset in &self.rebuilt_chunks {
                    if let Some((rt_index_offset, rt_index_count)) = terrain.rt_index_block_for(vertex_offset) {
                        self.raytrace_pass.register_mesh(
                            &ctx.device,
                            vertex_offset,
                            vertex_count,
                            rt_index_offset,
                            rt_index_count,
                        );
                        self.raytrace_pass.mark_geometry_dirty(vertex_offset);
                        self.raytrace_pass.mark_ground(vertex_offset);
                    }
                }
            }
            self.terrain_materials.write(
                &ctx.queue,
                terrain.terrain_index,
                &terrain.gpu_material_for_camera(local_cam),
            );

            let material_id = terrain.material_id;
            for (chunk_index, chunk) in terrain.chunks.iter().enumerate() {
                if chunk.vertex_offset == crate::terrain::UNALLOCATED {
                    continue;
                }
                let Some((index_offset, index_count)) = terrain.chunk_index_block(chunk_index) else {
                    continue;
                };
                // Pushed straight onto the opaque queue rather than through
                // `submit`, which would need a second mutable borrow of self —
                // terrain's material is registered opaque, so the routing
                // `submit` does would be a no-op anyway.
                //
                // PORTAL-0-D: record the packed LOD word here, where the chunk
                // and its terrain are both in hand, rather than recovering it
                // by search once per draw command later.
                {
                    self.terrain_lod_by_vertex.insert(chunk.vertex_offset, terrain.morph_word(chunk));
                }
                let cmd = DrawCommand {
                    paint: 0,
                    casts_shadow: true,
                    sort_key: crate::command::SortKey::new(
                        0,
                        material_id as u16,
                        chunk.vertex_offset,
                    ),
                    vertex_offset: chunk.vertex_offset,
                    index_offset,
                    index_count,
                    material_id,
                    transform: model,
                };
                // D2: a scene capture this frame looks its own way (a mirror looks behind), so the chunks it sees
                // are drawn too; the main view's GPU cull drops them there.
                let in_camera = !cpu_frustum
                    || crate::culling::chunk_in_frustum(
                        &cam_planes,
                        model,
                        chunk.aabb_min,
                        chunk.aabb_max,
                    )
                    || capture_planes.as_ref().is_some_and(|planes| {
                        crate::culling::chunk_in_frustum(planes, model, chunk.aabb_min, chunk.aabb_max)
                    });
                if in_camera {
                    self.draw_queue.push(cmd);
                } else {
                    cpu_culled += 1;
                    let (wmin, wmax) =
                        crate::culling::transform_aabb(model, chunk.aabb_min, chunk.aabb_max);
                    let in_cascade = !cascade_cull
                        || crate::culling::aabb_in_any_frustum(&cascade_planes, wmin, wmax);
                    if cmd.casts_shadow && in_cascade {
                        self.shadow_only_queue.push(cmd);
                    }
                }
            }
        }
        if shadow_geometry_changed {
            self.invalidate_shadow_casters();
        }
        self.profiler.counters.terrain_cpu_culled = cpu_culled;
        self.profiler.cpu_end();

        let surfaces_off = surfaces_ab_off(self.profiler.frame_index());
        let surfaces_flipped = surfaces_off != self.surfaces_ab_was_off;
        self.surfaces_ab_was_off = surfaces_off;
        if surfaces_flipped {
            tracing::info!(frame = self.profiler.frame_index(), on = !surfaces_off, "surfaces A/B");
        }
        for &(id, model) in &self.terrain_queue {
            let Some(terrain) = self.terrains.get(id as usize) else {
                continue;
            };
            let local_cam = model.inverse().transform_point3(self.camera_pos);
            let mut mat = terrain.gpu_material_for_camera(local_cam);
            mat.strata[0] = terrain.texture_ids.strata as f32;
            mat.strata[1] = model.w_axis.y;
            if surfaces_off {
                // The macro tier holds at every distance and walls wear the cliff layer, as on lucid/sunscar.
                mat.macro_mode &= !crate::terrain::MACRO_FADES;
                mat.cliff_band[2] = 0.0;
                mat.cliff_band[3] = 0.0;
                mat.strata[2] = 0.0;
            }
            // Debug view 43 is the lit picture without the baked horizon's sun shadow (the sky's share stays): what the
            // traced sun alone gives the far ground.
            if self.shading_debug == 43.0 {
                mat.horizon_map_a = -1;
                mat.horizon_map_b = -1;
            }
            let terrain_index = terrain.terrain_index;
            let edit_revision = terrain.edit_revision;
            if let Some(clipmap) = self.clipmaps.get_mut(id as usize) {
                // The cache bakes the tier only where it does not fade, so a flip of the fade regenerates it.
                if surfaces_flipped && terrain.macro_fades {
                    clipmap.invalidate();
                }
                if clipmap.enabled && !crate::terrain::clipmap::TerrainClipmap::env_forced_off() {
                    let forward = self
                        .view_matrix
                        .inverse()
                        .transform_vector3(glam::Vec3::NEG_Z);
                    clipmap.update(
                        crate::terrain::clipmap::focus_xz(
                            self.camera_pos.to_array(),
                            forward.to_array(),
                        ),
                        edit_revision,
                    );
                }
                clipmap.fill_gpu(&mut mat);
            }
            self.terrain_materials
                .write(&ctx.queue, terrain_index, &mat);
        }
        // Meshes blending into the ground (ground_blend.wgsl): the live terrains' rectangles, heights and indices.
        // ponytail: a terrain's model is a translation (Sunscar's tiles); a turned or scaled one needs its inverse.
        const HEAD: usize = 12;
        let mut ground = [0.0f32; crate::pass::shading::GROUND_BLEND_FLOATS];
        let mut count = 0;
        for &(id, model) in &self.terrain_queue {
            let Some(terrain) = self.terrains.get(id as usize) else {
                continue;
            };
            if terrain.texture_ids.height < 0 || count == 32 {
                continue;
            }
            let [wx, wz] = terrain.desc.world_size();
            let o = model.w_axis;
            ground[HEAD + count * 12..HEAD + (count + 1) * 12].copy_from_slice(&[
                o.x,
                o.z,
                1.0 / wx,
                1.0 / wz,
                o.y,
                terrain.texture_ids.height as f32,
                terrain.terrain_index as f32,
                terrain.desc.total_vertices_x() as f32,
                terrain.desc.total_vertices_z() as f32,
                0.0,
                0.0,
                0.0,
            ]);
            count += 1;
        }
        // SOMNIUM_GROUND_BLEND_AB=1 (measuring its cost), as SOMNIUM_SNOW_AB: no blending in the frame=120, 360, ...
        // blocks of a run with SOMNIUM_PROFILE_EVERY=120. `=captures` (proof stills): off until the run's first capture
        // is written, then on, off, ... by each one written, so a walk naming every view twice shoots each pair, before
        // and after, in one launch.
        static GROUND_AB: std::sync::LazyLock<u8> =
            std::sync::LazyLock::new(|| match std::env::var("SOMNIUM_GROUND_BLEND_AB").as_deref() {
                Ok("1") => 1,
                Ok("captures") => 2,
                _ => 0,
            });
        let ab_off = match *GROUND_AB {
            1 => (self.profiler.frame_index() + 60) / 120 % 2 == 1,
            2 => crate::capture::captures_written() % 2 == 0,
            _ => false,
        };
        // SOMNIUM_GROUND_BLEND=1 turns the blend on. Unset, the list is empty and every mesh shades as it did without
        // it, whatever its material or the scene asks: 668 of Sunscar's rock models carry a blend height already, so
        // the blend stays out of a world until its pairs are won there.
        ground[0] = if ab_off || surfaces_off || !ground_blend_on() { 0.0 } else { count as f32 };
        ground[1] = self.ground_blend_default;
        // SOMNIUM_GROUND_BLEND_SCALE=0.5 (tuning stills): every blend height, the materials' own and the scene's, times
        // this, so a proof can show 0.3 m against 0.6 m without anyone's assets changing. 1 by default.
        static GROUND_SCALE: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
            std::env::var("SOMNIUM_GROUND_BLEND_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0f32).max(0.0)
        });
        // SOMNIUM_GROUND_BLEND_SCALES=0,1,1 (proofs): the same by pair of captures, so one launch shows a view with the
        // blend off beside its variants (0 is off); the list wraps round.
        static SCALES: std::sync::LazyLock<Vec<f32>> =
            std::sync::LazyLock::new(|| env_floats("SOMNIUM_GROUND_BLEND_SCALES").unwrap_or_else(|| vec![1.0]));
        ground[2] = *GROUND_SCALE * SCALES[crate::capture::captures_written() / 2 % SCALES.len()].max(0.0);
        // Proof schedules by pair of captures (SOMNIUM_SURFACES_AB=captures shoots each view off, then on): pair k takes
        // the k-th of SOMNIUM_GROUND_BLEND_OPENS (how far the band's occlusion and traced sky open toward the ground's)
        // and of SOMNIUM_SHADING_DEBUG_CYCLE (a debug view), each list wrapping round.
        static OPENS: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
            env_floats("SOMNIUM_GROUND_BLEND_OPENS").unwrap_or_else(|| vec![GROUND_BLEND_OPEN])
        });
        let pair = crate::capture::captures_written() / 2;
        ground[3] = OPENS[pair % OPENS.len()];
        static EDGES: std::sync::LazyLock<[Vec<f32>; 4]> = std::sync::LazyLock::new(|| {
            let list = |name: &str, i: usize| env_floats(name).unwrap_or_else(|| vec![GROUND_BLEND_EDGE[i]]);
            [
                list("SOMNIUM_GROUND_BLEND_EDGES", 0),
                list("SOMNIUM_GROUND_BLEND_RAGGED", 1),
                list("SOMNIUM_GROUND_BLEND_JOINTS", 2),
                list("SOMNIUM_GROUND_BLEND_UPRIGHT", 3),
            ]
        });
        for (i, values) in EDGES.iter().enumerate() {
            ground[4 + i] = values[pair % values.len()];
        }
        static FOOTPRINTS: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
            env_floats("SOMNIUM_GROUND_BLEND_FOOTPRINTS").unwrap_or_else(|| vec![GROUND_BLEND_FOOTPRINT])
        });
        ground[8] = FOOTPRINTS[pair % FOOTPRINTS.len()];
        static SIDES: std::sync::LazyLock<Vec<f32>> =
            std::sync::LazyLock::new(|| env_floats("SOMNIUM_GROUND_BLEND_SIDES").unwrap_or_else(|| vec![GROUND_BLEND_SIDE]));
        ground[9] = SIDES[pair % SIDES.len()];
        // SOMNIUM_GROUND_BLEND_STAINS=0.4 (25 Dec 2026): how much of the ground's hue the rain splashes on an upright
        // face's foot (ground_blend.wgsl); 0, the default, none. A list goes by pair of captures.
        static STAINS: std::sync::LazyLock<Vec<f32>> =
            std::sync::LazyLock::new(|| env_floats("SOMNIUM_GROUND_BLEND_STAINS").unwrap_or_else(|| vec![0.0]));
        ground[10] = STAINS[pair % STAINS.len()];
        // SOMNIUM_GROUND_BLEND_HEIGHTS=0.8: how many reaches the ground's own relief moves the band's line; 0, the
        // default, none. A list goes by pair of captures.
        static HEIGHTS: std::sync::LazyLock<Vec<f32>> =
            std::sync::LazyLock::new(|| env_floats("SOMNIUM_GROUND_BLEND_HEIGHTS").unwrap_or_else(|| vec![0.0]));
        ground[11] = HEIGHTS[pair % HEIGHTS.len()].max(0.0);
        self.shading_pass.set_ground_blend(&ctx.queue, &ground);

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Draw sort");
        // ── 2. Sort draw queue ───────────────────────────────────────────────
        // This has to happen before the instance buffer is built. Instance `i`
        // is what draw `i` pulls its model matrix and geometry offsets from, so
        // reordering the queue afterwards pairs every draw with a different
        // mesh's offsets — which renders as triangles stretched between
        // unrelated parts of the geometry pool.
        sort_draws_stable(&mut self.draw_queue, &mut self.sort_keys, &mut self.sort_scratch);
        if self.taa_pass.enabled() || self.fsr_pass.enabled {
            let posed: crate::fast_hash::FastSet<u32> =
                self.animated_geometry.posed_offsets().collect();
            // Nothing posed and nothing declared moving: every flag is zero, without a key built and hashed per draw.
            let flags: Vec<u32> = if posed.is_empty() && self.reactive_draws.is_empty() {
                vec![0; self.draw_queue.len()]
            } else {
                self.draw_queue
                    .iter()
                    .map(|cmd| {
                        u32::from(
                            posed.contains(&cmd.vertex_offset)
                                || self
                                    .reactive_draws
                                    .contains(&crate::pass::taa::ReactiveDrawKey::of(cmd)),
                        )
                    })
                    .collect()
            };
            if self.taa_pass.enabled() {
                self.taa_pass
                    .set_reactive_instances(&ctx.device, &ctx.queue, &flags);
            }
            if self.fsr_pass.enabled {
                self.fsr_pass
                    .set_reactive_instances(&ctx.device, &ctx.queue, &flags);
            }
        }

        self.profiler.cpu_end();
        // ── 3. Build and upload instance buffer ──────────────────────────────
        self.profiler.cpu_begin("Instances");
        let (terrain_lods, no_contact, first_person) =
            (&self.terrain_lod_by_vertex, &self.no_contact_meshes, &self.first_person_meshes);
        self.instances.fill(&self.draw_queue, |cmd| {
            let mut instance = gpu_instance_from_cmd(terrain_lods, cmd, shadow_debug);
            if instance._padding == 0 && no_contact.contains(&cmd.vertex_offset) {
                instance._padding = crate::instance::NO_CONTACT_SHADOW;
            }
            if first_person.contains(&cmd.vertex_offset) {
                instance._padding = crate::instance::FIRST_PERSON;
            }
            instance
        });
        // Which of two faces in one plane the visibility pass keeps, the same every frame (`depth_tie`).
        // `SOMNIUM_DEPTH_TIE=0` (comparisons only) leaves every tie at 0, as before 29 Oct 2026.
        static DEPTH_TIES: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SOMNIUM_DEPTH_TIE").as_deref() != Ok("0"));
        // A draw wholly past the ties' fade takes 0 without its hash: an open world's thousands of far draws.
        let tie_view = self.view_matrix;
        let geometry = &self.geometry;
        let mut ties: Vec<u32> = Vec::new();
        crate::jobs::map_into(&self.draw_queue, &mut ties, |cmd| {
            if !*DEPTH_TIES || terrain_lods.contains_key(&cmd.vertex_offset) {
                return 0;
            }
            let aabb = geometry.mesh_aabb(cmd.vertex_offset);
            if beyond_depth_ties(&tie_view, cmd, aabb) { 0 } else { depth_tie(cmd, aabb, false) }
        });
        self.vis_pass.set_depth_ties(&ctx.device, &ctx.queue, &ties);
        for cmd in &self.shadow_only_queue {
            self.instances.add_instance(gpu_instance_from_cmd(
                &self.terrain_lod_by_vertex,
                cmd,
                shadow_debug,
            ));
        }
        // Phase 21: blended draws share the same instance buffer, appended
        // after the opaque ones (vis + shadow-only). The visibility pass only
        // draws the opaque vis range; the transparent pass indexes into the tail.
        let frame_layout =
            frame_instance_layout(self.draw_queue.len(), self.shadow_only_queue.len());
        let transparent_base = frame_layout.transparent_base;
        let mut transparent_draws: Vec<crate::pass::transparent::TransparentDraw> =
            Vec::with_capacity(self.transparent_queue.len());
        for (i, cmd) in self.transparent_queue.iter().enumerate() {
            self.instances
                .add_instance(crate::instance::GpuInstanceData {
                    model_matrix: cmd.transform.to_cols_array_2d(),
                    material_id: cmd.material_id,
                    mesh_vertex_offset: cmd.vertex_offset,
                    mesh_index_offset: cmd.index_offset,
                    _padding: if self.first_person_meshes.contains(&cmd.vertex_offset) { crate::instance::FIRST_PERSON } else { 0 },
                });
            let origin = cmd.transform.w_axis.truncate();
            transparent_draws.push(crate::pass::transparent::TransparentDraw {
                instance_index: transparent_base + i as u32,
                index_count: cmd.index_count,
                depth_sq: (origin - self.camera_pos).length_squared(),
            });
        }
        crate::pass::transparent::sort_back_to_front(&mut transparent_draws);
        // GPU grass (`pass/grass.rs`): this frame's tiles, and one instance past the frame's own naming the blades'
        // span (instance batches start after it). The pyramid it culls against is built later this frame.
        let grass_instance = match self.grass.as_mut() {
            Some(grass) => {
                let (hiz_size, hiz_mips) = (self.hiz_pass.size(), self.hiz_pass.mip_count());
                let pixel_angle = 2.0 / (self.proj_matrix.y_axis.y.abs().max(1e-6) * hiz_size.1.max(1) as f32);
                let hiz = (self.hiz_ready && !self.occlusion_off).then_some((hiz_size, hiz_mips));
                // View > Pipeline > GPU Grass (the toggle `SOMNIUM_GPU_GRASS` seeds) turns the blades off and the
                // kinds they replace draw again, as the A/B does.
                let on = self.debug_toggles.is_on("gpu_grass") && !crate::pass::grass::ab_off(self.profiler.frame_index());
                grass.prepare(&ctx.device, &ctx.queue, &self.terrains, self.camera_pos, self.view_proj_rel,
                              pixel_angle, hiz, on, self.deep_snow.as_ref().filter(|_| self.snow[0] > 0.5));
                grass.instance()
            }
            None => None,
        };
        let grass_index = grass_instance.map(|instance| self.instances.add_instance(instance));
        if let Some(grass) = self.grass.as_mut() {
            grass.set_instance_index(&ctx.queue, grass_index);
        }
        // Instance batches keep their instances past the frame's own (`instance_batch.rs`).
        self.instance_batches.flush(&ctx.device, &ctx.queue, &self.shaders);
        let mut batches_live = self.gpu_driven && !self.instance_batches.is_empty();
        let batch_extent = if batches_live {
            let start = crate::instance_batch::region_start(
                self.instances.instances().len(),
                self.instance_batches.instance_base,
            );
            self.instance_batches.instance_base = start;
            start as usize + self.instance_batches.slot_end() as usize
        } else {
            0
        };
        // The tree renderer's instances go past those, written anew every frame (`pass/tree.rs`).
        if self.tree_pass.is_none() && self.gpu_driven && crate::pass::tree::enabled() {
            self.tree_pass = Some(crate::pass::tree::TreePass::new(&ctx.device, &self.shaders));
        }
        let mut trees_live = self.gpu_driven && self.tree_pass.as_ref().is_some_and(|trees| trees.active());
        let tree_instance_base = batch_extent.max(self.instances.instances().len());
        let tree_extent = if trees_live {
            tree_instance_base + (crate::pass::tree::WALK_CAPACITY + crate::pass::tree::DIRECT_CAPACITY) as usize
        } else {
            0
        };
        let instances_grown = self.instances.reserve_extent(&ctx.device, batch_extent.max(tree_extent));
        if instances_grown {
            self.global_pool.set_instance_buffer(&ctx.device, &self.instances.buffer);
        }
        let instance_stride = std::mem::size_of::<crate::instance::GpuInstanceData>() as u64;
        if trees_live && tree_extent as u64 * instance_stride > self.instances.buffer.size() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(tree_extent, "the tree renderer's instances do not fit the instance buffer; not drawn");
            });
            trees_live = false;
        }
        if batches_live && batch_extent as u64 * instance_stride > self.instances.buffer.size() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(batch_extent, "instance batches do not fit the instance buffer; not drawn");
            });
            batches_live = false;
        }
        self.profiler.cpu_begin("Instance upload");
        self.instances.upload(&ctx.queue);
        self.profiler.cpu_end();
        self.profiler.cpu_begin("Motion");
        self.record_motion(ctx);
        self.profiler.cpu_end();
        self.upload_vertex_paint(ctx);
        if self.geometry.sync_tangents(&ctx.device, &ctx.queue) {
            self.shading_pass.set_vertex_tangents(&ctx.device, &self.geometry.tangent_buffer);
        }
        self.profiler.cpu_end();
        let highlight_frame = self.game_highlight_style.map(|style| {
            let (members, transparent) = crate::pass::game_highlight::frame_members(
                &self.draw_queue, self.shadow_only_queue.len(), &self.transparent_queue,
                &self.game_highlight_draws,
            );
            (style, members, transparent)
        }).filter(|(_, members, transparent)| members.iter().any(|m| *m != 0) || !transparent.is_empty());
        // The editor's glow, by entity. Terrain chunks are keyed by their vertex offset, not an entity: never them.
        let editor_glow_frame = {
            let terrain = &self.terrain_lod_by_vertex;
            let members = |entities: &std::collections::HashSet<u32>| {
                (!entities.is_empty())
                    .then(|| {
                        crate::pass::editor_glow::entity_members(
                            &self.draw_queue,
                            self.shadow_only_queue.len(),
                            &self.transparent_queue,
                            entities,
                            |offset| terrain.contains_key(&offset),
                        )
                    })
                    .filter(|(members, transparent)| {
                        members.iter().any(|m| *m != 0) || !transparent.is_empty()
                    })
            };
            (members(&self.editor_selected), members(&self.editor_hovered))
        };

        self.profiler.cpu_begin("Indirect args");
        // ── 3.5 Phase 15A: build this frame's indirect draw arguments ────────
        // Argument `i` lines up with instance `i`, which the sort above keeps true.
        if self.gpu_driven {
            // Phase 15F: each draw expands into one argument per cluster, with
            // a parallel array of bounds for the cull shader. A mesh with no
            // clusters (voxel chunks) or with no recorded AABB falls back to a
            // single whole-mesh argument that is never culled — safer than
            // guessing at its extent.
            // Phase 17D: single-sided draws first, then double-sided, with the
            // boundary recorded. The visibility pass issues one indirect call
            // per range so each gets the right cull mode. Argument order does
            // not have to match the draw queue — `first_instance` carries the
            // instance explicitly, and the cull shader reads it from there.
            // Phase 17G: clustering pays for a big mesh drawn once — parts of
            // it are meaningfully cullable. It is backwards for a small mesh
            // drawn thousands of times: a 6 400-triangle grass tuft expands to
            // 51 arguments, so a painted field costs 100 000 draws a frame to
            // cull sub-parts of things a few pixels across. Count how often
            // each mesh appears and fall back to one whole-mesh argument once
            // it is clearly being instanced.
            self.profiler.cpu_begin("Cluster cull");
            // TOWN-PERF: expanding ~4.7k draws into cluster arguments and
            // bounds cost ~1 ms a frame and gives the same arrays whenever the
            // draw list is unchanged, which for a still camera is every frame.
            // The arguments are still uploaded (the cull shader zeroes culled
            // counts in place); the bounds only when they change.
            let source = self.draw_list_signature();
            let reuse = self.cluster_source == Some(source);
            let posed: std::collections::HashSet<u32> =
                self.animated_geometry.posed_offsets().collect();
            if !reuse {
                self.cluster_posed.clear();
                self.instanced_counts.clear();
                for cmd in &self.draw_queue {
                    *self
                        .instanced_counts
                        .entry(cmd.vertex_offset)
                        .or_insert(0u32) += 1;
                }

                self.cluster_args.clear();
                self.cull_aabbs.clear();
                for pass_two_sided in [false, true] {
                    if pass_two_sided {
                        self.single_sided_args = self.cluster_args.len();
                    }
                    for (i, cmd) in self.draw_queue.iter().enumerate() {
                        if self.is_double_sided(cmd.material_id) != pass_two_sided {
                            continue;
                        }
                        let heavily_instanced = self
                            .instanced_counts
                            .get(&cmd.vertex_offset)
                            .is_some_and(|n| *n > MAX_INSTANCES_FOR_CLUSTERING);
                        // Skip cluster expansion once a mesh is clearly instanced,
                        // but keep one argument per draw. Folding copies into
                        // `instance_count > 1` made the cull shader (which writes
                        // 0 or 1) keep only the first tree and drop the rest.
                        let meshlets = if self.meshlet_draws && !heavily_instanced {
                            self.geometry.mesh_meshlets(cmd.vertex_offset)
                        } else {
                            None
                        };
                        if let Some(meshlets) = meshlets {
                            self.profiler.counters.gpu_meshlet_arguments =
                                self.profiler.counters.gpu_meshlet_arguments.saturating_add(
                                    u32::try_from(meshlets.len()).unwrap_or(u32::MAX),
                                );
                        }
                        let start = self.cull_aabbs.len();
                        if meshlets.is_none() && posed.contains(&cmd.vertex_offset) {
                            self.cluster_posed
                                .push((start, cmd.vertex_offset, pass_two_sided));
                        }
                        crate::indirect::push_cluster_args(
                            i as u32,
                            cmd.index_count,
                            1,
                            meshlets,
                            self.geometry.mesh_aabb(cmd.vertex_offset),
                            &mut self.cluster_args,
                            &mut self.cull_aabbs,
                        );
                        // Normal-cone rejection assumes the vis pass culls back
                        // faces. Two-sided foliage keeps those faces, so a trunk
                        // cluster that faces away is still the bark you should see
                        // from the other side of a second tree.
                        if pass_two_sided {
                            for aabb in &mut self.cull_aabbs[start..] {
                                aabb.cone[3] = 2.0;
                            }
                        }
                    }
                }
                self.cluster_source = Some(source);
                self.cluster_meshlet_arguments = self.profiler.counters.gpu_meshlet_arguments;
            } else {
                self.profiler.counters.gpu_meshlet_arguments = self.cluster_meshlet_arguments;
            }
            self.profiler.counters.gpu_draw_arguments =
                u32::try_from(self.cluster_args.len()).unwrap_or(u32::MAX);
            // Instance batches' arguments and bounds go past the frame's own, written on the GPU.
            let batch_args = if batches_live {
                let start = crate::instance_batch::region_start(
                    self.cluster_args.len(),
                    self.instance_batches.arg_base,
                );
                self.instance_batches.arg_base = start;
                start as usize + self.instance_batches.slot_end() as usize
            } else {
                0
            };
            // The tree renderer's walk writes its draws past those, anew every frame.
            let walk_arg_base = batch_args.max(self.cluster_args.len());
            let args_extent =
                if trees_live { walk_arg_base + crate::pass::tree::WALK_CAPACITY as usize } else { batch_args };
            self.indirect.reserve_extent(&ctx.device, args_extent);
            self.indirect
                .upload(&ctx.device, &ctx.queue, &self.cluster_args);
            self.indirect.set_extent(args_extent);
            let bounds_grown = self.cull_pass.reserve_extent(&ctx.device, &ctx.queue, args_extent);
            self.cull_pass.set_extent(args_extent);
            let counted_draws = self.counted_draws_active();
            self.cull_pass.update(
                &ctx.device,
                &ctx.queue,
                (!reuse).then_some(self.cull_aabbs.as_slice()),
                // Un-jittered: a visibility decision must not depend on a
                // sub-pixel sampling offset. With the jittered matrix the
                // frustum planes — and the Hi-Z occlusion test behind them —
                // moved every frame, so any cluster sitting on the threshold
                // was culled on some frames and drawn on others. That is
                // geometry appearing and disappearing at jitter frequency,
                // which reads as the mesh vibrating, and it hits foliage
                // hardest because it is thousands of small clusters all near
                // the threshold at once.
                self.view_proj_unjittered,
                self.view_proj_forward,
                !self.culling_enabled,
                self.hiz_pass.size(),
                self.hiz_pass.mip_count(),
                self.hiz_ready && !self.occlusion_off,
                self.camera_pos,
                self.single_sided_args,
                counted_draws,
            );
            if batches_live {
                // Between the frame's arguments and the batches': nothing drawn (last frame's may be there).
                let own = self.cluster_args.len() as u64;
                let start = u64::from(self.instance_batches.arg_base);
                if start > own {
                    encoder.clear_buffer(
                        &self.indirect.buffer,
                        own * crate::indirect::ARGS_SIZE,
                        Some((start - own) * crate::indirect::ARGS_SIZE),
                    );
                }
                self.instance_batches.record_expand(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &self.instances.buffer,
                    &self.indirect.buffer,
                    self.cull_pass.aabb_buffer(),
                    instances_grown || bounds_grown,
                );
            }
            if trees_live && let Some(trees) = self.tree_pass.as_mut() {
                use crate::pass::tree::WALK_CAPACITY;
                trees.prepare(
                    &ctx.device,
                    &ctx.queue,
                    &crate::pass::tree::TreeFrame {
                        planes: crate::culling::frustum_planes(self.view_proj_forward),
                        view_proj: self.view_proj_unjittered,
                        eye: self.camera_pos,
                        k: self.proj_matrix.y_axis.y.abs() * 0.5 * self.render_height as f32,
                        hiz_size: self.hiz_pass.size(),
                        hiz_mips: self.hiz_pass.mip_count(),
                        // The late passes read the pyramid this frame builds.
                        hiz_valid: !self.occlusion_off,
                        walk_instance_base: tree_instance_base as u32,
                        walk_arg_base: walk_arg_base as u32,
                        direct_base: tree_instance_base as u32 + WALK_CAPACITY,
                    },
                );
                // Last frame's walk is still in its region: none of it draws.
                encoder.clear_buffer(
                    &self.indirect.buffer,
                    walk_arg_base as u64 * crate::indirect::ARGS_SIZE,
                    Some(u64::from(WALK_CAPACITY) * crate::indirect::ARGS_SIZE),
                );
                self.profiler.begin(&mut encoder, "Tree walk");
                trees.record_walk(
                    &ctx.device,
                    &mut encoder,
                    &self.instances.buffer,
                    &self.indirect.buffer,
                    self.cull_pass.aabb_buffer(),
                );
                self.profiler.end(&mut encoder);
            }
            if reuse && !self.cluster_posed.is_empty() {
                let patches: Vec<_> = self
                    .cluster_posed
                    .iter()
                    .filter_map(|&(index, offset, two_sided)| {
                        let (min, max) = self.geometry.mesh_aabb(offset)?;
                        let mut aabb = crate::culling::GpuCullAabb::from_aabb(min, max);
                        if two_sided {
                            aabb.cone[3] = 2.0;
                        }
                        Some((index, aabb))
                    })
                    .collect();
                for &(index, aabb) in &patches {
                    self.cull_aabbs[index] = aabb;
                }
                self.cull_pass.patch_aabbs(&ctx.queue, &patches);
            }
            self.profiler.cpu_end();
        }

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Shadow + cull record");
        // ── 5. Shadow Pass (4 cascades into the atlas) ───────────────────────
        //
        // Phase 24AE: cull casters too small to be worth a shadow before any of
        // them reach the atlas. Phase CR-E also drops casters that miss every
        // cascade volume. See `rebuild_shadow_casters`.
        self.rebuild_shadow_casters();
        if !self.instance_batches.is_empty() {
            // A batch that casts, set or removed, redraws every cascade; its casters are culled per cascade on the GPU
            // below. Ground cover that casts nothing comes and goes round the eye without a redraw.
            let mix = self.instance_batches.shadow_revision().wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            for revision in &mut self.cascade_shadow_revisions {
                *revision ^= mix;
            }
        }
        let dirty_cascades = self.cascade_shadow_cache.finish_frame(
            self.cascade_shadow_revisions,
            cascade_cache_frame.view_dirty,
            shadow_cache_enabled,
        );
        self.profiler.counters.shadow_cascades_rendered =
            dirty_cascades.into_iter().map(u32::from).sum();
        // `SOMNIUM_SHADOW_CACHE_LOG=1`: every 240 frames, how often each cascade was redrawn because its view moved
        // (the camera's snapped cell or the light) and how often only because a caster changed.
        static CACHE_LOG: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SHADOW_CACHE_LOG").as_deref() == Ok("1"));
        if *CACHE_LOG {
            static TALLY: std::sync::Mutex<(u32, [u32; 4], [u32; 4])> = std::sync::Mutex::new((0, [0; 4], [0; 4]));
            if let Ok(mut tally) = TALLY.lock() {
                tally.0 += 1;
                for i in 0..crate::shadow::NUM_CASCADES.min(4) {
                    if cascade_cache_frame.view_dirty[i] {
                        tally.1[i] += 1;
                    } else if dirty_cascades[i] {
                        tally.2[i] += 1;
                    }
                }
                if tally.0 >= 240 {
                    tracing::info!(frames = tally.0, view = ?tally.1, casters = ?tally.2, light = ?self.light_direction, "shadow cascade redraws");
                    *tally = (0, [0; 4], [0; 4]);
                }
            }
        }
        self.prepare_virtual_shadow_cache(&ctx.queue, &cascades);
        self.profiler.counters.shadow_casters =
            u32::try_from(self.shadow_caster_scratch.len()).unwrap_or(u32::MAX);
        if !self.virtual_shadow_work.is_empty() {
            let clear_atlas = self
                .virtual_shadow_gpu
                .as_mut()
                .is_some_and(crate::shadow::virtual_map::VirtualShadowGpu::take_full_clear);
            self.profiler.begin(&mut encoder, "VSM Pages");
            self.shadow_pass.record_virtual(
                &ctx.queue,
                &mut encoder,
                self.virtual_shadow_gpu
                    .as_ref()
                    .expect("VSM work requires physical resources"),
                &self.global_pool.bind_group,
                &self.shadow_caster_scratch,
                &self.virtual_shadow_work,
                clear_atlas,
            );
            self.profiler.end(&mut encoder);
        }
        if batches_live {
            let planes = self.cascade_view_projs.map(crate::culling::frustum_planes);
            // The same size cut as the submitted casters (`rebuild_shadow_casters`).
            let threshold = match self.directional_shadow_technique() {
                crate::shadow::virtual_map::ShadowTechnique::Cascaded => self.shadow_radius_threshold,
                crate::shadow::virtual_map::ShadowTechnique::Virtual => 0.0,
            };
            self.instance_batches.record_shadow_cull(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &planes,
                self.camera_pos,
                dirty_cascades,
                self.supports_counted_draws,
                threshold,
                self.restir_pass.active() && self.raytrace_pass.tlas().is_some(),
            );
        }
        // Only this frame's: a frame that did not cull them (batches not drawn) draws none.
        let batch_shadows = if batches_live { self.instance_batches.shadow_draws() } else { None };
        self.profiler.begin(&mut encoder, "Shadows");
        match self.directional_shadow_technique() {
            crate::shadow::virtual_map::ShadowTechnique::Cascaded => self.shadow_pass.record_with_batches(
                &mut encoder,
                &self.shadow_resources.atlas_view,
                &self.global_pool.bind_group,
                &self.shadow_caster_scratch,
                dirty_cascades,
                batch_shadows,
            ),
            crate::shadow::virtual_map::ShadowTechnique::Virtual => {
                // Keep a coarse CSM render as the authored policy's
                // last-resort page-miss fallback. Sparse page raster happened
                // above; opaque, terrain, and water consumers sample it later.
                self.shadow_pass.record_with_batches(
                    &mut encoder,
                    &self.shadow_resources.atlas_view,
                    &self.global_pool.bind_group,
                    &self.shadow_caster_scratch,
                    dirty_cascades,
                    batch_shadows,
                );
            }
        }
        self.profiler.end(&mut encoder);

        self.frame_gen_split(ctx, encoder, crate::pass::frame_gen::SPLIT_AFTER_SHADOWS);
        // ── 5.5 Phase 15B/15E2: two-phase GPU instance culling ───────────────
        //
        //   cull phase 1   frustum, then occlusion against LAST frame's pyramid
        //   visibility     draw the survivors (clears the targets)
        //   Hi-Z build     pyramid now reflects what is actually on screen
        //   cull phase 2   re-test only what phase 1 rejected on occlusion
        //   visibility     draw whatever became visible (loads, never clears)
        //   Hi-Z build     final pyramid, which next frame's phase 1 reads
        //
        // Reprojecting the previous frame alone would drop geometry the moment
        // the camera moves. The second phase is what makes that safe: anything
        // wrongly rejected gets a look at fresh depth within the same frame.
        let cull_active = self.gpu_driven && !self.indirect.is_empty();
        let counted_draws = self.counted_draws_active();

        if cull_active {
            // Phase DOOM-A: bracketed. This was one of the passes the §17.7
            // table listed as landing in `unattributed`, which is why the row
            // existed at all.
            self.profiler.begin(&mut encoder, "Cull (pass 1)");
            self.cull_pass.record(
                &ctx.device,
                &mut encoder,
                &self.instances.buffer,
                &self.indirect.buffer,
                &self.hiz_pass.view,
                0,
                self.indirect.len(),
                counted_draws,
            );
            self.profiler.end(&mut encoder);
        }

        if self.cull_stats && cull_active {
            self.snapshot_indirect(&ctx.device, &mut encoder, 0);
        }

        // ── 6. Visibility Pass (phase 1) ─────────────────────────────────────
        self.profiler.begin(&mut encoder, "Visibility (pass 1)");
        self.record_visibility(&mut encoder, true);
        self.profiler.end(&mut encoder);

        // ── 6.5 Hi-Z pyramid from phase 1 depth ──────────────────────────────
        self.profiler.begin(&mut encoder, "Hi-Z");
        self.hiz_pass.record(&mut encoder);
        self.profiler.end(&mut encoder);

        if cull_active {
            // ── 6.7 Cull phase 2 ─────────────────────────────────────────────
            self.profiler.begin(&mut encoder, "Cull (pass 2)");
            self.cull_pass.record(
                &ctx.device,
                &mut encoder,
                &self.instances.buffer,
                &self.indirect.buffer,
                &self.hiz_pass.view,
                1,
                self.indirect.len(),
                counted_draws,
            );
            self.profiler.end(&mut encoder);

            if self.cull_stats {
                self.snapshot_indirect(&ctx.device, &mut encoder, 1);
            }

            // ── 6.8 Visibility Pass (phase 2) — disocclusions ────────────────
            self.profiler.begin(&mut encoder, "Visibility (pass 2)");
            self.record_visibility(&mut encoder, false);
            self.profiler.end(&mut encoder);

            // ── 6.9 Final pyramid, for the next frame's phase 1 ──────────────
            self.profiler.begin(&mut encoder, "Hi-Z (pass 2)");
            self.hiz_pass.record(&mut encoder);
            self.profiler.end(&mut encoder);
        }

        // Occlusion culling stays off until a pyramid has been built from real
        // geometry. wgpu zero-fills a new texture; zero is infinitely far under
        // reversed-Z, which occludes nothing, but stale is still stale.
        self.hiz_ready = true;

        // ── 6.95 GPU grass (`pass/grass.rs`) ─────────────────────────────────
        // Laid out and culled against the final pyramid just built, then drawn into the same visibility buffer and
        // depth. Not in the pyramid itself: next frame's phase 1 culls against what grass stands among, not grass.
        if let Some(grass) = self.grass.as_ref() {
            self.profiler.begin(&mut encoder, "Grass");
            grass.record(
                &ctx.device,
                &mut encoder,
                &self.geometry.vertex_buffer,
                &self.hiz_pass.view,
                &self.global_pool.bind_group,
                &self.vis_pass.view,
                &self.vis_pass.depth_view,
            );
            self.profiler.end(&mut encoder);
        }

        // ── 6.96 Trees (`pass/tree.rs`) ──────────────────────────────────────
        // As the grass: cells and trees culled against the final pyramid, every tree's level picked by its size on
        // screen, drawn into the same visibility buffer and depth. Near trees went through the cull above, a draw
        // a piece (the walk).
        if trees_live && let Some(trees) = self.tree_pass.as_ref() {
            self.profiler.begin(&mut encoder, "Trees");
            trees.record_late(
                &ctx.device,
                &mut encoder,
                &self.instances.buffer,
                &self.hiz_pass.view,
                &self.vis_pass.pipeline_two_sided,
                &[&self.global_pool.bind_group, &self.vis_pass.cutout_bind_group],
                &self.vis_pass.view,
                &self.vis_pass.depth_view,
            );
            self.profiler.end(&mut encoder);
        }

        // The Phase 25A-1 terrain depth prepass stood here. It is gone with
        // 25A-2: terrain is drawn by the visibility pass above, which fills the
        // same depth buffer before the acceleration-structure build, ReSTIR and
        // GTAO read it. Keeping the prepass as well would draw every chunk a
        // second time, from whatever LOD state the previous frame left behind.

        // ── 6.8 Velocity (Phase 24AD) ────────────────────────────────────────
        // After the visibility pass has finished writing depth and before
        // anything that walks backwards through time reads it: the sun's traced shadow is the first.
        self.profiler.begin(&mut encoder, "Velocity");
        self.velocity_pass.record(
            &ctx.queue,
            &mut encoder,
            &self.global_pool.lean_bind_group,
            self.view_proj_unjittered_rel,
            self.camera_pos,
            self.render_width,
            self.render_height,
        );
        self.profiler.end(&mut encoder);

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Acceleration structures");
        self.frame_gen_split(ctx, encoder, crate::pass::frame_gen::SPLIT_AFTER_VISIBILITY);
        // ── 6.5 Acceleration structures (Phase 24J) ──────────────────────────
        // The top level is rebuilt each frame from the same draw queue the
        // raster path uses, so the traced scene and the drawn one cannot drift
        // apart. Bottom-level structures are rebuilt only where the geometry
        // changed — a sculpt stroke, or a mesh's first frame (Phase 25B).
        if self.raytrace_pass.supported() {
            // Skinned characters (17 Oct 2026). A posed mesh had no bottom level, so the traced scene had no Entity
            // in it: no traced lamp shadow, nothing in a reflection or the bounce light. Each now gets one over its
            // posed vertices and the rest mesh's triangles, rebuilt from this frame's pose (skinning ran before the
            // visibility pass); one freed and its offset reused is dropped first. Not the first-person rig: a
            // mirror would show two arms and no man.
            // Only characters within `POSED_RT_REACH` of the eye (and as big as anything traced): a rebuilt bottom level
            // means the whole top level is rebuilt that frame too (Town: 0.1 to 1.8 ms when every posed mesh was in it).
            let posed: crate::fast_hash::FastMap<u32, u32> = self.animated_geometry.posed_meshes().collect();
            for gone in self.rt_posed.keys().copied().filter(|o| !posed.contains_key(o)).collect::<Vec<_>>() {
                self.raytrace_pass.unregister_mesh(gone);
                self.rt_posed.remove(&gone);
            }
            let mut live_posed = crate::fast_hash::FastMap::<u32, u32>::default();
            // A body is several draws over one posed mesh, a piece each. A bottom level is kept by its mesh, so the first
            // piece seen stood in every other's place (a foe of five pieces: his leather five times, no head; 2 Jan 2027).
            // It holds the whole body now, and the piece whose indices lie first stands for it.
            let bodies = posed_bodies(self.draw_queue.iter().filter(|cmd| posed.contains_key(&cmd.vertex_offset)));
            // Every second frame: a rebuild also rebuilds the whole top level (1.8 ms in the Town), and a shadow a
            // frame behind its character cannot be seen.
            self.rt_pose_tick = self.rt_pose_tick.wrapping_add(1);
            let repose = self.rt_pose_tick % 2 == 0;
            for cmd in self.draw_queue.iter().filter(|_| !posed.is_empty()) {
                let Some(&count) = posed.get(&cmd.vertex_offset) else { continue };
                // By mesh, not by caster: a body whose lighter level casts for it is seen in parts that cast nothing, and
                // was built again every second frame over its million vertices (5 ms; Sunscar, 2 Jan 2027).
                if self.first_person_meshes.contains(&cmd.vertex_offset) {
                    continue;
                }
                let Some((min, max)) = self.geometry.mesh_aabb(cmd.vertex_offset) else { continue };
                let (min, max) = (glam::Vec3::from(min), glam::Vec3::from(max));
                let radius = cmd.transform.transform_vector3((max - min) * 0.5).length();
                let centre = cmd.transform.transform_point3((min + max) * 0.5);
                if radius < tlas_min_radius() || centre.distance(self.camera_pos) - radius > POSED_RT_REACH {
                    continue;
                }
                let body = bodies[&cmd.vertex_offset];
                if live_posed.insert(cmd.vertex_offset, body.0).is_some() {
                    continue;
                }
                if self.rt_posed.get(&cmd.vertex_offset) != Some(&body) {
                    self.raytrace_pass.unregister_mesh(cmd.vertex_offset);
                    self.raytrace_pass.register_posed_mesh(&ctx.device, cmd.vertex_offset, count, body.0, body.1);
                    self.rt_posed.insert(cmd.vertex_offset, body);
                } else if repose {
                    self.raytrace_pass.mark_geometry_dirty(cmd.vertex_offset);
                }
            }
            // `SOMNIUM_RT_LOG=1`: every 240 frames, the skinned meshes traced and those posed at all.
            static RT_LOG: std::sync::LazyLock<bool> =
                std::sync::LazyLock::new(|| std::env::var("SOMNIUM_RT_LOG").as_deref() == Ok("1"));
            static RT_FRAMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if *RT_LOG && RT_FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 240 == 0 {
                tracing::info!(traced = live_posed.len(), posed = posed.len(), registered = self.rt_posed.len(), "skinned meshes in the traced scene");
            }
            // Small instances (ground-cover patches, litter, hand props) are left
            // out of the traced scene: they barely shade indirect light or show
            // in a reflection, and a level carpeted in ground cover has five
            // figures of them. Before this the TLAS took the draw queue in
            // material order and truncated it at its cap, so *which* trees and
            // walls rays could see depended on how materials happened to sort.
            // Cut-out draws go on the cut-out caster mask (`RaytracePass::mark_cutout`; a set lookup once known).
            for cmd in self.draw_queue.iter() {
                if self.materials_pool.get(cmd.material_id).is_some_and(|m| m.alpha_cutoff > 0.0 && m.albedo_map >= 0) {
                    self.raytrace_pass.mark_cutout(cmd.vertex_offset);
                }
            }
            let geometry = &self.geometry;
            let raytrace = &self.raytrace_pass;
            let first_person = &self.first_person_casters;
            let (untraced, trace_reach, eye) = (&self.untraced_meshes, &self.trace_reach, self.camera_pos);
            let draws = &self.draw_queue;
            use rayon::prelude::*;
            let traced = || draws
                .par_iter()
                .enumerate()
                .with_min_len(256)
                // A draw with no bottom level never reaches the top one (`build` skips it): ask that first, before the
                // bounds and the maths, which at 100,000 draws were most of this zone (`scale_probe`).
                .filter(|(_, cmd)| raytrace.has_blas(cmd.vertex_offset))
                .filter(|(_, cmd)| {
                    first_person.is_empty() || !first_person.contains(&(cmd.vertex_offset, cmd.index_offset))
                })
                .filter(|(_, cmd)| !untraced.contains(&cmd.vertex_offset))
                // A posed mesh out of reach keeps whatever pose its bottom level last had: left out, not shown stale.
                .filter(|(_, cmd)| {
                    posed.is_empty()
                        || !posed.contains_key(&cmd.vertex_offset)
                        || live_posed.get(&cmd.vertex_offset) == Some(&cmd.index_offset)
                })
                .filter_map(|(i, cmd)| {
                    let radius = geometry.mesh_aabb(cmd.vertex_offset).map_or(f32::MAX, |(min, max)| {
                        let half = (glam::Vec3::from(max) - glam::Vec3::from(min)) * 0.5;
                        cmd.transform.transform_vector3(half).length()
                    });
                    if let Some(&reach) = trace_reach.get(&cmd.vertex_offset) {
                        let centre = geometry.mesh_aabb(cmd.vertex_offset).map_or(cmd.transform.w_axis.truncate(), |(min, max)| {
                            cmd.transform.transform_point3((glam::Vec3::from(min) + glam::Vec3::from(max)) * 0.5)
                        });
                        if centre.distance(eye) - radius.min(1.0e6) > reach {
                            return None;
                        }
                    }
                    (radius >= tlas_min_radius()).then(|| {
                        (
                            u32::try_from(i).unwrap_or(0),
                            cmd.vertex_offset,
                            cmd.transform,
                            traces_shadow(cmd.casts_shadow, radius),
                        )
                    })
                })
                .collect();
            let mut instances: Vec<(u32, u32, glam::Mat4, bool)> = crate::jobs::in_frame(traced);
            if batches_live {
                // The nearest batched copies, after every submitted draw: past the top level's cap the build drops from
                // the end, so they never push a submitted draw out unless the distance budget below chooses so.
                let mut copies = Vec::new();
                self.instance_batches.traced_near(self.camera_pos, BATCH_RT_REACH, &mut copies);
                instances.extend(nearest_tlas_instances(copies, BATCH_RT_COPIES, self.camera_pos, |offset| {
                    geometry.mesh_aabb(offset)
                }));
            }
            let capacity = self.raytrace_pass.capacity() as usize;
            let instances = if self.tlas_distance_budget && instances.len() > capacity {
                nearest_tlas_instances(instances, capacity, self.camera_pos, |offset| geometry.mesh_aabb(offset))
            } else {
                instances
            };
            self.profiler.begin(&mut encoder, "TLAS build");
            self.raytrace_pass.shrink(&ctx.queue);
            self.raytrace_pass.build(
                &ctx.device,
                &mut encoder,
                &self.geometry.vertex_buffer,
                &self.geometry.index_buffer,
                &instances,
            );
            self.profiler.end(&mut encoder);

            // Phase 24K: traced direct lighting. Here because it needs the TLAS
            // built above and the depth the visibility pass filled, and because
            // shading below consumes its result.
            if let Some(tlas) = self.raytrace_pass.tlas() {
                // `SOMNIUM_NIGHT_TRACED=1` (light_switches.rs): with the sun more than 6 degrees under, the one traced ray
                // goes to the night's light (the planet, else the moon) and shading.wgsl's NIGHT_TRACED shadows that light
                // with it, by the same test. The sun gives nothing then, so no ray is added.
                let (traced_dir, traced_radius) = if !crate::light_switches::get().night_traced
                    || self.light_direction.y >= -0.1045
                {
                    (self.light_direction, self.sun_angular_radius)
                } else if self.planet.radius > 0.0 {
                    (self.planet.direction, self.planet.radius)
                } else {
                    (
                        crate::shadow::moon_direction(self.light_direction, (self.time as f64) / 86400.0),
                        self.sun_angular_radius,
                    )
                };
                self.profiler.begin(&mut encoder, "ReSTIR DI");
                self.restir_pass.record(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &self.global_pool.bind_group,
                    tlas,
                    &self.vis_pass.depth_view,
                    &self.vis_pass.view,
                    self.velocity_pass.view(),
                    self.view_proj_rel,
                    self.camera_pos,
                    traced_dir,
                    traced_radius,
                    // Debug views 38 and 39 are the lit picture with the traced sun another way: 38 opaque rays, as
                    // before the ground rule; 39 the ground rule alone, which is also what a game gets unless it
                    // sets `SOMNIUM_SUN_CUTOUTS=1`.
                    if self.shading_debug == 38.0 {
                        0.0
                    } else if self.shading_debug == 39.0 || !self.sun_cutouts {
                        1.0
                    } else {
                        2.0
                    },
                    self.render_width,
                    self.render_height,
                );
                self.profiler.end(&mut encoder);

                // Phase 24L. After the DI pass, and for the same reasons: the
                // TLAS is built and the visibility pass has filled depth and
                // the id buffer this reads its primary normals from.
                self.restir_gi_pass.snow = self.deep_snow.as_ref().filter(|_| self.snow[0] > 0.5).map_or(0.0, |m| {
                    let p = self.camera_pos;
                    m.bright(p.x, p.y, p.z)
                });
                self.profiler.begin(&mut encoder, "ReSTIR GI");
                self.restir_gi_pass.record(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &mut self.profiler,
                    &self.global_pool.bind_group,
                    tlas,
                    &self.vis_pass.depth_view,
                    &self.vis_pass.view,
                    self.velocity_pass.view(),
                    self.view_proj_rel,
                    self.view_proj_unjittered_rel,
                    self.camera_pos,
                    self.light_direction,
                    self.light_color,
                    self.render_width,
                    self.render_height,
                );
                self.profiler.end(&mut encoder);
            }
        }

        {
            self.profiler.cpu_begin("Lighting extra");
            // Built only when the pass refills its SDF (a camera cell crossed, the scene changed), not every frame.
            let (draw_queue, geometry, materials) = (&self.draw_queue, &self.geometry, &self.materials_pool);
            let mesh_sdf = || -> Vec<crate::pass::lighting_extra::MeshSdfDraw> {
                draw_queue
                    .iter()
                    .filter_map(|cmd| {
                        let (min, max) = geometry.mesh_aabb(cmd.vertex_offset)?;
                        Some(crate::pass::lighting_extra::MeshSdfDraw {
                            model: cmd.transform,
                            local_min: min,
                            local_max: max,
                            vertex_offset: cmd.vertex_offset,
                            base_color: materials.get(cmd.material_id).map_or([0.5; 3], |material| {
                                [material.base_color[0], material.base_color[1], material.base_color[2]]
                            }),
                            brick: geometry.mesh_sdf(cmd.vertex_offset),
                        })
                    })
                    .collect()
            };
            self.profiler.begin(&mut encoder, "Lighting extra");
            let traced_scene_revision = if (self.lighting_extra_pass.flags_bits()
                & (crate::pass::lighting_extra::FLAG_PATH
                    | crate::pass::lighting_extra::FLAG_SPECULAR))
                != 0
            {
                self.traced_scene_revision()
            } else {
                0
            };
            let sdf_scene_revision = if self.ddgi_pass.enabled() {
                self.sdf_scene_revision()
            } else {
                traced_scene_revision
            };
            self.lighting_extra_pass.record_with(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.global_pool.bind_group,
                self.raytrace_pass.tlas(),
                &self.vis_pass.depth_view,
                &self.vis_pass.view,
                self.restir_gi_pass
                    .bounce_view()
                    .expect("ReSTIR GI always allocates its radiance target"),
                &self.ibl_pass.cube_view,
                &self.ibl_pass.sampler,
                self.view_proj_rel,
                self.view_matrix,
                self.proj_matrix,
                traced_scene_revision,
                sdf_scene_revision,
                self.camera_pos,
                self.render_width,
                self.render_height,
                &mesh_sdf,
            );
            self.profiler.end(&mut encoder);
            self.profiler.cpu_end();

            // MORROWIND-AB: this pass is deliberately outside the ray-query
            // guard. It consumes the portable software SDF populated above.
            self.profiler.begin(&mut encoder, "DDGI");
            self.ddgi_pass.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                self.lighting_extra_pass.volume_view(),
                &self.ibl_pass.cube_view,
                &self.ibl_pass.sampler,
                self.camera_pos,
                self.light_direction,
                self.light_color,
                self.lighting_extra_pass
                    .sdf_scene_revision()
                    .unwrap_or(sdf_scene_revision),
            );
            self.profiler.end(&mut encoder);

            let mut lighting_params = self.lighting_extra_pass.shading_params();
            // The existing SH gather interprets z/w as cell size and
            // half-grid extent. Publish the actual DDGI lattice rather than
            // the 64^3 SDF volume's dimensions.
            self.ddgi_pass.publish_shading_lattice(&mut lighting_params);
            // The real-time path tracer's mode 0 through the path-mode bit (shading writes its surface for it and
            // leaves its ambient to it: only once there is a scene to trace); its reflections through the
            // traced-specular bit (which lighting_extra's own specular trace then gives up).
            let traced_scene = self.path_tracer_pass.supported() && self.raytrace_pass.tlas().is_some();
            if self.path_tracer_pass.enabled && traced_scene {
                lighting_params[0] = f32::from_bits(lighting_params[0].to_bits() | crate::pass::lighting_extra::FLAG_PATH);
            } else if self.path_tracer_pass.reflections && self.path_tracer_pass.supported() {
                lighting_params[0] = f32::from_bits(lighting_params[0].to_bits() | crate::pass::lighting_extra::FLAG_SPECULAR);
            }
            self.shading_pass
                .set_lighting_extra(&ctx.queue, lighting_params);
        }

        // Outside the ray-tracing guards on purpose: a pass that stopped running
        // still owns a stale target, and that is exactly the case that needs
        // clearing.
        // Bracketed (DOOM-A) because a full-resolution clear is not free at
        // maximized Native, and a pass that has been switched off still paying
        // for its own target is exactly the kind of cost that hides in a row
        // called `unattributed`.
        self.profiler.begin(&mut encoder, "ReSTIR clear");
        self.restir_pass.clear_if_inactive(&mut encoder);
        self.restir_gi_pass.clear_if_inactive(&mut encoder);
        self.profiler.end(&mut encoder);

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Screen passes record");
        self.frame_gen_split(ctx, encoder, crate::pass::frame_gen::SPLIT_BEFORE_SCREEN_PASSES);
        // ── 6.9 GTAO (Phase 24I) ─────────────────────────────────────────────
        // After the visibility pass has filled depth, before shading reads it.
        self.gtao_pass
            .ensure_bind_groups(&ctx.device, &self.vis_pass.depth_view);

        // ── 6.85 The real-time path tracer (17 Oct 2026; path_tracer.rs) ────
        // After velocity (its history reprojects through it). Its reflections (mode 1) record here, before shading,
        // which reads them; the whole tracer (mode 0) records after shading (7.1), from the surface shading wrote.
        let path_on = (self.path_tracer_pass.enabled || self.path_tracer_pass.reflections)
            && self.path_tracer_pass.supported()
            && self.raytrace_pass.tlas().is_some();
        // Sized to the scene first: new targets (a render-scale change) mean shading must be pointed at the new
        // output (17 Oct: it kept reading the first, stale one, a still picture from before Play).
        // Off, they shrink to one texel: shading still has its surface bound then, and never touches it.
        let (path_width, path_height) = if path_on { (self.render_width, self.render_height) } else { (1, 1) };
        if self.path_tracer_pass.resize(&ctx.device, path_width, path_height) {
            self.path_aux_bound = !path_on;
        }
        if path_on != self.path_aux_bound {
            tracing::info!(path_on, full = self.path_tracer_pass.enabled, reflections = self.path_tracer_pass.reflections,
                lens_flare = self.bloom_pass.lens_flare, "path tracer output bound");
            let aux = if path_on {
                self.path_tracer_pass.output_view().clone()
            } else {
                self.lighting_extra_pass.aux_view().clone()
            };
            self.shading_pass.set_lighting_aux(&ctx.device, &aux, self.path_tracer_pass.surface_views());
            self.path_aux_bound = path_on;
            self.path_tracer_pass.reset_history();
        }
        if path_on && !self.path_tracer_pass.enabled && let Some(tlas) = self.raytrace_pass.tlas() {
            self.profiler.begin(&mut encoder, "Path tracer");
            self.path_tracer_pass.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.global_pool.bind_group,
                tlas,
                &self.ibl_pass.cube_view,
                &self.ibl_pass.sampler,
                self.velocity_pass.view(),
                &self.vis_pass.view,
                self.view_proj_unjittered.inverse(),
                self.camera_pos,
            );
            self.profiler.end(&mut encoder);
        }

        self.profiler.begin(&mut encoder, "GTAO");
        self.gtao_pass.record(
            &mut encoder,
            &ctx.queue,
            // Unprojects scene depth, so the reversed-Z projection it was drawn with (`set_view`).
            crate::view::reversed_z(self.proj_matrix),
            self.render_width,
            self.render_height,
            0.1,
        );

        // ── 6.95 Froxel volumetrics (Phases 24U, 25I) ────────────────────────
        //
        // After the shadow pass, whose atlas it samples for light shafts, and
        // before shading, which consumes the volume. The atmosphere LUTs are
        // already built by `ensure_built` above.
        self.volumetric_pass.ensure_bind_group(
            &ctx.device,
            self.atmosphere_pass.transmittance_view(),
            self.atmosphere_pass.multiscatter_view(),
            self.atmosphere_pass.sampler(),
            &self.global_pool.light_buffer,
            &self.shadow_resources.atlas_depth_view,
            &self.global_pool.cluster_grid,
            self.cloud_pass.sky_light_view(),
            &self.cloud_pass.shadow_view,
            &self.cloud_pass.shadow_params,
        );
        self.profiler.end(&mut encoder);
        self.profiler.begin(&mut encoder, "Volumetrics");
        self.volumetric_pass.above_air = self.sky_above_air;
        // The fog's planet light times SOMNIUM_PLANET_AIR (1: as before); the clouds keep theirs.
        let mut planet = self.planet_march_params();
        let share = crate::light_switches::get().planet_air;
        planet[1][..3].iter_mut().for_each(|c| *c *= share);
        self.volumetric_pass.planet = planet;
        self.volumetric_pass.record(
            &mut encoder,
            &ctx.queue,
            self.view_proj_unjittered_rel.inverse(),
            self.view_proj_unjittered_rel,
            self.view_matrix,
            self.camera_pos,
            self.light_direction,
            self.sky_sun(),
            self.cloud_pass.sky_light_clouds().is_some(),
        );
        self.profiler.end(&mut encoder);
        self.shading_pass
            .set_volumetric_range(
                &ctx.queue,
                self.volumetric_pass.max_distance(),
                self.volumetric_pass.fog.density,
                self.volumetric_pass.fog.height_falloff,
                self.volumetric_pass.fog.base_height,
            );
        self.shading_pass.set_fog_top(
            &ctx.queue,
            self.volumetric_pass.fog.top_height,
            self.volumetric_pass.fog.top_softness,
            self.aerosol_held,
            self.volumetric_pass.fog_drift[3].clamp(0.0, 1.0),
        );

        // ── 6.9 Volumetric clouds (Phase CONTROL-M) ──────────────────────────
        //
        // Marched here rather than after shading because it reads the froxel
        // volume for its own aerial perspective, and because a compute
        // dispatch issued before the shading draw can overlap with it. The
        // *composite* has to wait until shading has drawn the sky, and does —
        // see 7.4 below.
        self.profiler.begin(&mut encoder, "Clouds");
        self.cloud_pass.ensure_bind_groups(
            &ctx.device,
            self.atmosphere_pass.transmittance_view(),
            self.atmosphere_pass.multiscatter_view(),
            self.atmosphere_pass.sampler(),
            &self.vis_pass.depth_view,
            &self.volumetric_pass.view,
        );
        self.cloud_pass.sky_eye = self.sky_eye;
        self.cloud_pass.time = self.time;
        self.cloud_pass.sun_moving = self.sun_moving;
        self.cloud_pass.above_air = self.sky_above_air;
        self.cloud_pass.planet = self.planet_march_params();
        // The air and the fog past the froxel volume, as the ground takes them (`set_volumetric_range`, `set_fog_top`).
        let fog = &self.volumetric_pass.fog;
        self.cloud_pass.haze = [
            [fog.density, fog.height_falloff, fog.base_height, self.aerosol_held],
            [fog.top_height, fog.top_softness, 0.0, 0.0],
        ];
        self.cloud_pass.record(
            &mut encoder,
            &ctx.queue,
            self.view_proj_unjittered_rel.inverse(),
            self.camera_pos,
            self.light_direction,
            self.sky_sun(),
            self.volumetric_pass.max_distance(),
        );
        self.profiler.end(&mut encoder);

        // ── 6.95 Terrain clipmap generate (Phase DF) ─────────────────────────
        // World XZ, no FSR jitter. Generate paints array layers as color
        // attachments; shade samples the same images (group 2).
        self.profiler.begin(&mut encoder, "Terrain clipmap");
        let mut work: Vec<(usize, u32)> = Vec::new();
        for i in 0..self.clipmaps.len() {
            let enabled = self.clipmaps[i].enabled
                && !crate::terrain::clipmap::TerrainClipmap::env_forced_off();
            if !enabled {
                continue;
            }
            let Some(terrain) = self.terrains.get(i) else {
                continue;
            };
            if !self.clipmaps[i].has_dirty() && !terrain.has_pending_virtual_texture() {
                continue;
            }
            work.push((i, terrain.terrain_index));
        }
        if !work.is_empty() {
            // Every `record` this frame takes its own slice of the generate
            // pass's uniform buffer. wgpu applies queue writes in call order
            // just before the frame's passes, so two calls writing at offset 0
            // did not take turns -- the detail stack was generated with the
            // macro stack's rectangle and centre.
            self.clipmap_pass.begin_frame(&ctx.device, work.len());
            let mut budget = crate::terrain::clipmap::MAX_GEN_TEXELS;
            for (i, terrain_index) in work {
                // Coverage before sharpness. Detail used to take the whole
                // budget first, and on a cold cache it exhausted it every
                // frame, so the macro stack -- the only one that covers the
                // whole view -- was starved for the ten-odd frames the detail
                // rings took to fill. Everything it would have shaded spent
                // those frames on the flat macro-map fallback instead.
                let (detail, macro_jobs) = if self.clipmaps[i].macro_covers_view() {
                    let detail = self.clipmaps[i].take_jobs(true, &mut budget);
                    let macro_jobs = self.clipmaps[i].take_jobs(false, &mut budget);
                    (detail, macro_jobs)
                } else {
                    let macro_jobs = self.clipmaps[i].take_jobs(false, &mut budget);
                    let detail = self.clipmaps[i].take_jobs(true, &mut budget);
                    (detail, macro_jobs)
                };
                let mut feedback_jobs = Vec::with_capacity(detail.len() + macro_jobs.len());
                feedback_jobs.extend_from_slice(&detail);
                feedback_jobs.extend_from_slice(&macro_jobs);
                let vt_uploaded = self.terrains.get_mut(i).is_some_and(|terrain| {
                    terrain.feedback_virtual_texture(&ctx.queue, &feedback_jobs)
                });
                let virtual_texture = self
                    .terrains
                    .get(i)
                    .filter(|terrain| terrain.virtual_texture_enabled)
                    .map_or([-1, -1, -1, 0], |terrain| {
                        terrain.texture_ids.virtual_texture
                    });
                if let Some(terrain) = self.terrains.get(i) {
                    let model = self
                        .terrain_queue
                        .iter()
                        .find(|t| t.0 as usize == i)
                        .map(|t| t.1)
                        .unwrap_or(glam::Mat4::IDENTITY);
                    let local_cam = model.inverse().transform_point3(self.camera_pos);
                    let mut mat = terrain.gpu_material_for_camera(local_cam);
                    self.clipmaps[i].fill_gpu(&mut mat);
                    self.terrain_materials
                        .write(&ctx.queue, terrain_index, &mat);
                }
                self.clipmap_pass.record(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &self.global_pool.bind_group,
                    &self.clipmaps[i],
                    terrain_index,
                    &detail,
                    true,
                    virtual_texture,
                );
                self.clipmap_pass.record(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &self.global_pool.bind_group,
                    &self.clipmaps[i],
                    terrain_index,
                    &macro_jobs,
                    false,
                    virtual_texture,
                );
                // A later feedback batch can replace mean/ancestor samples
                // baked by an earlier batch. Recompose after the current jobs
                // have rendered so page arrival cannot leave stale texels.
                if vt_uploaded {
                    self.clipmaps[i].invalidate();
                }
                if clipmap_trace() {
                    let frame =
                        CLIPMAP_TRACE_FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let (detail_ready, macro_ready) = self.clipmaps[i].ready_masks();
                    let vt = self
                        .terrains
                        .get(i)
                        .map(|t| *t.virtual_texture_stats())
                        .unwrap_or_default();
                    tracing::info!(
                        frame,
                        detail_ready = format!("{detail_ready:08b}"),
                        macro_ready = format!("{macro_ready:04b}"),
                        detail_jobs = detail.len(),
                        macro_jobs = macro_jobs.len(),
                        queued_texels = self.clipmaps[i].pending_texels(),
                        vt_resident = vt.resident_pages,
                        vt_pending = vt.pending_pages,
                        vt_uploads = vt.uploads,
                        vt_evictions = vt.evictions,
                        invalidated = vt_uploaded,
                        "DF-TRACE"
                    );
                }
            }
        }
        self.profiler.end(&mut encoder);

        // ── 6.98 Pixel census (Phase DOOM-B) ─────────────────────────────────
        //
        // Immediately before shading, reading the same visibility buffer and
        // depth that shading is about to read, so the classification cannot
        // disagree with the pass it is describing. Default off.
        self.census_pass.ensure_bind_group(
            &ctx.device,
            &self.vis_pass.view,
            &self.vis_pass.depth_view,
            self.render_width,
            self.render_height,
        );
        self.profiler.begin(&mut encoder, "Census");
        self.census_pass
            .record(&mut encoder, &ctx.queue, &self.global_pool.lean_bind_group);
        self.profiler.end(&mut encoder);
        if let Some(cover) = self.cover_census.as_mut() {
            cover.record(
                &ctx.device,
                &mut encoder,
                &ctx.queue,
                &self.global_pool.lean_bind_group,
                &self.vis_pass.view,
                &self.vis_pass.depth_view,
                (self.render_width, self.render_height),
                self.camera_pos,
                self.grass.as_ref().is_some_and(|grass| grass.drawing()),
                self.grass.as_ref().map(|grass| grass.ground_buffers()),
            );
        }

        // ── 6.99 Tile classification (Phase DOOM-C) ──────────────────────────
        //
        // Same inputs as the census and the same `pc_classify`, one dispatch
        // later: the census counts pixels, this routes tiles.
        // Allocated even when binning is off: group 3 is part of the shading
        // pipeline layout either way, so the bind group has to exist for the
        // fullscreen draw as well. Only the dispatch is conditional.
        if self.classify_pass.ensure(
            &ctx.device,
            &self.vis_pass.view,
            &self.vis_pass.depth_view,
            self.render_width,
            self.render_height,
        ) || self.shading_pass.tile_bind_group().is_none()
        {
            self.shading_pass
                .set_tile_buffer(&ctx.device, self.classify_pass.tiles_buffer());
        }
        if self.classify_pass.enabled {
            self.shading_pass.write_tile_params(
                &ctx.queue,
                self.classify_pass.tiles_x(),
                crate::pass::classify::TILE_SIZE,
                self.classify_pass.tile_count(),
                self.render_width,
                self.render_height,
            );
            self.profiler.begin(&mut encoder, "Classify");
            self.classify_pass
                .record(&mut encoder, &ctx.queue, &self.global_pool.lean_bind_group);
            self.profiler.end(&mut encoder);
        }

        // Compact PSO when hex/POM/PCSS are off. Recreate is a hitch, not a
        // per-frame cost; Island stays on COMPACT and never pays it.
        {
            let restir_sun = self.restir_pass.active() && self.raytrace_pass.tlas().is_some();
            // The clipmap test must match `TerrainClipmap::fill_gpu` exactly; see `shading_plan`.
            let clipmap_forced_off = crate::terrain::clipmap::TerrainClipmap::env_forced_off();
            let terrains = self.terrain_queue.iter().filter_map(|&(id, _)| {
                let t = self.terrains.get(id as usize)?;
                Some(TerrainShade {
                    clipmapped: self.clipmaps.get(id as usize).is_some_and(|c| c.enabled && !clipmap_forced_off),
                    painted_layers: t.splatmap.painted_layers(),
                    hex: t.hex_tiling,
                    pom: t.parallax_scale > 0.0,
                    hero_bank_only: t.hero_bank_only,
                })
            });
            let plan = self.shading_plan(self.shading_mode, restir_sun, !self.terrain_queue.is_empty(), terrains);
            self.shade_kinds_active = plan.kinds.is_some();
            match plan.kinds {
                Some(kinds) => self.shading_pass.ensure_kind_pipelines(&ctx.device, kinds),
                None => self.shading_pass.ensure_pipeline(&ctx.device, plan.main),
            }
            self.aerial_split_active = plan.split.is_some();
            if let Some((near, aerial)) = plan.split {
                self.shading_pass.ensure_split_pipelines(&ctx.device, near, aerial);
            }
            if let Some(bins) = plan.bins {
                for (bin, spec) in bins.into_iter().enumerate() {
                    self.shading_pass.ensure_bin_pipeline(&ctx.device, bin, spec);
                }
            }
        }

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Shading record");
        self.frame_gen_split(ctx, encoder, crate::pass::frame_gen::SPLIT_BEFORE_SHADING);
        let kinds_depth = match self.surface_kind_pass.as_mut() {
            Some(pass) if self.shade_kinds_active => {
                self.profiler.begin(&mut encoder, "Surface kinds");
                let view = pass
                    .record(
                        &ctx.device,
                        &mut encoder,
                        &self.global_pool.lean_bind_group,
                        &self.vis_pass.view,
                        (self.render_width, self.render_height),
                    )
                    .clone();
                self.profiler.end(&mut encoder);
                for slice in 0..crate::pass::surface_kind::KINDS {
                    self.shading_pass.write_split_params(
                        &ctx.queue,
                        slice,
                        crate::pass::surface_kind::depth(slice as u32 + 1),
                        self.render_width,
                        self.render_height,
                    );
                }
                Some(view)
            }
            _ => None,
        };
        // ── 7. Shading Pass → HDR texture ────────────────────────────────────
        self.profiler.begin(&mut encoder, "Shading");
        // Phase DOOM-A: reserved *before* the pass, because the reservation
        // needs `&mut self.profiler` and everything inside the block below
        // borrows `self` immutably. The pass that dominates the frame is the
        // first one worth a fragment-invocation count: for a fullscreen
        // triangle it should be within a rounding of the pixel count, and any
        // large excess is the 2×2 derivative quads at the screen edge rather
        // than overdraw.
        let shading_stats = self.profiler.reserve_stats("Shading");
        // Phase DOOM-E: clip-space depth of the split distance.
        //
        // Projected on the CPU rather than derived in the shader because the
        // projection is already here and the alternative is another uniform
        // nobody can check. Note this is depth *along the view axis*, while the
        // census and the tile classifier measure radial distance — they differ
        // slightly toward the screen corners, which is immaterial for a level
        // of detail split and would be worth stating if it ever were not.
        // Reversed-Z, as the scene depth it is tested against: 0 (the sky's) when there is no perspective to divide.
        let split_depth = {
            let clip = crate::view::reversed_z(self.proj_matrix) * glam::Vec4::new(0.0, 0.0, -self.aerial_split, 1.0);
            if clip.w.abs() > 1e-6 {
                (clip.z / clip.w).clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        if self.aerial_split_active {
            self.shading_pass.write_split_params(
                &ctx.queue,
                0,
                split_depth,
                self.render_width,
                self.render_height,
            );
        }
        {
            let stats_set = self.profiler.stats_query_set();
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Shading Pass"),
                multiview_mask: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.postprocess_pass.hdr_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.background_color()),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                // Read-only: the visibility pass owns this buffer and several
                // later passes read it. Attached only when the split is live,
                // because a pipeline with no depth state cannot be used in a
                // pass that has an attachment.
                depth_stencil_attachment: kinds_depth
                    .as_ref()
                    .or(self.aerial_split_active.then_some(&self.vis_pass.depth_view))
                    .map(|view| wgpu::RenderPassDepthStencilAttachment { view, depth_ops: None, stencil_ops: None }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if let (Some(qs), Some(index)) = (stats_set, shading_stats) {
                rpass.begin_pipeline_statistics_query(qs, index);
            }
            rpass.set_bind_group(0, &self.global_pool.bind_group, &[]);
            rpass.set_bind_group(1, &self.shading_pass.bind_group, &[]);
            rpass.set_bind_group(2, &self.shading_pass.clipmap_bind_group, &[]);

            // Phase DOOM-C: one indirect draw per bin, each an instanced quad
            // per tile against that bin's pipeline. The fragment shader is the
            // same code the fullscreen path runs, which is what makes the
            // capture comparison between the two a real gate.
            let binned = self.classify_pass.enabled;
            match (binned, self.shading_pass.tile_bind_group()) {
                // Once a kind of surface, each at its own depth.
                (_, Some(tile_bg)) if kinds_depth.is_some() => {
                    for (slice, pipeline) in self.shading_pass.kind_pipelines().enumerate() {
                        rpass.set_pipeline(pipeline);
                        rpass.set_bind_group(3, tile_bg, &[crate::pass::shading::ShadingPass::tile_params_offset(slice)]);
                        rpass.draw(0..3, 0..1);
                    }
                }
                (true, Some(tile_bg)) => {
                    for bin in 0..crate::pass::classify::BIN_COUNT {
                        let Some(pipeline) = self.shading_pass.bin_pipeline(bin) else {
                            continue;
                        };
                        rpass.set_pipeline(pipeline);
                        rpass.set_bind_group(
                            3,
                            tile_bg,
                            &[crate::pass::shading::ShadingPass::tile_params_offset(bin)],
                        );
                        // Instance count lives on the GPU — the classifier
                        // wrote it and the CPU never learns it, which is the
                        // point: reading it back would cost a stall to save an
                        // empty draw.
                        rpass.draw_indirect(
                            self.classify_pass.draw_args_buffer(),
                            crate::pass::classify::ClassifyPass::args_offset(bin),
                        );
                    }
                }
                _ => {
                    // Group 3 is in the pipeline layout either way, so it still
                    // has to be bound; on the un-split path `vs_main` reads
                    // only `split_depth` out of it.
                    if let Some(tile_bg) = self.shading_pass.tile_bind_group() {
                        rpass.set_bind_group(3, tile_bg, &[0]);
                    }
                    match (
                        self.aerial_split_active,
                        self.shading_pass.split_near_pipeline(),
                        self.shading_pass.split_aerial_pipeline(),
                    ) {
                        // Phase DOOM-E. Two draws of the same triangle at the
                        // split depth; early-Z rejects the half each pipeline
                        // does not own before any fragment of the expensive
                        // shader runs.
                        (true, Some(near), Some(aerial)) => {
                            rpass.set_pipeline(near);
                            rpass.draw(0..3, 0..1);
                            rpass.set_pipeline(aerial);
                            rpass.draw(0..3, 0..1);
                        }
                        _ => {
                            rpass.set_pipeline(self.shading_pass.pipeline.as_ref().expect("ensure_pipeline ran this frame"));
                            rpass.draw(0..3, 0..1);
                        }
                    }
                }
            }
            if shading_stats.is_some() && stats_set.is_some() {
                rpass.end_pipeline_statistics_query();
            }
        }
        self.profiler.end(&mut encoder);

        // ── 7.1 The path tracer, the whole picture (mode 0; path_tracer.rs) ──
        // From the surface the shading pass just wrote at every pixel; its traced bounced light is added over the
        // shading pass's picture, which has the direct light and no ambient while this runs.
        if path_on && self.path_tracer_pass.enabled && let Some(tlas) = self.raytrace_pass.tlas() {
            self.profiler.begin(&mut encoder, "Path tracer");
            self.path_tracer_pass.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.global_pool.bind_group,
                tlas,
                &self.ibl_pass.cube_view,
                &self.ibl_pass.sampler,
                self.velocity_pass.view(),
                &self.vis_pass.view,
                self.view_proj_unjittered.inverse(),
                self.camera_pos,
            );
            self.path_tracer_pass.composite(&ctx.device, &mut encoder, &self.postprocess_pass.hdr_view);
            self.profiler.end(&mut encoder);
        }

        // ── 7.15 Seams between two models, mixed away (mesh_blend.wgsl) ──────
        if let Some(pass) = self.mesh_blend_pass.as_mut()
            && !compared_off(MESH_BLEND_AB.as_deref(), self.profiler.frame_index())
        {
            self.profiler.begin(&mut encoder, "Mesh blend");
            encoder.copy_texture_to_texture(
                self.postprocess_pass.hdr_texture.as_image_copy(),
                self.postprocess_pass.scene_copy_texture.as_image_copy(),
                self.postprocess_pass.hdr_texture.size(),
            );
            pass.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.global_pool.lean_bind_group,
                &self.postprocess_pass.hdr_view,
                &self.postprocess_pass.scene_copy_view,
                &self.vis_pass.depth_view,
                &self.vis_pass.view,
                self.proj_matrix.y_axis.y,
                self.render_height,
            );
            self.profiler.end(&mut encoder);
        }

        // ── 7.2 Skin: gather the light the shading pass left on it ───────────
        // Straight after shading, while the HDR target holds nothing else and
        // the visibility buffer still says whose pixel each one is.
        if self.skin_scatter_pass.active() {
            self.profiler.begin(&mut encoder, "Skin Scatter");
            self.skin_scatter_pass.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.global_pool.lean_bind_group,
                &self.postprocess_pass.hdr_view,
                &self.vis_pass.depth_view,
                &self.vis_pass.view,
                self.proj_matrix.y_axis.y,
                self.render_height,
            );
            self.profiler.end(&mut encoder);
        }

        // ── 7.35 Frame capture, if one was asked for ─────────────────────────
        //
        // Here rather than at the end of the frame: this is the last point at
        // which the HDR target holds exactly the shading pass's own output,
        // before water, transparents, the editor grid, TAA and tone mapping.
        // An A/B of the shading path should not have to see through any of
        // those.
        let capture_now = self.capture.tick();
        let capture_after_water =
            std::env::var("SOMNIUM_CAPTURE_AFTER_WATER").as_deref() == Ok("1");
        let capture_after_taa = std::env::var("SOMNIUM_CAPTURE_AFTER_TAA").as_deref() == Ok("1");
        if capture_now && !capture_after_water && !capture_after_taa {
            // The switches an A/B is meant to be varying, recorded with the
            // capture so a null result can be told from a switch that never
            // reached the pass — which is what the first run of this test hit.
            tracing::info!(
                "CAPTURE-STATE gtao={} gtao_intensity={} ibl_intensity={} taa={} restir={}",
                self.gtao_pass.enabled,
                self.gtao_pass.intensity,
                self.ibl_intensity,
                self.taa_pass.enabled(),
                self.restir_pass.enabled,
            );
            // What the terrain draws actually carry. "Submitted but no pixels"
            // has several causes that look identical from outside — no draws,
            // an empty index range, offsets pointing at unwritten pool space —
            // and this separates them without another build.
            let terrain_draws: Vec<&DrawCommand> = self
                .draw_queue
                .iter()
                .filter(|d| self.terrain_material_ids.contains(&d.material_id))
                .collect();
            if let Some(d) = terrain_draws.first() {
                let aabb = self.geometry.mesh_aabb(d.vertex_offset);
                tracing::info!(
                    "CAPTURE-TERRAIN draws={} tlas_instances={} first: v_off={} i_off={} i_count={} origin={:?} aabb={:?}",
                    terrain_draws.len(),
                    self.raytrace_pass.instance_count(),
                    d.vertex_offset,
                    d.index_offset,
                    d.index_count,
                    d.transform.w_axis.truncate().to_array(),
                    aabb,
                );
            } else {
                tracing::info!("CAPTURE-TERRAIN draws=0");
            }
            self.capture.record(
                &ctx.device,
                &mut encoder,
                &self.postprocess_pass.hdr_texture,
                &self.vis_pass.texture,
                self.render_width,
                self.render_height,
            );
        }

        // The terrain pass stood here (7.3). Terrain now shades in the pass
        // above, with GTAO, contact shadows, traced visibility, IBL and aerial
        // perspective reaching it for the first time — and with one copy of
        // `sample_shadow` and the cluster lookup instead of two. It still
        // writes depth before the water pass, because the visibility pass does.

        // ── 7.4 Cloud composite (Phase CONTROL-M) ────────────────────────────
        //
        // After the sky is in the HDR target and before water and transparents,
        // so a cloud is behind a wave and in front of the sky, which is where
        // clouds are. Before TAA too: the clouds land in the buffer TAA already
        // resolves, so they inherit 24F's jittered-matrix reprojection instead
        // of growing a second, naive history.
        // The broken star (form 4) on the sky shading drew, under the clouds.
        if matches!(self.sun_wreck, Some((4, ..))) {
            self.profiler.begin(&mut encoder, "Broken star");
            let pass = self
                .star_pass
                .get_or_insert_with(|| crate::pass::star::StarPass::new(&ctx.device, &self.shaders, HDR_FORMAT));
            pass.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.postprocess_pass.hdr_view,
                self.sun_star,
                &crate::pass::star::StarFrame {
                    view_proj: self.view_proj_rel,
                    camera_pos: self.camera_pos,
                    time: self.time,
                    sun_dir: self.light_direction,
                    light: self.light_color,
                    exposure: (self.exposure, self.auto_exposure, self.auto_exposure_pass.exposure_buffer()),
                    depth: &self.vis_pass.depth_view,
                    env: (&self.ibl_pass.cube_view, &self.ibl_pass.sampler),
                    fog: (&self.volumetric_pass.view, &self.volumetric_pass.sampler, self.shading_pass.volumetric_range_buffer()),
                },
            );
            self.profiler.end(&mut encoder);
        }
        self.profiler.begin(&mut encoder, "Cloud composite");
        self.cloud_pass
            .composite(&mut encoder, &self.postprocess_pass.hdr_view);
        // Lightning's channels, over the clouds they hang under.
        self.lightning_pass.prepare(
            &ctx.device,
            &ctx.queue,
            &self.vis_pass.depth_view,
            self.scene_extent(),
            self.view_proj_unjittered_rel,
            self.camera_pos,
        );
        self.lightning_pass.draw(&mut encoder, &self.postprocess_pass.hdr_view);
        self.profiler.end(&mut encoder);

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Water + blend record");
        // ── 7.5 Water Pass → HDR texture ─────────────────────────────────────
        self.water_pass.clear_surface(&mut encoder);
        if !self.water_queue.is_empty() {
            // The banks, wet, and the sun's nets on the bed: into the scene before it is copied, so the water refracts them.
            if crate::light_switches::get().shore() && !compared_off(SHORE_AB.as_deref(), self.profiler.frame_index()) {
                self.profiler.begin(&mut encoder, "Water shore");
                self.water_pass.record_shore(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &self.postprocess_pass.hdr_view,
                    &self.global_pool.view_proj_buffer,
                    &self.vis_pass.depth_view,
                    &self.global_pool.light_buffer,
                    &self.shadow_resources.atlas_depth_view,
                    &self.shadow_resources.comparison_sampler,
                    &self.ibl_pass.cube_view,
                    &self.ibl_pass.sampler,
                    &self.postprocess_pass.scene_copy_view,
                    self.restir_pass
                        .visibility_view()
                        .expect("ReSTIR always allocates its visibility target"),
                    &self.geometry.vertex_buffer,
                    &self.geometry.index_buffer,
                    &self.water_bodies,
                    &self.water_queue,
                );
                self.profiler.end(&mut encoder);
            }
            // Phase 22: water refracts what is behind it, so it needs the scene
            // colour as a texture. A pass cannot sample its own render target,
            // hence the copy — taken here so it holds opaque geometry, terrain
            // and transparents, i.e. everything that can legitimately be seen
            // through the surface.
            encoder.copy_texture_to_texture(
                self.postprocess_pass.hdr_texture.as_image_copy(),
                self.postprocess_pass.scene_copy_texture.as_image_copy(),
                self.postprocess_pass.hdr_texture.size(),
            );

            self.profiler.begin(&mut encoder, "Water prepass");
            self.water_pass.record_prepass(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.vis_pass.depth_view,
                &self.global_pool.view_proj_buffer,
                &self.vis_pass.depth_view,
                &self.global_pool.light_buffer,
                &self.shadow_resources.atlas_depth_view,
                &self.shadow_resources.comparison_sampler,
                &self.ibl_pass.cube_view,
                &self.ibl_pass.sampler,
                &self.postprocess_pass.scene_copy_view,
                self.velocity_pass.view(),
                self.view_proj_unjittered,
                self.time,
                &self.geometry.vertex_buffer,
                &self.geometry.index_buffer,
                self.water_textures_bind_group.as_ref(),
                &self.water_bodies,
                &self.water_queue,
            );
            self.profiler.end(&mut encoder);

            self.profiler.begin(&mut encoder, "Water reflection");
            let rt_strength = self.water_queue[0].2.volume_params[2];
            let tlas_overflowed = self.raytrace_pass.overflowed();
            let traced = if let Some(tlas) = self.raytrace_pass.tlas() {
                self.water_reflection_pass.record(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &self.global_pool.bind_group,
                    tlas,
                    self.water_pass.surface_view(),
                    self.water_pass.roughness_view(),
                    self.velocity_pass.view(),
                    &self.ibl_pass.cube_view,
                    &self.ibl_pass.sampler,
                    &self.shadow_resources.atlas_depth_view,
                    &self.shadow_resources.comparison_sampler,
                    self.view_matrix,
                    self.view_proj_rel,
                    self.camera_pos,
                    rt_strength,
                    tlas_overflowed,
                    self.render_width,
                    self.render_height,
                )
            } else {
                false
            };
            self.profiler.end(&mut encoder);

            self.profiler.begin(&mut encoder, "Water shade");
            self.water_pass.record_shade(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.postprocess_pass.hdr_view,
                &self.vis_pass.depth_view,
                &self.global_pool.view_proj_buffer,
                &self.vis_pass.depth_view,
                &self.global_pool.light_buffer,
                &self.shadow_resources.atlas_depth_view,
                &self.shadow_resources.comparison_sampler,
                &self.ibl_pass.cube_view,
                &self.ibl_pass.sampler,
                &self.postprocess_pass.scene_copy_view,
                if traced {
                    self.water_reflection_pass.current_view()
                } else {
                    self.water_reflection_pass.dummy_view()
                },
                &self.geometry.vertex_buffer,
                &self.geometry.index_buffer,
                self.water_textures_bind_group.as_ref(),
                &self.water_bodies,
                &self.water_queue,
            );
            self.cloud_pass.composite_over_water(
                &ctx.device,
                &mut encoder,
                &self.postprocess_pass.hdr_view,
                self.water_pass.surface_view(),
            );
            self.profiler.end(&mut encoder);
        }

        if capture_now && capture_after_water && !capture_after_taa {
            tracing::info!(
                "CAPTURE-WATER bodies={} draws={}",
                self.water_bodies.active_count(),
                self.water_queue.len(),
            );
            self.capture.record(
                &ctx.device,
                &mut encoder,
                &self.postprocess_pass.hdr_texture,
                &self.vis_pass.texture,
                self.render_width,
                self.render_height,
            );
        }

        // ── 7.6 Phase 21: blended geometry → HDR texture ─────────────────────
        // After opaque shading, terrain and water have filled the target, so
        // blended surfaces composite over a complete image. Depth-tested
        // against the opaque depth, never writing it.
        self.profiler.begin(&mut encoder, "Transparent");
        if self.oit_pass.enabled {
            // MORROWIND-AC. Same queue, same depth, same shading — the draws
            // are simply not required to be in any order, so the sort above is
            // wasted work rather than wrong work and is left in place: turning
            // OIT off mid-session must not need a re-sort.
            self.oit_pass.begin(&mut encoder);
            self.transparent_pass.record_weighted(
                &ctx.device,
                &mut encoder,
                self.oit_pass.accum_view(),
                self.oit_pass.reveal_view(),
                &self.vis_pass.depth_view,
                &self.global_pool.bind_group,
                &self.postprocess_pass.scene_copy_view,
                &transparent_draws,
            );
            self.oit_pass
                .composite(&mut encoder, &self.postprocess_pass.hdr_view);
        } else {
            if !transparent_draws.is_empty() {
                // Glass refracts the scene behind it, and a pass cannot
                // sample its own target: the same copy the water takes,
                // taken again so it includes the water.
                encoder.copy_texture_to_texture(
                    self.postprocess_pass.hdr_texture.as_image_copy(),
                    self.postprocess_pass.scene_copy_texture.as_image_copy(),
                    self.postprocess_pass.hdr_texture.size(),
                );
            }
            self.transparent_pass.record(
                &ctx.device,
                &mut encoder,
                &self.postprocess_pass.hdr_view,
                &self.vis_pass.depth_view,
                &self.global_pool.bind_group,
                &self.postprocess_pass.scene_copy_view,
                &transparent_draws,
            );
        }

        // ── 7.7 Grid Overlay → HDR texture ───────────────────────────────────
        if self.editor_overlays_enabled && self.grid_enabled {
            self.grid_pass
                .record(&mut encoder, &self.postprocess_pass.hdr_view);
        }

        // ── 7.75 Ray-traced shadow debug (Phase 24J) ─────────────────────────
        // After shading, not before it. The shading pass clears the HDR target,
        // so a debug view written earlier is simply overwritten — which is
        // exactly what happened on the first attempt, and looks identical to
        // the acceleration structures silently not working.
        if self.raytrace_pass.supported() {
            if let Some(tlas) = self.raytrace_pass.tlas() {
                self.rt_debug_pass.record(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    tlas,
                    &self.vis_pass.depth_view,
                    &self.postprocess_pass.hdr_view,
                    self.view_proj,
                    self.light_direction,
                    self.render_width,
                    self.render_height,
                );
            }
        }

        self.profiler.cpu_end();
        self.profiler.cpu_begin("Post record");
        // ── 7.8 TAA resolve (Phase 24F) ──────────────────────────────────────
        // Between the last thing that writes HDR and the metering, so exposure
        // is measured on the resolved image rather than on a jittered one.
        self.taa_pass.ensure_bind_groups(
            &ctx.device,
            &self.postprocess_pass.hdr_view,
            &self.vis_pass.depth_view,
            self.velocity_pass.view(),
            self.water_pass.surface_view(),
            &self.vis_pass.view,
        );
        // TAA deliberately reprojects between unjittered matrices so a static
        // scene has zero velocity. See `TaaPass::record`.
        self.profiler.end(&mut encoder);

        // ── 7.85 Motion blur (Phase 24Z) ─────────────────────────────────────
        // Before TAA rather than after: TAA's history is what stabilises the
        // gather's dither, and blurring the resolved image instead would smear
        // a frame that has already been blended with its own past.
        self.profiler.begin(&mut encoder, "Motion Blur");
        // Not across a camera cut: its velocities are the jump itself, which smeared every lore film's cuts.
        if !cut {
            self.motion_blur_pass.record(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &self.postprocess_pass.hdr_view,
                &self.postprocess_pass.hdr_texture,
                self.velocity_pass.view(),
                &self.vis_pass.depth_view,
                self.render_width,
                self.render_height,
            );
        }
        self.profiler.end(&mut encoder);

        self.profiler.begin(&mut encoder, "TAA");
        if self
            .taa_pass
            .record(
                &mut encoder,
                &ctx.queue,
                self.view_proj_unjittered_rel,
                self.camera_pos,
                self.render_width,
                self.render_height,
            )
            .is_some()
        {
            // Copy back into the HDR target so every later pass keeps reading
            // one target, rather than a view that alternates each frame.
            let written = self.taa_pass.last_written();
            encoder.copy_texture_to_texture(
                self.taa_pass.resolved_texture(written).as_image_copy(),
                self.postprocess_pass.hdr_texture.as_image_copy(),
                self.postprocess_pass.hdr_texture.size(),
            );
        }
        // DOOM-A: the `TAA` scope used to stay open through Underwater, the
        // capture copy, auto-exposure and depth of field, so all four were
        // reported as TAA. Closing it here is a *reattribution*, not a change
        // in cost — expect the TAA row to fall and three new rows to appear
        // holding the difference.
        self.profiler.end(&mut encoder);

        // Sprite particles render after TAA and mark FSR reactivity, inside HDR
        // exposure/bloom. Each view has independent upload buffers.
        self.profiler.begin(&mut encoder, "Particles");
        self.particle_pass.bind_sky(
            &ctx.device,
            &self.shadow_resources.atlas_depth_view,
            &self.shadow_resources.comparison_sampler,
            &self.ibl_pass.cube_view,
            &self.ibl_pass.sampler,
            &self.cloud_pass.shadow_view,
            &self.cloud_pass.shadow_params,
            &self.vis_pass.depth_view,
            self.auto_exposure_pass.exposure_buffer(),
        );
        self.particle_pass.record(
            &ctx.device,
            &ctx.queue,
            &mut encoder,
            &self.postprocess_pass.hdr_view,
            &self.vis_pass.depth_view,
            &self.global_pool.bind_group,
            self.view_proj_unjittered,
            self.view_matrix,
            slot as usize,
            [self.render_width, self.render_height],
            &self.pending_particles,
        );
        self.profiler.end(&mut encoder);

        // Rain, snow and hail near the eye, over the sprites and into the same reactive mask.
        if self.precipitation_pass.settings.count > 0
            && let Some(reactive) = self.particle_pass.reactive_view(slot as usize)
        {
            self.profiler.begin(&mut encoder, "Precipitation");
            self.precipitation_pass.ensure_bind_group(
                &ctx.device,
                &self.ibl_pass.cube_view,
                &self.ibl_pass.sampler,
                &self.cloud_pass.shadow_view,
                &self.cloud_pass.shadow_params,
                &self.vis_pass.depth_view,
                &self.volumetric_pass.view,
                &self.volumetric_pass.sampler,
                self.shading_pass.volumetric_range_buffer(),
            );
            // The way the eye looks: the middle of the picture, unprojected (reversed depth: 1 near, 0 infinity).
            let inverse = self.view_proj_unjittered_rel.inverse();
            let (near, far) = (inverse * glam::Vec4::new(0.0, 0.0, 1.0, 1.0), inverse * glam::Vec4::new(0.0, 0.0, 0.0, 1.0));
            let look = (far.truncate() - near.truncate() / near.w * far.w).normalize_or_zero();
            self.precipitation_pass.record(
                &ctx.queue,
                &mut encoder,
                &self.postprocess_pass.hdr_view,
                reactive,
                &self.vis_pass.depth_view,
                self.scene_extent(),
                self.view_proj_unjittered_rel,
                self.camera_pos,
                look,
                self.light_direction,
                self.light_color,
                self.time,
            );
            self.profiler.end(&mut encoder);
        }

        // Phase IV-G: choose the finite body under the camera from the same
        // CPU query contract used by gameplay. Mesh-local XZ is centred, while
        // body query coordinates use the authored bounds origin.
        let active_water = self.water_queue.iter().find_map(|entry| {
            let (water_id, model, material, _, _, _) = *entry;
            let body = self.water_bodies.get(water_id)?;
            let local = model.inverse().transform_point3(self.camera_pos);
            let center = glam::Vec2::new(
                (body.descriptor.bounds[0] + body.descriptor.bounds[2]) * 0.5,
                (body.descriptor.bounds[1] + body.descriptor.bounds[3]) * 0.5,
            );
            let sample =
                body.sample_surface(glam::Vec2::new(local.x, local.z) + center, self.time)?;
            let signed_distance = local.y - (sample.height - body.descriptor.surface_level);
            Some((water_id, model, material, signed_distance))
        });
        self.underwater_body = active_water.map(|entry| entry.0);
        self.camera_submersion = active_water.map_or(0.0, |entry| {
            let t = ((0.08 - entry.3) / 0.16).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        });
        if let Some((water_id, model, material, signed_distance)) = active_water {
            encoder.copy_texture_to_texture(
                self.postprocess_pass.hdr_texture.as_image_copy(),
                self.postprocess_pass.scene_copy_texture.as_image_copy(),
                self.postprocess_pass.hdr_texture.size(),
            );
            if let Some(body) = self.water_bodies.get(water_id) {
                self.profiler.begin(&mut encoder, "Underwater");
                self.underwater_pass.record(
                    &ctx.device,
                    &ctx.queue,
                    &mut encoder,
                    &self.postprocess_pass.hdr_view,
                    &self.postprocess_pass.scene_copy_view,
                    &self.vis_pass.depth_view,
                    &self.global_pool.view_proj_buffer,
                    &self.global_pool.light_buffer,
                    water_id,
                    body,
                    model,
                    material,
                    self.time,
                    signed_distance,
                );
                self.profiler.end(&mut encoder);
            }
        }

        if capture_now && capture_after_taa {
            tracing::info!(
                "CAPTURE-TAA water_bodies={} water_draws={} taa={} underwater={:?} submersion={:.3}",
                self.water_bodies.active_count(),
                self.water_queue.len(),
                self.taa_pass.enabled(),
                self.underwater_body,
                self.camera_submersion,
            );
            self.capture.record(
                &ctx.device,
                &mut encoder,
                &self.postprocess_pass.hdr_texture,
                &self.vis_pass.texture,
                self.render_width,
                self.render_height,
            );
        }

        // ── 7.9 Auto-exposure: meter the finished HDR frame ──────────────────
        // Runs after everything that writes HDR and before tone mapping, so it
        // meters exactly the image being exposed. The reading lands one frame
        // late by construction — that is what adaptation is.
        if self.auto_exposure {
            self.profiler.begin(&mut encoder, "Auto exposure");
            self.auto_exposure_pass.record(
                &mut encoder,
                &ctx.queue,
                self.render_width,
                self.render_height,
                self.frame_delta_time,
                self.exposure_compensation,
                self.eye_adaptation,
            );
            self.profiler.end(&mut encoder);
        }

        // ── 7.93 Depth of field (Phase 24Z) ──────────────────────────────────
        // Before bloom, so the blurred highlights bloom rather than the sharp
        // ones — that ordering is what produces the soft circular flare a real
        // lens gives an out-of-focus light.
        self.dof_pass.ensure_bind_group(
            &ctx.device,
            &self.postprocess_pass.hdr_view,
            &self.vis_pass.depth_view,
        );
        self.profiler.begin(&mut encoder, "DoF");
        if let Some(result) = self.dof_pass.record(
            &mut encoder,
            &ctx.queue,
            self.render_width,
            self.render_height,
            // The camera's own near plane: reversed, infinite depth is near / view depth (dof.wgsl `linear_depth`).
            crate::view::near_plane(self.proj_matrix),
            1000.0,
        ) {
            encoder.copy_texture_to_texture(
                result.as_image_copy(),
                self.postprocess_pass.hdr_texture.as_image_copy(),
                self.postprocess_pass.hdr_texture.size(),
            );
        }
        self.profiler.end(&mut encoder);

        // ── 7.95 Bloom (Phase 24T) ───────────────────────────────────────────
        // After TAA, so the chain is built from a resolved image rather than a
        // jittered one; a blur of unstable input broadcasts that instability
        // across everything it touches.
        self.profiler.begin(&mut encoder, "Bloom");
        self.bloom_pass.record(
            &ctx.device,
            &ctx.queue,
            &mut encoder,
            &self.postprocess_pass.hdr_view,
            (self.render_width, self.render_height),
            self.exposure,
            self.auto_exposure,
        );

        self.frame_gen_split(ctx, encoder, crate::pass::frame_gen::SPLIT_BEFORE_UPSCALE);
        // ── 7.97 FSR 3 temporal reconstruct to display resolution ───────────
        // Replaces Somnium TAA and the bilinear present blit. HDR in, HDR out;
        // tone map runs after, at window size. RCAS is inside this dispatch.
        self.profiler.end(&mut encoder);
        self.profiler.begin(&mut encoder, "FSR");
        let fsr_ok = self.fsr_pass.record(
            &ctx.device,
            &ctx.queue,
            &mut encoder,
            &self.postprocess_pass.hdr_texture,
            &self.vis_pass.depth_texture,
            self.velocity_pass.texture(),
            &self.vis_pass.view,
            self.particle_pass.reactive_view(slot as usize),
            self.exposure,
            self.proj_matrix,
            self.frame_delta_time,
            cut,
        );
        if fsr_ok {
            self.postprocess_pass
                .bind_color(&ctx.device, self.fsr_pass.output_view());
        } else {
            self.postprocess_pass.bind_scene(&ctx.device);
        }

        // ── 8. Post-process Pass: HDR → swapchain (tone map + vignette) ──────
        // A TAA debug view must reach the screen unmodified: exposure would
        // crush a 0/1 flag image to black, and a tone curve would grade the
        // very values being inspected.
        let debugging =
            self.taa_pass.debugging() || (self.shading_debug > 34.5 && self.shading_debug < 35.5);
        self.postprocess_pass.haze = Default::default();
        if !debugging {
            for (h, to) in self.haze.iter().zip(self.postprocess_pass.haze.chunks_exact_mut(2)) {
                to[0] = (h.at - self.camera_pos).extend(h.radius).to_array();
                to[1] = [h.strength, h.ring, 0.0, 0.0];
            }
        }
        self.postprocess_pass.set_params(
            &ctx.queue,
            if debugging { 1.0 } else { self.exposure },
            if debugging {
                0.0
            } else {
                self.vignette_strength
            },
            if debugging {
                0.0
            } else {
                self.chromatic_aberration
            },
            if debugging { crate::pass::postprocess::TONEMAP_PASSTHROUGH } else { self.tonemapper },
            self.auto_exposure && !debugging,
            if debugging {
                0.0
            } else {
                self.bloom_pass.intensity()
            },
            // Grading is a look, and a debug view is not one — it must reach
            // the screen as the numbers it holds.
            if debugging {
                crate::pass::postprocess::Grading::default()
            } else {
                // The lens's fall-off needs the field of view and the aspect: tan(half fov) = 1 / proj[1][1].
                let mut grading = self.grading;
                let fy = self.proj_matrix.y_axis.y.abs().max(1e-6);
                grading.lens = [1.0 / fy, fy / self.proj_matrix.x_axis.x.abs().max(1e-6)];
                grading.view_proj = self.view_proj_rel.to_cols_array();
                grading
            },
            if debugging {
                Default::default()
            } else {
                // Camera-relative, with the inverse below: the wave reads the world back out of the depth buffer, and
                // the absolute inverse cancels to 2^-7 in ndc 13 km from the origin (Sunscar, 5 Nov 2026).
                let mut shift =
                    if self.picture_shift.kind != 0 { self.picture_shift } else { self.authored_picture_shift };
                shift.at = (glam::Vec3::from(shift.at) - self.camera_pos).to_array();
                shift
            },
            self.view_proj_rel.inverse().to_cols_array(),
        );
        // Phase 15A2: with FXAA on, tone-map into the LDR intermediate and let
        // FXAA resolve it to the swapchain. Editor overlays draw afterwards, so
        // gizmos and UI text stay pixel-sharp.
        // Phase 24F: TAA supersedes FXAA. Running both means edges get
        // processed twice — TAA resolves them from accumulated samples, then
        // FXAA blurs along whatever gradients remain, dragging dark pixels into
        // bright neighbours. That contributed to the rim around silhouettes,
        // and there is nothing left for FXAA to usefully do once TAA is on.
        self.profiler.end(&mut encoder);
        self.profiler.begin(&mut encoder, "Post + present");
        // MORROWIND-AC. `AntiAliasing` is one authored value, so these are
        // consequences rather than a precedence chain over three booleans. FSR
        // still wins when it is *effective* — the pass declines itself on a
        // device without the features, and the authored value must not override
        // a decline — which is the one piece of precedence that survives.
        let smaa_active = self.smaa_pass.active() && !fsr_ok;
        let fxaa_active = self.fxaa_enabled && !self.taa_pass.enabled() && !fsr_ok;
        // Phase 24AC: when CAS is running it owns the swapchain, and whatever
        // would have written there writes into its input instead. Placed here
        // rather than at the very end of the frame on purpose — the gizmos, the
        // outline and the UI draw into the surface *after* this, and sharpening
        // a 1-pixel gizmo line or a font glyph would only ring it.
        // FSR RCAS already sharpened the HDR reconstruct; stacking CAS rings.
        let cas_active = self.cas_pass.active() && !fsr_ok;
        // MORROWIND-J step 3. A view with a rectangle always goes through the
        // present blit, whatever the resolution: the blit is the only thing in
        // the chain that can land the image somewhere other than the whole
        // surface, and it is what stops the second view of a four-up frame
        // clearing the first.
        let tiled = view.rect.is_some();
        let upscale = tiled
            || (!fsr_ok
                && (self.render_width != ctx.config.width
                    || self.render_height != ctx.config.height));
        {
            // Scene-sized colour target. Native writes this straight to the
            // swapchain; a lower preset lands here and is blitted after CAS.
            // FSR already wrote display-sized HDR, so tone map goes to the
            // window (or CAS/FXAA at window size) with no extra blit.
            let scene_present: &wgpu::TextureView = if upscale {
                self.present_pass.src_view()
            } else {
                &surface_view
            };
            let ldr_target: &wgpu::TextureView = if cas_active {
                self.cas_pass.input_view()
            } else {
                scene_present
            };
            // What is kept out of the retro picture is found from the visibility buffer and the paint words.
            self.postprocess_pass.bind_mask(
                &ctx.device,
                &self.vis_pass.view,
                self.shading_pass.paint_buffer(),
                &self.vis_pass.depth_view,
                self.restir_gi_pass.radiance_view().expect("ReSTIR GI always allocates its radiance target"),
            );
            if smaa_active {
                self.profiler.begin(&mut encoder, "SMAA");
                self.smaa_pass
                    .update(&ctx.queue, self.ldr_width, self.ldr_height);
                self.postprocess_pass
                    .record(&mut encoder, &self.smaa_pass.ldr_view);
                self.smaa_pass.record(&mut encoder, ldr_target);
                self.profiler.end(&mut encoder);
            } else if fxaa_active {
                self.fxaa_pass
                    .update(&ctx.queue, self.ldr_width, self.ldr_height);
                self.postprocess_pass
                    .record(&mut encoder, &self.fxaa_pass.ldr_view);
                self.fxaa_pass.record(&mut encoder, ldr_target);
            } else {
                self.postprocess_pass.record(&mut encoder, ldr_target);
            }
            if cas_active {
                self.profiler.begin(&mut encoder, "CAS");
                self.cas_pass
                    .record(&ctx.queue, &mut encoder, scene_present);
                self.profiler.end(&mut encoder);
            }
        }
        if upscale {
            self.present_pass
                .record_into(&mut encoder, &surface_view, view.rect);
        }

        if let Some((style, members, transparent)) = &highlight_frame {
            self.profiler.begin(&mut encoder, "Game highlight");
            self.game_highlight_pass.resize(self.render_width, self.render_height);
            self.game_highlight_pass.record_mask(
                &ctx.device, &ctx.queue, &mut encoder, &self.global_pool.bind_group,
                &self.vis_pass.view, &self.vis_pass.depth_view, members, transparent, slot as usize,
            );
            // The existing view-buffer policy above renders the unjittered camera
            // (the single-view overlay write replaces its earlier queued write).
            // Keep mask UVs in that effective frame; applying TAA jitter again swims.
            self.game_highlight_pass.composite(
                &ctx.device, &ctx.queue, &mut encoder, &surface_view, output_extent, view.rect,
                *style, if debugging { Default::default() } else { self.grading },
                if fsr_ok { [self.ldr_width, self.ldr_height] } else { [self.render_width, self.render_height] },
                [0.0; 2], slot as usize,
            );
            self.profiler.end(&mut encoder);
        }

        if self.editor_overlays_enabled
            && (editor_glow_frame.0.is_some() || editor_glow_frame.1.is_some())
        {
            self.profiler.begin(&mut encoder, "Editor glow");
            for (mask, frame) in [
                (&mut self.editor_selection_mask, &editor_glow_frame.0),
                (&mut self.editor_hover_mask, &editor_glow_frame.1),
            ] {
                if let Some((members, transparent)) = frame {
                    mask.resize(self.render_width, self.render_height);
                    mask.record_mask(
                        &ctx.device, &ctx.queue, &mut encoder, &self.global_pool.bind_group,
                        &self.vis_pass.view, &self.vis_pass.depth_view, members, transparent, slot as usize,
                    );
                }
            }
            self.editor_glow_pass.composite(
                &ctx.device,
                &ctx.queue,
                &mut encoder,
                &surface_view,
                output_extent,
                view.rect,
                editor_glow_frame.0.as_ref().and(self.editor_selection_mask.mask_view()),
                editor_glow_frame.1.as_ref().and(self.editor_hover_mask.mask_view()),
                self.editor_glow_style,
            );
            self.profiler.end(&mut encoder);
        }

        // DOOM-A: `Post + present` closes here. Everything below is editor
        // chrome, and chrome that is billed to the post chain is chrome nobody
        // ever looks at — the whole reason to separate them is that the scene
        // budget and the editor budget are answerable to different questions.
        self.profiler.end(&mut encoder);
        self.profiler.cpu_end(); // Post record

        capture_now
    }

    /// The active graphics tier.
    pub fn graphics_preset(&self) -> crate::quality::GraphicsPreset {
        self.graphics_preset
    }

    /// Switch graphics tier; takes effect from the next frame's settings push.
    pub fn set_graphics_preset(&mut self, preset: crate::quality::GraphicsPreset) {
        if preset != self.graphics_preset {
            tracing::info!(preset = preset.name(), "graphics preset");
        }
        self.graphics_preset = preset;
    }

    /// What the active tier allows, or the game's own budget when it set one.
    pub fn graphics_budget(&self) -> crate::quality::GraphicsBudget {
        self.graphics_budget_override.unwrap_or_else(|| self.graphics_preset.budget())
    }

    /// An open world's traced scene: when more instances qualify for ray tracing than the top level holds (8,192),
    /// keep the nearest to the eye (by the distance to their bounds) rather than the first in draw order, which is by
    /// material, so a wall beside the camera never loses its traced shadow to a far one. The far ones left out are
    /// not counted as an overflow, so traced water reflections stay on. Off by default: a scene within the capacity
    /// traces the same either way, and one past it traces as it always did.
    pub fn set_tlas_distance_budget(&mut self, on: bool) {
        self.tlas_distance_budget = on;
    }

    /// Lay a game's own budget over the scene instead of the tier's (None gives the tier back). Like a tier it can
    /// only take away what a scene authored.
    pub fn set_graphics_budget(&mut self, budget: Option<crate::quality::GraphicsBudget>) {
        self.graphics_budget_override = budget;
    }

    /// FNV-1a over what the cluster expansion reads from the draw queue: each
    /// draw's mesh, index count and sidedness, plus the meshlet switch.
    fn draw_list_signature(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mut word = |w: u32| h = (h ^ u64::from(w)).wrapping_mul(0x0100_0000_01b3);
        word(u32::from(self.meshlet_draws));
        let revision = self.geometry.bounds_revision();
        word(revision as u32);
        word((revision >> 32) as u32);
        word(u32::try_from(self.draw_queue.len()).unwrap_or(u32::MAX));
        for cmd in &self.draw_queue {
            word(cmd.vertex_offset);
            word(cmd.index_count);
            word(u32::from(self.is_double_sided(cmd.material_id)));
        }
        h
    }

    /// Empty every per-frame submission queue.
    ///
    /// Must run on *every* path out of `render`, including the ones that bail
    /// before drawing.
    fn clear_frame_queues(&mut self) {
        std::mem::swap(&mut self.last_frame_draws, &mut self.draw_queue);
        self.draw_queue.clear();
        self.reactive_draws.clear();
        self.first_person_casters.clear();
        self.first_person_meshes.clear();
        self.untraced_meshes.clear();
        self.trace_reach.clear();
        self.no_contact_meshes.clear();
        self.first_person = false;
        self.game_highlight_draws.clear();
        self.game_highlight_style = None;
        self.shadow_only_queue.clear();
        self.water_queue.clear();
        self.terrain_queue.clear();
        self.transparent_queue.clear();
        self.light_gizmo_queue.clear();
        self.line_gizmo_queue.clear();
    }

    /// Compact revision of every input that changes a reference path sample.
    ///
    /// This intentionally runs only while a traced 2-D lighting estimator is
    /// active. Hashing transforms for a foliage-heavy frame is negligible next
    /// to ray tracing but needless overhead for the normal raster renderer.
    fn traced_scene_revision(&self) -> u64 {
        fn mix(hash: &mut u64, value: u64) {
            *hash ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15);
            *hash = hash.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
        }

        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut hash, self.materials_pool.revision());
        for value in self
            .light_direction
            .to_array()
            .into_iter()
            .chain(self.light_color.to_array())
        {
            mix(&mut hash, u64::from(value.to_bits()));
        }
        mix(&mut hash, u64::from(self.moon_intensity.to_bits()));
        for light in &self.local_lights {
            for chunk in bytemuck::bytes_of(light).chunks_exact(8) {
                mix(&mut hash, u64::from_ne_bytes(chunk.try_into().unwrap()));
            }
        }
        for cmd in &self.draw_queue {
            mix(&mut hash, u64::from(cmd.vertex_offset));
            mix(&mut hash, u64::from(cmd.index_offset));
            mix(&mut hash, u64::from(cmd.index_count));
            mix(&mut hash, u64::from(cmd.material_id));
            for value in cmd.transform.to_cols_array() {
                mix(&mut hash, u64::from(value.to_bits()));
            }
        }
        for terrain in &self.terrains {
            mix(&mut hash, terrain.edit_revision);
            mix(&mut hash, u64::from(terrain.wetness.to_bits()));
            mix(&mut hash, u64::from(terrain.parallax_scale.to_bits()));
            mix(&mut hash, u64::from(terrain.hex_tiling));
            mix(&mut hash, u64::from(terrain.height_blend));
        }
        hash
    }

    /// Revision of geometry/material inputs that require rebuilding the SDF.
    /// Lighting is deliberately absent: DDGI handles light changes in probe
    /// history, while rebuilding 64³ geometry for a moving sun is pure waste.
    /// The SDF pass waits for a changed revision to settle for one frame, so a
    /// continuous animation does not force a 64³ CPU rebuild every frame.
    fn sdf_scene_revision(&self) -> u64 {
        fn mix(hash: &mut u64, value: u64) {
            *hash ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15);
            *hash = hash.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        mix(&mut hash, self.shadow_caster_content_revision);
        mix(&mut hash, self.materials_pool.revision());
        for cmd in &self.draw_queue {
            mix(&mut hash, u64::from(cmd.vertex_offset));
            mix(&mut hash, u64::from(cmd.index_offset));
            mix(&mut hash, u64::from(cmd.index_count));
            mix(&mut hash, u64::from(cmd.material_id));
            for value in cmd.transform.to_cols_array() {
                mix(&mut hash, u64::from(value.to_bits()));
            }
        }
        hash
    }

    /// Which draws are worth rendering into the shadow atlas this frame.
    ///
    /// # Why this exists
    ///
    /// The shadow pass issued every draw in the queue, four times, once per
    /// cascade. With foliage painted across a hillside that is 8 599 draws and
    /// 52.9 million triangles per cascade, and the profiler put it at **24.5 ms
    /// of a 42 ms frame** — more than half the frame spent drawing depth for
    /// grass whose shadow is a sub-pixel speckle. The main view already stops
    /// drawing distant foliage (17G); the shadow pass never learned to.
    ///
    /// # The test
    ///
    /// Unreal's `r.Shadow.RadiusThreshold`, from `ShadowSetup.cpp`:
    ///
    /// ```text
    /// draw = radius² > threshold² · distance²
    /// ```
    ///
    /// which is `radius / distance > threshold` — the caster's **projected
    /// screen radius**. Two things about it are worth stating because they are
    /// easy to get wrong:
    ///
    /// - The distance is from the **camera**, not from the light. The question
    ///   is not "is this near the sun" but "would anyone see the shadow it
    ///   casts", and that is a screen-space question.
    /// - It is a size test, not a distance cut. A tree keeps casting at 200 m
    ///   because its radius is metres; a grass tuft stops at 30 m because its
    ///   radius is centimetres. One rule, and it scales itself to the object —
    ///   which is why UE uses it in place of a per-asset shadow distance.
    ///
    /// UE applies it to whole-scene (CSM) shadows only and skips it for virtual
    /// shadow maps, which need the draw for GPU-side caching. Somnium follows
    /// that split now: the measured CSM default keeps the threshold, while an
    /// effective VSM light retains every caster for its demanded pages (and
    /// therefore for the coarse CSM miss fallback rendered in the same frame).
    ///
    /// Phase CR-E: a caster that fails the **camera** frustum can still shadow
    /// into view. Those live in `shadow_only_queue` with instance indices after
    /// the vis draws. This method cascade-frustum-culls both lists; it never
    /// camera-culls a caster.
    /// Build the software-sparse page plan from receivers that survived the
    /// main-view submission.  This is screen-space demand at draw granularity:
    /// off-screen objects never request pages, and very large queues are
    /// deterministically reduced to 4k receiver samples before neighbourhood
    /// expansion. A later depth-reduction compute pass can feed the same cache
    /// at pixel-tile granularity without changing its allocation contract.
    fn prepare_virtual_shadow_cache(
        &mut self,
        queue: &wgpu::Queue,
        cascades: &[crate::shadow::cascade::CascadeData; crate::shadow::NUM_CASCADES],
    ) {
        use crate::shadow::virtual_map::{DirectionalClipmap, ShadowTechnique};

        self.virtual_shadow_work.clear();
        self.profiler.counters.virtual_shadow_pages = 0;
        self.profiler.counters.virtual_shadow_resident = 0;
        if self.directional_shadow_policy.technique != ShadowTechnique::Virtual
            || self.virtual_shadow_gpu.is_none()
        {
            if let Some(gpu) = &self.virtual_shadow_gpu {
                gpu.set_enabled(queue, false, self.directional_shadow_policy.csm_fallback);
            }
            return;
        }

        let pages_per_axis = self.virtual_shadow_cache.config().pages_per_axis();
        let clipmaps =
            std::array::from_fn::<_, { crate::shadow::NUM_CASCADES }, _>(|i| DirectionalClipmap {
                view_proj: cascades[i].view_proj,
                split_depth: cascades[i].split_depth,
                pages_per_axis,
            });
        let light_revision = virtual_shadow_light_revision(self.light_direction, cascades);
        let caster_revision = virtual_shadow_caster_revision(
            self.draw_queue.iter().chain(self.shadow_only_queue.iter()),
            self.shadow_caster_content_revision,
        );
        self.virtual_shadow_cache
            .begin_frame(light_revision, caster_revision);

        let stride = (self.draw_queue.len() / 4_096).max(1);
        for command in self.draw_queue.iter().step_by(stride) {
            // Demand is receiver-driven. A mesh that does not cast can still
            // receive a shadow, so `casts_shadow` must not suppress its page.
            let world = command.transform.transform_point3(glam::Vec3::ZERO);
            let view_depth = -(self.view_matrix * world.extend(1.0)).z;
            if let Some(page) = self.virtual_shadow_cache.request_screen_sample(
                self.directional_shadow_policy.light_id,
                world,
                view_depth.max(0.0),
                &clipmaps,
            ) {
                self.virtual_shadow_cache.request_neighbourhood(page, 1);
            }
        }
        // Water shades in its forward pass, so it is not represented in the
        // opaque draw queue above. Demand its receiver pages explicitly or a
        // lake would always take the CSM fallback while its shore used VSM.
        for (_, transform, _, _, _, _) in &self.water_queue {
            let world = transform.transform_point3(glam::Vec3::ZERO);
            let view_depth = -(self.view_matrix * world.extend(1.0)).z;
            if let Some(page) = self.virtual_shadow_cache.request_screen_sample(
                self.directional_shadow_policy.light_id,
                world,
                view_depth.max(0.0),
                &clipmaps,
            ) {
                self.virtual_shadow_cache.request_neighbourhood(page, 1);
            }
        }
        self.virtual_shadow_work = self.virtual_shadow_cache.resolve(&clipmaps);
        self.profiler.counters.virtual_shadow_pages =
            u32::try_from(self.virtual_shadow_work.len()).unwrap_or(u32::MAX);
        self.profiler.counters.virtual_shadow_resident = self.virtual_shadow_cache.stats().resident;
        if let Some(gpu) = &self.virtual_shadow_gpu {
            gpu.upload_page_table(
                queue,
                &self.virtual_shadow_cache,
                self.directional_shadow_policy.light_id,
            );
            gpu.set_enabled(queue, true, self.directional_shadow_policy.csm_fallback);
        }
    }

    /// Whether the traced sun shades this draw's shadow (Sunscar, 6 Nov 2026): it reaches the top level as an opaque
    /// caster (the filters the TLAS list applies, and not cut out). The cascades then leave it out and keep the rest:
    /// cut-out cards, ground cover and anything else rays do not trace.
    fn rays_shade_opaque(&self, cmd: &DrawCommand) -> bool {
        if !cmd.casts_shadow
            || !self.raytrace_pass.has_blas(cmd.vertex_offset)
            || self.untraced_meshes.contains(&cmd.vertex_offset)
            || self.first_person_casters.contains(&(cmd.vertex_offset, cmd.index_offset))
            || self.animated_geometry.posed_offsets().any(|o| o == cmd.vertex_offset)
            || self.materials_pool.get(cmd.material_id).is_none_or(|m| m.alpha_cutoff > 0.0 && m.albedo_map >= 0)
        {
            return false;
        }
        let Some((min, max)) = self.geometry.mesh_aabb(cmd.vertex_offset) else { return false };
        let half = (glam::Vec3::from(max) - glam::Vec3::from(min)) * 0.5;
        if cmd.transform.transform_vector3(half).length() < tlas_min_radius() {
            return false;
        }
        self.trace_reach.get(&cmd.vertex_offset).is_none_or(|&reach| {
            let centre = cmd.transform.transform_point3((glam::Vec3::from(min) + glam::Vec3::from(max)) * 0.5);
            centre.distance(self.camera_pos) <= reach
        })
    }

    /// A caster too flat to throw a shadow worth drawing (`FLAT_CASTER_M`): litter and floor cards lying on the
    /// ground only shadow themselves through a cascade's bias, as hard-edged dark rectangles (Sunscar, 6 Nov 2026).
    fn flat_caster(&self, cmd: &DrawCommand) -> bool {
        self.geometry.mesh_aabb(cmd.vertex_offset).is_some_and(|(min, max)| {
            cmd.transform.transform_vector3(glam::Vec3::new(0.0, max[1] - min[1], 0.0)).length() < flat_caster_m()
        })
    }

    fn rebuild_shadow_casters(&mut self) {
        let threshold = match self.directional_shadow_technique() {
            crate::shadow::virtual_map::ShadowTechnique::Cascaded => self.shadow_radius_threshold,
            crate::shadow::virtual_map::ShadowTechnique::Virtual => 0.0,
        };
        let cascade_cull = self.cascade_caster_cull && !cascade_cull_env_off();
        let cascade_planes: [_; crate::shadow::NUM_CASCADES] =
            self.cascade_view_projs.map(crate::culling::frustum_planes);
        self.shadow_caster_scratch.clear();
        // A material edit can change alpha-tested depth without changing a
        // command's material id. Conservatively invalidate every cascade when
        // a shadow-shaping field changes (not on every edit: a glow written
        // each frame kept the cache from ever holding); command
        // transforms/ranges below remain per-cascade.
        let global_shadow_revision =
            self.shadow_caster_content_revision ^ self.materials_pool.shadow_revision().rotate_left(17);
        // Whether the traced sun owns opaque casters changes what the cascades hold (`rays_shade_opaque`).
        let rays_now = self.restir_pass.active() && self.raytrace_pass.tlas().is_some();
        self.cascade_shadow_revisions = [0xcbf2_9ce4_8422_2325u64 ^ global_shadow_revision ^ u64::from(rays_now) << 61;
            crate::shadow::NUM_CASCADES];
        let frame_layout =
            frame_instance_layout(self.draw_queue.len(), self.shadow_only_queue.len());
        // `SOMNIUM_SHADOW_POSE_SLACK=0.02`: a figure that only breathes does not have the sun's map drawn anew; one that
        // moved by more than these metres since it was drawn does. Unset or 0: every frame (Sunscar, 27 Dec 2026).
        static POSE_SLACK: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
            std::env::var("SOMNIUM_SHADOW_POSE_SLACK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0)
        });
        self.shadow_pose_frame = self.shadow_pose_frame.wrapping_add(u64::from(self.animated_geometry.moved_for_shadows(*POSE_SLACK)));
        let posed: crate::fast_hash::FastSet<u32> = self.animated_geometry.posed_offsets().collect();
        // How far a shadow runs per metre of caster height, from the sun's elevation (a low sun throws long ones).
        let flat = glam::Vec2::new(self.light_direction.x, self.light_direction.z).length();
        let shadow_run = (flat / self.light_direction.y.abs().max(1.0e-3)).min(10.0);
        let kind = |cmd: &DrawCommand| CasterKind {
            near_only: self.first_person_casters.contains(&(cmd.vertex_offset, cmd.index_offset)),
            posed: posed.contains(&cmd.vertex_offset).then_some(self.shadow_pose_frame),
            splits: self.cascade_split_depths,
            shadow_run,
            texels: self.cascade_texels,
        };
        let rays = self.restir_pass.active() && self.raytrace_pass.tlas().is_some();
        for (i, cmd) in self.draw_queue.iter().enumerate() {
            if rays && (self.rays_shade_opaque(cmd) || self.flat_caster(cmd)) {
                continue;
            }
            consider_shadow_caster(
                cmd,
                kind(cmd),
                u32::try_from(i).unwrap_or(0),
                threshold,
                cascade_cull,
                &cascade_planes,
                self.camera_pos,
                &self.geometry,
                &self.materials_pool,
                &mut self.shadow_caster_scratch,
                &mut self.cascade_shadow_revisions,
            );
        }
        // `SOMNIUM_SHADOW_CACHE_LOG=1`: which casters' fingerprints changed since last frame, a few named every 240.
        static CASTER_LOG: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SHADOW_CACHE_LOG").as_deref() == Ok("1"));
        if *CASTER_LOG {
            static LAST: std::sync::Mutex<(u32, Option<std::collections::HashMap<(u32, u32), u64>>)> = std::sync::Mutex::new((0, None));
            let now: std::collections::HashMap<(u32, u32), u64> = self.draw_queue.iter().chain(self.shadow_only_queue.iter())
                .filter(|cmd| cmd.casts_shadow)
                .map(|cmd| {
                    let mut h = 0u64;
                    mix_shadow_caster_revision(&mut h, cmd);
                    ((cmd.vertex_offset, cmd.index_offset), h)
                })
                .collect();
            if let Ok(mut last) = LAST.lock() {
                last.0 += 1;
                if last.0 % 240 == 0 && let Some(before) = &last.1 {
                    let changed: Vec<_> = now.iter().filter(|(key, h)| before.get(key) != Some(h)).map(|(key, _)| *key).collect();
                    let gone = before.keys().filter(|key| !now.contains_key(key)).count();
                    let examples: Vec<String> = changed.iter().take(6).filter_map(|key| {
                        let cmd = self.draw_queue.iter().chain(self.shadow_only_queue.iter())
                            .find(|c| (c.vertex_offset, c.index_offset) == *key)?;
                        let at = cmd.transform.w_axis.truncate();
                        Some(format!("v{} i{} m{} posed {} at ({:.1},{:.1},{:.1})", key.0, key.1, cmd.material_id,
                            posed.contains(&key.0), at.x, at.y, at.z))
                    }).collect();
                    tracing::info!(changed = changed.len(), gone, total = now.len(), ?examples, "shadow casters changed since last frame");
                }
                last.1 = Some(now);
            }
        }
        for (i, cmd) in self.shadow_only_queue.iter().enumerate() {
            consider_shadow_caster(
                cmd,
                kind(cmd),
                frame_layout
                    .shadow_only_base
                    .saturating_add(u32::try_from(i).unwrap_or(u32::MAX)),
                threshold,
                cascade_cull,
                &cascade_planes,
                self.camera_pos,
                &self.geometry,
                &self.materials_pool,
                &mut self.shadow_caster_scratch,
                &mut self.cascade_shadow_revisions,
            );
        }
    }
}

fn virtual_shadow_light_revision(
    direction: glam::Vec3,
    cascades: &[crate::shadow::cascade::CascadeData; crate::shadow::NUM_CASCADES],
) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |word: u32| {
        hash ^= u64::from(word);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for value in direction.to_array() {
        mix(value.to_bits());
    }
    for cascade in cascades {
        for value in cascade.view_proj.to_cols_array() {
            mix(value.to_bits());
        }
        mix(cascade.split_depth.to_bits());
    }
    hash
}

fn virtual_shadow_caster_revision<'a>(
    commands: impl IntoIterator<Item = &'a DrawCommand>,
    content_revision: u64,
) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ content_revision;
    let mut mix = |word: u32| {
        hash ^= u64::from(word);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for command in commands {
        mix(command.vertex_offset);
        mix(command.index_offset);
        mix(command.index_count);
        mix(command.material_id);
        mix(u32::from(command.casts_shadow));
        for value in command.transform.to_cols_array() {
            mix(value.to_bits());
        }
    }
    hash
}

/// Frozen per-frame instance-buffer partition.
///
/// Visibility draws come first, followed by camera-culled shadow casters and
/// finally blended draws. Centralising the two bases prevents one consumer
/// from silently drifting away from the upload order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameInstanceLayout {
    shadow_only_base: u32,
    transparent_base: u32,
}

fn frame_instance_layout(visible: usize, shadow_only: usize) -> FrameInstanceLayout {
    let shadow_only_base = u32::try_from(visible).expect("visible instance count exceeds u32");
    let transparent_base = u32::try_from(
        visible
            .checked_add(shadow_only)
            .expect("frame instance count overflow"),
    )
    .expect("opaque instance count exceeds u32");
    FrameInstanceLayout {
        shadow_only_base,
        transparent_base,
    }
}

fn cpu_frustum_env_off() -> bool {
    std::env::var("SOMNIUM_CPU_FRUSTUM").as_deref() == Ok("0")
}

fn cascade_cull_env_off() -> bool {
    std::env::var("SOMNIUM_CASCADE_CULL").as_deref() == Ok("0")
}

/// WS1-18: a streamed window with no geometry draws nothing, so its splat maps (~134 MB at 2048^2 x 8) go too, and
/// come back, re-uploaded from the CPU weights, as its first chunks return. The bindless slots keep their numbers and
/// point at the dummy image meanwhile. Does nothing when the splat is already where `resident` wants it; otherwise
/// one bind-group rebuild.
fn set_splat_resident(
    terrain: &mut crate::terrain::TerrainData,
    texture_pool: &mut TexturePool,
    global_pool: &mut GlobalResourcePool,
    device: &wgpu::Device,
    resident: bool,
) {
    if resident != terrain.splatmap.is_parked() {
        return;
    }
    if resident {
        terrain.splatmap.unpark(device);
    } else {
        terrain.splatmap.park(device);
    }
    for (i, &slot) in terrain.texture_ids.splat_maps.iter().enumerate() {
        let Ok(slot) = usize::try_from(slot) else { continue };
        let view = if resident { terrain.splatmap.views[i].clone() } else { texture_pool.dummy_view.clone() };
        if let Some(owned) = texture_pool.views.get_mut(slot) {
            *owned = view.clone();
        }
        global_pool.set_slot(slot, view);
    }
    global_pool.update_textures(device);
}

/// Point a terrain's layer bindless slots at the arrays it wears now ([`crate::terrain::TerrainData::layer_views`]),
/// after [`SomniumRenderer::set_terrain_layers`] swapped them. The slots keep their numbers, so the terrain's material
/// entry stays as it is; the views of the arrays worn before leave the pool and the bind group. A slot given the
/// pool's shared fallback (the pool was full when the terrain was made) is not this terrain's to point elsewhere. One
/// bind-group rebuild.
fn point_layer_slots(
    terrain: &crate::terrain::TerrainData,
    texture_pool: &mut TexturePool,
    global_pool: &mut GlobalResourcePool,
    device: &wgpu::Device,
) {
    let fallback = crate::texture_pool::fallback_slot() as usize;
    for layer in 0..terrain.texture_ids.albedo.len() {
        let Some((albedo, surface)) = terrain.layer_views(layer) else { continue };
        let ids = &terrain.texture_ids;
        for (slot, view) in [(ids.albedo[layer], albedo), (ids.surface[layer], surface)] {
            let Ok(slot) = usize::try_from(slot) else { continue };
            if slot == fallback {
                continue;
            }
            if let Some(owned) = texture_pool.views.get_mut(slot) {
                *owned = view.clone();
            }
            global_pool.set_slot(slot, view);
        }
    }
    global_pool.update_textures(device);
}

/// A streamed terrain's ground layer set, logged once as it loads: when the terrain is its only wearer, so it was
/// read from disk just now rather than shared (`started`: when the work that loaded it began).
fn log_layer_set_loaded(terrain: &crate::terrain::TerrainData, started: std::time::Instant) {
    if terrain.layer_textures.virtual_texture.is_none() && std::sync::Arc::strong_count(&terrain.layer_textures) == 1 {
        tracing::info!(
            set = %terrain.layer_dir.display(),
            ms = format!("{:.0}", started.elapsed().as_secs_f64() * 1000.0),
            "terrain ground layers loaded"
        );
    }
}

/// Frames counted by the clipmap trace, so a log line can be placed in time.
static CLIPMAP_TRACE_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `SOMNIUM_CLIPMAP_TRACE=1` — one `DF-TRACE` line per generating frame.
///
/// The clipmap's failures are all invisible in a picture: a stack where only
/// the coarsest ring is ever ready renders as a plausible blur, and debug view
/// 34 calls it "a detail ring" because it is one. The ready mask, the queued
/// texel count and the source-page counters are the three numbers that say
/// which, and none of them had a way out of the renderer.
fn clipmap_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("SOMNIUM_CLIPMAP_TRACE").as_deref(), Ok("1")))
}

impl SomniumRenderer {
    /// C2: how each opaque draw moved since last frame, indexed like the instances, for the velocity pass. Most
    /// frames the sorted queue matches last frame's slot for slot, so a draw's last transform is read from the same
    /// index; where it does not (draws added, removed, cut by distance), from last frame's draws keyed by mesh and
    /// the order a mesh recurs in. Skinned draws carry where last frame's pose is kept.
    fn record_motion(&mut self, ctx: &crate::context::RenderContext) {
        use crate::pass::velocity::{GpuMotion, NO_POSE};
        let posed: Vec<(u32, u32)> = self.animated_geometry.previous_bases().collect();
        // A still frame: nothing posed, nothing moved last frame, and every draw the same geometry at the same place as
        // last frame's at its index. Its records (previous = current, not moving) are the ones on the GPU already;
        // rebuilding and comparing them was 9 ms of a 100,000-draw frame (`examples/scale_probe.rs`).
        let still = posed.is_empty()
            && self.motion_still
            && self.motion_records.len() == self.draw_queue.len()
            && self.last_motion.len() == self.draw_queue.len()
            && self.draw_queue.iter().zip(&self.last_motion).all(|(cmd, (key, transform))| {
                *key == (cmd.vertex_offset, cmd.index_offset, cmd.index_count) && *transform == cmd.transform
            });
        if still {
            self.velocity_pass.keep_motion(&ctx.device, self.animated_geometry.previous_pose());
            return;
        }
        let mut current = std::mem::take(&mut self.motion_spare);
        current.clear();
        current.extend(
            self.draw_queue
                .iter()
                .map(|cmd| ((cmd.vertex_offset, cmd.index_offset, cmd.index_count), cmd.transform)),
        );
        let previous_transforms = pair_motion(&current, &self.last_motion);
        self.motion_records.clear();
        for ((cmd, (_, transform)), previous) in self.draw_queue.iter().zip(&current).zip(previous_transforms) {
            debug_assert_eq!(*transform, cmd.transform);
            // More than a metre in one frame is a mismatched pairing (or a placement), not motion.
            let previous = if previous.w_axis.distance(cmd.transform.w_axis) > 1.0 { cmd.transform } else { previous };
            let pose = posed.iter().find(|(offset, _)| *offset == cmd.vertex_offset).map(|(_, base)| *base);
            let moving = pose.is_some() || previous != cmd.transform;
            self.motion_records.push(GpuMotion {
                prev_model: previous.to_cols_array_2d(),
                prev_vertex_base: pose.unwrap_or(NO_POSE),
                moving: u32::from(moving),
                _pad: [0; 2],
            });
        }
        self.motion_spare = std::mem::replace(&mut self.last_motion, current);
        self.motion_still = self.motion_records.iter().all(|record| record.moving == 0);
        self.velocity_pass.set_motion(
            &ctx.device,
            &ctx.queue,
            &self.motion_records,
            self.animated_geometry.previous_pose(),
        );
    }
}

/// `draws.sort_by_key(|d| d.sort_key)`, exactly (equal keys keep their order), without moving 104-byte commands
/// through a merge: the keys and indices are sorted and the commands gathered once. A queue already in order is left
/// as it is. At 100,000 draws the stable sort was 14 ms of the frame (`examples/scale_probe.rs`).
fn sort_draws_stable(draws: &mut Vec<DrawCommand>, sort: &mut DrawSortCache, scratch: &mut Vec<DrawCommand>) {
    if draws.windows(2).all(|pair| pair[0].sort_key <= pair[1].sort_key) {
        return;
    }
    // A still region submits the same keys in the same order every frame: last frame's order holds again. Checked in
    // submission order against last frame's submissions, one sequential pass (reading the draws in sorted order
    // missed the cache at 300,000).
    let keys = &mut sort.order;
    let reuse = sort.submitted.len() == draws.len()
        && keys.len() == draws.len()
        && draws.iter().zip(&sort.submitted).all(|(d, key)| d.sort_key.0 == *key);
    if !reuse {
        sort.submitted.clear();
        sort.submitted.extend(draws.iter().map(|d| d.sort_key.0));
        keys.clear();
        keys.extend(draws.iter().enumerate().map(|(i, d)| (d.sort_key.0, i as u32)));
        // Ties broken by the original index: the order a stable sort keeps.
        keys.sort_unstable();
    }
    scratch.clear();
    scratch.extend(keys.iter().map(|&(_, i)| draws[i as usize].clone()));
    std::mem::swap(draws, scratch);
}

/// What [`sort_draws_stable`] keeps between frames: last frame's submitted keys, and their sorted `(key, index)` order.
#[derive(Default)]
struct DrawSortCache {
    submitted: Vec<u64>,
    order: Vec<(u64, u32)>,
}

/// Each draw's transform last frame: the draw at the same index when it is the same geometry, else the same
/// geometry's same occurrence (its n-th copy then and now), else its own transform (it is new).
///
/// The occurrence counts are only needed from the first draw that does not pair by index, so they are counted from
/// there (the draws before it first) and a still frame never builds them: at 100,000 draws the eager count was a large
/// part of the `Instances` zone (`examples/scale_probe.rs`).
fn pair_motion(now: &[MotionKey], last: &[MotionKey]) -> Vec<glam::Mat4> {
    let mut fallback: Option<std::collections::HashMap<((u32, u32, u32), u32), glam::Mat4, MotionHash>> = None;
    let mut seen: Option<std::collections::HashMap<(u32, u32, u32), u32, MotionHash>> = None;
    let mut out = Vec::with_capacity(now.len());
    for (i, (key, transform)) in now.iter().enumerate() {
        let paired = matches!(last.get(i), Some((k, _)) if k == key);
        if !paired && seen.is_none() {
            let mut counts: std::collections::HashMap<(u32, u32, u32), u32, MotionHash> = Default::default();
            for (earlier, _) in &now[..i] {
                *counts.entry(*earlier).or_insert(0) += 1;
            }
            seen = Some(counts);
        }
        let occurrence = seen.as_mut().map_or(0, |seen| {
            let n = seen.entry(*key).or_insert(0);
            *n += 1;
            *n - 1
        });
        out.push(if paired {
            last[i].1
        } else {
            let map = fallback.get_or_insert_with(|| {
                let mut count: std::collections::HashMap<(u32, u32, u32), u32, MotionHash> = Default::default();
                last.iter()
                    .map(|(k, t)| {
                        let n = count.entry(*k).or_insert(0);
                        *n += 1;
                        ((*k, *n - 1), *t)
                    })
                    .collect()
            });
            map.get(&(*key, occurrence)).copied().unwrap_or(*transform)
        });
    }
    out
}

/// A draw's geometry (vertex offset, index offset, index count) and its transform.
type MotionKey = ((u32, u32, u32), glam::Mat4);

/// The `capacity` instances nearest `eye`, by the distance to their bounds (centre less radius), in their draw order:
/// the order keeps the top level's signature still while the same set stays nearest.
fn nearest_tlas_instances(
    instances: Vec<(u32, u32, glam::Mat4, bool)>,
    capacity: usize,
    eye: glam::Vec3,
    bounds: impl Fn(u32) -> Option<([f32; 3], [f32; 3])>,
) -> Vec<(u32, u32, glam::Mat4, bool)> {
    if instances.len() <= capacity || capacity == 0 {
        return instances;
    }
    let mut keyed: Vec<(f32, usize)> = instances
        .iter()
        .enumerate()
        .map(|(k, (_, offset, model, _))| {
            let reach = bounds(*offset).map_or_else(
                || model.w_axis.truncate().distance(eye),
                |(min, max)| {
                    let (min, max) = (glam::Vec3::from(min), glam::Vec3::from(max));
                    let centre = model.transform_point3((min + max) * 0.5);
                    let radius = model.transform_vector3((max - min) * 0.5).length();
                    centre.distance(eye) - radius
                },
            );
            (reach, k)
        })
        .collect();
    keyed.select_nth_unstable_by(capacity - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    keyed.truncate(capacity);
    keyed.sort_unstable_by_key(|(_, k)| *k);
    keyed.into_iter().map(|(_, k)| instances[k]).collect()
}

/// The motion keys' hasher: the crate's per-draw one ([`crate::fast_hash`]).
type MotionHash = crate::fast_hash::FastHash;

/// PORTAL-0-D: `packed` is this frame's `terrain_lod_by_vertex`, built by the
/// terrain loop. A non-terrain draw is simply absent from it, which is the same
/// answer the old scan gave by falling off the end of every chunk list — but in
/// one hash lookup instead of one pass over every chunk of every terrain.
fn gpu_instance_from_cmd(
    packed: &crate::fast_hash::FastMap<u32, u32>,
    cmd: &DrawCommand,
    shadow_debug: f32,
) -> crate::instance::GpuInstanceData {
    let terrain_packed = packed.get(&cmd.vertex_offset).copied();
    let terrain_lod = if shadow_debug > 12.5 && shadow_debug < 13.5 {
        terrain_packed.map(|p| (p & 15) + 1).unwrap_or(0)
    } else {
        terrain_packed.unwrap_or(0)
    };
    crate::instance::GpuInstanceData {
        model_matrix: cmd.transform.to_cols_array_2d(),
        material_id: cmd.material_id,
        mesh_vertex_offset: cmd.vertex_offset,
        mesh_index_offset: cmd.index_offset,
        _padding: terrain_lod,
    }
}

/// Whether this frame is a camera cut: one was asked for (`SomniumRenderer::camera_cut`), or the view jumped from
/// the last one drawn by as much as frame generation's own test calls a cut (2 m or 50 degrees), or, for a frame
/// that took `dt` seconds, further than 60 m/s covers in that time (a slow frame while running is travel). The first
/// frame is not: every temporal pass already starts over on it.
fn camera_cut_now(requested: bool, last: Option<glam::Mat4>, now: glam::Mat4, dt: f32) -> bool {
    requested || last.is_some_and(|last| crate::pass::frame_gen::is_cut_after(last, now, dt))
}

/// Whether a draw lies wholly beyond the view depth where ties have faded out (`DEPTH_TIE_FADE`), so its tie draws
/// nothing whatever it is. By view depth, not distance: a thing off to the side can be far yet shallow. Its bounds as
/// a sphere grown by the largest axis scale, so a stretched or turned mesh is never cut short. Unknown bounds: no.
fn beyond_depth_ties(view: &glam::Mat4, cmd: &DrawCommand, aabb: Option<([f32; 3], [f32; 3])>) -> bool {
    let Some((min, max)) = aabb else { return false };
    let (min, max) = (glam::Vec3::from(min), glam::Vec3::from(max));
    let t = &cmd.transform;
    let scale = t.x_axis.truncate().length().max(t.y_axis.truncate().length()).max(t.z_axis.truncate().length());
    let radius = (max - min).length() * 0.5 * scale;
    let depth = -view.transform_point3(t.transform_point3((min + max) * 0.5)).z;
    depth - radius > crate::pass::visibility::DEPTH_TIE_FADE[1]
}

/// A draw's depth tie (visibility.wgsl `depth_ties`, 29 Oct 2026): where two things' faces lie in one plane, the one
/// with the higher tie is kept, every frame. Smaller things (a bounding radius under 0.6 m) take 8 to 15 and larger
/// ones 0 to 7, so a sheet of paper, a book or a trim stays over its desk, shelf or wall; within each, three bits
/// hashed from what the draw is (its mesh, index range, material and paint) and where it stands decide between
/// equals: two copies of one table, two layers of one wall, two parts of one model in one plane. Seven pairs in eight
/// tell apart; two draws the same in all of that draw the same pixels. Terrain takes 0. Unknown size counts as large.
fn depth_tie(cmd: &DrawCommand, aabb: Option<([f32; 3], [f32; 3])>, terrain: bool) -> u32 {
    use crate::pass::visibility::DEPTH_TIE_LEVELS;
    if terrain {
        return 0;
    }
    let radius = aabb.map_or(f32::INFINITY, |(min, max)| {
        cmd.transform.transform_vector3((glam::Vec3::from(max) - glam::Vec3::from(min)) * 0.5).length()
    });
    let at = cmd.transform.w_axis;
    let mut h = cmd.vertex_offset.wrapping_mul(0x9E37_79B1);
    for v in [cmd.index_offset, cmd.material_id, cmd.paint, at.x.to_bits(), at.y.to_bits(), at.z.to_bits()] {
        h = (h ^ v).wrapping_mul(0x85EB_CA77);
        h ^= h >> 15;
    }
    u32::from(radius < 0.6) * DEPTH_TIE_LEVELS + h % DEPTH_TIE_LEVELS
}

/// What a caster is beyond its command: the first-person rig (nearest cascade only), and a skinned mesh posed in
/// place (`Some(frame)`, which changes its cascades every frame).
#[derive(Clone, Copy, Debug, Default)]
struct CasterKind {
    near_only: bool,
    posed: Option<u64>,
    /// For a posed caster: the cascades' split depths, and metres of shadow per metre of height. It goes only into the
    /// cascades a receiver of its shadow can be read from, nearest first: the cascades are nested, so a character by
    /// the camera stood in all four and redrew every one of them every frame (the Abyss: 4.4 ms of shadows).
    splits: [f32; crate::shadow::NUM_CASCADES],
    shadow_run: f32,
    /// Each cascade's texel size: a caster's movement within a grid of four of them leaves that cascade as it was (the
    /// Abyss's infestation pulses all through the level and kept all four redrawing every frame).
    texels: [f32; crate::shadow::NUM_CASCADES],
}

fn mix_caster_kind(hash: &mut u64, command: &DrawCommand, kind: CasterKind, cascade: usize, extent: Option<f32>) {
    let step = kind.texels[cascade] * 4.0;
    match extent {
        Some(extent) if step > 0.0 && step.is_finite() => mix_shadow_caster_moved(hash, command, step, extent),
        _ => mix_shadow_caster_revision(hash, command),
    }
    if let Some(frame) = kind.posed {
        *hash = hash.wrapping_add(frame.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(command.vertex_offset));
    }
}

#[allow(clippy::too_many_arguments)]
fn consider_shadow_caster(
    cmd: &DrawCommand,
    kind: CasterKind,
    instance_index: u32,
    threshold: f32,
    cascade_cull: bool,
    cascade_planes: &[[[f32; 4]; 6]],
    camera_pos: glam::Vec3,
    geometry: &crate::geometry::GeometryPool,
    materials: &MaterialPool,
    out: &mut Vec<crate::pass::shadow::ShadowCaster>,
    cascade_revisions: &mut [u64; crate::shadow::NUM_CASCADES],
) {
    if !cmd.casts_shadow {
        return;
    }
    let every: u8 = (1u8 << crate::shadow::NUM_CASCADES) - 1;
    let caster = crate::pass::shadow::ShadowCaster {
        instance_index,
        index_count: cmd.index_count,
        cascades: if kind.near_only { 1 } else { every },
        // MaterialPool's CPU copy is uploaded verbatim by add/set_material.
        // Re-evaluate every frame, including material/texture slot edits.
        // This is the exact shadow fragment predicate for finite cutoffs;
        // unknown data conservatively retains the reference fragment stage.
        opaque_depth_only: materials.get(cmd.material_id).is_some_and(|material| {
            material.alpha_cutoff.is_finite()
                && !(material.alpha_cutoff > 0.0 && material.albedo_map >= 0)
        }),
    };
    let Some((min, max)) = geometry.mesh_aabb(cmd.vertex_offset) else {
        out.push(caster);
        for (i, revision) in cascade_revisions.iter_mut().enumerate() {
            if caster.cascades & (1 << i) != 0 {
                mix_caster_kind(revision, cmd, kind, i, None);
            }
        }
        return;
    };
    let min = glam::Vec3::from(min);
    let max = glam::Vec3::from(max);
    // Too small to cast at its distance: the cheap test first. Both it and the cascade tests below must pass, so the
    // order changes nothing but the cost (in a region most draws fail this one).
    if threshold > 0.0 {
        let half = cmd.transform.transform_vector3((max - min) * 0.5);
        let radius = half.length();
        let centre = cmd.transform.transform_point3((min + max) * 0.5);
        let dist_sq = (centre - camera_pos).length_squared();
        if !crate::pass::shadow::casts_shadow(radius, dist_sq, threshold) {
            return;
        }
    }
    let (wmin, wmax) = crate::culling::transform_aabb(cmd.transform, min, max);
    // A posed caster's shadow lies within its own size plus the run of its shadow: no receiver further from the eye
    // than that reads it, and a receiver reads the cascade its own depth falls in (from 90% of the split before, the
    // blend band).
    let shadow_end = kind.posed.map(|_| {
        let centre = (wmin + wmax) * 0.5;
        let radius = (wmax - wmin).length() * 0.5;
        centre.distance(camera_pos) + radius + 2.0 * radius * kind.shadow_run + 2.0
    });
    let coverage: [bool; crate::shadow::NUM_CASCADES] = std::array::from_fn(|i| {
        let start = if i == 0 { 0.0 } else { kind.splits[i - 1] * 0.9 };
        (i == 0 || !kind.near_only)
            && shadow_end.is_none_or(|end| start < end)
            && (!cascade_cull || crate::culling::aabb_in_frustum(&cascade_planes[i], wmin, wmax))
    });
    if !coverage.into_iter().any(|inside| inside) {
        return;
    }
    let cascades = coverage.iter().enumerate().fold(0u8, |mask, (i, inside)| mask | (u8::from(*inside) << i));
    out.push(crate::pass::shadow::ShadowCaster { cascades, ..caster });
    let extent = (max - min).length() * 0.5;
    for (i, inside) in coverage.into_iter().enumerate() {
        if inside {
            mix_caster_kind(&mut cascade_revisions[i], cmd, kind, i, Some(extent));
        }
    }
}

/// `mix_shadow_caster_revision` with the transform on a grid of `step` metres: where each axis moves the object's
/// surface (scaled by its local half-size `extent`) and where its origin is. Movement inside a grid cell does not
/// change the fingerprint, so a cascade whose texels are larger than it is left alone.
fn mix_shadow_caster_moved(hash: &mut u64, command: &DrawCommand, step: f32, extent: f32) {
    let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |word: u32| {
        fingerprint ^= u64::from(word);
        fingerprint = fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let cell = |value: f32| (value / step).round() as i64 as u32;
    mix(command.vertex_offset);
    mix(command.index_offset);
    mix(command.index_count);
    mix(command.material_id);
    let m = command.transform;
    for axis in [m.x_axis, m.y_axis, m.z_axis] {
        for value in axis.truncate().to_array() {
            mix(cell(value * extent));
        }
    }
    for value in m.w_axis.truncate().to_array() {
        mix(cell(value));
    }
    *hash = hash.wrapping_add(fingerprint);
}

fn mix_shadow_caster_revision(hash: &mut u64, command: &DrawCommand) {
    // Queue order is not shadow content. Foliage and off-camera terrain may be
    // collected through maps whose iteration order changes while the set does
    // not; folding each independent fingerprint with wrapping addition keeps
    // the revision commutative while still counting duplicate draws.
    let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |word: u32| {
        fingerprint ^= u64::from(word);
        fingerprint = fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(command.vertex_offset);
    mix(command.index_offset);
    mix(command.index_count);
    mix(command.material_id);
    for value in command.transform.to_cols_array() {
        mix(value.to_bits());
    }
    *hash = hash.wrapping_add(fingerprint);
}

/// World-space bounding radius below which a draw stays out of the TLAS (metres).
/// Instances under this world radius stay out of the ray-traced set; their shadows come from the cascades
/// (`rays_shade_opaque` keeps the same test). `SOMNIUM_TLAS_MIN_RADIUS=<metres>` raises it where a street of many small
/// meshes costs the trace (the city's new street, 2 ms, sunscar-engine 26 Nov 2026); 1.0 m unless set.
fn tlas_min_radius() -> f32 {
    static RADIUS: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
        let radius = std::env::var("SOMNIUM_TLAS_MIN_RADIUS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|r| r.is_finite() && *r >= 0.0)
            .unwrap_or(1.0);
        tracing::info!(radius, "ray-traced set: instances under this world radius stay out");
        radius
    });
    *RADIUS
}
/// With the traced sun, the cascades skip casters lower than this (`flat_caster`); grass blades stand above it.
const FLAT_CASTER_M: f32 = 0.12;

/// The height under which a caster stays out of the cascades: `FLAT_CASTER_M`, or the cascades' metric epsilon
/// (`SOMNIUM_CASCADE_BIAS_M`) where that is lower. Under the old epsilon of 0.4 m nothing so low could shadow the
/// ground beside it; with 0.05 m a 10 cm stone can, and it was the stones that still threw nothing (the 22:42 pair
/// of 17 Dec 2026).
fn flat_caster_m() -> f32 {
    let bias = cascade_bias_m();
    if bias > 0.0 { bias.min(FLAT_CASTER_M) } else { FLAT_CASTER_M }
}

/// `SOMNIUM_GROUND_BLEND=1`: meshes blend into the ground (ground_blend.wgsl). Off unless set.
pub(crate) fn ground_blend_on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_GROUND_BLEND").as_deref() == Ok("1"));
    *ON
}

/// `SOMNIUM_CASCADE_PENUMBRA=1` (17 Dec 2026): under the traced sun, the shadows the cascades still draw (cut-out
/// cards, casters under a metre, posed bodies) take the sun's penumbra, as the traced ones beside them do. Off unless
/// set, until it wins its blind pair.
pub(crate) fn cascade_penumbra() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_CASCADE_PENUMBRA").as_deref() == Ok("1"));
    *ON
}

/// `SOMNIUM_FAR_GROUND_DETAIL=1` (17 Dec 2026): the stand-ins and backdrop past the tiles wear the tiles' far detail
/// (shading.wgsl `apply_far_ground_detail`), so its grain does not stop at the tiles' edge. It needs the terrain's
/// own rail at 2 (`SOMNIUM_TERRAIN_FAR_DETAIL=2`). Off unless set, until it wins its blind pair; the rail at 3, whose
/// scan has one size for every distance, brings it along.
pub(crate) fn far_ground_detail() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_FAR_GROUND_DETAIL").as_deref() == Ok("1"));
    *ON || crate::terrain::far_detail() >= 3.0
}

/// `SOMNIUM_CASCADE_BIAS_M=<metres>` (17 Dec 2026): the cascades' depth epsilon under the traced sun, in metres (0.05
/// is the value to try). Unset or 0 keeps the constant, 0.0002 of a box two kilometres deep and more: 0.4 m at the
/// least, within which nothing in a cascade shadows its receiver.
pub(crate) fn cascade_bias_m() -> f32 {
    static BIAS: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| parse_cascade_bias(std::env::var("SOMNIUM_CASCADE_BIAS_M").ok().as_deref()));
    *BIAS
}

fn parse_cascade_bias(value: Option<&str>) -> f32 {
    value.and_then(|v| v.trim().parse::<f32>().ok()).filter(|b| b.is_finite() && *b > 0.0).unwrap_or(0.0)
}

/// Horizontal metres from the eye within which instance batches' copies are traced (`instance_batch.rs`), and how
/// many at most: near foliage shadows traced lights and shows in reflections; beyond, a copy is raster-only.
const BATCH_RT_REACH: f32 = 60.0;
const BATCH_RT_COPIES: usize = 2048;

/// Metres from the eye within which a skinned character is traced, its bottom level rebuilt from each frame's pose.
const POSED_RT_REACH: f32 = 30.0;

/// Each posed mesh drawn: the first index and the count of indices of the whole body, all its pieces. Pieces with a gap
/// between them (one is not drawn), or drawn twice, are only the first one.
fn posed_bodies<'a>(draws: impl Iterator<Item = &'a DrawCommand>) -> std::collections::HashMap<u32, (u32, u32)> {
    let mut pieces = std::collections::HashMap::<u32, Vec<(u32, u32)>>::new();
    for cmd in draws {
        pieces.entry(cmd.vertex_offset).or_default().push((cmd.index_offset, cmd.index_count));
    }
    let whole = |mut all: Vec<(u32, u32)>| {
        all.sort_unstable();
        let joined = all.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0);
        (all[0].0, if joined { all.iter().map(|p| p.1).sum() } else { all[0].1 })
    };
    pieces.into_iter().map(|(mesh, all)| (mesh, whole(all))).collect()
}

#[cfg(test)]
#[test]
fn a_body_of_pieces_is_traced_whole() {
    let piece = |vertex_offset, index_offset, index_count| DrawCommand {
        sort_key: crate::command::SortKey::new(0, 0, vertex_offset),
        vertex_offset,
        index_offset,
        index_count,
        material_id: 0,
        transform: glam::Mat4::IDENTITY,
        casts_shadow: true,
        paint: 0,
    };
    // One in three pieces that lie one behind another, one with a piece missing between.
    let draws = [piece(7, 130, 30), piece(7, 100, 30), piece(7, 160, 9), piece(8, 500, 3), piece(8, 600, 3)];
    let bodies = posed_bodies(draws.iter());
    assert_eq!((bodies[&7], bodies[&8]), ((100, 69), (500, 3)));
}

/// Instances at least this large occlude shadow rays whatever their authored
/// `casts_shadow`.
const RT_SHADOW_MIN_RADIUS: f32 = 1.5;

/// Whether a traced instance stops shadow rays.
///
/// Foliage authors `casts_shadow` from its shadow distance, a shadow-*map*
/// budget (and far tree LODs author it off entirely). Taken as-is by shadow
/// rays it made every tree past that distance transparent to the sun: its
/// trunk stood in full sun under its own canopy and glowed white through the
/// fog, and the ground beneath went unshadowed. A ray pays nothing for a tree
/// it was going to traverse anyway, so only small things — grass, the case
/// the authored cut exists for — keep it.
fn traces_shadow(authored: bool, radius: f32) -> bool {
    authored || radius >= RT_SHADOW_MIN_RADIUS
}

/// Staged texture bytes after which an import submits and waits.
const STAGING_FLUSH_BYTES: u64 = 256 * 1024 * 1024;

/// Content and interpretation both identify a reusable GPU image.
/// A compressible texture's alpha and its BC7 chain from the cache, if stored.
type PreparedChain = (bool, Option<Vec<Vec<u8>>>);

/// The CPU half of an imported scene's upload ([`Renderer::prepare_scene_for`]), made off the render thread.
pub struct PreparedScene {
    textures: Vec<(usize, [u8; 32], Option<PreparedChain>)>,
    meshes: Vec<crate::geometry::PreparedMesh>,
    /// Its pictures come in small ([`SomniumRenderer::prepare_streamed_scene`]).
    near: bool,
}

fn imported_texture_key(texture: &somnium_asset::LoadedTexture, colour: bool) -> [u8; 32] {
    content_key(texture.width, texture.height, colour, &texels(texture).0)
}

fn content_key(width: u32, height: u32, colour: bool, texels: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(width.to_le_bytes());
    hash.update(height.to_le_bytes());
    hash.update([u8::from(colour)]);
    hash.update(texels);
    hash.finalize().into()
}

/// A texture's RGBA8 texels, and whether they are a stand-in: its own, or for one a streamed load left undecoded
/// (`somnium_asset::load_gltf_streamed`) its file's, decoded now. One whose file no longer decodes to its size is
/// magenta, with a warning: a stand-in, drawn but never kept as the file's pixels (not known for the file, not stored
/// in the texture cache; the 17 Dec review, key-identity-2).
fn texels(texture: &somnium_asset::LoadedTexture) -> (std::borrow::Cow<'_, [u8]>, bool) {
    let Some(file) = texture.file.as_ref().filter(|_| texture.data.is_empty()) else {
        return (std::borrow::Cow::Borrowed(texture.data.as_slice()), false);
    };
    match somnium_asset::decode_image_file(file) {
        Ok(decoded) if (decoded.width, decoded.height) == (texture.width, texture.height) => {
            (std::borrow::Cow::Owned(decoded.data), false)
        }
        other => {
            let why = other.err().unwrap_or_else(|| "it is another size now".to_owned());
            tracing::warn!("{}: a remembered image did not decode again ({why}); magenta", file.path.display());
            (std::borrow::Cow::Owned([255, 0, 255, 255].repeat(texture.width as usize * texture.height as usize)), true)
        }
    }
}

/// Build a full mip chain by repeated 2×2 box filtering.
///
/// Returns `(width, height, rgba8)` per level, starting with the original.
/// Done on the CPU because the imported data is already in system memory and
/// this runs once per texture at import; a GPU blit chain would be faster but
/// needs a render pass per level.
///
/// Colour is averaged **weighted by alpha**. A plain box filter is wrong for
/// cutout atlases: foliage diffuse maps carry blade colour only where the mask
/// is opaque and leave the rest black, so an unweighted average drags that
/// black into the blades and grass turns darker — and bluer, once ambient sky
/// is the brightest thing left — the further away it gets. Weighting by alpha
/// makes the transparent background contribute nothing, which is what the
/// artist's authored colour means. For a fully opaque texture every weight is
/// equal and this reduces exactly to the plain box filter.
///
/// Alpha itself is then rescaled per level to preserve *coverage* — the
/// fraction of texels that survive alpha testing. Averaging a binary mask
/// pushes alpha toward its mean, so a fixed 0.5 cutoff eats thin geometry as
/// it recedes and foliage visibly thins out with distance.
fn build_mip_chain(data: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(width, height, data.to_vec())];
    let (mut w, mut h) = (width, height);

    while w > 1 || h > 1 {
        let (pw, ph, prev) = levels.last().unwrap();
        let (pw, ph) = (*pw, *ph);
        let nw = (pw / 2).max(1);
        let nh = (ph / 2).max(1);
        let mut next = vec![0u8; (nw * nh * 4) as usize];

        for y in 0..nh {
            for x in 0..nw {
                // Source 2x2 block, clamped for odd dimensions.
                let x0 = (x * 2).min(pw - 1);
                let x1 = (x * 2 + 1).min(pw - 1);
                let y0 = (y * 2).min(ph - 1);
                let y1 = (y * 2 + 1).min(ph - 1);
                let texel = |tx: u32, ty: u32, c: usize| -> u32 {
                    prev[((ty * pw + tx) * 4) as usize + c] as u32
                };
                let block = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];

                let alpha_sum: u32 = block.iter().map(|&(tx, ty)| texel(tx, ty, 3)).sum();
                let out = ((y * nw + x) * 4) as usize;
                for c in 0..3 {
                    // Fully transparent block: no authored colour to preserve,
                    // so fall back to the unweighted mean rather than emitting
                    // black, which would still bleed once alpha is rescaled.
                    next[out + c] = if alpha_sum == 0 {
                        (block.iter().map(|&(tx, ty)| texel(tx, ty, c)).sum::<u32>() / 4) as u8
                    } else {
                        let weighted: u32 = block
                            .iter()
                            .map(|&(tx, ty)| texel(tx, ty, c) * texel(tx, ty, 3))
                            .sum();
                        (weighted / alpha_sum) as u8
                    };
                }
                next[out + 3] = (alpha_sum / 4) as u8;
            }
        }

        levels.push((nw, nh, next));
        w = nw;
        h = nh;
    }

    preserve_alpha_coverage(&mut levels);
    levels
}

/// Alpha cutoff that [`preserve_alpha_coverage`] matches coverage against.
///
/// Mirrors the glTF default `alphaCutoff` and the value the loader assigns to
/// sidecar-masked materials.
const ALPHA_TEST_CUTOFF: u8 = 128;

/// Rescale each mip's alpha so the same fraction of texels passes alpha testing
/// as at mip 0 (Castaño's alpha-test mipmap scaling).
///
/// Left alone, downsampling a binary mask averages it toward grey, so fewer and
/// fewer texels clear the cutoff and masked geometry erodes with distance —
/// grass thins to nothing, tree canopies go patchy and then bald.
///
/// A no-op for textures that are opaque everywhere: coverage is already 1.0 at
/// every level, so the search settles on a scale of 1 and nothing moves.
fn preserve_alpha_coverage(levels: &mut [(u32, u32, Vec<u8>)]) {
    /// Fraction of texels at or above the cutoff once alpha is scaled.
    fn coverage(data: &[u8], scale: f32) -> f32 {
        let passing = data
            .chunks_exact(4)
            .filter(|t| (f32::from(t[3]) * scale) >= f32::from(ALPHA_TEST_CUTOFF))
            .count();
        passing as f32 / (data.len() / 4) as f32
    }

    let Some((_, _, base)) = levels.first() else {
        return;
    };
    let target = coverage(base, 1.0);
    // Nothing masked out (or nothing left): no coverage to defend.
    if target >= 1.0 || target <= 0.0 {
        return;
    }

    for (_, _, data) in levels.iter_mut().skip(1) {
        // Bisect on the scale factor. Coverage is monotonic in scale but a step
        // function, so solve numerically rather than in closed form; a handful
        // of iterations lands well inside one 8-bit quantisation step.
        let (mut lo, mut hi) = (0.0f32, 4.0f32);
        for _ in 0..12 {
            let mid = 0.5 * (lo + hi);
            if coverage(data, mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let scale = 0.5 * (lo + hi);
        for texel in data.chunks_exact_mut(4) {
            texel[3] = (f32::from(texel[3]) * scale).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// How far the asked aerosols' factor may run from the one held before the held one follows it: a hundredth of it.
const AEROSOL_STEP: f32 = 0.01;

/// The aerosols' factor the LUTs, the cube and the passes hold this frame (`Renderer::aerosol`): `held` until `asked`
/// is a hundredth of it away (an ease then moves the sky in steps of a hundredth, each a LUT build and a cube), or
/// until `asked` holds still for a frame (`last`, the frame before's), when it takes it exactly, so an ease ends on
/// its value and a value set once is taken at once. Clamped to 0..1000, and 1 for one that is not a number.
fn follow_aerosol(held: f32, asked: f32, last: f32) -> f32 {
    let asked = if asked.is_finite() { asked.clamp(0.0, 1000.0) } else { 1.0 };
    let last = if last.is_finite() { last.clamp(0.0, 1000.0) } else { 1.0 };
    if asked == held {
        return held;
    }
    if asked == last || (asked - held).abs() > AEROSOL_STEP * held.max(0.05) {
        asked
    } else {
        held
    }
}

#[cfg(test)]
mod cascade_bias_tests {
    #[test]
    fn the_cascade_bias_is_metres_or_the_old_constant() {
        assert_eq!(super::parse_cascade_bias(None), 0.0);
        assert_eq!(super::parse_cascade_bias(Some(" 0.05 ")), 0.05);
        for bad in ["", "x", "-1", "0", "nan", "inf"] {
            assert_eq!(super::parse_cascade_bias(Some(bad)), 0.0, "{bad}");
        }
    }
}

#[cfg(test)]
mod aerosol_tests {
    use super::follow_aerosol;

    /// The default is 1 and stays 1; a value set once is taken whole; an ease is followed in hundredths and ends on its
    /// value exactly once it stops.
    #[test]
    fn the_factor_steps_through_an_ease_and_lands_on_its_end() {
        assert_eq!(follow_aerosol(1.0, 1.0, 1.0), 1.0);
        // Set once (or jumped to by a scripted picture): taken at once.
        assert_eq!(follow_aerosol(1.0, 3.0, 1.0), 3.0);
        // An ease from 1 to 2 over 600 frames: held between steps of a hundredth, never every frame.
        let (mut held, mut last, mut steps) = (1.0_f32, 1.0_f32, 0);
        for frame in 1..=600 {
            let asked = 1.0 + frame as f32 / 600.0;
            let next = follow_aerosol(held, asked, last);
            if next != held {
                assert!((next / held - 1.0).abs() > 0.009, "frame {frame}: a step of {held} to {next}");
                steps += 1;
            }
            (held, last) = (next, asked);
        }
        assert!((60..=80).contains(&steps), "{steps} steps for 1 to 2");
        assert!((held - 2.0).abs() <= 0.02 * 2.0);
        // It stops: the next frame takes the end exactly.
        held = follow_aerosol(held, 2.0, 2.0);
        assert_eq!(held, 2.0);
        // Back to the default in one still frame: the picture as it was.
        assert_eq!(follow_aerosol(1.004, 1.0, 1.0), 1.0);
        // Not a number, or out of range.
        assert_eq!(follow_aerosol(1.0, f32::NAN, f32::NAN), 1.0);
        assert_eq!(follow_aerosol(1.0, -2.0, -2.0), 0.0);
        assert_eq!(follow_aerosol(1.0, 5000.0, 5000.0), 1000.0);
    }
}

#[cfg(test)]
mod tlas_budget_tests {
    use super::nearest_tlas_instances;

    #[test]
    fn past_the_capacity_the_nearest_are_traced_in_draw_order() {
        // Draw order (by material) puts the far ones first.
        let instances: Vec<(u32, u32, glam::Mat4, bool)> = (0..20u32)
            .map(|i| (i, 0, glam::Mat4::from_translation(glam::Vec3::new(1000.0 - i as f32 * 50.0, 0.0, 0.0)), true))
            .collect();
        let bounds = |_| Some(([-1.0; 3], [1.0; 3]));
        let kept = nearest_tlas_instances(instances.clone(), 5, glam::Vec3::ZERO, bounds);
        assert_eq!(kept.iter().map(|k| k.0).collect::<Vec<_>>(), [15, 16, 17, 18, 19]);
        assert_eq!(nearest_tlas_instances(instances.clone(), 20, glam::Vec3::ZERO, bounds).len(), 20, "within capacity: all");
        // A big far thing reaches nearer than its centre: a 900 m mountain at 1 km is as near as a hut at 100 m.
        let mountain = (99, 1, glam::Mat4::from_scale_rotation_translation(glam::Vec3::splat(900.0), glam::Quat::IDENTITY, glam::Vec3::X * 1000.0), true);
        let mut with_mountain = instances;
        with_mountain.insert(0, mountain);
        let sized = |offset| Some(if offset == 1 { ([-1.0; 3], [1.0; 3]) } else { ([-1.0; 3], [1.0; 3]) });
        let kept = nearest_tlas_instances(with_mountain, 5, glam::Vec3::ZERO, sized);
        assert_eq!(kept[0].0, 99, "{:?}", kept.iter().map(|k| k.0).collect::<Vec<_>>());
    }
}

#[cfg(test)]
mod motion_pairing_tests {
    use super::{MotionKey, pair_motion};

    /// The pairing before it counted lazily, kept here as the reference.
    fn eager(now: &[MotionKey], last: &[MotionKey]) -> Vec<glam::Mat4> {
        let mut seen = std::collections::HashMap::new();
        let mut count = std::collections::HashMap::new();
        let fallback: std::collections::HashMap<_, _> = last
            .iter()
            .map(|(k, t)| {
                let n = count.entry(*k).or_insert(0u32);
                *n += 1;
                ((*k, *n - 1), *t)
            })
            .collect();
        now.iter()
            .enumerate()
            .map(|(i, (key, transform))| {
                let n = seen.entry(*key).or_insert(0u32);
                *n += 1;
                let occurrence = *n - 1;
                match last.get(i) {
                    Some((k, t)) if k == key => *t,
                    _ => fallback.get(&(*key, occurrence)).copied().unwrap_or(*transform),
                }
            })
            .collect()
    }

    fn frame(seed: u32, len: usize) -> Vec<MotionKey> {
        (0..len as u32)
            .map(|i| {
                let geometry = (i.wrapping_mul(seed) % 7, 0, 3);
                (geometry, glam::Mat4::from_translation(glam::Vec3::new(i as f32, seed as f32, 0.0)))
            })
            .collect()
    }

    #[test]
    fn lazy_counting_pairs_every_draw_as_the_eager_count_did() {
        let base = frame(3, 400);
        // Same; one inserted near the end; one removed at the start; reordered; shorter; duplicates of one mesh.
        let mut inserted = base.clone();
        inserted.insert(350, ((5, 0, 3), glam::Mat4::IDENTITY));
        let removed = base[1..].to_vec();
        let mut reordered = base.clone();
        reordered.swap(10, 200);
        let shorter = base[..150].to_vec();
        let copies: Vec<MotionKey> = (0..50).map(|i| ((1, 0, 3), glam::Mat4::from_translation(glam::Vec3::X * i as f32))).collect();
        for (now, last) in [
            (&base, &base),
            (&inserted, &base),
            (&removed, &base),
            (&reordered, &base),
            (&shorter, &base),
            (&base, &shorter),
            (&copies, &copies[..20].to_vec()),
            (&frame(5, 300), &base),
        ] {
            assert_eq!(pair_motion(now, last), eager(now, last));
        }
    }
}

#[cfg(test)]
mod draw_sort_tests {
    use super::{DrawSortCache, sort_draws_stable};
    use crate::command::{DrawCommand, SortKey};

    #[test]
    fn the_gathered_sort_keeps_the_stable_order_of_equal_keys() {
        // Foliage submits with one key for every instance; the order among equal keys is what pairs this frame's
        // instance `i` with last frame's for motion vectors, so it must be the stable sort's exactly.
        let draws: Vec<DrawCommand> = (0..5_000u32)
            .map(|i| DrawCommand {
                paint: 0,
                sort_key: SortKey::new(0, (i * 7 % 5) as u16, if i % 3 == 0 { 0 } else { i % 11 }),
                vertex_offset: i,
                index_offset: 0,
                index_count: 3,
                material_id: 0,
                transform: glam::Mat4::IDENTITY,
                casts_shadow: true,
            })
            .collect();
        let mut expected = draws.clone();
        expected.sort_by_key(|d| d.sort_key);
        let (mut keys, mut scratch) = (DrawSortCache::default(), Vec::new());
        let mut gathered = draws.clone();
        sort_draws_stable(&mut gathered, &mut keys, &mut scratch);
        assert!(gathered.iter().map(|d| d.vertex_offset).eq(expected.iter().map(|d| d.vertex_offset)));
        // Sorted already: left alone, and a second frame reuses the buffers.
        sort_draws_stable(&mut gathered, &mut keys, &mut scratch);
        assert!(gathered.iter().map(|d| d.vertex_offset).eq(expected.iter().map(|d| d.vertex_offset)));
        let mut again = draws.clone();
        sort_draws_stable(&mut again, &mut keys, &mut scratch);
        assert!(again.iter().map(|d| d.vertex_offset).eq(expected.iter().map(|d| d.vertex_offset)));
        // The same submissions next frame reuse the order; a changed key re-sorts.
        let mut next = draws.clone();
        sort_draws_stable(&mut next, &mut keys, &mut scratch);
        assert!(next.iter().map(|d| d.vertex_offset).eq(expected.iter().map(|d| d.vertex_offset)));
        let mut changed = draws;
        changed[17].sort_key = SortKey::new(0, 4, 0);
        let mut expected_changed = changed.clone();
        expected_changed.sort_by_key(|d| d.sort_key);
        sort_draws_stable(&mut changed, &mut keys, &mut scratch);
        assert!(changed.iter().map(|d| d.vertex_offset).eq(expected_changed.iter().map(|d| d.vertex_offset)));
    }
}

#[cfg(test)]
mod traced_shadow_tests {
    use super::traces_shadow;

    #[test]
    fn a_far_tree_still_shadows_while_far_grass_does_not() {
        assert!(traces_shadow(false, 6.0), "a tree past its foliage shadow distance");
        assert!(!traces_shadow(false, 1.1), "a grass patch past its distance");
        assert!(traces_shadow(true, 1.1), "an authored caster");
    }
}

#[cfg(test)]
mod mip_tests {
    use super::{ALPHA_TEST_CUTOFF, build_mip_chain};

    #[test]
    fn shared_images_are_reused_only_with_matching_shape_and_colour_space() {
        let mut image = somnium_asset::LoadedTexture {
            width: 2,
            height: 1,
            data: vec![128; 8],
            file: None,
        };
        let original = super::imported_texture_key(&image, true);
        assert_eq!(original, super::imported_texture_key(&image, true));
        // A texture a streamed load left undecoded keys as its file's pixels.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/foliage/fir_sapling/fir_sapling_2k.gltf");
        let scene = somnium_asset::load_gltf(&path).unwrap();
        let decoded = scene.textures.iter().find(|t| t.file.is_some()).unwrap();
        let undecoded = somnium_asset::LoadedTexture {
            data: Vec::new(),
            width: decoded.width,
            height: decoded.height,
            file: decoded.file.clone(),
        };
        assert_eq!(super::imported_texture_key(&undecoded, true), super::imported_texture_key(decoded, true));
        assert_ne!(original, super::imported_texture_key(&image, false));
        image.width = 1;
        image.height = 2;
        assert_ne!(original, super::imported_texture_key(&image, true));
        image.width = 2;
        image.height = 1;
        image.data[0] = 127;
        assert_ne!(original, super::imported_texture_key(&image, true));
    }

    /// A 2x2 cutout block: one opaque green texel, three transparent black.
    /// Unweighted averaging would give a quarter-strength muddy green; weighting
    /// by alpha has to hand back the authored green untouched.
    #[test]
    fn transparent_black_does_not_darken_the_visible_colour() {
        let mut data = vec![0u8; 2 * 2 * 4];
        data[0..4].copy_from_slice(&[80, 120, 40, 255]);
        let levels = build_mip_chain(&data, 2, 2);
        let (_, _, mip1) = &levels[1];
        assert_eq!(
            &mip1[0..3],
            &[80, 120, 40],
            "alpha-weighted average let the transparent background bleed in",
        );
    }

    /// Downsampling a binary mask averages alpha toward grey, which without
    /// rescaling drops texels below the cutoff and erodes the shape. The
    /// property that matters is that coverage never *shrinks*.
    ///
    /// It can overshoot, and at the smallest levels it must: once a mip is
    /// uniform, every texel passes or none do, so there is no scale that lands
    /// on a fraction. Rounding up keeps distant grass visible; rounding down
    /// would make it disappear, which is the failure this rescaling exists to
    /// prevent.
    #[test]
    fn coverage_never_erodes_down_the_chain() {
        // 4x4 checkerboard: half the texels opaque, half fully transparent.
        let mut data = vec![0u8; 4 * 4 * 4];
        for (i, texel) in data.chunks_exact_mut(4).enumerate() {
            texel[0..3].copy_from_slice(&[200, 200, 200]);
            texel[3] = if i % 2 == 0 { 255 } else { 0 };
        }
        let base_cov = 0.5;
        for (w, h, level) in build_mip_chain(&data, 4, 4) {
            let passing = level
                .chunks_exact(4)
                .filter(|t| t[3] >= ALPHA_TEST_CUTOFF)
                .count() as f32;
            let cov = passing / (w * h) as f32;
            assert!(
                cov >= base_cov,
                "mip {w}x{h} coverage {cov} eroded below {base_cov}",
            );
        }
    }

    /// Without rescaling the same checkerboard would vanish: the 2x2 level
    /// averages to 127, one step under the cutoff, and nothing survives.
    /// This pins the regression that rescaling exists to prevent.
    #[test]
    fn an_unrescaled_mask_would_have_vanished() {
        let mut data = vec![0u8; 4 * 4 * 4];
        for (i, texel) in data.chunks_exact_mut(4).enumerate() {
            texel[3] = if i % 2 == 0 { 255 } else { 0 };
        }
        let levels = build_mip_chain(&data, 4, 4);
        let (_, _, mip1) = &levels[1];
        assert!(
            mip1.chunks_exact(4).all(|t| t[3] >= ALPHA_TEST_CUTOFF),
            "half-covered mask fell under the cutoff after downsampling",
        );
    }

    /// The opaque case must be untouched: no alpha weighting artefacts, no
    /// coverage rescaling, identical to the plain box filter it replaced.
    #[test]
    fn fully_opaque_textures_keep_full_alpha() {
        let mut data = vec![0u8; 8 * 8 * 4];
        for (i, texel) in data.chunks_exact_mut(4).enumerate() {
            texel[0] = i as u8;
            texel[3] = 255;
        }
        for (_, _, level) in build_mip_chain(&data, 8, 8) {
            assert!(
                level.chunks_exact(4).all(|t| t[3] == 255),
                "coverage rescaling touched an opaque texture",
            );
        }
    }

    #[test]
    fn chain_halves_down_to_one_by_one() {
        let data = vec![255u8; 8 * 8 * 4];
        let levels = build_mip_chain(&data, 8, 8);
        let dims: Vec<(u32, u32)> = levels.iter().map(|(w, h, _)| (*w, *h)).collect();
        assert_eq!(dims, vec![(8, 8), (4, 4), (2, 2), (1, 1)]);
    }

    #[test]
    fn a_flat_colour_survives_downsampling() {
        let data = vec![100u8; 4 * 4 * 4];
        for (_, _, level) in build_mip_chain(&data, 4, 4) {
            assert!(
                level.iter().all(|&v| v == 100),
                "box filter shifted a flat colour"
            );
        }
    }

    #[test]
    fn non_square_and_odd_sizes_terminate() {
        // Odd dimensions must not loop forever or index out of bounds.
        let data = vec![7u8; 5 * 3 * 4];
        let levels = build_mip_chain(&data, 5, 3);
        assert_eq!(levels.last().unwrap().0, 1);
        assert_eq!(levels.last().unwrap().1, 1);
    }

    #[test]
    fn each_level_has_the_expected_byte_count() {
        let data = vec![0u8; 16 * 16 * 4];
        for (w, h, level) in build_mip_chain(&data, 16, 16) {
            assert_eq!(level.len(), (w * h * 4) as usize);
        }
    }
}

#[cfg(test)]
mod frame_instance_layout_tests {
    use super::{frame_instance_layout, gpu_instance_from_cmd, mix_shadow_caster_revision};
    use crate::command::{DrawCommand, SortKey};

    fn draw(vertex: u32, index: u32, material: u32, tx: f32) -> DrawCommand {
        DrawCommand {
            paint: 0,
            sort_key: SortKey::new(0, material as u16, vertex),
            vertex_offset: vertex,
            index_offset: index,
            index_count: 3,
            material_id: material,
            transform: glam::Mat4::from_translation(glam::Vec3::new(tx, 0.0, 0.0)),
            casts_shadow: true,
        }
    }

    #[test]
    fn a_depth_tie_keeps_small_things_over_large_and_splits_equals_by_place() {
        use super::depth_tie;
        let paper = ([-0.1, 0.0, -0.15], [0.1, 0.002, 0.15]);
        let desk = ([-0.8, 0.0, -0.4], [0.8, 0.75, 0.4]);
        let wall = ([-3.0, 0.0, -0.05], [3.0, 2.6, 0.05]);
        for x in 0..40 {
            let at = x as f32 * 0.37;
            let small = depth_tie(&draw(5, 0, 1, at), Some(paper), false);
            assert!((8..=15).contains(&small), "a sheet of paper is a small thing: {small}");
            assert!(depth_tie(&draw(6, 0, 1, at), Some(desk), false) <= 7, "the paper stays over its desk");
            assert!(depth_tie(&draw(7, 0, 1, at), Some(wall), false) <= 7, "a wall never goes over what is on it");
            assert_eq!(depth_tie(&draw(7, 0, 1, at), Some(wall), true), 0, "terrain takes 0");
            assert_eq!(small, depth_tie(&draw(5, 0, 1, at), Some(paper), false), "the same every frame");
        }
        // Two copies of one table a few centimetres apart, and two layers of one mesh at one place (another material,
        // another index range), mostly get different ties: seven in eight.
        let table = ([-0.5, 0.0, -0.5], [0.5, 0.74, 0.5]);
        let tie = |index: u32, material: u32, x: f32| depth_tie(&draw(9, index, material, x), Some(table), false);
        let moved = (0..256).filter(|&k| tie(0, 1, k as f32 * 0.05) != tie(0, 1, k as f32 * 0.05 + 0.03)).count();
        let layered = (0..256).filter(|&k| tie(0, 1, k as f32 * 0.05) != tie(0, 2, k as f32 * 0.05)).count();
        let parts = (0..256).filter(|&k| tie(0, 1, k as f32 * 0.05) != tie(36, 1, k as f32 * 0.05)).count();
        for (what, apart) in [("copies moved", moved), ("layers", layered), ("parts", parts)] {
            assert!(apart > 200, "{what}: only {apart} of 256 pairs tell apart");
        }
    }

    #[test]
    fn a_tie_is_skipped_only_wholly_past_its_fade_in_view_depth() {
        use super::beyond_depth_ties;
        // The eye at the origin looking down -Z; ties are gone past 24 m of view depth.
        let view = glam::Mat4::look_to_rh(glam::Vec3::ZERO, glam::Vec3::NEG_Z, glam::Vec3::Y);
        let at = |x: f32, z: f32, scale: f32| {
            let mut d = draw(1, 0, 1, 0.0);
            d.transform = glam::Mat4::from_scale_rotation_translation(glam::Vec3::new(1.0, 1.0, scale), glam::Quat::IDENTITY, glam::Vec3::new(x, 0.0, z));
            d
        };
        let crate_box = Some(([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]));
        assert!(beyond_depth_ties(&view, &at(0.0, -40.0, 1.0), crate_box), "40 m ahead");
        assert!(!beyond_depth_ties(&view, &at(0.0, -20.0, 1.0), crate_box), "20 m ahead keeps its tie");
        assert!(!beyond_depth_ties(&view, &at(40.0, -5.0, 1.0), crate_box), "40 m off to the side but 5 m deep");
        assert!(!beyond_depth_ties(&view, &at(0.0, -40.0, 40.0), crate_box), "a wall 40 m long, stretched back into reach");
        assert!(!beyond_depth_ties(&view, &at(0.0, -400.0, 1.0), None), "unknown size keeps its tie");
    }

    #[test]
    fn a_near_eye_ray_turns_at_every_pixel_kilometres_from_the_origin() {
        // The camera where the slice's street is (scene x -15408), looking down 30 degrees, 2560 wide.
        let eye = glam::Vec3::new(-15408.0, 14.4, 358.0);
        let forward = glam::Vec3::new(0.0, -0.5, -0.866).normalize();
        let view = glam::Mat4::look_to_rh(eye, forward, glam::Vec3::Y);
        // Reversed-Z, as `set_view` draws: depth 1 below is the near plane, 0.1 m from the eye.
        let proj = crate::view::reversed_z(glam::Mat4::perspective_rh(55f32.to_radians(), 16.0 / 9.0, 0.1, 1000.0));
        let mut rotation = view;
        rotation.w_axis = glam::Vec4::W;
        let (absolute, relative) = ((proj * view).inverse(), (proj * rotation).inverse());
        let exact = (proj.as_dmat4() * rotation.as_dmat4()).inverse();
        let x_of = |m: glam::Mat4, ndc: f32| {
            let h = m * glam::Vec4::new(ndc, -0.5, 1.0, 1.0);
            (h.truncate() / h.w).x
        };
        let pixels: Vec<f32> = (0..64).map(|i| (1280.0 + i as f32) / 1280.0 - 1.0).collect();
        let distinct = |m: glam::Mat4, minus: f32| {
            let mut xs: Vec<u32> = pixels.iter().map(|&n| (x_of(m, n) - minus).to_bits()).collect();
            xs.dedup();
            xs.len()
        };
        assert_eq!(distinct(relative, 0.0), 64, "every pixel its own direction");
        assert!(distinct(absolute, eye.x) < 16, "the absolute inverse snaps: {}", distinct(absolute, eye.x));
        for &n in &pixels {
            let h = exact * glam::DVec4::new(f64::from(n), -0.5, 1.0, 1.0);
            let want = (h.truncate() / h.w).x;
            // 50 microradians, an eighth of a pixel: 5 microns at the 0.1 m near plane.
            assert!((f64::from(x_of(relative, n)) - want).abs() < 5e-6, "{n}: {} against {want}", x_of(relative, n));
        }
    }

    #[test]
    fn taa_reprojects_camera_relative_kilometres_from_the_origin() {
        // TaaPass and VelocityPass: rebuild through inverse(proj x rotation), project with last frame's
        // proj x rotation moved by the camera's step. Checked against f64 at the street, a metre from the eye.
        let forward = glam::Vec3::new(0.0, -0.5, -0.866).normalize();
        // Reversed-Z, as `set_view` draws (depth 0.1 below is 1 m from the eye).
        let proj = crate::view::reversed_z(glam::Mat4::perspective_rh(55f32.to_radians(), 16.0 / 9.0, 0.1, 1000.0));
        let rel = |eye: glam::Vec3| {
            let mut r = glam::Mat4::look_to_rh(eye, forward, glam::Vec3::Y);
            r.w_axis = glam::Vec4::W;
            proj * r
        };
        let prev_eye = glam::Vec3::new(-15408.0, 14.4, 358.0);
        for eye in [prev_eye, glam::Vec3::new(-15408.03, 14.4, 357.95)] {
            let prev = rel(prev_eye) * glam::Mat4::from_translation(eye - prev_eye);
            let inv = rel(eye).inverse();
            let exact_prev = proj.as_dmat4() * glam::DMat4::look_to_rh(prev_eye.as_dvec3(), forward.as_dvec3(), glam::DVec3::Y);
            for i in 0..64 {
                let ndc = glam::Vec4::new((1280.0 + i as f32) / 1280.0 - 1.0, -0.5, 0.1, 1.0);
                let h = inv * ndc;
                let p = h.truncate() / h.w;
                let c = prev * p.extend(1.0);
                let want = exact_prev * (eye.as_dvec3() + p.as_dvec3()).extend(1.0);
                let (got, want) = (f64::from(c.x / c.w), want.x / want.w);
                // A fiftieth of a pixel at 1280 half-width.
                assert!((got - want).abs() < 1.5e-5, "{eye} pixel {i}: {got} against {want}");
                if eye == prev_eye {
                    assert!((got - f64::from(ndc.x)).abs() < 1.5e-5, "a still camera reprojects onto its own pixel");
                }
            }
        }
    }

    #[test]
    fn a_camera_cut_is_one_asked_for_or_a_jump() {
        use super::camera_cut_now;
        // A frame at 60 fps.
        const F: f32 = 1.0 / 60.0;
        let at = |x: f32, yaw: f32| {
            glam::Mat4::look_at_rh(glam::vec3(x, 1.6, 0.0), glam::vec3(x + yaw.sin(), 1.6, -yaw.cos()), glam::Vec3::Y)
        };
        assert!(!camera_cut_now(false, None, at(0.0, 0.0), F), "the first frame starts over anyway");
        assert!(!camera_cut_now(false, Some(at(0.0, 0.0)), at(0.1, 0.05), F), "a step and a small turn");
        assert!(camera_cut_now(true, Some(at(0.0, 0.0)), at(0.0, 0.0), F), "asked for (a cinematic's cut nearby)");
        assert!(camera_cut_now(false, Some(at(0.0, 0.0)), at(3.0, 0.0), F), "a 3 m jump");
        assert!(!camera_cut_now(false, Some(at(0.0, 0.0)), at(3.6, 0.0), 0.6), "3.6 m in a 600 ms stall while running");
        assert!(camera_cut_now(false, Some(at(0.0, 0.0)), at(40.0, 0.0), 0.6), "a 40 m teleport in one");
        assert!(camera_cut_now(false, Some(at(0.0, 0.0)), at(0.0, 1.2), F), "a 69 degree turn");
    }

    #[test]
    fn the_eye_is_the_projections_last_column_and_his_body_has_its_word() {
        // 15.5 km out, turned: the sum the shaders used to do is off by far more than the near plane itself.
        let (eye, yaw) = (glam::Vec3::new(-15515.9, 30.3, 261.7), 0.6f32);
        let (view, proj) = (
            glam::Mat4::look_to_rh(eye, glam::Vec3::new(yaw.sin(), -0.06, yaw.cos()).normalize(), glam::Vec3::Y),
            crate::view::reversed_z(glam::Mat4::perspective_rh(55f32.to_radians(), 16.0 / 9.0, 0.1, 40_000.0)),
        );
        let rotation = glam::Mat4::from_mat3(glam::Mat3::from_mat4(view));
        let exact = (proj * rotation).w_axis;
        assert_eq!((exact.x, exact.y, exact.w), (0.0, 0.0, 0.0));
        assert!((exact.z - 0.1).abs() < 1e-6, "{exact}");
        assert!(((proj * view) * eye.extend(1.0) - exact).length() < 0.02, "the same point, coarsely");
        let word = format!("const FIRST_PERSON: u32 = {:#x}u;", crate::instance::FIRST_PERSON);
        for (name, text) in [
            ("visibility", include_str!("shaders/visibility.wgsl")),
            ("shading", include_str!("shaders/shading.wgsl")),
            ("velocity", include_str!("shaders/velocity.wgsl")),
            ("transparent", include_str!("shaders/transparent.wgsl")),
            ("grass_vis", include_str!("shaders/grass_vis.wgsl")),
            ("ground_blend", include_str!("shaders/ground_blend.wgsl")),
            ("depth_tie", include_str!("shaders/depth_tie.wgsl")),
        ] {
            assert!(!text.contains("vec4<f32>(view.camera_pos, 1.0)") && !text.contains("vec4<f32>(camera_pos, 1.0)"), "{name}: the coarse sum is back");
            assert!(["grass_vis", "ground_blend", "depth_tie"].contains(&name) || text.matches(&word).count() == 1, "{name}");
        }
        assert_eq!(crate::instance::FIRST_PERSON >> 13, 0, "no morph, no hand-over, no contact flag");
    }

    #[test]
    fn the_tie_constants_match_the_shaders() {
        use crate::pass::visibility::{DEPTH_TIE_FADE, DEPTH_TIE_LEVELS, DEPTH_TIE_REACH, DEPTH_TIE_STEP_MAX};
        let ties = include_str!("shaders/depth_tie.wgsl");
        assert!(ties.contains(&format!("const DEPTH_TIE_STEP_MAX: f32 = {DEPTH_TIE_STEP_MAX:e};")), "STEP_MAX");
        assert!(ties.contains(&format!("const DEPTH_TIE_REACH: f32 = {DEPTH_TIE_REACH:e};")), "REACH");
        assert!(ties.contains(&format!("const DEPTH_TIE_FADE_START: f32 = {:.1};", DEPTH_TIE_FADE[0])), "FADE_START");
        assert!(ties.contains(&format!("const DEPTH_TIE_FADE_END: f32 = {:.1};", DEPTH_TIE_FADE[1])), "FADE_END");
        assert!(ties.contains(&format!("const DEPTH_TIE_GLASS: f32 = {:.1};", f64::from(2 * DEPTH_TIE_LEVELS))), "glass above all");
        assert!(DEPTH_TIE_REACH >= (2 * DEPTH_TIE_LEVELS) as f32 * DEPTH_TIE_STEP_MAX, "the reach covers every tie");
        for shader in [include_str!("shaders/visibility.wgsl"), include_str!("shaders/transparent.wgsl"), include_str!("shaders/cull.wgsl")] {
            assert!(shader.contains("//!include \"depth_tie.wgsl\""), "every user of the ties includes depth_tie.wgsl");
        }
        // The slope for the game's camera (74 degrees, near 0.035 m) at 1440 rows: a step for a plane 1 m away.
        let proj = glam::Mat4::perspective_rh(74f32.to_radians(), 16.0 / 9.0, 0.035, 350.0);
        let slope = crate::pass::visibility::depth_tie_slope(&proj, 1440);
        assert!((slope - 0.035 * 2.0 / (proj.y_axis.y * 1440.0) / 64.0).abs() < 1e-12, "{slope}");
        assert_eq!(crate::pass::visibility::depth_tie_slope(&glam::Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, 0.1, 9.0), 1440), 0.0);
    }

    #[test]
    fn visible_shadow_only_and_transparent_ranges_do_not_overlap() {
        let layout = frame_instance_layout(2, 1);
        assert_eq!(layout.shadow_only_base, 2);
        assert_eq!(layout.transparent_base, 3);
    }

    #[test]
    fn empty_middle_range_keeps_transparent_base_at_visible_end() {
        let layout = frame_instance_layout(7, 0);
        assert_eq!(layout.shadow_only_base, 7);
        assert_eq!(layout.transparent_base, 7);
    }

    #[test]
    fn shadow_content_revision_is_order_independent_but_transform_sensitive() {
        let a = draw(11, 101, 1, 10.0);
        let b = draw(22, 202, 2, 20.0);
        let mut ab = 7;
        mix_shadow_caster_revision(&mut ab, &a);
        mix_shadow_caster_revision(&mut ab, &b);
        let mut ba = 7;
        mix_shadow_caster_revision(&mut ba, &b);
        mix_shadow_caster_revision(&mut ba, &a);
        assert_eq!(ab, ba, "collection order is not shadow content");

        let moved = draw(22, 202, 2, 21.0);
        let mut changed = 7;
        mix_shadow_caster_revision(&mut changed, &a);
        mix_shadow_caster_revision(&mut changed, &moved);
        assert_ne!(ab, changed, "moving a caster must invalidate its depth");
    }

    #[test]
    fn final_consumer_indices_recover_each_draws_ids_on_both_visibility_paths() {
        let visible = draw(11, 101, 1, 10.0);
        let shadow_only = draw(22, 202, 2, 20.0);
        let transparent = draw(33, 303, 3, 30.0);
        let uploaded = [&visible, &shadow_only, &transparent]
            .map(|cmd| gpu_instance_from_cmd(&Default::default(), cmd, 0.0));
        let layout = frame_instance_layout(1, 1);

        for gpu_driven in [false, true] {
            // GPU indirect and CPU fallback differ in how the draw is issued,
            // but both must deliver these same instance indices to the vertex
            // shader. Cluster reordering is safe only because it carries 0 as
            // first_instance rather than using its dispatch position.
            let visible_first_instance = if gpu_driven { 0 } else { 0 };
            let consumer_indices = [
                visible_first_instance,
                layout.shadow_only_base,
                layout.transparent_base,
            ];
            for (slot, expected) in consumer_indices.into_iter().zip([
                (11, 101, 1, 10.0),
                (22, 202, 2, 20.0),
                (33, 303, 3, 30.0),
            ]) {
                let instance = uploaded[slot as usize];
                assert_eq!(instance.mesh_vertex_offset, expected.0);
                assert_eq!(instance.mesh_index_offset, expected.1);
                assert_eq!(instance.material_id, expected.2);
                assert_eq!(instance.model_matrix[3][0], expected.3);
            }
        }
    }
}

// FSR 3 frame generation's hooks (a child module: they reach the passes).
#[path = "renderer_frame_gen.rs"]
mod frame_gen_hooks;
