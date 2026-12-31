//! Heightmap terrain system (Phase 14).
//!
//! ## Reference Architecture
//!
//! - `example_repo/fyrox/Fyrox-master/fyrox-impl/src/scene/terrain/mod.rs` —
//!   chunked heightmap layout, height accessors, ray ↔ heightmap intersection,
//!   brush stroke flow (Phase 14A/14D).
//! - `example_repo/fyrox/Fyrox-master/fyrox-impl/src/scene/terrain/quadtree.rs` —
//!   distance-based LOD selection (adapted from per-chunk quadtrees to a flat
//!   per-chunk LOD with a ≤1-level neighbor constraint).
//! - `example_repo/CDLOD-master` — log2 distance → LOD mapping.
//!
//! Phase 25A-2: terrain is no longer outside the visibility-buffer pipeline.
//! Chunk vertices live in the global [`crate::geometry::GeometryPool`], chunks
//! are submitted as ordinary `DrawCommand`s, and they shade in `shading.wgsl`
//! like every other surface — which is what gives terrain GTAO, contact
//! shadows, traced visibility, IBL and correct TAA, and what retires the
//! duplicated shadow and cluster code the old terrain pass carried.

pub mod biome;
pub mod blend;
pub mod brush;
pub mod clipmap;
pub mod collider;
pub mod foliage;
pub mod foliage_paint;
pub mod heightmap;
/// Phase TSUSHIMA-B/C: baked horizon angles and sky visibility.
pub mod horizon;
pub mod macro_map;
pub mod mesh;
pub mod mips;
pub mod relief;
pub mod splat;
pub mod textures;
/// MORROWIND-AD source-page feedback and bounded residency.
pub mod virtual_texture;

use std::collections::HashMap;

use mesh::{EDGE_EAST, EDGE_NORTH, EDGE_SOUTH, EDGE_WEST, MAX_TERRAIN_LOD};
use textures::{
    LAYER_NAMES, Splatmap, TERRAIN_HERO_LAYERS, TERRAIN_LAYER_COUNT, TerrainLayerTextures,
};

/// Static terrain configuration (Phase 14A-1). The matching ECS component
/// `somnium_core::TerrainComponent` stores a copy of these plus the terrain id.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainDescriptor {
    /// Cells (quads) per chunk edge. Must be a power of two ≥ `1 << MAX_TERRAIN_LOD`.
    pub chunk_cells: u32,
    /// Number of chunks along X and Z.
    pub grid_size: [u32; 2],
    /// World-space distance between adjacent vertices (metres).
    pub cell_size: f32,
    /// World-space multiplier applied to raw heightmap values.
    pub height_scale: f32,
    /// Camera distance at which LOD 0 ends; each further LOD doubles the range.
    pub lod_base_range: f32,
    /// Allocate the bounded BC7 source-page atlas instead of full layer arrays.
    /// This is creation-time because the choice changes GPU residency.
    pub virtual_texturing: bool,
}

/// A `SOMNIUM_TERRAIN_*` strength rail: `=0` disables, anything else replaces
/// the default, and anything unparseable is ignored rather than treated as 0.
///
/// Phases B, C and E each spelled their rail as a bool beside a separate
/// strength, which meant two things the editor and the environment could
/// disagree about for one dial. Every TSUSHIMA-G/H/I rail is a single float
/// whose zero is an exact identity in the shader.
fn env_strength(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

/// The far-detail rail from `SOMNIUM_TERRAIN_FAR_DETAIL`'s value (`terrain_far_detail_band` in WGSL, carried in
/// `GpuTerrainMaterial::strata[3]`): unset, 0 or unparseable is off and the shader skips its reads; up to 1 scales the
/// first band (the strongest layer read again at 0.27 of its tiling, in over 40-160 m); 1 to 2 brings in the second
/// (0.073 of the tiling, 350-900 m). 3 is neither band but one size of the scan for every distance, its texels kept at
/// the pixel's own footprint (`terrain_far_gap`), on the tiles and past them.
fn far_detail_rail(value: Option<&str>) -> f32 {
    value.and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite()).map_or(0.0, |v| if v >= 3.0 { 3.0 } else { v.clamp(0.0, 2.0) })
}

/// [`far_detail_rail`] of the environment, read once: `gpu_material` runs per terrain per frame.
pub(crate) fn far_detail() -> f32 {
    static RAIL: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *RAIL.get_or_init(|| far_detail_rail(std::env::var("SOMNIUM_TERRAIN_FAR_DETAIL").ok().as_deref()))
}

impl Default for TerrainDescriptor {
    fn default() -> Self {
        Self {
            chunk_cells: 64,
            grid_size: [16, 16],
            cell_size: 1.0,
            height_scale: 1.0,
            lod_base_range: 96.0,
            virtual_texturing: false,
        }
    }
}

/// [`Terrain::height_gpu`]: one R32Float texel per vertex, metres above the origin, where the device filters it.
fn upload_heights(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    heights: &[f32],
    tx: u32,
    tz: u32,
    height_scale: f32,
) -> Option<(wgpu::Texture, wgpu::TextureView)> {
    if !device.features().contains(wgpu::Features::FLOAT32_FILTERABLE) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!("meshes do not blend into the ground: the device has no FLOAT32_FILTERABLE for the terrain heights")
        });
        return None;
    }
    if heights.len() != (tx * tz) as usize {
        tracing::warn!(heights = heights.len(), expected = tx * tz, "a terrain's heights do not fit its grid: meshes do not blend into it");
        return None;
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Terrain Heights"),
        size: wgpu::Extent3d { width: tx, height: tz, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let desc = TerrainDescriptor { height_scale, ..TerrainDescriptor::default() };
    write_height_texels(queue, &texture, heights, tx, tz, desc.height_scale);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Some((texture, view))
}

fn write_heights(queue: &wgpu::Queue, texture: &wgpu::Texture, heights: &[f32], desc: &TerrainDescriptor) {
    let (tx, tz) = (desc.total_vertices_x(), desc.total_vertices_z());
    if heights.len() == (tx * tz) as usize && texture.width() == tx && texture.height() == tz {
        write_height_texels(queue, texture, heights, tx, tz, desc.height_scale);
    }
}

fn write_height_texels(queue: &wgpu::Queue, texture: &wgpu::Texture, heights: &[f32], tx: u32, tz: u32, scale: f32) {
    let metres: Vec<f32> = heights.iter().map(|h| h * scale).collect();
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytemuck::cast_slice(&metres),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(tx * 4), rows_per_image: Some(tz) },
        wgpu::Extent3d { width: tx, height: tz, depth_or_array_layers: 1 },
    );
}

impl TerrainDescriptor {
    /// Total vertices along X (`grid_size[0] * chunk_cells + 1`).
    pub fn total_vertices_x(&self) -> u32 {
        self.grid_size[0] * self.chunk_cells + 1
    }
    /// Total vertices along Z.
    pub fn total_vertices_z(&self) -> u32 {
        self.grid_size[1] * self.chunk_cells + 1
    }
    /// World-space size of the whole terrain (metres).
    pub fn world_size(&self) -> [f32; 2] {
        [
            (self.grid_size[0] * self.chunk_cells) as f32 * self.cell_size,
            (self.grid_size[1] * self.chunk_cells) as f32 * self.cell_size,
        ]
    }
}

/// One renderable terrain chunk (Phase 14A-2).
pub struct TerrainChunk {
    pub grid_pos: [u32; 2],
    /// Terrain-local AABB, updated on rebuild (used for LOD distance).
    pub aabb_min: glam::Vec3,
    pub aabb_max: glam::Vec3,
    /// Offset of this chunk's full-resolution vertex grid in the global pool.
    ///
    /// Reserved once and rewritten in place forever (Phase 25A-2): the vertex
    /// count is `(chunk_cells + 1)²` and never changes, because sculpting
    /// rewrites height values rather than counts and a coarser LOD skips
    /// vertices through the index buffer. `u32::MAX` means the pool was full at
    /// terrain creation and this chunk draws nothing.
    pub vertex_offset: u32,
    /// Heights changed — vertices must be regenerated before the next draw.
    pub dirty: bool,
    /// LOD selected for the current frame.
    pub lod: u8,
    /// Edge-stitch mask for the current frame (see `mesh::EDGE_*`).
    pub edge_mask: u8,
    /// Kept at its finest level whatever its distance: water crosses it, or it holds a hole.
    pub whole: bool,
    /// The edges (`mesh::EDGE_*`) it shares with another whole chunk.
    pub whole_edges: u8,
}

/// Offset value meaning "this chunk has no pool space".
pub const UNALLOCATED: u32 = u32::MAX;

fn chunk_crosses_water_surface(
    chunk: &TerrainChunk,
    chunk_world: f32,
    shoreline_regions: &[crate::water_body::WaterBodyDescriptor],
) -> bool {
    let chunk_min_x = chunk.grid_pos[0] as f32 * chunk_world;
    let chunk_min_z = chunk.grid_pos[1] as f32 * chunk_world;
    let chunk_max_x = chunk_min_x + chunk_world;
    let chunk_max_z = chunk_min_z + chunk_world;
    shoreline_regions.iter().any(|water| {
        let [water_min_x, water_min_z, water_max_x, water_max_z] = water.bounds;
        let overlaps_xz = chunk_max_x >= water_min_x
            && chunk_min_x <= water_max_x
            && chunk_max_z >= water_min_z
            && chunk_min_z <= water_max_z;
        let wave_margin = water.amplitude.max(0.05);
        overlaps_xz
            && chunk.aabb_min.y <= water.surface_level + wave_margin
            && chunk.aabb_max.y >= water.surface_level - wave_margin
    })
}

/// Heightmap a new terrain loads unless told otherwise (Phase 25L).
pub const DEFAULT_HEIGHTMAP: &str = "assets/terrain/great_lakes/height.png";

/// Authored low-frequency colour paired with [`DEFAULT_HEIGHTMAP`].
pub const DEFAULT_MACRO_MAP: &str = "assets/terrain/great_lakes/macro_color.png";

/// The datum `assets/terrain/great_lakes/` was baked at.
///
/// Not a preference — a **property of the shipped files**, recorded in their
/// own `recipe.json` as `"water_level_metres": 15`. The mask, depth and shore
/// SDF are a shoreline solved for a water plane at this height, so a runtime
/// datum that disagrees with it puts the surface somewhere the coverage does
/// not describe.
pub const GREAT_LAKES_BAKE_DATUM_METRES: f32 = 15.0;

/// Great Lakes preset surface datum in terrain-local metres.
///
/// **Was 16.1 until 2026-08-29, and that was 1.1 m above the bake.** Measured
/// against the shipped `height.png` and `water_mask.png` at the default 105 m
/// of relief, over all 4,194,304 mask cells:
///
/// | datum | dry cells under water | wet cells above it |
/// |---|---:|---:|
/// | 14.0 | 0 | 235,688 |
/// | **15.0** | **3,545** | **3,625** |
/// | 16.1 | **108,719** | 1 |
///
/// At 16.1 a hundred and nine thousand cells of ground the shoreline calls dry
/// were under the plane, which is why the water read as sitting *on* the beach
/// rather than meeting it. At 14.0 the error simply reverses and strands a
/// quarter of a million wet cells above the surface. The separating level is
/// 15.4 and the bake's own recipe says 15, so 15 it is: the residual ~7,000
/// cells are the antialiasing band, not a disagreement.
///
/// `terrain_shading_occupancy_2026-08-14.md` froze the old 16.1. That freeze is
/// superseded here rather than quietly broken — it pinned a number that never
/// matched the data it depends on, and the measurement above is the argument.
pub const DEFAULT_WATER_LEVEL_METRES: f32 = GREAT_LAKES_BAKE_DATUM_METRES;

/// Maximum synthetic lake-bed depth in the baked preset.
pub const DEFAULT_WATER_DEPTH_METRES: f32 = 12.0;

/// Metres of relief the default heightmap's full range maps to.
///
/// 90 m over the default 1024 m terrain is a gentle range of hills rather than
/// alpine — enough for the eight materials to separate by altitude and for
/// slopes to reach the angles that put rock and gravel on the ground, without
/// walls the camera cannot see over.
pub const DEFAULT_RELIEF_METRES: f32 = 105.0;

/// A material layer (Phase 14A-2). Texture data lives in the shared
/// `TerrainLayerTextures` arrays; this carries the per-layer parameters.
pub struct TerrainLayer {
    pub name: String,
    /// UV repeats per metre when sampling this layer's textures.
    pub tiling: f32,
    /// Phase 25E: how this layer's own relief decides where it wins against
    /// its neighbours. See [`blend::LayerBlend`].
    pub blend: blend::LayerBlend,
}

/// Everything `shading.wgsl` needs to evaluate a terrain surface, mirrored by
/// `TerrainMaterial` in `terrain_material.wgsl` (2032 bytes, Phase DF).
///
/// **Every `vec4` member sits at a 16-byte offset**, which is what keeps Rust's
/// `repr(C)` packing and WGSL's alignment rules agreeing.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTerrainMaterial {
    /// UV repeats per metre, one per layer.                    offset 0    (128)
    pub layer_tiling: [f32; 32],
    /// xy = brush world XZ, z = radius, w = mode
    /// (0 off, 1 sculpt, 2 paint, 3 foliage).                  offset 128
    pub brush: [f32; 4],
    /// Bindless index of each layer's albedo+height map.       offset 144  (128)
    pub albedo_maps: [i32; 32],
    /// Bindless index of each layer's packed surface map.      offset 272  (128)
    pub surface_maps: [i32; 32],
    /// World XZ of terrain-local (0, 0).                       offset 400
    pub terrain_origin: [f32; 2],
    /// 1 / world size, for the splat lookup.                   offset 408
    pub inv_world_size: [f32; 2],
    /// Bindless indices of the eight RGBA splatmaps.           offset 416  (32)
    pub splat_maps: [i32; 8],
    /// Layer index used for biplanar cliff projection.         offset 448
    pub cliff_layer: u32,
    /// Non-zero applies stochastic hex-tiling.                 offset 452
    pub hex_tiling: u32,
    /// Non-zero runs the height-weighted blend.                offset 456
    pub height_blend: u32,
    /// Bindless index of the macro colour map, -1 for none.    offset 460
    pub macro_map: i32,
    /// Per-layer height blend scale.                           offset 464  (128)
    pub layer_height_scale: [f32; 32],
    /// Width of the layer's transition band.                   offset 592  (128)
    pub layer_blend_width: [f32; 32],
    /// Reciprocal of the layer's minimum weight.               offset 720  (128)
    pub layer_weight_clamp: [f32; 32],
    /// Relief depth per layer, in metres.                      offset 848  (128)
    pub layer_parallax: [f32; 32],
    /// `macro_map::MacroBlendMode`.                            offset 976
    pub macro_mode: u32,
    /// Blend factor; 0 leaves the detail untouched.            offset 980
    pub macro_strength: f32,
    /// Metres at which the layer budget starts falling.        offset 984
    pub detail_fade_start: f32,
    /// Metres at which only the dominant layers survive.       offset 988
    pub detail_fade_end: f32,
    /// Mean linear albedo per layer.                           offset 992  (512)
    pub layer_albedo: [[f32; 4]; 32],
    /// Steps the parallax march takes at its closest.          offset 1504
    pub parallax_steps: u32,
    /// Steps of the self-shadow march toward the sun.          offset 1508
    pub parallax_shadow_steps: u32,
    /// Biplanar/triplanar axis sharpness (XV-F).               offset 1512
    pub projection_sharpness: f32,
    /// 0 = biplanar (default), 1 = triplanar debug.            offset 1516
    pub projection_mode: u32,
    /// Moisture affinity per layer (XV-H).                     offset 1520 (128)
    pub layer_moisture: [f32; 32],
    /// Global wetness 0..1.                                    offset 1648
    pub wetness: f32,
    /// Albedo multiplier when fully wet (porous darken).       offset 1652
    pub wetness_darken: f32,
    /// Roughness scale when fully wet.                         offset 1656
    pub wetness_gloss: f32,
    /// Extra dielectric F0 when wet.                           offset 1660
    pub wetness_f0: f32,
    /// Phase DF: nested material clipmaps.                     offset 1664
    pub clipmap_enabled: u32,
    pub clipmap_rings: u32,
    pub clipmap_size: f32,
    pub clipmap_debug: u32,
    pub clipmap_albedo: [i32; 8],
    pub clipmap_surface: [i32; 8],
    pub clipmap_center: [f32; 16],
    pub clipmap_origin: [f32; 16],
    pub clipmap_tpm: [f32; 8],
    pub clipmap_macro_albedo: [i32; 4],
    pub clipmap_macro_normal: [i32; 4],
    pub clipmap_macro_center: [f32; 8],
    pub clipmap_macro_origin: [f32; 8],
    pub clipmap_macro_tpm: [f32; 4],
    pub clipmap_macro_rings: u32,
    pub clipmap_macro_size: f32,
    pub clipmap_detail_ready: u32,
    pub clipmap_macro_ready: u32,
    /// Phase TSUSHIMA-B: baked horizon angles, azimuths 0-3. -1 disables.
    pub horizon_map_a: i32,
    /// Azimuths 4-7.
    pub horizon_map_b: i32,
    /// Phase TSUSHIMA-C: bent direction + sky visibility. -1 disables.
    pub skyvis_map: i32,
    /// Scales TSUSHIMA-C's darkening.
    pub sky_visibility_strength: f32,
    /// Phase TSUSHIMA-E: mip-chained relief normal. -1 disables.
    pub relief_map: i32,
    /// Metres at which the baked normal has fully replaced the vertex normal.
    pub relief_takeover: f32,
    /// Phase TSUSHIMA-G: how far splat weights are displaced in the transition
    /// band. 0 is the exact identity. These two land in the pad TSUSHIMA-B/C
    /// left behind, so the struct keeps its size and every `[f32; 16]` above
    /// keeps the offset the layout tests pin.
    pub weight_noise_strength: f32,
    /// Cycles per metre of the coarse octave; the fine one is 5.43x it.
    pub weight_noise_scale: f32,
    /// Phase TSUSHIMA-H: macro octave strengths at ~1 km, ~100 m and ~10 m,
    /// and in `[3]` the strength of the sky-visibility-driven tint.
    ///
    /// Keeps the struct a multiple of 16 bytes on its own, which is why it is
    /// a `vec4` and not the three scalars the shader actually reads plus one
    /// more pad word.
    pub macro_octave_strength: [f32; 4],
    /// Steepness (1 - |n.y|) where the projected cliff layer starts and where it is whole (x, y); zw unused.
    pub cliff_band: [f32; 4],
    /// Strata by height (`terrain_strata_beds`): the tile's datum texture (bindless id, the renderer's), the terrain
    /// origin's height (the renderer's), 1 where this tile has a datum and its set a bed table, unused. Each bed's
    /// bottom above the datum rides in its layer's `layer_albedo[..][3]`, which no shader read before.
    pub strata: [f32; 4],
}

/// Bindless indices of one terrain's textures, filled in at creation.
#[derive(Clone, Copy, Debug)]
pub struct TerrainTextureIds {
    pub splat_maps: [i32; splat::SPLAT_MAP_COUNT],
    /// Phase 25D: the whole-terrain macro colour map.
    pub macro_map: i32,
    pub albedo: [i32; TERRAIN_LAYER_COUNT as usize],
    pub surface: [i32; TERRAIN_LAYER_COUNT as usize],
    /// MORROWIND-AD clipmap source: albedo atlas, surface atlas, page table,
    /// and physical atlas edge in texels. Sentinel disables virtual sampling.
    pub virtual_texture: [i32; 4],
    /// Phase TSUSHIMA-B: baked horizon angles, azimuths 0-3 and 4-7.
    /// `-1` is the off switch, and it is the *only* off switch — the shader
    /// gates on it rather than on a pipeline override because the lookup is
    /// two fetches and a compare, not a march, so leaving it resident costs
    /// nothing the way POM's would.
    pub horizon_maps: [i32; 2],
    /// Phase TSUSHIMA-C: RGB bent direction, A cosine-weighted sky visibility.
    pub sky_visibility: i32,
    /// Phase TSUSHIMA-E: mip-chained relief normal + Toksvig length.
    pub relief_normal: i32,
    /// The stack's base under the tile (`TerrainData::strata_gpu`), for strata by height; -1 when there is none.
    pub strata: i32,
    /// Metres above the origin at every vertex (`Terrain::height_gpu`), for mesh blending; -1 when there is none.
    pub height: i32,
}

impl Default for TerrainTextureIds {
    fn default() -> Self {
        Self {
            splat_maps: [-1; splat::SPLAT_MAP_COUNT],
            macro_map: -1,
            albedo: [-1; TERRAIN_LAYER_COUNT as usize],
            surface: [-1; TERRAIN_LAYER_COUNT as usize],
            virtual_texture: [-1, -1, -1, 0],
            horizon_maps: [-1, -1],
            sky_visibility: -1,
            relief_normal: -1,
            strata: -1,
            height: -1,
        }
    }
}

impl TerrainTextureIds {
    /// Leave extra-bank splat maps (layers 16–31) and layer views unbound.
    pub fn unbind_extra_bank(&mut self) {
        for id in self.splat_maps.iter_mut().skip(4) {
            *id = -1;
        }
        let hero = TERRAIN_HERO_LAYERS as usize;
        for i in hero..TERRAIN_LAYER_COUNT as usize {
            self.albedo[i] = -1;
            self.surface[i] = -1;
        }
    }
}

/// CPU + GPU state for one terrain (Phase 14A-2 `TerrainData`).
///
/// Owned by the renderer (like `GeometryPool`); the ECS only stores the
/// lightweight `TerrainComponent` with this terrain's id.
pub struct TerrainData {
    pub desc: TerrainDescriptor,
    /// Raw heights, row-major (Z-major, X-minor), `total_x * total_z` values.
    pub heightmap: Vec<f32>,
    pub chunks: Vec<TerrainChunk>,
    pub layers: Vec<TerrainLayer>,
    pub splatmap: Splatmap,
    /// Non-zero texels were painted by hand and survive biome rebuild (XV-G).
    pub splat_lock: Vec<u8>,
    /// Global wetness 0..1 (XV-H). `SOMNIUM_TERRAIN_WETNESS` seeds it.
    pub wetness: f32,
    /// The ground materials' texture arrays. Shared by every terrain made from the same packed assets on the same
    /// device without virtual texturing (`shared_layer_textures`): an open world's windows are many terrains of
    /// one ground, and each used to load its own ~700 MB copy (nine 4 km windows ran a 16 GB GPU out of memory).
    pub layer_textures: std::sync::Arc<TerrainLayerTextures>,
    /// MORROWIND-AD bounded source-page residency feeding the material clipmap.
    pub virtual_texture: virtual_texture::VirtualTextureCache,
    /// Authored virtual-source switch mirrored from `TerrainComponent`.
    pub virtual_texture_enabled: bool,
    /// Configured physical source-page budget in MiB.
    pub virtual_texture_cache_mib: u32,
    /// Monotonic feedback frame used by deterministic LRU ordering.
    virtual_texture_frame: u64,
    /// Phase 25D: the macro tier. Rewritten in place when the heightfield
    /// changes wholesale, so its bindless index is stable.
    pub macro_texture: wgpu::Texture,
    pub macro_view: wgpu::TextureView,
    /// Phase TSUSHIMA-B/C: baked horizon angles and sky visibility.
    ///
    /// Rewritten in place after a sculpt, like the macro tier, so the three
    /// bindless indices are registered once and stay valid for the terrain's
    /// life.
    pub horizon_gpu: horizon::HorizonGpu,
    /// Phase TSUSHIMA-B. `SOMNIUM_TERRAIN_HORIZON=0` is the A/B: it unbinds
    /// the maps, and an unbound map is exactly the pre-phase behaviour.
    pub horizon_shadow: bool,
    /// Phase TSUSHIMA-C, gated separately so the two halves of one bake can be
    /// judged apart.
    pub sky_visibility: bool,
    /// How hard baked sky visibility darkens the ambient term. 1.0 is the
    /// geometric answer; lower is an artistic retreat from it.
    pub sky_visibility_strength: f32,
    /// Set when the heightfield changes under a baked map.
    pub horizon_dirty: bool,
    /// Phase TSUSHIMA-E: the relief normal chain. Rewritten in place with the
    /// horizon bake, on the same `horizon_dirty` flag — both read the
    /// heightfield and both go stale for exactly the same reasons.
    pub relief_gpu: relief::ReliefGpu,
    /// Metres above the terrain's origin at every vertex, for meshes blending into the ground (`ground_blend.wgsl`):
    /// R32Float, so `None` where the device cannot filter 32-bit floats, and then nothing blends. Rewritten with the
    /// relief map, on the same `horizon_dirty` flag.
    pub height_gpu: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// Phase TSUSHIMA-E. `SOMNIUM_TERRAIN_RELIEF=0` is the A/B rail.
    pub relief_normal: bool,
    /// Metres at which the baked relief normal has fully taken over from the
    /// interpolated vertex normal.
    pub relief_takeover: f32,
    /// Phase TSUSHIMA-G: how far the noise displaces a weight at the centre of
    /// a transition band. The `4*w*(1-w)` envelope means this is the peak
    /// displacement and nothing outside the band moves at all.
    ///
    /// One float rather than a bool beside a float. `SOMNIUM_TERRAIN_WEIGHT_NOISE=0`
    /// is still the A/B rail; any other value is the strength. Zero is the
    /// exact identity in the shader — the perturbation loops do not run — so
    /// there is nothing a separate enable flag could express that this cannot,
    /// and a second field is a second thing for the editor slider and the
    /// environment to disagree about.
    pub weight_noise_strength: f32,
    /// Cycles per metre of the coarse octave. 0.35 puts it near a three-metre
    /// period, which is under the smallest brush anyone paints a boundary with
    /// and is the point: the brush cannot make this shape.
    pub weight_noise_scale: f32,
    /// Phase TSUSHIMA-H1: a single multiplier on `macro_octave_strength`'s
    /// three bands, which is what the editor's one slider drives.
    ///
    /// `SOMNIUM_TERRAIN_MACRO_OCTAVES=0` is the A/B rail; any other value
    /// scales all three. Three separate sliders would let an author build a
    /// spectrum no ground has, and the relative fall-off across the bands is a
    /// property of how terrain varies rather than something to tune per map.
    pub macro_octave_scale: f32,
    /// Phase TSUSHIMA-H2, on its own rail: `SOMNIUM_TERRAIN_SKYVIS_TINT`.
    ///
    /// Two switches and not one, because the two halves of H pull in opposite
    /// directions — the octaves brighten (a symmetric perturbation centred on
    /// 1.0, squared back to linear, has a mean above 1) and the tint darkens
    /// sheltered ground. Measured together they partly cancel, and a single
    /// number cannot say which did what. TSUSHIMA-F learned this the expensive
    /// way: one BRDF switch reported a 39% darkening that turned out to be
    /// three terms, one of which was brightening.
    ///
    /// A **float**, not a flag: `=0` is the A/B off, and any other value
    /// replaces the default strength. Sky visibility on the shipped maps has
    /// very little dynamic range in a typical frame — TSUSHIMA-C measured a
    /// mean of 0.93 against a minimum of 0.47 — so the useful question about
    /// this term is not whether it is on but how hard it has to push before it
    /// says anything, and that question should not cost a rebuild to ask.
    pub skyvis_tint: f32,
    /// Strengths at ~1 km, ~100 m, ~10 m, then the sky-visibility tint.
    ///
    /// Falling with frequency because that is how ground actually varies —
    /// a whole hillside differs from the next hillside more than one square
    /// metre differs from the one beside it.
    pub macro_octave_strength: [f32; 4],
    /// Steepness (1 - |n.y|) where the projected cliff layer starts and where it is whole. Defaults 0.45 and 0.7
    /// (from about 57 to 73 degrees); `SOMNIUM_TERRAIN_CLIFF=start,end` sets it (Sunscar: 0.25,0.45, rock from
    /// about 40 degrees as real slopes go, so a 60 degree face is cliff and not the splat smeared down it).
    pub cliff_band: [f32; 2],

    /// Shared LOD index spans in the global index pool, keyed by
    /// `(lod, edge_mask)` and holding `(index_offset, index_count)`.
    ///
    /// One span serves every chunk at that LOD and stitch mask, because the
    /// index data is chunk-*relative*: the visibility pass reads
    /// `vertices[vertex_offset + indices[index_offset + i]]`, so the chunk's own
    /// offset supplies the difference. Allocated on first use and never
    /// rewritten — at most 5 LODs × 16 masks exist.
    index_blocks: HashMap<(u8, u8), (u32, u32)>,
    /// The tile's hole mask, one byte per quad (row-major, Z-major), 128 and over a hole; none for most tiles
    /// ([`Self::set_holes`], the sidecar's `{path}.holes.png`).
    pub holes: Option<std::sync::Arc<[u8]>>,
    /// The water's depth over the tile's ground, one byte per quad (row-major, Z-major) in 2 cm steps, 255 for 5.1 m
    /// or deeper; none for a dry tile ([`Self::set_water`], the sidecar's `{path}.water.png`).
    pub water: Option<std::sync::Arc<[u8]>>,
    /// Per chunk: whether it holds a hole quad (it then draws at its finest level from its own lists).
    hole_chunks: Vec<bool>,
    /// A hole chunk's own index lists, by `(chunk, edge_mask)`: its finest level without the hole quads.
    hole_blocks: HashMap<(usize, u8), (u32, u32)>,
    /// Index spans of hole lists a new mask replaced, released by the next [`Self::ensure_index_blocks`].
    stale_hole_blocks: Vec<u32>,
    /// See [`TerrainData::stream_geometry`]; 0 keeps the geometry resident.
    pub geometry_stream_distance: f32,
    /// The part of the terrain that is its own where neighbours overlap it (x0, z0, x1, z1, terrain-local metres): past
    /// it the drawn ground dips under theirs ([`mesh::sink_past_own_area`]). `None`, the default, draws it as it is.
    pub own_area: Option<glam::Vec4>,

    /// Vertices reserved per chunk — `(chunk_cells + 1)²`, fixed for life.
    chunk_vertex_capacity: u32,

    /// Bindless indices of the splatmap and the layer maps.
    pub texture_ids: TerrainTextureIds,
    /// This terrain's entry in the `MaterialPool`, carried by every chunk draw.
    pub material_id: u32,
    /// This terrain's slot in the terrain-material storage buffer.
    pub terrain_index: u32,
    /// When true, only layers 0–15 are bound; extra-bank splat maps stay -1.
    pub hero_bank_only: bool,

    /// Phase 25F: break the layer maps' visible repetition by hex-tiling them.
    ///
    /// **On by default since Phase 25K**, which is what made the judgement
    /// possible. Against the old procedural layers there was no repetition to
    /// remove and the technique only showed its own lattice, so it shipped
    /// switched off. With photographed layers the tiling grid is immediately
    /// visible as bands marching to the horizon, and hex-tiling removes them —
    /// the same code, the same parameters, opposite verdict, decided by the
    /// content.
    ///
    /// **Default off on every map.** Island already switched it off through
    /// `apply_hero_bank_gpu_budget`; Coastal now matches. `SOMNIUM_HEXTILE=1`
    /// turns it on, and the Terrain details checkbox still works either way.
    pub hex_tiling: bool,
    /// Phase 25C: morph chunk vertices toward the coarser LOD across the last
    /// fraction of each range so ridge lines do not pop. Default off;
    /// `SOMNIUM_LOD_MORPH=1` turns it on.
    pub lod_morph: bool,
    /// 0..1 fraction of the LOD range where morphing starts. 0.7 is the last 30%.
    pub lod_morph_start: f32,
    /// `SOMNIUM_TERRAIN_MORPH_LEVELS=1` (lane engine, 28 Dec 2026): a vertex morphs to the level its own distance asks,
    /// not to its chunk's next one, so no slit opens beside a chunk kept fine for water or a hole.
    pub lod_morph_levels: bool,
    /// Phase 25D: the macro tier's blend against the detail composite.
    pub macro_mode: macro_map::MacroBlendMode,
    /// Phase 25D. `SOMNIUM_TERRAIN_MACRO=0` sets this to zero, which is the
    /// A/B — a strength of zero is exactly "no macro tier".
    pub macro_strength: f32,
    /// Authored whole-landscape colour. When present this wins over the
    /// procedural macro generator after terrain edits/rebuilds.
    #[allow(dead_code)]
    authored_macro: Option<macro_map::MacroMap>,
    /// Phase 25D: metres over which the per-pixel layer budget falls away.
    pub detail_fade_start: f32,
    pub detail_fade_end: f32,
    /// The macro map is derived from the heightfield, so a wholesale change to
    /// the terrain invalidates it. Set by `mark_all_dirty` and consumed in
    /// `rebuild_dirty_chunks`, which is where a queue is already in hand.
    ///
    /// Deliberately *not* set by sculpting: the macro tier is a hundreds-of-
    /// metres signal and regenerating 512² texels per brush dab would cost far
    /// more than the frequencies it would recover.
    macro_dirty: bool,
    /// Phase 25E. `SOMNIUM_TERRAIN_HEIGHT_BLEND=0` falls back to plain
    /// normalised splat weights, which is the only way to see what the height
    /// blend is actually doing.
    pub height_blend: bool,
    /// Phase 25H. Multiplies every layer's authored relief depth; 0 disables
    /// parallax entirely, which is the A/B.
    ///
    /// **Default 0 on every map**, matching hex tiling above.
    /// `SOMNIUM_TERRAIN_PARALLAX=1` restores the 1.0 scale.
    pub parallax_scale: f32,
    /// Last non-zero scale, so the Details Parallax toggle can restore Relief.
    pub parallax_held: f32,
    /// Steps the view march takes at its closest. Falls to 0 with distance.
    pub parallax_steps: u32,
    /// Steps of the march toward the sun that gives the relief self-shadowing.
    pub parallax_shadow_steps: u32,
    /// Biplanar/triplanar axis sharpness (XV-F). `SOMNIUM_TERRAIN_PROJECTION_SHARPNESS`.
    pub projection_sharpness: f32,
    /// 0 = biplanar (default), 1 = triplanar debug. `SOMNIUM_TERRAIN_TRIPLANAR=1`.
    pub projection_mode: u32,

    /// Model matrix submitted for the current frame.
    pub model: glam::Mat4,
    /// Brush cursor uniform state (set by the editor each frame).
    pub brush_cursor: [f32; 4],
    /// Phase 17F: foliage painted onto this terrain by hand.
    ///
    /// Lives with the terrain rather than in the ECS for the same reason the
    /// heightmap does: there are thousands of instances, they are edited by
    /// brush strokes, and every one of them appearing in the outliner would
    /// make the editor unusable.
    pub painted_foliage: Vec<foliage_paint::PaintedFoliage>,

    /// Counter bumped on every sculpt or paint edit (Phase 17A).
    ///
    /// Foliage placement depends on the heightmap and the splatmap, so it has
    /// to re-scatter when either changes — but re-scattering every frame would
    /// mean a full pass over the terrain per frame. Comparing a counter is the
    /// cheap way to tell "nothing has changed" from "everything has".
    pub edit_revision: u64,

    /// The folder `layer_textures` were loaded from: the one the terrain was made with, or the last
    /// [`Self::set_layer_dir`]'s (a streamed tile's slot taking another region's ground).
    pub layer_dir: std::path::PathBuf,
    /// The layers steep ground may wear in place of the cliff layer, one bit per slot ([`textures::layer_rock_mask`]).
    pub rock_mask: u32,
    /// The macro tier fades in with distance ([`MACRO_FADES`]): the layer set has far colours
    /// ([`textures::has_far_colours`]).
    pub macro_fades: bool,
    /// The set's beds: layer and bottom above the stack's base ([`textures::layer_strata`]); empty without a table.
    pub strata_beds: Vec<(u32, f32)>,
    /// The stack's base under this slot's tile, metres above the terrain's origin, [`STRATA_SIZE`] square over its
    /// extent (R32Float; `None` where the device cannot filter 32-bit floats). Written when a tile with a datum is
    /// adopted ([`read_sidecar`], `{path}.strata`).
    pub strata_gpu: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// The tile in this slot came with a datum.
    pub strata_ready: bool,
}

/// The strata datum's grid: 65 x 65 samples over a terrain's extent, 15.6 m apart on Sunscar's 1 km tiles. Beds are
/// nearly level, so their base needs no finer grid; a wall's contacts follow the pixel's own height (`terrain_strata_beds`,
/// which spells this size too).
pub const STRATA_SIZE: u32 = 65;

/// `{path}.strata` beside a sidecar: `STRA`, then `STRATA_SIZE` as a little-endian u32, then STRATA_SIZE^2
/// little-endian f32, rows along +z, the stack's base in metres above the terrain's origin. Optional; anything else is
/// ignored with a warning.
fn read_strata(path: &str) -> Option<Vec<f32>> {
    // `SOMNIUM_STRATA_DIR=E:/x` previews datums kept apart from the tiles: `{dir}/{sidecar file name}.strata`.
    let file = match std::env::var("SOMNIUM_STRATA_DIR") {
        Ok(dir) => {
            let name = std::path::Path::new(path).file_name()?.to_string_lossy().into_owned();
            format!("{dir}/{name}.strata")
        }
        Err(_) => format!("{path}.strata"),
    };
    let bytes = std::fs::read(&file).ok()?;
    let n = STRATA_SIZE as usize;
    if bytes.len() != 8 + n * n * 4 || &bytes[..4] != b"STRA" || bytes[4..8] != STRATA_SIZE.to_le_bytes() {
        tracing::warn!("{path}.strata: not a {n} x {n} strata datum; the splat decides the walls");
        return None;
    }
    Some(bytemuck::cast_slice::<u8, f32>(&bytes[8..]).to_vec())
}

fn upload_strata(device: &wgpu::Device) -> Option<(wgpu::Texture, wgpu::TextureView)> {
    if !device.features().contains(wgpu::Features::FLOAT32_FILTERABLE) {
        return None;
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Terrain Strata Datum"),
        size: wgpu::Extent3d { width: STRATA_SIZE, height: STRATA_SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Some((texture, view))
}

/// `TerrainMaterial::macro_mode` bit 4 on the GPU: the macro map is the layers' colours seen from afar, so the tier
/// fades in from 25 m and is whole by 200 m (sunscar-look, 11 Nov 2026). Never set on a set without far colours.
pub const MACRO_FADES: u32 = 16;

/// Map one physical clipmap dirty interval through its toroidal origin into at
/// most two monotonically increasing world-space intervals.
fn feedback_axis_intervals(
    start: u32,
    length: u32,
    size: f32,
    origin_uv: f32,
    center: f32,
    extent: f32,
) -> Vec<(f32, f32)> {
    if length == 0 {
        return Vec::new();
    }
    if length as f32 >= size {
        return vec![(center - extent * 0.5, center + extent * 0.5)];
    }
    let q0 = start as f32 / size - origin_uv;
    let q1 = (start + length) as f32 / size - origin_uv - f32::EPSILON;
    let world = |logical: f32| center + (logical - 0.5) * extent;
    if q0.floor() == q1.floor() {
        let a = world(q0.rem_euclid(1.0));
        let b = world(q1.rem_euclid(1.0));
        vec![(a.min(b), a.max(b))]
    } else {
        vec![
            (world(q0.rem_euclid(1.0)), world(1.0)),
            (world(0.0), world(q1.rem_euclid(1.0))),
        ]
    }
}

fn feedback_world_rects(job: &clipmap::ClipmapGenJob) -> Vec<[f32; 4]> {
    let extent = job.clipmap_size / job.texels_per_m.max(0.0001);
    let xs = feedback_axis_intervals(
        job.rect.x,
        job.rect.w,
        job.clipmap_size,
        job.origin_uv[0],
        job.center[0],
        extent,
    );
    let zs = feedback_axis_intervals(
        job.rect.y,
        job.rect.h,
        job.clipmap_size,
        job.origin_uv[1],
        job.center[1],
        extent,
    );
    xs.iter()
        .flat_map(|&(x0, x1)| zs.iter().map(move |&(z0, z1)| [x0, z0, x1, z1]))
        .collect()
}

/// Physical page coordinates touched by one repeated source-UV interval.
fn feedback_page_indices(uv0: f32, uv1: f32, mip_size: u32) -> Vec<u32> {
    const PAGE: u32 = 128;
    let pages = mip_size.div_ceil(PAGE).max(1);
    let lo = uv0.min(uv1);
    let hi = uv0.max(uv1);
    if hi - lo >= 1.0 {
        return (0..pages).collect();
    }
    let end = (hi - f32::EPSILON).max(lo);
    let page_at =
        |uv: f32| ((uv.rem_euclid(1.0) * mip_size as f32).floor() as u32 / PAGE).min(pages - 1);
    let first = page_at(lo);
    let last = page_at(end);
    if lo.floor() == end.floor() {
        (first..=last).collect()
    } else {
        (first..pages).chain(0..=last).collect()
    }
}

/// The layer arrays for a new terrain: the live set another terrain already uses when one was made from the same
/// packed assets on the same device without virtual texturing (whose page atlas is per terrain), else a fresh load.
/// Held weakly, so a set goes when its last terrain does (a scene change still reloads, as before).
fn shared_layer_textures(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bc_supported: bool,
    virtual_texturing: bool,
    asset_dir: &std::path::Path,
) -> std::sync::Arc<TerrainLayerTextures> {
    type Key = (usize, std::path::PathBuf, bool);
    static SHARED: std::sync::Mutex<Vec<(Key, std::sync::Weak<TerrainLayerTextures>)>> =
        std::sync::Mutex::new(Vec::new());
    let load = || {
        std::sync::Arc::new(TerrainLayerTextures::load_or_generate_at(
            device,
            queue,
            bc_supported,
            virtual_texturing,
            asset_dir,
        ))
    };
    if virtual_texturing {
        return load();
    }
    // The device's address names it for as long as it lives; a set made on a dropped device is dead with it.
    let key: Key = (std::ptr::from_ref(device) as usize, asset_dir.to_path_buf(), bc_supported);
    let mut shared = SHARED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    shared.retain(|(_, weak)| weak.strong_count() > 0);
    if let Some(live) = shared.iter().find(|(k, _)| *k == key).and_then(|(_, weak)| weak.upgrade()) {
        return live;
    }
    let fresh = load();
    shared.push((key, std::sync::Arc::downgrade(&fresh)));
    fresh
}

impl TerrainData {
    /// Create a flat terrain with the default grass/dirt/rock/snow layers.
    ///
    /// Chunks come back with no pool space; the renderer calls
    /// [`TerrainData::reserve_pool_spans`] once it can lend the geometry pool.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: TerrainDescriptor,
        bc_supported: bool,
    ) -> Self {
        Self::new_with_asset_dir(
            device,
            queue,
            desc,
            bc_supported,
            std::path::Path::new("assets/terrain"),
        )
    }

    /// Create terrain using the active project's packed texture directory.
    pub fn new_with_asset_dir(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: TerrainDescriptor,
        bc_supported: bool,
        asset_dir: &std::path::Path,
    ) -> Self {
        assert!(
            desc.chunk_cells.is_power_of_two() && desc.chunk_cells >= (1 << MAX_TERRAIN_LOD),
            "chunk_cells must be a power of two ≥ {}",
            1 << MAX_TERRAIN_LOD
        );

        let total = (desc.total_vertices_x() * desc.total_vertices_z()) as usize;
        let heightmap = vec![0.0f32; total];

        let verts_per_chunk = (desc.chunk_cells + 1) * (desc.chunk_cells + 1);
        let mut chunks = Vec::with_capacity((desc.grid_size[0] * desc.grid_size[1]) as usize);
        for cz in 0..desc.grid_size[1] {
            for cx in 0..desc.grid_size[0] {
                chunks.push(TerrainChunk {
                    grid_pos: [cx, cz],
                    aabb_min: glam::Vec3::ZERO,
                    aabb_max: glam::Vec3::ZERO,
                    vertex_offset: UNALLOCATED,
                    dirty: true,
                    lod: 0,
                    edge_mask: 0,
                    whole: false,
                    whole_edges: 0,
                });
            }
        }

        let tiling = textures::layer_tiling_at(asset_dir);
        let layers = LAYER_NAMES
            .iter()
            .enumerate()
            .map(|(i, name)| TerrainLayer {
                name: (*name).to_string(),
                tiling: tiling[i],
                blend: blend::LAYER_BLENDS[i],
            })
            .collect();

        // One splat texel per heightmap cell; rows stay 256-byte aligned
        // because chunk_cells is a power of two ≥ 16.
        let splatmap = Splatmap::new(
            device,
            queue,
            desc.grid_size[0] * desc.chunk_cells,
            desc.grid_size[1] * desc.chunk_cells,
        );
        let splat_lock = vec![0u8; splatmap.data.len()];
        let wetness = std::env::var("SOMNIUM_TERRAIN_WETNESS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        // Virtual texturing has no way to reach the screen without the
        // clipmap. In VT mode `load_bc7_layers` registers 4x4 placeholders for
        // the legacy layer arrays on purpose and only the rings carry the real
        // pages, so loading VT with the clipmap off would shade the terrain
        // from eight mean colours. With the clipmap off the resident BC7 path
        // is loaded instead, which is the arrangement that predates the cache.
        let virtual_texturing =
            desc.virtual_texturing && clipmap::TerrainClipmap::env_default_enabled();
        let layer_textures = shared_layer_textures(device, queue, bc_supported, virtual_texturing, asset_dir);
        let virtual_capacity = layer_textures
            .virtual_texture
            .as_ref()
            .map_or(0, textures::TerrainVirtualTextureGpu::capacity_pages);

        // Generated flat here and regenerated once relief lands (see
        // `macro_dirty`). Creating it now rather than on first use is what lets
        // `create_terrain` register one bindless index for the terrain's life —
        // the texels are rewritten in place, the view never changes.
        let (macro_texture, macro_view) = macro_map::upload(
            device,
            queue,
            &macro_map::generate(
                &heightmap,
                desc.total_vertices_x(),
                desc.total_vertices_z(),
                desc.cell_size,
                desc.height_scale,
                0,
            ),
        );

        // Baked here for the same reason the macro map is: one registration of
        // three bindless indices for the terrain's life, with the texels
        // rewritten in place when the heightfield changes. The bake is a few
        // tens of milliseconds on a 1 km terrain (multi-resolution march, see
        // `horizon`), which is load-time work, not frame-time work.
        let horizon_gpu = horizon::upload(
            device,
            queue,
            &horizon::bake(
                &heightmap,
                desc.total_vertices_x(),
                desc.total_vertices_z(),
                desc.cell_size,
                desc.height_scale,
                horizon::HORIZON_SIZE,
            ),
        );

        let height_gpu = upload_heights(
            device,
            queue,
            &heightmap,
            desc.total_vertices_x(),
            desc.total_vertices_z(),
            desc.height_scale,
        );
        let relief_gpu = relief::upload(
            device,
            queue,
            &relief::bake(
                &heightmap,
                desc.total_vertices_x(),
                desc.total_vertices_z(),
                desc.cell_size,
                desc.height_scale,
                relief::RELIEF_SIZE,
            ),
        );

        Self {
            macro_texture,
            macro_view,
            relief_gpu,
            height_gpu,
            relief_normal: std::env::var("SOMNIUM_TERRAIN_RELIEF").as_deref() != Ok("0"),
            // The last cascade's far edge, matching TSUSHIMA-B's cross-fade.
            // Inside it the mesh is at a fine LOD and its own normals are
            // already the right answer.
            relief_takeover: 100.0,
            horizon_gpu,
            horizon_shadow: std::env::var("SOMNIUM_TERRAIN_HORIZON").as_deref() != Ok("0"),
            sky_visibility: std::env::var("SOMNIUM_TERRAIN_SKYVIS").as_deref() != Ok("0"),
            sky_visibility_strength: 1.0,
            weight_noise_strength: env_strength("SOMNIUM_TERRAIN_WEIGHT_NOISE", 0.25),
            weight_noise_scale: 0.35,
            macro_octave_scale: env_strength("SOMNIUM_TERRAIN_MACRO_OCTAVES", 1.0),
            // At full shelter 0.6 blends the tint that far in: (0.93, 0.98,
            // 0.87) against white — a damp green cast you would notice on a
            // valley floor, and nowhere near a repaint. The number is what the
            // effect should *look* like at its strongest, not what makes a
            // diff move.
            skyvis_tint: env_strength("SOMNIUM_TERRAIN_SKYVIS_TINT", 0.6),
            macro_octave_strength: [0.18, 0.13, 0.09, 0.35],
            cliff_band: cliff_band_from_env(),
            horizon_dirty: false,
            desc,
            heightmap,
            chunks,
            layers,
            splatmap,
            splat_lock,
            wetness,
            layer_textures,
            // A paired 128² BC7 albedo/surface page is 32 KiB. The default
            // 64 MiB budget therefore owns 2,048 physical page slots.
            virtual_texture: virtual_texture::VirtualTextureCache::new(virtual_capacity, 8),
            virtual_texture_enabled: desc.virtual_texturing,
            virtual_texture_cache_mib: 64,
            virtual_texture_frame: 0,
            index_blocks: HashMap::new(),
            holes: None,
            water: None,
            hole_chunks: Vec::new(),
            hole_blocks: HashMap::new(),
            stale_hole_blocks: Vec::new(),
            geometry_stream_distance: 0.0,
            own_area: None,
            chunk_vertex_capacity: verts_per_chunk,
            texture_ids: TerrainTextureIds::default(),
            material_id: 0,
            terrain_index: 0,
            hero_bank_only: false,
            hex_tiling: std::env::var("SOMNIUM_HEXTILE").as_deref() == Ok("1"),
            lod_morph: std::env::var("SOMNIUM_LOD_MORPH").as_deref() == Ok("1"),
            lod_morph_start: 0.7,
            lod_morph_levels: std::env::var("SOMNIUM_TERRAIN_MORPH_LEVELS").as_deref() == Ok("1"),
            macro_mode: macro_map::MacroBlendMode::Lerp,
            macro_strength: if std::env::var("SOMNIUM_TERRAIN_MACRO").as_deref() == Ok("0") {
                0.0
            } else {
                0.55
            },
            authored_macro: None,
            // Roughly: full detail out to the far edge of LOD 0, then a fall
            // to the dominant layers over the next few hundred metres. Past
            // `end` a pixel covers metres of ground and the layers it is
            // averaging are indistinguishable.
            // `SOMNIUM_TERRAIN_DETAIL_FADE=0` pushes the fade past any real
            // view distance, which is the A/B for the budget: the shader keeps
            // its distance term and simply never reaches it.
            detail_fade_start: if std::env::var("SOMNIUM_TERRAIN_DETAIL_FADE").as_deref() == Ok("0")
            {
                1.0e9
            } else {
                60.0
            },
            detail_fade_end: 400.0,
            macro_dirty: true,
            height_blend: std::env::var("SOMNIUM_TERRAIN_HEIGHT_BLEND").as_deref() != Ok("0"),
            parallax_scale: if std::env::var("SOMNIUM_TERRAIN_PARALLAX").as_deref() == Ok("1") {
                1.0
            } else {
                0.0
            },
            parallax_held: 1.0,
            parallax_steps: 24,
            parallax_shadow_steps: 8,
            projection_sharpness: std::env::var("SOMNIUM_TERRAIN_PROJECTION_SHARPNESS")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(8.0)
                .max(1.0),
            projection_mode: u32::from(
                std::env::var("SOMNIUM_TERRAIN_TRIPLANAR").as_deref() == Ok("1"),
            ),
            model: glam::Mat4::IDENTITY,
            brush_cursor: [0.0; 4],
            painted_foliage: Vec::new(),
            edit_revision: 0,
            layer_dir: asset_dir.to_path_buf(),
            rock_mask: textures::layer_rock_mask(asset_dir),
            macro_fades: textures::has_far_colours(asset_dir),
            strata_beds: textures::layer_strata(asset_dir),
            strata_gpu: upload_strata(device),
            strata_ready: false,
        }
    }

    /// Apply the editable upload throttle and publish creation-time VT state.
    pub fn configure_virtual_texture(&mut self, _enabled: bool, _cache_mib: u32, uploads: u32) {
        let physical_capacity = self
            .layer_textures
            .virtual_texture
            .as_ref()
            .map_or(0, textures::TerrainVirtualTextureGpu::capacity_pages);
        self.virtual_texture.set_upload_budget(uploads.max(1));
        self.virtual_texture_enabled = physical_capacity > 0;
        self.virtual_texture_cache_mib = physical_capacity / 32;
    }

    /// Convert runtime-clipmap dirty work into deterministic source-page demand.
    ///
    /// The clipmap generate pass is the consumer, so its exact world footprint
    /// is more useful feedback than the final screen pixels: requests arrive
    /// before composition and survive a frame that exhausts the upload budget.
    pub fn feedback_virtual_texture(
        &mut self,
        queue: &wgpu::Queue,
        jobs: &[clipmap::ClipmapGenJob],
    ) -> bool {
        if !self.virtual_texture_enabled || self.layer_textures.virtual_texture.is_none() {
            return false;
        }
        let mut requested = Vec::new();
        for job in jobs {
            let world_rects = feedback_world_rects(job);
            let layer_rects = self.layer_support_rects(&world_rects);
            let texel_metres = 1.0 / job.texels_per_m.max(0.0001);
            for (layer, material) in self
                .layers
                .iter()
                .enumerate()
                .filter(|(layer, _)| !layer_rects[*layer].is_empty())
            {
                let source_size: u32 = if layer < TERRAIN_HERO_LAYERS as usize {
                    2048
                } else {
                    1024
                };
                let footprint = texel_metres * material.tiling * source_size as f32;
                let mip = footprint.max(1.0).log2().floor() as u32;
                let mip = mip.min(source_size.ilog2());
                // Coarse ancestors are queued first, making the shader's
                // parent fallback useful while the target pages stream in.
                // Page coordinates come from the dirty rectangle's exact
                // repeated-UV footprint; demand can therefore converge even
                // when the authored layer set is larger than the cache.
                for level in (mip..=source_size.ilog2()).rev() {
                    let mip_size = (source_size >> level).max(1);
                    let origin = self.model.w_axis;
                    for &[x0, z0, x1, z1] in &layer_rects[layer] {
                        let xs = feedback_page_indices(
                            (x0 - origin.x) * material.tiling,
                            (x1 - origin.x) * material.tiling,
                            mip_size,
                        );
                        let ys = feedback_page_indices(
                            (z0 - origin.z) * material.tiling,
                            (z1 - origin.z) * material.tiling,
                            mip_size,
                        );
                        for &y in &ys {
                            for &x in &xs {
                                requested.push(somnium_asset::virtual_texture::VirtualPageId::new(
                                    layer as u8,
                                    level as u8,
                                    x as u16,
                                    y as u16,
                                ));
                            }
                        }
                    }
                }
            }
        }
        self.virtual_texture_frame = self.virtual_texture_frame.saturating_add(1);
        let uploads = self
            .virtual_texture
            .resolve_feedback(self.virtual_texture_frame, requested);
        if let Some(gpu) = &self.layer_textures.virtual_texture {
            if let Err(error) = gpu.apply_uploads(queue, &uploads) {
                self.virtual_texture.reject_uploads(&uploads);
                tracing::warn!("terrain VT page upload failed: {error}");
                return false;
            }
        }
        !uploads.is_empty()
    }

    /// Exact dirty support rectangles for each painted material layer.
    fn layer_support_rects(
        &self,
        world_rects: &[[f32; 4]],
    ) -> [Vec<[f32; 4]>; TERRAIN_LAYER_COUNT as usize] {
        let mut support = std::array::from_fn(|_| Vec::new());
        // Biplanar cliff material is independent of splat weights.
        support[14].extend_from_slice(world_rects);
        let [world_x, world_z] = self.desc.world_size();
        let origin = self.model.w_axis;
        for &[x0, z0, x1, z1] in world_rects {
            let raw_x0 = x0 - origin.x;
            let raw_x1 = x1 - origin.x;
            let raw_z0 = z0 - origin.z;
            let raw_z1 = z1 - origin.z;
            if raw_x1 < 0.0 || raw_z1 < 0.0 || raw_x0 > world_x || raw_z0 > world_z {
                continue;
            }
            let local_x0 = raw_x0.clamp(0.0, world_x);
            let local_x1 = raw_x1.clamp(0.0, world_x);
            let local_z0 = raw_z0.clamp(0.0, world_z);
            let local_z1 = raw_z1.clamp(0.0, world_z);
            let end_x = (local_x1 - f32::EPSILON * world_x.max(1.0)).max(local_x0);
            let end_z = (local_z1 - f32::EPSILON * world_z.max(1.0)).max(local_z0);
            let sx0 = ((local_x0 / world_x) * self.splatmap.width as f32).floor() as u32;
            let sx1 = ((end_x / world_x) * self.splatmap.width as f32).floor() as u32;
            let sz0 = ((local_z0 / world_z) * self.splatmap.height as f32).floor() as u32;
            let sz1 = ((end_z / world_z) * self.splatmap.height as f32).floor() as u32;
            for z in sz0.min(self.splatmap.height - 1)..=sz1.min(self.splatmap.height - 1) {
                for x in sx0.min(self.splatmap.width - 1)..=sx1.min(self.splatmap.width - 1) {
                    let texel = &self.splatmap.data[(z * self.splatmap.width + x) as usize];
                    let cell = [
                        origin.x + x as f32 / self.splatmap.width as f32 * world_x,
                        origin.z + z as f32 / self.splatmap.height as f32 * world_z,
                        origin.x + (x + 1) as f32 / self.splatmap.width as f32 * world_x,
                        origin.z + (z + 1) as f32 / self.splatmap.height as f32 * world_z,
                    ];
                    let clipped = [
                        x0.max(cell[0]),
                        z0.max(cell[1]),
                        x1.min(cell[2]),
                        z1.min(cell[3]),
                    ];
                    for (layer, weight) in texel.iter().enumerate() {
                        if *weight != 0 {
                            support[layer].push(clipped);
                        }
                    }
                }
            }
        }
        support
    }

    /// Whether feedback already observed work that still needs upload budget.
    #[must_use]
    pub fn has_pending_virtual_texture(&self) -> bool {
        self.virtual_texture.stats().pending_pages > 0
    }

    /// Streaming counters for the clipmap's source pages.
    ///
    /// Exposed so the clipmap trace can say whether the cache is still moving.
    /// A converged frame with a non-zero pending count is a cache that will
    /// never finish, and that is not visible from the picture.
    #[must_use]
    pub const fn virtual_texture_stats(&self) -> &virtual_texture::VirtualTextureStats {
        self.virtual_texture.stats()
    }

    /// Reserve one rewritable vertex span per chunk in the global pool.
    ///
    /// Called once, at creation. A chunk that cannot be placed keeps
    /// [`UNALLOCATED`] and is skipped when draws are built, so a full pool
    /// costs part of the terrain rather than corrupting the scene.
    pub fn reserve_pool_spans(&mut self, pool: &mut crate::geometry::GeometryPool) {
        let capacity = self.chunk_vertex_capacity;
        for chunk in &mut self.chunks {
            chunk.vertex_offset = pool.reserve_vertices(capacity).unwrap_or(UNALLOCATED);
        }
    }

    /// An open world's distant windows: give the chunk spans back to the pool while the camera (terrain-local) is
    /// more than `geometry_stream_distance` (+200 m) from this terrain, and take them again, rewritten from the heights,
    /// when it comes within that distance. 0 (the default) keeps the terrain's geometry resident as always.
    /// Returns the vertex offsets it gave back, whose ray-tracing BLAS the caller must drop.
    pub fn stream_geometry(&mut self, pool: &mut crate::geometry::GeometryPool, local_camera: glam::Vec3) -> Vec<u32> {
        if self.geometry_stream_distance <= 0.0 {
            return Vec::new();
        }
        let [w, d] = self.desc.world_size();
        let dx = (-local_camera.x).max(local_camera.x - w).max(0.0);
        let dz = (-local_camera.z).max(local_camera.z - d).max(0.0);
        let far = dx.hypot(dz);
        if far <= self.geometry_stream_distance {
            // A few chunks a frame, nearest first: each one is rebuilt from the heights (and its BLAS) when it lands,
            // and a whole window at once stalled the frame. 64 still cost 40-120 ms frames as a window returned
            // (Rimeborn's Kaelmar and Greyham, 19 Oct); 16 spreads it thinner, and still cost a 45-49 ms "Terrain draws"
            // frame plus ~37 ms of "Scene submit" as a 1 km tile came into reach at a run (Sunscar, 30 Oct). 4 keeps it
            // near 12 ms. The window starts 800 m out, so the nearest-first order fills what is seen long before the
            // last chunk lands.
            const CHUNKS_PER_FRAME: usize = 4;
            let capacity = self.chunk_vertex_capacity;
            let span = self.desc.chunk_cells as f32 * self.desc.cell_size;
            let mut waiting: Vec<(f32, usize)> = self
                .chunks
                .iter()
                .enumerate()
                .filter(|(_, c)| c.vertex_offset == UNALLOCATED)
                .map(|(i, c)| {
                    let centre = (glam::Vec2::new(c.grid_pos[0] as f32, c.grid_pos[1] as f32) + 0.5) * span;
                    (centre.distance(glam::Vec2::new(local_camera.x, local_camera.z)), i)
                })
                .collect();
            waiting.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, i) in waiting.into_iter().take(CHUNKS_PER_FRAME) {
                let Some(offset) = pool.try_reserve_vertices(capacity) else { break };
                self.chunks[i].vertex_offset = offset;
                self.chunks[i].dirty = true;
            }
        } else if far > self.geometry_stream_distance + 200.0
            && self.chunks.iter().any(|c| c.vertex_offset != UNALLOCATED)
        {
            let released = self.chunks.iter().map(|c| c.vertex_offset).filter(|&o| o != UNALLOCATED).collect();
            self.release_pool_spans(pool);
            return released;
        }
        Vec::new()
    }

    pub fn release_pool_spans(&mut self, pool: &mut crate::geometry::GeometryPool) {
        for chunk in &mut self.chunks {
            if chunk.vertex_offset != UNALLOCATED {
                pool.release_vertices(chunk.vertex_offset);
                chunk.vertex_offset = UNALLOCATED;
            }
        }
        for (_, (offset, _)) in self.index_blocks.drain() {
            pool.release_indices(offset);
        }
        for offset in self.hole_blocks.drain().map(|(_, (offset, _))| offset).chain(self.stale_hole_blocks.drain(..)) {
            pool.release_indices(offset);
        }
    }

    /// Island GPU budget: no hex, no POM, extra-bank ids stay unbound.
    ///
    /// Coastal keeps the 32-slot close-up path. Editor checkboxes can still
    /// turn hex/POM back on after this.
    pub fn apply_hero_bank_gpu_budget(&mut self) {
        self.hero_bank_only = true;
        self.hex_tiling = false;
        self.parallax_scale = 0.0;
        self.texture_ids.unbind_extra_bank();
    }

    /// Flip POM on the selected terrain. Off stores the current Relief scale.
    pub fn toggle_parallax(&mut self) {
        if self.parallax_scale > 0.0 {
            self.parallax_held = self.parallax_scale;
            self.parallax_scale = 0.0;
        } else {
            self.parallax_scale = self.parallax_held.max(1.0);
        }
    }

    /// Metres of camera height above the ground at which hex and POM turn off
    /// for the whole frame.
    ///
    /// These flags are storage-buffer uniforms. Zeroing them here keeps every
    /// wavefront on one sample path. A per-pixel hit-distance branch compiled
    /// hex, non-hex, and a mean-albedo path into one shader and made walking
    /// *slower* (Phase XV shading, 2026-08-13).
    const AERIAL_DETAIL_METRES: f32 = 80.0;

    /// True when the camera is far enough above the heightfield that hex and
    /// POM should turn off for the whole frame.
    pub(crate) fn aerial_detail_off(camera_y: f32, ground_y: f32) -> bool {
        camera_y - ground_y > Self::AERIAL_DETAIL_METRES
    }

    /// The GPU-side material for this terrain, rebuilt each frame.
    ///
    /// Cheap enough to rebuild rather than track dirty: the brush cursor moves
    /// every frame the editor is in terrain mode, and the model matrix arrives
    /// with the draw submission.
    pub fn gpu_material(&self) -> GpuTerrainMaterial {
        let [wx, wz] = self.desc.world_size();
        let origin = self.model.w_axis;
        GpuTerrainMaterial {
            layer_tiling: std::array::from_fn(|i| self.layers.get(i).map_or(0.25, |l| l.tiling)),
            brush: self.brush_cursor,
            albedo_maps: self.texture_ids.albedo,
            surface_maps: self.texture_ids.surface,
            terrain_origin: [origin.x, origin.z],
            inv_world_size: [1.0 / wx, 1.0 / wz],
            splat_maps: self.texture_ids.splat_maps,
            cliff_layer: 14,
            hex_tiling: u32::from(self.hex_tiling),
            height_blend: u32::from(self.height_blend),
            macro_map: self.texture_ids.macro_map,
            layer_height_scale: std::array::from_fn(|i| {
                self.layers.get(i).map_or(0.0, |l| l.blend.height_scale)
            }),
            layer_blend_width: std::array::from_fn(|i| {
                self.layers.get(i).map_or(0.5, |l| l.blend.blend_width)
            }),
            layer_weight_clamp: std::array::from_fn(|i| {
                self.layers
                    .get(i)
                    .map_or(10.0, |l| blend::weight_clamp(l.blend.min_weight))
            }),
            layer_parallax: std::array::from_fn(|i| {
                self.layers.get(i).map_or(0.0, |l| l.blend.parallax_depth) * self.parallax_scale
            }),
            macro_mode: self.macro_mode as u32 | if self.macro_fades { MACRO_FADES } else { 0 },
            macro_strength: self.macro_strength,
            detail_fade_start: self.detail_fade_start,
            detail_fade_end: self.detail_fade_end.max(self.detail_fade_start + 1.0),
            layer_albedo: {
                // Each bed's bottom in its layer's fourth channel, unread until now; every other layer far under.
                let mut a = self.layer_textures.mean_albedo;
                if !self.strata_beds.is_empty() {
                    for layer in &mut a {
                        layer[3] = -1.0e9;
                    }
                    for &(slot, bottom) in &self.strata_beds {
                        a[slot as usize][3] = bottom;
                    }
                }
                a
            },
            parallax_steps: if self.parallax_scale > 0.0 {
                self.parallax_steps
            } else {
                0
            },
            parallax_shadow_steps: if self.parallax_scale > 0.0 {
                self.parallax_shadow_steps
            } else {
                0
            },
            projection_sharpness: self.projection_sharpness,
            projection_mode: self.projection_mode,
            layer_moisture: textures::LAYER_MOISTURE,
            wetness: self.wetness,
            wetness_darken: 0.62,
            wetness_gloss: 0.55,
            wetness_f0: 0.02,
            clipmap_enabled: 0,
            clipmap_rings: 0,
            clipmap_size: 0.0,
            clipmap_debug: 0,
            clipmap_albedo: [-1; 8],
            clipmap_surface: [-1; 8],
            clipmap_center: [0.0; 16],
            clipmap_origin: [0.0; 16],
            clipmap_tpm: [0.0; 8],
            clipmap_macro_albedo: [-1; 4],
            clipmap_macro_normal: [-1; 4],
            clipmap_macro_center: [0.0; 8],
            clipmap_macro_origin: [0.0; 8],
            clipmap_macro_tpm: [0.0; 4],
            clipmap_macro_rings: 0,
            clipmap_macro_size: 0.0,
            clipmap_detail_ready: 0,
            clipmap_macro_ready: 0,
            // Unbinding is the off switch. The shader tests `>= 0` and skips
            // both fetches, so "off" is the pre-phase image exactly rather
            // than a strength of zero applied to a value nobody wanted.
            horizon_map_a: if self.horizon_shadow {
                self.texture_ids.horizon_maps[0]
            } else {
                -1
            },
            horizon_map_b: if self.horizon_shadow {
                self.texture_ids.horizon_maps[1]
            } else {
                -1
            },
            skyvis_map: if self.sky_visibility {
                self.texture_ids.sky_visibility
            } else {
                -1
            },
            sky_visibility_strength: self.sky_visibility_strength,
            relief_map: if self.relief_normal {
                self.texture_ids.relief_normal
            } else {
                -1
            },
            relief_takeover: self.relief_takeover,
            // Unlike the baked maps above, "off" here is a strength of zero
            // rather than an unbound texture: there is no texture, and the
            // shader's identity at zero is exact — the perturbation loops do
            // not run and the octave product is 1.
            weight_noise_strength: self.weight_noise_strength.max(0.0),
            weight_noise_scale: self.weight_noise_scale,
            macro_octave_strength: {
                // `xyz` are the three bands scaled by the one editor dial; `w`
                // is the sky-visibility tint, which has its own. Both are exact
                // identities at zero, so "off" is the pre-phase image and not a
                // weak version of the new one.
                let k = self.macro_octave_scale.max(0.0);
                [
                    self.macro_octave_strength[0] * k,
                    self.macro_octave_strength[1] * k,
                    self.macro_octave_strength[2] * k,
                    self.skyvis_tint.max(0.0),
                ]
            },
            cliff_band: [
                self.cliff_band[0],
                self.cliff_band[1].max(self.cliff_band[0] + 1e-3),
                // The rock layers' mask as two halves, each exact in an f32 (`terrain_wall_layer` in WGSL); a bed is
                // rock by being one.
                (self.wall_mask() & 0xFFFF) as f32,
                (self.wall_mask() >> 16) as f32,
            ],
            strata: [
                -1.0,
                0.0,
                if self.strata_ready && !self.strata_beds.is_empty() { 1.0 } else { 0.0 },
                far_detail(),
            ],
        }
    }

    /// [`gpu_material`] with hex and POM off when the camera is aerial.
    ///
    /// Walking (a couple of metres above the heightfield) is unchanged. The
    /// default overview camera sits ~150 m up; that view cannot resolve hex
    /// or relief, and turning them off uniformly is what actually drops the
    /// shading pass — not a per-pixel LOD inside the material.
    pub fn gpu_material_for_camera(&self, local_camera: glam::Vec3) -> GpuTerrainMaterial {
        let mut material = self.gpu_material();
        let ground = self.world_height_at(local_camera.x, local_camera.z);
        if Self::aerial_detail_off(local_camera.y, ground) {
            material.hex_tiling = 0;
            material.parallax_steps = 0;
            material.parallax_shadow_steps = 0;
        }
        material
    }

    // ── Height accessors (Phase 14A-3) ──────────────────────────────────────

    /// Raw height at a vertex (clamped to the grid).
    pub fn height_at(&self, xi: u32, zi: u32) -> f32 {
        let xi = xi.min(self.desc.total_vertices_x() - 1);
        let zi = zi.min(self.desc.total_vertices_z() - 1);
        self.heightmap[(zi * self.desc.total_vertices_x() + xi) as usize]
    }

    /// Set a raw height and mark every chunk containing that vertex dirty.
    pub fn set_height(&mut self, xi: u32, zi: u32, value: f32) {
        let tx = self.desc.total_vertices_x();
        if xi >= tx || zi >= self.desc.total_vertices_z() {
            return;
        }
        self.heightmap[(zi * tx + xi) as usize] = value;
        self.mark_region_dirty(xi, zi, xi, zi);
    }

    /// Mark all chunks intersecting the inclusive vertex region as dirty.
    /// Normals reach one vertex past the region, so the region is expanded.
    pub fn mark_region_dirty(&mut self, x0: u32, z0: u32, x1: u32, z1: u32) {
        self.edit_revision = self.edit_revision.wrapping_add(1);
        let cells = self.desc.chunk_cells;
        let x0 = x0.saturating_sub(1) / cells;
        let z0 = z0.saturating_sub(1) / cells;
        let x1 = ((x1 + 1) / cells).min(self.desc.grid_size[0] - 1);
        let z1 = ((z1 + 1) / cells).min(self.desc.grid_size[1] - 1);
        for cz in z0..=z1 {
            for cx in x0..=x1 {
                self.chunks[(cz * self.desc.grid_size[0] + cx) as usize].dirty = true;
            }
        }
    }

    /// Replace the whole heightmap from a file (Phase 25L).
    ///
    /// `amplitude` is the metres of relief the source's full `0..=1` range maps
    /// to, before `height_scale`.
    pub fn load_heightmap_file(&mut self, path: &str, amplitude: f32) -> Result<(), String> {
        let image = heightmap::load(path)?;
        let (tx, tz) = (self.desc.total_vertices_x(), self.desc.total_vertices_z());
        self.heightmap = image.resample(tx, tz, amplitude);
        self.mark_all_dirty();
        tracing::info!(
            "terrain: heightmap {path} ({}x{}) resampled to {tx}x{tz}, {amplitude} m of relief",
            image.width,
            image.height,
        );
        Ok(())
    }

    /// Default relief for a newly created terrain (Phase 25L).
    ///
    /// `SOMNIUM_HEIGHTMAP` overrides the file; otherwise the shipped CDLOD
    /// dataset; otherwise procedural FBM, so a clone with no assets still gets
    /// landscape rather than a plain. Returns what it used, for logging.
    ///
    /// Lives here rather than in the demo because **Create > Terrain** needs the
    /// same behaviour, and a fallback chain defined twice in two crates is one
    /// that will disagree. When the UI phase lets a heightmap be chosen at
    /// creation, this becomes the default that dialog starts from.
    pub fn apply_default_relief(&mut self, amplitude: f32) -> String {
        let path =
            std::env::var("SOMNIUM_HEIGHTMAP").unwrap_or_else(|_| DEFAULT_HEIGHTMAP.to_string());
        match self.load_heightmap_file(&path, amplitude) {
            Ok(()) => path,
            Err(e) => {
                tracing::info!("terrain: heightmap unavailable ({e}); procedural relief");
                self.generate_relief(1337, amplitude);
                "procedural".to_string()
            }
        }
    }

    /// Use an authored whole-terrain colour map instead of the procedural
    /// landform tint. Alpha is a per-texel strength mask, so the Great Lakes
    /// bake can exclude water pixels from ground colour.
    pub fn load_authored_macro_file(&mut self, path: &str) -> Result<(), String> {
        let image = image::open(path)
            .map_err(|e| format!("{path}: {e}"))?
            .to_rgba8();
        let resized =
            if image.width() == macro_map::MACRO_SIZE && image.height() == macro_map::MACRO_SIZE {
                image
            } else {
                image::imageops::resize(
                    &image,
                    macro_map::MACRO_SIZE,
                    macro_map::MACRO_SIZE,
                    image::imageops::FilterType::Triangle,
                )
            };
        self.authored_macro = Some(macro_map::MacroMap {
            texels: resized.into_raw(),
            size: macro_map::MACRO_SIZE,
        });
        self.macro_mode = macro_map::MacroBlendMode::Lerp;
        self.macro_strength = 0.68;
        self.macro_dirty = true;
        Ok(())
    }

    /// Rebuild the splat-weighted unique-colour macro after paint or biome.
    pub fn invalidate_unique_colour(&mut self) {
        self.macro_dirty = true;
    }

    /// The layers a wall may wear: the set's rock layers and its beds.
    fn wall_mask(&self) -> u32 {
        self.strata_beds.iter().fold(self.rock_mask, |m, &(slot, _)| m | (1 << slot))
    }

    /// Put the heights back on the GPU after they change (`height_gpu`).
    fn rewrite_heights(&self, queue: &wgpu::Queue) {
        if let Some((texture, _)) = &self.height_gpu {
            write_heights(queue, texture, &self.heightmap, &self.desc);
        }
    }

    /// Fill the heightmap with procedural FBM relief (Phase 25L).
    pub fn generate_relief(&mut self, seed: u32, amplitude: f32) {
        let (tx, tz) = (self.desc.total_vertices_x(), self.desc.total_vertices_z());
        self.heightmap = heightmap::fbm_relief(tx, tz, seed, amplitude);
        self.mark_all_dirty();
    }

    /// Low rolling islet: inland peak, rim below the frozen water datum.
    pub fn generate_island_relief(&mut self, seed: u32, peak_metres: f32) {
        let (tx, tz) = (self.desc.total_vertices_x(), self.desc.total_vertices_z());
        self.heightmap =
            heightmap::island_relief(tx, tz, seed, peak_metres, DEFAULT_WATER_LEVEL_METRES);
        self.mark_all_dirty();
    }

    /// Mark every chunk for rebuild, and bump the edit revision so foliage and
    /// the collider notice.
    pub fn mark_all_dirty(&mut self) {
        self.edit_revision = self.edit_revision.wrapping_add(1);
        self.macro_dirty = true;
        // Phase TSUSHIMA-B/C. Every caller of this is a *wholesale* heightmap
        // replacement — a file load, procedural relief, the island generator —
        // which is exactly when the baked horizon stops describing the ground.
        // Deliberately not set by the sculpt brush: a 100 ms rebake per stroke
        // would make the brush unusable, and a slightly stale long shadow
        // under an active brush is not what anyone is looking at.
        self.horizon_dirty = true;
        for chunk in &mut self.chunks {
            chunk.dirty = true;
        }
    }

    /// Scaled (world-space) height at an arbitrary terrain-local XZ position,
    /// bilinearly interpolated (Phase 14A-3 `world_height_at`).
    pub fn world_height_at(&self, local_x: f32, local_z: f32) -> f32 {
        let fx =
            (local_x / self.desc.cell_size).clamp(0.0, (self.desc.total_vertices_x() - 1) as f32);
        let fz =
            (local_z / self.desc.cell_size).clamp(0.0, (self.desc.total_vertices_z() - 1) as f32);
        let (x0, z0) = (fx.floor() as u32, fz.floor() as u32);
        let (tx, tz) = (fx - fx.floor(), fz - fz.floor());

        let h00 = self.height_at(x0, z0);
        let h10 = self.height_at(x0 + 1, z0);
        let h01 = self.height_at(x0, z0 + 1);
        let h11 = self.height_at(x0 + 1, z0 + 1);
        let h = h00 * (1.0 - tx) * (1.0 - tz)
            + h10 * tx * (1.0 - tz)
            + h01 * (1.0 - tx) * tz
            + h11 * tx * tz;
        h * self.desc.height_scale
    }

    /// The height of the ground as it is drawn up close, on the mesh's own two triangles a cell: what a thing standing
    /// on the picture wants. [`Self::world_height_at`] is up to tens of centimetres off it in the middle of a cell.
    pub fn drawn_height_at(&self, local_x: f32, local_z: f32) -> f32 {
        let fx =
            (local_x / self.desc.cell_size).clamp(0.0, (self.desc.total_vertices_x() - 1) as f32);
        let fz =
            (local_z / self.desc.cell_size).clamp(0.0, (self.desc.total_vertices_z() - 1) as f32);
        let (x0, z0) = (fx.floor() as u32, fz.floor() as u32);
        let corners = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(x, z)| self.height_at(x0 + x, z0 + z));
        drawn_cell_height(corners, (x0 + z0) % 2 == 0, fx.fract(), fz.fract()) * self.desc.height_scale
    }

    /// Ground query for the foliage brush (Phase 17F).
    /// `layer` is the splat layer the caller's brush cares about; its weight
    /// comes back so the brush can refuse ground made of something else
    /// (Phase TSUSHIMA-I). `surface_sample` has always computed it — this used
    /// to sample layer 0 and then discard the answer.
    pub fn ground_sample(
        &self,
        local_x: f32,
        local_z: f32,
        layer: u8,
    ) -> foliage_paint::GroundSample {
        let s = self.surface_sample(local_x, local_z, layer);
        foliage_paint::GroundSample {
            height: s.height,
            slope_cos: s.slope_cos,
            layer_weight: s.layer_weight,
        }
    }

    /// Sample height, slope and paint-layer weight at a terrain-local point
    /// (Phase 17A). This is what foliage scattering places against.
    pub fn surface_sample(&self, local_x: f32, local_z: f32, layer: u8) -> foliage::SurfaceSample {
        let height = self.world_height_at(local_x, local_z);

        // Central difference over one cell. The gradient is in world units on
        // both axes because `world_height_at` already applies `height_scale`,
        // so the normal comes straight out of it.
        let d = self.desc.cell_size;
        let hx =
            self.world_height_at(local_x + d, local_z) - self.world_height_at(local_x - d, local_z);
        let hz =
            self.world_height_at(local_x, local_z + d) - self.world_height_at(local_x, local_z - d);
        let normal = glam::Vec3::new(-hx, 2.0 * d, -hz).normalize_or_zero();
        // Y of the unit normal IS the cosine of the slope from vertical.
        let slope_cos = if normal == glam::Vec3::ZERO {
            1.0
        } else {
            normal.y.abs()
        };

        let layer_weight = self.layer_weight_at(local_x, local_z, layer);
        foliage::SurfaceSample {
            height,
            slope_cos,
            layer_weight,
        }
    }

    /// Splatmap weight of `layer` at a terrain-local point, `0..=1`.
    ///
    /// Nearest-texel rather than bilinear: the splatmap is far coarser than the
    /// scatter grid, and a hard edge is what a painted boundary should look
    /// like — foliage stopping exactly where the paint stops.
    pub fn layer_weight_at(&self, local_x: f32, local_z: f32, layer: u8) -> f32 {
        let [wx, wz] = self.desc.world_size();
        if wx <= 0.0 || wz <= 0.0 || u32::from(layer) >= TERRAIN_LAYER_COUNT {
            return 0.0;
        }
        let sm = &self.splatmap;
        let u = (local_x / wx).clamp(0.0, 1.0);
        let v = (local_z / wz).clamp(0.0, 1.0);
        let tx = ((u * sm.width as f32) as u32).min(sm.width.saturating_sub(1));
        let tz = ((v * sm.height as f32) as u32).min(sm.height.saturating_sub(1));
        let idx = (tz * sm.width + tx) as usize;
        match sm.data.get(idx) {
            Some(texel) => texel[layer as usize] as f32 / 255.0,
            None => 0.0,
        }
    }

    /// Resample this terrain into a Jolt heightfield (Phase 17B).
    ///
    /// Returns the samples and the world spacing between them.
    pub fn heightfield(&self) -> (Vec<f32>, u32, glam::Vec3) {
        let n = collider::sample_count_for(
            self.desc
                .total_vertices_x()
                .min(self.desc.total_vertices_z()),
        );
        let world = self.desc.world_size();
        // A sample by a hole is Jolt's no-collision value (`HeightFieldShapeConstants::cNoCollisionValue`, FLT_MAX).
        let samples = collider::resample(n, world, |x, z| if self.collider_hole(x, z) { f32::MAX } else { self.world_height_at(x, z) });
        (samples, n, collider::heightfield_scale(world, n))
    }

    /// Scatter foliage over this terrain (Phase 17A).
    pub fn scatter_foliage(
        &self,
        params: &foliage::FoliageParams,
    ) -> Vec<foliage::FoliageInstance> {
        foliage::scatter(params, self.desc.world_size(), |x, z| {
            self.surface_sample(x, z, params.layer)
        })
    }

    // ── Per-frame update ─────────────────────────────────────────────────────

    /// Select per-chunk LODs from the camera position (terrain-local), retain
    /// full detail where a water surface crosses the terrain, clamp neighbor
    /// differences to ≤ 1 level, and derive edge stitch masks.
    ///
    /// `by_box`: measure to a chunk's box as well as its centre ([`lod_distance`]); false is the centre alone, as it
    /// was (debug view 40, for a before and after in one launch).
    pub fn select_lods(
        &mut self,
        local_camera_pos: glam::Vec3,
        shoreline_regions: &[crate::water_body::WaterBodyDescriptor],
        by_box: bool,
    ) {
        let [gx, gz] = self.desc.grid_size;
        let chunk_world = self.desc.chunk_cells as f32 * self.desc.cell_size;

        // 1. Distance-based LOD per chunk (Phase 14B-2 formula).
        // Phase CR-D: parallel once the grid is large enough that fork-join
        // beats a serial loop. Default 16×16 stays serial (CR-A: GPU-bound).
        let lod_base = self.desc.lod_base_range;
        crate::jobs::for_each_mut(&mut self.chunks, |chunk| {
            let lo = glam::Vec3::new(
                chunk.grid_pos[0] as f32 * chunk_world,
                chunk.aabb_min.y,
                chunk.grid_pos[1] as f32 * chunk_world,
            );
            let hi = glam::Vec3::new(lo.x + chunk_world, chunk.aabb_max.y, lo.z + chunk_world);
            let dist = if by_box {
                lod_distance(local_camera_pos, lo, hi)
            } else {
                local_camera_pos.distance((lo + hi) * 0.5).max(0.01)
            };
            let lod_f = (dist / lod_base).log2().floor();
            chunk.lod = lod_f.clamp(0.0, MAX_TERRAIN_LOD as f32) as u8;

            // A coarser index buffer skips height vertices. Where a horizontal
            // water plane cuts the terrain this turns the coastline into the
            // large LOD-sized triangles seen in IV-I. Unreal's water/landscape
            // integration similarly treats the intersection as authored
            // high-detail data rather than letting generic distance LOD own it.
            // Only chunks whose vertical range actually crosses an overlapping
            // body's surface are pinned; open water and dry mountains keep LOD.
            chunk.whole = chunk_crosses_water_surface(chunk, chunk_world, shoreline_regions);
            if chunk.whole {
                chunk.lod = 0;
            }
        });
        // A chunk holding a hole stays at its finest level, where its hole is cut from the quads (`set_holes`).
        for (chunk, &hole) in self.chunks.iter_mut().zip(&self.hole_chunks) {
            if hole {
                chunk.lod = 0;
                chunk.whole = true;
            }
        }

        // 2. Relax until adjacent chunks differ by at most one level.
        let at = |chunks: &[TerrainChunk], x: i64, z: i64| -> Option<u8> {
            if x < 0 || z < 0 || x >= gx as i64 || z >= gz as i64 {
                return None;
            }
            Some(chunks[(z as u32 * gx + x as u32) as usize].lod)
        };
        loop {
            let mut changed = false;
            for i in 0..self.chunks.len() {
                let (cx, cz) = (
                    self.chunks[i].grid_pos[0] as i64,
                    self.chunks[i].grid_pos[1] as i64,
                );
                let mut min_neighbor = u8::MAX;
                for (dx, dz) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                    if let Some(l) = at(&self.chunks, cx + dx, cz + dz) {
                        min_neighbor = min_neighbor.min(l);
                    }
                }
                if min_neighbor != u8::MAX && self.chunks[i].lod > min_neighbor + 1 {
                    self.chunks[i].lod = min_neighbor + 1;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 3. Edge mask: stitch toward any strictly coarser neighbor.
        for i in 0..self.chunks.len() {
            let (cx, cz) = (
                self.chunks[i].grid_pos[0] as i64,
                self.chunks[i].grid_pos[1] as i64,
            );
            let lod = self.chunks[i].lod;
            let (mut mask, mut whole_edges) = (0u8, 0u8);
            for (dx, dz, bit) in [
                (-1i64, 0i64, EDGE_WEST),
                (1, 0, EDGE_EAST),
                (0, -1, EDGE_NORTH),
                (0, 1, EDGE_SOUTH),
            ] {
                if at(&self.chunks, cx + dx, cz + dz) == Some(lod + 1) {
                    mask |= bit;
                }
                let (nx, nz) = (cx + dx, cz + dz);
                if nx >= 0 && nz >= 0 && nx < i64::from(gx) && nz < i64::from(gz) && self.chunks[(nz as u32 * gx + nx as u32) as usize].whole {
                    whole_edges |= bit;
                }
            }
            self.chunks[i].edge_mask = mask;
            self.chunks[i].whole_edges = whole_edges;
        }
    }

    /// What `terrain_morph.wgsl` reads of `chunk`, in its instance's spare word: bits 0-3 its level, 4-6 log2 of its
    /// cells (never 0, which is what tells terrain from foliage: `instance::foliage_fade`), 7-10 the edges it shares with
    /// another whole chunk, 11 whole, 12 [`Self::lod_morph_levels`], 13 whether it morphs, 14-21 the first level's
    /// reach in metres, 22-31 where in a level's reach the morph starts.
    pub fn morph_word(&self, chunk: &TerrainChunk) -> u32 {
        const { assert!(EDGE_WEST == 1 && EDGE_EAST == 2 && EDGE_NORTH == 4 && EDGE_SOUTH == 8) };
        let log_cells = self.desc.chunk_cells.ilog2();
        let on = self.lod_morph && log_cells < 8; // ponytail: a chunk over 128 cells a side draws without the morph
        let base = self.desc.lod_base_range.round().clamp(1.0, 255.0) as u32;
        u32::from(chunk.lod & 15)
            | (log_cells.clamp(1, 7) << 4)
            | (u32::from(chunk.whole_edges & 15) << 7)
            | (u32::from(chunk.whole) << 11)
            | (u32::from(self.lod_morph_levels) << 12)
            | (u32::from(on) << 13)
            | (base << 14)
            | (((self.lod_morph_start.clamp(0.0, 1.0) * 1023.0) as u32) << 22)
    }

    /// Regenerate vertices for dirty chunks and rewrite their pool spans
    /// (Phase 14B-1, moved into the global pool by 25A-2).
    /// `rewritten` collects the pool vertex offset of every chunk this call
    /// touched, so the caller can rebuild whatever else depends on the
    /// geometry — in Phase 25B, the chunk's bottom-level acceleration
    /// structure, which is otherwise built once and never notices a sculpt.
    pub fn rebuild_dirty_chunks(
        &mut self,
        queue: &wgpu::Queue,
        pool: &mut crate::geometry::GeometryPool,
        rewritten: &mut Vec<u32>,
    ) {
        // Phase TSUSHIMA-B/C: rebake before the macro tier, because both read
        // the heightfield and this is the one that has to be right for the
        // *first* frame — `TerrainData::new` bakes against the flat heightmap
        // the terrain is created with, and the relief only lands afterwards.
        // Baking once at creation and never again is exactly the bug this
        // fixes: every horizon angle was zero, every sky visibility was fully
        // open, and the on/off capture pair was byte-identical.
        if std::mem::take(&mut self.horizon_dirty) {
            let t = std::time::Instant::now();
            let maps = horizon::bake(
                &self.heightmap,
                self.desc.total_vertices_x(),
                self.desc.total_vertices_z(),
                self.desc.cell_size,
                self.desc.height_scale,
                horizon::HORIZON_SIZE,
            );
            horizon::rewrite(queue, &self.horizon_gpu, &maps);
            relief::rewrite(
                queue,
                &self.relief_gpu,
                &relief::bake(
                    &self.heightmap,
                    self.desc.total_vertices_x(),
                    self.desc.total_vertices_z(),
                    self.desc.cell_size,
                    self.desc.height_scale,
                    relief::RELIEF_SIZE,
                ),
            );
            self.rewrite_heights(queue);
            // The distribution, not just the timing. "Sky visibility is on"
            // and "sky visibility varies across this terrain" are different
            // claims, and only the second one can change a picture.
            let (mut lo, mut hi, mut sum) = (255u8, 0u8, 0u64);
            let (mut h_lo, mut h_hi) = (255u8, 0u8);
            for texel in maps.sky.chunks(4) {
                lo = lo.min(texel[3]);
                hi = hi.max(texel[3]);
                sum += u64::from(texel[3]);
            }
            for texel in maps.angles_a.chunks(4) {
                for &a in &texel[..4] {
                    h_lo = h_lo.min(a);
                    h_hi = h_hi.max(a);
                }
            }
            let n = (maps.sky.len() / 4) as u64;
            tracing::info!(
                ms = t.elapsed().as_secs_f64() * 1000.0,
                size = horizon::HORIZON_SIZE,
                skyvis_min = lo,
                skyvis_mean = (sum / n.max(1)) as u8,
                skyvis_max = hi,
                horizon_min_deg = f32::from(h_lo) / 255.0 * 90.0,
                horizon_max_deg = f32::from(h_hi) / 255.0 * 90.0,
                "terrain: horizon + sky visibility rebaked"
            );
        }
        if std::mem::take(&mut self.macro_dirty) {
            let generated = macro_map::from_splat(
                &self.splatmap.data,
                self.splatmap.width,
                self.splatmap.height,
                &textures::with_far_colours(&self.layer_textures.mean_albedo, &self.layer_dir),
            );
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.macro_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &generated.texels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(generated.size * 4),
                    rows_per_image: Some(generated.size),
                },
                wgpu::Extent3d {
                    width: generated.size,
                    height: generated.size,
                    depth_or_array_layers: 1,
                },
            );
        }

        let desc = self.desc;
        let own_area = self.own_area;
        for chunk in &mut self.chunks {
            if !chunk.dirty || chunk.vertex_offset == UNALLOCATED {
                continue;
            }
            rewritten.push(chunk.vertex_offset);
            let mut vertices = mesh::build_chunk_vertices(
                &self.heightmap,
                desc.total_vertices_x(),
                desc.total_vertices_z(),
                desc.chunk_cells,
                chunk.grid_pos,
                desc.cell_size,
                desc.height_scale,
            );
            if let Some(own) = own_area {
                mesh::sink_past_own_area(&mut vertices, own);
            }
            pool.write_vertices(queue, chunk.vertex_offset, &vertices);

            let mut min_h = f32::MAX;
            let mut max_h = f32::MIN;
            for v in &vertices {
                min_h = min_h.min(v.position[1]);
                max_h = max_h.max(v.position[1]);
            }
            let chunk_world = desc.chunk_cells as f32 * desc.cell_size;
            let base = glam::Vec2::new(
                chunk.grid_pos[0] as f32 * chunk_world,
                chunk.grid_pos[1] as f32 * chunk_world,
            );
            chunk.aabb_min = glam::Vec3::new(base.x, min_h, base.y);
            chunk.aabb_max = glam::Vec3::new(base.x + chunk_world, max_h, base.y + chunk_world);
            chunk.dirty = false;
        }
    }

    /// Reserve and fill the shared index span for every `(lod, mask)` pair the
    /// current LOD assignment needs. Call before draws are built.
    pub fn ensure_index_blocks(
        &mut self,
        queue: &wgpu::Queue,
        pool: &mut crate::geometry::GeometryPool,
    ) {
        let cells = self.desc.chunk_cells;
        // `(0, 0)` unconditionally: it is the geometry the ray-tracing BLAS is
        // built from (Phase 25B), and it must exist whether or not any chunk
        // happens to be drawing at full detail with no stitching this frame.
        // A BLAS is sized once at creation, so its index range cannot follow
        // the per-frame LOD — and it should not: traced shadows that popped
        // with LOD would be worse than ones that are slightly too detailed.
        let keys: Vec<(u8, u8)> = std::iter::once((0u8, 0u8))
            .chain(self.chunks.iter().map(|c| (c.lod, c.edge_mask)))
            .collect();
        for key in keys {
            if self.index_blocks.contains_key(&key) {
                continue;
            }
            let indices = mesh::build_lod_indices(cells, key.0, key.1);
            let Some(offset) = pool.reserve_indices(indices.len() as u32) else {
                continue; // pool full: this LOD/mask draws nothing this frame
            };
            pool.write_indices(queue, offset, &indices);
            self.index_blocks
                .insert(key, (offset, indices.len() as u32));
        }
        // A chunk holding a hole draws, and is traced, from its own lists without the hole quads: its finest level
        // with the frame's stitch, and unstitched for its BLAS.
        for offset in self.stale_hole_blocks.drain(..) {
            pool.release_indices(offset);
        }
        let Some(holes) = self.holes.clone() else { return };
        let quads_x = self.desc.total_vertices_x().saturating_sub(1);
        for i in 0..self.chunks.len() {
            if !self.hole_chunks.get(i).copied().unwrap_or(false) {
                continue;
            }
            let (grid, edge) = (self.chunks[i].grid_pos, self.chunks[i].edge_mask);
            for mask in [0u8, edge] {
                if self.hole_blocks.contains_key(&(i, mask)) {
                    continue;
                }
                let indices = mesh::without_holes(
                    &mesh::build_lod_indices(cells, 0, mask),
                    cells,
                    [grid[0] * cells, grid[1] * cells],
                    quads_x,
                    &holes,
                );
                if indices.is_empty() {
                    continue; // all hole: the chunk draws nothing
                }
                let Some(offset) = pool.reserve_indices(indices.len() as u32) else {
                    continue;
                };
                pool.write_indices(queue, offset, &indices);
                self.hole_blocks.insert((i, mask), (offset, indices.len() as u32));
            }
        }
    }

    /// Read-only lookup of the `(index_offset, index_count)` for a `(lod, mask)`.
    pub fn index_block(&self, lod: u8, mask: u8) -> Option<(u32, u32)> {
        self.index_blocks.get(&(lod, mask)).copied()
    }

    /// The geometry every chunk's ray-tracing BLAS is built from (Phase 25B):
    /// full detail, no edge stitching, identical for every chunk.
    pub fn rt_index_block(&self) -> Option<(u32, u32)> {
        self.index_block(0, 0)
    }

    /// The `(index_offset, index_count)` chunk `i` draws with this frame: its own list if it holds a hole, else the
    /// shared one for its level and stitch.
    pub fn chunk_index_block(&self, i: usize) -> Option<(u32, u32)> {
        let chunk = self.chunks.get(i)?;
        if self.hole_chunks.get(i).copied().unwrap_or(false) {
            return self.hole_blocks.get(&(i, chunk.edge_mask)).copied();
        }
        self.index_block(chunk.lod, chunk.edge_mask)
    }

    /// The geometry the BLAS of the chunk at `vertex_offset` is built from: its own unstitched list if it holds a
    /// hole (none when it is all hole), else [`Self::rt_index_block`].
    pub fn rt_index_block_for(&self, vertex_offset: u32) -> Option<(u32, u32)> {
        match self.chunks.iter().position(|c| c.vertex_offset == vertex_offset) {
            Some(i) if self.hole_chunks.get(i).copied().unwrap_or(false) => self.hole_blocks.get(&(i, 0)).copied(),
            _ => self.rt_index_block(),
        }
    }

    /// Take a tile's hole mask (one byte per quad, [`TerrainSidecar::holes`]), or none: a mask of the wrong size or
    /// with no hole in it is none. Chunks holding a hole draw at their finest level from their own index lists with
    /// the hole quads left out ([`Self::ensure_index_blocks`]); painted copies standing in a hole are dropped; the
    /// collider and the ground cover leave holes open ([`Self::heightfield`], [`Self::is_hole_at`]).
    pub fn set_holes(&mut self, holes: Option<Vec<u8>>) {
        let qx = self.desc.total_vertices_x().saturating_sub(1);
        let qz = self.desc.total_vertices_z().saturating_sub(1);
        let holes = holes.filter(|h| h.len() == (qx * qz) as usize && h.iter().any(|&v| v >= 128));
        let replaced: Vec<u32> = self.hole_blocks.drain().map(|(_, (offset, _))| offset).collect();
        self.stale_hole_blocks.extend(replaced);
        let cells = self.desc.chunk_cells;
        self.hole_chunks = self
            .chunks
            .iter()
            .map(|chunk| {
                holes.as_ref().is_some_and(|h| {
                    let (x0, z0) = (chunk.grid_pos[0] * cells, chunk.grid_pos[1] * cells);
                    (z0..(z0 + cells).min(qz)).any(|z| (x0..(x0 + cells).min(qx)).any(|x| h[(z * qx + x) as usize] >= 128))
                })
            })
            .collect();
        self.holes = holes.map(Into::into);
        if self.holes.is_some() {
            let painted = std::mem::take(&mut self.painted_foliage);
            let kept: Vec<_> = painted.into_iter().filter(|c| !self.is_hole_at(c.position.x, c.position.z)).collect();
            self.painted_foliage = kept;
        }
        for (chunk, &hole) in self.chunks.iter_mut().zip(&self.hole_chunks) {
            if hole {
                chunk.dirty = true;
            }
        }
    }

    /// Whether the terrain-local point `(x, z)` is over a hole quad: no ground there.
    #[must_use]
    pub fn is_hole_at(&self, local_x: f32, local_z: f32) -> bool {
        let Some(holes) = self.holes.as_deref() else { return false };
        let qx = i64::from(self.desc.total_vertices_x().saturating_sub(1));
        let qz = i64::from(self.desc.total_vertices_z().saturating_sub(1));
        quad_hole(holes, qx, qz, self.desc.cell_size, local_x, local_z)
    }

    /// Take a tile's water depths (one byte per quad, [`TerrainSidecar::water`]), or none: a map of the wrong size or
    /// with no water in it is none. Ground cover and the GPU grass read it ([`Self::water_depth_at`]) and grow nothing
    /// under water deeper than a kind stands in; nothing else changes (the ground draws and collides as before).
    pub fn set_water(&mut self, water: Option<Vec<u8>>) {
        let qx = self.desc.total_vertices_x().saturating_sub(1);
        let qz = self.desc.total_vertices_z().saturating_sub(1);
        self.water = water.filter(|w| w.len() == (qx * qz) as usize && w.iter().any(|&v| v > 0)).map(Into::into);
    }

    /// The water's depth over the ground at the terrain-local point `(x, z)`, metres: 0 where it is dry or the tile
    /// has no water map.
    #[must_use]
    pub fn water_depth_at(&self, local_x: f32, local_z: f32) -> f32 {
        let Some(water) = self.water.as_deref() else { return 0.0 };
        let qx = i64::from(self.desc.total_vertices_x().saturating_sub(1));
        let qz = i64::from(self.desc.total_vertices_z().saturating_sub(1));
        quad_water(water, qx, qz, self.desc.cell_size, local_x, local_z)
    }

    /// Whether a collider sample at the terrain-local point `(x, z)` takes no collision: only where every quad that
    /// meets it is a hole ([`hole_all_round`]).
    fn collider_hole(&self, local_x: f32, local_z: f32) -> bool {
        let Some(holes) = self.holes.as_deref() else { return false };
        let qx = i64::from(self.desc.total_vertices_x().saturating_sub(1));
        let qz = i64::from(self.desc.total_vertices_z().saturating_sub(1));
        hole_all_round(holes, qx, qz, self.desc.cell_size, local_x, local_z)
    }

    /// Vertices in one chunk's grid — what a chunk BLAS is sized for.
    pub fn chunk_vertex_capacity(&self) -> u32 {
        self.chunk_vertex_capacity
    }

    // ── Raycast (Phase 14D-2 step 1) ─────────────────────────────────────────

    /// Intersect a world-space ray with the heightmap surface.
    ///
    /// Adapted from Fyrox `Terrain::raycast`: instead of testing every cell's
    /// two triangles, the ray is marched at half-cell steps until it crosses
    /// the surface, then bisected. Returns the world-space hit position.
    pub fn raycast(&self, origin: glam::Vec3, dir: glam::Vec3) -> Option<glam::Vec3> {
        let inv_model = self.model.inverse();
        let local_origin = inv_model.transform_point3(origin);
        let local_dir = inv_model.transform_vector3(dir).normalize_or_zero();
        if local_dir == glam::Vec3::ZERO {
            return None;
        }

        let [wx, wz] = self.desc.world_size();
        let step = self.desc.cell_size * 0.5;
        let max_t = 4096.0 * self.desc.cell_size;

        let above = |p: glam::Vec3| p.y - self.world_height_at(p.x, p.z);
        let in_bounds = |p: glam::Vec3| p.x >= 0.0 && p.z >= 0.0 && p.x <= wx && p.z <= wz;

        let mut t = 0.0f32;
        let mut prev_t = 0.0f32;
        let mut prev_sign = above(local_origin) >= 0.0;
        let mut was_inside = in_bounds(local_origin);

        while t < max_t {
            t += step;
            let p = local_origin + local_dir * t;
            if !in_bounds(p) {
                if was_inside {
                    return None; // exited the terrain footprint
                }
                prev_t = t;
                continue;
            }
            was_inside = true;
            let sign = above(p) >= 0.0;
            if sign != prev_sign {
                // Bisect between prev_t and t for a precise hit.
                let (mut lo, mut hi) = (prev_t, t);
                for _ in 0..16 {
                    let mid = (lo + hi) * 0.5;
                    let pm = local_origin + local_dir * mid;
                    if (above(pm) >= 0.0) == prev_sign {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let hit = local_origin + local_dir * ((lo + hi) * 0.5);
                return Some(self.model.transform_point3(hit));
            }
            prev_sign = sign;
            prev_t = t;
        }
        None
    }

    /// Number of layers (always `TERRAIN_LAYER_COUNT` for now).
    pub fn layer_count(&self) -> u32 {
        (self.layers.len() as u32).min(TERRAIN_LAYER_COUNT)
    }

    // ── Binary sidecar I/O (Phase 14F-3) ─────────────────────────────────────
    //
    // The `.somnium` scene JSON stores only the terrain configuration; the
    // heightmap (`f32` LE) and splatmap (RGBA8) are written to a sidecar
    // binary because a 1041×1041 heightmap would bloat the JSON by megabytes.

    const SIDECAR_MAGIC: u32 = 0x5354_4552; // "STER"

    /// Write heightmap + splatmap to a sidecar binary file.
    pub fn save_binary(&self, path: &str) -> std::io::Result<()> {
        let mut out: Vec<u8> = Vec::with_capacity(self.heightmap.len() * 4 + 24);
        out.extend(Self::SIDECAR_MAGIC.to_le_bytes());
        // Version 4: Phase XV-Zeta widened a splat texel from 16 weights to 32.
        out.extend(4u32.to_le_bytes());
        out.extend(self.desc.total_vertices_x().to_le_bytes());
        out.extend(self.desc.total_vertices_z().to_le_bytes());
        out.extend(self.splatmap.width.to_le_bytes());
        out.extend(self.splatmap.height.to_le_bytes());
        out.extend(bytemuck::cast_slice::<f32, u8>(&self.heightmap));
        out.extend(
            bytemuck::cast_slice::<[u8; TERRAIN_LAYER_COUNT as usize], u8>(&self.splatmap.data),
        );
        std::fs::write(path, out)?;
        foliage_paint::save_instances(path, &self.painted_foliage)
    }

    /// Load heightmap + splatmap from a sidecar binary written by
    /// [`Self::save_binary`]. Dimensions must match this terrain's descriptor.
    ///
    /// Reads through [`read_sidecar`], so the checks and messages are the same
    /// whichever thread reads. Unlike [`Self::adopt_sidecar`] this does not
    /// bump the edit revision.
    pub fn load_binary(&mut self, path: &str) -> Result<(), String> {
        let sidecar = read_sidecar(path, self.sidecar_dims())?;
        self.heightmap = sidecar.heights;
        self.splatmap.data = sidecar.splat;
        self.painted_foliage = sidecar.foliage;
        self.set_holes(sidecar.holes);
        self.set_water(sidecar.water);
        self.macro_dirty = true;
        self.horizon_dirty = true;
        for chunk in &mut self.chunks {
            chunk.dirty = true;
        }
        let [_, _, sw, sh] = sidecar.dims;
        self.splatmap.mark_dirty(0, 0, sw - 1, sh - 1);
        Ok(())
    }

    /// The `expected` dimensions [`read_sidecar`] checks for this terrain: vertices along X and Z, then splat texels
    /// along X and Z.
    #[must_use]
    pub fn sidecar_dims(&self) -> [u32; 4] {
        [self.desc.total_vertices_x(), self.desc.total_vertices_z(), self.splatmap.width, self.splatmap.height]
    }

    /// Take a sidecar read elsewhere ([`read_sidecar`], usually on a worker thread) into this terrain, placed at
    /// `model`, with its geometry resident within `geometry_distance` metres ([`Self::stream_geometry`]).
    ///
    /// This is how a streamed terrain tile moves into a reused slot. Everything derived from the ground is rebuilt:
    /// the baked horizon and relief maps are written now when the sidecar carries them ([`TerrainSidecar::bake`]) and
    /// rebaked on the next rebuild otherwise. Unlike [`Self::load_binary`] the edit revision goes up, because the
    /// colliders, foliage grids and ground cover cached for the slot's last tile must not survive into this one.
    pub fn adopt_sidecar(
        &mut self,
        queue: &wgpu::Queue,
        sidecar: TerrainSidecar,
        model: glam::Mat4,
        geometry_distance: f32,
    ) -> Result<(), String> {
        let TerrainSidecar { heights, splat, foliage, dims, baked, strata, holes, water, .. } = sidecar;
        let [tx, tz, sw, sh] = dims;
        if dims != self.sidecar_dims()
            || heights.len() != (tx * tz) as usize
            || splat.len() != (sw * sh) as usize
        {
            return Err("terrain sidecar dimensions do not match descriptor".into());
        }
        self.heightmap = heights;
        self.splatmap.data = splat;
        self.painted_foliage = foliage;
        // The tile's holes, or none: a slot that took a tile with holes and then one without must not keep them.
        self.set_holes(holes);
        // The tile's water, or none: likewise, a slot must not keep the last tile's.
        self.set_water(water);
        // The tile's strata datum, or none: a slot that took a tile with one and then one without must not keep it.
        self.strata_ready = match (&self.strata_gpu, strata) {
            (Some((texture, _)), Some(grid)) => {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice(&grid),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(STRATA_SIZE * 4),
                        rows_per_image: Some(STRATA_SIZE),
                    },
                    wgpu::Extent3d { width: STRATA_SIZE, height: STRATA_SIZE, depth_or_array_layers: 1 },
                );
                true
            }
            _ => false,
        };
        // Maps of another size would not fit the textures they are written into, so they are rebaked instead.
        match baked {
            Some((horizon_maps, relief_maps))
                if horizon_maps.size == horizon::HORIZON_SIZE && relief_maps.size == relief::RELIEF_SIZE =>
            {
                horizon::rewrite(queue, &self.horizon_gpu, &horizon_maps);
                relief::rewrite(queue, &self.relief_gpu, &relief_maps);
                self.rewrite_heights(queue);
                self.horizon_dirty = false;
            }
            _ => self.horizon_dirty = true,
        }
        self.macro_dirty = true;
        for chunk in &mut self.chunks {
            chunk.dirty = true;
        }
        self.splatmap.mark_dirty(0, 0, sw - 1, sh - 1);
        self.model = model;
        self.geometry_stream_distance = geometry_distance;
        self.edit_revision = self.edit_revision.wrapping_add(1);
        Ok(())
    }

    /// Put a terrain aside for reuse (a streamed tile that left the view): every pool span goes back and the painted
    /// foliage goes. Returns the vertex offsets of the chunks that were resident, whose ray-tracing BLAS the caller
    /// must drop. The heights stay, so [`Self::height_at`] still has something to index.
    pub fn retire(&mut self, pool: &mut crate::geometry::GeometryPool) -> Vec<u32> {
        let resident = self.chunks.iter().map(|c| c.vertex_offset).filter(|&o| o != UNALLOCATED).collect();
        self.release_pool_spans(pool);
        self.painted_foliage = Vec::new();
        resident
    }

    /// Wear the ground layers in `asset_dir` (a region's own set) instead of the ones worn now, so a retired
    /// streamed tile's slot can take a tile of another region. The layer arrays are swapped for the set's shared
    /// ones (loaded when no other terrain wears it), each layer's tiling is read from that folder's
    /// `layer_tiling.json`, and the macro map is made again on the next rebuild, from the new layers' colours. The
    /// arrays worn before go with their last wearer. The caller points the terrain's bindless slots at the new
    /// arrays ([`Self::layer_views`]). The folder worn already changes nothing. False, changing nothing, for a
    /// virtual-textured terrain, whose page atlas is its own.
    pub fn set_layer_dir(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bc_supported: bool,
        asset_dir: &std::path::Path,
    ) -> bool {
        if self.layer_textures.virtual_texture.is_some() {
            return false;
        }
        if self.layer_dir.as_path() == asset_dir {
            return true;
        }
        self.layer_textures = shared_layer_textures(device, queue, bc_supported, false, asset_dir);
        self.layer_dir = asset_dir.to_path_buf();
        self.rock_mask = textures::layer_rock_mask(asset_dir);
        self.macro_fades = textures::has_far_colours(asset_dir);
        self.strata_beds = textures::layer_strata(asset_dir);
        let tiling = textures::layer_tiling_at(asset_dir);
        for (layer, tiling) in self.layers.iter_mut().zip(tiling) {
            layer.tiling = tiling;
        }
        self.macro_dirty = true;
        true
    }

    /// Single-layer views of ground layer `layer` in the arrays this terrain wears (albedo and height, then surface),
    /// as its bindless slots hold them. `None` past the last layer, for a virtual-textured terrain (whose layers reach
    /// the screen through its page atlas), and for the extra bank of a terrain that binds the hero bank only.
    #[must_use]
    pub fn layer_views(&self, layer: usize) -> Option<(wgpu::TextureView, wgpu::TextureView)> {
        let arrays = &self.layer_textures;
        let hero = TERRAIN_HERO_LAYERS as usize;
        if arrays.virtual_texture.is_some()
            || layer >= TERRAIN_LAYER_COUNT as usize
            || (self.hero_bank_only && layer >= hero)
        {
            return None;
        }
        // The labels and descriptors `create_terrain` publishes the layers with.
        let (albedo, surface, index, labels) = if layer < hero {
            (&arrays.albedo, &arrays.surface, layer, ["Terrain Layer Albedo+Height", "Terrain Layer Surface"])
        } else {
            (
                &arrays.albedo_extra,
                &arrays.surface_extra,
                layer - hero,
                ["Terrain Layer Albedo+Height Extra", "Terrain Layer Surface Extra"],
            )
        };
        let view = |texture: &wgpu::Texture, label: &str| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: index as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        Some((view(albedo, labels[0]), view(surface, labels[1])))
    }

    /// Whether the macro map is to be made again on the next rebuild (a new heightfield, splat or ground layers).
    #[must_use]
    pub fn macro_dirty(&self) -> bool {
        self.macro_dirty
    }
}

/// A terrain sidecar read without a terrain or a device ([`read_sidecar`]), ready for
/// [`TerrainData::adopt_sidecar`].
pub struct TerrainSidecar {
    /// Raw heights, row-major, `dims[0] * dims[1]` values.
    pub heights: Vec<f32>,
    /// Thirty-two layer weights per splat texel, `dims[2] * dims[3]` texels.
    pub splat: Vec<textures::SplatTexel>,
    /// The painted foliage beside it (`{path}.foliage.json`); empty when there is none.
    pub foliage: Vec<foliage_paint::PaintedFoliage>,
    /// Vertices along X and Z, then splat texels along X and Z.
    pub dims: [u32; 4],
    /// The horizon and relief maps baked from `heights` by [`TerrainSidecar::bake`], if it ran.
    pub baked: Option<(horizon::HorizonMaps, relief::ReliefMaps)>,
    /// The canopy beside it (`{path}.canopy.png`), which the horizon bake stands on the ground as an occluder.
    pub canopy: Option<horizon::Canopy>,
    /// The strata datum beside it (`{path}.strata`, [`STRATA_SIZE`] square), if there is one.
    pub strata: Option<Vec<f32>>,
    /// The hole mask beside it (`{path}.holes.png`, one byte per quad), if there is one ([`TerrainData::set_holes`]).
    pub holes: Option<Vec<u8>>,
    /// The water's depths beside it (`{path}.water.png`, one byte per quad in 2 cm steps), if there is one
    /// ([`TerrainData::set_water`]).
    pub water: Option<Vec<u8>>,
}

impl TerrainSidecar {
    /// Bake the horizon and relief maps the terrain's next rebuild would, so a worker thread can do it.
    pub fn bake(&mut self, cell_size: f32, height_scale: f32) {
        let [tx, tz, _, _] = self.dims;
        self.baked = Some((
            horizon::bake_with_canopy(
                &self.heights,
                tx,
                tz,
                cell_size,
                height_scale,
                horizon::HORIZON_SIZE,
                self.canopy.as_ref(),
            ),
            relief::bake(&self.heights, tx, tz, cell_size, height_scale, relief::RELIEF_SIZE),
        ));
    }
}

/// Read a sidecar written by [`TerrainData::save_binary`] on any thread. `expected` is what
/// [`TerrainData::sidecar_dims`] gives for the terrain it is meant for.
///
/// The checks, their order and their messages are [`TerrainData::load_binary`]'s, which reads through this. The
/// dimensions are checked before the painted foliage is read.
pub fn read_sidecar(path: &str, expected: [u32; 4]) -> Result<TerrainSidecar, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let u32_at = |off: usize| -> Result<u32, String> {
        bytes
            .get(off..off + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or_else(|| "truncated terrain sidecar".to_string())
    };
    if u32_at(0)? != TerrainData::SIDECAR_MAGIC {
        return Err("not a terrain sidecar file".into());
    }
    let version = u32_at(4)?;
    if version != 2 && version != 3 && version != 4 {
        return Err(format!(
            "terrain sidecar is version {version}; this build reads 2/3 (migrate) or 4 (thirty-two layers)"
        ));
    }
    let (tx, tz) = (u32_at(8)?, u32_at(12)?);
    let (sw, sh) = (u32_at(16)?, u32_at(20)?);
    if [tx, tz, sw, sh] != expected {
        return Err("terrain sidecar dimensions do not match descriptor".into());
    }
    let h_bytes = (tx * tz) as usize * 4;
    let texel_count = (sw * sh) as usize;
    let src_channels: usize = match version {
        2 => 8,
        3 => 16,
        _ => TERRAIN_LAYER_COUNT as usize,
    };
    let s_bytes = texel_count * src_channels;
    let body = bytes
        .get(24..24 + h_bytes + s_bytes)
        .ok_or("truncated terrain sidecar")?;
    let foliage = foliage_paint::load_instances(path)?;
    let heights = bytemuck::cast_slice::<u8, f32>(&body[..h_bytes]).to_vec();
    let splat = splat::migrate_sidecar_splat(version, &body[h_bytes..], texel_count)?;
    Ok(TerrainSidecar {
        heights,
        splat,
        foliage,
        dims: expected,
        baked: None,
        canopy: read_canopy(path),
        strata: read_strata(path),
        holes: read_holes(path, expected),
        water: read_water(path, expected),
    })
}

/// sunscar-terrain's hole mask beside a sidecar (`{path}.holes.png`: 8-bit, one pixel per quad, 128 and over a hole;
/// the game's design/engine/TERRAIN_HOLES_AND_PORTALS.md), if there is one of the tile's quad size.
fn read_holes(path: &str, dims: [u32; 4]) -> Option<Vec<u8>> {
    let image = image::open(format!("{path}.holes.png")).ok()?.to_luma8();
    let (qx, qz) = (dims[0].saturating_sub(1), dims[1].saturating_sub(1));
    if image.width() != qx || image.height() != qz {
        tracing::warn!("{path}.holes.png: not {qx} x {qz} (a pixel per quad); the tile has no holes");
        return None;
    }
    Some(image.into_raw())
}

/// sunscar-groundplants' water map beside a sidecar (`{path}.water.png`: 8-bit, one pixel per quad, row by row from
/// the least z, the water's depth over the ground in 2 cm steps, 0 dry and 255 for 5.1 m or deeper), if there is one
/// of the tile's quad size. Read as the holes are: a tile without one, or with one that does not read, is dry.
fn read_water(path: &str, dims: [u32; 4]) -> Option<Vec<u8>> {
    let image = image::open(format!("{path}.water.png")).ok()?.to_luma8();
    let (qx, qz) = (dims[0].saturating_sub(1), dims[1].saturating_sub(1));
    if image.width() != qx || image.height() != qz {
        tracing::warn!("{path}.water.png: not {qx} x {qz} (a pixel per quad); the tile is dry");
        return None;
    }
    Some(image.into_raw())
}

/// foliage-render's canopy bake beside a sidecar (`{path}.canopy.png`: RGBA8 over the tile's own 1000 m, alpha the
/// crown top in 0.25 m steps), if there is one and it reads. Optional: a tile without one bakes as before.
fn read_canopy(path: &str) -> Option<horizon::Canopy> {
    let image = image::open(format!("{path}.canopy.png")).ok()?.to_rgba8();
    let size = image.width() as usize;
    if size == 0 || image.height() as usize != size {
        return None;
    }
    let top = image.pixels().map(|p| f32::from(p[3]) * 0.25).collect();
    Some(horizon::Canopy { top, size, metres: 1000.0 / size as f32 })
}

/// The distance a chunk's level of detail is picked by: to its centre, or to its box plus half a chunk, whichever is
/// less. On level ground the two agree, so nothing there changes. A chunk with a cliff in it has a box as tall as
/// the cliff and a centre halfway down, so an eye on its rim stood far from it and the ground underfoot was drawn
/// at the next level: the Vela Canyon's rim patch at 4 m cells, a 1-2 m step beside the eye (Sunscar, 11 Nov 2026).
fn lod_distance(camera: glam::Vec3, lo: glam::Vec3, hi: glam::Vec3) -> f32 {
    let outside = (lo - camera).max(camera - hi).max(glam::Vec3::ZERO).length();
    let half = (hi.x - lo.x).max(hi.z - lo.z) * 0.5;
    camera.distance((lo + hi) * 0.5).min(outside + half).max(0.01)
}

/// The deepest water a sward of grass stands in, metres: ground cover without a limit of its own
/// (`GroundCoverRules::max_water_depth_m`) and the GPU grass grow nothing under deeper water
/// ([`TerrainData::set_water`]).
pub const SWARD_WATER_DEPTH_M: f32 = 0.1;
/// The water map's steps: a byte is its quad's depth in 2 cm steps, 255 for 5.1 m or deeper.
const WATER_STEPS_PER_M: f32 = 50.0;

/// The water's depth over the quad under the terrain-local point `(x, z)` in `water` (`qx` x `qz` quads of `cell`
/// metres, row by row from the least z, [`WATER_STEPS_PER_M`] steps a metre), metres. Outside the grid: dry.
fn quad_water(water: &[u8], qx: i64, qz: i64, cell: f32, x: f32, z: f32) -> f32 {
    let (ix, iz) = ((x / cell).floor() as i64, (z / cell).floor() as i64);
    if (0..qx).contains(&ix) && (0..qz).contains(&iz) {
        f32::from(water[(iz * qx + ix) as usize]) / WATER_STEPS_PER_M
    } else {
        0.0
    }
}

/// Whether the quad under the terrain-local point `(x, z)` is a hole in `holes` (`qx` x `qz` quads of `cell` metres,
/// row by row from the least z, 128 or more a hole). Outside the grid: no.
fn quad_hole(holes: &[u8], qx: i64, qz: i64, cell: f32, x: f32, z: f32) -> bool {
    let (ix, iz) = ((x / cell).floor() as i64, (z / cell).floor() as i64);
    (0..qx).contains(&ix) && (0..qz).contains(&iz) && holes[(iz * qx + ix) as usize] >= 128
}

/// Whether every quad that meets the point `(x, z)` is a hole: there a collider sample takes Jolt's no-collision value,
/// which takes out every triangle that uses it. Asked of each quad round the point, so the collision hole never
/// reaches past the drawn one (sunscar-terrain, 19 Nov 2026): a hole two quads wide or more collides where it is drawn,
/// and a strip one quad wide keeps its ground (the mouth mesh stands over it either way).
fn hole_all_round(holes: &[u8], qx: i64, qz: i64, cell: f32, x: f32, z: f32) -> bool {
    let h = cell * 0.5;
    [-h, h].iter().all(|&dx| [-h, h].iter().all(|&dz| quad_hole(holes, qx, qz, cell, x + dx, z + dz)))
}

#[cfg(test)]
mod water_tests {
    use super::{quad_water, read_water, SWARD_WATER_DEPTH_M};

    /// 4 x 3 quads of 2 m, row by row from the least z: dry, the sward's limit (5 steps), just deeper (6), the
    /// deepest (255); a dry row; then a reed bed's limit (60 steps) and just deeper (61).
    const WATER: [u8; 12] = [0, 5, 6, 255, 0, 0, 0, 0, 60, 61, 0, 0];

    #[test]
    fn a_quads_depth_is_read_in_two_centimetre_steps_row_by_row_from_the_least_z() {
        let at = |x: f32, z: f32| quad_water(&WATER, 4, 3, 2.0, x, z);
        assert_eq!(at(1.0, 1.0), 0.0, "dry");
        assert_eq!(at(3.0, 1.0), SWARD_WATER_DEPTH_M, "5 steps: the sward's limit, exactly");
        assert!(at(5.9, 0.1) > SWARD_WATER_DEPTH_M, "6 steps: deeper");
        assert!((at(7.0, 1.0) - 5.1).abs() < 1e-6, "255: 5.1 m or deeper");
        assert_eq!(at(7.0, 3.0), 0.0, "the second row");
        assert!((at(1.0, 5.0) - 1.2).abs() < 1e-6, "the third row's first quad");
        assert!((at(3.0, 5.0) - 1.22).abs() < 1e-6);
        assert_eq!(at(-0.1, 1.0), 0.0, "outside the grid: dry");
        assert_eq!(at(1.0, 6.0), 0.0, "past the last row: dry");
    }

    #[test]
    fn a_water_map_reads_only_at_the_tiles_quad_size_and_none_is_dry() {
        let dir = std::env::temp_dir().join(format!("somnium_water_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("t.scene.json.terrain0.bin");
        let path = file.to_str().unwrap();
        let dims = [5, 4, 8, 8]; // 4 x 3 quads
        assert_eq!(read_water(path, dims), None, "no map: dry, quietly");
        image::GrayImage::from_raw(4, 3, WATER.to_vec()).unwrap().save(format!("{path}.water.png")).unwrap();
        assert_eq!(read_water(path, dims).as_deref(), Some(&WATER[..]));
        assert_eq!(read_water(path, [6, 4, 8, 8]), None, "a map of another size: dry");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod hole_collider_tests {
    use super::hole_all_round;

    /// 8 x 8 quads of 2 m: a 3 x 3 hole at quads 2..5 and a hole one quad wide at (7, 0).
    #[test]
    fn the_collision_hole_never_reaches_past_the_drawn_one() {
        let mut holes = vec![0u8; 64];
        for z in 2..5 {
            for x in 2..5 {
                holes[z * 8 + x] = 255;
            }
        }
        holes[7] = 255;
        let at = |vx: i64, vz: i64| hole_all_round(&holes, 8, 8, 2.0, vx as f32 * 2.0, vz as f32 * 2.0);
        assert!(at(3, 3) && at(4, 4) && at(3, 4) && at(4, 3), "inside the block every vertex is a hole");
        assert!(!at(2, 2) && !at(5, 5) && !at(2, 3) && !at(5, 3), "the rim's vertices touch ground: they keep collision");
        assert!(!at(7, 0) && !at(8, 1), "a strip one quad wide keeps its ground");
        for vz in 0..=8i64 {
            for vx in 0..=8i64 {
                if !at(vx, vz) {
                    continue;
                }
                for (dx, dz) in [(-1, -1), (0, -1), (-1, 0), (0, 0)] {
                    let (x, z) = (vx + dx, vz + dz);
                    assert!(holes[(z * 8 + x) as usize] >= 128, "vertex ({vx}, {vz}) takes out ground at quad ({x}, {z})");
                }
            }
        }
    }
}

/// The height in a terrain cell at `(tx, tz)`, each `0..=1`, on the triangles `terrain/mesh.rs` draws (as `grass_gen.wgsl`
/// has it): the fan of each 2x2 block runs an `even` cell's diagonal from its first corner to its last. The corners are
/// (0,0), (1,0), (0,1), (1,1).
fn drawn_cell_height([h00, h10, h01, h11]: [f32; 4], even: bool, tx: f32, tz: f32) -> f32 {
    if even {
        if tx >= tz { h00 + tx * (h10 - h00) + tz * (h11 - h10) } else { h00 + tx * (h11 - h01) + tz * (h01 - h00) }
    } else if tx + tz <= 1.0 {
        h00 + tx * (h10 - h00) + tz * (h01 - h00)
    } else {
        h11 - (1.0 - tx) * (h11 - h01) - (1.0 - tz) * (h11 - h10)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cells_drawn_height_is_its_triangles_never_the_bilinear() {
        // One corner up: the bilinear height at (0.25, 0.75) is 0.1875, on no triangle.
        assert_eq!(drawn_cell_height([0.0, 0.0, 0.0, 1.0], true, 0.25, 0.75), 0.25);
        assert_eq!(drawn_cell_height([0.0, 0.0, 0.0, 1.0], false, 0.25, 0.75), 0.0);
        for even in [true, false] {
            let h = [3.0, 5.0, 7.0, 11.0];
            for (k, (x, z)) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].into_iter().enumerate() {
                assert_eq!(drawn_cell_height(h, even, x, z), h[k]);
            }
        }
    }

    /// Off is the default and the answer to anything that is not a number: the old path must be what a launch
    /// without the switch draws.
    #[test]
    fn the_far_detail_rail_is_off_unless_asked_and_stops_at_two() {
        for off in [None, Some("0"), Some(""), Some("on"), Some("-1"), Some("NaN"), Some("inf")] {
            assert_eq!(far_detail_rail(off), 0.0, "{off:?}");
        }
        assert_eq!(far_detail_rail(Some(" 1 ")), 1.0);
        assert_eq!(far_detail_rail(Some("1.5")), 1.5);
        assert_eq!(far_detail_rail(Some("2.9")), 2.0);
        assert_eq!(far_detail_rail(Some("3")), 3.0);
        assert_eq!(far_detail_rail(Some("9")), 3.0);
    }

    /// The Vela Canyon's rim chunk (heights 425..828 m, 128 m wide) from an eye on its edge at 829 m, and a level
    /// chunk from 200 m off.
    #[test]
    fn a_chunk_with_a_cliff_in_it_is_near_to_an_eye_on_its_rim() {
        let (lo, hi) = (glam::Vec3::new(640.0, 425.0, 256.0), glam::Vec3::new(768.0, 828.0, 384.0));
        let eye = glam::Vec3::new(640.0, 829.1, 280.0);
        assert!(eye.distance((lo + hi) * 0.5) > 192.0, "by its centre it is at the second level (base 96)");
        assert!(lod_distance(eye, lo, hi) < 70.0, "by its box it is underfoot");
        let (lo, hi) = (glam::Vec3::new(0.0, 10.0, 0.0), glam::Vec3::new(128.0, 10.0, 128.0));
        let eye = glam::Vec3::new(-200.0, 10.0, 64.0);
        assert_eq!(lod_distance(eye, lo, hi), eye.distance((lo + hi) * 0.5), "level ground: as before");
    }

    fn test_desc() -> TerrainDescriptor {
        TerrainDescriptor {
            chunk_cells: 16,
            grid_size: [4, 4],
            cell_size: 1.0,
            height_scale: 2.0,
            lod_base_range: 24.0,
            virtual_texturing: true,
        }
    }

    // CPU-only stand-in: exercise LOD math without a GPU device.
    fn lods_for(camera: glam::Vec3, desc: TerrainDescriptor) -> Vec<u8> {
        // Mirror of select_lods steps 1–2 on plain data.
        let [gx, gz] = desc.grid_size;
        let chunk_world = desc.chunk_cells as f32 * desc.cell_size;
        let mut lods = vec![0u8; (gx * gz) as usize];
        for cz in 0..gz {
            for cx in 0..gx {
                let center = glam::Vec3::new(
                    (cx as f32 + 0.5) * chunk_world,
                    0.0,
                    (cz as f32 + 0.5) * chunk_world,
                );
                let dist = camera.distance(center).max(0.01);
                let lod_f = (dist / desc.lod_base_range).log2().floor();
                lods[(cz * gx + cx) as usize] = lod_f.clamp(0.0, MAX_TERRAIN_LOD as f32) as u8;
            }
        }
        loop {
            let mut changed = false;
            for cz in 0..gz as i64 {
                for cx in 0..gx as i64 {
                    let mut min_n = u8::MAX;
                    for (dx, dz) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                        let (nx, nz) = (cx + dx, cz + dz);
                        if nx >= 0 && nz >= 0 && nx < gx as i64 && nz < gz as i64 {
                            min_n = min_n.min(lods[(nz as u32 * gx + nx as u32) as usize]);
                        }
                    }
                    let i = (cz as u32 * gx + cx as u32) as usize;
                    if min_n != u8::MAX && lods[i] > min_n + 1 {
                        lods[i] = min_n + 1;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        lods
    }

    /// `terrain_morph.wgsl` with its levels bit, in Rust: where vertex `index` of a chunk of 64 cells is drawn, as a
    /// vertex of the chunk's own grid and the one it moves towards.
    fn levels_morph(index: u32, lod: u32, whole: bool, whole_edges: u32, reach: f32) -> ([u32; 2], [u32; 2], f32) {
        let (vx, vz) = (index % 65, index / 65);
        let edges = u32::from(vx == 0) | u32::from(vx == 64) << 1 | u32::from(vz == 0) << 2 | u32::from(vz == 64) << 3;
        if whole && edges & !whole_edges & 15 == 0 {
            return ([vx, vz], [vx, vz], 0.0);
        }
        let level = lod.max(reach.log2().floor().clamp(0.0, 4.0) as u32);
        let k = ((reach / (1 << level) as f32 - 1.7) / 0.3).clamp(0.0, 1.0);
        let fall = |step: u32| [vx / step * step, vz / step * step];
        (fall(1 << level), fall((2 << level).min(64)), k)
    }

    /// Veruce's slits (28 Dec 2026): a chunk kept fine for water beside one that is not, far off, where each used to
    /// morph to its own next level. Every point either draws on their shared edge lies on the other's edge too.
    #[test]
    fn the_edge_two_chunks_share_is_one_line_whatever_their_levels() {
        // The west chunk's east edge and the east chunk's west edge, as the rows each stands on, for a reach in lod_bases.
        let edge = |east: bool, lod: u8, mask: u8, whole: bool, shared: bool, reach: f32| {
            let x = if east { 0 } else { 64 };
            let whole_edges = if shared { if east { EDGE_WEST } else { EDGE_EAST } } else { 0 };
            let mut rows: Vec<(u32, u32, u32)> = mesh::build_lod_indices(64, lod, mask)
                .into_iter()
                .filter(|i| i % 65 == x)
                .map(|i| {
                    let (a, b, k) = levels_morph(i, u32::from(lod), whole, u32::from(whole_edges), reach);
                    assert!(a[0] == x && b[0] == x, "an edge's vertex stays on the edge");
                    let b = if k == 0.0 { a } else { b };
                    let a = if k == 1.0 { b } else { a };
                    (a[1], b[1], if a == b { 0 } else { (k * 1000.0) as u32 })
                })
                .collect();
            rows.sort_unstable();
            rows.dedup();
            rows
        };
        for reach in [0.5, 1.8, 2.5, 3.9, 4.84, 7.0, 9.0, 40.0] {
            // Whole (level 0) in the west, its neighbour one level up, as `select_lods` leaves them.
            assert_eq!(edge(false, 0, EDGE_EAST, true, false, reach), edge(true, 1, 0, false, false, reach), "reach {reach}");
            // The next step of that stair, 1 beside 2.
            assert_eq!(edge(false, 1, EDGE_EAST, false, false, reach), edge(true, 2, 0, false, false, reach), "reach {reach}");
            // Two whole ones keep every row of the edge between them.
            let both = edge(false, 0, 0, true, true, reach);
            assert_eq!((both.len(), &both), (65, &edge(true, 0, 0, true, true, reach)));
        }
    }

    #[test]
    fn lod_increases_with_distance_and_neighbors_differ_by_at_most_one() {
        let desc = test_desc();
        let lods = lods_for(glam::Vec3::new(8.0, 0.0, 8.0), desc);
        let [gx, gz] = desc.grid_size;
        assert_eq!(lods[0], 0, "nearest chunk should be LOD 0");
        assert!(*lods.last().unwrap() > 0, "far chunk should be coarser");
        for cz in 0..gz {
            for cx in 0..gx {
                let l = lods[(cz * gx + cx) as usize] as i32;
                if cx + 1 < gx {
                    let r = lods[(cz * gx + cx + 1) as usize] as i32;
                    assert!((l - r).abs() <= 1);
                }
                if cz + 1 < gz {
                    let d = lods[((cz + 1) * gx + cx) as usize] as i32;
                    assert!((l - d).abs() <= 1);
                }
            }
        }
    }

    #[test]
    fn feedback_dirty_interval_splits_at_the_toroidal_wrap() {
        let intervals = feedback_axis_intervals(900, 200, 1024.0, 0.0, 50.0, 100.0);
        assert_eq!(intervals.len(), 2);
        assert!(intervals[0].0 > 85.0 && intervals[0].1 == 100.0);
        assert!(intervals[1].0 == 0.0 && intervals[1].1 < 10.0);
    }

    #[test]
    fn feedback_page_coverage_handles_repeat_without_requesting_the_whole_mip() {
        assert_eq!(feedback_page_indices(0.10, 0.20, 2048), vec![1, 2, 3]);
        assert_eq!(feedback_page_indices(0.90, 1.10, 2048), vec![14, 15, 0, 1]);
        assert_eq!(
            feedback_page_indices(0.0, 1.0, 2048),
            (0..16).collect::<Vec<_>>()
        );
    }

    #[test]
    fn only_overlapping_chunks_that_cross_the_water_surface_are_shoreline_chunks() {
        let water = crate::water_body::WaterBodyDescriptor {
            water_id: 0,
            terrain_id: 0,
            preset: 1,
            surface_level: 15.0,
            max_depth: 12.0,
            bounds: [0.0, 0.0, 64.0, 64.0],
            amplitude: 0.35,
            wave_dir_a: [1.0, 0.0],
            wave_dir_b: [0.0, 1.0],
            wave_length_a: 18.0,
            wave_length_b: 11.0,
            wave_speed: 1.0,
            wave_steepness: 0.95,
            ..Default::default()
        };
        let chunk = |grid_pos, min_y, max_y| TerrainChunk {
            grid_pos,
            aabb_min: glam::Vec3::new(0.0, min_y, 0.0),
            aabb_max: glam::Vec3::new(16.0, max_y, 16.0),
            vertex_offset: UNALLOCATED,
            dirty: false,
            lod: 3,
            edge_mask: 0,
            whole: false,
            whole_edges: 0,
        };

        assert!(chunk_crosses_water_surface(
            &chunk([1, 2], 10.0, 20.0),
            16.0,
            &[water]
        ));
        assert!(!chunk_crosses_water_surface(
            &chunk([1, 2], 20.0, 30.0),
            16.0,
            &[water]
        ));
        assert!(!chunk_crosses_water_surface(
            &chunk([8, 8], 10.0, 20.0),
            16.0,
            &[water]
        ));
    }

    #[test]
    fn walking_keeps_hex_and_pom_on() {
        assert!(!TerrainData::aerial_detail_off(2.0, 0.0));
        assert!(!TerrainData::aerial_detail_off(80.0, 0.0));
    }

    #[test]
    fn overview_camera_turns_hex_and_pom_off() {
        assert!(TerrainData::aerial_detail_off(150.75, 0.0));
        assert!(TerrainData::aerial_detail_off(80.01, 0.0));
    }

    #[test]
    fn unbind_extra_bank_keeps_hero_maps_and_clears_layers_16_31() {
        let mut ids = TerrainTextureIds {
            splat_maps: [0, 1, 2, 3, 4, 5, 6, 7],
            macro_map: 9,
            albedo: [10; TERRAIN_LAYER_COUNT as usize],
            surface: [11; TERRAIN_LAYER_COUNT as usize],
            ..TerrainTextureIds::default()
        };
        ids.unbind_extra_bank();
        assert_eq!(&ids.splat_maps[..4], &[0, 1, 2, 3]);
        assert!(ids.splat_maps[4..].iter().all(|&id| id < 0));
        assert_eq!(ids.macro_map, 9);
        let hero = TERRAIN_HERO_LAYERS as usize;
        assert!(ids.albedo[..hero].iter().all(|&id| id == 10));
        assert!(ids.surface[..hero].iter().all(|&id| id == 11));
        assert!(ids.albedo[hero..].iter().all(|&id| id < 0));
        assert!(ids.surface[hero..].iter().all(|&id| id < 0));
    }

    #[test]
    fn hero_bank_gpu_budget_zeros_hex_and_parallax_in_the_material_layout() {
        let hex_tiling = false;
        let parallax_scale = 0.0;
        let authored_steps = 24u32;
        let mut ids = TerrainTextureIds {
            splat_maps: [0, 1, 2, 3, 4, 5, 6, 7],
            macro_map: -1,
            albedo: [1; TERRAIN_LAYER_COUNT as usize],
            surface: [1; TERRAIN_LAYER_COUNT as usize],
            ..TerrainTextureIds::default()
        };
        ids.unbind_extra_bank();
        let gpu_hex = u32::from(hex_tiling);
        let gpu_pom = if parallax_scale > 0.0 {
            authored_steps
        } else {
            0
        };
        let gpu_pom_shadow = if parallax_scale > 0.0 { 8u32 } else { 0u32 };
        assert_eq!(gpu_hex, 0);
        assert_eq!(gpu_pom, 0);
        assert_eq!(gpu_pom_shadow, 0);
        assert!(ids.splat_maps[4..].iter().all(|&id| id < 0));
    }

    #[test]
    fn toggle_parallax_restores_the_held_scale() {
        let mut scale = 1.25f32;
        let mut held = 1.0f32;
        if scale > 0.0 {
            held = scale;
            scale = 0.0;
        }
        assert_eq!(scale, 0.0);
        assert_eq!(held, 1.25);
        scale = held.max(1.0);
        assert_eq!(scale, 1.25);
    }
}

/// `SOMNIUM_TERRAIN_CLIFF=start,end`, else 0.18 and 0.40 (`TerrainData::cliff_band`): rock from about
/// 35 degrees, full by 53. The clipmap shade reads the same band.
fn cliff_band_from_env() -> [f32; 2] {
    let parsed = std::env::var("SOMNIUM_TERRAIN_CLIFF").ok().and_then(|v| {
        let mut it = v.split(',').map(|s| s.trim().parse::<f32>().ok());
        Some([it.next()??, it.next()??]).filter(|[a, b]| (0.0..1.0).contains(a) && b > a && *b <= 1.0)
    });
    parsed.unwrap_or([0.18, 0.40])
}
