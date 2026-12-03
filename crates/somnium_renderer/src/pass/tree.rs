//! The tree renderer (Sunscar, 3 Dec 2026): many more trees in view, by culling from coarse to fine and tying each
//! tree's geometry to its size on screen. `shaders/tree_select.wgsl` is the GPU side and tells the frame's order;
//! `tree_lod.rs` is the level rule and its tests.
//!
//! A tree model (a [`TreeVariant`]) is cooked offline (`tools/tree_hier.py` in the game) into whole-tree levels,
//! coarsest first (voxel grids, then the far mesh), and into branch groups, each with its piece of the far mesh
//! and its pieces of the full mesh. Trees are set a cell at a time ([`TreePass::set_cell`]); the GPU skips whole
//! cells, then picks every tree's level.
//!
//! Off unless `SOMNIUM_TREE_HIER=1`.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::instance::upload_changed;
use crate::instance_batch::SlotRanges;
use crate::tree_lod::BAND;

const NONE: u32 = u32::MAX;
/// Draws the walk may make in a frame (pieces of near trees).
// ponytail: fixed; a tree the walk has no room for draws its finest stored level. Grow it if a wood shows that.
pub const WALK_CAPACITY: u32 = 32_768;
/// Instances the directly drawn trees may take in a frame (a tree takes one a range of its level).
// ponytail: fixed, 42 MB of the instance buffer; a bin past it draws nothing. Size it from a census when it shows.
pub const DIRECT_CAPACITY: u32 = 524_288;
/// Stored levels a variant keeps (`Variant.bins` holds one more index than levels).
const MAX_LEVELS: usize = 7;

/// A run of one uploaded mesh's triangles: `index_offset` is the run's first index in the index pool.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TreeRange {
    pub material_id: u32,
    pub vertex_offset: u32,
    pub index_offset: u32,
    pub index_count: u32,
}

/// A range with its bounds in the model's space: one draw of a walked tree.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TreePiece {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub range: TreeRange,
}

/// A branch group: `error` is its piece of the far mesh's, in metres.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TreeGroup {
    /// xyz the centre, w the radius, in the model's space.
    pub sphere: [f32; 4],
    pub error: f32,
    /// Its piece of the far mesh.
    pub l1: Vec<TreePiece>,
    /// Its pieces of the full mesh.
    pub l0: Vec<TreePiece>,
}

/// One tree model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TreeVariant {
    pub sphere: [f32; 4],
    /// Whole-tree levels, coarsest first: the error in metres and the ranges that draw it.
    pub levels: Vec<(f32, Vec<TreeRange>)>,
    /// The last level is the far mesh whole (`tree_lod::stored_level`).
    pub l1_last: bool,
    pub groups: Vec<TreeGroup>,
    /// A forest patch ([`TreePass::set_patch`]): voxel levels only, drawn in place of the trees it stands for.
    pub patch: bool,
    /// The kind has an impostor: past [`far_edge`] the old path draws it, and this pass stops there.
    pub impostor: bool,
}

/// `SOMNIUM_TREE_FAR=<metres>` (4 Dec 2026): from that horizontal distance a tree whose kind has an impostor is drawn
/// by the old path's impostor batch, as with the tree renderer off, and not by this pass. 0 or unset: this pass
/// draws every tree at any distance.
#[must_use]
pub fn far_edge() -> f32 {
    static EDGE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *EDGE.get_or_init(|| {
        std::env::var("SOMNIUM_TREE_FAR").ok().and_then(|v| v.parse().ok()).filter(|&v: &f32| v > 0.0).unwrap_or(0.0)
    })
}

/// The side in metres of the square of land one forest patch stands for (`patch_hier.py` cooks to the same).
pub const PATCH_SQUARE: f32 = 64.0;
/// A forest patch's cell id: this space (the batches' is `0xF0 << 56`, foliage_batches.rs) and its index.
const PATCH_CELL: u64 = 0xE0 << 56;

/// A forest patch (4 Dec 2026): one voxel model for every tree of a square of land.
struct Patch {
    /// Its own tree's slot, and its model's row.
    tree: u32,
    variant: u32,
    /// The trees it was cooked from, and those in its square now. It draws only while the two agree: else a tree
    /// would show twice, or not at all.
    cooked: u32,
    linked: u32,
}

/// The square of land a tree at `model` stands in.
fn patch_key(model: &[[f32; 4]; 4]) -> (i32, i32) {
    ((model[3][0] / PATCH_SQUARE).floor() as i32, (model[3][2] / PATCH_SQUARE).floor() as i32)
}

/// What a frame's tree passes need from the frame.
pub struct TreeFrame {
    /// As the cull pass's.
    pub planes: [[f32; 4]; 6],
    /// The matrix the pyramid was drawn with (unjittered).
    pub view_proj: Mat4,
    pub eye: Vec3,
    /// Pixels a metre spans at one metre: the projection's `[1][1]` times half the view's height.
    pub k: f32,
    pub hiz_size: (u32, u32),
    pub hiz_mips: u32,
    pub hiz_valid: bool,
    /// The walk's draws: instances from here, arguments and bounds from `walk_arg_base`, [`WALK_CAPACITY`] each.
    pub walk_instance_base: u32,
    pub walk_arg_base: u32,
    /// The direct trees' instances: [`DIRECT_CAPACITY`] from here.
    pub direct_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct GpuTree {
    model: [[f32; 4]; 4],
    variant: u32,
    cell: u32,
    /// Its forest patch's tree slot plus one; 0: none.
    patch: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
struct GpuCell {
    min: [f32; 4],
    max: [f32; 4],
}

/// A free cell slot: min.x > max.x.
const FREE_CELL: GpuCell = GpuCell { min: [1.0, 0.0, 0.0, 0.0], max: [0.0; 4] };

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq, Debug)]
struct GpuVariant {
    sphere: [f32; 4],
    errors: [f32; 8],
    bins: [u32; 8],
    levels: u32,
    l1_last: u32,
    group_first: u32,
    group_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq, Debug)]
struct GpuBin {
    material_id: u32,
    vertex_offset: u32,
    index_offset: u32,
    first_vertex: u32,
    vertex_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq, Debug)]
struct GpuGroup {
    sphere: [f32; 4],
    error: f32,
    l1_first: u32,
    l1_count: u32,
    l0_first: u32,
    l0_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq, Debug)]
struct GpuPiece {
    min: [f32; 4],
    max: [f32; 4],
    material_id: u32,
    vertex_offset: u32,
    index_offset: u32,
    first_vertex: u32,
    vertex_count: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    planes: [[f32; 4]; 6],
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    hiz: [f32; 4],
    px: f32,
    trees: u32,
    cells: u32,
    bins: u32,
    walk_capacity: u32,
    walk_instance_base: u32,
    walk_arg_base: u32,
    direct_base: u32,
    direct_capacity: u32,
    tree_words: u32,
    cell_words: u32,
    bin_words: u32,
    debug: u32,
    /// `SOMNIUM_TREE_PATCH`: what a forest patch's errors count for; 0: no patches.
    patch: f32,
    /// [`far_edge`]; 0: none.
    far_edge: f32,
    _pad: u32,
}

fn bin(r: &TreeRange) -> GpuBin {
    // The run starts at the instance's index offset, so every draw starts at vertex 0 and a pixel's triangle id
    // counts from the run's first triangle (visibility.wgsl pulls `indices[instance.index_offset + v]`).
    GpuBin {
        material_id: r.material_id,
        vertex_offset: r.vertex_offset,
        index_offset: r.index_offset,
        first_vertex: 0,
        vertex_count: r.index_count,
        _pad: [0; 3],
    }
}

fn piece(p: &TreePiece) -> GpuPiece {
    let b = bin(&p.range);
    GpuPiece {
        min: [p.min[0], p.min[1], p.min[2], 0.0],
        max: [p.max[0], p.max[1], p.max[2], 0.0],
        material_id: b.material_id,
        vertex_offset: b.vertex_offset,
        index_offset: b.index_offset,
        first_vertex: 0,
        vertex_count: b.vertex_count,
        _pad: [0; 3],
    }
}

/// The variants as the GPU reads them.
#[derive(Default)]
struct Tables {
    variants: Vec<GpuVariant>,
    bins: Vec<GpuBin>,
    groups: Vec<GpuGroup>,
    pieces: Vec<GpuPiece>,
    /// A bin's level in its model (0 the coarsest) where it is that level's first bin, else 255: the counters'.
    bin_level: Vec<u8>,
}

fn tables(variants: &[TreeVariant]) -> Tables {
    let mut t = Tables::default();
    let at = |n: usize| u32::try_from(n).unwrap_or(NONE);
    for v in variants {
        // A far mesh too near the finest grid's error would come in while that grid is still coming in itself,
        // three forms in one dither (`tree_lod`'s second test): such a tree keeps its grids and walks full mesh.
        let n = v.levels.len();
        let l1_last = v.l1_last && (n < 2 || v.levels[n - 1].0 <= (1.0 - BAND) * v.levels[n - 2].0);
        let levels = if v.l1_last && !l1_last { &v.levels[..n - 1] } else { &v.levels[..] };
        let levels = &levels[levels.len().saturating_sub(MAX_LEVELS)..];
        let mut row = GpuVariant {
            sphere: v.sphere,
            errors: [0.0; 8],
            bins: [0; 8],
            levels: at(levels.len()),
            l1_last: u32::from(l1_last) | (u32::from(v.patch) << 1) | (u32::from(v.impostor) << 2),
            group_first: at(t.groups.len()),
            group_count: at(v.groups.len()),
        };
        for (l, (error, ranges)) in levels.iter().enumerate() {
            row.errors[l] = *error;
            row.bins[l] = at(t.bins.len());
            t.bin_level.extend((0..ranges.len()).map(|r| if r == 0 { l as u8 } else { 255 }));
            t.bins.extend(ranges.iter().map(bin));
        }
        row.bins[levels.len()] = at(t.bins.len());
        for g in &v.groups {
            let l1_first = at(t.pieces.len());
            t.pieces.extend(g.l1.iter().map(piece));
            let l0_first = at(t.pieces.len());
            t.pieces.extend(g.l0.iter().map(piece));
            t.groups.push(GpuGroup {
                sphere: g.sphere,
                error: g.error,
                l1_first,
                l1_count: at(g.l1.len()),
                l0_first,
                l0_count: at(g.l0.len()),
                _pad: [0; 3],
            });
        }
        t.variants.push(row);
    }
    t
}

/// The world box round every placement of a model whose sphere is `sphere`.
fn cell_box(sphere: [f32; 4], placements: &[Mat4]) -> GpuCell {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for m in placements {
        let centre = m.transform_point3(Vec3::new(sphere[0], sphere[1], sphere[2]));
        let radius = sphere[3] * m.x_axis.truncate().length();
        lo = lo.min(centre - radius);
        hi = hi.max(centre + radius);
    }
    GpuCell { min: [lo.x, lo.y, lo.z, 0.0], max: [hi.x, hi.y, hi.z, 0.0] }
}

fn storage(device: &wgpu::Device, label: &str, size: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(64),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC | extra,
        mapped_at_creation: false,
    })
}

/// Make `buffer` hold `bytes`; true when it was made anew (its contents are gone).
fn fit(device: &wgpu::Device, buffer: &mut wgpu::Buffer, label: &str, bytes: u64, extra: wgpu::BufferUsages) -> bool {
    if buffer.size() >= bytes {
        return false;
    }
    *buffer = storage(device, label, bytes.next_power_of_two(), extra);
    true
}

fn entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None }
}

fn buffer_ty(kind: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: kind, has_dynamic_offset: false, min_binding_size: None }
}

/// `SOMNIUM_TREE_HIER=1`.
#[must_use]
pub fn enabled() -> bool {
    std::env::var("SOMNIUM_TREE_HIER").is_ok_and(|v| v == "1")
}

/// `SOMNIUM_TREE_DEBUG=1`: every tree instance carries its level in its spare word (bits 1..3), which the shading
/// pass colours under `SOMNIUM_SHADING_DEBUG=47`, and the tables' counts go to the log when they change.
#[must_use]
pub fn debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOMNIUM_TREE_DEBUG").is_ok_and(|v| v == "1"))
}

/// `SOMNIUM_TREE_PATCH`: what a forest patch's errors count for (1 as cooked, under 1 coarser); 0 or unset: none.
#[must_use]
pub fn patch_scale() -> f32 {
    std::env::var("SOMNIUM_TREE_PATCH").ok().and_then(|v| v.parse().ok()).filter(|&v: &f32| v > 0.0).unwrap_or(0.0)
}

pub struct TreePass {
    /// The threshold in pixels: `SOMNIUM_TREE_PX`, 3 by default.
    px: f32,
    /// `SOMNIUM_TREE_PATCH`: unset or 0, no forest patches; 1, a patch's errors as cooked; under 1, coarser.
    patch_scale: f32,
    patches: HashMap<(i32, i32), Patch>,
    variant_ids: HashMap<u32, u32>,
    variants: Vec<TreeVariant>,
    tables: Tables,
    tables_dirty: bool,
    /// A cell's slot, its first tree, its trees.
    cells: HashMap<u64, (u32, u32, u32)>,
    cell_rows: Vec<GpuCell>,
    free_cells: Vec<u32>,
    trees: Vec<GpuTree>,
    tree_ranges: SlotRanges,
    uploaded_trees: Vec<GpuTree>,
    uploaded_cells: Vec<GpuCell>,
    /// Trees, cells and bins of the frame being recorded; none while there is nothing to draw.
    frame: Option<(u32, u32, u32)>,

    walk_layout: wgpu::BindGroupLayout,
    late_layout: wgpu::BindGroupLayout,
    /// tree_walk, tree_cells, tree_select, tree_layout, tree_scatter.
    pipelines: [wgpu::ComputePipeline; 5],
    params: wgpu::Buffer,
    tree_buffer: wgpu::Buffer,
    cell_buffer: wgpu::Buffer,
    variant_buffer: wgpu::Buffer,
    bin_buffer: wgpu::Buffer,
    group_buffer: wgpu::Buffer,
    piece_buffer: wgpu::Buffer,
    bin_args: wgpu::Buffer,
    scratch: wgpu::Buffer,
    /// The counters (`SOMNIUM_TREE_DEBUG=1`): the walk's cursor, then every bin's draw arguments, copied back.
    counts: wgpu::Buffer,
    /// 0 idle, 1 copied in the frame just recorded, 2 mapping, 3 mapped.
    counts_state: std::sync::Arc<std::sync::atomic::AtomicU8>,
    counts_frame: std::sync::atomic::AtomicU32,
}

fn counts_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Tree Counts"),
        size: size.max(64).next_power_of_two(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl TreePass {
    #[must_use]
    pub fn new(device: &wgpu::Device, shaders: &crate::shaders::Shaders) -> Self {
        let read = buffer_ty(wgpu::BufferBindingType::Storage { read_only: true });
        let write = buffer_ty(wgpu::BufferBindingType::Storage { read_only: false });
        let shared = [entry(0, buffer_ty(wgpu::BufferBindingType::Uniform)), entry(1, read), entry(2, read), entry(3, write), entry(4, write)];
        // Two layouts over one shader: no stage binds more than eight storage buffers.
        let walk_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tree Walk BGL"),
            entries: &[shared[0], shared[1], shared[2], shared[3], shared[4], entry(5, read), entry(6, read), entry(7, write), entry(8, write)],
        });
        let late_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tree Select BGL"),
            entries: &[
                shared[0],
                shared[1],
                shared[2],
                shared[3],
                shared[4],
                entry(9, read),
                entry(10, read),
                entry(11, write),
                entry(
                    12,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tree Select Shader"),
            source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("tree_select.wgsl").into()),
        });
        let pipeline = |layout: &wgpu::BindGroupLayout, entry_point: &str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry_point),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = [
            pipeline(&walk_layout, "tree_walk"),
            pipeline(&late_layout, "tree_cells"),
            pipeline(&late_layout, "tree_select"),
            pipeline(&late_layout, "tree_layout"),
            pipeline(&late_layout, "tree_scatter"),
        ];
        let none = wgpu::BufferUsages::empty();
        let px = std::env::var("SOMNIUM_TREE_PX").ok().and_then(|v| v.parse().ok()).filter(|&v: &f32| v > 0.0).unwrap_or(3.0);
        let patch_scale = patch_scale();
        tracing::info!(px, patch_scale, far_edge = far_edge(), "tree renderer: on");
        Self {
            px,
            patch_scale,
            patches: HashMap::new(),
            variant_ids: HashMap::new(),
            variants: Vec::new(),
            tables: Tables::default(),
            tables_dirty: false,
            cells: HashMap::new(),
            cell_rows: Vec::new(),
            free_cells: Vec::new(),
            trees: Vec::new(),
            tree_ranges: SlotRanges::default(),
            uploaded_trees: Vec::new(),
            uploaded_cells: Vec::new(),
            frame: None,
            walk_layout,
            late_layout,
            pipelines,
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tree Params"),
                size: std::mem::size_of::<GpuParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            tree_buffer: storage(device, "Trees", 0, none),
            cell_buffer: storage(device, "Tree Cells", 0, none),
            variant_buffer: storage(device, "Tree Variants", 0, none),
            bin_buffer: storage(device, "Tree Bins", 0, none),
            group_buffer: storage(device, "Tree Groups", 0, none),
            piece_buffer: storage(device, "Tree Pieces", 0, none),
            bin_args: storage(device, "Tree Bin Args", 0, wgpu::BufferUsages::INDIRECT),
            scratch: storage(device, "Tree Scratch", 0, none),
            counts: counts_buffer(device, 64),
            counts_state: std::sync::Arc::default(),
            counts_frame: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Set or replace tree model `id`. Cells set with it before keep drawing, as the new model.
    // ponytail: a model is never removed and any change rebuilds every table: a few hundred models, set at load.
    pub fn set_variant(&mut self, id: u32, variant: &TreeVariant) {
        match self.variant_ids.get(&id) {
            Some(&k) => self.variants[k as usize] = variant.clone(),
            None => {
                self.variant_ids.insert(id, u32::try_from(self.variants.len()).unwrap_or(NONE));
                self.variants.push(variant.clone());
            }
        }
        self.tables_dirty = true;
    }

    /// Whether model `id` is set.
    #[must_use]
    pub fn has_variant(&self, id: u32) -> bool {
        self.variant_ids.contains_key(&id)
    }

    /// Set or replace cell `id`: a tree of model `variant` at every placement. False when the model is not set.
    pub fn set_cell(&mut self, id: u64, variant: u32, placements: &[Mat4]) -> bool {
        self.remove_cell(id);
        let Some(&v) = self.variant_ids.get(&variant) else {
            return false;
        };
        let Ok(count) = u32::try_from(placements.len()) else {
            return false;
        };
        if count == 0 {
            return true;
        }
        let row = cell_box(self.variants[v as usize].sphere, placements);
        let slot = self.free_cells.pop().unwrap_or_else(|| {
            self.cell_rows.push(FREE_CELL);
            u32::try_from(self.cell_rows.len() - 1).unwrap_or(NONE)
        });
        self.cell_rows[slot as usize] = row;
        let first = self.tree_ranges.alloc(count);
        let end = (first + count) as usize;
        if self.trees.len() < end {
            self.trees.resize(end, GpuTree { model: [[0.0; 4]; 4], variant: NONE, cell: 0, patch: 0, _pad: 0 });
        }
        for (tree, m) in self.trees[first as usize..end].iter_mut().zip(placements) {
            let model = m.to_cols_array_2d();
            let mut patch = 0;
            if id >> 56 != PATCH_CELL >> 56 {
                if let Some(p) = self.patches.get_mut(&patch_key(&model)) {
                    p.linked += 1;
                    patch = p.tree + 1;
                }
            }
            *tree = GpuTree { model, variant: v, cell: slot, patch, _pad: 0 };
        }
        self.cells.insert(id, (slot, first, count));
        self.sync_patches();
        true
    }

    pub fn remove_cell(&mut self, id: u64) -> bool {
        let Some((slot, first, count)) = self.cells.remove(&id) else {
            return false;
        };
        self.cell_rows[slot as usize] = FREE_CELL;
        self.free_cells.push(slot);
        for tree in &mut self.trees[first as usize..(first + count) as usize] {
            if tree.patch != 0 {
                if let Some(p) = self.patches.get_mut(&patch_key(&tree.model)) {
                    p.linked = p.linked.saturating_sub(1);
                }
            }
            tree.variant = NONE;
            tree.patch = 0;
        }
        self.tree_ranges.release(first, count);
        self.trees.truncate(self.tree_ranges.end as usize);
        self.sync_patches();
        true
    }

    /// A patch draws while exactly the trees it was cooked from stand in its square; else they draw themselves.
    fn sync_patches(&mut self) {
        for p in self.patches.values() {
            self.trees[p.tree as usize].variant = if p.linked == p.cooked { p.variant } else { NONE };
        }
    }

    /// Set forest patch `index`: model `variant` (a [`TreeVariant`] with `patch` set) at `at` stands for the
    /// `cooked` trees of the square `key` ([`PATCH_SQUARE`]). False when the model is not set or the square has one.
    // ponytail: a patch is never removed or cooked again, and setting one looks at every tree: a few hundred
    // patches, set at load. Streamed patches need a tree-to-square index.
    pub fn set_patch(&mut self, index: u32, variant: u32, at: Vec3, key: (i32, i32), cooked: u32) -> bool {
        let id = PATCH_CELL | u64::from(index);
        if self.patches.contains_key(&key) || !self.set_cell(id, variant, &[Mat4::from_translation(at)]) {
            return false;
        }
        let (Some(&(_, tree, _)), Some(&v)) = (self.cells.get(&id), self.variant_ids.get(&variant)) else {
            return false;
        };
        let mut linked = 0;
        for t in &mut self.trees {
            // Trees only: a patch's own tree (its model's `patch`) is never in another patch.
            if t.variant != NONE && !self.variants[t.variant as usize].patch && patch_key(&t.model) == key {
                t.patch = tree + 1;
                linked += 1;
            }
        }
        self.patches.insert(key, Patch { tree, variant: v, cooked, linked });
        self.sync_patches();
        true
    }

    /// Forest patches set, and those of them drawing (every tree they were cooked from is in).
    #[must_use]
    pub fn patch_stats(&self) -> (usize, usize) {
        (self.patches.len(), self.patches.values().filter(|p| p.linked == p.cooked).count())
    }

    pub fn clear_cells(&mut self) {
        self.patches.clear();
        self.cells.clear();
        self.cell_rows.clear();
        self.free_cells.clear();
        self.trees.clear();
        self.tree_ranges = SlotRanges::default();
    }

    /// Models, cells and trees set.
    #[must_use]
    pub fn stats(&self) -> (usize, usize, usize) {
        (self.variants.len(), self.cells.len(), self.cells.values().map(|c| c.2 as usize).sum())
    }

    /// Whether this frame has trees to draw: the frame then keeps the walk's and the direct trees' regions.
    #[must_use]
    pub fn active(&self) -> bool {
        !self.cells.is_empty()
    }

    /// The counters: map what the last frame copied, log what an earlier one mapped, keep the buffer large enough.
    // ponytail: a log line every 120th frame, not text on screen; the editor's stats panel when someone reads it there.
    fn read_counts(&mut self, device: &wgpu::Device) {
        use std::sync::atomic::Ordering::Relaxed;
        match self.counts_state.load(Relaxed) {
            1 => {
                let state = std::sync::Arc::clone(&self.counts_state);
                state.store(2, Relaxed);
                self.counts
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |res| state.store(if res.is_ok() { 3 } else { 0 }, Relaxed));
            }
            3 => {
                {
                    let view = self.counts.slice(..).get_mapped_range().expect("read once its map callback fired");
                    let word = |i: usize| {
                        view.get(i * 4..i * 4 + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
                    };
                    // A draw's arguments are (vertices, instances, first vertex, first instance).
                    let mut stored = [0u32; MAX_LEVELS];
                    for (b, &level) in self.tables.bin_level.iter().enumerate() {
                        if let Some(n) = stored.get_mut(usize::from(level)) {
                            *n += word(1 + b * 4 + 1);
                        }
                    }
                    let drawn: u32 = stored.iter().sum();
                    tracing::info!(drawn, ?stored, walk_draws = word(0), "tree renderer: drawn (trees a stored level, coarsest first)");
                }
                self.counts.unmap();
                self.counts_state.store(0, Relaxed);
            }
            _ => {}
        }
        let need = 4 + self.tables.bins.len() as u64 * 16;
        if self.counts_state.load(Relaxed) == 0 && self.counts.size() < need {
            self.counts = counts_buffer(device, need);
        }
    }

    /// Upload what changed and this frame's parameters.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &TreeFrame) {
        self.frame = None;
        if !self.active() {
            return;
        }
        let none = wgpu::BufferUsages::empty();
        if self.tables_dirty {
            self.tables = tables(&self.variants);
            let t = &self.tables;
            fit(device, &mut self.variant_buffer, "Tree Variants", std::mem::size_of_val(&t.variants[..]) as u64, none);
            fit(device, &mut self.bin_buffer, "Tree Bins", std::mem::size_of_val(&t.bins[..]) as u64, none);
            fit(device, &mut self.group_buffer, "Tree Groups", std::mem::size_of_val(&t.groups[..]) as u64, none);
            fit(device, &mut self.piece_buffer, "Tree Pieces", std::mem::size_of_val(&t.pieces[..]) as u64, none);
            fit(device, &mut self.bin_args, "Tree Bin Args", t.bins.len() as u64 * 16, wgpu::BufferUsages::INDIRECT);
            queue.write_buffer(&self.variant_buffer, 0, bytemuck::cast_slice(&t.variants));
            queue.write_buffer(&self.bin_buffer, 0, bytemuck::cast_slice(&t.bins));
            queue.write_buffer(&self.group_buffer, 0, bytemuck::cast_slice(&t.groups));
            queue.write_buffer(&self.piece_buffer, 0, bytemuck::cast_slice(&t.pieces));
            self.tables_dirty = false;
        }
        if fit(device, &mut self.tree_buffer, "Trees", std::mem::size_of_val(&self.trees[..]) as u64, none) {
            self.uploaded_trees.clear();
        }
        upload_changed(queue, &self.tree_buffer, &self.trees, &mut self.uploaded_trees, 256);
        if fit(device, &mut self.cell_buffer, "Tree Cells", std::mem::size_of_val(&self.cell_rows[..]) as u64, none) {
            self.uploaded_cells.clear();
        }
        upload_changed(queue, &self.cell_buffer, &self.cell_rows, &mut self.uploaded_cells, 256);

        let at = |n: usize| u32::try_from(n).unwrap_or(NONE);
        let (trees, cells, bins) = (at(self.trees.len()), at(self.cell_rows.len()), at(self.tables.bins.len()));
        // `scratch`: the walk's cursor, then a word a tree, a word a cell, three words a bin.
        let (tree_words, cell_words, bin_words) = (1, 1 + trees, 1 + trees + cells);
        fit(device, &mut self.scratch, "Tree Scratch", u64::from(bin_words + 3 * bins) * 4, none);
        queue.write_buffer(&self.scratch, 0, &[0; 4]);
        queue.write_buffer(&self.scratch, u64::from(bin_words) * 4, &vec![0u8; bins as usize * 12]);
        let params = GpuParams {
            planes: frame.planes,
            view_proj: frame.view_proj.to_cols_array_2d(),
            eye: [frame.eye.x, frame.eye.y, frame.eye.z, frame.k],
            hiz: [frame.hiz_size.0 as f32, frame.hiz_size.1 as f32, frame.hiz_mips as f32, f32::from(u8::from(frame.hiz_valid))],
            px: self.px,
            trees,
            cells,
            bins,
            walk_capacity: WALK_CAPACITY,
            walk_instance_base: frame.walk_instance_base,
            walk_arg_base: frame.walk_arg_base,
            direct_base: frame.direct_base,
            direct_capacity: DIRECT_CAPACITY,
            tree_words,
            cell_words,
            bin_words,
            debug: u32::from(debug()),
            patch: self.patch_scale,
            far_edge: far_edge(),
            _pad: 0,
        };
        if debug() {
            static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
            let now = (u64::from(trees) << 32) | u64::from(cells);
            if LAST.swap(now, std::sync::atomic::Ordering::Relaxed) != now {
                let (patches, patches_drawing) = self.patch_stats();
                tracing::info!(trees, cells, bins, models = self.variants.len(), patches, patches_drawing, "tree renderer: in the tables");
            }
            self.read_counts(device);
        }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        self.frame = Some((trees, cells, bins));
    }

    fn shared_entries<'a>(&'a self, instances: &'a wgpu::Buffer) -> [wgpu::BindGroupEntry<'a>; 5] {
        [
            wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: self.tree_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: self.variant_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: self.scratch.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: instances.as_entire_binding() },
        ]
    }

    /// The walk, before the frame's cull: near trees become draws in the walk's region. The frame has cleared
    /// that region's arguments.
    pub fn record_walk(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        instances: &wgpu::Buffer,
        args: &wgpu::Buffer,
        aabbs: &wgpu::Buffer,
    ) {
        let Some((trees, _, _)) = self.frame else {
            return;
        };
        let [e0, e1, e2, e3, e4] = self.shared_entries(instances);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tree Walk BG"),
            layout: &self.walk_layout,
            entries: &[
                e0,
                e1,
                e2,
                e3,
                e4,
                wgpu::BindGroupEntry { binding: 5, resource: self.group_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.piece_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: args.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: aabbs.as_entire_binding() },
            ],
        });
        let mut cpass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Tree Walk"), timestamp_writes: None });
        cpass.set_pipeline(&self.pipelines[0]);
        cpass.set_bind_group(0, &group, &[]);
        // ponytail: one row of work groups, 4.19 M trees; a second row when a world holds more.
        cpass.dispatch_workgroups(trees.div_ceil(64).min(65_535), 1, 1);
    }

    /// After the frame's final pyramid: cull cells, pick every tree's level, and draw the levels with `pipeline`
    /// (the visibility pass's two-sided one; `groups` are its bind groups from 0).
    #[allow(clippy::too_many_arguments)]
    pub fn record_late(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        instances: &wgpu::Buffer,
        hiz_view: &wgpu::TextureView,
        pipeline: &wgpu::RenderPipeline,
        groups: &[&wgpu::BindGroup],
        vis_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
    ) {
        let Some((trees, cells, bins)) = self.frame else {
            return;
        };
        if bins == 0 {
            return;
        }
        let [e0, e1, e2, e3, e4] = self.shared_entries(instances);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tree Select BG"),
            layout: &self.late_layout,
            entries: &[
                e0,
                e1,
                e2,
                e3,
                e4,
                wgpu::BindGroupEntry { binding: 9, resource: self.cell_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: self.bin_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: self.bin_args.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(hiz_view) },
            ],
        });
        {
            let mut cpass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Tree Select"), timestamp_writes: None });
            cpass.set_bind_group(0, &group, &[]);
            let rows = trees.div_ceil(64).min(65_535);
            for (pipeline, work) in self.pipelines[1..].iter().zip([cells.div_ceil(64), rows, 1, rows]) {
                cpass.set_pipeline(pipeline);
                cpass.dispatch_workgroups(work, 1, 1);
            }
        }
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Tree Draw"),
            multiview_mask: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: vis_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rpass.set_pipeline(pipeline);
        for (k, group) in groups.iter().enumerate() {
            rpass.set_bind_group(k as u32, *group, &[]);
        }
        // ponytail: every bin two-sided and in table order; sort bins near to far if overdraw shows in the GPU ms.
        rpass.multi_draw_indirect(&self.bin_args, 0, bins);
        drop(rpass);
        use std::sync::atomic::Ordering::Relaxed;
        if debug()
            && self.counts_state.load(Relaxed) == 0
            && self.counts.size() >= 4 + u64::from(bins) * 16
            && self.counts_frame.fetch_add(1, Relaxed) % 120 == 0
        {
            encoder.copy_buffer_to_buffer(&self.scratch, 0, &self.counts, 0, 4);
            encoder.copy_buffer_to_buffer(&self.bin_args, 0, &self.counts, 4, u64::from(bins) * 16);
            self.counts_state.store(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(k: u32) -> TreeRange {
        TreeRange { material_id: k, vertex_offset: 100, index_offset: 1000 + k, index_count: 30 }
    }

    #[test]
    fn the_gpu_structs_match_their_wgsl() {
        assert_eq!(std::mem::size_of::<GpuTree>(), 80);
        assert_eq!(std::mem::size_of::<GpuCell>(), 32);
        assert_eq!(std::mem::size_of::<GpuVariant>(), 96);
        assert_eq!(std::mem::size_of::<GpuBin>(), 32);
        assert_eq!(std::mem::size_of::<GpuGroup>(), 48);
        assert_eq!(std::mem::size_of::<GpuPiece>(), 64);
        assert_eq!(std::mem::size_of::<GpuParams>(), 256);
    }

    #[test]
    fn a_variants_levels_and_groups_lie_end_to_end_in_the_tables() {
        let p = TreePiece { min: [-1.0; 3], max: [1.0; 3], range: range(9) };
        let group = TreeGroup { sphere: [0.0, 1.0, 0.0, 2.0], error: 0.1, l1: vec![p], l0: vec![p, p] };
        let a = TreeVariant {
            sphere: [0.0, 5.0, 0.0, 6.0],
            levels: vec![(3.0, vec![range(0)]), (1.5, vec![range(1)]), (0.2, vec![range(2), range(3)])],
            l1_last: true,
            groups: vec![group.clone(), group],
            patch: false,
            impostor: false,
        };
        // The far mesh's error is too near the grid's: it is not stored, and the walk draws full mesh only.
        let mut b = a.clone();
        b.levels[2].0 = 1.4;
        let t = tables(&[a, b]);
        assert_eq!((t.variants[0].levels, t.variants[0].l1_last), (3, 1));
        assert_eq!(t.variants[0].bins[..4], [0, 1, 2, 4]);
        assert_eq!((t.variants[1].levels, t.variants[1].l1_last), (2, 0));
        assert_eq!(t.variants[1].bins[..3], [4, 5, 6]);
        assert_eq!((t.variants[1].group_first, t.variants[1].group_count), (2, 2));
        assert_eq!((t.groups[3].l1_first, t.groups[3].l1_count, t.groups[3].l0_first, t.groups[3].l0_count), (9, 1, 10, 2));
        assert_eq!(t.bins.len(), 6);
        assert_eq!(t.bins[3], GpuBin { material_id: 3, vertex_offset: 100, index_offset: 1003, first_vertex: 0, vertex_count: 30, _pad: [0; 3] });
    }

    #[test]
    fn a_forest_patch_is_marked_in_the_tables_and_a_tree_knows_its_square() {
        let patch = TreeVariant { sphere: [0.0; 4], levels: vec![(8.0, vec![range(0)]), (2.0, vec![range(1)])], patch: true, ..Default::default() };
        let t = tables(&[patch]);
        assert_eq!((t.variants[0].levels, t.variants[0].l1_last, t.variants[0].group_count), (2, 2, 0));
        let at = |x: f32, z: f32| patch_key(&Mat4::from_translation(Vec3::new(x, 3.0, z)).to_cols_array_2d());
        assert_eq!((at(-1.0, 64.0), at(63.9, -64.1), at(0.0, 0.0)), ((-1, 1), (0, -2), (0, 0)));
    }

    #[test]
    fn a_cells_box_holds_every_trees_sphere() {
        let placements = [Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)), Mat4::from_scale(Vec3::splat(2.0))];
        let c = cell_box([0.0, 5.0, 0.0, 6.0], &placements);
        assert_eq!(c.min, [-12.0, -2.0, -12.0, 0.0]);
        assert_eq!(c.max, [16.0, 22.0, 12.0, 0.0]);
    }
}
