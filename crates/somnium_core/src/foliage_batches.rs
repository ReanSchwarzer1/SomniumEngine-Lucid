//! Painted foliage as instance batches (`somnium_renderer::instance_batch`, open-world render scale, 19 Oct 2026).
//!
//! The per-instance path (`App::submit_foliage`) visits every instance within reach and submits a draw per part per
//! instance per frame: at Rimeborn's budget of a million instances in a 600 m disc that is a hundred thousand draws or
//! more, about 0.25 µs each on the CPU between the visit and the renderer. Here each 32 m ground cell's instances of
//! one kind are one batch, set when the cell comes within the kind's reach and removed when it falls 32 m beyond it.
//! A frame then walks the cells near the camera, and the GPU picks each copy's parts by distance, as the per-instance
//! path would have: the kind's draw distance, a project entry's LOD mesh, and the legacy leaf and heavy-part drops
//! at `lod_distance` and `impostor_distance`.
//!
//! Each cell's copies of a part are one instanced draw (`SomniumRenderer::set_instanced_batch`, Sunscar, 5 Nov 2026):
//! a forest of 400-600 stems a hectare is hundreds of thousands of copies, and a draw each would cost the GPU's front
//! end more than the trees. A run is culled and banded as one, so a cell's copies are split into one batch per
//! distance band (a near mesh, a LOD mesh) on the CPU, by each copy's distance from the camera snapped to
//! [`BAND_SNAP`]: a cell straddling a band edge is split again only when the snapped camera moves, at most
//! [`BUILDS_PER_FRAME`] cells a frame, nearest first.
//!
//! Opt-in with `SOMNIUM_FOLIAGE_BATCHES=1`. A terrain with an LOD falloff curve keeps the per-instance path (the
//! curve scales every copy every frame). What batches do not have is listed in `instance_batch.rs`: no ray-traced
//! foliage, no virtual shadow pages, two-sided raster.
//!
//! A kind the tree renderer draws (`FoliageBatches::hier`, `SOMNIUM_TREE_HIER=1`, 3 Dec 2026) is one tree cell per
//! ground cell instead, whatever the camera; its batches are kept only for shadows and tracing.

use glam::{Mat4, Vec2};
use somnium_renderer::instance_batch::{BatchPart, InstanceBatch};
use somnium_renderer::terrain::foliage_paint::PaintedFoliage;

/// Ground metres per cell, as `foliage_grid`'s.
const CELL: f32 = 32.0;
/// A cell is kept this far past its kind's reach, so walking along the edge does not set and remove it every frame.
const KEEP: f32 = 32.0;
/// Batch ids in this namespace are foliage's: the top byte.
const ID_SPACE: u64 = 0xF0 << 56;
/// Copies are put in their distance band from the camera snapped to this grid, metres: a band edge moves in steps, so a
/// cell across one is rebuilt every few seconds of walking rather than every frame (and its shadows with it).
const BAND_SNAP: f32 = 16.0;
/// Most (cell, kind, band) batches built in one frame, nearest first; the rest keep their old batch a frame longer.
const BUILDS_PER_FRAME: usize = 96;
/// Copies this near a band edge with another band beyond it are in both batches, which hand them over there
/// (`InstanceBatch::fade`; visibility.wgsl dithers 8 m across the edge, as the eye sees it): half that dither band plus
/// the most the snapped camera ([`BAND_SNAP`]) can be from the eye, 11.3 m.
const HANDOVER: f32 = 16.0;

/// Whether `SOMNIUM_FOLIAGE_BATCHES=1` is set.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_FOLIAGE_BATCHES").as_deref() == Ok("1"));
    *ON
}

/// One part of a palette mesh, as `App`'s foliage parts carry it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    pub vertex_offset: u32,
    pub index_offset: u32,
    pub index_count: u32,
    pub material_id: u32,
    pub local: Mat4,
    pub is_leaf: bool,
}

/// A kind's distances, as the per-instance path reads them: squared draw and shadow distances (`f32::MAX` for no
/// limit), the squared distances past which a project entry's LOD mesh and impostor draw (`f32::INFINITY` for none),
/// and the terrain component's legacy `lod_distance` and `impostor_distance` (0 for none).
#[derive(Clone, Copy, Debug)]
pub(crate) struct KindDistances {
    pub cull_sq: f32,
    pub shadow_sq: f32,
    pub lod_sq: f32,
    pub impostor_sq: f32,
    pub legacy_lod: f32,
    pub legacy_impostor: f32,
}

/// `d` as a limit: 0 (none) for a squared `f32::MAX` or infinity, else its root.
fn limit(sq: f32) -> f32 {
    if sq >= f32::MAX { 0.0 } else { sq.max(0.0).sqrt() }
}

/// The parts one copy of `kind` draws and between which horizontal distances, the per-instance path's choice
/// written as distance bands: `near` (a LOD mesh from its swap) and `far` (`0` for no limit).
pub(crate) fn kind_parts(
    kind: u16,
    near_mesh: &[Piece],
    lod_mesh: Option<&[Piece]>,
    impostor_mesh: Option<&[Piece]>,
    d: KindDistances,
) -> Vec<BatchPart> {
    let reach = limit(d.cull_sq);
    let shadow_far = limit(d.shadow_sq);
    let casts = d.shadow_sq > 0.0;
    // A project entry's LOD mesh and impostor past their distances: a band each, the near mesh until the first.
    let mut tiers: Vec<(f32, &[Piece])> = vec![(0.0, near_mesh)];
    for (mesh, sq) in [(lod_mesh, d.lod_sq), (impostor_mesh, d.impostor_sq)] {
        if let Some(mesh) = mesh.filter(|_| sq.is_finite()) {
            tiers.push((sq.max(0.0).sqrt(), mesh));
        }
    }
    tiers.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    let mut band = |mesh: &[Piece], near: f32, far: f32| {
        for (piece, legacy_far) in mesh.iter().zip(legacy_limits(kind, mesh, d)) {
            let far = match (far, legacy_far) {
                (0.0, l) => l,
                (f, 0.0) => f,
                (f, l) => f.min(l),
            };
            if far > 0.0 && far <= near {
                continue;
            }
            out.push(BatchPart {
                vertex_offset: piece.vertex_offset,
                index_offset: piece.index_offset,
                index_count: piece.index_count,
                material_id: piece.material_id,
                local: piece.local,
                near,
                far,
                casts_shadow: casts,
                shadow_far,
            });
        }
    };
    for (i, &(start, mesh)) in tiers.iter().enumerate() {
        if reach > 0.0 && start >= reach {
            break;
        }
        let end = tiers.get(i + 1).map_or(reach, |&(next, _)| if reach > 0.0 { next.min(reach) } else { next });
        band(mesh, start, end);
    }
    out
}

/// Per part of `mesh`, the distance past which the legacy LOD (a built-in kind) drops it, 0 if never: past
/// `lod_distance` the leaves go (the heaviest part, without leaves), past `impostor_distance` everything but the
/// solid parts (the cheapest, without leaves). Read off `App::submit_foliage`'s `keep_only`/`drop_heavy`.
fn legacy_limits(kind: u16, mesh: &[Piece], d: KindDistances) -> Vec<f32> {
    if crate::foliage_palette::is_project_kind(kind) || mesh.len() < 2 {
        return vec![0.0; mesh.len()];
    }
    let has_leaf = mesh.iter().any(|p| p.is_leaf);
    let cheapest = mesh.iter().enumerate().min_by_key(|(_, p)| p.index_count).map(|(i, _)| i);
    let heaviest = mesh.iter().enumerate().max_by_key(|(_, p)| p.index_count).map(|(i, _)| i);
    let first = |a: f32, b: f32| match (a > 0.0, b > 0.0) {
        (true, true) => a.min(b),
        (true, false) => a,
        (false, true) => b,
        (false, false) => 0.0,
    };
    mesh.iter()
        .enumerate()
        .map(|(i, p)| {
            let by_impostor = if has_leaf { p.is_leaf } else { cheapest != Some(i) };
            let by_lod = if has_leaf { p.is_leaf } else { heaviest == Some(i) };
            match (by_lod, by_impostor) {
                (true, true) => first(d.legacy_lod, d.legacy_impostor),
                (true, false) => d.legacy_lod,
                (false, true) => d.legacy_impostor,
                (false, false) => 0.0,
            }
        })
        .collect()
}

/// A terrain's instances by cell and kind.
#[derive(Default)]
struct Cells {
    key: Option<(u64, usize)>,
    min: [f32; 2],
    dims: [i32; 2],
    /// Per cell, `(kind, start, end, members)` into `order`; `members` hashes the copies, so a band holding them all
    /// is signed without walking them.
    cells: Vec<Vec<(u16, u32, u32, u64)>>,
    order: Vec<u32>,
    /// The snapped camera, the kinds' signatures folded, and the copies held, of the last frame that built every
    /// batch it wanted: a frame that finds the same has nothing to change, and keeps the batches without walking them.
    steady: Option<(Vec2, u64, u32)>,
    /// Revision, copies and place of the last walk ([`FoliageBatches::hold`]).
    base: u64,
}

fn base_of(revision: u64, copies: usize, model: Mat4) -> u64 {
    let mut base = 0xcbf2_9ce4_8422_2325u64 ^ revision.rotate_left(13) ^ copies as u64;
    for value in model.to_cols_array() {
        mix(&mut base, value.to_bits());
    }
    base
}

impl Cells {
    fn refresh(&mut self, revision: u64, instances: &[PaintedFoliage]) {
        let key = (revision, instances.len());
        if self.key == Some(key) {
            return;
        }
        self.key = Some(key);
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for p in instances {
            lo = [lo[0].min(p.position.x), lo[1].min(p.position.z)];
            hi = [hi[0].max(p.position.x), hi[1].max(p.position.z)];
        }
        if instances.is_empty() {
            (lo, hi) = ([0.0; 2], [0.0; 2]);
        }
        self.min = lo;
        self.dims = [((hi[0] - lo[0]) / CELL) as i32 + 1, ((hi[1] - lo[1]) / CELL) as i32 + 1];
        debug_assert!(i64::from(self.dims[0]) * i64::from(self.dims[1]) <= 1 << 24, "more cells than a batch id holds");
        let cell_of = |p: &PaintedFoliage| {
            let cx = ((p.position.x - lo[0]) / CELL) as i32;
            let cz = ((p.position.z - lo[1]) / CELL) as i32;
            (cz * self.dims[0] + cx) as usize
        };
        let mut order: Vec<u32> = (0..instances.len() as u32).collect();
        order.sort_by_key(|&i| {
            let p = &instances[i as usize];
            (cell_of(p), p.kind)
        });
        let mut cells = vec![Vec::new(); (self.dims[0] * self.dims[1]) as usize];
        let mut start = 0;
        while start < order.len() {
            let first = &instances[order[start] as usize];
            let (cell, kind) = (cell_of(first), first.kind);
            let mut end = start + 1;
            while end < order.len() {
                let p = &instances[order[end] as usize];
                if cell_of(p) != cell || p.kind != kind {
                    break;
                }
                end += 1;
            }
            let mut members = 0xcbf2_9ce4_8422_2325u64;
            for i in &order[start..end] {
                mix(&mut members, *i);
            }
            cells[cell].push((kind, start as u32, end as u32, members));
            start = end;
        }
        (self.cells, self.order) = (cells, order);
    }
}

/// What a terrain's [`FoliageTables`] were made from, besides its ground layer set.
#[derive(PartialEq)]
pub(crate) struct TablesKey {
    /// `Engine::foliage_stamp`.
    pub stamp: u64,
    /// The component's draw, shadow, LOD and impostor distances, as bits.
    pub distances: [u32; 4],
    pub painted_batched: bool,
    /// The kinds painted on it.
    pub kinds: Vec<u16>,
}

/// What each ground cover kind draws, by kind: one list for all tiles of one ground set.
pub(crate) type CoverParts = std::sync::Arc<Vec<Option<Vec<BatchPart>>>>;

/// One terrain's distances and part lists by kind (`App::submit_foliage`), kept from frame to frame. Six tiles of
/// Sunscar's 1,142 kinds were half of the foliage pass's 5 ms when made anew every frame (22 Dec 2026).
#[derive(Default)]
pub(crate) struct FoliageTables {
    pub layer_set: Option<String>,
    pub key: Option<TablesKey>,
    pub cull: Vec<f32>,
    pub shadow: Vec<f32>,
    pub lod: Vec<f32>,
    pub impostor: Vec<f32>,
    pub reach: Vec<f32>,
    pub unhosted: Vec<bool>,
    pub painted: Vec<Option<Vec<BatchPart>>>,
    /// `None` until the tile lies near enough to grow any.
    pub cover: Option<CoverParts>,
}

/// What one frame asks of the renderer.
#[derive(Default)]
pub(crate) struct Changes {
    pub set: Vec<(u64, InstanceBatch)>,
    pub remove: Vec<u64>,
    /// A tree renderer kind's batches: shadows and tracing only (`SomniumRenderer::set_shadow_batch`).
    pub shadow_set: Vec<(u64, InstanceBatch)>,
    /// Tree cells (`SomniumRenderer::set_tree_cell`): id, kind, every member's placement.
    pub trees: Vec<(u64, u16, Vec<Mat4>)>,
    pub remove_trees: Vec<u64>,
}

/// The foliage batches set on the renderer, by terrain.
#[derive(Default)]
pub(crate) struct FoliageBatches {
    cells: std::collections::HashMap<u32, Cells>,
    /// `(terrain, cell, kind and band)` -> (signature, frame last needed, copies).
    live: std::collections::HashMap<(u32, u32, u16), (u64, u64, u32)>,
    frame: u64,
    seen: Vec<u32>,
    /// Terrains whose frame changed nothing ([`Cells::steady`]): their batches are kept as they are.
    steady: Vec<u32>,
    pub changes: Changes,
    /// By kind: drawn by the tree renderer (`tree_hier.rs`), whose model is set. Such a kind's cells are tree cells
    /// (band [`TREE_BAND`]), and its batches go to `shadow_set`.
    pub hier: Vec<bool>,
}

/// The band a tree cell's id carries: kinds' own bands stop below it.
const TREE_BAND: usize = 7;

/// The namespace byte, 16 bits of terrain, 24 of cell (a 131 km square of 32 m cells) and 16 of kind, so every
/// kind a palette can hold has its own batch in a cell. The kind field carries the band in its top three bits
/// ([`band_kind`]): kinds stop at 13 bits. Runtime only: never saved.
/// `SOMNIUM_TREE_COPIES=<n>` (a test dial, 4 Dec 2026): every painted copy is drawn n times, the extra ones a few
/// metres aside at the same height (so on a slope they float or sink), to measure what a denser wood costs each
/// path. 1 by default: the copy itself.
fn more(m: Mat4) -> impl Iterator<Item = Mat4> {
    static N: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var("SOMNIUM_TREE_COPIES").ok().and_then(|v| v.parse().ok()).filter(|&n: &u32| n >= 1).map_or(1, |n| n.min(16))
    });
    (0..*N).map(move |k| {
        // The golden angle apart, each a metre further out than the last.
        let a = k as f32 * 2.399_963;
        Mat4::from_translation(glam::Vec3::new(a.cos(), 0.0, a.sin()) * (k as f32 * (3.0 + k as f32)).min(12.0)) * m
    })
}

fn batch_id(terrain: u32, cell: u32, kind: u16) -> u64 {
    ID_SPACE | (u64::from(terrain & 0xFFFF) << 40) | (u64::from(cell & 0xFF_FFFF) << 16) | u64::from(kind)
}

/// `kind` with distance band `band` (0..8) in its top three bits.
fn band_kind(kind: u16, band: usize) -> u16 {
    debug_assert!(kind < 1 << 13 && band < 8);
    kind | (band as u16) << 13
}

/// A kind's parts grouped by their distance band `(near, far)` (0 far: no limit), each group's parts drawn without a
/// band of their own: the copies in a band are chosen on the CPU.
fn bands(list: &[BatchPart]) -> Vec<(f32, f32, Vec<BatchPart>)> {
    let mut out: Vec<(f32, f32, Vec<BatchPart>)> = Vec::new();
    for p in list {
        let part = BatchPart { near: 0.0, far: 0.0, ..*p };
        match out.iter_mut().find(|(n, f, _)| *n == p.near && *f == p.far) {
            Some((_, _, parts)) => parts.push(part),
            None => out.push((p.near, p.far, vec![part])),
        }
    }
    out
}

fn mix(h: &mut u64, word: u32) {
    *h = (*h ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
}

impl FoliageBatches {
    /// Start a frame: what the last frame asked is taken already.
    pub(crate) fn begin_frame(&mut self) {
        self.frame += 1;
        self.seen.clear();
        self.steady.clear();
        self.changes = Changes::default();
    }

    /// One terrain's frame: set the batches of cells newly within reach (or whose foliage, parts or distances
    /// changed), and keep the rest live. `parts[kind]` is `None` while a kind's mesh is not loaded, and a kind past
    /// its end is not drawn. Returns the copies its live batches hold.
    #[allow(clippy::too_many_arguments)]
    /// For a caller whose part lists are those of the last call: if that one left nothing to do and the terrain, its
    /// copies and the snapped camera are the same, its batches stay (`Some` of the copies they hold) and no list is read.
    pub(crate) fn hold(&mut self, terrain: u32, revision: u64, copies: usize, model: Mat4, camera_local: glam::Vec3) -> Option<u32> {
        let cells = self.cells.get(&terrain)?;
        let (centre, _, held) = cells.steady?;
        let here = (Vec2::new(camera_local.x, camera_local.z) / BAND_SNAP).round() * BAND_SNAP;
        // A terrain without copies is steady wherever the camera is.
        if cells.base != base_of(revision, copies, model) || (centre != here && !cells.order.is_empty()) {
            return None;
        }
        self.seen.push(terrain);
        self.steady.push(terrain);
        Some(held)
    }

    pub(crate) fn terrain(
        &mut self,
        terrain: u32,
        revision: u64,
        instances: &[PaintedFoliage],
        model: Mat4,
        camera_local: glam::Vec3,
        parts: &[Option<Vec<BatchPart>>],
    ) -> u32 {
        self.seen.push(terrain);
        let cells = self.cells.entry(terrain).or_default();
        cells.refresh(revision, instances);
        // Per kind: its reach and the signature its batches are built to (a new one rebuilds them).
        let mut reach = vec![f32::NAN; parts.len()];
        let mut signature = vec![0u64; parts.len()];
        let mut farthest = 0.0f32;
        let hier = |kind: usize| self.hier.get(kind).copied().unwrap_or(false);
        let tree_far = somnium_renderer::pass::tree::far_edge();
        let base = base_of(revision, instances.len(), model);
        cells.base = base;
        for (kind, list) in parts.iter().enumerate() {
            let Some(list) = list else { continue };
            let r = if list.iter().any(|p| p.far == 0.0) {
                f32::INFINITY
            } else {
                list.iter().map(|p| p.far).fold(0.0, f32::max)
            };
            reach[kind] = r;
            farthest = farthest.max(r);
            let mut h = base;
            // A kind turning to the tree renderer has its batches rebuilt as shadow batches.
            if hier(kind) {
                mix(&mut h, 1);
            }
            for p in list {
                for word in [p.vertex_offset, p.index_offset, p.index_count, p.material_id, u32::from(p.casts_shadow)] {
                    mix(&mut h, word);
                }
                for value in [p.near, p.far, p.shadow_far].into_iter().chain(p.local.to_cols_array()) {
                    mix(&mut h, value.to_bits());
                }
            }
            signature[kind] = h;
        }
        if cells.order.is_empty() {
            // The frame it empties its old batches are removed; from the next one it changes nothing.
            let empty = Some((Vec2::ZERO, revision, 0));
            if cells.steady == empty {
                self.steady.push(terrain);
            }
            cells.steady = empty;
            return 0;
        }
        let centre = (Vec2::new(camera_local.x, camera_local.z) / BAND_SNAP).round() * BAND_SNAP;
        // At 600,000 trees, walking the copies in reach to find nothing changed cost 3-4 ms a frame.
        let mut all = 0xcbf2_9ce4_8422_2325u64;
        for (h, r) in signature.iter().zip(&reach) {
            mix(&mut all, *h as u32);
            mix(&mut all, (*h >> 32) as u32);
            mix(&mut all, r.to_bits());
        }
        for kind in (0..self.hier.len()).filter(|&kind| hier(kind)) {
            mix(&mut all, kind as u32);
        }
        if let Some((c, a, held)) = cells.steady {
            if c == centre && a == all {
                self.steady.push(terrain);
                return held;
            }
        }
        let place = |inst: &PaintedFoliage| {
            model
                * Mat4::from_scale_rotation_translation(
                    glam::Vec3::splat(inst.scale),
                    glam::Quat::from_rotation_y(inst.yaw) * glam::Quat::from_rotation_x(inst.tilt),
                    inst.position,
                )
        };
        // A tree renderer kind: every occupied cell is one tree cell holding all its members, whatever the camera,
        // set when its members (or the terrain's foliage or place) change.
        // ponytail: walks every cell of the terrain on each frame that is not steady (a cell list, no copies); keep
        // the tree cells' own steady flag if a large terrain shows it.
        for (cell, list) in cells.cells.iter().enumerate() {
            for &(kind, start, end, members) in list.iter().filter(|e| hier(usize::from(e.0))) {
                let key = (terrain, cell as u32, band_kind(kind, TREE_BAND));
                let mut sig = base;
                mix(&mut sig, members as u32);
                mix(&mut sig, (members >> 32) as u32);
                if self.live.get(&key).is_none_or(|&(old, _, _)| old != sig) {
                    let placements = cells.order[start as usize..end as usize]
                        .iter()
                        .map(|&i| &instances[i as usize])
                        .filter(|inst| inst.scale > 0.0)
                        .flat_map(|inst| more(place(inst)))
                        .collect();
                    self.changes.trees.push((batch_id(terrain, cell as u32, key.2), kind, placements));
                }
                self.live.insert(key, (sig, self.frame, 0));
            }
        }
        let span = farthest + KEEP;
        let cell_range = |v: f32, lo: f32, n: i32| (((v - lo) / CELL).floor() as i32).clamp(0, n - 1);
        let (x0, x1, z0, z1) = if span.is_finite() {
            (
                cell_range(centre.x - span, cells.min[0], cells.dims[0]),
                cell_range(centre.x + span, cells.min[0], cells.dims[0]),
                cell_range(centre.y - span, cells.min[1], cells.dims[1]),
                cell_range(centre.y + span, cells.min[1], cells.dims[1]),
            )
        } else {
            (0, cells.dims[0] - 1, 0, cells.dims[1] - 1)
        };
        let grouped: Vec<Option<Vec<(f32, f32, Vec<BatchPart>)>>> =
            parts.iter().map(|list| list.as_deref().map(bands)).collect();
        // Every (cell, kind) in reach, nearest first, so a frame's builds go to the nearest.
        let mut wanted: Vec<(f32, f32, u32, u16, u32, u32, u64)> = Vec::new();
        for cz in z0..=z1 {
            for cx in x0..=x1 {
                let cell = (cz * cells.dims[0] + cx) as u32;
                let lo = Vec2::new(cells.min[0] + cx as f32 * CELL, cells.min[1] + cz as f32 * CELL);
                let gap = (lo - centre).max(centre - (lo + Vec2::splat(CELL))).max(Vec2::ZERO).length();
                let far_corner = (lo + Vec2::splat(CELL * 0.5) - centre).abs() + Vec2::splat(CELL * 0.5);
                for &(kind, start, end, members) in &cells.cells[cell as usize] {
                    let r = reach.get(usize::from(kind)).copied().unwrap_or(f32::NAN);
                    if r.is_nan() || gap > r {
                        continue;
                    }
                    wanted.push((gap, far_corner.length(), cell, kind, start, end, members));
                }
            }
        }
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut builds = 0;
        let mut copies = 0u32;
        let mut deferred = false;
        for (gap, far_corner, cell, kind, start, end, member_hash) in wanted {
            let Some(Some(groups)) = grouped.get(usize::from(kind)) else { continue };
            let members = &cells.order[start as usize..end as usize];
            for (band, (near, far, band_parts)) in groups.iter().enumerate().take(TREE_BAND) {
                // An edge with another band beyond it is a hand-over: the copies near it go in both bands, this one
                // fading them out past its far edge, or in past its near edge (never both: a middle band fades in).
                // `SOMNIUM_TREE_FAR`: a tree renderer kind's impostor band (app.rs: from that distance, casting
                // nothing) is drawn as ever, fading in as the tree renderer's own tree goes out (tree_select.wgsl
                // `far_share`).
                // ponytail: told from a shadow band by its edge and by casting nothing; a flag on the band if a
                // kind's LOD distance ever equals the edge and its shadows are off.
                let drawn = tree_far > 0.0
                    && *near == tree_far
                    && hier(usize::from(kind))
                    && band_parts.iter().all(|p| !p.casts_shadow);
                let fade_out = *far > 0.0 && groups.iter().any(|(n, _, _)| n == far);
                let fade_in = drawn || (*near > 0.0 && groups.iter().any(|(_, f, _)| f == near));
                let lo = if fade_in { *near - HANDOVER } else { *near };
                let hi = if fade_out { *far + HANDOVER } else { *far };
                let fade = if fade_in { -*near } else if fade_out { *far } else { 0.0 };
                let whole = lo <= gap && (*far == 0.0 || far_corner < hi);
                let none = (*far > 0.0 && gap >= hi) || far_corner < lo;
                if none {
                    continue;
                }
                let inside = |i: &u32| {
                    let p = instances[*i as usize].position;
                    let d = Vec2::new(p.x, p.z).distance(centre);
                    d >= lo && (*far == 0.0 || d < hi)
                };
                // Which copies the band holds, folded into the signature: a copy crossing the edge rebuilds it.
                let mut sig = signature[kind as usize] ^ (band as u64).rotate_left(29);
                let mut count = 0u32;
                if whole {
                    // Every copy: the cell's member hash signs them (a forest to 900 m is too many to walk).
                    mix(&mut sig, member_hash as u32);
                    mix(&mut sig, (member_hash >> 32) as u32);
                    count = end - start;
                } else {
                    for i in members.iter().filter(|i| inside(i)) {
                        mix(&mut sig, *i);
                        count += 1;
                    }
                }
                if count == 0 {
                    continue;
                }
                let key = (terrain, cell, band_kind(kind, band));
                let live = self.live.get(&key).copied();
                let held = match live {
                    Some((old, _, n)) if old == sig => n,
                    // Over this frame's builds: an old batch draws on a frame longer, a new one waits for it.
                    Some((old, _, n)) if builds >= BUILDS_PER_FRAME => {
                        self.live.insert(key, (old, self.frame, n));
                        copies += n;
                        deferred = true;
                        continue;
                    }
                    None if builds >= BUILDS_PER_FRAME => {
                        deferred = true;
                        continue;
                    }
                    _ => {
                        builds += 1;
                        let placements: Vec<Mat4> = members
                            .iter()
                            .filter(|i| whole || inside(i))
                            .map(|&i| &instances[i as usize])
                            .filter(|inst| inst.scale > 0.0)
                            .flat_map(|inst| more(place(inst)))
                            .collect();
                        let n = placements.len() as u32;
                        let to = if hier(usize::from(kind)) && !drawn { &mut self.changes.shadow_set } else { &mut self.changes.set };
                        to.push((batch_id(terrain, cell, key.2), InstanceBatch { parts: band_parts.clone(), placements, fade }));
                        n
                    }
                };
                self.live.insert(key, (sig, self.frame, held));
                copies += held;
            }
        }
        if let Some(cells) = self.cells.get_mut(&terrain) {
            cells.steady = (!deferred).then_some((centre, all, copies));
        }
        copies
    }

    /// End the frame: every live batch not needed this frame (out of reach, a terrain gone or back on the
    /// per-instance path) is removed.
    pub(crate) fn end_frame(&mut self) {
        // Every terrain that had batches was here and changed nothing: none to remove, so none is walked.
        if self.steady.len() == self.cells.len() && self.seen.len() == self.cells.len() {
            return;
        }
        let frame = self.frame;
        let (remove, remove_trees) = (&mut self.changes.remove, &mut self.changes.remove_trees);
        let steady = &self.steady;
        self.live.retain(|&(terrain, cell, kind), &mut (_, last, _)| {
            let keep = last == frame || steady.contains(&terrain);
            if !keep {
                let to = if usize::from(kind >> 13) == TREE_BAND { &mut *remove_trees } else { &mut *remove };
                to.push(batch_id(terrain, cell, kind));
            }
            keep
        });
        let seen = &self.seen;
        self.cells.retain(|terrain, _| seen.contains(terrain));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(index_count: u32, is_leaf: bool) -> Piece {
        Piece { vertex_offset: index_count, index_offset: 0, index_count, material_id: 0, local: Mat4::IDENTITY, is_leaf }
    }

    fn distances(cull: f32, shadow: f32) -> KindDistances {
        KindDistances {
            impostor_sq: f32::INFINITY,
            cull_sq: cull * cull,
            shadow_sq: shadow * shadow,
            lod_sq: f32::INFINITY,
            legacy_lod: 0.0,
            legacy_impostor: 0.0,
        }
    }

    #[test]
    fn a_kind_draws_to_its_reach_and_casts_to_its_shadow_distance() {
        let parts = kind_parts(130, &[piece(300, false)], None, None, distances(60.0, 20.0));
        assert_eq!((parts[0].near, parts[0].far, parts[0].shadow_far, parts[0].casts_shadow), (0.0, 60.0, 20.0, true));
        let unlimited = KindDistances { cull_sq: f32::MAX, shadow_sq: f32::MAX, ..distances(0.0, 0.0) };
        let parts = kind_parts(130, &[piece(300, false)], None, None, unlimited);
        assert_eq!((parts[0].far, parts[0].shadow_far, parts[0].casts_shadow), (0.0, 0.0, true));
        let parts = kind_parts(130, &[piece(300, false)], None, None, distances(60.0, 0.0));
        assert!(!parts[0].casts_shadow, "a shadow distance of 0 casts nothing");
    }

    #[test]
    fn a_project_lod_mesh_takes_over_at_its_distance() {
        let d = KindDistances { lod_sq: 150.0 * 150.0, ..distances(400.0, 200.0) };
        let parts = kind_parts(140, &[piece(9000, false)], Some(&[piece(800, false)]), None, d);
        let bands: Vec<_> = parts.iter().map(|p| (p.index_count, p.near, p.far)).collect();
        assert_eq!(bands, [(9000, 0.0, 150.0), (800, 150.0, 400.0)]);
    }

    #[test]
    fn an_impostor_takes_over_from_the_lod_mesh() {
        let d = KindDistances { lod_sq: 50.0 * 50.0, impostor_sq: 200.0 * 200.0, ..distances(800.0, 100.0) };
        let (near, lod, imp) = ([piece(9000, false)], [piece(800, false)], [piece(4, false)]);
        let bands: Vec<(u32, f32, f32)> =
            kind_parts(140, &near, Some(&lod), Some(&imp), d).iter().map(|p| (p.index_count, p.near, p.far)).collect();
        assert_eq!(bands, vec![(9000, 0.0, 50.0), (800, 50.0, 200.0), (4, 200.0, 800.0)]);
        // An impostor past the draw distance never draws; the LOD mesh keeps the rest.
        let d = KindDistances { impostor_sq: 900.0 * 900.0, ..d };
        let bands: Vec<(u32, f32, f32)> =
            kind_parts(140, &near, Some(&lod), Some(&imp), d).iter().map(|p| (p.index_count, p.near, p.far)).collect();
        assert_eq!(bands, vec![(9000, 0.0, 50.0), (800, 50.0, 800.0)]);
    }

    #[test]
    fn legacy_trees_drop_leaves_then_keep_only_bark() {
        let d = KindDistances { legacy_lod: 45.0, legacy_impostor: 90.0, ..distances(300.0, 100.0) };
        let tree = [piece(5000, false), piece(20000, true), piece(2000, false)];
        let fars: Vec<f32> = kind_parts(5, &tree, None, None, d).iter().map(|p| p.far).collect();
        // Bark to the reach; leaves gone past lod_distance.
        assert_eq!(fars, [300.0, 45.0, 300.0]);
        // No leaf marked: the heaviest goes past lod_distance, all but the cheapest past impostor_distance.
        let plain = [piece(5000, false), piece(20000, false), piece(2000, false)];
        let fars: Vec<f32> = kind_parts(5, &plain, None, None, d).iter().map(|p| p.far).collect();
        assert_eq!(fars, [90.0, 45.0, 300.0]);
        // Project kinds (128 and up) keep every part.
        let fars: Vec<f32> = kind_parts(200, &plain, None, None, d).iter().map(|p| p.far).collect();
        assert_eq!(fars, [300.0; 3]);
    }

    #[test]
    fn a_batch_id_keeps_terrain_cell_and_kind_apart() {
        let fields = |id: u64| (id >> 56, (id >> 40) & 0xFFFF, (id >> 16) & 0xFF_FFFF, id & 0xFFFF);
        assert_eq!(fields(batch_id(7, 0xAB_CDEF, 200)), (0xF0, 7, 0xAB_CDEF, 200));
        assert_eq!(fields(batch_id(0x1_0007, 0, 0)), (0xF0, 7, 0, 0), "terrain bits never reach the namespace");
        assert_ne!(batch_id(1, 1, 0), batch_id(1, 0, 0));
        let top = (crate::foliage_palette::FOLIAGE_KINDS - 1) as u16;
        assert_eq!(fields(batch_id(7, 9, top)), (0xF0, 7, 9, u64::from(top)));
        assert_ne!(batch_id(1, 5, 44), batch_id(1, 5, 300), "a kind past a byte is not its low byte");
        assert_ne!(batch_id(1, 5, 44 + 256), batch_id(1, 6, 44), "nor does it spill into the cell");
    }

    /// Two kinds that share a low byte, painted on the same ground, are two batches, each with its own parts.
    #[test]
    fn kinds_past_a_byte_in_one_cell_are_their_own_batches() {
        let instances: Vec<PaintedFoliage> = (0..8)
            .map(|i| PaintedFoliage {
                kind: [44, 300][i % 2],
                position: glam::Vec3::new(i as f32, 0.0, 1.0),
                yaw: 0.0,
                tilt: 0.0,
                scale: 1.0,
            })
            .collect();
        let mut parts = vec![None; 301];
        parts[44] = Some(kind_parts(44, &[piece(30, false)], None, None, distances(100.0, 0.0)));
        parts[300] = Some(kind_parts(300, &[piece(60, false)], None, None, distances(100.0, 0.0)));
        let mut batches = FoliageBatches::default();
        batches.begin_frame();
        let copies = batches.terrain(3, 1, &instances, Mat4::IDENTITY, glam::Vec3::ZERO, &parts);
        batches.end_frame();
        assert_eq!(copies, 8);
        let mut set: Vec<(u64, u32, usize)> = batches
            .changes
            .set
            .iter()
            .map(|(id, b)| (id & 0xFFFF, b.parts[0].index_count, b.placements.len()))
            .collect();
        set.sort_unstable();
        assert_eq!(set, [(44, 30, 4), (300, 60, 4)]);
        // A kind past the parts it was given is not drawn, rather than read out of bounds.
        batches.begin_frame();
        batches.terrain(3, 2, &instances, Mat4::IDENTITY, glam::Vec3::ZERO, &parts[..45]);
        batches.end_frame();
        assert_eq!(batches.changes.set.iter().map(|(id, _)| id & 0xFFFF).collect::<Vec<_>>(), [44]);
    }

    fn field() -> Vec<PaintedFoliage> {
        (0..200)
            .map(|i| PaintedFoliage {
                kind: [130, 131][i % 2],
                position: glam::Vec3::new((i % 20) as f32 * 20.0, 0.0, (i / 20) as f32 * 20.0),
                yaw: 0.0,
                tilt: 0.0,
                scale: 1.0,
            })
            .collect()
    }

    fn parts_for(reach_a: f32, reach_b: f32) -> Vec<Option<Vec<BatchPart>>> {
        let mut parts = vec![None; 256];
        parts[130] = Some(kind_parts(130, &[piece(30, false)], None, None, distances(reach_a, 0.0)));
        parts[131] = Some(kind_parts(131, &[piece(60, false)], None, None, distances(reach_b, 0.0)));
        parts
    }

    #[test]
    fn cells_are_set_as_they_come_into_reach_and_removed_past_it() {
        let instances = field();
        let mut batches = FoliageBatches::default();
        let parts = parts_for(50.0, 150.0);
        batches.begin_frame();
        let copies = batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::new(0.0, 0.0, 0.0), &parts);
        batches.end_frame();
        let first = batches.changes.set.len();
        assert!(first > 0 && copies > 0);
        let wide = batches.changes.set.iter().filter(|(id, _)| id & 0xFFFF == 131).count();
        let short = batches.changes.set.iter().filter(|(id, _)| id & 0xFFFF == 130).count();
        assert!(wide > short, "the longer-reach kind is set over more cells");
        // The same frame again: nothing to send.
        batches.begin_frame();
        batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::ZERO, &parts);
        batches.end_frame();
        assert!(batches.changes.set.is_empty() && batches.changes.remove.is_empty());
        // Far away: everything removed.
        batches.begin_frame();
        batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::new(5000.0, 0.0, 5000.0), &parts);
        batches.end_frame();
        assert_eq!(batches.changes.remove.len(), first);
        // A repaint (new revision) rebuilds what is in reach; a terrain no longer seen is removed.
        batches.begin_frame();
        batches.terrain(1, 2, &instances, Mat4::IDENTITY, glam::Vec3::ZERO, &parts);
        batches.end_frame();
        assert_eq!(batches.changes.set.len(), first);
        batches.begin_frame();
        batches.end_frame();
        assert_eq!(batches.changes.remove.len(), first);
    }

    #[test]
    fn a_frame_that_changes_nothing_keeps_every_batch_without_walking_them() {
        let instances = field();
        let parts = parts_for(50.0, 50.0);
        let mut batches = FoliageBatches::default();
        batches.begin_frame();
        let first = batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::ZERO, &parts);
        batches.end_frame();
        let live = batches.live.len();
        assert!(first > 0 && live > 0);
        // The same snapped camera: the steady path, the same copies, every batch kept, nothing set or removed.
        batches.begin_frame();
        let again = batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::new(3.0, 0.0, -2.0), &parts);
        assert_eq!(batches.steady, vec![1]);
        // A caller with the same lists need not have them read; another place, another number of copies or another edit does.
        let eye = glam::Vec3::new(3.0, 0.0, -2.0);
        assert_eq!(batches.hold(1, 2, instances.len(), Mat4::IDENTITY, eye), None);
        assert_eq!(batches.hold(1, 1, instances.len() + 1, Mat4::IDENTITY, eye), None);
        assert_eq!(batches.hold(1, 1, instances.len(), Mat4::from_translation(eye), eye), None);
        assert_eq!(batches.hold(1, 1, instances.len(), Mat4::IDENTITY, eye * 20.0), None);
        batches.end_frame();
        batches.begin_frame();
        assert_eq!(batches.hold(1, 1, instances.len(), Mat4::IDENTITY, eye), Some(first));
        batches.end_frame();
        assert!(batches.changes.set.is_empty() && batches.changes.remove.is_empty());
        batches.begin_frame();
        batches.terrain(1, 1, &instances, Mat4::IDENTITY, eye, &parts);
        batches.end_frame();
        assert_eq!(again, first);
        assert_eq!(batches.live.len(), live);
        assert!(batches.changes.set.is_empty() && batches.changes.remove.is_empty());
        // A step past the snap: walked again.
        batches.begin_frame();
        batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::new(40.0, 0.0, 0.0), &parts);
        assert!(batches.steady.is_empty());
        batches.end_frame();
    }

    /// What a frame asked, comparable: sorted (id, placements) of `set` and `shadow_set`, and the removals.
    type Asked = (Vec<(u64, usize)>, Vec<(u64, usize)>, Vec<u64>, Vec<(u64, u16, usize)>, Vec<u64>);
    fn asked(c: &Changes) -> Asked {
        let sorted = |mut v: Vec<(u64, usize)>| {
            v.sort_unstable();
            v
        };
        let mut remove = c.remove.clone();
        remove.sort_unstable();
        let mut trees: Vec<_> = c.trees.iter().map(|(id, kind, p)| (*id, *kind, p.len())).collect();
        trees.sort_unstable();
        (
            sorted(c.set.iter().map(|(id, b)| (*id, b.placements.len())).collect()),
            sorted(c.shadow_set.iter().map(|(id, b)| (*id, b.placements.len())).collect()),
            remove,
            trees,
            c.remove_trees.clone(),
        )
    }

    fn walk(b: &mut FoliageBatches, instances: &[PaintedFoliage], parts: &[Option<Vec<BatchPart>>], at: f32) -> Asked {
        let batches = b;
        batches.begin_frame();
        batches.terrain(1, 1, instances, Mat4::IDENTITY, glam::Vec3::new(at, 0.0, 0.0), parts);
        batches.end_frame();
        asked(&batches.changes)
    }

    #[test]
    fn no_hier_kind_asks_what_it_always_did() {
        let instances = field();
        let parts = parts_for(50.0, 150.0);
        let (mut off, mut on) = (FoliageBatches::default(), FoliageBatches { hier: vec![false; 256], ..Default::default() });
        for at in [0.0, 40.0, 200.0, 5000.0] {
            let a = walk(&mut off, &instances, &parts, at);
            assert_eq!(a, walk(&mut on, &instances, &parts, at));
            assert!(a.1.is_empty() && a.3.is_empty() && a.4.is_empty());
        }
    }

    #[test]
    fn a_hier_kind_is_one_tree_cell_per_occupied_cell_whatever_the_camera() {
        let instances = field();
        // Kind 131 drawn by the tree renderer: its batches cut to a 30 m shadow distance (as the app does).
        let mut parts = parts_for(50.0, 150.0);
        parts[131] = Some(kind_parts(131, &[piece(60, false)], None, None, distances(30.0, 30.0)));
        let mut hier = vec![false; 256];
        hier[131] = true;
        let mut batches = FoliageBatches { hier, ..Default::default() };
        let (set, shadow, _, trees, _) = walk(&mut batches, &instances, &parts, 0.0);
        let mut occupied = std::collections::HashMap::<(i32, i32), usize>::new();
        for i in instances.iter().filter(|i| i.kind == 131) {
            *occupied.entry(((i.position.x / CELL) as i32, (i.position.z / CELL) as i32)).or_default() += 1;
        }
        assert_eq!(trees.len(), occupied.len(), "one tree cell per occupied cell");
        assert_eq!(trees.iter().map(|t| t.2).sum::<usize>(), 100, "every member, near or far");
        assert!(trees.iter().all(|t| t.1 == 131 && (t.0 & 0xFFFF) >> 13 == TREE_BAND as u64));
        assert!(set.iter().all(|(id, _)| id & 0x1FFF == 130), "nothing of the hier kind in `set`");
        assert!(!shadow.is_empty() && shadow.iter().all(|(id, _)| id & 0x1FFF == 131));
        // A camera move (past the snap, so the cells are walked again) sets no tree cell; one far off removes none.
        for at in [40.0, 200.0, 5000.0] {
            let (_, _, _, trees, remove_trees) = walk(&mut batches, &instances, &parts, at);
            assert!(trees.is_empty() && remove_trees.is_empty(), "at {at}");
        }
        // The terrain gone: its tree cells go.
        batches.begin_frame();
        batches.end_frame();
        assert_eq!(batches.changes.remove_trees.len(), occupied.len());
    }

    #[test]
    fn a_kind_turning_hier_loses_its_ordinary_batches() {
        let instances = field();
        let parts = parts_for(50.0, 150.0);
        let mut batches = FoliageBatches::default();
        let (before, ..) = walk(&mut batches, &instances, &parts, 0.0);
        let ordinary: Vec<u64> = before.iter().map(|b| b.0).filter(|id| id & 0x1FFF == 131).collect();
        assert!(!ordinary.is_empty());
        // Its model loaded: kind 131 turns hier, with no shadow distance (no batches at all).
        let mut parts = parts;
        parts[131] = Some(Vec::new());
        batches.hier = vec![false; 256];
        batches.hier[131] = true;
        let (set, shadow, mut remove, trees, _) = walk(&mut batches, &instances, &parts, 0.0);
        remove.retain(|id| id & 0x1FFF == 131);
        assert_eq!(remove, { let mut o = ordinary; o.sort_unstable(); o });
        assert!(set.is_empty() && shadow.is_empty() && !trees.is_empty());
    }

    #[test]
    fn a_small_step_changes_nothing_and_copies_near_a_lod_edge_draw_in_both_bands() {
        let instances = field();
        let mut batches = FoliageBatches::default();
        let parts = parts_for(50.0, 50.0);
        batches.begin_frame();
        batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::ZERO, &parts);
        batches.end_frame();
        // 6 m on: the camera snaps to the same place, so no batch is set or removed.
        batches.begin_frame();
        batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::new(6.0, 0.0, 0.0), &parts);
        batches.end_frame();
        assert!(batches.changes.set.is_empty() && batches.changes.remove.is_empty());
        // A near mesh to 150 m and a LOD mesh from it to 400: every copy in reach is in one band's batch, and in both
        // within HANDOVER of 150 m, where the near batch fades out and the far one in.
        let d = KindDistances { lod_sq: 150.0 * 150.0, ..distances(400.0, 0.0) };
        let mut parts = vec![None; 256];
        parts[130] = Some(kind_parts(130, &[piece(9000, false)], Some(&[piece(800, false)]), None, d));
        let mut batches = FoliageBatches::default();
        batches.begin_frame();
        let copies = batches.terrain(1, 1, &instances, Mat4::IDENTITY, glam::Vec3::ZERO, &parts);
        batches.end_frame();
        let in_reach = instances.iter().filter(|i| i.kind == 130 && Vec2::new(i.position.x, i.position.z).length() < 400.0).count();
        let near: usize = batches.changes.set.iter().filter(|(id, _)| (id & 0xFFFF) >> 13 == 0).map(|(_, b)| b.placements.len()).sum();
        let far: usize = batches.changes.set.iter().filter(|(id, _)| (id & 0xFFFF) >> 13 == 1).map(|(_, b)| b.placements.len()).sum();
        let both = instances
            .iter()
            .filter(|i| i.kind == 130 && (Vec2::new(i.position.x, i.position.z).length() - 150.0).abs() < HANDOVER)
            .count();
        assert_eq!(copies as usize, near + far);
        assert!(near + far >= in_reach && near + far <= in_reach + both, "{near} + {far} vs {in_reach} (+{both})");
        assert!(near > 0 && far > 0, "{near} near, {far} far");
        assert!(batches.changes.set.iter().all(|(id, b)| {
            let fade = if (id & 0xFFFF) >> 13 == 0 { 150.0 } else { -150.0 };
            b.fade == fade
        }));
        assert!(batches.changes.set.iter().all(|(id, b)| {
            let mesh = if (id & 0xFFFF) >> 13 == 0 { 9000 } else { 800 };
            b.parts.iter().all(|p| p.index_count == mesh && p.near == 0.0 && p.far == 0.0)
        }));
    }
}
