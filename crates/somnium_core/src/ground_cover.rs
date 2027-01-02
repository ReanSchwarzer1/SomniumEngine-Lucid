//! Procedural near-camera ground cover (Rimeborn's WS1-13): grass, flowers and the like generated per 16 m cell
//! around where the view looks (WS1-19: an isometric camera stands 60 m behind its focus) from a project foliage kind's `ground_cover` rules and the terrain's splat layer, never stored.
//!
//! A painted sidecar holds at most a million instances per terrain, which over a 16 km² tile is one per 16 m². Ground
//! cover only matters near the camera, so it is made there: each cell's instances come from a hash of the terrain's
//! seed key, the kind and the cell, so they are the same every time the cell comes back. The seed key is the
//! terrain's id, except for a streamed tile, whose renderer slot changes from visit to visit: its key is its place in
//! the world ([`streamed_seed_key`]), so a tile grows the same grass whichever slot it comes back in. A kind gets a candidate per
//! `1 / density` m², kept with the probability of its layer's weight (none below `min_layer_weight`) and only on ground
//! no steeper than `max_slope_deg` (the kind's brush rules). Cells beyond the radius are dropped; a terrain edit
//! regenerates. A project without `ground_cover` kinds generates nothing. With `align_to_ground` each instance is
//! tilted to the slope under it, so a patch neither floats nor sinks on a hillside.
//!
//! First person (Sunscar, 30 Oct 2026: "grass needs to be much much more denser"): a cell is generated once, on
//! the calling thread under a per-frame candidate and time budget, and drawn as one instance batch per terrain, kind and cell
//! whose copies are one instanced draw per part ([`CoverBatches`]). Each copy carries a rank; past [`BAND_NEAR`] a
//! copy at distance d draws while its rank is below `BAND_NEAR / d` (half the copies per doubling), widened to hold
//! the ground they cover (AMD's mesh-shader grass drops blades and widens the rest the same way). Measured per copy,
//! not per cell: per-cell steps striped a meadow along the cell columns. A cell is rebuilt each half-octave of its
//! distance, at most [`SLOTS_SET_PER_FRAME`] copies a frame, nearest first. `SOMNIUM_COVER_DENSITY` scales every
//! kind's density.

use std::collections::HashMap;

use glam::{Mat4, Quat, Vec3};
use somnium_renderer::instance_batch::{BatchPart, InstanceBatch};
use somnium_renderer::terrain::{TerrainData, SWARD_WATER_DEPTH_M};
use somnium_renderer::terrain::foliage_paint::PaintedFoliage;

use crate::foliage_palette::ProjectEntry;

/// Cell edge, metres.
pub const CELL: f32 = 16.0;
/// Most candidates generated in one frame, over every cell made then (the rest come next frame); at least one cell.
const CANDIDATES_PER_FRAME: f32 = 16_000.0;
/// Most time one terrain's generation takes in a frame, on the calling thread; at least one cell. Worker threads were
/// starved by the engine's own while tiles installed, and the frame waited on them: 20-500 ms for 4-17 cells (5 Nov).
const GENERATE_MS_PER_FRAME: f32 = 2.0;
/// Most time one terrain's plan spends reading cells' layers ([`Ground::layer_mask`]) in a frame, nearest first; the
/// rest are read by the next frames' plans. A tile's first plan reads a thousand cells or more.
const LAYER_READ_MS_PER_FRAME: f32 = 2.0;
/// Most candidates of one cell tried in one go: a denser cell is made a slice a frame (7 Nov 2026: one lawn cell,
/// 14,000 candidates, took 20-58 ms of a frame, past the generation time it could not stop inside).
const CANDIDATES_PER_SLICE: u64 = 2048;
/// Most copies of parts (slots) set in batches in one frame, nearest cells first (the rest wait a frame): a tile
/// streaming in beside the player once set 100,000+ in one frame (40 MB of slots, a 350 ms frame).
const SLOTS_SET_PER_FRAME: i64 = 48_000;
/// Inside this distance every copy draws; past it each doubling keeps half ([`keep_at`]). 24 m (was 12): the developer,
/// 6 Nov, "even grass is too aggressive ... in immediate view they should appear real"; at 12 m a meadow 30 m off kept
/// 40% of its blades. Copies cost the visibility pass (1.5 ms of a 25 ms frame), not shading.
pub const BAND_NEAR: f32 = 24.0;
/// Metres over which a band hands over to the next, dithered copy by copy (`visibility.wgsl` FADE_WIDTH, the instance
/// fade word, as trees' LODs hand over): a band fades out over the last of these inside its `radius`, and a far band
/// fades in over the first of these past its [`GroundCoverRules::inner`] radius. A near band and the far band after it
/// meet without gap or double when the far one's `inner` is the near one's `radius` less this (Sunscar, 7 Nov 2026).
/// Before, the near band sank its copies into the ground over the last fifth of its radius and the far one rose over
/// 12 m: cards squashed to half height read as a band of stubble at 30-45 m (foliage-render).
pub const HANDOVER: f32 = 8.0;
/// The far band's hand-over, kept under its old name.
pub const INNER_FADE: f32 = HANDOVER;
/// The widest a thinned copy is drawn, against its own width.
pub(crate) const MOST_WIDEN: f32 = 2.5;

/// What ground cover reads of a terrain: its edit revision, size, heights and splat. A renderer terrain is one; the
/// tests' plain ground is another, so cover can be checked without a GPU.
pub(crate) trait Ground {
    /// Bumped by every edit (and every adopted tile): cover made before it is made again.
    fn edit_revision(&self) -> u64;
    /// Metres along X and Z.
    fn world_size(&self) -> [f32; 2];
    /// Metres between neighbouring heights.
    fn cell_size(&self) -> f32;
    /// Height at a terrain-local point, metres.
    fn world_height_at(&self, x: f32, z: f32) -> f32;
    /// The height a plant stands at: `SOMNIUM_COVER_ON_MESH=1` takes the drawn ground's on a terrain.
    fn standing_height(&self, x: f32, z: f32) -> f32 {
        self.world_height_at(x, z)
    }
    /// `layer`'s splat weight at a terrain-local point, `0..=1`.
    fn layer_weight(&self, x: f32, z: f32, layer: u8) -> f32;
    /// The water's depth over the ground at a terrain-local point, metres; 0 where it is dry. A tile reads its water
    /// map ([`TerrainData::water_depth_at`]); a tile without one, and the tests' plain grounds, are dry.
    fn water_depth(&self, _x: f32, _z: f32) -> f32 {
        0.0
    }
    /// The layers with any weight in the square `size` metres across from (`x0`, `z0`), terrain-local: bit `l` for
    /// layer `l`. Sampled on a metre grid here (as [`generate`]'s presence test); a terrain with its splat at hand reads
    /// the texels instead.
    fn layer_mask(&self, x0: f32, z0: f32, size: f32) -> u32 {
        let [wx, wz] = self.world_size();
        let steps = size.ceil().max(1.0) as i32;
        let mut mask = 0u32;
        for j in 0..=steps {
            for i in 0..=steps {
                let x = (x0 + size * i as f32 / steps as f32).clamp(0.0, wx);
                let z = (z0 + size * j as f32 / steps as f32).clamp(0.0, wz);
                for layer in 0..32u8 {
                    if mask & (1 << layer) == 0 && self.layer_weight(x, z, layer) > 0.0 {
                        mask |= 1 << layer;
                    }
                }
            }
        }
        mask
    }
}

impl Ground for TerrainData {
    fn edit_revision(&self) -> u64 {
        self.edit_revision
    }

    fn world_size(&self) -> [f32; 2] {
        self.desc.world_size()
    }

    fn cell_size(&self) -> f32 {
        self.desc.cell_size
    }

    fn world_height_at(&self, x: f32, z: f32) -> f32 {
        TerrainData::world_height_at(self, x, z)
    }

    fn standing_height(&self, x: f32, z: f32) -> f32 {
        // left-wild, 26 Dec 2026: on Sunscar's tiles 3 % of the cells hold a plant more than 20 cm off the ground.
        static ON_MESH: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("SOMNIUM_COVER_ON_MESH").as_deref() == Ok("1"));
        if *ON_MESH { self.drawn_height_at(x, z) } else { TerrainData::world_height_at(self, x, z) }
    }

    fn layer_weight(&self, x: f32, z: f32, layer: u8) -> f32 {
        // Nothing grows over a hole (`TerrainData::set_holes`).
        if self.is_hole_at(x, z) { 0.0 } else { TerrainData::layer_weight_at(self, x, z, layer) }
    }

    fn water_depth(&self, x: f32, z: f32) -> f32 {
        self.water_depth_at(x, z)
    }

    fn layer_mask(&self, x0: f32, z0: f32, size: f32) -> u32 {
        // The texels under the square, as layer_weight_at reads them (nearest texel), each layer's bit where it has any
        // weight: exact, and a few thousand byte reads a cell.
        let sm = &self.splatmap;
        let [wx, wz] = self.desc.world_size();
        if wx <= 0.0 || wz <= 0.0 || sm.width == 0 || sm.height == 0 {
            return 0;
        }
        let texel = |v: f32, world: f32, n: u32| (((v / world).clamp(0.0, 1.0) * n as f32) as u32).min(n - 1);
        let (tx0, tx1) = (texel(x0, wx, sm.width), texel(x0 + size, wx, sm.width));
        let (tz0, tz1) = (texel(z0, wz, sm.height), texel(z0 + size, wz, sm.height));
        let mut mask = 0u32;
        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                if let Some(t) = sm.data.get((tz * sm.width + tx) as usize) {
                    for (layer, &w) in t.iter().enumerate().take(32) {
                        if w > 0 {
                            mask |= 1 << layer;
                        }
                    }
                }
            }
        }
        mask
    }
}

/// A streamed tile's seed key: its place in the world (`translation`'s x and z, to the metre), hashed. The tile's
/// renderer slot changes from visit to visit, its place does not.
#[must_use]
pub(crate) fn streamed_seed_key(translation: Vec3) -> u64 {
    let (x, z) = (translation.x.round() as i64 as u64, translation.z.round() as i64 as u64);
    mix(mix(x) ^ z.rotate_left(32))
}

#[derive(Default)]
struct TerrainCover {
    /// Unique per remake of this terrain's cover: its batches are rebuilt when it changes.
    epoch: u64,
    revision: u64,
    /// The seed key the cells were made with.
    seed: u64,
    /// The area cover grows in (`TerrainStreaming::own_area`), if not the whole terrain.
    area: Option<glam::Vec4>,
    /// Where the cover last grew round (terrain-local): its copies thin with their distance from here.
    focus: Vec3,
    cells: HashMap<(u16, i32, i32), Vec<Cover>>,
    /// Every live cell's instances, rebuilt when asked after the set of cells changed (the per-instance path).
    flat: Vec<Cover>,
    flat_stale: bool,
    /// The ground layers each cell holds ([`Ground::layer_mask`]), read once: a kind is planned only where its layer
    /// lies, so a tile of meadow, wood and rock plans a fraction of every kind x cell (6 Nov 2026: with 179-600 kinds
    /// the plan alone took 20-27 ms a frame and the frame made one cell).
    layers: HashMap<(i32, i32), u32>,
    /// The (kind, cell) jobs still to make, nearest first, kept while the view stays in one cell and the kinds are the
    /// same; `plan_at` is how far the frames have worked through it.
    plan: Vec<(f32, usize, i32, i32)>,
    plan_at: usize,
    plan_key: Option<(i32, i32, u64)>,
    /// The last plan left cells' layers unread (over [`LAYER_READ_MS_PER_FRAME`]): the next frame plans again.
    plan_partial: bool,
    /// Plans made, for the slow-frame line and the tests.
    plans: u64,
    /// The dense cell being made a slice at a time: its key, its next candidate and its copies so far.
    building: Option<((u16, i32, i32), u64, Vec<Cover>)>,
    /// How often the set of cells has changed.
    changes: u64,
    /// The palette (its place and length: it is read once) and ground set of the last plan.
    planned_for: (usize, usize, String),
}

/// One generated instance: where it stands (its yaw and tilt as a painted one's) and its whole rotation.
#[derive(Clone, Copy)]
pub struct Cover {
    /// The instance, terrain-local.
    pub instance: PaintedFoliage,
    /// `Ry(yaw) * Rx(tilt)`, turned onto the ground's normal for `align_to_ground` kinds.
    pub rotation: Quat,
    /// Uniform in `0..1`, hashed: a copy draws in distance band `b` while `rank < 2^-b`.
    pub rank: f32,
}

/// Generated ground cover, per terrain.
#[derive(Default)]
pub struct GroundCover {
    terrains: HashMap<u32, TerrainCover>,
}

impl GroundCover {
    /// Bring `terrain`'s cover up to date round `camera` (terrain-local: where the view looks, on the ground), its
    /// instances hashed from the terrain's id ([`Self::update_seeded`] with the id as the seed key).
    pub(crate) fn update(
        &mut self,
        terrain_id: u32,
        terrain: &impl Ground,
        palette: &std::collections::BTreeMap<u16, ProjectEntry>,
        camera: Vec3,
        area: Option<glam::Vec4>,
    ) {
        self.update_seeded(terrain_id, u64::from(terrain_id), terrain, palette, camera, area, glam::Vec2::ZERO, "");
    }

    /// As [`Self::update`], with the instances hashed from `seed_key` rather than the terrain's id: a streamed tile's
    /// [`streamed_seed_key`], so it grows the same cover in whichever renderer slot it comes back. The cover is still
    /// kept by `terrain_id`, and made again when the key changes.
    pub(crate) fn update_seeded(
        &mut self,
        terrain_id: u32,
        seed_key: u64,
        terrain: &impl Ground,
        palette: &std::collections::BTreeMap<u16, ProjectEntry>,
        camera: Vec3,
        area: Option<glam::Vec4>,
        origin: glam::Vec2,
        layer_set: &str,
    ) {
        // All made round this cell, and nothing it is made from has changed: no kind is asked.
        if let Some(cover) = self.terrains.get_mut(&terrain_id) {
            let here = ((camera.x / CELL).floor() as i32, (camera.z / CELL).floor() as i32);
            if cover.epoch != 0
                && (cover.revision, cover.seed, cover.area) == (terrain.edit_revision(), seed_key, area)
                && cover.plan_key.is_some_and(|(x, z, _)| (x, z) == here)
                && !cover.plan_partial
                && cover.plan_at == cover.plan.len()
                && cover.building.is_none()
                && (cover.planned_for.0, cover.planned_for.1) == (std::ptr::from_ref(palette) as usize, palette.len())
                && cover.planned_for.2 == layer_set
            {
                cover.focus = camera;
                return;
            }
        }
        let scale = density_scale();
        // Only the kinds this terrain's layer set grows (`GroundCoverRules::layer_sets`; unset grows everywhere).
        let kinds: Vec<(u16, &ProjectEntry, f32, f32, f32)> = palette
            .iter()
            .filter_map(|(kind, entry)| {
                entry
                    .ground_cover
                    .as_ref()
                    .filter(|g| g.grows_on(layer_set))
                    .map(|g| (*kind, entry, g.density * scale, g.radius, g.inner))
            })
            .collect();
        if kinds.is_empty() {
            self.terrains.remove(&terrain_id);
            return;
        }
        let started = std::time::Instant::now();
        let cover = self.terrains.entry(terrain_id).or_default();
        let revision = terrain.edit_revision();
        let reset = cover.revision != revision || cover.area != area || cover.seed != seed_key || cover.epoch == 0;
        let why = (cover.revision != revision, cover.area != area, cover.seed != seed_key);
        if reset {
            static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let epoch = EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            *cover = TerrainCover { epoch, revision, seed: seed_key, area, ..TerrainCover::default() };
        }
        cover.focus = camera;
        // Only cells on this terrain's own ground: a tile the player is not on grows nothing round him. Every loaded
        // tile once kept thousands of empty cells round the eye (Sunscar, 30 Oct 2026: 40-100 ms a frame).
        let [wx, wz] = terrain.world_size();
        let own = area.unwrap_or(glam::Vec4::new(0.0, 0.0, wx, wz));
        let (lo_x, lo_z) = ((own.x / CELL).floor() as i32, (own.y / CELL).floor() as i32);
        let (hi_x, hi_z) = (((own.z / CELL).ceil() as i32) - 1, ((own.w / CELL).ceil() as i32) - 1);
        // The plan: every kind's wanted cells where its layer lies, nearest first, made when the view enters another
        // cell (or the kinds or the cover change) and worked through over the frames. Cells past their kind's reach are
        // dropped only then: dropped every frame, the rim's cells left one by one as the view walked, and each drop
        // planned again (7 Nov 2026: a 20-40 ms plan every few frames, with 456 kinds).
        let (ox, oz) = ((camera.x / CELL).floor() as i32, (camera.z / CELL).floor() as i32);
        let kinds_key = kinds.iter().fold(kinds.len() as u64, |h, k| mix(h ^ u64::from(k.0)));
        let key = Some((ox, oz, kinds_key));
        let replan = reset || cover.plan_key != key || cover.plan_partial;
        let mut changed = false;
        if replan {
            // One pass drops every kind's cells past its radius (a pass per kind was kinds x cells, per terrain).
            let band_of: HashMap<u16, (f32, f32)> =
                kinds.iter().map(|&(kind, _, _, radius, inner)| (kind, (inner, radius))).collect();
            let before = cover.cells.len();
            cover.cells.retain(|&(k, cx, cz), _| {
                band_of.get(&k).is_some_and(|&(inner, r)| {
                    let d = cell_distance(cx, cz, camera);
                    d <= r + CELL && !inside_inner(d, inner)
                })
            });
            changed = cover.cells.len() != before;
            // Kinds by their layer, farthest-reaching first: a cell walks only the kinds of the layers under it and
            // stops at the first that does not reach it. A kind at a time over its whole square was a map lookup per
            // kind and cell (7 Nov 2026: 456 kinds, some 110,000 lookups a plan).
            let mut by_layer: Vec<Vec<usize>> = vec![Vec::new(); 32];
            for (index, k) in kinds.iter().enumerate() {
                by_layer[usize::from(k.1.brush.layer.min(31))].push(index);
            }
            for list in &mut by_layer {
                list.sort_by(|&a, &b| kinds[b].3.total_cmp(&kinds[a].3));
            }
            let far = kinds.iter().fold(0.0f32, |m, k| m.max(k.3));
            let reach = (far / CELL).ceil() as i32 + 1;
            let mut near: Vec<(f32, i32, i32)> = Vec::new();
            for cz in (oz - reach).max(lo_z)..=(oz + reach).min(hi_z) {
                for cx in (ox - reach).max(lo_x)..=(ox + reach).min(hi_x) {
                    let d = cell_distance(cx, cz, camera);
                    if d <= far {
                        near.push((d, cx, cz));
                    }
                }
            }
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            // A cell's layers are read once, nearest first, a few milliseconds' worth a frame.
            let reading = std::time::Instant::now();
            let mut partial = false;
            let mut plan: Vec<(f32, usize, i32, i32)> = Vec::new();
            for (d, cx, cz) in near {
                let mask = match cover.layers.get(&(cx, cz)) {
                    Some(&mask) => mask,
                    None if reading.elapsed().as_secs_f32() * 1000.0 > LAYER_READ_MS_PER_FRAME => {
                        partial = true;
                        continue;
                    }
                    None => {
                        let mask = terrain.layer_mask(cx as f32 * CELL, cz as f32 * CELL, CELL);
                        cover.layers.insert((cx, cz), mask);
                        mask
                    }
                };
                let mut bits = mask;
                while bits != 0 {
                    let layer = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    for &index in &by_layer[layer] {
                        let (kind, _, _, radius, inner) = kinds[index];
                        if d > radius {
                            break;
                        }
                        if !inside_inner(d, inner) && !cover.cells.contains_key(&(kind, cx, cz)) {
                            plan.push((d, index, cx, cz));
                        }
                    }
                }
            }
            cover.plan = plan;
            cover.plan_at = 0;
            cover.plan_key = key;
            cover.planned_for = (std::ptr::from_ref(palette) as usize, palette.len(), layer_set.to_owned());
            cover.plan_partial = partial;
            cover.plans += 1;
        }
        let mut budget = CANDIDATES_PER_FRAME;
        let mut take = 0;
        for &(_, index, _, _) in &cover.plan[cover.plan_at..] {
            if take > 0 && budget <= 0.0 {
                break;
            }
            budget -= kinds[index].2 * CELL * CELL;
            take += 1;
        }
        let wanted_len = cover.plan.len() - cover.plan_at;
        let planned = started.elapsed();
        // Nearest first, on this thread, until the frame's generation time is spent (the rest come next frame). The
        // clock starts after planning: counted from before it, a slow plan left time for one cell a frame.
        let generating = std::time::Instant::now();
        let mut made: Vec<((u16, i32, i32), Vec<Cover>)> = Vec::new();
        let mut done = 0;
        for &(_, i, cx, cz) in &cover.plan[cover.plan_at..cover.plan_at + take] {
            if !made.is_empty() && generating.elapsed().as_secs_f32() * 1000.0 > GENERATE_MS_PER_FRAME {
                break;
            }
            let (kind, entry, density, radius, inner) = kinds[i];
            let key = (kind, cx, cz);
            // The plan is kept while the view walks its cell: a job the view has since left behind is not made.
            let d = cell_distance(cx, cz, camera);
            if d > radius + CELL || inside_inner(d, inner) || cover.cells.contains_key(&key) {
                done += 1;
                continue;
            }
            // A slice of the cell's candidates at a time: a dense cell carries on next frame where this one stopped.
            let (from, mut copies) = match cover.building.take() {
                Some((k, next, copies)) if k == key => (next, copies),
                _ => (0, Vec::new()),
            };
            let next = generate_into(
                &mut copies,
                seed_key,
                terrain,
                kind,
                entry,
                density,
                (cx, cz),
                area,
                origin,
                from..from.saturating_add(CANDIDATES_PER_SLICE),
            );
            if let Some(next) = next {
                cover.building = Some((key, next, copies));
                break;
            }
            done += 1;
            made.push((key, copies));
        }
        cover.plan_at += done;
        changed |= !made.is_empty();
        let copies: usize = made.iter().map(|(_, c)| c.len()).sum();
        let made_cells = made.len();
        cover.cells.extend(made);
        if changed {
            cover.flat_stale = true;
            cover.changes += 1;
        }
        // A slow frame says where it went (the tile-arrival stalls, 31 Oct - 5 Nov).
        let total = started.elapsed();
        if total.as_secs_f32() > 0.02 {
            tracing::warn!(
                terrain_id,
                reset,
                revision_changed = why.0,
                area_changed = why.1,
                seed_changed = why.2,
                kinds = kinds.len(),
                wanted = wanted_len,
                replan,
                partial = cover.plan_partial,
                plans = cover.plans,
                jobs = take,
                made_cells,
                copies,
                cells = cover.cells.len(),
                plan_ms = planned.as_secs_f32() * 1000.0,
                total_ms = total.as_secs_f32() * 1000.0,
                "slow cover generation"
            );
        }
    }

    /// `terrain`'s generated instances (terrain-local), as painted ones are.
    #[must_use]
    pub fn instances(&mut self, terrain_id: u32) -> &[Cover] {
        let Some(cover) = self.terrains.get_mut(&terrain_id) else { return &[] };
        if cover.flat_stale {
            cover.flat.clear();
            for cell in cover.cells.values() {
                cover.flat.extend_from_slice(cell);
            }
            cover.flat_stale = false;
        }
        cover.flat.as_slice()
    }

    /// `terrain_id`'s cells, each with its kind and place: what the editor's click looks through (`app_editing.rs`).
    pub(crate) fn cells(&self, terrain_id: u32) -> impl Iterator<Item = ((u16, i32, i32), &[Cover])> {
        self.terrains.get(&terrain_id).into_iter().flat_map(|t| t.cells.iter().map(|(&key, cell)| (key, cell.as_slice())))
    }

    /// Where `terrain_id`'s cover last grew round (terrain-local): its copies thin with their distance from here.
    #[must_use]
    pub(crate) fn focus(&self, terrain_id: u32) -> Option<Vec3> {
        self.terrains.get(&terrain_id).map(|t| t.focus)
    }

    /// Forget a terrain (or every terrain, on a scene change).
    pub fn clear(&mut self) {
        self.terrains.clear();
    }
}

/// Whether cover that grows out to `radius` round `focus` has any cell on ground `own` (min x, min z, max x, max z, all
/// terrain-local). A cell may stand out over the ground's edge by its own size.
pub(crate) fn reaches(own: glam::Vec4, focus: Vec3, radius: f32) -> bool {
    let dx = (own.x - focus.x).max(focus.x - own.z).max(0.0);
    let dz = (own.y - focus.z).max(focus.z - own.w).max(0.0);
    dx.hypot(dz) <= radius + HANDOVER + 2.0 * CELL
}

/// Horizontal distance from `camera` to the nearest point of a cell.
fn cell_distance(cx: i32, cz: i32, camera: Vec3) -> f32 {
    let (x0, z0) = (cx as f32 * CELL, cz as f32 * CELL);
    let dx = (x0 - camera.x).max(camera.x - (x0 + CELL)).max(0.0);
    let dz = (z0 - camera.z).max(camera.z - (z0 + CELL)).max(0.0);
    dx.hypot(dz)
}

/// A small counter hash (splitmix64), so a cell's instances never depend on what was generated before it.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn unit(h: u64) -> f32 {
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// A cell's seed, from the terrain's seed key, the kind and the cell. A key below 2^24 (every renderer terrain id)
/// with a kind under 256 hashes exactly as the id and byte kind always did. A wider kind's high bits would overlap
/// the key's at bit 40 (key t with kind k + 256 would grow key t ^ 1's kind k), so it is mixed in once more; and the
/// bits of a larger key (a streamed tile's place) that the shift drops are mixed in after, so no two places share a
/// seed for want of them.
fn cell_seed(seed_key: u64, kind: u16, cx: i32, cz: i32) -> u64 {
    let seed = mix(seed_key << 40 ^ u64::from(kind) << 32 ^ (cx as u32 as u64) << 16 ^ (cz as u32 as u64));
    let seed = if kind > 255 { mix(seed ^ u64::from(kind)) } else { seed };
    match seed_key >> 24 {
        0 => seed,
        high => mix(seed ^ high),
    }
}

/// The chance a candidate of a kind on `layer` is kept at `(x, z)`: its own layer's weight, none under `least`; or,
/// for a kind with a habitat ([`crate::foliage_palette::GroundCoverRules::habitat_layers`]), its share of the
/// habitat's summed weight times the habitat's presence, none where the sum is under `least`.
fn keep_weight(terrain: &impl Ground, x: f32, z: f32, layer: u8, habitat: Option<&[u8]>, least: f32) -> f32 {
    let own = terrain.layer_weight(x, z, layer);
    let Some(layers) = habitat else {
        return if own < least { 0.0 } else { own };
    };
    if own <= 0.0 {
        return 0.0; // the cheap test first: most candidates fall on another layer
    }
    let others: f32 = layers.iter().filter(|&&l| l != layer).map(|&l| terrain.layer_weight(x, z, l)).sum();
    let group = (own + others).min(1.0);
    if group < least {
        return 0.0;
    }
    let t = ((group - 0.35) / (0.7 - 0.35)).clamp(0.0, 1.0);
    own / (own + others) * t * t * (3.0 - 2.0 * t)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn generate(
    seed_key: u64,
    terrain: &impl Ground,
    kind: u16,
    entry: &ProjectEntry,
    density: f32,
    cx: i32,
    cz: i32,
    area: Option<glam::Vec4>,
    origin: glam::Vec2,
) -> Vec<Cover> {
    let mut out = Vec::new();
    generate_into(&mut out, seed_key, terrain, kind, entry, density, (cx, cz), area, origin, 0..u64::MAX);
    out
}

/// [`generate`]'s candidates in `slice` (those the cell has) onto `out`: `Some(next)` while the cell has more past it,
/// so a dense cell can be made over several frames, each candidate as one pass makes it.
#[allow(clippy::too_many_arguments)]
fn generate_into(
    out: &mut Vec<Cover>,
    seed_key: u64,
    terrain: &impl Ground,
    kind: u16,
    entry: &ProjectEntry,
    density: f32,
    (cx, cz): (i32, i32),
    area: Option<glam::Vec4>,
    origin: glam::Vec2,
    slice: std::ops::Range<u64>,
) -> Option<u64> {
    let b = &entry.brush;
    let [wx, wz] = terrain.world_size();
    let seed = cell_seed(seed_key, kind, cx, cz);
    let expected = density * CELL * CELL;
    let count = expected.floor() as u64 + u64::from(unit(mix(seed)) < expected.fract());
    let min_slope_cos = b.max_slope_deg.to_radians().cos();
    let least = b.min_layer_weight.max(1e-3);
    let clump = entry.ground_cover.as_ref().and_then(|g| g.clump);
    let habitat = entry.ground_cover.as_ref().and_then(|g| g.habitat_layers.as_deref());
    let deepest = entry.ground_cover.as_ref().map_or(SWARD_WATER_DEPTH_M, |g| g.deepest_water());
    // A cell with none of the kind's layer on a metre grid grows nothing: skip its candidates (asked on the first slice).
    // A kind with a habitat grows wherever its own layer has any weight (the gate is on the habitat's sum, `keep_weight`).
    if slice.start == 0 {
        let present_at = if habitat.is_some() { 1e-3 } else { least };
        let present = (0..=16).any(|j| {
            (0..=16).any(|i| {
                let (x, z) = ((cx as f32 + i as f32 / 16.0) * CELL, (cz as f32 + j as f32 / 16.0) * CELL);
                terrain.layer_weight(x.clamp(0.0, wx), z.clamp(0.0, wz), b.layer) >= present_at
            })
        });
        if !present {
            return None;
        }
    }
    let end = slice.end.min(count);
    for i in slice.start..end {
        let h = mix(seed ^ (i + 1).wrapping_mul(0xA24B_AED4_963E_E407));
        let (x, z) = ((cx as f32 + unit(h)) * CELL, (cz as f32 + unit(mix(h))) * CELL);
        if !(0.0..wx).contains(&x) || !(0.0..wz).contains(&z) || !area.is_none_or(|a| inside(a, x, z)) {
            continue;
        }
        // The cheap test first: most candidates fall on another layer.
        let weight = keep_weight(terrain, x, z, b.layer, habitat, least);
        if weight <= 0.0 || unit(mix(h ^ 1)) > weight {
            continue;
        }
        // Nothing stands in water deeper than its kind does (a reed bed's 1.2 m, a sward's 0.1 m).
        if terrain.water_depth(x, z) > deepest {
            continue;
        }
        // Drifts, from the world's position so they carry across tile seams.
        let patch = clump.map(|m| patch_noise((origin.x + x) / m, (origin.y + z) / m, u64::from(kind)));
        if patch.is_some_and(|n| unit(mix(h ^ 6)) > drift(n)) {
            continue;
        }
        let normal = ground_normal(terrain, x, z);
        if normal.y < min_slope_cos {
            continue;
        }
        // Taller inside a drift, shorter at its thin edge: tone that changes over metres, not per tuft.
        let t = patch.map_or(unit(mix(h ^ 2)), |n| 0.4 * unit(mix(h ^ 2)) + 0.6 * n);
        let instance = PaintedFoliage {
            kind,
            position: Vec3::new(x, terrain.standing_height(x, z), z),
            yaw: unit(mix(h ^ 3)) * std::f32::consts::TAU,
            tilt: b.max_tilt_deg.to_radians() * unit(mix(h ^ 4)),
            scale: b.scale_min + (b.scale_max - b.scale_min) * t,
        };
        let mut rotation = Quat::from_rotation_y(instance.yaw) * Quat::from_rotation_x(instance.tilt);
        if entry.ground_cover.as_ref().is_some_and(|g| g.align_to_ground) {
            rotation = Quat::from_rotation_arc(Vec3::Y, normal) * rotation;
        }
        out.push(Cover { instance, rotation, rank: unit(mix(h ^ 5)) });
    }
    (end < count).then_some(end)
}

/// How many copies of `kind` a square metre at a terrain-local point grows on average, by its rules: its density
/// (times `SOMNIUM_COVER_DENSITY`) kept with its layer's weight there and inside its drifts, on ground no steeper than
/// its slope and under water no deeper than it stands in. Before distance thinning. `origin` is a streamed tile's
/// world XZ (its drifts follow the world) and zero for any other terrain, as [`GroundCover::update_seeded`] has it.
#[must_use]
pub(crate) fn density_at(terrain: &impl Ground, kind: u16, entry: &ProjectEntry, x: f32, z: f32, origin: glam::Vec2) -> f32 {
    let Some(rules) = entry.ground_cover.as_ref() else { return 0.0 };
    let b = &entry.brush;
    let weight = keep_weight(terrain, x, z, b.layer, rules.habitat_layers.as_deref(), b.min_layer_weight.max(1e-3));
    if weight <= 0.0
        || terrain.water_depth(x, z) > rules.deepest_water()
        || ground_normal(terrain, x, z).y < b.max_slope_deg.to_radians().cos()
    {
        return 0.0;
    }
    let drifts = rules.clump.map_or(1.0, |m| drift(patch_noise((origin.x + x) / m, (origin.y + z) / m, u64::from(kind))));
    rules.density * density_scale() * weight * drifts
}

/// Smooth value noise in `0..1` at a point measured in drift widths, two octaves, its own field per `seed` (kind).
fn patch_noise(x: f32, z: f32, seed: u64) -> f32 {
    let octave = |x: f32, z: f32, seed: u64| {
        let (ix, iz) = (x.floor(), z.floor());
        let (fx, fz) = (x - ix, z - iz);
        let corner = |dx: i64, dz: i64| {
            unit(mix(seed.wrapping_mul(0x9E37_79B9) ^ ((ix as i64 + dx) as u64) << 32 ^ ((iz as i64 + dz) as u64 & 0xFFFF_FFFF)))
        };
        let (sx, sz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
        let top = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * sx;
        let bottom = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * sx;
        top + (bottom - top) * sz
    };
    0.65 * octave(x, z, seed) + 0.35 * octave(x * 2.3 + 17.1, z * 2.3 - 5.3, seed ^ 0x5bd1_e995)
}

/// The keep chance inside a drift at noise `n`: none in the gaps, all at the heart, a soft edge between.
fn drift(n: f32) -> f32 {
    let t = ((n - 0.32) / 0.4).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Whether a terrain-local point is in an own area (x0, z0, x1, z1): a window owns its lower edges, not its upper.
fn inside(area: glam::Vec4, x: f32, z: f32) -> bool {
    (area.x..area.z).contains(&x) && (area.y..area.w).contains(&z)
}

/// The ground's normal at a terrain-local point, from the heights a cell either side.
fn ground_normal(terrain: &impl Ground, x: f32, z: f32) -> Vec3 {
    let d = terrain.cell_size();
    let hx = terrain.world_height_at(x + d, z) - terrain.world_height_at(x - d, z);
    let hz = terrain.world_height_at(x, z + d) - terrain.world_height_at(x, z - d);
    Vec3::new(-hx, 2.0 * d, -hz).try_normalize().unwrap_or(Vec3::Y)
}

/// Every ground cover kind's density times `SOMNIUM_COVER_DENSITY` (1 by default): a whole-world dial for density
/// sweeps, while the palette's densities are the look's.
#[must_use]
pub fn density_scale() -> f32 {
    static SCALE: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
        std::env::var("SOMNIUM_COVER_DENSITY")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(1.0, |v| v.min(64.0))
    });
    *SCALE
}

/// A cell's distance step, `distance` metres from the cover's centre: 0 inside [`BAND_NEAR`], then one more per half
/// doubling. A cell's batch is rebuilt (its copies thinned again) when its step changes.
#[must_use]
pub fn band(distance: f32) -> u32 {
    if distance <= BAND_NEAR { 0 } else { (((distance / BAND_NEAR).log2() * 2.0).ceil() as u32).min(16) }
}

/// The share of copies drawn `distance` metres from the cover's centre: all inside [`BAND_NEAR`], then half per
/// doubling.
fn keep_at(distance: f32) -> f32 {
    if distance <= BAND_NEAR { 1.0 } else { BAND_NEAR / distance }
}

/// Whether a whole cell, `d` metres to its nearest point, lies inside a kind's `inner` radius less half a hand-over (a
/// cell's far corner is at most about 1.5 cells beyond its nearest point).
fn inside_inner(d: f32, inner: f32) -> bool {
    inner > 0.0 && d + 1.5 * CELL < inner - 0.5 * HANDOVER
}

/// The hand-over a cell's batch carries (`InstanceBatch::fade`), the cell `d` metres to its nearest point: a far band's
/// cells near its `inner` radius fade in across [inner, inner + HANDOVER], a band's cells near its `radius` fade out
/// across [radius - HANDOVER, radius], others none (0). Measured from the eye by the GPU, as the dither runs there.
fn cell_fade(d: f32, radius: f32, inner: f32) -> f32 {
    if inner > 0.0 && d < inner + HANDOVER {
        -(inner + 0.5 * HANDOVER)
    } else if d + 1.5 * CELL > radius - HANDOVER {
        radius - 0.5 * HANDOVER
    } else {
        0.0
    }
}

/// How much wider a copy draws where only `keep` of them do, to hold the ground they cover (at most [`MOST_WIDEN`]).
fn widen(keep: f32) -> f32 {
    keep.sqrt().recip().min(MOST_WIDEN)
}

/// How a copy draws round `focus` (terrain-local) between its kind's `inner` radius and its `radius`: its scale on each
/// axis (a thinned copy widened), or `None` while it is thinned out or outside its band. Whole height to the band's
/// edges and half a hand-over past them: the GPU dithers it out (or in) across the edge by its distance from the eye
/// ([`cell_fade`]), and the margin covers the few metres the cover's centre runs ahead of the eye. The one rule for
/// [`CoverBatches`] and the editor's click, so a click finds what is drawn.
#[must_use]
pub(crate) fn drawn_scale(cover: &Cover, focus: Vec3, radius: f32, inner: f32) -> Option<Vec3> {
    let at = cover.instance.position;
    let distance = (at.x - focus.x).hypot(at.z - focus.z);
    // A far band thins from where it starts, not from the eye's near band.
    let keep = keep_at(distance - inner.max(0.0));
    let margin = 0.5 * HANDOVER;
    let outside = distance > radius + margin || (inner > 0.0 && distance < inner - margin);
    if cover.rank >= keep || cover.instance.scale <= 0.0 || outside {
        return None;
    }
    let (s, w) = (cover.instance.scale, widen(keep));
    Some(Vec3::new(s * w, s, s * w))
}

/// Ground cover as instance batches: one per terrain, kind and cell, every part's copies one instanced draw
/// (`SomniumRenderer::set_instanced_batch`). A cell's batch is set when it comes within its kind's radius, set again
/// when its band changes or its terrain's cover is remade, and removed when it leaves.
#[derive(Default)]
pub(crate) struct CoverBatches {
    /// Batch id -> (signature, frame last needed, copies).
    live: HashMap<u64, (u64, u64, u32), std::hash::BuildHasherDefault<IdHasher>>,
    frame: u64,
    /// Batches of `live` needed this frame.
    touched: usize,
    /// Each terrain's last walk over its cells that left nothing waiting, and the terrains held by it this frame.
    walks: HashMap<u32, Walk>,
    held: Vec<u32>,
    /// Slots this frame may still set.
    budget: i64,
    pub set: Vec<(u64, InstanceBatch)>,
    pub remove: Vec<u64>,
}

/// What [`CoverBatches::terrain`] found, for [`CoverBatches::hold`].
struct Walk {
    /// The cover's epoch and changes, the terrain's place and where the cover grew round.
    of: (u64, u64, Mat4, Vec3),
    frame: u64,
    batches: usize,
    copies: u32,
}

/// How far the eye goes before a tile's cells are walked again, metres: a cell comes, goes, thins or turns to its next
/// band that much late at most, far inside [`HANDOVER`].
// ponytail: every tile is walked in the same frame then; stagger them if that frame shows.
const WALK_AGAIN: f32 = 0.5;

/// Hashes the engine's own ids by [`mix`]: the default hasher took most of the walk over a meadow's cells.
#[derive(Default)]
pub(crate) struct IdHasher(u64);

impl std::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, word: u64) {
        self.0 = mix(self.0 ^ word);
    }
}

/// Namespace byte 0xF1, then 12 bits of terrain, 13 of kind (every project id) and 15 each of the cell's x and z.
fn cover_batch_id(terrain: u32, kind: u16, cx: i32, cz: i32) -> u64 {
    (0xF1u64 << 56)
        | (u64::from(terrain & 0xFFF) << 44)
        | (u64::from(kind & 0x1FFF) << 31)
        | ((cx as u32 as u64 & 0x7FFF) << 15)
        | (cz as u32 as u64 & 0x7FFF)
}

fn fold(h: &mut u64, word: u32) {
    *h = (*h ^ u64::from(word)).wrapping_mul(0x0100_0000_01b3);
}

impl CoverBatches {
    pub(crate) fn begin_frame(&mut self) {
        self.frame += 1;
        self.touched = 0;
        self.held.clear();
        self.budget = SLOTS_SET_PER_FRAME;
        self.set.clear();
        self.remove.clear();
    }

    /// For a caller whose `parts` are those of the last call, the frame before: `Some` of the copies drawn while that
    /// left nothing waiting, no cell has come or gone and `focus` is within [`WALK_AGAIN`]; the batches then stay.
    pub(crate) fn hold(&mut self, terrain_id: u32, cover: &GroundCover, model: Mat4, focus: Vec3) -> Option<u32> {
        let t = cover.terrains.get(&terrain_id)?;
        let walk = self.walks.get_mut(&terrain_id)?;
        let (epoch, changes, place, at) = walk.of;
        if walk.frame + 1 != self.frame
            || (epoch, changes, place) != (t.epoch, t.changes, model)
            || at.distance_squared(focus) > WALK_AGAIN * WALK_AGAIN
        {
            return None;
        }
        walk.frame = self.frame;
        self.touched += walk.batches;
        self.held.push(terrain_id & 0xFFF);
        Some(walk.copies)
    }

    /// One terrain's cells, round `focus` (terrain-local). `parts[kind]` is `None` while a kind's mesh is not loaded.
    /// Returns the copies its live batches draw.
    pub(crate) fn terrain(
        &mut self,
        terrain_id: u32,
        cover: &GroundCover,
        palette: &std::collections::BTreeMap<u16, ProjectEntry>,
        parts: &[Option<Vec<BatchPart>>],
        model: Mat4,
        focus: Vec3,
    ) -> u32 {
        let Some(t) = cover.terrains.get(&terrain_id) else { return 0 };
        let mut copies = 0;
        let (touched, mut waiting) = (self.touched, false);
        // What every cell's signature shares, hashed once a frame (the model) or once a kind (its rule and parts),
        // not once a cell: with a grass's mid and far bands out to 300 m a terrain holds tens of thousands of cells,
        // and each one looked its kind up in the palette and hashed 16 floats and its parts every frame.
        let mut frame_sig = 0xcbf2_9ce4_8422_2325u64 ^ t.epoch.rotate_left(17);
        for v in model.to_cols_array() {
            fold(&mut frame_sig, v.to_bits());
        }
        let mut per_kind: Vec<Option<Option<(f32, f32, u64)>>> = vec![None; parts.len()];
        // The cells whose batch is not as it should be: only they take from the frame's budget, nearest first.
        let mut stale = Vec::new();
        for (&(kind, cx, cz), cell) in t.cells.iter().filter(|(_, cell)| !cell.is_empty()) {
            let d = cell_distance(cx, cz, focus);
            let Some(Some(list)) = parts.get(usize::from(kind)) else { continue };
            let Some((radius, inner, kind_sig)) = *per_kind[usize::from(kind)].get_or_insert_with(|| {
                palette.get(&kind).and_then(|e| e.ground_cover.as_ref()).map(|g| {
                    let mut h = frame_sig;
                    for p in list {
                        for word in [p.vertex_offset, p.index_offset, p.index_count, p.material_id, u32::from(p.casts_shadow)] {
                            fold(&mut h, word);
                        }
                        fold(&mut h, p.shadow_far.to_bits());
                    }
                    (g.radius, g.inner, h)
                })
            }) else {
                continue;
            };
            if d > radius + 0.5 * HANDOVER || inside_inner(d, inner) {
                continue;
            }
            let fade = cell_fade(d, radius, inner);
            // A cell past its kind's shadow distance casts nothing: a casting batch set or removed redraws every
            // cascade, and the far cells come and go all the time.
            let casts = list.iter().any(|p| p.casts_shadow && (p.shadow_far <= 0.0 || d <= p.shadow_far));
            let mut sig = kind_sig;
            fold(&mut sig, band(d));
            fold(&mut sig, u32::from(casts));
            fold(&mut sig, fade.to_bits());
            let id = cover_batch_id(terrain_id, kind, cx, cz);
            match self.live.get_mut(&id) {
                Some((old, last, n)) if *old == sig => {
                    *last = self.frame;
                    self.touched += 1;
                    copies += *n;
                }
                _ => stale.push((d, id, sig, fade, casts, radius, inner, list, cell)),
            }
        }
        stale.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, id, sig, fade, casts, radius, inner, list, cell) in stale {
            let n = match self.live.get(&id).copied() {
                // Over this frame's budget: an old batch draws on until next frame, a new one waits for it.
                Some((old, _, n)) if self.budget <= 0 => {
                    self.live.insert(id, (old, self.frame, n));
                    self.touched += 1;
                    copies += n;
                    waiting = true;
                    continue;
                }
                None if self.budget <= 0 => {
                    waiting = true;
                    continue;
                }
                _ => {
                    let placements: Vec<Mat4> = cell
                        .iter()
                        .filter_map(|c| {
                            drawn_scale(c, focus, radius, inner).map(|scale| {
                                model * Mat4::from_scale_rotation_translation(scale, c.rotation, c.instance.position)
                            })
                        })
                        .collect();
                    let n = placements.len() as u32;
                    if n == 0 {
                        continue;
                    }
                    self.budget -= i64::from(n) * list.len() as i64;
                    let mut parts = list.clone();
                    if !casts {
                        parts.iter_mut().for_each(|p| p.casts_shadow = false);
                    }
                    self.set.push((id, InstanceBatch { parts, placements, fade }));
                    n
                }
            };
            self.live.insert(id, (sig, self.frame, n));
            self.touched += 1;
            copies += n;
        }
        if waiting {
            self.walks.remove(&terrain_id);
        } else {
            let of = (t.epoch, t.changes, model, focus);
            self.walks.insert(terrain_id, Walk { of, frame: self.frame, batches: self.touched - touched, copies });
        }
        copies
    }

    /// Every batch not needed this frame is removed.
    pub(crate) fn end_frame(&mut self) {
        if self.touched == self.live.len() {
            return;
        }
        let (frame, remove, held) = (self.frame, &mut self.remove, &self.held);
        self.walks.retain(|_, walk| walk.frame == frame);
        self.live.retain(|&id, &mut (_, last, _)| {
            let keep = last == frame || held.contains(&((id >> 44) as u32 & 0xFFF));
            if !keep {
                remove.push(id);
            }
            keep
        });
    }
}

/// How far along the view ray the cover's centre may move ahead of the camera, metres: `SOMNIUM_COVER_FOCUS_REACH`,
/// 400 by default (an isometric camera grows its cover where it looks on the ground). A first-person game sets a few
/// metres (Sunscar, 30 Oct 2026: 4), so the ring round the feet stays full when the eye looks down.
#[must_use]
pub fn focus_reach() -> f32 {
    static REACH: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
        std::env::var("SOMNIUM_COVER_FOCUS_REACH")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(400.0)
    });
    *REACH
}

/// Where the view looks, on the ground: the view's forward ray (from `camera`, terrain-local) met with the ground
/// height under the camera, at most `reach` metres out. A view looking level or up keeps the camera's own place.
#[must_use]
pub fn view_focus(camera: Vec3, forward: Vec3, ground: f32, reach: f32) -> Vec3 {
    if forward.y > -0.05 || camera.y <= ground {
        return camera;
    }
    let t = ((camera.y - ground) / -forward.y).min(reach);
    camera + forward * t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_are_measured_to_their_nearest_edge() {
        let camera = Vec3::new(8.0, 0.0, 8.0);
        assert_eq!(cell_distance(0, 0, camera), 0.0);
        assert!((cell_distance(2, 0, camera) - 24.0).abs() < 1e-4);
        assert!((cell_distance(-1, -1, camera) - 8.0f32.hypot(8.0)).abs() < 1e-4);
    }

    #[test]
    fn a_tile_is_left_out_only_where_no_cell_of_it_is_in_reach() {
        let own = glam::Vec4::new(48.0, 0.0, 1000.0, 1000.0);
        let radius = 60.0;
        let mut left_out = 0;
        for step in 0..400 {
            // A walk past the tile's corner, from far outside it to its middle.
            let focus = Vec3::new(-400.0 + 2.5 * step as f32, 0.0, -300.0 + 2.0 * step as f32);
            let (lo_x, lo_z) = ((own.x / CELL).floor() as i32, (own.y / CELL).floor() as i32);
            let (hi_x, hi_z) = ((own.z / CELL).ceil() as i32 - 1, (own.w / CELL).ceil() as i32 - 1);
            let drawn = (lo_x..=hi_x)
                .any(|x| (lo_z..=hi_z).any(|z| cell_distance(x, z, focus) <= radius + 0.5 * HANDOVER));
            assert!(!drawn || reaches(own, focus, radius), "{focus}");
            left_out += usize::from(!reaches(own, focus, radius));
        }
        assert!(left_out > 100, "{left_out}");
    }

    #[test]
    fn an_isometric_view_grows_cover_where_it_looks() {
        // 90 m from the focus, 45 degrees down: the focus is ~64 m ahead of the camera along the ground.
        let forward = Vec3::new(0.0, -1.0, -1.0).normalize();
        let camera = Vec3::new(0.0, 10.0 + 63.64, 0.0);
        let focus = view_focus(camera, forward, 10.0, 400.0);
        assert!((focus - Vec3::new(0.0, 10.0, -63.64)).length() < 0.05, "{focus}");
        assert_eq!(view_focus(camera, Vec3::NEG_Z, 10.0, 400.0), camera, "a level view keeps the camera's place");
        assert!((view_focus(camera, forward, 10.0, 20.0) - camera).length() <= 20.0 + 1e-3, "never past reach");
    }

    #[test]
    fn neighbouring_windows_never_both_own_a_point() {
        // Two 4,096 m windows on a 4,000 m grid, each owning up to the middle of the overlap (WS1-20).
        let west = glam::Vec4::new(0.0, 0.0, 4048.0, 4096.0);
        let east = glam::Vec4::new(48.0, 0.0, 4096.0, 4096.0);
        for x in [3990.0, 4047.9, 4048.0, 4050.0] {
            assert!(inside(west, x + 0.0, 10.0) != inside(east, x - 4000.0, 10.0), "{x}");
        }
    }

    /// Flat ground 2 m up, 128 m square, its splat all layer 0.
    struct Plain {
        revision: u64,
    }

    impl Ground for Plain {
        fn edit_revision(&self) -> u64 {
            self.revision
        }

        fn world_size(&self) -> [f32; 2] {
            [128.0, 128.0]
        }

        fn cell_size(&self) -> f32 {
            2.0
        }

        fn world_height_at(&self, _x: f32, _z: f32) -> f32 {
            2.0
        }

        fn layer_weight(&self, _x: f32, _z: f32, layer: u8) -> f32 {
            if layer == 0 { 1.0 } else { 0.0 }
        }
    }

    /// Flat ground, layer 0 in its west half and layer 3 in its east half.
    struct Halves;

    impl Ground for Halves {
        fn edit_revision(&self) -> u64 {
            1
        }

        fn world_size(&self) -> [f32; 2] {
            [128.0, 128.0]
        }

        fn cell_size(&self) -> f32 {
            2.0
        }

        fn world_height_at(&self, _x: f32, _z: f32) -> f32 {
            0.0
        }

        fn layer_weight(&self, x: f32, _z: f32, layer: u8) -> f32 {
            f32::from(u8::from((layer == 0 && x < 64.0) || (layer == 3 && x >= 64.0)))
        }
    }

    /// Four layers at 0.25 each, three of them a grass's habitat (0, 4 and 8) and the fourth mud (20); or a wood
    /// floor, grass 0.2 and wood (21) 0.8.
    struct Blend {
        wood: bool,
    }

    impl Ground for Blend {
        fn edit_revision(&self) -> u64 {
            1
        }

        fn world_size(&self) -> [f32; 2] {
            [64.0, 64.0]
        }

        fn cell_size(&self) -> f32 {
            2.0
        }

        fn world_height_at(&self, _x: f32, _z: f32) -> f32 {
            0.0
        }

        fn layer_weight(&self, _x: f32, _z: f32, layer: u8) -> f32 {
            match (self.wood, layer) {
                (false, 0 | 4 | 8 | 20) => 0.25,
                (true, 0) => 0.2,
                (true, 21) => 0.8,
                _ => 0.0,
            }
        }
    }

    #[test]
    fn a_kind_with_a_habitat_grows_by_its_share_of_the_habitat() {
        let habitat: &[u8] = &[0, 4, 8, 11];
        let gate = 0.3;
        // As before without one: the grass's own 0.25 is under the gate, so the blend grows no grass at all.
        assert_eq!(keep_weight(&Blend { wood: false }, 1.0, 1.0, 0, None, gate), 0.0);
        // With it, each of the three grasses keeps a third: between them a full sward on 75% grassland.
        let share = keep_weight(&Blend { wood: false }, 1.0, 1.0, 0, Some(habitat), gate);
        assert!((share - 1.0 / 3.0).abs() < 1e-4, "{share}");
        let all: f32 = [0u8, 4, 8].iter().map(|&l| keep_weight(&Blend { wood: false }, 1.0, 1.0, l, Some(habitat), gate)).sum();
        assert!((all - 1.0).abs() < 1e-3, "{all}");
        // Grass at 0.2 in a wood grows nothing: the habitat is under its presence.
        assert_eq!(keep_weight(&Blend { wood: true }, 1.0, 1.0, 0, Some(habitat), gate), 0.0);
        // A kind off its own layer grows nothing, habitat or not.
        assert_eq!(keep_weight(&Blend { wood: false }, 1.0, 1.0, 11, Some(habitat), gate), 0.0);
    }

    #[test]
    fn a_cells_layer_mask_holds_the_layers_under_it() {
        assert_eq!(Halves.layer_mask(0.0, 0.0, CELL), 1, "west: layer 0 only");
        assert_eq!(Halves.layer_mask(96.0, 0.0, CELL), 1 << 3, "east: layer 3 only");
        assert_eq!(Halves.layer_mask(32.0, 0.0, CELL), 1, "west of the seam");
        assert_eq!(Halves.layer_mask(48.0, 0.0, CELL), 1 | 1 << 3, "its far edge on the seam, as generate's presence test");
        assert_eq!(Halves.layer_mask(56.0, 0.0, CELL), 1 | 1 << 3, "across the seam");
    }

    #[test]
    fn a_kind_is_planned_and_grown_only_where_its_layer_lies() {
        let mut palette = grass();
        let mut east: ProjectEntry = serde_json::from_value(serde_json::json!({
            "kind": 133, "name": "east", "source": "g.gltf", "primitives": [0],
            "brush": {"layer": 3},
            "ground_cover": {"density": 0.2, "radius": 40.0}}))
        .unwrap();
        east.kind = 133;
        palette.insert(133, east);
        let mut cover = GroundCover::default();
        let camera = Vec3::new(64.0, 0.0, 64.0);
        for _ in 0..16 {
            cover.update_seeded(7, 7, &Halves, &palette, camera, None, glam::Vec2::ZERO, "");
        }
        let t = &cover.terrains[&7];
        assert!(t.cells.keys().all(|&(k, cx, _)| if k == 132 { cx < 4 } else { cx >= 3 }), "each kind only on its own half");
        let made = |kind: u16| t.cells.keys().filter(|&&(k, _, _)| k == kind).count();
        assert!(made(132) > 0 && made(133) > 0);
        assert!(cover.instances(7).iter().all(|c| (c.instance.kind == 132) == (c.instance.position.x < 64.0)));
    }

    #[test]
    fn the_plan_is_kept_while_the_view_stays_in_its_cell() {
        let palette = grass();
        let mut cover = GroundCover::default();
        let ground = Plain { revision: 1 };
        cover.update_seeded(9, 9, &ground, &palette, Vec3::new(64.0, 2.0, 64.0), None, glam::Vec2::ZERO, "");
        let first = cover.terrains[&9].plan_key;
        cover.update_seeded(9, 9, &ground, &palette, Vec3::new(66.0, 2.0, 70.0), None, glam::Vec2::ZERO, "");
        assert_eq!(cover.terrains[&9].plan_key, first, "same cell: same plan");
        cover.update_seeded(9, 9, &ground, &palette, Vec3::new(90.0, 2.0, 64.0), None, glam::Vec2::ZERO, "");
        assert_ne!(cover.terrains[&9].plan_key, first, "another cell: planned again");
    }

    /// Flat ground in four strips west to east, layers 0, 3, 7 and 3 again, with layer 12 over the whole south half.
    struct Strips;

    impl Ground for Strips {
        fn edit_revision(&self) -> u64 {
            1
        }

        fn world_size(&self) -> [f32; 2] {
            [512.0, 512.0]
        }

        fn cell_size(&self) -> f32 {
            2.0
        }

        fn world_height_at(&self, _x: f32, _z: f32) -> f32 {
            0.0
        }

        fn layer_weight(&self, x: f32, z: f32, layer: u8) -> f32 {
            let strip = [0u8, 3, 7, 3][((x / 128.0) as usize).min(3)];
            f32::from(u8::from(layer == strip || (layer == 12 && z >= 256.0)))
        }
        /// The square's corners hold every layer under it: the strips are wider than a cell.
        fn layer_mask(&self, x0: f32, z0: f32, size: f32) -> u32 {
            let mut mask = 0u32;
            for x in [x0, (x0 + size).min(512.0)] {
                for z in [z0, (z0 + size).min(512.0)] {
                    for layer in [0u8, 3, 7, 12] {
                        if self.layer_weight(x, z, layer) > 0.0 {
                            mask |= 1 << layer;
                        }
                    }
                }
            }
            mask
        }
    }

    /// Kinds on layers 0, 3, 7 and 12 at several radii, some with an inner radius (the far bands).
    fn mixed() -> std::collections::BTreeMap<u16, ProjectEntry> {
        let mut palette = std::collections::BTreeMap::new();
        let rules = [(0u8, 40.0f32, 0.0f32), (0, 90.0, 0.0), (0, 150.0, 30.0), (0, 320.0, 120.0), (3, 50.0, 0.0),
                     (3, 120.0, 0.0), (3, 320.0, 120.0), (7, 45.0, 0.0), (12, 70.0, 0.0), (12, 150.0, 30.0)];
        for (i, &(layer, radius, inner)) in rules.iter().enumerate() {
            let kind = 1000 + i as u16;
            let mut entry: ProjectEntry = serde_json::from_value(serde_json::json!({
                "kind": kind, "name": "k", "source": "g.gltf", "primitives": [0],
                "brush": {"layer": layer},
                "ground_cover": {"density": 0.01, "radius": radius, "inner": inner}}))
            .unwrap();
            entry.kind = kind;
            palette.insert(kind, entry);
        }
        palette
    }

    #[test]
    fn a_plan_holds_every_wanted_kind_and_cell_and_no_other() {
        let palette = mixed();
        let mut cover = GroundCover::default();
        let camera = Vec3::new(250.0, 0.0, 262.0);
        cover.update_seeded(5, 5, &Strips, &palette, camera, None, glam::Vec2::ZERO, "");
        // An optimised build reads this plain ground's layers inside one frame (2 ms); a debug build takes a few
        // frames, each planning again from the layers read so far (19 Nov 2026: it failed here unoptimised).
        let mut frames = 1;
        while cover.terrains[&5].plan_partial && frames < 50 {
            cover.update_seeded(5, 5, &Strips, &palette, camera, None, glam::Vec2::ZERO, "");
            frames += 1;
        }
        let t = &cover.terrains[&5];
        assert!(!t.plan_partial && (frames == 1 || cfg!(debug_assertions)), "a plain ground's layers read well inside a frame");
        // What the last plan holds, with the cells the frames before it made (a plan leaves out a cell already made).
        let mut planned: Vec<(u16, i32, i32)> =
            t.plan.iter().map(|&(_, i, cx, cz)| (1000 + i as u16, cx, cz)).chain(t.cells.keys().copied()).collect();
        planned.sort_unstable();
        planned.dedup();
        // Kind by kind, cell by cell, as the plan was first made.
        let mut wanted = Vec::new();
        for (&kind, entry) in &palette {
            let g = entry.ground_cover.as_ref().unwrap();
            for cz in 0..32 {
                for cx in 0..32 {
                    let d = cell_distance(cx, cz, camera);
                    let mask = Strips.layer_mask(cx as f32 * CELL, cz as f32 * CELL, CELL);
                    if d <= g.radius && !inside_inner(d, g.inner) && mask & 1 << entry.brush.layer != 0 {
                        wanted.push((kind, cx, cz));
                    }
                }
            }
        }
        wanted.sort_unstable();
        assert_eq!(planned, wanted);
        assert!(t.plan.windows(2).all(|w| w[0].0 <= w[1].0), "nearest first");
    }

    #[test]
    fn walking_inside_a_cell_plans_nothing_again_as_the_rim_falls_away() {
        let palette = mixed();
        let mut cover = GroundCover::default();
        for _ in 0..400 {
            cover.update_seeded(6, 6, &Strips, &palette, Vec3::new(240.5, 0.0, 240.5), None, glam::Vec2::ZERO, "");
        }
        let plans = cover.terrains[&6].plans;
        let cells = cover.terrains[&6].cells.len();
        for step in 0..15 {
            let camera = Vec3::new(240.5 + step as f32, 0.0, 240.5 + step as f32);
            cover.update_seeded(6, 6, &Strips, &palette, camera, None, glam::Vec2::ZERO, "");
        }
        let t = &cover.terrains[&6];
        assert_eq!(t.plans, plans, "the same cell: no plan");
        assert!(t.cells.len() >= cells, "nothing dropped until the next plan");
        cover.update_seeded(6, 6, &Strips, &palette, Vec3::new(260.0, 0.0, 260.0), None, glam::Vec2::ZERO, "");
        let t = &cover.terrains[&6];
        assert_eq!(t.plans, plans + 1, "another cell: one plan");
        let camera = Vec3::new(260.0, 0.0, 260.0);
        assert!(t.cells.keys().all(|&(k, cx, cz)| {
            let g = palette[&k].ground_cover.as_ref().unwrap();
            let d = cell_distance(cx, cz, camera);
            d <= g.radius + CELL && !inside_inner(d, g.inner)
        }), "and the cells past their reach dropped with it");
    }

    #[test]
    fn a_dense_cell_is_made_a_slice_a_frame_and_holds_what_one_pass_makes() {
        let mut palette = grass();
        palette.get_mut(&132).unwrap().ground_cover.as_mut().unwrap().density = 30.0;
        let mut cover = GroundCover::default();
        let ground = Plain { revision: 1 };
        let camera = Vec3::new(64.0, 2.0, 64.0);
        cover.update_seeded(3, 3, &ground, &palette, camera, None, glam::Vec2::ZERO, "");
        assert!(cover.terrains[&3].building.is_some(), "7,680 candidates: the first cell takes more than a slice");
        for _ in 0..2000 {
            let t = &cover.terrains[&3];
            if t.plan_at == t.plan.len() && t.building.is_none() {
                break;
            }
            cover.update_seeded(3, 3, &ground, &palette, camera, None, glam::Vec2::ZERO, "");
        }
        let t = &cover.terrains[&3];
        assert!(t.building.is_none() && t.cells.len() > 4);
        for (&(kind, cx, cz), copies) in &t.cells {
            let once = generate(3, &ground, kind, &palette[&kind], 30.0, cx, cz, None, glam::Vec2::ZERO);
            assert_eq!(copies.len(), once.len(), "cell {cx},{cz}");
            assert!(copies.iter().zip(&once).all(|(a, b)| a.instance.position == b.instance.position && a.rank == b.rank));
        }
    }

    fn grass() -> std::collections::BTreeMap<u16, ProjectEntry> {
        let entry: ProjectEntry = serde_json::from_value(serde_json::json!({
            "kind": 132, "name": "grass", "source": "g.gltf", "primitives": [0],
            "brush": {"max_tilt_deg": 10.0},
            "ground_cover": {"density": 0.2, "radius": 40.0, "align_to_ground": true}}))
        .unwrap();
        std::collections::BTreeMap::from([(132, entry)])
    }

    /// Terrain `id`'s cover once every cell within reach is made, in a fixed order (cells are kept in a hash map).
    fn grown(cover: &mut GroundCover, id: u32, seed_key: Option<u64>, ground: &Plain) -> Vec<(PaintedFoliage, Quat)> {
        let palette = grass();
        for _ in 0..8 {
            let camera = Vec3::new(64.0, 2.0, 64.0);
            match seed_key {
                Some(key) => cover.update_seeded(id, key, ground, &palette, camera, None, glam::Vec2::ZERO, ""),
                None => cover.update(id, ground, &palette, camera, None),
            }
        }
        let mut out: Vec<(PaintedFoliage, Quat)> = cover.instances(id).iter().map(|c| (c.instance, c.rotation)).collect();
        out.sort_by(|a, b| {
            let key = |f: &PaintedFoliage| (f.position.x.to_bits(), f.position.z.to_bits(), f.yaw.to_bits());
            key(&a.0).cmp(&key(&b.0))
        });
        out
    }

    #[test]
    fn a_terrain_seeded_with_its_own_id_grows_the_cover_it_always_did() {
        // The hash a scene's terrain has always had (a renderer id is far below 2^24), written out as it was.
        for id in [0u32, 1, 3, 15, 4095] {
            for (kind, cx, cz) in [(132u8, 0, 0), (200, -3, 7), (255, 1000, -1000)] {
                let old = mix(u64::from(id) << 40 ^ u64::from(kind) << 32 ^ (cx as u32 as u64) << 16 ^ (cz as u32 as u64));
                assert_eq!(cell_seed(u64::from(id), u16::from(kind), cx, cz), old, "terrain {id}, cell {cx} {cz}");
            }
        }
        let ground = Plain { revision: 4 };
        let by_id = grown(&mut GroundCover::default(), 3, None, &ground);
        assert!(by_id.iter().all(|(f, _)| (f.position.y - 2.0).abs() < 1e-6), "on the ground");
        let seeded = grown(&mut GroundCover::default(), 3, Some(3), &ground);
        assert!(by_id.len() > 100, "{} instances", by_id.len());
        assert_eq!(by_id, seeded, "update is update_seeded with the id as the key");
    }

    #[test]
    fn a_tile_grows_the_same_cover_in_whichever_slot_it_comes_back() {
        let ground = Plain { revision: 1 };
        let place = streamed_seed_key(Vec3::new(1400.3, 5.0, 2100.0));
        assert_eq!(place, streamed_seed_key(Vec3::new(1399.8, -40.0, 2099.6)), "to the metre; height is no part of it");
        assert_ne!(place, streamed_seed_key(Vec3::new(2400.0, 5.0, 2100.0)));
        assert_ne!(place, streamed_seed_key(Vec3::new(2100.0, 5.0, 1400.0)), "x and z are not interchangeable");
        let mut cover = GroundCover::default();
        let in_slot_1 = grown(&mut cover, 1, Some(place), &ground);
        let in_slot_7 = grown(&mut cover, 7, Some(place), &ground);
        assert!(!in_slot_1.is_empty());
        assert_eq!(in_slot_1, in_slot_7, "the same key in two slots");
        assert_ne!(grown(&mut cover, 2, None, &ground), grown(&mut cover, 5, None, &ground), "by id, slots differ");
        // Slot 1 reused by another tile (same revision, say): its cover is made again from the new key.
        let elsewhere = streamed_seed_key(Vec3::new(5400.0, 0.0, 2100.0));
        let reused = grown(&mut cover, 1, Some(elsewhere), &ground);
        assert_eq!(reused, grown(&mut GroundCover::default(), 9, Some(elsewhere), &ground));
        assert_ne!(reused, in_slot_1);
    }

    #[test]
    fn the_engine_seeds_a_streamed_tile_by_its_place_and_any_other_terrain_by_its_id() {
        // The engine's side, read from its source: submitting foliage needs a window and a GPU.
        let app = include_str!("app.rs");
        let submit = app.split_once("fn submit_foliage(").expect("submit_foliage exists").1;
        let submit = &submit[..submit.find("\n    }\n").unwrap_or(submit.len())];
        let seed = submit.split_once("let seed_key").expect("a seed key per terrain").1;
        let seed = &seed[..seed.find(';').unwrap_or(seed.len())];
        assert!(seed.contains("Streamed>") && seed.contains("streamed_seed_key("), "a tile's slot changes per visit");
        assert!(submit.contains("update_seeded(") && submit.contains(".update(terrain_id"), "the rest as always");
    }

    #[test]
    fn the_hash_spreads_and_repeats() {
        let a: Vec<f32> = (0..1000).map(|i| unit(mix(i))).collect();
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        assert!((mean - 0.5).abs() < 0.05, "{mean}");
        assert!(a.iter().all(|v| (0.0..1.0).contains(v)));
        assert_eq!(unit(mix(42)), unit(mix(42)));
    }

    #[test]
    fn byte_kinds_seed_as_before_and_wide_kinds_their_own_cells() {
        // The seed byte kinds had, so every existing cover kind grows the same instances.
        let old = |t: u32, k: u8, cx: i32, cz: i32| {
            mix(u64::from(t) << 40 ^ u64::from(k) << 32 ^ (cx as u32 as u64) << 16 ^ (cz as u32 as u64))
        };
        for (t, k, cx, cz) in [(0, 25, 0, 0), (3, 128, -4, 9), (17, 255, 250, -1)] {
            assert_eq!(cell_seed(u64::from(t), u16::from(k), cx, cz), old(t, k, cx, cz));
        }
        // A wide kind is not its low byte, nor a neighbouring terrain's kind.
        assert_ne!(cell_seed(4, 300, 1, 2), cell_seed(4, 44, 1, 2));
        assert_ne!(cell_seed(4, 44 + 256, 1, 2), cell_seed(5, 44, 1, 2));
        assert_ne!(cell_seed(4, 300, 1, 2), cell_seed(4, 301, 1, 2));
        // A terrain id's wide kind seeds as it did before tiles had places.
        assert_eq!(cell_seed(4, 300, 1, 2), mix(mix(4 << 40 ^ 300 << 32 ^ 1 << 16 ^ 2) ^ 300));
        // A tile's place (a key past 2^24) keeps the wide-kind mix too: without it, the kind's high byte and the key's
        // low bit meet at bit 40, and the high bits mixed in after are the same for both.
        let place = streamed_seed_key(Vec3::new(1400.0, 0.0, 2100.0));
        assert_ne!(place >> 24, 0);
        assert_ne!(cell_seed(place, 44 + 256, 1, 2), cell_seed(place ^ 1, 44, 1, 2));
        assert_ne!(cell_seed(place, 300, 1, 2), cell_seed(place, 44, 1, 2));
    }

    #[test]
    fn copies_halve_per_doubling_and_cells_rebuild_each_half_doubling() {
        assert_eq!([band(0.0), band(BAND_NEAR), band(BAND_NEAR + 0.1), band(2.0 * BAND_NEAR), band(4.0 * BAND_NEAR)], [0, 0, 1, 2, 4]);
        assert_eq!(band(1.0e6), 16, "capped");
        assert_eq!((keep_at(1.0), keep_at(BAND_NEAR), keep_at(4.0 * BAND_NEAR)), (1.0, 1.0, 0.25));
        assert!((widen(0.25) - 2.0).abs() < 1e-6 && widen(0.01) == MOST_WIDEN && widen(1.0) == 1.0);
        // A band's outer cells fade out over its last HANDOVER metres, a far band's inner ones fade in over its first.
        assert_eq!(cell_fade(10.0, 100.0, 0.0), 0.0, "deep inside the band: no hand-over");
        assert_eq!(cell_fade(30.0, 40.0, 0.0), 40.0 - 0.5 * HANDOVER, "near the radius: out");
        assert_eq!(cell_fade(33.0, 90.0, 32.0), -(32.0 + 0.5 * HANDOVER), "near the inner radius: in");
    }

    #[test]
    fn a_far_band_starts_at_its_inner_radius_and_rises_out_of_the_ground() {
        let ground = Plain { revision: 1 };
        let entry: ProjectEntry = serde_json::from_value(serde_json::json!({
            "kind": 132, "name": "grass far", "source": "g.gltf", "primitives": [0],
            "brush": {"max_tilt_deg": 10.0},
            "ground_cover": {"density": 0.5, "radius": 90.0, "inner": 30.0, "align_to_ground": true}}))
        .unwrap();
        let palette = std::collections::BTreeMap::from([(132, entry)]);
        let eye = Vec3::new(64.0, 2.0, 64.0);
        let mut cover = GroundCover::default();
        for _ in 0..8 {
            cover.update(1, &ground, &palette, eye, None);
        }
        let part = BatchPart {
            vertex_offset: 1,
            index_offset: 0,
            index_count: 30,
            material_id: 0,
            local: Mat4::IDENTITY,
            near: 0.0,
            far: 0.0,
            casts_shadow: false,
            shadow_far: 0.0,
        };
        let mut parts = vec![None; 133];
        parts[132] = Some(vec![part]);
        let mut batches = CoverBatches::default();
        batches.begin_frame();
        let copies = batches.terrain(1, &cover, &palette, &parts, Mat4::IDENTITY, eye);
        batches.end_frame();
        assert!(copies > 0, "the far band draws beyond its inner radius");
        let nearest = batches
            .set
            .iter()
            .flat_map(|(_, b)| b.placements.iter())
            .map(|m| (m.w_axis.x - eye.x).hypot(m.w_axis.z - eye.z))
            .fold(f32::MAX, f32::min);
        assert!(nearest >= 30.0 - 0.5 * HANDOVER, "nothing inside the inner radius' margin: nearest copy {nearest} m");
        assert!(
            batches.set.iter().any(|(_, b)| b.fade == -(30.0 + 0.5 * HANDOVER)),
            "the cells at the inner radius dither in"
        );
    }

    #[test]
    fn cover_cells_become_batches_thinned_by_band_and_removed_when_they_leave() {
        let ground = Plain { revision: 1 };
        let palette = grass();
        let mut cover = GroundCover::default();
        for _ in 0..8 {
            cover.update(1, &ground, &palette, Vec3::new(64.0, 2.0, 64.0), None);
        }
        let part = BatchPart {
            vertex_offset: 1,
            index_offset: 0,
            index_count: 30,
            material_id: 0,
            local: Mat4::IDENTITY,
            near: 0.0,
            far: 0.0,
            casts_shadow: false,
            shadow_far: 0.0,
        };
        let mut parts = vec![None; 133];
        parts[132] = Some(vec![part]);
        let mut batches = CoverBatches::default();
        batches.begin_frame();
        let copies = batches.terrain(1, &cover, &palette, &parts, Mat4::IDENTITY, Vec3::new(64.0, 2.0, 64.0));
        batches.end_frame();
        let all: usize = cover.instances(1).len();
        assert!(copies > 0 && (copies as usize) < all, "{copies} of {all}: far cells thinned");
        assert!(batches.set.iter().all(|(id, b)| id >> 56 == 0xF1 && !b.placements.is_empty()));
        // The batches hold every copy that draws, and no other.
        let rule = palette[&132].ground_cover.as_ref().unwrap();
        let draws = |c: &&Cover| drawn_scale(c, Vec3::new(64.0, 2.0, 64.0), rule.radius, rule.inner).is_some();
        assert_eq!(copies as usize, cover.instances(1).iter().filter(draws).count());
        let first = batches.set.len();
        let slots: usize = batches.set.iter().map(|(_, b)| b.placements.len()).sum();
        assert!(slots as i64 <= SLOTS_SET_PER_FRAME + 10_000, "a frame's sets stay near its budget");
        // Held while the eye stays within the step and no cell comes or goes, also when another terrain's batches go.
        let eye = Vec3::new(64.0, 2.0, 64.0);
        batches.begin_frame();
        batches.live.insert(cover_batch_id(2, 132, 0, 0), (0, 0, 1));
        assert_eq!(batches.hold(1, &cover, Mat4::IDENTITY, eye + Vec3::X * 0.4), Some(copies));
        batches.end_frame();
        assert!(batches.set.is_empty());
        assert_eq!(batches.remove, [cover_batch_id(2, 132, 0, 0)]);
        batches.begin_frame();
        assert_eq!(batches.hold(1, &cover, Mat4::IDENTITY, eye + Vec3::X * 0.6), None, "the eye went on");
        cover.terrains.get_mut(&1).unwrap().changes += 1;
        assert_eq!(batches.hold(1, &cover, Mat4::IDENTITY, eye), None, "a cell came or went");
        cover.terrains.get_mut(&1).unwrap().changes -= 1;
        batches.terrain(1, &cover, &palette, &parts, Mat4::IDENTITY, eye);
        batches.end_frame();
        // The same frame again: nothing to send. Far away: everything removed.
        batches.begin_frame();
        batches.terrain(1, &cover, &palette, &parts, Mat4::IDENTITY, Vec3::new(64.0, 2.0, 64.0));
        batches.end_frame();
        assert!(batches.set.is_empty() && batches.remove.is_empty());
        batches.begin_frame();
        batches.end_frame();
        assert_eq!(batches.remove.len(), first);
        batches.begin_frame();
        assert_eq!(batches.hold(1, &cover, Mat4::IDENTITY, eye), None, "its batches are gone");
        // Cell ids never collide across kind, terrain or cell.
        assert_ne!(cover_batch_id(1, 200, 3, 4), cover_batch_id(1, 200, 4, 3));
        assert_ne!(cover_batch_id(1, 200, 3, 4), cover_batch_id(2, 200, 3, 4));
        assert_ne!(cover_batch_id(1, 200, 3, 4), cover_batch_id(1, 201, 3, 4));
    }

    /// Flat ground 2 m up, 128 m square, all layer 0, under water `depth` deep west of x = 64 and dry east of it.
    struct Pool {
        depth: f32,
    }

    impl Ground for Pool {
        fn edit_revision(&self) -> u64 {
            1
        }

        fn world_size(&self) -> [f32; 2] {
            [128.0, 128.0]
        }

        fn cell_size(&self) -> f32 {
            2.0
        }

        fn world_height_at(&self, _x: f32, _z: f32) -> f32 {
            2.0
        }

        fn layer_weight(&self, _x: f32, _z: f32, layer: u8) -> f32 {
            if layer == 0 { 1.0 } else { 0.0 }
        }

        fn water_depth(&self, x: f32, _z: f32) -> f32 {
            if x < 64.0 { self.depth } else { 0.0 }
        }
    }

    /// The copies `palette`'s kind 132 grows over a whole [`Pool`] `depth` deep: (west, in the water; east, dry).
    fn pool_grown(palette: &std::collections::BTreeMap<u16, ProjectEntry>, depth: f32) -> (usize, usize) {
        let (mut wet, mut dry) = (0, 0);
        for cz in 0..8 {
            for cx in 0..8 {
                for c in generate(7, &Pool { depth }, 132, &palette[&132], 0.2, cx, cz, None, glam::Vec2::ZERO) {
                    if c.instance.position.x < 64.0 {
                        wet += 1;
                    } else {
                        dry += 1;
                    }
                }
            }
        }
        (wet, dry)
    }

    #[test]
    fn nothing_grows_under_water_deeper_than_its_kind_stands_in() {
        let sward = grass();
        let mut reeds = grass();
        reeds.get_mut(&132).unwrap().ground_cover.as_mut().unwrap().max_water_depth_m = Some(1.2);
        let full = 0.2 * density_scale();
        let at = |palette: &std::collections::BTreeMap<u16, ProjectEntry>, depth: f32| {
            density_at(&Pool { depth }, 132, &palette[&132], 10.0, 10.0, glam::Vec2::ZERO)
        };
        assert_eq!(at(&sward, 0.0), full, "dry");
        assert_eq!(at(&sward, SWARD_WATER_DEPTH_M), full, "a sward at its limit");
        assert_eq!(at(&sward, 0.12), 0.0, "and none deeper");
        assert_eq!(at(&reeds, 1.2), full, "reeds at 1.2 m");
        assert_eq!(at(&sward, 1.2), 0.0, "where the sward grows none");
        assert_eq!(at(&reeds, 1.22), 0.0, "and none deeper");
        // generate() agrees: the wet half grows only within the kind's depth, the dry half as ever.
        let (wet, dry) = pool_grown(&sward, 0.0);
        assert!(wet > 1000 && dry > 1000, "{wet} {dry}");
        assert_eq!(pool_grown(&sward, SWARD_WATER_DEPTH_M), (wet, dry), "at the limit: all kept");
        assert_eq!(pool_grown(&sward, 0.12), (0, dry), "deeper: none in the water");
        assert_eq!(pool_grown(&reeds, 1.2), (wet, dry), "reeds stand at 1.2 m");
        assert_eq!(pool_grown(&sward, 1.2), (0, dry), "where wet sward doesn't");
        assert_eq!(pool_grown(&reeds, 1.22), (0, dry));
    }

    #[test]
    fn a_tile_without_a_water_map_grows_what_it_always_did() {
        let palette = grass();
        let key = |c: &Cover| (c.instance.position.x.to_bits(), c.instance.position.z.to_bits());
        for (cx, cz) in [(0, 0), (3, 5), (7, 7)] {
            let plain = generate(7, &Plain { revision: 1 }, 132, &palette[&132], 0.2, cx, cz, None, glam::Vec2::ZERO);
            let dry = generate(7, &Pool { depth: 0.0 }, 132, &palette[&132], 0.2, cx, cz, None, glam::Vec2::ZERO);
            assert!(!plain.is_empty());
            assert_eq!(plain.iter().map(key).collect::<Vec<_>>(), dry.iter().map(key).collect::<Vec<_>>());
        }
    }

    #[test]
    fn the_density_a_click_reads_is_the_density_grown() {
        let ground = Plain { revision: 1 };
        let flat = grass();
        assert_eq!(density_at(&ground, 132, &flat[&132], 10.0, 10.0, glam::Vec2::ZERO), 0.2 * density_scale());
        assert_eq!(density_at(&ground, 132, &flat[&132], 10.0, 10.0, glam::Vec2::ONE), 0.2 * density_scale(), "no drifts");
        let mut palette = grass();
        palette.get_mut(&132).unwrap().ground_cover.as_mut().unwrap().clump = Some(12.0);
        let mut cover = GroundCover::default();
        let centre = Vec3::new(64.0, 2.0, 64.0);
        for _ in 0..8 {
            cover.update(3, &ground, &palette, centre, None);
        }
        assert_eq!(cover.focus(3), Some(centre));
        // Every cell within 24 m of the centre (whole), against the rule integrated over the same ground.
        let (mut grown, mut expected) = (0.0f32, 0.0f32);
        let step = CELL / 16.0;
        for ((kind, cx, cz), cell) in cover.cells(3) {
            if cell_distance(cx, cz, centre) > 24.0 {
                continue;
            }
            grown += cell.len() as f32;
            for j in 0..16 {
                for i in 0..16 {
                    let (x, z) = ((cx as f32 + (i as f32 + 0.5) / 16.0) * CELL, (cz as f32 + (j as f32 + 0.5) / 16.0) * CELL);
                    expected += density_at(&ground, kind, &palette[&kind], x, z, glam::Vec2::ZERO) * step * step;
                }
            }
        }
        assert!(grown > 100.0 && (grown - expected).abs() < 0.15 * expected, "{grown} grown, {expected} by the rule");
    }

    #[test]
    fn a_copy_draws_thinned_widened_and_sunk_as_the_batches_draw_it() {
        let copy = |x: f32, rank: f32| Cover {
            instance: PaintedFoliage { kind: 132, position: Vec3::new(x, 0.0, 0.0), yaw: 0.0, tilt: 0.0, scale: 2.0 },
            rotation: Quat::IDENTITY,
            rank,
        };
        assert_eq!(drawn_scale(&copy(1.0, 0.99), Vec3::ZERO, 400.0, 0.0), Some(Vec3::splat(2.0)), "every copy near the centre");
        let far = 4.0 * BAND_NEAR;
        assert_eq!(drawn_scale(&copy(far, 0.3), Vec3::ZERO, 400.0, 0.0), None, "a quarter kept that far");
        assert_eq!(drawn_scale(&copy(far, 0.2), Vec3::ZERO, 400.0, 0.0), Some(Vec3::new(4.0, 2.0, 4.0)), "widened twice");
        assert_eq!(drawn_scale(&copy(far, 0.0), Vec3::ZERO, far, 0.0).map(|s| s.y), Some(2.0), "whole at the radius");
        assert_eq!(drawn_scale(&copy(far + HANDOVER, 0.0), Vec3::ZERO, far, 0.0), None, "gone past its margin");
        // A far band: nothing inside its inner radius' margin, whole height from there, thinned from where it starts.
        assert_eq!(drawn_scale(&copy(10.0, 0.0), Vec3::ZERO, 400.0, 30.0), None, "inside the inner radius");
        assert_eq!(drawn_scale(&copy(30.0, 0.0), Vec3::ZERO, 400.0, 30.0).map(|s| s.y), Some(2.0), "whole at it");
    }

    #[test]
    fn a_terrain_grows_cover_only_on_its_own_ground() {
        let ground = Plain { revision: 1 };
        let palette = grass();
        let mut cover = GroundCover::default();
        // 200 m east of the 128 m square: past the 40 m radius of every cell it owns.
        for _ in 0..4 {
            cover.update(1, &ground, &palette, Vec3::new(328.0, 2.0, 64.0), None);
        }
        assert_eq!(cover.terrains[&1].cells.len(), 0, "no cells kept round an eye off this terrain");
        // At its east edge: only its own cells, none past x = 128.
        cover.update(1, &ground, &palette, Vec3::new(130.0, 2.0, 64.0), None);
        assert!(!cover.terrains[&1].cells.is_empty());
        assert!(cover.terrains[&1].cells.keys().all(|&(_, cx, cz)| (0..8).contains(&cx) && (0..8).contains(&cz)));
    }

    #[test]
    fn clumped_kinds_grow_in_drifts_that_follow_the_world() {
        // Smooth: neighbours a metre apart differ little; spread over 0..1; the same at the same world point.
        let samples: Vec<f32> = (0..400).map(|i| patch_noise(i as f32 * 0.37, 5.0, 9)).collect();
        assert!(samples.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(samples.iter().cloned().fold(0.0, f32::max) > 0.7 && samples.iter().cloned().fold(1.0, f32::min) < 0.3);
        assert!((patch_noise(3.0, 4.0, 9) - patch_noise(3.05, 4.0, 9)).abs() < 0.05);
        assert_ne!(patch_noise(3.0, 4.0, 9), patch_noise(3.0, 4.0, 10), "each kind its own drifts");
        // A clumped kind keeps about half its candidates, in patches; unclumped grows as before.
        let ground = Plain { revision: 1 };
        let mut palette = grass();
        let plain = grown(&mut GroundCover::default(), 3, None, &ground).len();
        let entry = palette.get_mut(&132).unwrap();
        entry.ground_cover.as_mut().unwrap().clump = Some(12.0);
        let mut cover = GroundCover::default();
        for _ in 0..8 {
            cover.update(3, &ground, &palette, Vec3::new(64.0, 2.0, 64.0), None);
        }
        let clumped = cover.instances(3).len();
        assert!(clumped * 4 > plain && clumped * 4 < plain * 3, "{clumped} of {plain}");
        assert_eq!((drift(0.0), drift(1.0)), (0.0, 1.0));
    }
}
