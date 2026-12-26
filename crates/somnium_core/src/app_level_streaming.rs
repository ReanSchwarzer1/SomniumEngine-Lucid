//! Streamed levels of detail (`SOMNIUM_LEVELS_NEAR`, lane engine, 26 Dec 2026): a level's meshes come into the
//! geometry pool as the eye nears the distances the level shows at, and leave a little behind them. `lod_group.rs`
//! draws the nearest level that is in meanwhile, so nothing is missing and tracing sees what is drawn.
use super::*;
use crate::cell_streaming::{self as cells, LevelUse};
use crate::lod_group::{LEVELS_NEAR, LodGroupComponent, span_of};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

impl<G: GameApp> Engine<G> {
    /// Note where each model of an installed cell is shown. Returned: the entities whose level's model is not in the
    /// pool; they get their meshes from [`Self::stream_levels`] as the eye nears, not from the install.
    pub(super) fn track_levels(
        &mut self,
        cell: usize,
        entities: &[Entity],
        drawn: &BTreeMap<String, HashSet<usize>>,
        named: &HashMap<String, PathBuf>,
        levelled: &HashSet<String>,
    ) -> HashSet<Entity> {
        let world = &self.world;
        let mut children: HashMap<Entity, Vec<Entity>> = HashMap::new();
        for &entity in entities {
            if let Some(parent) = world.get::<Parent>(entity) {
                children.entry(parent.entity).or_default().push(entity);
            }
        }
        // By source: each level that draws it. Then the sources drawn outside those levels after all (an edit).
        let mut uses: HashMap<&str, Vec<LevelUse>> = HashMap::new();
        let mut in_levels: HashSet<Entity> = HashSet::new();
        for &root in entities {
            let Some(group) = world.get::<LodGroupComponent>(root).filter(|g| g.enabled) else { continue };
            let (Some(at), None) = (world.get::<Transform>(root), world.get::<Parent>(root)) else { continue };
            let mut levels = children.get(&root).cloned().unwrap_or_default();
            levels.sort_by_key(|e| world.get::<crate::Name>(*e).map_or_else(String::new, |n| n.as_str().to_owned()));
            let count = levels.len();
            for (index, level) in levels.into_iter().enumerate() {
                let (from, to) = span_of(group.distances, index, count);
                let mut all = vec![level];
                let mut i = 0;
                while i < all.len() {
                    all.extend(children.get(&all[i]).into_iter().flatten());
                    i += 1;
                }
                let mut by_source: HashMap<&str, Vec<Entity>> = HashMap::new();
                for entity in all {
                    if let Some(mesh) = world.get::<crate::ImportedMesh>(entity).filter(|m| levelled.contains(&m.source)) {
                        by_source.entry(mesh.source.as_str()).or_default().push(entity);
                        in_levels.insert(entity);
                    }
                }
                for (source, entities) in by_source {
                    let shown = false;
                    uses.entry(source).or_default().push(LevelUse { cell, at: at.translation, from, to, entities, shown });
                }
            }
        }
        for &entity in entities {
            if let Some(mesh) = world.get::<crate::ImportedMesh>(entity).filter(|_| !in_levels.contains(&entity)) {
                uses.remove(mesh.source.as_str());
            }
        }
        let mut away = HashSet::new();
        let streamer = &mut self.cell_streamer;
        for (source, path) in named {
            let model = streamer.levels.entry(path.clone()).or_default();
            model.parts.extend(drawn.get(source).into_iter().flatten());
            match uses.remove(source.as_str()) {
                Some(mut levels) => {
                    let shown = self.imported_uploads.contains(path);
                    for level in &mut levels {
                        level.shown = shown;
                        if !shown {
                            away.extend(level.entities.iter().copied());
                        }
                    }
                    model.uses.append(&mut levels);
                }
                None => model.uses.push(LevelUse {
                    cell,
                    at: glam::Vec3::ZERO,
                    from: 0.0,
                    to: f32::INFINITY,
                    entities: Vec::new(),
                    shown: true,
                }),
            }
        }
        away
    }

    /// Once a frame: take in the models read for their levels, within a frame's budget; and four times a second go
    /// through every model's distance, read the nearest wanted ones, and let go of those left behind.
    pub(super) fn stream_levels(&mut self, eye: glam::Vec3) {
        let started = std::time::Instant::now();
        let mut landed = false;
        let reading: Vec<PathBuf> = self.cell_streamer.level_reads.keys().cloned().collect();
        for path in reading {
            if landed && started.elapsed() >= super::cell_streaming_host::FRAME_BUDGET {
                break;
            }
            let read = match self.cell_streamer.level_reads[&path].try_recv() {
                Ok(read) => read,
                Err(std::sync::mpsc::TryRecvError::Empty) => continue,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
            };
            self.cell_streamer.level_reads.remove(&path);
            // Its cells may have gone meanwhile.
            let Some(model) = self.cell_streamer.levels.get_mut(&path) else { continue };
            let Some((scene, prepared)) = read else {
                warn!(source = %path.display(), "World cells: a level's model did not read; its coarser level stays");
                model.failed = true;
                continue;
            };
            let parts = model.parts.clone();
            self.upload_streamed_source(&path, &parts, &scene, prepared);
            cells::free_elsewhere(scene);
            landed = true;
        }
        let due = self.cell_streamer.levels_checked.is_none_or(|t| t.elapsed() >= cells::LEVELS_EVERY);
        if landed || due {
            self.cell_streamer.levels_checked = Some(started);
            self.check_levels(eye);
        }
        // What a settled still waits for, beside the cells.
        self.cell_streamer.queued += self.cell_streamer.levels_waiting;
    }

    fn check_levels(&mut self, eye: glam::Vec3) {
        let (mut restore, mut wanted, mut behind) = (Vec::new(), Vec::new(), Vec::new());
        for (path, model) in &mut self.cell_streamer.levels {
            let out = model.out(eye);
            let is_in = self.imported_uploads.contains(path);
            if is_in && out > *LEVELS_NEAR + cells::LEVELS_KEEP {
                behind.push(path.clone());
            } else if is_in {
                for level in model.uses.iter_mut().filter(|level| !level.shown) {
                    level.shown = true;
                    restore.extend(level.entities.iter().copied());
                }
            } else if out <= *LEVELS_NEAR && !model.failed {
                wanted.push((out, path.clone()));
            }
        }
        if !restore.is_empty() {
            self.restore_entity_gpu(&restore);
        }
        self.cell_streamer.levels_waiting = wanted.len();
        // Where a level shows and is not in, its group draws another meanwhile: a launch's proof counts these.
        let late = wanted.iter().filter(|(out, _)| *out <= 0.0).count();
        if late > 0 {
            info!(late, waiting = wanted.len(), "World cells: levels shown late");
        }
        wanted.retain(|(_, path)| !self.cell_streamer.level_reads.contains_key(path));
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let room = cells::LEVEL_READERS.saturating_sub(self.cell_streamer.level_reads.len());
        for (_, path) in wanted.drain(..room.min(wanted.len())) {
            self.start_level_read(path);
        }
        // Behind: in batches, for each waits for the GPU, and not while a level is still to come, whose group may be
        // drawing one of these in its place; at once when the pool is nearly full.
        let now = std::time::Instant::now();
        let rested = self.cell_streamer.levels_released.is_none_or(|t| now.duration_since(t).as_secs() >= 5);
        if behind.is_empty() || !(self.pool_pressed() || (rested && self.cell_streamer.levels_waiting == 0)) {
            return;
        }
        self.cell_streamer.levels_released = Some(now);
        let pinned = self.scene_sources();
        behind.retain(|path| !pinned.contains(path));
        for path in &behind {
            // One that did not fit whole is not asked for again: nothing shows it now.
            self.cell_streamer.short.remove(path);
            let Some(model) = self.cell_streamer.levels.get_mut(path) else { continue };
            for level in &mut model.uses {
                level.shown = false;
                for &entity in &level.entities {
                    let _ = self.world.remove_component::<MeshComponent>(entity);
                }
            }
        }
        let (sources, meshes, textures) = self.release_sources(behind);
        info!(sources, meshes, textures, "World cells: released levels left behind");
    }

    fn start_level_read(&mut self, path: PathBuf) {
        let Some(parts) = self.cell_streamer.levels.get(&path).map(|model| model.parts.clone()) else { return };
        let compressing =
            self.render_ctx.as_ref().is_some_and(somnium_renderer::SomniumRenderer::imported_compression);
        somnium_asset::share_decoded_images(cells::image_share_bytes());
        let gate = self.cell_streamer.gate.clone();
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        self.cell_streamer.level_reads.insert(path.clone(), receive);
        std::thread::spawn(move || {
            let _turn = gate.take();
            let read = somnium_asset::load_gltf_streamed(&path, Some(&parts)).ok().map(|mut scene| {
                somnium_asset::weld_doubles(&mut scene);
                let prepared = somnium_renderer::SomniumRenderer::prepare_scene_for(&scene, Some(&parts), compressing);
                (scene, prepared)
            });
            let _ = send.send(read);
        });
    }
}
