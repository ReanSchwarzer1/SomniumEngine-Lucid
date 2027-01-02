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
            streamer.levels_again = true;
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
                    model.fresh |= !shown;
                    model.held |= shown;
                    model.uses.append(&mut levels);
                }
                None => {
                    model.held = true;
                    let (at, from, to) = (glam::Vec3::ZERO, 0.0, f32::INFINITY);
                    model.uses.push(LevelUse { cell, at, from, to, entities: Vec::new(), shown: true });
                }
            }
        }
        away
    }

    /// Once a frame: take in the models read for their levels, within a frame's budget. The list of all models is gone
    /// through only where something may have changed: the eye has moved, a cell came in, models are still to come.
    pub(super) fn stream_levels(&mut self, eye: glam::Vec3) {
        let started = std::time::Instant::now();
        let mut landed = Vec::new();
        let reading: Vec<PathBuf> = self.cell_streamer.level_reads.keys().cloned().collect();
        for path in reading {
            if !landed.is_empty() && started.elapsed() >= super::cell_streaming_host::FRAME_BUDGET {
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
            landed.push(path);
        }
        let mut restore = Vec::new();
        for path in &landed {
            if let Some(model) = self.cell_streamer.levels.get_mut(path) {
                restore.append(&mut model.show());
            }
        }
        if !restore.is_empty() {
            self.restore_entity_gpu(&restore);
        }
        let streamer = &self.cell_streamer;
        let rested = streamer.levels_checked.is_none_or(|t| t.elapsed() >= cells::LEVELS_EVERY);
        let moved = streamer.levels_eye.is_none_or(|at| at.distance(eye) >= cells::LEVELS_STEP);
        if rested && (moved || streamer.levels_again) {
            self.cell_streamer.levels_checked = Some(started);
            self.cell_streamer.levels_eye = Some(eye);
            self.check_levels(eye);
        }
        while self.cell_streamer.level_reads.len() < cells::LEVEL_READERS
            && let Some(path) = self.cell_streamer.level_queue.pop()
        {
            self.start_level_read(path);
        }
        // What a settled still waits for, beside the cells.
        self.cell_streamer.queued += self.cell_streamer.level_queue.len() + self.cell_streamer.level_reads.len();
    }

    fn check_levels(&mut self, eye: glam::Vec3) {
        let (mut restore, mut wanted, mut behind, mut late) = (Vec::new(), Vec::new(), Vec::new(), 0);
        // With the pool nearly full nothing is kept beyond its own distance: after a jump of 160 m the old place still
        // lay within near and keep together, and the new one was left out for want of room (1 Jan 2027).
        let stays = *LEVELS_NEAR + if self.pool_pressed() { 0.0 } else { cells::LEVELS_KEEP };
        for (path, model) in &mut self.cell_streamer.levels {
            let out = model.out(eye);
            // Near and drawn, or far and not in: nearly all of them, told without looking the model up.
            if (out <= stays && !model.fresh) || (out > *LEVELS_NEAR && !model.held) {
                continue;
            }
            let is_in = self.imported_uploads.contains(path);
            if is_in && out > stays {
                behind.push(path.clone());
            } else if is_in {
                restore.append(&mut model.show());
            } else if out <= *LEVELS_NEAR && !model.failed {
                late += usize::from(out <= 0.0);
                if !self.cell_streamer.level_reads.contains_key(path) {
                    wanted.push((out, path.clone()));
                }
            } else {
                model.held = false;
            }
        }
        if !restore.is_empty() {
            self.restore_entity_gpu(&restore);
        }
        // Where a level shows and is not in, its group draws another meanwhile: a launch's proof counts these.
        if late > 0 {
            info!(late, waiting = wanted.len(), "World cells: levels shown late");
        }
        // The nearest is read first: taken from the end.
        wanted.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.cell_streamer.level_queue = wanted.into_iter().map(|(_, path)| path).collect();
        let coming = !self.cell_streamer.level_queue.is_empty() || !self.cell_streamer.level_reads.is_empty();
        self.cell_streamer.levels_again = coming || !behind.is_empty();
        // Behind: in batches, for each waits for the GPU, and not while a level is still to come, whose group may be
        // drawing one of these in its place; at once when the pool is nearly full.
        let now = std::time::Instant::now();
        let rested = self.cell_streamer.levels_released.is_none_or(|t| now.duration_since(t).as_secs() >= 5);
        if behind.is_empty() || !(self.pool_pressed() || (rested && !coming)) {
            return;
        }
        self.cell_streamer.levels_released = Some(now);
        self.cell_streamer.levels_again = coming;
        let pinned = self.scene_sources();
        behind.retain(|path| !pinned.contains(path));
        for path in &behind {
            // One that did not fit whole is not asked for again: nothing shows it now.
            self.cell_streamer.short.remove(path);
            let Some(model) = self.cell_streamer.levels.get_mut(path) else { continue };
            (model.fresh, model.held) = (true, false);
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
                let prepared = somnium_renderer::SomniumRenderer::prepare_streamed_scene(&scene, Some(&parts), compressing);
                // Its stamp, for this level's upload to find (as `start_cell_read`).
                let _ = super::import_cache::SourceStamp::read(&path);
                (scene, prepared)
            });
            let _ = send.send(read);
        });
    }
}
