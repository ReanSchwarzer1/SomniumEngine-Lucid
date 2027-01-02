//! Host side of `somnium.CellStreaming` (`cell_streaming.rs`).
//!
//! A cell's reader thread parses the cell, then decodes every glTF source it draws that is not uploaded yet and
//! prepares it for upload (texture keys and cached BC7 chains, mesh clusters: `SomniumRenderer::prepare_scene_for`),
//! one source at a time. Each frame the main thread spends a few milliseconds on what has arrived: a source's GPU
//! writes, or a finished cell's entities (their meshes all cached by then, so installing is cheap). Cells leave by
//! despawning; their meshes stay cached for the next cell that uses them.
use super::*;
use crate::cell_streaming::{self as cells, CellStreamingComponent, Piece, SlotChoice, Streamed, TerrainSlot};
use somnium_renderer::terrain::TerrainSidecar;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Main-thread time a frame gives streaming once it has done one piece.
pub(super) const FRAME_BUDGET: std::time::Duration = std::time::Duration::from_millis(6);
/// The longest a first fill may hold the frame before the rest streams in as usual: 90 seconds. Launches where settled
/// counts and playable does not (looks, films) set `SOMNIUM_FIRST_FILL_SECONDS`, about 240-300: the fill reads with every
/// reader and nothing drawn, and ends by itself once nothing is left to read.
static FIRST_FILL_LIMIT: std::sync::LazyLock<std::time::Duration> = std::sync::LazyLock::new(|| {
    let seconds = std::env::var("SOMNIUM_FIRST_FILL_SECONDS").ok().and_then(|text| text.trim().parse().ok());
    std::time::Duration::from_secs(seconds.unwrap_or(90))
});
/// How long past [`FIRST_FILL_LIMIT`] the fill's readers may stay on for a near field not yet in: a near cell that
/// keeps failing, or a view that keeps moving, would keep them on through play (the 17 Dec review, readers-3).
const KEPT_READERS: std::time::Duration = std::time::Duration::from_secs(120);
/// How often a first fill asks for the palette kinds its tiles draw. The ask walks every kind of every tile in: after
/// each piece that arrived, it ran thousands of times in a fill.
const PALETTE_ASK: std::time::Duration = std::time::Duration::from_millis(250);
/// How often a first fill hands its staged uploads to the GPU and waits for them: often enough that the copies
/// staged in between stay small, not after every piece.
const FILL_FLUSH: std::time::Duration = std::time::Duration::from_millis(100);
/// Retired terrain slots made at the end of a first fill, for tiles that stream in later ([`Engine::warm_terrain_slots`]).
const SPARE_TERRAIN_SLOTS: usize = 4;

impl<G: GameApp> Engine<G> {
    /// Stream the cells of the scene's `somnium.CellStreaming` around this frame's view.
    pub(super) fn update_cell_streaming(&mut self) {
        // A scene open's `reset_scene_gpu` dropped every terrain: the slots recorded here are gone, or are the new
        // scene's, so they are forgotten and never retired.
        if let Some(resets) = self.renderer.as_ref().map(|renderer| renderer.scene_resets)
            && resets != self.cell_streamer.terrain_resets
        {
            self.cell_streamer.cell_terrains.clear();
            self.cell_streamer.free_terrains.clear();
            self.cell_streamer.terrain_resets = resets;
        }
        let Some(owner) = self.world.entities_with::<CellStreamingComponent>().next() else {
            if self.cell_streamer.key.is_some() {
                self.reset_cell_streaming();
            }
            return;
        };
        let Some(settings) = self.world.get::<CellStreamingComponent>(owner).cloned() else {
            return;
        };
        let manifest = match self.imported_source_path(&settings.manifest) {
            Ok(path) => path,
            Err(error) => {
                let status = format!("Manifest: {error}");
                // Loud once, not every frame: the world has no cells (sky only), and launch checks count this line.
                if self.world.get::<CellStreamingComponent>(owner).is_some_and(|c| c.status != status) {
                    tracing::error!("cells: manifest gives no cells: {status}");
                    self.report_no_cells(&error);
                }
                self.set_cell_status(owner, status);
                return;
            }
        };
        let key = Some((owner, manifest.clone()));
        if self.cell_streamer.key != key {
            self.reset_cell_streaming();
            self.cell_streamer.key = key;
            match cells::read_manifest(&manifest) {
                Ok(list) => {
                    if list.is_empty() {
                        tracing::error!("cells: manifest gives no cells: {} lists none", manifest.display());
                        self.report_no_cells(&format!("{} lists none", manifest.display()));
                    }
                    self.cell_streamer.cells = list;
                }
                Err(error) => {
                    // The world stays empty (sky only): said once, as the key is set; launch checks count this line.
                    tracing::error!("cells: manifest gives no cells: {error}");
                    self.report_no_cells(&error);
                    self.set_cell_status(owner, error);
                    return;
                }
            }
        }

        // Something else removed a cell's entities (Stop putting the world back, a scene open): forget that cell.
        let gone: Vec<usize> = self
            .cell_streamer
            .loaded
            .iter()
            .filter(|(_, entities)| entities.first().is_some_and(|e| !self.world.is_alive(*e)))
            .map(|(index, _)| *index)
            .collect();
        for index in gone {
            self.unload_cell(index);
        }

        // The camera, unless the view is pinned (a protagonist switch's camera is up, crossing land nobody sees).
        let pinned = self.world.take_cache::<cells::Holds>();
        let focus = pinned.pinned().or_else(|| self.renderer.as_ref().map(|renderer| renderer.camera_pos));
        self.world.put_cache(pinned);
        let first_fill = !self.cell_streamer.filled;
        self.zone_begin("Cell schedule");
        // What a fill leaves is read by as many readers as the fill had until the view's near field is all in once:
        // four of them read the Great Stair's last dozen cells at a third of the pace (17 Dec 2026). At most
        // KEPT_READERS past the fill's limit, and not at all with SOMNIUM_LOAD_MEMO=0.
        let kept = somnium_renderer::imported_bc::memo()
            && !self.cell_streamer.near_settled
            && self.cell_streamer.fill_started.is_some_and(|started| started.elapsed() < FIRST_FILL_LIMIT.saturating_add(KEPT_READERS));
        let readers = if first_fill || kept { cells::fill_readers() } else { cells::READERS };
        self.schedule_cells(&settings, focus, readers);
        self.zone_end();
        if first_fill && !self.cell_streamer.reading.is_empty() {
            self.cell_streamer.filled = true;
            // Nothing is in yet (a scene just opened, Play just began): the view's own cells come in whole before the
            // world is shown, as behind a loading screen, rather than popping in a few a frame.
            let started = std::time::Instant::now();
            // The foliage palette is read beside the cells: the tiles that are in ask for their kinds as they land.
            self.cell_streamer.filling = true;
            let mut palette = false;
            // Where the fill's time goes: this thread's uploads and installs, its waits for the GPU, its waits for
            // the readers, and the palette's asks and uploads.
            let mut spent = [std::time::Duration::ZERO; 4];
            self.cell_streamer.spent = Default::default();
            let compressed = somnium_renderer::imported_bc::encoded();
            let prepared = somnium_renderer::imported_bc::prepared();
            let uploads = self.renderer.as_ref().map(|renderer| renderer.texture_upload_stats).unwrap_or_default();
            (self.cell_streamer.fill_started, self.cell_streamer.fill_counts) = (Some(started), (uploads, prepared));
            let mut asked: Option<std::time::Instant> = None;
            let mut flushed = std::time::Instant::now();
            // Round the readers without a frame budget, so all of them keep decoding while this thread uploads.
            while (!self.cell_streamer.reading.is_empty() || palette) && started.elapsed() < *FIRST_FILL_LIMIT {
                let round = std::time::Instant::now();
                if self.pump_cell_reads(usize::MAX) {
                    spent[0] += round.elapsed();
                    // Uploads stage CPU copies until a submit; a fill is many frames' uploads in one, so it flushes as
                    // it goes (a 7-window Tyffir peaked at 15.8 of 16 GB without this).
                    if flushed.elapsed() >= FILL_FLUSH
                        && let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref())
                    {
                        let flush = std::time::Instant::now();
                        ctx.queue.submit(std::iter::empty());
                        renderer.wait_gpu(ctx);
                        spent[1] += flush.elapsed();
                        flushed = std::time::Instant::now();
                    }
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    spent[2] += round.elapsed();
                }
                self.schedule_cells(&settings, focus, cells::fill_readers());
                // The tiles that are in ask for their kinds, and each read that has landed frees a reader for the
                // next kind's source: a few times a second, and at once when nothing else is left to wait for.
                let asking = std::time::Instant::now();
                self.pump_palette_reads(None);
                let idle = self.cell_streamer.reading.is_empty() && self.palette_reads.is_empty();
                if idle || asked.is_none_or(|at| at.elapsed() >= PALETTE_ASK) {
                    self.prefetch_foliage_palette();
                    asked = Some(std::time::Instant::now());
                }
                palette = !self.palette_reads.is_empty();
                spent[3] += asking.elapsed();
            }
            self.cell_streamer.filling = false;
            info!(
                cells = self.cell_streamer.loaded.len(),
                entities = self.cell_streamer.streamed_entities(),
                seconds = format!("{:.1}", started.elapsed().as_secs_f64()),
                uploading = format!("{:.1}", spent[0].as_secs_f64()),
                sources = format!("{:.1}", self.cell_streamer.spent[0].as_secs_f64()),
                installs = format!("{:.1}", self.cell_streamer.spent[1].as_secs_f64()),
                install_steps = format!(
                    "spawn {:.1} ground {:.1} gpu {:.1} world {:.1}",
                    self.cell_streamer.spent[2].as_secs_f64(),
                    self.cell_streamer.spent[3].as_secs_f64(),
                    self.cell_streamer.spent[4].as_secs_f64(),
                    self.cell_streamer.spent[5].as_secs_f64()
                ),
                textures_encoded = somnium_renderer::imported_bc::encoded().0 - compressed.0,
                encode_seconds = format!("{:.1}", somnium_renderer::imported_bc::encoded().1 - compressed.1),
                textures_keyed = somnium_renderer::imported_bc::prepared()[0] - prepared[0],
                textures_known = somnium_renderer::imported_bc::prepared()[1] - prepared[1],
                chains_unread = somnium_renderer::imported_bc::prepared()[2] - prepared[2],
                main_thread = self.main_thread_uploads(),
                palette = format!("{:.1}", spent[3].as_secs_f64()),
                gpu_wait = format!("{:.1}", spent[1].as_secs_f64()),
                readers_wait = format!("{:.1}", spent[2].as_secs_f64()),
                still_reading = self.cell_streamer.reading.len(),
                "World cells: first fill"
            );
            self.warm_terrain_slots(SPARE_TERRAIN_SLOTS);
        } else {
            self.pump_cell_reads(settings.cells_per_frame.max(1) as usize);
        }
        if let Some(eye) = focus.filter(|_| *crate::lod_group::LEVELS_NEAR > 0.0) {
            self.zone_begin("Cell levels");
            self.stream_levels(eye);
            self.zone_end();
        }
        if let Some(eye) = focus.filter(|_| somnium_renderer::picture_levels::on()) {
            self.zone_begin("Pictures");
            self.scan_pictures(eye);
            self.zone_end();
        }

        // Nothing is being read: the decoded images the readers shared are let go.
        if self.cell_streamer.reading.is_empty()
            && self.palette_reads.is_empty()
            && self.cell_streamer.level_reads.is_empty()
        {
            somnium_asset::share_decoded_images(0);
        }

        self.zone_begin("Cell evict");
        if let Some(eye) = focus.map(|eye| [eye.x, eye.z]) {
            if cells::is_jump(self.cell_streamer.eye_was, eye) {
                self.cell_streamer.jumped = Some(std::time::Instant::now());
            }
            self.cell_streamer.eye_was = Some(eye);
        }
        self.evict_cold_sources();
        self.zone_end();
        self.zone_begin("Cell rewear");
        self.rewear_retired_slot();
        self.zone_end();

        let streamer = &self.cell_streamer;
        let (loaded, pending, entities) = (
            u32::try_from(streamer.loaded.len()).unwrap_or(u32::MAX),
            u32::try_from(streamer.reading.len()).unwrap_or(u32::MAX),
            u32::try_from(streamer.streamed_entities()).unwrap_or(u32::MAX),
        );
        let retrying = streamer.ground_retries.values().next();
        let status = match streamer.failed.values().next() {
            Some(error) => format!("{} cells failed; first: {error}", streamer.failed.len()),
            None if !settings.enabled => "Off: cells unloaded".into(),
            None => match retrying {
                Some(retry) => format!(
                    "{loaded} of {} cells live; {} reading their ground again; first: {}",
                    streamer.cells.len(),
                    streamer.ground_retries.len(),
                    retry.error
                ),
                None => format!("{loaded} of {} cells live", streamer.cells.len()),
            },
        };
        if let Some(component) = self.world.get::<CellStreamingComponent>(owner)
            && (component.loaded_cells, component.pending_cells, component.streamed_entities) != (loaded, pending, entities)
            && let Some(component) = self.world.get_mut::<CellStreamingComponent>(owner)
        {
            component.loaded_cells = loaded;
            component.pending_cells = pending;
            component.streamed_entities = entities;
        }
        self.set_cell_status(owner, status);
        self.log_cell_counts(loaded, pending, focus, settings.load_radius);
    }

    /// The settled signal (sunscar-engine, 26 Nov 2026): a log line of the cells loaded, being read and waiting for a
    /// reader whenever those change (at most two a second, and always when the last one comes in or the first one
    /// starts), and the frame capture told how many are still coming (`SOMNIUM_CAPTURE_SETTLED`).
    ///
    /// Beside it, the near field (sunscar-engine, 4 Dec 2026): `cells near: X of Y within R m`, ` (near settled)` once
    /// every near cell is in ([`cells::near_counts`]), by the same rule. Far land and stand-ins load whatever the
    /// radius, so a still of something near the eye could wait minutes on them. With `SOMNIUM_CAPTURE_SETTLED_NEAR=1`
    /// the frame capture waits on the near field only (the far land may still be coming in that still).
    fn log_cell_counts(&mut self, loaded: u32, reading: u32, focus: Option<glam::Vec3>, radius: f32) {
        static CAPTURE_NEAR: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("SOMNIUM_CAPTURE_SETTLED_NEAR").is_ok_and(|v| v.trim() == "1")
        });
        let queued = u32::try_from(self.cell_streamer.queued).unwrap_or(u32::MAX);
        let streamer = &self.cell_streamer;
        let near = focus.filter(|_| !streamer.cells.is_empty()).map(|f| {
            // A capture and the log lines count a near cell in once it loaded or failed for good
            // (`CellStreamer::in_view`): one whose ground is read again is a hole until it loads (the lead's 17 Dec
            // second review, regress-1). The fill's readers end as a hold counts it (`CellStreamer::settled`), or a
            // missing sidecar would hold them open for good.
            let (done, near) = cells::near_counts(&streamer.cells, [f.x, f.z], radius, |i| streamer.in_view(i));
            let held = cells::near_counts(&streamer.cells, [f.x, f.z], radius, |i| streamer.settled(i)).0;
            (done, near, held)
        });
        let waiting = match near {
            Some((done, near, _)) if *CAPTURE_NEAR => (near - done) as usize,
            _ => reading as usize + queued as usize,
        };
        somnium_renderer::capture::set_cells_waiting(waiting);
        let now = std::time::Instant::now();
        if let Some((done, near, held)) = near {
            let due = match self.cell_streamer.near_logged {
                None => true,
                Some((last, at)) => {
                    last != (done, near)
                        && ((last.0 == last.1) != (done == near) || now.duration_since(at).as_millis() >= 500)
                }
            };
            // Not before the fill began, nor with no near cell (a first frame before the spawn camera is placed): that
            // would end the fill's readers before the view is in (the 17 Dec review, readers-5).
            let begun = near > 0 && self.cell_streamer.fill_started.is_some();
            if begun && held == near {
                self.cell_streamer.near_settled = true;
            }
            if begun && done == near && !self.cell_streamer.near_in {
                self.cell_streamer.near_in = true;
                // Since the fill began: whether this thread's uploads or the readers held the near field back.
                if let Some(started) = self.cell_streamer.fill_started {
                    let prepared = somnium_renderer::imported_bc::prepared();
                    let before = self.cell_streamer.fill_counts.1;
                    tracing::info!(
                        seconds = format!("{:.1}", started.elapsed().as_secs_f64()),
                        sources = format!("{:.1}", self.cell_streamer.spent[0].as_secs_f64()),
                        installs = format!("{:.1}", self.cell_streamer.spent[1].as_secs_f64()),
                        main_thread = self.main_thread_uploads(),
                        textures_keyed = prepared[0] - before[0],
                        textures_known = prepared[1] - before[1],
                        chains_unread = prepared[2] - before[2],
                        "World cells: near field in since the fill began"
                    );
                }
            }
            if due {
                let tail = if done == near { " (near settled)" } else { "" };
                tracing::info!(done, near, radius, "cells near: {done} of {near} within {radius:.0} m{tail}");
                self.cell_streamer.near_logged = Some(((done, near), now));
            }
        }
        let counts = (loaded, reading, queued);
        let settled = |c: (u32, u32, u32)| c.1 == 0 && c.2 == 0;
        let due = match self.cell_streamer.logged {
            None => true,
            Some((last, at)) => {
                last != counts && (settled(last) != settled(counts) || now.duration_since(at).as_millis() >= 500)
            }
        };
        if due {
            let tail = if settled(counts) { " (settled)" } else { "" };
            tracing::info!(loaded, reading, queued, "cells: {loaded} loaded, {reading} reading, {queued} queued{tail}");
            self.cell_streamer.logged = Some((counts, now));
        }
    }

    /// This thread's imported uploads since the fill began, in seconds: textures, meshes, and of those the BLAS; and the
    /// chains it read late, for textures let go after their reader left the chain unread (the held/evict race).
    fn main_thread_uploads(&self) -> String {
        let now = self.renderer.as_ref().map(|renderer| renderer.texture_upload_stats).unwrap_or_default();
        let spent = now - self.cell_streamer.fill_counts.0;
        format!(
            "textures {:.1} meshes {:.1} blas {:.1} late_chains {}",
            spent.upload_ms / 1000.0,
            spent.mesh_ms / 1000.0,
            spent.blas_ms / 1000.0,
            spent.late_chains
        )
    }

    /// Unload what the view has left and start readers (up to `readers`) for what it has reached, nearest first. The
    /// points held with `cell_streaming::hold` count as views too, and are marked ready once their cells are in.
    fn schedule_cells(&mut self, settings: &CellStreamingComponent, focus: Option<glam::Vec3>, readers: usize) {
        let mut holds: cells::Holds = self.world.take_cache();
        let streamer = &self.cell_streamer;
        let (load, unload) = match focus {
            Some(focus) if settings.enabled => cells::plan_many(
                &streamer.cells,
                [focus.x, focus.z],
                settings.load_radius,
                settings.unload_margin,
                &holds.discs(),
                |index| streamer.loaded.contains_key(&index) || streamer.reading.contains_key(&index),
                |index| streamer.loaded.contains_key(&index),
            ),
            Some(_) => (Vec::new(), streamer.loaded.keys().chain(streamer.reading.keys()).copied().collect()),
            None => (Vec::new(), Vec::new()),
        };
        for index in unload {
            self.unload_cell(index);
        }
        self.cell_streamer.gate.set_limit(readers);
        let now = std::time::Instant::now();
        // A cell that failed for good is never read again, so it is not waiting: counted as queued it kept the
        // settled signal (and every still) waiting on it forever.
        let wanted = load.iter().filter(|index| !self.cell_streamer.failed.contains_key(index)).count();
        let mut started = 0;
        for index in load {
            if self.cell_streamer.reading.len() >= readers {
                break;
            }
            if self.cell_streamer.may_read(index, now) {
                self.start_cell_read(index, focus);
                started += 1;
            }
        }
        self.cell_streamer.queued = wanted.saturating_sub(started);
        let streamer = &self.cell_streamer;
        holds.mark_ready(&streamer.cells, |index| streamer.settled(index));
        self.world.put_cache(holds);
    }

    /// Start a cell's reader: parse it, then decode and prepare each source it needs that is not uploaded yet, side
    /// by side as the gate gives turns, then read and bake its ground.
    fn start_cell_read(&mut self, index: usize, eye: Option<glam::Vec3>) {
        let path = self.cell_streamer.cells[index].file.clone();
        let root = self.config.project_root.clone();
        let uploaded = self.imported_uploads.source_paths();
        let compressing = self
            .render_ctx
            .as_ref()
            .is_some_and(somnium_renderer::SomniumRenderer::imported_compression);
        let drawing = self.renderer.is_some();
        // The sources of one cell, and of the cells read beside it, name the same images over and over.
        somnium_asset::share_decoded_images(cells::image_share_bytes());
        let gate = self.cell_streamer.gate.clone();
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let document = match crate::scene_file::read(&path) {
                Ok((_, document)) => document,
                Err(error) => {
                    let failed = Err(format!("{}: {error}", path.display()));
                    let _ = send.send(Piece::Cell(failed, Vec::new(), HashSet::new()));
                    return;
                }
            };
            // Models that levels alone draw may wait until the eye is near enough (`SOMNIUM_LEVELS_NEAR`).
            let near = *crate::lod_group::LEVELS_NEAR;
            let mut levelled = match eye {
                Some(eye) if near > 0.0 && drawing => cells::levelled_sources(&document, eye),
                _ => HashMap::new(),
            };
            let mut drawn = Vec::new();
            let needed: Vec<(PathBuf, HashSet<usize>)> = cells::sources_of(&document)
                .into_iter()
                .filter(|_| drawing)
                .filter_map(|(source, parts)| {
                    // Remembered by its name, for the install.
                    let resolved = match &root {
                        Some(root) => super::resolved_source(root, &source),
                        None => Ok(PathBuf::from(&source)),
                    };
                    // One that does not resolve is the install's to report, as a scene open would.
                    let resolved = resolved.ok()?;
                    drawn.push(resolved.clone());
                    if levelled.contains_key(&source) && cells::names_a_flame(&resolved) {
                        levelled.remove(&source);
                    }
                    let known = resolved.canonicalize().is_ok_and(|canonical| uploaded.contains(&canonical));
                    let far = levelled.get(&source).is_some_and(|&out| out > near);
                    (!known && !far).then_some((resolved, parts))
                })
                .collect();
            // Side by side: each worker takes the next source and a turn at the gate, which it keeps until this
            // thread's one-piece channel has taken what it decoded.
            let (next, dropped) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicBool::new(false));
            std::thread::scope(|scope| {
                for _ in 0..needed.len().min(cells::fill_readers()) {
                    scope.spawn(|| {
                        use std::sync::atomic::Ordering::Relaxed;
                        while let Some((resolved, parts)) = needed.get(next.fetch_add(1, Relaxed)) {
                            let _turn = gate.take();
                            if dropped.load(Relaxed) {
                                return;
                            }
                            let Ok(mut scene) = somnium_asset::load_gltf_streamed(resolved, Some(parts)) else {
                                continue; // the install retries it on the main thread and logs why
                            };
                            somnium_asset::weld_doubles(&mut scene);
                            let prepared =
                                somnium_renderer::SomniumRenderer::prepare_streamed_scene(&scene, Some(parts), compressing);
                            let piece = Piece::Source { path: resolved.clone(), parts: parts.clone(), scene, prepared };
                            if send.send(piece).is_err() {
                                dropped.store(true, Relaxed); // the cell was dropped
                            }
                        }
                    });
                }
            });
            if dropped.into_inner() {
                return;
            }
            // Each source's stamp, for the install to find: read there first, a source's text and some ten files' dates
            // were 6 ms off a cold disk, and a cell of a town stopped the picture for .2 to .3 s (30 Dec 2026).
            for source in &drawn {
                let _ = super::import_cache::SourceStamp::read(source);
            }
            // A tile's ground: each terrain's sidecar read and its horizon and relief baked here, not on the main
            // thread. Only for a drawn world, as with the sources.
            let _turn = gate.take();
            let terrains = cells::terrains_of(&document)
                .into_iter()
                .filter(|_| drawing)
                .map(|terrain| {
                    let sidecar = format!("{}.terrain{}.bin", path.display(), terrain.saved_id);
                    let read = somnium_renderer::terrain::read_sidecar(&sidecar, terrain.dims).map(|mut read| {
                        read.bake(terrain.cell_size, terrain.height_scale);
                        read
                    });
                    (terrain.saved_id, read)
                })
                .collect();
            let _ = send.send(Piece::Cell(Ok(document), terrains, levelled.into_keys().collect()));
        });
        self.cell_streamer.reading.insert(index, receive);
    }

    /// Spend this frame's streaming budget on what the readers have sent: at least one piece, then until the
    /// budget runs out or `limit` cells are in. True when anything arrived.
    fn pump_cell_reads(&mut self, limit: usize) -> bool {
        let started = std::time::Instant::now();
        let mut indices: Vec<usize> = self.cell_streamer.reading.keys().copied().collect();
        indices.sort_unstable();
        let (mut installed, mut pieces) = (0, 0);
        for index in indices {
            let Some(receive) = self.cell_streamer.reading.remove(&index) else {
                continue;
            };
            let mut finished = false;
            while installed < limit && (pieces == 0 || started.elapsed() < FRAME_BUDGET) {
                match receive.try_recv() {
                    Ok(Piece::Source { path, parts, scene, prepared }) => {
                        pieces += 1;
                        let uploading = std::time::Instant::now();
                        self.zone_begin("Cell source upload");
                        self.upload_streamed_source(&path, &parts, &scene, prepared);
                        self.zone_end();
                        cells::free_elsewhere(scene);
                        self.cell_streamer.spent[0] += uploading.elapsed();
                    }
                    Ok(Piece::Cell(parsed, terrains, levelled)) => {
                        pieces += 1;
                        installed += 1;
                        finished = true;
                        // A sidecar that did not read (being rewritten, held by a sync) is read again shortly, not
                        // given up on: the tile would be a hole for the rest of the session.
                        let ground = terrains.iter().find_map(|(saved_id, read)| {
                            read.as_ref().err().map(|error| format!("terrain {saved_id}: {error}"))
                        });
                        match (parsed, ground) {
                            (Ok(_), Some(error)) => {
                                warn!(%error, cell = index, "streamed cell's ground not read; read again shortly");
                                self.cell_streamer.ground_failed(index, error, std::time::Instant::now());
                            }
                            (parsed, _) => {
                                let installing = std::time::Instant::now();
                                let installed = parsed.and_then(|document| self.install_cell(index, &document, terrains, &levelled));
                                self.cell_streamer.spent[1] += installing.elapsed();
                                if let Err(error) = installed {
                                    warn!(%error, cell = index, "streamed cell skipped");
                                    self.cell_streamer.failed.insert(index, error);
                                } else {
                                    self.cell_streamer.ground_retries.remove(&index);
                                }
                            }
                        }
                        break;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        finished = true;
                        self.cell_streamer.failed.insert(index, "cell reader stopped".into());
                        break;
                    }
                }
            }
            if !finished {
                self.cell_streamer.reading.insert(index, receive);
            }
        }
        pieces > 0
    }

    /// A decoded, prepared source: its GPU writes, into the same cache a scene open uses. Another cell's reader may
    /// have brought it first; then this one is dropped.
    pub(super) fn upload_streamed_source(
        &mut self,
        path: &Path,
        parts: &HashSet<usize>,
        scene: &somnium_asset::LoadedScene,
        prepared: somnium_renderer::PreparedScene,
    ) {
        // Its made flames, by the same resolved file the restore looks them up by (`fire.rs`): a cell's sources are
        // uploaded here, so its restore finds them cached and never sees the scene.
        if crate::fire::rule_on() && !self.flame_nodes.contains_key(path) {
            self.flame_nodes.insert(path.to_path_buf(), crate::fire::scene_flames(scene));
        }
        let stamp = import_cache::SourceStamp::read(path);
        if stamp.as_ref().is_some_and(|stamp| self.imported_uploads.get(stamp).is_some()) {
            return;
        }
        let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) else {
            return;
        };
        let refused = renderer.geometry.refused_bytes;
        self.cell_streamer.pictures.fresh = true;
        let nodes = renderer.upload_prepared_scene_for(ctx, scene, Some(parts), prepared);
        let refused = [0, 1].map(|i| renderer.geometry.refused_bytes[i] - refused[i]);
        if let Some(stamp) = stamp {
            self.imported_uploads.insert(stamp, &nodes, Some(parts.clone()));
        }
        self.note_short(path, refused);
    }

    /// Remember a model part of which did not fit the pool (`refused`: its bytes), or that it is whole now.
    pub(super) fn note_short(&mut self, path: &Path, refused: [u64; 2]) {
        if *cells::POOL_KEEP_FREE == 0 || (refused == [0; 2] && self.cell_streamer.short.is_empty()) {
            return;
        }
        let Ok(source) = path.canonicalize() else { return };
        let last = self.cell_streamer.short.remove(&source);
        if refused != [0; 2] {
            let short = cells::Short::again(last.as_ref(), refused, std::time::Instant::now());
            self.cell_streamer.short.insert(source, short);
        }
    }

    /// Upload one model again that lacked room before, for everything drawn with it, once the pool has the room.
    fn retry_short_source(&mut self) {
        let now = std::time::Instant::now();
        let Some(source) = self.renderer.as_ref().and_then(|renderer| {
            let (extent, live) = (renderer.geometry.extent_bytes(), renderer.geometry.live_bytes());
            self.cell_streamer.short.iter().find(|(_, short)| short.due(extent, live, now)).map(|(source, _)| source.clone())
        }) else {
            return;
        };
        // A tree or a plant: let go whole, and the ground that grows it asks for it again, off this thread.
        let grown = self.project_foliage_sources.keys().find(|path| path.canonicalize().is_ok_and(|p| p == source)).cloned();
        if let Some(path) = grown {
            info!(source = %path.display(), "World cells: a plant that did not fit is read again");
            self.release_palette(&HashSet::from([path]));
        }
        let mut by_name: HashMap<String, bool> = HashMap::new();
        let drawn: Vec<Entity> = self
            .world
            .entities_with::<crate::ImportedMesh>()
            .filter(|&entity| {
                self.world.get::<crate::ImportedMesh>(entity).is_some_and(|mesh| {
                    *by_name.entry(mesh.source.clone()).or_insert_with(|| {
                        self.imported_source_path(&mesh.source).is_ok_and(|path| path.canonicalize().is_ok_and(|p| p == source))
                    })
                })
            })
            .collect();
        if drawn.is_empty() {
            // Its next try is counted if it is a plant's: until it is read again it waits its turn.
            if let Some(short) = self.cell_streamer.short.get_mut(&source) {
                short.next = now + std::time::Duration::from_secs(60);
            }
            return;
        }
        info!(source = %source.display(), entities = drawn.len(), "World cells: a model that did not fit is uploaded again");
        self.release_sources(vec![source]);
        self.restore_entity_gpu(&drawn);
        self.sync_authored_material_components();
    }

    /// Let go of the trees and plants no ground in the world has grown for `COLD_SECONDS` (at once, from the second
    /// look on, while the pool is nearly full). They stayed for the whole session: Sunscar has 1,440 MB of tree
    /// models, and each region walked through left its own in the pool.
    fn evict_cold_palette(&mut self, pressed: bool) {
        let now = std::time::Instant::now();
        // A tree renderer's models (`tree_hier.rs`) and patches hold their own offsets: those worlds keep the palette.
        if *cells::POOL_KEEP_FREE == 0
            || crate::tree_hier::enabled()
            || !self.palette_reads.is_empty()
            || self.cell_streamer.palette_checked.is_some_and(|t| now.duration_since(t).as_secs() < 5)
        {
            return;
        }
        self.cell_streamer.palette_checked = Some(now);
        let wanted: HashSet<PathBuf> = self
            .palette_kinds_wanted()
            .iter()
            .filter_map(|kind| self.project_foliage.get(kind))
            .flat_map(|entry| entry.sources().map(Path::to_path_buf))
            .collect();
        let cold = &mut self.cell_streamer.palette_cold;
        cold.retain(|source, _| !wanted.contains(source));
        let mut due = HashSet::new();
        for source in self.project_foliage_sources.keys().filter(|source| !wanted.contains(*source)) {
            let since = *cold.entry(source.clone()).or_insert(now);
            if since < now && (pressed || now.duration_since(since).as_secs() >= cells::COLD_SECONDS) {
                due.insert(source.clone());
            }
        }
        if due.is_empty() {
            return;
        }
        let (sources, (meshes, textures)) = (due.len(), self.release_palette(&due));
        info!(sources, meshes, textures, pressed, "World cells: released trees and plants no ground here grows");
    }

    /// Give back these palette sources and forget the kinds drawn with them: a kind asked for again is read again.
    fn release_palette(&mut self, due: &HashSet<PathBuf>) -> (usize, usize) {
        let kinds: Vec<usize> = self
            .project_foliage
            .iter()
            .filter(|(_, entry)| entry.sources().any(|source| due.contains(source)))
            .map(|(kind, _)| usize::from(*kind))
            .collect();
        for kind in kinds {
            for meshes in [&mut self.foliage_meshes, &mut self.foliage_lod_meshes, &mut self.foliage_impostor_meshes] {
                if let Some(slot) = meshes.get_mut(kind) {
                    *slot = None;
                }
            }
        }
        let parts: Vec<FoliagePart> = due
            .iter()
            .filter_map(|source| {
                self.cell_streamer.palette_cold.remove(source);
                self.project_foliage_sources.remove(source)
            })
            .flatten()
            .collect();
        let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) else {
            return (0, 0);
        };
        renderer.wait_gpu(ctx);
        let meshes: std::collections::BTreeSet<u32> =
            parts.iter().filter(|part| part.index_count > 0).map(|part| part.vertex_offset).collect();
        let materials: std::collections::BTreeSet<u32> = parts.iter().map(|part| part.material_id).collect();
        renderer.release_uploads(ctx, meshes, materials)
    }

    /// Put a parsed cell's entities into the world and restore their GPU state (from the cache, as a rule). Its
    /// terrains take the sidecars its reader read (`terrains`, by saved id).
    fn install_cell(
        &mut self,
        index: usize,
        document: &serde_json::Value,
        terrains: Vec<(u32, Result<TerrainSidecar, String>)>,
        levelled: &HashSet<String>,
    ) -> Result<(), String> {
        // A tile whose ground could not be read fails whole, before anything of it spawns (`pump_cell_reads` reads
        // such a cell again before it gets here).
        let mut sidecars = HashMap::new();
        for (saved_id, read) in terrains {
            sidecars.insert(saved_id, read.map_err(|error| format!("terrain {saved_id}: {error}"))?);
        }
        let step = std::time::Instant::now();
        self.zone_begin("Cell spawn");
        // The edit layer's entries for this cell (and moves not yet saved) go in before it spawns.
        let edited = self.edits_before_cell_spawn(index, document);
        let report =
            crate::scene_schema::scene_from_json(&mut self.world, &self.type_registry, edited.as_ref().unwrap_or(document));
        self.zone_end();
        self.cell_streamer.spent[2] += step.elapsed();
        let report = report.map_err(|error| error.to_string())?;
        self.zone_begin("Cell sources");
        // Which uploads this cell keeps alive (for eviction once no loaded cell draws them).
        let drawn = cells::sources_of(document);
        let named: HashMap<String, PathBuf> = drawn
            .keys()
            .filter_map(|source| Some((source.clone(), self.imported_source_path(source).ok()?.canonicalize().ok()?)))
            .collect();
        let mut sources: Vec<PathBuf> = named.values().cloned().collect();
        sources.sort_unstable();
        sources.dedup();
        for source in &sources {
            *self.cell_streamer.source_users.entry(source.clone()).or_default() += 1;
            self.cell_streamer.cold.remove(source);
        }
        self.cell_streamer.cell_sources.insert(index, sources);
        self.zone_end();
        let cell = u32::try_from(index).unwrap_or(u32::MAX);
        for &entity in &report.entities {
            let _ = self.world.insert_component(entity, Streamed { cell });
        }
        let step = std::time::Instant::now();
        self.zone_begin("Cell terrain");
        self.adopt_cell_terrains(index, &report.entities, sidecars);
        self.zone_end();
        self.cell_streamer.spent[3] += step.elapsed();
        let step = std::time::Instant::now();
        self.zone_begin("Cell GPU restore");
        if *crate::lod_group::LEVELS_NEAR > 0.0 {
            let away = self.track_levels(index, &report.entities, &drawn, &named, levelled);
            let near: Vec<Entity> = report.entities.iter().copied().filter(|e| !away.contains(e)).collect();
            self.restore_entity_gpu(&near);
        } else {
            self.restore_entity_gpu(&report.entities);
        }
        self.zone_end();
        self.cell_streamer.spent[4] += step.elapsed();
        let step = std::time::Instant::now();
        // ponytail: both passes walk the whole world once per installed cell; per-entity variants if they show up in
        // a profile (their own zone says).
        self.zone_begin("Cell whole-world passes");
        self.sync_authored_material_components();
        crate::propagate_transforms(&mut self.world);
        self.zone_end();
        self.cell_streamer.spent[5] += step.elapsed();
        self.cell_streamer.loaded.insert(index, report.entities);
        Ok(())
    }

    /// Give each terrain a cell installed a renderer terrain holding its ground: a retired one of the same shape when
    /// there is one (wearing the same ground layers if it can, else re-dressed in them), else a new streamed terrain.
    /// Its runtime id goes into its `TerrainComponent`.
    /// With no renderer, or no ground for it, that id is `u32::MAX`, which drawing, colliders and foliage all skip.
    fn adopt_cell_terrains(&mut self, index: usize, entities: &[Entity], mut sidecars: HashMap<u32, TerrainSidecar>) {
        let asset_dir = self.config.content_root.join("terrain");
        // Saved id -> runtime id: entities saved with one id share one terrain, as a scene open has them.
        let mut runtime: HashMap<u32, u32> = HashMap::new();
        let mut slots = Vec::new();
        for &entity in entities {
            let Some(component) = self.world.get::<TerrainComponent>(entity).copied() else {
                continue;
            };
            let id = match runtime.get(&component.terrain_id) {
                Some(&id) => id,
                None => {
                    let mut sidecar = sidecars.remove(&component.terrain_id);
                    // The copies the author took out stay out (the edit layer's `painted`).
                    if let Some(sidecar) = sidecar.as_mut() {
                        self.painted_before_install(&self.cell_streamer.cells[index].file.clone(), &mut sidecar.foliage);
                    }
                    let slot = self.adopt_terrain(index, entity, &component, sidecar, &asset_dir);
                    let id = slot.as_ref().map_or(u32::MAX, |slot| slot.id);
                    slots.extend(slot);
                    runtime.insert(component.terrain_id, id);
                    id
                }
            };
            if let Some(saved) = self.world.get_mut::<TerrainComponent>(entity) {
                saved.terrain_id = id;
            }
        }
        if !slots.is_empty() {
            self.cell_streamer.cell_terrains.insert(index, slots);
        }
    }

    /// One tile's terrain into a slot ([`Self::adopt_cell_terrains`]); `None` when it gets none.
    fn adopt_terrain(
        &mut self,
        index: usize,
        entity: Entity,
        component: &TerrainComponent,
        sidecar: Option<TerrainSidecar>,
        asset_dir: &Path,
    ) -> Option<TerrainSlot> {
        let (renderer, ctx) = self.renderer.as_mut().zip(self.render_ctx.as_ref())?;
        let Some(desc) = cells::terrain_descriptor(component) else {
            warn!(terrain_id = component.terrain_id, cell = index, "invalid saved terrain descriptor");
            return None;
        };
        let Some(sidecar) = sidecar else {
            warn!(terrain_id = component.terrain_id, cell = index, "streamed terrain has no sidecar; not drawn");
            return None;
        };
        let model = self.world.get::<Transform>(entity).map_or(glam::Mat4::IDENTITY, Transform::to_matrix);
        let streaming = self.world.get::<cells::TerrainStreamingComponent>(entity);
        // Always streamed: a retired slot takes its chunks back only through `stream_geometry`.
        let distance = streaming.map(|s| s.geometry_distance).filter(|distance| *distance > 0.0).unwrap_or(800.0);
        let own_area = streaming.and_then(cells::TerrainStreamingComponent::drawn_area);
        // A region's own ground layers (WS1-24), else the project's. A retired slot wearing them is taken first, else
        // one wearing another region's, re-dressed in these, though not the one keeping the region left last.
        let layers = streaming.map_or_else(|| asset_dir.to_path_buf(), |s| s.layer_dir(asset_dir));
        let asset_dir = layers.as_path();
        let room = renderer.terrain_material_room();
        let spare = {
            let live: Vec<&TerrainSlot> = self.cell_streamer.cell_terrains.values().flatten().collect();
            cells::spare_slot(&live, &self.cell_streamer.free_terrains)
        };
        let free = &mut self.cell_streamer.free_terrains;
        let (slot, kind) = match cells::choose_slot(free, &desc, asset_dir, room, spare) {
            SlotChoice::Reuse(slot) => (slot, "reused"),
            SlotChoice::Swap(mut slot) => {
                if !renderer.set_terrain_layers(ctx, slot.id, asset_dir) {
                    // Not a terrain this renderer can re-dress (none such is ever offered): it is not offered again.
                    warn!(slot = slot.id, cell = index, "retired terrain slot cannot wear this ground; tile not drawn");
                    return None;
                }
                slot.asset_dir = asset_dir.to_path_buf();
                (slot, "reused, ground layers swapped")
            }
            SlotChoice::New => {
                let id = renderer.create_streamed_terrain_with_asset_dir(ctx, desc, asset_dir, distance);
                (TerrainSlot { id, desc, asset_dir: asset_dir.to_path_buf() }, "new")
            }
            SlotChoice::Full => {
                let live: usize = self.cell_streamer.cell_terrains.values().map(Vec::len).sum();
                error!(
                    terrain_id = component.terrain_id,
                    cell = index,
                    live_slots = live,
                    retired_slots = self.cell_streamer.free_terrains.len(),
                    "terrain material pool full: tile {} not drawn (set SOMNIUM_TERRAIN_MATERIALS higher)",
                    self.cell_streamer.cells[index].file.display()
                );
                return None;
            }
        };
        let adopted = match renderer.terrain_mut(slot.id) {
            Some(terrain) => {
                terrain.own_area = own_area;
                terrain.adopt_sidecar(&ctx.queue, sidecar, model, distance)
            }
            None => Err(format!("the renderer has no terrain {}", slot.id)),
        };
        if let Err(error) = adopted {
            warn!(%error, terrain_id = component.terrain_id, cell = index, "streamed terrain not adopted");
            self.cell_streamer.free_terrains.push(slot);
            return None;
        }
        info!("Terrain tile {}: slot {} ({kind})", self.cell_streamer.cells[index].file.display(), slot.id);
        Some(slot)
    }

    /// Make `count` retired terrain slots shaped and dressed like a live tile's, behind the first fill's loading wait,
    /// so tiles that stream in later take one ("reused") rather than making a terrain mid-play ("new": 318 ms against
    /// 18 ms for a reused slot, Sunscar, 30 Oct 2026). Never past the renderer's terrain material room.
    fn warm_terrain_slots(&mut self, count: usize) {
        let Some(like) = self.cell_streamer.cell_terrains.values().flatten().next().cloned() else {
            return;
        };
        let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) else {
            return;
        };
        let started = std::time::Instant::now();
        let mut made = 0;
        while made < count && renderer.terrain_material_room() > 0 {
            let id = renderer.create_streamed_terrain_with_asset_dir(ctx, like.desc, &like.asset_dir, 800.0);
            renderer.retire_terrain(ctx, id);
            self.cell_streamer.free_terrains.push(TerrainSlot { id, ..like.clone() });
            made += 1;
        }
        info!(made, ms = started.elapsed().as_millis(), "terrain slots made ahead for tiles to come");
    }

    /// Dress one retired terrain slot a frame whose ground set no live tile wears in the set most live tiles wear
    /// ([`cells::next_rewear`]), so a region's layer arrays are freed once its last tile has gone and another region
    /// has been left since ([`cells::spare_slot`] keeps the one left last), rather than kept by slots waiting for a
    /// tile of that region. One a frame keeps it to one bind-group rebuild a frame.
    fn rewear_retired_slot(&mut self) {
        let next = {
            let live: Vec<&TerrainSlot> = self.cell_streamer.cell_terrains.values().flatten().collect();
            cells::next_rewear(&live, &self.cell_streamer.free_terrains)
        };
        let Some((index, layers)) = next else {
            return;
        };
        let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) else {
            return;
        };
        let slot = &mut self.cell_streamer.free_terrains[index];
        if renderer.set_terrain_layers(ctx, slot.id, &layers) {
            slot.asset_dir = layers;
        } else {
            // Not a terrain this renderer can re-dress: never offered again, here or to a tile.
            let slot = self.cell_streamer.free_terrains.remove(index);
            warn!(slot = slot.id, "retired terrain slot cannot change its ground layers; no longer reused");
        }
    }

    /// Despawn a cell's entities (or drop its reader). Its meshes stay cached for the next cell that uses them, and
    /// its terrains are retired and kept for the next tile of the same shape.
    fn unload_cell(&mut self, index: usize) {
        self.cell_streamer.reading.remove(&index);
        for slot in self.cell_streamer.cell_terrains.remove(&index).unwrap_or_default() {
            if let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) {
                renderer.retire_terrain(ctx, slot.id);
            }
            self.cell_streamer.free_terrains.push(slot);
        }
        let now = std::time::Instant::now();
        for source in self.cell_streamer.cell_sources.remove(&index).unwrap_or_default() {
            if let Some(model) = self.cell_streamer.levels.get_mut(&source) {
                model.uses.retain(|shown| shown.cell != index);
                if model.uses.is_empty() {
                    self.cell_streamer.levels.remove(&source);
                }
            }
            let users = self.cell_streamer.source_users.entry(source.clone()).or_default();
            *users = users.saturating_sub(1);
            if *users == 0 {
                self.cell_streamer.cold.insert(source, now);
            }
        }
        if let Some(entities) = self.cell_streamer.loaded.remove(&index) {
            self.edits_before_cell_unload(&entities);
            for entity in entities.into_iter().rev() {
                if self.world.is_alive(entity) {
                    self.world.despawn(entity);
                }
            }
        }
    }

    /// Release streamed meshes no loaded cell has drawn for `COLD_SECONDS`, in one batch at most every few seconds
    /// (each batch waits for the GPU). Sources a scene's own (unstreamed) entities draw are never released here.
    ///
    /// `SOMNIUM_POOL_KEEP_FREE`: with less of the geometry pool than that free, every cold source goes at once. A jump
    /// across the map brought the new land in seconds before the old land's half minute was up, and what did not fit
    /// stayed missing (Sunscar, 26 Dec 2026: every spruce behind a town). So too for `COLD_SECONDS` after a jump: the
    /// textures of both ends together stood 1.5 GB over either (28 Dec 2026).
    // ponytail: a cell already being read counts an uploaded source as there; one released under it is loaded again
    // on this thread as the cell installs (as after the half minute). Pin the readers' sources if that stall shows.
    fn evict_cold_sources(&mut self) {
        let now = std::time::Instant::now();
        let jumped = *cells::POOL_KEEP_FREE != 0
            && self.cell_streamer.jumped.is_some_and(|t| now.duration_since(t).as_secs() < cells::COLD_SECONDS);
        let pressed = jumped || self.pool_pressed();
        self.evict_cold_palette(pressed);
        if self.cell_streamer.cold.is_empty() {
            self.retry_short_source();
            return;
        }
        if !pressed && self.cell_streamer.last_eviction.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
            return;
        }
        let due: Vec<PathBuf> = self
            .cell_streamer
            .cold
            .iter()
            .filter(|(_, since)| pressed || now.duration_since(**since).as_secs() >= cells::COLD_SECONDS)
            .map(|(source, _)| source.clone())
            .collect();
        if due.is_empty() {
            return;
        }
        self.cell_streamer.last_eviction = Some(now);
        // The scene's own entities' sources stay (one scan per batch, which is rare).
        let pinned = self.scene_sources();
        for source in &due {
            self.cell_streamer.cold.remove(source);
            self.cell_streamer.source_users.remove(source);
        }
        let (released, meshes, textures) =
            self.release_sources(due.into_iter().filter(|source| !pinned.contains(source)).collect());
        if released > 0 {
            info!(sources = released, meshes, textures, pressed, "World cells: released cold meshes");
        }
    }

    /// The canonical sources the scene's own (unstreamed) entities draw.
    pub(super) fn scene_sources(&self) -> HashSet<PathBuf> {
        self.world
            .entities_with::<crate::ImportedMesh>()
            .filter(|e| self.world.get::<Streamed>(*e).is_none())
            .filter_map(|e| self.world.get::<crate::ImportedMesh>(e).map(|m| m.source.clone()))
            .collect::<HashSet<String>>()
            .into_iter()
            .filter_map(|source| self.imported_source_path(&source).ok()?.canonicalize().ok())
            .collect()
    }

    /// Whether less of the geometry pool is free than `SOMNIUM_POOL_KEEP_FREE` asks.
    pub(super) fn pool_pressed(&self) -> bool {
        self.renderer.as_ref().is_some_and(|renderer| {
            cells::pool_pressed(renderer.geometry.extent_bytes(), renderer.geometry.live_bytes(), *cells::POOL_KEEP_FREE)
        })
    }

    /// Give back the uploads of these canonical sources, waiting for the GPU once: how many sources had any, and the
    /// meshes and textures released.
    pub(super) fn release_sources(&mut self, sources: Vec<PathBuf>) -> (usize, usize, usize) {
        let (mut meshes, mut materials) = (Vec::new(), Vec::new());
        let mut released = 0;
        for source in sources {
            if let Some(nodes) = self.imported_uploads.remove(&source) {
                released += 1;
                meshes.extend(nodes.iter().filter(|n| n.index_count > 0).map(|n| n.vertex_offset));
                materials.extend(nodes.iter().map(|n| n.material_id));
            }
        }
        if released == 0 {
            return (0, 0, 0);
        }
        let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) else {
            return (0, 0, 0);
        };
        renderer.wait_gpu(ctx);
        meshes.sort_unstable();
        meshes.dedup();
        materials.sort_unstable();
        materials.dedup();
        let (meshes, textures) = renderer.release_uploads(ctx, meshes, materials);
        (released, meshes, textures)
    }

    fn reset_cell_streaming(&mut self) {
        let indices: Vec<usize> = self.cell_streamer.loaded.keys().copied().collect();
        for index in indices {
            self.unload_cell(index);
        }
        // The retired terrains are still the renderer's, and still worth reusing.
        let old = std::mem::take(&mut self.cell_streamer);
        self.cell_streamer.free_terrains = old.free_terrains;
        self.cell_streamer.terrain_resets = old.terrain_resets;
        somnium_asset::share_decoded_images(0);
    }

    /// The world gets no cells (sky only). The error line above is for launch checks; the author looks at the editor,
    /// where nothing said it (26-27 Nov: a list naming 167 far tiles twice left the play world empty for 32 minutes
    /// and nobody saw why). A toast and the Output Log, once per list: the callers run as the list is first read or its
    /// path first fails. A player is not shown it; the log keeps it. `reason` names the file once.
    fn report_no_cells(&mut self, reason: &str) {
        if self.config.player_mode {
            return;
        }
        let message = no_cells_message(reason);
        if let Some(ui) = self.ui_manager.as_mut() {
            ui.append_log(&format!("[cells] {message}"));
            ui.push_toast(&message);
        }
    }

    fn set_cell_status(&mut self, owner: Entity, status: String) {
        if self.world.get::<CellStreamingComponent>(owner).is_some_and(|c| c.status != status)
            && let Some(component) = self.world.get_mut::<CellStreamingComponent>(owner)
        {
            component.status = status;
        }
    }
}

/// What the editor says when a world gets no cells. Windows paths come back from canonicalising with the `\\?\`
/// prefix; it is noise to a reader, so it goes.
fn no_cells_message(reason: &str) -> String {
    let reason = reason.replace("\\\\?\\", "");
    format!("No world cells will load: {reason}. Mend the cell list, then open the scene again.")
}

#[cfg(test)]
mod no_cells_tests {
    #[test]
    fn the_message_names_the_file_once_without_the_verbatim_prefix() {
        let message = super::no_cells_message("\\\\?\\F:\\game\\scenes\\cells.json: EOF while parsing");
        assert_eq!(message.matches("cells.json").count(), 1);
        assert!(!message.contains("\\\\?\\"), "{message}");
        assert!(message.starts_with("No world cells will load: F:\\game\\scenes\\cells.json: EOF"), "{message}");
    }
}
