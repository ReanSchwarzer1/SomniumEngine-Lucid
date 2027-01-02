/// A palette source read off the main thread: its glTF decoded, its textures and meshes made ready to upload.
pub(crate) type PaletteRead = Result<(somnium_asset::LoadedScene, somnium_renderer::PreparedScene), String>;

// Project palette adapter: native terrain instances share one upload per source.
impl<G: GameApp> Engine<G> {
    /// Whether a palette source is uploaded (`None`: it failed). One that is not is read off the main thread, as a
    /// cell's sources are: at most as many at once as cells are read, and a later frame asks again.
    ///
    /// A streamed world's first frame loaded every palette source it drew, one after another, on the main thread: at
    /// Monargent that frame took over a minute after the first fill's ninety seconds, and each tile that came into
    /// reach afterwards stalled a frame for its new kinds (Sunscar, 12 Nov 2026).
    ///
    /// `ordered`: a cooked tree hierarchy (`tree_hier.rs`), whose triangles keep the file's order and are not traced.
    fn palette_source(&mut self, source: &std::path::Path, leaves_by_material: bool, ordered: bool) -> Option<bool> {
        if self.project_foliage_sources.contains_key(source) {
            return Some(true);
        }
        if self.palette_failed.contains(source) {
            return None;
        }
        let readers = if self.cell_streamer.filling { crate::cell_streaming::fill_readers() } else { crate::cell_streaming::READERS };
        if !self.palette_reads.contains_key(source) && self.palette_reads.len() < readers {
            let path = source.to_path_buf();
            let compressing =
                self.render_ctx.as_ref().is_some_and(somnium_renderer::SomniumRenderer::imported_compression);
            somnium_asset::share_decoded_images(crate::cell_streaming::image_share_bytes());
            let gate = self.cell_streamer.gate.clone();
            let (send, receive) = std::sync::mpsc::sync_channel(1);
            std::thread::spawn(move || {
                // A turn at the cells' gate: the palette and the cells read as many at once between them.
                let _turn = gate.take();
                let read = somnium_asset::load_gltf(&path).map_err(|error| error.to_string()).map(|mut scene| {
                    somnium_asset::weld_doubles(&mut scene);
                    let prepared = if ordered {
                        somnium_renderer::SomniumRenderer::prepare_scene_ordered_for(&scene, None, compressing)
                    } else {
                        somnium_renderer::SomniumRenderer::prepare_scene_for(&scene, None, compressing)
                    };
                    (scene, prepared)
                });
                let _ = send.send(read);
            });
            self.palette_reads.insert(source.to_path_buf(), (receive, leaves_by_material));
        }
        Some(false)
    }

    /// Upload the palette sources whose reads have finished: at least one, then until `budget` of main-thread time
    /// is spent (`None`: all that are ready). True while any is still being read.
    pub(super) fn pump_palette_reads(&mut self, budget: Option<std::time::Duration>) -> bool {
        let started = std::time::Instant::now();
        let sources: Vec<std::path::PathBuf> = self.palette_reads.keys().cloned().collect();
        let mut uploaded = false;
        for source in sources {
            if uploaded && budget.is_some_and(|budget| started.elapsed() >= budget) {
                break;
            }
            let read = match self.palette_reads[&source].0.try_recv() {
                Ok(read) => read,
                Err(std::sync::mpsc::TryRecvError::Empty) => continue,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Err("the palette reader stopped".to_string()),
            };
            let leaves_by_material = self.palette_reads.remove(&source).is_some_and(|(_, leaves)| leaves);
            match (read, self.renderer.as_mut().zip(self.render_ctx.as_ref())) {
                (Ok((scene, prepared)), Some((renderer, ctx))) => {
                    let refused = renderer.geometry.refused_bytes;
                    let parts = renderer
                        .upload_prepared_scene_for(ctx, &scene, None, prepared)
                        .iter()
                        .map(|node| FoliagePart {
                            vertex_offset: node.vertex_offset,
                            index_offset: node.index_offset,
                            index_count: node.index_count,
                            material_id: node.material_id,
                            local: node.transform,
                            is_leaf: leaves_by_material
                                && scene.materials.get(node.material_index).is_some_and(|material| {
                                    material.foliage || material.alpha_mode != somnium_asset::AlphaMode::Opaque
                                }),
                        })
                        .collect();
                    let refused = [0, 1].map(|i| renderer.geometry.refused_bytes[i] - refused[i]);
                    self.note_short(&source, refused);
                    self.project_foliage_sources.insert(source, parts);
                    crate::cell_streaming::free_elsewhere(scene);
                    uploaded = true;
                }
                (Ok(_), None) => {}
                (Err(error), _) => {
                    warn!(%error, source = %source.display(), "Project foliage import failed");
                    self.palette_failed.insert(source);
                }
            }
        }
        !self.palette_reads.is_empty()
    }

    /// `SOMNIUM_TREE_HIER=1`: a streamed world's kinds with a cooked tree hierarchy (`tree_hier.rs`) go to the tree
    /// renderer once their own mesh is in, the hierarchy's glTF is uploaded and the renderer has its tree pass (from
    /// its first frame); until then, and for every other kind, nothing changes. Their own meshes still load as ever:
    /// they cast the kind's shadows.
    pub(super) fn pump_tree_hier(&mut self) {
        if !crate::tree_hier::enabled() || self.cell_streamer.key.is_none() {
            return;
        }
        let config = &self.config;
        let kinds = self.tree_hier.get_or_insert_with(|| crate::tree_hier::load(config.project_root.as_deref()));
        let pending: Vec<(u16, crate::tree_hier::HierKind)> = kinds
            .iter()
            .filter(|&(&kind, _)| {
                let k = usize::from(kind);
                !self.foliage_batches.hier.get(k).copied().unwrap_or(false)
                    && self.foliage_meshes.get(k).is_some_and(Option::is_some)
            })
            .map(|(&kind, hier)| (kind, hier.clone()))
            .collect();
        for (kind, hier) in pending {
            match self.palette_source(&hier.gltf, false, true) {
                Some(true) => {}
                Some(false) => continue,
                None => {
                    if let Some(kinds) = self.tree_hier.as_mut() {
                        kinds.remove(&kind);
                    }
                    continue;
                }
            }
            let Some(renderer) = self.renderer.as_mut().filter(|r| r.trees_on()) else { return };
            let parts: Vec<(u32, u32, u32)> = self.project_foliage_sources[&hier.gltf]
                .iter()
                .map(|p| (p.material_id, p.vertex_offset, p.index_offset))
                .collect();
            let variant = std::fs::read(&hier.sidecar)
                .ok()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                .and_then(|sidecar| crate::tree_hier::tree_variant(&sidecar, hier.variant, &parts));
            // `SOMNIUM_TREE_FAR`: a kind with an impostor is its impostor past that distance (app.rs draws it there).
            let impostor = self.foliage_impostor_meshes.get(usize::from(kind)).is_some_and(Option::is_some);
            let variant = variant.map(|mut v| {
                v.impostor = impostor;
                v
            });
            if variant.is_some_and(|variant| renderer.set_tree_variant(u32::from(kind), &variant)) {
                let marks = &mut self.foliage_batches.hier;
                if marks.len() <= usize::from(kind) {
                    marks.resize(usize::from(kind) + 1, false);
                }
                marks[usize::from(kind)] = true;
                info!(kind, gltf = %hier.gltf.display(), variant = hier.variant, "Tree renderer draws the kind");
            } else {
                warn!(kind, sidecar = %hier.sidecar.display(), "Tree hierarchy sidecar did not read; the kind draws as before");
                if let Some(kinds) = self.tree_hier.as_mut() {
                    kinds.remove(&kind);
                }
            }
        }
        // Forest patches (`SOMNIUM_TREE_PATCH`, tree_hier.rs): each goes to the tree renderer once its glTF is in.
        if self.tree_patches.is_none() {
            self.tree_patches = Some(crate::tree_hier::load_patches(self.config.project_root.as_deref()));
        }
        let pending = self.tree_patches.take().unwrap_or_default();
        if pending.is_empty() {
            self.tree_patches = Some(pending);
            return;
        }
        let mut sidecars: std::collections::HashMap<std::path::PathBuf, Option<serde_json::Value>> = Default::default();
        let mut waiting = Vec::new();
        let (mut set, mut failed) = (0u32, 0u32);
        for (index, patch) in pending {
            let loaded = self.palette_source(&patch.hier.gltf, false, true);
            let renderer = self.renderer.as_mut().filter(|r| r.trees_on());
            let (Some(true), Some(renderer)) = (loaded, renderer) else {
                if loaded.is_some() {
                    waiting.push((index, patch));
                } else {
                    failed += 1;
                }
                continue;
            };
            let parts: Vec<(u32, u32, u32)> = self.project_foliage_sources[&patch.hier.gltf]
                .iter()
                .map(|p| (p.material_id, p.vertex_offset, p.index_offset))
                .collect();
            let sidecar = sidecars.entry(patch.hier.sidecar.clone()).or_insert_with(|| {
                std::fs::read(&patch.hier.sidecar).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok())
            });
            // A patch's model sits past the kinds' (a kind is a u16).
            let id = 0x1_0000 + index;
            let variant = sidecar.as_ref().and_then(|s| crate::tree_hier::patch_variant(s, patch.hier.variant, &parts));
            if variant.is_some_and(|v| renderer.set_tree_variant(id, &v))
                && renderer.set_tree_patch(index, id, patch.at.into(), patch.key, patch.trees)
            {
                set += 1;
            } else {
                failed += 1;
            }
        }
        if set + failed > 0 {
            info!(set, failed, waiting = waiting.len(), "Forest patches to the tree renderer");
        }
        self.tree_patches = Some(waiting);
    }

    /// Ask for the palette meshes the terrains in the world draw (their painted kinds, and the cover their ground set
    /// grows), as a frame's foliage pass does. Called while a first fill holds the frame, so the palette is read
    /// beside the cells and the first frame has its trees.
    pub(super) fn prefetch_foliage_palette(&mut self) {
        for kind in self.palette_kinds_wanted() {
            self.ensure_palette_mesh(kind);
        }
    }

    /// The kinds the terrains in the world draw: their painted ones, and the cover their ground set grows.
    pub(super) fn palette_kinds_wanted(&mut self) -> std::collections::BTreeSet<u16> {
        let mut wanted = std::collections::BTreeSet::new();
        let terrains: Vec<(u32, String)> = self
            .world
            .entities_with::<TerrainComponent>()
            .filter_map(|e| {
                if crate::is_hidden(&self.world, e) || !self.world.get::<FoliageComponent>(e)?.enabled {
                    return None;
                }
                let layer_set = self
                    .world
                    .get::<crate::cell_streaming::TerrainStreamingComponent>(e)
                    .map(|streaming| streaming.layer_set.clone())
                    .unwrap_or_default();
                Some((self.world.get::<TerrainComponent>(e)?.terrain_id, layer_set))
            })
            .collect();
        for (terrain_id, layer_set) in terrains {
            let kinds = {
                let Some(terrain) = self.renderer.as_ref().and_then(|renderer| renderer.terrain(terrain_id)) else {
                    continue;
                };
                let grid = self.foliage_grids.entry(terrain_id).or_default();
                grid.refresh(terrain.edit_revision, &terrain.painted_foliage);
                grid.kinds.clone()
            };
            wanted.extend(kinds);
            wanted.extend(
                self.project_foliage
                    .iter()
                    .filter(|(_, entry)| entry.ground_cover.as_ref().is_some_and(|cover| cover.grows_on(&layer_set)))
                    .map(|(kind, _)| *kind),
            );
        }
        wanted
    }
    fn foliage_kind_exists(&self, kind: u16) -> bool {
        (kind as usize) < FOLIAGE_PALETTE.len() || self.project_foliage.contains_key(&kind)
    }

    /// Everything the terrains' foliage part lists ([`crate::foliage_batches::FoliageTables`]) are made from that is not a
    /// terrain's own, folded: the kinds' uploaded meshes, the hosts still awaited, the kinds the tree renderer draws and
    /// those GPU grass replaces. A few thousand words, read off the tables themselves so no writer has to say it changed.
    fn foliage_stamp(&self) -> u64 {
        use std::hash::Hasher;
        let mut h = crate::ground_cover::IdHasher::default();
        for meshes in [&self.foliage_meshes, &self.foliage_lod_meshes, &self.foliage_impostor_meshes] {
            for (kind, parts) in meshes.iter().enumerate().filter_map(|(k, m)| Some((k, m.as_ref()?))) {
                h.write_u64((kind as u64) << 32 | parts.len() as u64);
                for p in parts {
                    h.write_u64(u64::from(p.vertex_offset) << 32 | u64::from(p.index_offset));
                    h.write_u64(u64::from(p.index_count) << 32 | u64::from(p.material_id));
                }
            }
            h.write_u64(u64::MAX);
        }
        // What `hosts_drawn` reads. Failures only add up, so their number says them; while sources are being read, which
        // changes from frame to frame, each kind is asked.
        h.write_u64(self.foliage_failed.iter().filter(|&&failed| failed).count() as u64);
        h.write_u64(self.palette_failed.len() as u64);
        if !self.palette_reads.is_empty() {
            for (kind, _) in self.project_foliage.iter().filter(|(_, e)| e.hosts.is_some()) {
                h.write_u64(1 << 33 | u64::from(*kind) << 1 | u64::from(self.hosts_drawn(*kind)));
            }
        }
        for (kind, _) in self.foliage_batches.hier.iter().enumerate().filter(|(_, on)| **on) {
            h.write_u64(1 << 32 | kind as u64);
        }
        for name in self.renderer.as_ref().map_or(&[][..], |r| r.grass_replaces()) {
            h.write(name.as_bytes());
        }
        h.finish()
    }

    /// Whether a kind's hosts (`ProjectEntry::hosts`) let it draw this frame: none has failed and none is still
    /// being read. A kind without hosts always may.
    pub(super) fn hosts_drawn(&self, kind: u16) -> bool {
        let Some(hosts) = self.project_foliage.get(&kind).and_then(|entry| entry.hosts.as_deref()) else {
            return true;
        };
        crate::foliage_palette::hosts_drawn(hosts, |host| {
            self.foliage_failed.get(usize::from(host)).copied().unwrap_or(false)
                || self.project_foliage.get(&host).is_some_and(|entry| {
                    self.palette_failed.contains(&entry.source) || self.palette_reads.contains_key(&entry.source)
                })
        })
    }

    fn foliage_kind_name(&self, kind: u16) -> &str {
        self.project_foliage
            .get(&kind)
            .map(|e| e.name.as_str())
            .or_else(|| FOLIAGE_PALETTE.get(kind as usize).map(|e| e.name))
            .unwrap_or("Unknown foliage")
    }

    fn foliage_palette_labels(&self) -> Vec<(u16, String)> {
        FOLIAGE_PALETTE
            .iter()
            .enumerate()
            .map(|(i, e)| (i as u16, e.name.to_owned()))
            .chain(
                self.project_foliage
                    .iter()
                    .map(|(&id, e)| (id, e.name.clone())),
            )
            .collect()
    }

    fn ensure_project_palette_mesh(&mut self, kind: u16) {
        let index = kind as usize;
        // Past every table: no palette or sidecar can name it (both refuse it), so it is drawn as unavailable.
        if index >= FOLIAGE_KINDS || self.foliage_meshes[index].is_some() || self.foliage_failed[index] {
            return;
        }
        let Some(entry) = self.project_foliage.get(&kind).cloned() else {
            warn!(kind, "Painted foliage kind has no project palette entry");
            self.foliage_failed[index] = true;
            return;
        };
        // A streamed world reads the kind's sources off the main thread (`palette_source`): the kind is drawn once
        // its own mesh and its far forms are all in. Any other scene loads them here and now, as it always has.
        if self.cell_streamer.key.is_some() {
            let mut waiting = false;
            let wanted = [
                (Some(&entry.source), true),
                (entry.lod.as_ref().map(|lod| &lod.source), false),
                (entry.impostor.as_ref().map(|impostor| &impostor.source), false),
            ];
            for (source, own) in wanted {
                let Some(source) = source else { continue };
                match self.palette_source(source, own, false) {
                    Some(true) => {}
                    Some(false) => waiting = true,
                    // Its own mesh did not read: the kind is not drawn. A far form that did not read is left out
                    // below, with a warning, and the kind keeps its full geometry.
                    None if own => {
                        self.foliage_failed[index] = true;
                        return;
                    }
                    None => {}
                }
            }
            if waiting {
                return;
            }
        }
        if !self.project_foliage_sources.contains_key(&entry.source) {
            let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) else {
                return;
            };
            let scene = match somnium_asset::load_gltf(&entry.source) {
                Ok(scene) => scene,
                Err(error) => {
                    warn!(%error, source=%entry.source.display(),"Project foliage import failed");
                    self.foliage_failed[index] = true;
                    return;
                }
            };
            // Project materials are authored content. Preserve their alpha,
            // transmission and roughness instead of applying legacy palette guesses.
            let uploaded = renderer.upload_scene(ctx, &scene);
            let parts = uploaded
                .iter()
                .map(|node| FoliagePart {
                    vertex_offset: node.vertex_offset,
                    index_offset: node.index_offset,
                    index_count: node.index_count,
                    material_id: node.material_id,
                    local: node.transform,
                    is_leaf: scene
                        .materials
                        .get(node.material_index)
                        .is_some_and(|material| {
                            material.foliage
                                || material.alpha_mode != somnium_asset::AlphaMode::Opaque
                        }),
                })
                .collect();
            self.project_foliage_sources
                .insert(entry.source.clone(), parts);
        }
        let source = &self.project_foliage_sources[&entry.source];
        let adjustment = entry
            .local_transform
            .map_or(glam::Mat4::IDENTITY, |m| glam::Mat4::from_cols_array(&m));
        let mut parts = Vec::with_capacity(entry.primitives.len());
        for ordinal in &entry.primitives {
            let Some(mut part) = source.get(*ordinal as usize).copied() else {
                warn!(
                    kind,
                    ordinal, "Project foliage primitive ordinal is outside its source"
                );
                self.foliage_failed[index] = true;
                return;
            };
            part.local = adjustment * part.local;
            parts.push(part);
        }
        info!(kind,name=%entry.name,parts=parts.len(),"Project foliage palette entry ready");
        self.foliage_meshes[index] = Some(parts);
        if let Some(lod) = &entry.lod {
            self.foliage_lod_meshes[index] = self.alternate_foliage_mesh(kind, lod, adjustment, "LOD");
        }
        if let Some(impostor) = &entry.impostor {
            self.foliage_impostor_meshes[index] = self.alternate_foliage_mesh(kind, impostor, adjustment, "impostor");
        }
    }

    /// A palette entry's LOD or impostor mesh: its source uploaded once, its primitives in order. `None` when it
    /// cannot be had; the entry then keeps drawing what it has.
    fn alternate_foliage_mesh(
        &mut self,
        kind: u16,
        alt: &crate::foliage_palette::ProjectLod,
        adjustment: glam::Mat4,
        what: &str,
    ) -> Option<Vec<FoliagePart>> {
        if !self.project_foliage_sources.contains_key(&alt.source) {
            let (renderer, ctx) = self.renderer.as_mut().zip(self.render_ctx.as_ref())?;
            match somnium_asset::load_gltf(&alt.source) {
                Ok(scene) => {
                    let nodes = renderer.upload_scene(ctx, &scene);
                    let parts = nodes
                        .iter()
                        .map(|node| FoliagePart {
                            vertex_offset: node.vertex_offset,
                            index_offset: node.index_offset,
                            index_count: node.index_count,
                            material_id: node.material_id,
                            local: node.transform,
                            is_leaf: false,
                        })
                        .collect();
                    self.project_foliage_sources.insert(alt.source.clone(), parts);
                }
                Err(error) => {
                    warn!(%error, kind, what, "Foliage alternate mesh import failed; retaining full geometry");
                    return None;
                }
            }
        }
        let source = &self.project_foliage_sources[&alt.source];
        let parts: Option<Vec<_>> = alt
            .primitives
            .iter()
            .map(|ordinal| {
                let mut part = *source.get(*ordinal as usize)?;
                part.local = adjustment * part.local;
                Some(part)
            })
            .collect();
        if parts.is_none() {
            warn!(kind, what, "Foliage alternate mesh ordinal missing; retaining full geometry");
        }
        parts
    }
}
