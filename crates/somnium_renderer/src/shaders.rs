//! The renderer's WGSL module registry (Phase MORROWIND, MORROWIND-C).
//!
//! Every `.wgsl` file under `src/shaders/` is registered here, once, under the
//! name `//!include` uses. Before this, composition was a `format!` of
//! `include_str!` calls at each pass's construction site — and the *order* of
//! those calls was load-bearing, invisible from the shader, and duplicated with
//! drift across `shading.rs`, `restir_gi.rs` and `lighting_extra.rs`. A shader
//! that needs `brdf.wgsl` now says so at the top of its own source.
//!
//! # Why a `Mutex` rather than `&mut`
//!
//! [`somnium_shader::ShaderSystem`] takes `&mut self` to resolve, because
//! resolving populates a cache. Threading `&mut` through every pass constructor
//! would put a borrow of the renderer's shader system into a dozen signatures
//! that otherwise take only `&Device`, and pass construction is a cold path
//! where lock contention is not a concern. The lock buys a `&self` API and
//! costs nothing that can be measured.
//!
//! # Hot reload paths
//!
//! Each module is registered with the path it lives at in the working tree, so
//! a debug build can watch it. Release builds never poll, and the compiled-in
//! `include_str!` text is the only source they use — a shipped build needs no
//! `.wgsl` files on disk.

use std::sync::Mutex;

use somnium_shader::{
    Defines, ModuleId, ReloadOutcome, ShaderError, ShaderKey, ShaderSystem, SpirvEntryPoint,
};

/// Registers every shader module, and gives each a name and a watch path.
///
/// The macro exists so adding a shader is one line in one place. The failure it
/// prevents is the one this whole sub-phase is about: a file that exists, is
/// `include_str!`d somewhere, and is invisible to the system that is supposed
/// to know about every shader.
macro_rules! register_modules {
    ($system:expr, $($name:literal),* $(,)?) => {
        $(
            $system.register_watched(
                $name,
                include_str!(concat!("shaders/", $name)),
                std::path::PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"), "/src/shaders/", $name
                )),
            );
        )*
    };
}

/// Define bits. Registered by name so `//!if SKINNED` resolves and `//!if
/// SKINED` is a compile error rather than a silently disabled block.
pub mod define {
    use somnium_shader::Defines;

    /// Bit index and name pairs, registered at startup.
    pub const ALL: &[(u32, &str)] = &[(SKINNED_BIT, "SKINNED"), (DREAMS_STF_BIT, "DREAMS_STF"), (2, "LOCAL_SHADOWS"), (3, "GROUND_BLEND"),
        (4, "TERRAIN_FAR_DETAIL"), (5, "CASCADE_SUN"), (6, "VERTEX_TANGENTS"), (7, "DEEP_SNOW"), (8, "EARLY_DEPTH")];
    /// The 17 Dec 2026 surface work, all of it, for the tests; [`surface`] is what a run composes with.
    pub const ALL_SURFACE: Defines =
        Defines::bit(3).with(Defines::bit(4)).with(Defines::bit(5)).with(Defines::bit(6)).with(Defines::bit(7));

    /// The surface work this run's environment switches on. What is off is not in the shader's text at all.
    pub fn surface() -> Defines {
        [
            (3, crate::renderer::ground_blend_on()),
            // Far ground wears the tiles' far detail, so its own switch needs the terrain's.
            (4, crate::terrain::far_detail() > 0.0),
            (5, crate::renderer::cascade_penumbra() || crate::renderer::cascade_bias_m() > 0.0),
            (6, crate::geometry::vertex_tangents_on()),
            (7, crate::snow_map::deep_on()),
        ]
        .into_iter()
        .filter(|(_, on)| *on)
        .fold(Defines::NONE, |set, (bit, _)| set.with(Defines::bit(bit)))
    }
    /// The card can be told to test depth before a fragment that writes memory (surface_kind.rs).
    pub const EARLY_DEPTH: Defines = Defines::bit(8);
    /// Optional hardware ray queries for practical-light occlusion.
    pub const LOCAL_SHADOWS: Defines = Defines::bit(2);

    /// Skinned geometry. **Not yet used by any shader** — MORROWIND-U adds the
    /// `//!if SKINNED` blocks. It is registered now because the exit criterion
    /// for MORROWIND-C is that adding it takes no edit to `renderer.rs`, and a
    /// define that cannot be named cannot be tested for that.
    pub const SKINNED_BIT: u32 = 0;

    /// [`SKINNED_BIT`] as a set.
    pub const SKINNED: Defines = Defines::bit(SKINNED_BIT);

    /// Include the DREAMS-B terrain stochastic-filter adapter only in shading.
    pub const DREAMS_STF_BIT: u32 = 1;

    /// [`DREAMS_STF_BIT`] as a set.
    pub const DREAMS_STF: Defines = Defines::bit(DREAMS_STF_BIT);
}

/// `SOMNIUM_SHADER_SALT`: a measuring rail for a cold first run, not a feature.
///
/// The driver keeps compiled pipelines on disk under a hash of the SPIR-V, shared by every program on the machine, so a
/// second run never shows what a player's first one costs, and that cache is not ours to clear. With a salt, every
/// composed module ends in a comment naming it and the instance turns on `InstanceFlags::DEBUG`, which writes the WGSL
/// into the SPIR-V: new text, new hash, a cold compile for every pipeline built from composed WGSL. Prebuilt SPIR-V
/// (Slang, FSR) and the few inline sources stay warm. Use a new salt for each cold run.
pub fn salt() -> Option<&'static str> {
    static SALT: std::sync::LazyLock<Option<String>> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_SHADER_SALT").ok().filter(|s| !s.is_empty()));
    SALT.as_deref()
}

/// The renderer's shader system.
pub struct Shaders {
    system: Mutex<ShaderSystem>,
}

impl Default for Shaders {
    fn default() -> Self {
        Self::new()
    }
}

impl Shaders {
    /// Register every shader module in the crate.
    #[must_use]
    pub fn new() -> Self {
        let mut system = ShaderSystem::new();
        for (bit, name) in define::ALL {
            system.register_define(*bit, name);
        }
        register_modules!(
            system,
            "atmosphere.wgsl",
            "sky_eye.wgsl",
            "storm.wgsl",
            "lightning.wgsl",
            "precipitation.wgsl",
            // 12 Nov 2026: the planet over the horizon, drawn on the sky by shading (somnium.SkyPlanet; Sunscar).
            "sky_planet.wgsl",
            // 12 Nov 2026: the sun seen through the Lid's wreck (TimeOfDay sun_wreck; Sunscar).
            "sky_sun.wgsl",
            // 25 Dec 2026: the broken star (sun_wreck 4), its own pass (Sunscar).
            "sky_star.wgsl",
            "star.wgsl",
            "fog_beyond.wgsl",
            "skinning.wgsl",
            "atmosphere_lut.wgsl",
            "auto_exposure.wgsl",
            "bloom.wgsl",
            "brdf.wgsl",
            "cas.wgsl",
            "census.wgsl",
            "surface_kind.wgsl",
            "classify.wgsl",
            "clipmap_gen.wgsl",
            "clipmap_shade.wgsl",
            "clouds.wgsl",
            "clouds_composite.wgsl",
            "clouds_noise.wgsl",
            "cloud_sun.wgsl",
            "cull.wgsl",
            "instance_batch.wgsl",
            "dof.wgsl",
            "ddgi.wgsl",
            "depth_tie.wgsl",
            "froxel_depth.wgsl",
            "fsr_sanitize.wgsl",
            "fsr_untonemap.wgsl",
            "fxaa.wgsl",
            "gi_accumulate.wgsl",
            "gizmo.wgsl",
            "global_pool.wgsl",
            "dream_lens.wgsl",
            "tone_curves.wgsl",
            "snow.wgsl",
            // 25 Dec 2026: the winter country's snow (SOMNIUM_DEEP_SNOW; Sunscar).
            "snow_deep.wgsl",
            "standing_water.wgsl",
            "ground_blend.wgsl",
            "game_highlight.wgsl",
            "game_highlight_mask.wgsl",
            "editor_glow.wgsl",
            "grid.wgsl",
            "gtao.wgsl",
            "hextile.wgsl",
            "hiz.wgsl",
            "hiz_read.wgsl",
            "ibl_gen.wgsl",
            "light_gizmo.wgsl",
            "lighting_extra.wgsl",
            "motion_blur.wgsl",
            "path_denoise.wgsl",
            "path_tracer.wgsl",
            "lamp_bounce.wgsl",
            "spot_cookie.wgsl",
            "oit_composite.wgsl",
            "outline.wgsl",
            "particle.wgsl",
            "plume.wgsl",
            "pixel_class.wgsl",
            "postprocess.wgsl",
            "present.wgsl",
            "restir_di.wgsl",
            "restir_gi.wgsl",
            "rt_debug.wgsl",
            "rt_alpha.wgsl",
            "rt_hit.wgsl",
            "sampling.wgsl",
            "scene_capture.wgsl",
            "shading.wgsl",
            "shadow.wgsl",
            "skin_scatter.wgsl",
            "mesh_blend.wgsl",
            "smaa.wgsl",
            "spd.wgsl",
            "taa.wgsl",
            "terrain_material.wgsl",
            "terrain_morph.wgsl",
            "terrain_splat_core.wgsl",
            "transparent.wgsl",
            "underwater.wgsl",
            "velocity.wgsl",
            "visibility.wgsl",
            "volumetric.wgsl",
            "water.wgsl",
            "water_reflection.wgsl",
            "water_spectrum.wgsl",
            "wind.wgsl",
            "preview_studio.wgsl",
            "grass_blade.wgsl",
            "grass_pool.wgsl",
            "grass_gen.wgsl",
            "grass_vis.wgsl",
            "cover_census.wgsl",
            "tree_select.wgsl",
        );
        // SAFETY: this is a checked-in Somnium-authored artifact produced by
        // the pinned Slang compiler. `tools/slangcook/run.py --check` recooks
        // and byte-compares it; runtime code never accepts external SPIR-V.
        unsafe {
            system.register_spirv(
                "dreams_grain.slang",
                include_bytes!("shaders/dreams_grain.spv"),
                // Slang preserves `build_masks` as the source symbol but emits
                // the selected stage entry as SPIR-V's canonical `main`.
                &[SpirvEntryPoint::new("main", (8, 8, 1))],
            )
        }
        .expect("checked-in dreams_grain.spv is a valid SPIR-V artifact");
        let shaders = Self {
            system: Mutex::new(system),
        };
        shaders.install_folder();
        shaders
    }

    /// `SOMNIUM_SHADER_DIR=<folder>`: every registered module with a file of its name there draws with that text, in
    /// any build, so a look is tried without a rebuild (Sunscar, 25 Dec 2026). A bad file is reported and left out.
    fn install_folder(&self) {
        let Some(folder) = std::env::var_os("SOMNIUM_SHADER_DIR").filter(|v| !v.is_empty()) else { return };
        let Ok(entries) = std::fs::read_dir(&folder) else {
            tracing::error!(folder = %folder.to_string_lossy(), "SOMNIUM_SHADER_DIR is not a folder");
            return;
        };
        let mut files: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        files.sort();
        for path in files {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
            let known = self.system.lock().expect("shader system poisoned").registry().id(name).is_some();
            if !known {
                continue;
            }
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let failures = self.install_source(name, text).failures;
                    if failures.is_empty() {
                        tracing::info!(name, "shader from SOMNIUM_SHADER_DIR");
                    } else {
                        tracing::error!(name, count = failures.len(), "shader from SOMNIUM_SHADER_DIR not installed");
                    }
                }
                Err(error) => tracing::error!(name, %error, "shader from SOMNIUM_SHADER_DIR not read"),
            }
        }
    }

    /// The id of a registered module.
    ///
    /// # Panics
    ///
    /// Panics on an unregistered name. The names are literals in this file and
    /// in `//!include` directives that the resolver already validates, so a
    /// miss here is a typo in engine code rather than anything a user can
    /// cause — and failing loudly at startup beats a pass silently not drawing.
    #[must_use]
    pub fn id(&self, name: &str) -> ModuleId {
        self.system
            .lock()
            .expect("shader system poisoned")
            .registry()
            .id(name)
            .unwrap_or_else(|| panic!("shader module `{name}` is not registered in shaders.rs"))
    }

    /// Resolve a module's composed WGSL.
    pub fn source(&self, name: &str, defines: Defines) -> Result<String, ShaderError> {
        let key = ShaderKey {
            module: self.id(name),
            defines,
        };
        self.system
            .lock()
            .expect("shader system poisoned")
            .source(key)
            .map(|text| {
                // The light's switches (`light_switches.rs`): the text as it was unless one is set.
                let text = crate::light_switches::get().tune(name, text);
                match salt() {
                    Some(salt) => format!("{text}\n// salt {salt}\n"),
                    None => text.into_owned(),
                }
            })
    }

    /// The names of every module a composed root draws from, itself included.
    ///
    /// Sorted, so a caller comparing two roots gets a stable answer.
    #[must_use]
    pub fn dependency_names(&self, name: &str, defines: Defines) -> Vec<&'static str> {
        let id = self.id(name);
        let system = self.system.lock().expect("shader system poisoned");
        let registry = system.registry();
        let mut names: Vec<_> = registry
            .dependencies(id, defines)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|dep| registry.name(dep))
            .collect();
        names.sort_unstable();
        names
    }

    /// Resolve a module's composed WGSL, panicking with the diagnostic.
    ///
    /// For pass construction, which happens once at startup and has no useful
    /// recovery: a shader that will not compose means the engine cannot draw,
    /// and the message is worth more than the graceful degradation.
    #[must_use]
    pub fn source_or_panic(&self, name: &str) -> String {
        self.source(name, Defines::NONE)
            .unwrap_or_else(|error| panic!("shader composition failed: {error}"))
    }

    /// Build a `wgpu::ShaderModule` from a composed module.
    pub fn module(
        &self,
        device: &wgpu::Device,
        name: &str,
        defines: Defines,
    ) -> Result<wgpu::ShaderModule, ShaderError> {
        // A switched light composes through `source` (as a salt does), so the registry's cached text is not used.
        if salt().is_some() || crate::light_switches::get().changes_shaders() {
            return Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(self.source(name, defines)?.into()),
            }));
        }
        let key = ShaderKey {
            module: self.id(name),
            defines,
        };
        self.system
            .lock()
            .expect("shader system poisoned")
            .module(device, key)
    }

    /// Build a passthrough module from a checked-in Slang/SPIR-V artifact.
    pub fn slang_module(
        &self,
        device: &wgpu::Device,
        name: &str,
    ) -> Result<wgpu::ShaderModule, ShaderError> {
        self.system
            .lock()
            .expect("shader system poisoned")
            .spirv_module(device, name)
    }

    /// Poll watched files and apply what changed. Debug builds only.
    ///
    /// `validate` is handed the root module's name, the composed source for
    /// each dependent variant, and the map from that source's lines back to the
    /// files they were written in. It should return the compiler's diagnostic
    /// on failure. **A module whose new source does not validate is not
    /// installed**, its old text stays, and the diagnostic comes back in
    /// [`ReloadOutcome::failures`] — the caller shows it and keeps drawing with
    /// the pipelines it already had.
    pub fn poll_reload(
        &self,
        validate: impl FnMut(&str, &str, &somnium_shader::SourceMap) -> Result<(), String>,
    ) -> ReloadOutcome {
        let mut system = self.system.lock().expect("shader system poisoned");
        let changed = system.poll_reload();
        if changed.is_empty() {
            return ReloadOutcome::default();
        }
        system.apply_reload(changed, validate)
    }

    /// Install `source` as the module `name`'s text now, as a hot reload does after an edit, in any build: for a tool
    /// that draws with the working tree's shaders without a rebuild (Sunscar's windowless cloud pictures, 12 Nov
    /// 2026). Before the passes that use the module are built. A source that does not resolve is not installed and
    /// comes back in the outcome's failures.
    pub fn install_source(&self, name: &str, source: String) -> ReloadOutcome {
        let id = self.id(name);
        let mut system = self.system.lock().expect("shader system poisoned");
        system.apply_reload(vec![(id, source)], |_, _, _| Ok(()))
    }

    /// The variant budget report (plan §8 item 4).
    #[must_use]
    pub fn budget_table(&self) -> String {
        self.system
            .lock()
            .expect("shader system poisoned")
            .budget_table()
    }

    /// The first 16 hex digits of a SHA-256 over every registered module's name and text, and the salt: changes when
    /// any shader does.
    ///
    /// ponytail: the WGSL alone, not the SPIR-V wgpu makes of it, so a wgpu upgrade that changes no shader keeps
    /// the same answer (a game that skips its warm-up on it then compiles on demand once); hash naga's output if
    /// that ever matters.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        let system = self.system.lock().expect("shader system poisoned");
        let registry = system.registry();
        let mut hash = Sha256::new();
        for id in registry.ids() {
            hash.update(registry.name(id).unwrap_or_default());
            hash.update(registry.raw_source(id).unwrap_or_default());
        }
        hash.update(salt().unwrap_or_default());
        let switches = crate::light_switches::get();
        if switches.changes_shaders() {
            hash.update(switches.summary());
        }
        hash.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
    }
}

/// The byte offset of `member` in the WGSL struct `name` of a composed module, and the struct's size, as naga lays
/// them out: for tests that hold a Rust uniform to its shader.
#[cfg(test)]
pub(crate) fn wgsl_member_offset(text: &str, name: &str, member: &str) -> (u32, u32) {
    let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{name}'s module does not parse: {e}"));
    for (_, ty) in module.types.iter() {
        if ty.name.as_deref() == Some(name)
            && let naga::TypeInner::Struct { members, span } = &ty.inner
        {
            let m = members
                .iter()
                .find(|m| m.name.as_deref() == Some(member))
                .unwrap_or_else(|| panic!("{name} has no member {member}"));
            return (m.offset, *span);
        }
    }
    panic!("no struct {name}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The aerosols' run-time factor (sunscar-engine, 27 Nov 2026): every Mie term in the shaders is times
    /// `atmosphere_aerosol`, and every composed module that reaches one sets it from its own uniform at the top of
    /// each entry point that does (the LUTs, the sky cube, the froxels, the aerial perspective). A module that only
    /// samples the LUTs gets the factor through them. A new module that reads a Mie term fails here until it is
    /// listed with its assignments.
    #[test]
    fn every_module_that_reads_mie_gets_the_factor() {
        const MIE: [&str; 5] = ["atmosphere_extinction(", "raymarch_sky", "compute_transmittance(", "MIE_SCATTERING", "MIE_EXTINCTION"];
        // The root, the assignment its entry points make, and how many make it.
        let expected = [
            ("atmosphere_lut.wgsl", "atmosphere_aerosol = lut_air.x;", 2),
            ("clouds.wgsl", "atmosphere_aerosol = cp.haze_a.w;", 1),
            ("ibl_gen.wgsl", "atmosphere_aerosol = params.clouds.z;", 2),
            ("shading.wgsl", "atmosphere_aerosol = volumetric_range.b.z;", 1),
            ("volumetric.wgsl", "atmosphere_aerosol = vol.aerosol;", 1),
        ];
        let shaders = Shaders::new();
        let ids: Vec<_> = shaders.system.lock().unwrap().registry().ids().collect();
        let mut readers = Vec::new();
        for id in ids {
            let (name, own) = {
                let system = shaders.system.lock().unwrap();
                let registry = system.registry();
                (registry.name(id).unwrap(), registry.raw_source(id).unwrap_or_default().to_owned())
            };
            if name == "atmosphere.wgsl" || !MIE.iter().any(|m| own.contains(m)) {
                continue;
            }
            readers.push(name);
            let (_, assignment, entries) = expected
                .iter()
                .find(|(root, ..)| *root == name)
                .unwrap_or_else(|| panic!("{name} reads a Mie term and is not listed with its factor"));
            assert_eq!(own.matches(assignment).count(), *entries, "{name}: each entry point sets the factor");
            // Every direct Mie constant is times the factor, the const lines aside.
            for line in own.lines().filter(|l| l.contains("MIE_SCATTERING") || l.contains("MIE_EXTINCTION")) {
                assert!(line.contains("* atmosphere_aerosol"), "{name}: `{}` misses the factor", line.trim());
            }
        }
        readers.sort_unstable();
        assert_eq!(readers, expected.iter().map(|(root, ..)| *root).collect::<Vec<_>>());
        // In the shared module: the extinction and both sky marches carry it, and nothing else reads the constants.
        let atmosphere = shaders.source_or_panic("atmosphere.wgsl");
        assert_eq!(atmosphere.matches("var<private> atmosphere_aerosol: f32 = 1.0;").count(), 1);
        assert_eq!(atmosphere.matches("vec3<f32>(MIE_EXTINCTION * atmosphere_aerosol) * d.y").count(), 1);
        assert_eq!(atmosphere.matches("MIE_SCATTERING * atmosphere_aerosol * density.y").count(), 2);
        assert_eq!(atmosphere.matches("MIE_SCATTERING").count() + atmosphere.matches("MIE_EXTINCTION").count(), 5);
    }

    /// Every registered module composes.
    ///
    /// This is the migration's own regression test and the reason it can be
    /// trusted without a GPU: it resolves every shader in the crate, so a
    /// `//!include` naming a file that does not exist, a cycle, or a typo in a
    /// `//!if` fails here rather than at device creation on someone's machine.
    #[test]
    fn every_registered_module_composes() {
        let shaders = Shaders::new();
        let system = shaders.system.lock().unwrap();
        let ids: Vec<_> = system.registry().ids().collect();
        drop(system);
        assert!(
            ids.len() >= 50,
            "expected the whole shader set, got {}",
            ids.len()
        );

        for id in ids {
            let name = {
                let system = shaders.system.lock().unwrap();
                system.registry().name(id).unwrap()
            };
            shaders
                .source(name, Defines::NONE)
                .unwrap_or_else(|error| panic!("{name} does not compose: {error}"));
        }
    }

    /// The light's switches, all set, leave every module that validated still valid (naga, no GPU): each value lands
    /// as a well-formed WGSL literal, and GTAO's half floats are a storage format (sunscar-engine, 26 Nov 2026).
    #[test]
    fn the_light_switches_keep_every_shader_valid() {
        let switched = crate::light_switches::LightSwitches {
            mie_scale: 25.0,
            mie_g: 0.7,
            gi_hit_sky: 0.5,
            gtao_rgba16f: true,
            env_cube: 1024,
            planet_air: 0.5,
            gi_sky_traced: true,
            gi_contact: true,
            night_traced: true,
            fog_traced: true,
            fog_sky_traced: true,
            gi_bounce_frames: Some(64.0),
            gi_speck_step: 3,
            gi_firefly_ratio: 4.0,
            gi_plane_test: true,
            terrain_morph_fix: true,
            sun_close: true,
            calm_glints: true,
            grass_far: true,
            lamp_memory: 3,
            gi_second_bounce: 1.0,
            gi_every: 2,
            lamp_soft: 0.1,
            local_exposure: 0.6,
            fog_traced_far: true,
            sun_clip: true,
            impostor_leaf_fresnel: true,
            impostor_crown_shade: 0.8,
            steady_streaks: true,
            living_faces: true,
            body_march: true,
            dry_ground: true,
            impostor_crown_sky: true,
            room_mirror: true,
            mirror_bounce: true,
            cloud_haze: true,
            heap_underside: true,
            wet_shore: 0.8,
            water_nets: 1.0,
            day_flames: 0.1,
            smoke_by_night: true,
            smoke_roofed: true,
            smoke_plume: true,
            soft_puffs: true,
            hiz_whole: true,
            gi_ground_roof: true,
            night_fill: 3.0,
            cliff_true: true,
            from_eye: true,
        };
        let valid = |text: &str| {
            naga::front::wgsl::parse_str(text).is_ok_and(|module| {
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .is_ok()
            })
        };
        let shaders = Shaders::new();
        let ids: Vec<_> = shaders.system.lock().unwrap().registry().ids().collect();
        let mut checked = Vec::new();
        for id in ids {
            let name = shaders.system.lock().unwrap().registry().name(id).unwrap();
            let text = shaders.source(name, Defines::NONE).unwrap();
            let tuned = switched.tune(name, &text);
            if tuned.as_ref() == text.as_str() || !valid(&text) {
                continue;
            }
            assert!(valid(&tuned), "{name} no longer validates with the light switches set");
            checked.push(name);
        }
        assert!(checked.contains(&"gtao.wgsl") && checked.len() >= 5, "switched and checked: {checked:?}");
    }

    #[test]
    fn slang_and_wgsl_have_one_registry_answer() {
        let shaders = Shaders::new();
        let system = shaders.system.lock().unwrap();
        let names = system.registered_names();
        assert!(names.contains(&"shading.wgsl"));
        assert!(names.contains(&"dreams_grain.slang"));
        assert!(
            system
                .spirv_words("dreams_grain.slang")
                .is_some_and(|words| words.len() > 100),
            "the Slang module must be a real artifact, not a marker"
        );
    }

    /// `shading.wgsl` composes the former modules plus the extracted terrain core.
    ///
    /// The acceptance case from the plan, asserted rather than assumed. The
    /// order in the resolved text is dependencies-first, which the shipped
    /// renderer already proves is fine — `restir_gi.rs` concatenated its root
    /// *first* and its dependencies after, so WGSL module-scope forward
    /// references were already in use before this change.
    #[test]
    fn shading_composes_the_raster_terrain_modules() {
        let shaders = Shaders::new();
        let mut expected = vec![
            "global_pool.wgsl",
            "brdf.wgsl",
            "sampling.wgsl",
            "atmosphere.wgsl",
            "hextile.wgsl",
            "terrain_material.wgsl",
            "terrain_splat_core.wgsl",
            "clipmap_shade.wgsl",
            "wind.wgsl",
            "sky_eye.wgsl",
            "sky_planet.wgsl",
            "sky_sun.wgsl",
            "shading.wgsl",
            "terrain_morph.wgsl",
            "froxel_depth.wgsl",
            // 17 Oct 2026: every spot cone's shape and cookie (small, bounded; no noise or parallax).
            "spot_cookie.wgsl",
            // 7 Nov 2026: snow lying on surfaces (its own uniform at group 1 binding 34; off unless a look turns it on).
            "snow.wgsl",
            // 25 Dec 2026: the winter country's snow (behind DEEP_SNOW, off unless set; no bindings of its own).
            "snow_deep.wgsl",
            "standing_water.wgsl",
            // 19 Nov 2026: GPU grass blades rebuilt from the pool (no bindings of their own).
            "grass_pool.wgsl",
            "grass_blade.wgsl",
            // 11 Nov 2026: meshes blending into the ground (the live terrains at binding 36; off unless asked for).
            "ground_blend.wgsl",
        ];
        expected.sort_unstable();
        assert_eq!(
            shaders.dependency_names("shading.wgsl", define::ALL_SURFACE),
            expected,
            "raster shading must keep the full terrain material and its shared core"
        );
        assert!(
            shaders.source_or_panic("shading.wgsl").len() > 100_000,
            "resolved shading is suspiciously small"
        );
    }

    /// Terrain-aware ray-query roots compose only the bounded terrain core.
    ///
    /// The full raster material contains weight noise, hex tiling, and
    /// parallax. Letting that module into a ray-query root caused NVIDIA's
    /// Vulkan compiler to consume tens of gigabytes during startup.
    #[test]
    fn ray_query_roots_compose_only_the_bounded_terrain_core() {
        let shaders = Shaders::new();
        let mut gi = vec![
            "restir_gi.wgsl",
            "rt_hit.wgsl",
            "rt_alpha.wgsl",
            "global_pool.wgsl",
            "brdf.wgsl",
            "sampling.wgsl",
            "atmosphere.wgsl",
            "terrain_splat_core.wgsl",
            "lamp_bounce.wgsl",
            // The bounce light shapes spot cones like the raster does (17 Oct 2026); a few lines, no heavy modules.
            "spot_cookie.wgsl",
            // A grass blade's normal (19 Nov 2026): the blade and its wind, pure functions.
            "grass_pool.wgsl",
            "grass_blade.wgsl",
            "wind.wgsl",
        ];
        gi.sort_unstable();
        assert_eq!(
            shaders.dependency_names("restir_gi.wgsl", Defines::NONE),
            gi
        );

        let mut extra = vec![
            "lighting_extra.wgsl",
            "rt_hit.wgsl",
            "rt_alpha.wgsl",
            "global_pool.wgsl",
            "brdf.wgsl",
            "sampling.wgsl",
            "atmosphere.wgsl",
            "terrain_splat_core.wgsl",
            "grass_pool.wgsl",
            "grass_blade.wgsl",
            "wind.wgsl",
        ];
        extra.sort_unstable();
        assert_eq!(
            shaders.dependency_names("lighting_extra.wgsl", Defines::NONE),
            extra
        );

        let mut water = vec![
            "water_reflection.wgsl",
            "cloud_sun.wgsl",
            "lamp_bounce.wgsl",
            "spot_cookie.wgsl",
            "rt_hit.wgsl",
            "rt_alpha.wgsl",
            "global_pool.wgsl",
            "brdf.wgsl",
            "terrain_splat_core.wgsl",
        ];
        water.sort_unstable();
        assert_eq!(
            shaders.dependency_names("water_reflection.wgsl", Defines::NONE),
            water
        );
    }

    /// A composed module contains each shared dependency exactly once.
    ///
    /// WGSL has no include guards, so a duplicated struct is a redefinition
    /// error. `restir_gi.wgsl` pulls `brdf.wgsl` both directly and through
    /// other modules.
    #[test]
    fn shared_dependencies_appear_once() {
        let shaders = Shaders::new();
        for root in ["shading.wgsl", "restir_gi.wgsl", "lighting_extra.wgsl"] {
            let source = shaders.source_or_panic(root);
            let brdf = shaders.source_or_panic("brdf.wgsl");
            if let Some(first) = brdf.lines().find(|l| l.trim_start().starts_with("fn ")) {
                assert_eq!(
                    source.matches(first.trim()).count(),
                    1,
                    "{root} emitted `{}` more than once",
                    first.trim()
                );
            }
        }
    }

    /// The define registered for MORROWIND-U resolves.
    ///
    /// The exit criterion is that adding a `SKINNED` variant needs no edit to
    /// `renderer.rs`. This proves the key half of that: the define exists, is
    /// named, and produces a distinct variant.
    #[test]
    fn a_skinned_variant_is_a_distinct_key_without_touching_the_renderer() {
        let shaders = Shaders::new();
        let plain = shaders.source("shading.wgsl", Defines::NONE).unwrap();
        let skinned = shaders.source("shading.wgsl", define::SKINNED).unwrap();
        // Identical today, because no shader has a `//!if SKINNED` block yet.
        // The point is that the *key* differs and the cache holds two entries,
        // so MORROWIND-U adds the block and nothing else.
        assert_eq!(plain, skinned);
        let system = shaders.system.lock().unwrap();
        assert!(system.variants().len() >= 2);
    }
}
