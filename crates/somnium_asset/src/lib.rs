//! glTF 2.0 asset loader for the Somnium Engine.
//!
//! Loads `.gltf` / `.glb` files and converts their content into
//! Somnium-native types (`LoadedScene`) that the renderer can upload
//! without ever seeing `gltf::` crate types directly.

pub mod animated;
mod atomic_write;
pub use atomic_write::write_atomic;
pub mod cook;
pub mod database;
/// MORROWIND-M item 3: what references what, across a whole project.
pub mod depend;
pub mod material;
pub mod preview;
pub mod residency;
pub mod scatter;
pub mod scene_file;
/// Logical terrain source-page addresses used by MORROWIND-AD virtual texturing.
pub mod virtual_texture;
/// MORROWIND-T offline HLOD and octahedral-impostor baking.
pub mod world_bake;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use tracing::{info, warn};

// ── Vertex (32 bytes) ──────────────────────────────────────────────────────

/// Vertex layout used by the Visibility Buffer pipeline.
/// Must match the WGSL `struct Vertex` in visibility.wgsl / shading.wgsl.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3], // 12 bytes
    pub normal: [f32; 3],   // 12 bytes
    pub uv: [f32; 2],       //  8 bytes
} // = 32 bytes

// ── Loaded types (Somnium-native, no gltf:: types) ────────────────────────

/// Raw RGBA8 image decoded from a glTF texture.
pub struct LoadedTexture {
    pub data: Vec<u8>, // row-major RGBA8 pixels; empty when a streamed load skipped a remembered image (`file`)
    pub width: u32,
    pub height: u32,
    /// The image file the pixels were decoded from, when they come from one (not an image inside a buffer, and not
    /// one made in code): what [`decode_image_file`] decodes again. A streamed load ([`load_gltf_streamed`]) leaves
    /// `data` empty for a file the host remembers ([`remember_image`]).
    pub file: Option<std::sync::Arc<ImageFile>>,
}

/// An image file a texture was decoded from, and how: enough to decode the same pixels again
/// ([`decode_image_file`]). Two are the same image when their file, size and date are the same, and so are their alpha
/// sidecars' (a mask saved again changes the pixels).
#[derive(Debug)]
pub struct ImageFile {
    /// The file: a glTF image's URI joined to the glTF's folder (as the decoded-image cache knows it), or a height
    /// sidecar's path.
    pub path: PathBuf,
    id: ImageId,
    source: ImageSource,
}

/// A file, its size and its date, and the same for its alpha sidecar if it has one.
type ImageId = (decoded::Key, Option<decoded::Key>);

#[derive(Debug)]
enum ImageSource {
    /// A glTF image, decoded as `gltf::import` decodes it, then its `_alpha` sidecar written into its alpha.
    Gltf { base_dir: PathBuf, uri: String, mime_type: Option<String> },
    /// A `_disp` height sidecar: its grey in red, green and blue.
    Height,
}

// The id, and which decode: a `_disp` file a glTF names and the same file as a height sidecar decode to different
// pixels (the 17 Dec review, key-identity-3).
impl PartialEq for ImageFile {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && std::mem::discriminant(&self.source) == std::mem::discriminant(&other.source)
    }
}

impl Eq for ImageFile {}

impl std::hash::Hash for ImageFile {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
        std::hash::Hash::hash(&std::mem::discriminant(&self.source), state);
    }
}

/// A file with its size and date, as the decoded-image cache keys it; `None` if it is not there.
fn stamp(path: PathBuf) -> Option<decoded::Key> {
    let meta = std::fs::metadata(&path).ok()?;
    Some((path, meta.len(), meta.modified().ok()))
}

impl ImageFile {
    /// The file a glTF image names. `None` for an image inside a buffer or a data URI, or named by a scheme or with
    /// percent escapes (as the decoded-image cache leaves those), or one not there.
    fn of_gltf(image: &gltf::Image, base_dir: &Path) -> Option<Self> {
        let gltf::image::Source::Uri { uri, mime_type } = image.source() else {
            return None;
        };
        if uri.contains(':') || uri.contains('%') {
            return None;
        }
        let file = stamp(base_dir.join(uri))?;
        let mask = sidecar_alpha_path(base_dir, uri).and_then(stamp);
        Some(Self {
            path: file.0.clone(),
            id: (file, mask),
            source: ImageSource::Gltf {
                base_dir: base_dir.to_path_buf(),
                uri: uri.to_owned(),
                mime_type: mime_type.map(str::to_owned),
            },
        })
    }

    /// A height sidecar's file.
    fn of_height(path: &Path) -> Option<Self> {
        Some(Self { path: path.to_path_buf(), id: (stamp(path.to_path_buf())?, None), source: ImageSource::Height })
    }
}

/// Images a streamed load need not decode, with their sizes: the host keeps what it needs of them (a content key, a
/// compressed chain) and says so with [`remember_image`].
///
/// The Great Stair's cells read 2,424 glTF files naming 554 image files 38,860 times, and every time the image was
/// decoded (or copied from the decoded-image cache), hashed and scanned for alpha, only for its compressed chain to
/// be read from the texture cache, most often for a texture already on the GPU (Sunscar, 17 Dec 2026).
static REMEMBERED: std::sync::LazyLock<std::sync::Mutex<HashMap<ImageId, (u32, u32)>>> =
    std::sync::LazyLock::new(Default::default);

fn remembered() -> std::sync::MutexGuard<'static, HashMap<ImageId, (u32, u32)>> {
    REMEMBERED.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Say that streamed loads from now on ([`load_gltf_streamed`]) need not decode `file`: they give it as a texture of
/// `width` × `height` with no pixels and the file, and [`decode_image_file`] decodes it should the pixels be needed.
pub fn remember_image(file: &ImageFile, width: u32, height: u32) {
    remembered().insert(file.id.clone(), (width, height));
}

/// `file` as a texture with no pixels, if it is remembered ([`remember_image`]).
fn undecoded(file: &std::sync::Arc<ImageFile>) -> Option<LoadedTexture> {
    let (width, height) = remembered().get(&file.id).copied()?;
    Some(LoadedTexture { data: Vec::new(), width, height, file: Some(file.clone()) })
}

/// Decode `file` again, as the load that found it did: a glTF image with its alpha sidecar written in, or a height
/// sidecar's grey.
pub fn decode_image_file(file: &std::sync::Arc<ImageFile>) -> Result<LoadedTexture, String> {
    let mut texture = match &file.source {
        ImageSource::Gltf { base_dir, uri, mime_type } => {
            let decode = || {
                let source = gltf::image::Source::Uri { uri, mime_type: mime_type.as_deref() };
                gltf::image::Data::from_source(source, Some(base_dir.as_path()), &[])
                    .map(|data| decode_to_rgba8(&data))
                    .map_err(|e| format!("image {}: {e}", file.path.display()))
            };
            let mut texture = if decoded::sharing() { decoded::shared(file.id.0.clone(), decode)? } else { decode()? };
            // As the load that remembered it: masked if its id names a mask, and that mask applying in full (a load
            // whose mask did not apply is never remembered), or these are not the pixels that were keyed.
            if file.id.1.is_some()
                && !sidecar_alpha_path(base_dir, uri).is_some_and(|mask| write_alpha_mask(&mut texture, &mask))
            {
                return Err(format!("image {}: its alpha sidecar did not apply", file.path.display()));
            }
            texture
        }
        ImageSource::Height => grey_texture(&file.path)
            .map_err(|e| format!("Height sidecar {:?} failed to decode: {e}", file.path))?,
    };
    texture.file = Some(file.clone());
    Ok(texture)
}

/// A height sidecar's grey as RGBA8 (grey in red, green and blue).
fn grey_texture(path: &Path) -> Result<LoadedTexture, image::ImageError> {
    let grey = image::open(path)?.into_luma8();
    let (width, height) = grey.dimensions();
    let data = grey.pixels().flat_map(|p| [p.0[0], p.0[0], p.0[0], 255]).collect();
    Ok(LoadedTexture { data, width, height, file: None })
}

/// How a material's alpha is interpreted (glTF `alphaMode`).
///
/// The renderer routes `Blend` materials to a separate forward pass — the
/// visibility buffer stores one triangle per pixel and structurally cannot
/// represent see-through surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum AlphaMode {
    /// Alpha ignored; surface is fully opaque.
    #[default]
    Opaque,
    /// Fragments below `alpha_cutoff` are discarded, the rest are opaque.
    Mask,
    /// Alpha-blended against what is already in the frame buffer.
    Blend,
}

/// A number from a glTF material's extras (`somnium_weathering`,
/// `somnium_detile`), clamped to `0..1`; 0 when absent or unreadable.
fn material_extra(mat: &gltf::Material<'_>, key: &str) -> f32 {
    mat.extras()
        .as_ref()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok())
        .and_then(|v| v.get(key).and_then(serde_json::Value::as_f64))
        .map_or(0.0, |w| (w as f32).clamp(0.0, 1.0))
}

/// `SOMNIUM_LEAF_TRANSMISSION=broad,needle`: the share of light a glTF's own cut-out leaves let through when the
/// material does not say (two numbers in 0..1; one number serves both). Unset or 0, nothing is inferred and such
/// leaves stay opaque to light, as they were: a game opts in.
fn leaf_transmission() -> Option<[f32; 2]> {
    static RULE: std::sync::OnceLock<Option<[f32; 2]>> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| parse_leaf_transmission(&std::env::var("SOMNIUM_LEAF_TRANSMISSION").unwrap_or_default()))
}

fn parse_leaf_transmission(rule: &str) -> Option<[f32; 2]> {
    let mut shares = rule.split(',').map(|share| share.trim().parse::<f32>().ok().map(|s| s.clamp(0.0, 1.0)));
    let broad = shares.next()??;
    let needle = shares.next().flatten().unwrap_or(broad);
    (broad > 0.0 || needle > 0.0).then_some([broad, needle])
}

/// glTF material extras `somnium_ground_blend`: metres within which the mesh blends into the terrain under it
/// (`LoadedMaterial::ground_blend`). 0 when absent; negative never blends.
fn ground_blend(mat: &gltf::Material<'_>) -> f32 {
    mat.extras()
        .as_ref()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok())
        .and_then(|v| v.get("somnium_ground_blend").and_then(serde_json::Value::as_f64))
        .map_or(0.0, |m| (m as f32).clamp(-1.0, 8.0))
}

/// glTF material extras `somnium_interior_depth`: metres of room behind a
/// window whose colour map is that room's back wall. 0 when absent.
fn interior_depth(mat: &gltf::Material<'_>) -> f32 {
    mat.extras()
        .as_ref()
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw.get()).ok())
        .and_then(|v| v.get("somnium_interior_depth").and_then(serde_json::Value::as_f64))
        .map_or(0.0, |d| (d as f32).clamp(0.0, 8.0))
}

/// glTF material extras `somnium_detail`: `{"texture": <texture index>, "metal": 32, "other": 40}`, a sheet that tiles
/// over the material's own UVs, too fine for its maps ([`LoadedMaterial::detail`]). Its image and the two tilings.
fn detail(document: &gltf::Document, mat: &gltf::Material<'_>) -> Option<(usize, [u32; 2])> {
    let extras: serde_json::Value = serde_json::from_str(mat.extras().as_ref()?.get()).ok()?;
    let detail = extras.get("somnium_detail")?;
    let texture = usize::try_from(detail.get("texture")?.as_u64()?).ok()?;
    let tiles = ["metal", "other"].map(|k| detail.get(k).and_then(serde_json::Value::as_u64).map_or(0, |n| n.min(2047) as u32));
    Some((document.textures().nth(texture)?.source().index(), tiles))
}

/// PBR metallic-roughness material. Texture indices reference `LoadedScene.textures`.
pub struct LoadedMaterial {
    /// Source material name, used for editable `.sommat` sibling naming.
    pub name: String,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub albedo_map: Option<usize>,
    /// glTF `occlusionTexture` (red channel). Distinct from the
    /// metallic-roughness texture: the spec leaves *its* red channel
    /// undefined, so AO must never be read from it.
    pub occlusion_map: Option<usize>,
    pub normal_map: Option<usize>,
    /// glTF normalTexture.scale; zero preserves the geometric normal.
    pub normal_scale: f32,
    pub metallic_roughness_map: Option<usize>,
    /// glTF `alphaMode`. Dropping this was why blended glass rendered as
    /// opaque grey panels.
    pub alpha_mode: AlphaMode,
    /// Threshold for [`AlphaMode::Mask`].
    pub alpha_cutoff: f32,
    /// How much light passes *through* the surface (Phase 24S).
    ///
    /// 0 is opaque. Leaves and grass blades are thin enough that a large
    /// fraction of the light hitting their far side comes out toward the
    /// viewer, which is why real foliage glows when backlit and looks flat and
    /// dead without it — no amount of correcting the albedo substitutes.
    pub transmission: f32,
    /// Phase 17E: this material is vegetation — thin, translucent, two-sided.
    ///
    /// Inferred from the same `*_alpha_*` sidecar convention that promotes it
    /// to MASK. Kept separate from `transmission` because glass is transmissive
    /// too and must not be treated as a leaf.
    ///
    /// **Not** the same claim as [`Self::foliage_card`], and the two were one
    /// field until the difference cost a phase of grass that looked shattered.
    pub foliage: bool,
    /// How weathered the surface is, `0..1` (glTF material extras
    /// `somnium_weathering`). The shading pass adds world-space staining,
    /// rain streaks, rising damp at the object's foot and grime on ledges in
    /// proportion; 0 leaves the scan exactly as captured.
    pub weathering: f32,
    /// Break up visible tiling (glTF material extras `somnium_detile`): each
    /// map is read at two noise-picked offsets and blended. Only for
    /// stochastic scans (plaster, render, asphalt); an offset brick or board
    /// texture would misalign its courses.
    pub detile: bool,
    /// Foliage wind lean per metre² of height above the plant's base (glTF
    /// material extras `somnium_wind_bend`; the renderer's `wind.rs`). A
    /// trunk and its needles carry the same value so they bend together.
    pub wind_bend: f32,
    /// Foliage wind flutter amplitude in metres (extras
    /// `somnium_wind_flutter`): needles, leaves and blades, never a trunk.
    pub wind_flutter: f32,
    /// How far light travels under the surface, `0..1` (glTF material extras
    /// `somnium_subsurface`): skin. The shading pass wraps direct light round
    /// the shadow edge, red furthest, and lets it through parts thinner than
    /// its reach (an ear, the wing of a nose). The base colour texture's
    /// alpha scales it per texel on an opaque material, which makes no other
    /// use of that channel; 0 is an ordinary surface.
    pub subsurface: f32,
    /// An eyeball (glTF material extras `somnium_eye`): the shading pass
    /// keeps a small wet highlight in it whatever the room's lamps are doing.
    pub eye: bool,
    /// Hair drawn as cards whose texture runs root to tip along `uv.y` (extras
    /// `somnium_hair`): the shading pass adds the highlight that runs across
    /// strands, which a card's own flat normal cannot give.
    pub hair: bool,
    /// Cut out against a moving noise threshold where its texture is minified (extras `somnium_hashed_alpha`):
    /// bare twigs a texel wide break into flecks at a fixed 0.5 cut-off, and a hashed test turns them into the
    /// soft, see-through haze a bare crown is from afar (TAA averages it).
    pub hashed_alpha: bool,
    /// Casts no shadow at all (extras `somnium_no_shadow`): the tufts of a fur, which speck the coat under them.
    pub no_shadow: bool,
    /// Far ground (glTF material extras `somnium_far_ground`): a backdrop or far stand-in whose colour texels are tens
    /// of metres wide. The shading pass adds world-space relief and colour at the scales its pixels can show, so a
    /// slope 2-6 km out reads as ground, not a smooth wash (Sunscar, 7 Nov 2026).
    pub far_ground: bool,
    /// Metres within which this mesh blends into the terrain under it (extras `somnium_ground_blend`, Sunscar 11 Nov
    /// 2026): a boulder, a wall foot or a rubble heap takes the ground's colour, roughness and normal near it. 0 takes
    /// the scene's height (PostProcess `ground_blend_m`); negative never blends.
    pub ground_blend: f32,
    /// This material is painted on **flat cut-out cards whose `uv.x` runs
    /// across the blade**, which is what `shading.wgsl`'s curved-card normal
    /// needs to be true.
    ///
    /// Never inferred, and that is the whole point. It was folded into
    /// [`Self::foliage`], which every scanned plant in the palette sets, and
    /// those are not cards: a Poly Haven grass tuft is seventeen modelled
    /// clusters sharing one *atlas*, so `uv.x` is the blade's address in the
    /// texture rather than the distance across it. Rotating the normal by that
    /// number bends neighbouring blades up to 60 degrees apart from each other
    /// — the field reads as blotches in daylight and a sheet of white sparkles
    /// at night, at every camera distance and under every sky.
    ///
    /// Nothing distinguishes the two cases from geometry alone. A crossed-quad
    /// billboard, which *is* a card, has exactly the normal spread of a modelled
    /// tuft, which is not one. So this is authored, defaults to `false`, and a
    /// card asset turns it on in the material.
    pub foliage_card: bool,
    /// Light the surface emits on its own, linear RGB (Phase 24T).
    ///
    /// Carried in the same photometric scale as everything else since 24A, so
    /// a screen or a lit sign has to be given a real luminance rather than a
    /// number that happened to look right.
    pub emissive: [f32; 3],
    /// Multiplier from `KHR_materials_emissive_strength`.
    pub emissive_intensity: f32,
    /// Texture modulating `emissive`, if the material has one.
    pub emissive_map: Option<usize>,
    /// glTF `doubleSided` — blended geometry is usually thin and needs both faces.
    pub double_sided: bool,
    /// Parallax-occlusion height (white = high), found beside the colour map
    /// as `<stem>_disp_*`. glTF has no slot for it, so like `_arm` and
    /// `_alpha` the filename is the convention that states it.
    pub height_map: Option<usize>,
    /// Relief depth in metres spanned by the height map: `<stem>_disp.json`
    /// `{"depth_m": …}` beside it, else [`DEFAULT_HEIGHT_DEPTH_M`].
    /// Negative: the material is a window onto a room that deep (interior
    /// mapping, glTF extras `somnium_interior_depth`), and no height map.
    pub height_depth: f32,
    /// Tiling fine detail (extras `somnium_detail`), for skinned bodies at arm's length: weave, grain, brushed steel.
    /// How often the sheet in [`Self::height_map`] repeats over one UV unit, where the material is metal and where it is
    /// not (0: none there). The sheet holds two tangent normals' x and y: red and green the metal's, blue and alpha the
    /// other's. Such a material has no parallax (`height_depth` 0).
    pub detail: [u32; 2],
}

/// Relief assumed for a height map with no depth sidecar: brick-joint scale.
pub const DEFAULT_HEIGHT_DEPTH_M: f32 = 0.02;

/// A single mesh primitive (position + normal + UV geometry + triangle indices).
pub struct LoadedMesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// MORROWIND-U. Per-vertex skin binding, when the primitive has `JOINTS_0`
    /// and `WEIGHTS_0`.
    ///
    /// A **parallel array rather than a wider `Vertex`**, and that is the whole
    /// design decision: `Vertex` is 32 bytes in `GeometryPool`'s shared buffer,
    /// which every pass in the renderer reads and which ray tracing reads
    /// positions straight out of (`geometry.rs:122`). Widening it to carry four
    /// joints and four weights would cost 24 bytes on **every** vertex in the
    /// world — terrain, foliage, props — to serve the handful that are skinned.
    ///
    /// `None` for the overwhelming majority of meshes, which is the point.
    pub skin: Option<somnium_anim::Skin>,
}

/// A scene node flattened to world-space. Mesh/material indices reference
/// the parallel `meshes` and `materials` vecs in `LoadedScene`.
pub struct SceneNode {
    pub name: String,
    pub mesh_index: Option<usize>,
    pub material_index: Option<usize>,
    pub transform: Mat4, // world-space (parent chain already multiplied)
}

/// The result of `load_gltf`. Everything the renderer needs to upload a scene.
#[derive(Default)]
pub struct LoadedScene {
    pub meshes: Vec<LoadedMesh>,
    pub materials: Vec<LoadedMaterial>,
    pub textures: Vec<LoadedTexture>,
    pub nodes: Vec<SceneNode>,
    /// MORROWIND-U. One per glTF `skin`, indexed by `SkeletonId`.
    ///
    /// Joints are **reordered** by `Skeleton::new` so every parent precedes its
    /// children, and every vertex joint index in `LoadedMesh::skin` has already
    /// been remapped to match. A caller never sees the authored order, which is
    /// deliberate: the invariant is worth nothing if it holds in the skeleton
    /// and not in the vertices that index it.
    pub skeletons: Vec<somnium_anim::Skeleton>,
    /// A streamed load's share of [`unpacked`]'s limit, given back when the scene is dropped, which is when its pixels go.
    _room: Option<unpacked::Room>,
}

// ── Public API ─────────────────────────────────────────────────────────────

/// Load a glTF 2.0 / GLB file and return a `LoadedScene`.
///
/// No `gltf::` types escape this function — callers only see Somnium types.
pub fn load_gltf(path: impl AsRef<Path>) -> Result<LoadedScene, String> {
    load_gltf_for(path, None)
}

// ─── Validation before upload ───────────────────────────────────────────────
//
// A model the importer refuses is skipped: one log line names the file and the reason, the engine's editor shows it
// in a toast ([`take_refused`]), and nothing of it reaches the GPU. Sunscar, 6 Nov 2026: 84 paving models whose .gltf
// and .bin came from two different writes lost the GPU device twice as they streamed in.

thread_local! {
    /// Set while this thread runs the importer under its panic guard.
    static GUARDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is inside a guarded model load: a panic here is caught, and the model skipped (a crash hook
/// shows no "stopped" box for it).
#[must_use]
pub fn in_guarded_load() -> bool {
    GUARDED.with(std::cell::Cell::get)
}

/// Models refused this run: every file seen once, and the ones not yet taken by [`take_refused`].
static REFUSED: std::sync::LazyLock<std::sync::Mutex<(HashSet<std::path::PathBuf>, Vec<(std::path::PathBuf, String)>)>> =
    std::sync::LazyLock::new(Default::default);

/// The models refused since the last call, each file once a run, with why: what the editor's toast says.
#[must_use]
pub fn take_refused() -> Vec<(std::path::PathBuf, String)> {
    std::mem::take(&mut REFUSED.lock().unwrap_or_else(std::sync::PoisonError::into_inner).1)
}

/// Whether `path` was refused this run, and how many of its refusals wait for [`take_refused`] (tests look without
/// taking, so two tests never take each other's).
#[cfg(test)]
fn refused_state(path: &Path) -> (bool, usize) {
    let refused = REFUSED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    (refused.0.contains(path), refused.1.iter().filter(|(p, _)| p == path).count())
}

/// One log line for a refused model, the first time this run, and a place in the editor's toast.
fn refuse(path: &Path, reason: &str) {
    let mut refused = REFUSED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if refused.0.insert(path.to_path_buf()) {
        warn!(file = %path.display(), "Skipped a broken model; nothing of it reaches the GPU: {reason}");
        refused.1.push((path.to_path_buf(), reason.to_owned()));
    }
}

/// Each buffer's file against the length the glTF declares, before it is read: a `.bin` from another write than its
/// `.gltf` is refused (a buffer may be padded to four bytes, no more). A file that cannot be read is left to the
/// importer, which names it.
fn check_buffer_files(document: &gltf::Document, base_dir: &Path, blob: Option<&[u8]>) -> Result<(), String> {
    for buffer in document.buffers() {
        let declared = buffer.length();
        let (actual, what) = match buffer.source() {
            gltf::buffer::Source::Bin => (blob.map_or(0, <[u8]>::len), "binary chunk".to_owned()),
            gltf::buffer::Source::Uri(uri) if uri.starts_with("data:") => continue,
            gltf::buffer::Source::Uri(uri) => {
                let file = base_dir.join(uri.replace("%20", " "));
                let Ok(meta) = std::fs::metadata(&file) else { continue };
                (meta.len() as usize, uri.to_owned())
            }
        };
        if actual < declared || actual > declared + 3 {
            return Err(format!(
                "buffer {}: the glTF declares {declared} bytes and its {what} has {actual}: the two come from different \
                 writes",
                buffer.index()
            ));
        }
    }
    Ok(())
}

/// Every buffer view inside its buffer, and every accessor (sparse parts too) inside its view: a `.gltf` from another
/// write than its `.bin` points past it, where the reader finds nothing or the GPU garbage.
fn check_accessors(document: &gltf::Document, buffers: &[gltf::buffer::Data]) -> Result<(), String> {
    for view in document.views() {
        let length = buffers.get(view.buffer().index()).map_or(0, |b| b.len());
        let end = view.offset() + view.length();
        if end > length {
            return Err(format!("buffer view {} ends at byte {end}, past its buffer's {length} bytes", view.index()));
        }
    }
    let past = |accessor: usize, part: &str, end: usize, length: usize| {
        Err(format!("accessor {accessor}{part} reads to byte {end}, past its buffer view's {length} bytes"))
    };
    for accessor in document.accessors() {
        let element = accessor.size();
        if let Some(view) = accessor.view() {
            if accessor.count() > 0 {
                let stride = view.stride().unwrap_or(element);
                let end = accessor.offset() + stride * (accessor.count() - 1) + element;
                if end > view.length() {
                    return past(accessor.index(), "", end, view.length());
                }
            }
        }
        if let Some(sparse) = accessor.sparse() {
            let (indices, values) = (sparse.indices(), sparse.values());
            let end = indices.offset() + sparse.count() * indices.index_type().size();
            if end > indices.view().length() {
                return past(accessor.index(), "'s sparse indices", end, indices.view().length());
            }
            let end = values.offset() + sparse.count() * element;
            if end > values.view().length() {
                return past(accessor.index(), "'s sparse values", end, values.view().length());
            }
        }
    }
    Ok(())
}

/// [`load_gltf`] for a level that draws only `parts` of the file (uploaded-node
/// ordinals, the order of [`LoadedScene::nodes`]): only the images their
/// materials read are decoded. Every other image is a 1×1 magenta stand-in, so
/// indices stay valid and a stand-in that is ever drawn is plain to see.
/// Geometry, materials and nodes are complete either way. `None` decodes all.
///
/// Decoding was most of a level's open: the Town spent ~42 s of 46 decoding
/// every image of every bank, one at a time, including banks it draws five of
/// 172 parts from (dev record `texture_memory_2026-10-12.md`). Images now
/// decode on every core, each by `gltf::image::Data::from_source`, the call
/// `gltf::import` makes, so formats and errors are as before.
///
/// Validated before anything is uploaded: buffer files against their declared lengths, every view and accessor inside
/// its buffer, index bounds and corners ([`check_primitive`]), every image decoded. A panic in the importer is caught.
/// A refused model is logged once a run (the file and the reason) and kept for the editor's toast ([`take_refused`]).
pub fn load_gltf_for(path: impl AsRef<Path>, parts: Option<&HashSet<usize>>) -> Result<LoadedScene, String> {
    load_gltf_guarded(path.as_ref(), parts, false)
}

/// [`load_gltf_for`] for a streamed world's reader, whose textures go only to the renderer's prepared upload: an image
/// the host remembers ([`remember_image`]) is not decoded, and comes with no pixels, its size and its file
/// ([`LoadedTexture::file`]).
pub fn load_gltf_streamed(path: impl AsRef<Path>, parts: Option<&HashSet<usize>>) -> Result<LoadedScene, String> {
    load_gltf_guarded(path.as_ref(), parts, true)
}

fn load_gltf_guarded(path: &Path, parts: Option<&HashSet<usize>>, streamed: bool) -> Result<LoadedScene, String> {
    let outer = GUARDED.with(|g| g.replace(true));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load_gltf_checked(path, parts, streamed)))
        .unwrap_or_else(|panic| {
            let text = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "(no message)".to_owned());
            Err(format!("the importer stopped on a panic: {text}"))
        });
    GUARDED.with(|g| g.set(outer));
    // A file that is there and broken is refused; a missing one (an impostor not made yet, a renamed piece) is its
    // caller's to report, as before, and Check Meshes lists it.
    if let Err(reason) = &result {
        if path.is_file() {
            refuse(path, reason);
        }
    }
    result
}

fn load_gltf_checked(path: &Path, parts: Option<&HashSet<usize>>, streamed: bool) -> Result<LoadedScene, String> {
    info!("Loading glTF: {:?}", path);

    let base_dir = path.parent().unwrap_or_else(|| Path::new("./"));
    let gltf::Gltf { document, blob } =
        gltf::Gltf::open(path).map_err(|e| format!("glTF import failed: {e}"))?;
    check_buffer_files(&document, base_dir, blob.as_deref())?;
    let buffers = gltf::import_buffers(&document, Some(base_dir), blob)
        .map_err(|e| format!("glTF import failed: {e}"))?;
    check_accessors(&document, &buffers)?;
    let wanted = parts.map(|parts| images_for_parts(&document, parts));

    let mut scene = LoadedScene::default();
    if streamed {
        let files: Vec<_> = document
            .images()
            .filter(|image| wanted.as_ref().is_none_or(|wanted| wanted.contains(&image.index())))
            .filter_map(|image| ImageFile::of_gltf(&image, base_dir))
            .map(|file| (image::image_dimensions(&file.path).map_or(0, |(w, h)| w as usize * h as usize * 4), file))
            .collect();
        // Asked again after each wait: another load may have had the same images remembered meanwhile.
        scene._room = unpacked::take(|| {
            let remembered = remembered();
            files.iter().filter(|(_, file)| !remembered.contains_key(&file.id)).map(|(bytes, _)| bytes).sum()
        });
    }

    // 1. Textures → RGBA8 -----------------------------------------------
    scene.textures = decode_images(&document, base_dir, &buffers, wanted.as_ref(), streamed)?;

    // 1b. Sidecar alpha masks -------------------------------------------
    let masked = attach_sidecar_alpha(&document, base_dir, &mut scene.textures, wanted.as_ref());

    // Images whose filename marks them as ARM-packed (AO / Roughness / Metallic).
    let arm_packed: std::collections::HashSet<usize> = document
        .images()
        .filter(|img| match img.source() {
            gltf::image::Source::Uri { uri, .. } => uri.contains("_arm"),
            _ => false,
        })
        .map(|img| img.index())
        .collect();

    // 2. Materials -------------------------------------------------------
    for mat in document.materials() {
        let pbr = mat.pbr_metallic_roughness();
        scene.materials.push(LoadedMaterial {
            name: mat.name().unwrap_or("Material").to_string(),
            base_color: pbr.base_color_factor(),
            roughness: pbr.roughness_factor(),
            metallic: pbr.metallic_factor(),
            alpha_mode: match mat.alpha_mode() {
                gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                gltf::material::AlphaMode::Mask => AlphaMode::Mask,
                gltf::material::AlphaMode::Blend => AlphaMode::Blend,
            },
            alpha_cutoff: mat.alpha_cutoff().unwrap_or(0.5),
            transmission: mat.transmission().map_or(0.0, |t| t.transmission_factor()),
            // Set below, where the sidecar cutout mask identifies vegetation.
            foliage: false,
            weathering: material_extra(&mat, "somnium_weathering"),
            detile: material_extra(&mat, "somnium_detile") > 0.5,
            wind_bend: material_extra(&mat, "somnium_wind_bend"),
            wind_flutter: material_extra(&mat, "somnium_wind_flutter"),
            subsurface: material_extra(&mat, "somnium_subsurface"),
            eye: material_extra(&mat, "somnium_eye") > 0.5,
            hair: material_extra(&mat, "somnium_hair") > 0.5,
            hashed_alpha: material_extra(&mat, "somnium_hashed_alpha") > 0.5,
            no_shadow: material_extra(&mat, "somnium_no_shadow") > 0.5,
            far_ground: material_extra(&mat, "somnium_far_ground") > 0.5,
            ground_blend: ground_blend(&mat),
            // Authored only: see the field's own note on why no import can
            // honestly infer it.
            foliage_card: false,
            emissive: mat.emissive_factor(),
            emissive_intensity: mat.emissive_strength().unwrap_or(1.0),
            emissive_map: mat.emissive_texture().map(|t| t.texture().source().index()),
            double_sided: mat.double_sided(),
            height_map: detail(&document, &mat).map(|d| d.0),
            height_depth: -interior_depth(&mat),
            detail: detail(&document, &mat).map_or([0; 2], |d| d.1),
            albedo_map: pbr
                .base_color_texture()
                .map(|t| t.texture().source().index()),
            occlusion_map: mat
                .occlusion_texture()
                .map(|t| t.texture().source().index()),
            normal_map: mat.normal_texture().map(|t| t.texture().source().index()),
            normal_scale: mat.normal_texture().map_or(1.0, |t| t.scale()),
            metallic_roughness_map: pbr
                .metallic_roughness_texture()
                .map(|t| t.texture().source().index()),
        });
    }
    // ARM-packed textures carry occlusion in red, but glTF has no way to say
    // so: exporters that pack this way (Poly Haven's among them) simply leave
    // `occlusionTexture` unset and the AO channel goes unused. The `_arm`
    // filename is the convention that states the packing, so honour it — and
    // only it, because the spec leaves a plain metallic-roughness map's red
    // channel undefined and reading that would darken models to black.
    for m in &mut scene.materials {
        if m.occlusion_map.is_none()
            && m.metallic_roughness_map
                .is_some_and(|i| arm_packed.contains(&i))
        {
            m.occlusion_map = m.metallic_roughness_map;
        }
    }

    attach_sidecar_height(&document, base_dir, &mut scene, wanted.as_ref(), streamed);

    // A sidecar mask means the albedo is a cutout atlas, so the material has
    // to be alpha-tested even though the glTF called it opaque.
    for m in &mut scene.materials {
        if m.albedo_map.is_some_and(|i| masked.contains(&i)) && m.alpha_mode == AlphaMode::Opaque {
            m.alpha_mode = AlphaMode::Mask;
            // Foliage masks are near-binary; cutting at the midpoint keeps
            // blade edges crisp without eroding thin tips.
            m.alpha_cutoff = 0.5;
            m.double_sided = true;
            m.foliage = true;
            // A sidecar cutout mask means foliage: thin, and translucent.
            // The glTF carries no transmission factor for these assets, and
            // inferring it from the same convention is better than leaving
            // every leaf opaque.
            if m.transmission <= 0.0 {
                m.transmission = 0.5;
            }
        }
    }

    // A leaf the glTF cuts out itself (MASK, two-sided, fluttering in the wind) never meets the rule above, which
    // looks for a sidecar mask: every grown tree's leaves came in letting no light through, and a crown seen from
    // below or against the light was black (Sunscar, 11 Nov 2026). A game says what such leaves pass
    // (`leaf_transmission`); needles pass less than broad leaves. An authored factor stands.
    if let Some([broad, needle]) = leaf_transmission() {
        for m in &mut scene.materials {
            if m.alpha_mode == AlphaMode::Mask && m.double_sided && m.wind_flutter > 0.0 && m.transmission <= 0.0 {
                let name = m.name.to_ascii_lowercase();
                let needles = ["needle", "pine", "cypress", "juniper", "cedar", "spruce", "fir"]
                    .iter()
                    .any(|kind| name.contains(kind));
                m.transmission = if needles { needle } else { broad };
            }
        }
    }

    // Ensure there is always at least a default material at index 0.
    if scene.materials.is_empty() {
        scene.materials.push(LoadedMaterial {
            name: "Material".to_string(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.5,
            metallic: 0.0,
            albedo_map: None,
            occlusion_map: None,
            normal_map: None,
            normal_scale: 1.0,
            metallic_roughness_map: None,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            transmission: 0.0,
            foliage: false,
            weathering: 0.0,
            detile: false,
            wind_bend: 0.0,
            wind_flutter: 0.0,
            subsurface: 0.0,
            eye: false,
            hair: false,
            hashed_alpha: false,
            no_shadow: false,
            far_ground: false,
            ground_blend: 0.0,
            foliage_card: false,
            emissive: [0.0; 3],
            emissive_intensity: 1.0,
            emissive_map: None,
            double_sided: false,
            height_map: None,
            height_depth: 0.0,
            detail: [0; 2],
        });
    }

    // 2.5. Skins (MORROWIND-U) -------------------------------------------
    //
    // Before meshes, because a primitive's `JOINTS_0` indices refer to the
    // *authored* joint order and `Skeleton::new` reorders. The remap has to
    // exist before a vertex is read, or the invariant holds in the skeleton and
    // not in the thing that indexes it.
    //
    // glTF has no way to say which skin a *primitive* uses — a skin is on a
    // node. Somnium's `LoadedMesh` is per-primitive, so the association is made
    // in the node walk below and a primitive reachable from two nodes with
    // different skins takes the first, which is a case no exporter produces and
    // which would be ambiguous if one did.
    let mut joint_remaps: Vec<Vec<u16>> = Vec::new();
    for skin in document.skins() {
        let reader = skin.reader(|buf| Some(&buffers[buf.index()]));
        let joints: Vec<gltf::Node> = skin.joints().collect();

        // glTF gives a joint's parent implicitly, through the node hierarchy.
        // Invert it: a child's index in `joints` maps back to whichever joint
        // lists it as a child.
        let node_to_joint: HashMap<usize, u16> = joints
            .iter()
            .enumerate()
            .map(|(index, node)| (node.index(), index as u16))
            .collect();
        let mut parents = vec![somnium_anim::NO_PARENT; joints.len()];
        for (index, node) in joints.iter().enumerate() {
            for child in node.children() {
                if let Some(&child_joint) = node_to_joint.get(&child.index()) {
                    parents[child_joint as usize] = index as u16;
                }
            }
        }

        let inverse_bind: Vec<Mat4> = match reader.read_inverse_bind_matrices() {
            Some(matrices) => matrices.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
            // The spec says an absent accessor means identity for every joint,
            // which is a skeleton already at its bind pose.
            None => vec![Mat4::IDENTITY; joints.len()],
        };

        let rest: Vec<somnium_anim::Transform> = joints
            .iter()
            .map(|node| {
                let (translation, rotation, scale) = node.transform().decomposed();
                somnium_anim::Transform {
                    translation: Vec3::from(translation),
                    rotation: glam::Quat::from_array(rotation),
                    scale: Vec3::from(scale),
                }
            })
            .collect();

        let names: Vec<String> = joints
            .iter()
            .enumerate()
            .map(|(index, node)| {
                node.name().unwrap_or("joint").to_string()
                    + &{
                        // Names are not unique in glTF and `Skeleton::find` is by name,
                        // so a duplicate would make lookup silently pick the first.
                        // Suffixing only on collision would be prettier and would also
                        // make the name depend on file order; suffixing never is worse.
                        // This is the compromise: index-suffixed, always, and stated.
                        format!("#{index}")
                    }
            })
            .collect();

        let id = somnium_anim::SkeletonId(scene.skeletons.len() as u32);
        match somnium_anim::Skeleton::new(id, names, parents, inverse_bind, rest) {
            Some((skeleton, remap)) => {
                scene.skeletons.push(skeleton);
                joint_remaps.push(remap);
            }
            None => {
                return Err(format!(
                    "Skin '{}' has a malformed joint hierarchy (a cycle, or a parent out of range)",
                    skin.name().unwrap_or("?")
                ));
            }
        }
    }

    // Which skin each mesh is used with, from the node hierarchy.
    let mut mesh_skin: HashMap<usize, usize> = HashMap::new();
    for node in document.nodes() {
        if let (Some(mesh), Some(skin)) = (node.mesh(), node.skin()) {
            mesh_skin.entry(mesh.index()).or_insert(skin.index());
        }
    }

    // 3. Meshes (one LoadedMesh per glTF primitive) ----------------------
    // Map (mesh_index, prim_index) → index into scene.meshes
    let mut prim_to_loaded: HashMap<(usize, usize), usize> = HashMap::new();

    for mesh in document.meshes() {
        let prim_count = mesh.primitives().count();
        for (prim_idx, primitive) in mesh.primitives().enumerate() {
            let reader = primitive.reader(|buf| Some(&buffers[buf.index()]));

            let positions: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| {
                    format!(
                        "Mesh '{}' primitive {prim_idx}: no POSITION attribute",
                        mesh.name().unwrap_or("?")
                    )
                })?
                .collect();

            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|n| n.collect());
            let uvs: Option<Vec<[f32; 2]>> =
                reader.read_tex_coords(0).map(|u| u.into_f32().collect());

            let mut vertices: Vec<Vertex> = positions
                .iter()
                .enumerate()
                .map(|(i, &pos)| Vertex {
                    position: pos,
                    normal: normals
                        .as_ref()
                        .and_then(|n| n.get(i).copied())
                        .unwrap_or([0.0, 1.0, 0.0]),
                    uv: uvs
                        .as_ref()
                        .and_then(|u| u.get(i).copied())
                        .unwrap_or([0.0, 0.0]),
                })
                .collect();

            let indices: Vec<u32> = reader
                .read_indices()
                .ok_or_else(|| {
                    format!(
                        "Mesh '{}' primitive {prim_idx}: no index buffer",
                        mesh.name().unwrap_or("?")
                    )
                })?
                .into_u32()
                .collect();

            // Unchecked, a broken file reaches the GPU, and the flat normals below panic on it.
            check_primitive(mesh.name().unwrap_or("?"), prim_idx, &positions, &indices)?;

            if normals.is_none() {
                generate_flat_normals(&mut vertices, &indices);
            }

            // MORROWIND-U. Skin binding, if this primitive has one *and* the
            // mesh is used by a node with a skin. Both halves are required:
            // JOINTS_0 without a skin is data with nothing to index into.
            let skin = mesh_skin.get(&mesh.index()).and_then(|&skin_index| {
                let remap = joint_remaps.get(skin_index)?;
                let joints: Vec<[u16; 4]> = reader.read_joints(0)?.into_u16().collect();
                let weights: Vec<[f32; 4]> = reader.read_weights(0)?.into_f32().collect();
                let bindings = (0..vertices.len())
                    .map(|i| {
                        let (Some(j), Some(w)) = (joints.get(i), weights.get(i)) else {
                            // A vertex past the end of either accessor. Bound to
                            // the root rather than to nothing, per
                            // `SkinBinding::UNSKINNED`: zero weights put the
                            // vertex at the origin and read as a spike.
                            return somnium_anim::SkinBinding::UNSKINNED;
                        };
                        let influences: Vec<(u16, f32)> = (0..4)
                            .filter_map(|k| {
                                let authored = j[k] as usize;
                                // A joint index past the skeleton is a broken
                                // file; dropping the influence is better than
                                // reading past the palette on the GPU.
                                remap.get(authored).map(|&mapped| (mapped, w[k]))
                            })
                            .collect();
                        somnium_anim::SkinBinding::from_influences(&influences)
                    })
                    .collect();
                Some(somnium_anim::Skin {
                    skeleton: somnium_anim::SkeletonId(skin_index as u32),
                    bindings,
                })
            });

            let loaded_idx = scene.meshes.len();
            prim_to_loaded.insert((mesh.index(), prim_idx), loaded_idx);

            let _ = prim_count; // used above for naming
            scene.meshes.push(LoadedMesh {
                vertices,
                indices,
                skin,
            });
        }
    }

    // 3b. One-sided pieces with open edges: a warning, once a file a run (see [`open_edges`]).
    if open_edges_first_look(path) {
        let pieces = one_sided_open_pieces(&document, &buffers, |material| {
            material.and_then(|i| scene.materials.get(i)).is_none_or(drawn_one_side_opaque)
        });
        warn_open_pieces(path, &pieces);
    }

    // 4. Scene graph → flat world-space nodes ----------------------------
    let gltf_scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    match gltf_scene {
        Some(s) => {
            for root in s.nodes() {
                collect_nodes(&root, Mat4::IDENTITY, &prim_to_loaded, &mut scene.nodes);
            }
        }
        None => warn!("glTF file has no scenes; no nodes spawned"),
    }

    // A blend height never passes a quarter of the model's own height (`capped_ground_blend`).
    let tall = model_height(&scene);
    for material in &mut scene.materials {
        material.ground_blend = capped_ground_blend(material.ground_blend, tall);
    }

    info!(
        "glTF loaded: {} meshes, {} materials, {} textures, {} nodes",
        scene.meshes.len(),
        scene.materials.len(),
        scene.textures.len(),
        scene.nodes.len(),
    );
    Ok(scene)
}

/// How tall a loaded model stands, in its own space: over every node that draws a mesh. 0 when nothing is drawn.
fn model_height(scene: &LoadedScene) -> f32 {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for node in &scene.nodes {
        let Some(mesh) = node.mesh_index.and_then(|index| scene.meshes.get(index)) else {
            continue;
        };
        for vertex in &mesh.vertices {
            let y = node.transform.transform_point3(Vec3::from(vertex.position)).y;
            lo = lo.min(y);
            hi = hi.max(y);
        }
    }
    if hi > lo { hi - lo } else { 0.0 }
}

/// The blend height a material may carry on a model `model_height` metres tall (`somnium_ground_blend`): at most a
/// quarter of that height. A wall's 0.3 m on a stone 0.4 m tall turned most of the stone to soil, and on 19 Nov 2026
/// about 1,900 of Sunscar's small pieces carried a wall's height (tools/photoreal/blend_census.py). A wall, a house or a
/// cliff is far taller than four of its band and keeps its own. Negative (never blends), zero and an unknown height pass
/// through.
fn capped_ground_blend(blend: f32, model_height: f32) -> f32 {
    if blend > 0.0 && model_height > 0.0 {
        blend.min(0.25 * model_height)
    } else {
        blend
    }
}

// ── Internal helpers ───────────────────────────────────────────────────────

fn collect_nodes(
    node: &gltf::Node,
    parent_xform: Mat4,
    prim_to_loaded: &HashMap<(usize, usize), usize>,
    out: &mut Vec<SceneNode>,
) {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_xform * local;
    let node_name = node.name().unwrap_or("Node").to_string();

    if let Some(mesh) = node.mesh() {
        let prim_count = mesh.primitives().count();
        for (prim_idx, primitive) in mesh.primitives().enumerate() {
            let mesh_index = prim_to_loaded.get(&(mesh.index(), prim_idx)).copied();
            let material_index = primitive.material().index();
            let name = if prim_count == 1 {
                node_name.clone()
            } else {
                format!("{node_name}_{prim_idx}")
            };
            out.push(SceneNode {
                name,
                mesh_index,
                material_index,
                transform: world,
            });
        }
    }

    for child in node.children() {
        collect_nodes(&child, world, prim_to_loaded, out);
    }
}

/// Fold sibling `*_alpha_*` masks into their albedo texture's alpha channel.
///
/// Poly Haven (and most scanned-foliage libraries) ship vegetation as cutout
/// cards: the diffuse atlas holds blade or leaf shapes on a black background,
/// and the shape itself lives in a *separate* alpha map. Their glTF export
/// references only diffuse/normal/ARM, so a loader that trusts the glTF renders
/// the black background as if it were the plant — which reads as dark, blue-ish
/// blobs once ambient light is the only thing left to reflect.
///
/// The pairing is by filename: `X_diff_2k.jpg` takes its mask from
/// `X_alpha_2k.png`. That is a convention rather than a standard, so a missing
/// or unreadable sidecar is not an error — the texture is simply left alone.
///
/// Returns the set of texture indices that gained a mask, so callers can switch
/// the corresponding materials to alpha testing.
fn attach_sidecar_alpha(
    document: &gltf::Document,
    base_dir: &Path,
    textures: &mut [LoadedTexture],
    wanted: Option<&HashSet<usize>>,
) -> std::collections::HashSet<usize> {
    let mut masked = std::collections::HashSet::new();

    for image in document.images() {
        if wanted.is_some_and(|wanted| !wanted.contains(&image.index())) {
            continue; // not decoded: its stand-in has no albedo to mask
        }
        let gltf::image::Source::Uri { uri, .. } = image.source() else {
            continue; // embedded texture: no sidecar to find
        };
        let Some(mask_path) = sidecar_alpha_path(base_dir, uri) else {
            // The mask its id names is gone (deleted, or being replaced) since the image was stamped: these unmasked
            // pixels are not what the id names, so they are never remembered (the lead's second review, identity-1).
            if let Some(tex) = textures.get_mut(image.index()) {
                if !tex.data.is_empty() && tex.file.as_ref().is_some_and(|file| file.id.1.is_some()) {
                    tex.file = None;
                }
            }
            continue;
        };
        let Some(tex) = textures.get_mut(image.index()) else {
            continue;
        };
        // A streamed load's remembered image has no pixels: they are masked when they are made
        // ([`decode_image_file`]). It is remembered only after a load's full decode of the mask its id names applied
        // that mask, so that decode is the answer here, not the mask's header (the 17 Dec review, key-identity-1).
        let applied = if tex.data.is_empty() && tex.file.is_some() {
            tex.file.as_ref().is_some_and(|file| file.id.1.is_some())
        } else if write_alpha_mask(tex, &mask_path) {
            true
        } else {
            // Unmasked, these are not the pixels the file's id names (it names the mask): never remembered, so every
            // load decodes the image and tries its mask again, as each did before.
            tex.file = None;
            false
        };
        if !applied {
            continue;
        }
        masked.insert(image.index());
        info!(
            "Applied alpha sidecar {:?}",
            mask_path.file_name().unwrap_or_default()
        );
    }

    masked
}

/// Write a sidecar mask's grey into `tex`'s alpha. False, with a warning, when the mask does not decode or is not the
/// albedo's size.
fn write_alpha_mask(tex: &mut LoadedTexture, mask_path: &Path) -> bool {
    let mask = match image::open(mask_path) {
        Ok(m) => m.into_luma8(),
        Err(e) => {
            warn!("Alpha sidecar {mask_path:?} failed to decode: {e}");
            return false;
        }
    };
    if mask.width() != tex.width || mask.height() != tex.height {
        warn!(
            "Alpha sidecar {:?} is {}x{} but its albedo is {}x{}; skipping",
            mask_path,
            mask.width(),
            mask.height(),
            tex.width,
            tex.height,
        );
        return false;
    }
    for (texel, m) in tex.data.chunks_exact_mut(4).zip(mask.pixels()) {
        texel[3] = m.0[0];
    }
    true
}

/// Give each material whose colour map is `<stem>_diff_*` the height map
/// `<stem>_disp_*` beside it, decoded as linear grey into the red channel.
fn attach_sidecar_height(document: &gltf::Document, base_dir: &Path, scene: &mut LoadedScene,
    wanted: Option<&HashSet<usize>>, streamed: bool)
{
    let mut loaded: HashMap<usize, (usize, f32)> = HashMap::new();
    for m in &mut scene.materials {
        let Some(albedo) = m.albedo_map else { continue };
        if wanted.is_some_and(|wanted| !wanted.contains(&albedo)) {
            continue; // a material no drawn part uses
        }
        if m.height_depth < 0.0 || m.detail != [0; 2] {
            continue; // a window onto a room: its depth is the room's, not a relief; or the slot holds a detail sheet
        }
        if let Some(&(index, depth)) = loaded.get(&albedo) {
            m.height_map = Some(index);
            m.height_depth = depth;
            continue;
        }
        let Some(image) = document.images().nth(albedo) else { continue };
        let gltf::image::Source::Uri { uri, .. } = image.source() else { continue };
        let Some((path, depth)) = sidecar_height_path(base_dir, uri) else { continue };
        let file = ImageFile::of_height(&path).map(std::sync::Arc::new);
        let remembered = file.as_ref().filter(|_| streamed).and_then(undecoded);
        let texture = match remembered {
            Some(texture) => texture,
            None => match grey_texture(&path) {
                Ok(texture) => LoadedTexture { file, ..texture },
                Err(e) => {
                    warn!("Height sidecar {path:?} failed to decode: {e}");
                    continue;
                }
            },
        };
        scene.textures.push(texture);
        let index = scene.textures.len() - 1;
        loaded.insert(albedo, (index, depth));
        m.height_map = Some(index);
        m.height_depth = depth;
    }
}

/// `<dir>/<stem>_disp_*` beside `<stem>_diff_*`, and its depth in metres.
fn sidecar_height_path(base_dir: &Path, uri: &str) -> Option<(std::path::PathBuf, f32)> {
    let uri = uri.replace("%20", " ");
    let (dir, file) = match uri.rsplit_once('/') {
        Some((d, f)) => (base_dir.join(d), f.to_string()),
        None => (base_dir.to_path_buf(), uri.clone()),
    };
    let (stem, _) = file.split_once("_diff")?;
    let prefix = format!("{stem}_disp_");
    let path = std::fs::read_dir(&dir).ok()?.flatten().map(|e| e.path()).find(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with(&prefix) && (n.ends_with(".png") || n.ends_with(".jpg")))
    })?;
    let depth = std::fs::read_to_string(dir.join(format!("{stem}_disp.json")))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|v| v.get("depth_m").and_then(serde_json::Value::as_f64))
        .map_or(DEFAULT_HEIGHT_DEPTH_M, |d| d as f32);
    Some((path, depth))
}

/// Resolve `<dir>/<stem-with-_diff_-swapped-for-_alpha_>.png`, if it exists.
///
/// Split on `_diff` rather than the whole `_diff_2k` so the same rule survives
/// other resolutions (`_diff_4k`, `_diff_1k`) and suffixed variants.
fn sidecar_alpha_path(base_dir: &Path, uri: &str) -> Option<std::path::PathBuf> {
    // glTF URIs are percent-encoded and always use forward slashes.
    let uri = uri.replace("%20", " ");
    let (dir, file) = match uri.rsplit_once('/') {
        Some((d, f)) => (base_dir.join(d), f.to_string()),
        None => (base_dir.to_path_buf(), uri.clone()),
    };
    let (before, after) = file.split_once("_diff")?;
    let after = after.rsplit_once('.').map_or("", |(stem, _)| stem);
    let candidate = dir.join(format!("{before}_alpha{after}.png"));
    candidate.exists().then_some(candidate)
}

/// The images the materials of `parts` read. Ordinals count primitives in
/// [`collect_nodes`]' walk (default scene, depth first), which is what
/// `ImportedMesh.node` and [`LoadedScene::nodes`] number.
fn images_for_parts(document: &gltf::Document, parts: &HashSet<usize>) -> HashSet<usize> {
    fn walk(node: &gltf::Node, ordinal: &mut usize, parts: &HashSet<usize>, materials: &mut HashSet<usize>) {
        if let Some(mesh) = node.mesh() {
            for primitive in mesh.primitives() {
                if parts.contains(ordinal) {
                    materials.extend(primitive.material().index());
                }
                *ordinal += 1;
            }
        }
        for child in node.children() {
            walk(&child, ordinal, parts, materials);
        }
    }
    let mut materials = HashSet::new();
    let mut ordinal = 0;
    if let Some(scene) = document.default_scene().or_else(|| document.scenes().next()) {
        for root in scene.nodes() {
            walk(&root, &mut ordinal, parts, &mut materials);
        }
    }
    let mut images = HashSet::new();
    for material in document.materials().filter(|m| m.index().is_some_and(|i| materials.contains(&i))) {
        let pbr = material.pbr_metallic_roughness();
        let textures = [
            pbr.base_color_texture().map(|t| t.texture()),
            pbr.metallic_roughness_texture().map(|t| t.texture()),
            material.normal_texture().map(|t| t.texture()),
            material.occlusion_texture().map(|t| t.texture()),
            material.emissive_texture().map(|t| t.texture()),
        ];
        images.extend(textures.into_iter().flatten().map(|t| t.source().index()));
        images.extend(detail(document, &material).map(|d| d.0));
    }
    images
}

/// One uploaded part of a glTF, as the editor names it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfPart {
    /// The node's name.
    pub node: String,
    /// The mesh's name.
    pub mesh: String,
    /// The material's name.
    pub material: String,
    /// The image files (or embedded image names) the material reads.
    pub images: Vec<String>,
}

/// A primitive the engine can upload: every index names one of its vertices, and every corner a triangle uses is a
/// number. A broken file (its .gltf and .bin from two different writes, say) fails this; uploaded, it sends the GPU
/// outside the mesh, and a ray-tracing build can lose the device on it (Sunscar, 6 Nov 2026).
///
/// # Errors
/// Which index or vertex, in which mesh and primitive.
pub fn check_primitive(mesh: &str, primitive: usize, positions: &[[f32; 3]], indices: &[u32]) -> Result<(), String> {
    if let Some(&past) = indices.iter().find(|&&i| i as usize >= positions.len()) {
        return Err(format!(
            "Mesh '{mesh}' primitive {primitive}: index {past} is past its {} vertices (its .gltf and .bin may come from \
             two different writes)",
            positions.len()
        ));
    }
    if let Some(&corner) = indices.iter().find(|&&i| !positions[i as usize].iter().all(|c| c.is_finite())) {
        return Err(format!("Mesh '{mesh}' primitive {primitive}: vertex {corner} is not a number"));
    }
    Ok(())
}

/// What stops a glTF loading in the engine, its images aside: [`gltf_file_problems`], then every primitive read as the
/// importer reads it (a position attribute, an index buffer, [`check_primitive`]). Empty when it loads. Seconds for
/// thousands of files, where [`load_gltf`] decodes every image.
#[must_use]
pub fn gltf_problems(path: &Path) -> Vec<String> {
    let problems = gltf_file_problems(path);
    if !problems.is_empty() {
        return problems;
    }
    let geometry = || -> Result<(), String> {
        let base_dir = path.parent().unwrap_or_else(|| Path::new("./"));
        let gltf::Gltf { document, blob } = gltf::Gltf::open(path).map_err(|e| format!("glTF import failed: {e}"))?;
        check_buffer_files(&document, base_dir, blob.as_deref())?;
        let buffers =
            gltf::import_buffers(&document, Some(base_dir), blob).map_err(|e| format!("glTF import failed: {e}"))?;
        check_accessors(&document, &buffers)?;
        for mesh in document.meshes() {
            let name = mesh.name().unwrap_or("?");
            for (index, primitive) in mesh.primitives().enumerate() {
                let reader = primitive.reader(|buf| Some(&buffers[buf.index()]));
                let positions: Vec<[f32; 3]> = reader
                    .read_positions()
                    .ok_or_else(|| format!("Mesh '{name}' primitive {index}: no POSITION attribute"))?
                    .collect();
                let indices: Vec<u32> = reader
                    .read_indices()
                    .ok_or_else(|| format!("Mesh '{name}' primitive {index}: no index buffer"))?
                    .into_u32()
                    .collect();
                check_primitive(name, index, &positions, &indices)?;
            }
        }
        Ok(())
    };
    geometry().err().into_iter().collect()
}

// ─── Open edges on faces drawn on one side ──────────────────────────────────
//
// The developer, 27 Nov 2026: "the houses roofs dont contact the actual structure and there's always a thin line
// visible". The cause (Sunscar's notes/OBSERVATION_FACTS_2026-11-27.md, section 1): a generator left a strip with no
// underside, its material is drawn on one side only (glTF's default, which the renderer honours), and from below the
// eye looks through the back of the tiles at the sky. Any one-sided opaque piece with open edges can show that, so the
// importer names such pieces, once a file a run. A warning only: a cliff face or a rock whose foot is in the ground is
// open on purpose, and nothing is refused or changed. `gltf_check --open-edges` lists the same for a folder, with no
// window. `SOMNIUM_OPEN_EDGES=0` turns the warning off (its tracing target is `somnium_asset::open_edges`). A city
// house of Sunscar's had 28 such pieces on 27 Nov (its roof tiles overlap, one-sided, with no underside), and every
// house had some: the warning names where to look, it does not say each line shows.

/// A piece of a glTF that is drawn on one side only and has open edges: where the sky can show through it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenPiece {
    /// The node's name (the mesh's when the node has none), with `_<n>` after it for a mesh of several primitives, as
    /// the scene's nodes are named.
    pub name: String,
    /// The material's name.
    pub material: String,
    /// Edges that only one triangle of the whole file uses, that triangle this piece's.
    pub open_edges: usize,
    /// The piece's triangles.
    pub triangles: usize,
}

/// Above this many triangles a file is a ground sheet or a merged bank, not a built piece, and is not counted (a check
/// of it would cost a streaming reader a quarter of a second).
const OPEN_EDGES_MAX_TRIANGLES: usize = 1_000_000;

/// The edges of a triangle list that only one triangle uses. Corners are welded at a tenth of a millimetre first, so a
/// flat-shaded box, which repeats each corner once a face, is closed. A closed mesh has none; the rim of a sheet, a
/// strip with no underside or a shell with a face missing has some. A triangle with two corners on one point, or one
/// that names a vertex the list has not, is skipped.
#[must_use]
pub fn open_edges(positions: &[[f32; 3]], indices: &[u32]) -> usize {
    let triangles: Vec<([u32; 3], u32)> = indices.chunks_exact(3).map(|t| ([t[0], t[1], t[2]], 0)).collect();
    open_edge_owners(positions, &triangles).len()
}

/// For each edge that only one triangle uses ([`open_edges`]), that triangle's owner: `triangles` are three indices
/// into `corners` and who owns them.
fn open_edge_owners(corners: &[[f32; 3]], triangles: &[([u32; 3], u32)]) -> Vec<u32> {
    let mut weld: HashMap<(i64, i64, i64), u32, std::hash::BuildHasherDefault<WeldHasher>> =
        HashMap::with_capacity_and_hasher(corners.len(), Default::default());
    let ids: Vec<u32> = corners
        .iter()
        .map(|p| {
            // A corner that is no number welds to the origin: the importer refuses such a file before this is asked.
            let [x, y, z] = p.map(|c| (f64::from(c) * 10_000.0).round() as i64);
            let next = weld.len() as u32;
            *weld.entry((x, y, z)).or_insert(next)
        })
        .collect();
    let mut edges: Vec<(u64, u32)> = Vec::with_capacity(triangles.len() * 3);
    for &(triangle, owner) in triangles {
        let [Some(a), Some(b), Some(c)] = triangle.map(|i| ids.get(i as usize).copied()) else {
            continue;
        };
        if a == b || b == c || c == a {
            continue;
        }
        for (x, y) in [(a, b), (b, c), (c, a)] {
            edges.push(((u64::from(x.min(y)) << 32) | u64::from(x.max(y)), owner));
        }
    }
    edges.sort_unstable_by_key(|&(edge, _)| edge);
    edges.chunk_by(|x, y| x.0 == y.0).filter(|run| run.len() == 1).map(|run| run[0].1).collect()
}

/// `SOMNIUM_WELD=1` (26 Dec 2026): corners a file holds twice, to the last bit of place, normal and UV, are held once
/// (nothing drawn changes). Off by default. For streamed worlds: Sunscar's city fills its geometry pool, and one
/// vertex in eighteen there is such a double. A skinned mesh keeps its own, which its joints run beside.
pub fn weld_doubles(scene: &mut LoadedScene) {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_WELD").as_deref() == Ok("1"));
    if *ON {
        scene.meshes.iter_mut().filter(|mesh| mesh.skin.is_none()).for_each(weld_mesh);
    }
}

fn weld_mesh(mesh: &mut LoadedMesh) {
    let mut seen: HashMap<[u64; 4], u32, std::hash::BuildHasherDefault<WeldHasher>> =
        HashMap::with_capacity_and_hasher(mesh.vertices.len(), Default::default());
    let mut kept = Vec::with_capacity(mesh.vertices.len());
    let to: Vec<u32> = mesh
        .vertices
        .iter()
        .map(|vertex| {
            let bits: [u32; 8] = bytemuck::cast(*vertex);
            let key = std::array::from_fn(|i| u64::from(bits[2 * i]) | u64::from(bits[2 * i + 1]) << 32);
            *seen.entry(key).or_insert_with(|| {
                kept.push(*vertex);
                kept.len() as u32 - 1
            })
        })
        .collect();
    // An index past the end is the upload's to report: such a mesh is left as it is.
    if kept.len() < to.len() && mesh.indices.iter().all(|&i| (i as usize) < to.len()) {
        mesh.indices.iter_mut().for_each(|i| *i = to[*i as usize]);
        kept.shrink_to_fit();
        mesh.vertices = kept;
    }
}

/// FxHash's multiply and rotate, for the weld's integer keys: the default SipHash costs several times as much, and
/// nothing here needs its resistance to chosen keys.
#[derive(Default)]
struct WeldHasher(u64);

impl std::hash::Hasher for WeldHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_i64(&mut self, value: i64) {
        self.write_u64(value as u64);
    }
}

/// Whether the renderer draws this material's faces from the front only and lets nothing through them: what can open
/// a thin line to the sky. Far ground and foliage are left out (a far tile is a sheet by design; leaves are cut-outs).
fn drawn_one_side_opaque(material: &LoadedMaterial) -> bool {
    material.alpha_mode == AlphaMode::Opaque
        && !material.double_sided
        && !material.far_ground
        && !material.foliage
        && !material.foliage_card
}

/// Every piece of the default scene whose material `one_sided` says is drawn on one side only (`None`: a primitive
/// with no material, which glTF draws one-sided) and which has open edges, most open first. The whole scene is welded
/// in world space, every piece of every material in it: a generator writes one node a material, and where plaster
/// meets its stone plinth the edge is closed, not open twice.
fn one_sided_open_pieces(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    one_sided: impl Fn(Option<usize>) -> bool,
) -> Vec<OpenPiece> {
    struct Piece {
        name: String,
        material: String,
        one_sided: bool,
        triangles: usize,
    }
    let triangle_list = |p: &gltf::Primitive| p.mode() == gltf::mesh::Mode::Triangles;
    let anything_one_sided = document
        .meshes()
        .flat_map(|mesh| mesh.primitives())
        .any(|p| triangle_list(&p) && one_sided(p.material().index()));
    let Some(scene) = document.default_scene().or_else(|| document.scenes().next()) else {
        return Vec::new();
    };
    if !anything_one_sided {
        return Vec::new();
    }
    let (mut pieces, mut corners, mut triangles) = (Vec::<Piece>::new(), Vec::<[f32; 3]>::new(), Vec::new());
    let mut stack: Vec<(gltf::Node, Mat4)> = scene.nodes().map(|node| (node, Mat4::IDENTITY)).collect();
    while let Some((node, parent)) = stack.pop() {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(mesh) = node.mesh() {
            let count = mesh.primitives().count();
            let name = node.name().or(mesh.name()).unwrap_or("Node");
            for (index, primitive) in mesh.primitives().enumerate().filter(|(_, p)| triangle_list(p)) {
                let reader = primitive.reader(|buf| Some(&buffers[buf.index()]));
                let (Some(positions), Some(indices)) = (reader.read_positions(), reader.read_indices()) else {
                    continue;
                };
                let first = corners.len() as u32;
                corners.extend(positions.map(|p| world.transform_point3(Vec3::from(p)).to_array()));
                let own = corners.len() as u32 - first;
                // An index past this piece's own corners would weld it to another's: it names nothing.
                let at = |i: u32| if i < own { first + i } else { u32::MAX };
                let owner = pieces.len() as u32;
                let before = triangles.len();
                let indices: Vec<u32> = indices.into_u32().collect();
                triangles.extend(indices.chunks_exact(3).map(|t| ([at(t[0]), at(t[1]), at(t[2])], owner)));
                if triangles.len() > OPEN_EDGES_MAX_TRIANGLES {
                    return Vec::new();
                }
                pieces.push(Piece {
                    name: if count == 1 { name.to_owned() } else { format!("{name}_{index}") },
                    material: primitive.material().name().unwrap_or("(default material)").to_owned(),
                    one_sided: one_sided(primitive.material().index()),
                    triangles: triangles.len() - before,
                });
            }
        }
        stack.extend(node.children().map(|child| (child, world)));
    }
    let mut open = vec![0usize; pieces.len()];
    for owner in open_edge_owners(&corners, &triangles) {
        open[owner as usize] += 1;
    }
    let mut found: Vec<OpenPiece> = pieces
        .into_iter()
        .zip(open)
        .filter(|(piece, open)| piece.one_sided && *open > 0)
        .map(|(piece, open_edges)| OpenPiece {
            name: piece.name,
            material: piece.material,
            open_edges,
            triangles: piece.triangles,
        })
        .collect();
    found.sort_by(|a, b| b.open_edges.cmp(&a.open_edges).then_with(|| a.name.cmp(&b.name)));
    found
}

/// Whether this run has not looked at `path`'s open edges yet, and marks it looked at. Always false under
/// `SOMNIUM_OPEN_EDGES=0`.
fn open_edges_first_look(path: &Path) -> bool {
    static OFF: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_OPEN_EDGES").is_ok_and(|v| v.trim() == "0"));
    static SEEN: std::sync::LazyLock<std::sync::Mutex<HashSet<std::path::PathBuf>>> =
        std::sync::LazyLock::new(Default::default);
    !*OFF && SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(path.to_path_buf())
}

/// One warning line for a file's one-sided pieces with open edges: the twelve most open by name, material and count.
fn warn_open_pieces(path: &Path, pieces: &[OpenPiece]) {
    const SHOWN: usize = 12;
    if pieces.is_empty() {
        return;
    }
    let edges: usize = pieces.iter().map(|p| p.open_edges).sum();
    let mut list =
        pieces.iter().take(SHOWN).map(|p| format!("{} ({}) {}", p.name, p.material, p.open_edges)).collect::<Vec<_>>();
    if pieces.len() > SHOWN {
        list.push(format!("and {} more", pieces.len() - SHOWN));
    }
    warn!(
        target: "somnium_asset::open_edges",
        file = %path.display(),
        "One-sided pieces with open edges, where the sky can show through as a thin line (an underside, or the \
         material doubleSided, closes it): {}; {} pieces, {edges} open edges",
        list.join(", "),
        pieces.len()
    );
}

/// The pieces of the glTF at `path` that the importer warns of ([`open_edges`]), read without decoding an image: a
/// material counts as one-sided when the file says opaque and not doubleSided, it is not far ground, and no cut-out
/// mask lies beside its colour map (the importer makes such a material foliage). Most open first.
///
/// # Errors
/// The file does not read as glTF, or its buffers do not match it.
pub fn open_edge_pieces(path: &Path) -> Result<Vec<OpenPiece>, String> {
    let base_dir = path.parent().unwrap_or_else(|| Path::new("./"));
    let gltf::Gltf { document, blob } = gltf::Gltf::open(path).map_err(|e| format!("glTF import failed: {e}"))?;
    check_buffer_files(&document, base_dir, blob.as_deref())?;
    let buffers =
        gltf::import_buffers(&document, Some(base_dir), blob).map_err(|e| format!("glTF import failed: {e}"))?;
    check_accessors(&document, &buffers)?;
    let one_sided: Vec<bool> = document
        .materials()
        .map(|mat| {
            let cutout = mat.pbr_metallic_roughness().base_color_texture().is_some_and(|t| {
                match t.texture().source().source() {
                    gltf::image::Source::Uri { uri, .. } => sidecar_alpha_path(base_dir, uri).is_some(),
                    gltf::image::Source::View { .. } => false,
                }
            });
            mat.alpha_mode() == gltf::material::AlphaMode::Opaque
                && !mat.double_sided()
                && material_extra(&mat, "somnium_far_ground") <= 0.5
                && !cutout
        })
        .collect();
    Ok(one_sided_open_pieces(&document, &buffers, |material| {
        material.is_none_or(|i| one_sided.get(i).copied().unwrap_or(true))
    }))
}

/// What is wrong with a glTF file before its geometry is read: missing; a buffer file shorter than the glTF declares
/// (the importer refuses it) or of another size (a pair from two different writes); a missing texture; a `.glb` cut
/// short. Empty when nothing is. Cheap: the JSON and file sizes only.
#[must_use]
pub fn gltf_file_problems(path: &Path) -> Vec<String> {
    let Ok(bytes) = std::fs::read(path) else {
        return vec!["the file is missing".to_owned()];
    };
    let base = path.parent().unwrap_or(Path::new("."));
    let document: serde_json::Value = if bytes.starts_with(b"glTF") {
        let declared = bytes.get(8..12).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
        if declared != bytes.len() {
            return vec![format!("the .glb declares {declared} bytes and has {}", bytes.len())];
        }
        let length = bytes.get(12..16).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
        match bytes.get(20..20 + length).map(serde_json::from_slice::<serde_json::Value>) {
            Some(Ok(json)) => json,
            _ => return vec!["the .glb's JSON chunk does not read".to_owned()],
        }
    } else {
        match serde_json::from_slice(&bytes) {
            Ok(json) => json,
            Err(error) => return vec![format!("the glTF JSON does not read: {error}")],
        }
    };
    let external = |uri: &str| (!uri.starts_with("data:")).then(|| base.join(uri.replace("%20", " ")));
    let name = |file: &Path| file.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let mut problems = Vec::new();
    for (i, buffer) in document["buffers"].as_array().into_iter().flatten().enumerate() {
        let Some(file) = buffer["uri"].as_str().and_then(external) else { continue };
        let declared = buffer["byteLength"].as_u64().unwrap_or(0);
        match std::fs::metadata(&file).map(|m| m.len()) {
            Err(_) => problems.push(format!("buffer {i}: {} is missing", name(&file))),
            Ok(size) if size < declared => {
                problems.push(format!("buffer {i}: declares {declared} bytes, the .bin has {size}: the importer refuses it"));
            }
            // A buffer may be padded to four bytes, as the importer allows (`check_buffer_files`); more is two writes.
            Ok(size) if size > declared + 3 => problems.push(format!(
                "buffer {i}: declares {declared} bytes, the .bin has {size}: written apart, the importer refuses it"
            )),
            Ok(_) => {}
        }
    }
    let missing: Vec<String> = document["images"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|image| image["uri"].as_str().and_then(external))
        .filter(|file| !file.is_file())
        .map(|file| name(&file))
        .collect();
    if !missing.is_empty() {
        let shown = missing.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
        let more = if missing.len() > 3 { format!(" and {} more", missing.len() - 3) } else { String::new() };
        problems.push(format!("missing texture{}: {shown}{more}", if missing.len() == 1 { "" } else { "s" }));
    }
    problems
}

/// What each uploaded part of a glTF is, in `ImportedMesh.node` order. Reads the JSON only (a `.glb`'s first chunk),
/// never geometry or pixels, so asking about a 400 MB bank costs one JSON parse.
///
/// # Errors
/// The file cannot be read or is not glTF.
pub fn describe_gltf_parts(path: &Path) -> Result<Vec<GltfPart>, String> {
    use std::io::Read;
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(|e| fail(&e))?;
    let mut bytes = Vec::new();
    let mut header = [0u8; 20];
    if file.read_exact(&mut header).is_ok() && &header[..4] == b"glTF" {
        let length = u32::from_le_bytes([header[12], header[13], header[14], header[15]]) as usize;
        bytes.resize(length, 0);
        file.read_exact(&mut bytes).map_err(|e| fail(&e))?;
    } else {
        bytes = std::fs::read(path).map_err(|e| fail(&e))?;
    }
    let gltf::Gltf { document, .. } = gltf::Gltf::from_slice(&bytes).map_err(|e| fail(&e))?;
    fn image(texture: Option<gltf::Texture>) -> Option<String> {
        let source = texture?.source();
        Some(match source.source() {
            gltf::image::Source::Uri { uri, .. } => uri.to_owned(),
            gltf::image::Source::View { .. } => {
                source.name().map_or_else(|| format!("embedded image {}", source.index()), str::to_owned)
            }
        })
    }
    fn walk(node: &gltf::Node, parts: &mut Vec<GltfPart>) {
        if let Some(mesh) = node.mesh() {
            for primitive in mesh.primitives() {
                let material = primitive.material();
                let pbr = material.pbr_metallic_roughness();
                let images = [
                    image(pbr.base_color_texture().map(|t| t.texture())),
                    image(material.normal_texture().map(|t| t.texture())),
                    image(pbr.metallic_roughness_texture().map(|t| t.texture())),
                    image(material.occlusion_texture().map(|t| t.texture())),
                    image(material.emissive_texture().map(|t| t.texture())),
                ];
                let mut seen = Vec::new();
                for name in images.into_iter().flatten() {
                    if !seen.contains(&name) {
                        seen.push(name);
                    }
                }
                parts.push(GltfPart {
                    node: node.name().unwrap_or_default().to_owned(),
                    mesh: mesh.name().unwrap_or_default().to_owned(),
                    material: material.name().unwrap_or("(default material)").to_owned(),
                    images: seen,
                });
            }
        }
        for child in node.children() {
            walk(&child, parts);
        }
    }
    let mut parts = Vec::new();
    if let Some(scene) = document.default_scene().or_else(|| document.scenes().next()) {
        for root in scene.nodes() {
            walk(&root, &mut parts);
        }
    }
    Ok(parts)
}

/// Decoded image files, shared between loads while a host asks for it ([`share_decoded_images`]).
///
/// A streamed world decoded an image once for every glTF that names it: a start at Monargent read 2,495 files and
/// decoded 9,070 images for them from 2,036 image files, four fifths of its readers' time (Sunscar, 12 Nov 2026).
/// A load now takes a copy of an image another load decoded a moment ago, and waits for one being decoded instead
/// of decoding it too. An image is known by its file and the file's size and date, so one saved again is decoded
/// again. Each load still gets its own pixels: a sidecar alpha mask written into them touches no other load's.
mod decoded {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};

    use super::LoadedTexture;

    pub(super) type Key = (PathBuf, u64, Option<std::time::SystemTime>);
    /// An image being decoded or decoded: `None` inside when it did not decode.
    type Slot = Arc<OnceLock<Option<Arc<LoadedTexture>>>>;

    #[derive(Default)]
    struct Cache {
        /// Each image with when it was last asked for and the bytes it is counted at (0 until it is decoded).
        slots: HashMap<Key, (Slot, u64, usize)>,
        bytes: usize,
        tick: u64,
    }

    /// RGBA8 bytes kept at most; 0 is off, the default.
    static BUDGET: AtomicUsize = AtomicUsize::new(0);
    static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

    fn cache() -> MutexGuard<'static, Cache> {
        CACHE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn share(bytes: usize) {
        BUDGET.store(bytes, Ordering::Relaxed);
        if bytes == 0 {
            let mut cache = cache();
            cache.slots.clear();
            cache.bytes = 0;
        }
    }

    /// Whether decoded images are shared now ([`super::share_decoded_images`]).
    pub(super) fn sharing() -> bool {
        BUDGET.load(Ordering::Relaxed) != 0
    }

    /// The image `decode` makes for `key`: decoded once however many loads ask at the same time, then copied.
    pub(super) fn shared(
        key: Key,
        decode: impl FnOnce() -> Result<LoadedTexture, String>,
    ) -> Result<LoadedTexture, String> {
        let slot = {
            let mut cache = cache();
            cache.tick += 1;
            let tick = cache.tick;
            let entry = cache.slots.entry(key.clone()).or_insert_with(|| (Slot::default(), tick, 0));
            entry.1 = tick;
            entry.0.clone()
        };
        let (mut decode, mut failed, mut fresh) = (Some(decode), None, false);
        let image = slot.get_or_init(|| match decode.take().map(|decode| decode()) {
            Some(Ok(texture)) => {
                fresh = true;
                Some(Arc::new(texture))
            }
            Some(Err(error)) => {
                failed = Some(error);
                None
            }
            None => None,
        });
        let Some(image) = image else {
            // It did not decode: forgotten, and every load that asked says so for itself.
            let mut cache = cache();
            if cache.slots.get(&key).is_some_and(|(held, ..)| Arc::ptr_eq(held, &slot)) {
                cache.slots.remove(&key);
            }
            drop(cache);
            return match (failed, decode) {
                (Some(error), _) => Err(error),
                (None, Some(decode)) => decode(),
                (None, None) => Err("glTF import failed: an image did not decode".to_owned()),
            };
        };
        if fresh {
            let mut cache = cache();
            // Counted only while it is still the one kept (the host may have emptied the cache meanwhile).
            if let Some((_, _, counted)) = cache.slots.get_mut(&key).filter(|(held, ..)| Arc::ptr_eq(held, &slot)) {
                *counted = image.data.len();
                cache.bytes += image.data.len();
            }
            // ponytail: one scan of the kept images for each one dropped; a few hundred at most. An ordered
            // index if a cache ever holds thousands.
            let budget = BUDGET.load(Ordering::Relaxed);
            while cache.bytes > budget {
                let oldest = cache
                    .slots
                    .iter()
                    .filter(|(_, (_, _, counted))| *counted > 0)
                    .min_by_key(|(_, (_, tick, _))| *tick)
                    .map(|(key, _)| key.clone());
                let Some((_, _, counted)) = oldest.and_then(|key| cache.slots.remove(&key)) else {
                    break;
                };
                cache.bytes -= counted;
            }
        }
        Ok(LoadedTexture { data: image.data.clone(), width: image.width, height: image.height, file: None })
    }
}

/// Pixels streamed loads hold unpacked at one time. A dozen readers each unpack a model of their own: a ring slice of the
/// Sinks names 15 pictures of 4096 x 4096, 1.3 GB, and fourteen slices at once left a machine with 0 GB free (Sunscar,
/// 28 Dec 2026). So a streamed load waits while those before it hold more than `SOMNIUM_UNPACKED_MIB` (3072; 0 is no
/// limit) together with its own.
mod unpacked {
    use std::sync::{Condvar, LazyLock, Mutex, PoisonError};
    use std::time::{Duration, Instant};

    static LIMIT: LazyLock<usize> = LazyLock::new(|| {
        let mib = std::env::var("SOMNIUM_UNPACKED_MIB").ok().and_then(|mib| mib.trim().parse::<usize>().ok());
        mib.unwrap_or(3072) << 20
    });
    /// No load waits longer: what holds the room may itself wait for a frame that waits for this one.
    const PATIENCE: Duration = Duration::from_secs(5);
    static HELD: Mutex<usize> = Mutex::new(0);
    static FREED: Condvar = Condvar::new();

    /// The bytes one load holds, given back when it is dropped.
    pub(super) struct Room(usize);

    impl Drop for Room {
        fn drop(&mut self) {
            *HELD.lock().unwrap_or_else(PoisonError::into_inner) -= self.0;
            FREED.notify_all();
        }
    }

    /// Room for the bytes `need` names, asked anew after each wait; none for a load that unpacks nothing.
    pub(super) fn take(need: impl Fn() -> usize) -> Option<Room> {
        take_of(*LIMIT, PATIENCE, need)
    }

    pub(super) fn take_of(limit: usize, patience: Duration, need: impl Fn() -> usize) -> Option<Room> {
        let started = Instant::now();
        loop {
            let bytes = need();
            if bytes == 0 || limit == 0 {
                return None;
            }
            let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
            // One larger than the limit goes alone.
            if *held == 0 || *held + bytes <= limit || started.elapsed() >= patience {
                *held += bytes;
                return Some(Room(bytes));
            }
            drop(FREED.wait_timeout(held, Duration::from_millis(250)));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        // One test, for the room is the whole process's; the other tests' streamed loads (a few megabytes) may hold some
        // of it, so every size here is far over theirs.
        #[test]
        fn a_load_waits_for_room_and_never_for_ever() {
            const GB: usize = 1 << 30;
            let long = Duration::from_secs(60);
            assert!(take_of(4 * GB, long, || 0).is_none(), "nothing to unpack, nothing held");
            assert!(take_of(0, long, || GB).is_none(), "0 is no limit");
            let first = take_of(4 * GB, Duration::ZERO, || 3 * GB).unwrap();
            // It fits beside the first only when that has gone.
            let (send, receive) = std::sync::mpsc::channel();
            let second = std::thread::spawn(move || {
                let room = take_of(4 * GB, long, || 2 * GB);
                send.send(()).unwrap();
                room
            });
            assert!(receive.recv_timeout(Duration::from_millis(600)).is_err(), "it waits while the first holds its room");
            drop(first);
            receive.recv_timeout(Duration::from_secs(10)).expect("and goes on when the first gives it back");
            let second = second.join().unwrap().unwrap();
            // What it waited for came into memory another way: nothing left to unpack.
            let asked = std::sync::atomic::AtomicUsize::new(0);
            let need = || if asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 { 3 * GB } else { 0 };
            assert!(take_of(4 * GB, long, need).is_none());
            // Never for ever.
            let third = take_of(4 * GB, Duration::from_millis(300), || 3 * GB).unwrap();
            drop((second, third));
        }
    }
}

/// Share each decoded image file between loads, keeping at most `bytes` of RGBA8 (the least recently asked for go
/// first); 0 stops the sharing and frees what is kept. A host that reads many files naming the same images (a
/// streamed world's cell readers) turns it on while it reads and off when it has nothing left to read. Off, every
/// load decodes its own images, as it always did.
pub fn share_decoded_images(bytes: usize) {
    decoded::share(bytes);
}

/// Every image the document holds, decoded on all cores (only `wanted`, if
/// given; the rest are 1×1 magenta stand-ins). The first failure fails the
/// file, as `gltf::import` did.
fn decode_images(
    document: &gltf::Document,
    base_dir: &Path,
    buffers: &[gltf::buffer::Data],
    wanted: Option<&HashSet<usize>>,
    streamed: bool,
) -> Result<Vec<LoadedTexture>, String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let images: Vec<gltf::Image> = document.images().collect();
    let todo: Vec<usize> = (0..images.len()).filter(|i| wanted.is_none_or(|w| w.contains(i))).collect();
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(todo.len()).max(1);
    let decoded: Result<Vec<(usize, Result<LoadedTexture, String>)>, String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    while let Some(&index) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let file = ImageFile::of_gltf(&images[index], base_dir).map(std::sync::Arc::new);
                        if let Some(texture) = file.as_ref().filter(|_| streamed).and_then(undecoded) {
                            done.push((index, Ok(texture)));
                            continue;
                        }
                        let decode = || {
                            gltf::image::Data::from_source(images[index].source(), Some(base_dir), buffers)
                                .map(|data| decode_to_rgba8(&data))
                                .map_err(|e| format!("glTF import failed: image {index}: {e}"))
                        };
                        let texture = match &file {
                            Some(file) if decoded::sharing() => decoded::shared(file.id.0.clone(), decode),
                            _ => decode(),
                        };
                        done.push((index, texture.map(|texture| LoadedTexture { file, ..texture })));
                    }
                    done
                })
            })
            .collect();
        let mut all = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(done) => all.extend(done),
                Err(_) => return Err("glTF import failed: an image decode stopped on a panic".to_owned()),
            }
        }
        Ok(all)
    });
    let mut decoded = decoded?;
    decoded.sort_by_key(|(index, _)| *index); // the same first error every time
    let mut textures: Vec<LoadedTexture> = (0..images.len())
        .map(|_| LoadedTexture { data: vec![255, 0, 255, 255], width: 1, height: 1, file: None })
        .collect();
    for (index, texture) in decoded {
        textures[index] = texture?;
    }
    Ok(textures)
}

/// Convert any gltf image format to tightly-packed RGBA8.
fn decode_to_rgba8(data: &gltf::image::Data) -> LoadedTexture {
    use gltf::image::Format;
    let rgba: Vec<u8> = match data.format {
        Format::R8G8B8A8 => data.pixels.clone(),
        Format::R8G8B8 => data
            .pixels
            .chunks_exact(3)
            .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
            .collect(),
        Format::R8 => data.pixels.iter().flat_map(|&r| [r, r, r, 255]).collect(),
        Format::R8G8 => data
            .pixels
            .chunks_exact(2)
            .flat_map(|rg| [rg[0], rg[1], 0, 255])
            .collect(),
        _ => {
            warn!(
                "Unsupported texture format {:?}; using magenta placeholder",
                data.format
            );
            [255u8, 0, 255, 255]
                .iter()
                .cycle()
                .take((data.width * data.height * 4) as usize)
                .copied()
                .collect()
        }
    };
    LoadedTexture {
        data: rgba,
        width: data.width,
        height: data.height,
        file: None,
    }
}

// ── Phase 11.5D-2: Procedural Mesh Generation ─────────────────────────────

/// Generate a unit cube (1×1×1) centred at the origin with proper normals and UVs.
pub fn generate_cube(size: f32) -> (Vec<Vertex>, Vec<u32>) {
    let h = size * 0.5;
    #[rustfmt::skip]
    let vertices = vec![
        // Front (+Z)
        Vertex { position: [-h, -h,  h], normal: [0.0, 0.0, 1.0], uv: [0.0, 1.0] },
        Vertex { position: [ h, -h,  h], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0] },
        Vertex { position: [ h,  h,  h], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
        Vertex { position: [-h,  h,  h], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0] },
        // Back (−Z)
        Vertex { position: [-h, -h, -h], normal: [0.0, 0.0,-1.0], uv: [1.0, 1.0] },
        Vertex { position: [-h,  h, -h], normal: [0.0, 0.0,-1.0], uv: [1.0, 0.0] },
        Vertex { position: [ h,  h, -h], normal: [0.0, 0.0,-1.0], uv: [0.0, 0.0] },
        Vertex { position: [ h, -h, -h], normal: [0.0, 0.0,-1.0], uv: [0.0, 1.0] },
        // Top (+Y)
        Vertex { position: [-h,  h, -h], normal: [0.0, 1.0, 0.0], uv: [0.0, 1.0] },
        Vertex { position: [-h,  h,  h], normal: [0.0, 1.0, 0.0], uv: [1.0, 1.0] },
        Vertex { position: [ h,  h,  h], normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0] },
        Vertex { position: [ h,  h, -h], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0] },
        // Bottom (−Y)
        Vertex { position: [-h, -h, -h], normal: [0.0,-1.0, 0.0], uv: [1.0, 1.0] },
        Vertex { position: [ h, -h, -h], normal: [0.0,-1.0, 0.0], uv: [1.0, 0.0] },
        Vertex { position: [ h, -h,  h], normal: [0.0,-1.0, 0.0], uv: [0.0, 0.0] },
        Vertex { position: [-h, -h,  h], normal: [0.0,-1.0, 0.0], uv: [0.0, 1.0] },
        // Right (+X)
        Vertex { position: [ h, -h, -h], normal: [1.0, 0.0, 0.0], uv: [0.0, 1.0] },
        Vertex { position: [ h,  h, -h], normal: [1.0, 0.0, 0.0], uv: [1.0, 1.0] },
        Vertex { position: [ h,  h,  h], normal: [1.0, 0.0, 0.0], uv: [1.0, 0.0] },
        Vertex { position: [ h, -h,  h], normal: [1.0, 0.0, 0.0], uv: [0.0, 0.0] },
        // Left (−X)
        Vertex { position: [-h, -h, -h], normal: [-1.0, 0.0, 0.0], uv: [1.0, 1.0] },
        Vertex { position: [-h, -h,  h], normal: [-1.0, 0.0, 0.0], uv: [1.0, 0.0] },
        Vertex { position: [-h,  h,  h], normal: [-1.0, 0.0, 0.0], uv: [0.0, 0.0] },
        Vertex { position: [-h,  h, -h], normal: [-1.0, 0.0, 0.0], uv: [0.0, 1.0] },
    ];
    let indices = vec![
        0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4, 8, 9, 10, 10, 11, 8, 12, 13, 14, 14, 15, 12, 16, 17,
        18, 18, 19, 16, 20, 21, 22, 22, 23, 20,
    ];
    (vertices, indices)
}

/// Generate a UV sphere with `segments` longitudinal slices and `rings` latitudinal bands.
pub fn generate_sphere(radius: f32, segments: u32, rings: u32) -> (Vec<Vertex>, Vec<u32>) {
    let segments = segments.max(3);
    let rings = rings.max(2);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for ring in 0..=rings {
        let phi = std::f32::consts::PI * ring as f32 / rings as f32;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for seg in 0..=segments {
            let theta = 2.0 * std::f32::consts::PI * seg as f32 / segments as f32;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            let nx = sin_phi * cos_t;
            let ny = cos_phi;
            let nz = sin_phi * sin_t;
            vertices.push(Vertex {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                uv: [seg as f32 / segments as f32, ring as f32 / rings as f32],
            });
        }
    }

    for ring in 0..rings {
        for seg in 0..segments {
            let cur = ring * (segments + 1) + seg;
            let nxt = cur + segments + 1;
            indices.extend_from_slice(&[cur, nxt, cur + 1, cur + 1, nxt, nxt + 1]);
        }
    }
    (vertices, indices)
}

/// Generate a flat XZ plane centred at the origin with optional subdivisions.
pub fn generate_plane(size: f32, subdivisions: u32) -> (Vec<Vertex>, Vec<u32>) {
    let divs = subdivisions.max(1);
    let h = size * 0.5;
    let step = size / divs as f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for iz in 0..=divs {
        for ix in 0..=divs {
            let x = -h + ix as f32 * step;
            let z = -h + iz as f32 * step;
            vertices.push(Vertex {
                position: [x, 0.0, z],
                normal: [0.0, 1.0, 0.0],
                uv: [ix as f32 / divs as f32, iz as f32 / divs as f32],
            });
        }
    }

    let row = divs + 1;
    for iz in 0..divs {
        for ix in 0..divs {
            let base = iz * row + ix;
            indices.extend_from_slice(&[
                base,
                base + row,
                base + 1,
                base + 1,
                base + row,
                base + row + 1,
            ]);
        }
    }
    (vertices, indices)
}

/// Generate a capped cylinder with `segments` slices.
pub fn generate_cylinder(radius: f32, height: f32, segments: u32) -> (Vec<Vertex>, Vec<u32>) {
    let segments = segments.max(3);
    let mut vertices = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let h = height * 0.5;

    // Side wall
    let side_base = vertices.len() as u32;
    for seg in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * seg as f32 / segments as f32;
        let c = theta.cos();
        let s = theta.sin();
        let u = seg as f32 / segments as f32;
        vertices.push(Vertex {
            position: [c * radius, -h, s * radius],
            normal: [c, 0.0, s],
            uv: [u, 1.0],
        });
        vertices.push(Vertex {
            position: [c * radius, h, s * radius],
            normal: [c, 0.0, s],
            uv: [u, 0.0],
        });
    }
    for seg in 0..segments {
        let b = side_base + seg * 2;
        indices.extend_from_slice(&[b, b + 1, b + 2, b + 2, b + 1, b + 3]);
    }

    // Top cap
    let top_centre = vertices.len() as u32;
    vertices.push(Vertex {
        position: [0.0, h, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
    });
    let top_ring_start = vertices.len() as u32;
    for seg in 0..segments {
        let theta = 2.0 * std::f32::consts::PI * seg as f32 / segments as f32;
        let c = theta.cos();
        let s = theta.sin();
        vertices.push(Vertex {
            position: [c * radius, h, s * radius],
            normal: [0.0, 1.0, 0.0],
            uv: [c * 0.5 + 0.5, s * 0.5 + 0.5],
        });
    }
    for seg in 0..segments {
        let a = top_ring_start + seg;
        let b = top_ring_start + (seg + 1) % segments;
        indices.extend_from_slice(&[top_centre, b, a]);
    }

    // Bottom cap
    let bot_centre = vertices.len() as u32;
    vertices.push(Vertex {
        position: [0.0, -h, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
    });
    let bot_ring_start = vertices.len() as u32;
    for seg in 0..segments {
        let theta = 2.0 * std::f32::consts::PI * seg as f32 / segments as f32;
        let c = theta.cos();
        let s = theta.sin();
        vertices.push(Vertex {
            position: [c * radius, -h, s * radius],
            normal: [0.0, -1.0, 0.0],
            uv: [c * 0.5 + 0.5, s * 0.5 + 0.5],
        });
    }
    for seg in 0..segments {
        let a = bot_ring_start + seg;
        let b = bot_ring_start + (seg + 1) % segments;
        indices.extend_from_slice(&[bot_centre, a, b]);
    }

    (vertices, indices)
}

/// Generate per-face (flat) normals for a mesh that has no normal attribute.
fn generate_flat_normals(vertices: &mut [Vertex], indices: &[u32]) {
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = Vec3::from(vertices[i0].position);
        let p1 = Vec3::from(vertices[i1].position);
        let p2 = Vec3::from(vertices[i2].position);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero().to_array();
        vertices[i0].normal = n;
        vertices[i1].normal = n;
        vertices[i2].normal = n;
    }
}

/// A grass/shrub tuft: `blades` tapered three-sided spikes fanning out from a
/// common base (Phase 17A).
///
/// Solid geometry rather than the usual alpha-tested crossed billboards,
/// because the visibility pass culls back faces — a flat quad would vanish from
/// one side — and the engine imports `alphaMode: MASK` without cutting it out
/// in the shader yet. A three-sided prism reads as a blade from every angle and
/// needs no alpha at all.
///
/// Unit-sized: roughly 1 unit tall and 0.6 wide, so instance scale is the only
/// size control.
pub fn generate_foliage_tuft(blades: u32, seed: u32) -> (Vec<Vertex>, Vec<u32>) {
    let blades = blades.clamp(1, 32);
    let mut vertices = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    // Cheap deterministic jitter so the blades of one tuft differ from each
    // other; the caller varies `seed` only if it wants a second tuft variant.
    let rand = |n: u32| {
        let mut h = n.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2545_F491);
        h ^= h >> 13;
        (h >> 8) as f32 / 16_777_216.0
    };

    for b in 0..blades {
        // Fan the blades evenly, then jitter so they do not look combed.
        let angle = (b as f32 / blades as f32 + rand(b * 7) * 0.15) * std::f32::consts::TAU;
        let lean = 0.18 + rand(b * 13) * 0.30;
        let height = 0.65 + rand(b * 17) * 0.45;
        let half_w = 0.045 + rand(b * 23) * 0.025;

        let dir = [angle.cos(), angle.sin()];
        // Perpendicular in XZ, so the blade has width across its lean.
        let side = [-dir[1], dir[0]];

        let tip = [dir[0] * lean * height, height, dir[1] * lean * height];
        let base = vertices.len() as u32;

        // Three base corners around the origin, one tip: a tapered spike.
        for k in 0..3 {
            let a = k as f32 / 3.0 * std::f32::consts::TAU;
            // Unit outward direction for this corner, in world XZ.
            let ox = side[0] * a.cos() + dir[0] * a.sin();
            let oz = side[1] * a.cos() + dir[1] * a.sin();
            // Lean the normal outward rather than nearly straight up. With an
            // almost vertical normal every blade catches identical sunlight and
            // the tuft reads as a flat pale smudge; tilting it out gives each
            // face its own shading and the clump some depth.
            let n = [ox, 0.55, oz];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
            vertices.push(Vertex {
                position: [ox * half_w, 0.0, oz * half_w],
                normal: [n[0] / len, n[1] / len, n[2] / len],
                uv: [k as f32 / 3.0, 1.0],
            });
        }
        vertices.push(Vertex {
            position: tip,
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.0],
        });

        // Three side faces, wound counter-clockwise seen from outside so the
        // back-face cull keeps them.
        for k in 0..3u32 {
            let a = base + k;
            let c = base + (k + 1) % 3;
            indices.extend_from_slice(&[a, c, base + 3]);
        }
    }

    (vertices, indices)
}

#[cfg(test)]
mod foliage_tuft_tests {
    #[test]
    fn corners_held_twice_to_the_last_bit_are_held_once() {
        let v = |x: f32, u: f32| super::Vertex { position: [x, 0.0, 0.0], normal: [0.0, 1.0, 0.0], uv: [u, 0.0] };
        // The third corner is the first again; the fourth stands there too but on another UV, a seam.
        let vertices = vec![v(0.0, 0.0), v(1.0, 0.0), v(0.0, 0.0), v(0.0, 0.5)];
        let mut mesh = super::LoadedMesh { vertices: vertices.clone(), indices: vec![2, 1, 3, 0, 1, 2], skin: None };
        super::weld_mesh(&mut mesh);
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, [0, 1, 2, 0, 1, 0]);
        assert_eq!(mesh.vertices[2].uv, [0.5, 0.0]);
        let mut broken = super::LoadedMesh { vertices, indices: vec![9], skin: None };
        super::weld_mesh(&mut broken);
        assert_eq!((broken.vertices.len(), &broken.indices[..]), (4, &[9][..]), "left for the upload to refuse");
    }

    use super::*;

    #[test]
    fn a_tuft_has_one_spike_per_blade() {
        let (v, i) = generate_foliage_tuft(5, 1);
        assert_eq!(v.len(), 5 * 4, "3 base corners + 1 tip per blade");
        assert_eq!(i.len(), 5 * 3 * 3, "3 triangles per blade");
    }

    #[test]
    fn every_index_addresses_a_real_vertex() {
        let (v, i) = generate_foliage_tuft(7, 3);
        assert!(i.iter().all(|&x| (x as usize) < v.len()));
    }

    #[test]
    fn the_tuft_sits_on_the_origin_and_grows_upward() {
        // The scatter places instances at ground height, so a tuft whose base
        // was not at y = 0 would float or sink.
        let (v, _) = generate_foliage_tuft(6, 2);
        let min_y = v.iter().fold(f32::MAX, |m, x| m.min(x.position[1]));
        let max_y = v.iter().fold(f32::MIN, |m, x| m.max(x.position[1]));
        assert!(min_y.abs() < 1e-6, "base at {min_y}");
        assert!((0.6..1.6).contains(&max_y), "height {max_y}");
    }

    #[test]
    fn normals_are_unit_length() {
        let (v, _) = generate_foliage_tuft(6, 2);
        for x in &v {
            let n = x.normal;
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "normal length {len}");
        }
    }

    #[test]
    fn the_blade_count_is_clamped_rather_than_producing_nothing() {
        assert_eq!(generate_foliage_tuft(0, 1).0.len(), 4);
        assert_eq!(generate_foliage_tuft(1000, 1).0.len(), 32 * 4);
    }

    #[test]
    fn the_same_seed_gives_the_same_tuft() {
        assert_eq!(
            generate_foliage_tuft(6, 9).0.len(),
            generate_foliage_tuft(6, 9).0.len()
        );
        let a = generate_foliage_tuft(6, 9).0;
        let b = generate_foliage_tuft(6, 9).0;
        assert!(a.iter().zip(&b).all(|(x, y)| x.position == y.position));
    }
}

#[cfg(test)]
mod normal_scale_tests {
    #[test]
    fn gltf_normal_strength_preserves_zero_fractional_and_default_values() {
        let root =
            std::env::temp_dir().join(format!("somnium-normal-scale-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        image::RgbaImage::from_pixel(1, 1, image::Rgba([128, 128, 255, 255]))
            .save(root.join("normal.png"))
            .unwrap();
        let document = serde_json::json!({
            "asset":{"version":"2.0"},
            "images":[{"uri":"normal.png"}], "textures":[{"source":0}],
            "materials":[
                {"normalTexture":{"index":0,"scale":0.0}},
                {"normalTexture":{"index":0,"scale":0.25}},
                {"normalTexture":{"index":0}}, {}]
        });
        let path = root.join("strength.gltf");
        std::fs::write(&path, document.to_string()).unwrap();
        let loaded = super::load_gltf(&path).unwrap();
        let strengths: Vec<_> = loaded.materials.iter().map(|m| m.normal_scale).collect();
        assert_eq!(&strengths[..4], &[0.0, 0.25, 1.0, 1.0]);
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(root.join("normal.png")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn a_partial_load_decodes_only_the_images_its_parts_read_and_they_match_a_full_load() {
        use std::collections::HashSet;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/foliage/fir_sapling/fir_sapling_2k.gltf");
        let images = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&path).unwrap()).unwrap()["images"]
            .as_array().unwrap().len();
        let full = super::load_gltf(&path).unwrap();
        let material = &full.materials[full.nodes[0].material_index.unwrap()];
        let reads: HashSet<usize> = [material.albedo_map, material.normal_map, material.metallic_roughness_map,
            material.occlusion_map, material.emissive_map].into_iter().flatten().collect();
        assert!(!reads.is_empty() && reads.len() < images, "the fixture has images part 0 does not read");
        let part = super::load_gltf_for(&path, Some(&HashSet::from([0]))).unwrap();
        assert_eq!((part.nodes.len(), part.meshes.len(), part.materials.len()),
                   (full.nodes.len(), full.meshes.len(), full.materials.len()));
        for index in 0..images {
            let (a, b) = (&full.textures[index], &part.textures[index]);
            if reads.contains(&index) {
                assert_eq!((a.width, a.height, &a.data), (b.width, b.height, &b.data), "image {index} as a full load has it");
            } else {
                assert_eq!((b.width, b.height), (1, 1), "image {index} is not read by part 0 and is not decoded");
            }
        }
        let used = full.nodes[0].material_index.unwrap();
        assert_eq!((part.materials[used].alpha_mode, part.materials[used].foliage),
                   (full.materials[used].alpha_mode, full.materials[used].foliage), "the drawn material keeps its cutout");
    }

    #[test]
    fn a_streamed_load_leaves_remembered_images_undecoded_and_they_decode_again_the_same() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/foliage/fir_sapling/fir_sapling_2k.gltf");
        let full = super::load_gltf(&path).unwrap();
        assert!(full.textures.iter().all(|t| t.file.is_some()), "every image of the fixture is a file");
        // Before anything is remembered a streamed load decodes as a load does.
        let first = super::load_gltf_streamed(&path, None).unwrap();
        for (a, b) in full.textures.iter().zip(&first.textures) {
            assert_eq!((a.width, a.height, &a.data), (b.width, b.height, &b.data));
        }
        for texture in &full.textures {
            super::remember_image(texture.file.as_ref().unwrap(), texture.width, texture.height);
        }
        let streamed = super::load_gltf_streamed(&path, None).unwrap();
        assert_eq!(full.textures.len(), streamed.textures.len());
        for (a, b) in full.textures.iter().zip(&streamed.textures) {
            assert_eq!((a.width, a.height), (b.width, b.height));
            assert!(b.data.is_empty(), "a remembered image is not decoded");
            let again = super::decode_image_file(b.file.as_ref().unwrap()).unwrap();
            assert_eq!((again.width, again.height, &again.data), (a.width, a.height, &a.data), "decoded again, the same pixels");
        }
        // The cutout a sidecar mask makes holds without the pixels, and a plain load still decodes.
        for (a, b) in full.materials.iter().zip(&streamed.materials) {
            assert_eq!((a.alpha_mode, a.foliage), (b.alpha_mode, b.foliage), "material {}", a.name);
        }
        assert!(full.materials.iter().any(|m| m.foliage), "the fixture has a masked cutout");
        assert!(super::load_gltf(&path).unwrap().textures.iter().all(|t| !t.data.is_empty()));
    }

    #[test]
    fn a_mask_gone_before_it_applies_leaves_the_image_unremembered() {
        // The lead's second review of 6afcb21 (identity-1): a mask stamped into an image's id but gone when the load
        // attaches it leaves unmasked pixels, so the id must not keep naming the mask (they would be remembered).
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/foliage/fir_sapling/fir_sapling_2k.gltf");
        let mut full = super::load_gltf(&path).unwrap();
        let masked: Vec<usize> = (0..full.textures.len())
            .filter(|&i| full.textures[i].file.as_ref().is_some_and(|file| file.id.1.is_some()))
            .collect();
        assert!(!masked.is_empty(), "the fixture's cutout names its mask");
        let document = gltf::Gltf::open(&path).unwrap().document;
        let empty = std::env::temp_dir().join(format!("somnium-mask-gone-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        super::attach_sidecar_alpha(&document, &empty, &mut full.textures, None);
        let _ = std::fs::remove_dir_all(&empty);
        for i in masked {
            assert!(full.textures[i].file.is_none(), "image {i}: unmasked pixels under the mask's id would be remembered");
        }
    }

    #[test]
    fn loads_share_a_decoded_image_and_each_keeps_its_own_pixels() {
        use super::decoded::shared;
        // Keys no file has, so the other tests' loads (which share too while this runs) never ask for them.
        let key = |name: &str| (std::path::PathBuf::from(name), 1, None);
        let calls = std::cell::Cell::new(0);
        let decode = || {
            calls.set(calls.get() + 1);
            Ok(super::LoadedTexture { data: vec![1, 2, 3, 4], width: 1, height: 1, file: None })
        };
        super::share_decoded_images(usize::MAX);
        let first = shared(key("shared decode a"), decode).unwrap();
        let mut second = shared(key("shared decode a"), decode).unwrap();
        assert_eq!(calls.get(), 1, "asked for twice, decoded once");
        // A load's pixels are its own: a mask written into them does not reach the next load.
        second.data[0] = 9;
        assert_eq!(shared(key("shared decode a"), decode).unwrap().data, first.data);
        // One that does not decode is not kept: each load reports it, and the next try decodes.
        assert_eq!(shared(key("shared decode bad"), || Err("unreadable".to_owned())).err().as_deref(), Some("unreadable"));
        assert_eq!(shared(key("shared decode bad"), decode).unwrap().data, first.data);
        assert_eq!(calls.get(), 2);
        // Past the budget the least recently asked for goes, and is decoded again when next asked for.
        super::share_decoded_images(4);
        shared(key("shared decode b"), decode).unwrap();
        shared(key("shared decode a"), decode).unwrap();
        assert_eq!(calls.get(), 4, "b's arrival dropped a");
        // A real file, shared or not, loads the same pixels.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/foliage/fir_sapling/fir_sapling_2k.gltf");
        super::share_decoded_images(usize::MAX);
        let (once, again) = (super::load_gltf(&path).unwrap(), super::load_gltf(&path).unwrap());
        super::share_decoded_images(0);
        let alone = super::load_gltf(&path).unwrap();
        assert!(alone.textures.iter().any(|t| t.width > 1));
        for ((a, b), c) in alone.textures.iter().zip(&once.textures).zip(&again.textures) {
            assert_eq!((a.width, a.height, &a.data), (b.width, b.height, &b.data));
            assert_eq!((a.width, a.height, &a.data), (c.width, c.height, &c.data));
        }
    }

    #[test]
    fn the_leaf_rule_reads_one_share_or_two_and_is_off_when_unset() {
        assert_eq!(super::parse_leaf_transmission(""), None);
        assert_eq!(super::parse_leaf_transmission("0"), None);
        assert_eq!(super::parse_leaf_transmission("0.5"), Some([0.5, 0.5]));
        assert_eq!(super::parse_leaf_transmission(" 0.5, 0.2 "), Some([0.5, 0.2]));
        assert_eq!(super::parse_leaf_transmission("7,-1"), Some([1.0, 0.0]));
    }

    #[test]
    fn material_extras_carry_weathering_and_detile() {
        let root = std::env::temp_dir().join(format!("somnium-extras-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let document = serde_json::json!({
            "asset":{"version":"2.0"},
            "materials":[
                {"extras":{"somnium_weathering":0.6,"somnium_detile":1}},
                {"extras":{"somnium_weathering":3.0}}, {}]
        });
        let path = root.join("extras.gltf");
        std::fs::write(&path, document.to_string()).unwrap();
        let loaded = super::load_gltf(&path).unwrap();
        let got: Vec<_> = loaded.materials.iter().map(|m| (m.weathering, m.detile)).collect();
        assert_eq!(&got[..3], &[(0.6, true), (1.0, false), (0.0, false)]);
        assert_eq!(loaded.materials[0].wind_bend, 0.0, "no extras, no sway");
        assert_eq!((loaded.materials[0].detail, loaded.materials[0].height_map), ([0; 2], None), "no extras, no detail");
        // Fine detail: its image is the texture's source, its tilings whole numbers up to 2047; a texture that is not there is none.
        image::RgbaImage::new(1, 1).save(root.join("a.png")).unwrap();
        let document = serde_json::json!({
            "asset":{"version":"2.0"}, "images":[{"uri":"a.png"},{"uri":"a.png"}], "textures":[{"source":1}],
            "materials":[{"extras":{"somnium_detail":{"texture":0,"metal":32,"other":9999}}},
                         {"extras":{"somnium_detail":{"texture":7,"metal":32}}}]
        });
        std::fs::write(&path, document.to_string()).unwrap();
        let loaded = super::load_gltf(&path).unwrap();
        assert_eq!(loaded.materials[..2].iter().map(|m| (m.detail, m.height_map)).collect::<Vec<_>>(), [([32, 2047], Some(1)), ([0; 2], None)]);
        std::fs::remove_file(&path).unwrap();
        let document = serde_json::json!({
            "asset":{"version":"2.0"},
            "materials":[{"extras":{"somnium_wind_bend":0.00035,"somnium_wind_flutter":0.02}},
                         {"extras":{"somnium_subsurface":0.7}},
                         {"extras":{"somnium_eye":1}}, {"extras":{"somnium_hair":1,"somnium_hashed_alpha":1,"somnium_no_shadow":1}}]
        });
        std::fs::write(&path, document.to_string()).unwrap();
        let loaded = super::load_gltf(&path).unwrap();
        assert_eq!((loaded.materials[0].wind_bend, loaded.materials[0].wind_flutter), (0.00035, 0.02));
        assert_eq!(loaded.materials[0].subsurface, 0.0, "no extras, no scattering");
        assert_eq!(loaded.materials[1].subsurface, 0.7, "skin");
        assert_eq!(loaded.materials.iter().map(|m| (m.eye, m.hair)).collect::<Vec<_>>(),
            [(false, false), (false, false), (true, false), (false, true)]);
        assert_eq!(loaded.materials.iter().map(|m| (m.hashed_alpha, m.no_shadow)).collect::<Vec<_>>(),
            [(false, false), (false, false), (false, false), (true, true)]);
        assert_eq!(loaded.materials[0].height_depth, 0.0, "no extras, no room");
        std::fs::remove_file(&path).unwrap();
        // A window onto a room carries the room's depth as a negative height depth.
        let document = serde_json::json!({
            "asset":{"version":"2.0"},
            "materials":[{"extras":{"somnium_interior_depth":1.2}}]
        });
        std::fs::write(&path, document.to_string()).unwrap();
        let loaded = super::load_gltf(&path).unwrap();
        assert_eq!(loaded.materials[0].height_depth, -1.2);
        assert!(loaded.materials[0].height_map.is_none());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(test)]
mod height_sidecar_tests {
    use super::*;

    #[test]
    fn a_disp_map_beside_the_colour_map_is_found_with_its_depth_note() {
        let root = std::env::temp_dir().join(format!("somnium-height-sidecar-{}", std::process::id()));
        let dir = root.join("textures");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("brick_disp_1k.png"), b"png").unwrap();
        let (path, depth) = sidecar_height_path(&root, "textures/brick_diff_2k.jpg").expect("found");
        assert!(path.ends_with("brick_disp_1k.png"));
        assert_eq!(depth, DEFAULT_HEIGHT_DEPTH_M, "no note: the default depth");
        std::fs::write(dir.join("brick_disp.json"), br#"{"depth_m": 0.035}"#).unwrap();
        let (_, depth) = sidecar_height_path(&root, "textures/brick_diff_2k.jpg").expect("found");
        assert!((depth - 0.035).abs() < 1e-6, "the note sets the depth");
        assert!(sidecar_height_path(&root, "textures/stone_diff_2k.jpg").is_none(), "no map, no parallax");
        assert!(sidecar_height_path(&root, "textures/brick.png").is_none(), "only _diff colour maps qualify");
        let _ = std::fs::remove_dir_all(root);
    }
}

#[cfg(test)]
mod describe_parts_tests {
    use super::*;

    /// Two parts in walk order, each named with its material and the images it reads; the geometry is never read.
    #[test]
    fn parts_are_named_in_import_order_with_their_material_and_images() {
        let root = std::env::temp_dir().join(format!("somnium-describe-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("bench.gltf");
        let json = r#"{
          "asset": {"version": "2.0"},
          "scene": 0,
          "scenes": [{"nodes": [0]}],
          "nodes": [{"name": "Bench", "mesh": 0, "children": [1]}, {"name": "Cushion", "mesh": 1}],
          "meshes": [
            {"name": "bench_mesh", "primitives": [{"attributes": {"POSITION": 0}, "material": 0}]},
            {"name": "cushion_mesh", "primitives": [{"attributes": {"POSITION": 0}, "material": 1}]}
          ],
          "materials": [
            {"name": "oak", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}, "normalTexture": {"index": 1}},
            {"name": "velvet"}
          ],
          "textures": [{"source": 0}, {"source": 1}],
          "images": [{"uri": "textures/oak_diff.png"}, {"uri": "textures/oak_nor.png"}],
          "buffers": [{"byteLength": 36, "uri": "missing.bin"}],
          "bufferViews": [{"buffer": 0, "byteLength": 36}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                         "min": [0, 0, 0], "max": [1, 1, 1]}]
        }"#;
        std::fs::write(&path, json).unwrap();
        let parts = describe_gltf_parts(&path).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].node, "Bench");
        assert_eq!(parts[0].material, "oak");
        assert_eq!(parts[0].images, vec!["textures/oak_diff.png", "textures/oak_nor.png"]);
        assert_eq!(parts[1].node, "Cushion");
        assert_eq!(parts[1].material, "velvet");
        assert!(parts[1].images.is_empty());
        let _ = std::fs::remove_dir_all(root);
    }
}

#[cfg(test)]
mod broken_file_tests {
    use std::path::Path;

    /// A one-triangle glTF beside its .bin: positions, then u16 indices.
    fn triangle(dir: &Path, name: &str, corners: [[f32; 3]; 3], indices: [u16; 3]) -> std::path::PathBuf {
        let mut bin: Vec<u8> = corners.iter().flatten().flat_map(|c| c.to_le_bytes()).collect();
        bin.extend(indices.iter().flat_map(|i| i.to_le_bytes()));
        bin.extend([0, 0]);
        std::fs::write(dir.join(format!("{name}.bin")), &bin).unwrap();
        let document = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"uri": format!("{name}.bin"), "byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}],
            "meshes": [{"name": "slab", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}], "scene": 0
        });
        let path = dir.join(format!("{name}.gltf"));
        std::fs::write(&path, document.to_string()).unwrap();
        path
    }

    #[test]
    fn a_file_that_names_a_vertex_it_has_not_or_a_corner_that_is_no_number_is_refused() {
        let dir = std::env::temp_dir().join(format!("somnium-broken-gltf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(super::load_gltf(triangle(&dir, "whole", flat, [0, 1, 2])).is_ok());
        assert!(super::gltf_problems(&dir.join("whole.gltf")).is_empty());
        let past = super::load_gltf(triangle(&dir, "past", flat, [0, 1, 5])).err().unwrap();
        assert!(past.contains("index 5 is past its 3 vertices"), "{past}");
        assert_eq!(super::gltf_problems(&dir.join("past.gltf")), vec![past], "the quick check says what the load does");
        let nan = [[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let nan = super::load_gltf(triangle(&dir, "nan", nan, [0, 1, 2])).err().unwrap();
        assert!(nan.contains("vertex 1 is not a number"), "{nan}");
        assert_eq!(super::gltf_problems(&dir.join("nan.gltf")), vec![nan]);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The triangle's .bin rewritten `by` bytes shorter (negative) or longer.
    fn resize_bin(dir: &Path, name: &str, by: isize) {
        let file = dir.join(format!("{name}.bin"));
        let mut bin = std::fs::read(&file).unwrap();
        let length = (bin.len() as isize + by).max(0) as usize;
        bin.resize(length, 0);
        std::fs::write(&file, bin).unwrap();
    }

    #[test]
    fn a_truncated_or_overlong_bin_is_refused_before_anything_is_read() {
        let dir = std::env::temp_dir().join(format!("somnium-bin-sizes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let cut = triangle(&dir, "cut", flat, [0, 1, 2]);
        resize_bin(&dir, "cut", -8);
        let why = super::load_gltf(&cut).err().expect("a truncated .bin is refused");
        assert!(why.contains("declares 44 bytes") && why.contains("has 36") && why.contains("different writes"), "{why}");
        assert_eq!(super::gltf_problems(&cut).len(), 1, "the quick check refuses it too");
        let long = triangle(&dir, "long", flat, [0, 1, 2]);
        resize_bin(&dir, "long", 16);
        assert!(super::load_gltf(&long).err().unwrap().contains("has 60"));
        let padded = triangle(&dir, "padded", flat, [0, 1, 2]);
        resize_bin(&dir, "padded", 0);
        assert!(super::load_gltf(&padded).is_ok(), "an exact .bin loads");
        // Refused once a run: one log line and one toast per file, however often it is asked for. (The only test that
        // takes the list: the others look.)
        assert!(super::load_gltf(&cut).is_err());
        assert_eq!(super::refused_state(&cut), (true, 1));
        let taken = super::take_refused();
        assert_eq!(taken.iter().filter(|(p, _)| *p == cut).count(), 1, "{taken:?}");
        assert_eq!(super::refused_state(&cut), (true, 0), "taken, and still known: no second line");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_accessor_past_its_view_and_an_image_that_will_not_decode_are_refused() {
        let dir = std::env::temp_dir().join(format!("somnium-accessors-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        // Four corners claimed in a view of three: the reader would run past it.
        let path = triangle(&dir, "four", flat, [0, 1, 2]);
        let text = std::fs::read_to_string(&path).unwrap().replacen("\"count\":3", "\"count\":4", 1);
        std::fs::write(&path, text).unwrap();
        let why = super::load_gltf(&path).err().expect("refused");
        assert!(why.contains("accessor 0 reads to byte 48, past its buffer view's 36 bytes"), "{why}");
        // A texture that is not a picture.
        std::fs::write(dir.join("noise.png"), b"not a png at all").unwrap();
        let path = triangle(&dir, "noisy", flat, [0, 1, 2]);
        let mut document: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        document["images"] = serde_json::json!([{"uri": "noise.png"}]);
        std::fs::write(&path, document.to_string()).unwrap();
        let why = super::load_gltf(&path).err().expect("refused");
        assert!(why.contains("image 0"), "{why}");
        assert!(!super::in_guarded_load(), "the guard is off outside a load");
        // A missing model is its caller's to report: refused, but no toast.
        let missing = dir.join("never_written.gltf");
        assert!(super::load_gltf(&missing).is_err());
        assert_eq!(super::refused_state(&missing), (false, 0));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_model_file_that_will_not_load_says_why() {
        let dir = std::env::temp_dir().join(format!("somnium-gltf-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let gltf = |name: &str, length: u32, images: &str| {
            let text = format!(
                r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"uri":"{name}.bin","byteLength":{length}}}],"images":[{images}]}}"#
            );
            std::fs::write(dir.join(format!("{name}.gltf")), text).unwrap();
            dir.join(format!("{name}.gltf"))
        };
        std::fs::write(dir.join("whole.bin"), [0u8; 64]).unwrap();
        std::fs::write(dir.join("short.bin"), [0u8; 40]).unwrap();
        std::fs::write(dir.join("long.bin"), [0u8; 80]).unwrap();
        std::fs::write(dir.join("padded.bin"), [0u8; 64]).unwrap();
        std::fs::write(dir.join("bark.png"), [0u8; 4]).unwrap();
        assert!(super::gltf_file_problems(&gltf("padded", 62, "")).is_empty(), "padded to four bytes, as the importer allows");
        assert!(super::gltf_file_problems(&gltf("whole", 64, r#"{"uri":"bark.png"}"#)).is_empty());
        assert!(super::gltf_file_problems(&gltf("short", 64, ""))[0].contains("the importer refuses it"));
        assert!(super::gltf_file_problems(&gltf("long", 64, ""))[0].contains("written apart"));
        assert!(super::gltf_file_problems(&gltf("lost", 64, ""))[0].contains("lost.bin is missing"));
        let unseen = super::gltf_file_problems(&gltf("whole", 64, r#"{"uri":"leaf.png"},{"uri":"data:image/png;base64,AA"}"#));
        assert_eq!(unseen, vec!["missing texture: leaf.png".to_owned()]);
        assert_eq!(super::gltf_file_problems(&dir.join("nothing.gltf")), vec!["the file is missing".to_owned()]);
        let mut glb = b"glTF".to_vec();
        glb.extend(2u32.to_le_bytes());
        glb.extend(999u32.to_le_bytes());
        std::fs::write(dir.join("cut.glb"), &glb).unwrap();
        assert!(super::gltf_file_problems(&dir.join("cut.glb"))[0].contains("declares 999 bytes and has 12"));
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod open_edge_tests {
    use std::path::{Path, PathBuf};

    use super::OpenPiece;

    /// An 18 cm strip with no underside, as a roof's verge band hangs past its gable wall.
    const STRIP: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.18], [0.0, 0.0, 0.18]];
    const QUAD: [u32; 6] = [0, 1, 2, 2, 3, 0];

    /// One node of a test glTF: its name, its triangles (into the file's one corner list), its material, where it stands.
    struct Part<'a> {
        node: &'a str,
        indices: &'a [u32],
        material: Option<usize>,
        at: [f32; 3],
    }

    /// A glTF beside its .bin: `corners` once, then one mesh and one node for each part, with `materials`.
    fn model(dir: &Path, name: &str, corners: &[[f32; 3]], parts: &[Part], materials: serde_json::Value) -> PathBuf {
        let mut bin: Vec<u8> = corners.iter().flatten().flat_map(|c| c.to_le_bytes()).collect();
        let lo: [f32; 3] = std::array::from_fn(|k| corners.iter().map(|c| c[k]).fold(f32::MAX, f32::min));
        let hi: [f32; 3] = std::array::from_fn(|k| corners.iter().map(|c| c[k]).fold(f32::MIN, f32::max));
        let mut views = vec![serde_json::json!({"buffer": 0, "byteOffset": 0, "byteLength": bin.len()})];
        let mut accessors = vec![serde_json::json!(
            {"bufferView": 0, "componentType": 5126, "count": corners.len(), "type": "VEC3", "min": lo, "max": hi})];
        let (mut meshes, mut nodes) = (Vec::new(), Vec::new());
        for (k, part) in parts.iter().enumerate() {
            views.push(serde_json::json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": part.indices.len() * 4}));
            bin.extend(part.indices.iter().flat_map(|i| i.to_le_bytes()));
            accessors.push(serde_json::json!(
                {"bufferView": k + 1, "componentType": 5125, "count": part.indices.len(), "type": "SCALAR"}));
            let mut primitive = serde_json::json!({"attributes": {"POSITION": 0}, "indices": k + 1});
            if let Some(material) = part.material {
                primitive["material"] = material.into();
            }
            meshes.push(serde_json::json!({"name": "mesh", "primitives": [primitive]}));
            nodes.push(serde_json::json!({"name": part.node, "mesh": k, "translation": part.at}));
        }
        std::fs::write(dir.join(format!("{name}.bin")), &bin).unwrap();
        let mut document = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"uri": format!("{name}.bin"), "byteLength": bin.len()}],
            "bufferViews": views, "accessors": accessors, "meshes": meshes, "nodes": nodes,
            "scenes": [{"nodes": (0..parts.len()).collect::<Vec<_>>()}], "scene": 0
        });
        if materials.as_array().is_some_and(|m| !m.is_empty()) {
            document["materials"] = materials;
        }
        let path = dir.join(format!("{name}.gltf"));
        std::fs::write(&path, document.to_string()).unwrap();
        path
    }

    /// A glTF of one node, called `node`, taking the first of `materials` when there is one.
    fn piece(dir: &Path, name: &str, node: &str, corners: &[[f32; 3]], indices: &[u32], materials: serde_json::Value) -> PathBuf {
        let material = materials.as_array().is_some_and(|m| !m.is_empty()).then_some(0);
        model(dir, name, corners, &[Part { node, indices, material, at: [0.0; 3] }], materials)
    }

    #[test]
    fn a_closed_box_has_no_open_edges_and_a_strip_or_a_box_with_a_face_missing_has() {
        let (vertices, indices) = super::generate_cube(1.0);
        let corners: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
        assert_eq!(super::open_edges(&corners, &indices), 0, "each corner repeats once a face, and is welded");
        assert_eq!(super::open_edges(&corners, &indices[..30]), 4, "a face missing leaves its four edges open");
        assert_eq!(super::open_edges(&STRIP, &QUAD), 4, "a strip with no underside is open all round");
        let split = [STRIP[0], STRIP[1], STRIP[2], [1.000_04, 0.0, 0.18], STRIP[3], [0.0, 0.000_03, 0.0]];
        assert_eq!(super::open_edges(&split, &[0, 1, 2, 3, 4, 5]), 4, "corners a tenth of a millimetre apart are one");
        assert_eq!(super::open_edges(&STRIP, &[0, 1, 2, 0, 0, 3, 2, 3, 9]), 3, "a flat triangle and a lost vertex are skipped");
    }

    #[test]
    fn a_one_sided_piece_with_open_edges_is_named_and_still_loads_and_a_two_sided_or_closed_one_is_not() {
        let dir = std::env::temp_dir().join(format!("somnium-open-edges-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let eave = piece(&dir, "eave", "roof_eave", &STRIP, &QUAD, serde_json::json!([]));
        let named = OpenPiece { name: "roof_eave".into(), material: "(default material)".into(), open_edges: 4, triangles: 2 };
        assert_eq!(super::open_edge_pieces(&eave).unwrap(), vec![named]);
        assert!(super::load_gltf(&eave).is_ok(), "a warning only: the piece loads as before");
        assert!(!super::open_edges_first_look(&eave), "the importer looked at it once this run, and warns no more");

        let tiles = piece(&dir, "tiles", "roof_eave", &STRIP, &QUAD, serde_json::json!([{"name": "tiles", "doubleSided": true}]));
        assert!(super::open_edge_pieces(&tiles).unwrap().is_empty(), "drawn on both sides, the strip shows no sky");
        let glass = piece(&dir, "glass", "pane", &STRIP, &QUAD, serde_json::json!([{"name": "glass", "alphaMode": "BLEND"}]));
        assert!(super::open_edge_pieces(&glass).unwrap().is_empty(), "a blended pane is seen through anyway");
        let far = r#"[{"name": "far", "extras": {"somnium_far_ground": 1}}]"#;
        let far = piece(&dir, "far", "tile", &STRIP, &QUAD, serde_json::from_str(far).unwrap());
        assert!(super::open_edge_pieces(&far).unwrap().is_empty(), "far ground is a sheet by design");

        let (vertices, indices) = super::generate_cube(1.0);
        let corners: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
        let stone = || serde_json::json!([{"name": "stone"}]);
        let block = piece(&dir, "block", "wall_block", &corners, &indices, stone());
        assert!(super::open_edge_pieces(&block).unwrap().is_empty(), "a closed one-sided box is right");
        let shell = piece(&dir, "shell", "wall_shell", &corners, &indices[..30], stone());
        let shell = super::open_edge_pieces(&shell).unwrap();
        assert_eq!((shell[0].name.as_str(), shell[0].material.as_str(), shell[0].open_edges), ("wall_shell", "stone", 4));
        assert!(super::open_edges_first_look(&block) && !super::open_edges_first_look(&block), "once a file a run");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_seam_between_two_materials_or_two_nodes_is_closed_and_a_hole_is_named_on_the_piece_round_it() {
        let dir = std::env::temp_dir().join(format!("somnium-open-seams-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (vertices, indices) = super::generate_cube(1.0);
        let corners: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
        let materials = || serde_json::json!([{"name": "stone"}, {"name": "plaster"}]);
        // Front, back, top and bottom in stone, the two sides in plaster: one node a material, as the generators write.
        let wall = |node, indices, material| Part { node, indices, material: Some(material), at: [0.0; 3] };
        let house = model(&dir, "house", &corners, &[wall("plinth", &indices[..24], 0), wall("render", &indices[24..], 1)], materials());
        assert!(super::open_edge_pieces(&house).unwrap().is_empty(), "where plaster meets stone the box is closed");
        let holed = model(&dir, "holed", &corners, &[wall("plinth", &indices[..24], 0), wall("render", &indices[24..30], 1)], materials());
        let holed = super::open_edge_pieces(&holed).unwrap();
        assert_eq!(holed.len(), 1, "the left side is gone: its four edges are open on the stone round it, {holed:?}");
        assert_eq!((holed[0].name.as_str(), holed[0].material.as_str(), holed[0].open_edges, holed[0].triangles), ("plinth", "stone", 4, 8));

        // Two strips, the second node a metre along: they share one edge, so each is open on three.
        let strip = |node, x| Part { node, indices: &QUAD, material: None, at: [x, 0.0, 0.0] };
        let eaves = model(&dir, "eaves", &STRIP, &[strip("eave_a", 0.0), strip("eave_b", 1.0)], serde_json::json!([]));
        let open: Vec<(String, usize)> = super::open_edge_pieces(&eaves).unwrap().into_iter().map(|p| (p.name, p.open_edges)).collect();
        assert_eq!(open, vec![("eave_a".into(), 3), ("eave_b".into(), 3)], "nodes are welded where they stand");
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[cfg(test)]
mod ground_blend_cap_tests {
    use super::*;

    #[test]
    fn a_small_piece_keeps_a_quarter_of_its_height_and_a_wall_keeps_its_own() {
        assert!((capped_ground_blend(0.3, 0.4) - 0.1).abs() < 1e-6, "a stone 0.4 m tall blends over 0.1 m");
        assert_eq!(capped_ground_blend(0.3, 8.0), 0.3, "a house keeps its wall's band");
        assert_eq!(capped_ground_blend(-1.0, 0.4), -1.0, "never blends stays never");
        assert_eq!(capped_ground_blend(0.0, 0.4), 0.0);
        assert_eq!(capped_ground_blend(0.3, 0.0), 0.3, "an unknown height changes nothing");
    }

    #[test]
    fn a_models_height_is_measured_through_its_nodes() {
        let mut scene = LoadedScene::default();
        let at = |y: f32| Vertex { position: [0.0, y, 0.0], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0] };
        scene.meshes.push(LoadedMesh { vertices: vec![at(0.1), at(0.3)], indices: Vec::new(), skin: None });
        assert_eq!(model_height(&scene), 0.0, "no node draws it yet");
        scene.nodes.push(SceneNode {
            name: "stone".to_string(),
            mesh_index: Some(0),
            material_index: None,
            transform: Mat4::from_scale(Vec3::splat(2.0)),
        });
        assert!((model_height(&scene) - 0.4).abs() < 1e-6, "0.2 m of mesh under a node scaled by two");
    }
}
