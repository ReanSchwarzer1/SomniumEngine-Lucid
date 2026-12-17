//! The tree renderer's app side (`somnium_renderer::pass::tree`; Sunscar, 3 Dec 2026): which palette kinds have a
//! cooked tree hierarchy (`<project>/assets/foliage.hier.json`) and their sidecars read as
//! [`TreeVariant`]s. Off unless `SOMNIUM_TREE_HIER=1`.

use somnium_renderer::pass::tree::{TreeGroup, TreePiece, TreeRange, TreeVariant};

/// Whether `SOMNIUM_TREE_HIER=1` is set.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_TREE_HIER").as_deref() == Ok("1"));
    *ON
}

/// One kind's cooked hierarchy: its glTF and sidecar (resolved paths) and its variant in them.
#[derive(Clone, Debug)]
pub(crate) struct HierKind {
    pub gltf: std::path::PathBuf,
    pub sidecar: std::path::PathBuf,
    pub variant: usize,
}

/// `foliage.hier.json` by kind (the palette entry's `kind`). Empty when there is none or it does not read.
pub(crate) fn load(project_root: Option<&std::path::Path>) -> std::collections::BTreeMap<u16, HierKind> {
    let mut out = std::collections::BTreeMap::new();
    let Some(root) = project_root else { return out };
    let path = root.join("assets").join("foliage.hier.json");
    let Ok(bytes) = std::fs::read(&path) else {
        tracing::info!(path = %path.display(), "No tree hierarchies: the tree renderer draws no kind");
        return out;
    };
    let mut read = || -> Result<(), String> {
        let project = crate::authoring::project::ProjectPaths::open(root)?;
        let doc: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        for (key, kind) in doc["kinds"].as_object().ok_or("no \"kinds\"")? {
            let id: u16 = key.parse().map_err(|_| format!("kind {key} is not a number"))?;
            let file = |field: &str| -> Result<std::path::PathBuf, String> {
                project.resolve(std::path::Path::new(kind[field].as_str().ok_or(format!("kind {key}: no {field}"))?))
            };
            let variant = kind["variant"].as_u64().ok_or(format!("kind {key}: no variant"))? as usize;
            out.insert(id, HierKind { gltf: file("gltf")?, sidecar: file("sidecar")?, variant });
        }
        Ok(())
    };
    if let Err(error) = read() {
        tracing::warn!(%error, path = %path.display(), "Tree hierarchies did not read: the tree renderer draws no kind");
        out.clear();
    }
    out
}

/// `SOMNIUM_TREE_VOXEL_PX` (4 Dec 2026): the voxel levels' own threshold in pixels, as a scale on their errors;
/// the mesh levels keep `SOMNIUM_TREE_PX`. A voxel level's error is its voxel's side, so at the meshes' 3 px and
/// more its blocks show (seen 4 Dec 04:13 at 4.5 px: pale blocky shrubs 60 to 120 m out). Unset: 1, no change.
fn voxel_scale() -> f32 {
    let px = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<f32>().ok()).filter(|&v| v > 0.0);
    let tree = px("SOMNIUM_TREE_PX").unwrap_or(3.0);
    tree / px("SOMNIUM_TREE_VOXEL_PX").unwrap_or(tree)
}

/// Variant `variant` of a cooked sidecar as the renderer takes it. `parts[i]` is the glTF's primitive `i` as
/// uploaded: `(material_id, vertex_offset, index_offset)`. `None` when the sidecar does not hold it whole.
pub(crate) fn tree_variant(sidecar: &serde_json::Value, variant: usize, parts: &[(u32, u32, u32)]) -> Option<TreeVariant> {
    let v = sidecar["variants"].get(variant)?;
    let primitives: Vec<usize> =
        v["primitives"].as_array()?.iter().map(|p| p.as_u64().map(|p| p as usize)).collect::<Option<_>>()?;
    let floats = |value: &serde_json::Value| -> Option<Vec<f32>> {
        value.as_array()?.iter().map(|f| f.as_f64().map(|f| f as f32)).collect()
    };
    let sphere = |value: &serde_json::Value| -> Option<[f32; 4]> { floats(value)?.try_into().ok() };
    // A range is `[p, first_index, index_count]`, `p` into the variant's own primitives.
    let ranges = |value: &serde_json::Value| -> Option<Vec<TreeRange>> {
        value
            .as_array()?
            .iter()
            .map(|r| {
                let r: Vec<u32> = r.as_array()?.iter().map(|n| n.as_u64()?.try_into().ok()).collect::<Option<_>>()?;
                let [p, first, index_count]: [u32; 3] = r.try_into().ok()?;
                let &(material_id, vertex_offset, index_offset) = parts.get(*primitives.get(p as usize)?)?;
                Some(TreeRange { material_id, vertex_offset, index_offset: index_offset + first, index_count })
            })
            .collect()
    };
    let pieces = |rs: Vec<TreeRange>, aabb: &serde_json::Value| -> Option<Vec<TreePiece>> {
        let b = floats(aabb)?;
        let min: [f32; 3] = b.get(0..3)?.try_into().ok()?;
        let max: [f32; 3] = b.get(3..6)?.try_into().ok()?;
        Some(rs.into_iter().map(|range| TreePiece { min, max, range }).collect())
    };
    let levels: Vec<(f32, Vec<TreeRange>)> = v["levels"]
        .as_array()?
        .iter()
        .map(|l| {
            let scale = if l["kind"] == "voxel" { voxel_scale() } else { 1.0 };
            Some((l["error"].as_f64()? as f32 * scale, ranges(&l["ranges"])?))
        })
        .collect::<Option<_>>()?;
    let groups = v["groups"]
        .as_array()?
        .iter()
        .map(|g| {
            let mut l0 = Vec::new();
            for piece in g["pieces"].as_array()? {
                l0.extend(pieces(ranges(&piece["ranges"])?, &piece["aabb"])?);
            }
            Some(TreeGroup {
                sphere: sphere(&g["sphere"])?,
                error: g["error"].as_f64()? as f32,
                l1: pieces(ranges(&g["l1"])?, &g["aabb"])?,
                l0,
            })
        })
        .collect::<Option<_>>()?;
    Some(TreeVariant {
        sphere: sphere(&v["sphere"])?,
        levels,
        l1_last: v["levels"].as_array()?.last().is_some_and(|l| l["kind"] == "l1"),
        groups,
        patch: false,
        impostor: false,
    })
}

/// One forest patch of `<project>/assets/foliage.patches.json` (`patch_hier.py`, 4 Dec 2026): a voxel model for
/// every tree of a square of land.
#[derive(Clone, Debug)]
pub(crate) struct HierPatch {
    pub hier: HierKind,
    /// Where its model stands, its square (`somnium_renderer::pass::tree::PATCH_SQUARE`), the trees it was cooked from.
    pub at: [f32; 3],
    pub key: (i32, i32),
    pub trees: u32,
}

/// `foliage.patches.json` by index, when `SOMNIUM_TREE_PATCH` asks for forest patches. None when it does not, or
/// the file does not read.
pub(crate) fn load_patches(project_root: Option<&std::path::Path>) -> Vec<(u32, HierPatch)> {
    use somnium_renderer::pass::tree::{patch_scale, PATCH_SQUARE};
    let Some(root) = project_root.filter(|_| patch_scale() > 0.0) else { return Vec::new() };
    let path = root.join("assets").join("foliage.patches.json");
    let read = || -> Result<Vec<(u32, HierPatch)>, String> {
        let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
        let project = crate::authoring::project::ProjectPaths::open(root)?;
        let doc: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if doc["square"].as_f64() != Some(f64::from(PATCH_SQUARE)) {
            return Err(format!("cooked to another square than {PATCH_SQUARE} m"));
        }
        let mut out = Vec::new();
        for (i, p) in doc["patches"].as_array().ok_or("no \"patches\"")?.iter().enumerate() {
            let file = |field: &str| -> Result<std::path::PathBuf, String> {
                project.resolve(std::path::Path::new(p[field].as_str().ok_or(format!("patch {i}: no {field}"))?))
            };
            let n = |v: &serde_json::Value| v.as_f64().ok_or(format!("patch {i}: a number did not read"));
            let hier = HierKind { gltf: file("gltf")?, sidecar: file("sidecar")?, variant: n(&p["variant"])? as usize };
            let at = [n(&p["at"][0])? as f32, n(&p["at"][1])? as f32, n(&p["at"][2])? as f32];
            let key = (n(&p["key"][0])? as i32, n(&p["key"][1])? as i32);
            out.push((i as u32, HierPatch { hier, at, key, trees: n(&p["trees"])? as u32 }));
        }
        Ok(out)
    };
    match read() {
        Ok(patches) => {
            tracing::info!(count = patches.len(), path = %path.display(), "Forest patches read");
            patches
        }
        Err(error) => {
            tracing::warn!(%error, path = %path.display(), "Forest patches did not read: every tree draws itself");
            Vec::new()
        }
    }
}

/// Variant `variant` of a cooked patch sidecar ([`tree_variant`], marked a forest patch).
pub(crate) fn patch_variant(sidecar: &serde_json::Value, variant: usize, parts: &[(u32, u32, u32)]) -> Option<TreeVariant> {
    tree_variant(sidecar, variant, parts).map(|v| TreeVariant { patch: true, ..v })
}

/// `SOMNIUM_TREE_DUMP=<file>`: every tree cell set is appended to the file (kind u32, count u32, then 16 f32 a
/// tree, column by column, little endian). `patch_hier.py` cooks the forest patches from it: the world scatters
/// its trees at run time, so no file on disk holds where they stand.
// ponytail: a dump of what one run loaded, cooked offline. Patches for a whole world want the cook to run the
// scatter itself (ground_cover.rs), or the engine to bake a patch as its cells settle.
pub(crate) fn dump_cell(kind: u16, placements: &[glam::Mat4]) {
    static FILE: std::sync::LazyLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::LazyLock::new(|| {
        std::env::var_os("SOMNIUM_TREE_DUMP").and_then(|path| std::fs::File::create(path).ok()).map(std::sync::Mutex::new)
    });
    let Some(Ok(mut file)) = FILE.as_ref().map(|f| f.lock()) else { return };
    let mut bytes = Vec::with_capacity(8 + placements.len() * 64);
    bytes.extend(u32::from(kind).to_le_bytes());
    bytes.extend((placements.len() as u32).to_le_bytes());
    for m in placements {
        for f in m.to_cols_array() {
            bytes.extend(f.to_le_bytes());
        }
    }
    if let Err(error) = std::io::Write::write_all(&mut *file, &bytes) {
        tracing::warn!(%error, "SOMNIUM_TREE_DUMP: a tree cell was not written");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sidecar_variant_becomes_ranges_into_its_own_primitives() {
        let sidecar = serde_json::json!({"version": 1, "variants": [
            {"index": 0, "primitives": [0], "sphere": [0, 0, 0, 1], "aabb": [0, 0, 0, 1, 1, 1], "levels": [], "groups": []},
            {"index": 1, "primitives": [3, 4, 5], "sphere": [0, 5, 0, 6], "aabb": [-5, 0, -5, 5, 10, 5],
             "levels": [
                {"kind": "voxel", "n": 4, "error": 3.5, "ranges": [[2, 100, 204]]},
                {"kind": "l1", "error": 0.25, "ranges": [[0, 30, 1638], [1, 60, 172]]}],
             "groups": [{"sphere": [1, 2, 3, 4], "aabb": [0, 1, 2, 3, 4, 5], "error": 0.25,
                "l1": [[0, 30, 126], [1, 60, 234]],
                "pieces": [{"sphere": [0, 0, 0, 1], "aabb": [6, 7, 8, 9, 10, 11], "ranges": [[0, 0, 534]]},
                           {"sphere": [0, 0, 0, 1], "aabb": [1, 1, 1, 2, 2, 2], "ranges": [[1, 0, 1062]]}]}]}]});
        // Primitive i: material 10 + i, vertices from 1000 i, indices from 100,000 i.
        let parts: Vec<(u32, u32, u32)> = (0..6).map(|i| (10 + i, 1000 * i, 100_000 * i)).collect();
        let v = tree_variant(&sidecar, 1, &parts).unwrap();
        let range = |p: u32, first: u32, count: u32| TreeRange {
            material_id: 10 + p,
            vertex_offset: 1000 * p,
            index_offset: 100_000 * p + first,
            index_count: count,
        };
        assert_eq!(v.sphere, [0.0, 5.0, 0.0, 6.0]);
        assert!(v.l1_last);
        assert_eq!(v.levels, vec![(3.5, vec![range(5, 100, 204)]), (0.25, vec![range(3, 30, 1638), range(4, 60, 172)])]);
        let g = &v.groups[0];
        assert_eq!((g.sphere, g.error), ([1.0, 2.0, 3.0, 4.0], 0.25));
        let piece = |min: [f32; 3], max: [f32; 3], range| TreePiece { min, max, range };
        let group_box = ([0.0, 1.0, 2.0], [3.0, 4.0, 5.0]);
        assert_eq!(g.l1, [piece(group_box.0, group_box.1, range(3, 30, 126)), piece(group_box.0, group_box.1, range(4, 60, 234))]);
        assert_eq!(g.l0, [piece([6.0, 7.0, 8.0], [9.0, 10.0, 11.0], range(3, 0, 534)), piece([1.0; 3], [2.0; 3], range(4, 0, 1062))]);
        // A range past the variant's primitives, or a primitive not uploaded: not the variant at all.
        assert!(tree_variant(&sidecar, 1, &parts[..5]).is_none());
        assert!(tree_variant(&sidecar, 2, &parts).is_none());
        assert!(!tree_variant(&sidecar, 0, &parts).unwrap().l1_last, "no levels: the last is not the far mesh");
    }
}
