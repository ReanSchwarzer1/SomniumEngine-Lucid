//! Where the editor left each scene: the camera, its speed and the nine bookmarks.
//!
//! One small JSON file beside the editor preferences (`editor_sessions.json` next to `editor.toml`), keyed by the
//! scene's absolute path, newest first, at most [`KEEP`] scenes. The editor writes a scene's entry when the scene is
//! left for another, saved, or the editor closes, and reads it when the scene opens.
//!
//! A file that cannot be read is treated as empty and left where it is, so a hand-edited or half-understood file is
//! not destroyed by the editor merely opening; the next save writes a fresh one.
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// How many scenes the file keeps.
const KEEP: usize = 50;

/// How many bookmark slots a scene has.
pub(crate) const SLOTS: usize = 9;

/// A camera pose: position, yaw and pitch in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Pose {
    pub position: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
}

/// What is remembered for one scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SceneSession {
    /// The scene file's absolute path.
    pub scene: String,
    /// Where the camera was.
    pub camera: Pose,
    /// The camera speed, as the toolbar slider's 0..1 position.
    pub speed: f32,
    /// Bookmarks 1..=9; slots with nothing set are `None`.
    #[serde(default)]
    pub bookmarks: Vec<Option<Pose>>,
}

impl SceneSession {
    /// The nine bookmark slots, however many the file held.
    pub fn bookmark_slots(&self) -> [Option<Pose>; SLOTS] {
        let mut slots = [None; SLOTS];
        for (slot, saved) in slots.iter_mut().zip(&self.bookmarks) {
            *slot = *saved;
        }
        slots
    }
}

#[derive(Serialize, Deserialize)]
struct SessionFile {
    version: u32,
    scenes: Vec<SceneSession>,
}

/// The file for this user.
pub(crate) fn store_path() -> PathBuf {
    crate::settings::default_global_path().with_file_name("editor_sessions.json")
}

/// A scene's key: its absolute path, as text.
pub(crate) fn scene_key(path: &Path) -> String {
    std::fs::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

/// Every scene, newest first. No file, or a file that cannot be read, is an empty list; the file is not touched.
fn load(file: &Path) -> Vec<SceneSession> {
    let Ok(bytes) = std::fs::read(file) else {
        return Vec::new();
    };
    match serde_json::from_slice::<SessionFile>(&bytes) {
        Ok(list) => list.scenes,
        Err(error) => {
            tracing::warn!(%error, file = %file.display(), "The editor sessions file could not be read and is ignored");
            Vec::new()
        }
    }
}

/// What was left for `scene`, if anything.
pub(crate) fn find(file: &Path, scene: &str) -> Option<SceneSession> {
    load(file).into_iter().find(|session| session.scene == scene)
}

/// Put this scene first, replacing its older entry, and keep the newest [`KEEP`]. Written beside the file and
/// renamed over it, so a crash part-way never leaves half a file.
pub(crate) fn record(file: &Path, session: SceneSession) -> Result<(), String> {
    let mut scenes = load(file);
    scenes.retain(|existing| existing.scene != session.scene);
    scenes.insert(0, session);
    scenes.truncate(KEEP);
    if let Some(folder) = file.parent() {
        std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    }
    let text = serde_json::to_string_pretty(&SessionFile { version: 1, scenes }).map_err(|e| e.to_string())?;
    let partial = file.with_extension("json.partial");
    std::fs::write(&partial, text).map_err(|e| e.to_string())?;
    std::fs::rename(&partial, file).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh scratch folder for one test.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("somnium-sessions-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pose(x: f32) -> Pose {
        Pose { position: [x, 2.0, -3.0], yaw: 45.0, pitch: -10.0 }
    }

    fn session(scene: &str, x: f32) -> SceneSession {
        let mut bookmarks = vec![None; SLOTS];
        bookmarks[2] = Some(pose(x + 1.0));
        SceneSession { scene: scene.into(), camera: pose(x), speed: 0.25, bookmarks }
    }

    #[test]
    fn a_scene_round_trips_with_its_camera_speed_and_bookmarks() {
        let file = scratch("round").join("editor_sessions.json");
        record(&file, session("a.somnium", 5.0)).unwrap();
        let back = find(&file, "a.somnium").unwrap();
        assert_eq!(back, session("a.somnium", 5.0));
        let slots = back.bookmark_slots();
        assert_eq!(slots[2], Some(pose(6.0)));
        assert!(slots[0].is_none());
    }

    #[test]
    fn an_unknown_scene_gives_none() {
        let file = scratch("unknown").join("editor_sessions.json");
        assert!(find(&file, "a.somnium").is_none());
        record(&file, session("a.somnium", 1.0)).unwrap();
        assert!(find(&file, "b.somnium").is_none());
    }

    #[test]
    fn a_scene_recorded_again_replaces_its_entry_and_moves_first() {
        let file = scratch("again").join("editor_sessions.json");
        record(&file, session("a.somnium", 1.0)).unwrap();
        record(&file, session("b.somnium", 2.0)).unwrap();
        record(&file, session("a.somnium", 3.0)).unwrap();
        let scenes = load(&file);
        assert_eq!(scenes.len(), 2);
        assert_eq!(scenes[0].scene, "a.somnium");
        assert_eq!(scenes[0].camera, pose(3.0));
    }

    #[test]
    fn only_the_newest_fifty_scenes_are_kept() {
        let file = scratch("cap").join("editor_sessions.json");
        for n in 0..(KEEP + 5) {
            record(&file, session(&format!("scene{n}.somnium"), n as f32)).unwrap();
        }
        let scenes = load(&file);
        assert_eq!(scenes.len(), KEEP);
        assert_eq!(scenes[0].scene, format!("scene{}.somnium", KEEP + 4));
        assert!(find(&file, "scene0.somnium").is_none());
        assert!(find(&file, "scene5.somnium").is_some());
    }

    #[test]
    fn a_corrupt_file_is_ignored_and_not_overwritten_until_the_next_save() {
        let dir = scratch("corrupt");
        let file = dir.join("editor_sessions.json");
        std::fs::write(&file, b"{ not json").unwrap();
        assert!(find(&file, "a.somnium").is_none());
        assert_eq!(std::fs::read(&file).unwrap(), b"{ not json");
        record(&file, session("a.somnium", 1.0)).unwrap();
        assert!(find(&file, "a.somnium").is_some());
    }

    #[test]
    fn a_short_bookmark_list_still_fills_nine_slots() {
        let mut short = session("a.somnium", 1.0);
        short.bookmarks.truncate(1);
        assert_eq!(short.bookmark_slots(), [None; SLOTS]);
    }
}
