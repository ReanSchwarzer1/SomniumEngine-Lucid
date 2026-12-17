# editor-ux/dec17b: what it holds, and known bugs

Pushed on 17 Dec 2026 by editor-ux2 for a later Edit build. It is not in Play or Edit: e85 has e84's editor code.

The branch sits on `editor-ux/dec17` (3576123, which is in e84):

- 5c6289c: a scene reopens with the camera where it was left, with its speed and its bookmarks (`editor_sessions.json` beside editor.toml).
- 6cd1e04: Alt+drag on a gizmo handle drags out a copy and leaves the original. It is one undo step, "Copy by Dragging".
- 8e3d2f2: every menu row shows its help on hover. A row that cannot run takes no click and shows its reason.
- 5f878f6: the e84 review's #0 and #1:
  - a model of more than 16 parts glows on every part;
  - an imported model is undone and redone by its root's persistent id.
- 6f5be3f: the e84 review's #2 and #3:
  - a model from outside Content gets its own folder in Imported;
  - the reuse check looks past a gap in the numbered copies.
- 89716b8: a greyed row's label greys too, and the restored camera speed is no longer overwritten at start.

At 89716b8 the lib tests pass: somnium_core 653, somnium_ui 898, somnium_asset 87. The gym run at 14:54 used the build of 8e3d2f2 and showed the session restore, the Alt+drag copy and the tooltips. The rest has tests only and has not been seen in the gym.

## Known bugs

These come from the lead's adversarial review of 17 Dec, 15:15 (`review_e84/E85_FINDINGS.md`, group editor-dec17b). They are not fixed. Fix them before this branch goes into Edit.

1. **A game's scene request during editor Play.** The engine handles the request with StopSimulation, then the load, then PlaySimulation (app.rs about 5420-5442). For that moment, `editor_session_allowed()` is true. The load's `reset_editing` then saves the Play camera's pose over the old scene's editor pose: the renderer still holds the player's view. `restore_editor_session` then puts the new scene's editor pose in as a pose request. Play takes that request, so the player's camera jumps, and "Back where you left off" shows in Play. The fix is to skip both the save and the restore while a Play session is active or resuming.
2. **The Alt+drag copy jumps when the primary is a part under a selected model root.** The drag state comes from the part: start_transform, parent_world and its inverse, gizmo_pos, start_world_rotation and part_handle. `EntityClipboard::copy` keeps only the root, so `drag.entity_index` becomes the copied root, and the part's transform is written onto it. There are two possible fixes:
   - when the primary has a selected ancestor, build the drag state again from the copy of that ancestor;
   - or refuse the Alt copy with a toast.

The review's #0, the saved camera speed overwritten on every editor start, is fixed in 89716b8 but has not been seen in the gym. Its #3, Ctrl+S during an Alt drag, was refuted.
