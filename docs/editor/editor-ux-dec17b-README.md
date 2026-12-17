# editor-ux/dec17b: what it holds

Pushed on 17 Dec 2026 by editor-ux2 for the next Edit build, through sunscar-engine. It is not in Play or Edit yet:
e85 has e84's editor code.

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
- b8f174d: this note (then with the two known bugs below, open).
- 446684f: a scene a game asks for during editor Play neither saves nor restores the editor's camera. Its bookmarks still come along for after Play (known bug 1).
- cac082c: Alt+drag on the handle of a part of a selected model is refused, with a toast saying to click the model and then Alt+drag (known bug 2).
- fb47463: the glow keeps its children map until the hierarchy changes. Before, every hover over a model of more than 16 parts rebuilt it from every entity in the world, a hitch each time the pointer reached another big model.

## Tests

At fb47463 the lib tests pass: somnium_core 655, somnium_ui 898. somnium_asset passed 87 at 89716b8; no later commit touches it.

## Seen in the editor

- The gym run at 14:54 (build of 8e3d2f2): the session restore, the Alt+drag copy and the tooltips.
- The gym run at 19:48 (build dec17e = fb47463, sha256 a3fd4b5e): all as built. Proofs in
  `D:/Dev/scratch/editor-ux/proofs/dec17e_gym/`.
  - The kept speed: 0.8 in all three session entries, and still 0.8 after the quit.
  - The Edit menu greys the labels with nothing selected. Select All and Find Floating Objects stay lit.
  - A 20-part model lights all 20 parts, both when the model is selected and when a part of it is primary.
  - Alt+drag with a part as primary (part plus one more selected) is refused: the toast names the model's handle, no
    copy is made (41 objects before and after), and the script's drag takes no handle.
  - Delete, undo, undo the import, redo the import, redo the delete: gone, back by the same persistent id
    (`...0003`), gone again (20 objects).
  - Two outside models both named `scene` go to `Imported/scene` and `Imported/scene_1`, each with its own
    `.source`.
  - Seen, not from this branch (code of 5 Nov): a material imported seconds before reads "not in the content folder"
    on the hover card and "Missing asset" in Details. The ids are right (each recomputed from its path); the
    published asset list had not yet taken the new file. Not checked: whether it clears at the next publish.

Not seen: known bug 1's fix. It needs a game that asks for a scene during Play, and the gym's game does not. It has
its unit test only (`a_scene_a_game_asks_for_in_play_moves_no_camera_but_keeps_its_bookmarks`).

## Known bugs

None open. The lead's adversarial review of 17 Dec, 15:15 (`review_e84/E85_FINDINGS.md`, group editor-dec17b) had four:

- #0, the saved camera speed overwritten on every editor start: fixed in 89716b8.
- #1, a game's scene request during editor Play: fixed in 446684f. Before the fix, the load's `reset_editing` saved the Play camera's pose over the old scene's editor pose, and the new scene's editor pose went in as a pose request, so the player's camera jumped.
- #2, the Alt+drag copy jumping when the primary is a part under a selected model: fixed in cac082c (refused with a toast).
- #3, Ctrl+S during an Alt drag: refuted.
