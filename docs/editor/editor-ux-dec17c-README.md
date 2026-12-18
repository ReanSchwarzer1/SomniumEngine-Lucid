# editor-ux/dec17c: what it holds

Pushed on 17 and 18 Dec 2026 by editor-ux2 for the next Edit build, through sunscar-engine. It is not in Play or Edit
yet: e86 has e84's editor code.

The branch sits on `editor-ux/dec17b` at fb47463. dec17b's tip, d22227d, adds only its README
(`docs/editor/editor-ux-dec17b-README.md`), so merge both branches, or this one and that file. Only somnium_core
changes, in `app.rs`, `app_designer.rs` and `app_editing.rs`: no renderer, no shader.

- c49c68d: the hover lights what a click would take: the whole model, at its drawn level of detail. The hover and the
  click share one pick (`pick_hit`). The hover tests triangles only of meshes already read back (`kept_bvh`), and the
  children map is kept until an entity with a `Parent` comes, goes or moves.
- a43cf38: the hover card says "click again for one part" on a model that a second click would split into its parts.
  The card keeps the same children map.
- 3e25e6b: every part of a prop loaded from a scene glows when the prop is selected or hovered. A scene file keeps only
  `Parent`, and loading builds no `Children`, so the glow lit only a prop's root, and a prop's root draws nothing. In
  the town no prop ever glowed, and his e86 Edit has the same fault. The glow now finds the parts by `Parent`.

## Tests

At 3e25e6b the somnium_core lib tests pass: 657 (5 ignored). somnium_ui passed 898 at a43cf38; no later commit touches it.
The new tests are `the_children_map_is_kept_until_an_entity_with_a_parent_comes_goes_or_moves` (c49c68d) and
`a_prop_loaded_from_a_scene_lights_its_parts` (3e25e6b). The second saves a bench shaped like the town's (root,
LOD0 and LOD1, a part under each) through the scene schema, loads it, finds no `Children`, and lights all five.

## Seen in the editor

The town check of 17 Dec 22:48 ran on build dec17f (c49c68d, sha256 709a8984). It opened a temporary copy of his
scene inside the game folder and moved it out afterwards. His scene, his edits layer and his autosave had the same
hashes before and after. Proofs are in `D:/Dev/scratch/editor-ux/proofs/world_check_2248/`.

- It picked `city_castle_yard_dress/bench/1` in cell f_-4_0. The card read: an object of 4 parts, 1.35 x 0.95 x
  0.55 m, made by `scenes/places_city_rocca.scene.json`, persistent id a757fa4c.
- It moved the bench 1.0 m and saved. The toast said "Saved 1 edited object to sunscar_check.scene.json.edits.json",
  and the layer holds one entry, on that id.
- Costs at 2560 x 1440: a frame took 40.6 ms. One click pick took 15.6 ms and one hover pick 15.3 ms. The hover picks
  at most every 50 ms, and only while the pointer moves. e86's hover runs the same box test on every entity in the
  world; its cost was not measured.
- The bench had no outline, hovered or selected. 3e25e6b fixes that fault.

Not seen in the world: a43cf38's card hint and 3e25e6b's glow. They have their tests only. The proof exe for them
(dec17h) is not built yet: the 18 Dec 00:48 and 01:18 HEAVY windows went to the town's landings, and the core tests
used the gap between them.

## Known bugs

None open.
