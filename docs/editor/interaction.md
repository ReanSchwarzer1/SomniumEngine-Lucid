# Interaction: things the player uses, and doors

Two components make the world usable:

- A **Usable** (`somnium.Usable`) is something the player can use: open, talk to, take, sit on, read or use.
- A **Door** (`somnium.Door`) swings open and shut about its hinge when it is used.

The game drives both through one object, `somnium_core::usable::Interaction`. Rimeborn walks the player into its
buildings with them.

In an isometric view there is no screen-centre ray to aim with. The player uses **the usable nearest in front of
them**: it must be in reach and inside their facing cone. Of those, the best mix of near and straight ahead wins. A
small prompt floats over it: the key, then what the key does ("E  Open"). The interact key (E by default) uses it.

These are not `somnium.Interactable`, the hand-contact interactions TSF uses, and the two never meet.

## Usable

| Field | Does |
|---|---|
| Enabled | Off: never picked |
| Verb | Open, Talk, Take, Sit, Read or Use. Doors handle Open themselves; the game handles the rest |
| Prompt | The prompt's text. Empty says the verb ("Open"); an open door says "Close" |
| Reach | How near the player must stand, in metres along the ground to the anchor (1.6 m) |
| Anchor | The point reached, in this entity's frame. A door's is the middle of its leaf at hand height |
| Cone | How far either side of the player's facing it can be picked, in degrees (75). 180: any direction |
| Requires | A world-state condition. While it is false the thing is refused. Empty: never locked |
| Refused | The prompt while refused ("Locked") |
| Event | The game's own name for what using it means (a dialogue, an item), handed back to the game |

How the pick works:
- The anchor must be within 2.2 m up or down, so a door on the floor above is never picked.
- Within 0.45 m, the facing no longer matters, so a player standing in a doorway can still close the door.
- The current target holds until another is clearly better, so two doors side by side do not flicker.
- One pass over the usables picks the target: 1.3 µs a frame for 400 (release build).

**Requires** is evaluated by the game. In Rimeborn it is a `somnium_story` condition, a fact or an expression such as
`has_church_key` or `chapter >= 2 and not curfew`. Outside a game that evaluates conditions, a usable with a
condition stays refused.

## Door

A door entity *is* its hinge:
- its origin sits on the hinge's axis, at the bottom of the leaf;
- its **+X** runs along the closed leaf to the free edge;
- **+Y** is up.

What swings:
- the door entity's **children**;
- the entities under the door's **parent** whose names start with **Leaves**. This is for imported parts: a WS2
  building's `Door / <material>` parts, wherever they sit under the building (under `LOD0`, or inside a cutaway
  group).

Put a Usable with the verb Open on the same entity.

| Field | Does |
|---|---|
| Enabled | Off: nothing finds it |
| Open Angle | How far it swings, in degrees (100). Positive turns anticlockwise seen from above |
| Duration | Seconds to swing fully open or shut (0.9), eased at both ends |
| Close After | It closes by itself this long after it finishes opening, once nobody stands in its swing. 0 stays open |
| Open | Open now. Authored, it starts open; while playing, it is the door's state |
| Width, Height, Thickness | The leaf, in metres |
| Blocks | While the door is closed, a static box fills the leaf, so a locked door stops the player |
| Leaves | The name prefix of extra parts that swing with it (`Door / `). Its children always swing |

The building colliders keep the doorway open: each wall is broken at its door. The door's own box is what shuts
it. The box goes as the door starts to open and comes back once the door is fully shut.

**Open** works both ways:
- the system writes it when the door is used;
- a game or script that sets it swings the door (a quest opening the gate, a guard shutting it at curfew).

Using a door while it swings sends it back the other way.

The hinge's frame is read once, when the door is first found during Play. Doors are for buildings that stay put.

### From a building's door record

`somnium_core::door::door_at_hinge(hinge, yaw, width, height, opens, leaves)` gives a door's Transform, Door and
Usable from a record in a building's frame. Its arguments:
- `yaw` is radians about +Y, from the building's +X to the leaf;
- `opens` is ±1, the side it swings to, as WS2's `doors_gltf` writes it. It becomes ±100°.

Rimeborn spawns these under each building root as the building arrives (`games/Rimeborn/src/doors.rs`).

A building composer can also write the Door and Usable entities straight into the scene. The doors are then in the
editor, where they can be moved and tuned, and nothing reads the building file at run time.

## Villagers and other walkers

`somnium_core::door::request_pass(world, at)` says that a walker is going through the doorway at `at`. Any system
holding the world can call it, such as the life sim or the AI. On the doors' next update:
- the door whose doorway lies within 1.2 m swings open, whatever its lock;
- it closes 1.5 s after it has finished opening.

`Doors::pass` does the same for a host that holds the doors.

## Driving it from a game

```rust
// on_event, for every event:
interaction.on_event(event);
// on_update, after the player has moved (None: nobody is using things):
let actor = Actor { position: player_feet, forward: player_facing };
if let Some(used) = interaction.update(ctx, Some(actor), &|condition| story.check(condition).unwrap_or(false)) {
    // Talk, Take, Sit, Read and Use land here; `used.event` says which dialogue or item.
}
for event in &interaction.door_events { /* Opening, Closing, Closed, Refused: play a sound */ }
// on_render, once the camera is set:
interaction.set_view(renderer.view_proj);
// on_render_ui:
interaction.draw(frame);
```

Outside Play, `update` drops the target and every door's box. Stop restores the leaves with the rest of the world.

To rebind the key:

```rust
somnium_input::rebind::rebind(interaction.interactor.input_mut().maps_mut(),
    somnium_core::usable::MAP, somnium_core::usable::ACTION, somnium_input::ControlPath::keyboard("f"))?;
```

The prompt shows whichever key is bound.

## What it costs

A town cell of 400 buildings (6,000 entities), each with a door of two named parts, in a release build:

| | Cost |
|---|---|
| Finding the doors and their leaves, and making their boxes (once, as they arrive) | 2.6 ms |
| Every frame while no door moves | 0.26 µs |
| Picking the target among 400 usables, every frame | 1.3 µs |

Idle doors are never looked at one by one. Each frame compares the door archetypes' entity lists with the last
frame's, which costs about as much as copying them. Only doors that are swinging, or waiting to close, are touched.
Nothing is written while every door rests.
