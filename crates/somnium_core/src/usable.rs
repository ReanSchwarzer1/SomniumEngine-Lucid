//! Things the player can use: picked by where the player stands and faces, used with one rebindable key (Rimeborn,
//! 19 Oct 2026; contract `docs/editor/interaction.md`).
//!
//! A `somnium.Usable` says what an entity does (its [`Verb`]: open, talk, take, sit, read, use), from how far
//! (`reach`, metres along the ground from the actor to the entity's `anchor`), and what its prompt says. Each frame an
//! [`Interactor`] picks the usable nearest in front of the actor: an isometric view has no screen-centre ray, so the
//! choice is by proximity and facing, never by the camera. The interact key ([`interact_map`], `E` by default,
//! rebindable through `somnium_input::rebind`) uses it.
//!
//! `requires` is a world-state condition that the game evaluates (Rimeborn: `somnium_story`'s `Story::check`); while
//! it is false the prompt reads `refused` ("Locked") and using the thing is refused.
//!
//! [`Interaction`] bundles the interactor, [`crate::door::Doors`] and the prompt for a game to drive in four calls.
//! None of this touches `somnium.Interactable` (TSF's hand-contact interactions): the two never meet.

use glam::{Mat4, Vec2, Vec3};
use somnium_ecs::{Component, ComponentId, ComponentSet, Entity, World, component_schema, reflect::TypeRegistry};
use somnium_input::{Action, ActionMap, Binding, ControlPath, InputSystem};

use crate::door::{DoorComponent, Doors};
use crate::{EngineContext, EngineEvent, InputState, SimulationState, WorldTransform};

/// What using a thing does. Doors act on `Open` themselves; the rest go to the game in [`Used`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)] // the words say it
pub enum Verb {
    Open,
    Talk,
    Take,
    Sit,
    Read,
    Use,
}

impl Verb {
    /// `UsableComponent::verb`'s value, as the schema's enum orders them.
    #[must_use]
    pub fn from_index(index: u32) -> Self {
        [Self::Open, Self::Talk, Self::Take, Self::Sit, Self::Read].get(index as usize).copied().unwrap_or(Self::Use)
    }

    /// The prompt when none is authored.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::Open => "Open",
            Self::Talk => "Talk",
            Self::Take => "Take",
            Self::Sit => "Sit",
            Self::Read => "Read",
            Self::Use => "Use",
        }
    }
}

/// `somnium.Usable`: something the player can use.
#[derive(Clone, Debug, PartialEq)]
pub struct UsableComponent {
    /// Off: never picked.
    pub enabled: bool,
    /// [`Verb`] by index: 0 Open, 1 Talk, 2 Take, 3 Sit, 4 Read, 5 Use.
    pub verb: u32,
    /// The prompt's text; empty says the verb ("Open").
    pub prompt: String,
    /// How near the actor must stand, metres along the ground to the anchor.
    pub reach: f32,
    /// The point reached, in the entity's frame (a door's: the middle of its leaf at hand height).
    pub anchor: Vec3,
    /// Half the angle, degrees, either side of the actor's facing that it can be picked in.
    pub cone: f32,
    /// A world-state condition; while it is false the thing is refused. Empty: always usable.
    pub requires: String,
    /// The prompt while refused.
    pub refused: String,
    /// The game's own name for what using it means (a dialogue, an item), handed back in [`Used`].
    pub event: String,
}

impl Component for UsableComponent {}

impl Default for UsableComponent {
    fn default() -> Self {
        Self {
            enabled: true,
            verb: 5,
            prompt: String::new(),
            reach: 1.6,
            anchor: Vec3::ZERO,
            cone: 75.0,
            requires: String::new(),
            refused: "Locked".into(),
            event: String::new(),
        }
    }
}

/// Register `somnium.Usable`.
pub fn register(registry: &mut TypeRegistry) {
    let mut schema = component_schema! {
        UsableComponent as "somnium.Usable", display "Usable", version 1,
        fields {
            enabled { group: "Usable" },
            verb { group: "Usable", min: 0.0, max: 5.0, doc: "What using it does. Doors open and close themselves; the rest go to the game." },
            prompt { group: "Usable", doc: "The prompt's text. Empty says the verb." },
            reach { group: "Usable", min: 0.2, max: 6.0, unit: "m", doc: "How near the player must stand, along the ground to the anchor." },
            anchor { group: "Usable", unit: "m", doc: "The point reached, in this entity's frame. A door's: the middle of its leaf at hand height." },
            cone { group: "Usable", min: 5.0, max: 180.0, unit: "deg", doc: "Either side of the player's facing it can be picked in. 180: any direction." },
            requires { group: "Lock", doc: "A world-state condition (the game's: a story fact or expression). While false, using it is refused. Empty: never locked." },
            refused { group: "Lock", doc: "The prompt while refused." },
            event { group: "Usable", doc: "The game's name for what using it means (a dialogue, an item)." },
        }
    };
    if let Some(field) = schema.fields.iter_mut().find(|field| field.name == "verb") {
        field.ty = somnium_ecs::reflect::FieldType::Enum(&["Open", "Talk", "Take", "Sit", "Read", "Use"]);
    }
    registry.register(schema);
}

/// Who is using things this frame: where they stand (feet) and which way they face along the ground (zero: any).
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)] // the type's doc says it
pub struct Actor {
    pub position: Vec3,
    pub forward: Vec3,
}

/// The thing the actor would use now.
#[derive(Clone, Debug, PartialEq)]
#[allow(missing_docs)] // as the usable says
pub struct Target {
    pub entity: Entity,
    pub verb: Verb,
    /// The anchor in the world, for the prompt.
    pub at: Vec3,
    pub prompt: String,
    pub refused: bool,
}

/// The interact key was pressed on a target.
#[derive(Clone, Debug, PartialEq)]
#[allow(missing_docs)] // as the target said
pub struct Used {
    pub entity: Entity,
    pub verb: Verb,
    pub refused: bool,
    pub event: String,
}

/// The interact map's name.
pub const MAP: &str = "interact";
/// The interact map's action.
pub const ACTION: &str = "Interact";

/// The interact key: `E` and the gamepad's west button. Rebind with
/// `somnium_input::rebind::rebind(interactor.input_mut().maps_mut(), MAP, ACTION, path)`.
#[must_use]
pub fn interact_map() -> ActionMap {
    ActionMap::new(MAP).action(
        Action::digital(ACTION)
            .bind(Binding::single(ControlPath::keyboard("e")))
            .bind(Binding::single(ControlPath::gamepad("buttonwest"))),
    )
}

/// Above this the actor stands too far below or above the anchor to reach it, metres.
const REACH_HEIGHT: f32 = 2.2;
/// Nearer than this the facing no longer matters (standing in a doorway), metres.
const CLOSE: f32 = 0.45;
/// How much better another thing must score before the target changes (no flicker between two doors).
const STICKY: f32 = 0.08;

/// The usable `actor` would use: in reach, inside its cone, the best of distance (as a share of reach) and facing.
/// `current` keeps the last target unless another is clearly better. One pass over the usables' own columns.
#[must_use]
pub fn pick(world: &World, actor: Actor, current: Option<Entity>) -> Option<(Entity, Vec3)> {
    let forward = Vec3::new(actor.forward.x, 0.0, actor.forward.z).normalize_or_zero();
    let usable_id = ComponentId::of::<UsableComponent>();
    let required = ComponentSet::from_ids(vec![usable_id, ComponentId::of::<WorldTransform>()]);
    let mut best: Option<(Entity, Vec3, f32)> = None;
    let mut kept: Option<(Entity, Vec3, f32)> = None;
    for archetype in world.query_archetypes(&required, &ComponentSet::empty()) {
        let usable_col = archetype.column_index(usable_id).expect("queried for it");
        let world_col = archetype.column_index(ComponentId::of::<WorldTransform>()).expect("queried for it");
        for row in 0..archetype.len() {
            // SAFETY: each column is the one `column_index` found for that component's id; `row` is this archetype's.
            let usable = unsafe { archetype.column(usable_col).get::<UsableComponent>(row) };
            if !usable.enabled {
                continue;
            }
            let frame = unsafe { archetype.column(world_col).get::<WorldTransform>(row) }.0;
            let at = frame.transform_point3(usable.anchor);
            let to = at - actor.position;
            if to.y.abs() > REACH_HEIGHT {
                continue;
            }
            let along = Vec2::new(to.x, to.z);
            let distance = along.length();
            if distance > usable.reach {
                continue;
            }
            let facing = if distance < CLOSE || forward == Vec3::ZERO {
                1.0
            } else {
                (forward.x * along.x + forward.z * along.y) / distance
            };
            if facing < usable.cone.to_radians().cos() {
                continue;
            }
            let score = distance / usable.reach.max(1e-3) + 0.5 * (1.0 - facing);
            let entity = archetype.entities()[row];
            if Some(entity) == current {
                kept = Some((entity, at, score));
            }
            if best.is_none_or(|(_, _, s)| score < s) {
                best = Some((entity, at, score));
            }
        }
    }
    match (kept, best) {
        (Some(kept), Some(best)) if best.2 > kept.2 - STICKY => Some((kept.0, kept.1)),
        (_, best) => best.map(|(entity, at, _)| (entity, at)),
    }
}

/// Picks the target each frame and turns the interact key into [`Used`].
pub struct Interactor {
    input: InputSystem,
    target: Option<Target>,
}

impl Default for Interactor {
    fn default() -> Self {
        let mut input = InputSystem::new();
        input.add_map(interact_map());
        Self { input, target: None }
    }
}

impl Interactor {
    /// Feed the interact key from engine events.
    pub fn on_event(&mut self, event: &EngineEvent) {
        let devices = self.input.devices_mut();
        match event {
            EngineEvent::KeyInput { key, state } => {
                if let Some(name) = somnium_input::device::key_name(*key) {
                    devices.set_key(name, *state == InputState::Pressed);
                }
            }
            EngineEvent::MouseButton { button, state } => {
                let name = match button {
                    winit::event::MouseButton::Left => "leftbutton",
                    winit::event::MouseButton::Right => "rightbutton",
                    winit::event::MouseButton::Middle => "middlebutton",
                    _ => return,
                };
                devices.set_mouse_button(name, *state == InputState::Pressed);
            }
            EngineEvent::WindowFocused(false) => devices.release_all(),
            _ => {}
        }
    }

    /// The bindings, to rebind the key.
    pub fn input_mut(&mut self) -> &mut InputSystem {
        &mut self.input
    }

    /// The key the prompt shows: the first keyboard (else mouse) binding's control, upper-cased.
    #[must_use]
    pub fn key_label(&self) -> String {
        let paths = self
            .input
            .maps()
            .iter()
            .filter(|map| map.name == MAP)
            .filter_map(|map| map.find(ACTION))
            .flat_map(|action| action.bindings.iter().flat_map(Binding::paths))
            .collect::<Vec<_>>();
        let pick = |kind| paths.iter().find(|p| p.device == kind);
        pick(somnium_input::DeviceKind::Keyboard)
            .or_else(|| pick(somnium_input::DeviceKind::Mouse))
            .map_or_else(String::new, |p| p.control.to_uppercase())
    }

    /// What would be used now.
    #[must_use]
    pub fn target(&self) -> Option<&Target> {
        self.target.as_ref()
    }

    /// One frame: pick the target for `actor` (`None`: nobody is using things) and, if the key went down, use it.
    /// `allowed` evaluates a `requires` condition.
    pub fn update(&mut self, world: &World, actor: Option<Actor>, allowed: &dyn Fn(&str) -> bool, dt: f32) -> Option<Used> {
        self.input.update(dt);
        let pressed = self.input.just_activated(ACTION);
        let current = self.target.as_ref().map(|t| t.entity);
        self.target = actor.and_then(|actor| pick(world, actor, current)).and_then(|(entity, at)| {
            let usable = world.get::<UsableComponent>(entity)?;
            let verb = Verb::from_index(usable.verb);
            let refused = !usable.requires.trim().is_empty() && !allowed(&usable.requires);
            let open = world.get::<DoorComponent>(entity).is_some_and(|door| door.open);
            let prompt = if refused {
                usable.refused.clone()
            } else if verb == Verb::Open && open {
                "Close".into()
            } else if usable.prompt.is_empty() {
                verb.word().into()
            } else {
                usable.prompt.clone()
            };
            Some(Target { entity, verb, at, prompt, refused })
        });
        let target = self.target.as_ref().filter(|_| pressed)?;
        let event = world.get::<UsableComponent>(target.entity).map(|u| u.event.clone()).unwrap_or_default();
        Some(Used { entity: target.entity, verb: target.verb, refused: target.refused, event })
    }
}

/// The interaction layer for a game: the interactor, the doors and the prompt. Per frame: [`Self::on_event`] for
/// each event, [`Self::update`] while playing, [`Self::set_view`] after the camera is set, [`Self::draw`] in the UI
/// pass.
#[derive(Default)]
pub struct Interaction {
    /// The picker and the key (rebind through it).
    pub interactor: Interactor,
    /// The doors (walkers open them with [`Doors::pass`]).
    pub doors: Doors,
    /// What the doors did this frame (creaks, thuds, a locked rattle), for the game's sounds.
    pub door_events: Vec<crate::door::DoorEvent>,
    prompt: Option<Prompt>,
    view_proj: Option<Mat4>,
}

struct Prompt {
    canvas: somnium_ui::UiCanvas,
    node: somnium_ui::message::NodeHandle,
    laid: Vec2,
}

impl Interaction {
    /// Feed every engine event (only the interact key's matter).
    pub fn on_event(&mut self, event: &EngineEvent) {
        self.interactor.on_event(event);
    }

    /// One frame. Outside Play everything stops: no target, the doors' bodies go (Stop restores their leaves).
    /// Returns what was used, for the verbs the game handles (an `Open` on a door is the door's own business).
    pub fn update(&mut self, ctx: &mut EngineContext, actor: Option<Actor>, allowed: &dyn Fn(&str) -> bool) -> Option<Used> {
        match ctx.simulation.state {
            SimulationState::Editing => {
                self.door_events.clear();
                self.doors.stop(ctx.physics);
                crate::door::clear_passes(ctx.world);
                self.interactor.target = None;
                None
            }
            SimulationState::Paused => None,
            SimulationState::Playing => {
                let dt = ctx.dt();
                let used = self.interactor.update(ctx.world, actor, allowed, dt);
                let near = actor.map(|a| a.position);
                self.door_events = self.doors.update(ctx.world, ctx.physics, used.as_ref(), near.as_slice(), dt);
                used
            }
        }
    }

    /// The camera this frame (world to clip), for the prompt.
    pub fn set_view(&mut self, view_proj: Mat4) {
        self.view_proj = Some(view_proj);
    }

    /// Draw the prompt over the target.
    pub fn draw(&mut self, frame: &mut somnium_ui::GameUiFrame) {
        use somnium_ui::message::{MessageDirection, UiMessage};
        use somnium_ui::widgets::interact_prompt::{InteractPromptBuilder, InteractPromptMessage};
        let message = match (self.interactor.target(), self.view_proj) {
            (Some(target), Some(view_proj)) => InteractPromptMessage::Show {
                view_proj,
                at: target.at,
                key: self.interactor.key_label(),
                text: target.prompt.clone(),
                refused: target.refused,
            },
            _ if self.prompt.is_none() => return,
            _ => InteractPromptMessage::Hide,
        };
        let prompt = self.prompt.get_or_insert_with(|| {
            let mut canvas = somnium_ui::UiCanvas::new(1280.0, 720.0);
            let font = canvas.font_id();
            let root = canvas.ui().root();
            let node = InteractPromptBuilder::new(somnium_ui::widget::WidgetBuilder::new()).with_font(font).build();
            let node = canvas.ui_mut().add_node(node, root);
            Prompt { canvas, node, laid: Vec2::ZERO }
        });
        let window = frame.window();
        let (size, scale) = (window.inner_size(), window.scale_factor() as f32);
        let size = Vec2::new(size.width.max(1) as f32, size.height.max(1) as f32) / scale;
        if size != prompt.laid {
            prompt.canvas.place_node(prompt.node, somnium_ui::types::Rect::new(0.0, 0.0, size.x, size.y));
            prompt.laid = size;
        }
        prompt.canvas.ui_mut().send(UiMessage::new(prompt.node, MessageDirection::ToWidget, message));
        frame.draw(&mut prompt.canvas);
    }
}

#[cfg(test)]
#[path = "usable_tests.rs"]
mod tests;
