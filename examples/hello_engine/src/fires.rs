//! Fire for every made flame (Sunscar, 13 Nov 2026; `somnium_core::fire`). Where the engine no longer draws a
//! `kp_flame` mesh, a flame burns in the particle pass: flickering tongues, and over an open fire (a brazier, a
//! torch, a tar basket) embers and smoke that rise and go with the wind. Each burns while its lamp does: the light
//! it stands in (`somnium.Lamp`, dusk to dawn), or, for a flame with no light of its own, a small one made for it
//! and switched the same way, so the light wavers with the fire.
//!
//! What is made here is never saved: it has no persistent id, so no scene and no edits layer holds it, and it goes
//! when the flame's entity goes (its cell leaves, the scene closes).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use somnium_core::fire::{Flame, FlameBook, FlameKind, FlameSource};
use somnium_core::light_flicker::LampComponent;
use somnium_core::weather::WeatherComponent;
use somnium_core::{CoalBed, FlameCard, LightComponent, Name, ParticleEmitter, Parent, Transform, WorldTransform};
use somnium_ecs::curve::{Gradient, GradientStop};
use somnium_ecs::{Entity, World};

/// A light this near a flame is its own (a lantern's stands 3 cm over its wick), metres.
const OWN_LIGHT: f32 = 1.2;
/// Two flames this near are one (the same flame in two levels of detail), metres.
const SAME_SPOT: f32 = 0.05;

/// `SOMNIUM_SMOKE_BY_FIRE=1` (lane city, 25 Dec 2026): an open fire's smoke is as big as the fire. Without it a torch
/// smokes like a bonfire, a black beam 30 m long across the sky.
fn smoke_by_fire() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOMNIUM_SMOKE_BY_FIRE").as_deref() == Ok("1"))
}

/// The smoke of a fire `radius` metres wide whose smoke travels at `speed` m/s: (how strong, width at birth, width at the
/// end, life in seconds). Seven thin puffs a second, each wide enough to reach the next: discs of 0.5 five a second lay
/// ten deep and made a solid beam, and in a wind a row of dots (the lead, 26 Dec 2026).
fn smoke_size(radius: f32, speed: f32) -> (f32, f32, f32, f32) {
    let share = (radius / 0.3).clamp(0.0, 1.0);
    let born = (radius * 1.6).max(0.08 + 0.12 * share).max(1.3 * speed / SMOKE_RATE);
    // A torch's is hardly seen: at 0.12 its narrow puffs stood over it as a string of dark beads (26 Dec 2026).
    (0.17 * share, born, (radius * 8.0).clamp(0.5, 2.4).max(born * 2.2), 3.0 + 3.5 * share)
}
/// `SOMNIUM_SMOKE_PLUME=1` (lane engine, 26 Dec 2026): the smoke is one torn body (somnium_core `particle.rs` `plume`), and
/// these are its measures: (optical depth, width at birth, speed at birth, life) of a fire `radius` metres wide.
fn smoke_plume() -> bool {
    somnium_renderer::light_switches::get().smoke_plume
}
fn plume_size(radius: f32) -> (f32, f32, f32, f32) {
    let share = (radius / 0.3).clamp(0.0, 1.0);
    (0.35 + 0.75 * share, 0.04 + radius * 0.9, 0.9 + 0.7 * share, 5.0 + 6.0 * share)
}
/// Puffs a second.
const SMOKE_RATE: f32 = 7.0;
/// How much of its fire's light a puff shows, over an even scattering: smoke throws light on, and the flame under it
/// is far nearer than the lamp's one point says.
const SMOKE_GLARE: f32 = 3.0;

/// How a column wanders, m/s, at `time`: each puff leaves a little to one side of the last and a little faster or slower.
fn smoke_sway(time: f32) -> Vec3 {
    let side = |t: f32| 0.16 * (0.6 * (t * 1.7).sin() + 0.4 * (t * 3.9 + 1.3).sin());
    Vec3::new(side(time), 0.12 + 0.08 * (time * 2.3 + 0.7).sin(), side(time * 1.13 + 40.0))
}

/// `SOMNIUM_FLAME_GLARE=1`: a lamp's or a candle's glow is the eye's tight glare round the flame, twice the flame's
/// height across and gone within that, not a ball of lit air. Unset, the glow is the 0.1-0.34 m discs of 27 Nov, which
/// at 8 m are a flat 60 px disc round a 3 px flame (the Rocca hall at night, 4 Dec: "here, in real life, lights dont
/// glow like this", the developer). Open fires never had the glow, so braziers and torches do not change.
fn flame_glare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOMNIUM_FLAME_GLARE").as_deref() == Ok("1"))
}

/// `SOMNIUM_LAMP_FLAMES=<1..100>` (places-deep, 26 Dec 2026): how many times brighter a lamp's or a candle's flame is
/// than the 6 cd/m2 it had, which was duller than the wall it lit. A real one gives thousands.
fn lamp_flames() -> f32 {
    static GAIN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN.get_or_init(|| std::env::var("SOMNIUM_LAMP_FLAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0f32).clamp(1.0, 100.0))
}

/// With flames seen by day (`SOMNIUM_DAY_FLAMES`), a lamp's glow is only for the night: by day it would be an orb.
fn day_flames() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOMNIUM_DAY_FLAMES").ok().and_then(|v| v.parse::<f32>().ok()).is_some_and(|v| v > 0.0))
}

struct Burning {
    carrier: Entity,
    spot: (i32, i32, i32),
    /// Everything made for it: emitters, and a light when it had none.
    made: Vec<Entity>,
    /// The emitters that stop when the lamp is out.
    emitters: Vec<Entity>,
    smoke: Option<Entity>,
    /// A lamp's glow, the eye's glare round its flame.
    glow: Option<Entity>,
    /// An open fire's embers, which drift with the wind as its smoke does.
    embers: Option<Entity>,
    /// The light it burns with.
    light: Option<Entity>,
    lit: Option<bool>,
    /// A fire's (brazier, torch) rather than a lamp's: its light flickers hard.
    open: bool,
    /// Under a roof (see [`roofed`]): no wind moves its smoke or embers.
    roofed: bool,
    /// Its radius in the world, metres, and its own place in the smoke's wandering.
    radius: f32,
    seed: f32,
    /// The book it burns from, if it does.
    book: Option<BookFire>,
}

/// A fire under a roof: its place is a building's inside (the city's hero interiors, `<place>_interior`) or names it a
/// hearth. Its smoke went with the wind and was lit by the open sky's fill, so in the Rocca hall it blew sideways out of
/// the hearth as a white smear across the room (4 Dec, city-b's rocca_hall2 still).
fn roofed(world: &World, mut entity: Entity) -> bool {
    for _ in 0..16 {
        if world.get::<Name>(entity).is_some_and(|name| {
            let name = name.as_str();
            name.ends_with("_interior") || name.to_ascii_lowercase().contains("hearth")
        }) {
            return true;
        }
        match world.get::<Parent>(entity) {
            Some(parent) => entity = parent.entity,
            None => return false,
        }
    }
    false
}

#[derive(Default)]
pub struct Fires {
    burning: Vec<Burning>,
    carriers: HashSet<Entity>,
    spots: HashSet<(i32, i32, i32)>,
    /// Each kind's book and its atlas's bindless slot (`SOMNIUM_FIRE_BOOKS`), once read.
    books: Option<HashMap<FlameKind, (Arc<FlameBook>, i32)>>,
    /// Lights a book drives this frame: their output over the lamp's, and how far the light stands from its rest.
    drive: HashMap<Entity, (f32, Vec3)>,
}

fn spot_of(at: Vec3) -> (i32, i32, i32) {
    let q = at / SAME_SPOT;
    (q.x.round() as i32, q.y.round() as i32, q.z.round() as i32)
}

/// A fraction in `0..1` from where a flame stands: no two flames flicker in step.
fn salt(at: Vec3) -> f32 {
    ((at.x * 12.9898 + at.y * 78.233 + at.z * 37.719).sin() * 43_758.547).fract().abs()
}

fn ramp(stops: &[(f32, [f32; 4])]) -> Gradient {
    Gradient::from_stops(stops.iter().map(|&(t, c)| GradientStop::new(t, c)).collect())
}

impl Fires {
    /// Read the kinds' books and upload their atlases (their bytes are linear), once. Before `update`, for a flame takes its
    /// book when it arrives; one whose book is missing burns as on 13 Nov.
    pub fn read_books(&mut self, project: Option<&Path>, renderer: &mut somnium_renderer::SomniumRenderer, ctx: &somnium_renderer::context::RenderContext) {
        let Some(project) = project.filter(|_| fire_books() && self.books.is_none()) else { return };
        let mut books = HashMap::new();
        for kind in FlameKind::ALL.into_iter().filter(|&kind| book_of(kind) == kind) {
            let Some(book) = FlameBook::load(project, kind) else { continue };
            match somnium_asset::material::load_material_texture(project.join(&book.texture)) {
                Ok(texture) => {
                    let slot = renderer.upload_material_texture(ctx, &texture.data, texture.width, texture.height, false);
                    books.insert(kind, (Arc::new(book), slot));
                }
                Err(error) => tracing::warn!(%error, kind = kind.name(), "fire: a book's atlas did not load"),
            }
        }
        tracing::info!(books = books.len(), "fire: the kinds' simulated books");
        self.books = Some(books);
    }

    /// A light's output over its lamp's this frame, and how far from where it stands it shines (its book's frame).
    #[must_use]
    pub fn drive(&self, light: Entity) -> (f32, Vec3) {
        self.drive.get(&light).copied().unwrap_or((1.0, Vec3::ZERO))
    }

    /// Once a frame, after the transforms: light what arrived, put out what left, and burn each while its lamp does.
    /// `eye` is the camera's place: a book's light sways across it, as its card does.
    pub fn update(&mut self, world: &mut World, night: f32, time: f32, eye: Vec3) {
        // What left: its cell unloaded or the scene closed. What was made for it goes too.
        let mut gone = Vec::new();
        self.burning.retain(|fire| {
            let alive = world.is_alive(fire.carrier);
            if !alive {
                gone.push((fire.carrier, fire.spot, fire.made.clone()));
            }
            alive
        });
        if !gone.is_empty() {
            // Two may stand on one spot (a level and the next, a cell and its neighbour) and one of them burns: when that
            // one goes the other must be asked again, or its place stays dark.
            self.carriers.clear();
        }
        for (_, spot, made) in gone {
            for entity in made {
                if world.is_alive(entity) {
                    world.despawn(entity);
                }
            }
            self.spots.remove(&spot);
        }
        self.carriers.retain(|&carrier| world.is_alive(carrier));

        // What arrived. One not placed yet is asked again next frame: counted as seen, it never burned (town-rooms, 27 Dec 2026).
        let arrived: Vec<(Entity, Arc<[Flame]>)> = world
            .entities_with::<FlameSource>()
            .filter(|&entity| !self.carriers.contains(&entity) && world.get::<WorldTransform>(entity).is_some())
            .filter_map(|entity| Some((entity, world.get::<FlameSource>(entity)?.flames.clone())))
            .collect();
        if !arrived.is_empty() {
            let lights: Vec<(Entity, Vec3)> = world
                .entities_with::<LightComponent>()
                .filter_map(|entity| Some((entity, world.get::<WorldTransform>(entity)?.0.w_axis.truncate())))
                .collect();
            // Smoke a place made already (the Kept's brazier smoke): an open fire there adds none of its own.
            let smoke: Vec<Vec3> = world
                .entities_with::<ParticleEmitter>()
                .filter(|&entity| world.get::<Name>(entity).is_none_or(|name| !name.as_str().starts_with("fire: ")))
                .filter_map(|entity| Some(world.get::<WorldTransform>(entity)?.0.w_axis.truncate()))
                .collect();
            for (carrier, flames) in arrived {
                self.carriers.insert(carrier);
                // The near level carries the same flame, and burns at every distance.
                if fire_books() && under_far_level(world, carrier) {
                    continue;
                }
                let Some(model) = world.get::<WorldTransform>(carrier).map(|w| w.0) else { continue };
                let roofed = roofed(world, carrier);
                for flame in flames.iter() {
                    let at = model.transform_point3(flame.base);
                    let spot = spot_of(at);
                    if !self.spots.insert(spot) {
                        continue;
                    }
                    let own = lights
                        .iter()
                        .map(|&(light, p)| (light, p.distance(at)))
                        .filter(|&(_, d)| d <= OWN_LIGHT)
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(light, _)| light);
                    // ponytail: a place's own smoke (the Kept's rose brazier) did not show in any still, so every
                    // open fire makes its own column; take `smoke` into account again if the two ever show doubled.
                    let smoked = smoke.iter().any(|p| p.distance(at) <= 1.0) && false;
                    let kind = kind_at(world, carrier, flame);
                    let fire = match self.books.as_ref().and_then(|books| books.get(&book_of(kind))).cloned() {
                        Some((book, slot)) => burn_book(world, carrier, model, flame, kind, spot, own, roofed, book, slot),
                        None => burn(world, carrier, model, flame, spot, own, smoked, roofed),
                    };
                    self.burning.push(fire);
                }
            }
        }

        // Each burns while its lamp does; smoke goes with the wind, a third as fast.
        let wind = world
            .entities_with::<WeatherComponent>()
            .next()
            .and_then(|entity| world.get::<WeatherComponent>(entity))
            .map_or([0.0; 2], WeatherComponent::wind_vector);
        self.drive.clear();
        for fire in &mut self.burning {
            let lit = fire.light.is_none_or(|light| {
                match (world.get::<LampComponent>(light), world.get::<WorldTransform>(light)) {
                    (Some(lamp), Some(at)) => lamp.factor(night, at.0.w_axis.truncate(), time) > 0.02,
                    _ => true,
                }
            });
            if let Some(book) = &fire.book {
                self.drive.extend(turn_page(world, book, fire.light, lit, glam::Vec2::from(wind), eye));
            }
            // A fire's own light (the place's) flickers as hard as the fire does: the ground and walls with it.
            if fire.open
                && fire.book.is_none()
                && let Some(light) = fire.light
                && let Some(lamp) = world.get_mut::<LampComponent>(light)
                && lamp.flicker < 0.45
            {
                lamp.flicker = 0.45;
            }
            if fire.lit != Some(lit) {
                for &emitter in &fire.emitters {
                    if let Some(emitter) = world.get_mut::<ParticleEmitter>(emitter) {
                        emitter.enabled = lit;
                    }
                }
                fire.lit = Some(lit);
            }
            if day_flames()
                && let Some(glow) = fire.glow
                && let Some(emitter) = world.get_mut::<ParticleEmitter>(glow)
            {
                emitter.enabled = lit && night > 0.5;
            }
            // A torch's narrow column is a string of beads against a bright sky, until it is drawn better: only by night.
            if smoke_by_fire()
                && !smoke_plume()
                && fire.radius < 0.15
                && let Some(smoke) = fire.smoke
                && let Some(emitter) = world.get_mut::<ParticleEmitter>(smoke)
            {
                emitter.enabled = lit && night > 0.5;
            }
            if fire.roofed && !smoke_plume() {
                // Under a roof the draught takes it straight up the hood and the flue; set once, at its making.
                continue;
            }
            // What the fire throws on its own smoke, candela.
            let glare = fire.light.filter(|_| smoke_by_fire()).map_or(Vec3::ZERO, |light| {
                let shine = world.get::<LightComponent>(light).map_or(Vec3::ZERO, LightComponent::photometric_color);
                match (world.get::<LampComponent>(light), world.get::<WorldTransform>(light)) {
                    (Some(lamp), Some(at)) => shine * lamp.factor(night, at.0.w_axis.truncate(), time),
                    _ => shine,
                }
            });
            if let Some(smoke) = fire.smoke
                && let Some(emitter) = world.get_mut::<ParticleEmitter>(smoke)
            {
                let drift = glam::Vec2::new(wind[0], wind[1]) / 3.0;
                let drift = if fire.roofed {
                    glam::Vec2::X * 0.03
                } else if drift.length() < 0.25 { drift.try_normalize().unwrap_or(glam::Vec2::X) * 0.25 } else { drift };
                emitter.velocity_bias = [drift.x, 0.0, drift.y];
                if smoke_plume() {
                    // One body: what its fire's candela give it, and half as much for the flame being nearer than its lamp (three times was a second flame, s12).
                    emitter.tip_tint = glare * 1.5;
                } else if smoke_by_fire() {
                    emitter.tip_tint = glare * SMOKE_GLARE;
                    emitter.velocity_bias = (Vec3::from(emitter.velocity_bias) + smoke_sway(time + fire.seed * 60.0)).to_array();
                    (_, emitter.size_start, emitter.size_end, _) = smoke_size(fire.radius, drift.length().hypot(0.57));
                }
            }
            if !fire.roofed
                && let Some(embers) = fire.embers
                && let Some(emitter) = world.get_mut::<ParticleEmitter>(embers)
            {
                emitter.velocity_bias = [wind[0] * 0.25, 0.0, wind[1] * 0.25];
            }
        }
    }
}

/// The smoke of an open fire `radius` metres wide.
fn smoke_emitter(radius: f32, seed: f32, roofed: bool) -> ParticleEmitter {
    // A column of grey-brown smoke, lit by the sun and the sky: it rises, widens, thins and leans with the wind.
    let (born, wide, life) = ((radius * 2.0).max(0.25), 1.8, 7.0);
    let smoke = ParticleEmitter {
        lit: true,
        max_particles: 40,
        spawn_rate: 5.0,
        lifetime: life,
        initial_speed: 0.45,
        spread_angle: 0.15,
        gravity: -0.03,
        size_start: born,
        size_end: wide,
        rotation_spread: 3.1,
        color_over_life: ramp(&[
            (0.0, [0.03, 0.028, 0.025, 0.0]),
            (0.1, [0.035, 0.031, 0.028, 0.55]),
            (0.45, [0.1, 0.095, 0.085, 0.35]),
            (1.0, [0.16, 0.15, 0.14, 0.0]),
        ]),
        spawn_accum: seed,
        ..Default::default()
    };
    // Wood smoke is grey, not soot: at the albedos above it was a black beam against any sky. Lit by its own fire,
    // torn by the shader, and nearly gone well before its life is.
    let smoke = if smoke_by_fire() {
        let (thick, born, wide, life) = smoke_size(radius, 0.6);
        ParticleEmitter {
            flame: true,
            max_particles: 48,
            spawn_rate: SMOKE_RATE,
            lifetime: life,
            size_start: born,
            size_end: wide,
            tip_tint: Vec3::ZERO,
            color_over_life: ramp(&[
                (0.0, [0.22, 0.21, 0.19, 0.0]),
                (0.15, [0.22, 0.21, 0.19, thick]),
                (0.35, [0.25, 0.24, 0.22, 0.62 * thick]),
                (0.7, [0.29, 0.275, 0.25, 0.2 * thick]),
                (1.0, [0.29, 0.275, 0.25, 0.0]),
            ]),
            ..smoke
        }
    } else {
        smoke
    };
    // Under a roof: soot, not lit by a sky it cannot see, thinner and narrower, rising straight into the hood and
    // gone within its flue (the Rocca hall's white smear, 4 Dec).
    if smoke_plume() {
        let (depth, born, rise, life) = plume_size(radius);
        ParticleEmitter {
            flame: true,
            size_start: born,
            size_end: born * 8.0,
            initial_speed: rise,
            lifetime: life,
            velocity_bias: [0.0; 3],
            // Wood smoke scatters most of what it meets, a little less of the blue.
            color_over_life: ramp(&[(0.0, [0.5, 0.49, 0.47, depth * 0.5]), (1.0, [0.5, 0.49, 0.47, depth * 0.5])]),
            ..smoke
        }
    } else if roofed {
        ParticleEmitter {
            lit: false,
            flame: false,
            tip_tint: Vec3::ONE,
            max_particles: 16,
            spawn_rate: 4.0,
            lifetime: 3.0,
            initial_speed: 0.5,
            spread_angle: 0.08,
            size_end: (radius * 3.0).clamp(0.4, 0.8),
            velocity_bias: [0.0; 3],
            color_over_life: ramp(&[
                (0.0, [0.012, 0.011, 0.01, 0.0]),
                (0.15, [0.014, 0.012, 0.011, 0.3]),
                (0.6, [0.02, 0.018, 0.016, 0.18]),
                (1.0, [0.025, 0.023, 0.02, 0.0]),
            ]),
            ..smoke
        }
    } else {
        smoke
    }
}

/// `SOMNIUM_FIRE_BOOKS=1` (sunscar-fire, 19 Nov 2026, `design/fire/FIRE.md`; brought to today's engine by lane engine, 26 Dec):
/// a flame burns from its kind's simulated flipbook (`assets/fire/<kind>.png` and `.fire.json`, our own Mantaflow runs) at
/// a fire's real luminance, over a bed of coals, with sparks drawn as the streaks a camera sees; its light follows the
/// book's own frames, so the ground flickers as the flame does. Unset, the licks of 13 Nov burn.
fn fire_books() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SOMNIUM_FIRE_BOOKS").as_deref() == Ok("1"))
}

/// A blackbody's colour at `kelvin`, linear Rec.709 at unit luminance, negatives cut (as particle.wgsl's table).
fn blackbody(kelvin: f32) -> Vec3 {
    const T: [(f32, [f32; 3]); 6] = [
        (1000.0, [4.32, 0.12, 0.0]),
        (1200.0, [3.80, 0.28, 0.0]),
        (1400.0, [3.36, 0.41, 0.0]),
        (1600.0, [3.01, 0.51, 0.0]),
        (1800.0, [2.72, 0.59, 0.0]),
        (2000.0, [2.48, 0.66, 0.02]),
    ];
    let k = kelvin.clamp(T[0].0, T[5].0);
    let i = T.windows(2).position(|w| k <= w[1].0).unwrap_or(4);
    let (a, b) = (T[i], T[i + 1]);
    Vec3::from(a.1).lerp(Vec3::from(b.1), (k - a.0) / (b.0 - a.0))
}

/// Whether `entity` stands under a far level of detail: a `LOD1`, `LOD2`... below a `somnium.LodGroup` (the near
/// level `LOD0` carries the same flame, and burns at every distance).
fn under_far_level(world: &World, entity: Entity) -> bool {
    let mut at = entity;
    for _ in 0..32 {
        if world.get::<Name>(at).is_some_and(|name| {
            let name = name.as_str();
            name.strip_prefix("LOD").and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n > 0)
        }) {
            return true;
        }
        match world.get::<Parent>(at) {
            Some(parent) => at = parent.entity,
            None => return false,
        }
    }
    false
}

/// What burns there: the flame's own kind, or, for an open fire nothing names, what the place it stands in is called.
fn kind_at(world: &World, mut entity: Entity, flame: &Flame) -> FlameKind {
    if flame.kind.open() {
        for _ in 0..16 {
            if let Some(name) = world.get::<Name>(entity) {
                let name = name.as_str().to_ascii_lowercase();
                for (word, kind) in [("hearth", FlameKind::Hearth), ("forge", FlameKind::Forge), ("bonfire", FlameKind::Bonfire), ("beacon", FlameKind::Bonfire)] {
                    if name.contains(word) {
                        return kind;
                    }
                }
            }
            match world.get::<Parent>(entity) {
                Some(parent) => entity = parent.entity,
                None => break,
            }
        }
    }
    flame.kind
}

/// The book a kind burns from. Off screen, 26 Dec: the hearth's own shows the box of logs it was simulated from as square
/// blocks at its foot, the forge's is a dome and the bonfire's two lumps; the brazier's, at their size, has the tongues.
fn book_of(kind: FlameKind) -> FlameKind {
    if matches!(kind, FlameKind::Hearth | FlameKind::Forge | FlameKind::Bonfire) { FlameKind::Brazier } else { kind }
}

/// A wide fire is no one column: a tall tongue off the middle and lower ones round it, each at its own moment of the book.
/// (Its place across the bed, as a share of the radius and an angle; its width and its height, as shares of the fire's.)
static TONGUES: [(f32, f32, f32, f32); 4] = [(0.12, 0.7, 0.62, 1.0), (0.55, 2.6, 0.5, 0.72), (0.55, 4.6, 0.44, 0.55), (0.6, 0.4, 0.4, 0.42)];

/// How a kind burns: (its light's kelvin, a made light's reach m, its coals' kelvin or 0, sparks a second, their speed m/s).
fn look(kind: FlameKind) -> (f32, f32, f32, f32, f32) {
    match kind {
        FlameKind::Candle => (1900.0, 4.0, 0.0, 0.0, 0.0),
        FlameKind::Lantern => (1900.0, 6.0, 0.0, 0.0, 0.0),
        FlameKind::Torch => (1700.0, 9.0, 0.0, 1.2, 1.1),
        FlameKind::Brazier => (1750.0, 10.0, 1150.0, 3.0, 1.0),
        FlameKind::Hearth => (1800.0, 9.0, 1120.0, 0.8, 0.8),
        FlameKind::Forge => (1900.0, 9.0, 1380.0, 1.0, 1.4),
        FlameKind::Bonfire => (1750.0, 25.0, 1150.0, 12.0, 2.0),
    }
}

/// What a fire that burns from a book keeps: the book, its scale over the book's own size, and its light's height at rest.
struct BookFire {
    book: Arc<FlameBook>,
    scale: f32,
    rest: glam::Vec2,
    open: bool,
    cards: Vec<Entity>,
    coals: Option<Entity>,
    at: Vec3,
}

/// A book's fire this frame: its tongues and coals lit or out with its lamp, leaning in the wind; and what it does to its
/// light: the light's output over the lamp's, and its sway (the book's centre of light against its mean).
fn turn_page(world: &mut World, fire: &BookFire, light: Option<Entity>, lit: bool, wind: glam::Vec2, eye: Vec3) -> Option<(Entity, (f32, Vec3))> {
    let fade = if lit { 1.0 } else { 0.0 };
    let mut clock = 0.0;
    // Gently: a whole card sheared reads as a jet (20 Nov). A lantern's stands still in its glass, and a room has no wind.
    let lean = if fire.open { wind.clamp_length_max(6.0) * 0.035 } else { glam::Vec2::ZERO };
    for (k, &card) in fire.cards.iter().enumerate() {
        if let Some(card) = world.get_mut::<ParticleEmitter>(card).and_then(|emitter| emitter.card.as_mut()) {
            if k == 0 {
                clock = card.clock / fire.scale.sqrt();
            }
            card.fade = fade;
            card.power = fire.book.power_at(card.clock / fire.scale.sqrt());
            card.lean = (lean * card.size[1]).to_array();
        }
    }
    if let Some(bed) = fire.coals.and_then(|coals| world.get_mut::<ParticleEmitter>(coals)).and_then(|emitter| emitter.coals.as_mut()) {
        bed.fade = fade;
    }
    let light = light?;
    // The lamp's own flicker is the flame's now.
    if let Some(lamp) = world.get_mut::<LampComponent>(light).filter(|lamp| lamp.flicker != 0.0) {
        lamp.flicker = 0.0;
    }
    let centre = fire.book.centre_at(clock) * fire.scale - fire.rest;
    let toward = ((eye - fire.at) * Vec3::new(1.0, 0.0, 1.0)).try_normalize().unwrap_or(Vec3::Z);
    Some((light, (fire.book.power_at(clock), Vec3::new(toward.z, 0.0, -toward.x) * centre.x + Vec3::Y * centre.y)))
}

/// Make one flame's fire from its kind's book: its tongues, and for an open fire a bed of coals, smoke and sparks; and a
/// light if it has none. All are children of the flame's entity, so they go where it is moved.
#[allow(clippy::too_many_arguments)]
fn burn_book(
    world: &mut World,
    carrier: Entity,
    model: Mat4,
    flame: &Flame,
    kind: FlameKind,
    spot: (i32, i32, i32),
    own: Option<Entity>,
    roofed: bool,
    book: Arc<FlameBook>,
    slot: i32,
) -> Burning {
    let (kelvin, range, coal_k, spark_rate, spark_speed) = look(kind);
    // The model's scale up its height: sizes are in world metres, offsets in the flame's own space.
    let unit = model.y_axis.truncate().length().max(1e-3);
    let at = model.transform_point3(flame.base);
    let seed = salt(at);
    let open = kind.open();
    // The book's size to the made flame's: a lamp's or a torch's by its height, a fire on a bed by its spread.
    let scale = match kind {
        FlameKind::Candle | FlameKind::Lantern | FlameKind::Torch => flame.height * unit / book.flame_height_m.max(1e-3),
        _ => 2.0 * flame.radius * unit / book.bed.width_m.max(1e-3),
    }
    .clamp(0.4, 5.0);
    // The brazier's book is twice as tall as its bed; a hearth's flames keep under the hood, and under the bellows' blast
    // the bed is the fire: its flames are low.
    let tall = match kind {
        FlameKind::Hearth => 0.65,
        FlameKind::Forge => 0.3,
        _ => 1.0,
    };
    let candela = book.intensity_cd * scale * scale;
    let lumens = own.and_then(|light| world.get::<LightComponent>(light).map(|l| l.intensity)).filter(|lumens| *lumens > 0.0);
    // The flame is as bright as its lamp says, within what a flame can be.
    let gain = lumens.map_or(1.0, |lumens| lumens / (4.0 * std::f32::consts::PI * candela.max(1e-6))).clamp(0.5, 2.0);
    let radius = book.bed.width_m * scale * 0.5;
    let height = book.flame_height_m * scale * tall;
    let mut made = Vec::new();
    let mut emitters = Vec::new();
    let mut child = |world: &mut World, name: &str, off: Vec3, emitter: Option<ParticleEmitter>, light: Option<(LightComponent, LampComponent)>| {
        let local = Transform::from_translation(flame.base + off / unit);
        let world_matrix = WorldTransform(model * Mat4::from_translation(local.translation));
        let entity = world.spawn((Name::new(name), local, world_matrix, Parent { entity: carrier }));
        if let Some(emitter) = emitter {
            let _ = world.insert_component(entity, emitter);
        }
        if let Some((light, lamp)) = light {
            let _ = world.insert_component(entity, light);
            let _ = world.insert_component(entity, lamp);
        }
        made.push(entity);
        entity
    };
    let tongues: &[_] = match kind {
        FlameKind::Candle | FlameKind::Lantern => &[(0.0, 0.0, 1.0, 1.0)],
        FlameKind::Torch => &TONGUES[..3],
        _ => &TONGUES,
    };
    let area: f32 = tongues.iter().map(|t| t.2 * t.3).sum();
    let secs = book.frames as f32 / book.fps.max(1.0);
    let cards = tongues
        .iter()
        .enumerate()
        .map(|(k, &(away, turn, wide, high))| {
            // Turned by the fire's own seed, so no two pans hold the same picture.
            let turn = turn + seed * std::f32::consts::TAU;
            let card = FlameCard {
                size: [book.card_m[0] * scale * wide, book.card_m[1] * scale * high * tall],
                bed_v: book.bed.v,
                peak_cd_m2: book.peak_cd_m2 * gain / area.max(1.0),
                frames: book.frames,
                columns: book.columns,
                rows: book.rows,
                down_row0: book.down_row0(),
                // A great fire's tongues are slower than a small one's.
                fps: book.fps / scale.sqrt(),
                clock: (seed + k as f32 * 0.381_966).fract() * secs * scale.sqrt(),
                small: !open,
                lean: [0.0; 2],
                fade: 0.0,
                mean_rel: (book.intensity_cd / (book.peak_cd_m2 * book.card_m[0] * book.card_m[1]).max(1.0e-6)).min(1.0),
                power: 1.0,
                slot,
            };
            let off = Vec3::new(turn.cos(), 0.0, turn.sin()) * away * radius;
            child(world, "fire: tongue", off, Some(ParticleEmitter { max_particles: 0, spawn_rate: 0.0, card: Some(card), ..Default::default() }), None)
        })
        .collect();
    let coals = (coal_k > 0.0).then(|| {
        let bed = CoalBed { diameter: if flame.bed > 0.0 { flame.bed * unit * 1.96 } else { radius * 1.9 }, hot_k: coal_k, seed, clock: seed * 30.0, fade: 0.0 };
        let bed = ParticleEmitter { max_particles: 0, spawn_rate: 0.0, coals: Some(bed), ..Default::default() };
        child(world, "fire: coals", Vec3::Y * 0.005, Some(bed), None)
    });
    let (mut smoke, mut embers) = (None, None);
    if open {
        let column = child(world, "fire: smoke", Vec3::Y * height * 0.5, Some(smoke_emitter(radius, seed, roofed)), None);
        // A spark is a speck of burning wood at 1,600-1,800 K cooling to 1,000 K as it rises: a 5 mm sprite carries a
        // 1 mm speck's light, drawn as the streak a 1/60 s shutter makes.
        let (hot, warm, cool) = (blackbody(1750.0) * 2500.0, blackbody(1350.0) * 600.0, blackbody(1050.0) * 60.0);
        let sparks = ParticleEmitter {
            additive: true,
            max_particles: 40,
            spawn_rate: spark_rate,
            lifetime: 1.7,
            initial_speed: spark_speed * scale.sqrt(),
            spread_angle: 0.6,
            gravity: -0.6,
            size_start: 0.005,
            size_end: 0.003,
            stretch: 1.0 / 60.0,
            spawn_extents: [radius * 0.7, 0.0, radius * 0.7],
            color_over_life: ramp(&[
                (0.0, [hot.x, hot.y, hot.z, 1.0]),
                (0.35, [warm.x, warm.y, warm.z, 1.0]),
                (1.0, [cool.x, cool.y, cool.z, 0.0]),
            ]),
            spawn_accum: seed,
            ..Default::default()
        };
        let sparks = child(world, "fire: sparks", Vec3::Y * height * 0.25, Some(sparks), None);
        emitters.extend([column, sparks]);
        (smoke, embers) = (Some(column), Some(sparks));
    }
    // Where the book's light stands on average; a place's own light stays where it was put and sways about there.
    let rest = book.light_centre_m.iter().fold(glam::Vec2::ZERO, |s, c| s + glam::Vec2::from(*c)) / book.light_centre_m.len().max(1) as f32 * scale;
    // A flame with no light of its own gets one, lit and put out as a lamp is.
    let light = own.or_else(|| {
        let mut light = LightComponent::point(4.0 * std::f32::consts::PI * candela, range);
        light.color_temperature_k = kelvin;
        light.source_radius = (book.card_m[0] * scale * 0.25).clamp(0.005, 0.5);
        let lamp = LampComponent { switched: true, flicker: 0.0 };
        Some(child(world, "fire: light", Vec3::Y * rest.y * tall, None, Some((light, lamp))))
    });
    let book = Some(BookFire { book, scale, rest, open, cards, coals, at });
    Burning { carrier, spot, made, emitters, smoke, glow: None, embers, light, lit: None, open, roofed, radius, seed, book }
}

/// Make one flame's fire: its emitters (and a light if it has none) as children of the flame's entity, so they go
/// where it is moved. `model` is that entity's world matrix, `own` the light it stands in.
fn burn(
    world: &mut World,
    carrier: Entity,
    model: Mat4,
    flame: &Flame,
    spot: (i32, i32, i32),
    own: Option<Entity>,
    smoked: bool,
    roofed: bool,
) -> Burning {
    // The model's scale up its height: sizes are in world metres, offsets in the flame's own space.
    let scale = model.y_axis.truncate().length().max(1e-3);
    let (height, radius) = (flame.height * scale, flame.radius.max(0.004) * scale);
    let open = flame.open();
    let at = model.transform_point3(flame.base);
    let seed = salt(at);
    let mut made = Vec::new();
    let mut emitters = Vec::new();
    let mut embers = None;
    let mut glowing = None;
    let mut child = |world: &mut World, name: &str, rise: f32, emitter: Option<ParticleEmitter>, light: Option<(LightComponent, LampComponent)>| {
        let local = Transform::from_translation(flame.base + Vec3::Y * (rise / scale));
        let world_matrix = WorldTransform(model * Mat4::from_translation(local.translation));
        let entity = world.spawn((Name::new(name), local, world_matrix, Parent { entity: carrier }));
        if let Some(emitter) = emitter {
            let _ = world.insert_component(entity, emitter);
        }
        if let Some((light, lamp)) = light {
            let _ = world.insert_component(entity, light);
            let _ = world.insert_component(entity, lamp);
        }
        made.push(entity);
        entity
    };
    let smoke = if open {
        // A wood or tar fire is one body over its whole bed (the developer, 13 Nov 11:58, of separate cones on a pan:
        // "looks dogshit"): many small licks born all over the bed, rising, merging and splitting, torn into wisps at
        // the top (the shader), white-yellow low down, orange, then deep red as they die; a bed of glowing coals
        // under them; sparks; smoke soot-dark close over the flame and lit from below at night.
        let lick = (radius * 0.75).clamp(0.07, 0.22);
        // Three layers, not one: every lick of a single emitter is born the same size and lives the same time, so at
        // 6 m they stood as a row of like tongues, a comb (p31, 3 Dec, still the 13 Nov fault). A few tall licks
        // from the middle of the bed, the body round them, short small ones at the rim: the flame peaks in the middle
        // and its edge is ragged. Unlike in width too (the lead, 3 Dec 19:05): the core's tongues tall and narrow, the
        // rim's short and broad. (scale of the lick, its height over its width, life s, licks a second, cap, share of
        // the bed, throw, flutter)
        let layers = [
            ("fire: core", 1.45, 2.3, 0.8, 45.0, 40, 0.3, 0.35, 0.3),
            ("fire: body", 1.0, 1.7, 0.55, 85.0, 50, 0.6, 0.55, 0.38),
            ("fire: rim", 0.6, 1.1, 0.33, 75.0, 28, 0.8, 0.8, 0.5),
        ];
        for (k, (name, scale, aspect, life, rate, cap, bed, throw, flutter)) in layers.into_iter().enumerate() {
            let size = lick * scale;
            let fire = ParticleEmitter {
                additive: true,
                world_up: true,
                flame: true,
                max_particles: cap,
                spawn_rate: rate,
                lifetime: life,
                // Thrown wide and fluttering hard, so the licks lean, cross and tear (the 13 Nov fault, p24).
                initial_speed: 0.4,
                spread_angle: throw,
                gravity: -1.6,
                size_start: size,
                size_end: size * 0.2,
                aspect,
                flutter,
                flutter_hz: 5.0 - k as f32,
                tip_tint: Vec3::new(1.0, 0.3, 0.06),
                spawn_extents: [radius * bed, 0.0, radius * bed],
                // A brighter foot (the lead, 3 Dec 19:05): white-yellow where the licks are born, over the coals.
                color_over_life: ramp(&[
                    (0.0, [3.4, 2.8, 1.7, 0.0]),
                    (0.08, [3.2, 2.5, 1.4, 0.95]),
                    (0.2, [2.5, 1.6, 0.6, 0.85]),
                    (0.35, [2.0, 1.1, 0.35, 0.8]),
                    (0.7, [1.3, 0.35, 0.06, 0.55]),
                    (1.0, [0.5, 0.08, 0.01, 0.0]),
                ]),
                spawn_accum: seed + k as f32 * 0.31,
                ..Default::default()
            };
            emitters.push(child(world, name, size * aspect * 0.4, Some(fire), None));
        }
        let coals = ParticleEmitter {
            additive: true,
            max_particles: 16,
            spawn_rate: 12.0,
            lifetime: 1.3,
            initial_speed: 0.01,
            spread_angle: 0.0,
            gravity: 0.0,
            size_start: (radius * 0.8).max(0.06),
            size_end: (radius * 0.6).max(0.05),
            spawn_extents: [radius * 0.55, 0.0, radius * 0.55],
            color_over_life: ramp(&[(0.0, [1.4, 0.3, 0.04, 0.0]), (0.3, [1.6, 0.36, 0.05, 0.85]), (1.0, [0.7, 0.1, 0.01, 0.0])]),
            spawn_accum: seed,
            ..Default::default()
        };
        emitters.push(child(world, "fire: coals", 0.02, Some(coals), None));
        // No glow sprite over the fire: it read as a soft orb hanging over the brazier (13 Nov 12:32, beside real
        // photographs); the smoke and the fire's own light carry it.
        // Embers the eye can see (27 Nov; 2.5 a second of 1.4 cm sparks were not seen in any still): a steady
        // spitting of hot motes that rise on the draught, cool from yellow-white to red and go out, and drift with the
        // wind as the smoke does (the update above).
        let sparks = ParticleEmitter {
            additive: true,
            max_particles: 40,
            spawn_rate: 11.0,
            // Short-lived and thrown wide: at 2.4 s, 0.55 rad and 0.6 of the wind they streamed 30 m downwind as an
            // even line of dots, like fireflies (p24, 28 Nov).
            lifetime: 1.3,
            initial_speed: 1.3,
            spread_angle: 1.0,
            gravity: -0.6,
            size_start: 0.024,
            size_end: 0.008,
            spawn_extents: [radius * 0.5, 0.0, radius * 0.5],
            color_over_life: ramp(&[
                (0.0, [9.0, 5.0, 1.4, 1.0]),
                (0.35, [7.0, 2.4, 0.4, 1.0]),
                (1.0, [2.5, 0.4, 0.05, 0.0]),
            ]),
            spawn_accum: seed,
            ..Default::default()
        };
        let sparks = child(world, "fire: sparks", height * 0.4, Some(sparks), None);
        emitters.push(sparks);
        embers = Some(sparks);
        let smoke = smoke_emitter(radius, seed, roofed);
        if smoked {
            None
        } else {
            let smoke = child(world, "fire: smoke", if smoke_plume() { lick * 1.2 } else { lick * 1.7 + 0.3 }, Some(smoke), None);
            emitters.push(smoke);
            Some(smoke)
        }
    } else {
        // A lantern's or a candle's flame: a few tongues over the wick, each a fraction of a second.
        let width = (radius * 2.4).max(0.012);
        let aspect = (height * 1.15 / width).clamp(1.6, 3.4);
        let tongues = ParticleEmitter {
            additive: true,
            world_up: true,
            flame: true,
            max_particles: 10,
            spawn_rate: 18.0,
            lifetime: 0.3,
            initial_speed: 0.03,
            spread_angle: 0.2,
            gravity: -0.35,
            size_start: width,
            size_end: width * 0.45,
            aspect,
            flutter: 0.12,
            flutter_hz: 7.5,
            tip_tint: Vec3::new(1.0, 0.42, 0.12),
            color_over_life: ramp(
                &[
                    (0.0, [6.0, 4.0, 1.6, 0.0]),
                    (0.12, [6.0, 4.0, 1.6, 1.0]),
                    (0.6, [4.8, 2.6, 0.8, 0.85]),
                    (1.0, [2.4, 0.8, 0.15, 0.0]),
                ]
                .map(|(t, [r, g, b, a])| (t, [r * lamp_flames(), g * lamp_flames(), b * lamp_flames(), a])),
            ),
            spawn_accum: seed,
            ..Default::default()
        };
        emitters.push(child(world, "fire: flame", width * aspect * 0.5, Some(tongues), None));
        // The lantern's glass and the eye's glare round it (27 Nov: the Lamp Stair's lamps read as "tiny ticks by day
        // and dim orange points at night" from 20 m, where a 5 cm flame is two pixels). A real lamp at night is seen as
        // its lit glass, not its wick: a few soft warm discs about the flame, growing and fading out of step, so the
        // head of the lamp glows and wavers with the flame. Not on open fires: over a brazier it read as an orb.
        let glow = if flame_glare() {
            // The glare: twice the flame's height across, a little wider as it fades, warm white at its heart. Two
            // discs out of step keep it alive with the flame; the light, not the air, lights the wax and the room.
            let across = (height * 2.0).max(0.03);
            ParticleEmitter {
                additive: true,
                max_particles: 2,
                spawn_rate: 4.0,
                lifetime: 0.45,
                initial_speed: 0.0,
                spread_angle: 0.0,
                gravity: 0.0,
                size_start: across,
                size_end: across * 1.15,
                color_over_life: ramp(&[
                    (0.0, [4.0, 2.8, 1.2, 0.0]),
                    (0.2, [4.0, 2.8, 1.2, 0.3]),
                    (1.0, [2.4, 1.2, 0.35, 0.0]),
                ]),
                spawn_accum: seed,
                ..Default::default()
            }
        } else {
            ParticleEmitter {
                additive: true,
                max_particles: 4,
                spawn_rate: 5.0,
                lifetime: 0.7,
                initial_speed: 0.0,
                spread_angle: 0.0,
                gravity: 0.0,
                size_start: 0.1,
                size_end: 0.34,
                // As bright as the flame's own body near it (1.5 x 0.3 was not seen at all, p20 23:13).
                color_over_life: ramp(&[
                    (0.0, [5.0, 2.6, 0.9, 0.0]),
                    (0.15, [5.0, 2.6, 0.9, 0.4]),
                    (1.0, [3.0, 1.2, 0.3, 0.0]),
                ]),
                spawn_accum: seed,
                ..Default::default()
            }
        };
        let glow = child(world, "fire: glow", height * 0.6, Some(glow), None);
        emitters.push(glow);
        glowing = Some(glow);
        None
    };
    // A flame with no light of its own gets a small one, lit and put out as a lamp is and wavering with it; the
    // renderer keeps the lights that matter most where the eye is.
    let light = own.or_else(|| {
        let mut light = LightComponent::point(if open { 220.0 + 900.0 * height } else { 35.0 }, if open { 9.0 } else { 4.0 });
        light.color_temperature_k = if open { 1700.0 } else { 1900.0 };
        light.source_radius = radius.clamp(0.01, 0.2);
        let lamp = LampComponent { switched: true, flicker: if open { 0.45 } else { 0.15 } };
        Some(child(world, "fire: light", height * 0.6, None, Some((light, lamp))))
    });
    Burning { carrier, spot, made, emitters, smoke, glow: glowing, embers, light, lit: None, open, roofed, radius, seed, book: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flame_under_a_far_level_does_not_burn_twice() {
        let mut world = World::new();
        let root = world.spawn((Name::new("torch"),));
        let near = world.spawn((Name::new("LOD0"), Parent { entity: root }));
        let far = world.spawn((Name::new("LOD1"), Parent { entity: root }));
        let near_flame = world.spawn((Name::new("kp_flame"), Parent { entity: near }));
        let far_flame = world.spawn((Name::new("kp_flame"), Parent { entity: far }));
        assert!(!under_far_level(&world, near_flame));
        assert!(under_far_level(&world, far_flame));
        assert!(!under_far_level(&world, root));
    }

    #[test]
    fn a_flame_burns_once_it_is_placed_and_when_the_one_on_its_spot_goes() {
        let mut world = World::new();
        let flames: Arc<[Flame]> = [Flame { base: Vec3::ZERO, height: 0.3, radius: 0.2, tongues: 5, kind: FlameKind::Brazier }].into();
        let source = || FlameSource { flames: flames.clone() };
        let first = world.spawn((source(),));
        let mut fires = Fires::default();
        fires.update(&mut world, 0.0, 0.0, Vec3::ZERO);
        assert!(fires.burning.is_empty(), "nowhere yet");
        world.insert_component(first, WorldTransform(glam::Mat4::IDENTITY));
        fires.update(&mut world, 0.0, 0.0, Vec3::ZERO);
        assert_eq!(fires.burning.iter().map(|f| f.carrier).collect::<Vec<_>>(), [first]);
        let second = world.spawn((source(), WorldTransform(glam::Mat4::IDENTITY)));
        fires.update(&mut world, 0.0, 0.0, Vec3::ZERO);
        assert_eq!(fires.burning.len(), 1, "one spot, one fire");
        world.despawn(first);
        fires.update(&mut world, 0.0, 0.0, Vec3::ZERO);
        assert_eq!(fires.burning.iter().map(|f| f.carrier).collect::<Vec<_>>(), [second]);
    }

    #[test]
    fn a_fire_is_the_kind_its_place_is_called_and_a_forge_burns_from_the_hearths_book() {
        let mut world = World::new();
        let smithy = world.spawn((Name::new("kept_Forge_2"),));
        let node = world.spawn((Name::new("kp_flame"), Parent { entity: smithy }));
        let flame = |kind| Flame { base: Vec3::ZERO, height: 0.3, radius: 0.2, tongues: 5, kind, bed: 0.0 };
        assert_eq!(kind_at(&world, node, &flame(FlameKind::Brazier)), FlameKind::Forge);
        assert_eq!(kind_at(&world, node, &flame(FlameKind::Candle)), FlameKind::Candle, "a candle in a smithy");
        assert_eq!(book_of(FlameKind::Forge), FlameKind::Brazier);
        assert_eq!(book_of(FlameKind::Hearth), FlameKind::Brazier);
        assert_eq!(blackbody(500.0), blackbody(1000.0));
    }

    #[test]
    fn a_fire_in_an_interior_or_a_hearth_is_roofed_and_a_brazier_is_not() {
        let mut world = World::new();
        let hall = world.spawn((Name::new("rocca_hall_interior"),));
        let lod = world.spawn((Name::new("LOD0"), Parent { entity: hall }));
        let flame = world.spawn((Name::new("kp_flame"), Parent { entity: lod }));
        assert!(roofed(&world, flame));
        let hearth = world.spawn((Name::new("kitchen_Hearth_2"),));
        assert!(roofed(&world, hearth));
        let piazza = world.spawn((Name::new("monargent_piazza"),));
        let brazier = world.spawn((Name::new("kp_flame"), Parent { entity: piazza }));
        assert!(!roofed(&world, brazier));
        // A place whose name only holds the word inside another is not an interior.
        let shop = world.spawn((Name::new("interior_paint_shop"),));
        assert!(!roofed(&world, shop));
    }
}

#[cfg(test)]
mod smoke_tests {
    #[test]
    fn smoke_is_thin_and_neither_a_beam_nor_a_row_of_dots() {
        for (radius, speed) in [(0.05, 0.6), (0.05, 3.0), (0.3, 0.6), (0.3, 3.0)] {
            let (thick, born, wide, life) = super::smoke_size(radius, speed);
            assert!(born > speed / super::SMOKE_RATE && wide > born, "each puff reaches the next");
            assert!(life * super::SMOKE_RATE <= 48.0, "the emitter's cap never breaks the column");
            // Straight through the middle, every puff there at its full strength: still see-through.
            let deep = (born * super::SMOKE_RATE / speed).ceil();
            assert!((1.0 - thick).powf(deep) > 0.25, "{radius} {speed}: {deep} puffs of {thick}");
        }
        assert!(super::smoke_size(0.05, 0.6).0 < super::smoke_size(0.3, 0.6).0);
    }
}
