use super::*;
use crate::{KeyCode, Transform, propagate_transforms};
use glam::Quat;

fn spawn_usable(world: &mut World, at: Vec3, usable: UsableComponent) -> Entity {
    let t = Transform { translation: at, rotation: Quat::IDENTITY, scale: Vec3::ONE };
    world.spawn((t, WorldTransform(Mat4::IDENTITY), usable))
}

fn press(interactor: &mut Interactor, key: KeyCode, down: bool) {
    let state = if down { InputState::Pressed } else { InputState::Released };
    interactor.on_event(&EngineEvent::KeyInput { key, state });
}

const FACING_Z: Actor = Actor { position: Vec3::ZERO, forward: Vec3::Z };

#[test]
fn the_pick_is_the_nearest_in_front_within_reach() {
    let mut world = World::new();
    let ahead = spawn_usable(&mut world, Vec3::new(0.0, 1.0, 1.2), UsableComponent::default());
    let nearer_behind = spawn_usable(&mut world, Vec3::new(0.0, 1.0, -0.8), UsableComponent::default());
    let too_far = spawn_usable(&mut world, Vec3::new(0.0, 1.0, 0.0) + Vec3::Z * 1.7, UsableComponent::default());
    let upstairs = spawn_usable(&mut world, Vec3::new(0.3, 3.5, 0.6), UsableComponent::default());
    propagate_transforms(&mut world);
    assert_eq!(pick(&world, FACING_Z, None).map(|p| p.0), Some(ahead));
    // Turned round, the one behind is in front.
    let turned = Actor { forward: Vec3::NEG_Z, ..FACING_Z };
    assert_eq!(pick(&world, turned, None).map(|p| p.0), Some(nearer_behind));
    // Facing nothing in particular: the nearest.
    assert_eq!(pick(&world, Actor { forward: Vec3::ZERO, ..FACING_Z }, None).map(|p| p.0), Some(nearer_behind));
    // Disabled things are not picked.
    world.get_mut::<UsableComponent>(ahead).unwrap().enabled = false;
    assert_eq!(pick(&world, FACING_Z, None), None, "{too_far:?} is out of reach, {upstairs:?} a floor up");
}

#[test]
fn standing_in_a_doorway_the_facing_no_longer_matters() {
    let mut world = World::new();
    let beside = spawn_usable(&mut world, Vec3::new(0.3, 1.0, -0.1), UsableComponent::default());
    propagate_transforms(&mut world);
    assert_eq!(pick(&world, FACING_Z, None).map(|p| p.0), Some(beside));
}

#[test]
fn the_target_holds_until_another_is_clearly_better() {
    let mut world = World::new();
    let left = spawn_usable(&mut world, Vec3::new(-0.1, 1.0, 1.0), UsableComponent::default());
    let right = spawn_usable(&mut world, Vec3::new(0.1, 1.0, 1.0), UsableComponent::default());
    propagate_transforms(&mut world);
    assert_eq!(pick(&world, FACING_Z, Some(left)).map(|p| p.0), Some(left));
    assert_eq!(pick(&world, FACING_Z, Some(right)).map(|p| p.0), Some(right));
    let walked = Actor { position: Vec3::new(0.0, 0.0, 0.9), ..FACING_Z };
    world.get_mut::<Transform>(left).unwrap().translation = Vec3::new(-0.1, 1.0, 2.4);
    propagate_transforms(&mut world);
    assert_eq!(pick(&world, walked, Some(left)).map(|p| p.0), Some(right), "the old one is now far behind the new");
}

#[test]
fn the_key_uses_the_target_and_a_lock_refuses_it() {
    let mut world = World::new();
    let chest = spawn_usable(
        &mut world,
        Vec3::new(0.0, 0.5, 1.0),
        UsableComponent { verb: 2, requires: "has_key".into(), event: "chest_01".into(), ..Default::default() },
    );
    propagate_transforms(&mut world);
    let mut interactor = Interactor::default();
    assert_eq!(interactor.key_label(), "E");
    let locked = |_: &str| false;
    assert_eq!(interactor.update(&world, Some(FACING_Z), &locked, 0.016), None, "no key, no use");
    let target = interactor.target().unwrap();
    assert_eq!((target.entity, target.verb, target.prompt.as_str(), target.refused), (chest, Verb::Take, "Locked", true));
    press(&mut interactor, KeyCode::KeyE, true);
    let used = interactor.update(&world, Some(FACING_Z), &locked, 0.016).unwrap();
    assert!(used.refused);
    // Held, it does not use again; released and pressed with the key in hand, it does.
    assert_eq!(interactor.update(&world, Some(FACING_Z), &locked, 0.016), None);
    press(&mut interactor, KeyCode::KeyE, false);
    interactor.update(&world, Some(FACING_Z), &locked, 0.016);
    press(&mut interactor, KeyCode::KeyE, true);
    let has_key = |c: &str| c == "has_key";
    let used = interactor.update(&world, Some(FACING_Z), &has_key, 0.016).unwrap();
    assert_eq!(used, Used { entity: chest, verb: Verb::Take, refused: false, event: "chest_01".into() });
    assert_eq!(interactor.target().unwrap().prompt, "Take");
    // Nobody using things: no target.
    interactor.update(&world, None, &has_key, 0.016);
    assert_eq!(interactor.target(), None);
}

#[test]
fn an_open_door_offers_to_close() {
    let mut world = World::new();
    let (t, mut d, u) = crate::door::door_at_hinge(Vec3::new(-0.5, 0.0, 1.0), 0.0, 1.0, 2.0, 1.0, "");
    let door = world.spawn((t, WorldTransform(Mat4::IDENTITY), d.clone(), u.clone()));
    propagate_transforms(&mut world);
    let mut interactor = Interactor::default();
    interactor.update(&world, Some(FACING_Z), &|_| true, 0.016);
    assert_eq!(interactor.target().map(|t| t.prompt.as_str()), Some("Open"));
    d.open = true;
    *world.get_mut::<crate::door::DoorComponent>(door).unwrap() = d;
    interactor.update(&world, Some(FACING_Z), &|_| true, 0.016);
    assert_eq!(interactor.target().map(|t| t.prompt.as_str()), Some("Close"));
    // An authored prompt wins over the verb.
    world.get_mut::<crate::door::DoorComponent>(door).unwrap().open = false;
    world.get_mut::<UsableComponent>(door).unwrap().prompt = "Open the gate".into();
    interactor.update(&world, Some(FACING_Z), &|_| true, 0.016);
    assert_eq!(interactor.target().map(|t| t.prompt.as_str()), Some("Open the gate"));
}

#[test]
fn the_key_rebinds() {
    let mut world = World::new();
    spawn_usable(&mut world, Vec3::new(0.0, 1.0, 1.0), UsableComponent::default());
    propagate_transforms(&mut world);
    let mut interactor = Interactor::default();
    somnium_input::rebind::rebind(interactor.input_mut().maps_mut(), MAP, ACTION, ControlPath::keyboard("f")).unwrap();
    assert_eq!(interactor.key_label(), "F");
    press(&mut interactor, KeyCode::KeyE, true);
    assert_eq!(interactor.update(&world, Some(FACING_Z), &|_| true, 0.016), None, "E no longer uses");
    press(&mut interactor, KeyCode::KeyF, true);
    assert!(interactor.update(&world, Some(FACING_Z), &|_| true, 0.016).is_some(), "F does");
}

#[test]
fn verbs_round_trip_through_the_schema_index() {
    let names = ["Open", "Talk", "Take", "Sit", "Read", "Use"];
    for (i, name) in names.iter().enumerate() {
        assert_eq!(Verb::from_index(i as u32).word(), *name);
    }
    assert_eq!(Verb::from_index(99), Verb::Use);
}
