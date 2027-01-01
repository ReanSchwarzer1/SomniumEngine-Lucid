//! Many capsules in one static body ([`ColliderShape::Capsules`]): each stands where its ends say, leaning ones too, and
//! between them nothing is in the way. One test: Jolt's factory is process-wide.

use glam::{Quat, Vec3};
use somnium_physics::animation::CapsuleSweep;
use somnium_physics::body::{MotionType, RigidBodyDescriptor};
use somnium_physics::config::PhysicsConfig;
use somnium_physics::layer::LAYER_NON_MOVING;
use somnium_physics::shape::ColliderShape;
use somnium_physics::world::PhysicsWorld;

#[test]
fn a_walker_is_stopped_by_each_trunk_and_goes_between_them() {
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let wood = |all: Vec<[f32; 7]>| RigidBodyDescriptor {
        shape: ColliderShape::Capsules(all),
        position: Vec3::new(100.0, 5.0, 0.0),
        motion_type: MotionType::Static,
        object_layer: LAYER_NON_MOVING,
        ..Default::default()
    };
    // One upright, one that leans along x by two in four, one ball, two metres and a half apart along x.
    let body = world.create_body(wood(vec![[0.0, -0.3, 0.0, 0.0, 5.0, 0.0, 0.2], [2.5, 0.0, 0.0, 4.5, 4.0, 0.0, 0.1], [-2.5, 1.0, 0.0, -2.5, 1.0, 0.0, 0.3]]));
    assert!(body.is_valid());
    // Two metres along z from three metres off: how far he comes before his side, .3, is at the wood.
    let walk = |world: &PhysicsWorld, x: f32| {
        world
            .cast_capsule(CapsuleSweep { position: Vec3::new(100.0 + x, 5.9, -3.0), rotation: Quat::IDENTITY, displacement: Vec3::Z * 6.0, half_height: 0.6, radius: 0.3, ignore_body: None })
            .unwrap()
            .map(|hit| (hit.fraction * 6.0, hit.normal))
    };
    let (far, normal) = walk(&world, 0.0).expect("the upright one stops him");
    assert!((far - 2.5).abs() < 0.01 && normal.abs_diff_eq(Vec3::NEG_Z, 0.01), "{far} {normal}");
    assert!((walk(&world, -2.5).expect("the ball too").0 - 2.4).abs() < 0.01);
    assert!(walk(&world, 1.25).is_none(), "between two he goes through");
    // At his height the leaning one is .2 to .8 further along x.
    assert!((walk(&world, 3.0).expect("the leaning one").0 - 2.6).abs() < 0.02);
    assert!(walk(&world, 2.0).is_none_or(|hit| hit.0 > 2.6));
    world.destroy_body(body);
    assert!(walk(&world, 0.0).is_none(), "gone with its body");
    assert!(!world.create_body(wood(Vec::new())).is_valid() && !world.create_body(wood(vec![[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, f32::NAN]])).is_valid());
}
