//! A body Jolt refused (past `max_bodies`) comes back as `BodyId::INVALID`, and destroying it later must be a
//! no-op: Jolt asserts `inIdx < mSize` on it (0x80000003), the crash of the 3 Dec film's Celestine launch, when a
//! terrain tile whose ground had been refused was retired. One test: Jolt's factory is process-wide.

use glam::Vec3;
use somnium_physics::body::{BodyId, MotionType, RigidBodyDescriptor};
use somnium_physics::config::PhysicsConfig;
use somnium_physics::layer::LAYER_NON_MOVING;
use somnium_physics::shape::ColliderShape;
use somnium_physics::world::PhysicsWorld;

#[test]
fn refused_bodies_destroy_quietly() {
    let mut world = PhysicsWorld::new(PhysicsConfig { max_bodies: 4, ..PhysicsConfig::default() });
    let bodies: Vec<BodyId> = (0..6)
        .map(|i| {
            world.create_body(RigidBodyDescriptor {
                shape: ColliderShape::Box { half_extents: Vec3::splat(0.5) },
                position: Vec3::new(i as f32 * 2.0, 0.0, 0.0),
                motion_type: MotionType::Static,
                object_layer: LAYER_NON_MOVING,
                ..Default::default()
            })
        })
        .collect();
    assert_eq!(bodies.iter().filter(|b| b.is_valid()).count(), 4, "the cap holds four");
    for b in bodies.iter().filter(|b| !b.is_valid()) {
        world.remove_body(*b);
    }
    for b in bodies {
        world.destroy_body(b);
    }
    // The freed slots take new bodies again.
    let again = world.create_body(RigidBodyDescriptor {
        shape: ColliderShape::Box { half_extents: Vec3::splat(0.5) },
        motion_type: MotionType::Static,
        object_layer: LAYER_NON_MOVING,
        ..Default::default()
    });
    assert!(again.is_valid());
    world.destroy_body(again);
    drop(world);

    // The default cap holds Celestine at the film's peak: 18,118 building boxes plus a margin (20,000), all given.
    let mut city = PhysicsWorld::new(PhysicsConfig::default());
    let boxes: Vec<BodyId> = (0..20_000)
        .map(|i| {
            city.create_body(RigidBodyDescriptor {
                shape: ColliderShape::Box { half_extents: Vec3::new(2.0, 3.0, 0.3) },
                position: Vec3::new((i % 200) as f32 * 5.0, 0.0, (i / 200) as f32 * 5.0),
                motion_type: MotionType::Static,
                object_layer: LAYER_NON_MOVING,
                ..Default::default()
            })
        })
        .collect();
    assert!(boxes.iter().all(|b| b.is_valid()), "the default cap refused a city box");
    city.optimize_broad_phase();
    for b in boxes {
        city.destroy_body(b);
    }
}
