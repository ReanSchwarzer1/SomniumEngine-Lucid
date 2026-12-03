use glam::Vec3;

/// Configuration for the physics simulation.
#[derive(Debug, Clone)]
pub struct PhysicsConfig {
    /// Gravity vector. Default is (0, -9.81, 0).
    pub gravity: Vec3,
    /// Maximum number of bodies in the simulation.
    pub max_bodies: u32,
    /// Maximum number of body pairs in the broadphase.
    pub max_body_pairs: u32,
    /// Maximum number of contact constraints.
    pub max_contact_constraints: u32,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            // A dressed town is ~1,200 static solids before any dynamic body.
            // At 1,024 every body past the cap was silently refused, so doors
            // and walls late in the scene had no collision at all.
            // Sunscar's Celestine loads ~2,900 buildings with ~18,100 collider boxes (3 Dec film): at 16,384
            // the terrain tiles' own ground was refused. 65,536 costs Jolt about 12 MB of CPU memory.
            max_bodies: 65536,
            max_body_pairs: 16384,
            max_contact_constraints: 8192,
        }
    }
}
