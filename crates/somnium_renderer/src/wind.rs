//! Foliage wind: the per-frame uniform and a CPU mirror of `wind.wgsl`.
//!
//! Plants sway by displacing their vertices in world space, in every pass that
//! positions geometry — the visibility raster, the shadow cascades, the shading
//! pass's triangle reconstruction and the velocity pass — so the pixel that is
//! shaded, the shadow it casts and the motion vector TAA and motion blur read
//! all agree. Nothing is simulated and nothing is written per entity: the whole
//! of the state is one `vec4` in the view buffer and two numbers on each
//! material (glTF extras `somnium_wind_bend`, `somnium_wind_flutter`).
//!
//! The displacement is a function of the vertex's height above its instance's
//! pivot (the plant's base), so a trunk and the needles on it bend together
//! when both materials carry the same `bend`:
//!
//! - **bend** is a cantilever lean, `bend * h²` metres, downwind, with a slow
//!   sway round it and gust fronts that travel across the stand at the wind's
//!   heading. A pine leans a few tens of centimetres at its top; a fern a few
//!   centimetres at its tips.
//! - **flutter** is fast, small motion decorrelated by world position: needles,
//!   leaves and grass blades, never the trunk.
//!
//! Ray-traced acceleration structures keep the rest pose; the amplitude is
//! small and fades out by [`FoliageWind::fade_distance`], so traced shadows and
//! GI do not shimmer against the raster.
//!
//! This file is the CPU twin of `shaders/wind.wgsl` and the tests pin the
//! properties both must have. Change them together.

use glam::{Vec2, Vec3};

/// What `set_foliage_wind` stores: the scene's one wind (from `somnium.Weather`)
/// and how strongly plants answer it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoliageWind {
    /// Wind velocity over the ground, metres per second (x, z).
    pub vector: [f32; 2],
    /// Authored sway multiplier (`Weather.foliage_sway`) times the graphics
    /// preset's gate. Zero stills every plant.
    pub strength: f32,
    /// Beyond this horizontal distance from the camera plants are still; the
    /// last third of it fades.
    pub fade_distance: f32,
}

impl Default for FoliageWind {
    fn default() -> Self {
        Self {
            vector: [0.0, 0.0],
            strength: 0.0,
            fade_distance: DEFAULT_FADE_DISTANCE,
        }
    }
}

/// Metres. Only the plants round the player move: past 30 m a lean of a few
/// centimetres still crawls at 1440p, and in a dense wood it read as the whole
/// far stand wobbling.
pub const DEFAULT_FADE_DISTANCE: f32 = 30.0;

impl FoliageWind {
    /// The `wind` vec4 as the shaders read it.
    #[must_use]
    pub fn uniform(&self) -> [f32; 4] {
        [
            self.vector[0],
            self.vector[1],
            self.strength.max(0.0),
            self.fade_distance.max(1.0),
        ]
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A plant's sway phase, `wind.wgsl`'s `wind_phase`: an integer hash of its pivot to 1/64 m. The old sine hash lined
/// tufts up in rows kilometres from the origin.
fn phase(pivot: Vec3) -> f32 {
    let (cx, cz) = ((pivot.x * 64.0).floor() as i32 as u32, (pivot.z * 64.0).floor() as i32 as u32);
    let mut h = cx.wrapping_mul(0x8da6_b343) ^ cz.wrapping_mul(0xd816_3841);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    (h >> 8) as f32 * (std::f32::consts::TAU / 16_777_216.0)
}

/// Displacement of a vertex at world `p` on a plant standing at `pivot`.
/// Mirrors `wind_offset` in `wind.wgsl` term for term.
#[must_use]
pub fn offset(
    p: Vec3,
    pivot: Vec3,
    bend: f32,
    flutter: f32,
    time: f32,
    wind: [f32; 4],
    camera: Vec3,
) -> Vec3 {
    let velocity = Vec2::new(wind[0], wind[1]);
    let speed = velocity.length();
    if (bend <= 0.0 && flutter <= 0.0) || speed < 0.01 || wind[2] <= 0.0 {
        return Vec3::ZERO;
    }
    let fade = 1.0
        - smoothstep(
            wind[3] * 0.65,
            wind[3],
            Vec2::new(p.x - camera.x, p.z - camera.z).length(),
        );
    if fade <= 0.0 {
        return Vec3::ZERO;
    }
    let dir = velocity / speed;
    let h = (p.y - pivot.y).max(0.0);
    let phase = phase(pivot);
    // Gust fronts travel downwind across the stand at about 10 m/s.
    let front = (pivot.x * dir.x + pivot.z * dir.y) * 0.09 - time * 0.9;
    let gust = 0.55 + 0.45 * (0.5 + 0.5 * front.sin()) * (0.6 + 0.4 * (time * 0.37 + phase).sin());
    // Drag grows with speed and saturates: a gale does not lay a pine flat.
    let gale = ((speed - 9.0) * 0.1).clamp(0.0, 1.7);
    let drag = (speed * 0.22).min(1.6) + gale;
    let sway = 0.7 + 0.3 * (time * 0.9 + phase).sin() + 0.09 * gale * (time * 3.1 + phase * 2.0).sin();
    let turn = 0.7 * (phase * 3.7).sin();
    let own = Vec2::new(dir.x * turn.cos() - dir.y * turn.sin(), dir.x * turn.sin() + dir.y * turn.cos());
    let lean = (bend * h * h * drag * gust * sway * (0.75 + 0.25 * (phase * 2.3).cos())).min(0.7 * h);
    let mut out = Vec3::new(own.x * lean, 0.0, own.y * lean);
    // A bent stem keeps its length, so its tip drops as it leans.
    out.y = -0.5 * lean * lean / h.max(0.25);
    let q = (p - pivot) * 1.7;
    let f = flutter * drag * (h * 2.0).clamp(0.0, 1.0) * (0.5 + 0.5 * gust);
    out += Vec3::new(
        (time * 5.3 + q.x + q.y * 0.7 + phase).sin(),
        0.6 * (time * 6.7 + q.z * 1.3 + q.x * 0.5 + phase * 1.7).sin(),
        (time * 4.9 + q.y + q.z + phase * 2.3).sin(),
    ) * f;
    out * (fade * wind[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    const BREEZE: [f32; 4] = [0.0, 4.0, 1.0, DEFAULT_FADE_DISTANCE];

    fn at(h: f32, bend: f32, flutter: f32, t: f32) -> Vec3 {
        offset(Vec3::new(3.0, h, 2.0), Vec3::new(3.0, 0.0, 2.0), bend, flutter, t, BREEZE, Vec3::ZERO)
    }

    #[test]
    fn the_base_of_a_plant_never_moves() {
        for t in [0.0, 1.3, 7.9] {
            assert!(at(0.0, 0.0004, 0.03, t).length() < 1e-6);
        }
    }

    #[test]
    fn a_tree_leans_downwind_more_the_higher_you_look() {
        let low = at(5.0, 0.00035, 0.0, 2.0);
        let top = at(28.0, 0.00035, 0.0, 2.0);
        assert!(top.z > low.z && low.z > 0.0, "{low} {top}");
        // A mature pine in a breeze: tens of centimetres, not metres.
        assert!(top.z > 0.04 && top.z < 0.6, "{top}");
    }

    #[test]
    fn it_moves_over_time() {
        let a = at(20.0, 0.00035, 0.02, 1.0);
        let b = at(20.0, 0.00035, 0.02, 1.5);
        assert!((a - b).length() > 1e-3);
    }

    #[test]
    fn no_wind_no_strength_or_no_authored_response_is_still() {
        let still = [0.0, 0.0, 1.0, DEFAULT_FADE_DISTANCE];
        let off = [0.0, 4.0, 0.0, DEFAULT_FADE_DISTANCE];
        let p = Vec3::new(0.0, 10.0, 0.0);
        assert_eq!(offset(p, Vec3::ZERO, 0.001, 0.02, 3.0, still, Vec3::ZERO), Vec3::ZERO);
        assert_eq!(offset(p, Vec3::ZERO, 0.001, 0.02, 3.0, off, Vec3::ZERO), Vec3::ZERO);
        assert_eq!(offset(p, Vec3::ZERO, 0.0, 0.0, 3.0, BREEZE, Vec3::ZERO), Vec3::ZERO);
    }

    #[test]
    fn plants_beyond_the_fade_distance_are_still() {
        let far = Vec3::new(0.0, 0.0, DEFAULT_FADE_DISTANCE + 1.0);
        let p = far + Vec3::Y * 10.0;
        assert_eq!(offset(p, far, 0.001, 0.02, 3.0, BREEZE, Vec3::ZERO), Vec3::ZERO);
    }

    #[test]
    fn the_uniform_is_what_the_shader_reads() {
        let w = FoliageWind {
            vector: [1.5, -2.0],
            strength: 0.8,
            fade_distance: 40.0,
        };
        assert_eq!(w.uniform(), [1.5, -2.0, 0.8, 40.0]);
        assert_eq!(FoliageWind::default().uniform()[2], 0.0);
    }

    #[test]
    fn tufts_far_from_the_origin_sway_out_of_step() {
        // 400 tufts 30 cm apart along x, 13.9 km out (Sunscar's pasture): neighbours' phases as unrelated as chance.
        let phases: Vec<f32> = (0..400).map(|i| phase(Vec3::new(-13860.0 + i as f32 * 0.3, 15.0, 360.0))).collect();
        let mean_step = phases.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / 399.0;
        // Independent uniform phases on 0..2pi differ by 2pi/3 on average.
        assert!((mean_step - std::f32::consts::TAU / 3.0).abs() < 0.35, "{mean_step}");
        assert!(phases.iter().all(|p| (0.0..std::f32::consts::TAU).contains(p)));
        assert_eq!(phase(Vec3::new(5.0, 0.0, 7.0)), phase(Vec3::new(5.0, 9.0, 7.0)), "height is no part of it");
    }

    #[test]
    fn tufts_in_a_line_along_x_flutter_out_of_step() {
        // Flutter alone (no bend), a tuft's tip 0.4 m up, tufts 0.3 m apart along x at one z, 13.9 km out: their sideways
        // (z) flutter must not move together, or the field shows rows along x.
        let wind = [0.0, 4.0, 1.0, DEFAULT_FADE_DISTANCE];
        let z_at = |i: usize, t: f32| {
            let pivot = Vec3::new(-13860.0 + i as f32 * 0.3, 15.0, 360.0);
            offset(pivot + Vec3::Y * 0.4, pivot, 0.0, 0.2, t, wind, pivot).z
        };
        let (a, b): (Vec<f32>, Vec<f32>) = (0..300).map(|i| (z_at(i, 1.0), z_at(i + 1, 1.0))).unzip();
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let (ma, mb) = (mean(&a), mean(&b));
        let cov: f32 = a.iter().zip(&b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f32>();
        let var = |v: &[f32], m: f32| v.iter().map(|x| (x - m) * (x - m)).sum::<f32>().sqrt();
        let corr = cov / (var(&a, ma) * var(&b, mb));
        assert!(corr.abs() < 0.3, "neighbours' sideways flutter correlate {corr}");
    }

    #[test]
    fn plants_lean_downwind_each_its_own_way() {
        // Forty tufts in a row: every lean has a downwind part, and their directions spread rather than all agreeing.
        let angles: Vec<f32> = (0..40)
            .map(|i| {
                let pivot = Vec3::new(-13860.0 + i as f32 * 0.7, 15.0, 360.0);
                let o = offset(pivot + Vec3::Y * 0.5, pivot, 0.6, 0.0, 1.0, BREEZE, pivot);
                assert!(o.z > 0.0, "downwind (+z) for every plant: {o}");
                o.x.atan2(o.z)
            })
            .collect();
        let spread = angles.iter().cloned().fold(f32::MIN, f32::max) - angles.iter().cloned().fold(f32::MAX, f32::min);
        assert!(spread > 0.8, "directions spread {spread} rad");
        assert!(angles.iter().all(|a| a.abs() < 0.75), "within about 40 degrees of downwind");
    }
}
