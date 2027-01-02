//! Pictures by distance (`SOMNIUM_PICTURES_NEAR=1`, 2 Jan 2027): the scan that tells the renderer how near the nearest
//! wearer of each material stands. The renderer holds a streamed picture no sharper than that
//! (`somnium_renderer::picture_levels`).
use super::*;
use std::collections::HashMap;

/// Things looked at in a frame: Sunscar's 23,000 round Monargent take half a second at 60.
const A_FRAME: usize = 800;
/// Metres taken off every distance, and the seconds of the eye's own way: a round takes up to one, a 4K picture a
/// tenth to read.
const MARGIN: f32 = 4.0;
const AHEAD: f32 = 2.0;
/// Metres from where a round began that are a jump, not a way: a new round, all of it in this frame, as the first is.
const JUMP: f32 = 150.0;

/// One round over everything that has a mesh, a part of it a frame.
#[derive(Default)]
pub(crate) struct PictureScan {
    things: Vec<Entity>,
    at: usize,
    /// Material -> the most of its coordinates' units that lie in a radian of the view, turned over: as it should be by
    /// the time the next round has ended, and as the eye has it now.
    needed: HashMap<u32, [f32; 2]>,
    eye: glam::Vec3,
    began: Option<std::time::Instant>,
    margin: f32,
    /// A model came in since the last round began, and whether that round is to look at such a one: until it ends their
    /// pictures are small only because nobody has looked.
    pub(crate) fresh: bool,
    looking: bool,
    pub(crate) told: Option<std::time::Instant>,
}

/// How far `eye` stands from a box that `model` places.
fn distance_to(model: glam::Mat4, (min, max): ([f32; 3], [f32; 3]), eye: glam::Vec3) -> f32 {
    let local = model.inverse().transform_point3(eye);
    let near = local.clamp(glam::Vec3::from(min), glam::Vec3::from(max));
    let away = model.transform_vector3(local - near).length();
    if away.is_finite() { away } else { 0.0 }
}

impl<G: GameApp> Engine<G> {
    /// Once a frame: the next part of the round; at its end the renderer hears what it found.
    pub(super) fn scan_pictures(&mut self, eye: glam::Vec3) {
        let Some((renderer, ctx)) = self.renderer.as_mut().zip(self.render_ctx.as_ref()) else { return };
        let world = &self.world;
        let scan = &mut self.cell_streamer.pictures;
        let at_once = scan.began.is_none() || eye.distance(scan.eye) > JUMP;
        if at_once || scan.at >= scan.things.len() {
            if !at_once {
                renderer.want_pictures(ctx, &scan.needed);
            }
            let seconds = scan.began.map_or(0.0, |began| began.elapsed().as_secs_f32());
            let speed = if at_once || seconds <= 0.0 { 0.0 } else { eye.distance(scan.eye) / seconds };
            scan.things.clear();
            scan.things.extend(world.entities_with::<MeshComponent>());
            scan.needed.clear();
            (scan.at, scan.eye, scan.looking) = (0, eye, std::mem::take(&mut scan.fresh));
            (scan.began, scan.margin) = (Some(std::time::Instant::now()), MARGIN + AHEAD * speed);
            if scan.told.is_none_or(|told| told.elapsed().as_secs() >= 10) {
                scan.told = scan.began;
                let (pictures, held_mib, whole_mib, to_come) = renderer.pictures_told();
                info!(pictures, held_mib, whole_mib, to_come, things = scan.things.len(), "Pictures by distance");
            }
        }
        let end = if at_once { scan.things.len() } else { (scan.at + A_FRAME).min(scan.things.len()) };
        for &entity in &scan.things[scan.at..end] {
            let (Some(mesh), Some(material)) = (world.get::<MeshComponent>(entity), world.get::<MaterialComponent>(entity)) else { continue };
            let geometry = &renderer.geometry;
            let (Some(bounds), Some(uv)) = (geometry.mesh_aabb(mesh.vertex_offset), geometry.mesh_uv_scale(mesh.vertex_offset)) else { continue };
            let Some(model) = world.get::<WorldTransform>(entity).map(|w| w.0).or_else(|| world.get::<Transform>(entity).map(Transform::to_matrix)) else { continue };
            let size = model.x_axis.length().max(model.y_axis.length()).max(model.z_axis.length());
            let away = distance_to(model, bounds, eye);
            let most = scan.needed.entry(material.runtime_id).or_default();
            for (most, away) in most.iter_mut().zip([away - scan.margin, away]) {
                *most = most.max(if uv > 0.0 { size / (uv * away.max(0.1)) } else { 0.0 });
            }
        }
        scan.at = end;
        // What a settled still waits for, beside the cells: a round begun after the last model came in, and its pictures.
        let unseen = scan.fresh || scan.looking;
        self.cell_streamer.queued += usize::from(unseen) + renderer.pictures_told().3;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turned_scaled_wall_is_as_far_as_it_is() {
        let wall = ([-10.0, 0.0, -0.5], [10.0, 5.0, 0.5]);
        let model = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::splat(2.0),
            glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            glam::Vec3::new(100.0, 0.0, 0.0),
        );
        // Turned a quarter, it is 40 m long in z and 2 m thick in x.
        assert!((distance_to(model, wall, glam::Vec3::new(0.0, 1.0, 15.0)) - 99.0).abs() < 1.0e-3);
        assert!(distance_to(model, wall, glam::Vec3::new(100.0, 1.0, 15.0)) < 1.0e-3);
    }
}
