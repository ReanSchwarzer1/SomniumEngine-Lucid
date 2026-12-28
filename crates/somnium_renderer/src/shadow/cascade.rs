//! Cascade shadow map partitioning.
//!
//! Implements the Practical Split Scheme (PSS, Engel 2006) to divide the
//! camera frustum into NUM_CASCADES depth slices, then builds a tight
//! orthographic view-projection matrix for each slice using a bounding
//! sphere for stability and texel-snapping to eliminate shadow-edge shimmer.
//!
//! ## Reference Architecture
//!
//! Cascade partitioning follows the logarithmic-linear blend described in
//! "Cascaded Shadow Maps" (GPU Gems 3, chapter 10) and refined by Microsoft's
//! DirectX SDK shadow mapping sample. The texel-snapping technique is the
//! standard sphere-fitting + grid-alignment approach documented in
//! "Common Techniques to Improve Shadow Depth Maps" (Microsoft DirectX docs).

use super::NUM_CASCADES;
use glam::{Mat4, Vec3, Vec4};

/// Camera near plane (matches hello_engine's perspective_rh near).
pub const CAMERA_NEAR: f32 = 0.1;

/// Maximum shadow distance; geometry beyond this receives no shadow.
pub const SHADOW_DISTANCE: f32 = 100.0;

/// Blend factor for the PSS formula: 0.0 = pure uniform, 1.0 = pure logarithmic.
const LAMBDA: f32 = 0.5;

/// Far tree shadows (Sunscar, 17 Dec 2026), on unless `SOMNIUM_SHADOW_FAR=0`: the last cascade reaches this far
/// (`SOMNIUM_SHADOW_FAR=<metres>` moves it), the third ends at [`SHADOW_DISTANCE`], and every cascade is fitted to its
/// own depths. Before, the slices were fractions of the whole frustum, so with the game's 120 km far plane cascade 0
/// spanned 0.1 m to 15 km and cascades 1..3 lay tens of kilometres out, holding none of their receivers: the raster
/// shadow was one coarse map, and nothing past it. `=0` is that old fit, exactly.
fn far_shadow() -> Option<f32> {
    static FAR: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *FAR.get_or_init(|| match std::env::var("SOMNIUM_SHADOW_FAR").ok().and_then(|v| v.parse::<f32>().ok()) {
        Some(f) if f <= SHADOW_DISTANCE => None,
        Some(f) => Some(f),
        None => Some(400.0),
    })
}

/// The far fit only for a perspective view. An orthographic one (the editor's top, front and side tiles) has near and
/// far quads of one width, so it has no far depth to fit to: the fit's depth range came out empty and every cascade
/// matrix NaN, into the one cascade cache the perspective views share (e84 review #5). It keeps the old constant fit.
fn fitted_far(widening: f32) -> Option<f32> {
    if widening > 1.0 + 1e-3 {
        far_shadow()
    } else {
        None
    }
}

/// `SOMNIUM_CASCADE_STEADY=1` (lane engine, 25 Dec 2026): each slice ends at its own split whatever the camera's near
/// ([`near_half`]; the game's 0.035 m ended the last one at 140 m instead of 400), and each map is centred on a lattice
/// of its texels fixed in the world ([`snap_to_texels`]), so shadow edges neither end early nor crawl. Off, both are as
/// they were in e101.
fn steady_cascades() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_CASCADE_STEADY").as_deref() == Ok("1"));
    *ON
}

/// One point of the camera's frustum, from its NDC position, in world space and f64.
fn unproject(inv_view_proj: glam::DMat4, x: f64, y: f64, z: f64) -> glam::DVec3 {
    let v = inv_view_proj * glam::DVec4::new(x, y, z, 1.0);
    v.truncate() / v.w
}

/// The camera's own near depth and the depth of its NDC z 0.5 quad (about twice the near), read off its frustum: the
/// z 0.5 quad lies `half - near` beyond the near one and is wider by `half / near` (1 for an orthographic view), so the
/// near is that gap over the widening less one. The fit used to take the near to be [`CAMERA_NEAR`] (0.1 m); the
/// game's is 0.035 m, which ended every slice at about 0.35 of its split, the last at 140 m instead of 400 (e84 review
/// #4). Never off the far quad: the renderer builds its view_proj in f32, where with a 0.035 m near and a 120 km far
/// the far plane sits on -1 plus a few ulps, so the far corners came out up to 20% off their depths and moved as the
/// view turned (the review of 286cf86): the slices, the sphere radius and the texel size changed on nearly every frame
/// of a pan, and the shadows swam. The near and z 0.5 quads are well conditioned. In f64: the near quad is a few
/// centimetres wide and may be kilometres from the origin.
fn near_half(inv_view_proj: glam::DMat4) -> (f64, f64) {
    let (n0, n1) = (unproject(inv_view_proj, -1.0, 0.0, 0.0), unproject(inv_view_proj, 1.0, 0.0, 0.0));
    let (h0, h1) = (unproject(inv_view_proj, -1.0, 0.0, 0.5), unproject(inv_view_proj, 1.0, 0.0, 0.5));
    let widening = h0.distance(h1) / n0.distance(n1).max(1e-12);
    let near = ((h0 + h1) * 0.5).distance((n0 + n1) * 0.5) / (widening - 1.0).max(1e-9);
    (near, near * widening)
}

/// The frustum's cross-section at `depth`: each corner on its ray through the near and z 0.5 quads, carried out in f64
/// and only then made f32 (in f32 those two quads' corners, 3.5 cm apart 16 km out, are 2 mm coarse: a 6% error in
/// the ray's direction, 24 m at 400 m).
fn slice_quad(inv_view_proj: glam::DMat4, near: f64, half: f64, depth: f32) -> [Vec3; 4] {
    let t = (f64::from(depth) - near) / (half - near);
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| {
        let a = unproject(inv_view_proj, x, y, 0.0);
        (a + (unproject(inv_view_proj, x, y, 0.5) - a) * t).as_vec3()
    })
}

/// The splits: the third ends at [`SHADOW_DISTANCE`] and the last at `far` when the slices are fitted to their depths.
fn splits_for(far: Option<f32>) -> [f32; NUM_CASCADES] {
    let mut splits = compute_pss_splits(CAMERA_NEAR, SHADOW_DISTANCE);
    if let Some(f) = far {
        splits[2] = SHADOW_DISTANCE;
        splits[3] = f;
    }
    splits
}

/// Extra caster depth on both sides of a cascade receiver slab.
///
/// Low-elevation sunlight can project a kilometre-scale terrain caster into a
/// receiver only tens of metres from the camera. Flax uses the same 1 km
/// extension for its CSM culling volume (`ShadowsPass.cpp::cullRangeExtent`).
const CASTER_DEPTH_EXTENSION: f32 = 1000.0;

/// Per-cascade result: view-projection matrix + view-space far depth.
#[derive(Clone, Copy, Debug)]
pub struct CascadeData {
    /// Combined light view × orthographic projection matrix.
    pub view_proj: Mat4,
    /// View-space depth (positive, from camera) at which this cascade ends.
    pub split_depth: f32,
    /// World-space centre of the fitted receiver sphere.
    ///
    /// The shadow cache quantises this by [`Self::texel_size`] to decide when
    /// camera movement crossed a shadow texel.  It is policy input, not a GPU
    /// layout field.
    pub world_center: Vec3,
    /// World metres represented by one texel in this cascade.
    pub texel_size: f32,
}

impl Default for CascadeData {
    fn default() -> Self {
        Self {
            view_proj: Mat4::IDENTITY,
            split_depth: 0.0,
            world_center: Vec3::ZERO,
            texel_size: 1.0,
        }
    }
}

/// Compute the four cascade VP matrices and split depths from the current frame's camera.
///
/// # Arguments
/// * `light_dir` — World-space direction *toward* the light, normalized.
/// * `inv_view_proj` — Inverse of the camera's (proj × view) matrix.
pub fn compute_cascades(light_dir: Vec3, inv_view_proj: glam::DMat4) -> [CascadeData; NUM_CASCADES] {
    cascades_for(light_dir, inv_view_proj, steady_cascades())
}

fn cascades_for(light_dir: Vec3, inv_view_proj: glam::DMat4, steady: bool) -> [CascadeData; NUM_CASCADES] {
    let (near, half) = near_half(inv_view_proj);
    // The old fit (not `steady`, an orthographic view, or `SOMNIUM_SHADOW_FAR=0`): fractions of the full frustum from
    // CAMERA_NEAR to `span`, lerped between its near and far corners (NDC z ∈ [0, 1] for wgpu), exactly as before.
    let full_corners = frustum_corners_world(inv_view_proj);
    // The camera's far depth: a frustum's far quad is wider than its near quad by far / near.
    let widening = full_corners[4].distance(full_corners[5]) / full_corners[0].distance(full_corners[1]).max(1e-12);
    let far = fitted_far(if steady { (half / near) as f32 } else { widening });
    let splits = splits_for(far);
    let span = if far.is_some() { CAMERA_NEAR * widening } else { SHADOW_DISTANCE };
    let steady_fit = steady && far.is_some();
    let quad = |depth: f32| -> [Vec3; 4] {
        if steady_fit {
            slice_quad(inv_view_proj, near, half, depth)
        } else {
            let t = (depth - CAMERA_NEAR) / (span - CAMERA_NEAR);
            std::array::from_fn(|k| full_corners[k].lerp(full_corners[k + 4], t))
        }
    };
    let lo = if steady_fit { near as f32 } else { CAMERA_NEAR };

    let up = if light_dir.dot(Vec3::Y).abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    let mut cascades = [CascadeData::default(); NUM_CASCADES];

    for i in 0..NUM_CASCADES {
        let near_depth = if i == 0 { lo } else { splits[i - 1] };
        let far_depth = splits[i];
        let (a, b) = (quad(near_depth), quad(far_depth));
        let corners = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];

        let (view_proj, world_center, texel_size) =
            cascade_vp(light_dir, up, &corners, super::CASCADE_SIZE as f32, steady);
        cascades[i].view_proj = view_proj;
        cascades[i].split_depth = far_depth;
        cascades[i].world_center = world_center;
        cascades[i].texel_size = texel_size;
    }

    cascades
}

/// Practical Split Scheme: logarithmic-linear blend of cascade far depths.
fn compute_pss_splits(near: f32, far: f32) -> [f32; NUM_CASCADES] {
    let mut splits = [0.0f32; NUM_CASCADES];
    for i in 0..NUM_CASCADES {
        let frac = (i + 1) as f32 / NUM_CASCADES as f32;
        let uniform = near + (far - near) * frac;
        let log = near * (far / near).powf(frac);
        splits[i] = uniform + LAMBDA * (log - uniform);
    }
    splits
}

/// Extract the 8 corners of the full camera frustum in world space.
///
/// Uses NDC corners with z ∈ [0,1] (wgpu depth convention).
fn frustum_corners_world(inv_view_proj: glam::DMat4) -> [Vec3; 8] {
    let ndc: [[f64; 4]; 8] = [
        [-1.0, -1.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0, 1.0],
        [-1.0, -1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ];
    ndc.map(|n| {
        let v = inv_view_proj * glam::DVec4::new(n[0], n[1], n[2], n[3]);
        (v.truncate() / v.w).as_vec3()
    })
}

/// Build the orthographic view-projection matrix for a single cascade sub-frustum.
///
/// Uses a bounding sphere for stability (avoids scale changes on camera rotation)
/// and snaps the sphere center to the texel grid to eliminate shadow shimmer.
///
/// `all_corners`: the sub-frustum's near quad, then its far quad.
fn cascade_vp(
    light_dir: Vec3,
    up: Vec3,
    all_corners: &[Vec3; 8],
    cascade_resolution: f32,
    steady: bool,
) -> (Mat4, Vec3, f32) {
    // Bounding sphere center and radius.
    let center = all_corners.iter().copied().fold(Vec3::ZERO, |a, c| a + c) / 8.0;
    let radius = all_corners
        .iter()
        .map(|c| (*c - center).length())
        .fold(0.0f32, f32::max);
    let radius = (radius * 16.0).ceil() / 16.0; // round up slightly for safety

    // Light view: look from "above" the center along the light direction.
    //
    // Phase 25M-2B: at low sun angles the sub-frustum's receiver sphere does
    // not contain casters far behind it along the light direction. Extend the
    // depth slab using Flax's kilometre-scale CSM culling range pattern.
    // Frustum corners contain receivers, not off-frustum casters. Projecting
    // those same corners and clamping with `max(radius * 2)` was a no-op: their
    // axial extent cannot exceed the bounding-sphere radius. Extend the light
    // slab explicitly so low-sun terrain casters remain inside it.
    let back = radius * 2.0 + CASTER_DEPTH_EXTENSION;

    let far = back + radius * 2.0 + CASTER_DEPTH_EXTENSION;

    if !steady {
        // As in e101: the centre rounded in the light view built around the centre itself.
        let light_view = Mat4::look_at_rh(center + light_dir * back, center, up);
        let texel_size = 2.0 * radius / cascade_resolution;
        let center_ls = light_view.transform_point3(center);
        let offset_x = (center_ls.x / texel_size).floor() * texel_size - center_ls.x;
        let offset_y = (center_ls.y / texel_size).floor() * texel_size - center_ls.y;
        let light_proj =
            ortho_rh_zo(-radius + offset_x, radius + offset_x, -radius + offset_y, radius + offset_y, 0.0, far);
        return (light_proj * light_view, center, texel_size);
    }

    // Texel snapping: the light view is centred on a lattice point of whole texels fixed in the world, in its own axes,
    // so as the camera moves or turns the map's texels stay put on the ground and shadow edges do not crawl. It used to
    // round the centre in the light view built around the centre itself, where it always sits at (0, 0) give or take
    // rounding: the snap did nothing, or jumped a texel on the rounding's sign (17 Dec). The map spans one texel more
    // than the sphere on each side, so the snap never leaves the sphere's rim outside it.
    let texel_size = 2.0 * radius / (cascade_resolution - 2.0);
    let half = radius + texel_size;
    let snapped = snap_to_texels(center, light_dir, up, texel_size);
    let light_view = Mat4::look_at_rh(snapped + light_dir * back, snapped, up);

    // Orthographic projection in [0,1] depth range (wgpu z convention).
    let light_proj = ortho_rh_zo(-half, half, -half, half, 0.0, far);
    (light_proj * light_view, center, texel_size)
}

/// `center` moved onto the world's lattice of `texel` squares across the light, in the axes `Mat4::look_at_rh` gives a
/// light view looking along `-light_dir` with `up` (so the cache's snapped cells are these squares too). In f64:
/// kilometres out, f32 is millimetres coarse, a tenth of a near cascade's texel.
fn snap_to_texels(center: Vec3, light_dir: Vec3, up: Vec3, texel: f32) -> Vec3 {
    let f = -light_dir.as_dvec3().normalize();
    let s = f.cross(up.as_dvec3()).normalize();
    let u = s.cross(f);
    let (c, t) = (center.as_dvec3(), f64::from(texel));
    let snap = |axis: glam::DVec3| ((c.dot(axis) / t).floor() * t - c.dot(axis)) * axis;
    (c + snap(s) + snap(u)).as_vec3()
}

/// Right-handed orthographic projection mapping z to [0, 1] (wgpu depth convention).
fn ortho_rh_zo(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rcp_w = 1.0 / (right - left);
    let rcp_h = 1.0 / (top - bottom);
    let rcp_d = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(2.0 * rcp_w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rcp_h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, rcp_d, 0.0),
        Vec4::new(
            -(left + right) * rcp_w,
            -(bottom + top) * rcp_h,
            near * rcp_d,
            1.0,
        ),
    )
}

#[cfg(test)]
mod far_shadow_tests {
    use super::*;

    /// The view_proj as the renderer builds it: in f32, absolute, the game's 120 km far plane, then inverted in f64.
    fn game_inverse(eye: Vec3, forward: Vec3, near: f32) -> glam::DMat4 {
        let proj = Mat4::perspective_rh(55f32.to_radians(), 16.0 / 9.0, near, 120_000.0);
        (proj * Mat4::look_at_rh(eye, eye + forward, Vec3::Y)).as_dmat4().inverse()
    }

    /// Each cascade's slice ends at its own split, every corner of it, at hello_engine's 0.1 m near and at the game's
    /// 0.035 m (review #4: there they ended at about 0.35 of it), from an eye 16 km out; the old fit is kept behind
    /// `SOMNIUM_SHADOW_FAR=0`.
    #[test]
    fn slices_end_at_their_splits() {
        let eye = Vec3::new(-15_982.0, 240.0, -1_044.0);
        let forward = Vec3::new(0.6, -0.05, 0.8).normalize();
        for near in [0.1f32, 0.035] {
            let inv = game_inverse(eye, forward, near);
            let (n, half) = near_half(inv);
            assert!((n - f64::from(near)).abs() < f64::from(near) * 0.05, "near {near}: read as {n}");
            let splits = splits_for(fitted_far((half / n) as f32).map(|_| 400.0));
            assert_eq!((splits[2], splits[3]), (SHADOW_DISTANCE, 400.0));
            for s in splits {
                for corner in slice_quad(inv, n, half, s) {
                    let depth = (corner - eye).dot(forward);
                    assert!((depth - s).abs() < s * 1e-3 + 0.01, "near {near}: split {s}, a corner at {depth}");
                }
            }
        }
        assert_eq!(splits_for(None), compute_pss_splits(CAMERA_NEAR, SHADOW_DISTANCE));
    }

    /// Through a slow pan (3 degrees in 0.01 degree steps, 16 km out, the game's near) each cascade keeps its sphere,
    /// so its texel size, give or take the radius's 1/16 m rounding: read off the f32 far quad, cascade 3's radius took
    /// 178 values in the same pan and its slices ended up to 6% off their splits, so the shadows swam as the view
    /// turned (the review of 286cf86, 17 Dec).
    #[test]
    fn the_fit_holds_still_through_a_pan() {
        let eye = Vec3::new(-15_982.0, 240.0, -1_044.0);
        let light = Vec3::new(0.5, 0.3, -0.4).normalize();
        let mut texels: [Vec<f32>; NUM_CASCADES] = Default::default();
        for k in 0..300 {
            let (yaw, pitch) = ((52.5 + 0.01 * k as f32).to_radians(), (-3f32).to_radians());
            let forward = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
            for (i, c) in cascades_for(light, game_inverse(eye, forward, 0.035), true).iter().enumerate() {
                texels[i].push(c.texel_size);
            }
        }
        for (i, t) in texels.iter_mut().enumerate() {
            t.sort_by(f32::total_cmp);
            t.dedup();
            assert!(t.len() <= 2, "cascade {i} took {} texel sizes: {t:?}", t.len());
        }
    }

    /// Each cascade's map is centred on the world's lattice of its texels, wherever the camera stands and looks, so
    /// its texels stay put on the ground as the camera moves (17 Dec: the snap was a no-op, so they crawled with it).
    #[test]
    fn texels_stay_put_on_the_ground() {
        let light = Vec3::new(0.5, 0.3, -0.4).normalize();
        let f = -light.as_dvec3();
        let s = f.cross(glam::DVec3::Y).normalize();
        let u = s.cross(f);
        let eye = Vec3::new(-15_982.0, 240.0, -1_044.0);
        for (step, turn) in [(0.0, 0.0), (0.3, 0.4), (1.7, 0.9), (4.1, 2.3)] {
            let yaw = (52.5f32 + turn).to_radians();
            let inv = game_inverse(eye + Vec3::new(step, 0.0, -0.6 * step), Vec3::new(yaw.sin(), -0.05, yaw.cos()), 0.035);
            for (i, c) in cascades_for(light, inv, true).iter().enumerate() {
                let middle = c.view_proj.as_dmat4().inverse().project_point3(glam::DVec3::new(0.0, 0.0, 0.5));
                for axis in [s, u] {
                    let n = middle.dot(axis) / f64::from(c.texel_size);
                    assert!((n - n.round()).abs() < 0.15, "cascade {i}: the map's middle {n} texels along an axis");
                }
            }
        }
        let snapped = snap_to_texels(Vec3::new(-15_700.3, 231.7, -820.9), light, Vec3::Y, 0.4375);
        let d = snapped.as_dvec3() - glam::DVec3::new(-15_700.3, 231.7, -820.9);
        assert!(d.dot(f).abs() < 2e-3 && d.dot(s).abs() < 0.4375 && d.dot(u).abs() < 0.4375, "moved {d}");
    }

    /// An orthographic view (the editor's top, front and side tiles) gets finite cascades, the old fit's (review #5:
    /// they were all NaN), and a perspective one still gets the far fit.
    #[test]
    fn orthographic_view_keeps_the_old_fit() {
        let view = glam::DMat4::look_at_rh(glam::DVec3::new(0.0, 500.0, 0.0), glam::DVec3::ZERO, glam::DVec3::Z);
        let ortho = glam::DMat4::orthographic_rh(-200.0, 200.0, -120.0, 120.0, 0.1, 2000.0) * view;
        let light = Vec3::new(0.3, 0.8, 0.2).normalize();
        for c in compute_cascades(light, ortho.inverse()) {
            assert!(c.view_proj.is_finite() && c.world_center.is_finite() && c.texel_size.is_finite(), "{c:?}");
        }
        let corners = frustum_corners_world(ortho.inverse());
        assert_eq!(fitted_far(corners[4].distance(corners[5]) / corners[0].distance(corners[1])), None);
        assert_eq!(fitted_far(120_000.0 / 0.035), far_shadow());
        let persp = glam::DMat4::perspective_rh(55f64.to_radians(), 16.0 / 9.0, 0.1, 120_000.0) * view;
        for c in compute_cascades(light, persp.inverse()) {
            assert!(c.view_proj.is_finite(), "{c:?}");
        }
    }
}
