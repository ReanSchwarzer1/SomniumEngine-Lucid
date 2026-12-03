//! The tree renderer's level rule (`pass/tree.rs`; Sunscar, 3 Dec 2026), in one place: `shaders/tree_select.wgsl`
//! is a transliteration of this file, and the cook (`tools/tree_hier.py` in the game) checks its output with the
//! same maths.
//!
//! A tree's cooked hierarchy is tree -> groups -> pieces. Every form of it has an error in metres (how far its
//! surface lies from the full mesh's) and a bounding sphere. A form is fine enough for an eye when its error,
//! seen from the nearest point of its sphere, spans no more than a threshold of pixels. The tree's own record
//! stores its whole-tree forms, coarsest first (voxel grids, then the far mesh whole), so the GPU can pick one as
//! soon as it has tested the tree: the first that is fine enough is drawn, and it is what walking the groups would
//! have drawn ([`stored_level`]'s test).
//!
//! Hand-overs are dithered, so every form has a share between 0 and 1 ([`share`]): a coarser form comes in across
//! the last [`BAND`] of the threshold, after it has become fine enough, while the finer one beside it goes out by
//! the same share.

/// Nearest a sphere's surface is taken to be, metres: an eye inside a crown does not divide by zero.
pub const ZNEAR: f32 = 0.1;
/// A form comes in between `px * (1 - BAND)` and `px` of projected error.
pub const BAND: f32 = 0.1;

/// Pixels an error of `error` metres spans seen from `eye`, for a form inside the sphere (`centre`, `radius`), all
/// in world metres. `k` is pixels per metre at one metre: the projection's `[1][1]` times half the view's height.
#[must_use]
pub fn projected(error: f32, centre: [f32; 3], radius: f32, eye: [f32; 3], k: f32) -> f32 {
    let d = [centre[0] - eye[0], centre[1] - eye[1], centre[2] - eye[2]];
    let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    error * k / (distance - radius).max(ZNEAR)
}

/// How much of a form shows when its error projects to `rho` pixels under threshold `px`, in steps of 1/255 as the
/// instance's word carries it: 0 while it is too coarse, 255 once it is the whole picture.
#[must_use]
pub fn share(rho: f32, px: f32) -> u32 {
    (((px - rho) / (px * BAND)).clamp(0.0, 1.0) * 255.0 + 0.5) as u32
}

/// The whole-tree form to draw: `(level, share)`, `level` an index into `errors` (the stored levels' errors,
/// coarsest first, in world metres), or `errors.len()` when none will do and the groups are walked.
///
/// With a share under 255 the next finer form shows the rest: the next stored level, or the walk after the last.
/// `l1_last`: the last stored level is the far mesh whole, the same triangles the walk draws group by group; it is
/// taken only at a full share, when every group has settled on its own piece of it ([`group_share`]), so going
/// between the walk and it changes no pixel and needs no dither.
#[must_use]
pub fn stored_level(errors: &[f32], l1_last: bool, centre: [f32; 3], radius: f32, eye: [f32; 3], k: f32, px: f32) -> (usize, u32) {
    for (level, &error) in errors.iter().enumerate() {
        let q = share(projected(error, centre, radius, eye, k), px);
        if q == 0 {
            continue;
        }
        if l1_last && level + 1 == errors.len() && q < 255 {
            break;
        }
        return (level, q);
    }
    (errors.len(), 255)
}

/// The walk at one group: the share of its piece of the far mesh (the rest is its pieces of the full mesh).
#[must_use]
pub fn group_share(error: f32, centre: [f32; 3], radius: f32, eye: [f32; 3], k: f32, px: f32) -> u32 {
    share(projected(error, centre, radius, eye, k), px)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator, so the test needs no crate: the same numbers every run.
    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn within(&mut self, radius: f32) -> [f32; 3] {
            loop {
                let p = [self.unit() * 2.0 - 1.0, self.unit() * 2.0 - 1.0, self.unit() * 2.0 - 1.0];
                if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1.0 {
                    return [p[0] * radius, p[1] * radius, p[2] * radius];
                }
            }
        }
    }

    const K: f32 = 935.0;
    const PX: f32 = 3.0;

    #[test]
    fn the_stored_far_mesh_is_what_the_walk_draws() {
        // The developer's shortcut: a stored level drawn directly "gets the same result it would have picked by
        // walking the hierarchy". For the far mesh whole that is exact: wherever it is taken, every group's walk
        // draws its own piece of the far mesh at a full share and nothing of the full mesh.
        let mut r = Lcg(7);
        let mut taken = 0;
        for _ in 0..400 {
            let radius = 3.0 + r.unit() * 6.0;
            let l1 = 0.08 + r.unit() * 0.25;
            let errors = [radius * 0.5, radius * 0.25, radius * 0.125, radius * 0.0625, l1.min(radius * 0.0625 * (1.0 - BAND))];
            // Groups lie inside the tree's sphere and their errors are no larger than the tree's: what the cook
            // writes (`tree_hier.py --check`: spheres nested, errors falling).
            let groups: Vec<([f32; 3], f32, f32)> = (0..8)
                .map(|_| {
                    let gr = radius * (0.2 + r.unit() * 0.3);
                    (r.within(radius - gr), gr, errors[4] * (0.3 + 0.7 * r.unit()))
                })
                .collect();
            for _ in 0..50 {
                let far = radius + 1.0 + r.unit() * 400.0;
                let dir = r.within(1.0);
                let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-3);
                let eye = [dir[0] / len * far, dir[1] / len * far, dir[2] / len * far];
                let (level, q) = stored_level(&errors, true, [0.0; 3], radius, eye, K, PX);
                if level == 4 {
                    taken += 1;
                    assert_eq!(q, 255);
                    for &(centre, gr, error) in &groups {
                        assert_eq!(group_share(error, centre, gr, eye, K, PX), 255, "a group still shows full mesh");
                    }
                }
            }
        }
        assert!(taken > 500, "the far mesh was taken {taken} times: the test saw too little");
    }

    #[test]
    fn a_coarser_level_comes_in_only_beside_a_settled_finer_one() {
        // While level c shows a part share, the next finer stored level shows the rest: it must be whole there
        // itself (a third form in the mix could not be dithered), which holds while each error is at most
        // (1 - BAND) of the one before; `pass/tree.rs` drops a far mesh that is not.
        let mut r = Lcg(11);
        for _ in 0..20_000 {
            let radius = 2.0 + r.unit() * 8.0;
            let errors = [radius * 0.5, radius * 0.25, radius * 0.125, radius * 0.0625, radius * 0.0625 * (1.0 - BAND)];
            let eye = [radius + 1.0 + r.unit() * 3000.0, 0.0, 0.0];
            let (level, q) = stored_level(&errors, true, [0.0; 3], radius, eye, K, PX);
            if level + 1 < errors.len() && q < 255 {
                let finer = share(projected(errors[level + 1], [0.0; 3], radius, eye, K), PX);
                assert_eq!(finer, 255, "level {level} at share {q} beside a finer level at {finer}");
            }
        }
    }

    #[test]
    fn stepping_back_never_picks_a_finer_level() {
        let errors = [3.36, 1.68, 0.84, 0.42, 0.171];
        let mut last = errors.len();
        for step in 0..4000 {
            let eye = [7.0 + step as f32 * 0.5, 0.0, 0.0];
            let (level, _) = stored_level(&errors, true, [0.0; 3], 6.7, eye, K, PX);
            assert!(level <= last, "at {} m level {level} after {last}", eye[0]);
            last = level;
        }
        assert_eq!(last, 0, "two kilometres off the coarsest grid draws");
    }
}
