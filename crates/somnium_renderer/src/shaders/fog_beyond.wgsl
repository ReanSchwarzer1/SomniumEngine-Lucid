// The height fog past the froxel volume. The including module declares `volumetric_range` (`VolumetricRange`) and a
// `view` with a `camera_pos`: shading.wgsl and star.wgsl.

/// The height fog's optical depth along `dir` from the volume's range on for `beyond` metres: its exponential
/// integrated exactly, and only under its flat top where it has one (valley fog: a ridge above the top stands clear,
/// and so does the sky over it). With no top this is the integral it always was.
fn fog_depth_beyond(dir: vec3<f32>, beyond: f32) -> f32 {
    let fog = volumetric_range.a.y;
    if fog <= 0.0 || beyond <= 0.0 {
        return 0.0;
    }
    let falloff = max(volumetric_range.a.z, 1.0);
    let base = volumetric_range.a.w;
    let top = volumetric_range.b.x + 0.5 * volumetric_range.b.y;
    let y0 = view.camera_pos.y + dir.y * volumetric_range.a.x;
    var enters = 0.0;
    var leaves = beyond;
    if volumetric_range.b.x > base {
        if abs(dir.y) > 1e-5 {
            let crossing = (top - y0) / dir.y;
            if dir.y > 0.0 {
                leaves = min(leaves, max(crossing, 0.0));
            } else {
                enters = max(crossing, 0.0);
            }
        } else if y0 > top {
            return 0.0;
        }
    }
    let run = leaves - enters;
    if run <= 0.0 {
        return 0.0;
    }
    let start = fog * exp(-max(y0 + dir.y * enters - base, 0.0) / falloff);
    let k = clamp(dir.y * run / falloff, -20.0, 20.0);
    return start * select(run * (1.0 - exp(-k)) / k, run, abs(k) < 1e-3);
}
