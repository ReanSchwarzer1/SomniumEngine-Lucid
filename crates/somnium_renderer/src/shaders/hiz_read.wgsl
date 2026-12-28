// How far the depth pyramid's furthest recorded surface is over a screen box `lo`..`hi` (0 to 1): what the occlusion
// tests of cull.wgsl, tree_select.wgsl and grass_gen.wgsl ask. The module declares `hiz`; `size` is level 0's.

/// `SOMNIUM_HIZ_WHOLE=1` (lane engine, 26 Dec 2026, found by places-deep): every texel under the box is read. A box is
/// up to two texels long at the level chosen, so off a texel's edge it lies on three, and the middle one was never
/// read: a wall seen through a doorway, near rock left and right of it, was judged hidden. The texels are the
/// pyramid's own too (`lo * dims` stretched a level whose size was rounded down), and a box over the strip such a
/// level leaves out counts as seen.
const HIZ_WHOLE: bool = false;

fn hiz_furthest(lo: vec2<f32>, hi: vec2<f32>, size: vec2<f32>, mips: i32) -> f32 {
    let extent = max(max((hi.x - lo.x) * size.x, (hi.y - lo.y) * size.y), 1.0);
    let level = clamp(i32(ceil(log2(extent))) - 1, 0, mips - 1);
    let dims = vec2<i32>(textureDimensions(hiz, level));
    var furthest = 1.0;
    if HIZ_WHOLE {
        let last = vec2<i32>(size) - vec2<i32>(1);
        let t0 = min(vec2<i32>(lo * size), last) >> vec2<u32>(u32(level));
        let t1 = min(vec2<i32>(hi * size), last) >> vec2<u32>(u32(level));
        if any(t1 >= dims) {
            return 0.0;
        }
        for (var y = t0.y; y <= t1.y; y = y + 1) {
            for (var x = t0.x; x <= t1.x; x = x + 1) {
                furthest = min(furthest, textureLoad(hiz, vec2<i32>(x, y), level).r);
            }
        }
        return furthest;
    }
    let grid = vec2<f32>(dims);
    let t0 = vec2<i32>(clamp(lo * grid, vec2<f32>(0.0), grid - vec2<f32>(1.0)));
    let t1 = vec2<i32>(clamp(hi * grid, vec2<f32>(0.0), grid - vec2<f32>(1.0)));
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t0.x, t0.y), level).r);
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t1.x, t0.y), level).r);
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t0.x, t1.y), level).r);
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t1.x, t1.y), level).r);
    return furthest;
}
