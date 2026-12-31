// Somnium Engine — one GPU grass blade: its record and its triangles (Sunscar, 19 Nov 2026; `grass.rs`).
//
// A blade lives in one slot of the shared vertex pool: eight f32s, the size of one `Vertex`. Each is a real number or
// an integer under 2^24, which an f32 holds exactly, so no pass bitcasts a float a driver may have flushed as a
// denormal on the way through a register. grass_gen.wgsl writes them; the grass draw (grass_vis.wgsl) and every pass
// that rebuilds a surface from the visibility buffer (shading, velocity, ReSTIR GI, lighting extra, the path tracer)
// read them through `grass_strip_vertex`, so a blade is shaded, lit and moved exactly where it was drawn.
//
//   0..2  root, world xyz
//   3     height (m)
//   4     width (m), already widened for its distance
//   5     facing (16 bits, a turn) | lean (8 bits, 0..90 degrees) << 16
//   6     colour, the square root of linear albedo in 8 bits each: r | g << 8 | b << 16
//   7     bend (6 bits) | stiffness (4) << 6 | root occlusion (4) << 10 | segments - 1 (2) << 14 | seed (8) << 16
//         (segments 4: a tiller, leaves from one root, one triangle each: `grass_corner`)
//
// Two flags ride on signs, so the record stays real numbers (3 Dec 2026, `SOMNIUM_GRASS_REAL`): height < 0 is a seed
// stem with a head (its top segment widened), width < 0 a blade grown with the variation on (its own taper, the gust
// field). `SOMNIUM_GRASS_REAL=0` writes both positive: the blade is built exactly as before.
//
// The visibility buffer names a blade's triangle as (grass instance + 1, slot << 3 | triangle).
// A blade of S segments is a strip of 2S + 1 points (pairs up the blade, one at the tip): 2S - 1 triangles, triangle
// k on points k, k + 1, k + 2. Its winding alternates; the blade is two-sided.

//!include "wind.wgsl"

const GRASS_TRI_BITS: u32 = 3u;

/// `SOMNIUM_GRASS_FAR=1` (light_switches.rs; lane program, 31 Dec 2026). Past some 15 m a lone blade, widened to hold the
/// cover, was one triangle wider than it is tall (a hand wide at 40 m, a metre at 100), and lit as if it stood on level
/// ground, so on a slope turned from the sun every far blade shone. Now a one-segment record is a tuft of three narrow
/// leaves, and each record carries the slope it stands on, which the sward's light is taken from far off.
/// The record's word 5 is then facing (8 bits) | lean (6) << 8 | the ground's normal x (5) << 14 | z (5) << 19.
const GRASS_FAR: bool = false;

struct GrassBlade {
    root: vec3<f32>,
    height: f32,
    width: f32,
    facing: f32,
    lean: f32,
    colour: vec3<f32>,
    bend: f32,
    stiffness: f32,
    root_ao: f32,
    segments: u32,
    seed: u32,
    /// Grown with `SOMNIUM_GRASS_REAL` on (the width's sign).
    real: bool,
    /// A seed stem with a head (the height's sign).
    head: bool,
    /// The normal of the ground it stands on (up without `GRASS_FAR`).
    ground: vec3<f32>,
}

struct GrassVertex {
    pos: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
}

fn grass_int(x: f32) -> u32 {
    return u32(max(x, 0.0) + 0.5);
}

fn grass_decode(a: vec4<f32>, b: vec4<f32>) -> GrassBlade {
    var g: GrassBlade;
    g.root = a.xyz;
    g.height = abs(a.w);
    g.head = a.w < 0.0;
    g.width = abs(b.x);
    g.real = b.x < 0.0;
    let fl = grass_int(b.y);
    g.facing = f32(fl & 0xffffu) * (6.2831855 / 65536.0);
    g.lean = f32((fl >> 16u) & 255u) * (1.5707964 / 255.0);
    g.ground = vec3<f32>(0.0, 1.0, 0.0);
    if GRASS_FAR && g.real {
        g.facing = f32(fl & 255u) * (6.2831855 / 256.0);
        g.lean = f32((fl >> 8u) & 63u) * (1.5707964 / 63.0);
        let n = (vec2<f32>(f32((fl >> 14u) & 31u), f32((fl >> 19u) & 31u)) - 15.0) / 15.0;
        g.ground = normalize(vec3<f32>(n.x, sqrt(max(1.0 - dot(n, n), 0.01)), n.y));
    }
    let c = grass_int(b.z);
    let s = vec3<f32>(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u)) / 255.0;
    g.colour = s * s;
    let m = grass_int(b.w);
    g.bend = f32(m & 63u) / 63.0;
    g.stiffness = f32((m >> 6u) & 15u) / 15.0;
    g.root_ao = f32((m >> 10u) & 15u) / 15.0;
    g.segments = ((m >> 14u) & 3u) + 1u;
    g.seed = (m >> 16u) & 255u;
    return g;
}

/// The record's first half: (root, height), the height negative for a head.
fn grass_encode_head(g: GrassBlade) -> vec4<f32> {
    return vec4<f32>(g.root, select(g.height, -g.height, g.head));
}

/// The record's second half (words 4..7), the width negative for a blade grown with the variation on.
fn grass_encode_tail(g: GrassBlade) -> vec4<f32> {
    let facing = u32(fract(g.facing / 6.2831855) * 65535.0 + 0.5);
    let lean = u32(clamp(g.lean / 1.5707964, 0.0, 1.0) * 255.0 + 0.5);
    var turn = facing | (lean << 16u);
    if GRASS_FAR && g.real {
        // Rounded by the blade's own chance, so a bending hillside does not step.
        let n = vec2<u32>(clamp(floor(g.ground.xz * 15.0 + 15.0 + f32(g.seed & 127u) / 127.0), vec2<f32>(0.0), vec2<f32>(30.0)));
        turn = (facing >> 8u) | ((lean >> 2u) << 8u) | (n.x << 14u) | (n.y << 19u);
    }
    let s = sqrt(clamp(g.colour, vec3<f32>(0.0), vec3<f32>(1.0)));
    let c = vec3<u32>(s * 255.0 + 0.5);
    let m = u32(clamp(g.bend, 0.0, 1.0) * 63.0 + 0.5)
        | (u32(clamp(g.stiffness, 0.0, 1.0) * 15.0 + 0.5) << 6u)
        | (u32(clamp(g.root_ao, 0.0, 1.0) * 15.0 + 0.5) << 10u)
        | ((clamp(g.segments, 1u, 4u) - 1u) << 14u)
        | ((g.seed & 255u) << 16u);
    return vec4<f32>(select(g.width, -g.width, g.real), f32(turn), f32(c.x | (c.y << 8u) | (c.z << 16u)),
                     f32(m));
}

/// Triangles in a blade of `segments` segments (a tiller: five leaves at most, as many as its class draws).
fn grass_tris(segments: u32) -> u32 {
    if segments == 4u {
        return 5u;
    }
    return 2u * segments - 1u;
}

/// Where along the blade (0 root, 1 tip) its j-th pair of points lies: closer together towards the curling tip.
fn grass_seg_t(segments: u32, j: u32) -> f32 {
    if j == 0u {
        return 0.0;
    }
    if segments == 2u {
        return 0.55;
    }
    if segments == 3u {
        return select(0.75, 0.4, j == 1u);
    }
    return f32(j) / f32(segments);
}

/// Smooth value noise in 0..1 on a unit grid (grass_gen.wgsl's `patch_noise` is not included here).
fn grass_noise(p: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * (3.0 - 2.0 * f);
    let h00 = grass_leaf_hash(bitcast<u32>(i.x) ^ grass_leaf_hash(bitcast<u32>(i.y) ^ seed));
    let h10 = grass_leaf_hash(bitcast<u32>(i.x + 1) ^ grass_leaf_hash(bitcast<u32>(i.y) ^ seed));
    let h01 = grass_leaf_hash(bitcast<u32>(i.x) ^ grass_leaf_hash(bitcast<u32>(i.y + 1) ^ seed));
    let h11 = grass_leaf_hash(bitcast<u32>(i.x + 1) ^ grass_leaf_hash(bitcast<u32>(i.y + 1) ^ seed));
    let s = 1.0 / 16777216.0;
    let a = f32(h00 >> 8u) * s;
    let b = f32(h10 >> 8u) * s;
    let c = f32(h01 >> 8u) * s;
    let d = f32(h11 >> 8u) * s;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/// The wind a blade takes, from its material's (`[bend, flutter]`): a stiff reed bends less than lodged straw.
/// With the variation on, a gust field about 7 m across scales it by place (0.45x to 1.55x, mean 1): the travelling
/// gust front of `wind.wgsl` then sweeps patches of the sward, not the whole of it in one band. Timeless, so the
/// velocity pass (which takes the same function) stays exact.
fn grass_wind(g: GrassBlade, base_bend: f32, base_flutter: f32) -> vec2<f32> {
    var w = vec2<f32>(base_bend * mix(1.6, 0.35, g.stiffness), base_flutter * mix(1.0, 0.3, g.stiffness));
    if g.real {
        w *= mix(0.45, 1.55, grass_noise(g.root.xz / 7.0, 0x6a09e667u));
    }
    return w;
}

/// Where a seed stem's pairs lie: a thin shaft to 0.62 and the head widest at 0.80 (a spindle over the top third);
/// a flower's shaft runs to 0.93 and its head is widest at 0.965 (a dot on the tip). The tip is a point.
fn grass_head_t(j: u32, flower: bool) -> f32 {
    if j == 0u {
        return 0.0;
    }
    if flower {
        return select(0.965, 0.93, j == 1u);
    }
    return select(0.80, 0.62, j == 1u);
}

/// Point `j` of the blade's strip (0 .. 2 * segments): world position with the wind at `clock`, its normal rounded
/// across the blade (Ghost of Tsushima's trick: a flat blade lit as if it were curved), uv = (across, along).
fn grass_strip_vertex(g: GrassBlade, j: u32, clock: f32, wind: vec4<f32>, eye: vec3<f32>, base_bend: f32,
                      base_flutter: f32) -> GrassVertex {
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let side = vec3<f32>(cos(g.facing), 0.0, sin(g.facing));
    let fwd = vec3<f32>(-side.z, 0.0, side.x);
    let tip = g.root + g.height * (fwd * sin(g.lean) + up * cos(g.lean));
    // Straight (bend 0) to arched (1): rising steeply from the root and curling over to the tip.
    let ctrl = mix(0.5 * (g.root + tip), g.root + up * (0.75 * g.height), g.bend);
    let at_tip = j >= 2u * g.segments;
    // A head is drawn only on a three-segment stem (gen sets it so): pairs at 0, 0.72 and 0.86.
    let head = g.head && g.segments == 3u;
    var t = select(grass_seg_t(g.segments, j >> 1u), 1.0, at_tip);
    if head && !at_tip {
        t = grass_head_t(j >> 1u, (g.seed & 128u) != 0u);
    }
    let omt = 1.0 - t;
    var p = omt * omt * g.root + 2.0 * t * omt * ctrl + t * t * tip;
    let tangent = normalize(2.0 * omt * (ctrl - g.root) + 2.0 * t * (tip - ctrl) + vec3<f32>(0.0, 1e-6, 0.0));
    var n = normalize(cross(side, tangent));
    var u = 0.5;
    if !at_tip {
        let s = select(-1.0, 1.0, (j & 1u) == 1u);
        // The same area whatever the segments: 3 cover 0.646 of width x height, 2 cover 0.624, 1 (a triangle) 0.5, so
        // without this the sward thinned by a fifth where blades turn to one triangle at 24 m (the lead, 21:42: a
        // darker band near 20 m).
        let area = select(select(1.0, 1.035, g.segments == 2u), 1.29, g.segments == 1u);
        var half = 0.5 * g.width * area * (1.0 - t * t);
        if g.real {
            // Each blade its own taper: from nearly straight-sided (t^3) to a spear (t^1.4), by its seed.
            let k = mix(1.4, 3.0, f32(g.seed & 15u) / 15.0);
            half = 0.5 * g.width * area * (1.0 - pow(max(t, 1e-4), k));
        }
        if head {
            // A thin shaft, then a seed head under twice its width (four times read as confetti, fr_grass1) or a
            // flower eight times it (a stalk is about 2 mm: a 16 mm flower).
            half = select(0.5 * g.width, select(0.9, 4.0, (g.seed & 128u) != 0u) * g.width, (j >> 1u) == 2u);
        }
        p += side * (s * half);
        n = normalize(n + side * (0.45 * s));
        u = 0.5 + 0.5 * s;
    }
    let w = grass_wind(g, base_bend, base_flutter);
    p += wind_offset(p, g.root, w.x, w.y, clock, wind, eye);
    var out: GrassVertex;
    out.pos = p;
    out.normal = n;
    out.uv = vec2<f32>(u, t);
    return out;
}

/// A small integer hash for a tiller's leaves (PCG's output step; grass_gen.wgsl's hashes are not included here).
fn grass_leaf_hash(x: u32) -> u32 {
    let h = x * 747796405u + 2891336453u;
    let w = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (w >> 22u) ^ w;
}

/// Leaf `leaf` of a tiller (a record whose `segments` is 4): its leaves come from one root, fanned round it by the
/// golden angle, each with its own lean, length and bend, and each is a one-segment blade (one triangle). A grazed
/// tiller's outer leaves lie open, so later leaves lean further than the record's own lean.
fn grass_leaf(g: GrassBlade, leaf: u32) -> GrassBlade {
    let place = (u32(abs(g.root.x) * 37.0) * 3u) ^ (u32(abs(g.root.z) * 53.0) * 7u);
    let h = grass_leaf_hash(place ^ (g.seed << 8u) ^ (leaf * 0x9e3779b9u));
    let u1 = f32(h & 255u) / 255.0;
    let u2 = f32((h >> 8u) & 255u) / 255.0;
    let u3 = f32((h >> 16u) & 255u) / 255.0;
    let u4 = f32((h >> 24u) & 255u) / 255.0;
    var l = g;
    l.facing = g.facing + f32(leaf) * 2.3999632 + (u1 - 0.5) * 0.5;
    l.lean = clamp(mix(g.lean * 0.6, g.lean * 1.25 + 0.15, u2) + 0.05 * f32(leaf), 0.05, 1.45);
    l.height = g.height * mix(0.6, 1.0, u3);
    l.bend = clamp(g.bend + (u4 - 0.5) * 0.4, 0.0, 1.0);
    l.segments = 1u;
    return l;
}

/// Leaf `leaf` (0..2) of a far tuft (`GRASS_FAR`: a real record of one segment): narrow leaves a little apart, each on
/// the slope the record stands on.
fn grass_tuft_leaf(g: GrassBlade, leaf: u32) -> GrassBlade {
    let place = (u32(abs(g.root.x) * 37.0) * 3u) ^ (u32(abs(g.root.z) * 53.0) * 7u);
    let h = grass_leaf_hash(place ^ (g.seed << 8u) ^ (leaf * 0x9e3779b9u));
    let u = vec4<f32>(f32(h & 255u), f32((h >> 8u) & 255u), f32((h >> 16u) & 255u), f32((h >> 24u) & 255u)) / 255.0;
    let turn = f32(leaf) * 2.0943951 + u.x * 2.0;
    let off = vec2<f32>(cos(turn), sin(turn)) * (sqrt(u.y) * grass_tuft_reach(g));
    var l = g;
    l.root += vec3<f32>(off.x, -dot(g.ground.xz, off) / max(g.ground.y, 0.3), off.y);
    l.facing = g.facing + f32(leaf) * 2.3999632 + u.w;
    l.lean = clamp(g.lean * mix(0.6, 1.2, u.z) + 0.08 * f32(leaf), 0.02, 1.45);
    l.height = g.height * mix(0.7, 1.1, u.w);
    return l;
}

/// How far from its record's root a tuft's leaf may stand.
fn grass_tuft_reach(g: GrassBlade) -> f32 {
    return 0.35 * g.height + 1.5 * g.width;
}

/// Corner `corner` (0..2) of triangle `tri` of a record's draw, as the grass draw rasterised it and every pass rebuilds
/// it: a strip's points tri, tri + 1 and tri + 2, or a tiller's leaf `tri` (its root pair and its tip).
fn grass_corner(g: GrassBlade, tri: u32, corner: u32, clock: f32, wind: vec4<f32>, eye: vec3<f32>, base_bend: f32,
                base_flutter: f32) -> GrassVertex {
    if g.segments == 4u {
        return grass_strip_vertex(grass_leaf(g, tri), corner, clock, wind, eye, base_bend, base_flutter);
    }
    if GRASS_FAR && g.real && g.segments == 1u {
        return grass_strip_vertex(grass_tuft_leaf(g, tri), corner, clock, wind, eye, base_bend, base_flutter);
    }
    return grass_strip_vertex(g, tri + corner, clock, wind, eye, base_bend, base_flutter);
}
