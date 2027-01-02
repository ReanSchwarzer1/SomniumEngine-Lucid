// Somnium Engine — GPU grass, laid out each frame around the eye (Sunscar, 19 Nov 2026; `grass.rs`).
//
// The CPU lists the 8 m tiles in view with grass in them, and for each how many candidates every 0.5 m cell of it
// visits (its nearest distance sets that). One workgroup is one (tile, k): its 256 threads are the tile's 256 cells,
// each looking at the k-th candidate of its cell. A candidate is the k-th point of a rotated R2 sequence in its cell,
// and it grows while (k + 0.5) / CANDIDATES is under its keep. So a thinner sward is always a subset of a denser one:
// walking, the cut moves through a cell's points in the same order, and a point near the cut shrinks rather than pops.
//
// Its keep is the habitat's blades per m² (groundplants' `data/foliage/grass_habitats.json`, through the per-texel
// habitat map `grass.rs` builds from the splat), its presence (the grassland's summed weight), the distance (full to
// `d_lod`, then a quarter per doubling) and the slope. Past `d_lod` the blades widen as they thin: a ray from the eye
// crosses twice the sward per doubling of distance, so the ground stays as covered. A blade is never under
// `min_px` pixels wide; it is widened, and its keep cut to match, instead.
//
// Then frustum and Hi-Z (this frame's final pyramid) culling, and the blade goes to its class (3, 2 or 1 segments by
// distance): counted in workgroup memory, then one add per class per workgroup on the draw's counter. A class that
// runs over its capacity drops the rest; the draw clamps its count.

//!include "grass_blade.wgsl"
//!include "hiz_read.wgsl"

struct BladeSlot {
    a: vec4<f32>,
    b: vec4<f32>,
}

struct GrassParams {
    view_proj: mat4x4<f32>,
    eye_clip: vec4<f32>,
    /// xyz the eye, w the radians one pixel spans.
    eye: vec4<f32>,
    /// Camera-relative frustum planes, inside where dot(n, p) + d >= 0.
    planes: array<vec4<f32>, 6>,
    /// x d_lod (m), y range (m), z where the far fade starts (m), w the density cap (blades per m²).
    lod: vec4<f32>,
    /// x three segments within (m), y two within (m), z the narrowest blade (pixels), w candidates per cell at the cap.
    seg: vec4<f32>,
    /// x the blades' width factor (that many times the table's width, and that many fewer: the cover holds).
    look: vec4<f32>,
    /// xy the pyramid's size, z its levels, w 1 when it holds this frame's depth.
    hiz: vec4<f32>,
    /// x the span's first slot, y..w each class's capacity.
    base: vec4<u32>,
    /// x tiles, y chunks, z habitats, w the frame.
    misc: vec4<u32>,
}

struct GrassTile {
    origin: vec2<f32>,
    terrain: u32,
    /// The candidates per cell; the top byte is how deep in winter's snow the tile stands (0 none, 255 whole).
    candidates: u32,
}

struct GrassTerrain {
    origin: vec2<f32>,
    cell: f32,
    verts: u32,
    height_off: u32,
    hab_off: u32,
    texels: u32,
    texel_size: f32,
}

struct GrassHabitat {
    density: f32,
    h_min: f32,
    h_max: f32,
    w_min: f32,
    w_max: f32,
    lean_min: f32,
    lean_max: f32,
    lodged: f32,
    clump_m: f32,
    contrast: f32,
    seed_h_min: f32,
    seed_h_max: f32,
    share_green: f32,
    share_dead: f32,
    bend_min: f32,
    bend_max: f32,
    stiffness: f32,
    root_ao: f32,
    bare: f32,
    w_mean: f32,
    tussock_share: f32,
    tussock_h_min: f32,
    tussock_h_max: f32,
    tuft_m: f32,
    green: vec4<f32>,
    green_alt: vec4<f32>,
    dead: vec4<f32>,
    dead_alt: vec4<f32>,
    seed: vec4<f32>,
    // The habitat's two flowers: rgb the petals, w the share of its blades that flower; their patch sizes in metres.
    flower_a: vec4<f32>,
    flower_b: vec4<f32>,
    flower_m: vec4<f32>,
}

struct DrawArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<storage, read_write> blades: array<BladeSlot>;
@group(0) @binding(1) var<uniform> params: GrassParams;
@group(0) @binding(2) var<storage, read> tiles: array<GrassTile>;
@group(0) @binding(3) var<storage, read> chunks: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> terrains: array<GrassTerrain>;
@group(0) @binding(5) var<storage, read> heights: array<f32>;
@group(0) @binding(6) var<storage, read> habitat_map: array<u32>;
@group(0) @binding(7) var<storage, read> habitats: array<GrassHabitat>;
@group(0) @binding(8) var hiz: texture_2d<f32>;
@group(0) @binding(9) var<storage, read_write> draws: array<DrawArgs, 3>;

const CELL: f32 = 0.5;
const TILE_CELLS: u32 = 16u;
const NO_HABITAT: u32 = 31u;

fn hash(x: u32) -> u32 {
    let v = x * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}

fn hash2(c: vec2<i32>, seed: u32) -> u32 {
    return hash(bitcast<u32>(c.x) ^ hash(bitcast<u32>(c.y) ^ seed));
}

fn unit(h: u32) -> f32 {
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

/// Smooth value noise in 0..1 on a unit grid: the sward's patches (taller and shorter, thicker and thinner, lodged,
/// greener and deader) at the scales a field shows them, half a metre to tens of metres.
fn patch_noise(p: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = unit(hash2(i, seed));
    let b = unit(hash2(i + vec2<i32>(1, 0), seed));
    let c = unit(hash2(i + vec2<i32>(0, 1), seed));
    let d = unit(hash2(i + vec2<i32>(1, 1), seed));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/// The terrain's height at world xz (bilinear), and the ground's normal.
fn ground(t: GrassTerrain, xz: vec2<f32>) -> vec4<f32> {
    let last = f32(t.verts - 1u);
    let f = clamp((xz - t.origin) / t.cell, vec2<f32>(0.0), vec2<f32>(last - 0.001));
    let i = vec2<u32>(f);
    let fr = f - vec2<f32>(i);
    let row = t.verts;
    let k = t.height_off + i.y * row + i.x;
    let h00 = heights[k];
    let h10 = heights[k + 1u];
    let h01 = heights[k + row];
    let h11 = heights[k + row + 1u];
    // On the terrain mesh's own triangles (terrain/mesh.rs fans each 2x2 block from its centre, so a cell's diagonal
    // runs through the block's centre), not bilinear: a bilinear height sits up to a centimetre or two off the drawn
    // ground, enough to bury a short leaning blade (fr_gk_2, 20 Nov: a lawn 56.6% bare at 10-30 m with blades).
    var h: f32;
    var dx: f32;
    var dz: f32;
    if ((i.x + i.y) & 1u) == 0u {
        // diagonal (0,0)-(1,1)
        if fr.x >= fr.y {
            dx = h10 - h00;
            dz = h11 - h10;
        } else {
            dx = h11 - h01;
            dz = h01 - h00;
        }
        h = h00 + fr.x * dx + fr.y * dz;
    } else {
        // diagonal (1,0)-(0,1)
        if fr.x + fr.y <= 1.0 {
            dx = h10 - h00;
            dz = h01 - h00;
            h = h00 + fr.x * dx + fr.y * dz;
        } else {
            dx = h11 - h01;
            dz = h11 - h10;
            h = h11 - (1.0 - fr.x) * dx - (1.0 - fr.y) * dz;
        }
    }
    let n = normalize(vec3<f32>(-dx, t.cell, -dz));
    return vec4<f32>(n, h);
}

/// Whether a blade (root `p` camera-relative, `h` tall, `r` its reach) is hidden behind this frame's depth.
fn occluded(p: vec3<f32>, h: f32, r: f32) -> bool {
    if params.hiz.w < 0.5 {
        return false;
    }
    let a = params.view_proj * vec4<f32>(p, 0.0) + params.eye_clip;
    let b = params.view_proj * vec4<f32>(p + vec3<f32>(0.0, h, 0.0), 0.0) + params.eye_clip;
    if a.w <= 0.05 || b.w <= 0.05 {
        return false;
    }
    let na = a.xyz / a.w;
    let nb = b.xyz / b.w;
    var lo = vec2<f32>(min(na.x, nb.x), min(na.y, nb.y)) * vec2<f32>(0.5, -0.5) + 0.5;
    var hi = vec2<f32>(max(na.x, nb.x), max(na.y, nb.y)) * vec2<f32>(0.5, -0.5) + 0.5;
    let tmp = lo.y;
    lo.y = min(lo.y, hi.y);
    hi.y = max(tmp, hi.y);
    // The blade's reach on screen, at its nearer end, and a pixel's margin.
    let reach = r / (min(a.w, b.w) * params.eye.w) / params.hiz.xy + 1.0 / params.hiz.xy;
    lo = clamp(lo - reach, vec2<f32>(0.0), vec2<f32>(1.0));
    hi = clamp(hi + reach, vec2<f32>(0.0), vec2<f32>(1.0));
    let furthest = hiz_furthest(lo, hi, params.hiz.xy, i32(params.hiz.z));
    if furthest <= 0.0 {
        return false;
    }
    // Reversed-Z: nearer is larger. The blade's nearest point behind everything the pyramid recorded there.
    return max(na.z, nb.z) < furthest;
}

struct Grown {
    ok: bool,
    lod_class: u32,
    g: GrassBlade,
}

/// Candidate `k` of `cell` in `tile`: the blade it grows, or `ok` false.
fn grow(cell: u32, tile: GrassTile, k: u32, rank: f32) -> Grown {
    var nothing: Grown;
    nothing.ok = false;
    let c = vec2<u32>(cell % TILE_CELLS, cell / TILE_CELLS);
    let cell_origin = tile.origin + vec2<f32>(c) * CELL;
    let gc = vec2<i32>(floor(cell_origin / CELL + 0.5));
    let shift = vec2<f32>(unit(hash2(gc, 0x9e3779b9u)), unit(hash2(gc, 0x85ebca6bu)));
    // R2 (Roberts 2018): any prefix of it is evenly spread.
    let r2 = fract(shift + f32(k) * vec2<f32>(0.7548776662, 0.5698402910));
    let xz = cell_origin + r2 * CELL;

    let eye = params.eye.xyz;
    let d = distance(xz, eye.xz);
    if d >= params.lod.y {
        return nothing;
    }
    let terrain = terrains[tile.terrain];

    // The habitat here: one of the texel's two by weight, read at a texel picked with bilinear odds, so a habitat's
    // edge is a smooth blend of blades rather than 2 m squares.
    let h0 = hash2(gc, k * 0x27d4eb2du + 17u);
    let jitter = vec2<f32>(unit(hash(h0 ^ 0x632be5abu)), unit(hash(h0 ^ 0x2545f491u)));
    let tex_f = (xz - terrain.origin) / terrain.texel_size - 0.5 + jitter;
    let last = i32(terrain.texels) - 1;
    let tex = clamp(vec2<i32>(floor(tex_f)), vec2<i32>(0), vec2<i32>(last));
    let word = habitat_map[terrain.hab_off + u32(tex.y) * terrain.texels + u32(tex.x)];
    let hab_a = word & 31u;
    let w_a = f32((word >> 5u) & 255u) / 255.0;
    let hab_b = (word >> 13u) & 31u;
    let w_b = f32((word >> 18u) & 255u) / 255.0;
    let total = w_a + w_b;
    if total <= 0.0 || hab_a == NO_HABITAT {
        return nothing;
    }
    var hab_id = hab_a;
    if hab_b != NO_HABITAT && unit(hash(h0 ^ 0x1b873593u)) * total >= w_a {
        hab_id = hab_b;
    }
    let hab = habitats[min(hab_id, params.misc.z - 1u)];

    // Presence by the grassland's summed weight (groundplants' rule), not by each slot's own against a gate.
    let presence = smoothstep(0.35, 0.7, total);
    let g0 = ground(terrain, xz);
    let slope = smoothstep(0.55, 0.8, g0.y);
    let d_lod = params.lod.x;
    let s = max(1.0, d / d_lod);
    // A blade at least `min_px` pixels wide: widened further, and that many fewer of them.
    let px = params.seg.z * d * params.eye.w;
    let widen = max(1.0, px / max(hab.w_mean * s, 1e-5));
    let far = 1.0 - smoothstep(params.lod.z, params.lod.y, d);
    // The sward's patches (the lead, 21:42: "it reads as fur"): a few metres across (n_small) and a field's worth
    // (n_large). They make it thicker and thinner here (never bare), taller and shorter, lodged in places, greener
    // and deader.
    let n_small = patch_noise(xz / 3.5, 0x51ed270bu);
    let n_large = patch_noise(xz / 11.0, 0x7a2f9c13u);
    let thick = mix(0.7, 1.1, n_large);
    var keep = min(hab.density, params.lod.w) / params.lod.w * presence * slope * far * thick
        / (s * s * widen * params.look.x);
    // `SOMNIUM_GRASS_REAL` (3 Dec 2026): tufts and bare soil at the habitat's `tuft_m`. That noise scales the keep from 0.15x
    // to 1.85x (mean 1, so the cover census holds); where that asks for more than every candidate, the blades widen by
    // the rest instead. Faded out by 40 m, where a metre is under a few pixels and would only shimmer.
    let real = params.look.y > 0.5;
    var n_tuft = 0.5;
    var tuft_gain = 1.0;
    if real {
        n_tuft = patch_noise(xz / hab.tuft_m, 0x3b8f1d27u);
        let m = mix(1.0, mix(0.15, 1.85, n_tuft), 1.0 - smoothstep(15.0, 40.0, d));
        tuft_gain = max(keep * m, 1.0) / max(keep, 1.0);
        keep *= m;
        // Bare spots about a metre across, where a 4 m noise is at its lowest (a twelfth of the ground or so).
        keep *= smoothstep(0.08, 0.2, patch_noise(xz / 4.0, 0xa54ff53au));
    }
    if rank >= keep {
        return nothing;
    }
    // The last eighth of the kept ranks grows in: a blade crossing the cut as the eye moves rises, never pops.
    let rise = 1.0 - smoothstep(keep * 0.875, keep, rank);

    // Clumps: the nearest of the jittered points on a `clump_m` grid sets height, tone and facing for its patch.
    let cq = xz / max(hab.clump_m, 0.25);
    let cb = vec2<i32>(floor(cq));
    var best = 1e9;
    var clump = 0u;
    for (var dz = -1; dz <= 1; dz++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = cb + vec2<i32>(dx, dz);
            let hq = hash2(q, 0x68e31da4u);
            let centre = vec2<f32>(q) + vec2<f32>(unit(hq), unit(hash(hq)));
            let dd = dot(cq - centre, cq - centre);
            if dd < best {
                best = dd;
                clump = hq;
            }
        }
    }
    if unit(hash(clump ^ 0xb5297a4du)) < hab.bare {
        return nothing;
    }
    let c_height = unit(hash(clump ^ 0x1b56c4e9u)) * 2.0 - 1.0;
    let c_tone = unit(hash(clump ^ 0x7f4a7c15u));
    let c_face = unit(hash(clump ^ 0x94d049bbu)) * 6.2831855;
    // A clump is greener or deader as a whole (a winter sward is green tussocks among dead patches): blade by blade at
    // one share, green and dead averaged to a flat grey at a few metres (fr_gg_1, 19 Nov).
    // A tussock: a clump the grazers left, standing rank (and mostly dead) out of the short turf round it.
    let tussock = unit(hash(clump ^ 0x2d358dccu)) < hab.tussock_share;
    var c_green = clamp(hab.share_green + 0.6 * (unit(hash(clump ^ 0x3c6ef372u)) - 0.5) + 0.5 * (n_large - 0.5),
                        0.05, 0.95);
    if real {
        // Green and dry drift at a few metres too, and a slope steeper than about 14 degrees dries (thin soil, sun).
        c_green = clamp(c_green + 0.3 * (n_small - 0.5) - 0.3 * (1.0 - smoothstep(0.82, 0.97, g0.y)), 0.05, 0.95);
    }
    if tussock {
        c_green *= 0.45;
    }
    let own_seed = max(1.0 - hab.share_green - hab.share_dead, 0.0);
    let c_dead = (1.0 - c_green) * hab.share_dead / max(hab.share_dead + own_seed, 1e-3);
    // Seed stems: the habitat's own share, plus (with the variation on) dead blades turned to stalks where a 6 m noise
    // peaks, more where the habitat seeds more. Flowers: the habitat's own two (the table's `flowers`; lawns, fens and
    // deserts have none), each in its own patches: a patch is about an eighth of the ground, so within one the share
    // is eight times the habitat's, a cluster and not a sprinkle.
    var live_cut = c_green + c_dead;
    var flower_a = 0.0;
    var flower_b = 0.0;
    if real && !tussock {
        let n_seed = patch_noise(xz / 6.0, 0x510e527fu);
        flower_a = min(hab.flower_a.w * 8.0, 0.4) * smoothstep(0.72, 0.8, patch_noise(xz / hab.flower_m.x, 0x9b05688cu));
        flower_b = min(hab.flower_b.w * 8.0, 0.4) * smoothstep(0.72, 0.8, patch_noise(xz / hab.flower_m.y, 0x1f83d9acu));
        let extra = min((0.02 + 0.8 * own_seed) * smoothstep(0.4, 0.75, n_seed) + flower_a + flower_b, 0.45);
        live_cut = max(live_cut - extra, c_green);
    }

    // The blade itself.
    let h1 = hash(h0 ^ 0xc2b2ae35u);
    let h2 = hash(h1);
    let h3 = hash(h2);
    let h4 = hash(h3);
    let h5 = hash(h4);
    let h6 = hash(h5);
    let state = unit(h1);
    var g: GrassBlade;
    var height = mix(hab.h_min, hab.h_max, pow(unit(h2), 1.3)) * (1.0 + hab.contrast * c_height)
        * mix(0.7, 1.3, 0.55 * n_small + 0.45 * n_large);
    var width = mix(hab.w_min, hab.w_max, unit(h3)) * params.look.x;
    // With the variation on: each blade's tone is half its clump's, half its own; the patches swing height wider
    // (0.55x to 1.45x) and a tuft stands taller than its gaps; widths spread 0.75x to 1.3x, times the tufts' gain.
    var tone = c_tone;
    if real {
        height = mix(hab.h_min, hab.h_max, pow(unit(h2), 1.3)) * (1.0 + hab.contrast * c_height)
            * mix(0.55, 1.45, 0.55 * n_small + 0.45 * n_large) * mix(0.85, 1.15, n_tuft);
        width *= mix(0.6, 1.25, unit(hash(h3 ^ 0x1f123bb5u))) * tuft_gain;
        tone = mix(c_tone, unit(hash(h4 ^ 0x5be0cd19u)), 0.5);
    }
    if tussock {
        height = mix(hab.tussock_h_min, hab.tussock_h_max, unit(h2));
    }
    var colour: vec3<f32>;
    var is_seed = false;
    // With the variation on, a quarter of the leaves are broad (the lead, 3 Dec 18:30: "thin and wiry, all one
    // width"; a meadow has cocksfoot and ryegrass leaves among its fescues). Stalks keep their width.
    let broad = select(1.0, 2.2, real && unit(hash(h3 ^ 0x243f6a88u)) < 0.25);
    // A third of a tuft's dead leaves are its thatch: short, lying at its foot, darker.
    var thatch = false;
    var is_flower = false;
    if state < c_green {
        colour = mix(hab.green.rgb, hab.green_alt.rgb, tone);
        width *= broad;
    } else if state < live_cut {
        colour = mix(hab.dead.rgb, hab.dead_alt.rgb, tone);
        // Rust patches among the tawny (the lead, 20 Nov 03:14: "patches of green, tawny and rust"): where a 7 m noise
        // peaks, the dead blades redden, as dock, sorrel and browned grass patch a November meadow.
        let n_rust = patch_noise(xz / 7.0, 0x2f6b9c31u);
        colour = mix(colour, colour * vec3<f32>(1.25, 0.88, 0.62), smoothstep(0.62, 0.85, n_rust));
        width *= broad;
        if real && !tussock && n_tuft > 0.55 && unit(hash(h5 ^ 0x13198a2eu)) < 0.35 {
            thatch = true;
            height *= 0.3;
            colour *= 0.7;
        }
    } else {
        colour = hab.seed.rgb;
        height = mix(hab.seed_h_min, hab.seed_h_max, unit(h2));
        width *= 0.5;
        is_seed = true;
        if real {
            // A stalk is thinner than a leaf (its head is widened where it is drawn, grass_blade.wgsl). Of the stalks
            // here, the flowers' shares flower, each in its habitat's colour.
            width *= 0.7;
            let pick = unit(hash(h4 ^ 0x6c8e9cf5u)) * max(1.0 - live_cut, 1e-3);
            if pick < flower_a {
                colour = hab.flower_a.rgb;
                is_flower = true;
            } else if pick < flower_a + flower_b {
                colour = hab.flower_b.rgb;
                is_flower = true;
            }
        }
    }
    if real {
        colour *= 0.82 + 0.36 * unit(h4);
    } else {
        colour *= 0.92 + 0.16 * unit(h4);
    }
    g.root = vec3<f32>(xz.x, g0.w - 0.01 * height, xz.y);
    g.height = max(height * rise, 0.002);
    var lod_class = 2u;
    if d < params.seg.x {
        lod_class = 0u;
    } else if d < params.seg.y {
        lod_class = 1u;
    }
    // A short sward is many small leaves, not a few wide ones (fr_gj_2, 20 Nov 00:53: a grazers' lawn at 2-8 cm, its
    // blades widened 4x by the floor below, read as stubby flecks over 31% bare ground within 10 m). Where the
    // habitat's mean height is under 16 cm, a kept candidate near the eye is a tiller: 5 leaves from one root within
    // 8 m (class 0's 15 vertices), 3 within 24 m (class 1's 9), one blade beyond. A tussock or a seed head stays a blade.
    let h_mean = 0.5 * (hab.h_min + hab.h_max);
    // How far past the feet a short sward is seen as a sward, not as leaves (fr_gt_9, 20 Nov 03:22: the lawn's 10-30 m
    // band stayed 58% bare with tillers, where the cover model said 2%: a short leaf leaning in a grazing view shows
    // the eye almost no height).
    let far_short = smoothstep(6.0, 10.0, d) * select(0.0, 1.0, h_mean < 0.16);
    let tiller = h_mean < 0.16 && !tussock && state < live_cut && lod_class < 2u;
    let leaves = select(1.0, select(3.0, 5.0, lod_class == 0u), tiller);
    // Coverage floor: from 1.7 m the bare share goes as exp(-0.375 x density x leaves x width x height x distance), the
    // falloff holding it at d_lod past d_lod. Where that leaves more than about 2% bare (v2's grazed pasture: 9.4% at
    // the meadow, fr_gg_2 23:22), blades widen: a lone blade from 2 m out, at most 4x, never at the feet; a tiller's
    // leaves at any distance, at most 2x. The same count, so the same cost.
    let cover = 0.375 * min(hab.density, params.lod.w) * hab.w_mean * h_mean * leaves;
    var widen_cover = mix(1.0, clamp(4.0 / max(cover * params.lod.x, 1e-3), 1.0, 4.0), smoothstep(2.0, 6.0, d));
    if tiller {
        widen_cover = clamp(4.0 / max(cover * clamp(d, 1.5, params.lod.x), 1e-3), 1.0, 2.0);
        // From 8 m a tiller's leaves widen fully: the model counts a leaf's whole side, a grazing view sees under half.
        widen_cover = mix(widen_cover, 4.0, far_short);
    }
    // No blade is widened past what a blade can be: 12 mm near by, 5 cm from 40 m. Four times a broad blade at a
    // clearing's edge stood as a dark slab several centimetres wide (oldland's count, 2 Jan 2027).
    g.width = min(width * s * widen * widen_cover, max(width * s * widen, mix(0.012, 0.05, smoothstep(12.0, 40.0, d))));
    g.facing = c_face + (unit(h5) - 0.5) * 3.7699;
    // Lodged and trodden places: where the small patches peak, most blades lie over, the same way. Only a sward tall
    // enough to fall over lodges: a grazed turf lying flat all but vanishes from a standing eye (fr_gk_2, 20 Nov: the
    // lawn's bare patches a few metres across at 10-30 m).
    let lodged_here = smoothstep(0.72, 0.86, n_small) * select(0.85, 0.2, tussock) * smoothstep(0.12, 0.25, h_mean);
    if unit(h6) < max(hab.lodged, lodged_here) {
        g.lean = mix(1.05, 1.48, unit(hash(h6)));
        g.facing = mix(g.facing, patch_noise(xz / 9.0, 0x1f83d9abu) * 12.566371, lodged_here);
    } else {
        g.lean = mix(hab.lean_min, hab.lean_max, unit(hash(h6)) * unit(hash(h6)));
    }
    if thatch {
        g.lean = mix(1.2, 1.5, unit(hash(h6 ^ 0x03707344u)));
    }
    // From 8 m a short sward's leaves stand up (at most 0.5 rad): lying over, they show a grazing view almost nothing.
    g.lean = min(g.lean, mix(1.48, 0.5, far_short));
    g.colour = colour;
    g.bend = mix(hab.bend_min, hab.bend_max, unit(hash(h5 ^ 0x5bd1e995u)));
    g.stiffness = clamp(hab.stiffness + 0.3 * (unit(hash(h4 ^ 0x2c1b3c6du)) - 0.5), 0.0, 1.0);
    // Inside a tuft the feet are in deeper shade than in the gaps round it.
    g.root_ao = min(hab.root_ao + select(0.0, 0.25 * smoothstep(0.5, 0.8, n_tuft), real), 1.0);
    g.seed = h6 & 255u;
    g.segments = select(3u - lod_class, 4u, tiller);
    g.real = real;
    g.ground = g0.xyz;
    if GRASS_FAR && real {
        // From 10 m on, more and more of the lone blades are tufts, all of them from 20 m; the cover is held by three
        // leaves, none wider than a share of its height (a short sward's leaves are broader) or than a pixel.
        let wide = g.height * mix(0.6, 0.25, smoothstep(0.1, 0.3, h_mean));
        if !tiller && lod_class > 0u && (lod_class == 2u || (!is_seed && unit(hash(h5 ^ 0x3c6ef372u)) < smoothstep(10.0, 20.0, d))) {
            g.segments = 1u;
            g.width = clamp(0.4 * g.width, px, max(wide, px));
        } else if tiller && lod_class == 1u {
            g.width = mix(g.width, clamp(g.width, px, max(wide, px)), smoothstep(10.0, 20.0, d));
        }
    }
    // Only a three-segment stem draws its head (grass_blade.wgsl `grass_head_t`); farther a head is under a pixel.
    g.head = real && is_seed && g.segments == 3u;
    // A head's seed bit 7 says it is a flower (a dot on the tip) and not a seed head (a spindle).
    if g.head {
        g.seed = (g.seed & 127u) | select(0u, 128u, is_flower);
    }

    // Winter's snow lies about a hand deep over the sward, deeper in patches: only what stands out of it is drawn.
    let snow = f32(tile.candidates >> 24u) / 255.0;
    if snow > 0.0 {
        let shown = g.height * cos(min(g.lean, 1.2)) - snow * (0.14 + 0.2 * n_small + 0.08 * n_large);
        if shown < 0.02 || unit(hash(h6 ^ 0x4f1bbcdcu)) < 0.45 * snow {
            return nothing;
        }
        g.height = min(g.height, shown);
    }

    // No stalk at the lens (the lead, 4 Dec 2026; screenshot 04): a blade whose nearest point is within 0.6 m of the
    // eye shrinks, to nothing at 0.25 m. Faded, not cut. A standing eye is 1.6 m over the roots, so the ground at
    // the player's feet keeps its grass; this bites only when the eye is down in the sward.
    let lens = distance(g.root + vec3<f32>(0.0, clamp(eye.y - g.root.y, 0.0, g.height), 0.0), eye);
    g.height = g.height * smoothstep(0.25, 0.6, lens);
    if g.height < 0.01 {
        return nothing;
    }
    // Frustum, then this frame's depth.
    let rel = g.root - eye;
    let reach = g.height + 0.5 * g.width + select(0.0, grass_tuft_reach(g), GRASS_FAR && real && g.segments == 1u);
    let centre = rel + vec3<f32>(0.0, 0.5 * g.height, 0.0);
    for (var i = 0u; i < 6u; i++) {
        let pl = params.planes[i];
        if dot(pl.xyz, centre) + pl.w < -reach {
            return nothing;
        }
    }
    if occluded(rel, g.height, reach) {
        return nothing;
    }

    var out: Grown;
    out.ok = true;
    out.lod_class = lod_class;
    out.g = g;
    return out;
}

var<workgroup> wg_count: array<atomic<u32>, 3>;
var<workgroup> wg_base: array<u32, 3>;

@compute @workgroup_size(256, 1, 1)
fn grass_gen(@builtin(local_invocation_index) cell: u32, @builtin(workgroup_id) wg: vec3<u32>,
             @builtin(num_workgroups) nwg: vec3<u32>) {
    // The dispatch's last row runs past the list: whole workgroups leave, before any barrier.
    let chunk_index = wg.x + wg.y * nwg.x;
    if chunk_index >= params.misc.y {
        return;
    }
    if cell < 3u {
        atomicStore(&wg_count[cell], 0u);
    }
    workgroupBarrier();
    let chunk = chunks[chunk_index];
    let grown = grow(cell, tiles[chunk.x], chunk.y, (f32(chunk.y) + 0.5) / params.seg.w);
    var local_slot = 0u;
    if grown.ok {
        local_slot = atomicAdd(&wg_count[grown.lod_class], 1u);
    }
    workgroupBarrier();
    // One add per class per workgroup on the draw's counter.
    if cell < 3u {
        let n = atomicLoad(&wg_count[cell]);
        var base = 0u;
        if n > 0u {
            base = atomicAdd(&draws[cell].instance_count, n);
            // A tuft is three triangles where the lone blade was one (`pass/grass.rs` writes 3 vertices every frame).
            if GRASS_FAR && params.look.y > 0.5 && cell == 2u {
                draws[2].vertex_count = 9u;
            }
        }
        wg_base[cell] = base;
    }
    workgroupBarrier();
    if !grown.ok {
        return;
    }
    let lod_class = grown.lod_class;
    let slot = wg_base[lod_class] + local_slot;
    if slot >= params.base[lod_class + 1u] {
        return;
    }
    var start = params.base.x;
    if lod_class >= 1u {
        start += params.base.y;
    }
    if lod_class >= 2u {
        start += params.base.z;
    }
    let g = grown.g;
    blades[start + slot] = BladeSlot(grass_encode_head(g), grass_encode_tail(g));
}
