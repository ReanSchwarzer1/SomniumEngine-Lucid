//!include "depth_tie.wgsl"
// The tree renderer (`pass/tree.rs`, Sunscar, 3 Dec 2026): trees culled from coarse to fine, each tree's geometry
// tied to its size on screen. `tree_lod.rs` holds the level rule this file transliterates, and its tests.
//
// A frame runs five entry points:
//
//   tree_walk     before the cull pass. One thread a tree. A tree too near for any of its stored whole-tree levels
//                 is walked: group by group, each group's piece of the far mesh or its pieces of the full mesh, by
//                 the same projected error. Every piece becomes one draw (argument, bounds, instance) in a region
//                 past the instance batches', so the frame's two-phase cull tests each against the pyramid and what
//                 survives is in the pyramid itself.
//   tree_cells    after the frame's final pyramid. One thread a cell of trees: frustum, then the pyramid.
//   tree_select   one thread a tree: its cell's verdict, frustum, the pyramid, then its stored levels coarsest
//                 first. The first that is fine enough is drawn directly: the tree is counted into that level's bins.
//   tree_layout   one thread: lays the bins' runs out, one instanced draw a bin.
//   tree_scatter  one thread a tree: writes its instance into its bins' runs.
//
// A level hand-over is dithered: a tree between two levels is in both, each with its share in the instance's spare
// word (visibility.wgsl `TREE_SHARE_WORD`).

struct Instance {
    model: mat4x4<f32>,
    material_id: u32,
    vertex_offset: u32,
    index_offset: u32,
    _padding: u32,
}

struct CullAabb {
    min: vec4<f32>,
    max: vec4<f32>,
    cone: vec4<f32>,
}

struct DrawArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

// One tree. `variant` NONE: a free slot.
struct Tree {
    model: mat4x4<f32>,
    variant: u32,
    cell: u32,
    // Its forest patch's tree slot plus one; 0: none.
    patch_link: u32,
    _pad1: u32,
}

// A cell's world box round its trees. min.x > max.x: a free slot.
struct Cell {
    min: vec4<f32>,
    max: vec4<f32>,
}

// One tree model. `errors`: its stored whole-tree levels' errors in metres, coarsest first; level l's bins are
// `bins[l] .. bins[l + 1]`. `l1_last` bit 0: the last level is the far mesh whole (tree_lod.rs `stored_level`);
// bit 1: a forest patch, drawn in place of the trees of its square once its finest level is whole on screen;
// bit 2: the kind has an impostor, which the old path draws past `params.far_edge`.
struct Variant {
    sphere: vec4<f32>,
    errors: array<f32, 8>,
    bins: array<u32, 8>,
    levels: u32,
    l1_last: u32,
    group_first: u32,
    group_count: u32,
}

// One range of one level of one variant: an instanced draw.
struct Bin {
    material_id: u32,
    vertex_offset: u32,
    index_offset: u32,
    first_vertex: u32,
    vertex_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// A branch group: its sphere, the error of its piece of the far mesh, and its pieces (ranges of `pieces`).
struct Group {
    sphere: vec4<f32>,
    error: f32,
    l1_first: u32,
    l1_count: u32,
    l0_first: u32,
    l0_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// A contiguous range of one primitive, with its local bounds: one draw of a walked tree.
struct Piece {
    min: vec4<f32>,
    max: vec4<f32>,
    material_id: u32,
    vertex_offset: u32,
    index_offset: u32,
    first_vertex: u32,
    vertex_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct Params {
    // left, right, bottom, top, near, far: (nx, ny, nz, d), as the cull pass's.
    planes: array<vec4<f32>, 6>,
    view_proj: mat4x4<f32>,
    // xyz the eye; w pixels per metre at one metre (tree_lod.rs `projected`'s k).
    eye: vec4<f32>,
    // The pyramid's size, its levels, and 1 when it holds this frame's depth.
    hiz: vec4<f32>,
    px: f32,
    trees: u32,
    cells: u32,
    bins: u32,
    // The walk's region: this many draws, their instances from `walk_instance_base`, arguments and bounds from
    // `walk_arg_base`.
    walk_capacity: u32,
    walk_instance_base: u32,
    walk_arg_base: u32,
    // The direct trees' instances: from `direct_base`, at most `direct_capacity`.
    direct_base: u32,
    direct_capacity: u32,
    // Where `scratch` keeps a word a tree, a word a cell, and three words a bin (count, cursor, first).
    tree_words: u32,
    cell_words: u32,
    bin_words: u32,
    // 1 (`SOMNIUM_TREE_DEBUG`): every instance's word carries its level in bits 1..3 (shading.wgsl, debug 47).
    debug: u32,
    // `SOMNIUM_TREE_PATCH`: what a forest patch's errors count for (1 as cooked, under 1 coarser); 0: no patches.
    patch_scale: f32,
    // `SOMNIUM_TREE_FAR`: from this horizontal distance a kind's old impostor draws it; 0: none.
    far_edge: f32,
    _pad2: u32,
}

const NONE: u32 = 0xffffffffu;
const WALKED: u32 = 0x80000000u;
const NO_LEVEL: u32 = 15u;
const ZNEAR: f32 = 0.1;
const BAND: f32 = 0.1;
const TREE_SHARE_WORD: u32 = 0x40000000u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> trees: array<Tree>;
@group(0) @binding(2) var<storage, read> variants: array<Variant>;
// Word 0: the walk's draw cursor. Then the per-tree, per-cell and per-bin words (`Params`).
@group(0) @binding(3) var<storage, read_write> scratch: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> instances: array<Instance>;
// tree_walk only.
@group(0) @binding(5) var<storage, read> groups: array<Group>;
@group(0) @binding(6) var<storage, read> pieces: array<Piece>;
@group(0) @binding(7) var<storage, read_write> args: array<DrawArgs>;
@group(0) @binding(8) var<storage, read_write> aabbs: array<CullAabb>;
// The late entry points only.
@group(0) @binding(9) var<storage, read> cells: array<Cell>;
@group(0) @binding(10) var<storage, read> bins: array<Bin>;
@group(0) @binding(11) var<storage, read_write> bin_args: array<DrawArgs>;
@group(0) @binding(12) var hiz: texture_2d<f32>;

// tree_lod.rs `projected`.
fn projected(error: f32, centre: vec3<f32>, radius: f32) -> f32 {
    return error * params.eye.w / max(distance(centre, params.eye.xyz) - radius, ZNEAR);
}

// tree_lod.rs `share`.
fn share(rho: f32) -> u32 {
    return u32(clamp((params.px - rho) / (params.px * BAND), 0.0, 1.0) * 255.0 + 0.5);
}

struct Pick {
    level: u32,
    q: u32,
}

// How much of a tree of variant `v` at `model` this pass draws (`SOMNIUM_TREE_FAR`, 4 Dec 2026): 255 nearer than
// the edge, 0 past it where the old path's impostor batch draws it, and between them the share that batch's own
// fade leaves (visibility.wgsl `foliage_fade_weight`: FADE_WIDTH 8 m round the edge, by horizontal distance).
fn far_share(v: u32, model: mat4x4<f32>) -> u32 {
    if params.far_edge <= 0.0 || (variants[v].l1_last & 4u) == 0u {
        return 255u;
    }
    let s = smoothstep(params.far_edge - 4.0, params.far_edge + 4.0, distance(model[3].xz, params.eye.xz));
    return u32((1.0 - s) * 255.0 + 0.5);
}

fn is_patch(v: u32) -> bool {
    return (variants[v].l1_last & 2u) != 0u;
}

// tree_lod.rs `stored_level`, for variant `v` at `scale`. A forest patch's errors count for `params.patch_scale` of them.
fn stored_level(v: u32, scale: f32, centre: vec3<f32>, radius: f32) -> Pick {
    let n = variants[v].levels;
    let s = scale * select(1.0, params.patch_scale, is_patch(v));
    for (var l = 0u; l < n; l = l + 1u) {
        let q = share(projected(variants[v].errors[l] * s, centre, radius));
        if q == 0u {
            continue;
        }
        if (variants[v].l1_last & 1u) != 0u && l + 1u == n && q < 255u {
            break;
        }
        return Pick(l, q);
    }
    return Pick(n, 255u);
}

// Whether tree `i`'s forest patch draws it (4 Dec 2026): the patch's finest level is whole on screen. The patch
// comes in by its share while its trees are still whole, and they go when it is whole: no holes, one small pop.
fn patch_takes(i: u32) -> bool {
    let link = trees[i].patch_link;
    if link == 0u || params.patch_scale <= 0.0 {
        return false;
    }
    let p = link - 1u;
    let pv = trees[p].variant;
    if pv == NONE {
        return false;
    }
    let n = variants[pv].levels;
    if n == 0u {
        return false;
    }
    let centre = (trees[p].model * vec4<f32>(variants[pv].sphere.xyz, 1.0)).xyz;
    return share(projected(variants[pv].errors[n - 1u] * params.patch_scale, centre, variants[pv].sphere.w)) >= 255u;
}

// The instance word of a form showing `q` of 255: 0 for all of it. With the debug view on, every word is a share
// word (a full share is 255, which fades nothing) and carries `tag` in bits 1..3: a stored level's index (0 the
// coarsest, at most 5), 6 a walked tree's far-mesh piece, 7 its full mesh.
fn share_word(q: u32, fades_in: bool, tag: u32) -> u32 {
    if params.debug != 0u {
        return TREE_SHARE_WORD | (min(q, 255u) << 14u) | ((tag & 7u) << 1u) | select(0u, 1u, fades_in);
    }
    if q >= 255u {
        return 0u;
    }
    return TREE_SHARE_WORD | (q << 14u) | select(0u, 1u, fades_in);
}

fn sphere_in_frustum(centre: vec3<f32>, radius: f32) -> bool {
    for (var p = 0u; p < 6u; p = p + 1u) {
        if dot(params.planes[p].xyz, centre) + params.planes[p].w < -radius {
            return false;
        }
    }
    return true;
}

fn box_in_frustum(lo: vec3<f32>, hi: vec3<f32>) -> bool {
    for (var p = 0u; p < 6u; p = p + 1u) {
        let n = params.planes[p].xyz;
        let pv = vec3<f32>(select(lo.x, hi.x, n.x >= 0.0), select(lo.y, hi.y, n.y >= 0.0), select(lo.z, hi.z, n.z >= 0.0));
        if dot(n, pv) + params.planes[p].w < 0.0 {
            return false;
        }
    }
    return true;
}

// cull.wgsl `is_occluded`, against the same pyramid.
fn is_occluded(world_min: vec3<f32>, world_max: vec3<f32>) -> bool {
    var lo = vec2<f32>(1e30);
    var hi = vec2<f32>(-1e30);
    var max_z = -1e30;
    var min_w = 1e30;
    for (var c = 0u; c < 8u; c = c + 1u) {
        let corner = vec3<f32>(
            select(world_min.x, world_max.x, (c & 1u) != 0u),
            select(world_min.y, world_max.y, (c & 2u) != 0u),
            select(world_min.z, world_max.z, (c & 4u) != 0u),
        );
        let clip = params.view_proj * vec4<f32>(corner, 1.0);
        if clip.w <= 1e-6 {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 1.0 - (ndc.y * 0.5 + 0.5));
        lo = min(lo, uv);
        hi = max(hi, uv);
        max_z = max(max_z, ndc.z);
        min_w = min(min_w, clip.w);
    }
    lo = clamp(lo, vec2<f32>(0.0), vec2<f32>(1.0));
    hi = clamp(hi, vec2<f32>(0.0), vec2<f32>(1.0));
    max_z = min(max_z, 1.0);
    if (hi.x - lo.x) * (hi.y - lo.y) > 0.25 {
        return false;
    }
    let extent = max(max((hi.x - lo.x) * params.hiz.x, (hi.y - lo.y) * params.hiz.y), 1.0);
    let level = clamp(i32(ceil(log2(extent))) - 1, 0, i32(params.hiz.z) - 1);
    let dims = vec2<f32>(textureDimensions(hiz, level));
    let t0 = vec2<i32>(clamp(lo * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
    let t1 = vec2<i32>(clamp(hi * dims, vec2<f32>(0.0), dims - vec2<f32>(1.0)));
    var furthest = 1.0;
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t0.x, t0.y), level).r);
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t1.x, t0.y), level).r);
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t0.x, t1.y), level).r);
    furthest = min(furthest, textureLoad(hiz, vec2<i32>(t1.x, t1.y), level).r);
    if furthest <= 0.0 {
        return false;
    }
    return max_z + DEPTH_TIE_REACH * depth_tie_fade(min_w) < furthest;
}

// The share of group `g`'s piece of the far mesh (tree_lod.rs `group_share`); 0 for a tree that stores none.
fn group_q(g: u32, has_l1: bool, model: mat4x4<f32>, scale: f32) -> u32 {
    if !has_l1 {
        return 0u;
    }
    let centre = (model * vec4<f32>(groups[g].sphere.xyz, 1.0)).xyz;
    return share(projected(groups[g].error * scale, centre, groups[g].sphere.w * scale));
}

// Walk draw `slot`: piece `p` of a tree at `model`.
fn emit(slot: u32, model: mat4x4<f32>, p: u32, word: u32) {
    let i = params.walk_instance_base + slot;
    let a = params.walk_arg_base + slot;
    instances[i] = Instance(model, pieces[p].material_id, pieces[p].vertex_offset, pieces[p].index_offset, word);
    args[a] = DrawArgs(pieces[p].vertex_count, 1u, pieces[p].first_vertex, i);
    // Cone test off (w = 2): the region draws two-sided, as the batches' does.
    aabbs[a] = CullAabb(vec4<f32>(pieces[p].min.xyz, 0.0), vec4<f32>(pieces[p].max.xyz, 0.0),
                        vec4<f32>(0.0, 0.0, 0.0, 2.0));
}

@compute @workgroup_size(64)
fn tree_walk(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.trees {
        return;
    }
    atomicStore(&scratch[params.tree_words + i], 0u);
    let v = trees[i].variant;
    if v == NONE || is_patch(v) || patch_takes(i) {
        return;
    }
    let model = trees[i].model;
    if far_share(v, model) == 0u {
        return;
    }
    let scale = length(model[0].xyz);
    let centre = (model * vec4<f32>(variants[v].sphere.xyz, 1.0)).xyz;
    let radius = variants[v].sphere.w * scale;
    if !sphere_in_frustum(centre, radius) {
        return;
    }
    let n = variants[v].levels;
    let has_l1 = (variants[v].l1_last & 1u) != 0u;
    let pick = stored_level(v, scale, centre, radius);
    // The walk's own share: all of it, or what the finest stored level leaves while it comes in.
    var out_q = 255u;
    if pick.level < n {
        // A stored level draws. The walk shows the rest only beside the finest level of a tree with no far mesh:
        // with one, the far mesh whole is the level before the walk, and it is the walk's own triangles.
        if has_l1 || pick.level + 1u != n || pick.q >= 255u {
            return;
        }
        out_q = 255u - pick.q;
    }
    let g0 = variants[v].group_first;
    let g1 = g0 + variants[v].group_count;
    var need = 0u;
    for (var g = g0; g < g1; g = g + 1u) {
        let q = group_q(g, has_l1, model, scale);
        if q > 0u {
            need += groups[g].l1_count;
        }
        if q < 255u {
            need += groups[g].l0_count;
        }
    }
    if need == 0u {
        return;
    }
    let start = atomicAdd(&scratch[0], need);
    if start + need > params.walk_capacity {
        // No room: tree_select draws its finest stored level instead.
        return;
    }
    atomicStore(&scratch[params.tree_words + i], WALKED);
    var slot = start;
    for (var g = g0; g < g1; g = g + 1u) {
        let q = group_q(g, has_l1, model, scale);
        if q > 0u {
            let word = share_word(q, true, 6u);
            for (var p = groups[g].l1_first; p < groups[g].l1_first + groups[g].l1_count; p = p + 1u) {
                emit(slot, model, p, word);
                slot = slot + 1u;
            }
        }
        if q < 255u {
            let word = share_word(min(255u - q, out_q), false, 7u);
            for (var p = groups[g].l0_first; p < groups[g].l0_first + groups[g].l0_count; p = p + 1u) {
                emit(slot, model, p, word);
                slot = slot + 1u;
            }
        }
    }
}

@compute @workgroup_size(64)
fn tree_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if c >= params.cells {
        return;
    }
    let lo = cells[c].min.xyz;
    let hi = cells[c].max.xyz;
    var shown = 0u;
    if lo.x <= hi.x && box_in_frustum(lo, hi) && !(params.hiz.w > 0.5 && is_occluded(lo, hi)) {
        shown = 1u;
    }
    atomicStore(&scratch[params.cell_words + c], shown);
}

// Count a tree into every bin of `level` of variant `v`.
fn count_into(v: u32, level: u32) {
    for (var b = variants[v].bins[level]; b < variants[v].bins[level + 1u]; b = b + 1u) {
        atomicAdd(&scratch[params.bin_words + 3u * b], 1u);
    }
}

@compute @workgroup_size(64)
fn tree_select(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.trees {
        return;
    }
    let word = params.tree_words + i;
    let walked = atomicLoad(&scratch[word]) == WALKED;
    atomicStore(&scratch[word], NO_LEVEL);
    let v = trees[i].variant;
    if v == NONE || patch_takes(i) {
        return;
    }
    // A forest patch draws stored levels only, each by its share: its trees draw themselves until it is whole.
    let own_patch = is_patch(v);
    if own_patch && params.patch_scale <= 0.0 {
        return;
    }
    if atomicLoad(&scratch[params.cell_words + trees[i].cell]) == 0u {
        return;
    }
    let model = trees[i].model;
    let scale = length(model[0].xyz);
    let centre = (model * vec4<f32>(variants[v].sphere.xyz, 1.0)).xyz;
    let radius = variants[v].sphere.w * scale;
    if !sphere_in_frustum(centre, radius) {
        return;
    }
    if params.hiz.w > 0.5 && is_occluded(centre - vec3<f32>(radius), centre + vec3<f32>(radius)) {
        return;
    }
    let n = variants[v].levels;
    if n == 0u {
        return;
    }
    var pick = stored_level(v, scale, centre, radius);
    // Whether the next finer stored level shows the rest of a part share.
    var finer = false;
    if pick.level == n {
        if walked || own_patch {
            return;
        }
        // The walk had no room for it: the finest stored level, whole.
        pick = Pick(n - 1u, 255u);
    } else if pick.q < 255u {
        if pick.level + 1u < n {
            finer = true;
        } else if !walked && !own_patch {
            pick.q = 255u;
        }
    }
    // In the impostor's hand-over band the tree is one level, going out as the impostor comes in (bit 13).
    let far_q = far_share(v, model);
    if far_q == 0u {
        return;
    }
    if far_q < 255u {
        finer = false;
        pick.q = far_q;
    }
    count_into(v, pick.level);
    if finer {
        count_into(v, pick.level + 1u);
    }
    atomicStore(&scratch[word], pick.level | (pick.q << 4u) | (select(0u, 1u, finer) << 12u)
        | (select(0u, 1u, far_q < 255u) << 13u));
}

@compute @workgroup_size(1)
fn tree_layout() {
    var first = 0u;
    for (var b = 0u; b < params.bins; b = b + 1u) {
        let w = params.bin_words + 3u * b;
        var n = atomicLoad(&scratch[w]);
        if first + n > params.direct_capacity {
            n = 0u;
        }
        atomicStore(&scratch[w + 1u], 0u);
        atomicStore(&scratch[w + 2u], first);
        bin_args[b] = DrawArgs(bins[b].vertex_count, n, bins[b].first_vertex, params.direct_base + first);
        first = first + n;
    }
}

// Write a tree's instance into every bin of `level` of variant `v`.
fn place(model: mat4x4<f32>, v: u32, level: u32, word: u32) {
    for (var b = variants[v].bins[level]; b < variants[v].bins[level + 1u]; b = b + 1u) {
        let w = params.bin_words + 3u * b;
        let k = atomicAdd(&scratch[w + 1u], 1u);
        if k < bin_args[b].instance_count {
            instances[params.direct_base + atomicLoad(&scratch[w + 2u]) + k] =
                Instance(model, bins[b].material_id, bins[b].vertex_offset, bins[b].index_offset, word);
        }
    }
}

@compute @workgroup_size(64)
fn tree_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.trees {
        return;
    }
    let w = atomicLoad(&scratch[params.tree_words + i]);
    let level = w & 15u;
    if level == NO_LEVEL {
        return;
    }
    let q = (w >> 4u) & 255u;
    let v = trees[i].variant;
    let model = trees[i].model;
    place(model, v, level, share_word(q, ((w >> 13u) & 1u) == 0u, min(level, 5u)));
    if ((w >> 12u) & 1u) != 0u {
        place(model, v, level + 1u, share_word(255u - q, false, min(level + 1u, 5u)));
    }
}
