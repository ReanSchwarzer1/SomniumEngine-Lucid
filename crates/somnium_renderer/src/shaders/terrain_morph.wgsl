// Phase 25C: the CDLOD vertex morph, in one place so every pass that draws or rebuilds a terrain chunk sees the same
// ground. The visibility pass morphed alone, so the shading pass rebuilt the unmorphed triangle under a morphed pixel
// and the shadow pass drew the unmorphed chunk (Sunscar, 5 Nov 2026, turning the morph on).
//
// `packed` is the chunk's Instance._padding (terrain/mod.rs `morph_word`): bits 0-3 lod, 4-6 log2 of its cells, 7-10 its
// fine edges (west, east, north, south), 11 whole, 12 levels, 13 on, 14-21 lod_base, 22-31 morph_start. `pos` is the vertex's chunk-local position and `index` its index in the chunk; `vertices` is the
// including module's vertex array. Off (the bit clear, or anything not a terrain chunk) returns `pos` unchanged.
/// `SOMNIUM_TERRAIN_MORPH_FIX=1` (light_switches.rs, sunscar-engine 4 Dec 2026, the film sheet's finding 5): a morphing
/// vertex goes to the coarse vertex it takes its height from, not to the rounded grid point beside it.
const TERRAIN_MORPH_FIX: bool = false;

/// Vertex `index` of a chunk of `verts` a side, on the grid of every `step`th vertex: itself, or the one it falls to.
fn terrain_fallen(index: u32, verts: u32, vertex_offset: u32, step: u32) -> vec3<f32> {
    let i = (index / verts / step) * step * verts + (index % verts / step) * step;
    let v = vertices[vertex_offset + i];
    return vec3<f32>(v.pos_x, v.pos_y, v.pos_z);
}

fn terrain_morph(
    pos: vec3<f32>,
    index: u32,
    vertex_offset: u32,
    packed: u32,
    model: mat4x4<f32>,
    camera: vec3<f32>,
) -> vec3<f32> {
    let lod = packed & 15u;
    if ((packed >> 13u) & 1u) == 0u {
        return pos;
    }
    let cells = 1u << ((packed >> 4u) & 7u);
    let verts = cells + 1u;
    let lod_base = max(f32((packed >> 14u) & 255u), 1.0);
    let morph_start_frac = f32((packed >> 22u) & 1023u) / 1023.0;
    let world = (model * vec4<f32>(pos, 1.0)).xyz;
    let dist = length(world - camera);
    if ((packed >> 12u) & 1u) != 0u {
        // `SOMNIUM_TERRAIN_MORPH_LEVELS=1` (lane engine, 28 Dec 2026, Veruce's slits). A chunk kept finer than its
        // distance asks (water crosses it, it holds a hole, or it stands beside such a one) morphed to ITS next level
        // and stopped there, while the chunk next door morphed to the level after: on a cliff the one shared edge then
        // stood tens of metres apart, and the sky showed between. So a vertex takes the level its own distance asks,
        // whatever its chunk's: two chunks put a shared vertex in one place. A chunk kept whole for water or a hole
        // keeps its inside as it is, and the edges it shares with another such chunk.
        let vx = index % verts;
        let vz = index / verts;
        let edges = u32(vx == 0u) | (u32(vx == cells) << 1u) | (u32(vz == 0u) << 2u) | (u32(vz == cells) << 3u);
        if ((packed >> 11u) & 1u) != 0u && (edges & ~(packed >> 7u) & 15u) == 0u {
            return pos;
        }
        let asked = u32(clamp(floor(log2(max(dist, 1.0) / lod_base)), 0.0, 4.0)); // mesh.rs MAX_TERRAIN_LOD
        let level = max(asked, lod);
        let near = lod_base * exp2(f32(level));
        let k = saturate((dist / near - 1.0 - morph_start_frac) / max(1.0 - morph_start_frac, 0.001));
        if level == lod && k <= 0.0 {
            return pos;
        }
        let here = terrain_fallen(index, verts, vertex_offset, min(1u << level, cells));
        return mix(here, terrain_fallen(index, verts, vertex_offset, min(2u << level, cells)), k);
    }
    let range_start = lod_base * exp2(f32(lod));
    let range_end = lod_base * exp2(f32(lod + 1u));
    let morph_start = mix(range_start, range_end, morph_start_frac);
    let morph_k = saturate((dist - morph_start) / max(range_end - morph_start, 1.0));
    if morph_k <= 0.0 {
        return pos;
    }
    let cell = vertices[vertex_offset + 1u].pos_x - vertices[vertex_offset].pos_x;
    let next_cell = cell * f32(1u << (lod + 1u));
    let snapped = floor(pos.xz / next_cell + 0.5) * next_cell;
    let step = 1u << (lod + 1u);
    let vx = index % verts;
    let vz = index / verts;
    let i_c = (vz / step) * step * verts + (vx / step) * step;
    let coarse = vertices[vertex_offset + i_c];
    if TERRAIN_MORPH_FIX {
        // The coarse vertex whole: its height and its place (the index above floors; `snapped` rounds, so an odd
        // vertex went to coarse vertex k+1 with vertex k's height, and slopes stepped toward each band's end).
        return mix(pos, vec3<f32>(coarse.pos_x, coarse.pos_y, coarse.pos_z), morph_k);
    }
    return vec3<f32>(mix(pos.x, snapped.x, morph_k), mix(pos.y, coarse.pos_y, morph_k), mix(pos.z, snapped.y, morph_k));
}
