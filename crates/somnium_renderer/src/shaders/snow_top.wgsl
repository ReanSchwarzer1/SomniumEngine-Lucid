// The land from above, for the winter country's snow (snow_deep.wgsl's `snow_top`; sky, 26 Dec 2026): per cell the height of
// the topmost solid thing, by one ray straight down. pass/snow_top.rs asks for the cells the eye has newly come near and
// for a band of the others each frame, so the picture follows what streams in.
enable wgpu_ray_query;

struct SnowTopJob {
    /// The first cell, counted from the world's origin, and how many along x and z.
    corner: vec2<i32>,
    size: vec2<u32>,
    /// Where the square begins in `cells`, its cells a side (a power of two), a cell's metres, the height the rays start at.
    base: u32,
    side: u32,
    cell: f32,
    from_y: f32,
}

@group(0) @binding(0) var accel: acceleration_structure;
@group(0) @binding(1) var<storage, read_write> cells: array<f32>;
@group(0) @binding(2) var<uniform> job: SnowTopJob;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if any(gid.xy >= job.size) {
        return;
    }
    let at = job.corner + vec2<i32>(gid.xy);
    let mid = (vec2<f32>(at) + 0.5) * job.cell;
    // 0x1 twice: every triangle solid, and only the solid casters (cut-out leaves and needles let snow by).
    var rq: ray_query;
    rayQueryInitialize(&rq, accel, RayDesc(0x1u, 0x1u, 0.0, 1500.0, vec3<f32>(mid.x, job.from_y, mid.y), vec3<f32>(0.0, -1.0, 0.0)));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    let top = select(-1.0e9, job.from_y - hit.t, hit.kind != RAY_QUERY_INTERSECTION_NONE);
    let slot = vec2<u32>(at & vec2<i32>(i32(job.side) - 1));
    cells[job.base + slot.y * job.side + slot.x] = top;
}
