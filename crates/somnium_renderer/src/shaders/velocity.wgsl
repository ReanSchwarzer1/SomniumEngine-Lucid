// Somnium Engine — screen-space velocity (Phase 24AD).
//!include "global_pool.wgsl"
//!include "grass_pool.wgsl"
//!include "wind.wgsl"
//
// Where each pixel was on the previous frame, in UV space. Written once and
// consumed by anything that needs to walk backwards through time: motion blur
// (24Z) needs it to know which direction to smear, and it is the surface a
// future skinning or rigid-body system plugs its object motion into.
//
// # What this does and does not cover
//
// Reconstructing the world position from *this* frame's depth and projecting it
// with the previous frame's matrix gives the exact motion of a **static** point
// under a **moving camera**. A point that moved on its own (C2, 16 October 2026:
// held tools, a body walking, a skinned hand) comes from `motion`: per instance,
// its previous model matrix (the renderer keys last frame's transforms by mesh
// and order, since the draw queue is sorted afresh) and, for a skinned mesh,
// where last frame's deformed vertices are kept. The pixel's point is found on
// its own triangle (the visibility buffer says which), and the same point of
// that triangle last frame is projected with the previous camera.
//
// # Reference
//
// `WickedEngine-master/WickedEngine/shaders/visibility_velocityCS.hlsl` — the
// structure of a velocity pass over a visibility buffer, the `(0.5, -0.5)`
// clip-to-UV scale, the clamp to [-1, 1], and the trick for the background:
// a pixel with no geometry is treated as a point on the far plane along its own
// ray, so camera *rotation* still produces velocity for the sky. Without that
// the sky is the one part of the frame that never blurs, which reads as a hole
// punched through the motion.
//
// **Jitter.** Wicked subtracts the TAA jitter from both ends. Somnium's
// matrices are un-jittered here instead, which is the same correction applied
// one level up: `TaaPass::record` already established that both ends of a
// reprojection must be un-jittered, having measured 51 000 of 51 000 pixels
// reprojecting wrongly with a still camera when they were not.

struct VelocityParams {
    /// Un-jittered, current frame, camera-relative (projection x rotation alone): reconstructs the point
    /// relative to `view.camera_pos`. `prev_view_proj` takes that same point (it carries the camera's step).
    inv_view_proj: mat4x4<f32>,
    /// Un-jittered, previous frame.
    prev_view_proj: mat4x4<f32>,
    inv_resolution: vec2<f32>,
    /// Zero on the first frame and after a camera cut, where "previous" means
    /// nothing and a velocity would be a fabrication.
    valid: f32,
    _pad: f32,
}

// @group(0) is the global pool (instances, materials, the view buffer's wind).
@group(1) @binding(0) var depth_tex: texture_depth_2d;
@group(1) @binding(1) var<uniform> vp: VelocityParams;
// Which instance covers the pixel, for foliage that moves on its own.
@group(1) @binding(2) var vis_tex: texture_2d<u32>;

struct InstanceMotion {
    prev_model: mat4x4<f32>,
    /// Where last frame's pose of a skinned mesh starts in `previous_pose`, or 0xffffffff.
    prev_vertex_base: u32,
    /// 0: nothing of its own (the camera and wind cover it).
    moving: u32,
    _pad0: u32,
    _pad1: u32,
}
@group(1) @binding(3) var<storage, read> motion: array<InstanceMotion>;
@group(1) @binding(4) var<storage, read> previous_pose: array<Vertex>;

fn vertex_position(v: Vertex) -> vec3<f32> {
    return vec3<f32>(v.pos_x, v.pos_y, v.pos_z);
}

/// `SOMNIUM_FROM_EYE` (light_switches.rs; lane engine, 27 Dec 2026, after lane player's patch): the corners of all that is
/// not terrain are taken from the eye with the origins subtracted FIRST. In world metres 15 km out f32 has steps of 1 mm,
/// and a face looked at from half a metre snapped to that grid. Visibility, shading, velocity and transparent draw the
/// same point by the same sum. Terrain keeps the old one: its tiles meet on one rounding. Off, nothing changes.
const FROM_EYE: bool = false;
/// Of `SOMNIUM_FROM_EYE`'s sums, always on for one thing alone: the player's own body (instance.rs `FIRST_PERSON`, 2 Jan 2027).
const FIRST_PERSON: u32 = 0x800u;

/// A point of a mesh where `model` puts it: in world metres, or from this frame's eye with `from_eye`.
fn placed(model: mat4x4<f32>, p: vec3<f32>, from_eye: bool) -> vec3<f32> {
    if from_eye {
        return (model * vec4<f32>(p, 0.0)).xyz + (model[3].xyz - view.camera_pos);
    }
    return (model * vec4<f32>(p, 1.0)).xyz;
}

/// Where `world` (as `placed` counts) was last frame, for a pixel of instance `id`'s triangle `prim` that moved on its own.
fn previous_world(id: u32, prim: u32, world: vec3<f32>, from_eye: bool) -> vec3<f32> {
    let inst = instances[id];
    let mo = motion[id];
    let base = inst.index_offset + prim * 3u;
    let i0 = indices[base];
    let i1 = indices[base + 1u];
    let i2 = indices[base + 2u];
    let a = placed(inst.model, vertex_position(vertices[inst.vertex_offset + i0]), from_eye);
    let b = placed(inst.model, vertex_position(vertices[inst.vertex_offset + i1]), from_eye);
    let c = placed(inst.model, vertex_position(vertices[inst.vertex_offset + i2]), from_eye);
    // The point's place on its triangle (barycentric), then the same place on last frame's triangle.
    let e0 = b - a;
    let e1 = c - a;
    // The depth was drawn a jitter's step beside this pixel's ray, so `world` lies off a tilted triangle. Laid down on it
    // square it came to stand beside the ray, and a still hand was said to move by up to half a pixel, another way each
    // frame: the scaler's history of all that moves on its own jumped by a pixel at two of the jitter's eight steps, with
    // black torn rims (player's count, 29 Dec 2026). So the point is taken where the pixel's own ray meets the triangle.
    let eye = select(view.camera_pos, vec3<f32>(0.0), from_eye);
    let ray = world - eye;
    let normal = cross(e0, e1);
    let along = dot(normal, a - eye) / dot(normal, ray);
    let e2 = eye + ray * select(1.0, along, abs(along - 1.0) < 0.1) - a;
    let d00 = dot(e0, e0);
    let d01 = dot(e0, e1);
    let d11 = dot(e1, e1);
    let d20 = dot(e2, e0);
    let d21 = dot(e2, e1);
    let denom = d00 * d11 - d01 * d01;
    var w = vec3<f32>(1.0 / 3.0);
    if abs(denom) > 1e-12 {
        let v = (d11 * d20 - d01 * d21) / denom;
        let u = (d00 * d21 - d01 * d20) / denom;
        w = vec3<f32>(1.0 - v - u, v, u);
    }
    var pa = vertex_position(vertices[inst.vertex_offset + i0]);
    var pb = vertex_position(vertices[inst.vertex_offset + i1]);
    var pc = vertex_position(vertices[inst.vertex_offset + i2]);
    if mo.prev_vertex_base != 0xffffffffu {
        pa = vertex_position(previous_pose[mo.prev_vertex_base + i0]);
        pb = vertex_position(previous_pose[mo.prev_vertex_base + i1]);
        pc = vertex_position(previous_pose[mo.prev_vertex_base + i2]);
    }
    let local = pa * w.x + pb * w.y + pc * w.z;
    return placed(mo.prev_model, local, from_eye);
}

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, -y, 0.0, 1.0);
    return out;
}

/// Un-project an NDC point with the current inverse view-projection: camera-relative.
fn world_from_ndc(ndc: vec3<f32>) -> vec3<f32> {
    let p = vp.inv_view_proj * vec4<f32>(ndc, 1.0);
    return p.xyz / p.w;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec2<f32> {
    if vp.valid < 0.5 {
        return vec2<f32>(0.0);
    }

    let coord = vec2<i32>(in.clip_pos.xy);
    let uv = (vec2<f32>(coord) + 0.5) * vp.inv_resolution;
    let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let depth = textureLoad(depth_tex, coord, 0);

    var world: vec3<f32>;
    if depth <= 0.0 {
        // No geometry. Take a point far along this pixel's ray rather than
        // returning zero: the sky does move on screen when the camera turns,
        // and a zero there would leave it the only unblurred part of a whip pan.
        // At depth 1e-7, some 350 km out at the game's near plane: reversed-Z's
        // 0 un-projects to a point at infinity whose w is 0 (Sunscar, 6 Nov 2026).
        world = world_from_ndc(vec3<f32>(ndc_xy, 1e-7));
    } else {
        world = world_from_ndc(vec3<f32>(ndc_xy, depth));
    }

    // A point that moved on its own: where the same point of its triangle was last frame.
    var moved = false;
    if depth > 0.0 {
        let vis = textureLoad(vis_tex, coord, 0).xy;
        if vis.x != 0u && vis.x - 1u < arrayLength(&motion) && motion[vis.x - 1u].moving != 0u {
            // ponytail: world space for the instance's matrices, ~1 mm steps 15 km out; fine for motion.
            // With FROM_EYE, and for his own body, they are taken from the eye instead.
            let from_eye = FROM_EYE || instances[vis.x - 1u]._padding == FIRST_PERSON;
            let seen_from = select(view.camera_pos, vec3<f32>(0.0), from_eye);
            world = previous_world(vis.x - 1u, vis.y, world + seen_from, from_eye) - seen_from;
            moved = true;
        }
    }

    // Foliage wind moves a point without the camera moving: take this frame's
    // swayed position back to its rest pose (two fixed-point steps; the sway
    // barely depends on where along it the point is) and forward to where the
    // wind had it last frame. Same `wind_offset` as every raster pass.
    if depth > 0.0 && !moved {
        let vis = textureLoad(vis_tex, coord, 0).xy;
        if vis.x != 0u {
            let inst = instances[vis.x - 1u];
            let m = materials[inst.material_id];
            if m.terrain_index < 0 && (m.wind_bend > 0.0 || m.wind_flutter > 0.0) {
                var pivot = inst.model[3].xyz;
                var bend = m.wind_bend;
                var flutter = m.wind_flutter;
                // A grass blade (grass_pool.wgsl) sways about its own root, by its own stiffness.
                if grass_material(m) {
                    var blade = grass_load(inst.vertex_offset + (vis.y >> GRASS_TRI_BITS));
                    if GRASS_FAR && blade.real && blade.segments == 1u {
                        blade = grass_tuft_leaf(blade, vis.y & ((1u << GRASS_TRI_BITS) - 1u));
                    }
                    pivot = blade.root;
                    let w = grass_wind(blade, m.wind_bend, m.wind_flutter);
                    bend = w.x;
                    flutter = w.y;
                }
                let here = world + view.camera_pos;
                var rest = here - wind_offset(here, pivot, bend, flutter,
                                               view.wind_time.x, view.wind, view.camera_pos);
                rest = here - wind_offset(rest, pivot, bend, flutter,
                                           view.wind_time.x, view.wind, view.camera_pos);
                world = rest + wind_offset(rest, pivot, bend, flutter,
                                           view.wind_time.y, view.wind, view.camera_pos) - view.camera_pos;
            }
        }
    }

    let prev_clip = vp.prev_view_proj * vec4<f32>(world, 1.0);
    if prev_clip.w <= 0.0 {
        // Behind the previous camera: there is no history for this pixel and a
        // projected position would be mirrored through the origin.
        return vec2<f32>(0.0);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;

    // Clip → UV. The y flip is the same one the NDC construction above applies.
    let velocity = (prev_ndc - ndc_xy) * vec2<f32>(0.5, -0.5);

    // Clamped as Wicked clamps it. A pixel that reprojects off the far side of
    // the screen would otherwise hand motion blur a gather direction hundreds
    // of screens long, and the loop would read the same clamped edge texel for
    // every tap.
    return clamp(velocity, vec2<f32>(-1.0), vec2<f32>(1.0));
}
