// Deep winter's snow (sky, 25 Dec 2026; `SOMNIUM_DEEP_SNOW=1`, define DEEP_SNOW). Included by shading.wgsl, which calls
// `apply_snow_deep` in place of `apply_snow`. Where the snowline map puts the line far under the ground (500 m and
// more: the winter country, data/weather/winter.snowline) snow lies as it does after weeks of it:
//   - on everything that faces the sky and sees it: one ray up, so none under a roof, in a gallery or in a room;
//   - never on a face that looks sideways or down, but for a rounded lip over the top edge of a sill, a step, a rail or
//     a wall top; and never on the ledges between a wall's stones;
//   - soft: broad swells, drifts and grain, and the ground's own small relief under it;
//   - in patches on needles, leaves and bushes, more of it seen from above; and on the far ground.
// Everywhere else `snow_deep` is 0 and the answer is `apply_snow`'s, unchanged.

/// How far the ground stands in winter, 0..1: 0 wherever the map does not hold.
fn snow_deep(world: vec3<f32>) -> f32 {
    let local = snow_line_at(world.xz);
    return smoothstep(500.0, 800.0, world.y - local.x) * local.y;
}

/// Metres along `dir` to the first solid thing (opaque casters; leaves and needles let snow by), or -1. `front` of the
/// answer is 1 when it is that thing's outer side. `flags` 0x1 (force opaque) for the nearest, 0x5 for any.
fn snow_trace(flags: u32, origin: vec3<f32>, dir: vec3<f32>, near: f32, far: f32) -> vec2<f32> {
//!if LOCAL_SHADOWS
    if (cluster_params.shading_mode & 16u) != 0u {
        var rq: ray_query;
        rayQueryInitialize(&rq, local_shadow_accel, RayDesc(flags, 0x1u, near, far, origin, dir));
        rayQueryProceed(&rq);
        let hit = rayQueryGetCommittedIntersection(&rq);
        if hit.kind != RAY_QUERY_INTERSECTION_NONE {
            return vec2<f32>(hit.t, select(0.0, 1.0, hit.front_face));
        }
    }
//!endif
    return vec2<f32>(-1.0, 0.0);
}

/// How much of the falling snow reaches `start` (a little off the surface), 0..1. Snow falls leaning with the wind, so it drives a little way in under
/// an eave on the windward side and leaves a bare strip on the lee; the edge wanders over half a metre. A branch or a
/// rope overhead stops one ray and not the second, so it bares nothing.
fn snow_open(start: vec3<f32>, near: f32, dist: f32) -> f32 {
    if dist > 260.0 {
        return 1.0;
    }
    let wind = snow_params.p3.xy / max(length(snow_params.p3.xy), 1e-4);
    var wander = vec2<f32>(snow_noise(start.xz + start.y, 0.37), snow_noise(start.zx - start.y, 0.41)) - 0.5;
    // Near, the edge of a roof's shelter is no line: the snow thins out in crumbs over a hand or two of floor.
    let footprint = dist * snow_params.p2.w;
    let s1 = start.xz + start.y * vec2<f32>(0.83, -0.57);
    wander += (vec2<f32>(snow_noise(s1, 0.031), snow_noise(s1.yx + 9.3, 0.027)) - 0.5) * 1.9 * snow_fade(footprint, 0.029);
    wander += (vec2<f32>(snow_noise(s1, 0.0095), snow_noise(s1.yx + 5.1, 0.0087)) - 0.5) * 1.3 * snow_fade(footprint, 0.009);
    let a = normalize(vec3<f32>(-wind.x * 0.17 + wander.x * 0.12, 1.0, -wind.y * 0.17 + wander.y * 0.12));
    if snow_trace(0x5u, start, a, near, 70.0).x < 0.0 {
        return 1.0;
    }
    let b = normalize(vec3<f32>(wind.x * 0.06 - wander.x * 0.2, 1.0, wind.y * 0.06 - wander.y * 0.2));
    if snow_trace(0x5u, start, b, near, 70.0).x < 0.0 {
        return 0.5 + 0.6 * wander.x;
    }
    return 0.0;
}

/// The lying snow's own skin: slope (d height / dx, dz) of swells, drifts across the wind and grain, each gone before a
/// pixel is too coarse for it.
fn snow_skin(xz: vec2<f32>, footprint: f32, drift: f32) -> vec2<f32> {
    let wind = select(vec2<f32>(0.0, 1.0), normalize(snow_params.p3.xy), length(snow_params.p3.xy) > 1e-3);
    let side = vec2<f32>(-wind.y, wind.x);
    var g = vec2<f32>(0.0);
    let swell = snow_noise_d(xz / 2.3);
    g += swell.yz / 2.3 * 0.22 * drift * snow_fade(footprint, 2.3);
    let pillow = snow_noise_d(xz / 0.62 + 31.7);
    g += pillow.yz / 0.62 * 0.045 * snow_fade(footprint, 0.62);
    let ripple = snow_noise_d(vec2<f32>(dot(xz, wind) / 0.34, dot(xz, side) / 1.9));
    g += (wind * (ripple.y / 0.34) + side * (ripple.z / 1.9)) * 0.014 * drift * snow_fade(footprint, 0.34);
    let grain = snow_noise_d(xz / 0.021);
    g += grain.yz / 0.021 * 0.0016 * snow_fade(footprint, 0.021);
    let crumb = snow_noise_d(xz / 0.0063 + 7.1);
    g += crumb.yz / 0.0063 * 0.0005 * snow_fade(footprint, 0.0063);
    return g;
}

/// Lay snow of cover `amount` with the shading normal `n` on `s`.
fn snow_lay(s_in: Surface, amount: f32, n: vec3<f32>, edge: f32) -> Surface {
    var s = s_in;
    let age = saturate(snow_params.p1.z * 0.5 + edge);
    let albedo = mix(vec3<f32>(0.80, 0.835, 0.875), vec3<f32>(0.60, 0.615, 0.63), age);
    s.albedo = mix(s.albedo, albedo, amount);
    s.roughness = mix(s.roughness, mix(0.62, 0.8, age), amount);
    s.metallic *= 1.0 - amount;
    s.normal = normalize(mix(s.normal, n, amount));
    s.bent_normal = normalize(mix(s.bent_normal, n, amount));
    s.occlusion = mix(s.occlusion, max(s.occlusion, 0.88), amount);
    return s;
}

/// The share of the ground (terrain and far ground) that holds snow, 0..1. Snow lies up to some 55 degrees and thins out
/// by 65, sooner on ribs and faces the wind strikes, later in gullies and on the lee side; it breaks against the rock's
/// own relief (`shading_n` against `geo_n`) at every size a pixel can hold, and rock too steep for it is still dusted.
/// Where a pixel covers metres the edge is soft: rock and snow are mixed in it.
fn snow_ground_cover(world: vec3<f32>, geo_n: vec3<f32>, shading_n: vec3<f32>, footprint: f32) -> f32 {
    let q = world.xz + world.y * vec2<f32>(0.61, -0.43);
    let steep = length(geo_n.xz);
    let fall = select(vec2<f32>(1.0, 0.0), geo_n.xz / max(steep, 1e-4), steep > 1e-3);
    let wind = snow_params.p3.xy / max(length(snow_params.p3.xy), 1e-4);
    let on_slope = smoothstep(0.35, 0.65, steep);
    var h = geo_n.y + (shading_n.y - geo_n.y) * 0.45 + 0.07 * dot(fall, wind) * steep;
    h += (snow_noise(q, 71.0) - 0.5) * 0.16 * snow_fade(footprint, 71.0);
    h += (snow_noise(q, 17.0) - 0.5) * 0.17 * snow_fade(footprint, 17.0);
    h += (snow_noise(q, 4.3) - 0.5) * 0.15 * snow_fade(footprint, 4.3);
    h += (snow_noise(q, 1.1) - 0.5) * 0.12 * snow_fade(footprint, 1.1);
    h += (snow_noise(q, 0.27) - 0.5) * 0.10 * snow_fade(footprint, 0.27);
    h += (snow_streaks(world.xz, fall, 9.0, 60.0) - 0.5) * 0.30 * snow_fade(footprint, 9.0) * on_slope;
    h += (snow_streaks(world.xz, fall, 47.0, 260.0) - 0.5) * 0.34 * snow_fade(footprint, 47.0) * on_slope;
    let soft = mix(0.045, 0.10, smoothstep(0.2, 3.0, footprint));
    let lies = smoothstep(0.52 - soft, 0.52 + soft, h);
    // Blown snow in the cracks of a face: up to a third of it, none on what hangs over.
    let speck = snow_noise(q * vec2<f32>(1.0, 0.7), 0.6) * 0.6 + snow_noise(q, 0.16) * 0.4;
    let near = snow_fade(footprint, 0.6);
    let dusted = mix(0.13, smoothstep(0.56, 0.7, speck + 0.25 * (shading_n.y - geo_n.y)) * 0.8, near) * smoothstep(0.0, 0.35, h);
    return max(lies, dusted);
}

/// How far the ground here is a way that feet and wheels keep open, 0..1, from the terrain's three strongest layers (their
/// slots over 31, and their weights). A road's paint puts earth and mud in its ruts, so its ruts wear through first.
// ponytail: the slots are Sunscar's palette, the same in all four of its ground sets (data/biomes/sets.json): mud 5, gravel
// track 7, ruin ground 10 (door yards), trodden earth 13, paving 24, cobbles 30. A scene's own list in p1 when another
// game has a winter.
fn snow_way(slots: vec3<f32>, weights: vec3<f32>) -> f32 {
    var way = 0.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let slot = i32(slots[i] * 31.0 + 0.5);
        let worn = select(0.0, 1.0, slot == 5 || slot == 13)
            + select(0.0, 0.6, slot == 7) + select(0.0, 0.45, slot == 24 || slot == 30)
            + select(0.0, 0.35, slot == 10);
        way += worn * weights[i];
    }
    return saturate(way);
}

/// How well a face holds snow by its own size, 0..1. Along three lines through `world` it measures how far the face runs
/// before something rises beside it or it breaks off. A shelf at the foot of something needs a hand's width and more (a
/// dry wall's joints, a batten and a moulding stay bare); a free top holds a cap however narrow it is while it is level
/// (a rail), and less and less as it tilts, so a steep handrail and the chamfer of a stone hold none. A roof is wide.
fn snow_hold(world: vec3<f32>, face_n: vec3<f32>, wander: f32) -> f32 {
    let reach = 0.3;
    let side = normalize(cross(face_n, vec3<f32>(0.0, 0.31, 0.95)));
    let fore = cross(side, face_n);
    // Most of what faces up is wide: where three rays down to a ring round the point all find it going on, it holds.
    let eye_at = world + face_n * 0.22;
    var whole = 0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let turn = f32(i) * 2.0943951 + 0.4;
        let to = (side * cos(turn) + fore * sin(turn)) * reach - face_n * 0.22;
        let len = length(to);
        let t = snow_trace(0x5u, eye_at, to / len, 0.0, len * 1.16).x;
        whole += select(0, 1, t > len * 0.86);
    }
    if whole == 3 {
        return 1.0;
    }
    let steep = 1.0 - smoothstep(0.70, 0.94, face_n.y);
    var hold = 1.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let turn = f32(i) * 1.0471976 + 0.4;
        let line = side * cos(turn) + fore * sin(turn);
        var span = 0.0;
        var shelf = false;
        for (var k = 0u; k < 2u; k = k + 1u) {
            let out_d = select(line, -line, k == 1u);
            let wall = snow_trace(0x5u, world + face_n * 0.045, out_d, 0.0, reach).x;
            if wall >= 0.0 {
                span += wall;
                shelf = true;
                continue;
            }
            // Where it breaks off: from out there back toward the point, just under the face.
            let brink = snow_trace(0x1u, world + out_d * reach - face_n * 0.02, -out_d, 0.0, reach);
            span += select(reach, reach - brink.x, brink.x >= 0.0 && brink.y > 0.5);
        }
        let need = select(mix(0.035, 0.28, steep), 0.15, shelf) * (1.0 + 0.5 * wander);
        hold = min(hold, smoothstep(need * 0.8, need * 1.2, span));
    }
    return hold;
}

/// Snow on a finished opaque surface. `way` is `snow_way`. `geo_n` the smooth normal, `face_n` the triangle's own; `ground` the terrain,
/// `far_ground` the stand-ins and backdrop past it.
fn apply_snow_deep(surface_in: Surface, world: vec3<f32>, geo_n: vec3<f32>, face_n: vec3<f32>, ground: bool,
                   far_ground: bool, way: f32) -> Surface {
    let deep = snow_deep(world);
    if deep <= 0.0 {
        if far_ground && !snow_far_ground {
            return surface_in;
        }
        return apply_snow(surface_in, world, geo_n);
    }
    let dist = distance(world, view.camera_pos);
    let footprint = dist * snow_params.p2.w;
    let fine = snow_noise(world.xz + world.y * 0.37, 0.19) - 0.5;
    let mid = snow_noise(world.xz - world.y * 0.21, 1.7) - 0.5;
    var s = surface_in;

    if ground || far_ground {
        var amount = snow_ground_cover(world, geo_n, s.normal, footprint);
        if ground && geo_n.y > 0.5 && amount > 0.0 {
            // Under a roof, a bridge or a gallery the ground is bare, dusted where the wind drives snow in.
            let open = snow_open(world + vec3<f32>(0.0, 0.03, 0.0), 0.3, dist);
            let crumbs = snow_noise(world.xz, 0.055) - 0.5;
            amount *= smoothstep(0.2, 0.7, open + (fine * 0.4 + crumbs * 0.3) * snow_fade(footprint, 0.19));
        }
        // A way is kept open: trodden thin and grey, and through to the earth along its ruts.
        let tread = snow_noise(world.xz, 0.8) - 0.5;
        var worn = 0.0;
        if way > 0.1 {
            let clods = (snow_noise(world.xz, 0.055) - 0.5) * snow_fade(footprint, 0.055);
            worn = smoothstep(0.46, 0.80, way + tread * 0.45 * snow_fade(footprint, 0.8)
                + fine * 0.36 * snow_fade(footprint, 0.19) + clods * 0.30);
            // What shows is wet from the snow beside it: dark, and it shines a little in the hollows.
            s.albedo *= mix(1.0, 0.56, worn);
            s.roughness = mix(s.roughness, 0.52 + 0.2 * tread, worn * 0.8);
        }
        amount *= 1.0 - 0.9 * worn;
        let thin = smoothstep(0.12, 0.5, way);
        let skin = snow_skin(world.xz, footprint, 1.0) * smoothstep(0.55, 0.85, geo_n.y) * (1.0 - 0.6 * thin);
        // What lies under still swells through it a little: a rut, a kerb, a stone.
        let under = normalize(mix(geo_n, s.normal, 0.18 + 0.5 * thin));
        s = snow_lay(s, amount, normalize(under - vec3<f32>(skin.x, 0.0, skin.y)), 0.55 * thin * (0.7 + tread));
    } else {
        // A made thing, a rock, a trunk: what faces up holds it, what stands upright does not.
        let up = min(geo_n.y, face_n.y + 0.1);
        let wind = snow_params.p3.xy / max(length(snow_params.p3.xy), 1e-4);
        let ragged = (fine * 0.22 * snow_fade(footprint, 0.19) + mid * 0.1 * snow_fade(footprint, 1.7));
        var amount = smoothstep(0.42, 0.6, up + ragged - 0.1 * saturate(-dot(geo_n.xz, wind)));
        if amount > 0.0 {
            let open = snow_open(world + face_n * 0.02, 0.004, dist);
            amount *= smoothstep(0.25, 0.6, open + fine * 0.35);
            if amount > 0.0 && dist < 90.0 {
                amount *= max(snow_hold(world, face_n, fine), smoothstep(60.0, 90.0, dist));
            }
            let skin = snow_skin(world.xz, footprint, 0.35);
            let lying = normalize(mix(mix(geo_n, s.normal, 0.12), vec3<f32>(0.0, 1.0, 0.0), 0.3));
            s = snow_lay(s, amount, normalize(lying - vec3<f32>(skin.x, 0.0, skin.y)), 0.0);
        }
        // What stands upright (or leans out, as a shingle's lower edge does) carries it only at its top.
        let level = vec3<f32>(face_n.xz / max(length(face_n.xz), 1e-4), 0.0).xzy;
        if amount < 0.99 && face_n.y > -0.4 && dist < 90.0 {
            let near = 1.0 - smoothstep(55.0, 90.0, dist);
            let crumb = (snow_noise(world.xz + world.y * vec2<f32>(0.7, 1.3), 0.045) - 0.5) * snow_fade(footprint, 0.045);
            // The lip: a top edge within `thick` above this point carries snow, and it hangs over the edge.
            // In a joint of a wall the stone above stops it (`snow_open`).
            let thick = (0.055 + 0.06 * snow_noise(world.xz + world.y, 0.9) + 0.04 * fine) * near;
            var top = vec2<f32>(-1.0, 0.0);
            if thick > 0.012 {
                top = snow_trace(0x1u, world - level * 0.03 + vec3<f32>(0.0, thick, 0.0), vec3<f32>(0.0, -1.0, 0.0),
                                 0.0, thick);
            }
            if top.x >= 0.0 && top.y > 0.5 {
                let rise = thick - top.x;
                // From behind the edge: on a ledge no deeper than this (a wall's joint, a batten) nothing lies.
                let crest = world - level * 0.07 + vec3<f32>(0.0, rise + 0.075, 0.0);
                let down = rise / thick;   // 0 at the edge, 1 at the lip's underside
                // Nor where the top behind the edge holds none (a joint, a moulding), nor in the gap between two stones.
                let shut = snow_trace(0x5u, world + level * 0.004, level, 0.0, 0.12).x >= 0.0;
                // There must be a top behind the edge (a thin rail or a splinter of stone has none there), and one that
                // does not run downhill along the edge as steeply as a handrail does.
                let floor_at = snow_trace(0x1u, crest, vec3<f32>(0.0, -1.0, 0.0), 0.0, 0.115);
                let beside = snow_trace(0x1u, crest + vec3<f32>(-level.z, 0.0, level.x) * 0.06, vec3<f32>(0.0, -1.0, 0.0), 0.0, 0.14);
                let flat_top = floor_at.x >= 0.035 && floor_at.y > 0.5 && beside.x >= 0.0 && abs(beside.x - floor_at.x) < 0.045;
                if !shut && flat_top && snow_open(crest, 0.004, dist) > 0.5 {
                    let held = snow_hold(crest - vec3<f32>(0.0, floor_at.x, 0.0), vec3<f32>(0.0, 1.0, 0.0), fine);
                    let round = normalize(level * (0.35 + down) + vec3<f32>(0.0, 1.0 - 1.35 * down * down, 0.0));
                    s = snow_lay(s, held * (1.0 - smoothstep(0.80, 0.96, down + fine * 0.2 + crumb * 0.25)), round, 0.0);
                }
            }
        }
    }
    if deep >= 1.0 {
        return s;
    }
    // The border country: this snow in ragged patches, not a veil, over what lay there before.
    let rag = snow_noise(world.xz, 43.0) * 0.5 + snow_noise(world.xz, 8.7) * 0.3 + snow_noise(world.xz, 1.9) * 0.2;
    let whole = smoothstep(-0.07, 0.07, deep - (0.08 + 0.84 * saturate((rag - 0.5) * 1.7 + 0.5)));
    var old = surface_in;
    if !far_ground || snow_far_ground {
        old = apply_snow(surface_in, world, geo_n);
    }
    s.albedo = mix(old.albedo, s.albedo, whole);
    s.roughness = mix(old.roughness, s.roughness, whole);
    s.metallic = mix(old.metallic, s.metallic, whole);
    s.normal = normalize(mix(old.normal, s.normal, whole));
    s.bent_normal = normalize(mix(old.bent_normal, s.bent_normal, whole));
    s.occlusion = mix(old.occlusion, s.occlusion, whole);
    return s;
}

/// Snow caught on cut-out cards (needles, leaves, bushes, far trees), 0..1: clumps of it through the crown, more on
/// what is seen from above and on the crown's top, none on what hangs under. A card's own normal is no guide (it stands
/// for a whole spray), so the clumps come from the place and the look from the eye's height.
fn snow_on_card(world: vec3<f32>, crown_n: vec3<f32>, leaf_n: vec3<f32>, view_dir: vec3<f32>) -> f32 {
    let deep = snow_deep(world);
    if deep <= 0.0 {
        return 0.0;
    }
    let dist = distance(world, view.camera_pos);
    let footprint = dist * snow_params.p2.w;
    // A low plant (a fern, dock, a seedling) stands in the snow: what is near the ground is under it.
    var low = 0.0;
    if dist < 60.0 {
        let floor_at = snow_trace(0x5u, world, vec3<f32>(0.0, -1.0, 0.0), 0.0, 0.7);
        if floor_at.x >= 0.0 {
            low = (1.0 - smoothstep(0.05, 0.7, floor_at.x)) * (1.0 - smoothstep(45.0, 60.0, dist));
        }
    }
    let layered = vec2<f32>(world.x + world.z * 0.31, world.y * 2.3 - world.z * 0.23);
    let a = snow_noise(layered, 0.42) - 0.5;
    let b = snow_noise(world.xz + world.y * 0.9, 0.11) - 0.5;
    let c = snow_noise(world.xz - world.y * 0.4, 1.6) - 0.5;
    let mean = 0.31 + 0.22 * smoothstep(-0.75, 0.35, view_dir.y) + 0.2 * saturate(crown_n.y) + 0.55 * low
        + c * 0.3 * snow_fade(footprint, 1.6);
    // Near, clumps; far, where a pixel holds many needles, the share of them that is white.
    let clumps = smoothstep(0.44, 0.6, mean + a * 0.6 + b * 0.5);
    // There it lies in patches on what the spray's own relief turns up; a wood from afar is dark, white on its shoulders.
    let relief = normalize(crown_n * 0.35 + leaf_n);
    let lumps = (snow_noise(world.xz + world.y * vec2<f32>(0.83, -0.57), 3.7) - 0.5) * 0.9 * snow_fade(footprint, 3.7)
        + (snow_noise(world.xz - world.y * vec2<f32>(0.46, 0.9), 1.3) - 0.5) * 0.9 * snow_fade(footprint, 1.3)
        + (snow_noise(world.xz, 23.0) - 0.5) * 0.35;
    let far_share = 0.03 + 0.5 * smoothstep(-0.05, 0.42, relief.y * 0.45 - 0.2 + lumps);
    return mix(far_share, clumps, snow_fade(footprint, 0.3)) * 0.92 * deep;
}
