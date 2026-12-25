// Deep winter's snow (sky, 25 Dec 2026; `SOMNIUM_DEEP_SNOW=1`, define DEEP_SNOW). Included by shading.wgsl, which calls
// `apply_snow_deep` in place of `apply_snow`. Where the snowline map puts the line far under the ground (500 m and
// more: the winter country, data/weather/winter.snowline) snow lies as it does after weeks of it:
//   - on everything that faces the sky and is the topmost thing there, so none under a roof, in a gallery or in a room;
//   - never on a face that looks sideways or down, but for a rounded lip over the top edge of a sill, a step, a rail or
//     a wall top; and never on the ledges between a wall's stones;
//   - soft: broad swells, drifts and grain, and the ground's own small relief under it;
//   - in patches on needles, leaves and bushes, more of it seen from above; and on the far ground.
// Which thing is topmost comes from a picture of the land from above (`snow_top`, filled by pass/snow_top.rs): rays from
// every pixel cost 3 ms and more in a town (26 Dec 2026).
// Everywhere else `snow_deep` is 0 and shading.wgsl takes `apply_snow` as it always did: nothing here runs.

/// How far the ground stands in winter, 0..1: 0 wherever the map does not hold.
fn snow_deep(world: vec3<f32>) -> f32 {
    let local = snow_line_at(world.xz);
    return smoothstep(500.0, 800.0, world.y - local.x) * local.y;
}

/// The picture from above, in three squares round the eye: cells of 2.5 cm out to 10 m, of 7.5 cm to 71 m and of 60 cm to
/// 300 m. It lies behind the snowline map's cells (p5.z on; p5.w 0 while there is none), each cell where its place in the
/// world falls, wrapped, so a step of the eye moves nothing. pass/snow_top.rs holds the same numbers.
const SNOW_TOP_CELL: vec3<f32> = vec3<f32>(0.025, 0.075, 0.6);
const SNOW_TOP_SIDE: vec3<i32> = vec3<i32>(1024, 2048, 1024);
const SNOW_TOP_BASE: vec3<i32> = vec3<i32>(0, 1048576, 5242880);

/// Which square holds `xz`: 0, 1, 2, or 3 for none.
fn snow_top_square(xz: vec2<f32>) -> u32 {
    let off = abs(xz - view.camera_pos.xz);
    let far = max(off.x, off.y);
    if snow_params.p5.w < 0.5 {
        return 3u;
    }
    return select(select(select(3u, 2u, far < 300.0), 1u, far < 71.0), 0u, far < 10.5);
}

/// The height of the topmost solid thing at `xz` (leaves and needles let snow by), scene metres.
fn snow_top(square: u32, xz: vec2<f32>) -> f32 {
    let side = SNOW_TOP_SIDE[square];
    let at = vec2<i32>(floor(xz / SNOW_TOP_CELL[square])) & vec2<i32>(side - 1);
    return snow_map[i32(snow_params.p5.z) + SNOW_TOP_BASE[square] + at.y * side + at.x];
}

/// How much of the falling snow reaches `at` on a face with normal `n`, 0..1. Snow falls leaning with the wind, so it drives a
/// little way in under an eave on the windward side and leaves a bare strip on the lee; the edge wanders over half a
/// metre. A branch or a rope overhead covers one of the two places asked and not the other, so it bares nothing.
fn snow_open(at: vec3<f32>, n: vec3<f32>, slack: f32, dist: f32) -> f32 {
    let square = snow_top_square(at.xz);
    if square == 3u {
        return 1.0;
    }
    let wind = snow_params.p3.xy / max(length(snow_params.p3.xy), 1e-4);
    // A cell's height is its middle's: on a slope that is off by up to half a cell's fall.
    let tilt = min(length(n.xz) / max(n.y, 0.2), 2.0);
    let level = at.y + slack + SNOW_TOP_CELL[square] * (0.25 + 0.75 * tilt);
    let roof = max(snow_top(square, at.xz), snow_top(square, at.xz - wind * 0.5)) - level;
    if roof <= 0.0 {
        return 1.0;
    }
    // Never past the square's own edge, which lies a little further out than what it is asked for.
    let high = min(roof, select(25.0, 8.0, square == 0u));
    var wander = vec2<f32>(snow_noise(at.xz + at.y, 0.37), snow_noise(at.zx - at.y, 0.41)) - 0.5;
    // Near, the edge of a roof's shelter is no line: the snow thins out in crumbs over a hand or two of floor.
    let footprint = dist * snow_params.p2.w;
    let s1 = at.xz + at.y * vec2<f32>(0.83, -0.57);
    if footprint < 0.0145 {
        wander += (vec2<f32>(snow_noise(s1, 0.031), snow_noise(s1.yx + 9.3, 0.027)) - 0.5) * 1.9 * snow_fade(footprint, 0.029);
    }
    if footprint < 0.0045 {
        wander += (vec2<f32>(snow_noise(s1, 0.0095), snow_noise(s1.yx + 5.1, 0.0087)) - 0.5) * 1.3 * snow_fade(footprint, 0.009);
    }
    let in_it = snow_top(square, at.xz + (wander * 0.12 - wind * 0.17) * high) <= level;
    let near_it = snow_top(square, at.xz + (wind * 0.06 - wander * 0.2) * high) <= level;
    if !in_it && !near_it {
        return 0.0;
    }
    // This is a roof's rim. The picture holds the topmost thing alone: a lid or a stone close over this, itself under that
    // roof, is found by a ray.
    if square < 2u && snow_trace(0x5u, at + vec3<f32>(0.0, slack, 0.0), vec3<f32>(0.0, 1.0, 0.0), 0.0, 1.5).x >= 0.0 {
        return 0.0;
    }
    return select(0.5 + 0.6 * wander.x, 1.0, in_it);
}

/// The lying snow's own skin: slope (d height / dx, dz) of swells, drifts across the wind and grain, each gone before a
/// pixel is too coarse for it.
fn snow_skin(xz: vec2<f32>, footprint: f32, drift: f32) -> vec2<f32> {
    let wind = select(vec2<f32>(0.0, 1.0), normalize(snow_params.p3.xy), length(snow_params.p3.xy) > 1e-3);
    let side = vec2<f32>(-wind.y, wind.x);
    var g = vec2<f32>(0.0);
    let swell = snow_noise_d(xz / 2.3);
    g += swell.yz / 2.3 * 0.22 * drift * snow_fade(footprint, 2.3);
    if footprint < 0.31 {
        g += snow_noise_d(xz / 0.62 + 31.7).yz / 0.62 * 0.045 * snow_fade(footprint, 0.62);
    }
    if footprint < 0.17 {
        let ripple = snow_noise_d(vec2<f32>(dot(xz, wind) / 0.34, dot(xz, side) / 1.9));
        g += (wind * (ripple.y / 0.34) + side * (ripple.z / 1.9)) * 0.014 * drift * snow_fade(footprint, 0.34);
    }
    if footprint < 0.0105 {
        g += snow_noise_d(xz / 0.021).yz / 0.021 * 0.0016 * snow_fade(footprint, 0.021);
    }
    if footprint < 0.00315 {
        g += snow_noise_d(xz / 0.0063 + 7.1).yz / 0.0063 * 0.0005 * snow_fade(footprint, 0.0063);
    }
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
    let soft = mix(0.045, 0.10, smoothstep(0.2, 3.0, footprint));
    // The most the patterns below can take away or add: where that changes nothing, none of them is worked out.
    let most = 0.35 + 0.32 * on_slope;
    if h - most >= 0.52 + soft {
        return 1.0;
    }
    if h + most <= 0.0 {
        return 0.0;
    }
    h += (snow_noise(q, 71.0) - 0.5) * 0.16 * snow_fade(footprint, 71.0);
    h += (snow_noise(q, 17.0) - 0.5) * 0.17 * snow_fade(footprint, 17.0);
    h += (snow_noise(q, 4.3) - 0.5) * 0.15 * snow_fade(footprint, 4.3);
    h += (snow_noise(q, 1.1) - 0.5) * 0.12 * snow_fade(footprint, 1.1);
    h += (snow_noise(q, 0.27) - 0.5) * 0.10 * snow_fade(footprint, 0.27);
    if on_slope > 0.0 {
        h += (snow_streaks(world.xz, fall, 9.0, 60.0) - 0.5) * 0.30 * snow_fade(footprint, 9.0) * on_slope;
        h += (snow_streaks(world.xz, fall, 47.0, 260.0) - 0.5) * 0.34 * snow_fade(footprint, 47.0) * on_slope;
    }
    let lies = smoothstep(0.52 - soft, 0.52 + soft, h);
    if lies >= 1.0 {
        return 1.0;
    }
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

/// `snow_hold` where a roof hides the face from above: the rim the wind drives snow in to under an eave. Rays, but only there.
fn snow_hold_under(world: vec3<f32>, face_n: vec3<f32>, wander: f32) -> f32 {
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

/// How well a face holds snow by its own size, 0..1. Along three lines through `at` it looks how far the face runs before
/// something rises beside it or it breaks off. A shelf at the foot of something needs a hand's width and more (a dry
/// wall's joints, a batten and a moulding stay bare); a free top holds a cap however narrow it is while it is level (a
/// rail), and less and less as it tilts, so a steep handrail and the chamfer of a stone hold none. A roof is wide.
fn snow_hold(at: vec3<f32>, n: vec3<f32>, wander: f32) -> f32 {
    let square = snow_top_square(at.xz);
    if square > 1u {
        return 1.0;
    }
    let reach = 0.3;
    let fall = -n.xz / max(n.y, 0.2);
    let slack = 0.05 + SNOW_TOP_CELL[square] * 0.6 * min(length(fall), 2.0);
    let steep = 1.0 - smoothstep(0.70, 0.94, n.y);
    if snow_top(square, at.xz) > at.y + 0.5 {
        return snow_hold_under(at, n, wander);
    }
    // Most of what faces up is wide: where it goes on at all six ends, it holds.
    var whole = true;
    for (var i = 0u; i < 6u; i = i + 1u) {
        let to = vec2<f32>(cos(f32(i) * 1.0471976 + 0.4), sin(f32(i) * 1.0471976 + 0.4)) * reach;
        whole = whole && abs(snow_top(square, at.xz + to) - at.y - dot(to, fall)) < slack;
    }
    if whole {
        return 1.0;
    }
    var hold = 1.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let line = vec2<f32>(cos(f32(i) * 1.0471976 + 0.4), sin(f32(i) * 1.0471976 + 0.4));
        var span = 0.0;
        var shelf = false;
        for (var k = 0u; k < 2u; k = k + 1u) {
            // As far as it goes on anywhere: snow bridges the gaps of a lattice or a slatted lid.
            var run = 0.125;
            for (var r = 1u; r <= 4u; r = r + 1u) {
                let to = line * select(1.0, -1.0, k == 1u) * reach * 0.25 * f32(r);
                let rise = snow_top(square, at.xz + to) - at.y - dot(to, fall);
                if rise >= slack {
                    shelf = true;
                    break;
                }
                run = select(run, 0.25 * f32(r), rise > -slack);
            }
            span += run * reach;
        }
        let need = select(mix(0.035, 0.28, steep), 0.15, shelf) * (1.0 + 0.5 * wander);
        hold = min(hold, smoothstep(need * 0.8, need * 1.2, span));
    }
    return hold;
}

/// Snow on a finished opaque surface. `way` is `snow_way`. `geo_n` the smooth normal, `face_n` the triangle's own; `ground` the terrain,
/// `far_ground` the stand-ins and backdrop past it, `deep` this place's `snow_deep`, over 0.
fn apply_snow_deep(surface_in: Surface, world: vec3<f32>, geo_n: vec3<f32>, face_n: vec3<f32>, ground: bool,
                   far_ground: bool, way: f32, deep: f32) -> Surface {
    let dist = distance(world, view.camera_pos);
    let footprint = dist * snow_params.p2.w;
    let fine = snow_noise(world.xz + world.y * 0.37, 0.19) - 0.5;
    let mid = snow_noise(world.xz - world.y * 0.21, 1.7) - 0.5;
    var s = surface_in;

    if ground || far_ground {
        var amount = snow_ground_cover(world, geo_n, s.normal, footprint);
        if ground && geo_n.y > 0.5 && amount > 0.0 {
            // Under a roof, a bridge or a gallery the ground is bare, dusted where the wind drives snow in.
            let open = snow_open(world, geo_n, 0.35, dist);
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
            let open = snow_open(world, face_n, 0.07, dist);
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
        let square = snow_top_square(world.xz);
        let lip = amount < 0.99 && face_n.y > -0.4 && dist < 71.0 && square < 2u;
        let cell = SNOW_TOP_CELL[min(square, 2u)];
        let behind = world.xz - level.xz * (0.02 + 0.75 * cell);
        var rise = -1.0;
        if lip {
            rise = snow_top(square, behind) - world.y;
        }
        if rise > 0.0 && rise < 0.14 {
            let near = 1.0 - smoothstep(48.0, 71.0, dist);
            let crumb = (snow_noise(world.xz + world.y * vec2<f32>(0.7, 1.3), 0.045) - 0.5) * snow_fade(footprint, 0.045);
            // The lip: a top edge within `thick` above this point carries snow, and it hangs over the edge.
            // In a joint of a wall the stone above is the topmost, far over this.
            let thick = (0.055 + 0.06 * snow_noise(world.xz + world.y, 0.9) + 0.04 * fine) * near;
            if thick > 0.012 && rise < thick {
                let down = rise / thick;   // 0 at the edge, 1 at the lip's underside
                // It hangs from snow that lies on the top behind the edge, so that top, as its heights show it, must hold some: a
                // splinter of stone, a chamfer or a steep handrail does not. And nothing may stand close before the face (the
                // gap between two stones).
                let apart = max(0.05, cell);
                let along = vec2<f32>(-level.z, level.x);
                let inward = snow_top(square, behind - level.xz * apart) - world.y - rise;
                let beside = min(abs(snow_top(square, behind + along * apart) - world.y - rise),
                                 abs(snow_top(square, behind - along * apart) - world.y - rise));
                let top_n = normalize(vec3<f32>(inward / apart, 1.0, beside / apart));
                let shut = snow_top(square, world.xz + level.xz * (0.03 + 0.75 * cell)) > world.y;
                let lies = smoothstep(0.72, 0.86, top_n.y);
                if lies > 0.0 && !shut {
                    let held = lies * snow_hold(vec3<f32>(behind.x, world.y + rise, behind.y), vec3<f32>(0.0, 1.0, 0.0), fine);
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
fn snow_on_card(world: vec3<f32>, crown_n: vec3<f32>, leaf_n: vec3<f32>, view_dir: vec3<f32>, deep: f32) -> f32 {
    let dist = distance(world, view.camera_pos);
    let footprint = dist * snow_params.p2.w;
    // A low plant (a fern, dock, a seedling) stands in the snow: what is near the ground is under it.
    var low = 0.0;
    let square = snow_top_square(world.xz);
    if square < 2u {
        let over = world.y - snow_top(square, world.xz);
        if over >= 0.0 {
            low = (1.0 - smoothstep(0.05, 0.7, over)) * (1.0 - smoothstep(45.0, 60.0, dist));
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
