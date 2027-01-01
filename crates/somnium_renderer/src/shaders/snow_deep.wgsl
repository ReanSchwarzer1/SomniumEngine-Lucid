// Deep winter's snow (sky, 25 Dec 2026; `SOMNIUM_DEEP_SNOW=1`, define DEEP_SNOW). Included by shading.wgsl, which calls
// `apply_snow_deep` in place of `apply_snow`. Where the snowline map puts the line far under the ground (500 m and
// more: the winter country, data/weather/winter.snowline) snow lies as it does after weeks of it:
//   - on everything that faces the sky and sees it: one ray up, so none under a roof, in a gallery or in a room;
//   - never on a face that looks sideways or down;
//   - soft: broad swells, drifts and grain, and the ground's own small relief under it;
//   - in patches on needles, leaves and bushes, more of it seen from above; and on the far ground.
// Everywhere else `snow_deep` is 0 and the answer is `apply_snow`'s, unchanged.
// The weather can lay a cover of its own on any land (sky, 26 Dec 2026; `SnowMap::fallen`, p6 and p7): the light snow of
// the hill towns, which melts, and soot in the desert, in its own colour. It lies by the same rules.

/// 1 where what lies is the weather's cover and not deep winter's: `snow_deep` sets it.
var<private> snow_dye: f32 = 0.0;
/// How much of this pixel is lying cover that takes a low sun's cold shade (`snow_sky`).
var<private> snow_shade: f32 = 0.0;

/// How thickly this pixel glitters in the sun, 0..1: snow a little, fallen glass much (`snow_deep`, `snow_lay`).
var<private> snow_spark: f32 = 0.0;

/// Set by the caller: this surface is the still water of a basin or a well (`MATERIAL_FLAG_WATER`). Deep winter freezes it
/// and lies on it; the weather's own thin cover sinks in it.
var<private> snow_water: bool = false;

/// Set by the caller: where on the screen this pixel is (for its lights), and 1 where the surface itself glows (coals):
/// nothing lies on that.
var<private> snow_pixel: vec2<f32> = vec2<f32>(0.0);
var<private> snow_glows: f32 = 0.0;
/// 1 on rock in the spray of a fall, 0.5 on rock round it (shading.wgsl sets it from the material).
var<private> snow_spray: f32 = 0.0;
/// How far a fire has melted this pixel bare, 0..1: `snow_deep` sets it.
var<private> snow_heat: f32 = 0.0;

/// 1 in a burning fire, 0 from 2.6 metres of a great one: a brazier's bowl and logs, the ground round a camp fire (lane
/// engine, 26 Dec: snow lay on live coals). A fire is a point light that reaches past 9 metres; a street lamp's does not. Its
/// reach is steady where its strength wavers with the flame, so the edge of the snow stands still.
// ponytail: the 9 m is Sunscar's (394 scenes, 26 Dec: fires mostly 10 to 22, lamps 9 and under but for some great ones); a flag
// on the light when another game has a winter. Over 40 m it is a storm's own light and no fire.
fn snow_melted(world: vec3<f32>) -> f32 {
    var heat = snow_glows;
    if cluster_params.num_local_lights == 0u {
        return heat;
    }
    let tile = vec2<u32>(snow_pixel) / vec2(cluster_params.tile_size);
    let slice = compute_depth_slice(-(view.view * vec4<f32>(world, 1.0)).z);
    let lights = cluster_offsets[tile.x + (tile.y + slice * cluster_params.grid_height) * cluster_params.grid_width];
    for (var i = 0u; i < lights.count; i++) {
        let ll = local_lights[light_index_list[lights.offset + i]];
        if ll.light_type == 0u && ll.range > 9.0 && ll.range < 40.0 {
            // Height counts less than breadth: a bowl at the hip still bares the ground under it (two judges, 29 Dec: no ring).
            let gone = ll.position_ws - world;
            let away = length(vec3<f32>(gone.x, gone.y * select(1.0, 0.45, gone.y > 0.0), gone.z)) / min((ll.range - 9.0) * 0.4, 2.6);
            if away < 1.3 {
                let ragged = (snow_noise(world.xz + world.y, 0.19) - 0.5) * 0.35 + (snow_noise(world.zx - world.y, 0.047) - 0.5) * 0.15;
                heat = max(heat, (1.0 - smoothstep(0.65, 1.0, away + ragged)) * saturate(max(ll.color.x, ll.color.y) * 0.1));
            }
        }
    }
    return heat;
}

/// How much of what lies is fallen glass, 0..1: a thin pale grit that glitters thickly and hides little of what is under it.
fn snow_glass() -> f32 {
    return snow_dye * smoothstep(0.3, 0.5, snow_params.p7.w);
}

/// The sun in the facets of what lies, a share of the sun's own light: each cell of a millimetre or a few (never less
/// than a pixel and a half) is one facet with its own tilt, and it flashes when it stands between the eye and the sun.
/// So the sparks hold still on the ground and change as the eye moves. Gone where a pixel holds a hand's breadth, and on
/// what is too steep for anything to lie on (s11mo: every sunlit wall was hung with white rhombs, a cell's whole face each).
fn snow_glitter(world: vec3<f32>, n: vec3<f32>, to_eye: vec3<f32>, to_sun: vec3<f32>) -> vec3<f32> {
    if snow_spark <= 0.0 {
        return vec3<f32>(0.0);
    }
    let footprint = distance(world, view.camera_pos) * snow_params.p2.w;
    let near = 1.0 - smoothstep(0.03, 0.12, footprint);
    let lit = smoothstep(0.0, 0.1, dot(n, to_sun)) * smoothstep(0.45, 0.75, n.y);
    if near * lit <= 0.0 {
        return vec3<f32>(0.0);
    }
    let glass = snow_glass();
    let cell = 0.003 * exp2(ceil(max(log2(footprint * mix(1.6, 2.2, glass) / 0.003), 0.0)));
    let place = (world.xz + world.y * vec2<f32>(0.73, -0.41)) / cell;
    let q = vec2<i32>(floor(place));
    if snow_cell(q + vec2<i32>(3571, -7919)) > snow_spark {
        return vec3<f32>(0.0);
    }
    let r = vec3<f32>(snow_cell(q), snow_cell(q + vec2<i32>(7919, 104729)), snow_cell(q + vec2<i32>(-15511, 86243)));
    let facet = normalize(n + (r - 0.5) * 1.7);
    // A pane splits the light a little: each spark of glass has its own faint colour.
    let hue = mix(vec3<f32>(1.0), 0.75 + 0.5 * cos(6.2832 * (r.x + vec3<f32>(0.0, 0.33, 0.67))), glass);
    // A point in the middle of its cell, not the cell.
    let point = 1.8 * (1.0 - smoothstep(0.12, 0.5, length(fract(place) - 0.5)));
    return hue * point * 5.0 * near * lit * pow(saturate(dot(facet, normalize(to_eye + to_sun))), mix(900.0, 350.0, glass));
}

/// How much of the weather's own cover lies here, 0..1.
fn snow_fallen(world: vec3<f32>) -> f32 {
    if snow_params.p6.w <= 0.0 {
        return 0.0;
    }
    let high = clamp((world.y - 60.0) * snow_params.p7.x, -0.4, 1.2);
    let way = distance(world.xz, view.camera_pos.xz) / max(snow_params.p7.y, 1.0);
    return saturate(snow_params.p6.w * (1.0 + high)) * (1.0 - smoothstep(0.45, 1.0, way));
}

/// `snow_deep`'s answer for this pixel, below 0 before it is asked: a card asks twice, at the one point the pixel shows.
var<private> snow_known: f32 = -1.0;

/// How much of this place the far map itself lays in snow (its alpha), 0..1; below 0: it does not say, and the surface's
/// direction decides (`snow_ground_cover`).
var<private> snow_painted: f32 = -1.0;

/// How far the ground stands in winter, 0..1: 0 wherever neither the map nor the weather's cover holds.
fn snow_deep(world: vec3<f32>) -> f32 {
    if snow_known >= 0.0 {
        return snow_known;
    }
    let local = snow_line_at(world.xz);
    let winter = smoothstep(500.0, 800.0, world.y - local.x) * local.y;
    let fallen = snow_fallen(world);
    snow_spark = snow_params.p7.w;
    snow_dye = select(0.0, 1.0, fallen > winter);
    snow_heat = 0.0;
    let deep = max(winter, fallen);
    if deep > 0.0 {
        snow_heat = snow_melted(world);
    }
    snow_known = deep * (1.0 - snow_heat);
    return snow_known;
}

/// The colour of what lies, after `snow_deep`.
fn snow_colour() -> vec3<f32> {
    return mix(vec3<f32>(0.80, 0.835, 0.875), snow_params.p6.rgb, snow_dye);
}

/// The sky's light on lying snow. Under a low sun the deck and the air round it are orange, and snow lit by them alone
/// was brown and could be sand (the lead, 26 Dec): an eye at dusk sees the shade on snow blue and only what the sun
/// touches warm. The light keeps its strength; its colour goes cold as the sun sinks.
fn snow_sky(sky: vec3<f32>) -> vec3<f32> {
    if snow_shade <= 0.0 {
        return sky;
    }
    let low = 1.0 - smoothstep(0.03, 0.36, snow_params.p2.y);
    let cold = dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722)) * vec3<f32>(0.78, 1.0, 1.46);
    return mix(sky, cold, 0.8 * low * snow_shade);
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
        // A rope or a twig stops the first ray and nothing a hand beside it; an eave stops that too. (Without this one, dark
        // holes stood in the snow of a bench: ls7b.)
        if dist < 40.0 && snow_trace(0x5u, start + vec3<f32>(0.11, 0.0, -0.07), a, near, 70.0).x < 0.0 {
            return 1.0;
        }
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
    let fine = snow_fade(footprint, 0.021);
    if fine > 0.0 {
        let grain = snow_noise_d(xz / 0.021);
        g += grain.yz / 0.021 * 0.0016 * fine;
        let crumb = snow_noise_d(xz / 0.0063 + 7.1);
        g += crumb.yz / 0.0063 * 0.0005 * snow_fade(footprint, 0.0063);
    }
    return g;
}

/// Lay snow of cover `amount` with the shading normal `n` on `s`.
fn snow_lay(s_in: Surface, amount: f32, n: vec3<f32>, edge: f32) -> Surface {
    var s = s_in;
    let age = saturate(snow_params.p1.z * 0.5 + edge);
    let albedo = mix(mix(vec3<f32>(0.80, 0.835, 0.875), vec3<f32>(0.60, 0.615, 0.63), age), snow_params.p6.rgb, snow_dye);
    let dark = 1.0 - saturate(albedo.g * 1.2);
    s.albedo = mix(s.albedo, albedo, amount);
    s.roughness = mix(s.roughness, mix(mix(0.62, 0.8, age), 0.92, dark), amount);
    snow_shade = amount * (1.0 - dark);
    snow_spark = max(snow_spark, 0.2 * snow_shade);
    s.metallic *= 1.0 - amount;
    s.normal = normalize(mix(s.normal, n, amount));
    s.bent_normal = normalize(mix(s.bent_normal, n, amount));
    s.occlusion = mix(s.occlusion, max(s.occlusion, 0.88), amount);
    return s;
}

/// Smooth value noise through space at `cell` metres, 0..1. A noise of xz leant by the height is drawn out along the fall
/// line on every wall whose lean cancels it (53 degrees down toward (0.61, -0.43)): the snow of whole valley sides stood
/// there in long streaks of camouflage (Sunscar's Spine and Fjell, 1 Jan 2027).
fn snow_noise_3(world: vec3<f32>, cell: f32) -> f32 {
    let p = world / cell;
    let i = vec3<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * (3.0 - 2.0 * f);
    var at = vec2<f32>(0.0);
    for (var k = 0; k < 2; k++) {
        let o = snow_pcg(u32(i.y + k));
        let c = i.xz + vec2<i32>(i32(o & 0xffffu), i32(o >> 16u));
        at[k] = mix(mix(snow_cell(c), snow_cell(c + vec2<i32>(1, 0)), u.x),
            mix(snow_cell(c + vec2<i32>(0, 1)), snow_cell(c + vec2<i32>(1, 1)), u.x), u.z);
    }
    return mix(at.x, at.y, u.y);
}

/// The share of the ground (terrain and far ground) that holds snow, 0..1. Snow lies up to some 55 degrees and thins out
/// by 65, sooner on ribs and faces the wind strikes, later in gullies and on the lee side; it breaks against the rock's
/// own relief (`shading_n` against `geo_n`) at every size a pixel can hold, and rock too steep for it is still dusted.
/// Where a pixel covers metres the edge is soft: rock and snow are mixed in it.
fn snow_ground_cover(world: vec3<f32>, geo_n: vec3<f32>, shading_n: vec3<f32>, footprint: f32) -> f32 {
    let steep = length(geo_n.xz);
    let fall = select(vec2<f32>(1.0, 0.0), geo_n.xz / max(steep, 1e-4), steep > 1e-3);
    let wind = snow_params.p3.xy / max(length(snow_params.p3.xy), 1e-4);
    let on_slope = smoothstep(0.35, 0.65, steep);
    // On a wall near by the rock's own ledges hold it, and the noises only say where more of it lies and where less.
    let ledge = shading_n.y - geo_n.y;
    let held = on_slope * snow_fade(footprint, 0.25);
    var h = geo_n.y + ledge * mix(0.45, 0.66, held) + 0.07 * dot(fall, wind) * steep;
    // Level ground is covered whatever the noises below say (together they take 0.35 at most): most of a snow town.
    if on_slope <= 0.0 && h > 0.98 {
        return 1.0;
    }
    h += (snow_noise_3(world, 71.0) - 0.5) * 0.16 * snow_fade(footprint, 71.0);
    h += (snow_noise_3(world, 17.0) - 0.5) * 0.17 * snow_fade(footprint, 17.0);
    h += (snow_noise_3(world, 4.3) - 0.5) * mix(0.15, 0.24, held) * snow_fade(footprint, 4.3);
    h += (snow_noise_3(world, 1.1) - 0.5) * mix(0.12, 0.07, held) * snow_fade(footprint, 1.1);
    h += (snow_noise_3(world, 0.27) - 0.5) * mix(0.10, 0.04, held) * snow_fade(footprint, 0.27);
    if on_slope > 0.0 {
        h += (snow_streaks(world.xz, fall, 9.0, 60.0) - 0.5) * 0.30 * snow_fade(footprint, 9.0) * on_slope;
        h += (snow_streaks(world.xz, fall, 47.0, 260.0) - 0.5) * 0.34 * snow_fade(footprint, 47.0) * on_slope;
    }
    // With the ground's own relief under it (`FAR_GAP`) the edge is drawn by that, not by a blur.
    let relief = terrain_materials[0].strata.w > FAR_GAP;
    let soft = mix(0.045 + 0.05 * held, select(0.10, 0.06, relief), smoothstep(0.2, 3.0, footprint));
    let lies = smoothstep(0.52 - soft, 0.52 + soft, h);
    // Blown snow on the ledges of a face too steep for it, in drifts, none on what hangs over. (By a noise alone it was a
    // third of every wall in blots.)
    let speck = snow_noise_3(world, 2.3) * 0.6 + snow_noise_3(world, 0.16) * 0.4;
    let near = snow_fade(footprint, 0.6);
    let far_dust = select(0.13, mix(0.13, 0.05, smoothstep(1.0, 3.0, footprint)), relief);
    let dusted = mix(far_dust, smoothstep(0.08, 0.22, ledge + 0.5 * (speck - 0.5)) * 0.8, near) * smoothstep(0.0, 0.35, h);
    return max(lies, dusted);
}

/// The same from the share a far map lays there: all, none, and between them the edge broken up at the sizes a pixel holds.
fn snow_ground_painted(world: vec3<f32>, footprint: f32) -> f32 {
    let q = world.xz + world.y * vec2<f32>(0.61, -0.43);
    let grain = (snow_noise(q, 4.3) - 0.5) * snow_fade(footprint, 4.3) + (snow_noise(q, 1.1) - 0.5) * snow_fade(footprint, 1.1);
    let w = mix(0.12, 0.5, smoothstep(1.0, 4.0, footprint));
    return smoothstep(0.5 - w, 0.5 + w, snow_painted + 0.5 * grain);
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

/// A trodden way in deep snow: packed, lumpy and dirty, and worn through to the ground in a tenth of it, its ruts first.
/// `bare` 0..1 is the ground showing; `dirt` 0..1 the earth trodden into what lies; `slope` d height / dx, dz.
struct SnowLane {
    bare: f32,
    dirt: f32,
    /// How deep between the lumps, 0..1: under a cloudy sky the only thing that shows them.
    hollow: f32,
    slope: vec2<f32>,
}

/// Lumps `cell` metres wide pressed flat between steep little walls: slope for a height of 1, and how high (0..1).
fn snow_pressed(xz: vec2<f32>, cell: f32) -> vec3<f32> {
    let v = snow_noise_d(xz / cell);
    let t = saturate((v.x - 0.2) / 0.6);
    return vec3<f32>(v.yz * 6.0 * t * (1.0 - t) / (0.6 * cell), t * t * (3.0 - 2.0 * t));
}

/// Earth trodden into snow: an even brown grey, not the ground's own picture, whose pebbles would show through it like through mist.
const SNOW_SLUSH = vec3<f32>(0.215, 0.185, 0.15);

fn snow_lane(xz: vec2<f32>, way: f32, footprint: f32) -> SnowLane {
    var lane: SnowLane;
    let trod = smoothstep(0.12, 0.6, way);
    let broad = snow_noise(xz, 2.7) - 0.5;
    let tread = snow_noise(xz, 0.8) - 0.5;
    let f1 = snow_fade(footprint, 0.21);
    let f2 = snow_fade(footprint, 0.083);
    let f3 = snow_fade(footprint, 0.031);
    // Boots: two sizes of tread over each other, bent out of the lattice's squares, and their crumbs. `low` how deep in
    // it, `grit` the finest of it, which tears the edges of the dirt.
    var low = 0.0;
    var grit = 0.0;
    if f1 > 0.0 {
        let bend = (vec2<f32>(snow_noise(xz, 0.33), snow_noise(xz.yx + 5.3, 0.29)) - 0.5) * 0.17;
        let a = snow_pressed(xz + bend, 0.21);
        lane.slope = a.xy * 0.021 * f1;
        low = (0.5 - a.z) * f1 * 0.6;
        if f2 > 0.0 {
            let b = snow_pressed(xz.yx - bend, 0.083).yxz;
            lane.slope += b.xy * 0.0085 * f2;
            low += (0.5 - b.z) * f2 * 0.45;
        }
        if f3 > 0.0 {
            // Each finer layer turned against the last, and bent: laid straight, their lattice shows as squares.
            let turned = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
            let p = turned * (xz + bend * 0.6);
            let c = snow_noise_d(p / 0.034 + 2.9);
            lane.slope += (c.yz * turned) / 0.034 * 0.0036 * f3;
            grit = (0.5 - c.x) * f3 + (0.5 - snow_noise(turned * p + c.x * 0.006, 0.0135)) * 0.75 * snow_fade(footprint, 0.0135);
        }
    }
    lane.slope *= trod;
    // Close by, what is left of the snow ends in a lumpy edge as wide as a finger; far off the edge is a blend.
    let worn = way + broad * 0.62 + tread * 0.42 + low * 0.55 + grit * 0.2;
    let edge = mix(0.11, 0.035, f3);
    lane.bare = mix(smoothstep(0.62, 1.0, way) * 0.16, smoothstep(1.17 - edge, 1.17 + edge, worn), snow_fade(footprint, 0.8));
    // Dirt lies in the hollows and thickest round what is bare; the grit tears it, so it never lies like a mist.
    let dirt = 0.36 + 0.45 * (way - 0.7) + broad * 0.5 + tread * 0.24 + low * 0.75;
    let near = max(f3, f2 * 0.5);
    lane.dirt = trod * mix(saturate(dirt), smoothstep(0.08, 0.95, dirt + grit * 0.95) * 0.9, near);
    lane.hollow = trod * saturate(0.18 * f1 + low * 0.95 + grit * 0.6);
    return lane;
}

/// The ground a thin cover leaves bare, as a height of 0.08 .. 0.92 that the cover's depth must pass: ragged patches, not a
/// veil. Nine layers, each turned against the last so that no lattice shows, down to a crumb; the layers a
/// pixel cannot hold widen the edge instead. `broad` is the weight of the two widest: 1 on the land, less on a made
/// thing, so that every roof keeps some. x the height, y half the edge's width, zw d height / dx, dz.
// (26 Dec: three layers down to 1.9 m, all along the axes, stood on a far hillside as smooth smears; six, down to 0.37 m,
// ended on a kerb in an airbrush's edge.)
fn snow_patch_field(world: vec3<f32>, footprint: f32, broad: f32) -> vec4<f32> {
    var cells = array<f32, 9>(61.0, 23.0, 8.7, 3.1, 1.1, 0.37, 0.13, 0.043, 0.014);
    var parts = array<f32, 9>(0.20, 0.20, 0.19, 0.17, 0.14, 0.10, 0.075, 0.036, 0.026);
    var turns = array<vec2<f32>, 9>(vec2<f32>(0.94, 0.34), vec2<f32>(0.57, 0.82), vec2<f32>(0.05, 0.9987),
        vec2<f32>(-0.49, 0.87), vec2<f32>(-0.88, 0.47), vec2<f32>(-0.9975, -0.07), vec2<f32>(-0.77, -0.64), vec2<f32>(-0.26, -0.966), vec2<f32>(0.42, -0.907));
    let q = world.xz + world.y * vec2<f32>(0.61, -0.43);
    var r = 0.0;
    var g = vec2<f32>(0.0);
    var lost = 0.0;
    for (var i = 0; i < 9; i++) {
        let t = turns[i];
        // (On a made thing the next two as well: they left one side of a fountain's rim white and the other bare, ls9.)
        let part = parts[i] * select(1.0, broad, i < select(2, 4, broad < 1.0));
        let held = snow_fade(footprint, cells[i]);
        if held > 0.0 {
            let p = vec2<f32>(dot(q, t), dot(q, vec2<f32>(-t.y, t.x))) / cells[i] + 3.7;
            let v = snow_noise_d(p);
            r += (v.x - 0.5) * part * held;
            // (The crumbs tear the edge only: in the slope they made worms of the whole cover.)
            g += (t * v.y + vec2<f32>(-t.y, t.x) * v.z) * select(part, 0.0, i > 7) * held / cells[i];
        }
        lost += part * part * (1.0 - held) * (1.0 - held);
    }
    let inside = select(0.0, 1.0, abs(r) * 2.6 < 0.5);
    return vec4<f32>(0.08 + 0.84 * saturate(r * 2.6 + 0.5), 0.009 + 0.55 * sqrt(lost), g * 2.184 * inside);
}

/// The rim of a slab, a step or a seat close by: xy the way over it, z 1 where the thing ends within a finger or two, on any
/// side (added up, both sides of a coal or a post cancelled out and it kept a white cap: ls7b).
/// Four short rays down beside the point; how far beside wanders, so what falls off there leaves no straight line.
fn snow_rim(world: vec3<f32>) -> vec3<f32> {
    let reach = 0.006 + 0.075 * pow(snow_noise(world.xz + world.y, 0.052), 2.0) + 0.022 * snow_noise(world.zx - world.y, 0.013);
    var away = vec2<f32>(0.0);
    var ends = 0.0;
    var side = vec2<f32>(0.8, 0.6);
    for (var i = 0; i < 4; i++) {
        // (A joint between two slabs is no rim: a finger further there is stone again. Counted as one, it drew a thin line
        // beside every joint of the fountain: two blind judges, 28 Dec 23:15.)
        if snow_trace(0x5u, world + vec3<f32>(side.x * reach, 0.03, side.y * reach), vec3<f32>(0.0, -1.0, 0.0), 0.0, 0.065).x < 0.0
            && snow_trace(0x5u, world + vec3<f32>(side.x * (reach + 0.028), 0.03, side.y * (reach + 0.028)), vec3<f32>(0.0, -1.0, 0.0), 0.0, 0.065).x < 0.0 {
            away += side;
            ends = 1.0;
        }
        side = vec2<f32>(-side.y, side.x);
    }
    return vec3<f32>(away, ends);
}

/// 1 on a slope too short to hold melting snow (a bevel, the side of a bowl, a rail), 0 on a roof: a roof goes on in its own
/// plane a foot up or down the slope and a foot to one side; a bevel only sideways, a bowl neither. (With a roof's hold each
/// bevel was a white outline and an iron bowl held triangles.) The plane may be missed by 4 cm: a slate's step, not a bevel.
fn snow_short_slope(world: vec3<f32>, n: vec3<f32>) -> f32 {
    let down = normalize(vec3<f32>(n.x * n.y, -dot(n.xz, n.xz) - 1e-4, n.z * n.y)) * 0.28;
    let over = cross(n, down);
    let from_here = world + n * 0.06;
    if (snow_trace(0x5u, from_here + down, -n, 0.0, 0.10).x >= 0.0 || snow_trace(0x5u, from_here - down, -n, 0.0, 0.10).x >= 0.0)
        && (snow_trace(0x5u, from_here + over, -n, 0.0, 0.10).x >= 0.0 || snow_trace(0x5u, from_here - over, -n, 0.0, 0.10).x >= 0.0) {
        return 0.0;
    }
    return 1.0;
}

/// How far the fill between paving stones rises for the stones' own height (`terrain_relief_soft`: their tops 0.2 over the mean).
const SNOW_FILL: f32 = 3.6;

/// A thin melting snow is a finger or two thick, round at its edge, and stands over the ground: height (metres) and its rise
/// per unit of `rise` (how far the cover is past its own edge there).
fn snow_pillow(rise: f32, thick: f32) -> vec2<f32> {
    let u = clamp(rise / SNOW_ROUND, 0.0, 1.0);
    let h = sqrt(u * (2.0 - u));
    return vec2<f32>(thick * h, select(0.0, thick * (1.0 - u) / (max(h, 0.18) * SNOW_ROUND), u > 0.0));
}

/// Where the eye's ray meets that snow above the ground point it was sent to: x the cover's `rise` there, y the ray's height.
/// `climb` is the rise's slope (per metre, xz), taken as straight over the few centimetres this looks. The ray comes down
/// toward the point, so it is walked from its highest place to the ground: the first place under the snow's skin is what is
/// seen, a near edge's side or the pillow that hides the far side of a stone. (Flat, it was paint: both judges of ls9.)
fn snow_meet(rise: f32, climb: vec2<f32>, thick: f32, to_eye: vec3<f32>) -> vec2<f32> {
    let level = max(length(to_eye.xz), 1e-3);
    let fall = max(to_eye.y, 0.05) / level;
    let g = dot(climb, to_eye.xz / level);
    let far = min(thick / fall, 0.05);
    for (var i = 0; i < 8; i++) {
        let s = far * (1.0 - f32(i) / 8.0);
        let here = rise + g * s;
        if snow_pillow(here, thick).x >= s * fall {
            return vec2<f32>(here, s * fall);
        }
    }
    return vec2<f32>(rise, 0.0);
}

/// How far in from its edge, in `rise`, the snow is round.
const SNOW_ROUND: f32 = 0.42;

/// Melting snow's own grain, about -0.4 .. 0.4: clots of a few centimetres down to crumbs of a few millimetres.
fn snow_grains(xz: vec2<f32>, footprint: f32) -> f32 {
    return 0.26 * (snow_noise(vec2<f32>(xz.x + 0.4 * xz.y, xz.y - 0.4 * xz.x), 0.047) - 0.5) * snow_fade(footprint, 0.047)
        + 0.30 * (snow_noise(vec2<f32>(xz.x - 0.7 * xz.y + 3.0, xz.y + 0.7 * xz.x), 0.021) - 0.5) * snow_fade(footprint, 0.021)
        + 0.34 * (snow_noise(vec2<f32>(0.8 * xz.x + 0.6 * xz.y + 7.0, 0.8 * xz.y - 0.6 * xz.x), 0.0095) - 0.5) * snow_fade(footprint, 0.0095)
        + 0.24 * (snow_noise(xz.yx + 1.0, 0.0042) - 0.5) * snow_fade(footprint, 0.0042);
}

/// Where a cover `deep` 0..1 lies over that field, 0..1.
fn snow_patches(field: vec4<f32>, deep: f32) -> f32 {
    return smoothstep(-field.y, field.y, deep - field.x);
}

/// How far the wind has swept a dry cover (soot, ash) off here, 0..1: long bare streaks along it, narrow ones within wide.
fn snow_swept(xz: vec2<f32>, wind: vec2<f32>, footprint: f32) -> f32 {
    let wide = mix(0.5, snow_streaks(xz, wind, 2.9, 19.0), snow_fade(footprint, 2.9));
    let small = mix(0.5, snow_streaks(xz, wind, 0.6, 4.7), snow_fade(footprint, 0.6));
    return smoothstep(0.42, 0.74, 0.6 * wide + 0.4 * small + (snow_noise(xz, 0.21) - 0.5) * 0.12 * snow_fade(footprint, 0.21));
}

/// The bank a dry cover lies in at the foot of whatever stands on the ground here: xy the way its slope falls, z how deep
/// in it, 0..1. Three short rays a third of a turn apart find a wall, a post, a stone within an arm's length.
fn snow_bank(world: vec3<f32>, geo_n: vec3<f32>, wind: vec2<f32>, dist: f32) -> vec3<f32> {
    if dist > 45.0 || geo_n.y < 0.8 {
        return vec3<f32>(0.0);
    }
    let reach = 0.75 + 0.9 * snow_noise(world.xz, 1.3) + 0.35 * (snow_noise(world.xz, 0.23) - 0.5);
    let side = vec2<f32>(-wind.y, wind.x);
    var turns = array<vec2<f32>, 3>(vec2<f32>(1.0, 0.0), vec2<f32>(-0.5, 0.866), vec2<f32>(-0.5, -0.866));
    var bank = vec3<f32>(0.0);
    // Each point turns its rays a little its own way: laid all alike, a bank would end in the straight shadow of a corner.
    let turn = 1.5 * (snow_noise(world.xz, 0.7) - 0.5) + 0.9 * (snow_noise(world.zx, 0.13) - 0.5) + 0.7 * (snow_noise(world.xz, 0.031) - 0.5);
    let own = vec2<f32>(cos(turn), sin(turn));
    for (var i = 0; i < 3; i++) {
        let t = vec2<f32>(turns[i].x * own.x - turns[i].y * own.y, turns[i].x * own.y + turns[i].y * own.x);
        let way = wind * t.x + side * t.y;
        let level = normalize(vec3<f32>(way.x, -dot(geo_n.xz, way) / geo_n.y, way.y));
        let hit = snow_trace(0x1u, world + geo_n * 0.09, level, 0.0, reach).x;
        if hit >= 0.0 {
            // Deepest where the wind drives it against a wall, half that on the lee side.
            let deep = (1.0 - hit / reach) * mix(0.55, 1.0, smoothstep(-0.6, 0.6, t.x));
            if deep > bank.z {
                bank = vec3<f32>(-way * smoothstep(0.0, 0.5, deep), deep);
            }
        }
    }
    return bank * (1.0 - smoothstep(30.0, 45.0, dist));
}

/// The player's own boot prints in what lies (snow_map.rs `PRINT_*`): a ring of 128 x 128 half-metre cells at the end of the
/// snowline map's buffer, one print to a cell: x, z, heading, and its strength (minus for a left boot). Returns the slope
/// (d height / dx, dz), how deep inside a print this is, 0..1, and how much of a thin dry cover the sole lifted here, 0..1.
fn snow_tracks(xz: vec2<f32>) -> vec4<f32> {
    let n = 128;
    let base = i32(snow_params.p5.x) * i32(snow_params.p5.y);
    let q = xz * 2.0 - 0.5;
    let c = vec2<i32>(floor(q));
    var slope = vec2<f32>(0.0);
    var deep = 0.0;
    var tread = 0.0;
    // The sole's edge is crumbled: 34 cm of hole for 30 of boot, broad at the ball, narrow at the arch.
    let rough = (snow_noise(xz, 0.033) - 0.5) * 0.16 + (snow_noise(xz, 0.012) - 0.5) * 0.12;
    for (var k = 0; k < 4; k = k + 1) {
        let cell = (c + vec2<i32>(k & 1, k >> 1u)) & vec2<i32>(n - 1);
        let at = base + (cell.y * n + cell.x) * 4;
        let strength = snow_map[at + 3];
        let d = xz - vec2<f32>(snow_map[at], snow_map[at + 1]);
        if strength == 0.0 || dot(d, d) > 0.09 {
            continue;
        }
        let turn = snow_map[at + 2];
        let along = vec2<f32>(cos(turn), sin(turn));
        let out = vec2<f32>(-along.y, along.x) * sign(strength);
        let u = dot(d, along) / 0.17;
        let arch = exp(-pow((u + 0.22) / 0.24, 2.0));
        let half_width = (0.068 + 0.007 * u) * (1.0 - 0.27 * arch);
        let p = vec2<f32>(u, (dot(d, out) - 0.012 * u) / half_width);
        let r = pow(pow(abs(p.x), 2.6) + pow(abs(p.y), 2.6), 1.0 / 2.6) + rough;
        let away = normalize(along * p.x / 0.17 + out * p.y / half_width + 1e-5);
        // The wall falls over two fingers' breadth; a low heap is pushed up round it, more behind the toe.
        let wall = smoothstep(0.68, 0.84, r) * (1.0 - smoothstep(0.84, 1.08, r));
        let heap = smoothstep(1.02, 1.2, r) * (1.0 - smoothstep(1.2, 1.75, r));
        slope += away * (wall * 1.7 - heap * 0.28 * (1.0 + 0.6 * u)) * abs(strength);
        let inside = (1.0 - smoothstep(0.66, 1.0, r)) * abs(strength);
        // A leather sole on a heel a finger high: the heel's front edge cuts a step across the floor, which is crumbled.
        let step_at = (u + 0.36 + 0.10 * (snow_noise(xz, 0.021) - 0.5)) / 0.055;
        let floor_only = 1.0 - smoothstep(0.58, 0.80, r);
        slope += along * (0.95 * exp(-step_at * step_at) * floor_only * abs(strength));
        slope += (vec2<f32>(snow_noise(xz, 0.014), snow_noise(xz.yx + 7.3, 0.014)) - 0.5) * (0.32 * floor_only * abs(strength));
        // In a thin dry cover the sole and the heel lift some of it off and press the rest into the ground: bare in flecks,
        // most under the ball, nowhere a clean shape. (Two flat patches read as stickers, s23tracks.)
        let gap = exp(-pow((u + 0.33) / 0.11, 2.0));
        let flecks = smoothstep(0.38, 0.72, 0.5 * snow_noise(xz, 0.034) + 0.5 * snow_noise(xz.yx + 3.1, 0.010));
        let pressed = (1.0 - smoothstep(0.55, 0.97, r)) * (1.0 - 0.8 * smoothstep(0.3, 0.9, gap)) * abs(strength);
        tread = max(tread, pressed * (0.10 + 0.90 * flecks));
        deep = max(deep, inside * (0.72 + 0.28 * smoothstep(0.35, 0.70, r)));
    }
    return vec4<f32>(slope, deep, tread);
}

/// Two states of one surface, the second laid over the first.
fn snow_blend(a: Surface, b: Surface, share: f32) -> Surface {
    var s = b;
    s.albedo = mix(a.albedo, b.albedo, share);
    s.roughness = mix(a.roughness, b.roughness, share);
    s.metallic = mix(a.metallic, b.metallic, share);
    s.normal = normalize(mix(a.normal, b.normal, share));
    s.bent_normal = normalize(mix(a.bent_normal, b.bent_normal, share));
    s.occlusion = mix(a.occlusion, b.occlusion, share);
    return s;
}

/// The mountains' thin snow (snow.wgsl) asks a made thing for its slope alone, so it lay in pale blots and bars on the
/// upright walls of rooms above the snowline (the bell room of the Three Piers, 2 Jan 2027). Near by it lies only where
/// the sky is open: two rays up and away from the face, and a branch before one of them shelters nothing. Stone that is
/// marked for it (`snow_spray`) sheds it from its steep sides, with a ragged border: a fallen tower is no snow bank.
fn snow_thin(surface_in: Surface, world: vec3<f32>, geo_n: vec3<f32>, face_n: vec3<f32>, made: bool, dist: f32) -> Surface {
    var s = apply_snow(surface_in, world, geo_n);
    if !made || all(s.albedo == surface_in.albedo) {
        return s;
    }
    if snow_spray > 0.0 {
        let footprint = dist * snow_params.p2.w;
        let ragged = (snow_noise_3(world, 0.19) - 0.5) * 0.17 * snow_fade(footprint, 0.19)
            + (snow_noise_3(world, 1.7) - 0.5) * 0.26 * snow_fade(footprint, 1.7);
        let held = smoothstep(0.42, 0.6, geo_n.y + ragged - 0.3 * snow_spray) * (1.0 - smoothstep(0.6, 1.0, snow_spray));
        if held <= 0.0 {
            return surface_in;
        }
        s = snow_blend(surface_in, s, held);
    }
    if dist > 60.0 {
        return s;
    }
    let start = world + face_n * 0.02;
    let away = vec3<f32>(face_n.x, 0.0, face_n.z);
    if snow_trace(0x5u, start, normalize(away * 0.5 + vec3<f32>(0.05, 1.0, 0.03)), 0.004, 200.0).x >= 0.0
        && snow_trace(0x5u, start, normalize(away * 1.2 + vec3<f32>(-0.21, 1.0, 0.13)), 0.004, 200.0).x >= 0.0 {
        return surface_in;
    }
    return s;
}

fn apply_snow_deep(surface_in: Surface, world: vec3<f32>, smooth_n: vec3<f32>, face_n: vec3<f32>, ground: bool,
                   far_ground: bool, way: f32) -> Surface {
    var deep = snow_deep(world);
    let dist = distance(world, view.camera_pos);
    let footprint = dist * snow_params.p2.w;
    let made = !(ground || far_ground);
    let melts = snow_dye > 0.0 && snow_params.p7.z > 0.0;
    // A smooth normal its own triangle contradicts by over 32 degrees is not believed near by: a cut-down scan of an iron
    // fire bowl has a fifth of its corners pointing inward, and light snow lay on it in triangles (s14b, ls6b, ls7b).
    let geo_n = select(smooth_n, face_n, made && melts && dist < 45.0 && dot(smooth_n, face_n) < 0.85);
    if snow_water && snow_dye > 0.0 {
        return surface_in;
    }
    if deep <= 0.0 && snow_heat <= 0.0 {
        // The mild lands: nothing of this is asked there.
        if far_ground && !snow_far_ground {
            return surface_in;
        }
        return snow_thin(surface_in, world, geo_n, face_n, made, dist);
    }
    // A wall holds none (the steepest that could, with all the noises below at their most): most of what a town shows.
    if made && deep < 1.0 && geo_n.y < mix(0.25, -0.03, smoothstep(0.025, 0.06, footprint)) {
        return snow_thin(surface_in, world, geo_n, face_n, made, dist);
    }
    // How far this point leans out of its own smooth surface: the joints between stones, the sides of clods.
    // Their flanks lean and their bottoms are dark: `gap` 0..1 across one.
    let joint = max(geo_n.y - surface_in.normal.y, 0.0);
    let gap = max(smoothstep(0.02, 0.14, joint), smoothstep(0.30, 0.65, 1.0 - surface_in.occlusion)) * snow_fade(footprint, 0.1);
    var field = vec4<f32>(0.0);
    if deep < 1.0 || snow_dye > 0.0 {
        field = snow_patch_field(world, footprint, select(1.0, 0.35, made));
    }
    // Where nobody treads a thin melting cover is all but whole, and what breaks it is the ground's own growth: dark tufts, a
    // few pixels at least, in loose drifts, more of them on the steep (a hillside at Harran Hill, geograph 1624625). Blots of
    // the patches' own noise were camouflage (ls7b, ls8b), and those blurred a smear (both judges of ls9).
    let open_land = select(0.0, 1.0 - saturate(way * 2.5), melts && !made);
    if open_land > 0.0 && geo_n.y > 0.3 {
        let q = world.xz + world.y * vec2<f32>(0.61, -0.43);
        let size = log2(max(footprint * 4.0, 0.06) / 0.06);
        let c = 0.06 * exp2(floor(size));
        let part = fract(size);
        let tuft = mix(snow_noise(q, c), snow_noise(q, 2.0 * c), part) - 0.5;
        let clump = mix(snow_noise(q.yx + 5.0, 3.0 * c), snow_noise(q.yx + 5.0, 6.0 * c), part) - 0.5;
        let drift = 0.6 * (snow_noise(q, 7.0) - 0.5) * snow_fade(footprint, 7.0) + 0.6 * (snow_noise(q.yx, 31.0) - 0.5) * snow_fade(footprint, 31.0);
        let steep = length(geo_n.xz);
        let gully = (snow_streaks(world.xz, geo_n.xz / max(steep, 1e-3), 4.0, 38.0) - 0.5) * smoothstep(0.15, 0.4, steep) * snow_fade(footprint, 4.0);
        let blade = (snow_noise(vec2<f32>(q.x - 0.7 * q.y, q.y + 0.7 * q.x), 0.019) - 0.5) * snow_fade(footprint, 0.019);
        let grown = mix(0.20, 0.27, smoothstep(0.01, 0.06, footprint)) + 0.70 * tuft + 0.62 * clump + mix(0.35, 0.85, smoothstep(0.01, 0.06, footprint)) * drift + 0.34 * gully + 0.40 * blade + 0.35 * smoothstep(0.35, 0.75, steep);
        field = mix(field, vec4<f32>(grown, 0.07, 0.0, 0.0), open_land * smoothstep(0.003, 0.012, footprint));
    }
    // Soot and ash are dry and light, so the wind has the laying of them: swept off in streaks, banked at a wall's foot.
    let dry = snow_dye > 0.0 && !melts && snow_params.p7.w < 0.3;
    // A powder has no edge: it thins out over a hand's breadth to single crumbs. (Sharp, it was thawing snow: b12soot.)
    field.y += select(0.0, 0.20, dry);
    var bank = vec3<f32>(0.0);
    if dry && !made && deep > 0.0 {
        let wind = select(vec2<f32>(0.0, 1.0), normalize(snow_params.p3.xy), length(snow_params.p3.xy) > 1e-3);
        bank = snow_bank(world, geo_n, wind, dist);
        deep = saturate(deep - 0.75 * snow_swept(world.xz, wind, footprint) * (1.0 - bank.z) + 0.6 * bank.z);
        // A dust falls into the cracks and is blown off the tops: where it thins out the ground's own relief parts it, crumb by
        // crumb. (By a noise alone its edge was spilled paint, and the cracks lay on it as pale threads: s24tracks.)
        if ground && deep > 0.0 {
            let relief = (terrain_relief_seen - 0.5) * snow_fade(footprint, 0.08);
            let crumb = 0.6 * (snow_noise(world.xz, 0.013) - 0.5) * snow_fade(footprint, 0.013)
                + 0.4 * (snow_noise(world.zx + 4.1, 0.0047) - 0.5) * snow_fade(footprint, 0.0047);
            deep = saturate(deep - clamp(1.3 * relief, -0.35, 0.35) + 0.45 * crumb);
        }
    }
    // What the smoothed ground adds to the snow's depth here, and its slope: the round of its edge against each stone.
    var round = vec3<f32>(0.0);
    // Where feet go most, 0..1: what is left there is grey and half melted.
    var worn = 0.0;
    // On trodden ground, 0..1: it breaks up into crumbs; `spread` is how much of it lies about here.
    var crumbly = 0.0;
    var spread = 0.0;
    if melts {
        // A thin snow that melts: roofs are colder than the ground and hold it, trodden ways lose it first, slopes turned
        // to the sun before those in shade. What lies flat and low (a kerb, a step, a rim) keeps half of what a roof does.
        let sun = snow_params.p2.xz / max(length(snow_params.p2.xz), 1e-4);
        var eaten = select(0.08 + 0.32 * way, mix(-0.30, -0.02, smoothstep(0.90, 0.99, geo_n.y)), made) + 0.5 * dot(geo_n.xz, sun);
        let melt = snow_params.p7.z * smoothstep(0.0, 0.2, deep);
        if ground && geo_n.y > 0.9 {
            // Feet clear the stones' tops, and what is left lies in the low ground between them, in wedges and crumbs: the
            // ground's own relief says where. (By the lean of the stones' sides it was an even white ring round each stone,
            // chalk: s14look; beside Tartu's first snow of 2012, source-assets/sky/refs; joints_check.py in the game's tools/sky.)
            let clump = 0.6 * (snow_noise(world.xz, 0.31) - 0.5) * snow_fade(footprint, 0.31)
                + 0.4 * (snow_noise(world.zx + 1.9, 0.083) - 0.5) * snow_fade(footprint, 0.083);
            let crumb = (snow_noise(world.xz, 0.017) - 0.5) * snow_fade(footprint, 0.017);
            // Where feet and wheels go most it is all but gone, a step beside that it lies nearly whole. (Evenly strewn it
            // read as a stencil: two blind judges, s14b, 28 Dec; lip.py.)
            let broad = (snow_noise(vec2<f32>(dot(world.xz, vec2<f32>(0.94, 0.34)), dot(world.xz, vec2<f32>(-0.34, 0.94))), 2.3) - 0.5)
                * snow_fade(footprint, 2.3);
            // The joints decide, not the patches' own noise: with that it lay across stones and left joints empty (the judges
            // of 28 Dec, 15:45). Along the scan's sharp heights it was torn paper, so it follows the stones smoothed. Where the
            // eye no longer parts stone from joint it thins to their mean.
            let stones = snow_fade(footprint, 0.11);
            let trodden = saturate(way * 2.5);
            worn = trodden * (1.0 - smoothstep(-0.22, 0.10, broad + 0.5 * clump));
            let quiet = mix(1.0, 0.10, trodden);
            field = vec4<f32>(0.5 + (field.x - 0.5) * quiet, field.y + 0.30 * trodden * (1.0 - stones), field.zw * quiet);
            // What lies between the stones is filled to a level: low where feet go, up to the stones' shoulders where they do
            // not, and it changes over steps, not from joint to joint, so it is one net and not islands of poured milk (ls8b;
            // snowlab in the game's tools/sky runs this file on the paving's own scan, beside Tartu's snow of 2012).
            let read = terrain_relief_soft.w >= 0.0;
            let relief = select(terrain_relief_seen - 0.5, 0.75 * terrain_relief_soft.y + 0.25 * (terrain_relief_seen - terrain_relief_soft.w), read) * stones;
            let level = -0.045 + 0.42 * broad + 0.12 * clump;
            eaten -= trodden * clamp(SNOW_FILL * (level - relief) + 0.22, -0.7, 0.9);
            // Where nobody treads it lies over all of it, and longest in the hollows.
            eaten += (1.0 - trodden) * clamp(0.9 * relief, -0.25, 0.25);
            if read {
                round = vec3<f32>(terrain_relief_soft.x, 0.0, terrain_relief_soft.z) * (SNOW_FILL * stones * trodden * melt);
            }
            crumbly = trodden * smoothstep(0.0, 0.2, deep);
            spread = broad;
        }
        // The ray is sent only where its answer decides: not where snow lies without it, nor where none would with it.
        let least = deep - melt * eaten - field.x;
        let most = least + melt * mix(0.12, 0.34, select(1.0, 0.0, made));
        if dist < 70.0 && geo_n.y > 0.9 && most > -field.y && least < field.y {
            // On level ground it lasts where the noon sun does not come: at the foot of a wall, along its shady side. Only
            // what is tall and broad keeps it: three rays, one each before, after and at noon, from the ground, a metre up
            // and half a metre up; a bench, a rail, a rope or a post stops one of them, never all (with one ray they drew
            // white loops and hairs on the paving: s13fire, s14look; scratch/sky/next/fold_check.py). The edge wanders
            // by a hand's breadth, and never by more than a third of the noise it wanders with: past that the ground is
            // folded over itself and each fold draws a closed white loop (s14look: a third of all ground was folded).
            // ponytail: Sunscar's noon (bearing 114, 35 degrees up); a scene's own when another game has a light snow.
            let torn = (vec2<f32>(snow_noise(world.xz, 0.43), snow_noise(world.zx + 7.7, 0.61)) - 0.5) * 0.16
                + (vec2<f32>(snow_noise(world.xz, 0.071), snow_noise(world.zx + 3.1, 0.083)) - 0.5) * 0.016 * snow_fade(footprint, 0.07);
            let from_here = world + vec3<f32>(torn.x, 0.03, torn.y);
            var shade = 0.0;
            if snow_trace(0x5u, from_here, vec3<f32>(0.6506, 0.574, -0.4972), 0.05, 40.0).x >= 0.0
                && snow_trace(0x5u, from_here + vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.8036, 0.574, -0.1565), 0.05, 40.0).x >= 0.0 {
                shade = select(0.5, 1.0, snow_trace(0x5u, from_here + vec3<f32>(0.0, 0.5, 0.0), vec3<f32>(0.7483, 0.574, -0.3332), 0.05, 40.0).x >= 0.0);
            }
            eaten -= shade * mix(0.12, 0.34, select(1.0, 0.0, made)) * (1.0 - smoothstep(45.0, 70.0, dist));
        }
        // It falls off a rim first. (White to the very edge of the stone, it was a skin: the judges of the fountain, 16:35.)
        if made && dist < 16.0 && geo_n.y > 0.9 && deep - melt * eaten - field.x > -field.y {
            let rim = snow_rim(world) * (1.0 - smoothstep(11.0, 16.0, dist));
            eaten += 0.9 * rim.z;
            field.z += 9.0 * rim.x;
            field.w += 9.0 * rim.y;
        }
        deep = saturate(deep - melt * eaten);
        if made && dist < 45.0 && geo_n.y <= 0.92 && deep - field.x > -field.y {
            // (A rubble wall's top and a dished seat lean a little and are no bevel: bare beside white roofs, both judges of ls9.)
            deep *= 1.0 - snow_short_slope(world, geo_n) * (1.0 - smoothstep(30.0, 45.0, dist)) * (1.0 - smoothstep(0.80, 0.92, geo_n.y));
        }
    }
    // Beside melting snow the ground is wet: a dark rim a hand wide round each patch, on what faces the sky and sees it.
    var wet_rim = 0.0;
    if melts && geo_n.y > 0.5 && snow_params.p7.w < 0.3 {
        let to_snow = deep - field.x;
        wet_rim = (0.55 + 0.45 * smoothstep(-0.7, -0.1, to_snow) + 0.75 * smoothstep(-0.13, 0.0, to_snow)) * smoothstep(0.0, 0.2, deep + 0.2 * way) * (1.0 - smoothstep(0.02, 0.2, footprint)) * smoothstep(0.5, 0.8, geo_n.y);
        if wet_rim > 0.01 {
            wet_rim *= snow_open(world + geo_n * 0.03, 0.05, dist);
        }
    }
    // Round a fire too, and dry right beside it.
    if snow_heat > 0.0 && geo_n.y > 0.5 {
        wet_rim = max(wet_rim, smoothstep(0.0, 0.3, snow_heat) * (1.0 - smoothstep(0.7, 1.0, snow_heat)));
    }
    var lying_here = select(0.0, snow_patches(field, deep), deep > 0.0);
    // What lies loose on the stones: no lip shades it.
    var lone = 0.0;
    var grains = 0.0;
    // Its thickness here in metres, the way it thickens, and how high over the ground the eye meets it.
    var thick = 0.0;
    var climb = vec2<f32>(0.0);
    var above = 0.0;
    if melts {
        // One snow: where it thins out it breaks into clots, then crumbs of every size, rarer the further from it.
        grains = snow_grains(world.xz, footprint);
        thick = select(0.010 + 0.020 * smoothstep(-0.25, 0.20, spread), 0.012, made) * (1.0 - 0.45 * worn)
            * (1.0 - smoothstep(0.006, 0.02, footprint)) * smoothstep(0.75, 0.92, geo_n.y);
        climb = -(round.xz + field.zw);
        if thick > 0.001 && abs(deep - field.x) < 0.5 {
            // The crumbs of its edge stand up too: on a slab they are all the edge there is.
            let e = 0.004;
            climb += 0.30 * snow_fade(footprint, 0.012) * (vec2<f32>(snow_grains(world.xz + vec2<f32>(e, 0.0), footprint), snow_grains(world.xz + vec2<f32>(0.0, e), footprint)) - grains) / e;
        }
        climb *= min(1.0, 30.0 / max(length(climb), 1e-4));
        var rise = deep - field.x;
        if thick > 0.001 && deep > 0.0 && abs(rise) < 1.6 {
            let seen = snow_meet(rise + 0.30 * grains, climb, thick, surface_in.view_dir);
            above = seen.y;
            rise = seen.x - 0.30 * grains;
            deep = max(rise + field.x, 0.001);
        }
        let loose = smoothstep(0.34, 0.74, 0.6 * snow_noise(world.zx + 3.0, 0.37) + 0.4 * snow_noise(world.xz, 0.11));
        let off = clamp(-rise, 0.0, 0.6);
        let wide = max(min(0.030 + 6.0 * footprint, select(0.6, 0.14, made)), field.y);
        let torn = smoothstep(-wide, wide, rise + grains * (mix(0.30, 0.10 + 1.9 * loose, crumbly) + 0.6 * off * crumbly));
        let bare_from = 0.17 - 0.09 * loose + 0.22 * smoothstep(0.0, 0.55, off) - 0.12 * spread;
        let near_enough = snow_fade(footprint, 0.012) * crumbly;
        let crumbs = 0.85 * smoothstep(bare_from - 0.03, bare_from + 0.06, grains) * near_enough;
        lying_here = max(torn, crumbs) * step(0.001, deep);
        lone = 1.0 - smoothstep(-0.08, 0.06, rise);
    }
    if (deep <= 0.0 && lying_here <= 0.0) || ((snow_dye > 0.0 || snow_heat > 0.0) && deep < 1.0 && lying_here <= 0.0) {
        var bare = surface_in;
        if snow_heat <= 0.0 && (!far_ground || snow_far_ground) {
            bare = apply_snow(surface_in, world, geo_n);
        }
        bare.albedo *= (1.0 - 0.4 * wet_rim);
        bare.roughness = mix(bare.roughness, 0.5, 0.6 * wet_rim);
        return bare;
    }
    let fine = snow_noise(world.xz + world.y * 0.37, 0.19) - 0.5;
    let mid = snow_noise(world.xz - world.y * 0.21, 1.7) - 0.5;
    var s = surface_in;
    var print = vec4<f32>(0.0);

    if ground || far_ground {
        var amount = snow_ground_cover(world, geo_n, s.normal, footprint);
        if far_ground && snow_painted >= 0.0 {
            amount = snow_ground_painted(world, footprint);
        }
        if ground && geo_n.y > 0.5 && amount > 0.0 {
            // Under a roof, a bridge or a gallery the ground is bare, dusted where the wind drives snow in.
            let open = snow_open(world + vec3<f32>(0.0, 0.03, 0.0), 0.3, dist);
            let crumbs = snow_noise(world.xz, 0.055) - 0.5;
            amount *= smoothstep(0.2, 0.7, open + (fine * 0.4 + crumbs * 0.3) * snow_fade(footprint, 0.19));
        }
        // The weather's thin cover does not bury the ground's own relief: it whitens the clods and leaves their sides bare
        // (Mount St. Helens' ash at Connell, 1980; USGS).
        if snow_dye > 0.0 {
            // Between trodden stones it is the other way about: feet clear their tops and the joints keep it.
            let paved = select(0.0, saturate(way * 2.5), melts);
            // (Soot lies a finger deep: it softens them, and a bank hides them.)
            let shows = select(0.88, 0.08 * (1.0 - bank.z), dry);
            amount *= 1.0 - shows * (1.0 - paved) * smoothstep(0.06, 0.26, geo_n.y - s.normal.y + fine * 0.10) * snow_fade(footprint, 0.19);
        }
        // Soot is dry: where it is trodden the ground is no darker, and no slush lies in it.
        let damp = select(1.0, 0.0, snow_dye > 0.0 && snow_params.p7.z <= 0.0);
        // A way is trodden: thin, packed and dirty, and through to the ground here and there.
        var lane: SnowLane;
        var wet = s.albedo;
        if way > 0.1 && amount > 0.0 {
            lane = snow_lane(world.xz, way, footprint);
            // What shows is wet from the snow beside it: dark, and it shines a little in the hollows.
            s.albedo *= mix(1.0, 0.56, lane.bare * damp);
            wet = s.albedo;
            s.roughness = mix(s.roughness, 0.52, lane.bare * 0.8 * damp);
            amount *= 1.0 - 0.95 * lane.bare;
        }
        let thin = smoothstep(0.12, 0.5, way);
        // The player's own prints: holes with the snow's blue shade in them, shallow where the way is packed or little lies.
        if snow_params.p3.w > 0.5 && ground && dist < 40.0 && geo_n.y > 0.6 && amount > 0.0 {
            print = snow_tracks(world.xz) * vec4<f32>(vec2<f32>(snow_fade(footprint, 0.09) * select(1.0, select(0.42, 0.80, dry), snow_dye > 0.0)), vec2<f32>(snow_fade(footprint, 0.3)));
            // Packed snow gives less under a boot: a shallower hole. Its floor is no paler for that (below).
            print = vec4<f32>(print.xy * (1.0 - 0.45 * thin * (1.0 - snow_dye)), print.zw);
        }
        let skin = snow_skin(world.xz, footprint, select(1.0, 1.7, dry)) * smoothstep(0.55, 0.85, geo_n.y) * (1.0 - 0.6 * thin) + lane.slope
            - bank.xy * 0.75 + print.xy;
        // What lies under still swells through it a little: a rut, a kerb, a stone.
        var shows = 0.18 + 0.2 * thin + select(0.0, 0.30 * (1.0 - bank.z), dry);
        if far_ground && terrain_materials[0].strata.w > FAR_GAP {
            // Far ground's normal is the land's own relief, not the grain that snow fills.
            shows = max(shows, 0.85);
        }
        let under = normalize(mix(geo_n, s.normal, shows));
        s = snow_lay(s, amount, normalize(under - vec3<f32>(skin.x, 0.0, skin.y)), 0.0);
        let packed = mix(mix(vec3<f32>(0.66, 0.66, 0.655), snow_params.p6.rgb * 0.8, snow_dye), mix(wet, SNOW_SLUSH, damp), lane.dirt * 0.62)
            * (1.0 - 0.36 * lane.hollow);
        s.albedo = mix(s.albedo, mix(wet, packed, amount), thin);
        // The floor of a print: in deep snow it lies in the hole's blue shade; thin snow is pressed until the wet ground
        // shows through. (At half this the camera's shoulder ate it, and the print was one dark line: s23tracks.)
        let floor_tint = select(mix(vec3<f32>(0.42, 0.47, 0.55), vec3<f32>(0.30, 0.30, 0.31), thin), vec3<f32>(select(0.70, 0.84, dry)), snow_dye > 0.0);
        s.albedo *= mix(vec3<f32>(1.0), floor_tint, print.z * amount);
        if dry {
            // Not one flat colour: thicker and thinner falls of it, and pale ash among the black.
            let tone = 1.0 + 0.5 * (snow_noise(world.xz, 1.7) - 0.5) * snow_fade(footprint, 1.7)
                + 0.5 * (snow_noise(world.xz.yx, 0.17) - 0.5) * snow_fade(footprint, 0.17)
                + 0.25 * smoothstep(0.86, 0.96, snow_noise(world.xz, 0.019)) * snow_fade(footprint, 0.019);
            let grain = 0.45 * (snow_noise(world.zx + 2.3, 0.0062) - 0.5) * snow_fade(footprint, 0.0062);
            // Under a sole it is pressed smooth and close, and shines a little: one floor, no grain. (Lifted off in flecks it was
            // camouflage: both judges, s24tracks.)
            s.albedo *= mix(1.0, tone + grain * (1.0 - print.z), amount);
            s.roughness = mix(s.roughness, 0.66, print.z * amount);
        }
    } else {
        // A made thing, a rock, a trunk: what faces up holds it, what stands upright does not.
        // Close by each face holds its own; from some 60 m a rock's triangles would show as straight knife edges in the snow
        // (world-land, 26 Dec), so there the smooth slope holds it, broken by the ground's own noises. Flat things (a roof)
        // have one slope either way, and what lies nearly level is not broken.
        let far_mesh = smoothstep(0.025, 0.06, footprint);
        // (The face's own slope only keeps snow off what stands upright: at 0.1 a fire bowl held it in triangles, s14b.)
        // A steep rock near by: its ledges are in the picture of its normals, so they hold the snow and not whole triangles
        // (shards of white paper on a draped cliff), and its noises are taken through space (the leant ones ran down it in
        // streaks like birch bark: the Spine Falls, 1 Jan 2027).
        let rocky = smoothstep(0.05, 0.25, geo_n.y) * (1.0 - smoothstep(0.62, 0.80, geo_n.y)) * (1.0 - far_mesh);
        let ledge = clamp(s.normal.y - geo_n.y, -0.45, 0.45) * snow_fade(footprint, 0.25);
        let fine_r = mix(fine, snow_noise_3(world, 0.19) - 0.5, rocky);
        let mid_r = mix(mid, snow_noise_3(world, 1.7) - 0.5, rocky);
        let up = mix(mix(min(geo_n.y, face_n.y + 0.25), geo_n.y + 0.3 * ledge, rocky), geo_n.y, far_mesh);
        let wind = snow_params.p3.xy / max(length(snow_params.p3.xy), 1e-4);
        var ragged = (fine_r * mix(0.22, 0.17, rocky) * snow_fade(footprint, 0.19) + mid_r * mix(0.1, 0.26, rocky) * snow_fade(footprint, 1.7));
        if far_mesh > 0.0 {
            let q = world.xz + world.y * vec2<f32>(0.61, -0.43);
            let broken = (snow_noise(q, 17.0) - 0.5) * 0.17 + (snow_noise(q, 4.3) - 0.5) * 0.22 * snow_fade(footprint, 4.3)
                + (snow_noise(q, 1.1) - 0.5) * 0.16 * snow_fade(footprint, 1.1);
            ragged += broken * far_mesh * (1.0 - smoothstep(0.62, 0.80, geo_n.y));
        }
        var amount = smoothstep(0.42 - 0.05 * rocky, 0.6 + 0.10 * rocky, up + ragged - 0.1 * saturate(-dot(geo_n.xz, wind)) - 0.3 * snow_spray) * (1.0 - smoothstep(0.6, 1.0, snow_spray));
        if amount > 0.0 {
            let open = snow_open(world + mix(face_n * 0.02, geo_n * 0.10 + vec3<f32>(0.0, 0.08, 0.0), rocky), 0.004, dist);
            amount *= smoothstep(0.25, 0.6, open + fine_r * 0.35);
            let skin = snow_skin(world.xz, footprint, 0.35);
            let lying = normalize(mix(mix(geo_n, s.normal, 0.12), vec3<f32>(0.0, 1.0, 0.0), 0.3));
            s = snow_lay(s, amount, normalize(lying - vec3<f32>(skin.x, 0.0, skin.y)), 0.0);
        }
    }
    if deep >= 1.0 {
        return s;
    }
    // The border country: this snow in ragged patches, not a veil, over what lay there before.
    // (Fallen glass is a dust that is seen by its sparks; only the joints are full of it.)
    // A thin cover is trodden through to the ground.
    let whole = lying_here * mix(1.0, 0.10 + 0.45 * gap, snow_glass()) * (1.0 - select(0.85, 0.12, dry) * snow_dye * (0.55 * print.w));
    var old = surface_in;
    if snow_heat <= 0.0 && (!far_ground || snow_far_ground) {
        old = snow_thin(surface_in, world, geo_n, face_n, made, dist);
    }
    old.albedo *= (1.0 - 0.4 * wet_rim);
    old.roughness = mix(old.roughness, 0.5, 0.6 * wet_rim);
    if snow_dye > 0.0 {
        // It is a finger deep and ends in a rounded lip, through which the ground shows where it is thinnest. (Flat to its
        // edge, it was white paint: s11mo.)
        let rise = max(deep - field.x, 0.0);
        let near = 1.0 - smoothstep(0.02, 0.1, footprint);
        if melts && snow_params.p7.w < 0.3 {
            // Round at its edge and rough all over. (The sky's light asks the bent normal, three quarters of it: with the
            // normal alone turned, a grey day showed nothing of this in ten rounds.)
            let thin = exp(-rise / 0.17);
            let q = vec2<f32>(world.x + 0.3 * world.z, world.z - 0.3 * world.x);
            let c1 = snow_noise_d(q / 0.031 + 5.3) * snow_fade(footprint, 0.031);
            let c2 = snow_noise_d(vec2<f32>(q.x * 0.8 + q.y * 0.6, q.y * 0.8 - q.x * 0.6) / 0.0105 + 9.1) * snow_fade(footprint, 0.0105);
            let rough = c1.yz + 1.4 * vec2<f32>(0.8 * c2.y - 0.6 * c2.z, 0.6 * c2.y + 0.8 * c2.z);
            let round_up = snow_pillow(rise + 0.30 * grains, thick).y;
            var lean = climb * round_up;
            lean *= min(1.0, 1.25 / max(length(lean), 1e-4));
            let skin_n = normalize(vec3<f32>(s.normal.x, max(s.normal.y, 0.2), s.normal.z) - vec3<f32>(lean.x + 0.22 * rough.x, 0.0, lean.y + 0.22 * rough.y));
            s.normal = skin_n;
            s.bent_normal = skin_n;
            s.roughness = 0.95;
            // Its side stands in the shade of the joint it lies in, darkest at the foot.
            let foot = 1.0 - saturate(above / max(thick, 1e-3));
            let side = saturate(length(lean) * 0.7);
            s.occlusion = min(s.occlusion, 1.0 - 0.22 * side * foot * near);
            s.albedo *= (0.98 + (0.30 * grains + 0.42 * (c2.x - 0.5) + 0.34 * (snow_noise(q.yx + 2.0, 0.0055) - 0.5) * snow_fade(footprint, 0.0055)) * near) * (1.0 - 0.10 * thin * near) * (1.0 - 0.16 * worn * near);
            // Wet snow does not sparkle.
            snow_spark = min(snow_spark, 0.04);
        } else {
            let lip = exp(-rise / 0.055);
            s.normal = normalize(s.normal + vec3<f32>(field.z, 0.0, field.w) * (select(0.26, 0.05, dry) * lip * (1.0 - snow_glass())));
            s.albedo = mix(s.albedo, old.albedo, 0.45 * exp(-rise / 0.035) * near);
        }
    }
    snow_shade *= whole;
    return snow_blend(old, s, whole);
}

/// Snow caught on cut-out cards (needles, leaves, bushes, far trees), 0..1: clumps of it through the crown, more on
/// what is seen from above and on the crown's top, none on what hangs under. A card's own normal is no guide (it stands
/// for a whole spray), so the clumps come from the place and the look from the eye's height. `light` the leaf's own albedo:
/// near, the needles that stand up are paler than the gaps between them.
fn snow_on_card(world: vec3<f32>, crown_n: vec3<f32>, leaf_n: vec3<f32>, view_dir: vec3<f32>, light: f32) -> f32 {
    let deep = snow_deep(world);
    if deep <= 0.0 {
        return 0.0;
    }
    let dist = distance(world, view.camera_pos);
    let footprint = dist * snow_params.p2.w;
    // A low plant (a fern, dock, a seedling) stands in the snow: what is near the ground is under it.
    // (The weather's own cover is a finger deep and buries none.)
    var low = 0.0;
    if dist < 60.0 && snow_dye <= 0.0 {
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
    // Near, clumps; far, where a pixel holds many needles, the share of them that is white. Within a few metres a clump is
    // crumbs caught among the needles, with a sharp edge, and thin where it ends (a whole spray went white with an
    // airbrushed border: s12 m30, dustlab/needles2.py).
    let near = snow_fade(footprint, 0.031);
    var rise = mean + a * 0.6 + b * 0.5 - 0.52;
    if near > 0.0 {
        let q = world.xz + world.y * vec2<f32>(0.83, -0.57);
        let close = snow_fade(footprint, 0.0088);
        rise += near * ((snow_noise(q, 0.031) - 0.5) * 0.42 + (snow_noise(q.yx + 3.1, 0.0088) - 0.5) * 0.34 * close - 0.07
            + clamp(0.5 * log2(max(light, 0.004) / 0.066), -1.0, 1.0) * 0.24 * close);
    }
    let soft = mix(0.08, 0.018, near);
    let clumps = smoothstep(-soft, soft, rise) * (1.0 - 0.45 * near * exp(-max(rise, 0.0) / 0.09));
    // There it lies in patches on what the spray's own relief turns up; a wood from afar is dark, white on its shoulders.
    let relief = normalize(crown_n * 0.35 + leaf_n);
    let lumps = (snow_noise(world.xz + world.y * vec2<f32>(0.83, -0.57), 3.7) - 0.5) * 0.9 * snow_fade(footprint, 3.7)
        + (snow_noise(world.xz - world.y * vec2<f32>(0.46, 0.9), 1.3) - 0.5) * 0.9 * snow_fade(footprint, 1.3)
        + (snow_noise(world.xz, 23.0) - 0.5) * 0.35;
    let far_share = 0.03 + 0.5 * smoothstep(-0.05, 0.42, relief.y * 0.45 - 0.2 + lumps);
    let lies = mix(far_share, clumps, snow_fade(footprint, 0.3)) * 0.92 * deep * (1.0 - 0.85 * snow_glass());
    snow_shade = lies * snow_colour().g;
    return lies;
}
