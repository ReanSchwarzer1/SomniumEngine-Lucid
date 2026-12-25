// Meshes blending into the ground they stand on (sunscar-photoreal, 11 Nov 2026). Included by shading.wgsl, which calls
// `ground_blend_prepare` once per opaque mesh surface (never terrain) whose blend height is above zero, reads the ground
// it asks for (`ground_band`) through the one call that shades the terrain itself, and mixes it in with
// `ground_blend_mix`. A second call here held the whole ground material twice in the shader, and every pixel of every
// frame paid for its size: 1.5 ms in the city, where next to nothing blends (26 Dec 2026). The blend height: the material's own
// (`Material::ground_blend`, glTF extra `somnium_ground_blend`, metres; negative never blends) or, where it says
// nothing and the mesh does not sway, the scene's (`ground_blend.params.y`, PostProcess `ground_blend_m`; 0 is off),
// times the instance's scale.
//
// Within that height of the terrain under the pixel, the mesh's colour, roughness, occlusion and normal cross-fade to
// the terrain's own surface, on a ragged line (height plus noise): a boulder, a wall foot or a rubble heap sits in the
// ground instead of on it. The terrain under a pixel comes from binding 36, the live terrains of the frame: each one's
// world rectangle, the bindless id of its heights (R32Float metres above its origin, one texel per vertex) and its
// terrain index.

struct GroundTerrain {
    rect: vec4<f32>,  // world x, z of its corner, 1 / its size along x, z
    info: vec4<f32>,  // its origin's height, heights' texture id, terrain index, vertices along x
    grid: vec4<f32>,  // vertices along z, the blend height of whatever sways (m; trees), unused
}
struct GroundBlendList {
    params: vec4<f32>,  // live terrains in the list, the scene's blend height m, every height's scale, open
    edge: vec4<f32>,    // the band's top line: its fade and its noise as shares of the reach, the joints' gain, and
                        // the share of the reach an upright face takes
    foot: vec4<f32>,    // x 1: the band's ground is filtered with the ground's own footprint there (0: the fold's);
                        // y how far along the face its ground is taken (m); z the stain on an upright face; w how many reaches
                        // the ground's own relief moves the band's line, from its lowest to its highest
    terrains: array<GroundTerrain, 32>,
}
@group(1) @binding(36) var<storage, read> ground_blend: GroundBlendList;

/// How far this pixel's screen-space occlusion and traced share of the sky open toward the ground's: the band's weight
/// times `ground_blend.params.w`, 0 off the band. Both were measured over the mesh's own hemisphere, which counts the
/// ground below the band as an occluder, while the band shades as that ground (the lead, 11 Nov: the band read darker
/// than the ground beside it). `gathered_light` opens the traced share by it.
var<private> ground_blend_open: f32 = 0.0;

/// The band's weight at this pixel (0 off the band): the traced reflection was traced off the mesh's own face, a wall's
/// mirror where the band shades as ground, so the band takes the sky's reflection along its own normal instead.
var<private> ground_blend_w: f32 = 0.0;

/// Whether the band's ground point shows on screen (1) or is hidden or off it (0), with its pixel, its distance
/// from the eye and the screen occlusion there. Seen, the band gathers the light that pixel gathered (shading.wgsl)
/// under that pixel's screen occlusion, so it is lit as the ground beside the foot is, in every weather and hour.
/// Unseen, it keeps the face's own light, opened by `ground_blend.params.w`.
var<private> ground_blend_seen: f32 = 0.0;
var<private> ground_blend_pixel: vec2<f32> = vec2<f32>(0.0);
var<private> ground_blend_dist: f32 = 0.0;
var<private> ground_blend_contact: f32 = 1.0;
/// The ground point itself (world metres) and the ground's normal there, where it is seen: the band looks up the
/// sun's visibility there too (shading.wgsl's shadow factor), not at the face, where the contact march grazes along
/// the wall and the cascades see the wall's own depth (19 Nov: the band's sun 5% under the soil's beside it).
var<private> ground_blend_point: vec3<f32> = vec3<f32>(0.0);
var<private> ground_blend_normal: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);
/// The direction the band gathers its sky along: its ground point's own bent normal where that pixel is seen (GTAO's,
/// weighted by its occlusion as shading.wgsl does for every pixel), else the ground's normal. Straight up, the band
/// sampled the clear sky's bluest part while the soil beside it sampled toward the open sky (19 Nov 01:11: the band's
/// ambient 11% brighter and 4.5% bluer than the soil's just under the foot).
var<private> ground_blend_bent: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);

/// View 59 (shading.wgsl): what the band and the ground beside it were shaded with. Red the sheltered share of the
/// ground's tint, green the texture footprint's longer side as log2 of millimetres over 10, blue the terrain's index
/// over 64: the band's where its weight passes a half, the terrain's on the ground.
var<private> ground_blend_debug: vec3<f32> = vec3<f32>(0.0);

/// Where the camera's ray through `ndc` meets the plane through `g` with normal `n`, both camera-relative; `g` itself
/// where the ray runs along the plane or meets it behind the eye.
fn ground_blend_on_plane(ndc: vec2<f32>, g: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let h = view.inv_view_proj_rel * vec4<f32>(ndc, 0.5, 1.0);
    let d = h.xyz / h.w;
    let along = dot(n, d);
    let t = dot(n, g) / select(-1.0e-6, along, abs(along) > 1.0e-6);
    return select(g, d * t, t > 0.0);
}

/// The list entry whose rectangle holds `xz`, or -1.
fn ground_terrain_at(xz: vec2<f32>) -> i32 {
    let count = min(u32(ground_blend.params.x), 32u);
    for (var i = 0u; i < count; i++) {
        let t = ground_blend.terrains[i];
        let uv = (xz - t.rect.xy) * t.rect.zw;
        if all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0)) {
            return i32(i);
        }
    }
    return -1;
}

/// The ground's height at `uv` (0..1 over the terrain), bilinear between vertices as the mesh is.
fn ground_height(t: GroundTerrain, uv: vec2<f32>) -> f32 {
    let n = vec2<f32>(t.info.w, t.grid.x);
    let st = (clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * (n - 1.0) + 0.5) / n;
    return t.info.x + textureSampleLevel(textures[i32(t.info.y)], default_sampler, st, 0.0).r;
}

/// The ground one pixel's band is made of, for shading.wgsl to read, and what `ground_blend_mix` needs of it.
struct GroundBand {
    terrain: i32,  // -1: no band on this pixel
    pos: vec3<f32>,
    xz: vec2<f32>,
    uv: vec2<f32>,
    ddx: vec2<f32>,
    ddy: vec2<f32>,
    n: vec3<f32>,
    allowed: f32,
    line: f32,
    half_fade: f32,
    stain: f32,
}
var<private> ground_band: GroundBand;

/// Find the band of a mesh surface within `blend_m` of the ground: `ground_band` where there is one. A face that takes
/// no soil but the rain's splash comes back with it already on.
fn ground_blend_prepare(surface_in: Surface, world: vec3<f32>, geo_n: vec3<f32>, blend_m: f32) -> Surface {
    var s = surface_in;
    ground_band.terrain = -1;
    // Taken before any pixel of the quad leaves, so the ground's texture footprint stays defined at the band's edge.
    let dwx = dpdx(world);
    let dwy = dpdy(world);
    let found = ground_terrain_at(world.xz);
    if found < 0 {
        return s;
    }
    let t = ground_blend.terrains[found];
    let uv = (world.xz - t.rect.xy) * t.rect.zw;
    let ground_y = ground_height(t, uv);
    let above = world.y - ground_y;
    // The most the band can reach here: on a face that slopes into the ground, less on faces turned up, which would
    // otherwise read as buried. An upright face takes a share of it (below, once the ground's normal is known).
    let reach_most = blend_m * (1.0 - 0.4 * saturate(geo_n.y));
    // Most of a mesh stands far above its band: out before the slope's four reads and the noise. The band's top lies
    // under 2.35 reach measured across the ground (ragged line, crevices and joints at their most), which is under
    // 4.7 reach straight up on ground as steep as 60 degrees.
    if above > reach_most * 4.7 {
        return s;
    }
    // A face standing more than its reach under the ground is in front of a cut, not standing in soil: a retaining
    // wall at a scarp's toe, where the 2 m cells rise across its face. Below 0 the band would otherwise be whole.
    if above < -reach_most {
        return s;
    }
    // The ground's slope and normal, by central differences one vertex apart.
    let step = vec2<f32>(1.0) / (vec2<f32>(t.info.w, t.grid.x) - 1.0);
    let span = step / t.rect.zw;
    let hx = ground_height(t, uv + vec2<f32>(step.x, 0.0)) - ground_height(t, uv - vec2<f32>(step.x, 0.0));
    let hz = ground_height(t, uv + vec2<f32>(0.0, step.y)) - ground_height(t, uv - vec2<f32>(0.0, step.y));
    let slope = vec2<f32>(hx / (2.0 * span.x), hz / (2.0 * span.y));
    let ground_n = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
    // Loose soil rests only on faces no steeper than its angle of repose, about 35-40 degrees. On a face that slopes
    // into the ground more gently than that (a heap's stones, a boulder's flank, rubble, a cliff's foot banked with
    // scree) it lies on the face itself, and the band takes the whole reach. Against a face steeper than about 70
    // degrees (a wall, a post, a trunk) it only gathers in a low fillet at the foot, a hand high, and the face stays
    // itself down to a ragged line (the lead, 19 Nov 21:24: "Soil does not climb a wall"). `edge.w` is that share.
    let along = dot(geo_n, ground_n);
    let lying = smoothstep(0.34, 0.77, along);
    let reach = max(reach_most * mix(ground_blend.edge.w, 1.0, lying), 0.001);
    // An upright face takes no soil but the rain's splash (25 Dec 2026): the ground's own hue, soft and uneven, over
    // the blend height, on the wall's own stone, relief and light. A band of the ground itself on a straight wall read
    // as a torn strip of another stuff, brighter than the shadow at its foot (casoni, village).
    let stain_most = ground_blend.foot.z * (1.0 - lying);
    if above > reach * 4.7 && (stain_most <= 0.0 || above > reach_most * 1.5) {
        return s;
    }
    // How high the pixel stands, measured across the ground rather than straight up (on a slope the vertical overstates
    // it), against the reach: lower on faces turned up, which would otherwise read as buried, and the line rises in the
    // mesh's own crevices (its material occlusion), where soil collects first. The edge is ragged: two octaves of noise
    // over the ground move the line by up to half the reach either way.
    //
    // The noise runs over the unfolded point (below), which moves along the face and out with the height, so the
    // line wanders up and down as well as along; its cells are 1.5 and 0.45 of the reach (0.45 and 0.13 m on a
    // 0.3 m wall, as before).
    let n_t = geo_n - ground_n * along;
    let k3 = n_t * (1.0 + along) / max(dot(n_t, n_t), 0.06);
    let k = k3.xz * ground_n.y;
    let fold = world.xz + k * max(above, 0.0);
    let ragged = ((snow_noise(fold, reach * 1.5) - 0.5) * 0.7
        + (snow_noise(fold + vec2<f32>(31.7), reach * 0.45) - 0.5) * 0.35) * ground_blend.edge.y;
    // Soil lies higher where the mesh's own surface turns away from its face: a joint between stones, a stone's
    // edge, a crack. So the line follows the masonry or the rock it climbs, stone by stone, and a stone's face stands
    // proud of it (19 Nov: a line moved by noise alone crossed stones and joints alike).
    let joint = saturate((1.0 - dot(s.normal, geo_n)) * 3.0) * ground_blend.edge.z;
    let crevice = (1.0 - micro_occlusion) * 0.5 + joint;
    // Soil is opaque, so the line is crisp: the fade takes `edge.x` of the reach (a soft fade of 0.4 showed the wall
    // through the ground like a ghost at 4 m, 19 Nov), but never less than a pixel and a half, so the line neither
    // crawls nor stairs far off.
    let line = above * ground_n.y / reach + ragged - crevice;
    let per_pixel = (abs(dwx.y) + abs(dwy.y)) * ground_n.y / reach;
    let half_fade = max(0.5 * ground_blend.edge.x, 0.75 * per_pixel);
    // The ground's relief moves the line too (`foot.w`), once it is read: until then the band counts as wide as its
    // highest pebble could make it.
    let relief_most = 0.5 * ground_blend.foot.w;
    var w = 1.0 - smoothstep(0.8 - half_fade, 0.8 + half_fade, line - relief_most);
    // A face lying along the ground (a floor, paving, a road) is ground already: only faces meeting it at an angle
    // (a boulder's flank, a wall foot, a heap's sides) take the ground's surface.
    let allowed = (1.0 - smoothstep(0.9, 0.985, along)) * smoothstep(0.5, 0.7, ground_n.y);
    // Nothing stands on a cliff: on ground steeper than 45 degrees the band fades, and past 60 it is gone. Measured
    // across the ground, a shell cladding a canyon wall stood within its reach of the wall everywhere and wore a pale
    // fringe of the wall's own surface round every edge (gx4, the Vela's floor, 12 Nov).
    w *= allowed;
    let splash = above * ground_n.y / reach_most + (snow_noise(fold, reach_most * 1.5) - 0.5) * 0.7
        + (snow_noise(fold + vec2<f32>(31.7), reach_most * 0.35) - 0.5) * 0.35;
    let stain = stain_most * (1.0 - smoothstep(0.0, 1.0, splash)) * smoothstep(0.5, 0.7, ground_n.y);
    if w <= 0.0 && stain <= 0.0 {
        return s;
    }
    // The ground the band stands for, where it shows on screen: the unfolded point, but at least 8 cm and two pixels
    // out from the foot, so the band's lowest rows read the ground in front of them and not themselves. It counts as
    // seen when the surface at its pixel lies within 10 cm and 2% of its distance (the ground, or a blade or pebble
    // on it); a heap or a post in front of it does not.
    let probe_xz = world.xz + k * max(above, 0.08 + 2.0 * length(dwx));
    let probe = vec3<f32>(probe_xz.x, ground_y + dot(slope, probe_xz - world.xz), probe_xz.y) - view.camera_pos;
    let clip = view.view_proj * vec4<f32>(probe, 0.0) + view.view_proj * vec4<f32>(view.camera_pos, 1.0);
    if clip.w > 0.0 {
        let ndc = clip.xyz / clip.w;
        let probe_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if all(probe_uv >= vec2<f32>(0.0)) && all(probe_uv < vec2<f32>(1.0)) {
            let dims = vec2<f32>(textureDimensions(scene_depth));
            let texel = vec2<i32>(probe_uv * dims);
            let scene_z = textureLoad(scene_depth, texel, 0);
            let there = view.inv_view_proj_rel * vec4<f32>(ndc.xy, scene_z, 1.0);
            let reach_m = length(probe);
            if scene_z > 0.0 && distance(there.xyz / there.w, probe) < 0.10 + 0.02 * reach_m {
                // What lies there. A mesh that is no leaf, card or far ground, that blends into no soil itself and
                // lies where the ground should show, is a floor: paving, a slab, a low step, a road. A foot standing
                // on it stands in no soil and takes no band, whatever height its material carries (the lead, 19 Nov:
                // "No band on paving, steps, sills or anything that stands on a mesh floor"). Nothing has been mixed
                // yet, so the surface leaves as it came, and the terrain's material is never read for it.
                let beside_vis = textureLoad(vis_buffer, texel, 0).x;
                if beside_vis != 0u {
                    let beside = materials[instances[beside_vis - 1u].material_id];
                    let beside_m = select(ground_blend.params.y, beside.ground_blend, beside.ground_blend != 0.0);
                    if beside.terrain_index < 0 && beside.alpha_cutoff <= 0.0 && (beside.flags & 118u) == 0u
                        && beside_m <= 0.0 {
                        return s;
                    }
                }
                ground_blend_seen = 1.0;
                ground_blend_point = probe + view.camera_pos;
                ground_blend_normal = ground_n;
                ground_blend_pixel = probe_uv * dims;
                ground_blend_dist = reach_m;
                let gtao_there = textureLoad(gtao_tex, texel, 0);
                ground_blend_contact = gtao_there.a;
                let bent_view = gtao_there.rgb * 2.0 - 1.0;
                ground_blend_bent = ground_n;
                if length(bent_view) > 0.1 {
                    let bent_world = normalize((transpose(view.view) * vec4<f32>(bent_view, 0.0)).xyz);
                    ground_blend_bent = normalize(mix(ground_n, bent_world, 1.0 - gtao_there.a));
                }
            }
        }
    }
    // The face unfolded onto the ground: a point some way up it reads the ground as far out from its foot as it stands
    // along the face. So the band wears the terrain's own surface as the terrain shows it beside the foot (its layers,
    // far colour, octaves and wetness, at its own scale), meets it on the same texel at the foot, and carries no
    // vertical streaks, which the ground sampled straight down drew up every wall (11 Nov). The unfolding runs in the
    // ground's own plane: up the face by the height over the ground is out along the face's normal as it lies in that
    // plane, less the face's own run, k = n_t (1 + n.g) / |n_t|^2 with n_t the normal less its part along the ground's,
    // clamped where the face lies nearly along the ground, which the line above has faded out already. On level ground
    // that is out along the face's horizontal normal; on a wall it stays on the wall, where folding out level reached
    // the canyon's floor or bench and fringed a rock shell with their colour (12 Nov). The footprint follows by the
    // chain rule, the ground's height moving with the slope.
    let fold_dx = dwx.xz + k * (dwx.y - dot(slope, dwx.xz));
    let fold_dy = dwy.xz + k * (dwy.y - dot(slope, dwy.xz));
    // What the band is made of is taken `foot.y` metres along the face, at the same distance out from it. Folded
    // straight out, the band was the mirror image of the strip of ground in front of the foot: at 2 m each pebble
    // showed twice, once on the ground and once reflected up the wall (20 Nov, f1). Along the foot the ground is
    // painted as it is at the foot (the terrain's own tint near the wall with it, which the band matched to 1%), so the
    // band keeps the ground's hue at its foot line and its texture no longer repeats across the line. Its light stays
    // the ground's straight out (the probe, above), and so does its footprint.
    let side = vec2<f32>(-k.y, k.x);
    let side_len = length(side);
    let fold_tex = fold + side / max(side_len, 1.0e-4) * ground_blend.foot.y * saturate(side_len * 4.0);
    // The terrain's own surface there, by the path the terrain itself is shaded with.
    let tm_idx = u32(t.info.z);
    let tm = terrain_materials[tm_idx];
    let ground_pos = vec3<f32>(fold.x, ground_y + dot(slope, fold - world.xz), fold.y);
    let tex_pos = vec3<f32>(fold_tex.x, ground_y + dot(slope, fold_tex - world.xz), fold_tex.y);
    let terrain_xz = fold_tex - tm.terrain_origin;
    let splat_uv = terrain_xz * tm.inv_world_size;
    // Filtered as the ground itself is filtered there (`foot.x` 1): the ground's footprint where the camera's rays
    // through the fold point and its neighbours one pixel over meet the ground's plane. The fold's own footprint is the
    // wall's pixel laid on the ground, a few millimetres each way, while the ground beside it, seen aslant, spans
    // several times that in depth. The height blend then let the gravel's stones through sharp on the band and
    // averaged them into the soil beside it, and the band read bluer than the soil (20 Nov: 1.06 in blue/red in the
    // albedo at the 12 Nov foot, with the band's weight 1 and every other term the ground's).
    var ground_dx = fold_dx;
    var ground_dy = fold_dy;
    if ground_blend.foot.x > 0.5 {
        let g = ground_pos - view.camera_pos;
        let gc = view.view_proj * vec4<f32>(g, 0.0) + view.view_proj * vec4<f32>(view.camera_pos, 1.0);
        if gc.w > 1.0e-4 {
            let ndc = gc.xy / gc.w;
            let px = 2.0 / vec2<f32>(textureDimensions(scene_depth));
            let p0 = ground_blend_on_plane(ndc, g, ground_n);
            let p1 = ground_blend_on_plane(ndc + vec2<f32>(px.x, 0.0), g, ground_n);
            let p2 = ground_blend_on_plane(ndc - vec2<f32>(0.0, px.y), g, ground_n);
            ground_dx = p1.xz - p0.xz;
            ground_dy = p2.xz - p0.xz;
        }
    }
    if w <= 0.0 {
        ground_blend_seen = 0.0;
        if tm.macro_map < 0 || (tm.macro_mode & MACRO_FADES) == 0u {
            return s;
        }
        // The stain alone takes the ground's mean colour, which its far-colour map holds: one read, not the material's.
        let mean = terrain_macro_sample(tm, splat_uv, vec2<f32>(0.5, 0.0) * tm.inv_world_size,
            vec2<f32>(0.0, 0.5) * tm.inv_world_size).rgb * terrain_macro_octaves(terrain_xz, tm.macro_octave_strength.xyz);
        s.albedo = mix(s.albedo, mean * mean, stain);
        return s;
    }
    ground_band = GroundBand(
        i32(tm_idx), tex_pos, terrain_xz, splat_uv, ground_dx, ground_dy, ground_n, allowed, line, half_fade, stain);
    return s;
}

/// Cross-fade a finished mesh surface to the terrain's: `ground` is what `ground_band` names, just evaluated.
fn ground_blend_mix(surface_in: Surface, ground: TerrainSurface) -> Surface {
    var s = surface_in;
    let band = ground_band;
    let tm_idx = u32(band.terrain);
    let tm = terrain_materials[tm_idx];
    // Pebbles and clods climb the foot first and the gaps between them stay the mesh's own.
    let relief = (terrain_relief_seen - 0.5) * ground_blend.foot.w;
    let w = band.allowed * (1.0 - smoothstep(0.8 - band.half_fade, 0.8 + band.half_fade, band.line - relief));
    s.albedo = mix(s.albedo, ground.albedo, max(w, band.stain));
    if w <= 0.0 {
        ground_blend_seen = 0.0;
        return s;
    }
    // The ground's sky as the terrain's own path gives it (shading.wgsl's terrain branch): its baked sky visibility
    // at the fold point, and the hue of sheltered ground there. Without them the band was bluer than the ground
    // beside it in every weather (MESH_BLENDING.md 2.3).
    let sky_vis = terrain_sky_visibility(tm, band.uv);
    let sheltered = smoothstep(1.0, 0.88, sky_vis) * tm.macro_octave_strength.w;
    s.albedo = s.albedo * mix(vec3<f32>(1.0), vec3<f32>(0.88, 0.97, 0.78), sheltered * w);
    if w > 0.5 {
        ground_blend_debug = vec3<f32>(sheltered,
            log2(max(max(length(band.ddx), length(band.ddy)), 1.0e-5) * 1000.0) / 10.0, f32(tm_idx) / 64.0);
    }
    s.roughness = mix(s.roughness, ground.roughness, w);
    s.metallic = mix(s.metallic, 0.0, w);
    // Lit as the ground where it is the ground, so the foot meets the terrain without a step in the light; the sky is
    // gathered along the ground's normal there too.
    s.normal = normalize(mix(s.normal, ground.normal, w));
    s.bent_normal = normalize(mix(s.bent_normal, select(band.n, ground_blend_bent, ground_blend_seen > 0.0), w));
    // The ground's own occlusion in place of the mesh's, the screen's term kept, as paint swaps it: a scan's baked
    // contact shadow at its foot is the shadow of the ground it was scanned on. Multiplied together, the two put the
    // band below both sides (the lead, 11 Nov: 0.043 between a wall at 0.213 and ground at 0.090).
    let occlusion = mix(micro_occlusion, ground.occlusion, w);
    s.occlusion = s.occlusion / max(micro_occlusion, 0.05) * occlusion;
    micro_occlusion = occlusion;
    // The bake in the occlusion and in `baked_sky_vis`, as on the ground: the untraced sky takes it, and the traced
    // sky, which sees the ridges itself, takes it back out.
    let baked = mix(1.0, sky_vis, w);
    s.occlusion = s.occlusion * baked;
    baked_sky_vis = baked;
    ground_blend_w = w;
    // Seen (above), the band stands under its ground point's own screen occlusion and opens nothing by a constant.
    var open = w * ground_blend.params.w;
    var screen = mix(screen_occlusion, 1.0, open);
    if ground_blend_seen > 0.0 {
        screen = mix(screen_occlusion, ground_blend_contact, w);
        open = 0.0;
    }
    ground_blend_open = open;
    s.occlusion = s.occlusion / max(screen_occlusion, 0.004) * screen;
    screen_occlusion = screen;
    return s;
}
