// Linear HDR sprites; texture alpha, depth, lifetime and colour are independent.
enable wgpu_binding_array;
//!if LOCAL_SHADOWS
enable wgpu_ray_query;
//!endif
//!include "plume.wgsl"
struct ParticleView {
    view_proj: mat4x4<f32>,
    camera_right: vec3<f32>, _pad0: f32,
    camera_up: vec3<f32>, _pad1: f32,
    camera_pos: vec3<f32>, _pad2: f32,
}
// The sun as the global pool holds it (`DirectionalLight`, its first 448 bytes; a prefix binds the same buffer).
struct ParticleSun {
    direction: vec3<f32>, _pad0: f32,
    color: vec3<f32>, _pad1: f32,
    view_proj: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    shadow_map_size: f32,
    ibl_intensity: f32,
    _pad2: vec2<f32>,
    moon_direction: vec3<f32>,
    moon_intensity: f32,
    _eye: array<vec4<f32>, 3>,
    planet_direction: vec4<f32>,  // toward it, angular radius; w 0: none
    planet_light: vec4<f32>,      // its light on the ground, lux
    _planet_surface: vec4<f32>,
    planet_sun: vec4<f32>,        // y: the clouds' shadow is cast toward the planet
}
struct GpuParticle {
    position: vec3<f32>, size: f32,
    color: vec4<f32>,
    tip_tint: vec3<f32>, aspect: f32,
    uv_rect: vec4<f32>,
    rotation: f32, texture_index: i32, flags: u32, flutter: f32,
}
@group(0) @binding(0) var<uniform> pview: ParticleView;
@group(0) @binding(1) var<storage, read> particles: array<GpuParticle>;
@group(0) @binding(2) var sprite_sampler: sampler;
@group(1) @binding(4) var textures: binding_array<texture_2d<f32>>;
@group(1) @binding(6) var<storage, read> sun: ParticleSun;
// The light round a lit sprite (Sunscar, 27 Nov 2026): the sun's shadow cascades, the sky's light cube and the
// clouds' ground shadow, as the water and the rain bind them. `sky_on.x` is 0 until the renderer binds the real
// ones (the pass's own tests), and then the old fill holds.
@group(2) @binding(0) var shadow_atlas: texture_depth_2d;
@group(2) @binding(1) var shadow_sampler: sampler_comparison;
@group(2) @binding(2) var env_cube: texture_cube<f32>;
@group(2) @binding(3) var env_sampler: sampler;
@group(2) @binding(4) var cloud_shadow_tex: texture_2d<f32>;
@group(2) @binding(5) var<uniform> cloud_shadow_params: vec4<f32>;
@group(2) @binding(6) var<uniform> sky_on: vec4<f32>;
@group(2) @binding(8) var scene_depth: texture_depth_2d;
//!if LOCAL_SHADOWS
// `SOMNIUM_SMOKE_ROOFED=1` (lane engine, 26 Dec 2026): smoke asks the scene itself for its sun and sky. Under the traced
// sun the cascades hold no opaque casters, and the sky's cube knows no roof: a hearth's smoke stood in a dark hall as a
// solid white beam, lit as in an open field.
@group(2) @binding(7) var smoke_accel: acceleration_structure;
fn way_open(origin: vec3<f32>, dir: vec3<f32>, reach: f32) -> f32 {
    var rq: ray_query;
    // 0x5: force opaque and stop at the first hit; mask 0x1: opaque casters, as the sun's own ray.
    rayQueryInitialize(&rq, smoke_accel, RayDesc(0x5u, 0x1u, 0.02, reach, origin, dir));
    rayQueryProceed(&rq);
    return select(0.0, 1.0, rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE);
}
// How far over a fire something stops its smoke, m.
fn roof_over(origin: vec3<f32>) -> f32 {
    var rq: ray_query;
    rayQueryInitialize(&rq, smoke_accel, RayDesc(0x1u, 0x1u, 0.02, 30.0, origin, vec3<f32>(0.0, 1.0, 0.0)));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    return select(1.0e6, hit.t, hit.kind != RAY_QUERY_INTERSECTION_NONE);
}
//!endif
// `SOMNIUM_SMOKE_PLUME` (light_switches.rs; lane engine, 26 Dec 2026): a smoke drawn as one body (bit 10; plume.wgsl).
// Its record: `position` its origin, `size` half its width at birth, `colour` its albedo and optical depth, `tip_tint` its
// fire's candela, `aspect` 1 under a possible roof, `uv_rect` wind xz, rise, life; `rotation` its seed, `flutter` its
// clock, `texture_index` the segment.
const PLUME: u32 = 1024u;
const PLUME_SEGMENTS: f32 = 24.;
fn plume_of(p: GpuParticle, ceiling: f32) -> Plume {
    return Plume(p.position, p.size, p.uv_rect.xy, p.uv_rect.z, p.uv_rect.w, p.flutter, p.rotation, ceiling);
}
fn plume_vertex(p: GpuParticle, iid: u32, uv: vec2<f32>) -> Out {
    var ceiling = 1.0e6;
    //!if LOCAL_SHADOWS
    if p.aspect > .5 { ceiling = roof_over(p.position); }
    //!endif
    let plume = plume_of(p, ceiling);
    // Short lengths near the fire, where it bends most and is seen closest.
    let f = (f32(p.texture_index) + 1. - uv.y) / PLUME_SEGMENTS;
    let age = plume.life * f * (.35 + .65 * f);
    let side = uv.x * 2. - 1.;
    let here = plume_point(plume, age);
    let corner = plume_corner(plume, here, side, pview.camera_pos);
    var out: Out;
    out.world = corner.xyz;
    out.position = pview.view_proj * vec4(corner.xyz, 1.);
    out.view_dir = corner.xyz - pview.camera_pos;
    out.open = vec2(1.);
    //!if LOCAL_SHADOWS
    let lean = (corner.xyz - here.at) / max(here.wide * PLUME_REACH, .01);
    out.open.y = way_open(here.at, normalize(vec3(0., 1.2, 0.) + lean), 60.);
    if dot(sun.color, vec3(1.)) > 0. { out.open.x = way_open(here.at, normalize(sun.direction), 2000.); }
    //!endif
    out.colour = p.color; out.tip = p.tip_tint; out.flags = p.flags; out.texture_index = -1;
    out.plume = vec4(side * here.wide * PLUME_REACH, here.wide, age, corner.w);
    out.whose = vec2(f32(iid), ceiling);
    return out;
}
// What a room lets in of the sky, through its windows and doors.
const ROOM_SKY: f32 = 0.03;
// How much of the sun reaches a point: one tap of its cascade (smoke is soft; a 3x3 filter buys nothing here).
fn sun_seen(world: vec3<f32>, depth: f32) -> f32 {
    var c = 3u;
    if depth < sun.cascade_splits.x { c = 0u; } else if depth < sun.cascade_splits.y { c = 1u; } else if depth < sun.cascade_splits.z { c = 2u; }
    let clip = sun.view_proj[c] * vec4<f32>(world, 1.0);
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 || ndc.z < 0.0 { return 1.0; }
    let offsets = array<vec2<f32>, 4>(vec2(0.0, 0.0), vec2(0.5, 0.0), vec2(0.0, 0.5), vec2(0.5, 0.5));
    return textureSampleCompareLevel(shadow_atlas, shadow_sampler, uv * 0.5 + offsets[c], ndc.z);
}
// `SOMNIUM_DAY_FLAMES` (light_switches.rs; lane engine, 25 Dec 2026): a sprite that gives light keeps this share of the
// sky's luminance as its gain, at most 800, never under 1. A flame is drawn at about 6 cd/m2, right for a night's
// exposure; a real one gives thousands, so by day a hearth indoors showed its smoke and no fire (town-rooms). 0: off.
const DAY_FLAMES: f32 = 0.0;
// `SOMNIUM_SMOKE_BY_FIRE` (light_switches.rs; lane engine, 26 Dec 2026): the planet's or the moon's own light reaches a
// lit sprite as the sun's does. The sky's light alone left every smoke black by night. Off: as before.
const SMOKE_BY_NIGHT: bool = false;
// The share of a beam that a puff scatters into the eye (Henyey-Greenstein, forward).
fn puff_phase(cosine: f32) -> f32 {
    let g = 0.5;
    let denom = 1. + g*g - 2.*g*cosine;
    return (1. - g*g) / (12.566371 * max(denom * sqrt(max(denom, 1e-6)), 1e-6));
}
const UV: array<vec2<f32>,6> = array<vec2<f32>,6>(vec2(0.,1.),vec2(1.,1.),vec2(1.,0.),vec2(0.,1.),vec2(1.,0.),vec2(0.,0.));
struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) tip: vec3<f32>,
    @location(3) @interpolate(flat) texture_index: i32,
    @location(4) @interpolate(flat) flags: u32,
    @location(5) local_uv: vec2<f32>,
    @location(6) @interpolate(flat) uv_rect: vec4<f32>,
    @location(7) @interpolate(flat) flutter: f32,
    @location(8) view_dir: vec3<f32>,
    @location(9) world: vec3<f32>,
    // How open the way is to the sun and to the sky, 0 to 1.
    @location(10) open: vec2<f32>,
    // A smoke of one body: metres across, half width, age, the eye's way through it; which one, and its ceiling.
    @location(11) plume: vec4<f32>,
    @location(12) @interpolate(flat) whose: vec2<f32>,
}
// A flame tongue's turbulence (bit 4).
fn flame_hash(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
fn flame_noise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3. - 2. * f);
    return mix(mix(flame_hash(i), flame_hash(i + vec2(1., 0.)), u.x), mix(flame_hash(i + vec2(0., 1.)), flame_hash(i + vec2(1., 1.)), u.x), u.y);
}
@vertex fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> Out {
    let p = particles[iid]; let uv = UV[vid];
    if (p.flags & PLUME) != 0u { return plume_vertex(p, iid, uv); }
    let xy = vec2((uv.x - .5) * p.size, (.5 - uv.y) * p.size * p.aspect);
    let c = cos(p.rotation); let s = sin(p.rotation);
    let offset = vec2(c*xy.x-s*xy.y,s*xy.x+c*xy.y);
    var right = pview.camera_right; var up = pview.camera_up;
    if (p.flags & 2u) != 0u {
        let horizontal = vec3(right.x, 0., right.z);
        right = horizontal / max(length(horizontal),0.00001);
        if length(horizontal) < 0.00001 { right = vec3(1.,0.,0.); }
        up = vec3(0.,1.,0.);
    }
    var out: Out;
    let corner = p.position + right*offset.x + up*offset.y;
    out.position = pview.view_proj * vec4(corner,1.);
    out.view_dir = corner - pview.camera_pos;
    out.world = corner;
    out.open = vec2(1.);
    //!if LOCAL_SHADOWS
    if (p.flags & 8u) != 0u {
        // Four rays to a puff, one a corner, so what is open fades across it.
        let side = (corner - p.position) / max(p.size, .01);
        out.open.y = way_open(p.position, normalize(vec3(0., 1.2, 0.) + side), 60.);
        if dot(sun.color, vec3(1.)) > 0. {
            out.open.x = way_open(mix(p.position, corner, .5), normalize(sun.direction), 2000.);
        }
    }
    //!endif
    out.uv = p.uv_rect.xy + uv*p.uv_rect.zw;
    out.local_uv = uv; out.colour = p.color; out.tip = p.tip_tint;
    out.uv_rect = p.uv_rect; out.flutter = p.flutter;
    out.texture_index = p.texture_index; out.flags = p.flags;
    return out;
}
struct Fragment {
    @location(0) colour: vec4<f32>,
    @location(1) reactive: vec4<f32>,
}
@fragment fn fs_main(in: Out) -> Fragment {
    var sprite = vec4(1.);
    // Lit and a flame at once (bits 3 and 4): the smoke of a fire, a torn puff whose `uv_rect` holds the light its own
    // fire throws on it (somnium_core particle.rs), in cd/m2 for a white puff.
    let by_fire = (in.flags & 24u) == 24u;
    // One body of smoke: its coverage, what it scatters of the sun, how much of the sky it shows.
    let is_plume = (in.flags & PLUME) != 0u;
    var body = vec3(1.);
    if is_plume {
        let p = particles[u32(in.whose.x)];
        let plume = plume_of(p, in.whose.y);
        body = plume_light(plume, plume_way(plume, in.plume.z), in.plume.x / in.plume.y, in.plume.z, in.world, in.plume.w,
            in.colour.a, pview.camera_pos, normalize(sun.direction));
        // Soft where it meets a wall or the ground, and where the eye stands in it (reversed Z).
        let far = length(in.view_dir);
        let wall = far * in.position.z / max(textureLoad(scene_depth, vec2<i32>(in.position.xy), 0), 1e-9);
        sprite.a = body.x * saturate((wall - far) / (in.plume.y * .7)) * saturate(far / (in.plume.y + .3) - .3);
    } else if in.texture_index >= 0 {
        // Bend the textured silhouette, with zero displacement at the wick.
        // Sampling is clamped to this atlas cell, never its neighbour.
        let height = 1. - in.local_uv.y;
        let uv = vec2(select(in.local_uv.x, 1. - in.local_uv.x, (in.flags & 4u) != 0u), in.local_uv.y);
        let warped = uv - vec2(in.flutter * height * height, 0.);
        let sample_uv = in.uv_rect.xy + clamp(warped, vec2(.001), vec2(.999)) * in.uv_rect.zw;
        sprite = textureSampleLevel(textures[in.texture_index],sprite_sampler,sample_uv,0.);
        if any(warped < vec2(0.)) || any(warped > vec2(1.)) { sprite.a = 0.; }
        // Shared standalone asset textures are RGBA8 UNORM; colour input is sRGB.
        sprite = vec4(pow(max(sprite.rgb,vec3(0.)),vec3(2.2)),sprite.a);
    } else if (in.flags & 16u) != 0u && !by_fire {
        // A flame's tongue (bit 4; Sunscar, 13 Nov 2026): round at its base, drawn to a point at its tip, bent by its
        // flutter with the base pinned as a textured flame's is, torn by turbulence that rises through it, its tip
        // licking up and down, white-yellow along its axis low down and orange-red at its edges. `uv_rect` carries
        // the tongue's seed and age (somnium_core particle.rs), so no two tongues burn alike.
        let seed = in.uv_rect.x;
        let age = in.uv_rect.y;
        let h = 1. - in.local_uv.y;
        let n1 = flame_noise(vec2(in.local_uv.x * 3. + seed * 7.1, h * 2.5 - age * 3.2));
        let n2 = flame_noise(vec2(in.local_uv.x * 7. - seed * 3.3, h * 5. - age * 5.7));
        let x = in.local_uv.x - .5 - in.flutter * h * h - ((n1 - .5) * .24 + (n2 - .5) * .1) * h;
        let tip = .74 + .24 * flame_noise(vec2(seed * 11. + 3., age * 4.5));
        let hh = h / tip;
        let half = .46 * sqrt(clamp(hh * 3.5, 0., 1.)) * pow(clamp((1. - hh) / .72, 0., 1.), .85) * (.8 + .4 * n1);
        // Torn at the top: the noise eats the tongue from its tip down, so it ends in wisps that break away.
        let tear = smoothstep(.3, .62, n1 * .6 + n2 * .4 + (1. - hh) * .55);
        let edge = (1. - smoothstep(half * .35, half + .001, abs(x))) * step(hh, 1.) * tear;
        let core = (1. - smoothstep(0., half * .55 + .001, abs(x))) * (1. - smoothstep(.15, .75, hh));
        let hot = mix(vec3(1., .5, .26), vec3(1.45, 1.4, 1.55), core);
        sprite = vec4(hot * (.75 + .5 * n2), edge);
    } else if by_fire {
        // A puff of smoke, torn by three sizes of noise and never the disc it is drawn on; no two alike (`uv_rect.w`).
        let seed = in.uv_rect.w * 17.3 + 40.;
        let at = in.local_uv - .5;
        let q = at * vec2(1., -1.);
        let n = .55 * flame_noise(q * 3. + vec2(seed, -seed)) + .3 * flame_noise(q * 7. + vec2(-seed, seed * 1.7))
            + .15 * flame_noise(q * 15. + vec2(seed * 2.1, seed));
        let inside = max(1. - 4. * dot(at, at), 0.);
        sprite.a = inside * smoothstep(.36, .72, n + .22 * inside);
    } else {
        sprite.a = 1. - smoothstep(.2,.5,distance(in.local_uv,vec2(.5)));
    }
    let alpha = clamp(select(in.colour.a, 1., is_plume) * sprite.a,0.,1.);
    let tint = select(mix(vec3(1.),in.tip,smoothstep(.12,.72,1.-in.local_uv.y)), vec3(1.), by_fire || is_plume);
    var rgb = max(in.colour.rgb * tint * sprite.rgb,vec3(0.)) * alpha;
    if DAY_FLAMES > 0.0 && (in.flags & 9u) == 1u && sky_on.x > 0.5 {
        let up = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb;
        let down = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, -1.0, 0.0), 6.0).rgb;
        let sky = dot(0.5 * (up + down), vec3<f32>(0.2126, 0.7152, 0.0722)) * sun.ibl_intensity;
        // A flame drawn brighter already (`SOMNIUM_LAMP_FLAMES`) takes that much less.
        let peak = max(in.colour.r, max(in.colour.g, in.colour.b));
        rgb *= clamp(sky * DAY_FLAMES / max(peak / 6.0, 1.0), 1.0, 800.0);
    }
    // Lit (bit 3: smoke, dust, mist): the colour is an albedo, lit by the sun through a forward-scattering phase
    // and by the sky's fill (the engine's 0.08 cd/m2 per lux of sun, scaled as the IBL is), so a column of
    // chimney smoke reads in the scene's own light at any exposure (Sunscar, 6 Nov 2026).
    if (in.flags & 8u) != 0u {
        let v = normalize(in.view_dir);
        let l = normalize(sun.direction);
        let phase = select(puff_phase(dot(v, l)), body.y, is_plume);
        var own_fire = select(vec3<f32>(0.0), in.uv_rect.rgb, by_fire);
        if is_plume {
            // Its fire below it, as a fire has a size.
            let p = particles[u32(in.whose.x)];
            let off = in.world - p.position;
            own_fire = in.tip / (12.566371 * (dot(off, off) + 12. * p.size * p.size));
        }
        if sky_on.x > 0.5 {
            // The sun where the cascades and the clouds let it through; the sky and the land all round as the fill
            // (a scattering puff sees the whole sphere; the cube scaled as the surfaces' IBL is). So spray at a low
            // sun no longer glows in a shaded lane, and smoke at night is lit by the night sky, not black.
            let world = in.world;
            var seen = sun_seen(world, length(in.view_dir)) * in.open.x;
            var clouds = 1.0;
            if cloud_shadow_params.w > 0.0 {
                let cuv = (world.xz - cloud_shadow_params.xy) / max(cloud_shadow_params.z, 1.0) * 0.5 + 0.5;
                clouds = textureSampleLevel(cloud_shadow_tex, env_sampler, cuv, 0.0).r;
                seen *= clouds;
            }
            var by_night = vec3<f32>(0.0);
            if SMOKE_BY_NIGHT {
                // The two lights of the night as shading.wgsl gives them to the ground.
                let toward = normalize(sun.moon_direction + vec3<f32>(0.0, 1e-6, 0.0));
                if sun.planet_direction.w > 0.0 {
                    by_night = sun.planet_light.rgb * select(1.0, clouds, sun.planet_sun.y > 0.5);
                } else {
                    let dark = saturate(1.0 - dot(sun.color, vec3<f32>(0.2126, 0.7152, 0.0722)) / 10.0);
                    by_night = vec3<f32>(0.55, 0.72, 1.0) * sun.moon_intensity * dark;
                }
                by_night *= puff_phase(dot(v, toward));
            }
            let up = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb;
            let down = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, -1.0, 0.0), 6.0).rgb;
            let sky_open = mix(ROOM_SKY, 1.0, in.open.y);
            rgb *= sun.color * (phase * seen) + (0.5 * (up + down) * sun.ibl_intensity + by_night) * sky_open * body.z + own_fire;
        } else {
            rgb *= sun.color * phase + sun.color * (0.08 * sun.ibl_intensity) + own_fire;
        }
    }
    var out: Fragment;
    out.colour = vec4(rgb,select(alpha,0.,(in.flags & 1u) != 0u));
    // Texture alpha and scene depth decide actual visible coverage. Empty sprite
    // corners leave static history intact, including for additive flame sprites.
    // As strong as the sprite is (AMD's guidance: the alpha it is composited with), not all-or-nothing: a ground-mist
    // disc at 5% marked its whole six metres fully reactive, and under it FSR showed each raw jittered frame, so the
    // trunks shimmered and thin leaves blinked in and out (18 Oct 2026). TAA never read this, which is why it held.
    out.reactive = vec4(alpha,0.,0.,0.);
    return out;
}
