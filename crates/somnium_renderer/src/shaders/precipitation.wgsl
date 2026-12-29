//!include "froxel_depth.wgsl"
// Rain, snow and hail near the eye (`pass/precipitation.rs`; Sunscar weather, 11 Nov 2026).
//
// Each drop is its own instance, with no simulation: where it is comes from its number and the clock (a start in a
// box round the eye, carried by its own fall and wrapped back into the box), so the field costs nothing on the CPU
// and is the same field however the camera moves through it.
//
// What a camera sees of a falling drop is a streak as long as the drop travels while the shutter is open, and almost
// transparent: a 2 mm drop at 9 m/s covers any point of its 18 cm streak for a hundredth of the exposure. It is
// bright only because a drop is a lens: it shows the whole sky and land behind it, so against a dark wall it is a
// pale line and against a bright sky it is nothing. Toward the sun, and in lightning, it glitters, because a drop
// throws most of the light it meets forward. Snow is the opposite: slow, opaque, white, lit as any white thing is.
// (Garg and Nayar, "Photorealistic Rendering of Rain Streaks", 2006; Marshall and Palmer 1948 for the sizes.)

struct PrecipParams {
    /// Camera-relative, unjittered.
    view_proj: mat4x4<f32>,
    /// Its inverse: a pixel's depth back to where it is, camera-relative.
    inverse_view_proj: mat4x4<f32>,
    camera_pos: vec3<f32>,
    /// Radians a pixel spans.
    pixel_angle: f32,
    /// The box's centre (world) and the clock, seconds.
    centre: vec3<f32>,
    time: f32,
    /// The box's half-size, and how many drops.
    extent: vec3<f32>,
    count: f32,
    /// The mean drop's velocity (world, metres a second) and the exposure, seconds.
    velocity: vec3<f32>,
    exposure: f32,
    /// The camera's own velocity (a streak is the drop's path across the picture), and how far a drop wanders from
    /// its fall, metres a second (snow drifts).
    camera_velocity: vec3<f32>,
    wander: f32,
    sun_direction: vec3<f32>,
    /// 0 rain, 1 snow, 2 hail, 3 dust.
    kind: f32,
    /// The sun's illuminance by colour, lux, before any cloud shadow.
    sun_light: vec3<f32>,
    /// The mean drop's diameter, metres.
    size: f32,
    tint: vec3<f32>,
    /// A scale on how much of the picture the drops cover (1 as physics gives it).
    opacity: f32,
    /// Drops in the near, middle and far box (three and nine times the near one, hollow), and the splashes' strength.
    layers: vec4<f32>,
    /// What one drawn drop of each box stands for, and splashes a square metre a second.
    folds: vec4<f32>,
    /// x: 1 when the eye is under a roof (what the picture cannot show above is taken as covered); y: 1 when the
    /// drops are drawn through sprites; z, w: this kind's first sprite layer and how many it has.
    extra: vec4<f32>,
    /// Lightning and lamps: xyz where, w 1 if lit; rgb candela.
    flash_pos: array<vec4<f32>, 4>,
    flash_color: array<vec4<f32>, 4>,
    /// xyz how far the mean drop has fallen, metres (its velocity summed); w 0..1, the flakes are glass; below 0, burnt scraps.
    fallen: vec4<f32>,
}

@group(0) @binding(0) var<uniform> pp: PrecipParams;
@group(0) @binding(1) var env_cube: texture_cube<f32>;
@group(0) @binding(2) var env_sampler: sampler;
@group(0) @binding(3) var cloud_shadow_tex: texture_2d<f32>;
/// centre x, z, half-extent, strength (`CloudPass::shadow_params`).
@group(0) @binding(4) var<uniform> cloud_shadow_params: vec4<f32>;
@group(0) @binding(5) var scene_depth: texture_depth_2d;
/// The drops' shapes (`PrecipitationPass::load_sprites`): white, the shape in the alpha; one layer per shape.
@group(0) @binding(6) var sprites: texture_2d_array<f32>;
@group(0) @binding(7) var sprite_sampler: sampler;
/// The fog volume as shading reads it (rgb the log of the light scattered in to a slice, a what survives) and its range
/// (a.x the metres it spans, 0 when switched off): a flake in fog is lit by the fog all round it, and fogged as far
/// as it is from the eye.
struct FogRange {
    a: vec4<f32>,
    b: vec4<f32>,
}
@group(0) @binding(8) var fog_volume: texture_3d<f32>;
@group(0) @binding(9) var fog_sampler: sampler;
@group(0) @binding(10) var<uniform> fog_range: FogRange;

const PRECIP_PI: f32 = 3.14159265;
/// The thinnest a streak is drawn, pixels.
const MIN_PIXELS: f32 = 0.75;

fn pcg(n: u32) -> u32 {
    var h = n * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

/// Three numbers 0..1 from one.
fn hash3(n: u32) -> vec3<f32> {
    let a = pcg(n);
    let b = pcg(a);
    let c = pcg(b);
    return vec3<f32>(f32(a >> 8u), f32(b >> 8u), f32(c >> 8u)) / 16777216.0;
}

fn hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * PRECIP_PI * max(d * sqrt(max(d, 1e-6)), 1e-6));
}

struct VOut {
    @builtin(position) clip: vec4<f32>,
    /// Across the streak, -1..1.
    @location(0) across: f32,
    /// Its radiance, and how much of the picture behind it covers.
    @location(1) radiance: vec3<f32>,
    @location(2) cover: f32,
    /// Along the streak, -1..1 over the whole quad (its round caps included).
    @location(3) along: f32,
    /// The share of the quad's length that is the streak's straight middle; the rest is its two round caps.
    @location(4) @interpolate(flat) middle: f32,
    /// 1 for a flake (a soft round fleck), 0 for a drop.
    @location(5) @interpolate(flat) flake: f32,
    /// Its sprite layer, and 1 or -1: a flake's shape is mirrored on half the flakes.
    @location(6) @interpolate(flat) sprite: vec2<f32>,
    /// A drop held in the air, or a splinter of glass: 0..1 how far it is one (below 0: glass), and pixels across it.
    @location(7) @interpolate(flat) still: vec2<f32>,
    /// The way to it from the eye, and across it to the right (a splinter: the light it throws back this moment).
    @location(8) @interpolate(flat) toward: vec3<f32>,
    @location(9) @interpolate(flat) aside: vec3<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, @builtin(instance_index) drop: u32) -> VOut {
    var ends = array<f32, 6>(0.0, 0.0, 1.0, 1.0, 0.0, 1.0);
    var sides = array<f32, 6>(-1.0, 1.0, -1.0, -1.0, 1.0, 1.0);
    let end = ends[vertex];
    let side = sides[vertex];

    let h = hash3(drop);
    let k = hash3(drop ^ 0x9E3779B9u);
    // Its box: the near one, or a hollow one three or nine times as large round it (sunscar-particles, 26 Nov).
    var layer = 0u;
    var scale = 1.0;
    var fold = pp.folds.x;
    if f32(drop) >= pp.layers.x + pp.layers.y {
        layer = 2u;
        scale = 9.0;
        fold = pp.folds.z;
    } else if f32(drop) >= pp.layers.x {
        layer = 1u;
        scale = 3.0;
        fold = pp.folds.y;
    }
    // Most drops are small and a few are large (Marshall and Palmer); a larger drop falls faster.
    let big = k.x * k.x;
    let glass = select(0.0, max(pp.fallen.w, 0.0), pp.kind > 0.5 && pp.kind < 1.5);
    let scrap = pp.fallen.w < 0.0 && pp.kind > 0.5 && pp.kind < 1.5;
    // Rain that stands still in the air is beads, no streaks: many of a millimetre and a few of a centimetre, and what
    // is too small to see far off stays unseen (drawn for its neighbours too, it was a field of white dots: snow).
    let still = select(0.0, 1.0 - smoothstep(0.3, 2.0, length(pp.velocity)), pp.kind < 0.5);
    // Rain that climbs is no rain round the eye (a still of that is any rain: b12soot). It is threads drawn up out of the
    // sea, each with its foot on the water, a finger thick and as tall as a tower; on the shore the air is dry.
    // ponytail: the sea stands at 0 in every world so far; a level in the settings when a lake higher up climbs.
    let climbs = select(0.0, smoothstep(0.5, 2.0, pp.velocity.y), pp.kind < 0.5);
    let thread = climbs > 0.0 && k.y < 0.11;
    let diameter = select(pp.size * mix(mix(0.5, 2.2, big), mix(0.45, 2.4, big), still), mix(0.007, 0.03, big), thread);
    fold = mix(fold, min(fold, 2.0), still);
    let fall = pp.velocity * mix(0.75, 1.3, big);
    // Its wander: a velocity for its streak, and that velocity's own integral for where it is, which stays within a
    // metre of its fall. (The two were once one sum multiplied by the clock: snow drifted faster every second.)
    let wa = vec3<f32>(pp.time * 1.3 + k.y * 40.0, pp.time * 0.9 + k.z * 40.0, pp.time * 1.1 + k.y * 23.0);
    var velocity = fall + pp.wander * vec3<f32>(sin(wa.x), 0.3 * sin(wa.y), cos(wa.z));
    var strayed = pp.wander * vec3<f32>(-cos(wa.x) / 1.3, -0.3 * cos(wa.y) / 0.9, sin(wa.z) / 1.1);
    // Gusts: the wind's share of the fall swells and slackens, mostly together, so the slant breathes.
    let gust_w = 0.7 + 0.3 * k.z;
    let gust_a = pp.time * gust_w + k.y * 1.2;
    // A gale's gusts are harder, and all the rain leans into them together.
    let gale = smoothstep(6.0, 15.0, length(pp.velocity.xz)) * select(0.0, 1.0, pp.kind < 1.5 || pp.kind > 2.5) * step(0.0, pp.fallen.w);
    let wind_xz = vec3<f32>(fall.x, 0.0, fall.z) * mix(0.35, 0.60, gale);
    velocity += wind_xz * sin(gust_a);
    strayed += -wind_xz * cos(gust_a) / gust_w;
    // A flake flutters: a small fast spiral on its slow wander, and it glints as it turns.
    var glint = 1.0;
    if pp.kind > 0.5 && pp.kind < 1.5 {
        let fw = 9.0 + 9.0 * k.x;
        let fa = pp.time * fw + k.z * 31.0;
        let fr = 0.025 + 0.03 * k.y;
        velocity += fr * fw * vec3<f32>(cos(fa), 0.0, -sin(fa));
        strayed += fr * vec3<f32>(sin(fa), 0.0, cos(fa));
        glint = 0.7 + 0.45 * max(sin(fa * 0.5 + k.x * 7.0), 0.0);
    }
    if pp.kind > 2.5 {
        // A grain on the wind rises and sinks on the eddies, more than it falls (sunscar-particles, 27 Nov).
        let ew = 1.5 + 2.0 * k.z;
        let ea = pp.time * ew + k.x * 17.0;
        let er = 0.15 + 0.25 * k.y;
        velocity.y += er * ew * cos(ea);
        strayed.y += er * sin(ea);
    }

    // Where it is: its own start, carried by its fall, wrapped into the box round the eye.
    let box = pp.extent * 2.0 * scale;
    let u = fract(h + (pp.fallen.xyz * mix(0.75, 1.3, big) + strayed) / box - pp.centre / box + 0.5) - 0.5;
    var head = pp.centre + u * box - pp.camera_pos;
    var fade = smoothstep(0.0, 0.15, 1.0 - 2.0 * max(max(abs(u.x), abs(u.y)), abs(u.z)));
    if layer > 0u {
        // Hollow: inside the box within it the smaller box's drops are already falling.
        let inner = abs(u * 2.0 * scale);
        if all(inner < vec3<f32>(scale / 3.0)) {
            fade = 0.0;
        }
    }
    // Under a roof or a canopy no drop falls: the picture's depth says so where it shows what is above.
    if !thread {
        fade *= open_above(head) * (1.0 - climbs);
    }
    // And it comes in sheets, thick and thin, that run downwind faster than a horse: seen as grey curtains crossing.
    if gale > 0.0 && fade > 0.0 {
        let blow = normalize(pp.velocity.xz);
        let ground = (head + pp.camera_pos).xz;
        let down = dot(ground, blow) - pp.time * length(pp.velocity.xz) * 1.4;
        let across = dot(ground, vec2<f32>(-blow.y, blow.x));
        let sheet = sin(down * 0.21 + 1.7 * sin(across * 0.045 + pp.time * 0.13)) + 0.6 * sin(down * 0.083 + 1.1 + 0.9 * sin(across * 0.10 - pp.time * 0.21));
        fold *= mix(1.0, 0.30 + 2.1 * smoothstep(-0.7, 1.3, sheet), gale);
    }

    // The streak: from where it was when the shutter opened to where it is.
    // Snow in a wind drawn over a film's whole shutter is a field of long dashes (the p3 stills): flakes are seen as
    // flecks, as a quarter of it shows them.
    var shutter = pp.exposure;
    if pp.kind > 0.5 && pp.kind < 1.5 {
        shutter = pp.exposure * 0.12;
    } else if pp.kind > 2.5 {
        // Grains are seen as short dashes along the wind, not threads.
        shutter = pp.exposure * 0.35;
    }
    var travel = (velocity - pp.camera_velocity) * shutter;
    var torn = false;
    if thread {
        // Where it stands stays in the world; it grows, stands, tears off the water and is gone, then again elsewhere.
        let turn = pp.time / (11.0 + 9.0 * k.x) + k.z * 7.0;
        let spot = hash3(drop * 31u + u32(floor(turn)) * 977u);
        let reach = 60.0 * scale * 2.0;
        let v = fract(spot.xy - pp.centre.xz / reach + 0.5) - 0.5;
        let tall = mix(14.0, 95.0, spot.z * spot.z);
        let age = fract(turn);
        let top = tall * smoothstep(0.0, 0.4, age);
        let base = tall * 0.5 * smoothstep(0.7, 1.0, age);
        torn = age > 0.7;
        let foot = vec3<f32>(pp.centre.x + v.x * reach, base, pp.centre.z + v.y * reach) - pp.camera_pos;
        let lean = (vec2<f32>(k.x, k.z) - 0.5) * 0.05 + pp.velocity.xz * 0.012;
        travel = vec3<f32>(lean.x, 1.0, lean.y) * max(top - base, 0.05);
        head = foot + travel;
        fade = (1.0 - smoothstep(0.85, 1.0, age)) * (1.0 - smoothstep(0.42, 0.5, max(abs(v.x), abs(v.y))));
        if layer > 0u && max(abs(v.x), abs(v.y)) < 0.14 {
            fade = 0.0;
        }
        // Land stands in front of a foot that is not on the water. (With the foot under the picture nobody can tell: what
        // is near is then taken for shore. ponytail: a map of the water when someone looks up from a hill inland.)
        let q = to_screen(vec3<f32>(foot.x, 0.1 - pp.camera_pos.y, foot.z));
        if q.w < 0.0 {
            fade *= smoothstep(20.0, 40.0, length(foot.xz));
        } else {
            let d = textureLoad(scene_depth, clamp(vec2<i32>(q.xy), vec2<i32>(0), vec2<i32>(textureDimensions(scene_depth)) - 1), 0);
            fade *= select(1.0, 0.0, d > q.z * 1.02);
            // A low bank lies within those two in a hundred: so what is seen there, and a step round it, must be no higher
            // than the water (s14c: threads stood on the sand).
            for (var i = 0; i < 4 && fade > 0.0; i++) {
                var off = vec2<f32>(0.0);
                if i > 0 {
                    off = vec2<f32>(cos(f32(i) * 2.094), sin(f32(i) * 2.094)) * 1.2;
                }
                if seen_height(vec3<f32>(foot.x + off.x, -pp.camera_pos.y, foot.z + off.y)) > select(0.12, 0.05, i == 0) {
                    fade = 0.0;
                }
            }
        }
    }
    let tail = head - travel;
    let here = mix(head, tail, end);
    let distance = max(length(here), 0.05);
    // (A held drop is at least three pixels: with fewer its bright lower edge is lost, and it is a speck of dust.)
    let width = max(diameter * select(1.0, 2.5, thread), mix(MIN_PIXELS, 3.0, still) * pp.pixel_angle * distance);
    let length_m = length(travel);
    var along = vec3<f32>(0.0, 1.0, 0.0);
    if length_m > 1e-4 {
        along = -travel / length_m;
    }
    var aside = cross(along, here / distance);
    let aside_len = length(aside);
    if aside_len > 1e-4 {
        aside = aside / aside_len;
    } else {
        aside = vec3<f32>(1.0, 0.0, 0.0);
    }
    // Capped by half its width at each end, so a slow flake is a dot, not a hairline. A held drop hangs a little long.
    var at = here + aside * (side * width * 0.5) + along * ((0.5 - end) * width * (1.0 + (0.15 + 0.35 * k.y) * still));

    // How much of the picture behind a point on the streak the drop covers: the share of the exposure it is over
    // that point, thinned again where it is drawn wider than it is.
    var cover = min(clamp(diameter / (length_m + diameter), 0.0, 1.0) * (diameter / width) * fold, 1.0) * fade;
    // (Those smaller than a pixel go: a thousand white specks are dust in the air, no rain: s14look.)
    cover = mix(cover, fade * smoothstep(0.7, 1.4, diameter / (pp.pixel_angle * distance)), still);
    if thread {
        cover = min(diameter * 2.5 / width * select(1.0, 2.2, layer > 0u), 1.0) * fade * climbs;
    }

    // Its light. The sky and land all round it (a drop is a lens; a flake is lit by them), the sun where the clouds
    // let it through, and lightning.
    let sky = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb;
    let land = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, -1.0, 0.0), 6.0).rgb;
    let sun = pp.sun_light * sun_through();
    let toward = here / distance;
    var radiance = vec3<f32>(0.0);
    if pp.kind < 0.5 {
        // Rain: what it refracts, and the light it throws forward.
        // Mostly the sky: a drop seen against dark ground shows the bright sky behind and above the eye, bent
        // through it, and so a shower reads pale against a dark field (the lead's 27 Nov read of p4: too faint).
        radiance = 0.8 * sky + 0.2 * land + sun * hg(dot(toward, normalize(pp.sun_direction)), 0.8);
    } else if pp.kind > 2.5 {
        // Dust: a matte grain, lit by the sky and the sun, brightest toward the sun (it throws light forward like
        // haze); its colour is the tint, the soil's.
        let mu = dot(toward, normalize(pp.sun_direction));
        radiance = 0.9 * (0.65 * sky + 0.35 * land) + sun * (0.2 / PRECIP_PI + 0.5 * hg(mu, 0.6));
    } else {
        // Snow and hail: white, lit by the sky above and the land below as they are (a white thing under a grey sky
        // is about as bright as the sky: in a white-out the flakes were dark dashes while the sky's light was divided
        // by pi; sunscar-particles, 27 Nov), and by the sun through them.
        radiance = 0.85 * (0.65 * sky + 0.35 * land + sun * (0.25 + 0.5 * max(dot(toward, normalize(pp.sun_direction)), 0.0)) / PRECIP_PI);
    }
    for (var i = 0; i < 4; i = i + 1) {
        if pp.flash_pos[i].w > 0.5 {
            let to_flash = pp.flash_pos[i].xyz - (here + pp.camera_pos);
            let lux = pp.flash_color[i].rgb / (dot(to_flash, to_flash) + 25.0);
            if pp.kind < 0.5 {
                // A drop throws a flash's light forward in a narrow lobe: the rain blazes round the bolt, not all
                // over the picture.
                radiance += lux * hg(dot(toward, normalize(to_flash)), 0.92);
            } else {
                radiance += 0.85 * lux / PRECIP_PI;
            }
        }
    }

    var thrown = vec3<f32>(0.0);
    var pixels = width / (pp.pixel_angle * distance);
    if glass > 0.0 {
        // A splinter, long and flat, that falls lying (a flat thing sinks broadside on) and rolls slowly about its length:
        // what stands behind it, and what it mirrors, all but a tenth of it seen only at a grazing look. For the moment
        // it faces halfway between the eye and a light it throws that light itself (a lobe of some seven degrees: broken
        // glass is not optically flat), split a little by its edges. Half of them only rock about lying flat, so more of
        // them flash under and over the sun than beside it.
        let long_m = pp.size * mix(0.9, 9.0, pow(k.x, 4.0));
        let turn = k.y * 6.2832 + pp.time * 0.5 * (k.z - 0.5);
        let dip = 0.9 * (h.x - 0.5) + 0.2 * sin(pp.time * 0.7 + k.z * 40.0);
        let spine = vec3<f32>(cos(turn) * cos(dip), sin(dip), sin(turn) * cos(dip));
        let first = normalize(cross(spine, vec3<f32>(0.0, 1.0, 0.0)));
        let spin = pp.time * mix(0.5, 1.6, k.x) * select(1.0, -1.0, h.y < 0.5) + k.z * 6.2832;
        let roll = select(spin, 1.5708 + 0.6 * sin(spin), fract(h.y * 7.0) < 0.5);
        let facing = first * cos(roll) + cross(spine, first) * sin(roll);
        let mirrored = textureSampleLevel(env_cube, env_sampler, reflect(toward, facing), 2.0).rgb;
        let fresnel = 0.08 + 0.92 * pow(1.0 - abs(dot(toward, facing)), 5.0);
        // (p + 2) / 8 pi for p = 200.
        thrown = 8.0 * sun * pow(abs(dot(facing, normalize(normalize(pp.sun_direction) - toward))), 200.0);
        for (var i = 0; i < 4; i = i + 1) {
            if pp.flash_pos[i].w > 0.5 {
                let to_light = pp.flash_pos[i].xyz - (here + pp.camera_pos);
                thrown += 8.0 * pp.flash_color[i].rgb / (dot(to_light, to_light) + 1.0)
                    * pow(abs(dot(facing, normalize(normalize(to_light) - toward))), 200.0);
            }
        }
        let split = mix(vec3<f32>(1.0), 1.5 * vec3<f32>(k.z, 1.0 - abs(2.0 * k.z - 1.0), 1.0 - k.z) + 0.25, 0.35);
        radiance = mix(radiance, mirrored, glass);
        glint = mix(glint, 1.0, glass);
        // The quad lies along the splinter and as wide as the eye sees it, never under a pixel and a quarter.
        aside = normalize(cross(spine, toward) + vec3<f32>(1e-4, 0.0, 0.0));
        let wide_m = long_m * mix(0.14, 0.4, h.z);
        let seen_m = wide_m * abs(dot(cross(facing, spine), aside));
        let pixel_m = pp.pixel_angle * distance;
        let drawn = max(vec2<f32>(seen_m, long_m), vec2<f32>(1.25, 1.6) * pixel_m);
        at = here + aside * (side * drawn.x * 0.5) + spine * ((0.5 - end) * drawn.y);
        pixels = drawn.x / pixel_m;
        // What it is over what is drawn. A flash is four times what that lobe gives (the flattest of a splinter's face is
        // far brighter than its mean), and no brighter than bloom bears.
        let share = min((seen_m + 0.1 * wide_m) * long_m / (drawn.x * drawn.y) * min(fold, 3.0), 1.0) * fade;
        thrown = min(thrown * fresnel * split * share * 4.0, vec3<f32>(120000.0));
        cover = mix(cover, share * mix(0.10, 1.0, fresnel), glass);
    }

    if scrap {
        // Burnt paper and leaf: a torn flat scrap, matt on both sides, that rocks and turns over as it sinks. Most are crumbs
        // of a few millimetres; a few are as long as a finger's joint. Those round the eye are a third of that: there the
        // large ones were leaves (b12soot).
        let long_m = pp.size * mix(0.75, 3.6, pow(k.x, 5.0)) * select(select(1.0, 0.6, layer == 1u), 0.34, layer == 0u);
        let turn = k.y * 6.2832 + pp.time * 0.8 * (k.z - 0.5);
        let dip = 1.1 * sin(pp.time * mix(0.9, 2.3, h.x) + k.z * 40.0);
        let spine = vec3<f32>(cos(turn) * cos(dip), sin(dip), sin(turn) * cos(dip));
        let first = normalize(cross(spine, vec3<f32>(0.03, 1.0, 0.02)));
        let roll = pp.time * mix(5.0, 1.6, k.x) * select(1.0, -1.0, h.y < 0.5) + k.z * 6.2832;
        let facing = first * cos(roll) + cross(spine, first) * sin(roll);
        aside = normalize(cross(spine, toward) + vec3<f32>(1e-4, 0.0, 0.0));
        let wide_m = long_m * mix(0.45, 0.95, h.z);
        let seen_m = wide_m * (0.06 + 0.94 * abs(dot(cross(facing, spine), aside)));
        let pixel_m = pp.pixel_angle * distance;
        let drawn = max(vec2<f32>(seen_m, long_m), vec2<f32>(1.0, 1.0) * pixel_m);
        at = here + aside * (side * drawn.x * 0.5) + spine * ((0.5 - end) * drawn.y);
        pixels = drawn.x / pixel_m;
        // (Those smaller than a pixel or so go: folded into one they are pepper on the picture. The haze is them.)
        cover = min(seen_m * long_m / (drawn.x * drawn.y) * fold, 1.0) * fade * smoothstep(1.0, 3.0, long_m / pixel_m);
        // Light on whichever face the eye sees; some scraps are burnt through to pale ash.
        let front = facing * select(1.0, -1.0, dot(facing, toward) > 0.0);
        let lit_side = max(dot(front, normalize(pp.sun_direction)), 0.0) + 0.25 * max(-dot(front, normalize(pp.sun_direction)), 0.0);
        radiance = 0.85 * (mix(land, sky, 0.5 + 0.5 * front.y) + sun * lit_side / PRECIP_PI) * mix(0.75, 1.9, pow(k.z, 6.0));
        glint = 1.0;
    }

    var out: VOut;
    out.clip = pp.view_proj * vec4<f32>(at, 1.0);
    // In fog a flake is lit by the fog all round it, which the env cube does not hold: in a white-out the fog behind
    // a near flake was brighter than the flake, and snow fell as dark dashes (p32, 3 Dec: the depth read was right,
    // the light was not). The fog's own brightness is what the volume's last slice scattered in, over what it
    // stopped (as shading lays it over the sky); a white flake is at least that bright, less what it absorbs. Then
    // the fog between it and the eye, as shading fogs a surface. Rain is left as it was: a drop shows what is behind.
    // Snow and hail take the fog's brightness as their least *after* their whiteness, glint and tint: floored before
    // them, a flake that glinted low was 0.85 x 0.7 of the sky behind it, and the dashes stayed (p37 and p41, 4 Dec;
    // p42, drawn 8 times brighter, had none, so nothing after this pass darkens them). Dust keeps its own colour.
    var lit = radiance * pp.tint * glint;
    if pp.kind > 0.5 && fog_range.a.x > 0.0 {
        let uv = clamp(out.clip.xy / max(out.clip.w, 1e-4) * vec2<f32>(0.5, -0.5) + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
        let slices = f32(textureDimensions(fog_volume).z);
        let far = textureSampleLevel(fog_volume, fog_sampler, vec3<f32>(uv, 1.0 - 0.5 / slices), 0.0);
        let fog_light = exp(far.rgb) / max(1.0 - far.a, 0.05);
        let w = saturate(froxel_w(distance, fog_range.a.x) - 0.5 / slices);
        let near = textureSampleLevel(fog_volume, fog_sampler, vec3<f32>(uv, w), 0.0);
        let seen = saturate(distance / froxel_t(1.0 / slices, fog_range.a.x));
        if pp.kind > 2.5 {
            lit = (max(radiance, 0.85 * fog_light) * mix(1.0, near.a, seen) + exp(near.rgb) * seen) * pp.tint * glint;
        } else {
            lit = max(lit, fog_light * pp.tint) * mix(1.0, near.a, seen) + exp(near.rgb) * seen;
        }
    }
    // A streak that reaches the eye's own plane projects to a line across the whole picture (the fans of the first
    // stills): such a drop is too near to see. Collapse it off the picture.
    let w_head = (pp.view_proj * vec4<f32>(head, 1.0)).w;
    let w_tail = (pp.view_proj * vec4<f32>(tail, 1.0)).w;
    if min(w_head, w_tail) < 0.3 {
        out.clip = vec4<f32>(4.0, 4.0, 0.5, 1.0);
    }
    out.across = side;
    out.radiance = lit;
    out.cover = cover;
    out.along = end * 2.0 - 1.0;
    out.middle = length_m / (length_m + width);
    out.flake = select(0.0, 1.0, (pp.kind > 0.5 && pp.kind < 1.5) || pp.kind > 2.5);
    let pick = hash3(drop * 7u + 3u);
    out.still = vec2<f32>(select(select(still, 2.0, scrap), -glass, glass > 0.0), pixels);
    out.toward = toward;
    out.aside = select(select(aside, k * 6.2832, scrap), thrown, glass > 0.0);
    if thread {
        // Against the sky it is the darker (it shows the land upside down), against the water and the hills the brighter.
        out.radiance *= mix(1.35, 0.5, smoothstep(-0.01, 0.06, toward.y));
        out.middle = diameter * 6.5 / (pp.pixel_angle * distance);
        // (4: it has left the water, so it has no foot and ends in a point.)
        out.still.x = select(3.0, 4.0, torn);
        out.aside = vec3<f32>(length_m, diameter, k.x * 5.0 + k.z);
    }
    out.sprite = vec2<f32>(pp.extra.z + min(floor(pick.x * pp.extra.w), max(pp.extra.w - 1.0, 0.0)), select(1.0, -1.0, pick.y < 0.5));
    return out;
}

struct FOut {
    @location(0) colour: vec4<f32>,
    /// FSR's reactive mask, as the sprites write it.
    @location(1) reactive: vec4<f32>,
}

/// What a drop sees along `way`. The sky's picture has light down to a bare horizon and under it, but hills and houses stand
/// there: up to some 25 degrees it is `land`, so a drop is no pearl with a white rim all round (s11mo, s12mo).
fn drop_sees(way: vec3<f32>, land: vec3<f32>) -> vec3<f32> {
    return mix(land, textureSampleLevel(env_cube, env_sampler, way, 2.0).rgb, smoothstep(0.08, 0.45, way.y));
}

/// What a drop of water standing in the air shows at `p` of its round face (right, up; 1 at the rim), `pixels` wide: it
/// is a lens. A ray through its middle goes straight on; one `r` out is bent across it by twice the difference of its
/// angles in and out, up to 82 degrees: so the land stands above and the sky below, the whole of both within the rim.
/// Beside that what its face mirrors, the rim most of all, and each light twice over: small and hot where the drop
/// gathers it, on the far side from it. (Snell's and Schlick's laws for a ball of 1.333; a light's whole share by
/// Henyey and Greenstein's 0.75, which a ball of water comes near.) rgb what it sends, a how much it hides.
fn held_drop(p: vec2<f32>, toward: vec3<f32>, aside: vec3<f32>, pixels: f32) -> vec4<f32> {
    let r = min(length(p), 0.999);
    let up = cross(toward, aside);
    let out_way = (aside * p.x + up * p.y) / max(r, 1e-4);
    let bend = 2.0 * (asin(r) - asin(r / 1.333));
    let level = sqrt(1.0 - r * r);
    let fresnel = 0.02 + 0.98 * pow(1.0 - level, 5.0);
    // Soil, stone and trees throw back a tenth of what the sky and the sun give them.
    let land = 0.1 * (textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb
        + pp.sun_light * sun_through() * max(pp.sun_direction.y, 0.0) / PRECIP_PI);
    let bent_way = toward * cos(bend) - out_way * sin(bend);
    let through = drop_sees(bent_way, land);
    // (What it mirrors along its upper edge is half hidden by the same hills.)
    let mirrored = 0.5 * drop_sees(reflect(toward, out_way * r - toward * level), land);
    var light = through * (1.0 - fresnel) * (1.0 - fresnel) + mirrored * fresnel;
    // The spot a light makes, no smaller than a pixel or so.
    let spot = clamp(1.6 / max(pixels, 1.0), 0.17, 1.0);
    for (var i = -1; i < 4; i = i + 1) {
        var way = pp.sun_direction;
        var lux = vec3<f32>(0.0);
        if i < 0 {
            lux = pp.sun_light * sun_through();
        } else if pp.flash_pos[i].w > 0.5 {
            // (The drop is a few metres off at most where it is more than a dot, and a lamp's distance is met in its lux.)
            way = pp.flash_pos[i].xyz - pp.camera_pos - toward * 2.5;
            lux = pp.flash_color[i].rgb / (dot(way, way) + 0.5);
        }
        if max(lux.r, max(lux.g, lux.b)) <= 0.0 {
            continue;
        }
        way = normalize(way);
        let cos_away = clamp(dot(way, toward), -1.0, 1.0);
        // Where its image stands: through the drop while the drop can bend it so far, else in its face like a mirror.
        let bent = 1.0 - pow(max(1.0 - acos(cos_away) / 1.44, 0.0), 3.2);
        let faced = normalize(way - toward);
        let sideways = vec2<f32>(dot(way, aside), dot(way, up));
        let across = sideways / max(length(sideways), 1e-4);
        let at = select(across * length(faced - toward * dot(faced, toward)), -across * bent, cos_away > 0.13);
        let off = p - at * (1.0 - 0.5 * spot);
        light += lux * hg(cos_away, 0.75) * exp(-dot(off, off) / (spot * spot)) / (spot * spot);
    }
    // Its middle shows what stands behind it all but unbent: let the picture itself through there.
    // And at the very rim, where a face mirrors only what stands just beside it.
    // Clear, with one bright edge: it hides what is behind it where it holds the sky, half as much where it holds land.
    let sky_in_it = mix(0.5, 1.0, smoothstep(0.08, 0.45, bent_way.y));
    return vec4<f32>(light, mix(0.1, 1.0, smoothstep(0.2, 0.85, r)) * sky_in_it * (1.0 - 0.8 * smoothstep(0.93, 1.0, r)));
}

/// The share of the sun the clouds let through where the eye is.
fn sun_through() -> f32 {
    if cloud_shadow_params.w <= 0.0 {
        return 1.0;
    }
    let uv = (pp.camera_pos.xz - cloud_shadow_params.xy) / max(cloud_shadow_params.z, 1.0) * 0.5 + 0.5;
    return textureSampleLevel(cloud_shadow_tex, env_sampler, uv, 0.0).r;
}

@fragment
fn fs_main(in: VOut) -> FOut {
    // A capsule: round across its width and at both ends, densest down the middle (the quad's hard ends drew snow
    // as small white rectangles; sunscar-particles, 27 Nov). A flake is softer still: a round fleck with no edge.
    let cap = max(abs(in.along) - in.middle, 0.0) / max(1.0 - in.middle, 1e-4);
    let r2 = in.across * in.across + cap * cap;
    var body = max(1.0 - r2, 0.0);
    if in.flake > 0.5 {
        body = body * body;
    }
    // A sprite, where the game gave some: the shape across and along the quad, its brightness the cover (a streak's
    // beads and thinning, a flake's lobes). Sampled before any branch on the drop, as derivatives need.
    let uv = vec2<f32>(in.across * in.sprite.y * 0.5 + 0.5, 0.5 - in.along * 0.5);
    let shape = textureSample(sprites, sprite_sampler, uv, i32(in.sprite.x)).a;
    body = select(body, shape, pp.extra.y > 0.5);
    var out: FOut;
    if in.still.x < 0.0 {
        // A splinter: a long four-cornered shard, clear in its face and pale along its broken edge.
        let peak = 0.2 + 0.6 * fract(in.toward.x * 91.7);
        let t = in.along * 0.5 + 0.5;
        let half_wide = max(select((1.0 - t) / (1.0 - peak), t / peak, t < peak), 0.0);
        let soft = clamp(2.0 / max(in.still.y, 1.0), 0.05, 1.0);
        let inside = smoothstep(0.0, soft, half_wide - abs(in.across) + 0.5 * soft);
        let edge = inside * (1.0 - smoothstep(0.0, max(0.16, soft), half_wide - abs(in.across)));
        let hides = min(in.cover * inside + 0.30 * edge * min(in.cover * 4.0, 1.0), 1.0);
        // `aside` carries the flash: light it throws, over whatever shows through it.
        out.colour = vec4<f32>(in.radiance * hides + in.aside * inside, hides);
        out.reactive = vec4<f32>(clamp(hides * 4.0 + dot(in.aside, vec3<f32>(0.001)), 0.0, 1.0), 0.0, 0.0, 1.0);
        if inside <= 0.0 {
            discard;
        }
        return out;
    }
    if in.still.x > 2.5 {
        // A thread of water: thick at its foot, waisted, and from about its middle up a string of beads, as any thin jet
        // breaks (Plateau). Clear in its middle; the sky stands bright along one side of it and thin along the other.
        let foot = in.along * 0.5 + 0.5;
        let metres = foot * in.aside.x;
        let seed = fract(in.aside.z);
        let breaks = 0.25 + 0.5 * seed;
        let step_m = in.aside.y * 6.5;
        // (No two gaps alike: evenly set they were a dotted line. One in five is missing, and a few hang aside.)
        let at = (metres + pp.time * 5.0) / step_m + in.aside.z * 40.0;
        let own = hash3(u32(floor(at)) + 7919u * u32(in.aside.z * 40.0));
        let clear_beads = smoothstep(2.0, 5.0, in.middle);
        let fat = select(mix(0.35, 1.15, own.x), 0.0, own.y < 0.2);
        let from_bead = (fract(at) - mix(0.3, 0.7, own.z)) * step_m / max(1.15 * in.aside.y * fat, 1e-5);
        let whole = mix(0.42, 0.8, foot) * (0.84 + 0.16 * sin(metres / step_m * 6.2832 + in.aside.z)) + 0.2 * smoothstep(0.9, 1.0, foot);
        let bead = sqrt(max(1.0 - from_bead * from_bead, 0.0)) * min(fat, 1.0);
        // (The quad is two and a half times as wide as the thread: its last hand's breadth spreads on the water.)
        let half_wide = mix(mix(0.5, bead, clear_beads), whole, smoothstep(breaks - 0.12, breaks + 0.12, foot))
            * select(mix(1.0, 0.4, smoothstep(0.0, 0.35, in.aside.x - metres)), 0.4 * smoothstep(0.0, 1.5, in.aside.x - metres), in.still.x > 3.5);
        let across = in.across + (own.y - 0.5) * 0.7 * (1.0 - smoothstep(breaks - 0.12, breaks + 0.12, foot)) * (1.0 - min(fat, 1.0));
        let x = across / max(half_wide, 1e-3);
        let soft = clamp(2.0 / max(in.still.y, 1.0), 0.05, 1.0);
        // Higher up it is drops, then mist, then cloud.
        // (And its foot runs out into the water: cut straight across it was a peg.)
        let there = in.cover * smoothstep(0.0, soft, half_wide - abs(across) + 0.5 * soft * half_wide) * smoothstep(0.0, 0.5, foot)
            * smoothstep(0.0, 0.05, in.aside.x - metres);
        if there <= 0.002 {
            discard;
        }
        // Near the eye it is clear water: what stands behind it shows through all but its rim (white all across, it was a cord).
        let close = smoothstep(6.0, 18.0, in.still.y);
        let edge = smoothstep(mix(0.25, 0.62, close), mix(0.95, 1.0, close), abs(x));
        let sideways = normalize(cross(vec3<f32>(0.0, -1.0, 0.0), in.toward) + vec3<f32>(1e-5, 0.0, 0.0));
        let n = sideways * clamp(x, -1.0, 1.0) - in.toward * sqrt(max(1.0 - x * x, 0.0));
        let toward_sun = normalize(normalize(pp.sun_direction) - in.toward);
        // (Its skin ripples, so the sun's image is drawn out along it and breaks up.)
        let near = max(dot(normalize(n.xz + vec2<f32>(1e-5, 0.0)), normalize(toward_sun.xz + vec2<f32>(1e-5, 0.0))), 0.0);
        let sparks = pow(near, 60.0) * (0.35 + 0.65 * sin(metres * 71.0 + in.aside.z * 9.0) * sin(metres * 23.0));
        let light = in.radiance * mix(0.55, 1.35, smoothstep(-0.6, 0.9, x)) + pp.sun_light * sun_through() * max(sparks, 0.0) * 0.6;
        let hides = there * max(mix(mix(0.22, 0.09, close), mix(0.9, 0.62, close), edge), min(1.6 / max(in.still.y, 1.0), 0.9));
        out.colour = vec4<f32>(light * hides, hides);
        out.reactive = vec4<f32>(clamp(hides * 4.0, 0.0, 1.0), 0.0, 0.0, 1.0);
        return out;
    }
    if in.still.x > 1.5 {
        // A scrap's torn edge: a round thing pulled out of round by three waves of its own.
        let p = vec2<f32>(in.across, in.along);
        let a = atan2(p.y, p.x);
        let torn = 0.70 + 0.16 * sin(2.0 * a + in.aside.x) + 0.10 * sin(5.0 * a + in.aside.y) + 0.06 * sin(11.0 * a + in.aside.z);
        // (Soft: it turns while the shutter is open, and near the eye it is out of focus.)
        let soft = clamp(2.2 / max(in.still.y, 1.0), 0.38, 0.8);
        let there = min(in.cover, 1.0) * (1.0 - smoothstep(torn - 0.5 * soft, torn + 0.5 * soft, length(p)));
        if there <= 0.0 {
            discard;
        }
        out.colour = vec4<f32>(in.radiance * there, there);
        out.reactive = vec4<f32>(clamp(there * 4.0, 0.0, 1.0), 0.0, 0.0, 1.0);
        return out;
    }
    var radiance = in.radiance;
    // The shape after the clamp: a far drop that stands for many covers fully, and its edge must still fall away.
    var cover = min(in.cover * 1.5, 1.0) * body;
    if in.still.x > 0.0 {
        // Narrower at its head, as a drop about to fall is.
        let p = vec2<f32>(in.across * (1.0 + 0.16 * max(-in.along, 0.0)), -in.along);
        let lens = held_drop(p, in.toward, in.aside, in.still.y);
        let rim = 1.0 - smoothstep(max(1.0 - 2.5 / max(in.still.y, 1.0), 0.0), 1.0, length(p));
        radiance = mix(radiance, lens.rgb * pp.tint, in.still.x);
        cover = mix(cover, in.cover * lens.a * rim, in.still.x);
    }
    if cover <= 0.0 {
        discard;
    }
    out.colour = vec4<f32>(radiance * cover, cover);
    out.reactive = vec4<f32>(clamp(cover * 4.0, 0.0, 1.0), 0.0, 0.0, 1.0);
    return out;
}

// ---- Under cover, and the splashes (sunscar-particles, 26 Nov 2026) ----

/// Where a camera-relative point falls in the depth picture: pixel, and its own depth (reversed: 1 near, 0 far). w < 0
/// when it is off the picture or behind the eye.
fn to_screen(p: vec3<f32>) -> vec4<f32> {
    let c = pp.view_proj * vec4<f32>(p, 1.0);
    if c.w <= 1e-4 {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let ndc = c.xyz / c.w;
    if abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let dims = vec2<f32>(textureDimensions(scene_depth));
    return vec4<f32>((ndc.x * 0.5 + 0.5) * dims.x, (0.5 - ndc.y * 0.5) * dims.y, ndc.z, 1.0);
}

/// How high over the sea what the picture shows at a camera-relative point stands, metres; 0 off the picture, and where what
/// is seen there is something else, nearer or further (a reed, the far shore).
fn seen_height(p: vec3<f32>) -> f32 {
    let q = to_screen(p);
    if q.w < 0.0 {
        return 0.0;
    }
    let dims = vec2<f32>(textureDimensions(scene_depth));
    let d = textureLoad(scene_depth, clamp(vec2<i32>(q.xy), vec2<i32>(0), vec2<i32>(dims) - 1), 0);
    if d <= 0.0 || abs(d / q.z - 1.0) > 0.12 {
        return 0.0;
    }
    let hp = pp.inverse_view_proj * vec4<f32>(q.x / dims.x * 2.0 - 1.0, 1.0 - q.y / dims.y * 2.0, d, 1.0);
    return hp.y / hp.w + pp.camera_pos.y;
}

/// 1 if nothing the picture shows lies over a point (camera-relative), 0 if a roof or a canopy does: steps up from it
/// and asks whether the scene stands in front of a step, near it. Off the picture it is open, unless the eye itself
/// is under a roof. (A screen-space guess: a post in front of a step can hide a drop that should fall.)
fn open_above(p: vec3<f32>) -> f32 {
    let steps = array<f32, 5>(0.5, 1.2, 2.5, 5.0, 10.0);
    let dims = vec2<i32>(textureDimensions(scene_depth));
    for (var i = 0; i < 5; i = i + 1) {
        let q = to_screen(p + vec3<f32>(0.0, steps[i], 0.0));
        if q.w < 0.0 {
            if pp.extra.x > 0.5 {
                return 0.0;
            }
            continue;
        }
        let pix = clamp(vec2<i32>(q.xy), vec2<i32>(0), dims - vec2<i32>(1));
        let d = textureLoad(scene_depth, pix, 0);
        // Reversed depth is 1 / distance: the scene in front of the step, by more than 2% and less than four times.
        if d > q.z * 1.02 && d < q.z * 4.0 {
            return 0.0;
        }
    }
    return 1.0;
}

@vertex
fn vs_splash(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((vertex << 1u) & 2u), f32(vertex & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn cell_hash(c: vec2<i32>, lane: u32, slot: u32) -> vec3<f32> {
    return hash3(pcg((bitcast<u32>(c.x) * 73856093u) ^ (bitcast<u32>(c.y) * 19349663u) ^ (lane * 83492791u)) ^ (slot * 2654435761u));
}

/// Rain splashing on what is open to the sky: on every surface that faces up within 25 m, a grid of 11 cm cells, each
/// with two splashes in turn at its own moments (as often as the rain lands on it). A splash is a bright dot that
/// opens into a ring in a tenth of a second, lit by the sky as the drops are. Where a splash is smaller than a pixel it
/// is folded into the pixel's share, so far ground fizzes faintly rather than sparkles.
@fragment
fn fs_splash(@builtin(position) frag: vec4<f32>) -> FOut {
    let pix = vec2<i32>(frag.xy);
    let d = textureLoad(scene_depth, pix, 0);
    let dims = vec2<f32>(textureDimensions(scene_depth));
    let ndc = vec2<f32>(frag.x / dims.x * 2.0 - 1.0, 1.0 - frag.y / dims.y * 2.0);
    let hp = pp.inverse_view_proj * vec4<f32>(ndc, max(d, 1e-7), 1.0);
    let p = hp.xyz / hp.w;
    // Derivatives first, while every pixel still runs.
    var n = cross(dpdy(p), dpdx(p));
    var out: FOut;
    out.colour = vec4<f32>(0.0);
    out.reactive = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let dist = length(p);
    let nl = length(n);
    if d <= 0.0 || dist > 25.0 || nl < 1e-9 {
        return out;
    }
    n = n / nl;
    if dot(n, p) > 0.0 {
        n = -n;
    }
    let up = n.y;
    if up < 0.7 {
        return out;
    }
    let open = open_above(p);
    if open <= 0.0 {
        return out;
    }

    let cell = 0.11;
    let life = 0.11;
    let world = (p.xz + pp.camera_pos.xz) / cell;
    let c = vec2<i32>(floor(world));
    let f = world - floor(world);
    // How often one lane of a cell splashes: half of what lands on a cell, never so often that two overlap.
    let period = max(life * 1.3, 2.0 / max(pp.folds.w * cell * cell, 1e-3));
    // A pixel's footprint on the ground, metres.
    let foot = max(pp.pixel_angle * dist / max(up, 0.2), 0.002);
    var light = 0.0;
    for (var lane = 0u; lane < 2u; lane = lane + 1u) {
        let r = cell_hash(c, lane, 0u);
        let tt = pp.time / period + r.x;
        let slot = u32(floor(tt));
        let tau = fract(tt) * period;
        if tau < life {
            let q = cell_hash(c, lane, slot + 1u);
            let centre = 0.25 + 0.5 * q.xy;
            let at = (f - centre) * cell;
            let age = tau / life;
            let radius = 0.02 * mix(0.5, 1.4, q.z) * sqrt(age);
            let w = max(foot, 0.003);
            let rr = length(at);
            let ring = 1.0 - smoothstep(0.0, w, abs(rr - radius));
            let dot_ = (1.0 - smoothstep(0.0, radius * 0.4 + w, rr)) * (1.0 - age);
            // Smaller than a pixel: the mark's area over the pixel's.
            let thin = min(1.0, 0.004 / w);
            // Mostly the bright crown at the start, a faint ring after: a still catches a fleck, not a doily.
            light += (0.25 * ring + dot_) * (1.0 - age) * thin * mix(0.3, 1.0, q.y);
        }
    }
    let near = 1.0 - smoothstep(14.0, 25.0, dist);
    let cover = clamp(0.5 * light * pp.layers.w * near * open * smoothstep(0.7, 0.85, up), 0.0, 1.0);
    if cover <= 0.0 {
        return out;
    }
    let sky = textureSampleLevel(env_cube, env_sampler, vec3<f32>(0.0, 1.0, 0.0), 6.0).rgb;
    let radiance = 0.9 * sky * pp.tint;
    out.colour = vec4<f32>(radiance * cover, cover * 0.25);
    out.reactive = vec4<f32>(clamp(cover * 4.0, 0.0, 1.0), 0.0, 0.0, 1.0);
    return out;
}
