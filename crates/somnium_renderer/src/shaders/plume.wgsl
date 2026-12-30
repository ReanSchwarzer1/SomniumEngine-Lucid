// Smoke as one body (Sunscar, lane engine, 26 Dec 2026; rule B12: "smoke in general and fire needs to be fixed").
// Puffs drawn as discs read as a string of beads, a comb, or a solid white bar, whatever their number. Here a fire's
// smoke is a ribbon along the path the smoke takes, turned to the eye, and its density is one field over that ribbon: it
// widens by what it draws in, thins as the same smoke fills more air, is torn by eddies as large as it is wide that ride
// with it, and has no edge, no gap and no repeat. Every number is a function of the smoke's age, so it needs no state.
struct Plume {
    origin: vec3<f32>,
    born: f32,        // half its width at birth, m
    wind: vec2<f32>,  // the wind it ends up riding, m/s
    rise: f32,        // its speed at birth, m/s
    life: f32,        // s until nothing is left to see
    clock: f32,
    seed: f32,
    ceiling: f32,     // how far over its birth something stops it, m (1e6: open sky)
}
struct PlumePoint { at: vec3<f32>, wide: f32, along: vec3<f32>, speed: f32, path: f32 }

fn plume_hash(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.xyx) * .1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
fn plume_noise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * f * (f * (f * 6. - 15.) + 10.);
    return mix(mix(plume_hash(i), plume_hash(i + vec2(1., 0.)), u.x),
        mix(plume_hash(i + vec2(0., 1.)), plume_hash(i + vec2(1., 1.)), u.x), u.y);
}

// Slopes at the lattice's points, not heights, whose cells showed as squares in thin smoke and mist. About -0.7 to 0.7.
fn slope_noise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * f * (f * (f * 6. - 15.) + 10.);
    var d: array<f32, 4>;
    for (var k = 0u; k < 4u; k++) {
        let c = vec2(f32(k & 1u), f32(k >> 1u)); let a = 6.2831853 * plume_hash(i + c);
        d[k] = dot(vec2(cos(a), sin(a)), f - c);
    }
    return mix(mix(d[0], d[1], u.x), mix(d[2], d[3], u.x), u.y);
}

// Where the smoke of age `a` is. It leaves at `rise`, slows as it draws in still air, and takes up the wind within a
// second; each breath of it left a little to one side of the last and keeps going there, so the column winds.
fn plume_way(p: Plume, a: f32) -> PlumePoint {
    let slow = 2.5;
    var up = p.rise * slow * log(1. + a / slow);
    var climb = p.rise / (1. + a / slow);
    var thin = 1.;
    if p.ceiling < 1.0e5 {
        // Under a roof it gathers below it and spreads.
        let room = max(p.ceiling - .1, .05);
        let free = up;
        up = room * (1. - exp(-free / room));
        climb *= exp(-free / room);
        thin = 1. + .5 * (free - up) / room;
    }
    let ride = a - 1.2 * (1. - exp(-a / 1.2));
    let ridden = p.wind * ride;
    let speed = max(length(vec2(climb, length(p.wind) * (1. - exp(-a / 1.2)))), .12);
    let path = sqrt(up * up + dot(p.wind, p.wind) * ride * ride);
    var out: PlumePoint;
    out.wide = (p.born + .28 * path) * thin;
    out.along = normalize(vec3(p.wind.x * (1. - exp(-a / 1.2)), max(climb, .02), p.wind.y * (1. - exp(-a / 1.2))));
    out.at = p.origin + vec3(ridden.x, up, ridden.y);
    out.speed = speed;
    out.path = path;
    return out;
}

// With its winding, which goes across its way, never along it, and which `along` leaves out: else it folds over itself.
fn plume_point(p: Plume, a: f32) -> PlumePoint {
    var out = plume_way(p, a);
    let e = p.clock - a;
    let sway = (vec2(plume_noise(vec2(e * .55, p.seed * 91.)), plume_noise(vec2(e * .55, p.seed * 57. + 9.))) - .5)
        + .5 * (vec2(plume_noise(vec2(e * 1.4, p.seed * 23. + 3.)), plume_noise(vec2(e * 1.4, p.seed * 71. + 5.))) - .5);
    // Under a roof it has no room to wander.
    let room = clamp(p.ceiling / 6., .15, 1.);
    let wound = vec3(sway.x, 0., sway.y) * (.42 + .3 * length(p.wind)) * room * a / (1. + a * .4);
    out.at += wound - out.along * dot(wound, out.along);
    return out;
}

// A corner of the ribbon at `here`, `side` -1 or 1. `w`: how much longer the eye's way through it is than its width.
fn plume_corner(p: Plume, here: PlumePoint, side: f32, eye: vec3<f32>) -> vec4<f32> {
    let look = normalize(here.at - eye);
    let across = cross(look, here.along);
    let slant = length(across);
    let dir = across / max(slant, .05);
    return vec4(here.at + dir * side * here.wide * PLUME_REACH, 1. / max(slant, .35));
}
// The ribbon is this many times the smoke's own half width: its eddies throw some of it out past that.
const PLUME_REACH: f32 = 1.7;

// The eddies at (`t` across in half widths, `s` along in widths travelled), two sets, each carried with the smoke for a
// moment and changed for the other while it cannot be seen, so nothing slides, stretches or repeats. Wood smoke off a
// chimney boils in soft heaps, each made of smaller ones, with dark folds between (photographs in design/refs/fire/smoke);
// threads and sheets are a still room's, from a wick.
fn plume_eddies(t: f32, s: f32, turn: f32, clock: f32, seed: f32, fine: f32) -> f32 {
    var sum = 0.; var power = 0.;
    for (var k = 0; k < 2; k++) {
        let phase = clock / 1.6 + f32(k) * .5 + seed;
        let f = fract(phase);
        let weight = 1. - abs(2. * f - 1.);
        let salt = vec2(floor(phase) * 7.31 + f32(k) * 3.7, seed * 61. + floor(phase) * 3.17);
        var q = vec2(t, s - (f - .5) * 1.6 * turn) * vec2(.8, .8) + salt;
        q += (vec2(plume_noise(q * 1.3 + 5.2), plume_noise(q * 1.3 + 11.7)) - .5) * .45;
        // Heaps: noise folded at its middle, round above and creased below. Each size turned against the last, so the
        // lattice of none is seen.
        var n = 0.; var gain = .5; var size = 1.25;
        for (var o = 0; o < 5; o++) {
            let v = saturate(.5 + 1.15 * slope_noise(q * size + f32(o) * 9.7));
            let heap = 1. - sqrt((2. * v - 1.) * (2. * v - 1.) + .012) * 1.35;
            let keep = select(1., fine, o >= 3);
            n += gain * mix(.52, mix(v, 1. - heap, .55), keep);
            gain *= .56; size *= 2.03;
            q = vec2(q.x * .8 - q.y * .6, q.x * .6 + q.y * .8);
        }
        sum += (n / 1.07 - .5) * weight; power += weight * weight;
    }
    return sum / sqrt(max(power, 1.0e-4)) + .5;
}

// How dense it is, 0 to about 1.3, against its middle's mean. `t` across in half widths, `s` along in widths, `old` its
// age over its life, `turn` how many widths a second it travels.
fn plume_body(t: f32, s: f32, old: f32, turn: f32, clock: f32, seed: f32, fine: f32) -> f32 {
    // It leaves the flue whole and boils within a width or two.
    let torn = smoothstep(.1, 2.4, s);
    let n = plume_eddies(t, s, turn, clock, seed, fine);
    let round = exp(-1.15 * t * t);
    // The heaps stand out of its edge and the air bites in between them; older, it is all bites.
    let body = saturate((round * 1.2 + (n - .5) * mix(1.3, 1.9, saturate(s * .2)) - .1 - .2 * old) / 1.15);
    return mix(round, body * body * (.35 + 2.2 * n * n), torn) * (1. - smoothstep(1.2, PLUME_REACH, abs(t)));
}

// The optical depth through its middle at age `a`, for `strength` at birth: the same smoke in a wider, slower or faster
// column, given up to the air by the end of its life.
fn plume_depth(p: Plume, here: PlumePoint, a: f32, strength: f32) -> f32 {
    let puff = mix(.45 + 1.1 * plume_noise(vec2((p.clock - a) * 1.1, p.seed * 37.)), 1., smoothstep(0., .6, a / p.life));
    let left = clamp(1. - a / p.life, 0., 1.);
    // Under a roof it is gone into the room's air before it is all width and no way: there the ribbon's lengths lie on one
    // another, and it broke into a fan of straight streaks.
    let free = p.rise * 2.5 * log(1. + a / 2.5) / max(p.ceiling - .1, .05);
    return (1. - smoothstep(.5, 1.6, free)) * strength * puff * (p.born * p.rise) / max(here.wide * here.speed, 1.0e-4) * left * sqrt(left) * smoothstep(0., .8, a);
}

// What the eye meets there: (coverage, the sun scattered to it a lux, the share of the sky's light it shows).
fn plume_light(p: Plume, here: PlumePoint, t: f32, a: f32, world: vec3<f32>, slant: f32, strength: f32, eye: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let turn = here.speed / here.wide;
    // Widths travelled: a step along the path counts for less as the smoke is wider.
    let s = log(1. + .28 * here.path / p.born) / .28;
    let look = world - eye;
    // The finest eddies go before they are smaller than a pixel.
    let fine = clamp(here.wide / max(length(look) * .012, 1.0e-4), 0., 1.);
    let old = a / p.life;
    let depth = plume_depth(p, here, a, strength) * slant;
    let body = plume_body(t, s, old, turn, p.clock, p.seed, fine);
    let cover = 1. - exp(-depth * body);
    // Its own shade: how much smoke lies between here and the sun, read once, half a width that way.
    let along = here.along;
    let v = normalize(look);
    let side = normalize(cross(v, along) + vec3(1.0e-5, 0., 0.));
    let to_sun = vec2(dot(sun_dir, side), dot(sun_dir, along));
    let shade = plume_body(t + to_sun.x * .55, s + to_sun.y * .55, old, turn, p.clock, p.seed, 0.);
    let lit = exp(-1.6 * depth * shade);
    let g = .55; let c = dot(v, sun_dir);
    let d = 1. + g * g - 2. * g * c;
    let phase = mix((1. - g * g) / (12.566371 * d * sqrt(d)), .0795775, .35);
    // Scattered more than once, thick smoke is lit through; and its heart sees less of the sky than its skin.
    return vec3(cover, phase * mix(lit, 1., .18), mix(1., .62, clamp(depth * body, 0., 1.)));
}
