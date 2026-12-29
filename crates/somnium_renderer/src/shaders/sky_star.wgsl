// The broken star (Sunscar, 25-26 Dec 2026; `sun_wreck` form 4; the developer's picture notes/refs/SUN_developer_2026-12-25.jpg,
// and their word on the draft before this one: "looks fake"). It must pass for a photograph of a real star that broke:
//   - its colour is its heat: brightness climbs steeply with it (red gas is a fiftieth of the white face), so most of the
//     body is too bright to show much, and what is torn open shows as cooler, darker fire;
//   - no drawn line: the face is mottled at every size as the sun's is, dimmer and redder to the limb;
//   - the bite breaks its outline, matter streams from it to the piece that was torn out;
//   - rocks and dust go round it on a leaning ring: before the body they stand dark, beside it only their lit side shows.
//     The day's air lies before all of it, so nothing there is darker than the sky (`fs_main` adds, and hides only by night).
//
// Units: the body's radius is 1. x right, y up on the sky, z away from the eye; the view rays are parallel (it is far).
// Light is relative: 1 is the middle of its face. Nothing here lights the land.

struct Star {
    light: vec3<f32>,
    cover: f32,      // how much of what lies behind it is hidden
}

fn star_hash(i: u32) -> f32 {
    var v = i * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return f32(((v >> 22u) ^ v) >> 8u) / 16777216.0;
}

fn star_cell_hash(c: vec3<i32>, salt: u32) -> u32 {
    let k = vec3<u32>(c);
    var h = k.x * 1664525u + k.y * 22695477u + k.z * 1103515245u + salt * 2654435761u;
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return h ^ (h >> 16u);
}

fn star_noise(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var s = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let o = vec3<i32>(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
        let w = mix(1.0 - u, u, vec3<f32>(o));
        s += w.x * w.y * w.z * f32(star_cell_hash(i + o, 7u) >> 8u) / 16777216.0;
    }
    return s * 2.0 - 1.0;
}

const STAR_ROT: mat3x3<f32> = mat3x3<f32>(vec3<f32>(0.0, 0.80, 0.60), vec3<f32>(-0.80, 0.36, -0.48), vec3<f32>(-0.60, -0.48, 0.64));

/// Octaves of noise, each turned, so no axis shows. About -0.7..0.7.
fn star_fbm(at: vec3<f32>, octaves: i32) -> f32 {
    var p = at;
    var a = 0.55;
    var s = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        s += a * star_noise(p);
        p = STAR_ROT * p * 2.07 + 3.7;
        a *= 0.52;
    }
    return s;
}

/// The same with sharp crests, 0..1: threads and torn edges.
fn star_ridge(at: vec3<f32>, octaves: i32) -> f32 {
    var p = at;
    var a = 0.55;
    var s = 0.0;
    var keep = 1.0;
    for (var i = 0; i < octaves; i = i + 1) {
        let v = 1.0 - abs(star_noise(p));
        let c = v * v;
        s += a * c * keep;
        keep = saturate(c * 1.6);
        p = STAR_ROT * p * 2.11 + 5.3;
        a *= 0.5;
    }
    return s;
}

/// The light of glowing matter by its heat: 1 the white of its face, 0.5 orange fire, 0.1 a last dull red.
fn star_glow(h: f32) -> vec3<f32> {
    let x = clamp(h, -0.3, 1.5);
    var c = mix(vec3<f32>(1.0, 0.045, 0.002), vec3<f32>(1.0, 0.20, 0.018), smoothstep(0.0, 0.35, x));
    c = mix(c, vec3<f32>(1.0, 0.45, 0.12), smoothstep(0.30, 0.62, x));
    c = mix(c, vec3<f32>(1.0, 0.72, 0.42), smoothstep(0.58, 0.86, x));
    c = mix(c, vec3<f32>(1.0, 0.88, 0.70), smoothstep(0.82, 1.08, x));
    c = mix(c, vec3<f32>(1.0, 0.97, 0.92), smoothstep(1.05, 1.4, x));
    return c * exp2((x - 1.0) * 5.6);
}

fn star_turn(yaw: f32, pitch: f32, roll: f32) -> mat3x3<f32> {
    let cy = cos(yaw); let sy = sin(yaw);
    let cp = cos(pitch); let sp = sin(pitch);
    let cr = cos(roll); let sr = sin(roll);
    return mat3x3<f32>(vec3<f32>(cy, 0.0, -sy), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(sy, 0.0, cy))
        * mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, cp, sp), vec3<f32>(0.0, -sp, cp))
        * mat3x3<f32>(vec3<f32>(cr, sr, 0.0), vec3<f32>(-sr, cr, 0.0), vec3<f32>(0.0, 0.0, 1.0));
}

const ROCK_SEED: u32 = 7300u;
const STAR_PIECE: vec2<f32> = vec2<f32>(1.46, -0.66);          // the torn piece's place
const STAR_PIECE_HUE: vec3<f32> = vec3<f32>(1.20, 0.49, 0.35);
const STAR_OPEN: vec3<f32> = vec3<f32>(0.36, 0.02, -0.933);    // the wound toward the eye
const STAR_TORN: vec3<f32> = vec3<f32>(0.885, -0.36, -0.295);  // the bite out of its side, where the piece came from
const STAR_ALONG: vec2<f32> = vec2<f32>(0.941, 0.338);         // the ring's long axis on the sky
const STAR_ASIDE: vec2<f32> = vec2<f32>(-0.338, 0.941);
const STAR_LEAN: f32 = 0.17;                                   // the ring's short axis over its long one

/// How the body stands at `t` minutes.
fn star_pose(t: f32) -> mat3x3<f32> {
    return star_turn(0.16 * sin(t / 9.0 + 0.4), 0.11 * sin(t / 13.0 + 1.0), 0.13 * sin(t / 21.0));
}

/// How far into the wound the direction `n` lies: over 0 inside it. Its edge is torn at every size.
fn star_wound(n: vec3<f32>) -> f32 {
    let rag = 0.26 * star_fbm(n * 2.1 + 2.0, 2) + 0.09 * (star_ridge(n * 4.3 + 9.0, 3) - 0.45) + 0.05 * star_fbm(n * 9.0, 3);
    let deep = max(dot(n, STAR_OPEN) - 0.80, dot(n, STAR_TORN) - 0.70);
    return deep + rag * (1.0 - 0.75 * smoothstep(0.02, 0.12, deep));     // no islands in its middle
}

/// The body's surface: its radius along `n`. Whole, 1; in the wound a deep torn hollow with broken shelves.
fn star_reach(n: vec3<f32>) -> f32 {
    let w = star_wound(n);
    if w <= 0.0 {
        return 1.0;
    }
    let shelf = star_ridge(n * 3.4 + 21.0, 5) - 0.42;
    return 1.0 - 0.10 * smoothstep(0.0, 0.11, w) - 0.56 * smoothstep(0.03, 0.34, w) + 0.26 * shelf * smoothstep(0.02, 0.16, w);
}

/// The heat of the whole face at `n`: mottled at every size, brighter fields and dark ones, a few fissures from the wound.
fn star_face(n: vec3<f32>, facing: f32, t: f32, w: f32) -> f32 {
    let flow = vec3<f32>(star_noise(n * 3.1 + vec3<f32>(0.0, t * 0.03, 0.0)), star_noise(n * 3.1 + 19.0), star_noise(n * 3.1 + vec3<f32>(37.0, 0.0, t * 0.03)));
    let q = n + 0.10 * flow;
    let broad = star_fbm(q * 1.7 + 8.0, 3);
    let mid = star_fbm(q * 6.5 + vec3<f32>(0.0, 0.0, t * 0.02), 4);
    let threads = star_ridge(q * 21.0 + 1.1 * mid + vec3<f32>(0.0, t * 0.03, 0.0), 3);
    let busy = smoothstep(0.12, 0.45, broad);
    var h = 0.95 + 0.24 * broad + 0.20 * mid + (0.10 + 0.16 * busy) * (threads - 0.45);
    // Cooler where matter was lost: it dims toward the wound, along dark rifts.
    let near = smoothstep(-0.42, 0.0, w);
    let split = abs(star_fbm(q * 2.7 + 31.0, 5));
    h -= 0.13 * near * smoothstep(0.26, 0.0, split);
    h -= 0.34 * smoothstep(-0.17, 0.0, w + 0.13 * broad + 0.10 * mid);
    // The limb: we look through higher, cooler gas.
    return h - 0.34 * pow(1.0 - facing, 1.8);
}

/// A rock at `q` from its middle (rock radii): a shard of broken faces. (its normal, 1), or 0 past its edge.
fn star_rock(at: vec2<f32>, seed: u32, spin: f32) -> vec4<f32> {
    let worn = vec3<f32>(at * 2.6, 9.0 * star_hash(seed + 3u));
    let q = at + 0.20 * vec2<f32>(star_fbm(worn, 3), star_fbm(worn + 11.0, 3));
    let m = star_turn(6.28 * star_hash(seed + 8u) + spin, 6.28 * star_hash(seed + 9u) + 0.6 * spin, 6.28 * star_hash(seed + 10u));
    let o = m * vec3<f32>(q, 0.0);
    let d = m * vec3<f32>(0.0, 0.0, 1.0);
    let squash = vec3<f32>(1.0, 0.50 + 0.40 * star_hash(seed + 1u), 0.42 + 0.35 * star_hash(seed + 2u));
    var enter = -1e9;
    var leave = 1e9;
    var n = vec3<f32>(0.0);
    for (var i = 0u; i < 13u; i = i + 1u) {
        let z = 1.0 - 2.0 * (f32(i) + 0.5) / 13.0;
        let a = f32(i) * 2.3999632 + 1.6 * star_hash(seed + 20u + i);
        let f = normalize(vec3<f32>(sqrt(1.0 - z * z) * vec2<f32>(cos(a), sin(a)), z + 0.7 * (star_hash(seed + 40u + i) - 0.5)) / squash);
        let off = (0.62 + 0.36 * star_hash(seed + 60u + i)) * length(f * squash);
        let nd = dot(f, d);
        let t = (off - dot(f, o)) / select(nd, 1e-5, abs(nd) < 1e-5);
        if nd < 0.0 {
            if t > enter { enter = t; n = f; }
        } else {
            leave = min(leave, t);
        }
    }
    if enter > leave { return vec4<f32>(0.0); }
    let p = o + d * enter;
    let bump = vec3<f32>(star_noise(p * 4.0 + 3.0), star_noise(p * 4.0 + 17.0), star_noise(p * 4.0 + 31.0));
    return vec4<f32>(transpose(m) * normalize(n + 0.55 * bump), 1.0);
}

/// How far a bolt's path strays from its line at `s` along it.
fn star_stray(s: f32, seed: f32) -> f32 {
    var y = 0.0;
    var a = 0.16;
    var f = 1.7;
    for (var k = 0; k < 6; k = k + 1) {
        let x = s * f + seed * (3.1 + f32(k) * 7.7);
        let i = floor(x);
        let h0 = star_cell_hash(vec3<i32>(i32(i), k, 3), 19u);
        let h1 = star_cell_hash(vec3<i32>(i32(i) + 1, k, 3), 19u);
        y += a * (mix(f32(h0 & 4095u), f32(h1 & 4095u), fract(x)) / 2047.5 - 1.0);
        a *= 0.55;
        f *= 2.15;
    }
    return y * smoothstep(0.0, 0.25, s);
}

fn star_bolt_line(p: vec2<f32>, from_p: vec2<f32>, dir: vec2<f32>, len: f32, seed: f32, px: f32) -> f32 {
    let q = p - from_p;
    let s = dot(q, dir);
    if s < 0.0 || s > len || abs(dot(q, vec2<f32>(-dir.y, dir.x))) > 0.55 {
        return 0.0;
    }
    let e = 0.02;
    let y = star_stray(s, seed);
    let slope = (star_stray(s + e, seed) - y) / e;
    let d = abs(dot(q, vec2<f32>(-dir.y, dir.x)) - y) / sqrt(1.0 + slope * slope);
    let fade = 1.0 - s / len;
    let w = 0.0022 * (0.25 + fade);
    let grown = max(w, 0.7 * px);
    return ((1.0 - smoothstep(0.35 * grown, grown + 0.4 * px, d)) * w / grown + 0.05 * exp(-d / 0.03)) * fade;
}

/// The bolts now alight at `p`: each comes over a second or two, stands some seconds and goes; none flickers.
fn star_bolts(p: vec2<f32>, seconds: f32, count: i32, px: f32) -> f32 {
    var sum = 0.0;
    for (var i = 0; i < count; i = i + 1) {
        let u = u32(i) * 31u;
        let period = 34.0 + 46.0 * star_hash(u + 900u);
        let clock = seconds / period + star_hash(u + 901u);
        let turn = u32(floor(clock)) & 1023u;
        let at = fract(clock) * period;
        let on = smoothstep(0.0, 1.6, at) * (1.0 - smoothstep(5.0, 9.0, at));
        if on <= 0.0 {
            continue;
        }
        let key = u + turn * 977u;
        let a = 6.2831853 * (f32(i) + 0.8 * star_hash(key + 1u)) / f32(count);
        let dir = vec2<f32>(cos(a), sin(a));
        let len = 0.7 + 1.5 * star_hash(key + 2u);
        let seed = 1.0 + 40.0 * star_hash(key + 3u);
        var b = star_bolt_line(p, dir * 0.97, dir, len, seed, px);
        for (var k = 0u; k < 3u; k = k + 1u) {
            let s = len * (0.18 + 0.24 * f32(k) + 0.15 * star_hash(key + 5u + k));
            let side = select(-1.0, 1.0, star_hash(key + 9u + k) > 0.5) * (0.45 + 0.4 * star_hash(key + 13u + k));
            let twig = vec2<f32>(dir.x * cos(side) - dir.y * sin(side), dir.x * sin(side) + dir.y * cos(side));
            let root = dir * (0.97 + s) + vec2<f32>(-dir.y, dir.x) * star_stray(s, seed);
            b = max(b, 0.6 * star_bolt_line(p, root, twig, (len - s) * 0.65, seed + 5.0 + f32(k), px));
        }
        sum += b * on;
    }
    return sum;
}

/// The torn piece's solid at `q` from its middle: under 0 inside. A slab of the star's own round face, broken off rough.
fn star_torn(q: vec3<f32>) -> f32 {
    let out = vec3<f32>(0.80, -0.45, 0.10);        // where its round face looks
    let n = out / length(out);
    let ball = length(q + n * 0.62) - 1.0 - 0.012 * star_noise(q * 9.0);
    let f = q - n * dot(q, n);
    let broken = 0.05 - dot(q, n) - 0.17 * star_fbm(f * 2.3 + 4.0, 3) + 0.13 * (star_ridge(q * 5.2 + 7.0, 4) - 0.42) - 0.35 * dot(f, f);
    let side = length(f * vec3<f32>(1.0, 0.82, 1.0)) - 0.52 + 0.30 * star_fbm(q * 3.1 + 14.0, 3);
    return max(max(ball, broken), side);
}

/// The slow part: one view ray at `p` (body radii from its middle) to the body and the torn piece. `t` minutes.
fn star_ray(p: vec2<f32>, t: f32) -> Star {
    var light = vec3<f32>(0.0);
    var cover = 0.0;
    var depth = 1e6;
    // It rocks a little and never turns its wound away.
    let m = star_pose(t);
    let inv = transpose(m);
    let d = inv * vec3<f32>(0.0, 0.0, 1.0);
    let heart = STAR_OPEN * 0.16 + STAR_TORN * 0.10;
    let r2 = dot(p, p);

    if r2 < 1.0 {
        let o = inv * vec3<f32>(p, 0.0);
        let half = sqrt(1.0 - r2);
        let step_t = 2.0 * half / 44.0;
        var hit = -1e9;
        for (var i = 0; i <= 44; i = i + 1) {
            let s = -half + step_t * f32(i) + 1e-4;
            let q = o + d * s;
            let l = length(q);
            if l <= star_reach(q / max(l, 1e-4)) + 1e-4 {
                var lo = s - step_t;
                var hi = s;
                if i > 0 {
                    for (var k = 0; k < 6; k = k + 1) {
                        let mid = 0.5 * (lo + hi);
                        let qm = o + d * mid;
                        let lm = length(qm);
                        if lm <= star_reach(qm / max(lm, 1e-4)) { hi = mid; } else { lo = mid; }
                    }
                }
                hit = hi;
                break;
            }
        }
        if hit > -1e8 {
            let q = o + d * hit;
            let r = length(q);
            let n = q / r;
            let w = star_wound(n);
            if w <= 0.0 {
                light = star_glow(star_face(n, max(-dot(n, d), 0.0), t, w));
            } else {
                // Inside: rough cooling matter round the heart. The hollows glow, the crests are crusted over.
                let e = 0.018;
                let tx = normalize(cross(n, vec3<f32>(0.31, 0.88, 0.36)));
                let ty = cross(n, tx);
                let r0 = star_reach(n);
                let nb = normalize(n * r0 * e - tx * (star_reach(normalize(n + tx * e)) - r0) - ty * (star_reach(normalize(n + ty * e)) - r0));
                let to_heart = heart - q;
                let dh = length(to_heart);
                let warm = exp(-dh * dh * 2.3);
                let crust = star_fbm(q * 7.0 + 3.0, 5);
                let veins = mix(star_ridge(q * 5.0 + 0.4 * crust + vec3<f32>(0.0, t * 0.02, 0.0), 5), 0.45 + 0.55 * star_fbm(q * 6.0 + 17.0, 4), 0.55);
                var h = 0.36 + 0.52 * warm + 0.66 * (veins - 0.45) + 0.30 * crust;
                h += 0.40 * (1.0 - smoothstep(0.0, 0.13, w)) * (0.4 + 0.8 * veins);     // the fresh edge
                light = star_glow(h);
                // And by the heart's light on its broken faces.
                light += vec3<f32>(0.62, 0.30, 0.12) * max(dot(nb, to_heart / dh), 0.0) * 0.050 / (0.05 + dh * dh) * (0.75 + 0.6 * crust);
            }
            cover = 1.0;
            depth = hit;
        }
    }

    // The torn piece, before the ring's far side.
    let piece_at = vec3<f32>(STAR_PIECE + 0.02 * vec2<f32>(sin(t / 6.0), sin(t / 8.0 + 2.0)), 0.05);
    let pp = p - piece_at.xy;
    if dot(pp, pp) < 0.62 {
        let mt = star_turn(-0.50 + 0.10 * sin(t / 7.0 + 2.0), 0.16 + 0.08 * sin(t / 10.0), 0.12 * sin(t / 15.0 + 1.0));
        let it = transpose(mt);
        let o = it * vec3<f32>(pp, 0.0);
        let dd = it * vec3<f32>(0.0, 0.0, 1.0);
        let half_p = sqrt(0.62 - dot(pp, pp));
        let sp = 2.0 * half_p / 40.0;
        var at = -1e9;
        for (var i = 0; i <= 40; i = i + 1) {
            let s = -half_p + sp * f32(i);
            if star_torn(o + dd * s) < 0.0 {
                var lo = s - sp;
                var hi = s;
                for (var k = 0; k < 6; k = k + 1) {
                    let mid = 0.5 * (lo + hi);
                    if star_torn(o + dd * mid) < 0.0 { hi = mid; } else { lo = mid; }
                }
                at = hi;
                break;
            }
        }
        if at > -1e8 && at + piece_at.z < depth {
            let q = o + dd * at;
            let e = 0.012;
            let g = star_torn(q);
            let n = normalize(vec3<f32>(star_torn(q + vec3<f32>(e, 0.0, 0.0)), star_torn(q + vec3<f32>(0.0, e, 0.0)), star_torn(q + vec3<f32>(0.0, 0.0, e))) - g + 1e-6);
            let axis = normalize(vec3<f32>(0.80, -0.45, 0.10));
            let skin = length(q + axis * 0.62);
            let round_n = (q + axis * 0.62) / skin;
            let face = smoothstep(0.970, 0.984, skin);
            let to_heart = m * heart - (mt * q + piece_at);
            let dh = length(to_heart);
            let lit = max(dot(mt * n, to_heart / dh), 0.0);
            let crust = star_fbm(q * 7.0 + 3.0, 5);
            let veins = star_ridge(q * 5.0 + 0.4 * crust, 5);
            // It still burns, in a redder light than the body: rose gold over amber.
            let run = star_fbm(vec3<f32>(q.xy * 3.0, q.z * 3.0 - t * 1.6), 3);
            let raw = 0.80 + 0.62 * (veins - 0.40) + 0.16 * crust + 0.30 * run + 0.30 * exp(-dot(q, q) * 6.0);
            let old = star_face(round_n, 0.45 + 0.55 * max(-dot(round_n, dd), 0.0), t, -0.40) + 0.03;
            light = STAR_PIECE_HUE * star_glow(mix(raw, old, face)) + vec3<f32>(0.55, 0.30, 0.15) * lit * 0.10 * (0.8 + 0.6 * crust);
            let thin = mix(1.0, smoothstep(0.0, 0.24, max(-dot(round_n, dd), 0.0)), face);
            light *= thin;
            cover = max(cover, thin);
            depth = at + piece_at.z;
        }
    }

    return Star(light, cover);
}

/// A rock's place on the ring at `sec`: (x, y on the sky, z, size). The near ones go round faster, as they must.
fn star_rock_at(i: u32, sec: f32, reach: f32) -> vec4<f32> {
    let u = ROCK_SEED + i * 101u;
    let far_out = 1.28 + (reach - 1.28) * pow(star_hash(u), 1.6);
    let ang = 6.2831853 * star_hash(u + 5u) + star_orbit(far_out) * sec;
    let y = sin(ang) * far_out;
    let off = (star_hash(u + 1u) + star_hash(u + 2u) - 1.0) * (0.06 + 0.13 * far_out);
    let size = min(0.016 * pow(max(star_hash(u + 4u), 0.004), -0.50), 0.085);
    return vec4<f32>(STAR_ALONG * cos(ang) * far_out + STAR_ASIDE * (y * STAR_LEAN + off), y * sqrt(1.0 - STAR_LEAN * STAR_LEAN), size);
}

/// Radians a second at `r` body radii: a round in a minute and a half at the inner edge.
fn star_orbit(r: f32) -> f32 {
    return 0.10 * pow(r, -1.5);
}

/// The ring's dust at the angle `ang`, `rr` from the middle, carried round. Two copies, each wound up for `turn` seconds and
/// let go while the other shows: so it flows for ever and is never wound to threads.
fn star_dust(ang: f32, rr: f32, sec: f32) -> f32 {
    let turn = 26.0;
    var sum = 0.0;
    for (var k = 0; k < 2; k = k + 1) {
        let c = sec / turn + 0.5 * f32(k);
        let a = ang - star_orbit(rr) * (fract(c) - 0.5) * turn - 0.045 * floor(c) * turn;
        let salt = 7.3 * f32(i32(floor(c)) & 63) + 31.0 * f32(k);
        let way = vec3<f32>(cos(a) * 2.6, sin(a) * 2.6, rr * 5.5 + salt);
        let clump = star_fbm(way, 4);
        let fine = star_ridge(way * vec3<f32>(2.6, 2.6, 2.2) + 0.5 * clump, 4);
        sum += saturate(0.36 + 1.25 * clump + 0.75 * (fine - 0.45)) * (1.0 - abs(2.0 * fract(c) - 1.0));
    }
    return sum;
}

/// Grains in the ring, each no smaller than a pixel and dimmed by as much as it is grown.
fn star_grains(p: vec2<f32>, ang: f32, rr: f32, sec: f32, band: f32, px: f32, salt: u32) -> f32 {
    let k = floor(rr / band);
    let mid = (k + 0.5) * band;
    let many = floor(6.2831853 * mid / (band * 1.6));
    let cell = 6.2831853 / many;
    let ride = star_orbit(mid) * sec;
    let c = floor((ang - ride) / cell);
    let h = star_cell_hash(vec3<i32>(i32(k), i32(c + 2.0 * many) % i32(many), 5), salt);
    let a = (c + 0.2 + 0.6 * f32(h & 1023u) / 1023.0) * cell + ride;
    let r = mid + (f32((h >> 10u) & 1023u) / 1023.0 - 0.5) * band * 0.8;
    let at = STAR_ALONG * cos(a) * r + STAR_ASIDE * (sin(a) * r * STAR_LEAN + (star_hash(h + 3u) - 0.5) * 0.10 * r);
    let size = 0.0015 + 0.0065 * pow(star_hash(h), 4.0);
    let grown = max(size, 0.8 * px);
    return (1.0 - smoothstep(0.5 * grown, 1.3 * grown, distance(p, at))) * min(size * size / (grown * grown) * 3.0, 1.0);
}

/// How the star rages, 0 a calm day's to 1 a storm's (the developer, 29 Dec 2026: every violent weather comes of it). Set by
/// the pass before `star_live`; at 0 not one line of the rage runs.
var<private> STAR_RAGE: f32 = 0.0;

/// Loops of burning gas that stand on the limb: each rises over some seconds, its fire runs along it from foot to foot, and
/// it tears open at the top and falls back. `p` body radii, `sec` seconds.
fn star_loops(p: vec2<f32>, sec: f32) -> vec3<f32> {
    let r = length(p);
    if r < 0.90 || r > 2.1 {
        return vec3<f32>(0.0);
    }
    let ang = atan2(p.y, p.x);
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < 7u; i = i + 1u) {
        let life = 17.0 + 12.0 * star_hash(9100u + i);
        let turn = sec / life + star_hash(9200u + i) * 9.0;
        let k = 9300u + i * 37u + u32(floor(turn)) * 131u;
        let age = fract(turn);
        // Spread round the limb, each somewhere in its own seventh.
        let at = (f32(i) + 0.15 + 0.7 * star_hash(k)) * 0.8976 - 3.14159;
        var off = ang - at;
        off = off - 6.2831853 * round(off / 6.2831853);
        let half_wide = mix(0.12, 0.42, star_hash(k + 1u) * star_hash(k + 1u));
        let tall = mix(0.16, 0.66, star_hash(k + 2u) * star_hash(k + 2u)) * smoothstep(0.0, 0.45, age) * (1.0 + 0.35 * age);
        let lean = (star_hash(k + 3u) - 0.5) * 0.7;
        let up = r - 0.965;
        let near = 1.0 - smoothstep(1.75, 2.08, r);
        if up < -0.06 || up > tall * 1.5 + 0.1 || abs(off) > half_wide * 2.6 + 0.2 {
            continue;
        }
        let bent = 0.11 * star_noise(vec3<f32>(p * 3.2 + f32(i) * 7.0, sec * 0.11));
        let q = vec2<f32>((off * r - lean * up + bent) / half_wide, (up + 0.5 * bent) / max(tall, 0.03));
        let e = length(q);
        // How far from the loop's line, body radii, and how far along it.
        let d = (e - 1.0) * min(half_wide, tall) * mix(1.0, 1.7, saturate(q.y));
        let along = atan2(q.y, q.x);
        // A band of fire, stretched along its run: broad tongues, never one drawn thread.
        let strand = saturate(0.55 + 0.95 * star_fbm(vec3<f32>(along * 1.5 - sec * 0.42, d * 6.5 + 3.0 * bent, f32(i) * 3.7 + sec * 0.05), 5));
        let thick = (0.045 + 0.075 * star_hash(k + 4u)) * (0.55 + 0.45 * smoothstep(0.1, 0.9, tall));
        let line = exp(-pow(abs(d) / thick, 1.3)) + 0.34 * exp(-abs(d) / (thick * 4.0));
        // Torn at the top as it dies.
        let whole = 1.0 - smoothstep(0.62, 1.0, age) * smoothstep(0.2, 0.9, q.y + 0.6 * (strand - 0.5));
        let on = smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.86, 1.0, age));
        let fire = line * saturate(1.7 * strand - 0.35) * whole * on * smoothstep(-0.06, 0.0, up) * near;
        sum += star_glow(0.40 + 0.50 * strand * exp(-abs(d) / thick) - 0.14 * saturate(q.y)) * fire * 2.1;
    }
    return sum;
}

/// What it throws off: from the wound's side, every half minute or so, a torn front of fire that swells as it goes, trailing
/// filaments back to the body, and is gone four body radii out.
fn star_burst(p: vec2<f32>, sec: f32) -> vec3<f32> {
    let r = length(p);
    if r < 0.85 || r > 4.4 {
        return vec3<f32>(0.0);
    }
    let ray = p / r;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < 3u; i = i + 1u) {
        let life = 23.0 + 9.0 * star_hash(9700u + i);
        let turn = sec / life + f32(i) * 0.37;
        let k = 9800u + i * 41u + u32(floor(turn)) * 137u;
        let age = fract(turn);
        // The first two out of the torn side, the third anywhere.
        let side = atan2(STAR_TORN.y, STAR_TORN.x);
        let at = select(side + (star_hash(k) - 0.5) * 1.5, star_hash(k) * 6.2831853, i == 2u);
        let c = dot(ray, vec2<f32>(cos(at), sin(at)));
        let wide = mix(0.86, 0.60, star_hash(k + 1u));
        let cone = smoothstep(wide, 1.0, c);
        if cone <= 0.0 {
            continue;
        }
        let front = 0.92 + 3.2 * pow(age, 0.72) * mix(0.75, 1.0, cone);
        let sway = vec2<f32>(star_noise(vec3<f32>(p * 1.9, sec * 0.13 + f32(i) * 5.0)), star_noise(vec3<f32>(p * 1.9 + 7.0, sec * 0.11)));
        let behind = front - r + 0.34 * sway.x;
        let web = star_ridge(vec3<f32>(ray * 4.6 + 0.55 * sway, log(r) * 2.1 - age * 2.6 + f32(i) * 9.0), 5);
        let knots = star_ridge(vec3<f32>(p * 2.3 + 0.7 * sway, f32(i) * 4.0 + age * 1.4), 4);
        let shell = exp(-behind * behind / (0.012 + 0.10 * age)) * step(0.0, behind + 0.5);
        let trail = smoothstep(-0.05, 0.25, behind) * exp(-max(behind, 0.0) * mix(1.9, 0.9, age));
        let left = smoothstep(0.0, 0.05, age) * pow(1.0 - age, 1.35);
        let heat = 1.02 - 0.72 * age - 0.10 * max(behind, 0.0);
        sum += cone * left * (star_glow(heat) * shell * saturate(1.9 * knots - 0.35) * 3.0 + star_glow(heat - 0.18) * trail * saturate(2.1 * web - 0.55) * 2.2);
    }
    return sum;
}

/// The core's beat at `sec`: one number for the whole star.
fn star_beat(sec: f32) -> f32 {
    // The core's beat: never even, never still.
    var beat = 0.60 * star_noise(vec3<f32>(sec * 0.50, 3.0, 1.0)) + 0.40 * star_noise(vec3<f32>(sec * 1.35, 9.0, 4.0));
    let rage = STAR_RAGE;
    if rage > 0.0 {
        // A raging heart throbs and surges, never on a count.
        beat += rage * (0.45 + 0.85 * star_noise(vec3<f32>(sec * 0.9, 21.0, 6.0)) + 0.5 * star_noise(vec3<f32>(sec * 2.7, 33.0, 2.0)));
    }
    return beat;
}

/// All that streams off it: the veils it loses, a raging one's loops, bursts and long tongues, and the light it sheds along
/// the ring. Soft and slow, so the pass draws it into a sheet coarser than the screen (`fs_fire`); `cover` is how much of
/// it the body hides.
fn star_fire(p: vec2<f32>, sec: f32, reach: f32, beat: f32, day: f32, cover: f32) -> vec3<f32> {
    var light = vec3<f32>(0.0);
    let r = length(p);
    let ray = p / max(r, 1e-3);
    let rage = STAR_RAGE;
    // The energy it loses: veils that leave the body, stretch, thin out and are gone in the air.
    if r > 0.80 && r < 4.3 {
        let up = max(r - 0.97, 0.0);
        let climb = log(max(r, 0.5)) * 1.7;
        let drift = vec3<f32>(star_noise(vec3<f32>(ray * 1.7, climb - sec * 0.10)), star_noise(vec3<f32>(ray * 1.7 + 5.0, climb - sec * 0.12)), 0.0);
        let veil = star_ridge(vec3<f32>(ray * 3.4 + 0.42 * drift.xy, climb - sec * 0.085), 5);
        let gust = 0.62 + 0.8 * star_noise(vec3<f32>(ray * 1.5 + 0.3 * drift.xy, climb * 0.6 - sec * 0.06));
        let torn_side = 1.0 + 1.1 * smoothstep(0.2, 1.0, dot(ray, normalize(STAR_TORN.xy)));
        let share = saturate(1.9 * veil - 0.50) * saturate(gust) * torn_side;
        let left = (0.46 * exp(-up / 0.10) + 0.105 * exp(-up / 0.60)) * (1.0 + 0.55 * day);
        // White fire at its foot, then rose, then a last violet: as thin hot gas goes out.
        let hue = mix(mix(vec3<f32>(1.0, 0.62, 0.30), vec3<f32>(1.0, 0.42, 0.26), smoothstep(0.0, 0.35, up)), vec3<f32>(0.72, 0.40, 0.62), smoothstep(0.4, 1.9, up));
        light += hue * share * left * smoothstep(0.80, 1.0, r) * (1.0 - 0.85 * cover) * (1.0 + 0.5 * beat) * (1.0 - smoothstep(2.6, 4.3, r));
    }

    if rage > 0.0 {
        // It stands in its own fire: loops on the limb, matter thrown off, and long streamers the calm star does not have.
        light += star_loops(p, sec) * rage * (1.0 - 0.80 * cover);
        if r > 0.88 && r < 1.6 {
            let boil = star_ridge(vec3<f32>(ray * 6.0, max(r - 0.95, 0.0) * 5.0 - sec * 0.45), 5);
            light += star_glow(0.86 - 0.9 * max(r - 0.95, 0.0)) * saturate(2.0 * boil - 0.30) * exp(-max(r - 0.95, 0.0) / 0.085) * smoothstep(0.88, 0.97, r) * (1.0 - 0.7 * cover) * rage * 1.5;
        }
        light += star_burst(p, sec) * rage * (1.0 - 0.75 * cover);
        if r > 0.9 && r < 4.4 {
            let sway = vec2<f32>(star_noise(vec3<f32>(ray * 1.3, sec * 0.05)), star_noise(vec3<f32>(ray * 1.3 + 4.0, sec * 0.045)));
            let beam = star_ridge(vec3<f32>(ray * 2.6 + 0.30 * sway, log(r) * 0.55 - sec * 0.06), 4);
            light += mix(vec3<f32>(1.0, 0.44, 0.15), vec3<f32>(0.80, 0.15, 0.07), smoothstep(1.0, 2.6, r)) * saturate(2.0 * beam - 0.80)
                * exp(-(r - 0.9) * 0.95) * (1.0 - smoothstep(3.0, 4.4, r)) * (1.0 - cover) * rage * 0.75 * (1.0 + 0.4 * beat);
        }
    }

    let on_x = dot(p, STAR_ALONG);
    let lift = dot(p, STAR_ASIDE) / 0.46;
    let shed = length(vec2<f32>(on_x, lift));
    if shed > 1.05 && shed < reach && cover < 0.98 {
        let way = vec2<f32>(on_x, lift) / shed;
        let swirl = sec * 0.012;      // all turn alike: a faster middle would wind them to grooves
        let turned = vec2<f32>(way.x * cos(swirl) + way.y * sin(swirl), way.y * cos(swirl) - way.x * sin(swirl));
        let bend = vec2<f32>(star_noise(vec3<f32>(turned * 2.4, shed * 1.5 - sec * 0.13)), star_noise(vec3<f32>(turned * 2.4 + 9.0, shed * 1.5 - sec * 0.11)));
        let wisp = star_ridge(vec3<f32>(turned * 2.7 + 0.55 * bend, shed * 0.85 - sec * 0.11), 5);
        let gone = smoothstep(1.05, 1.5, shed) * exp(-(shed - 1.05) * 0.75) * (1.0 - smoothstep(0.6, 1.0, shed / reach));
        let flat_on = exp(-abs(way.y) * 1.5);
        light += mix(vec3<f32>(1.0, 0.55, 0.28), vec3<f32>(0.80, 0.38, 0.50), smoothstep(1.2, 3.2, shed)) * saturate(1.9 * wisp - 0.66) * gone * flat_on * 0.58 * (1.0 - cover);
    }
    return light;
}

/// The whole star at once, for a view that keeps no sheets.
fn star_live(p: vec2<f32>, s: Star, sec: f32, reach: f32, rocks: i32, px: f32, day: f32) -> Star {
    let beat = star_beat(sec);
    return star_live_over(p, s, sec, reach, rocks, px, day, beat, star_fire(p, sec, reach, beat, day, s.cover));
}

/// The live part, drawn anew each frame over the slow one (`s`): the core that boils in the wound and its light on the torn
/// walls, matter drawn to the piece, the ring that goes round, the energy that streams off and is lost in the air, the
/// glare. `beat` is `star_beat`'s and `fire` `star_fire`'s; `sec` seconds; `reach` the ring's half width, body radii; `day` 1 a high sun, 0 a low one.
fn star_live_over(p: vec2<f32>, s: Star, sec: f32, reach: f32, rocks: i32, px: f32, day: f32, beat: f32, fire: vec3<f32>) -> Star {
    var light = s.light;
    var cover = s.cover;
    let r = length(p);
    let ray = p / max(r, 1e-3);
    let m = star_pose(sec / 60.0);
    let hc = (m * (STAR_OPEN * 0.16 + STAR_TORN * 0.10)).xy;
    let away = p - hc;
    let dp = length(away);
    let to = away / max(dp, 1e-3);
    let rage = STAR_RAGE;

    // Its limb is burning gas, and ends in tufts that lick outward.
    if r > 0.90 && r < 1.0 && dot(p - STAR_PIECE, p - STAR_PIECE) > 0.62 {
        let tuft = star_fbm(vec3<f32>(ray * 11.0, r * 6.0 - sec * 0.10), 3);
        let on = 1.0 - smoothstep(0.945, 1.0, r + 0.035 * tuft);
        light *= on;
        cover *= on;
    }

    // By day it is too bright for its own detail: the dark parts close up, as in a photograph of a thing that dazzles.
    light = pow(max(light, vec3<f32>(0.0)), vec3<f32>(mix(0.80, 0.60, day))) * mix(1.05, 1.25, day);

    // The whole face seethes; light runs over it in slow waves.
    light *= 1.0 + 0.30 * star_fbm(vec3<f32>(p * 5.5, sec * 0.22), 3) * cover;

    if r < 1.0 {
        let n = normalize(transpose(m) * vec3<f32>(p, -sqrt(1.0 - r * r)));
        let inside = smoothstep(0.0, 0.05, star_wound(n));
        if rage > 0.0 && inside < 1.0 {
            // Its whole face is at war: fields of white fire swell, run together and sink, and what lies between them burns
            // a deep red. Soft at every edge: a line on it is a crack in a shell, and that looked drawn (B8).
            let stir = vec3<f32>(star_noise(n * 2.6 + sec * 0.06), star_noise(n * 2.6 + 9.0 - sec * 0.05), star_noise(n * 2.6 + 19.0));
            let field = star_fbm(n * 2.1 + 0.8 * stir + vec3<f32>(0.0, sec * 0.018, 0.0), 5);
            let grain = star_ridge(n * 7.0 + 1.3 * stir + vec3<f32>(0.0, 0.0, sec * 0.10), 4);
            let hot = smoothstep(-0.02, 0.34, field + 0.22 * (grain - 0.5) + 0.05 * beat);
            let mask = rage * (1.0 - inside) * cover;
            let sullen = star_glow(0.44 + 0.30 * grain) * (0.75 + 0.5 * grain);
            light = mix(light, mix(sullen, star_glow(0.84 + 0.42 * hot * grain) * 1.25, hot), 0.80 * mask);
        }
        if inside > 0.0 {
            // Its light on the walls: brighter fronts that run outward from it.
            let front = star_fbm(vec3<f32>(to * 1.5, dp * 4.2 - sec * 0.75), 3);
            light *= 1.0 + inside * (0.95 * front + 0.75 * beat * exp(-dp * 1.8));
            // Fire torn off it, climbing toward the edges and going out.
            let sway = vec3<f32>(star_noise(vec3<f32>(to * 2.0, dp * 4.0 - sec * 0.6)), star_noise(vec3<f32>(to * 2.0 + 7.0, dp * 4.0 - sec * 0.5)), 0.0);
            let tongue = star_ridge(vec3<f32>(to * 2.3, dp * 3.4 - sec * 0.52) + 0.55 * sway, 5);
            let high = max(dp - 0.20, 0.0) / (0.30 + 0.10 * beat);
            let fire = saturate(1.9 * tongue - 0.42) * exp(-high * 1.5);
            light += star_glow(0.62 + 0.52 * tongue - 0.30 * high) * fire * inside * 0.95;
            // The core itself: fire without an edge. Its cells seethe between darker lanes, it throws arms that reach for the
            // walls and tear off, and its light fills the hollow.
            let c = away / (0.30 * (1.0 + 0.08 * beat));
            let l = length(c);
            let stir = vec3<f32>(star_noise(vec3<f32>(c * 1.5, sec * 0.36)), star_noise(vec3<f32>(c * 1.5 + 11.0, sec * 0.33)), star_noise(vec3<f32>(c * 2.9 + 23.0, sec * 0.52)));
            let nz = exp(-0.9 * l * l);
            let cell = vec3<f32>(c, -nz) * 2.3 + 0.85 * stir + vec3<f32>(0.0, 0.0, sec * 0.16);
            let boil = mix(star_ridge(cell, 4), 0.46 + 0.75 * star_fbm(cell * 1.5 + 9.0, 4), 0.55);
            let arms = star_ridge(vec3<f32>(to * 1.9 + 0.5 * stir.xy, l * 0.9 - sec * 0.34), 5);
            let edge = l - 0.30 * stir.x - 0.55 * max(arms - 0.40, 0.0);
            let heat = 1.34 + 1.15 * (boil - 0.46) + 0.16 * beat - 0.62 * smoothstep(0.35, 1.45, edge);
            let body = exp(-pow(max(edge, 0.0), 2.6) * 0.85);
            light = mix(light, star_glow(heat) * vec3<f32>(1.0, 1.04, 1.12), body * inside);
            light += vec3<f32>(1.0, 0.66, 0.34) * inside * (0.42 * exp(-l * l * 0.9) + 0.13 * exp(-l * 0.9)) * (1.0 + 0.5 * beat);
        }
    }

    if rage > 0.0 {
        // Anger is red: what is not white-hot burns deeper.
        let l = dot(light, vec3<f32>(0.2126, 0.7152, 0.0722));
        light *= mix(vec3<f32>(1.0), mix(vec3<f32>(1.02, 0.62, 0.34), vec3<f32>(1.30, 1.18, 1.05), smoothstep(0.55, 1.9, l)), rage * cover);
    }

    // Matter drawn out of the bite to the piece, running.
    {
        let a = vec2<f32>(0.70, -0.24);
        let ab = STAR_PIECE + vec2<f32>(-0.34, 0.16) - a;
        let along = clamp(dot(p - a, ab) / dot(ab, ab), -0.25, 1.15);
        let q = p - (a + ab * along + vec2<f32>(0.0, 0.52) * along * (1.0 - along));
        let wide = 0.11 + 0.13 * abs(along - 0.5);
        let off = dot(q, normalize(vec2<f32>(-ab.y, ab.x)));
        let dense = exp(-dot(q, q) / (wide * wide)) * smoothstep(-0.25, 0.05, along) * (1.0 - smoothstep(0.9, 1.15, along)) * (1.0 - 0.75 * cover);
        if dense > 0.002 {
            let run = star_ridge(vec3<f32>(along * 1.7 - sec * 0.16, off * 6.0 + 0.8 * star_noise(vec3<f32>(along * 3.0 - sec * 0.2, off * 4.0, 5.0)), 2.0 + sec * 0.03), 5);
            light += star_glow(0.22 + 0.80 * run * dense) * dense * saturate(1.6 * run - 0.2) * 1.4;
        }
    }

    light += fire;

    // The ring, going round: dust, grains and rocks. What is behind the body is hidden, what is before it stands dark.
    let on_x = dot(p, STAR_ALONG);
    let on_y = dot(p, STAR_ASIDE) / STAR_LEAN;
    let rr = length(vec2<f32>(on_x, on_y));
    let seen = on_y < 0.0 || cover < 0.5;
    if rr > 1.15 && rr < reach * 1.15 && seen {
        let ang = atan2(on_y, on_x);
        let u = (rr - 1.15) / max(reach - 1.15, 0.1);
        let fall = smoothstep(0.0, 0.10, u) * exp(-u * 2.5) * (1.0 - smoothstep(0.8, 1.1, u));
        let dust = star_dust(ang, rr, sec) * fall;
        let lit = 1.0 / (0.35 + 0.65 * rr * rr);
        light = light * (1.0 - 0.60 * dust * cover) + vec3<f32>(1.0, 0.66, 0.38) * dust * 0.95 * lit * (1.0 - 0.85 * cover);
        let grains = star_grains(p, ang, rr, sec, 0.075, px, 61u) + star_grains(p, ang, rr, sec, 0.043, px, 67u);
        light = mix(light, vec3<f32>(1.0, 0.80, 0.58) * lit * 0.62 * (1.0 - cover), min(grains * smoothstep(0.0, 0.2, u) * (1.0 - smoothstep(0.75, 1.05, u)), 1.0) * 0.9);
        cover = max(cover, 0.30 * dust);
    }
    let near_ring = abs(dot(p, STAR_ASIDE)) < reach * (STAR_LEAN + 0.13) + 0.16 && abs(on_x) < reach + 0.1;
    for (var i = 0; near_ring && i < rocks; i = i + 1) {
        let at = star_rock_at(u32(i), sec, reach);
        let q = (p - at.xy) / at.w;
        if dot(q, q) > 1.2 || !(at.z < 0.0 || s.cover < 0.5) {
            continue;
        }
        let u = ROCK_SEED + u32(i) * 101u;
        let hit = star_rock(q, u, sec * (0.03 + 0.10 * star_hash(u + 7u)));
        if hit.w < 0.5 {
            continue;
        }
        let to_heart = -at.xyz;
        let dh = length(to_heart);
        let lit = max(dot(hit.xyz, to_heart / dh), 0.0);
        light = light * 0.42 * s.cover + vec3<f32>(0.70, 0.50, 0.36) * (0.010 + lit * 1.15 / (0.4 + 0.6 * dh * dh)) * (0.75 + 0.5 * star_hash(u + 12u));
        cover = s.cover;      // the air before it is lit: it is never darker than the sky
    }
    return Star(light + star_glare(p, dp, beat, day), cover);
}

/// Light strewn by the air and the eye, so it lies over everything: a smooth fall round the body, tight round the core,
/// and the piece's own. It breathes with the core.
fn star_glare(p: vec2<f32>, core: f32, beat: f32, day: f32) -> vec3<f32> {
    let r = length(p);
    let out = max(r - 0.92, 0.0);
    let halo = mix(0.22, 1.0, smoothstep(0.70, 0.96, r)) * (0.110 * exp(-out / 0.05) + 0.075 * exp(-out / 0.20)) + 0.052 * exp(-out / 0.65) + 0.022 * exp(-out / 1.7);
    let heart = (0.34 * exp(-core / 0.13) + 0.05 * exp(-core / 0.45)) * (1.0 + 0.6 * beat);
    let hue = mix(vec3<f32>(1.0, 0.58, 0.26), vec3<f32>(1.0, 0.93, 0.80), day);
    let far = max(distance(p, STAR_PIECE) - 0.36, 0.0);
    let piece = mix(vec3<f32>(1.0, 0.36, 0.17), vec3<f32>(1.0, 0.72, 0.56), day) * (0.070 * exp(-far / 0.10) + 0.035 * exp(-far / 0.32));
    return (hue * (halo * (1.0 + 0.18 * beat) + heart) + piece) * pow(1.0 - smoothstep(0.9, 4.4, r), 1.6);
}
