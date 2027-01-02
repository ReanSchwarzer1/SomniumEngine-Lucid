//! The light's switches (sunscar-engine, 26 Nov 2026, for sunscar-photoreal): numbers the look is tuned with, read
//! once from the environment at start. Each default is the value the engine had before, so a launch without them draws
//! the same picture: no shader's text is touched then, and no texture changes size or format.
//!
//! | Variable | Default | What it sets |
//! |---|---|---|
//! | `SOMNIUM_MIE_SCALE` | 1 | The atmosphere's aerosols: Hillaire's Mie scattering (3.996e-3 per km) and extinction (4.4e-3) times this. |
//! | `SOMNIUM_MIE_G` | 0.8 | The aerosols' phase asymmetry: how tight the glow round the sun is. |
//! | `SOMNIUM_GI_HIT_SKY` | 0.75 | How much of the sky a ReSTIR GI hit on a mesh sees (`restir_gi.wgsl`'s `GI_HIT_SKY`). |
//! | `SOMNIUM_GTAO_FORMAT` | `rgba8` | `rgba16f` keeps GTAO's visibility and bent normal in half floats (8 bits banded). |
//! | `SOMNIUM_ENV_CUBE` | 256 | The environment cube's face size, a power of two from 64 to 2048 (both cubes). |
//! | `SOMNIUM_PLANET_AIR` | 1 | The planet's light on the air (the sky cube's glow round it and the fog's), times this; its disc and the clouds keep theirs. |
//! | `SOMNIUM_GI_SKY_TRACED` | 0 | 1: a ReSTIR GI hit on a mesh sees the sky by the share gathered there last frame, times `SOMNIUM_GI_HIT_SKY` (`gi_place_at`). |
//! | `SOMNIUM_GI_CONTACT` | 0 | 1: GTAO darkens the traced bounce by half, and the sky's share in a room (`shading.wgsl` `gathered_light`). |
//! | `SOMNIUM_NIGHT_TRACED` | 0 | 1: by night the traced ray goes to the planet or moon, and their light takes its shadow. |
//! | `SOMNIUM_FOG_TRACED` | 0 | 1: the fog within cascade 2's reach asks one opaque ray for the sun (the cascades hold no opaque casters under the traced sun); a shader define, not a line. |
//! | `SOMNIUM_FOG_SKY_TRACED` | 0 | 1: within cascade 2's reach the air's and the fog's sky light take one traced ray up (`fog_sky_visibility`). |
//! | `SOMNIUM_GI_BOUNCE_FRAMES` | unset | Frames the traced bounce averages, always (1 to 256); unset, 32 with still lights and 12 or fewer while they change. |
//! | `SOMNIUM_GI_SPECK_STEP` | 1 | 2 to 4: the bounce's bound-and-average (`gi_accumulate.wgsl`) also reads a ring of 8 texels this far out, so a blotch shared by ReSTIR's spatial reuse is held to the ground round it, and averaged with it. |
//! | `SOMNIUM_GI_FIREFLY_RATIO` | 2.5 | The most a bounce texel may be against its neighbourhood's mean in `gi_accumulate.wgsl` (1 to 16). |
//! | `SOMNIUM_GI_PLANE_TEST` | 0 | 1: ReSTIR GI's spatial reuse takes a neighbour only near this texel's plane (2% of the view distance), not by the reversed-Z depth test that passes everything behind the pixel past 5 m. |
//! | `SOMNIUM_TERRAIN_MORPH_FIX` | 0 | 1: a morphing terrain vertex goes to the coarse vertex whose height it takes (`terrain_morph.wgsl`); without it slopes step toward each band's end. |
//! | `SOMNIUM_FOG_TRACED_FAR` | 0 | 1: the fog's traced sun ray answers for the whole volume, not only cascade 2's 46 m (sets `SOMNIUM_FOG_TRACED` too). |
//! | `SOMNIUM_GI_SCALE` | 2 | The GI grid step in pixels, 1 for full resolution: read in `pass/restir_gi.rs`, listed so the table is whole. |
//! | `SOMNIUM_CLOUD_HAZE` | 0 | 1: the air past the froxel volume lies over a far cloud as it lies over the ground (`clouds.wgsl` `cloud_air_beyond`). |
//! | `SOMNIUM_HEAP_UNDERSIDE` | 0 | 1: a heap's underside darkens by the heap's own height and only where the cloud is thick (a wisp keeps the sky's fill), and under the planet's diffused light too (`clouds.wgsl`). |
//! | `SOMNIUM_WET_SHORE` | 0 | 0 to 1: a dark, shining band where ground, quay or hull meets water (`water.wgsl` `fs_shore`). |
//! | `SOMNIUM_CLIFF_TRUE` | off | Steep ground projects its scan by the triangle drawn, so none smears (`terrain_material.wgsl`). |
//! | `SOMNIUM_FROM_EYE` | off | Meshes are drawn from the eye without 1 mm steps far from the origin (`shading.wgsl` `FROM_EYE`). |
//! | `SOMNIUM_BODY_MARCH` | 0 | 1: skin, hair and eyes within 4 m throw their own small shadows by a march through the depth (`shading.wgsl` `body_march`). |
//! | `SOMNIUM_DRY_GROUND` | 0 | 1: a light's gloss on rough things is bounded at a grazing angle (`brdf.wgsl` `DRY_GROUND`). |
//! | `SOMNIUM_ROOM_MIRROR` | 0 | 1: still water, ice and polished metal under a roof mirror the room, one ray a pixel (`shading.wgsl` `room_mirror`). |
//! | `SOMNIUM_MIRROR_BOUNCE` | 0 | 1: where the scene hides the sky, a surface mirrors the light the scene gives back (`shading.wgsl` `gi_bounce_seen`). |
//! | `SOMNIUM_IMPOSTOR_CROWN_SKY` | 0 | 1: a far tree's crown lets the sun through at its edge and is darker beneath (`shading.wgsl`). |
//! | `SOMNIUM_SUN_CLOSE` | off | The first 5 cm of the sun's ray, near the eye, meet other drawn things too (`restir_di.wgsl`). |
//! | `SOMNIUM_GI_SECOND_BOUNCE` | 0 | 0 to 1: a ReSTIR GI hit on a mesh is also lit by that share of the light gathered last frame (`restir_gi.wgsl`). |
//! | `SOMNIUM_GI_EVERY` | 1 | 1 to 4: a place whose bounce light has settled traces its next ray every Nth frame (`restir_gi.wgsl`). |
//! | `SOMNIUM_LAMP_SOFT` | 0 | 0 to 1: metres; a lamp's shadow ray aims over a flame at least this large (`shading.wgsl` `lamp_aim`). |
//! | `SOMNIUM_LOCAL_EXPOSURE` | 0 | 0 to 1: seen from inside a room, what lies outside is held back by that share of its stops over the room (`postprocess.wgsl` `outside_hold`). |
//! | `SOMNIUM_LAMP_MEMORY` | 0 | N: a pixel keeps its lamps' shadows and traces each lamp every Nth frame (`shading.wgsl`). |
//! | `SOMNIUM_SMOKE_BY_FIRE` | 0 | 1: smoke takes the planet's or the moon's light, and its own fire's (`particle.wgsl`). |
//! | `SOMNIUM_SOFT_PUFFS` | 0 | 1: spray, dust and mist are torn veils that fade where they meet something (particle.wgsl). |
//! | `SOMNIUM_SMOKE_PLUME` | 0 | 1: the smoke of fires and chimneys is one torn body following the wind, not puffs (`plume.wgsl`). |
//! | `SOMNIUM_SMOKE_ROOFED` | 0 | 1: smoke asks the traced scene for its sun and sky, so in a room it takes the room's light; a shader define (`particle.wgsl` `way_open`). |
//! | `SOMNIUM_HIZ_WHOLE` | 0 | 1: the occlusion tests read every texel under a box, so nothing seen through a doorway is culled (`hiz_read.wgsl`). |
//! | `SOMNIUM_GI_GROUND_ROOF` | 0 | 1: a traced bounce off a mesh under the terrain sees no sky, so a cellar does not glow with noon (`gi_under_ground`). |
//! | `SOMNIUM_NIGHT_FILL` | 0 | 0 to 16: with NIGHT_TRACED, that much more of the sky's light where the planet is hidden. |
//! | `SOMNIUM_DAY_FLAMES` | 0 | 0 to 1: a flame's gain per cd/m2 of sky, so a fire is seen by day (`particle.wgsl`). |
//! | `SOMNIUM_WATER_NETS` | 0 | 0 to 1: the sun through ripples on a clear bed (`water.wgsl` `light_net`). |
//!
//! Without a switch, for every launch: a lamp's sample point (`shading.wgsl` `lamp_aim`) steps its turn and its distance by two numbers (1 Jan 2027).
//!
//! The aerosol finding behind the first switch is lucid/sky-aerosol 5291071 (sunscar-photoreal and sunscar-sky, 19 Nov
//! 2026): Hillaire's published Mie is a very clean day, an aerosol optical depth of about 0.005 at 550 nm, against 0.1
//! to 0.25 for late-autumn air over Italy. At the clean value a clear sky put about 4,300 lux of sky light on open
//! ground under a 35-degree sun, against 8,000-12,000 in life; shade sat 3.6 stops under sun against 2.2-2.6, and dusk
//! came out 1.5-2.5 times published twilight. 5291071 is `SOMNIUM_MIE_SCALE=25` (an optical depth of about 0.13): its
//! extinction was 0.111 against 0.110 here, because this switch keeps Hillaire's single-scattering albedo (0.908)
//! where 5291071 set 0.9. The one value feeds the sky's light, the dusk, the froxel haze and the aerial perspective
//! past the volume, so each look's own fog may come down to keep its visibility.

use std::borrow::Cow;
use std::sync::LazyLock;

/// The values one launch runs with.
#[derive(Clone, Debug, PartialEq)]
pub struct LightSwitches {
    pub mie_scale: f32,
    pub mie_g: f32,
    pub gi_hit_sky: f32,
    pub gtao_rgba16f: bool,
    pub env_cube: u32,
    pub planet_air: f32,
    pub gi_sky_traced: bool,
    pub gi_contact: bool,
    pub night_traced: bool,
    pub fog_traced: bool,
    pub fog_sky_traced: bool,
    pub gi_bounce_frames: Option<f32>,
    pub gi_speck_step: u32,
    pub gi_firefly_ratio: f32,
    pub gi_plane_test: bool,
    pub terrain_morph_fix: bool,
    pub fog_traced_far: bool,
    /// `SOMNIUM_SUN_CLIP=1` (sunscar-weather, 4 Dec 2026): light at the HDR target's ceiling (only the sun's form 3
    /// reaches it) is shown white, as any camera clips a sun; see postprocess.wgsl `SUN_CLIP`.
    pub sun_clip: bool,
    /// `SOMNIUM_IMPOSTOR_LEAF_FRESNEL=1` (sunscar-foliage-render, 17 Dec 2026): a far tree's impostor (a cut-out the
    /// wind bends) takes the leaf card's bounded Fresnel, so its crown top no longer turns white towards the sun;
    /// see shading.wgsl `IMPOSTOR_LEAF_FRESNEL`.
    pub impostor_leaf_fresnel: bool,
    /// `SOMNIUM_IMPOSTOR_CROWN_SHADE=<density>` (lead, 22 Dec 2026): a far tree's impostor looks its sun shadow up from
    /// outside its own crown, so its crossed cards no longer shade each other in upright streaks, and is shaded by the
    /// crown as one soft volume instead: `exp(-density)` of the sun at its middle. 0: off, as before. See shading.wgsl
    /// `IMPOSTOR_CROWN_SHADE`.
    pub impostor_crown_shade: f32,
    /// `SOMNIUM_STEADY_STREAKS=1` (lane engine, 25 Dec 2026): rain streaks no longer jump between the triangles of one
    /// wall; see shading.wgsl `STEADY_STREAKS`.
    pub steady_streaks: bool,
    /// `SOMNIUM_LIVING_FACES=1` (lane engine, 28 Dec 2026): hair takes the sky along its strands and eyes are wet; see
    /// shading.wgsl `LIVING_FACES`.
    pub living_faces: bool,
    /// `SOMNIUM_BODY_MARCH=1` (lane engine, 29 Dec 2026): a face throws its own small shadows; see shading.wgsl `BODY_MARCH`.
    pub body_march: bool,
    /// `SOMNIUM_DRY_GROUND=1` (lane engine, 29 Dec 2026): rough ground, rock and plaster send no film of gloss at a grazing
    /// sun; see brdf.wgsl `DRY_GROUND`.
    pub dry_ground: bool,
    /// `SOMNIUM_IMPOSTOR_CROWN_SKY=1` (lane engine, 29 Dec 2026): far trees towards the sun keep their form; see shading.wgsl.
    pub impostor_crown_sky: bool,
    /// `SOMNIUM_ROOM_MIRROR=1` (lane engine, 29 Dec 2026): still water under a roof mirrors the room; see shading.wgsl.
    pub room_mirror: bool,
    /// `SOMNIUM_MIRROR_BOUNCE=1` (lane engine, 2 Jan 2027): what hides the sky from a surface stands in its mirror; see shading.wgsl.
    pub mirror_bounce: bool,
    /// `SOMNIUM_CLOUD_HAZE=1` (sunscar-weather, 17 Dec 2026): a far cloud kept only the froxel volume's haze, so it
    /// read in front of the nearer, hazier cliff at C16; see clouds.wgsl `CLOUD_HAZE`.
    pub cloud_haze: bool,
    /// `SOMNIUM_HEAP_UNDERSIDE=1` (sunscar-weather, 17 Dec 2026, the e85 review): see clouds.wgsl `HEAP_UNDERSIDE`.
    pub heap_underside: bool,
    /// `SOMNIUM_WET_SHORE=<0..1>` (lane engine, 25 Dec 2026): ground, quays and hulls are wet where they meet water; see
    /// water.wgsl `WET_SHORE`. 0: off, and nothing of it is built or drawn.
    pub wet_shore: f32,
    /// `SOMNIUM_WATER_NETS=<0..1>` (lane engine, 25 Dec 2026): sunlight through ripples on a clear bed; see water.wgsl
    /// `WATER_NETS`. 0: off, and nothing of it is built or drawn.
    pub water_nets: f32,
    /// `SOMNIUM_DAY_FLAMES=<0..1>` (lane engine, 25 Dec 2026): fires are seen by day; see particle.wgsl `DAY_FLAMES`.
    pub day_flames: f32,
    /// `SOMNIUM_SMOKE_BY_FIRE=1` (lane engine, 26 Dec 2026); see particle.wgsl `SMOKE_BY_NIGHT`.
    pub smoke_by_night: bool,
    /// `SOMNIUM_SMOKE_ROOFED=1` (lane engine, 26 Dec 2026): smoke is lit by the sun and sky that reach it, by traced
    /// rays; a shader define, not a line (`pass/particle.rs`).
    pub smoke_roofed: bool,
    /// `SOMNIUM_SMOKE_PLUME=1` (lane engine, 26 Dec 2026): a fire's and a chimney's smoke is one torn body, not puffs
    /// (`plume.wgsl`; made in somnium_core `particle.rs`).
    pub smoke_plume: bool,
    /// `SOMNIUM_SOFT_PUFFS=1` (lane engine, 26 Dec 2026); see particle.wgsl `SOFT_PUFFS`.
    pub soft_puffs: bool,
    /// `SOMNIUM_HIZ_WHOLE=1` (lane engine, 26 Dec 2026); see hiz_read.wgsl `HIZ_WHOLE`.
    pub hiz_whole: bool,
    /// `SOMNIUM_GI_GROUND_ROOF=1` (lane engine, 26 Dec 2026); see restir_gi.wgsl `GI_GROUND_ROOF`.
    pub gi_ground_roof: bool,
    /// `SOMNIUM_NIGHT_FILL=<0..16>` (lane engine, 26 Dec 2026); see shading.wgsl `NIGHT_FILL`.
    pub night_fill: f32,
    /// `SOMNIUM_CLIFF_TRUE=1` (lane engine, 25 Dec 2026): no smeared scans on cliffs; see terrain_material.wgsl
    /// `CLIFF_TRUE`.
    pub cliff_true: bool,
    /// `SOMNIUM_FROM_EYE=1` (lane engine, 27 Dec 2026): visibility, shading, velocity and transparent; see shading.wgsl
    /// `FROM_EYE`.
    pub from_eye: bool,
    /// `SOMNIUM_CALM_GLINTS=1` (lane program, 31 Dec 2026); see shading.wgsl `CALM_GLINTS`.
    pub calm_glints: bool,
    /// `SOMNIUM_GRASS_FAR=1` (lane program, 31 Dec 2026); see grass_blade.wgsl `GRASS_FAR`.
    pub grass_far: bool,
    /// `SOMNIUM_SUN_CLOSE=1` (lane engine, 29 Dec 2026); see restir_di.wgsl `SUN_CLOSE`.
    pub sun_close: bool,
    /// `SOMNIUM_LAMP_MEMORY=<0..>` (lane engine, 29 Dec 2026); see shading.wgsl `LAMP_MEMORY`.
    pub lamp_memory: u32,
    /// `SOMNIUM_GI_EVERY=<1..4>` (lane engine, 2 Jan 2027); see restir_gi.wgsl `GI_EVERY`.
    pub gi_every: u32,
    /// `SOMNIUM_GI_SECOND_BOUNCE=<0..1>` (lane engine, 29 Dec 2026); see restir_gi.wgsl `GI_SECOND_BOUNCE`.
    pub gi_second_bounce: f32,
    /// `SOMNIUM_LAMP_SOFT=<0..1>` (lane engine, 29 Dec 2026); see shading.wgsl `LAMP_SOFT`.
    pub lamp_soft: f32,
    /// `SOMNIUM_LOCAL_EXPOSURE=<0..1>` (lane engine, 29 Dec 2026); see postprocess.wgsl `LOCAL_EXPOSURE`.
    pub local_exposure: f32,
}

impl Default for LightSwitches {
    fn default() -> Self {
        Self { mie_scale: 1.0, mie_g: 0.8, gi_hit_sky: 0.75, gtao_rgba16f: false, env_cube: 256, planet_air: 1.0,
            gi_sky_traced: false, gi_contact: false, night_traced: false, fog_traced: false,
            fog_sky_traced: false, gi_bounce_frames: None,
            gi_speck_step: 1, gi_firefly_ratio: 2.5, gi_plane_test: false,
            terrain_morph_fix: false, fog_traced_far: false, sun_clip: false,
            impostor_leaf_fresnel: false, impostor_crown_shade: 0.0, steady_streaks: false, living_faces: false, body_march: false, dry_ground: false, impostor_crown_sky: false, room_mirror: false, mirror_bounce: false,
            cloud_haze: false, heap_underside: false, wet_shore: 0.0, water_nets: 0.0, day_flames: 0.0,
            smoke_by_night: false, smoke_roofed: false, smoke_plume: false, soft_puffs: false, hiz_whole: false, gi_ground_roof: false, night_fill: 0.0, cliff_true: false, from_eye: false, calm_glints: false, grass_far: false, sun_close: false, lamp_memory: 0, gi_every: 1,
            gi_second_bounce: 0.0, lamp_soft: 0.0, local_exposure: 0.0 }
    }
}

/// The exact lines the switches replace, as the shaders carry them. A test holds each one to its file, so an edit
/// of a line fails the build's tests instead of leaving its switch silently dead.
const MIE_SCATTERING: &str = "const MIE_SCATTERING: f32 = 3.996e-3;";
const MIE_EXTINCTION: &str = "const MIE_EXTINCTION: f32 = 4.4e-3;";
const MIE_G: &str = "const MIE_G:          f32 = 0.8;";
const GI_HIT_SKY: &str = "const GI_HIT_SKY: f32 = 0.75;";
const GTAO_STORAGE: &str = "texture_storage_2d<rgba8unorm, write>";
const GI_SKY_TRACED: &str = "const GI_SKY_TRACED: bool = false;";
const GI_CONTACT_BOUNCE: &str = "const GI_CONTACT_BOUNCE: bool = false;";
const NIGHT_TRACED: &str = "const NIGHT_TRACED: bool = false;";
const FOG_SUN_TRACED: &str = "const FOG_SUN_TRACED: bool = false;";
const FOG_SKY_TRACED: &str = "const FOG_SKY_TRACED: bool = false;";
const SPECK_STEP: &str = "const SPECK_STEP: i32 = 1;";
const FIREFLY_RATIO: &str = "const FIREFLY_RATIO: f32 = 2.5;";
const GI_PLANE_TEST: &str = "const GI_PLANE_TEST: bool = false;";
const TERRAIN_MORPH_FIX: &str = "const TERRAIN_MORPH_FIX: bool = false;";
const FOG_TRACED_FAR: &str = "const FOG_TRACED_FAR: bool = false;";
const SUN_CLIP: &str = "const SUN_CLIP: bool = false;";
const IMPOSTOR_LEAF_FRESNEL: &str = "const IMPOSTOR_LEAF_FRESNEL: bool = false;";
const IMPOSTOR_CROWN_SHADE: &str = "const IMPOSTOR_CROWN_SHADE: f32 = 0.0;";
const STEADY_STREAKS: &str = "const STEADY_STREAKS: bool = false;";
const LIVING_FACES: &str = "const LIVING_FACES: bool = false;";
const BODY_MARCH: &str = "const BODY_MARCH: bool = false;";
const DRY_GROUND: &str = "const DRY_GROUND: bool = false;";
const IMPOSTOR_CROWN_SKY: &str = "const IMPOSTOR_CROWN_SKY: bool = false;";
const ROOM_MIRROR: &str = "const ROOM_MIRROR: bool = false;";
const MIRROR_BOUNCE: &str = "const MIRROR_BOUNCE: bool = false;";
const CLOUD_HAZE: &str = "const CLOUD_HAZE: bool = false;";
const HEAP_UNDERSIDE: &str = "const HEAP_UNDERSIDE: bool = false;";
const WET_SHORE: &str = "const WET_SHORE: f32 = 0.0;";
const WATER_NETS: &str = "const WATER_NETS: f32 = 0.0;";
const CLIFF_TRUE: &str = "const CLIFF_TRUE: bool = false;";
const FROM_EYE: &str = "const FROM_EYE: bool = false;";
const CALM_GLINTS: &str = "const CALM_GLINTS: bool = false;";
const GRASS_FAR: &str = "const GRASS_FAR: bool = false;";
const SUN_CLOSE: &str = "const SUN_CLOSE: bool = false;";
const LAMP_MEMORY: &str = "const LAMP_MEMORY: u32 = 0u;";
const GI_EVERY: &str = "const GI_EVERY: u32 = 1u;";
const GI_SECOND_BOUNCE: &str = "const GI_SECOND_BOUNCE: f32 = 0.0;";
const LAMP_SOFT: &str = "const LAMP_SOFT: f32 = 0.0;";
const LOCAL_EXPOSURE: &str = "const LOCAL_EXPOSURE: f32 = 0.0;";
const DAY_FLAMES: &str = "const DAY_FLAMES: f32 = 0.0;";
const SMOKE_BY_NIGHT: &str = "const SMOKE_BY_NIGHT: bool = false;";
const SOFT_PUFFS: &str = "const SOFT_PUFFS: bool = false;";
const GI_GROUND_ROOF: &str = "const GI_GROUND_ROOF: bool = false;";
const HIZ_WHOLE: &str = "const HIZ_WHOLE: bool = false;";
const NIGHT_FILL: &str = "const NIGHT_FILL: f32 = 0.0;";

impl LightSwitches {
    fn from_env() -> Self {
        let d = Self::default();
        let float = |name: &str, fallback: f32, ok: fn(f32) -> bool| match std::env::var(name) {
            Err(_) => fallback,
            Ok(text) => match text.trim().parse::<f32>() {
                Ok(v) if v.is_finite() && ok(v) => v,
                _ => {
                    tracing::warn!(variable = name, value = %text, fallback, "light switch out of range: the default stands");
                    fallback
                }
            },
        };
        let gtao_rgba16f = match std::env::var("SOMNIUM_GTAO_FORMAT").as_deref().map(str::trim) {
            Err(_) | Ok("rgba8") => false,
            Ok("rgba16f") => true,
            Ok(other) => {
                tracing::warn!(value = other, "SOMNIUM_GTAO_FORMAT is rgba8 or rgba16f: rgba8 stands");
                false
            }
        };
        let env_cube = match std::env::var("SOMNIUM_ENV_CUBE") {
            Err(_) => d.env_cube,
            Ok(text) => match text.trim().parse::<u32>() {
                Ok(v) if v.is_power_of_two() && (64..=2048).contains(&v) => v,
                _ => {
                    tracing::warn!(value = %text, "SOMNIUM_ENV_CUBE is a power of two from 64 to 2048: 256 stands");
                    d.env_cube
                }
            },
        };
        // On only at "1": these are A/B switches, so a typo leaves the picture as it was.
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v.trim() == "1");
        Self {
            mie_scale: float("SOMNIUM_MIE_SCALE", d.mie_scale, |v| v > 0.0 && v <= 1000.0),
            mie_g: float("SOMNIUM_MIE_G", d.mie_g, |v| v > -0.999 && v < 0.999),
            gi_hit_sky: float("SOMNIUM_GI_HIT_SKY", d.gi_hit_sky, |v| (0.0..=1.0).contains(&v)),
            gtao_rgba16f,
            env_cube,
            planet_air: float("SOMNIUM_PLANET_AIR", d.planet_air, |v| (0.0..=16.0).contains(&v)),
            gi_sky_traced: on("SOMNIUM_GI_SKY_TRACED"),
            gi_contact: on("SOMNIUM_GI_CONTACT"),
            night_traced: on("SOMNIUM_NIGHT_TRACED"),
            fog_traced: on("SOMNIUM_FOG_TRACED") || on("SOMNIUM_FOG_TRACED_FAR"),
            fog_sky_traced: on("SOMNIUM_FOG_SKY_TRACED"),
            sun_clip: on("SOMNIUM_SUN_CLIP"),
            gi_bounce_frames: std::env::var("SOMNIUM_GI_BOUNCE_FRAMES").ok().map(|_| float("SOMNIUM_GI_BOUNCE_FRAMES", 32.0, |v| (1.0..=256.0).contains(&v))),
            gi_speck_step: float("SOMNIUM_GI_SPECK_STEP", d.gi_speck_step as f32, |v| v.fract() == 0.0 && (1.0..=4.0).contains(&v)) as u32,
            gi_firefly_ratio: float("SOMNIUM_GI_FIREFLY_RATIO", d.gi_firefly_ratio, |v| (1.0..=16.0).contains(&v)),
            gi_plane_test: on("SOMNIUM_GI_PLANE_TEST"),
            terrain_morph_fix: on("SOMNIUM_TERRAIN_MORPH_FIX"),
            fog_traced_far: on("SOMNIUM_FOG_TRACED_FAR"),
            impostor_leaf_fresnel: on("SOMNIUM_IMPOSTOR_LEAF_FRESNEL"),
            impostor_crown_shade: float("SOMNIUM_IMPOSTOR_CROWN_SHADE", d.impostor_crown_shade, |v| (0.0..=4.0).contains(&v)),
            steady_streaks: on("SOMNIUM_STEADY_STREAKS"),
            living_faces: on("SOMNIUM_LIVING_FACES"),
            body_march: on("SOMNIUM_BODY_MARCH"),
            dry_ground: on("SOMNIUM_DRY_GROUND"),
            impostor_crown_sky: on("SOMNIUM_IMPOSTOR_CROWN_SKY"),
            room_mirror: on("SOMNIUM_ROOM_MIRROR"),
            mirror_bounce: on("SOMNIUM_MIRROR_BOUNCE"),
            cloud_haze: on("SOMNIUM_CLOUD_HAZE"),
            heap_underside: on("SOMNIUM_HEAP_UNDERSIDE"),
            wet_shore: float("SOMNIUM_WET_SHORE", d.wet_shore, |v| (0.0..=1.0).contains(&v)),
            water_nets: float("SOMNIUM_WATER_NETS", d.water_nets, |v| (0.0..=1.0).contains(&v)),
            day_flames: float("SOMNIUM_DAY_FLAMES", d.day_flames, |v| (0.0..=1.0).contains(&v)),
            smoke_by_night: on("SOMNIUM_SMOKE_BY_FIRE"),
            smoke_roofed: on("SOMNIUM_SMOKE_ROOFED"),
            smoke_plume: on("SOMNIUM_SMOKE_PLUME"),
            soft_puffs: on("SOMNIUM_SOFT_PUFFS"),
            hiz_whole: on("SOMNIUM_HIZ_WHOLE"),
            gi_ground_roof: on("SOMNIUM_GI_GROUND_ROOF"),
            night_fill: float("SOMNIUM_NIGHT_FILL", d.night_fill, |v| (0.0..=16.0).contains(&v)),
            cliff_true: on("SOMNIUM_CLIFF_TRUE"),
            from_eye: on("SOMNIUM_FROM_EYE"),
            calm_glints: on("SOMNIUM_CALM_GLINTS"),
            grass_far: on("SOMNIUM_GRASS_FAR"),
            sun_close: on("SOMNIUM_SUN_CLOSE"),
            lamp_memory: std::env::var("SOMNIUM_LAMP_MEMORY").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            gi_every: std::env::var("SOMNIUM_GI_EVERY").ok().and_then(|v| v.parse().ok()).filter(|n| (1..=4).contains(n)).unwrap_or(1),
            gi_second_bounce: float("SOMNIUM_GI_SECOND_BOUNCE", d.gi_second_bounce, |v| (0.0..=1.0).contains(&v)),
            lamp_soft: float("SOMNIUM_LAMP_SOFT", d.lamp_soft, |v| (0.0..=1.0).contains(&v)),
            local_exposure: float("SOMNIUM_LOCAL_EXPOSURE", d.local_exposure, |v| (0.0..=1.0).contains(&v)),
        }
    }

    /// True when the water draws its banks (water.wgsl `fs_shore`).
    pub fn shore(&self) -> bool {
        self.wet_shore > 0.0 || self.water_nets > 0.0
    }

    /// True when some shader's text differs from the default's (the format and the cube change only textures).
    pub fn changes_shaders(&self) -> bool {
        let d = Self::default();
        self.mie_scale != d.mie_scale || self.mie_g != d.mie_g || self.gi_hit_sky != d.gi_hit_sky || self.gtao_rgba16f
            || self.gi_sky_traced || self.gi_contact || self.night_traced
            || self.fog_traced || self.fog_sky_traced
            || self.gi_speck_step != d.gi_speck_step || self.gi_firefly_ratio != d.gi_firefly_ratio || self.gi_plane_test
            || self.mirror_bounce || self.terrain_morph_fix || self.fog_traced_far || self.sun_clip || self.impostor_leaf_fresnel || self.impostor_crown_shade != d.impostor_crown_shade || self.steady_streaks || self.living_faces || self.body_march || self.dry_ground || self.impostor_crown_sky || self.room_mirror || self.cloud_haze || self.heap_underside
            || self.shore() || self.from_eye || self.calm_glints || self.grass_far || self.sun_close || self.lamp_memory > 0 || self.gi_every > 1 || self.gi_second_bounce > 0.0 || self.lamp_soft > 0.0 || self.local_exposure > 0.0 || self.day_flames > 0.0 || self.smoke_by_night || self.soft_puffs || self.smoke_roofed || self.hiz_whole || self.gi_ground_roof || self.night_fill > 0.0 || self.cliff_true
    }

    /// One line for the log and the shader fingerprint.
    pub fn summary(&self) -> String {
        let gi_scale = std::env::var("SOMNIUM_GI_SCALE").unwrap_or_else(|_| "2 (default)".into());
        format!(
            "mie_scale {} mie_g {} gi_hit_sky {} gtao {} env_cube {} gi_scale {} planet_air {} gi_sky_traced {} gi_contact {} night_traced {} fog_traced {} fog_sky_traced {} gi_bounce_frames {:?} gi_speck_step {} gi_firefly_ratio {} gi_plane_test {} terrain_morph_fix {} fog_traced_far {} sun_clip {} impostor_leaf_fresnel {} impostor_crown_shade {} steady_streaks {} living_faces {} body_march {} dry_ground {} impostor_crown_sky {} room_mirror {} mirror_bounce {} cloud_haze {} heap_underside {} wet_shore {} water_nets {} day_flames {} cliff_true {} from_eye {} calm_glints {} grass_far {} sun_close {} lamp_memory {} gi_second_bounce {} lamp_soft {} local_exposure {} smoke_by_night {} night_fill {} smoke_roofed {} hiz_whole {} gi_ground_roof {} smoke_plume {} soft_puffs {}",
            self.mie_scale,
            self.mie_g,
            self.gi_hit_sky,
            if self.gtao_rgba16f { "rgba16f" } else { "rgba8" },
            self.env_cube,
            gi_scale.trim(),
            self.planet_air,
            self.gi_sky_traced,
            self.gi_contact,
            self.night_traced,
            self.fog_traced,
            self.fog_sky_traced,
            self.gi_bounce_frames,
            self.gi_speck_step,
            self.gi_firefly_ratio,
            self.gi_plane_test,
            self.terrain_morph_fix,
            self.fog_traced_far,
            self.sun_clip,
            self.impostor_leaf_fresnel,
            self.impostor_crown_shade,
            self.steady_streaks,
            self.living_faces,
            self.body_march,
            self.dry_ground,
            self.impostor_crown_sky,
            self.room_mirror,
            self.mirror_bounce,
            self.cloud_haze,
            self.heap_underside,
            self.wet_shore,
            self.water_nets,
            self.day_flames,
            self.cliff_true,
            self.from_eye,
            self.calm_glints,
            self.grass_far,
            self.sun_close,
            self.lamp_memory,
            self.gi_second_bounce,
            self.lamp_soft,
            self.local_exposure,
            self.smoke_by_night,
            self.night_fill,
            self.smoke_roofed,
            self.hiz_whole,
            self.gi_ground_roof,
            self.smoke_plume,
            self.soft_puffs
        )
    }

    /// A composed module's text with these values in place of the defaults; borrowed when nothing changes.
    pub fn tune<'a>(&self, module: &str, text: &'a str) -> Cow<'a, str> {
        if !self.changes_shaders() {
            return Cow::Borrowed(text);
        }
        let d = Self::default();
        let mut out = text.to_string();
        if self.mie_scale != d.mie_scale {
            // In f64, so 25 prints as 0.0999 and not as the f32 product's 0.09990001.
            let scaled = |base: f64| (base * f64::from(self.mie_scale)) as f32;
            out = out.replace(MIE_SCATTERING, &format!("const MIE_SCATTERING: f32 = {:?};", scaled(3.996e-3)));
            out = out.replace(MIE_EXTINCTION, &format!("const MIE_EXTINCTION: f32 = {:?};", scaled(4.4e-3)));
        }
        if self.mie_g != d.mie_g {
            out = out.replace(MIE_G, &format!("const MIE_G: f32 = {:?};", self.mie_g));
        }
        if self.gi_hit_sky != d.gi_hit_sky {
            out = out.replace(GI_HIT_SKY, &format!("const GI_HIT_SKY: f32 = {:?};", self.gi_hit_sky));
        }
        for (on, line) in [
            (self.gi_sky_traced, GI_SKY_TRACED),
            (self.gi_contact, GI_CONTACT_BOUNCE),
            (self.night_traced, NIGHT_TRACED),
            (self.smoke_by_night, SMOKE_BY_NIGHT),
            (self.soft_puffs, SOFT_PUFFS),
            (self.hiz_whole, HIZ_WHOLE),
            (self.gi_ground_roof, GI_GROUND_ROOF),
            (self.fog_traced, FOG_SUN_TRACED),
            (self.fog_sky_traced, FOG_SKY_TRACED),
            (self.gi_plane_test, GI_PLANE_TEST),
            (self.terrain_morph_fix, TERRAIN_MORPH_FIX),
            (self.fog_traced_far, FOG_TRACED_FAR),
            (self.sun_clip, SUN_CLIP),
            (self.impostor_leaf_fresnel, IMPOSTOR_LEAF_FRESNEL),
            (self.steady_streaks, STEADY_STREAKS),
            (self.living_faces, LIVING_FACES),
            (self.body_march, BODY_MARCH),
            (self.dry_ground, DRY_GROUND),
            (self.impostor_crown_sky, IMPOSTOR_CROWN_SKY),
            (self.room_mirror, ROOM_MIRROR),
            (self.mirror_bounce, MIRROR_BOUNCE),
            (self.cloud_haze, CLOUD_HAZE),
            (self.heap_underside, HEAP_UNDERSIDE),
            (self.cliff_true, CLIFF_TRUE),
            (self.from_eye, FROM_EYE),
            (self.calm_glints, CALM_GLINTS),
            (self.grass_far, GRASS_FAR),
            (self.sun_close, SUN_CLOSE),
        ] {
            if on {
                out = out.replace(line, &line.replace("false", "true"));
            }
        }
        if self.gi_every > 1 {
            out = out.replace(GI_EVERY, &format!("const GI_EVERY: u32 = {}u;", self.gi_every));
        }
        if self.lamp_memory > 0 {
            out = out.replace(LAMP_MEMORY, &format!("const LAMP_MEMORY: u32 = {}u;", self.lamp_memory));
        }
        if self.impostor_crown_shade != d.impostor_crown_shade {
            out = out.replace(IMPOSTOR_CROWN_SHADE, &format!("const IMPOSTOR_CROWN_SHADE: f32 = {:?};", self.impostor_crown_shade));
        }
        for (value, name, line) in [(self.wet_shore, "WET_SHORE", WET_SHORE), (self.water_nets, "WATER_NETS", WATER_NETS), (self.day_flames, "DAY_FLAMES", DAY_FLAMES), (self.night_fill, "NIGHT_FILL", NIGHT_FILL),
            (self.gi_second_bounce, "GI_SECOND_BOUNCE", GI_SECOND_BOUNCE), (self.lamp_soft, "LAMP_SOFT", LAMP_SOFT), (self.local_exposure, "LOCAL_EXPOSURE", LOCAL_EXPOSURE)] {
            if value > 0.0 {
                out = out.replace(line, &format!("const {name}: f32 = {value:?};"));
            }
        }
        if self.gi_speck_step != d.gi_speck_step {
            out = out.replace(SPECK_STEP, &format!("const SPECK_STEP: i32 = {};", self.gi_speck_step));
        }
        if self.gi_firefly_ratio != d.gi_firefly_ratio {
            out = out.replace(FIREFLY_RATIO, &format!("const FIREFLY_RATIO: f32 = {:?};", self.gi_firefly_ratio));
        }
        // Only GTAO's own targets: other passes keep their rgba8 storage.
        if self.gtao_rgba16f && module == "gtao.wgsl" {
            out = out.replace(GTAO_STORAGE, "texture_storage_2d<rgba16float, write>");
        }
        Cow::Owned(out)
    }
}

static SWITCHES: LazyLock<LightSwitches> = LazyLock::new(|| {
    let switches = LightSwitches::from_env();
    let defaults = switches == LightSwitches::default();
    tracing::info!(defaults, "light switches: {}", switches.summary());
    switches
});

/// This launch's switches (read and logged once).
pub fn get() -> &'static LightSwitches {
    &SWITCHES
}

#[cfg(test)]
mod tests {
    use super::*;

    const ATMOSPHERE: &str = include_str!("shaders/atmosphere.wgsl");
    const RESTIR_GI: &str = include_str!("shaders/restir_gi.wgsl");
    const GTAO: &str = include_str!("shaders/gtao.wgsl");
    const SHADING: &str = include_str!("shaders/shading.wgsl");
    const VOLUMETRIC: &str = include_str!("shaders/volumetric.wgsl");
    const GI_ACCUMULATE: &str = include_str!("shaders/gi_accumulate.wgsl");
    const TERRAIN_MORPH: &str = include_str!("shaders/terrain_morph.wgsl");
    const POSTPROCESS: &str = include_str!("shaders/postprocess.wgsl");
    const CLOUDS: &str = include_str!("shaders/clouds.wgsl");
    const WATER: &str = include_str!("shaders/water.wgsl");

    #[test]
    fn each_replaced_line_is_in_its_shader() {
        assert_eq!(ATMOSPHERE.matches(MIE_SCATTERING).count(), 1);
        assert_eq!(ATMOSPHERE.matches(MIE_EXTINCTION).count(), 1);
        assert_eq!(ATMOSPHERE.matches(MIE_G).count(), 1);
        assert_eq!(RESTIR_GI.matches(GI_HIT_SKY).count(), 1);
        assert_eq!(GTAO.matches(GTAO_STORAGE).count(), 2, "GTAO's raw and denoised targets");
        assert_eq!(RESTIR_GI.matches(GI_SKY_TRACED).count(), 1);
        assert_eq!(RESTIR_GI.matches(GI_GROUND_ROOF).count(), 1);
        assert_eq!(SHADING.matches(GI_CONTACT_BOUNCE).count(), 1);
        assert_eq!(SHADING.matches(NIGHT_TRACED).count(), 1);
        assert_eq!(VOLUMETRIC.matches(FOG_SUN_TRACED).count(), 1);
        assert_eq!(VOLUMETRIC.matches(FOG_SKY_TRACED).count(), 1);
        assert_eq!(GI_ACCUMULATE.matches(SPECK_STEP).count(), 1);
        assert_eq!(GI_ACCUMULATE.matches(FIREFLY_RATIO).count(), 1);
        assert_eq!(RESTIR_GI.matches(GI_PLANE_TEST).count(), 1);
        assert_eq!(TERRAIN_MORPH.matches(TERRAIN_MORPH_FIX).count(), 1);
        assert_eq!(VOLUMETRIC.matches(FOG_TRACED_FAR).count(), 1);
        assert_eq!(POSTPROCESS.matches(SUN_CLIP).count(), 1);
        assert_eq!(SHADING.matches(IMPOSTOR_LEAF_FRESNEL).count(), 1);
        assert_eq!(SHADING.matches(IMPOSTOR_CROWN_SHADE).count(), 1);
        assert_eq!(SHADING.matches(STEADY_STREAKS).count(), 1);
        assert_eq!(SHADING.matches(LIVING_FACES).count(), 1);
        assert_eq!(SHADING.matches(BODY_MARCH).count(), 1);
        assert_eq!(include_str!("shaders/brdf.wgsl").matches(DRY_GROUND).count(), 1);
        assert_eq!(SHADING.matches(ROOM_MIRROR).count(), 1);
        assert_eq!(SHADING.matches(MIRROR_BOUNCE).count(), 1);
        assert_eq!(SHADING.matches(IMPOSTOR_CROWN_SKY).count(), 1);
        assert_eq!(CLOUDS.matches(CLOUD_HAZE).count(), 1);
        assert_eq!(CLOUDS.matches(HEAP_UNDERSIDE).count(), 1);
        assert_eq!(WATER.matches(WET_SHORE).count(), 1);
        assert_eq!(WATER.matches(WATER_NETS).count(), 1);
        assert_eq!(include_str!("shaders/particle.wgsl").matches(DAY_FLAMES).count(), 1);
        assert_eq!(include_str!("shaders/particle.wgsl").matches(SMOKE_BY_NIGHT).count(), 1);
        assert_eq!(include_str!("shaders/particle.wgsl").matches(SOFT_PUFFS).count(), 1);
        assert_eq!(include_str!("shaders/hiz_read.wgsl").matches(HIZ_WHOLE).count(), 1);
        assert_eq!(SHADING.matches(NIGHT_FILL).count(), 1);
        assert_eq!(SHADING.matches(CALM_GLINTS).count(), 1);
        assert_eq!(include_str!("shaders/grass_blade.wgsl").matches(GRASS_FAR).count(), 1);
        assert_eq!(include_str!("shaders/restir_di.wgsl").matches(SUN_CLOSE).count(), 1);
        assert_eq!(SHADING.matches(LAMP_MEMORY).count(), 1);
        assert_eq!(RESTIR_GI.matches(GI_EVERY).count(), 1);
        assert_eq!(SHADING.matches(LAMP_SOFT).count(), 1);
        assert_eq!(POSTPROCESS.matches(LOCAL_EXPOSURE).count(), 1);
        assert_eq!(RESTIR_GI.matches(GI_SECOND_BOUNCE).count(), 1);
        for (name, text) in [("shading", SHADING), ("visibility", include_str!("shaders/visibility.wgsl")),
            ("velocity", include_str!("shaders/velocity.wgsl")), ("transparent", include_str!("shaders/transparent.wgsl"))] {
            assert_eq!(text.matches(FROM_EYE).count(), 1, "{name}");
        }
        assert_eq!(include_str!("shaders/terrain_material.wgsl").matches(CLIFF_TRUE).count(), 1);
    }

    #[test]
    fn the_defaults_leave_every_shader_as_it_was() {
        let d = LightSwitches::default();
        assert!(!d.changes_shaders());
        assert!(matches!(d.tune("atmosphere.wgsl", ATMOSPHERE), Cow::Borrowed(_)));
    }

    #[test]
    fn the_values_land_in_the_text() {
        let s = LightSwitches { mie_scale: 25.0, mie_g: 0.7, gi_hit_sky: 0.5, gtao_rgba16f: true, ..Default::default() };
        let atmosphere = s.tune("atmosphere.wgsl", ATMOSPHERE);
        assert!(atmosphere.contains("const MIE_SCATTERING: f32 = 0.0999;"));
        assert!(atmosphere.contains("const MIE_EXTINCTION: f32 = 0.11;"));
        assert!(atmosphere.contains("const MIE_G: f32 = 0.7;"));
        assert!(s.tune("restir_gi.wgsl", RESTIR_GI).contains("const GI_HIT_SKY: f32 = 0.5;"));
        let gtao = s.tune("gtao.wgsl", GTAO);
        assert_eq!(gtao.matches("texture_storage_2d<rgba16float, write>").count(), 2);
        assert!(!gtao.contains(GTAO_STORAGE));
        let lit = LightSwitches {
            gi_sky_traced: true,
            gi_contact: true,
            night_traced: true,
            fog_traced: true,
            fog_sky_traced: true,
            gi_speck_step: 3,
            gi_every: 2,
            gi_firefly_ratio: 4.0,
            gi_plane_test: true,
            terrain_morph_fix: true,
            fog_traced_far: true,
            steady_streaks: true,
            living_faces: true,
            body_march: true,
            dry_ground: true,
            impostor_crown_sky: true,
            room_mirror: true,
            mirror_bounce: true,
            cloud_haze: true,
            heap_underside: true,
            wet_shore: 0.8,
            water_nets: 1.0,
            ..Default::default()
        };
        let water = lit.tune("water.wgsl", WATER);
        assert!(water.contains("const WET_SHORE: f32 = 0.8;") && water.contains("const WATER_NETS: f32 = 1.0;"));
        assert!(lit.changes_shaders());
        let clouds = lit.tune("clouds.wgsl", CLOUDS);
        assert!(clouds.contains("const CLOUD_HAZE: bool = true;") && clouds.contains("const HEAP_UNDERSIDE: bool = true;"));
        let gi = lit.tune("restir_gi.wgsl", RESTIR_GI);
        assert!(gi.contains("const GI_SKY_TRACED: bool = true;"));
        assert!(gi.contains("const GI_PLANE_TEST: bool = true;"));
        assert!(gi.contains("const GI_EVERY: u32 = 2u;"));
        let acc = lit.tune("gi_accumulate.wgsl", GI_ACCUMULATE);
        assert!(acc.contains("const SPECK_STEP: i32 = 3;") && acc.contains("const FIREFLY_RATIO: f32 = 4.0;"));
        let fog = lit.tune("volumetric.wgsl", VOLUMETRIC);
        assert!(fog.contains("const FOG_TRACED_FAR: bool = true;"));
        assert!(lit.tune("terrain_morph.wgsl", TERRAIN_MORPH).contains("const TERRAIN_MORPH_FIX: bool = true;"));
        assert!(fog.contains("const FOG_SUN_TRACED: bool = true;") && fog.contains("const FOG_SKY_TRACED: bool = true;"));
        let shading = lit.tune("shading.wgsl", SHADING);
        assert!(shading.contains("const GI_CONTACT_BOUNCE: bool = true;") && shading.contains("const NIGHT_TRACED: bool = true;"));
        // Another pass's rgba8 storage is not GTAO's.
        assert_eq!(s.tune("other.wgsl", GTAO_STORAGE), GTAO_STORAGE);
    }
}
