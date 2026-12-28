//! A map of the local snowline (sunscar-photoreal, 7 Nov 2026): metres above sea level per cell, which snow.wgsl
//! reads where it covers (the High Eld's shade-driven snowline from sunscar-biomes); the look's own snowline holds
//! everywhere else.
//!
//! The file: `SNOWLN01`, then little-endian u32 width, u32 height, f32 x0, f32 z0 (scene metres of cell (0, 0)'s
//! corner), f32 cell size in metres, f32 reserved, then width x height f32 snowlines, row by row along +Z.

/// A parsed snowline map.
#[derive(Debug, Clone, PartialEq)]
pub struct SnowMap {
    pub width: u32,
    pub height: u32,
    pub x0: f32,
    pub z0: f32,
    pub cell: f32,
    pub metres: Vec<f32>,
    /// What the weather laid down itself, on any land.
    pub fallen: Fallen,
}

/// A cover the weather lays and takes away again (sky, 26 Dec 2026): a hill town's light snow, soot in the desert.
/// snow_deep.wgsl's `snow_fallen` lays it by the rules of deep winter's snow; none by default, and then nothing asks.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Fallen {
    /// Its colour (albedo), and how much of it lies at 60 m above the sea, 0..1.
    pub colour: [f32; 3],
    pub lies: f32,
    /// The share more of it that lies per metre of height.
    pub rise: f32,
    /// Metres from the eye it reaches (it thins out over the outer half).
    pub reach: f32,
    /// How far the sun and the warm ground eat it, 0..1: 1 a thin snow in patches, 0 what does not melt.
    pub melt: f32,
    /// How thickly everything that faces up glitters in the sun, 0..1 (fallen glass), whether or not it is covered.
    pub glitter: f32,
    /// Crystals in the air: a ring round the sun on the open sky. Above 0 ice, 22 degrees with its two false suns; below 0
    /// glass, 37 degrees; the size says how thick.
    pub ring: f32,
}

impl Fallen {
    /// How much lies at a height, beside the eye.
    fn at(&self, y: f32) -> f32 {
        if self.lies <= 0.0 { 0.0 } else { (self.lies * (1.0 + ((y - 60.0) * self.rise).clamp(-0.4, 1.2))).clamp(0.0, 1.0) }
    }

    /// snow.wgsl's p6 and p7.
    #[must_use]
    pub fn words(&self) -> [f32; 8] {
        let [r, g, b] = self.colour;
        [r, g, b, self.lies, self.rise, self.reach, self.melt, self.glitter]
    }
}

/// `SOMNIUM_DEEP_SNOW=1`: the winter country's snow (snow_deep.wgsl, define DEEP_SNOW) wherever a snowline map puts its
/// line 500 m and more under the ground. Off unless set: the shader's text is then as it was.
pub fn deep_on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_DEEP_SNOW").as_deref().map(str::trim) == Ok("1"));
    *ON
}

impl SnowMap {
    /// How deep in snow (or the weather's own cover) the ground at `(x, y, z)` stands, 0..1: snow_deep.wgsl's
    /// `snow_deep`, from the nearest cell.
    #[must_use]
    pub fn deep(&self, x: f32, y: f32, z: f32) -> f32 {
        self.winter(x, y, z).max(self.fallen.at(y))
    }

    /// The same as light finds it: a dark cover sends little on.
    #[must_use]
    pub fn bright(&self, x: f32, y: f32, z: f32) -> f32 {
        self.winter(x, y, z).max(self.fallen.at(y) * (self.fallen.colour[1] / 0.8).min(1.0))
    }

    fn winter(&self, x: f32, y: f32, z: f32) -> f32 {
        let (i, j) = (((x - self.x0) / self.cell).floor(), ((z - self.z0) / self.cell).floor());
        if i < 0.0 || j < 0.0 || i >= self.width as f32 || j >= self.height as f32 {
            return 0.0;
        }
        let line = self.metres[j as usize * self.width as usize + i as usize];
        let t = ((y - line - 500.0) / 300.0).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Metres from `(x, z)` to the map, 0 on it: nearer to the eye than that no ground is winter's. 0 everywhere while
    /// the weather's own cover lies.
    #[must_use]
    pub fn away(&self, x: f32, z: f32) -> f32 {
        if self.fallen.lies > 0.0 || self.fallen.glitter > 0.0 {
            return 0.0;
        }
        let off = |at: f32, from: f32, cells: u32| (from - at).max(at - from - cells as f32 * self.cell).max(0.0);
        off(x, self.x0, self.width).hypot(off(z, self.z0, self.height))
    }
}

/// The player's boot prints in what lies (snow_deep.wgsl `snow_tracks`): a ring of `PRINT_SIDE` x `PRINT_SIDE` cells of
/// `PRINT_CELL` metres, one print of four floats to a cell, after the snowlines in the map's buffer. A print goes when
/// another falls in its cell, or in one a whole ring (64 m) away.
pub const PRINT_SIDE: usize = 128;
pub const PRINT_CELL: f32 = 0.5;

/// Where in the ring the print at `(x, z)` goes, in floats.
#[must_use]
pub fn print_slot(x: f32, z: f32) -> usize {
    let cell = |v: f32| ((v / PRINT_CELL).floor() as i64).rem_euclid(PRINT_SIDE as i64) as usize;
    (cell(z) * PRINT_SIDE + cell(x)) * 4
}

const MAGIC: &[u8; 8] = b"SNOWLN01";
const HEADER: usize = 32;

/// Read a snowline map, refusing a wrong magic, a size the data does not fill exactly, or a cell that is not positive.
pub fn parse(bytes: &[u8]) -> Result<SnowMap, String> {
    if bytes.len() < HEADER || &bytes[..8] != MAGIC {
        return Err("not a snowline map (SNOWLN01)".into());
    }
    let word = |at: usize| [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]];
    let (width, height) = (u32::from_le_bytes(word(8)), u32::from_le_bytes(word(12)));
    let (x0, z0, cell) = (f32::from_le_bytes(word(16)), f32::from_le_bytes(word(20)), f32::from_le_bytes(word(24)));
    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        return Err(format!("size {width} x {height} out of range"));
    }
    if !(cell > 0.0 && cell.is_finite() && x0.is_finite() && z0.is_finite()) {
        return Err(format!("bad placement: x0 {x0}, z0 {z0}, cell {cell}"));
    }
    let count = width as usize * height as usize;
    if bytes.len() != HEADER + count * 4 {
        return Err(format!("{} bytes of data for {width} x {height}", bytes.len() - HEADER));
    }
    let metres = bytes[HEADER..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok(SnowMap { width, height, x0, z0, cell, metres, fallen: Fallen::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(width: u32, height: u32, cell: f32, data: &[f32]) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        for v in [width, height] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in [-100.0f32, 250.0, cell, 0.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn a_snowline_map_reads_back() {
        let map = parse(&file(2, 3, 16.0, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])).unwrap();
        assert_eq!((map.width, map.height, map.x0, map.z0, map.cell), (2, 3, -100.0, 250.0, 16.0));
        assert_eq!(map.metres, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn deep_winter_is_a_line_far_under_the_ground() {
        let map = parse(&file(2, 1, 16.0, &[-650.0, 1000.0])).unwrap();
        assert_eq!(map.deep(-90.0, 300.0, 255.0), 1.0);
        assert_eq!(map.deep(-80.0, 300.0, 255.0), 0.0);
        assert_eq!(map.deep(-101.0, 300.0, 255.0), 0.0);
        assert_eq!(map.deep(-90.0, 0.0, 255.0), 0.5);
    }

    #[test]
    fn the_way_to_the_map_is_none_on_it() {
        let map = parse(&file(2, 3, 16.0, &[0.0; 6])).unwrap();
        assert_eq!((map.away(-90.0, 260.0), map.away(-100.0, 298.0), map.away(-68.0, 250.0)), (0.0, 0.0, 0.0));
        assert_eq!((map.away(-110.0, 260.0), map.away(-58.0, 260.0), map.away(-90.0, 308.0)), (10.0, 10.0, 10.0));
        assert_eq!(map.away(-103.0, 246.0), 5.0);
    }

    #[test]
    fn what_the_weather_lays_lies_anywhere_and_costs_nothing_when_it_is_gone() {
        let mut map = parse(&file(2, 1, 16.0, &[-650.0, 1000.0])).unwrap();
        let (off, winter) = ((5000.0, 60.0, 5000.0), (-90.0, 300.0, 255.0));
        assert_eq!((map.deep(off.0, off.1, off.2), map.away(5000.0, 5000.0) > 4000.0), (0.0, true));
        map.fallen = Fallen { colour: [0.05, 0.05, 0.05], lies: 0.5, rise: 0.0025, reach: 4000.0, ..Fallen::default() };
        assert_eq!((map.deep(off.0, off.1, off.2), map.away(5000.0, 5000.0)), (0.5, 0.0));
        assert!(map.deep(0.0, 260.0, 9000.0) > 0.7, "more on high ground");
        assert_eq!(map.deep(winter.0, winter.1, winter.2), 1.0, "deep winter keeps its own");
        assert!(map.bright(off.0, off.1, off.2) < 0.04, "soot sends no snow's light on");
        assert_eq!(map.fallen.words(), [0.05, 0.05, 0.05, 0.5, 0.0025, 4000.0, 0.0, 0.0]);
        map.fallen = Fallen { glitter: 0.7, ..Fallen::default() };
        assert_eq!((map.deep(off.0, off.1, off.2), map.away(5000.0, 5000.0), map.fallen.words()[7]), (0.0, 0.0, 0.7), "glass glitters and covers nothing");
    }

    #[test]
    fn a_print_finds_its_cell_on_both_sides_of_the_origin() {
        assert_eq!(print_slot(0.2, 0.2), 0);
        assert_eq!(print_slot(0.7, 0.2), 4);
        assert_eq!(print_slot(-0.2, 0.2), 127 * 4);
        assert_eq!(print_slot(0.2, -0.2), 127 * 128 * 4);
        // The shader's `cell & 127` on the same numbers.
        for v in [-9000.3f32, -64.0, -0.5, 63.9, 8123.7] {
            assert_eq!(print_slot(v, 0.0) / 4, (((v * 2.0).floor() as i32) & 127) as usize, "{v}");
        }
        assert!(print_slot(63.9, 63.9) + 4 <= PRINT_SIDE * PRINT_SIDE * 4);
    }

    #[test]
    fn a_wrong_or_short_file_is_refused() {
        assert!(parse(b"SNOWLN02").is_err());
        assert!(parse(&file(2, 2, 16.0, &[1.0, 2.0, 3.0])).is_err());
        assert!(parse(&file(2, 1, 0.0, &[1.0, 2.0])).is_err());
        assert!(parse(&file(0, 1, 16.0, &[])).is_err());
    }
}
