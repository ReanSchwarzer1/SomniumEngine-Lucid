//! Streamed pictures only as sharp as their distance can show (`SOMNIUM_PICTURES_NEAR=1`, 2 Jan 2027).
//!
//! Every imported picture lay on the card with its whole mip chain, however far off it hung: at Monargent's square
//! 4,556 MiB, of which the eye could tell about 400, a city's 4K walls at 7.5 km among them. A streamed model's picture
//! now comes in at [`FIRST`] texels, the scan of what wears it (`app_picture_streaming.rs`) says how many it needs, and
//! the levels above come from the texture cache on a thread of their own or go again. A sampler picks its level by the
//! picture's size, so one that lacks only levels no pixel would have read looks the same.
//!
//! A picture that anything else holds too (a tree, a man, far ground read at a fixed level) stays whole.
use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{Receiver, Sender, channel};

/// The longest side a streamed picture comes in with, before anybody has asked how near it is.
const FIRST: u32 = 256;
/// No level below this is ever the top one.
const LEAST: u32 = 64;
/// Texels kept for a texel needed. 2: a level of room for anisotropy, the upscaler's mip bias and an oblique look.
const ROOM: f32 = 2.0;
/// A picture loses a level only where it would still have this much more than it needs: no swinging at the border.
const SLACK: f32 = 1.3;
/// Of the card's memory, what the game may fill: the rest is the desktop's, other programs' and the allocator's own gaps.
const OF_THE_CARD: (u64, u64) = (85, 100);
/// Streamed pictures never get less than this, in bytes, however small the card.
const LEAST_BYTES: u64 = 400 << 20;
/// The step by which pictures give up sharpness for a card too small for them all, and the least they are left with.
const STEP: f32 = 0.8;
const LEAST_SHARE: f32 = 0.05;
/// Files read at once, by number and by bytes, and the least a frame writes to the card while pictures are to come.
const READERS: usize = 16;
const READ_BYTES: u64 = 96 << 20;
const FRAME_BYTES: u64 = 8 << 20;

/// Off unless the game asks for it.
pub fn on() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("SOMNIUM_PICTURES_NEAR").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// Whether level `k` can be a BC7 picture's top one.
fn can_top((w, h): (u32, u32), k: u32) -> bool {
    let (w, h) = (w >> k, h >> k);
    w.min(h) >= LEAST && w % 4 == 0 && h % 4 == 0
}

/// How many levels a picture of `size` can do without and still have `texels` along its short side.
fn level_for(size: (u32, u32), texels: f32) -> u32 {
    let mut k = 0;
    while can_top(size, k + 1) && (size.0.min(size.1) >> (k + 1)) as f32 >= texels {
        k += 1;
    }
    k
}

/// Bytes the streamed pictures may take on a card of `card_mib`, when everything on it takes `used` and they `held` of it.
pub(crate) fn room_on(card_mib: u64, used: u64, held: u64) -> u64 {
    ((card_mib << 20) / OF_THE_CARD.1 * OF_THE_CARD.0).saturating_sub(used.saturating_sub(held)).max(LEAST_BYTES)
}

/// Texels kept for a texel needed: [`ROOM`] on a card that holds them all; on a smaller one the same lesser share for
/// every picture, until `bytes` of them fit. It grows again only where a tenth would stay free: no swinging.
fn share_for(mut share: f32, room: u64, bytes: impl Fn(f32) -> u64) -> f32 {
    while share > LEAST_SHARE && bytes(share) > room {
        share *= STEP;
    }
    while share < ROOM && bytes((share / STEP).min(ROOM)) <= room / 10 * 9 {
        share = (share / STEP).min(ROOM);
    }
    share
}

/// Levels that a picture of `size` without its first `top` lacks for `texels` along its short side: what the eye could
/// see of it, were it looking.
fn lacks(size: (u32, u32), top: u32, texels: f32) -> u32 {
    top.saturating_sub(level_for(size, texels))
}

/// How many levels a picture of `size` is brought in without.
pub(crate) fn first_level(size: (u32, u32)) -> u32 {
    let mut k = 0;
    while can_top(size, k + 1) && size.0.max(size.1) >> k > FIRST {
        k += 1;
    }
    k
}

pub(crate) struct Held {
    pub key: [u8; 32],
    pub alpha: bool,
    pub size: (u32, u32),
    /// Levels left out, and how many it should lack.
    pub top: u32,
    pub want: u32,
    pub whole: bool,
    /// Its finer levels are being read or written.
    pub coming: bool,
    pub texture: wgpu::Texture,
}

impl Held {
    fn bytes_from(&self, top: u32) -> u64 {
        u64::from(self.size.0 >> top) * u64::from(self.size.1 >> top) * 4 / 3
    }
}

struct Coming {
    slot: i32,
    key: [u8; 32],
    top: u32,
    bytes: u64,
    levels: Vec<Vec<u8>>,
    /// Made when its first rows are written; the level and the block row to write next.
    texture: Option<wgpu::Texture>,
    at: (usize, u32),
}

pub(crate) struct Pictures {
    held: HashMap<i32, Held>,
    /// Texels kept for a texel needed ([`share_for`]).
    share: f32,
    /// Pictures softer than a pixel shows at the last round's end, and the most levels one of them lacked.
    soft: (usize, u32),
    wanted: Vec<i32>,
    coming: VecDeque<Coming>,
    reading: usize,
    /// Bytes read or being read that are not on the card yet.
    flying: u64,
    done: (Sender<(Coming, bool)>, Receiver<(Coming, bool)>),
}

impl Default for Pictures {
    fn default() -> Self {
        Self { held: HashMap::new(), share: ROOM, soft: (0, 0), wanted: Vec::new(), coming: VecDeque::new(), reading: 0, flying: 0, done: channel() }
    }
}

/// A picture on the card with its levels from `top` on, empty.
pub(crate) fn make(device: &wgpu::Device, size: (u32, u32), top: u32, levels: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Scene Texture (BC7)"),
        size: wgpu::Extent3d { width: size.0 >> top, height: size.1 >> top, depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// A level's size in whole blocks of texels.
fn blocks_of(size: (u32, u32), k: u32) -> wgpu::Extent3d {
    let side = |s: u32| (s >> k).max(1).div_ceil(4) * 4;
    wgpu::Extent3d { width: side(size.0), height: side(size.1), depth_or_array_layers: 1 }
}

impl Pictures {
    pub fn hold(&mut self, slot: i32, held: Held) {
        self.held.insert(slot, held);
    }

    pub fn let_go(&mut self, slot: i32) {
        self.held.remove(&slot);
    }

    /// Something whose distance nobody measures wears this picture too: all of it, from now on.
    pub fn whole(&mut self, slot: i32) {
        if let Some(held) = self.held.get_mut(&slot).filter(|held| !held.whole) {
            (held.whole, held.want) = (true, 0);
            self.wanted.push(slot);
        }
    }

    /// What the scan found: how many texels a picture needs along the unit of its coordinates; one it does not name is
    /// worn by nothing that stands near. `room`: the bytes they may take, where the card's size is known. The second
    /// number, what the eye has of it now, only tells how many pictures came too late ("softer than a pixel shows").
    pub fn want(&mut self, texels: &HashMap<i32, [f32; 2]>, room: Option<u64>) {
        self.wanted.clear();
        let needed = |slot: &i32| texels.get(slot).map_or(0.0, |t| t[0]);
        let late = self.held.iter().filter_map(|(slot, h)| Some(lacks(h.size, h.top, texels.get(slot)?[1])).filter(|&n| n > 0));
        let soft = late.fold((0_usize, 0_u32), |(count, most), n| (count + 1, most.max(n)));
        if soft != self.soft {
            tracing::info!(pictures = soft.0, levels = soft.1, "Pictures softer than a pixel shows");
            self.soft = soft;
        }
        let bytes = |share: f32| {
            let top = |slot, h: &Held| if h.whole { h.top } else { level_for(h.size, needed(slot) * share) };
            self.held.iter().map(|(slot, h)| h.bytes_from(top(slot, h))).sum()
        };
        let share = room.map_or(ROOM, |room| share_for(self.share, room, bytes));
        if share != self.share {
            tracing::info!(share, room_mib = room.map(|r| r >> 20), "Pictures: texels kept for a texel needed (a small card: under 2)");
            self.share = share;
        }
        for (&slot, held) in &mut self.held {
            if !held.whole {
                let needed = needed(&slot) * share;
                let (sharp, soft) = (level_for(held.size, needed), level_for(held.size, needed * SLACK));
                held.want = if sharp < held.top { sharp } else { soft.max(held.top) };
            }
            if held.want != held.top {
                self.wanted.push(slot);
            }
        }
        // Taken from the end: first what goes (it makes room), then what lacks the most.
        let held = &self.held;
        self.wanted.sort_by_key(|slot| held.get(slot).map_or(0, |h| i64::from(h.top) - i64::from(h.want)).unsigned_abs());
        self.wanted.sort_by_key(|slot| held.get(slot).is_some_and(|h| h.want > h.top));
    }

    /// Pictures that still lack levels they should have.
    pub fn waiting(&self) -> usize {
        self.held.values().filter(|held| held.want < held.top).count()
    }

    /// (pictures, MiB on the card, MiB were they all whole, still to come)
    pub fn told(&self) -> (usize, u64, u64, usize) {
        let sum = |top: fn(&Held) -> u32| self.held.values().map(|h| h.bytes_from(top(h))).sum::<u64>() >> 20;
        (self.held.len(), sum(|h| h.top), sum(|_| 0), self.waiting())
    }

    /// Bytes on the card.
    pub fn bytes(&self) -> u64 {
        self.held.values().map(|h| h.bytes_from(h.top)).sum()
    }

    /// Once a frame, before anything draws: the new views of the slots whose picture was traded.
    pub fn step(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) -> Vec<(i32, wgpu::TextureView)> {
        let mut traded = Vec::new();
        for (job, read) in self.done.1.try_iter().collect::<Vec<_>>() {
            self.reading -= 1;
            if read {
                self.coming.push_back(job);
                continue;
            }
            self.flying -= job.bytes;
            if let Some(held) = self.held.get_mut(&job.slot).filter(|held| held.key == job.key) {
                // Its file is gone from the cache: it stays as it is, and is not asked for again.
                tracing::warn!("a picture's finer levels did not read from the texture cache; it stays coarse");
                (held.coming, held.whole, held.want) = (false, true, held.top);
            }
        }
        // Much to come (a start, a jump) goes faster, and ever slower towards its end.
        let to_come: u64 = self.held.values().filter(|h| h.want < h.top).map(|h| h.bytes_from(h.want)).sum();
        let mut room = FRAME_BYTES.max(to_come / 16);
        while room > 0 && let Some(job) = self.coming.front_mut() {
            let Some(held) = self.held.get_mut(&job.slot).filter(|held| held.key == job.key) else {
                self.flying -= job.bytes;
                self.coming.pop_front();
                continue;
            };
            let count = job.levels.len() as u32;
            let texture = job.texture.get_or_insert_with(|| make(device, held.size, job.top, count, held.texture.format()));
            let (level, row) = job.at;
            let whole = blocks_of(held.size, job.top + level as u32);
            let (pitch, rows) = (whole.width * 4, whole.height / 4);
            let n = (u32::try_from(room / u64::from(pitch)).unwrap_or(u32::MAX)).clamp(1, rows - row);
            let from = (row * pitch) as usize;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d { x: 0, y: row * 4, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &job.levels[level][from..from + (n * pitch) as usize],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: Some(n) },
                wgpu::Extent3d { height: n * 4, ..whole },
            );
            room = room.saturating_sub(u64::from(n * pitch));
            job.at = if row + n < rows { (level, row + n) } else { (level + 1, 0) };
            if job.at.0 == job.levels.len() {
                let texture = job.texture.take().expect("made above");
                traded.push((job.slot, texture.create_view(&wgpu::TextureViewDescriptor::default())));
                (held.texture, held.top, held.coming) = (texture, job.top, false);
                self.flying -= job.bytes;
                self.coming.pop_front();
            }
        }
        let mut left = Vec::new();
        while let Some(slot) = self.wanted.pop() {
            let Some(held) = self.held.get_mut(&slot).filter(|held| held.want != held.top) else { continue };
            if held.coming {
                left.push(slot);
            } else if held.want > held.top {
                let levels = held.texture.mip_level_count() - (held.want - held.top);
                let texture = make(device, held.size, held.want, levels, held.texture.format());
                for level in 0..levels {
                    let at = |texture, mip_level| wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    };
                    encoder.copy_texture_to_texture(
                        at(&held.texture, level + held.want - held.top),
                        at(&texture, level),
                        blocks_of(held.size, held.want + level),
                    );
                }
                traded.push((slot, texture.create_view(&wgpu::TextureViewDescriptor::default())));
                (held.texture, held.top) = (texture, held.want);
            } else if self.reading + self.coming.len() < READERS && (self.flying == 0 || self.flying + held.bytes_from(held.want) <= READ_BYTES) {
                held.coming = true;
                self.reading += 1;
                let bytes = held.bytes_from(held.want);
                self.flying += bytes;
                let (send, key, alpha, size, top) = (self.done.0.clone(), held.key, held.alpha, held.size, held.want);
                std::thread::spawn(move || {
                    let levels = crate::imported_bc::load_from(&key, size.0, size.1, alpha, top as usize);
                    let read = levels.is_some();
                    let levels = levels.unwrap_or_default();
                    let _ = send.send((Coming { slot, key, top, bytes, levels, texture: None, at: (0, 0) }, read));
                });
            } else {
                left.push(slot);
                break;
            }
        }
        self.wanted.extend(left.into_iter().rev());
        traded
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_keeps_what_it_needs_and_no_more() {
        assert_eq!(level_for((4096, 4096), 4096.0), 0);
        assert_eq!(level_for((4096, 4096), 2049.0), 0);
        assert_eq!(level_for((4096, 4096), 2048.0), 1);
        assert_eq!(level_for((4096, 4096), 0.0), 6, "never under 64 texels");
        assert_eq!(level_for((4096, 256), 200.0), 0, "the short side counts");
        assert_eq!(level_for((1000, 1000), 0.0), 1, "500 is whole blocks, 250 is not");
        assert_eq!(first_level((4096, 4096)), 4);
        assert_eq!(first_level((256, 128)), 0);
        assert_eq!(lacks((4096, 4096), 2, 1024.0), 0, "as many texels as pixels: nobody can tell");
        assert_eq!(lacks((4096, 4096), 2, 1025.0), 1);
        assert_eq!(lacks((4096, 4096), 4, 4000.0), 4);
    }

    #[test]
    fn a_small_card_takes_the_same_share_from_every_picture_and_gives_it_back() {
        let mib = |n: u64| n << 20;
        // 7.4 GB of everything else: a 16 GB card has room for all, an 8 GB one for the least.
        assert_eq!(room_on(16_000, mib(12_000), mib(4_600)) >> 20, 6_199);
        assert_eq!(room_on(8_000, mib(12_000), mib(4_600)), LEAST_BYTES);
        // 4,000 MiB wanted at the full share, by its square.
        let bytes = |share: f32| (4.0e9 * f64::from(share / ROOM).powi(2)) as u64;
        assert_eq!(share_for(ROOM, 5_000_000_000, bytes), ROOM);
        let small = share_for(ROOM, 1_000_000_000, bytes);
        assert!(bytes(small) <= 1_000_000_000 && bytes(small / STEP) > 900_000_000, "{small}");
        assert_eq!(share_for(small, 1_000_000_000, bytes), small, "no swinging");
        assert_eq!(share_for(small, 5_000_000_000, bytes), ROOM, "room again: sharp again");
        assert!(share_for(ROOM, 0, bytes) > 0.0, "it ends");
    }
}
