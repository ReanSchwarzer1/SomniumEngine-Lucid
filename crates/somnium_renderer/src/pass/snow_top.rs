//! The land from above, for the winter country's snow (sky, 26 Dec 2026): the height of the topmost solid thing per cell,
//! in three squares round the eye (`shaders/snow_top.wgsl` fills it, `snow_deep.wgsl` reads it). Snow lies on what is
//! topmost, so one look here answers what took up to eighteen rays a pixel: is there a roof over this, is this an edge,
//! how wide is this ledge. It lies behind the snowline map's cells in the same buffer, so shading binds nothing more.
//!
//! A cell keeps its place in the world and the squares wrap, so a step of the eye asks only for the strips it uncovers;
//! a band of all the others is asked anew each frame, once round in [`TURNS`] frames, for what streams in or moves.

use glam::Vec3;

/// (metres a cell, cells a side): `SNOW_TOP_CELL`, `SNOW_TOP_SIDE` of snow_deep.wgsl, which reads each a little short of
/// its edge.
pub const SQUARES: [(f32, i32); 3] = [(0.025, 1024), (0.075, 2048), (0.6, 1024)];
/// Cells of all three.
pub const CELLS: u64 = 1024 * 1024 * 2 + 2048 * 2048;
/// Frames in which every cell is asked anew.
const TURNS: i32 = 64;
/// The rays start this far over the eye.
const RISE_M: f32 = 600.0;
const JOB_STRIDE: u64 = 256;
const JOBS: usize = SQUARES.len() * 3;

/// Cells to ask: the first (x, z), counted from the world's origin, and how many along each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Patch {
    corner: [i32; 2],
    size: [i32; 2],
}

/// What a square `side` cells wide round the cell `now` must ask this frame when it last stood round `before`: the strips it
/// has uncovered (all of it at first, or after a jump), and the band whose `turn` it is.
fn patches(before: Option<[i32; 2]>, now: [i32; 2], side: i32, turn: i32) -> Vec<Patch> {
    let low = [now[0] - side / 2, now[1] - side / 2];
    let whole = Patch { corner: low, size: [side, side] };
    let Some(before) = before else { return vec![whole] };
    let step = [now[0] - before[0], now[1] - before[1]];
    if step[0].abs() >= side || step[1].abs() >= side {
        return vec![whole];
    }
    // Where the newly uncovered cells begin along one axis.
    let fresh = |axis: usize| if step[axis] > 0 { low[axis] + side - step[axis] } else { low[axis] };
    let mut out = Vec::with_capacity(3);
    if step[0] != 0 {
        out.push(Patch { corner: [fresh(0), low[1]], size: [step[0].abs(), side] });
    }
    if step[1] != 0 {
        out.push(Patch { corner: [low[0], fresh(1)], size: [side, step[1].abs()] });
    }
    let band = side / TURNS;
    out.push(Patch { corner: [low[0], low[1] + turn.rem_euclid(TURNS) * band], size: [side, band] });
    out
}

pub struct SnowTopPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    jobs: wgpu::Buffer,
    /// The cell each square stood round when it was last asked; none before the first time.
    stood: [Option<[i32; 2]>; 3],
    turn: i32,
}

impl SnowTopPass {
    pub fn new(device: &wgpu::Device, shaders: &crate::shaders::Shaders) -> Self {
        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Snow Top BGL"),
            entries: &[
                entry(0, wgpu::BindingType::AccelerationStructure { vertex_return: false }),
                entry(1, wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }),
                entry(2, wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(32),
                }),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("snow_top.wgsl"),
            source: wgpu::ShaderSource::Wgsl(shaders.source_or_panic("snow_top.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Snow Top PL"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Snow Top"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let jobs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Snow Top Jobs"),
            size: JOB_STRIDE * JOBS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, layout, jobs, stood: [None; 3], turn: 0 }
    }

    /// The picture is gone or has been left alone: the next [`Self::record`] asks all of it.
    pub fn forget(&mut self) {
        self.stood = [None; 3];
    }

    /// Bring `target`'s cells from `base` on up to this frame's `eye`.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        tlas: &wgpu::Tlas,
        target: &wgpu::Buffer,
        base: u32,
        eye: Vec3,
    ) {
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Snow Top BG"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::AccelerationStructure(tlas) },
                wgpu::BindGroupEntry { binding: 1, resource: target.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.jobs,
                        offset: 0,
                        size: wgpu::BufferSize::new(32),
                    }),
                },
            ],
        });
        let mut words = vec![0u8; JOB_STRIDE as usize * JOBS];
        let mut groups = Vec::with_capacity(JOBS);
        let mut first = base;
        for (i, (cell, side)) in SQUARES.into_iter().enumerate() {
            let now = [(eye.x / cell).floor() as i32, (eye.z / cell).floor() as i32];
            for patch in patches(self.stood[i], now, side, self.turn) {
                let at = groups.len() * JOB_STRIDE as usize;
                words[at..at + 24].copy_from_slice(bytemuck::cast_slice(&[
                    patch.corner[0], patch.corner[1], patch.size[0], patch.size[1], first as i32, side,
                ]));
                words[at + 24..at + 32].copy_from_slice(bytemuck::cast_slice(&[cell, eye.y + RISE_M]));
                groups.push([(patch.size[0] as u32).div_ceil(8), (patch.size[1] as u32).div_ceil(8)]);
            }
            self.stood[i] = Some(now);
            first += (side * side) as u32;
        }
        self.turn = (self.turn + 1) % TURNS;
        queue.write_buffer(&self.jobs, 0, &words);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Snow Top"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        for (i, [x, z]) in groups.into_iter().enumerate() {
            pass.set_bind_group(0, &bind, &[i as u32 * JOB_STRIDE as u32]);
            pass.dispatch_workgroups(x, z, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Walk a small square about, wrapped as the shader wraps it: at every step each cell in it must hold its own place.
    #[test]
    fn a_step_leaves_no_cell_of_another_place() {
        let side = 64;
        let mut held = vec![None; (side * side) as usize];
        let mut stood = None;
        let mut now = [-7i32, 900];
        for (turn, step) in [[0, 0], [1, 0], [0, -1], [5, 9], [-30, 2], [-1, -1], [63, -63], [64, 0], [500, -3], [0, 0]]
            .into_iter()
            .cycle()
            .take(200)
            .enumerate()
        {
            now = [now[0] + step[0], now[1] + step[1]];
            for p in patches(stood, now, side, turn as i32) {
                assert!(p.size[0] > 0 && p.size[1] > 0 && p.size[0] <= side && p.size[1] <= side, "{p:?}");
                for z in p.corner[1]..p.corner[1] + p.size[1] {
                    for x in p.corner[0]..p.corner[0] + p.size[0] {
                        held[((z & (side - 1)) * side + (x & (side - 1))) as usize] = Some([x, z]);
                    }
                }
            }
            stood = Some(now);
            for z in now[1] - side / 2..now[1] + side / 2 {
                for x in now[0] - side / 2..now[0] + side / 2 {
                    assert_eq!(held[((z & (side - 1)) * side + (x & (side - 1))) as usize], Some([x, z]), "step {turn}");
                }
            }
        }
    }

    #[test]
    fn the_shader_reads_the_squares_the_pass_fills() {
        let text = include_str!("../shaders/snow_deep.wgsl");
        let cells = SQUARES.map(|(cell, _)| cell);
        let sides = SQUARES.map(|(_, side)| side);
        let bases = [0, sides[0] * sides[0], sides[0] * sides[0] + sides[1] * sides[1]];
        for line in [
            format!("vec3<f32>({}, {}, {})", cells[0], cells[1], cells[2]),
            format!("vec3<i32>({}, {}, {})", sides[0], sides[1], sides[2]),
            format!("vec3<i32>({}, {}, {})", bases[0], bases[1], bases[2]),
        ] {
            assert!(text.contains(&line), "snow_deep.wgsl does not hold {line}");
        }
        assert_eq!(CELLS, sides.iter().map(|s| (s * s) as u64).sum::<u64>());
        assert!(sides.iter().all(|s| (*s as u32).is_power_of_two() && s % TURNS == 0));
    }
}
