//! MORROWIND-U — the skinning compute pass.
//!
//! One dispatch per frame, before culling. It reads each skinned instance's
//! rest vertices out of [`GeometryPool`](crate::geometry::GeometryPool)'s
//! shared vertex buffer, applies the instance's palette, and writes the posed
//! vertices back into a reserved span of the **same** buffer.
//!
//! That last part is the whole design. Every consumer downstream — culling,
//! Hi-Z, the visibility pass, ray tracing — keeps reading the one buffer it
//! always read, and none of them learns that skinning exists. The reasoning,
//! and what the alternative would have cost, is in
//! [`crate::skinning`](crate::skinning).
//!
//! # Where it goes in the frame
//!
//! **Before culling**, because culling tests bounds and the bounds of a posed
//! mesh are only known once it is posed. `SkinningPalettes::posed_bounds` gives
//! the conservative box on the CPU from the palette, so the two do not have to
//! be sequenced on the GPU — but the *vertices* do, and a cull pass reading a
//! half-written posed span would flicker.

use crate::skinning::{SkinInstance, SkinVertex, SkinningPalettes, WORKGROUP_SIZE};

/// GPU state for the skinning dispatch.
pub struct SkinPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// One `mat4x4<f32>` per joint per instance.
    palettes: wgpu::Buffer,
    /// Per-vertex bindings of the registered meshes, packed end to end.
    skin_vertices: wgpu::Buffer,
    /// What to skin and where to put it.
    instances: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    /// Capacities, in elements, so a growth is a reallocation rather than a
    /// silent truncation.
    palette_capacity: usize,
    instance_capacity: usize,
    skin_vertex_capacity: usize,
    retained_bindings: Vec<SkinVertex>,
    slots: Slots,
    /// Size of the pool buffer the current bind group was built against.
    ///
    /// `GeometryPool` reallocates when it grows, and a bind group holding the
    /// old buffer would skin into memory nothing reads — a character that
    /// simply stops animating, which is the hardest kind of bug to find because
    /// nothing errors. wgpu 30 removed `Buffer::global_id`, so identity is
    /// tracked by size: the pool only ever grows, so a different size is a
    /// different buffer and the same size is the same one.
    bound_pool_size: Option<u64>,
}

impl SkinPass {
    /// Elements to allocate before anything has registered. Small, because the
    /// overwhelming majority of scenes have no skinned meshes at all and should
    /// not pay for the possibility.
    const INITIAL_CAPACITY: usize = 256;

    #[must_use]
    pub fn new(device: &wgpu::Device, shaders: &crate::shaders::Shaders) -> Self {
        let source = shaders.source_or_panic("skinning.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("skinning.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });

        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Skin BGL"),
            entries: &[
                storage(0, true),  // palettes
                storage(1, true),  // skin vertices
                storage(2, true),  // instances
                storage(3, false), // the pool, read and written
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Skin PL"),
            // Group 0 is unused by this shader — `global_pool.wgsl` is included
            // for its `Vertex` declaration and nothing else. An empty group 0
            // would be a layout mismatch, so the shader's only group is 1 and
            // the layout says so.
            bind_group_layouts: &[Some(&empty_layout(device)), Some(&layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Skin"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("skin"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            pipeline,
            layout,
            palettes: storage_buffer::<[f32; 16]>(device, "Skin palettes", Self::INITIAL_CAPACITY),
            skin_vertices: storage_buffer::<SkinVertex>(
                device,
                "Skin vertices",
                Self::INITIAL_CAPACITY,
            ),
            instances: storage_buffer::<SkinInstance>(
                device,
                "Skin instances",
                Self::INITIAL_CAPACITY,
            ),
            bind_group: None,
            palette_capacity: Self::INITIAL_CAPACITY,
            instance_capacity: Self::INITIAL_CAPACITY,
            skin_vertex_capacity: Self::INITIAL_CAPACITY,
            retained_bindings: Vec::new(),
            slots: Slots::default(),
            bound_pool_size: None,
        }
    }

    /// Upload a mesh's per-vertex bindings, once at bind time.
    ///
    /// `pool_offset` is the vertex offset the mesh's *rest* vertices live at: what its instances are known by. The
    /// bindings themselves are packed (27 Dec 2026): parallel to the whole pool, one character registered behind a
    /// gigabyte of world cost 512 MB for his 16.
    pub fn upload_bindings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool_offset: u32,
        bindings: &[somnium_anim::SkinBinding],
    ) {
        let start = self.slots.place(pool_offset, bindings.len() as u32) as usize;
        let end = start + bindings.len();
        self.retained_bindings.resize(
            end.max(self.retained_bindings.len()),
            SkinVertex::pack(somnium_anim::SkinBinding {
                joints: [0; 4],
                weights: [0.0; 4],
            }),
        );
        for (out, binding) in self.retained_bindings[start..end]
            .iter_mut()
            .zip(bindings)
        {
            *out = SkinVertex::pack(*binding);
        }
        let grew = end > self.skin_vertex_capacity;
        if grew {
            self.skin_vertex_capacity = end.next_power_of_two();
            self.skin_vertices =
                storage_buffer::<SkinVertex>(device, "Skin vertices", self.skin_vertex_capacity);
            self.bind_group = None;
        }
        // Buffer growth must retain every previous mesh's bindings.
        let (offset, values) = if grew {
            (0, &self.retained_bindings[..])
        } else {
            (
                start,
                &self.retained_bindings[start..end],
            )
        };
        queue.write_buffer(
            &self.skin_vertices,
            offset as u64 * std::mem::size_of::<SkinVertex>() as u64,
            bytemuck::cast_slice(values),
        );
    }

    /// Upload this frame's palettes and instances, and record the dispatch.
    ///
    /// A no-op when nothing is skinned, which is the common case and should
    /// cost one branch.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &wgpu::Buffer,
        palettes: &SkinningPalettes,
    ) {
        self.record_instances(device, queue, encoder, pool, palettes, palettes.instances());
    }

    /// [`Self::record`] for `instances` alone, some of `palettes`' own (those whose pose changed this frame): nothing
    /// is uploaded or dispatched when it is empty.
    pub fn record_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &wgpu::Buffer,
        palettes: &SkinningPalettes,
        instances: &[SkinInstance],
    ) {
        if palettes.is_empty() || instances.is_empty() {
            return;
        }

        let matrices: Vec<[f32; 16]> = palettes
            .palette()
            .iter()
            .map(|m| m.to_cols_array())
            .collect();
        if matrices.len() > self.palette_capacity {
            self.palette_capacity = matrices.len().next_power_of_two();
            self.palettes =
                storage_buffer::<[f32; 16]>(device, "Skin palettes", self.palette_capacity);
            self.bind_group = None;
        }
        if instances.len() > self.instance_capacity {
            self.instance_capacity = instances.len().next_power_of_two();
            self.instances =
                storage_buffer::<SkinInstance>(device, "Skin instances", self.instance_capacity);
            self.bind_group = None;
        }

        queue.write_buffer(&self.palettes, 0, bytemuck::cast_slice(&matrices));
        let placed: Vec<SkinInstance> =
            instances.iter().map(|i| SkinInstance { bindings: self.slots.start(i.rest_offset), ..*i }).collect();
        queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&placed));

        if self.bound_pool_size != Some(pool.size()) {
            self.bind_group = None;
            self.bound_pool_size = Some(pool.size());
        }
        let bind_group = self.bind_group.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Skin BG"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.palettes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.skin_vertices.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.instances.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pool.as_entire_binding(),
                    },
                ],
            })
        });

        // `SkinningPalettes::dispatch`'s grid, over these instances: a row per instance, as wide as the widest.
        let widest = instances.iter().map(|i| i.vertex_count).max().unwrap_or(0);
        let (x, y, z) = (widest.div_ceil(WORKGROUP_SIZE), instances.len() as u32, 1);
        if x == 0 || y == 0 {
            return;
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Skin"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &*bind_group, &[]);
        pass.dispatch_workgroups(x, y, z);
    }
}

/// Where each rest mesh's bindings lie in the packed buffer, by its span in the geometry pool.
#[derive(Default)]
struct Slots {
    /// Rest offset, vertex count, start, room.
    used: Vec<(u32, u32, u32, u32)>,
    /// Start and room of slots whose mesh is gone.
    free: Vec<(u32, u32)>,
    end: u32,
}

impl Slots {
    /// Room for the bindings of the `count` vertices at `rest`: that mesh's own if it is known, a gone one's, or new.
    /// A known mesh this one overlaps in the pool is gone: its span has been given away.
    fn place(&mut self, rest: u32, count: u32) -> u32 {
        if let Some(own) = self.used.iter().find(|u| (u.0, u.1) == (rest, count)) {
            return own.2;
        }
        let free = &mut self.free;
        self.used.retain(|&(r, n, start, room)| {
            let gone = r < rest + count && rest < r + n;
            if gone {
                free.push((start, room));
            }
            !gone
        });
        // ponytail: the smallest that fits, never split or joined; the whole stays under the pool's own size.
        let fit = (0..self.free.len()).filter(|&i| self.free[i].1 >= count).min_by_key(|&i| self.free[i].1);
        let (start, room) = fit.map(|i| self.free.swap_remove(i)).unwrap_or_else(|| {
            let start = self.end;
            self.end += count;
            (start, count)
        });
        self.used.push((rest, count, start, room));
        start
    }

    fn start(&self, rest: u32) -> u32 {
        self.used.iter().find(|u| u.0 == rest).map_or(0, |u| u.2)
    }
}

fn storage_buffer<T>(device: &wgpu::Device, label: &str, elements: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (elements.max(1) * std::mem::size_of::<T>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// An empty group-0 layout.
///
/// `skinning.wgsl` includes `global_pool.wgsl` for the `Vertex` struct alone
/// and binds nothing in group 0, but WGSL's group numbering is positional in a
/// pipeline layout — group 1 cannot be the first entry.
fn empty_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Skin empty group 0"),
        entries: &[],
    })
}

#[cfg(test)]
mod tests {
    use super::Slots;

    #[test]
    fn bindings_are_packed_and_a_gone_mesh_gives_its_room_back() {
        let mut slots = Slots::default();
        assert_eq!(slots.place(33_000_000, 1000), 0, "far back in the pool, first in the buffer");
        assert_eq!(slots.place(5_000, 200), 1000);
        assert_eq!(slots.place(33_000_000, 1000), 0, "the same mesh again keeps its place");
        // Another mesh now lies over the first one's span: its room is used again.
        assert_eq!(slots.place(33_000_500, 900), 0);
        assert_eq!((slots.start(33_000_500), slots.start(5_000), slots.end), (0, 1000, 1200));
    }
}
