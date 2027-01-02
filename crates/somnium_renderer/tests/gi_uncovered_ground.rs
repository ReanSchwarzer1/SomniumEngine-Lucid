//! What a quick turn uncovers keeps no print of what stood before it (the yard, 2 Jan 2027: his hand lay on the road as a
//! brown stain for a dozen frames). gi_accumulate.wgsl alone, over a road and a hand half a metre from the eye.
#[allow(dead_code)]
#[path = "support/gpu.rs"]
mod gpu;
use glam::{Mat4, Vec3, Vec4};

fn half_to_float(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = (bits >> 10) & 31;
    let mantissa = f32::from(bits & 1023) / 1024.0;
    match exponent {
        0 => sign * mantissa * 2.0_f32.powi(-14),
        31 if mantissa == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + mantissa) * 2.0_f32.powi(i32::from(exponent) - 15),
    }
}

const W: usize = 192;
const H: usize = 108;
const SCALE: f32 = 2.0;
const ROAD: [f32; 3] = [0.1, 0.1, 0.1];
const HAND: [f32; 3] = [1.0, 0.45, 0.2];
const REACH: f32 = 0.6;
/// What one frame's rays may leave on his hand after its history, against its light: 0.0197 from nine places, 0.0123 with two rings more.
const BLOTCH: f32 = 0.015;

fn hand(x: usize, y: usize, aside: usize) -> bool {
    (110 + aside..150 + aside).contains(&x) && y >= 60
}

/// Metres to the road 1.7 m under the eye along a texel's ray, if it meets it.
fn road(inv: Mat4, x: usize, y: usize) -> Option<f32> {
    let ndc = Vec4::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0, 1.0, 1.0);
    let ray = inv * ndc;
    let d = (ray.truncate() / ray.w).normalize();
    (d.y < -0.02).then(|| 1.7 / -d.y)
}

/// One frame after a settled one: the eye turned by `turn` degrees, the hand slid `aside` texels. Out: bounce and frames.
fn after(turn: f32, aside: usize) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Mat4) {
    after_noise(turn, aside, false)
}

/// `noise`: each ray on his hand brings nothing or twice its share.
fn after_noise(turn: f32, aside: usize, noise: bool) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Mat4) {
    let proj = Mat4::perspective_infinite_reverse_rh(55f32.to_radians(), W as f32 / H as f32, 0.1);
    let eye = |degrees: f32| {
        let a = degrees.to_radians();
        proj * Mat4::look_to_rh(Vec3::ZERO, Vec3::new(a.sin(), -0.25, -a.cos()).normalize(), Vec3::Y)
    };
    let (before, now) = (eye(0.0), eye(turn));
    let (mut light, mut sky, mut history) = (Vec::new(), Vec::new(), vec![Vec::new(), Vec::new(), Vec::new()]);
    for y in 0..H {
        for x in 0..W {
            let texel = |own: bool, dist: Option<f32>, sign: f32| match (own, dist) {
                (true, _) => [HAND[0], HAND[1], HAND[2], REACH * sign],
                (false, Some(d)) => [ROAD[0], ROAD[1], ROAD[2], d],
                _ => [0.0; 4],
            };
            let mut ray = texel(hand(x, y, aside), road(now.inverse(), x, y), -1.0);
            if noise && hand(x, y, aside) {
                let found = ((x * 7919 + y * 104_729) ^ (x * y * 31)) / 64 % 2;
                (0..3).for_each(|i| ray[i] *= 2.0 * found as f32);
            }
            light.push(ray);
            sky.push([1.0, 1.0, 0.0, 0.0f32]);
            history[0].push(texel(hand(x, y, 0), road(before.inverse(), x, y), 1.0));
            history[1].push([1.0, 1.0, 0.0, 0.0]);
            history[2].push([60.0, 0.0, 0.0, 0.0]);
        }
    }
    let (device, queue) = gpu::device();
    let size = |layers| wgpu::Extent3d { width: W as u32, height: H as u32, depth_or_array_layers: layers };
    let made = |layers: u32, format, usage| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: size(layers),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    };
    let filled = |layers: &[&Vec<[f32; 4]>]| {
        let t = made(layers.len() as u32, wgpu::TextureFormat::Rgba32Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let all: Vec<[f32; 4]> = layers.iter().flat_map(|l| l.iter().copied()).collect();
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W as u32 * 16), rows_per_image: Some(H as u32) };
        queue.write_texture(t.as_image_copy(), bytemuck::cast_slice(&all), layout, size(layers.len() as u32));
        t
    };
    let (light, sky) = (filled(&[&light]), filled(&[&sky]));
    let history = filled(&[&history[0], &history[1], &history[2]]);
    // Where his hand came from, for each pixel of the picture; the road's motion is the eye's, which the shader knows.
    let full = wgpu::Extent3d { width: W as u32 * 2, height: H as u32 * 2, depth_or_array_layers: 1 };
    let slid = -(aside as f32) / W as f32;
    let moved: Vec<[f32; 2]> = (0..4 * W * H).map(|i| [if hand(i % (2 * W) / 2, i / (2 * W) / 2, aside) { slid } else { 0.0 }, 0.0]).collect();
    let velocity = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: full,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let rows = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(full.width * 8), rows_per_image: Some(full.height) };
    queue.write_texture(velocity.as_image_copy(), bytemuck::cast_slice(&moved), rows, full);
    let out = made(3, wgpu::TextureFormat::Rgba16Float, wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC);
    let mut words: Vec<f32> = Vec::new();
    words.extend(now.inverse().to_cols_array());
    words.extend(before.to_cols_array());
    words.extend([0.0, 0.0, 0.0, 1.0, 1.0 / (W as f32 * SCALE), 1.0 / (H as f32 * SCALE), SCALE, 0.0, 64.0, 64.0, 0.0, 0.0]);
    let buffer = |size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
    let params = buffer(176, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    queue.write_buffer(&params, 0, bytemuck::cast_slice(&words));
    // A saved shader from before the cure, for a red run.
    let source = std::env::var("SOMNIUM_GI_SHADER_UNDER_TEST")
        .map(|path| std::fs::read_to_string(path).unwrap())
        .unwrap_or_else(|_| include_str!("../src/shaders/gi_accumulate.wgsl").into());
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gi_accumulate.wgsl"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("accumulate"),
        compilation_options: Default::default(),
        cache: None,
    });
    let array = wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() };
    let views = [light.create_view(&Default::default()), sky.create_view(&Default::default()), history.create_view(&array), out.create_view(&array)];
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            gpu::view(0, &views[0]),
            gpu::view(1, &views[1]),
            gpu::view(2, &views[2]),
            gpu::view(3, &views[3]),
            wgpu::BindGroupEntry { binding: 4, resource: params.as_entire_binding() },
            gpu::view(5, &velocity.create_view(&Default::default())),
        ],
    });
    let row = W * 8; // 1536, a multiple of 256
    let back = buffer((row * H * 3) as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(W.div_ceil(8) as u32, H.div_ceil(8) as u32, 1);
    }
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row as u32), rows_per_image: Some(H as u32) };
    encoder.copy_texture_to_buffer(out.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back, layout }, size(3));
    queue.submit([encoder.finish()]);
    let (send, recv) = std::sync::mpsc::channel();
    back.slice(..).map_async(wgpu::MapMode::Read, move |r| send.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    recv.recv().unwrap().unwrap();
    let mapped = back.slice(..).get_mapped_range().unwrap();
    let all: Vec<[f32; 4]> =
        mapped.chunks_exact(8).map(|t| std::array::from_fn(|i| half_to_float(u16::from_le_bytes([t[i * 2], t[i * 2 + 1]])))).collect();
    (all[..W * H].to_vec(), all[2 * W * H..].to_vec(), now)
}

#[test]
#[ignore = "Requires a graphics adapter; run for changes to gi_accumulate.wgsl"]
fn a_quick_turn_leaves_no_print_of_his_hand_on_the_road() {
    for turn in [-20.0, -6.0, 6.0, 20.0] {
        let (light, frames, now) = after(turn, 0);
        let (mut seen, mut stained, mut worst, mut bare) = (0, 0, 0.0f32, 0);
        for y in 0..H {
            for x in 0..W {
                if hand(x, y, 0) || road(now.inverse(), x, y).is_none() {
                    continue;
                }
                seen += 1;
                let red = light[y * W + x][0];
                worst = worst.max((red - ROAD[0]).abs());
                stained += usize::from((red - ROAD[0]).abs() > 0.01);
                bare += usize::from(frames[y * W + x][0] < 2.0);
            }
        }
        println!("turned {turn}: {seen} texels of road, {stained} stained, worst {worst:.3}, {bare} with nothing to go on");
        assert!(seen > 5000 && stained == 0, "{turn}: {stained} of {seen} stained, worst {worst}");
        assert!(bare * 1000 < seen, "{turn}: {bare} of {seen} start from their own rays alone: the open sky stood in");
    }
}

#[test]
#[ignore = "Requires a graphics adapter; run for changes to gi_accumulate.wgsl"]
fn a_frames_rays_leave_no_blotches_on_his_hand() {
    // Still, and swung by more than its own width in one picture.
    for aside in [0, 41] {
        let (light, _, _) = after_noise(0.0, aside, true);
        let on: Vec<f32> = (0..W * H).filter(|i| hand(i % W, i / W, aside)).map(|i| light[i][0]).collect();
        let mean = on.iter().sum::<f32>() / on.len() as f32;
        let blotch = (on.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / on.len() as f32).sqrt() / mean;
        println!("his hand, moved by {aside}: mean {mean:.3}, blotches {blotch:.4} of it");
        assert!((mean - HAND[0]).abs() < 0.05 && blotch < BLOTCH, "moved by {aside}: mean {mean}, blotches {blotch}");
    }
}

#[test]
#[ignore = "Requires a graphics adapter; run for changes to gi_accumulate.wgsl"]
fn his_hand_moving_over_the_road_takes_none_of_its_light() {
    let (light, frames, _) = after(0.0, 14);
    let wrong = (0..W * H).filter(|i| hand(i % W, i / W, 14) && (light[*i][0] - HAND[0]).abs() > 0.05).count();
    assert_eq!(wrong, 0, "texels of his hand wear the road's light");
    let bare = (0..W * H).filter(|i| hand(i % W, i / W, 14) && frames[*i][0] < 2.0).count();
    assert_eq!(bare, 0, "texels of his hand start from their own rays alone: the blade flashed blue");
}
