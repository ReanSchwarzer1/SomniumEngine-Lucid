use std::{
    future::Future,
    sync::{Arc, Mutex, OnceLock},
    task::{Context, Poll, Wake, Waker},
};

pub fn block_on<T>(future: impl Future<Output = T>) -> T {
    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::park(),
        }
    }
}
/// The one device of this test program, opened by the first test that asks. A device each could lock the whole program up
/// in NVIDIA's driver (25 Dec 2026, sky's stack: vkCreateDevice against an ending thread, over Windows' loader lock).
/// ponytail: one a copy of this file, so a program with two copies opens two; `--test-threads=1` keeps those apart.
#[allow(dead_code)]
pub fn device() -> (wgpu::Device, wgpu::Queue) {
    static SHARED: OnceLock<(wgpu::Device, wgpu::Queue)> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = block_on(instance.request_adapter(&Default::default())).unwrap();
            block_on(adapter.request_device(&Default::default())).unwrap()
        })
        .clone()
}
/// A device with `features` too, as far as the adapter has them (the FSR fixture's rg16float storage writes). Shared like
/// [`device`]'s by all who ask for the same features.
#[allow(dead_code)]
pub fn device_with(features: wgpu::Features) -> (wgpu::Device, wgpu::Queue) {
    type Opened = (wgpu::Features, (wgpu::Device, wgpu::Queue));
    static SHARED: Mutex<Vec<Opened>> = Mutex::new(Vec::new());
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, opened)) = shared.iter().find(|(had, _)| *had == features) {
        return opened.clone();
    }
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on(instance.request_adapter(&Default::default())).unwrap();
    let descriptor = wgpu::DeviceDescriptor {
        required_features: features & adapter.features(),
        // The renderer asks for the adapter's own limits; the defaults are WebGPU's minimum (4 storage textures a
        // stage), which the FSR sanitize pass is past.
        required_limits: adapter.limits(),
        ..Default::default()
    };
    let opened = block_on(adapter.request_device(&descriptor)).unwrap();
    shared.push((features, opened.clone()));
    opened
}
pub fn texture(
    device: &wgpu::Device,
    size: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("GPU regression fixture"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}
#[allow(dead_code)]
pub fn view(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}
pub fn read_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
) -> Vec<u8> {
    let stride = (texture.width() * 4).div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(texture.height()),
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    let (send, recv) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap();
        });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    recv.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range().unwrap();
    mapped
        .chunks(stride as usize)
        .flat_map(|row| row[..texture.width() as usize * 4].iter().copied())
        .collect()
}
