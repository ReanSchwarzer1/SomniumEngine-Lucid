//! NVIDIA DLSS Super Resolution, in the one place where FSR rebuilds the picture (`fsr.rs`): the same pictures in, the
//! same picture out. NVIDIA's library is never in this repository (its licence forbids it beside an open one): the build
//! links it when `DLSS_SDK` names a folder with the DLSS SDK (`build.rs`), and without it, without the card or without
//! `nvngx_dlss.dll` beside the program, FSR goes on as before. `SOMNIUM_DLSS=0` leaves it out.

/// One picture's worth of inputs: all at `render` size but the output.
pub struct Inputs<'a> {
    /// Linear light, already multiplied by the exposure.
    pub color: &'a wgpu::Texture,
    pub depth: &'a wgpu::Texture,
    /// Where each pixel was, minus where it is, as a share of the picture.
    pub motion: &'a wgpu::Texture,
    pub output: &'a wgpu::Texture,
    /// In pixels, right and down, as FSR is told.
    pub jitter: [f32; 2],
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub frame_ms: f32,
    pub reset: bool,
}

/// NVIDIA's name for how far the picture is scaled up (`NVSDK_NGX_PerfQuality_Value`).
#[cfg_attr(not(ngx), allow(dead_code))]
fn quality(render: [u32; 2], upscale: [u32; 2]) -> i32 {
    match render[1] as f32 / upscale[1].max(1) as f32 {
        r if r > 0.99 => 5,
        r if r > 0.62 => 2,
        r if r > 0.54 => 1,
        r if r > 0.42 => 0,
        _ => 3,
    }
}

#[cfg(not(ngx))]
mod real {
    /// Built without the SDK: never there.
    pub struct Dlss;
    impl Dlss {
        pub fn new(_: &wgpu::Device) -> Option<Self> {
            None
        }
        pub fn record(&mut self, _: &wgpu::Queue, _: &mut wgpu::CommandEncoder, _: &super::Inputs) -> Result<(), String> {
            Err("built without the DLSS SDK".into())
        }
    }
    pub fn open(_: &wgpu::Adapter, _: &wgpu::DeviceDescriptor) -> Option<(wgpu::Device, wgpu::Queue)> {
        None
    }
    pub fn offered(_: &wgpu::Device) -> bool {
        false
    }
}
pub use real::{Dlss, offered, open};

#[cfg(ngx)]
mod real {
    use super::{Inputs, quality};
    use ash::vk;
    use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
    use std::ptr::{null, null_mut};
    use wgpu::hal::api::Vulkan;

    /// This engine's name for NVIDIA's library: any fixed id will do (`NVSDK_NGX_ENGINE_TYPE_CUSTOM`).
    const PROJECT: &CStr = c"cab2da45-a0a7-4e2e-af14-7bea52ae15e6";
    const ENGINE: &CStr = c"1.0";
    /// `NVSDK_NGX_Version_API` of SDK 310.9.16.
    const API: c_int = 0x15;
    const SUPER_SAMPLING: c_int = 1;

    // The structures of nvsdk_ngx_defs.h and nvsdk_ngx_defs_vk.h, field for field.
    #[repr(C)]
    struct Common {
        paths: *const *const u16,
        path_count: c_uint,
        internal: *mut c_void,
        log: Option<unsafe extern "C" fn(*const c_char, c_int, c_int)>,
        log_level: c_int,
        log_only_here: bool,
    }
    #[repr(C)]
    struct Discovery {
        api: c_int,
        feature: c_int,
        id_kind: c_int,
        project: *const c_char,
        engine_kind: c_int,
        engine_version: *const c_char,
        data_path: *const u16,
        common: *const Common,
    }
    #[repr(C)]
    struct Requirement {
        /// 0: the card, the driver and Windows can do it; else one bit for each reason.
        lacks: c_int,
        min_architecture: c_uint,
        min_os: [c_char; 255],
    }
    #[repr(C)]
    struct Resource {
        view: vk::ImageView,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        format: vk::Format,
        width: c_uint,
        height: c_uint,
        kind: c_int,
        writes: bool,
    }

    unsafe extern "C" {
        fn NVSDK_NGX_VULKAN_GetFeatureRequirements(i: vk::Instance, p: vk::PhysicalDevice, d: *const Discovery, out: *mut Requirement) -> u32;
        fn NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(d: *const Discovery, count: *mut u32, out: *mut *mut vk::ExtensionProperties) -> u32;
        fn NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(i: vk::Instance, p: vk::PhysicalDevice, d: *const Discovery, count: *mut u32, out: *mut *mut vk::ExtensionProperties) -> u32;
        fn NVSDK_NGX_VULKAN_Init_with_ProjectID(project: *const c_char, engine_kind: c_int, engine_version: *const c_char, data_path: *const u16, i: vk::Instance, p: vk::PhysicalDevice, d: vk::Device, gipa: vk::PFN_vkGetInstanceProcAddr, gdpa: vk::PFN_vkGetDeviceProcAddr, common: *const Common, api: c_int) -> u32;
        fn NVSDK_NGX_VULKAN_GetCapabilityParameters(out: *mut *mut c_void) -> u32;
        fn NVSDK_NGX_VULKAN_DestroyParameters(p: *mut c_void) -> u32;
        fn NVSDK_NGX_VULKAN_CreateFeature1(d: vk::Device, c: vk::CommandBuffer, feature: c_int, p: *mut c_void, out: *mut *mut c_void) -> u32;
        fn NVSDK_NGX_VULKAN_EvaluateFeature_C(c: vk::CommandBuffer, feature: *const c_void, p: *const c_void, progress: *const c_void) -> u32;
        fn NVSDK_NGX_VULKAN_ReleaseFeature(feature: *mut c_void) -> u32;
        fn NVSDK_NGX_VULKAN_Shutdown1(d: vk::Device) -> u32;
        fn NVSDK_NGX_Parameter_SetUI(p: *mut c_void, name: *const c_char, v: c_uint);
        fn NVSDK_NGX_Parameter_SetI(p: *mut c_void, name: *const c_char, v: c_int);
        fn NVSDK_NGX_Parameter_SetF(p: *mut c_void, name: *const c_char, v: f32);
        fn NVSDK_NGX_Parameter_SetVoidPointer(p: *mut c_void, name: *const c_char, v: *mut c_void);
        fn NVSDK_NGX_Parameter_GetI(p: *mut c_void, name: *const c_char, out: *mut c_int) -> u32;
    }

    fn ok(what: &str, code: u32) -> Result<(), String> {
        if code & 0xFFF0_0000 == 0xBAD0_0000 { Err(format!("{what}: NGX says {code:#x}")) } else { Ok(()) }
    }

    fn wide(path: &std::path::Path) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str().encode_wide().chain([0]).collect()
    }

    /// Calls `f` with the library's description of us. Its log goes to the temporary folder, and `nvngx_dlss.dll` is
    /// looked for beside the program, then in `SOMNIUM_DLSS_DIR`.
    fn told<R>(f: impl FnOnce(&Discovery) -> R) -> R {
        let data = std::env::temp_dir().join("somnium_dlss");
        let _ = std::fs::create_dir_all(&data);
        let data = wide(&data);
        let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(std::path::Path::to_path_buf));
        let folders: Vec<Vec<u16>> = beside.into_iter().chain(std::env::var_os("SOMNIUM_DLSS_DIR").map(Into::into)).map(|p| wide(&p)).collect();
        let paths: Vec<*const u16> = folders.iter().map(|p| p.as_ptr()).collect();
        let common = Common { paths: paths.as_ptr(), path_count: paths.len() as c_uint, internal: null_mut(), log: None, log_level: 0, log_only_here: false };
        f(&Discovery {
            api: API, feature: SUPER_SAMPLING, id_kind: 1, project: PROJECT.as_ptr(), engine_kind: 0,
            engine_version: ENGINE.as_ptr(), data_path: data.as_ptr(), common: &common,
        })
    }

    /// The card opened with what DLSS needs on top of `want`. `None`: no such card, driver or file, and the caller opens
    /// it as ever.
    pub fn open(adapter: &wgpu::Adapter, want: &wgpu::DeviceDescriptor) -> Option<(wgpu::Device, wgpu::Queue)> {
        if std::env::var("SOMNIUM_DLSS").as_deref() == Ok("0") || adapter.get_info().vendor != 0x10DE {
            return None;
        }
        match unsafe { try_open(adapter, want) } {
            Ok(opened) => Some(opened),
            Err(why) => {
                tracing::info!("DLSS is not offered: {why}");
                None
            }
        }
    }

    /// The extension names NGX hands out live as long as its library, which is never unloaded.
    unsafe fn names(what: &str, ask: impl FnOnce(&Discovery, *mut u32, *mut *mut vk::ExtensionProperties) -> u32) -> Result<Vec<&'static CStr>, String> {
        let (mut count, mut list) = (0, null_mut());
        ok(what, told(|d| ask(d, &mut count, &mut list)))?;
        if list.is_null() {
            return Ok(Vec::new());
        }
        Ok(unsafe { std::slice::from_raw_parts(list, count as usize) }.iter().map(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }).collect())
    }

    pub(super) unsafe fn try_open(adapter: &wgpu::Adapter, want: &wgpu::DeviceDescriptor) -> Result<(wgpu::Device, wgpu::Queue), String> {
        unsafe {
            let hal = adapter.as_hal::<Vulkan>().ok_or("not Vulkan")?;
            let shared = hal.shared_instance();
            let (instance, card) = (shared.raw_instance().handle(), hal.raw_physical_device());
            let mut need = Requirement { lacks: 0, min_architecture: 0, min_os: [0; 255] };
            ok("requirements", told(|d| NVSDK_NGX_VULKAN_GetFeatureRequirements(instance, card, d, &mut need)))?;
            if need.lacks != 0 {
                return Err(format!("the card, the driver or Windows lacks something ({:#x})", need.lacks));
            }
            // What Vulkan took into its core (1.1) needs no extension any more.
            let asked = names("instance extensions", |d, n, l| NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(d, n, l))?;
            let missing: Vec<_> = asked.iter().filter(|e| !shared.extensions().contains(*e)).collect();
            if !missing.is_empty() {
                tracing::info!("DLSS: instance extensions not asked for by wgpu, taken as core: {missing:?}");
            }
            let extra = names("device extensions", |d, n, l| NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, card, d, n, l))?;
            if let Some(no) = extra.iter().find(|e| !hal.physical_device_capabilities().supports_extension(e)) {
                return Err(format!("no extension {no:?}"));
            }
            tracing::info!("DLSS: device extensions {extra:?}");
            let opened = hal.open_with_callback(want.required_features, &want.required_limits, &want.memory_hints, Some(Box::new(move |args| {
                for e in extra {
                    // The older name of one that is on already may not stand beside it.
                    if !args.extensions.contains(&e) && !(e == c"VK_EXT_buffer_device_address" && args.extensions.contains(&c"VK_KHR_buffer_device_address")) {
                        args.extensions.push(e);
                    }
                }
            }))).map_err(|e| e.to_string())?;
            drop(hal);
            adapter.create_device_from_hal::<Vulkan>(opened, want).map_err(|e| e.to_string())
        }
    }

    /// Whether [`open`] opened this card for DLSS.
    pub fn offered(device: &wgpu::Device) -> bool {
        // SAFETY: only read.
        unsafe { device.as_hal::<Vulkan>() }.is_some_and(|d| d.enabled_device_extensions().contains(&c"VK_NVX_binary_import"))
    }

    pub struct Dlss {
        device: wgpu::Device,
        params: *mut c_void,
        /// Made for these sizes; made anew when they change.
        feature: Option<(*mut c_void, [u32; 2], [u32; 2])>,
    }
    // SAFETY: NGX asks for one caller at a time, and `&mut self` is that.
    unsafe impl Send for Dlss {}
    unsafe impl Sync for Dlss {}

    impl Dlss {
        /// `None` when the device was not opened by [`open`], or the library does not start.
        pub fn new(device: &wgpu::Device) -> Option<Self> {
            match unsafe { Self::start(device) } {
                Ok(params) => Some(Self { device: device.clone(), params, feature: None }),
                Err(why) => {
                    tracing::info!("DLSS does not start: {why}");
                    None
                }
            }
        }

        unsafe fn start(device: &wgpu::Device) -> Result<*mut c_void, String> {
            unsafe {
                let hal = device.as_hal::<Vulkan>().ok_or("not Vulkan")?;
                if !offered(device) {
                    return Err("the card was opened without it".into());
                }
                let shared = hal.shared_instance();
                let instance = shared.raw_instance();
                ok("start", told(|d| NVSDK_NGX_VULKAN_Init_with_ProjectID(
                    d.project, 0, d.engine_version, d.data_path, instance.handle(), hal.raw_physical_device(),
                    hal.raw_device().handle(), shared.entry().static_fn().get_instance_proc_addr,
                    instance.fp_v1_0().get_device_proc_addr, d.common, API,
                )))?;
                let (mut params, mut there) = (null_mut(), 0);
                ok("capabilities", NVSDK_NGX_VULKAN_GetCapabilityParameters(&mut params))?;
                ok("available", NVSDK_NGX_Parameter_GetI(params, c"SuperSampling.Available".as_ptr(), &mut there))?;
                if there == 0 { Err("not available on this card".into()) } else { Ok(params) }
            }
        }

        fn raw<R>(encoder: &mut wgpu::CommandEncoder, f: impl FnOnce(vk::CommandBuffer) -> R) -> R {
            // SAFETY: the encoder is fresh, and holds nothing but what `f` records.
            unsafe { encoder.as_hal_mut::<Vulkan, _, _>(|e| f(e.expect("opened by Vulkan").raw_handle())) }
        }

        fn release(&mut self) {
            if let Some((feature, ..)) = self.feature.take() {
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                // SAFETY: the card has finished every picture that used it.
                unsafe { NVSDK_NGX_VULKAN_ReleaseFeature(feature) };
            }
        }

        /// Rebuilds the picture. What `encoder` holds goes to the card first and it comes back empty: NGX may only
        /// write into a command buffer of its own.
        pub fn record(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, i: &Inputs) -> Result<(), String> {
            let device = self.device.clone();
            let fresh = |label| device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            let mut reset = i.reset;
            if self.feature.is_none_or(|(_, r, u)| (r, u) != (i.render, i.upscale)) {
                let mut making = fresh("DLSS made");
                self.release();
                let feature = Self::raw(&mut making, |c| unsafe { self.make(c, i) })?;
                queue.submit([making.finish()]);
                self.feature = Some((feature, i.render, i.upscale));
                // wgpu does not see NVIDIA's code write: a picture it holds for never written it wipes at its first reading.
                encoder.clear_texture(i.output, &wgpu::ImageSubresourceRange::default());
                reset = true;
            }
            let (feature, ..) = self.feature.expect("made above");

            let views = [i.color, i.depth, i.motion, i.output].map(|t| t.create_view(&Default::default()));
            let mut seen = Vec::with_capacity(4);
            for (view, texture) in views.iter().zip([i.color, i.depth, i.motion, i.output]) {
                // SAFETY: `views` outlives the evaluation, and the textures the frame.
                seen.push(unsafe { resource(view, texture, std::ptr::eq(texture, i.output)) }?);
            }
            encoder.transition_resources(std::iter::empty(), [
                (i.color, wgpu::TextureUses::RESOURCE), (i.depth, wgpu::TextureUses::RESOURCE),
                (i.motion, wgpu::TextureUses::RESOURCE), (i.output, wgpu::TextureUses::STORAGE_READ_WRITE),
            ].into_iter().map(|(texture, state)| wgpu::TextureTransition { texture, selector: None, state }));
            let mut own = fresh("DLSS");
            let done = Self::raw(&mut own, |c| unsafe {
                let p = self.params;
                for (name, r) in [c"Color", c"Depth", c"MotionVectors", c"Output"].into_iter().zip(&mut seen) {
                    NVSDK_NGX_Parameter_SetVoidPointer(p, name.as_ptr(), std::ptr::from_mut(r).cast());
                }
                for (name, v) in [
                    (c"Jitter.Offset.X", i.jitter[0] * jitter_sign()), (c"Jitter.Offset.Y", i.jitter[1] * jitter_sign()),
                    (c"MV.Scale.X", i.render[0] as f32), (c"MV.Scale.Y", i.render[1] as f32),
                    (c"FrameTimeDeltaInMsec", i.frame_ms), (c"DLSS.Pre.Exposure", 1.0), (c"DLSS.Exposure.Scale", 1.0), (c"Sharpness", 0.0),
                ] {
                    NVSDK_NGX_Parameter_SetF(p, name.as_ptr(), v);
                }
                NVSDK_NGX_Parameter_SetUI(p, c"DLSS.Render.Subrect.Dimensions.Width".as_ptr(), i.render[0]);
                NVSDK_NGX_Parameter_SetUI(p, c"DLSS.Render.Subrect.Dimensions.Height".as_ptr(), i.render[1]);
                NVSDK_NGX_Parameter_SetI(p, c"Reset".as_ptr(), c_int::from(reset));
                ok("picture", NVSDK_NGX_VULKAN_EvaluateFeature_C(c, feature, p, null()))
            });
            let before = std::mem::replace(encoder, fresh("Main Render Encoder (after DLSS)"));
            queue.submit([before.finish(), own.finish()]);
            done
        }

        unsafe fn make(&self, c: vk::CommandBuffer, i: &Inputs) -> Result<*mut c_void, String> {
            unsafe {
                let p = self.params;
                for (name, v) in [
                    (c"CreationNodeMask", 1), (c"VisibilityNodeMask", 1), (c"Width", i.render[0]), (c"Height", i.render[1]),
                    (c"OutWidth", i.upscale[0]), (c"OutHeight", i.upscale[1]),
                ] {
                    NVSDK_NGX_Parameter_SetUI(p, name.as_ptr(), v);
                }
                // HDR, motion at the drawn size, depth reversed.
                let auto = c_int::from(std::env::var("SOMNIUM_DLSS_AUTO_EXPOSURE").as_deref() == Ok("1")) << 6;
                NVSDK_NGX_Parameter_SetI(p, c"DLSS.Feature.Create.Flags".as_ptr(), 1 | 1 << 1 | 1 << 3 | auto);
                NVSDK_NGX_Parameter_SetI(p, c"PerfQualityValue".as_ptr(), quality(i.render, i.upscale));
                NVSDK_NGX_Parameter_SetI(p, c"DLSS.Enable.Output.Subrects".as_ptr(), 0);
                let device = self.device.as_hal::<Vulkan>().ok_or("not Vulkan")?.raw_device().handle();
                let mut feature = null_mut();
                ok("making", NVSDK_NGX_VULKAN_CreateFeature1(device, c, SUPER_SAMPLING, p, &mut feature))?;
                tracing::info!("DLSS: {:?} to {:?}, quality {}", i.render, i.upscale, quality(i.render, i.upscale));
                Ok(feature)
            }
        }
    }

    impl Drop for Dlss {
        fn drop(&mut self) {
            self.release();
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            // SAFETY: the card is idle and nothing of the library is used after this.
            unsafe {
                NVSDK_NGX_VULKAN_DestroyParameters(self.params);
                if let Some(hal) = self.device.as_hal::<Vulkan>() {
                    NVSDK_NGX_VULKAN_Shutdown1(hal.raw_device().handle());
                }
            }
        }
    }

    /// `SOMNIUM_DLSS_JITTER=-1` turns the offset round, to prove the sign by a still picture's sharpness.
    fn jitter_sign() -> f32 {
        if std::env::var("SOMNIUM_DLSS_JITTER").as_deref() == Ok("-1") { -1.0 } else { 1.0 }
    }

    unsafe fn resource(view: &wgpu::TextureView, texture: &wgpu::Texture, writes: bool) -> Result<Resource, String> {
        let format = match texture.format() {
            wgpu::TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
            wgpu::TextureFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
            wgpu::TextureFormat::R32Float => vk::Format::R32_SFLOAT,
            other => return Err(format!("a picture of {other:?}")),
        };
        unsafe {
            // One after the other: each look inside wgpu holds its lock to the end of the statement, and two stand still.
            let view = view.as_hal::<Vulkan>().ok_or("not Vulkan")?.raw_handle();
            let image = texture.as_hal::<Vulkan>().ok_or("not Vulkan")?.raw_handle();
            Ok(Resource {
                view,
                image,
                range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
                format, width: texture.width(), height: texture.height(), kind: 0, writes,
            })
        }
    }

    /// The sizes a C compiler gives these on 64-bit Windows; a field out of place would hand NGX nonsense.
    const _: () = {
        assert!(size_of::<Common>() == 40 && size_of::<Discovery>() == 56 && size_of::<Resource>() == 56);
        assert!(size_of::<Requirement>() == 264);
    };
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_scale_names_the_quality() {
        let at = |h| super::quality([h * 16 / 9, h], [2560, 1440]);
        assert_eq!([at(1440), at(960), at(835), at(720), at(480)], [5, 2, 1, 0, 3]);
    }

    /// On an NVIDIA card with the SDK: an even grey picture goes in at 1280x720 and comes out even and grey at 2560x1440.
    /// `SOMNIUM_DLSS_DIR` must name the folder of `nvngx_dlss.dll`.
    #[cfg(ngx)]
    #[test]
    #[ignore = "needs an NVIDIA card and NVIDIA's file"]
    fn a_grey_picture_stays_grey() {
        fn block_on<F: std::future::Future>(f: F) -> F::Output {
            let mut f = std::pin::pin!(f);
            let mut c = std::task::Context::from_waker(std::task::Waker::noop());
            loop {
                if let std::task::Poll::Ready(r) = f.as_mut().poll(&mut c) {
                    return r;
                }
            }
        }
        let mut how = wgpu::InstanceDescriptor::new_without_display_handle();
        how.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(how);
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("a card");
        let want = wgpu::DeviceDescriptor { required_features: wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES | wgpu::Features::CLEAR_TEXTURE, ..Default::default() };
        let (device, queue) = unsafe { super::real::try_open(&adapter, &want) }.expect("opened for DLSS");
        let mut dlss = super::Dlss::new(&device).expect("DLSS starts");
        let (render, upscale) = ([1280, 720], [2560, 1440]);
        let make = |format, [width, height]: [u32; 2]| device.create_texture(&wgpu::TextureDescriptor {
            label: None, size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let (color, output) = (make(wgpu::TextureFormat::Rgba16Float, render), make(wgpu::TextureFormat::Rgba16Float, upscale));
        let (depth, motion) = (make(wgpu::TextureFormat::R32Float, render), make(wgpu::TextureFormat::Rg16Float, render));
        // 0x3800 is a half in half floats.
        queue.write_texture(color.as_image_copy(), &[0x00, 0x38].repeat(4 * 1280 * 720),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * 1280), rows_per_image: None }, color.size());
        queue.write_texture(depth.as_image_copy(), &0.01_f32.to_le_bytes().repeat(1280 * 720),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * 1280), rows_per_image: None }, depth.size());
        for frame in 0..4 {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_texture(&motion, &wgpu::ImageSubresourceRange::default());
            dlss.record(&queue, &mut encoder, &super::Inputs {
                color: &color, depth: &depth, motion: &motion, output: &output, jitter: [0.25, -0.25], render, upscale, frame_ms: 16.6, reset: frame == 0,
            }).expect("a picture");
            queue.submit([encoder.finish()]);
        }
        let back = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 8 * 2560 * 1440, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(output.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &back,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * 2560), rows_per_image: None } }, output.size());
        queue.submit([encoder.finish()]);
        back.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("mapped"));
        device.poll(wgpu::PollType::wait_indefinitely()).expect("the card answers");
        let bytes = back.slice(..).get_mapped_range().expect("mapped");
        let red = |x: usize, y: usize| {
            let at = 8 * (y * 2560 + x);
            f32::from_bits((u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])) + (112 << 10)) << 13)
        };
        for (x, y) in [(1280, 720), (100, 100), (2400, 1300), (640, 1000)] {
            assert!((red(x, y) - 0.5).abs() < 0.02, "at {x}, {y}: {}", red(x, y));
        }
    }
}
