#![cfg(all(target_os = "linux", feature = "hwmedia", feature = "ffmpeg"))]
//! hwmedia's native output on Linux: VA-API DMABufs, imported into Vulkan without a CPU copy.

#[path = "common/counter.rs"]
mod counter;

use std::sync::{Arc, Mutex};

use counter::{counter_from_luma, fixture, render, FRAMES, H, TARGET, W};
use lumina_video_core::decode_path::DecodePath;
use lumina_video_core::gpu_video::{ColorParams, VideoRenderer};
use lumina_video_core::hwmedia_video::{HwmediaVideoProvider, OutputPreference};
use lumina_video_core::media_backend::{default_providers, MediaProviders};
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::{DecodedFrame, PixelFormat, VideoDecoderBackend};

const INTEL: u32 = 0x8086;

/// The fd count test needs no other test opening files meanwhile.
static SERIAL: Mutex<()> = Mutex::new(());

fn open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("/proc/self/fd")
        .count()
}

fn providers(hw: HwmediaVideoProvider) -> Arc<MediaProviders> {
    let mut p = default_providers().expect("providers");
    p.hardware_video = vec![Arc::new(hw)];
    Arc::new(p)
}

/// VA-API pinned, so a machine whose NVDEC would win the default backend still gives DMABufs.
fn vaapi(output: OutputPreference) -> HwmediaVideoProvider {
    HwmediaVideoProvider::with_backend(Arc::new(hwmedia::VaapiBackend::probe())).with_output(output)
}

/// The Intel GPU's Vulkan device, where VA-API's DMABufs live. `WGPU_VALIDATION=1` turns on the
/// validation layer.
fn intel_device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        flags: wgpu::InstanceFlags::default().with_env(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
        .into_iter()
        .find(|a| a.get_info().vendor == INTEL)
        .expect("an Intel Vulkan adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device")
}

#[test]
#[ignore = "needs VA-API on an Intel GPU"]
fn hwmedia_native_output_gives_dmabufs() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (device, queue) = intel_device();
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    renderer.set_color_params(
        &queue,
        ColorParams {
            full_range: false,
            bt601: false,
            ..ColorParams::default()
        },
    );
    for name in ["counter_h264.mkv", "counter_hevc.mkv"] {
        let mut dec =
            MediaVideoDecoder::open(&fixture(name), providers(vaapi(OutputPreference::Native)))
                .expect("open");
        assert!(
            matches!(dec.decode_path().path, DecodePath::Hardware { .. }),
            "{name}: {:?}",
            dec.decode_path()
        );
        let mut seen = Vec::new();
        while let Some(frame) = dec.decode_next().expect("decode") {
            let DecodedFrame::Linux(surface) = &frame.frame else {
                panic!("{name}: expected a DMABuf frame");
            };
            assert_eq!(surface.format, PixelFormat::Nv12, "{name}");
            assert_eq!((surface.width, surface.height), (W, H), "{name}");
            assert_eq!(surface.planes.len(), 2, "{name}");
            assert!(surface.planes.iter().all(|p| p.stride >= W), "{name}");
            assert!(surface.cpu_fallback.is_none(), "{name}: no CPU copy");
            if seen.is_empty() {
                eprintln!(
                    "{name}: modifier {:#x}, single fd {}, strides {:?}, offsets {:?}",
                    surface.modifier,
                    surface.is_single_fd,
                    surface.planes.iter().map(|p| p.stride).collect::<Vec<_>>(),
                    surface.planes.iter().map(|p| p.offset).collect::<Vec<_>>()
                );
            }
            let tex = renderer
                .import_frame(&device, &queue, &frame.frame, None)
                .expect("DMABuf import");
            let px = render(&device, &queue, &renderer, &tex);
            seen.push(counter_from_luma(|x, y| px[((y * W + x) * 4) as usize]));
        }
        assert_eq!(seen, (0..FRAMES).collect::<Vec<_>>(), "{name} counter");
    }
}

#[test]
#[ignore = "needs VA-API on an Intel GPU"]
fn hwmedia_cpu_output_unchanged() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for hw in [
        HwmediaVideoProvider::new(),
        vaapi(OutputPreference::Cpu(hwmedia::PixelFormat::Nv12)),
    ] {
        let mut dec =
            MediaVideoDecoder::open(&fixture("counter_h264.mkv"), providers(hw)).expect("open");
        assert!(matches!(
            dec.decode_path().path,
            DecodePath::Hardware { .. }
        ));
        let frame = dec.decode_next().expect("decode").expect("frame");
        let DecodedFrame::Cpu(cpu) = &frame.frame else {
            panic!("expected a CPU frame");
        };
        assert_eq!(cpu.format, PixelFormat::Nv12);
    }
}

#[test]
fn ten_bit_hevc_stays_software_with_native_output() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // shortcut: hwmedia c5a68d5's VA-API decodes 8 bit HEVC only, so no P010 DMABuf yet; upgrade when it decodes Main10.
    let dec = MediaVideoDecoder::open(
        &fixture("counter_hevc_10bit.mkv"),
        providers(vaapi(OutputPreference::Native)),
    )
    .expect("software fallback opens");
    assert_eq!(dec.decode_path().path, DecodePath::Software);
}

#[test]
#[ignore = "needs VA-API on an Intel GPU"]
fn importing_a_thousand_dmabuf_frames_leaves_no_fd_open() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (device, queue) = intel_device();
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let pass = || {
        let mut frames = 0;
        let mut dec = MediaVideoDecoder::open(
            &fixture("counter_h264.mkv"),
            providers(vaapi(OutputPreference::Native)),
        )
        .expect("open");
        while let Some(frame) = dec.decode_next().expect("decode") {
            let tex = renderer
                .import_frame(&device, &queue, &frame.frame, None)
                .expect("DMABuf import");
            drop(tex);
            frames += 1;
        }
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        frames
    };
    // The first pass opens the driver's own files.
    pass();
    let before = open_fds();
    let mut counts = Vec::new();
    let mut frames = 0;
    while frames < 1_000 {
        frames += pass();
        counts.push(open_fds());
    }
    eprintln!("{frames} frames imported, fds before {before}, after each pass {counts:?}");
    assert!(
        counts.iter().all(|&n| n == before),
        "fd count moved from {before}: {counts:?}"
    );
}

#[test]
#[ignore = "needs an Intel Vulkan device"]
fn importing_an_fd_that_is_not_open_fails_cleanly() {
    use lumina_video_core::video::{DmaBufPlane, LinuxGpuSurface};
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (device, queue) = intel_device();
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    // i32::MAX is past any fd limit, so it is never open.
    let plane = |offset| DmaBufPlane {
        fd: i32::MAX,
        offset,
        stride: W,
        size: 0,
    };
    // SAFETY: deliberately breaks the "valid fds" contract; the importer must refuse, not use it.
    let surface = unsafe {
        LinuxGpuSurface::new(
            vec![plane(0), plane(u64::from(W * H))],
            W,
            H,
            PixelFormat::Nv12,
            0,
            true,
            None,
            Arc::new(()),
        )
    };
    let before = open_fds();
    let err = renderer
        .import_frame(&device, &queue, &DecodedFrame::Linux(surface), None)
        .err()
        .expect("a closed fd must not import");
    assert!(
        err.to_string().contains("dup"),
        "error does not say why: {err}"
    );
    assert_eq!(open_fds(), before);
}
