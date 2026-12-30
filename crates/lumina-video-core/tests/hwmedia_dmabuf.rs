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
    // P010 planes import as R16 / RG16.
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
        ..Default::default()
    }))
    .expect("device")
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

/// FFmpeg's own decode of `name` as little endian P010: per frame, W x H luma words then W x H / 2 CbCr words.
fn ffmpeg_p010(name: &str) -> Vec<u16> {
    let out = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i", &fixture(name)])
        .args(["-f", "rawvideo", "-pix_fmt", "p010le", "-"])
        .output()
        .expect("run ffmpeg");
    assert!(out.status.success(), "ffmpeg could not decode {name}");
    out.stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

/// Copies a 16 bit texture (R16 or RG16) out row by row.
fn read_plane16(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    channels: u32,
) -> Vec<u16> {
    let row = width * channels * 2;
    let padded = row.div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(padded * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).ok();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    rx.recv().expect("map").expect("map ok");
    let data = slice.get_mapped_range().expect("mapped");
    (0..height as usize)
        .flat_map(|y| {
            let line = &data[y * padded as usize..y * padded as usize + row as usize];
            line.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn differing(got: &[u16], want: &[u16]) -> usize {
    got.iter().zip(want).filter(|(a, b)| a != b).count() + got.len().abs_diff(want.len())
}

#[test]
#[ignore = "needs VA-API on an Intel GPU (and hwmedia with Main 10)"]
fn hwmedia_p010_dmabuf() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let name = "counter_hevc_10bit.mkv";
    let reference = ffmpeg_p010(name);
    let (luma, chroma) = ((W * H) as usize, (W * H / 2) as usize);
    assert_eq!(reference.len(), FRAMES * (luma + chroma));
    let (device, queue) = intel_device();
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let mut dec =
        MediaVideoDecoder::open(&fixture(name), providers(vaapi(OutputPreference::Native)))
            .expect("open");
    assert!(
        matches!(dec.decode_path().path, DecodePath::Hardware { .. }),
        "{:?}",
        dec.decode_path()
    );
    let mut n = 0;
    while let Some(frame) = dec.decode_next().expect("decode") {
        let DecodedFrame::Linux(surface) = &frame.frame else {
            panic!("frame {n}: expected a DMABuf frame");
        };
        assert_eq!(surface.format, PixelFormat::P010);
        assert_eq!((surface.width, surface.height), (W, H));
        assert_eq!(surface.planes.len(), 2);
        assert!(surface.planes.iter().all(|p| p.stride >= W * 2));
        assert!(surface.cpu_fallback.is_none(), "no CPU copy");
        if n == 0 {
            eprintln!(
                "P010: modifier {:#x}, single fd {}, strides {:?}, offsets {:?}",
                surface.modifier,
                surface.is_single_fd,
                surface.planes.iter().map(|p| p.stride).collect::<Vec<_>>(),
                surface.planes.iter().map(|p| p.offset).collect::<Vec<_>>()
            );
        }
        let tex = renderer
            .import_frame(&device, &queue, &frame.frame, None)
            .expect("DMABuf import");
        assert!(tex.is_zero_copy());
        let y = read_plane16(&device, &queue, &tex.planes()[0], W, H, 1);
        let uv = read_plane16(&device, &queue, &tex.planes()[1], W / 2, H / 2, 2);
        let want = &reference[n * (luma + chroma)..(n + 1) * (luma + chroma)];
        assert_eq!(differing(&y, &want[..luma]), 0, "frame {n} luma");
        assert_eq!(differing(&uv, &want[luma..]), 0, "frame {n} chroma");
        n += 1;
    }
    assert_eq!(n, FRAMES);
}

#[test]
#[ignore = "needs VA-API on an Intel GPU (and hwmedia with Main 10)"]
fn hwmedia_p010_cpu_output() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let name = "counter_hevc_10bit.mkv";
    let reference = ffmpeg_p010(name);
    let (luma, chroma) = ((W * H) as usize, (W * H / 2) as usize);
    // NV12 is the CPU default; a 10 bit stream must come out as P010 instead.
    let hw = vaapi(OutputPreference::Cpu(hwmedia::PixelFormat::Nv12));
    let mut dec = MediaVideoDecoder::open(&fixture(name), providers(hw)).expect("open");
    assert!(
        matches!(dec.decode_path().path, DecodePath::Hardware { .. }),
        "{:?}",
        dec.decode_path()
    );
    let mut n = 0;
    while let Some(frame) = dec.decode_next().expect("decode") {
        let DecodedFrame::Cpu(cpu) = &frame.frame else {
            panic!("frame {n}: expected a CPU frame");
        };
        assert_eq!(cpu.format, PixelFormat::P010);
        let words = |i: usize| -> Vec<u16> {
            let p = &cpu.planes[i];
            let rows = if i == 0 { H } else { H / 2 } as usize;
            (0..rows)
                .flat_map(|r| {
                    p.data[r * p.stride..r * p.stride + W as usize * 2]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes(*c))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let want = &reference[n * (luma + chroma)..(n + 1) * (luma + chroma)];
        assert_eq!(differing(&words(0), &want[..luma]), 0, "frame {n} luma");
        assert_eq!(differing(&words(1), &want[luma..]), 0, "frame {n} chroma");
        n += 1;
    }
    assert_eq!(n, FRAMES);
}

#[test]
#[ignore = "needs VA-API on an Intel GPU"]
fn importing_a_thousand_dmabuf_frames_leaves_no_fd_open() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (device, queue) = intel_device();
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let pass = |name: &str| {
        let mut frames = 0;
        let mut dec =
            MediaVideoDecoder::open(&fixture(name), providers(vaapi(OutputPreference::Native)))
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
    // NV12 and P010 (two planes imported from one fd).
    for name in ["counter_h264.mkv", "counter_hevc_10bit.mkv"] {
        // The first pass opens the driver's own files.
        pass(name);
        let before = open_fds();
        let mut counts = Vec::new();
        let mut frames = 0;
        while frames < 1_000 {
            frames += pass(name);
            counts.push(open_fds());
        }
        eprintln!(
            "{name}: {frames} frames imported, fds before {before}, after each pass {counts:?}"
        );
        assert!(
            counts.iter().all(|&n| n == before),
            "{name}: fd count moved from {before}: {counts:?}"
        );
    }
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
