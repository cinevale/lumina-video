#![cfg(all(target_os = "linux", feature = "hwmedia", feature = "ffmpeg"))]

#[path = "common/counter.rs"]
mod counter;

use std::sync::Arc;

use counter::{counter_from_luma, fixture, render, FRAMES, H, TARGET, W};

use hwmedia::{Codec, Direction, EmptyBackend, Media};
use lumina_video_core::decode_path::{DecodePath, DecodePathReason};
use lumina_video_core::gpu_video::{ColorParams, VideoRenderer};
use lumina_video_core::hwmedia_video::HwmediaVideoProvider;
use lumina_video_core::media_backend::{default_providers, MediaProviders};
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::{DecodedFrame, VideoDecoderBackend, VideoState};

const STREAMS: [(&str, u64); 2] = [
    ("counter_h264.mkv", 0xa5d9_778e_3f64_916e),
    ("counter_hevc.mkv", 0x6834_f659_5a75_7189),
];

fn fnv(hash: &mut u64, data: &[u8]) {
    for b in data {
        *hash = (*hash ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
    }
}

fn hardware_h264_hevc() -> bool {
    let caps = hwmedia::default_backend().capabilities();
    [Codec::H264, Codec::Hevc]
        .iter()
        .all(|codec| !caps.find(Media::Video, Direction::Decode, codec).is_empty())
}

fn providers() -> Arc<MediaProviders> {
    Arc::new(default_providers().expect("providers"))
}

fn providers_with_backend(backend: Arc<dyn hwmedia::Backend>) -> Arc<MediaProviders> {
    let mut p = providers();
    let inner = Arc::get_mut(&mut p).expect("unique providers");
    inner.hardware_video.clear();
    inner
        .hardware_video
        .push(Arc::new(HwmediaVideoProvider::with_backend(backend)));
    p
}

fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    std::env::set_var("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json");
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    assert!(adapter.get_info().name.to_lowercase().contains("llvmpipe"));
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

#[test]
fn hardware_decode_reports_hardware_with_the_provider_name() {
    if !hardware_h264_hevc() {
        eprintln!("no hardware H.264 and HEVC decode here, skipping");
        return;
    }
    for (name, _) in STREAMS {
        let decoder = MediaVideoDecoder::open(&fixture(name), providers()).expect("open");
        let info = decoder.decode_path();
        match info.path {
            DecodePath::Hardware { ref backend } => {
                assert!(backend.starts_with("hwmedia:"), "{backend}")
            }
            DecodePath::Software => panic!("{name} played in software: {:?}", info.reason),
        }
    }
}

#[test]
fn no_hardware_in_the_backend_plays_software_and_says_why() {
    let backend: Arc<dyn hwmedia::Backend> = Arc::new(EmptyBackend::new("none"));
    let mut decoder = MediaVideoDecoder::open(
        &fixture("counter_h264.mkv"),
        providers_with_backend(backend),
    )
    .expect("open");
    let info = decoder.decode_path();
    assert_eq!(info.path, DecodePath::Software);
    assert!(
        matches!(&info.reason, DecodePathReason::CapabilityQuery(why) if why.contains("hwmedia")),
        "{:?}",
        info.reason
    );
    assert!(decoder.decode_next().expect("software decode").is_some());
}

#[test]
fn twelve_bit_stream_plays_software_and_names_the_depth() {
    let dir = std::env::temp_dir().join(format!("lumina-12bit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join("twelve.mkv");
    let made = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"])
        .args(["-i", "testsrc2=s=64x64:r=10:d=0.3", "-c:v", "libx265"])
        .args(["-pix_fmt", "yuv420p12le", "-x265-params", "log-level=none"])
        .arg(&path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(
        made,
        "ffmpeg with 12 bit libx265 is needed to make the fixture"
    );
    let decoder = MediaVideoDecoder::open(path.to_str().expect("utf-8 path"), providers())
        .expect("software fallback opens");
    let info = decoder.decode_path();
    assert_eq!(info.path, DecodePath::Software);
    assert!(
        matches!(&info.reason, DecodePathReason::CapabilityQuery(why) if why.contains("12 bit")),
        "{:?}",
        info.reason
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn host_can_turn_hardware_off() {
    let decoder = MediaVideoDecoder::open_with(&fixture("counter_h264.mkv"), providers(), true)
        .expect("open");
    let info = decoder.decode_path();
    assert_eq!(info.path, DecodePath::Software);
    assert_eq!(info.reason, DecodePathReason::HardwareDisabledByHost);
}

#[test]
fn core_player_plays_through_hwmedia_and_reports_the_decode_path() {
    use lumina_video_core::player::CorePlayer;
    use std::time::{Duration, Instant};

    if !hardware_h264_hevc() {
        eprintln!("no hardware H.264 and HEVC decode here, skipping");
        return;
    }
    std::env::set_var("EGUI_VID_FAKE_AUDIO", "1");
    let mut player = CorePlayer::new(format!("file://{}", fixture("counter_h264.mkv")));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(20);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !matches!(player.state(), VideoState::Error(_)),
        "{:?}",
        player.state()
    );
    let info = player.decode_path().expect("decode path");
    assert!(
        matches!(&info.path, DecodePath::Hardware { backend } if backend.starts_with("hwmedia:")),
        "{info:?}"
    );
    player.play_with_muted(true);
    let mut counters = Vec::new();
    while counters.len() < 5 {
        assert!(Instant::now() < deadline, "no frames, got {counters:?}");
        if let Some(frame) = player.poll_new_frame() {
            let DecodedFrame::Cpu(cpu) = &frame.frame else {
                panic!("expected a CPU frame");
            };
            let y = &cpu.planes[0];
            counters.push(counter_from_luma(|x, yy| {
                y.data[yy as usize * y.stride + x as usize]
            }));
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    assert_eq!(counters[0], 0);
    assert!(counters.windows(2).all(|w| w[1] > w[0]), "{counters:?}");
}

#[test]
fn decoded_counter_and_checksum_match_on_hardware_and_lavapipe() {
    if !hardware_h264_hevc() {
        eprintln!("no hardware H.264 and HEVC decode here, skipping");
        return;
    }
    let lavapipe = headless_device();
    for (name, want_hash) in STREAMS {
        let mut dec = MediaVideoDecoder::open(&fixture(name), providers()).expect("open");
        assert!(
            matches!(dec.decode_path().path, DecodePath::Hardware { .. }),
            "{name} must decode in hardware"
        );
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut seen = Vec::new();
        let mut last_pts = None;
        let mut rendered = Vec::new();
        let renderer = lavapipe
            .as_ref()
            .map(|(d, _)| VideoRenderer::new(d, TARGET).expect("renderer"));
        if let (Some((_, queue)), Some(r)) = (lavapipe.as_ref(), renderer.as_ref()) {
            r.set_color_params(
                queue,
                ColorParams {
                    full_range: false,
                    bt601: false,
                    ..ColorParams::default()
                },
            );
        }
        while let Some(frame) = dec.decode_next().expect("decode") {
            assert!(last_pts.is_none_or(|p| frame.pts > p), "pts must increase");
            last_pts = Some(frame.pts);
            let DecodedFrame::Cpu(cpu) = &frame.frame else {
                panic!("expected a CPU frame");
            };
            assert_eq!((cpu.width, cpu.height), (W, H));
            let (y, uv) = (&cpu.planes[0], &cpu.planes[1]);
            for row in 0..H as usize {
                fnv(
                    &mut hash,
                    &y.data[row * y.stride..row * y.stride + W as usize],
                );
            }
            for row in 0..H as usize / 2 {
                fnv(
                    &mut hash,
                    &uv.data[row * uv.stride..row * uv.stride + W as usize],
                );
            }
            seen.push(counter_from_luma(|x, yy| {
                y.data[yy as usize * y.stride + x as usize]
            }));
            if let (Some((device, queue)), Some(r)) = (lavapipe.as_ref(), renderer.as_ref()) {
                let tex = r
                    .import_frame(device, queue, &frame.frame, None)
                    .expect("import");
                let px = render(device, queue, r, &tex);
                rendered.push(counter_from_luma(|x, yy| px[((yy * W + x) * 4) as usize]));
            }
        }
        assert_eq!(
            seen,
            (0..FRAMES).collect::<Vec<_>>(),
            "{name} decoded counter"
        );
        assert_eq!(
            hash, want_hash,
            "{name} NV12 checksum against the ffmpeg reference"
        );
        if lavapipe.is_some() {
            assert_eq!(
                rendered, seen,
                "{name} counter read back from lavapipe pixels"
            );
        }
    }
}

/// Regression: the frames of an edit list's lead-in (before the stream's start, negative timestamps, which FFmpeg
/// decodes only as references) were shown by the hardware path at time 0, ahead of the first real frame. The fixture
/// is `counter_h264.mkv` cut at 0.3 s by stream copy (`ffmpeg -ss 0.3 -i counter_h264.mkv -c copy -map 0:v`), so
/// its first 9 frames are lead-in.
#[test]
fn hardware_skips_the_lead_in_like_software() {
    if !hardware_h264_hevc() {
        eprintln!("no hardware H.264 and HEVC decode here, skipping");
        return;
    }
    let decode = |software: bool| {
        let mut dec = MediaVideoDecoder::open_with(
            &fixture("counter_h264_lead_in.mp4"),
            providers(),
            software,
        )
        .expect("open");
        let path = dec.decode_path().path;
        let mut frames = Vec::new();
        while let Some(frame) = dec.decode_next().expect("decode") {
            let DecodedFrame::Cpu(cpu) = &frame.frame else {
                panic!("expected a CPU frame");
            };
            let y = &cpu.planes[0];
            let counter = counter_from_luma(|x, yy| y.data[yy as usize * y.stride + x as usize]);
            frames.push((frame.pts.as_millis(), counter));
        }
        (path, frames)
    };
    let (hardware_path, hardware) = decode(false);
    assert!(
        matches!(hardware_path, DecodePath::Hardware { .. }),
        "{hardware_path:?}"
    );
    let (software_path, software) = decode(true);
    assert_eq!(software_path, DecodePath::Software);
    let first: Vec<_> = software.iter().take(2).collect();
    assert_eq!(first, [&(0, 9), &(33, 10)], "FFmpeg's own decode");
    assert_eq!(software.len(), FRAMES - 9);
    assert_eq!(hardware, software);
}
