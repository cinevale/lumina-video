//! Scrubbing seeks to keyframes (fast: the keyframe shows at once) and the seek on release is exact.
#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::sync::Arc;
use std::time::Duration;

use lumina_video_core::media_backend::default_providers;
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::VideoDecoderBackend;

fn first_frame(d: &mut MediaVideoDecoder) -> Duration {
    for _ in 0..500 {
        if let Some(frame) = d.decode_next().expect("decode") {
            return frame.pts;
        }
    }
    panic!("no frame");
}

#[test]
fn a_keyframe_seek_shows_the_keyframe_before_and_an_exact_seek_the_place() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("keyframe-seek");
    let clip = dir.join("keys.mp4");
    let built = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=320x240:r=25:d=6",
        ])
        .args([
            "-c:v",
            "libx264",
            "-g",
            "25",
            "-keyint_min",
            "25",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&clip)
        .status()
        .is_ok_and(|s| s.success());
    if !built {
        common::fixture_failed("ffmpeg cannot build the clip");
        return;
    }
    let mut d = MediaVideoDecoder::open(
        clip.to_str().unwrap(),
        Arc::new(default_providers().unwrap()),
    )
    .expect("open");
    first_frame(&mut d);
    d.seek_keyframe(Duration::from_millis(2_600))
        .expect("keyframe seek");
    assert_eq!(
        first_frame(&mut d),
        Duration::from_secs(2),
        "the keyframe before shows first"
    );
    d.seek(Duration::from_millis(2_600)).expect("exact seek");
    assert_eq!(
        first_frame(&mut d),
        Duration::from_millis(2_600),
        "the exact place shows first"
    );
    d.seek_keyframe(Duration::from_millis(4_000))
        .expect("on a keyframe");
    assert_eq!(first_frame(&mut d), Duration::from_secs(4));
    std::fs::remove_dir_all(dir).ok();
}
