#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{build_hls, serve};
use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

/// Regression: a live channel whose playlists list their segments as ad-tracking links with no file extension
/// (`…/1080p_6046040?bcn=1&…`, answered with a redirect to the `.ts`) didn't open: "No video stream found". FFmpeg
/// refuses HLS segments without a media extension unless told not to be picky; web sources are already held to web
/// protocols (`protocol_whitelist`), which is what that check stands in for.
#[test]
fn hls_segments_without_an_extension_play() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("hls-extensionless");
    if !build_hls(&dir) {
        common::fixture_failed("ffmpeg cannot build hls");
        return;
    }
    // Every segment renamed without its ".ts", and listed as a link with a query, as the channel lists them.
    for entry in std::fs::read_dir(&dir).expect("the hls folder") {
        let path = entry.expect("an entry").path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_owned();
        if let Some(stem) = name.strip_suffix(".ts") {
            std::fs::rename(&path, dir.join(stem)).expect("renamed");
        } else if name.starts_with("v_") && name.ends_with(".m3u8") {
            let text = std::fs::read_to_string(&path).expect("a playlist");
            let text: String = text
                .lines()
                .map(|l| match l.strip_suffix(".ts") {
                    Some(stem) if !l.starts_with('#') => format!("{stem}?bcn=1&seg=1\n"),
                    _ => format!("{l}\n"),
                })
                .collect();
            std::fs::write(&path, text).expect("rewritten");
        }
    }
    let stop = Arc::new(AtomicBool::new(false));
    let port = serve(dir.clone(), Arc::clone(&stop));
    let mut player = CorePlayer::new(format!("http://127.0.0.1:{port}/master.m3u8"));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(40);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        !matches!(player.state(), VideoState::Error(_)),
        "{:?}",
        player.state()
    );
    player.play();
    let until = Instant::now() + Duration::from_secs(20);
    while player.poll_frame().is_none() {
        assert!(Instant::now() < until, "no frame from the stream");
        std::thread::sleep(Duration::from_millis(10));
    }
    stop.store(true, Ordering::Relaxed);
    std::fs::remove_dir_all(dir).ok();
}
