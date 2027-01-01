//! Closed captions inside the video (CEA-608 in A/53 user data, as live channels carry them) are listed as a
//! subtitle track and shown when it's chosen.
#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use lumina_video_core::media_backend::default_providers;
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::VideoDecoderBackend;

/// A CEA-608 byte with its odd parity bit.
fn odd(b: u8) -> u8 {
    if b.count_ones() % 2 == 0 {
        b | 0x80
    } else {
        b
    }
}

fn pair(a: u8, b: u8) -> [u8; 2] {
    [odd(a), odd(b)]
}

/// The 608 bytes of frame `k` (25 a second): "HI" popped on at frame 6 (0.24 s), erased at frame 75 (3 s).
fn captions_of(k: usize) -> [u8; 2] {
    match k {
        0 | 1 => pair(0x14, 0x20), // resume caption loading
        2 | 3 => pair(0x14, 0x2E), // erase the hidden memory
        4 => pair(b'H', b'I'),
        5 | 6 => pair(0x14, 0x2F),   // end of caption: show it
        75 | 76 => pair(0x14, 0x2C), // erase what's shown
        _ => [0x80, 0x80],
    }
}

fn sei(pair: [u8; 2]) -> Vec<u8> {
    let t35 = [
        0xB5, 0x00, 0x31, b'G', b'A', b'9', b'4', 0x03, 0x41, 0xFF, 0xFC, pair[0], pair[1], 0xFF,
    ];
    let mut nal = vec![0, 0, 0, 1, 0x06, 4, t35.len() as u8];
    nal.extend_from_slice(&t35);
    nal.push(0x80);
    nal
}

/// An MPEG-TS file of 6 s of H.264 (no B-frames, so decode order is display order) with the captions above.
fn captioned(dir: &Path) -> Option<PathBuf> {
    let raw = dir.join("plain.h264");
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=6"])
        .args([
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-g",
            "25",
            "-x264-params",
            "aud=1",
            "-pix_fmt",
            "yuv420p",
        ])
        .args(["-f", "h264"])
        .arg(&raw)
        .status()
        .is_ok_and(|s| s.success());
    if !ok {
        return None;
    }
    let data = std::fs::read(&raw).ok()?;
    // Access units start at their delimiter (NAL type 9); each gets its frame's captions after it.
    let mut starts: Vec<usize> = (0..data.len().saturating_sub(4))
        .filter(|&i| data[i..i + 4] == [0, 0, 1, 9])
        .map(|i| if i > 0 && data[i - 1] == 0 { i - 1 } else { i })
        .collect();
    starts.push(data.len());
    let mut out = Vec::new();
    for (k, w) in starts.windows(2).enumerate() {
        let unit = &data[w[0]..w[1]];
        // The delimiter NAL is the start code and two bytes.
        let split = unit.iter().position(|&b| b == 9).map_or(0, |p| p + 2);
        out.extend_from_slice(&unit[..split]);
        out.extend_from_slice(&sei(captions_of(k)));
        out.extend_from_slice(&unit[split..]);
    }
    let with = dir.join("cc.h264");
    std::fs::write(&with, out).ok()?;
    let ts = dir.join("cc.ts");
    Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-r",
            "25",
            "-f",
            "h264",
            "-i",
        ])
        .arg(&with)
        .args(["-c", "copy"])
        .arg(&ts)
        .status()
        .is_ok_and(|s| s.success())
        .then_some(ts)
}

#[test]
fn closed_captions_in_the_video_are_a_subtitle_track_shown_when_chosen() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("closed-captions");
    let Some(ts) = captioned(&dir) else {
        common::fixture_failed("ffmpeg cannot build the captioned clip");
        return;
    };
    let mut d =
        MediaVideoDecoder::open(ts.to_str().unwrap(), Arc::new(default_providers().unwrap()))
            .expect("open");
    let media = d.media_info().expect("media info");
    assert!(
        media.snapshot().subtitle_tracks.is_empty(),
        "no track before captions are seen"
    );
    for _ in 0..5 {
        d.decode_next().expect("decode");
    }
    let tracks = media.snapshot().subtitle_tracks;
    let cc = tracks
        .iter()
        .find(|t| t.title.as_deref() == Some("Closed captions"))
        .expect("a captions track");
    d.select_subtitle_track(Some(cc.index)).expect("chosen");
    d.seek(Duration::ZERO).expect("seek");
    let mut last = Duration::ZERO;
    while last < Duration::from_secs(4) {
        if let Some(frame) = d.decode_next().expect("decode") {
            last = frame.pts;
        }
    }
    assert_eq!(
        media.cue_at(Duration::from_millis(100)),
        None,
        "before the caption"
    );
    assert_eq!(
        media.cue_at(Duration::from_millis(1_000)).as_deref(),
        Some("HI")
    );
    assert_eq!(
        media.cue_at(Duration::from_millis(3_500)),
        None,
        "after it was erased"
    );
    std::fs::remove_dir_all(dir).ok();
}
