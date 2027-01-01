//! lumina's own HLS ([`ffmpeg_media::caching_provider`] plays an MPEG-TS HLS stream itself): it opens with one
//! segment per quality, follows a live playlist, changes quality at a segment boundary, and measures its downloads
//! for the automatic quality choice. Offline: a local server with a delay per request and a live window.
#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use lumina_video_core::demux_cache::CacheSettings;
use lumina_video_core::ffmpeg_media::{caching_provider, NetworkOptions};
use lumina_video_core::media_backend::{
    default_providers, Demuxer, DemuxerProvider, MediaProviders, StreamKind,
};
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::VideoDecoderBackend;

/// Two-second segments.
const SEGMENT: Duration = Duration::from_secs(2);

/// Four qualities of one 60 s clip (a keyframe a second, so every segment starts with one), sound in each.
fn build(dir: &Path) -> bool {
    std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=60"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=60"])
        .args([
            "-filter_complex",
            "[0:v]split=4[a][b][c][d];[b]scale=480:270[b2];[c]scale=320:180[c2];[d]scale=256:144[d2]",
        ])
        .args(["-map", "[a]", "-map", "[b2]", "-map", "[c2]", "-map", "[d2]"])
        .args(["-map", "1:a", "-map", "1:a", "-map", "1:a", "-map", "1:a"])
        .args(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "25"])
        .args(["-sc_threshold", "0"])
        .args(["-b:v:0", "1500k", "-b:v:1", "800k", "-b:v:2", "400k", "-b:v:3", "200k"])
        .args(["-c:a", "aac", "-b:a", "64k"])
        .args(["-f", "hls", "-hls_time", "2", "-hls_playlist_type", "vod"])
        .args(["-master_pl_name", "master.m3u8"])
        .args(["-var_stream_map", "v:0,a:0 v:1,a:1 v:2,a:2 v:3,a:3"])
        .arg("-hls_segment_filename")
        .arg(dir.join("s_%v_%d.ts"))
        .arg(dir.join("v_%v.m3u8"))
        .status()
        .is_ok_and(|s| s.success())
}

/// The fixture is built once for every test (the encode is the slow part).
fn fixture() -> Option<PathBuf> {
    static BUILT: Mutex<Option<Option<PathBuf>>> = Mutex::new(None);
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let mut built = BUILT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = built
        .get_or_insert_with(|| {
            let dir = common::scratch_dir("hls-engine");
            build(&dir).then_some(dir)
        })
        .clone();
    if dir.is_none() {
        common::fixture_failed("ffmpeg cannot build hls");
    }
    dir
}

struct Server {
    url: String,
    log: Arc<Mutex<Vec<(Instant, String)>>>,
    stop: Arc<AtomicBool>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

impl Server {
    fn requests(&self) -> Vec<String> {
        self.log
            .lock()
            .unwrap()
            .iter()
            .map(|(_, p)| p.clone())
            .collect()
    }

    fn segments(&self) -> Vec<String> {
        self.requests()
            .into_iter()
            .filter(|p| p.ends_with(".ts"))
            .collect()
    }
}

/// Serves `dir` with `delay` before each answer. `live`: each variant playlist is a window of the last five segments
/// of those "made" so far (six at the start, one more every segment's length), with no end.
fn serve(dir: PathBuf, delay: Duration, live: bool) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop = Arc::new(AtomicBool::new(false));
    let log = Arc::new(Mutex::new(Vec::new()));
    let started = Instant::now();
    {
        let (stop, log) = (Arc::clone(&stop), Arc::clone(&log));
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                };
                let (dir, log) = (dir.clone(), Arc::clone(&log));
                std::thread::spawn(move || {
                    stream.set_nonblocking(false).ok();
                    // Keep-alive: answer every request on the connection.
                    loop {
                        let mut request = Vec::new();
                        let mut byte = [0u8; 1];
                        while !request.ends_with(b"\r\n\r\n") {
                            match stream.read(&mut byte) {
                                Ok(1) => request.push(byte[0]),
                                _ => return,
                            }
                        }
                        let text = String::from_utf8_lossy(&request).to_string();
                        let path = text
                            .split_whitespace()
                            .nth(1)
                            .unwrap_or("/")
                            .trim_start_matches('/')
                            .split('?')
                            .next()
                            .unwrap_or("")
                            .to_owned();
                        log.lock().unwrap().push((Instant::now(), path.clone()));
                        std::thread::sleep(delay);
                        let body = match std::fs::read(dir.join(&path)) {
                            Ok(body) if live && path.starts_with("v_") => {
                                live_window(&String::from_utf8_lossy(&body), started.elapsed())
                                    .into_bytes()
                            }
                            Ok(body) => body,
                            Err(_) => {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n",
                                );
                                continue;
                            }
                        };
                        let head =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                        if stream.write_all(head.as_bytes()).is_err()
                            || stream.write_all(&body).is_err()
                        {
                            return;
                        }
                    }
                });
            }
        });
    }
    Server {
        url: format!("http://127.0.0.1:{port}/master.m3u8"),
        log,
        stop,
    }
}

fn live_window(vod: &str, elapsed: Duration) -> String {
    let segments: Vec<(&str, &str)> = {
        let lines: Vec<&str> = vod.lines().collect();
        lines
            .windows(2)
            .filter(|w| w[0].starts_with("#EXTINF"))
            .map(|w| (w[0], w[1]))
            .collect()
    };
    let made = (6 + (elapsed.as_millis() / SEGMENT.as_millis()) as usize).min(segments.len());
    let first = made.saturating_sub(5);
    let mut out = format!(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:{first}\n"
    );
    for (inf, uri) in &segments[first..made] {
        out.push_str(&format!("{inf}\n{uri}\n"));
    }
    out
}

fn provider() -> impl DemuxerProvider {
    caching_provider(NetworkOptions::default(), CacheSettings::default())
}

fn segment_number(path: &str) -> Option<(usize, u64)> {
    let rest = path.strip_prefix("s_")?.strip_suffix(".ts")?;
    let (variant, n) = rest.split_once('_')?;
    Some((variant.parse().ok()?, n.parse().ok()?))
}

/// The fix: FFmpeg's HLS opened each quality in turn (its playlist, then its first segment) before playing, over 20 s
/// for a five-quality live channel. lumina's opens them all at once and reads one segment of each.
#[test]
fn a_live_stream_opens_with_one_segment_per_quality_at_once() {
    let Some(dir) = fixture() else { return };
    let delay = Duration::from_millis(400);
    let server = serve(dir, delay, true);
    let provider = provider();
    let started = Instant::now();
    let demuxer = provider.open(&server.url).expect("open");
    let took = started.elapsed();
    let segments = server.segments();
    eprintln!("opened in {took:?}: {segments:?}");
    assert_eq!(demuxer.info().programs.len(), 4, "a program per quality");
    // Master, playlists, segments: three requests deep, whatever the number of qualities (FFmpeg: 1 + 2 per quality).
    assert!(
        took < delay * 5,
        "the open took {took:?} ({delay:?} a request)"
    );
    let mut per_variant = [0; 4];
    for s in &segments {
        let (v, _) = segment_number(s).expect("a segment name");
        per_variant[v] += 1;
    }
    assert_eq!(
        per_variant,
        [1, 1, 1, 1],
        "one segment per quality: {segments:?}"
    );
    // Three from the end of the window (segments 1..=5 listed at the start): segment 3.
    assert!(
        segments
            .iter()
            .all(|s| segment_number(s).is_some_and(|(_, n)| n == 3)),
        "{segments:?}"
    );
}

fn read_until(
    demuxer: &mut dyn Demuxer,
    what: &str,
    mut see: impl FnMut(usize, i64, bool) -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(40);
    loop {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        let packet = demuxer
            .read()
            .expect("read")
            .unwrap_or_else(|| panic!("ended before {what}"));
        let at = packet.dts.or(packet.pts).unwrap_or(0);
        if see(packet.stream, at, packet.keyframe) {
            return;
        }
    }
}

#[test]
fn a_live_playlist_is_followed_past_the_window_it_opened_with() {
    let Some(dir) = fixture() else { return };
    let server = serve(dir, Duration::ZERO, true);
    let provider = provider();
    let mut video = provider.open(&server.url).expect("open");
    let info = video.info().clone();
    let lowest = (0..4).min_by_key(|&p| info.programs[p].bit_rate).unwrap();
    video.set_active_streams(&[lowest]).expect("active");
    // Segments 3, 4, 5 were listed at the start; segment 8 comes only from playlists read again.
    read_until(&mut *video, "segment 8", |_, _, _| {
        server
            .segments()
            .iter()
            .any(|s| segment_number(s) == Some((lowest, 8)))
    });
    assert!(
        server
            .requests()
            .iter()
            .filter(|p| **p == format!("v_{lowest}.m3u8"))
            .count()
            >= 3,
        "the playlist is read again as the stream goes on"
    );
}

/// A quality change takes effect at a segment boundary: the old quality's video until then, the new one's from a
/// keyframe, never both for one time; the sound reader goes on without a repeat or a gap.
#[test]
fn a_quality_change_starts_at_a_segment_boundary_and_the_sound_goes_on() {
    let Some(dir) = fixture() else { return };
    let server = serve(dir, Duration::ZERO, false);
    let provider = provider();
    let mut video = provider.open(&server.url).expect("open video");
    let mut sound = provider.open(&server.url).expect("open sound");
    assert!(video.switches_at_boundaries());
    let info = video.info().clone();
    let by_rate = |p: usize| info.programs[p].bit_rate;
    let low = (0..4).min_by_key(|&p| by_rate(p)).unwrap();
    let high = (0..4).max_by_key(|&p| by_rate(p)).unwrap();
    let audio = info
        .streams
        .iter()
        .position(|s| s.kind == StreamKind::Audio)
        .expect("sound");
    assert!(
        info.programs.iter().all(|p| p.streams.contains(&audio)),
        "one sound stream for every quality"
    );
    video.set_active_streams(&[low]).unwrap();
    sound.set_active_streams(&[audio]).unwrap();
    let mut last_low = 0;
    read_until(
        &mut *video,
        "three seconds of the low quality",
        |s, at, _| {
            assert_eq!(s, low);
            last_low = at;
            at > 3 * 90_000
        },
    );
    video.set_active_streams(&[high, low]).unwrap();
    let mut first_high = None;
    read_until(&mut *video, "the high quality", |s, at, key| {
        if s == low {
            assert!(at > last_low, "the low quality went back");
            last_low = at;
            return false;
        }
        assert_eq!(s, high);
        assert!(key, "the new quality starts at a keyframe");
        first_high = Some(at);
        true
    });
    let first_high = first_high.unwrap();
    assert!(
        first_high > last_low,
        "both qualities for one time: low to {last_low}, high from {first_high}"
    );
    assert!(
        first_high - last_low <= 90_000 / 25 * 3,
        "a gap at the change"
    );
    video.set_active_streams(&[high]).unwrap();
    read_until(&mut *video, "more of the high quality", |s, at, _| {
        assert_eq!(s, high, "the low quality came back");
        at > first_high + 4 * 90_000
    });
    // The sound: every packet after the one before, no gap, all the way past the change.
    let mut last: Option<i64> = None;
    read_until(&mut *sound, "the sound past the change", |s, at, _| {
        assert_eq!(s, audio);
        if let Some(prev) = last {
            assert!(at > prev, "sound repeated: {prev} then {at}");
            assert!(
                at - prev < 90_000 / 10,
                "a gap in the sound: {prev} to {at}"
            );
        }
        last = Some(at);
        at > first_high + 2 * 90_000
    });
    let high_segments = server
        .segments()
        .iter()
        .filter(|s| segment_number(s).is_some_and(|(v, _)| v == high))
        .count();
    assert!(high_segments >= 2, "the high quality was fetched");
}

#[test]
fn a_seek_reads_from_the_segment_holding_the_place() {
    let Some(dir) = fixture() else { return };
    let server = serve(dir, Duration::ZERO, false);
    let provider = provider();
    let mut video = provider.open(&server.url).expect("open");
    let info = video.info().clone();
    assert!(
        info.duration.is_some_and(|d| d > Duration::from_secs(55)),
        "{:?}",
        info.duration
    );
    let low = (0..4).min_by_key(|&p| info.programs[p].bit_rate).unwrap();
    video.set_active_streams(&[low]).unwrap();
    let origin = info.origin();
    video.seek(origin + Duration::from_secs(41)).unwrap();
    let mut first = None;
    read_until(&mut *video, "a packet after the seek", |_, at, key| {
        first = Some((at, key));
        true
    });
    let (at, key) = first.unwrap();
    let origin_ticks = origin.as_micros() as i64 * 9 / 100;
    let place = at - origin_ticks;
    assert!(key, "starts at a keyframe");
    assert!(
        (40 * 90_000..=41 * 90_000).contains(&place),
        "landed at {place} ticks from the start, wanted 40-41 s"
    );
    assert!(
        server
            .segments()
            .iter()
            .any(|s| segment_number(s) == Some((low, 20))),
        "{:?}",
        server.segments()
    );
}

#[test]
fn what_the_engine_doesnt_handle_is_played_by_ffmpeg() {
    let Some(dir) = fixture() else { return };
    let server = serve(dir, Duration::ZERO, false);
    let provider = provider();
    // A quality's own playlist (no master): FFmpeg's HLS.
    let url = server.url.replace("master.m3u8", "v_0.m3u8");
    let mut demuxer = provider.open(&url).expect("open");
    assert!(!demuxer.switches_at_boundaries());
    assert!(demuxer.read().expect("read").is_some());
}

#[test]
fn closing_stops_the_downloads() {
    let Some(dir) = fixture() else { return };
    let server = serve(dir, Duration::from_millis(300), true);
    let provider = provider();
    let mut video = provider.open(&server.url).expect("open");
    video.set_active_streams(&[0]).unwrap();
    read_until(&mut *video, "a packet", |_, _, _| true);
    let started = Instant::now();
    drop(video);
    drop(provider);
    // The fetcher was joined: nothing asks the server for anything after this.
    let closed = started.elapsed();
    let asked = server.requests().len();
    assert!(closed < Duration::from_secs(1), "closing took {closed:?}");
    let until = Instant::now() + SEGMENT * 2;
    while Instant::now() < until {
        assert_eq!(server.requests().len(), asked, "a request after closing");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The automatic quality: on a live stream reading packets only goes as fast as the stream plays, so it measured the
/// stream's own rate and never went up. The segment downloads are the measure now.
#[test]
fn the_automatic_quality_goes_up_on_a_live_stream() {
    let Some(dir) = fixture() else { return };
    let server = serve(dir, Duration::ZERO, true);
    let mut providers: MediaProviders = default_providers().unwrap();
    providers.demuxer = Arc::new(provider());
    let mut decoder = MediaVideoDecoder::open(&server.url, Arc::new(providers)).expect("open");
    let lowest = decoder.active_variant();
    let deadline = Instant::now() + Duration::from_secs(40);
    while decoder.active_variant() == lowest || decoder.metadata().height <= 144 {
        assert!(
            Instant::now() < deadline,
            "stayed at the lowest quality: {:?}",
            decoder.active_variant()
        );
        let _ = decoder.decode_next().expect("decode");
    }
    eprintln!("now at {}p", decoder.metadata().height);
}

/// A reader's own cancel (a recording stopped) ends its reads at once; the player's reader plays on.
#[test]
fn a_cancelled_reader_ends_and_the_player_reads_on() {
    let Some(dir) = fixture() else { return };
    let server = serve(dir, Duration::ZERO, true);
    let provider = provider();
    let cancel = std::sync::Arc::new(AtomicBool::new(false));
    let mut video = provider.open(&server.url).expect("open");
    let mut recorder = provider
        .open_cancellable(&server.url, std::sync::Arc::clone(&cancel))
        .expect("open again");
    video.set_active_streams(&[0]).unwrap();
    assert!(recorder.read().expect("read").is_some());
    cancel.store(true, Ordering::Release);
    assert!(
        recorder.read().expect("read").is_none(),
        "cancelled: the end, packets or not"
    );
    read_until(&mut *video, "the player's packets", |_, _, _| true);
}
