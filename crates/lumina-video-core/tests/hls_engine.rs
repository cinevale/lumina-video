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

/// The open-time test runs alone: the others hold this shared (through their server) while they run; CPU taken by
/// their decoding, beside it, slowed its open past the limit. A test holds one server at a time (a second read, with
/// the writer waiting between, would wait forever).
static ALONE: std::sync::RwLock<()> = std::sync::RwLock::new(());

struct Server {
    url: String,
    _beside: Option<std::sync::RwLockReadGuard<'static, ()>>,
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
    let beside = ALONE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut server = serve_alone(dir, delay, live);
    server._beside = Some(beside);
    server
}

/// [`serve`], for the test that runs alone (holding [`ALONE`]).
fn serve_alone(dir: PathBuf, delay: Duration, live: bool) -> Server {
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
        _beside: None,
        log,
        stop,
    }
}

fn live_window(vod: &str, elapsed: Duration) -> String {
    // (discontinuity before it, #EXTINF, address) for each segment.
    let segments: Vec<(bool, &str, &str)> = {
        let lines: Vec<&str> = vod.lines().collect();
        (1..lines.len())
            .filter(|&i| lines[i - 1].starts_with("#EXTINF"))
            .map(|i| {
                let cut = i >= 2 && lines[i - 2] == "#EXT-X-DISCONTINUITY";
                (cut, lines[i - 1], lines[i])
            })
            .collect()
    };
    let made = (6 + (elapsed.as_millis() / SEGMENT.as_millis()) as usize).min(segments.len());
    let first = made.saturating_sub(5);
    let mut out = format!(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:{first}\n"
    );
    for (cut, inf, uri) in &segments[first..made] {
        if *cut {
            out.push_str("#EXT-X-DISCONTINUITY\n");
        }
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
    let _alone = ALONE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let delay = Duration::from_millis(400);
    let server = serve_alone(dir, delay, true);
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

/// Twelve seconds in two qualities, sound in each, as `kind`: "fmp4" (fMP4 segments), "aes" (AES-128 encrypted,
/// key `key.bin`), "renditions" (the sound in two renditions of its own, English and French), or "ad" (a live channel
/// whose second half is another clip, its clock starting over after a discontinuity).
fn build_kind(dir: &Path, kind: &str) -> bool {
    let run = |args: &[&str]| {
        std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(args)
            .current_dir(dir)
            .status()
            .is_ok_and(|s| s.success())
    };
    let input = |video: &str, tone: &str| -> Vec<String> {
        [
            "-f".into(),
            "lavfi".into(),
            "-i".into(),
            format!("{video}=s=320x180:r=25:d=12"),
            "-f".into(),
            "lavfi".into(),
            "-i".into(),
            format!("sine=frequency={tone}:sample_rate=48000:duration=12"),
        ]
        .into()
    };
    let common: Vec<&str> = vec![
        "-filter_complex",
        "[0:v]split=2[a][b];[b]scale=160:90[b2]",
        "-map",
        "[a]",
        "-map",
        "[b2]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "25",
        "-sc_threshold",
        "0",
        "-b:v:0",
        "600k",
        "-b:v:1",
        "200k",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-f",
        "hls",
        "-hls_time",
        "2",
        "-hls_playlist_type",
        "vod",
        "-master_pl_name",
        "master.m3u8",
    ];
    let with = |extra: &[&str], inputs: Vec<String>| {
        let mut args: Vec<&str> = inputs.iter().map(String::as_str).collect();
        args.extend_from_slice(&common);
        args.extend_from_slice(extra);
        run(&args)
    };
    match kind {
        "fmp4" => with(
            &[
                "-map",
                "1:a",
                "-map",
                "1:a",
                "-hls_segment_type",
                "fmp4",
                "-hls_fmp4_init_filename",
                "init_%v.mp4",
                "-var_stream_map",
                "v:0,a:0 v:1,a:1",
                "-hls_segment_filename",
                "s_%v_%d.m4s",
                "v_%v.m3u8",
            ],
            input("testsrc2", "440"),
        ),
        "aes" => {
            let info = format!("key.bin\n{}\n", dir.join("key.bin").display());
            std::fs::write(dir.join("key.bin"), b"0123456789abcdef").is_ok()
                && std::fs::write(dir.join("keyinfo"), info).is_ok()
                && with(
                    &[
                        "-map",
                        "1:a",
                        "-map",
                        "1:a",
                        "-hls_key_info_file",
                        "keyinfo",
                        "-var_stream_map",
                        "v:0,a:0 v:1,a:1",
                        "-hls_segment_filename",
                        "s_%v_%d.ts",
                        "v_%v.m3u8",
                    ],
                    input("testsrc2", "440"),
                )
        }
        "renditions" => {
            let mut inputs = input("testsrc2", "440");
            inputs.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=880:sample_rate=48000:duration=12",
                ]
                .map(String::from),
            );
            with(
                &[
                    "-map",
                    "1:a",
                    "-map",
                    "2:a",
                    "-var_stream_map",
                    "a:0,agroup:aud,language:en,name:English,default:yes \
                     a:1,agroup:aud,language:fr,name:French v:0,agroup:aud v:1,agroup:aud",
                    "-hls_segment_filename",
                    "s_%v_%d.ts",
                    "v_%v.m3u8",
                ],
                inputs,
            )
        }
        "ad" => {
            // Two clips, each its own clock; the channel plays the first, then (after a discontinuity) the second.
            let ok = ["show", "ad"]
                .iter()
                .zip([("testsrc2", "440"), ("smptebars", "880")])
                .all(|(name, (video, tone))| {
                    std::fs::create_dir_all(dir.join(name)).is_ok()
                        && with(
                            &[
                                "-map",
                                "1:a",
                                "-map",
                                "1:a",
                                "-var_stream_map",
                                "v:0,a:0 v:1,a:1",
                                "-hls_segment_filename",
                                &format!("{name}/s_%v_%d.ts"),
                                &format!("{name}/v_%v.m3u8"),
                            ],
                            input(video, tone),
                        )
                });
            ok && (0..2).all(|v| {
                let read =
                    |name: &str| std::fs::read_to_string(dir.join(format!("{name}/v_{v}.m3u8")));
                let (Ok(show), Ok(ad)) = (read("show"), read("ad")) else {
                    return false;
                };
                let segments = |body: &str, name: &str| -> String {
                    body.lines()
                        .filter(|l| l.starts_with("#EXTINF") || !l.starts_with('#'))
                        .map(|l| {
                            if l.starts_with('#') {
                                format!("{l}\n")
                            } else {
                                format!("{name}/{l}\n")
                            }
                        })
                        .collect()
                };
                let body = format!(
                    "#EXTM3U\n#EXT-X-TARGETDURATION:2\n{}#EXT-X-DISCONTINUITY\n{}",
                    segments(&show, "show"),
                    segments(&ad, "ad")
                );
                std::fs::write(dir.join(format!("v_{v}.m3u8")), body).is_ok()
            }) && std::fs::copy(dir.join("show/master.m3u8"), dir.join("master.m3u8")).is_ok()
        }
        _ => false,
    }
}

fn fixture_kind(kind: &'static str) -> Option<PathBuf> {
    static BUILT: Mutex<Vec<(&str, Option<PathBuf>)>> = Mutex::new(Vec::new());
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let mut built = BUILT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, dir)) = built.iter().find(|(k, _)| *k == kind) {
        return dir.clone();
    }
    let dir = common::scratch_dir(&format!("hls-engine-{kind}"));
    let dir = build_kind(&dir, kind).then_some(dir);
    if dir.is_none() {
        common::fixture_failed(&format!("ffmpeg cannot build the {kind} stream"));
    }
    built.push((kind, dir.clone()));
    dir
}

/// Decodes through the player until `until` of video has played (from the first frame), the frames' times in order.
fn play(url: &str, until: Duration) -> (MediaVideoDecoder, Vec<Duration>) {
    let mut providers: MediaProviders = default_providers().unwrap();
    providers.demuxer = Arc::new(provider());
    let mut decoder = MediaVideoDecoder::open(url, Arc::new(providers)).expect("open");
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut times: Vec<Duration> = Vec::new();
    while times
        .last()
        .zip(times.first())
        .is_none_or(|(l, f)| l.saturating_sub(*f) < until)
    {
        assert!(Instant::now() < deadline, "played {:?}", times.last());
        if let Some(frame) = decoder.decode_next().expect("decode") {
            times.push(frame.pts);
        }
    }
    (decoder, times)
}

/// fMP4 segments (an init segment, then fragments): lumina's HLS plays them, quality changes included, and reads each
/// quality's init segment once.
#[test]
fn fmp4_segments_are_played_by_the_engine() {
    let Some(dir) = fixture_kind("fmp4") else {
        return;
    };
    let server = serve(dir, Duration::ZERO, false);
    let provider = provider();
    let mut video = provider.open(&server.url).expect("open");
    assert!(video.switches_at_boundaries(), "lumina's HLS, not FFmpeg's");
    let info = video.info().clone();
    let low = (0..2).min_by_key(|&p| info.programs[p].bit_rate).unwrap();
    let high = 1 - low;
    video.set_active_streams(&[low]).unwrap();
    // fMP4 keeps the encoder's clock (1/12800 here), not MPEG-TS's 90 kHz.
    let (num, den) = info.streams[low].time_base;
    read_until(&mut *video, "two seconds of the low quality", |s, at, _| {
        assert_eq!(s, low);
        at * i64::from(num) > 2 * i64::from(den)
    });
    video.set_active_streams(&[high, low]).unwrap();
    // Read flat out, the low quality (all of it stored) outruns the fetcher; the player reads at the pace it plays.
    // So: the high quality's last segment fetched first (waiting on the server's log), then the change is at the
    // next boundary.
    let deadline = Instant::now() + Duration::from_secs(20);
    while !server.requests().contains(&format!("s_{high}_5.m4s")) {
        assert!(Instant::now() < deadline, "the high quality wasn't fetched");
        std::thread::sleep(Duration::from_millis(10));
    }
    read_until(&mut *video, "the high quality", |s, _, key| {
        if s == high {
            assert!(key, "starts at a keyframe");
        }
        s == high
    });
    let (_, times) = play(&server.url, Duration::from_secs(4));
    assert!(times.windows(2).all(|w| w[0] < w[1]), "frames in order");
    // Two opens, each reading a quality's init segment at most twice (its probe, then the fetcher).
    for q in 0..2 {
        let reads = server
            .requests()
            .iter()
            .filter(|r| **r == format!("init_{q}.mp4"))
            .count();
        assert!(
            (1..=4).contains(&reads),
            "init_{q} read {reads} times: {:?}",
            server.requests()
        );
    }
}

/// AES-128 segments are decrypted by lumina's HLS (the key read once), and a wrong key plays nothing rather than
/// noise, without hanging.
#[test]
fn aes_128_segments_are_decrypted_and_a_wrong_key_refused() {
    let Some(dir) = fixture_kind("aes") else {
        return;
    };
    let server = serve(dir.clone(), Duration::ZERO, false);
    let demuxer = provider().open(&server.url).expect("open");
    assert!(
        demuxer.switches_at_boundaries(),
        "lumina's HLS, not FFmpeg's"
    );
    drop(demuxer);
    let (_, times) = play(&server.url, Duration::from_secs(6));
    assert!(times.windows(2).all(|w| w[0] < w[1]), "frames in order");
    let keys = server.requests().iter().filter(|r| *r == "key.bin").count();
    assert!(keys <= 6, "the key read {keys} times");

    let wrong = common::scratch_dir("hls-engine-aes-wrong");
    for entry in std::fs::read_dir(&dir).unwrap().flatten() {
        std::fs::copy(entry.path(), wrong.join(entry.file_name())).unwrap();
    }
    std::fs::write(wrong.join("key.bin"), b"not the right key").unwrap();
    drop(server);
    let server = serve(wrong, Duration::ZERO, false);
    let started = Instant::now();
    if let Ok(mut demuxer) = provider().open(&server.url) {
        let mut read = 0;
        while let Ok(Some(_)) = demuxer.read() {
            read += 1;
            assert!(
                read < 100_000 && started.elapsed() < Duration::from_secs(30),
                "played on"
            );
        }
    }
    assert!(started.elapsed() < Duration::from_secs(30));
}

/// Sound in renditions of its own: each is a sound track with its language; the sound reader reads the one chosen,
/// and a change of language goes on from where the sound was; a reader asked for everything (a recording) gets the
/// video and every language, in time order.
#[test]
fn sound_renditions_are_tracks_read_from_their_own_playlists() {
    let Some(dir) = fixture_kind("renditions") else {
        return;
    };
    let server = serve(dir, Duration::ZERO, false);
    let provider = provider();
    let mut sound = provider.open(&server.url).expect("open");
    assert!(sound.switches_at_boundaries(), "lumina's HLS, not FFmpeg's");
    let info = sound.info().clone();
    let tracks: Vec<_> = info
        .streams
        .iter()
        .filter(|s| s.kind == StreamKind::Audio)
        .map(|s| (s.index, s.language.clone(), s.default))
        .collect();
    assert_eq!(tracks.len(), 2, "{tracks:?}");
    let (en, fr) = (tracks[0].0, tracks[1].0);
    assert_eq!(tracks[0].1.as_deref(), Some("en"));
    assert!(tracks[0].2 && !tracks[1].2, "English is the default");
    assert!(info
        .programs
        .iter()
        .all(|p| p.streams.contains(&en) && p.streams.contains(&fr)));

    sound.set_active_streams(&[en]).unwrap();
    let mut last = 0;
    read_until(&mut *sound, "five seconds of English", |s, at, _| {
        assert_eq!(s, en);
        last = at;
        at > 5 * 90_000
    });
    let french_before = server
        .requests()
        .iter()
        .filter(|r| r.starts_with("s_French"))
        .count();
    assert!(
        french_before <= 1,
        "French fetched unasked: {:?}",
        server.requests()
    );
    sound.set_active_streams(&[fr]).unwrap();
    read_until(&mut *sound, "French", |s, at, _| {
        assert_eq!(s, fr);
        assert!(
            at > last - 3 * 90_000,
            "French from the start ({at}), not from where the sound was ({last})"
        );
        true
    });

    let mut all = provider.open(&server.url).expect("open");
    let (mut saw_video, mut saw_en, mut saw_fr) = (false, false, false);
    let mut previous: Option<i64> = None;
    // Only a PES's first AAC frame has a time (the ones after it, none: read as 0 here).
    read_until(
        &mut *all,
        "video and both languages past four seconds",
        |s, at, _| {
            if at == 0 {
                return false;
            }
            saw_video |= info.streams[s].kind == StreamKind::Video;
            saw_en |= s == en;
            saw_fr |= s == fr;
            if let Some(p) = previous {
                assert!(at >= p - 90_000 / 2, "out of order: {p} then {at}");
            }
            previous = Some(at);
            saw_video && saw_en && saw_fr && at > 4 * 90_000
        },
    );

    let (decoder, times) = play(&server.url, Duration::from_secs(3));
    assert!(times.windows(2).all(|w| w[0] < w[1]));
    drop(decoder);
}

/// A live ad break: after a discontinuity the segments are another clip, its clock starting over. The player plays
/// on through it, without stopping or an error.
#[test]
fn a_live_ad_break_plays_through_its_discontinuity() {
    let Some(dir) = fixture_kind("ad") else {
        return;
    };
    let server = serve(dir, Duration::ZERO, true);
    let mut providers: MediaProviders = default_providers().unwrap();
    providers.demuxer = Arc::new(provider());
    let mut decoder = MediaVideoDecoder::open(&server.url, Arc::new(providers)).expect("open");
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut frames = 0;
    while !server.segments().iter().any(|s| s.starts_with("ad/")) || frames < 25 * 6 {
        assert!(
            Instant::now() < deadline,
            "stalled after {frames} frames: {:?}",
            server.segments()
        );
        if decoder
            .decode_next()
            .expect("decode through the break")
            .is_some()
        {
            frames += 1;
        }
    }
    let ad_frames_at = frames;
    let until = Instant::now() + Duration::from_secs(30);
    while frames < ad_frames_at + 25 * 4 {
        assert!(
            Instant::now() < until,
            "stopped at the break: {frames} frames"
        );
        if decoder
            .decode_next()
            .expect("decode after the break")
            .is_some()
        {
            frames += 1;
        }
    }
}
