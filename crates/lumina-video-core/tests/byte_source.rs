//! `ByteSourceDemuxerProvider`: FFmpeg reading Rust bytes through custom I/O. Compared against FFmpeg opening the
//! same file itself, with hostile sources (short reads, failing reads and seeks) and interrupted ones (cancelled
//! mid-read, a player dropped while a read or a seek waits on the source).

#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use lumina_video_core::ffmpeg_media::{providers, ByteSource, ByteSourceDemuxerProvider};
use lumina_video_core::media_backend::{Demuxer, DemuxerProvider, MediaError, MediaProviders};
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::{VideoDecoderBackend, VideoState};

const WAIT: Duration = Duration::from_secs(10);

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Blocks a source's reads and seeks until the test lets go, as a download waiting for data does.
#[derive(Default)]
struct Gate {
    // (holding, aborted)
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Gate {
    fn set(&self, holding: bool, aborted: bool) {
        *self.state.lock().unwrap() = (holding, aborted);
        self.changed.notify_all();
    }

    /// Waits while held; an error once aborted, as an owner ending a stalled read does.
    fn pass(&self, waiting: &Sender<()>) -> std::io::Result<()> {
        let mut state = self.state.lock().unwrap();
        if state.0 && !state.1 {
            let _ = waiting.send(());
        }
        while state.0 && !state.1 {
            state = self.changed.wait(state).unwrap();
        }
        if state.1 {
            return Err(std::io::ErrorKind::ConnectionAborted.into());
        }
        Ok(())
    }
}

/// A file read in odd ways.
struct Odd {
    file: File,
    // Reads return at most this many bytes, cycling 1..=max.
    max_read: Option<usize>,
    reads: usize,
    // Reading at or past this offset fails.
    fail_reads_from: Option<u64>,
    fail_seeks: bool,
    gate: Arc<Gate>,
    waiting: Sender<()>,
    // Raised after this many reads, as another thread cancelling mid-read would.
    cancel_after: Option<(usize, Arc<AtomicBool>)>,
    drops: Arc<AtomicUsize>,
}

impl Read for Odd {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.gate.pass(&self.waiting)?;
        self.reads += 1;
        if let Some((after, cancel)) = &self.cancel_after {
            if self.reads >= *after {
                cancel.store(true, Ordering::Release);
            }
        }
        if let Some(from) = self.fail_reads_from {
            if self.file.stream_position()? >= from {
                return Err(std::io::Error::other("the test source fails here"));
            }
        }
        let len = match self.max_read {
            Some(max) => buf.len().min(1 + self.reads % max),
            None => buf.len(),
        };
        self.file.read(&mut buf[..len])
    }
}

impl Seek for Odd {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.gate.pass(&self.waiting)?;
        if self.fail_seeks {
            return Err(std::io::Error::other("the test source can't seek"));
        }
        self.file.seek(pos)
    }
}

impl Drop for Odd {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

/// How to make each source, and what was made.
#[derive(Clone)]
struct Recipe {
    path: PathBuf,
    max_read: Option<usize>,
    fail_reads_from: Option<u64>,
    fail_seeks: bool,
    gate: Arc<Gate>,
    waiting: Sender<()>,
    cancel_after: Option<(usize, Arc<AtomicBool>)>,
    opened: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
}

impl Recipe {
    fn new(name: &str) -> (Self, std::sync::mpsc::Receiver<()>) {
        let (waiting, waits) = channel();
        let recipe = Self {
            path: fixture(name),
            max_read: None,
            fail_reads_from: None,
            fail_seeks: false,
            gate: Arc::default(),
            waiting,
            cancel_after: None,
            opened: Arc::default(),
            drops: Arc::default(),
        };
        (recipe, waits)
    }

    fn provider(&self) -> ByteSourceDemuxerProvider {
        let recipe = self.clone();
        ByteSourceDemuxerProvider::new(move |_url| {
            recipe.opened.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(Odd {
                file: File::open(&recipe.path)?,
                max_read: recipe.max_read,
                reads: 0,
                fail_reads_from: recipe.fail_reads_from,
                fail_seeks: recipe.fail_seeks,
                gate: Arc::clone(&recipe.gate),
                waiting: recipe.waiting.clone(),
                cancel_after: recipe.cancel_after.clone(),
                drops: Arc::clone(&recipe.drops),
            }) as Box<dyn ByteSource>)
        })
    }

    fn providers(&self) -> Arc<MediaProviders> {
        let mut providers = providers();
        providers.demuxer = Arc::new(self.provider());
        Arc::new(providers)
    }

    fn open(&self) -> Result<Box<dyn Demuxer>, MediaError> {
        self.provider().open("test:source")
    }

    /// Every source made has been dropped.
    fn all_dropped(&self) -> bool {
        self.drops.load(Ordering::SeqCst) == self.opened.load(Ordering::SeqCst)
    }
}

/// Every packet's stream, timestamps, key flag and bytes, to the end or the first error.
type Packets = Vec<(usize, Option<i64>, Option<i64>, bool, Vec<u8>)>;

fn packets(demuxer: &mut dyn Demuxer) -> (Packets, Result<(), MediaError>) {
    let mut out = Vec::new();
    loop {
        match demuxer.read() {
            Ok(Some(p)) => out.push((
                p.stream,
                p.pts,
                p.dts,
                p.keyframe,
                p.payload.bytes().to_vec(),
            )),
            Ok(None) => return (out, Ok(())),
            Err(e) => return (out, Err(e)),
        }
    }
}

/// FFmpeg opening the file itself: the reference.
fn reference(name: &str, seek: Option<Duration>) -> Packets {
    let path = fixture(name);
    let mut demuxer = providers()
        .demuxer
        .open(path.to_str().unwrap())
        .expect("FFmpeg opens the fixture");
    if let Some(to) = seek {
        demuxer.seek(to).expect("FFmpeg seeks the fixture");
    }
    let (packets, end) = packets(demuxer.as_mut());
    end.expect("FFmpeg reads the fixture to the end");
    assert!(packets.len() > 10, "{name}: only {} packets", packets.len());
    packets
}

#[test]
fn short_reads_give_the_same_packets_as_ffmpeg_opening_the_file() {
    for name in ["counter_h264.mkv", "counter_h264_lead_in.mp4"] {
        for max_read in [None, Some(1), Some(7), Some(4093)] {
            let (mut recipe, _) = Recipe::new(name);
            recipe.max_read = max_read;
            let mut demuxer = recipe.open().expect("opens");
            let (got, end) = packets(demuxer.as_mut());
            end.expect("reads to the end");
            assert!(
                got == reference(name, None),
                "{name}, reads of {max_read:?}: packets differ"
            );
            let to = Duration::from_millis(500);
            demuxer.seek(to).expect("seeks");
            let (got, end) = packets(demuxer.as_mut());
            end.expect("reads to the end after a seek");
            assert!(
                got == reference(name, Some(to)),
                "{name}, reads of {max_read:?}: packets after a seek differ"
            );
            drop(demuxer);
            assert!(
                recipe.all_dropped(),
                "{name}: the source outlived its demuxer"
            );
        }
    }
}

#[test]
fn frames_decoded_from_a_byte_source_equal_those_from_the_file() {
    let name = "counter_h264.mkv";
    let (recipe, _) = Recipe::new(name);
    let path = fixture(name);
    let mut ours =
        MediaVideoDecoder::open_with("test:source", recipe.providers(), true).expect("opens");
    let mut theirs =
        MediaVideoDecoder::open_with(path.to_str().unwrap(), Arc::new(providers()), true)
            .expect("opens");
    let mut count = 0;
    loop {
        let (a, b) = (
            ours.decode_next().expect("decodes"),
            theirs.decode_next().expect("decodes"),
        );
        let (a, b) = match (a, b) {
            (Some(a), Some(b)) => (a, b),
            (None, None) => break,
            (a, _) => panic!(
                "only one ended (ours: {}), after {count} frames",
                a.is_none()
            ),
        };
        assert_eq!(a.pts, b.pts, "frame {count}");
        let (a, b) = (
            a.frame.as_cpu().expect("CPU"),
            b.frame.as_cpu().expect("CPU"),
        );
        for (plane, (pa, pb)) in a.planes.iter().zip(&b.planes).enumerate() {
            assert!(pa.data == pb.data, "frame {count} plane {plane} differs");
        }
        count += 1;
    }
    assert!(count >= 25, "only {count} frames");
}

#[test]
fn a_source_failing_at_open_or_mid_stream_is_an_error_not_a_hang() {
    let name = "counter_h264.mkv";
    let size = std::fs::metadata(fixture(name)).unwrap().len();
    // At the first byte: the open fails, and says what the source said.
    let (mut recipe, _) = Recipe::new(name);
    recipe.fail_reads_from = Some(0);
    let Err(MediaError::Open(e)) = recipe.open() else {
        panic!("a source failing every read opened");
    };
    assert!(
        e.contains("test:source"),
        "the error doesn't name the source: {e}"
    );
    assert!(recipe.all_dropped(), "the failed source wasn't dropped");
    // Halfway: what came before is what FFmpeg reads from the file, then the read fails (or ends, for a packet
    // cut short) without a panic.
    let (mut recipe, _) = Recipe::new(name);
    recipe.fail_reads_from = Some(size / 2);
    let mut demuxer = recipe.open().expect("opens");
    let (got, end) = packets(demuxer.as_mut());
    let all = reference(name, None);
    assert!(
        got.len() < all.len(),
        "read all {} packets past a failing source",
        got.len()
    );
    assert!(
        got.len() > 2,
        "only {} packets before the failure",
        got.len()
    );
    // The last packet before the failure can be cut short; the ones before it are whole.
    assert!(
        got[..got.len() - 1] == all[..got.len() - 1],
        "packets before the failure differ"
    );
    assert!(
        matches!(end, Err(MediaError::Decode(_))),
        "a failing source looked like the end of the file: {end:?}"
    );
    drop(demuxer);
    assert!(recipe.all_dropped());
}

#[test]
fn a_source_that_cannot_seek_fails_the_seek_cleanly() {
    let name = "counter_h264.mkv";
    let (mut recipe, _) = Recipe::new(name);
    recipe.fail_seeks = true;
    // Matroska needs no seek to open: FFmpeg's size probe failing must not stop it.
    let mut demuxer = recipe.open().expect("opens without seeking");
    let first = demuxer.read().expect("reads").expect("a packet");
    assert!(
        matches!(
            demuxer.seek(Duration::from_millis(500)),
            Err(MediaError::Seek(_))
        ),
        "a seek on a source that can't seek succeeded"
    );
    // Reading on is safe: Matroska's failed seek has scanned forward for a cluster (to the end of this small
    // file), so what's left may be nothing, but every packet read is one of the file's, whole.
    let (rest, end) = packets(demuxer.as_mut());
    end.expect("reads on after the failed seek");
    let all = reference(name, None);
    assert_eq!(first.payload.bytes(), all[0].4.as_slice());
    assert!(
        rest.iter().all(|p| all.contains(p)),
        "a packet after the failed seek isn't one of the file's"
    );
    // MP4 jumps between its tracks' chunks while reading: without seeks it opens (index first) and then reads fail
    // with an error, never a wrong packet or a hang.
    let (mut recipe, _) = Recipe::new("counter_h264_lead_in.mp4");
    recipe.fail_seeks = true;
    let mut demuxer = recipe.open().expect("opens: the index comes first");
    let (got, end) = packets(demuxer.as_mut());
    let all = reference("counter_h264_lead_in.mp4", None);
    assert!(
        matches!(end, Err(MediaError::Decode(_))),
        "read every packet of an interleaved MP4 without seeking: {end:?}"
    );
    assert!(
        got[..] == all[..got.len()],
        "packets before the failed seek differ"
    );
}

#[test]
fn a_cancel_raised_mid_read_stops_the_open() {
    let (mut recipe, _) = Recipe::new("counter_h264.mkv");
    let cancel = Arc::new(AtomicBool::new(false));
    recipe.max_read = Some(1);
    recipe.cancel_after = Some((20, Arc::clone(&cancel)));
    let started = Instant::now();
    let result = recipe
        .provider()
        .open_cancellable("test:source", Arc::clone(&cancel));
    assert!(
        result.is_err(),
        "an open cancelled after 20 one-byte reads succeeded"
    );
    assert!(started.elapsed() < WAIT, "took {:?}", started.elapsed());
    assert!(recipe.all_dropped(), "the cancelled source wasn't dropped");
}

fn wait_for(what: &str, mut until: impl FnMut() -> bool) {
    let deadline = Instant::now() + WAIT;
    while !until() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::park_timeout(Duration::from_millis(2));
    }
}

/// Drops `player` and checks it returned promptly and dropped every source.
fn drop_promptly(player: CorePlayer, recipe: &Recipe) {
    let started = Instant::now();
    // On another thread, so a drop that never returns fails the test instead of hanging it.
    let (dropped, done) = channel();
    std::thread::spawn(move || {
        drop(player);
        let _ = dropped.send(());
    });
    done.recv_timeout(Duration::from_secs(2))
        .unwrap_or_else(|_| panic!("the player's drop didn't return within 2 s"));
    eprintln!("dropped in {:?}", started.elapsed());
    assert!(
        recipe.all_dropped(),
        "{} sources opened, {} dropped",
        recipe.opened.load(Ordering::SeqCst),
        recipe.drops.load(Ordering::SeqCst)
    );
}

#[test]
fn a_player_dropped_while_its_open_waits_on_the_source_returns_once_the_source_gives_up() {
    let (recipe, waits) = Recipe::new("counter_h264.mkv");
    recipe.gate.set(true, false);
    let mut player = CorePlayer::with_providers("test:source", recipe.providers());
    player.init_decoder();
    waits
        .recv_timeout(WAIT)
        .expect("the open reaches the source");
    assert!(!player.check_init_complete(), "opened past a held source");
    // The source's owner ends the wait, as gpui-video's torrent reader does before the player is dropped.
    recipe.gate.set(true, true);
    drop_promptly(player, &recipe);
}

#[test]
fn a_player_dropped_while_a_seek_waits_on_the_source_returns_once_the_source_gives_up() {
    let (recipe, waits) = Recipe::new("counter_h264.mkv");
    let mut player = CorePlayer::with_providers("test:source", recipe.providers());
    player.init_decoder();
    wait_for("the player to open", || player.check_init_complete());
    assert!(
        matches!(player.state(), VideoState::Ready),
        "{:?}",
        player.state()
    );
    player.play();
    wait_for("a frame", || player.poll_frame().is_some());
    recipe.gate.set(true, false);
    player.seek(Duration::from_millis(800));
    waits
        .recv_timeout(WAIT)
        .expect("the seek reaches the source");
    recipe.gate.set(true, true);
    drop_promptly(player, &recipe);
}

#[test]
fn a_player_on_a_byte_source_plays_and_seeks() {
    let (recipe, _) = Recipe::new("counter_h264.mkv");
    let mut player = CorePlayer::with_providers("test:source", recipe.providers());
    player.init_decoder();
    wait_for("the player to open", || player.check_init_complete());
    assert!(
        matches!(player.state(), VideoState::Ready),
        "{:?}",
        player.state()
    );
    player.set_muted(true);
    player.play();
    wait_for("a frame", || player.poll_frame().is_some());
    let target = Duration::from_millis(600);
    player.seek(target);
    // The fixture is 30 fps: the first frame at or after the target is within a frame of it.
    wait_for("a frame from the seek target", || {
        player
            .poll_frame()
            .is_some_and(|f| f.pts + Duration::from_millis(34) >= target)
    });
    drop_promptly(player, &recipe);
}
