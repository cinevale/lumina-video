//! A packet cache for network sources, shared by every demuxer a player opens on one source (mpv's demuxer
//! cache): one network reader fills it, and each demuxer the player asks for (video, audio) reads it with its own
//! cursor, so the source is fetched once.
//!
//! - **Read ahead** of the slowest reader, up to [`CacheSettings::ahead_bytes`].
//! - **A back buffer**: what's been read stays, up to [`CacheSettings::back_time`] and
//!   [`CacheSettings::back_bytes`] behind the slowest reader, so a seek back into it is instant, even on a live
//!   stream that can't seek.
//! - **A ready threshold** ([`CacheSettings::cushion`]): a reader waits until that much is cached ahead of it, at the
//!   start and whenever it ran dry (a live stream played some seconds behind its edge).
//! - **Its state** ([`CacheHandle::state`]): how much is cached behind and ahead of the readers, whether it ended.
//!
//! Threads: the network reader is owned by [`Source`], which the provider (one per player) keeps until it's dropped
//! or opens another source, and every reader shares; then it's stopped (the demuxer's interrupt makes a blocking
//! read return at once) and joined. A player opens and drops demuxers as it goes (its probe, a decoder reopened):
//! the source stays cached between them.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::media_backend::{
    ContainerInfo, Demuxer, DemuxerProvider, MediaError, Packet, StreamKind,
};

/// How a cache behaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheSettings {
    /// How much is kept behind the slowest reader, in time (`LIVE_REWIND`: a minute).
    pub back_time: Duration,
    /// ... and in bytes (192 MiB, `MpvPlayer.cpp:824-828`).
    pub back_bytes: u64,
    /// How much is read ahead of the slowest reader, in bytes.
    pub ahead_bytes: u64,
    /// How much must be cached ahead before a reader goes on (at the start and after it ran dry); zero: none.
    pub cushion: Duration,
}

impl Default for CacheSettings {
    fn default() -> Self {
        Self {
            back_time: Duration::from_secs(60),
            back_bytes: 192 << 20,
            ahead_bytes: 256 << 20,
            cushion: Duration::ZERO,
        }
    }
}

/// How much a cache holds around its readers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheState {
    /// Cached behind the slowest reader: how far a seek back is instant.
    pub back: Duration,
    /// Cached ahead of the slowest reader.
    pub ahead: Duration,
    /// The source has ended (all of what's left is cached).
    pub ended: bool,
}

/// Opens the network demuxer behind a cache; `interrupt` returns true when an open or read should stop.
pub type Opener = dyn Fn(&str, Box<dyn FnMut() -> bool + Send>) -> Result<Box<dyn Demuxer>, MediaError>
    + Send
    + Sync;

/// Whether a location is fetched over the network (only those are cached).
pub type IsNetwork = fn(&str) -> bool;

/// A [`DemuxerProvider`] that caches a network source for every demuxer opened on it; anything else is opened by
/// `opener` directly.
pub struct CachingDemuxerProvider {
    opener: Arc<Opener>,
    is_network: IsNetwork,
    settings: CacheSettings,
    current: Current,
    /// Held while a source opens (see `open_cancellable`).
    opening: Mutex<()>,
    front: Option<Arc<dyn Front>>,
}

/// Plays some network sources without the cache, tried first for each (lumina's HLS, which fetches segments
/// itself).
pub trait Front: Send + Sync {
    /// A demuxer on `url`, or `None` to leave it to the cache.
    fn open(
        &self,
        url: &str,
        cancel: &Arc<AtomicBool>,
    ) -> Option<Result<Box<dyn Demuxer>, MediaError>>;
    /// How much is held around the readers of the source it plays, if it plays one.
    fn state(&self) -> Option<CacheState>;
}

/// Reads a cache's state from outside (the app's LIVE mark and minute bar).
#[derive(Clone)]
pub struct CacheHandle(Current, Option<Arc<dyn Front>>);

/// The source a provider caches now, and its URL.
type Current = Arc<Mutex<Option<(String, Arc<Source>)>>>;

impl CacheHandle {
    /// The state of the source being played, while one is cached.
    pub fn state(&self) -> Option<CacheState> {
        lock(&self.0)
            .as_ref()
            .map(|(_, source)| source.state())
            .or_else(|| self.1.as_ref()?.state())
    }
}

impl Drop for CachingDemuxerProvider {
    /// The player closing: its source stops (once no reader holds it either).
    fn drop(&mut self) {
        let source = lock(&self.current).take();
        drop(source);
    }
}

impl CachingDemuxerProvider {
    /// A cache opening network sources with `opener`, behaving as `settings`.
    pub fn new(opener: Arc<Opener>, is_network: IsNetwork, settings: CacheSettings) -> Self {
        Self {
            opener,
            is_network,
            settings,
            current: Arc::new(Mutex::new(None)),
            opening: Mutex::new(()),
            front: None,
        }
    }

    /// Tries `front` first for every network source.
    #[must_use]
    pub fn with_front(mut self, front: Arc<dyn Front>) -> Self {
        self.front = Some(front);
        self
    }

    /// Reads the state of what this provider caches.
    pub fn handle(&self) -> CacheHandle {
        CacheHandle(Arc::clone(&self.current), self.front.clone())
    }
}

impl DemuxerProvider for CachingDemuxerProvider {
    fn name(&self) -> &str {
        "cache"
    }

    fn open(&self, url: &str) -> Result<Box<dyn Demuxer>, MediaError> {
        self.open_cancellable(url, Arc::new(AtomicBool::new(false)))
    }

    fn open_cancellable(
        &self,
        url: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn Demuxer>, MediaError> {
        if !(self.is_network)(url) {
            return (self.opener)(url, Box::new(move || cancel.load(Ordering::Acquire)));
        }
        // One open at a time: a player's demuxers open at the same moment (its probe, its decoder), and the second
        // must share the first's source, not fetch its own. A lock of its own, so the state (read every frame)
        // never waits for a network open.
        let _opening = lock(&self.opening);
        if let Some(opened) = self.front.as_ref().and_then(|f| f.open(url, &cancel)) {
            // Another source this provider cached stops.
            let replaced = lock(&self.current).take();
            drop(replaced);
            return opened;
        }
        let existing = lock(&self.current)
            .as_ref()
            .filter(|(at, _)| at == url)
            .map(|(_, source)| Arc::clone(source));
        let source = match existing {
            Some(source) => source,
            None => {
                let source = Source::open(&self.opener, url, self.settings, Arc::clone(&cancel))?;
                // Replaces (and so stops) another source this provider cached.
                *lock(&self.current) = Some((url.to_owned(), Arc::clone(&source)));
                source
            }
        };
        Ok(Box::new(Reader::new(source, cancel)))
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A packet in the cache, with its time.
struct Entry {
    packet: Packet,
    /// Its time in µs (dts, else pts, in the stream's time base).
    at: i64,
    bytes: u64,
    /// The bytes pushed before it since the cache started: bytes between two places is a subtraction.
    offset: u64,
    /// A video keyframe (or, with no video, any packet): where a reader can start.
    entry_point: bool,
}

struct Cache {
    entries: VecDeque<Entry>,
    /// The sequence number of `entries[0]`.
    first: u64,
    bytes: u64,
    /// The bytes pushed since the cache started.
    pushed: u64,
    ended: bool,
    error: Option<String>,
    /// Each reader's next packet, by sequence number.
    cursors: HashMap<u64, u64>,
    next_reader: u64,
    /// A network seek asked for (µs), and the last one made: a second reader seeking to the same place doesn't
    /// fetch again.
    seek_to: Option<i64>,
    last_seek: Option<i64>,
    /// Counts network seeks (readers wait for theirs).
    generation: u64,
}

impl Cache {
    fn end(&self) -> u64 {
        self.first + self.entries.len() as u64
    }

    /// The slowest reader's place; with none, the start of the cache (so reading ahead stays bounded).
    fn slowest(&self) -> u64 {
        self.cursors.values().copied().min().unwrap_or(self.first)
    }

    fn at_seq(&self, seq: u64) -> Option<&Entry> {
        usize::try_from(seq.checked_sub(self.first)?)
            .ok()
            .and_then(|i| self.entries.get(i))
    }

    fn newest_at(&self) -> Option<i64> {
        self.entries.back().map(|e| e.at)
    }

    /// Drops what's behind every reader past the back buffer's limits.
    fn evict(&mut self, settings: &CacheSettings) {
        let slowest = self.slowest();
        let Some(slowest_at) = self
            .at_seq(slowest)
            .map(|e| e.at)
            .or_else(|| self.newest_at())
        else {
            return;
        };
        let back_us = i64::try_from(settings.back_time.as_micros()).unwrap_or(i64::MAX);
        while self.first < slowest {
            let Some(front) = self.entries.front() else {
                break;
            };
            let behind_bytes = self.bytes_between(self.first, slowest);
            if behind_bytes <= settings.back_bytes && slowest_at.saturating_sub(front.at) <= back_us
            {
                break;
            }
            self.bytes -= front.bytes;
            self.entries.pop_front();
            self.first += 1;
        }
    }

    fn bytes_between(&self, from: u64, to: u64) -> u64 {
        let offset = |seq: u64| self.at_seq(seq).map_or(self.pushed, |e| e.offset);
        offset(to).saturating_sub(offset(from))
    }

    fn state(&self) -> CacheState {
        let slowest = self.slowest();
        let here = self
            .at_seq(slowest)
            .map(|e| e.at)
            .or_else(|| self.newest_at());
        let span = |a: Option<i64>, b: Option<i64>| match (a, b) {
            (Some(a), Some(b)) if b > a => Duration::from_micros(u64::try_from(b - a).unwrap_or(0)),
            _ => Duration::ZERO,
        };
        CacheState {
            back: span(self.entries.front().map(|e| e.at), here),
            ahead: span(here, self.newest_at()),
            ended: self.ended,
        }
    }
}

/// One network source being cached: the cache and its reader thread.
pub struct Source {
    shared: Arc<(Mutex<Cache>, Condvar)>,
    stop: Arc<AtomicBool>,
    settings: CacheSettings,
    info: ContainerInfo,
    seekable: bool,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Source {
    fn open(
        opener: &Arc<Opener>,
        url: &str,
        settings: CacheSettings,
        cancel: Arc<AtomicBool>,
    ) -> Result<Arc<Self>, MediaError> {
        let stop = Arc::new(AtomicBool::new(false));
        // While opening, the opener's cancel counts too; after, only this source's own stop (the first reader's
        // cancel ends that reader, not the source others read).
        let opened = Arc::new(AtomicBool::new(false));
        let interrupt = {
            let (stop, opened) = (Arc::clone(&stop), Arc::clone(&opened));
            Box::new(move || {
                stop.load(Ordering::Acquire)
                    || (!opened.load(Ordering::Acquire) && cancel.load(Ordering::Acquire))
            })
        };
        let demuxer = opener(url, interrupt)?;
        opened.store(true, Ordering::Release);
        let info = demuxer.info().clone();
        let seekable = info.duration.is_some();
        let bases: Vec<(i32, i32)> = info.streams.iter().map(|s| s.time_base).collect();
        let has_video = info.streams.iter().any(|s| s.kind == StreamKind::Video);
        let video: Vec<bool> = info
            .streams
            .iter()
            .map(|s| s.kind == StreamKind::Video)
            .collect();
        let shared = Arc::new((
            Mutex::new(Cache {
                entries: VecDeque::new(),
                first: 0,
                bytes: 0,
                pushed: 0,
                ended: false,
                error: None,
                cursors: HashMap::new(),
                next_reader: 0,
                seek_to: None,
                last_seek: None,
                generation: 0,
            }),
            Condvar::new(),
        ));
        let thread = {
            let (shared, stop, bases) = (Arc::clone(&shared), Arc::clone(&stop), bases.clone());
            std::thread::Builder::new()
                .name("lumina demuxer cache".into())
                .spawn(move || fill(demuxer, &shared, &stop, settings, &bases, has_video, &video))
                .map_err(|e| MediaError::Open(format!("cache thread: {e}")))?
        };
        Ok(Arc::new(Self {
            shared,
            stop,
            settings,
            info,
            seekable,
            thread: Mutex::new(Some(thread)),
        }))
    }

    fn state(&self) -> CacheState {
        lock(&self.shared.0).state()
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.shared.1.notify_all();
        if let Some(thread) = lock(&self.thread).take() {
            // A panicked filler has nothing left to clean up.
            let _ = thread.join();
        }
    }
}

fn ticks_to_micros(ticks: i64, (num, den): (i32, i32)) -> i64 {
    if den == 0 {
        return 0;
    }
    i64::try_from(i128::from(ticks) * i128::from(num) * 1_000_000 / i128::from(den))
        .unwrap_or(i64::MAX)
}

/// How long the filler or a reader waits before looking again (stop, cancel, new packets).
const WAIT: Duration = Duration::from_millis(20);

/// The network reader: reads packets into the cache, ahead of the slowest reader up to the limit; seeks the source
/// when a reader asks for a place outside the cache; stops when the source does.
#[allow(clippy::needless_pass_by_value, reason = "the thread owns the demuxer")]
fn fill(
    mut demuxer: Box<dyn Demuxer>,
    shared: &(Mutex<Cache>, Condvar),
    stop: &AtomicBool,
    settings: CacheSettings,
    bases: &[(i32, i32)],
    has_video: bool,
    video: &[bool],
) {
    let (cache, changed) = shared;
    while !stop.load(Ordering::Acquire) {
        let seek = {
            let mut c = lock(cache);
            let seek = c.seek_to.take();
            if seek.is_none() {
                let ahead = c.bytes_between(c.slowest(), c.end());
                if c.ended || ahead >= settings.ahead_bytes {
                    let _ = changed.wait_timeout(c, WAIT);
                    continue;
                }
            }
            seek
        };
        if let Some(target) = seek {
            let moved = demuxer.seek(Duration::from_micros(u64::try_from(target).unwrap_or(0)));
            let mut c = lock(cache);
            c.generation += 1;
            if moved.is_ok() {
                let end = c.end();
                c.entries.clear();
                c.bytes = 0;
                c.first = end;
                c.ended = false;
                c.error = None;
                for cursor in c.cursors.values_mut() {
                    *cursor = end;
                }
            }
            changed.notify_all();
            continue;
        }
        let read = demuxer.read();
        let mut c = lock(cache);
        match read {
            Ok(Some(packet)) => {
                let base = bases.get(packet.stream).copied().unwrap_or((1, 1_000_000));
                let at = packet
                    .dts
                    .or(packet.pts)
                    .map_or_else(|| c.newest_at().unwrap_or(0), |t| ticks_to_micros(t, base));
                let is_video = video.get(packet.stream).copied().unwrap_or(false);
                let bytes = packet.bytes().len() as u64;
                let offset = c.pushed;
                c.pushed += bytes;
                c.entries.push_back(Entry {
                    offset,
                    entry_point: if has_video {
                        is_video && packet.keyframe
                    } else {
                        true
                    },
                    packet,
                    at,
                    bytes,
                });
                c.bytes += bytes;
                c.evict(&settings);
            }
            Ok(None) => c.ended = true,
            Err(e) => {
                if !stop.load(Ordering::Acquire) {
                    c.error = Some(e.to_string());
                }
                c.ended = true;
            }
        }
        changed.notify_all();
    }
}

/// One demuxer on a cached source: a cursor into the shared cache.
struct Reader {
    source: Arc<Source>,
    id: u64,
    active: Option<Vec<usize>>,
    /// Waiting for the cushion before going on (at the start, and after running dry).
    cushion: bool,
    /// Its open's cancel flag: set, a read (or a seek waiting for the source) ends at once, for this reader only.
    cancel: Arc<AtomicBool>,
}

impl Reader {
    fn new(source: Arc<Source>, cancel: Arc<AtomicBool>) -> Self {
        let id = {
            let mut c = lock(&source.shared.0);
            let id = c.next_reader;
            c.next_reader += 1;
            // A new reader starts where the cache does (lumina's decoders seek to where they start).
            let first = c.first;
            c.cursors.insert(id, first);
            id
        };
        let cushion = !source.settings.cushion.is_zero();
        Self {
            source,
            id,
            active: None,
            cushion,
            cancel,
        }
    }

    fn stopped(&self) -> bool {
        self.source.stop.load(Ordering::Acquire) || self.cancel.load(Ordering::Acquire)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        lock(&self.source.shared.0).cursors.remove(&self.id);
        self.source.shared.1.notify_all();
    }
}

impl Demuxer for Reader {
    fn info(&self) -> &ContainerInfo {
        &self.source.info
    }

    fn read(&mut self) -> Result<Option<Packet>, MediaError> {
        let (cache, changed) = &*self.source.shared;
        let cushion_us =
            i64::try_from(self.source.settings.cushion.as_micros()).unwrap_or(i64::MAX);
        let mut c = lock(cache);
        loop {
            if self.stopped() {
                return Ok(None);
            }
            let mut cursor = c
                .cursors
                .get(&self.id)
                .copied()
                .unwrap_or(c.first)
                .max(c.first);
            if self.cushion && !c.ended {
                let here = c.at_seq(cursor).map(|e| e.at);
                let ahead = match (here, c.newest_at()) {
                    (Some(here), Some(newest)) => newest - here,
                    _ => 0,
                };
                if ahead < cushion_us {
                    c = changed
                        .wait_timeout(c, WAIT)
                        .map_or_else(|e| e.into_inner().0, |r| r.0);
                    continue;
                }
                self.cushion = false;
            }
            if let Some(entry) = c.at_seq(cursor) {
                cursor += 1;
                let wanted = self
                    .active
                    .as_ref()
                    .is_none_or(|a| a.contains(&entry.packet.stream));
                let packet = wanted.then(|| clone_packet(&entry.packet)).flatten();
                c.cursors.insert(self.id, cursor);
                // The back buffer follows the slowest reader (the filler may be waiting for room, adding nothing).
                c.evict(&self.source.settings);
                changed.notify_all();
                if let Some(packet) = packet {
                    return Ok(Some(packet));
                }
                continue;
            }
            if c.ended {
                return match &c.error {
                    Some(why) => Err(MediaError::Decode(why.clone())),
                    None => Ok(None),
                };
            }
            // Ran dry: on a stream with a cushion, wait for it again before going on (mpv's cache-pause-wait).
            self.cushion = cushion_us > 0;
            c = changed
                .wait_timeout(c, WAIT)
                .map_or_else(|e| e.into_inner().0, |r| r.0);
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        let target = i64::try_from(position.as_micros()).unwrap_or(i64::MAX);
        let (cache, changed) = &*self.source.shared;
        let mut c = lock(cache);
        let (front, newest) = (c.entries.front().map(|e| e.at), c.newest_at());
        let inside = matches!((front, newest), (Some(f), Some(n)) if target >= f && (target <= n || c.ended));
        if inside || !self.source.seekable {
            // From the cache: the last place a reader can start at or before the target; on a stream that can't
            // seek, as far back (or forward) as the cache holds.
            let start = (c.first..c.end())
                .rev()
                .find(|&seq| {
                    c.at_seq(seq)
                        .is_some_and(|e| e.entry_point && e.at <= target)
                })
                .or_else(|| {
                    (c.first..c.end()).find(|&seq| c.at_seq(seq).is_some_and(|e| e.entry_point))
                })
                .unwrap_or(c.first);
            c.cursors.insert(self.id, start);
            changed.notify_all();
            return Ok(());
        }
        // Outside the cache on a source that can seek: the network reader seeks (once for every reader asking for
        // the same place), and this reader starts where it lands.
        if c.last_seek != Some(target) || c.seek_to.is_some() {
            c.seek_to = Some(target);
            c.last_seek = Some(target);
            let asked = c.generation;
            changed.notify_all();
            while c.generation == asked && !self.stopped() {
                c = changed
                    .wait_timeout(c, WAIT)
                    .map_or_else(|e| e.into_inner().0, |r| r.0);
            }
        }
        let first = c.first;
        c.cursors.insert(self.id, first);
        changed.notify_all();
        Ok(())
    }

    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError> {
        self.active = Some(streams.to_vec());
        Ok(())
    }
}

/// A copy of a cached packet for a reader (`FFmpeg`'s are reference-counted, so cheap).
fn clone_packet(packet: &Packet) -> Option<Packet> {
    Some(Packet {
        stream: packet.stream,
        pts: packet.pts,
        dts: packet.dts,
        duration: packet.duration,
        keyframe: packet.keyframe,
        payload: packet.payload.clone_payload()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_backend::{PacketPayload, StreamInfo};
    use std::sync::atomic::AtomicUsize;

    /// 25 frames a second, a keyframe a second, as tests want; times in ms (time base 1/1000).
    struct FakePayload(Vec<u8>);

    impl PacketPayload for FakePayload {
        fn bytes(&self) -> &[u8] {
            &self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
        fn clone_payload(&self) -> Option<Box<dyn PacketPayload>> {
            Some(Box::new(FakePayload(self.0.clone())))
        }
    }

    /// A fake network source: `frames` video packets 40 ms apart (`None`: endless, a live stream), counting opens,
    /// reads and seeks.
    struct Fake {
        info: ContainerInfo,
        next: i64,
        frames: Option<i64>,
        counters: Arc<Counters>,
    }

    #[derive(Default)]
    struct Counters {
        opens: AtomicUsize,
        reads: AtomicUsize,
        seeks: AtomicUsize,
    }

    impl Demuxer for Fake {
        fn info(&self) -> &ContainerInfo {
            &self.info
        }
        fn read(&mut self) -> Result<Option<Packet>, MediaError> {
            if self.frames.is_some_and(|n| self.next >= n) {
                return Ok(None);
            }
            self.counters.reads.fetch_add(1, Ordering::Relaxed);
            let at = self.next * 40;
            self.next += 1;
            Ok(Some(Packet {
                stream: 0,
                pts: Some(at),
                dts: Some(at),
                duration: 40,
                keyframe: (at % 1000) == 0,
                payload: Box::new(FakePayload(vec![0; 1000])),
            }))
        }
        fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
            self.counters.seeks.fetch_add(1, Ordering::Relaxed);
            // To the keyframe at or before.
            let ms = i64::try_from(position.as_millis()).unwrap_or(0);
            self.next = (ms / 1000) * 25;
            Ok(())
        }
        fn set_active_streams(&mut self, _: &[usize]) -> Result<(), MediaError> {
            Ok(())
        }
    }

    fn provider(
        frames: Option<i64>,
        settings: CacheSettings,
    ) -> (CachingDemuxerProvider, Arc<Counters>) {
        let counters = Arc::new(Counters::default());
        let made = Arc::clone(&counters);
        let opener: Arc<Opener> = Arc::new(move |_url, _interrupt| {
            made.opens.fetch_add(1, Ordering::Relaxed);
            let stream = StreamInfo {
                index: 0,
                kind: StreamKind::Video,
                codec: "fake".into(),
                extradata: Vec::new(),
                native: crate::media_backend::NativeHandle::default(),
                profile: None,
                bit_depth: None,
                language: None,
                title: None,
                default: true,
                forced: false,
                hearing_impaired: false,
                bitmap_subtitle: false,
                width: 1,
                height: 1,
                frame_rate: Some(25.0),
                pixel_aspect_ratio: None,
                channels: 0,
                sample_rate: 0,
                bit_rate: 0,
                time_base: (1, 1000),
                start_time: None,
            };
            Ok(Box::new(Fake {
                info: ContainerInfo {
                    duration: frames
                        .map(|n| Duration::from_millis(u64::try_from(n * 40).unwrap_or(0))),
                    streams: vec![stream],
                    ..ContainerInfo::default()
                },
                next: 0,
                frames,
                counters: Arc::clone(&made),
            }) as Box<dyn Demuxer>)
        });
        (
            CachingDemuxerProvider::new(opener, |url| url.starts_with("http"), settings),
            counters,
        )
    }

    fn times(reader: &mut Box<dyn Demuxer>, n: usize) -> Vec<i64> {
        (0..n)
            .filter_map(|_| reader.read().ok().flatten())
            .filter_map(|p| p.pts)
            .collect()
    }

    /// A reader's own cancel (a recording stopped) ends its reads at once, even while a live stream has nothing new,
    /// and the other readers of the source read on.
    #[test]
    fn a_cancelled_reader_ends_and_the_others_read_on() {
        let (provider, _) = provider(None, CacheSettings::default());
        let cancel = Arc::new(AtomicBool::new(false));
        let mut recorder = provider
            .open_cancellable("http://tv/live.ts", Arc::clone(&cancel))
            .expect("open");
        let mut video = provider.open("http://tv/live.ts").expect("open again");
        assert!(recorder.read().expect("read").is_some());
        cancel.store(true, Ordering::Release);
        assert!(
            recorder.read().expect("read").is_none(),
            "cancelled: the end, packets or not"
        );
        assert!(recorder.seek(Duration::from_secs(3_600)).is_ok());
        assert!(recorder.read().expect("read").is_none());
        assert_eq!(
            times(&mut video, 3).len(),
            3,
            "the player's reader reads on"
        );
    }

    #[test]
    fn every_demuxer_on_a_source_reads_the_same_packets_from_one_fetch() {
        let (provider, counters) = provider(Some(250), CacheSettings::default());
        let mut video = provider.open("http://tv/a.ts").expect("open");
        let mut audio = provider.open("http://tv/a.ts").expect("open again");
        assert_eq!(counters.opens.load(Ordering::Relaxed), 1, "fetched once");
        let a = times(&mut video, 100);
        let b = times(&mut audio, 100);
        assert_eq!(a, b);
        assert_eq!(a.first(), Some(&0));
        assert_eq!(a.last(), Some(&3960));
        // Files aren't cached.
        let _file = provider.open("/films/a.mkv").expect("a file");
        assert_eq!(counters.opens.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn the_state_never_waits_for_a_network_open() {
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let (entered, inside) = std::sync::mpsc::channel::<()>();
        let (wait, entered) = (Mutex::new(wait), Mutex::new(entered));
        let opener: Arc<Opener> = Arc::new(move |_url, _interrupt| {
            // A server that takes its time to answer.
            let _ = lock(&entered).send(());
            let _ = lock(&wait).recv();
            Err(MediaError::Open("gave up".into()))
        });
        let provider = Arc::new(CachingDemuxerProvider::new(
            opener,
            |_| true,
            CacheSettings::default(),
        ));
        let handle = provider.handle();
        let opening = {
            let provider = Arc::clone(&provider);
            std::thread::spawn(move || provider.open("http://slow/a.ts").map(|_| ()))
        };
        // While that open waits, the state answers (nothing cached yet), as the app's every frame asks.
        inside.recv().unwrap();
        let asked = std::time::Instant::now();
        assert!(handle.state().is_none());
        assert!(
            asked.elapsed() < Duration::from_millis(100),
            "answered at once"
        );
        release.send(()).unwrap();
        assert!(opening.join().unwrap().is_err());
    }

    #[test]
    fn demuxers_opened_at_the_same_moment_share_one_fetch() {
        let (provider, counters) = provider(Some(250), CacheSettings::default());
        let provider = Arc::new(provider);
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let opens: Vec<_> = (0..4)
            .map(|_| {
                let (provider, barrier) = (Arc::clone(&provider), Arc::clone(&barrier));
                std::thread::spawn(move || {
                    barrier.wait();
                    provider.open("http://tv/a.ts").map(|_| ())
                })
            })
            .collect();
        for open in opens {
            open.join().expect("opened").expect("open");
        }
        assert_eq!(
            counters.opens.load(Ordering::Relaxed),
            1,
            "one fetch for four demuxers"
        );
    }

    #[test]
    fn a_live_stream_keeps_a_minute_to_go_back_into_without_fetching_again() {
        let (provider, counters) = provider(
            None,
            CacheSettings {
                ahead_bytes: 4_000_000,
                ..CacheSettings::default()
            },
        );
        let handle = provider.handle();
        let mut reader = provider.open("http://tv/live.m3u8").expect("open");
        // Two minutes in.
        let read = times(&mut reader, 3000);
        assert_eq!(read.last(), Some(&119_960));
        let state = handle.state().expect("cached");
        assert!(
            state.back <= Duration::from_secs(61) && state.back >= Duration::from_secs(59),
            "a minute behind is kept: {state:?}"
        );
        // Back 30 s: from the cache, at the keyframe before, no network seek.
        reader.seek(Duration::from_secs(90)).expect("seek back");
        assert_eq!(times(&mut reader, 1), vec![90_000]);
        assert_eq!(
            counters.seeks.load(Ordering::Relaxed),
            0,
            "a live stream isn't fetched again"
        );
        // Further back than kept: as far back as the cache holds.
        reader.seek(Duration::from_secs(10)).expect("seek far back");
        let first = times(&mut reader, 1)[0];
        assert!(
            (59_000..=61_000).contains(&first),
            "the oldest kept keyframe: {first}"
        );
    }

    #[test]
    fn a_seek_outside_the_cache_fetches_once_for_every_reader() {
        let (provider, counters) = provider(
            Some(25_000),
            CacheSettings {
                ahead_bytes: 200_000,
                ..CacheSettings::default()
            },
        );
        let mut video = provider.open("http://vod/film.mp4").expect("open");
        let mut audio = provider.open("http://vod/film.mp4").expect("open");
        let _ = times(&mut video, 10);
        let _ = times(&mut audio, 10);
        video.seek(Duration::from_secs(600)).expect("seek");
        audio.seek(Duration::from_secs(600)).expect("seek");
        assert_eq!(
            counters.seeks.load(Ordering::Relaxed),
            1,
            "one network seek for both"
        );
        assert_eq!(times(&mut video, 1), vec![600_000]);
        assert_eq!(times(&mut audio, 1), vec![600_000]);
    }

    #[test]
    fn reading_ahead_stops_at_its_limit() {
        let (provider, counters) = provider(
            None,
            CacheSettings {
                ahead_bytes: 100_000,
                ..CacheSettings::default()
            },
        );
        let _reader = provider.open("http://tv/live.ts").expect("open");
        // The filler stops at 100 packets ahead (1000 bytes each) of a reader that doesn't read.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while counters.reads.load(Ordering::Relaxed) < 100 {
            assert!(std::time::Instant::now() < deadline, "filled");
            std::thread::yield_now();
        }
        // Showing that nothing more is read needs a look over some time: a short, bounded one (no state marks
        // "parked").
        let until = std::time::Instant::now() + Duration::from_millis(100);
        while std::time::Instant::now() < until {
            std::thread::yield_now();
        }
        let reads = counters.reads.load(Ordering::Relaxed);
        assert!((100..=101).contains(&reads), "{reads} read ahead");
    }

    #[test]
    fn a_reader_waits_for_its_cushion_and_the_state_says_what_is_ahead() {
        let (provider, _) = provider(
            None,
            CacheSettings {
                cushion: Duration::from_secs(10),
                ahead_bytes: 1_000_000,
                ..CacheSettings::default()
            },
        );
        let handle = provider.handle();
        let mut reader = provider.open("http://tv/live.ts").expect("open");
        // The first packet comes only once ten seconds are cached ahead of it.
        assert_eq!(times(&mut reader, 1), vec![0]);
        let state = handle.state().expect("cached");
        // Ten seconds were ahead of that packet; the reader has since taken it (one packet, 40 ms).
        assert!(
            state.ahead + Duration::from_millis(40) >= Duration::from_secs(10),
            "{state:?}"
        );
        assert!(!state.ended);
    }

    #[test]
    fn a_source_stays_cached_between_demuxers_and_goes_with_the_provider() {
        let (provider, counters) = provider(
            None,
            CacheSettings {
                ahead_bytes: 100_000,
                ..CacheSettings::default()
            },
        );
        let handle = provider.handle();
        // A probe opens and drops a demuxer; the decoders open theirs after: one fetch.
        drop(provider.open("http://tv/live.ts").expect("probe"));
        let decoder = provider.open("http://tv/live.ts").expect("open");
        assert_eq!(counters.opens.load(Ordering::Relaxed), 1, "still cached");
        assert!(handle.state().is_some());
        // With no reader at all, reading ahead still stops at its limit.
        drop(decoder);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while counters.reads.load(Ordering::Relaxed) < 100 {
            assert!(std::time::Instant::now() < deadline, "filled");
            std::thread::yield_now();
        }
        let until = std::time::Instant::now() + Duration::from_millis(100);
        while std::time::Instant::now() < until {
            std::thread::yield_now();
        }
        assert!(
            counters.reads.load(Ordering::Relaxed) <= 101,
            "bounded with no reader"
        );
        // The provider going (the player closing) stops the fetch: its drop joined the filler.
        drop(provider);
        assert!(handle.state().is_none(), "the source is gone");
        let reads = counters.reads.load(Ordering::Relaxed);
        std::thread::yield_now();
        assert_eq!(
            counters.reads.load(Ordering::Relaxed),
            reads,
            "nothing fetched after"
        );
    }
}
