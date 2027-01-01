//! lumina's own HLS, for the usual adaptive stream: MPEG-TS segments with their sound inside, live or on demand.
//!
//! FFmpeg's HLS demuxer opens every variant before playing (each one's playlist and first segment, one after
//! another: over 20 s for a five-quality live channel), and measures nothing a quality choice could use. Here the
//! master and one variant's playlist are read, then that variant's segments, and FFmpeg gets one continuous MPEG-TS
//! stream of the variant playing. A change of variant starts the new one at the segment that holds the position; the
//! time each segment's download takes is what the automatic quality choice measures.
//!
//! Anything else is left to FFmpeg's HLS, which handles it all: fMP4 segments (an init segment), encrypted segments,
//! byte ranges, audio or subtitles in renditions of their own, a single variant, and an open whose certificate isn't
//! checked ("Open anyway").
//!
//! This module reads untrusted text: every parse is bounded, nothing in it panics, and only web links are followed.

use std::time::Duration;

use crate::media_info::Variant;

/// Why a stream is left to FFmpeg's HLS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Unsupported {
    /// Not a master playlist (a media playlist, or not HLS).
    NotMaster,
    /// Fewer than two variants: nothing to gain.
    OneVariant,
    /// Audio, video or subtitles in a rendition of their own (`#EXT-X-MEDIA` with a `URI`).
    SeparateRendition,
    /// Encrypted segments (`#EXT-X-KEY` other than `NONE`).
    Encrypted,
    /// fMP4 segments (`#EXT-X-MAP`).
    InitSegment,
    /// Segments as byte ranges of a file (`#EXT-X-BYTERANGE`).
    ByteRange,
    /// A link that isn't `http` or `https`.
    NotWeb,
}

/// One segment of a media playlist.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Segment {
    /// Its media sequence number (aligned across a stream's variants).
    pub seq: u64,
    /// Where it is, resolved against the playlist's address.
    pub uri: String,
    /// How long it plays (`#EXTINF`).
    pub duration: Duration,
    /// The timestamps restart with it (`#EXT-X-DISCONTINUITY`).
    pub discontinuity: bool,
}

/// A media playlist: a variant's segments.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Playlist {
    /// `#EXT-X-TARGETDURATION`: how often a live playlist is read again (about).
    pub target: Duration,
    pub segments: Vec<Segment>,
    /// `#EXT-X-ENDLIST`: on demand, or a live stream that has ended.
    pub ended: bool,
}

impl Playlist {
    /// The whole length, for an ended playlist.
    pub fn length(&self) -> Option<Duration> {
        self.ended
            .then(|| self.segments.iter().map(|s| s.duration).sum())
    }
}

/// More segments than any real playlist lists; a longer one is cut there.
const MAX_SEGMENTS: usize = 200_000;
/// A segment longer than an hour is taken as an hour.
const MAX_SEGMENT_SECONDS: f64 = 3_600.0;
/// The target duration when a playlist gives none.
const DEFAULT_TARGET: Duration = Duration::from_secs(6);

/// Whether `url` is a web address (`http` or `https`): the only links followed.
pub(crate) fn is_web(url: &str) -> bool {
    url::Url::parse(url).is_ok_and(|u| matches!(u.scheme(), "http" | "https"))
}

fn seconds(text: &str) -> Option<Duration> {
    let value: f64 = text.trim().parse().ok()?;
    (value.is_finite() && value >= 0.0)
        .then(|| Duration::from_secs_f64(value.min(MAX_SEGMENT_SECONDS)))
}

/// A variant's media playlist at `base`, or why it's left to FFmpeg.
pub(crate) fn parse_media(base: &str, body: &str) -> Result<Playlist, Unsupported> {
    let base = url::Url::parse(base).ok();
    let mut playlist = Playlist::default();
    let mut seq: u64 = 0;
    let mut duration: Option<Duration> = None;
    let mut discontinuity = false;
    for line in body.lines().map(str::trim) {
        if line.is_empty() {
            continue;
        }
        if let Some(v) = line.strip_prefix("#EXT-X-MEDIA-SEQUENCE:") {
            // Only before the first segment (RFC 8216 4.3.3.2): later, it would send the numbers back.
            if playlist.segments.is_empty() {
                seq = v.trim().parse().unwrap_or(0);
            }
        } else if let Some(v) = line.strip_prefix("#EXT-X-TARGETDURATION:") {
            playlist.target = seconds(v).unwrap_or_default();
        } else if let Some(v) = line.strip_prefix("#EXTINF:") {
            duration = seconds(v.split(',').next().unwrap_or(""));
        } else if line == "#EXT-X-DISCONTINUITY" {
            discontinuity = true;
        } else if line == "#EXT-X-ENDLIST" {
            playlist.ended = true;
        } else if let Some(v) = line.strip_prefix("#EXT-X-KEY:") {
            let attrs = crate::media_info::parse_attributes(v);
            let method = crate::media_info::attribute(&attrs, "METHOD").unwrap_or("NONE");
            if !method.eq_ignore_ascii_case("NONE") {
                return Err(Unsupported::Encrypted);
            }
        } else if line.starts_with("#EXT-X-MAP:") {
            return Err(Unsupported::InitSegment);
        } else if line.starts_with("#EXT-X-BYTERANGE:") {
            return Err(Unsupported::ByteRange);
        } else if !line.starts_with('#') {
            let uri = match &base {
                Some(b) => b
                    .join(line)
                    .map(String::from)
                    .map_err(|_| Unsupported::NotWeb)?,
                None => line.to_owned(),
            };
            if !is_web(&uri) {
                return Err(Unsupported::NotWeb);
            }
            if playlist.segments.len() < MAX_SEGMENTS {
                playlist.segments.push(Segment {
                    seq,
                    uri,
                    duration: duration.take().unwrap_or(playlist.target),
                    discontinuity,
                });
            }
            seq = seq.saturating_add(1);
            discontinuity = false;
        }
    }
    if playlist.target.is_zero() {
        playlist.target = playlist
            .segments
            .iter()
            .map(|s| s.duration)
            .max()
            .filter(|d| !d.is_zero())
            .unwrap_or(DEFAULT_TARGET);
    }
    Ok(playlist)
}

/// A master playlist's variants at `url`, best first, or why it's left to FFmpeg.
pub(crate) fn parse_master(url: &str, body: &str) -> Result<Vec<Variant>, Unsupported> {
    if !body.contains("#EXT-X-STREAM-INF:") {
        return Err(Unsupported::NotMaster);
    }
    for line in body.lines().map(str::trim) {
        if let Some(v) = line.strip_prefix("#EXT-X-MEDIA:") {
            let attrs = crate::media_info::parse_attributes(v);
            let kind = crate::media_info::attribute(&attrs, "TYPE").unwrap_or("");
            // Closed captions ride in the video; a rendition with a URI of its own is another stream to fetch.
            if !kind.eq_ignore_ascii_case("CLOSED-CAPTIONS")
                && crate::media_info::attribute(&attrs, "URI").is_some()
            {
                return Err(Unsupported::SeparateRendition);
            }
        }
    }
    let variants = crate::media_info::parse_variants(url, body);
    if variants
        .iter()
        .any(|v| !v.uri.as_deref().is_some_and(is_web))
    {
        return Err(Unsupported::NotWeb);
    }
    if variants.len() < 2 {
        return Err(Unsupported::OneVariant);
    }
    Ok(variants)
}

// ---------------------------------------------------------------------------------------------------------------
// The engine: a session per stream (its playlists, the segments fetched, a fetcher thread), and a demuxer per reader
// (the player's video and sound each read MPEG-TS from the stored segments with their own FFmpeg demuxer).
//
// Streams a session shows: each variant's video (stream `v` for variant `v`), then the streams every variant carries
// the same (sound, data) at `n..`; program `v` is variant `v`'s video and the shared ones, so the player's quality
// choice works as it does on FFmpeg's HLS. The variant fetched is the one the video reader wants ("wanted"); a reader
// showing no variant's video (the sound) follows whatever variant is stored, changing at segment boundaries.
//
// Threads: the fetcher is owned by the session and stopped and joined when the last reader and the provider let go
// of it. Readers block only on the session's condition variable, and wake on stop.
// ---------------------------------------------------------------------------------------------------------------

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::demux_cache::CacheState;
use crate::ffmpeg_media::{NetworkOptions, TsStream};
use crate::media_backend::{
    ContainerInfo, Demuxer, MediaError, Packet, ProgramInfo, StreamInfo, StreamKind,
};
use crate::network::Http;

/// A playlist bigger than this isn't one.
const PLAYLIST_MAX: usize = 8 << 20;
/// A segment bigger than this isn't one (a minute of 4K is well under).
const SEGMENT_MAX: usize = 96 << 20;
/// What's read of another variant's segment at the start to learn its streams.
const PROBE_BYTES: usize = 2 << 20;
/// How long one request may take.
const REQUEST_DEADLINE: Duration = Duration::from_secs(20);
/// A live stream starts this many segments from its end (FFmpeg's and most players').
const LIVE_START_FROM_END: usize = 3;
/// How far ahead of the readers segments are fetched.
const AHEAD: Duration = Duration::from_secs(30);
/// How often a waiting reader or the fetcher looks again (stop, new segments).
const WAIT: Duration = Duration::from_millis(20);
/// A segment is tried this often before it's skipped (live) or the stream fails (on demand).
const TRIES: u32 = 3;
/// Downloads kept for the quality choice until it reads them.
const MAX_DOWNLOADS: usize = 64;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn to_micros(ticks: i64, (num, den): (i32, i32)) -> Option<i64> {
    (den != 0).then(|| {
        i64::try_from(i128::from(ticks) * i128::from(num) * 1_000_000 / i128::from(den))
            .unwrap_or(i64::MAX)
    })
}

/// What a reader needs next: segment `seq` of the wanted variant (or, with `any`, of any variant).
#[derive(Debug, Clone, Copy)]
struct Need {
    seq: u64,
    any: bool,
}

struct State {
    playlists: Vec<Playlist>,
    /// Each variant's playlist address.
    urls: Vec<String>,
    /// When each playlist was last read.
    loaded: Vec<Option<Instant>>,
    store: HashMap<(usize, u64), Arc<Vec<u8>>>,
    wanted: usize,
    needs: HashMap<u64, Need>,
    next_reader: u64,
    /// Where segments start (µs, the streams' clock), as readers found them.
    starts: BTreeMap<u64, i64>,
    downloads: Vec<(usize, Duration)>,
    error: Option<String>,
    live: bool,
    start_seq: u64,
}

impl State {
    fn stored(&self, variant: usize, seq: u64) -> bool {
        self.store.contains_key(&(variant, seq))
    }

    fn stored_any(&self, seq: u64) -> Option<usize> {
        if self.stored(self.wanted, seq) {
            return Some(self.wanted);
        }
        (0..self.playlists.len()).find(|&v| self.stored(v, seq))
    }

    fn playlist(&self, variant: usize) -> Option<&Playlist> {
        self.playlists.get(variant)
    }

    fn segment(&self, variant: usize, seq: u64) -> Option<&Segment> {
        let p = self.playlist(variant)?;
        let first = p.segments.first()?.seq;
        p.segments
            .get(usize::try_from(seq.checked_sub(first)?).ok()?)
    }

    fn range(&self, variant: usize) -> Option<(u64, u64)> {
        let p = self.playlist(variant)?;
        Some((p.segments.first()?.seq, p.segments.last()?.seq))
    }

    fn duration_of(&self, seq: u64) -> Duration {
        self.segment(self.wanted, seq).map_or_else(
            || {
                self.playlist(self.wanted)
                    .map_or(Duration::from_secs(6), |p| p.target)
            },
            |s| s.duration,
        )
    }

    /// The segment holding `position` (µs, the streams' clock): from the nearest segment whose start a reader saw,
    /// counting the playlist's durations.
    fn seq_at(&self, position: i64) -> u64 {
        let Some((first, last)) = self.range(self.wanted) else {
            return self.start_seq;
        };
        let anchor = self
            .starts
            .range(..)
            .rev()
            .find(|(_, &t)| t <= position)
            .or_else(|| self.starts.iter().next());
        let Some((&anchor, &start)) = anchor else {
            return self.start_seq.clamp(first, last);
        };
        let (mut seq, mut at) = (anchor, start);
        if at <= position {
            while seq < last {
                let next = at.saturating_add(micros(self.duration_of(seq)));
                if next > position {
                    break;
                }
                at = next;
                seq += 1;
            }
        } else {
            while at > position && seq > first {
                seq -= 1;
                at = at.saturating_sub(micros(self.duration_of(seq)));
            }
        }
        seq.clamp(first, last)
    }

    /// Drops segments no reader will read again (one is kept behind the slowest, for a small step back).
    fn evict(&mut self) {
        let Some(slowest) = self.needs.values().map(|n| n.seq).min() else {
            return;
        };
        let keep_from = slowest.saturating_sub(1);
        self.store.retain(|&(_, seq), _| seq >= keep_from);
        if self.starts.len() > 4_096 {
            self.starts = self.starts.split_off(&keep_from);
        }
    }

    /// The next segment to fetch: the first one a reader will need, of the wanted variant.
    fn next_job(&self) -> Option<Segment> {
        let w = self.wanted;
        let (first, last) = self.range(w)?;
        let target = self
            .playlist(w)
            .map_or(DEFAULT_TARGET, |p| p.target)
            .max(Duration::from_secs(1));
        let ahead = u64::try_from(AHEAD.as_millis() / target.as_millis().max(1))
            .unwrap_or(2)
            .clamp(2, 30);
        let mut needs: Vec<Need> = self.needs.values().copied().collect();
        needs.sort_by_key(|n| n.seq);
        for need in needs {
            for seq in
                need.seq.max(first)..need.seq.saturating_add(ahead).min(last.saturating_add(1))
            {
                let missing = if need.any {
                    self.stored_any(seq).is_none()
                } else {
                    !self.stored(w, seq)
                };
                if missing {
                    return self.segment(w, seq).cloned();
                }
            }
        }
        None
    }

    /// Cached around the readers, for the app's live mark and cache bar.
    fn cache_state(&self) -> CacheState {
        let Some(slowest) = self.needs.values().map(|n| n.seq).min() else {
            return CacheState::default();
        };
        let mut ahead = Duration::ZERO;
        let mut seq = slowest;
        while let Some(v) = self.stored_any(seq) {
            ahead += self.segment(v, seq).map_or(Duration::ZERO, |s| s.duration);
            seq += 1;
        }
        let back = (slowest.saturating_sub(1)..slowest)
            .filter(|&s| self.stored_any(s).is_some())
            .map(|s| self.duration_of(s))
            .sum();
        let ended = !self.live && self.range(self.wanted).is_some_and(|(_, last)| seq > last);
        CacheState { back, ahead, ended }
    }
}

fn micros(d: Duration) -> i64 {
    i64::try_from(d.as_micros()).unwrap_or(i64::MAX)
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    stop: AtomicBool,
}

impl Shared {
    fn wait<'a>(&self, guard: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed
            .wait_timeout(guard, WAIT)
            .map_or_else(|e| e.into_inner().0, |r| r.0)
    }
}

/// One HLS stream being played: its variants and the segments fetched, shared by the player's readers.
pub(crate) struct Session {
    info: ContainerInfo,
    variants: usize,
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.changed.notify_all();
        if let Some(thread) = lock(&self.thread).take() {
            // A panicked fetcher has nothing left to clean up.
            let _ = thread.join();
        }
    }
}

/// What the open learned of one variant.
struct Probed {
    playlist: Playlist,
    url: String,
    seq: u64,
    info: ContainerInfo,
    /// The whole first segment (the variant playing first), to keep.
    segment: Option<Vec<u8>>,
}

/// Why an open ends: left to FFmpeg, or failed.
enum OpenError {
    Unsupported(String),
    Failed(MediaError),
}

fn media_playlist_start(playlist: &Playlist) -> Option<u64> {
    let first = playlist.segments.first()?.seq;
    let last = playlist.segments.last()?.seq;
    Some(if playlist.ended {
        first
    } else {
        last.saturating_sub(LIVE_START_FROM_END as u64 - 1)
            .max(first)
    })
}

fn probe_variant(
    network: &NetworkOptions,
    url: &str,
    whole: bool,
    stop: &Arc<AtomicBool>,
) -> Result<Probed, OpenError> {
    // Any failure here leaves the stream to FFmpeg, which reports its own error if it can't play it either.
    let failed = OpenError::Unsupported;
    let http = new_http(network).map_err(failed)?;
    let body = http
        .get(url, PLAYLIST_MAX, false, REQUEST_DEADLINE, stop)
        .map_err(failed)?;
    let playlist = parse_media(&body.url, &String::from_utf8_lossy(&body.bytes))
        .map_err(|why| OpenError::Unsupported(format!("{why:?}")))?;
    let seq = media_playlist_start(&playlist)
        .ok_or_else(|| OpenError::Unsupported("empty playlist".into()))?;
    let segment = playlist
        .segments
        .iter()
        .find(|s| s.seq == seq)
        .ok_or_else(|| OpenError::Unsupported("no start segment".into()))?;
    let (max, truncate) = if whole {
        (SEGMENT_MAX, false)
    } else {
        (PROBE_BYTES, true)
    };
    let bytes = http
        .get(&segment.uri, max, truncate, REQUEST_DEADLINE, stop)
        .map_err(failed)?
        .bytes;
    let info = TsStream::open(std::io::Cursor::new(bytes.clone()), Arc::clone(stop))
        .map(|ts| ts.info().clone())
        .map_err(|e| OpenError::Unsupported(format!("not MPEG-TS: {e}")))?;
    Ok(Probed {
        playlist,
        url: body.url,
        seq,
        info,
        segment: whole.then_some(bytes),
    })
}

fn new_http(network: &NetworkOptions) -> Result<Http, String> {
    let referer = network
        .referer
        .as_deref()
        .map(crate::ffmpeg_media::header_value);
    let agent = network
        .user_agent
        .as_deref()
        .map(crate::ffmpeg_media::header_value);
    Http::new(referer.as_deref(), agent.as_deref())
}

/// A variant's streams: its one video, and the others in order.
fn split_streams(info: &ContainerInfo) -> Option<(&StreamInfo, Vec<&StreamInfo>)> {
    let mut video = info.streams.iter().filter(|s| s.kind == StreamKind::Video);
    let first = video.next()?;
    if video.next().is_some() {
        return None;
    }
    let others = info
        .streams
        .iter()
        .filter(|s| s.kind != StreamKind::Video)
        .collect();
    Some((first, others))
}

impl Session {
    fn open(
        url: &str,
        network: &NetworkOptions,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Arc<Self>, OpenError> {
        let unsupported = |why: &str| OpenError::Unsupported(why.to_owned());
        if !network.verify_tls {
            return Err(unsupported("certificate not checked"));
        }
        let http = new_http(network).map_err(|e| OpenError::Failed(MediaError::Open(e)))?;
        let master = http
            .get(url, PLAYLIST_MAX, false, REQUEST_DEADLINE, cancel)
            .map_err(|e| unsupported(&e))?;
        let variants = parse_master(&master.url, &String::from_utf8_lossy(&master.bytes))
            .map_err(|why| OpenError::Unsupported(format!("{why:?}")))?;
        // The player starts on the lowest bitrate (its quality choice's start), so that one is fetched whole.
        let first = variants
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| v.bitrate)
            .map_or(0, |(i, _)| i);
        let probed: Vec<Result<Probed, OpenError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = variants
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let uri = v.uri.clone().unwrap_or_default();
                    scope.spawn(move || probe_variant(network, &uri, i == first, cancel))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(unsupported("variant probe panicked")))
                })
                .collect()
        });
        let probed: Vec<Probed> = probed.into_iter().collect::<Result<_, _>>()?;
        let start = probed
            .get(first)
            .ok_or_else(|| unsupported("no variants"))?;
        let (start_video, shared) =
            split_streams(&start.info).ok_or_else(|| unsupported("not one video stream"))?;
        let layout: Vec<(StreamKind, &str)> =
            shared.iter().map(|s| (s.kind, s.codec.as_str())).collect();
        let mut streams: Vec<StreamInfo> = Vec::new();
        for p in &probed {
            let (video, others) =
                split_streams(&p.info).ok_or_else(|| unsupported("not one video stream"))?;
            let same = others
                .iter()
                .map(|s| (s.kind, s.codec.as_str()))
                .eq(layout.iter().copied());
            if !same || video.codec != start_video.codec {
                return Err(unsupported("variants carry different streams"));
            }
            let mut video = video.clone();
            video.index = streams.len();
            // One clock: the start variant's (the others were probed wherever their playlists were).
            video.start_time = start_video.start_time;
            streams.push(video);
        }
        let n = probed.len();
        for (i, s) in shared.iter().enumerate() {
            let mut s = (*s).clone();
            s.index = n + i;
            streams.push(s);
        }
        let programs = probed
            .iter()
            .zip(&variants)
            .enumerate()
            .map(|(v, (p, variant))| {
                let video = split_streams(&p.info).map(|(video, _)| video);
                ProgramInfo {
                    index: v,
                    bit_rate: variant.bitrate,
                    width: video.map(|s| s.width).filter(|&w| w > 0),
                    height: video.map(|s| s.height).filter(|&h| h > 0),
                    streams: std::iter::once(v).chain(n..n + shared.len()).collect(),
                }
            })
            .collect();
        let info = ContainerInfo {
            duration: start.playlist.length(),
            streams,
            chapters: Vec::new(),
            programs,
        };
        let origin = start.info.origin();
        let start_seq = start.seq;
        let live = !start.playlist.ended;
        let now = Instant::now();
        let mut store = HashMap::new();
        let mut playlists = Vec::with_capacity(n);
        let mut urls = Vec::with_capacity(n);
        for (v, p) in probed.into_iter().enumerate() {
            if let Some(bytes) = p.segment {
                store.insert((v, p.seq), Arc::new(bytes));
            }
            playlists.push(p.playlist);
            urls.push(p.url);
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                playlists,
                urls,
                loaded: vec![Some(now); n],
                store,
                wanted: first,
                needs: HashMap::new(),
                next_reader: 0,
                starts: BTreeMap::from([(start_seq, micros(origin))]),
                downloads: Vec::new(),
                error: None,
                live,
                start_seq,
            }),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let thread = {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("lumina hls".into())
                .spawn(move || fetch(http, &shared))
                .map_err(|e| OpenError::Failed(MediaError::Open(format!("HLS thread: {e}"))))?
        };
        tracing::info!(
            "HLS: {n} variants, {} from segment {start_seq}",
            if live { "live" } else { "on demand" }
        );
        Ok(Arc::new(Self {
            info,
            variants: n,
            shared,
            thread: Mutex::new(Some(thread)),
        }))
    }

    fn state(&self) -> CacheState {
        lock(&self.shared.state).cache_state()
    }
}

/// The fetcher: reads the wanted variant's playlist again as a live stream goes on, and fetches the segments the
/// readers will need, timing each download for the quality choice.
#[allow(clippy::needless_pass_by_value, reason = "the thread owns its client")]
fn fetch(http: Http, shared: &Shared) {
    let stop = &shared.stop;
    let mut tries: HashMap<(usize, u64), u32> = HashMap::new();
    while !stop.load(Ordering::Acquire) {
        // A live playlist read again: after its target duration, or half of it while a reader waits past its end.
        let reload = {
            let state = lock(&shared.state);
            let w = state.wanted;
            let due = state.live && {
                let target = state.playlist(w).map_or(DEFAULT_TARGET, |p| p.target);
                let past_end = state
                    .range(w)
                    .is_some_and(|(_, last)| state.needs.values().any(|n| n.seq > last));
                let wait = if past_end { target / 2 } else { target };
                state
                    .loaded
                    .get(w)
                    .copied()
                    .flatten()
                    .is_none_or(|at| at.elapsed() >= wait.max(Duration::from_millis(500)))
            };
            due.then(|| (w, state.urls.get(w).cloned().unwrap_or_default()))
        };
        if let Some((w, url)) = reload {
            let read = http
                .get(&url, PLAYLIST_MAX, false, REQUEST_DEADLINE, stop)
                .and_then(|b| {
                    parse_media(&b.url, &String::from_utf8_lossy(&b.bytes))
                        .map_err(|why| format!("{why:?}"))
                });
            let mut state = lock(&shared.state);
            if let Some(at) = state.loaded.get_mut(w) {
                *at = Some(Instant::now());
            }
            match read {
                Ok(playlist) if !playlist.segments.is_empty() => {
                    state.live = !playlist.ended;
                    if let Some(p) = state.playlists.get_mut(w) {
                        *p = playlist;
                    }
                }
                Ok(_) => {}
                Err(e) => tracing::debug!("HLS playlist reload failed: {e}"),
            }
            shared.changed.notify_all();
            continue;
        }
        let job = {
            let state = lock(&shared.state);
            state.next_job().map(|s| (state.wanted, s))
        };
        let Some((variant, segment)) = job else {
            let state = lock(&shared.state);
            drop(shared.wait(state));
            continue;
        };
        let started = Instant::now();
        let got = http.get(&segment.uri, SEGMENT_MAX, false, REQUEST_DEADLINE, stop);
        let took = started.elapsed();
        if stop.load(Ordering::Acquire) {
            break;
        }
        let mut state = lock(&shared.state);
        match got {
            Ok(body) => {
                tries.remove(&(variant, segment.seq));
                if state.downloads.len() >= MAX_DOWNLOADS {
                    state.downloads.remove(0);
                }
                state.downloads.push((body.bytes.len(), took));
                state
                    .store
                    .insert((variant, segment.seq), Arc::new(body.bytes));
            }
            Err(e) => {
                let tried = tries.entry((variant, segment.seq)).or_insert(0);
                *tried += 1;
                tracing::debug!("HLS segment {} failed ({tried}): {e}", segment.seq);
                if *tried >= TRIES {
                    if state.live {
                        // A live stream goes on without it.
                        state
                            .store
                            .insert((variant, segment.seq), Arc::new(Vec::new()));
                    } else {
                        state.error = Some(format!("segment {} of the stream: {e}", segment.seq));
                    }
                }
            }
        }
        state.evict();
        shared.changed.notify_all();
    }
}

/// Where a reader's MPEG-TS stream goes when its pipe ends it: on at another variant, or the stream's end.
type Next = Arc<Mutex<Option<(usize, u64)>>>;

/// The bytes one reader's FFmpeg demuxer reads: the segments of one variant, one after another. It ends (EOF) at a
/// segment boundary where the reader changes variant, saying where to go on in `next`.
struct Pipe {
    shared: Arc<Shared>,
    id: u64,
    variant: usize,
    /// A video reader waits for its variant; a follower takes whichever variant is stored.
    video: bool,
    seq: u64,
    started: bool,
    data: Arc<Vec<u8>>,
    pos: usize,
    offset: u64,
    /// (byte offset in this stream, segment) for every segment it has given.
    offsets: Arc<Mutex<Vec<(u64, u64)>>>,
    next: Next,
    stop: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
}

enum Step {
    Use(Arc<Vec<u8>>),
    Switch(usize),
    End,
}

impl Pipe {
    fn step(&self, state: &State, seq: u64) -> Option<Step> {
        let w = state.wanted;
        let range = state.range(w).or_else(|| state.range(self.variant));
        if !state.live && range.is_some_and(|(_, last)| seq > last) {
            return Some(Step::End);
        }
        if self.video {
            if self.started && w != self.variant && state.stored(w, seq) {
                return Some(Step::Switch(w));
            }
            if let Some(data) = state.store.get(&(self.variant, seq)) {
                return Some(Step::Use(Arc::clone(data)));
            }
            if self.started && w != self.variant {
                return Some(Step::Switch(w));
            }
            return None;
        }
        if let Some(data) = state.store.get(&(self.variant, seq)) {
            return Some(Step::Use(Arc::clone(data)));
        }
        if self.started {
            if let Some(v) = state.stored_any(seq) {
                return Some(Step::Switch(v));
            }
            if self.variant != w {
                return Some(Step::Switch(w));
            }
        }
        None
    }
}

impl std::io::Read for Pipe {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.pos < self.data.len() {
                let rest = self.data.get(self.pos..).unwrap_or_default();
                let n = rest.len().min(buf.len());
                buf.get_mut(..n)
                    .unwrap_or_default()
                    .copy_from_slice(rest.get(..n).unwrap_or_default());
                self.pos += n;
                self.offset += n as u64;
                return Ok(n);
            }
            if buf.is_empty() {
                return Ok(0);
            }
            let mut seq = if self.started { self.seq + 1 } else { self.seq };
            let mut state = lock(&self.shared.state);
            let step = loop {
                if self.stop.load(Ordering::Acquire)
                    || self.cancel.load(Ordering::Acquire)
                    || self.shared.stop.load(Ordering::Acquire)
                {
                    return Err(std::io::Error::other("stopped"));
                }
                if let Some(e) = &state.error {
                    return Err(std::io::Error::other(e.clone()));
                }
                // A live stream whose window moved past this reader (it was paused): on at the oldest segment left.
                let first = state.range(state.wanted).map(|(first, _)| first);
                if state.live && first.is_some_and(|f| seq < f) && state.stored_any(seq).is_none() {
                    seq = first.unwrap_or(seq);
                }
                state.needs.insert(
                    self.id,
                    Need {
                        seq,
                        any: !self.video,
                    },
                );
                if let Some(step) = self.step(&state, seq) {
                    break step;
                }
                self.shared.changed.notify_all();
                state = self.shared.wait(state);
            };
            match step {
                Step::Use(data) => {
                    self.data = data;
                    self.pos = 0;
                    self.seq = seq;
                    self.started = true;
                    lock(&self.offsets).push((self.offset, seq));
                    state.evict();
                }
                Step::Switch(v) => {
                    *lock(&self.next) = Some((v, seq));
                    return Ok(0);
                }
                Step::End => {
                    *lock(&self.next) = None;
                    return Ok(0);
                }
            }
        }
    }
}

/// A reader's FFmpeg demuxer on one variant.
struct Ts {
    stream: TsStream,
    variant: usize,
    offsets: Arc<Mutex<Vec<(u64, u64)>>>,
    next: Next,
    /// FFmpeg's stream index → the session's.
    map: Vec<Option<usize>>,
}

/// One of the player's demuxers on a session.
pub(crate) struct Reader {
    session: Arc<Session>,
    id: u64,
    active: Option<Vec<usize>>,
    ts: Option<Ts>,
    /// Where to open next: a seek's target, else a segment.
    seek_to: Option<i64>,
    at: Option<(usize, u64)>,
    /// After a follower changed variant: each stream's last time (µs), so the new variant's repeat of it is dropped.
    dedupe: HashMap<usize, i64>,
    last: HashMap<usize, i64>,
    stop: Arc<AtomicBool>,
    /// Its open's cancel flag: set, a read waiting for a segment ends at once (this reader only).
    cancel: Arc<AtomicBool>,
}

impl Reader {
    fn new(session: Arc<Session>, cancel: Arc<AtomicBool>) -> Self {
        let id = {
            let mut state = lock(&session.shared.state);
            let id = state.next_reader;
            state.next_reader += 1;
            id
        };
        Self {
            session,
            id,
            active: None,
            ts: None,
            seek_to: None,
            at: None,
            dedupe: HashMap::new(),
            last: HashMap::new(),
            stop: Arc::new(AtomicBool::new(false)),
            cancel,
        }
    }

    /// The variant whose video this reader shows: the first variant video it asked for.
    fn video_variant(&self) -> Option<usize> {
        self.active
            .as_ref()?
            .iter()
            .copied()
            .find(|&s| s < self.session.variants)
    }

    fn open_ts(&mut self, variant: usize, seq: u64) -> Result<(), MediaError> {
        let shared = Arc::clone(&self.session.shared);
        let offsets = Arc::new(Mutex::new(Vec::new()));
        let next: Next = Arc::new(Mutex::new(None));
        let pipe = Pipe {
            shared,
            id: self.id,
            variant,
            video: self.video_variant().is_some(),
            seq,
            started: false,
            data: Arc::new(Vec::new()),
            pos: 0,
            offset: 0,
            offsets: Arc::clone(&offsets),
            next: Arc::clone(&next),
            stop: Arc::clone(&self.stop),
            cancel: Arc::clone(&self.cancel),
        };
        let stream = TsStream::open(pipe, Arc::clone(&self.stop))?;
        let n = self.session.variants;
        let mut others = n..;
        let map = stream
            .info()
            .streams
            .iter()
            .map(|s| {
                if s.kind == StreamKind::Video {
                    Some(variant)
                } else {
                    others
                        .next()
                        .filter(|&i| i < self.session.info.streams.len())
                }
            })
            .collect();
        self.ts = Some(Ts {
            stream,
            variant,
            offsets,
            next,
            map,
        });
        Ok(())
    }

    /// Opens where the reader goes next: a seek's target, a segment, or the session's start.
    fn open_next(&mut self) -> Result<(), MediaError> {
        let (variant, seq) = {
            let state = lock(&self.session.shared.state);
            let seq = match (self.seek_to.take(), self.at) {
                (Some(position), _) => state.seq_at(position),
                (None, Some((_, seq))) => seq,
                (None, None) => state.start_seq,
            };
            let variant = match (self.video_variant(), self.at) {
                (Some(v), _) => v,
                (None, Some((v, s))) if s == seq => v,
                (None, _) => state.stored_any(seq).unwrap_or(state.wanted),
            };
            (variant, seq)
        };
        self.at = Some((variant, seq));
        self.open_ts(variant, seq)
    }

    fn segment_of(ts: &Ts, position: i64) -> Option<u64> {
        let position = u64::try_from(position).ok()?;
        lock(&ts.offsets)
            .iter()
            .rev()
            .find(|(offset, _)| *offset <= position)
            .map(|(_, seq)| *seq)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let mut state = lock(&self.session.shared.state);
        state.needs.remove(&self.id);
        self.session.shared.changed.notify_all();
    }
}

impl Demuxer for Reader {
    fn info(&self) -> &ContainerInfo {
        &self.session.info
    }

    fn read(&mut self) -> Result<Option<Packet>, MediaError> {
        loop {
            if self.cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            if self.session.shared.stop.load(Ordering::Acquire) {
                return Ok(None);
            }
            if self.ts.is_none() {
                self.open_next()?;
            }
            let Some(ts) = self.ts.as_mut() else {
                return Ok(None);
            };
            let read = ts.stream.read();
            let (mut packet, position) = match read {
                Ok(Some(read)) => read,
                Ok(None) => {
                    let next = lock(&ts.next).take();
                    let Some((variant, seq)) = next else {
                        return Ok(None);
                    };
                    let follower = self.video_variant().is_none();
                    let discontinuity = {
                        let state = lock(&self.session.shared.state);
                        state.segment(variant, seq).is_some_and(|s| s.discontinuity)
                    };
                    // The new variant's first segment repeats none of the old one's packets on an aligned stream,
                    // but a packet straddling the boundary is dropped rather than played twice.
                    self.dedupe = if follower && !discontinuity {
                        self.last.clone()
                    } else {
                        HashMap::new()
                    };
                    self.at = Some((variant, seq));
                    self.ts = None;
                    self.open_ts(variant, seq)?;
                    continue;
                }
                Err(e) => {
                    if self.stop.load(Ordering::Acquire)
                        || self.cancel.load(Ordering::Acquire)
                        || self.session.shared.stop.load(Ordering::Acquire)
                    {
                        return Ok(None);
                    }
                    return Err(e);
                }
            };
            let Some(stream) = ts.map.get(packet.stream).copied().flatten() else {
                continue;
            };
            let base = self
                .session
                .info
                .streams
                .get(stream)
                .map_or((1, 90_000), |s| s.time_base);
            let at = packet.dts.or(packet.pts).and_then(|t| to_micros(t, base));
            if let (Some(at), Some(seq)) = (at, Self::segment_of(ts, position)) {
                self.at = Some((ts.variant, seq));
                let mut state = lock(&self.session.shared.state);
                state.starts.entry(seq).or_insert(at);
            }
            if let (Some(at), Some(&until)) = (at, self.dedupe.get(&stream)) {
                if at <= until {
                    continue;
                }
                self.dedupe.remove(&stream);
            }
            if let Some(at) = at {
                self.last.insert(stream, at);
            }
            packet.stream = stream;
            if self.active.as_ref().is_none_or(|a| a.contains(&stream)) {
                return Ok(Some(packet));
            }
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        self.seek_to = Some(micros(position));
        self.ts = None;
        self.dedupe.clear();
        self.last.clear();
        Ok(())
    }

    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError> {
        self.active = Some(streams.to_vec());
        if let Some(v) = self.video_variant() {
            let mut state = lock(&self.session.shared.state);
            if state.wanted != v {
                state.wanted = v;
                // The new variant's playlist is read again before its segments are fetched (a live one moved on).
                if state.live {
                    if let Some(at) = state.loaded.get_mut(v) {
                        *at = None;
                    }
                }
                self.session.shared.changed.notify_all();
            }
        }
        Ok(())
    }

    fn take_downloads(&mut self) -> Option<Vec<(usize, Duration)>> {
        Some(std::mem::take(
            &mut lock(&self.session.shared.state).downloads,
        ))
    }

    fn switches_at_boundaries(&self) -> bool {
        true
    }
}

/// lumina's HLS for one player: opens a session for an HLS stream it handles (and keeps it for the player's other
/// demuxers on it), and says which streams it leaves to FFmpeg.
pub(crate) struct Engine {
    network: NetworkOptions,
    /// The stream opened last: its session, or `None` when it's left to FFmpeg.
    current: Mutex<Option<(String, Option<Arc<Session>>)>>,
}

impl Engine {
    pub(crate) fn new(network: NetworkOptions) -> Self {
        Self {
            network,
            current: Mutex::new(None),
        }
    }

    /// A demuxer on `url`, or `None` when it's left to FFmpeg.
    pub(crate) fn open(
        &self,
        url: &str,
        cancel: &Arc<AtomicBool>,
    ) -> Option<Result<Box<dyn Demuxer>, MediaError>> {
        let path = url
            .split(['?', '#'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        if !path.ends_with(".m3u8") || !is_web(url) {
            return None;
        }
        let mut current = lock(&self.current);
        let known = current
            .as_ref()
            .filter(|(at, _)| at == url)
            .map(|(_, s)| s.clone());
        let session = match known {
            Some(session) => session?,
            None => {
                // The last stream's session goes first (its fetcher stops).
                *current = None;
                match Session::open(url, &self.network, cancel) {
                    Ok(session) => {
                        *current = Some((url.to_owned(), Some(Arc::clone(&session))));
                        session
                    }
                    Err(OpenError::Unsupported(why)) => {
                        tracing::info!("HLS left to FFmpeg: {why}");
                        *current = Some((url.to_owned(), None));
                        return None;
                    }
                    Err(OpenError::Failed(e)) => return Some(Err(e)),
                }
            }
        };
        Some(Ok(Box::new(Reader::new(session, Arc::clone(cancel)))))
    }
}

impl crate::demux_cache::Front for Engine {
    fn open(
        &self,
        url: &str,
        cancel: &Arc<AtomicBool>,
    ) -> Option<Result<Box<dyn Demuxer>, MediaError>> {
        Engine::open(self, url, cancel)
    }

    fn state(&self) -> Option<CacheState> {
        lock(&self.current).as_ref()?.1.as_ref().map(|s| s.state())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASTER: &str = "#EXTM3U\n\
#EXT-X-MEDIA:TYPE=CLOSED-CAPTIONS,GROUP-ID=\"cc\",NAME=\"CC1\",INSTREAM-ID=\"CC1\"\n\
#EXT-X-STREAM-INF:BANDWIDTH=511680,RESOLUTION=426x240,CLOSED-CAPTIONS=\"cc\"\n\
low/index.m3u8\n\
#EXT-X-STREAM-INF:BANDWIDTH=6046040,RESOLUTION=1920x1080,CLOSED-CAPTIONS=\"cc\"\n\
https://cdn.example/high/index.m3u8\n";

    #[test]
    fn a_master_lists_its_variants_best_first_resolved() {
        let v = parse_master("https://tv.example/live/master.m3u8?t=1", MASTER).expect("supported");
        assert_eq!(v.len(), 2);
        assert_eq!((v[0].bitrate, v[0].height), (6_046_040, Some(1080)));
        assert_eq!(
            v[1].uri.as_deref(),
            Some("https://tv.example/live/low/index.m3u8")
        );
        assert_eq!(v[1].index, 1);
    }

    #[test]
    fn what_the_engine_doesnt_handle_is_left_to_ffmpeg() {
        let url = "https://tv.example/m.m3u8";
        assert_eq!(
            parse_master(url, "#EXTM3U\n#EXTINF:6,\na.ts\n"),
            Err(Unsupported::NotMaster)
        );
        let one = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000\na.m3u8\n";
        assert_eq!(parse_master(url, one), Err(Unsupported::OneVariant));
        let audio =
            format!("{MASTER}#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"en\",URI=\"en.m3u8\"\n");
        assert_eq!(
            parse_master(url, &audio),
            Err(Unsupported::SeparateRendition)
        );
        let local = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nfile:///etc/passwd\n\
                     #EXT-X-STREAM-INF:BANDWIDTH=2\nb.m3u8\n";
        assert_eq!(parse_master(url, local), Err(Unsupported::NotWeb));
        for (tag, why) in [
            (
                "#EXT-X-KEY:METHOD=AES-128,URI=\"k\"",
                Unsupported::Encrypted,
            ),
            ("#EXT-X-MAP:URI=\"init.mp4\"", Unsupported::InitSegment),
            ("#EXT-X-BYTERANGE:1000@0", Unsupported::ByteRange),
        ] {
            let body = format!("#EXTM3U\n{tag}\n#EXTINF:6,\na.ts\n");
            assert_eq!(parse_media(url, &body), Err(why), "{tag}");
        }
        assert!(parse_media(url, "#EXTM3U\n#EXT-X-KEY:METHOD=NONE\n#EXTINF:6,\na.ts\n").is_ok());
        assert_eq!(
            parse_media(url, "#EXTM3U\n#EXTINF:6,\nfile:///etc/passwd\n"),
            Err(Unsupported::NotWeb),
            "never a local file"
        );
    }

    #[test]
    fn a_live_playlist_numbers_its_segments_and_marks_discontinuities() {
        let body =
            "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-MEDIA-SEQUENCE:438184\n#EXT-X-TARGETDURATION:7\n\
#EXTINF:6.006,\nhttps://cdn.example/beacon/1080?bcn=1&seg=438184\n\
#EXT-X-DISCONTINUITY\n#EXTINF:5.973,\nseg2\n\
#EXTINF:6.006,\nseg3\n";
        let p = parse_media("https://cdn.example/v/index.m3u8", body).expect("supported");
        assert_eq!(p.target, Duration::from_secs(7));
        assert!(!p.ended);
        assert_eq!(p.length(), None, "live: no length");
        let seqs: Vec<_> = p
            .segments
            .iter()
            .map(|s| (s.seq, s.discontinuity))
            .collect();
        assert_eq!(seqs, [(438_184, false), (438_185, true), (438_186, false)]);
        assert_eq!(p.segments[1].uri, "https://cdn.example/v/seg2");
        assert_eq!(p.segments[1].duration, Duration::from_millis(5_973));
    }

    #[test]
    fn an_ended_playlist_has_a_length() {
        let body =
            "#EXTM3U\n#EXTINF:2.0,\na.ts\n#EXTINF:2.0,\nb.ts\n#EXTINF:1.5,\nc.ts\n#EXT-X-ENDLIST\n";
        let p = parse_media("http://h/v.m3u8", body).expect("supported");
        assert_eq!(p.length(), Some(Duration::from_millis(5_500)));
        assert_eq!(
            p.target,
            Duration::from_secs(2),
            "no target given: the longest segment"
        );
        assert_eq!(p.segments[0].seq, 0);
    }

    /// Random and mangled playlists (a deterministic generator, no dependency): parsing never panics, and whatever it
    /// accepts is sane: web links only, durations bounded, sequence numbers rising.
    #[test]
    fn any_text_parses_without_panicking_into_something_sane() {
        let pieces = [
            "#EXTM3U",
            "#EXTINF:",
            "#EXTINF:6.006,",
            "#EXTINF:-1,",
            "#EXTINF:NaN,",
            "#EXTINF:1e999,",
            "#EXT-X-MEDIA-SEQUENCE:",
            "#EXT-X-MEDIA-SEQUENCE:18446744073709551615",
            "#EXT-X-TARGETDURATION:x",
            "#EXT-X-DISCONTINUITY",
            "#EXT-X-ENDLIST",
            "#EXT-X-KEY:METHOD=",
            "#EXT-X-STREAM-INF:BANDWIDTH=",
            "#EXT-X-STREAM-INF:BANDWIDTH=99,RESOLUTION=9x",
            "#EXT-X-MEDIA:TYPE=AUDIO",
            "a.ts",
            "../../x",
            "http://h/a.ts",
            "javascript:x",
            "file:///x",
            "\u{0}",
            "é",
            "",
            " ",
            ",",
            "=",
            "\"",
        ];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..3_000 {
            let lines = (next() % 24) as usize;
            let body: String = (0..lines)
                .map(|_| {
                    let piece = pieces[(next() % pieces.len() as u64) as usize];
                    let junk = if next() % 4 == 0 {
                        format!("{}", next() % 1000)
                    } else {
                        String::new()
                    };
                    format!("{piece}{junk}\n")
                })
                .collect();
            if let Ok(p) = parse_media("https://h/v/index.m3u8", &body) {
                assert!(p.segments.iter().all(|s| is_web(&s.uri)));
                assert!(p
                    .segments
                    .iter()
                    .all(|s| s.duration.as_secs_f64() <= MAX_SEGMENT_SECONDS));
                assert!(p.segments.windows(2).all(|w| w[0].seq <= w[1].seq));
                assert!(!p.target.is_zero());
            }
            if let Ok(v) = parse_master("https://h/m.m3u8", &body) {
                assert!(v.len() >= 2 && v.iter().all(|v| v.uri.as_deref().is_some_and(is_web)));
            }
        }
    }
}
