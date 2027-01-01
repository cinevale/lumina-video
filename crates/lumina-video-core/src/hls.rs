//! lumina's own HLS, for the usual adaptive stream: MPEG-TS or fMP4 segments, live or on demand, clear or AES-128
//! encrypted, with the sound inside or in renditions of its own.
//!
//! FFmpeg's HLS demuxer opens every variant before playing (each one's playlist and first segment, one after
//! another: over 20 s for a five-quality live channel), and measures nothing a quality choice could use. Here the
//! master and one variant's playlist are read, then that variant's segments, and FFmpeg gets one continuous stream of
//! the variant playing. A change of variant starts the new one at the segment that holds the position; the time each
//! segment's download takes is what the automatic quality choice measures.
//!
//! Anything else is left to FFmpeg's HLS: byte ranges, other encryption (`SAMPLE-AES`, DRM), subtitles or video in
//! renditions of their own, sound renditions in several groups or as raw AAC/AC-3 segments, a single variant, and
//! an open whose certificate isn't checked ("Open anyway").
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
    /// Video or subtitles in a rendition of their own, or sound renditions in more than one group.
    SeparateRendition,
    /// Encryption other than AES-128 with a plain key (or an encrypted init segment).
    Encrypted,
    /// Segments as byte ranges of a file (`#EXT-X-BYTERANGE`).
    ByteRange,
    /// A link that isn't `http` or `https`.
    NotWeb,
}

/// AES-128 (`#EXT-X-KEY:METHOD=AES-128`): where a segment's key is and its IV.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Key {
    pub uri: String,
    pub iv: [u8; 16],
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
    /// The init segment read before it (`#EXT-X-MAP`, fMP4).
    pub init: Option<String>,
    /// Its key, when it's encrypted.
    pub key: Option<Key>,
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

/// `link` resolved against `base`, if it's a web address.
fn web_link(base: Option<&url::Url>, link: &str) -> Result<String, Unsupported> {
    let uri = match base {
        Some(b) => b
            .join(link)
            .map(String::from)
            .map_err(|_| Unsupported::NotWeb)?,
        None => link.to_owned(),
    };
    if is_web(&uri) {
        Ok(uri)
    } else {
        Err(Unsupported::NotWeb)
    }
}

/// An IV written `0x` and 32 hex digits.
fn iv(text: &str) -> Option<[u8; 16]> {
    let hex = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))?;
    if hex.len() != 32 {
        return None;
    }
    u128::from_str_radix(hex, 16).ok().map(u128::to_be_bytes)
}

/// A `#EXT-X-KEY` tag's key address, and its IV (`None` when the tag gives none: each segment's sequence number is
/// its IV then).
type KeyTag = (String, Option<[u8; 16]>);

/// The key a `#EXT-X-KEY` tag sets: `None` for `METHOD=NONE`, or why it's left to FFmpeg.
fn key_tag(base: Option<&url::Url>, tag: &str) -> Result<Option<KeyTag>, Unsupported> {
    let attrs = crate::media_info::parse_attributes(tag);
    let attr = |name| crate::media_info::attribute(&attrs, name);
    let method = attr("METHOD").unwrap_or("NONE");
    if method.eq_ignore_ascii_case("NONE") {
        return Ok(None);
    }
    let plain = attr("KEYFORMAT").is_none_or(|f| f.eq_ignore_ascii_case("identity"));
    if !method.eq_ignore_ascii_case("AES-128") || !plain {
        return Err(Unsupported::Encrypted);
    }
    let uri = web_link(base, attr("URI").ok_or(Unsupported::Encrypted)?)?;
    let iv = match attr("IV") {
        Some(text) => Some(iv(text).ok_or(Unsupported::Encrypted)?),
        None => None,
    };
    Ok(Some((uri, iv)))
}

/// A variant's media playlist at `base`, or why it's left to FFmpeg.
pub(crate) fn parse_media(base: &str, body: &str) -> Result<Playlist, Unsupported> {
    let base = url::Url::parse(base).ok();
    let mut playlist = Playlist::default();
    let mut seq: u64 = 0;
    let mut duration: Option<Duration> = None;
    let mut discontinuity = false;
    let mut init: Option<String> = None;
    let mut key: Option<KeyTag> = None;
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
            key = key_tag(base.as_ref(), v)?;
        } else if let Some(v) = line.strip_prefix("#EXT-X-MAP:") {
            let attrs = crate::media_info::parse_attributes(v);
            if crate::media_info::attribute(&attrs, "BYTERANGE").is_some() {
                return Err(Unsupported::ByteRange);
            }
            // shortcut: an init segment under a key isn't decrypted, left to FFmpeg; handle it if streams use it.
            if key.is_some() {
                return Err(Unsupported::Encrypted);
            }
            let uri = crate::media_info::attribute(&attrs, "URI").ok_or(Unsupported::NotWeb)?;
            init = Some(web_link(base.as_ref(), uri)?);
        } else if line.starts_with("#EXT-X-BYTERANGE:") {
            return Err(Unsupported::ByteRange);
        } else if !line.starts_with('#') {
            let uri = web_link(base.as_ref(), line)?;
            if playlist.segments.len() < MAX_SEGMENTS {
                playlist.segments.push(Segment {
                    seq,
                    uri,
                    duration: duration.take().unwrap_or(playlist.target),
                    discontinuity,
                    init: init.clone(),
                    key: key.as_ref().map(|(uri, iv)| Key {
                        uri: uri.clone(),
                        iv: iv.unwrap_or_else(|| u128::from(seq).to_be_bytes()),
                    }),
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

/// A sound rendition of its own (`#EXT-X-MEDIA:TYPE=AUDIO` with a `URI`): a language or a mix.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Rendition {
    pub uri: String,
    pub name: Option<String>,
    pub language: Option<String>,
    pub default: bool,
}

/// A master playlist: its variants, best first, and the sound renditions they share.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Master {
    pub variants: Vec<Variant>,
    pub audio: Vec<Rendition>,
}

/// More sound renditions than a stream offers.
const MAX_RENDITIONS: usize = 16;

/// A master playlist at `url`, or why it's left to FFmpeg.
pub(crate) fn parse_master(url: &str, body: &str) -> Result<Master, Unsupported> {
    if !body.contains("#EXT-X-STREAM-INF:") {
        return Err(Unsupported::NotMaster);
    }
    let base = url::Url::parse(url).ok();
    let mut audio = Vec::new();
    let mut group: Option<String> = None;
    for line in body.lines().map(str::trim) {
        let Some(v) = line.strip_prefix("#EXT-X-MEDIA:") else {
            continue;
        };
        let attrs = crate::media_info::parse_attributes(v);
        let attr = |name| crate::media_info::attribute(&attrs, name);
        // Closed captions ride in the video, and a rendition without a URI is in the variants themselves.
        let Some(uri) = attr("URI") else { continue };
        let kind = attr("TYPE").unwrap_or("");
        let id = attr("GROUP-ID").unwrap_or("").to_owned();
        if !kind.eq_ignore_ascii_case("AUDIO") || group.get_or_insert_with(|| id.clone()) != &id {
            return Err(Unsupported::SeparateRendition);
        }
        let uri = web_link(base.as_ref(), uri)?;
        // Each one is probed at the open: more than any real stream offers are left out.
        if audio.len() < MAX_RENDITIONS {
            audio.push(Rendition {
                uri,
                name: attr("NAME").map(str::to_owned),
                language: attr("LANGUAGE").map(str::to_owned),
                default: attr("DEFAULT").is_some_and(|d| d.eq_ignore_ascii_case("YES")),
            });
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
    Ok(Master { variants, audio })
}

// ---------------------------------------------------------------------------------------------------------------
// The engine: a session per stream (its playlists, the segments fetched, a fetcher thread), and a demuxer per reader
// (the player's video and sound each read the stored segments with their own FFmpeg demuxer).
//
// Playlists, by index: each variant's (`0..n`), then each sound rendition's (`n..`). Streams a session shows: each
// variant's video (stream `v` for variant `v`), then the streams every variant carries the same (sound, data), then
// one sound stream per rendition; program `v` is variant `v`'s video and all the others, so the player's quality
// choice works as it does on FFmpeg's HLS. The variant fetched is the one the video reader wants ("wanted"); a reader
// showing no variant's video (the sound) follows whatever variant is stored, changing at segment boundaries. A reader
// on a rendition's sound reads that rendition's playlist; one asked for everything (a recording) reads the variants
// and every rendition, in time order. The variants' segments are aligned (one numbering, one timeline); each rendition has its own.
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
/// An AES-128 key is 16 bytes; a bigger answer isn't one.
const KEY_MAX: usize = 64;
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
/// Init segments and keys the fetcher keeps (a stream uses one or two of each; more are dropped and fetched again).
const MAX_KEPT: usize = 16;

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

/// What a reader needs next: segment `seq` of a rendition's playlist, or (`playlist` `None`) of the wanted variant
/// (with `any`, of any variant).
#[derive(Debug, Clone, Copy)]
struct Need {
    playlist: Option<usize>,
    seq: u64,
    any: bool,
}

/// A fetched segment, decrypted, and the init segment its playlist gives it (fMP4).
#[derive(Clone)]
struct Stored {
    init: Option<Arc<Vec<u8>>>,
    data: Arc<Vec<u8>>,
}

struct State {
    /// The variants' media playlists, then the renditions'.
    playlists: Vec<Playlist>,
    /// How many of them are variants.
    variants: usize,
    /// Each playlist's address.
    urls: Vec<String>,
    /// When each playlist was last read.
    loaded: Vec<Option<Instant>>,
    store: HashMap<(usize, u64), Stored>,
    wanted: usize,
    needs: HashMap<u64, Need>,
    next_reader: u64,
    /// Where segments start (µs, the streams' clock), as readers found them, by timeline (see `timeline`).
    starts: BTreeMap<(usize, u64), i64>,
    downloads: Vec<(usize, Duration)>,
    error: Option<String>,
    live: bool,
    /// The segment each playlist starts playing at.
    start: Vec<u64>,
}

impl State {
    /// The timeline a playlist's segments are on: the variants share 0, a rendition has its own (its index).
    fn timeline(&self, playlist: usize) -> usize {
        if playlist < self.variants {
            0
        } else {
            playlist
        }
    }

    /// The playlist a timeline is read from now.
    fn playlist_of(&self, timeline: usize) -> usize {
        if timeline == 0 {
            self.wanted
        } else {
            timeline
        }
    }

    fn stored(&self, playlist: usize, seq: u64) -> bool {
        self.store.contains_key(&(playlist, seq))
    }

    /// A variant that has segment `seq`, the wanted one first.
    fn stored_any(&self, seq: u64) -> Option<usize> {
        if self.stored(self.wanted, seq) {
            return Some(self.wanted);
        }
        (0..self.variants).find(|&v| self.stored(v, seq))
    }

    fn playlist(&self, playlist: usize) -> Option<&Playlist> {
        self.playlists.get(playlist)
    }

    fn segment(&self, playlist: usize, seq: u64) -> Option<&Segment> {
        let p = self.playlist(playlist)?;
        let first = p.segments.first()?.seq;
        p.segments
            .get(usize::try_from(seq.checked_sub(first)?).ok()?)
    }

    fn range(&self, playlist: usize) -> Option<(u64, u64)> {
        let p = self.playlist(playlist)?;
        Some((p.segments.first()?.seq, p.segments.last()?.seq))
    }

    fn duration_of(&self, playlist: usize, seq: u64) -> Duration {
        self.segment(playlist, seq).map_or_else(
            || self.playlist(playlist).map_or(DEFAULT_TARGET, |p| p.target),
            |s| s.duration,
        )
    }

    /// The segment of `timeline` holding `position` (µs, the streams' clock): from the nearest segment whose start a
    /// reader saw, counting the playlist's durations.
    fn seq_at(&self, timeline: usize, position: i64) -> u64 {
        let playlist = self.playlist_of(timeline);
        let fallback = self.start.get(playlist).copied().unwrap_or(0);
        let Some((first, last)) = self.range(playlist) else {
            return fallback;
        };
        let mut on_timeline = self
            .starts
            .range((timeline, 0)..=(timeline, u64::MAX))
            .map(|(&(_, seq), &at)| (seq, at));
        let anchor = on_timeline
            .clone()
            .rev()
            .find(|&(_, t)| t <= position)
            .or_else(|| on_timeline.next());
        let Some((mut seq, mut at)) = anchor else {
            return fallback.clamp(first, last);
        };
        if at <= position {
            while seq < last {
                let next = at.saturating_add(micros(self.duration_of(playlist, seq)));
                if next > position {
                    break;
                }
                at = next;
                seq += 1;
            }
        } else {
            while at > position && seq > first {
                seq -= 1;
                at = at.saturating_sub(micros(self.duration_of(playlist, seq)));
            }
        }
        seq.clamp(first, last)
    }

    /// The slowest reader's segment on each timeline that has readers.
    fn slowest(&self) -> HashMap<usize, u64> {
        let mut slowest: HashMap<usize, u64> = HashMap::new();
        for need in self.needs.values() {
            let timeline = need.playlist.map_or(0, |p| self.timeline(p));
            let seq = slowest.entry(timeline).or_insert(need.seq);
            *seq = (*seq).min(need.seq);
        }
        slowest
    }

    /// Drops segments no reader will read again (one is kept behind the slowest, for a small step back). A timeline
    /// nobody reads keeps what it has (what was fetched before its reader left, or its start before one comes).
    fn evict(&mut self) {
        let slowest = self.slowest();
        if slowest.is_empty() {
            return;
        }
        let keep = |timeline: usize, seq: u64| {
            slowest
                .get(&timeline)
                .is_none_or(|&s| seq >= s.saturating_sub(1))
        };
        let variants = self.variants;
        let timeline = |p: usize| if p < variants { 0 } else { p };
        self.store.retain(|&(p, seq), _| keep(timeline(p), seq));
        if self.starts.len() > 4_096 {
            self.starts.retain(|&(t, seq), _| keep(t, seq));
        }
    }

    /// The next segment to fetch (and its playlist): the first one a reader will need.
    fn next_job(&self) -> Option<(usize, Segment)> {
        let mut needs: Vec<Need> = self.needs.values().copied().collect();
        needs.sort_by_key(|n| n.seq);
        for need in needs {
            let playlist = need.playlist.unwrap_or(self.wanted);
            let Some((first, last)) = self.range(playlist) else {
                continue;
            };
            let target = self
                .playlist(playlist)
                .map_or(DEFAULT_TARGET, |p| p.target)
                .max(Duration::from_secs(1));
            let ahead = u64::try_from(AHEAD.as_millis() / target.as_millis().max(1))
                .unwrap_or(2)
                .clamp(2, 30);
            for seq in
                need.seq.max(first)..need.seq.saturating_add(ahead).min(last.saturating_add(1))
            {
                let missing = if need.any {
                    self.stored_any(seq).is_none()
                } else {
                    !self.stored(playlist, seq)
                };
                if missing {
                    return self.segment(playlist, seq).cloned().map(|s| (playlist, s));
                }
            }
        }
        None
    }

    /// Cached around the variants' readers, for the app's live mark and cache bar.
    fn cache_state(&self) -> CacheState {
        let Some(slowest) = self
            .needs
            .values()
            .filter(|n| n.playlist.is_none())
            .map(|n| n.seq)
            .min()
        else {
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
            .map(|s| self.duration_of(self.wanted, s))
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
    /// The first renditions' sound stream (the one for playlist `variants`).
    renditions_from: usize,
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

/// What the open learned of one variant or rendition.
struct Probed {
    playlist: Playlist,
    url: String,
    seq: u64,
    info: ContainerInfo,
    /// The whole first segment (the variant or rendition playing first), to keep.
    segment: Option<Stored>,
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

/// A segment's key, fetched (16 bytes, or an error).
fn fetch_key(http: &Http, uri: &str, stop: &AtomicBool) -> Result<[u8; 16], String> {
    let body = http.get(uri, KEY_MAX, false, REQUEST_DEADLINE, stop)?;
    <[u8; 16]>::try_from(body.bytes.as_slice())
        .map_err(|_| format!("a key of {} bytes, not 16", body.bytes.len()))
}

/// Segment bytes as a demuxer reads them: decrypted with `key` when it has one (`whole`: the segment ends here, its
/// padding comes off; else a prefix of it, for a probe).
fn decrypt(
    mut bytes: Vec<u8>,
    key: Option<(&Key, &[u8; 16])>,
    whole: bool,
) -> Result<Vec<u8>, String> {
    if let Some((k, value)) = key {
        crate::ffmpeg_media::aes_128_cbc_decrypt(value, &k.iv, &mut bytes, whole)?;
    }
    Ok(bytes)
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
    let init = match &segment.init {
        Some(uri) => Some(Arc::new(
            http.get(uri, SEGMENT_MAX, false, REQUEST_DEADLINE, stop)
                .map_err(failed)?
                .bytes,
        )),
        None => None,
    };
    let key = match &segment.key {
        Some(k) => Some(fetch_key(&http, &k.uri, stop).map_err(failed)?),
        None => None,
    };
    let (max, truncate) = if whole {
        (SEGMENT_MAX, false)
    } else {
        (PROBE_BYTES, true)
    };
    let bytes = http
        .get(&segment.uri, max, truncate, REQUEST_DEADLINE, stop)
        .map_err(failed)?
        .bytes;
    let bytes = decrypt(bytes, segment.key.as_ref().zip(key.as_ref()), whole).map_err(failed)?;
    let readable = [init.as_deref().map_or(&[][..], Vec::as_slice), &bytes].concat();
    let info = TsStream::open(std::io::Cursor::new(readable), Arc::clone(stop))
        .map(|ts| ts.info().clone())
        .map_err(|e| OpenError::Unsupported(format!("segments: {e}")))?;
    Ok(Probed {
        playlist,
        url: body.url,
        seq,
        info,
        segment: whole.then(|| Stored {
            init,
            data: Arc::new(bytes),
        }),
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
    #[allow(
        clippy::too_many_lines,
        reason = "one open, in the order it happens: probes, streams, state"
    )]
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
        let Master { variants, audio } =
            parse_master(&master.url, &String::from_utf8_lossy(&master.bytes))
                .map_err(|why| OpenError::Unsupported(format!("{why:?}")))?;
        // The player starts on the lowest bitrate (its quality choice's start), so that one is fetched whole, and
        // so is the default sound rendition.
        let first = variants
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| v.bitrate)
            .map_or(0, |(i, _)| i);
        let default_audio = audio.iter().position(|r| r.default).unwrap_or(0);
        let n = variants.len();
        let uris: Vec<(String, bool)> = variants
            .iter()
            .enumerate()
            .map(|(i, v)| (v.uri.clone().unwrap_or_default(), i == first))
            .chain(
                audio
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (r.uri.clone(), i == default_audio)),
            )
            .collect();
        let probed: Vec<Result<Probed, OpenError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = uris
                .iter()
                .map(|(uri, whole)| {
                    scope.spawn(move || probe_variant(network, uri, *whole, cancel))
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
        for p in probed.iter().take(n) {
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
        for (i, s) in shared.iter().enumerate() {
            let mut s = (*s).clone();
            s.index = n + i;
            streams.push(s);
        }
        let renditions_from = streams.len();
        for (p, rendition) in probed.iter().skip(n).zip(&audio) {
            let mut sound = p
                .info
                .streams
                .iter()
                .find(|s| s.kind == StreamKind::Audio)
                .ok_or_else(|| unsupported("a sound rendition without sound"))?
                .clone();
            sound.index = streams.len();
            sound.language = rendition.language.clone().or(sound.language);
            sound.title = rendition.name.clone().or(sound.title);
            sound.default = rendition.default;
            sound.start_time = start_video.start_time;
            streams.push(sound);
        }
        let others: Vec<usize> = (n..streams.len()).collect();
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
                    streams: std::iter::once(v).chain(others.iter().copied()).collect(),
                }
            })
            .collect();
        let info = ContainerInfo {
            duration: start.playlist.length(),
            streams,
            chapters: Vec::new(),
            programs,
        };
        let origin = micros(start.info.origin());
        let start_seq = start.seq;
        let live = !start.playlist.ended;
        let now = Instant::now();
        let total = probed.len();
        let mut store = HashMap::new();
        let mut playlists = Vec::with_capacity(total);
        let mut urls = Vec::with_capacity(total);
        let mut starts = BTreeMap::from([((0, start_seq), origin)]);
        for (i, p) in probed.into_iter().enumerate() {
            if let Some(segment) = p.segment {
                store.insert((i, p.seq), segment);
            }
            if i >= n {
                starts.insert((i, p.seq), micros(p.info.origin()));
            }
            playlists.push(p.playlist);
            urls.push(p.url);
        }
        let mut state = State {
            playlists,
            variants: n,
            urls,
            loaded: vec![Some(now); total],
            store,
            wanted: first,
            needs: HashMap::new(),
            next_reader: 0,
            starts,
            downloads: Vec::new(),
            error: None,
            live,
            start: vec![start_seq; total],
        };
        // A rendition starts with the segment holding the video's start.
        for p in n..total {
            let seq = state.seq_at(p, origin);
            if let Some(s) = state.start.get_mut(p) {
                *s = seq;
            }
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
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
            "HLS: {n} variants, {} sound renditions, {} from segment {start_seq}",
            total - n,
            if live { "live" } else { "on demand" }
        );
        Ok(Arc::new(Self {
            info,
            variants: n,
            renditions_from,
            shared,
            thread: Mutex::new(Some(thread)),
        }))
    }

    fn state(&self) -> CacheState {
        lock(&self.shared.state).cache_state()
    }

    /// The sound stream of a rendition's playlist.
    fn rendition_stream(&self, playlist: usize) -> usize {
        self.renditions_from + (playlist - self.variants)
    }
}

/// Init segments and keys fetched, by address, kept for the segments after.
#[derive(Default)]
struct Kept {
    inits: HashMap<String, Arc<Vec<u8>>>,
    keys: HashMap<String, [u8; 16]>,
}

impl Kept {
    fn init(&mut self, http: &Http, uri: &str, stop: &AtomicBool) -> Result<Arc<Vec<u8>>, String> {
        if let Some(init) = self.inits.get(uri) {
            return Ok(Arc::clone(init));
        }
        let init = Arc::new(
            http.get(uri, SEGMENT_MAX, false, REQUEST_DEADLINE, stop)?
                .bytes,
        );
        if self.inits.len() >= MAX_KEPT {
            self.inits.clear();
        }
        self.inits.insert(uri.to_owned(), Arc::clone(&init));
        Ok(init)
    }

    fn key(&mut self, http: &Http, uri: &str, stop: &AtomicBool) -> Result<[u8; 16], String> {
        if let Some(key) = self.keys.get(uri) {
            return Ok(*key);
        }
        let key = fetch_key(http, uri, stop)?;
        if self.keys.len() >= MAX_KEPT {
            self.keys.clear();
        }
        self.keys.insert(uri.to_owned(), key);
        Ok(key)
    }

    /// A segment, its init segment and key fetched, decrypted.
    fn segment(
        &mut self,
        http: &Http,
        segment: &Segment,
        stop: &AtomicBool,
    ) -> Result<Stored, String> {
        let init = match &segment.init {
            Some(uri) => Some(self.init(http, uri, stop)?),
            None => None,
        };
        let key = match &segment.key {
            Some(k) => Some(self.key(http, &k.uri, stop)?),
            None => None,
        };
        let bytes = http
            .get(&segment.uri, SEGMENT_MAX, false, REQUEST_DEADLINE, stop)?
            .bytes;
        let data = decrypt(bytes, segment.key.as_ref().zip(key.as_ref()), true)
            .map_err(|e| format!("segment {}: {e}", segment.seq))?;
        Ok(Stored {
            init,
            data: Arc::new(data),
        })
    }
}

/// The playlist to read again now, if any: a live one being read, after its target duration, or half of it while a
/// reader waits past its end.
fn reload_due(state: &State) -> Option<(usize, String)> {
    if !state.live {
        return None;
    }
    let mut read: Vec<Option<usize>> = vec![None];
    read.extend(state.needs.values().filter_map(|n| n.playlist.map(Some)));
    read.into_iter().find_map(|wanted| {
        let p = wanted.unwrap_or(state.wanted);
        let target = state.playlist(p).map_or(DEFAULT_TARGET, |pl| pl.target);
        let past_end = state.range(p).is_some_and(|(_, last)| {
            state
                .needs
                .values()
                .any(|n| n.playlist == wanted && n.seq > last)
        });
        let wait = if past_end { target / 2 } else { target };
        let due = state
            .loaded
            .get(p)
            .copied()
            .flatten()
            .is_none_or(|at| at.elapsed() >= wait.max(Duration::from_millis(500)));
        due.then(|| (p, state.urls.get(p).cloned().unwrap_or_default()))
    })
}

/// The fetcher: reads live playlists again as the stream goes on, and fetches the segments the readers will need,
/// timing each variant download for the quality choice.
#[allow(clippy::needless_pass_by_value, reason = "the thread owns its client")]
fn fetch(http: Http, shared: &Shared) {
    let stop = &shared.stop;
    let mut tries: HashMap<(usize, u64), u32> = HashMap::new();
    let mut kept = Kept::default();
    while !stop.load(Ordering::Acquire) {
        let reload = reload_due(&lock(&shared.state));
        if let Some((p, url)) = reload {
            let read = http
                .get(&url, PLAYLIST_MAX, false, REQUEST_DEADLINE, stop)
                .and_then(|b| {
                    parse_media(&b.url, &String::from_utf8_lossy(&b.bytes))
                        .map_err(|why| format!("{why:?}"))
                });
            let mut state = lock(&shared.state);
            if let Some(at) = state.loaded.get_mut(p) {
                *at = Some(Instant::now());
            }
            match read {
                Ok(playlist) if !playlist.segments.is_empty() => {
                    if p == state.wanted {
                        state.live = !playlist.ended;
                    }
                    if let Some(old) = state.playlists.get_mut(p) {
                        *old = playlist;
                    }
                }
                Ok(_) => {}
                Err(e) => tracing::debug!("HLS playlist reload failed: {e}"),
            }
            shared.changed.notify_all();
            continue;
        }
        let job = lock(&shared.state).next_job();
        let Some((playlist, segment)) = job else {
            let state = lock(&shared.state);
            drop(shared.wait(state));
            continue;
        };
        let started = Instant::now();
        let got = kept.segment(&http, &segment, stop);
        let took = started.elapsed();
        if stop.load(Ordering::Acquire) {
            break;
        }
        let mut state = lock(&shared.state);
        match got {
            Ok(stored) => {
                tries.remove(&(playlist, segment.seq));
                if playlist < state.variants {
                    if state.downloads.len() >= MAX_DOWNLOADS {
                        state.downloads.remove(0);
                    }
                    state.downloads.push((stored.data.len(), took));
                }
                state.store.insert((playlist, segment.seq), stored);
            }
            Err(e) => {
                let tried = tries.entry((playlist, segment.seq)).or_insert(0);
                *tried += 1;
                tracing::debug!("HLS segment {} failed ({tried}): {e}", segment.seq);
                if *tried >= TRIES {
                    if state.live {
                        // A live stream goes on without it.
                        let skipped = Stored {
                            init: None,
                            data: Arc::new(Vec::new()),
                        };
                        state.store.insert((playlist, segment.seq), skipped);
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

/// Where a reader's stream goes when its pipe ends it: on at another playlist's segment, or the stream's end.
type Next = Arc<Mutex<Option<(usize, u64)>>>;

/// The bytes one FFmpeg demuxer reads: the segments of one playlist, one after another, after the init segment
/// they're given (fMP4). It ends (EOF) at a segment boundary where the reader changes variant or the init segment
/// changes, saying where to go on in `next`.
struct Pipe {
    shared: Arc<Shared>,
    id: u64,
    playlist: usize,
    /// A video reader waits for its variant; a follower takes whichever variant is stored.
    video: bool,
    /// It reads a sound rendition's playlist.
    rendition: bool,
    seq: u64,
    started: bool,
    init: Option<Arc<Vec<u8>>>,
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
    Use(Stored),
    Switch(usize),
    End,
}

impl Pipe {
    fn step(&self, state: &State, seq: u64) -> Option<Step> {
        if self.rendition {
            let p = self.playlist;
            if !state.live && state.range(p).is_some_and(|(_, last)| seq > last) {
                return Some(Step::End);
            }
            return state.store.get(&(p, seq)).cloned().map(Step::Use);
        }
        let w = state.wanted;
        let range = state.range(w).or_else(|| state.range(self.playlist));
        if !state.live && range.is_some_and(|(_, last)| seq > last) {
            return Some(Step::End);
        }
        if self.video {
            if self.started && w != self.playlist && state.stored(w, seq) {
                return Some(Step::Switch(w));
            }
            if let Some(stored) = state.store.get(&(self.playlist, seq)) {
                return Some(Step::Use(stored.clone()));
            }
            if self.started && w != self.playlist {
                return Some(Step::Switch(w));
            }
            return None;
        }
        if let Some(stored) = state.store.get(&(self.playlist, seq)) {
            return Some(Step::Use(stored.clone()));
        }
        if self.started {
            if let Some(v) = state.stored_any(seq) {
                return Some(Step::Switch(v));
            }
            if self.playlist != w {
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
                let read = if self.rendition {
                    self.playlist
                } else {
                    state.wanted
                };
                let first = state.range(read).map(|(first, _)| first);
                let gone = if self.rendition {
                    !state.stored(read, seq)
                } else {
                    state.stored_any(seq).is_none()
                };
                if state.live && first.is_some_and(|f| seq < f) && gone {
                    seq = first.unwrap_or(seq);
                }
                state.needs.insert(
                    self.id,
                    Need {
                        playlist: self.rendition.then_some(self.playlist),
                        seq,
                        any: !self.video && !self.rendition,
                    },
                );
                if let Some(step) = self.step(&state, seq) {
                    break step;
                }
                self.shared.changed.notify_all();
                state = self.shared.wait(state);
            };
            match step {
                Step::Use(stored) => {
                    let same_init = match (&self.init, &stored.init) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        _ => false,
                    };
                    if self.started && !same_init {
                        // A new init segment: a new stream for FFmpeg to open.
                        *lock(&self.next) = Some((self.playlist, seq));
                        return Ok(0);
                    }
                    self.data = match (&stored.init, self.started) {
                        (Some(init), false) => Arc::new([init.as_slice(), &stored.data].concat()),
                        _ => stored.data,
                    };
                    self.init = stored.init;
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

/// A reader's FFmpeg demuxer on one playlist.
struct Ts {
    stream: TsStream,
    playlist: usize,
    offsets: Arc<Mutex<Vec<(u64, u64)>>>,
    next: Next,
    /// FFmpeg's stream index → the session's.
    map: Vec<Option<usize>>,
}

/// What a reader's part reads with: the session, and the reader's flags.
struct Ctx<'a> {
    session: &'a Session,
    /// The variant whose video the reader shows, if it does.
    video: Option<usize>,
    stop: &'a Arc<AtomicBool>,
    cancel: &'a Arc<AtomicBool>,
}

impl Ctx<'_> {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
            || self.cancel.load(Ordering::Acquire)
            || self.session.shared.stop.load(Ordering::Acquire)
    }
}

/// One FFmpeg demuxer's worth of a reader: on the variants (video and what they carry), or on a sound rendition.
struct Part {
    id: u64,
    /// The rendition's playlist, or `None` for the variants.
    rendition: Option<usize>,
    ts: Option<Ts>,
    /// Where to open next: a seek's target, else a segment.
    seek_to: Option<i64>,
    at: Option<(usize, u64)>,
    /// After a follower changed variant: each stream's last time (µs), so the new variant's repeat of it is dropped.
    dedupe: HashMap<usize, i64>,
    last: HashMap<usize, i64>,
    /// The next packet and its time (µs), read ahead to put two parts in time order.
    pending: Option<(Packet, Option<i64>)>,
    ended: bool,
    /// The reader reads it (see [`Reader::wants`]).
    wanted: bool,
}

impl Part {
    fn new(id: u64, rendition: Option<usize>) -> Self {
        Self {
            id,
            rendition,
            ts: None,
            seek_to: None,
            at: None,
            dedupe: HashMap::new(),
            last: HashMap::new(),
            pending: None,
            ended: false,
            wanted: false,
        }
    }

    /// Reads on from `position` (µs), or from the start.
    fn restart(&mut self, position: Option<i64>) {
        self.ts = None;
        self.seek_to = position;
        self.at = None;
        self.dedupe.clear();
        self.last.clear();
        self.pending = None;
        self.ended = false;
    }

    /// Stops reading: its demuxer closed, and the fetcher no longer fetches for it.
    fn close(&mut self, shared: &Shared, position: Option<i64>) {
        self.restart(position);
        lock(&shared.state).needs.remove(&self.id);
        shared.changed.notify_all();
    }

    fn open_ts(&mut self, ctx: &Ctx, playlist: usize, seq: u64) -> Result<(), MediaError> {
        let session = ctx.session;
        let offsets = Arc::new(Mutex::new(Vec::new()));
        let next: Next = Arc::new(Mutex::new(None));
        let pipe = Pipe {
            shared: Arc::clone(&session.shared),
            id: self.id,
            playlist,
            video: ctx.video.is_some() && self.rendition.is_none(),
            rendition: self.rendition.is_some(),
            seq,
            started: false,
            init: None,
            data: Arc::new(Vec::new()),
            pos: 0,
            offset: 0,
            offsets: Arc::clone(&offsets),
            next: Arc::clone(&next),
            stop: Arc::clone(ctx.stop),
            cancel: Arc::clone(ctx.cancel),
        };
        let stream = TsStream::open(pipe, Arc::clone(ctx.stop))?;
        let n = session.variants;
        let map = if self.rendition.is_some() {
            let sound = session.rendition_stream(playlist);
            let mut first = true;
            stream
                .info()
                .streams
                .iter()
                .map(|s| {
                    (s.kind == StreamKind::Audio && std::mem::take(&mut first)).then_some(sound)
                })
                .collect()
        } else {
            let mut others = n..session.renditions_from;
            stream
                .info()
                .streams
                .iter()
                .map(|s| {
                    if s.kind == StreamKind::Video {
                        Some(playlist)
                    } else {
                        others.next()
                    }
                })
                .collect()
        };
        self.ts = Some(Ts {
            stream,
            playlist,
            offsets,
            next,
            map,
        });
        Ok(())
    }

    /// Opens where the part goes next: a seek's target, a segment, or its playlist's start.
    fn open_next(&mut self, ctx: &Ctx) -> Result<(), MediaError> {
        let (playlist, seq) = {
            let state = lock(&ctx.session.shared.state);
            let timeline = self.rendition.unwrap_or(0);
            let seq = match (self.seek_to.take(), self.at) {
                (Some(position), _) => state.seq_at(timeline, position),
                (None, Some((_, seq))) => seq,
                (None, None) => {
                    let p = state.playlist_of(timeline);
                    state.start.get(p).copied().unwrap_or(0)
                }
            };
            let playlist = match (self.rendition, ctx.video, self.at) {
                (Some(p), _, _) | (None, Some(p), _) => p,
                (None, None, Some((v, s))) if s == seq => v,
                (None, None, _) => state.stored_any(seq).unwrap_or(state.wanted),
            };
            (playlist, seq)
        };
        self.at = Some((playlist, seq));
        self.open_ts(ctx, playlist, seq)
    }

    fn segment_of(ts: &Ts, position: i64) -> Option<u64> {
        let position = u64::try_from(position).ok()?;
        lock(&ts.offsets)
            .iter()
            .rev()
            .find(|(offset, _)| *offset <= position)
            .map(|(_, seq)| *seq)
    }

    /// The next packet (in the session's streams) and its time, or `None` at the end.
    fn next(&mut self, ctx: &Ctx) -> Result<Option<(Packet, Option<i64>)>, MediaError> {
        if let Some(pending) = self.pending.take() {
            return Ok(Some(pending));
        }
        loop {
            if ctx.stopped() {
                return Ok(None);
            }
            if self.ts.is_none() {
                self.open_next(ctx)?;
            }
            let Some(ts) = self.ts.as_mut() else {
                return Ok(None);
            };
            let (mut packet, position) = match ts.stream.read() {
                Ok(Some(read)) => read,
                Ok(None) => {
                    let next = lock(&ts.next).take();
                    let Some((playlist, seq)) = next else {
                        return Ok(None);
                    };
                    let follower = ctx.video.is_none() && self.rendition.is_none();
                    let discontinuity = {
                        let state = lock(&ctx.session.shared.state);
                        state
                            .segment(playlist, seq)
                            .is_some_and(|s| s.discontinuity)
                    };
                    // The new variant's first segment repeats none of the old one's packets on an aligned stream,
                    // but a packet straddling the boundary is dropped rather than played twice.
                    self.dedupe = if follower && !discontinuity {
                        self.last.clone()
                    } else {
                        HashMap::new()
                    };
                    self.at = Some((playlist, seq));
                    self.ts = None;
                    self.open_ts(ctx, playlist, seq)?;
                    continue;
                }
                Err(_) if ctx.stopped() => return Ok(None),
                Err(e) => return Err(e),
            };
            let Some(stream) = ts.map.get(packet.stream).copied().flatten() else {
                continue;
            };
            let base = ctx
                .session
                .info
                .streams
                .get(stream)
                .map_or((1, 90_000), |s| s.time_base);
            let at = packet.dts.or(packet.pts).and_then(|t| to_micros(t, base));
            if let (Some(at), Some(seq)) = (at, Self::segment_of(ts, position)) {
                self.at = Some((ts.playlist, seq));
                let mut state = lock(&ctx.session.shared.state);
                let timeline = state.timeline(ts.playlist);
                state.starts.entry((timeline, seq)).or_insert(at);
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
            // A packet without a time (an AAC frame after a PES's first) stays where its stream is, in time order.
            let at = at.or_else(|| self.last.get(&stream).copied());
            return Ok(Some((packet, at)));
        }
    }

    /// Reads the next packet ahead, if it's wanted and hasn't one.
    fn fill(&mut self, ctx: &Ctx) -> Result<(), MediaError> {
        if self.wanted && self.pending.is_none() && !self.ended {
            match self.next(ctx)? {
                Some(read) => self.pending = Some(read),
                None => self.ended = true,
            }
        }
        Ok(())
    }
}

/// One of the player's demuxers on a session.
pub(crate) struct Reader {
    session: Arc<Session>,
    active: Option<Vec<usize>>,
    /// The variants' part, then one part per sound rendition (in playlist order), each read while it's wanted.
    parts: Vec<Part>,
    /// The time (µs) of the last packet given, where a part that starts reading begins.
    position: Option<i64>,
    stop: Arc<AtomicBool>,
    /// Its open's cancel flag: set, a read waiting for a segment ends at once (this reader only).
    cancel: Arc<AtomicBool>,
}

impl Reader {
    fn new(session: Arc<Session>, cancel: Arc<AtomicBool>) -> Self {
        let renditions = session.info.streams.len() - session.renditions_from;
        let id = {
            let mut state = lock(&session.shared.state);
            let id = state.next_reader;
            state.next_reader += 1 + renditions as u64;
            id
        };
        let parts = std::iter::once(Part::new(id, None))
            .chain(
                (0..renditions).map(|i| Part::new(id + 1 + i as u64, Some(session.variants + i))),
            )
            .collect();
        let mut reader = Self {
            session,
            active: None,
            parts,
            position: None,
            stop: Arc::new(AtomicBool::new(false)),
            cancel,
        };
        reader.choose_parts();
        reader
    }

    /// The variant whose video this reader shows: the first variant video it asked for.
    fn video_variant(&self) -> Option<usize> {
        self.active
            .as_ref()?
            .iter()
            .copied()
            .find(|&s| s < self.session.variants)
    }

    /// Whether a part is read: the variants' for any of their streams, a rendition's for its sound (everything asked
    /// for: all of them, as FFmpeg's HLS gives a recording).
    fn wants(&self, part: &Part) -> bool {
        let session = &self.session;
        match (&self.active, part.rendition) {
            (None, _) => true,
            (Some(a), None) => a.iter().any(|&s| s < session.renditions_from),
            (Some(a), Some(p)) => a.contains(&session.rendition_stream(p)),
        }
    }

    /// Starts the parts now wanted where the reader is, and stops the others.
    fn choose_parts(&mut self) {
        let wanted: Vec<bool> = self.parts.iter().map(|p| self.wants(p)).collect();
        let shared = &self.session.shared;
        for (part, wanted) in self.parts.iter_mut().zip(wanted) {
            if wanted && !part.wanted {
                part.restart(self.position);
            } else if !wanted && part.wanted {
                part.close(shared, self.position);
            }
            part.wanted = wanted;
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let mut state = lock(&self.session.shared.state);
        for part in &self.parts {
            state.needs.remove(&part.id);
        }
        self.session.shared.changed.notify_all();
    }
}

impl Demuxer for Reader {
    fn info(&self) -> &ContainerInfo {
        &self.session.info
    }

    fn read(&mut self) -> Result<Option<Packet>, MediaError> {
        let ctx = Ctx {
            session: &self.session,
            video: self.video_variant(),
            stop: &self.stop,
            cancel: &self.cancel,
        };
        loop {
            if self.cancel.load(Ordering::Acquire)
                || self.session.shared.stop.load(Ordering::Acquire)
            {
                return Ok(None);
            }
            for part in &mut self.parts {
                part.fill(&ctx)?;
            }
            // The earliest of the parts' next packets (a packet without a time goes first).
            let Some(part) = self
                .parts
                .iter_mut()
                .filter(|p| p.pending.is_some())
                .min_by_key(|p| {
                    p.pending
                        .as_ref()
                        .and_then(|(_, at)| *at)
                        .unwrap_or(i64::MIN)
                })
            else {
                return Ok(None);
            };
            let Some((packet, at)) = part.pending.take() else {
                continue;
            };
            if self
                .active
                .as_ref()
                .is_none_or(|a| a.contains(&packet.stream))
            {
                if at.is_some() {
                    self.position = at;
                }
                return Ok(Some(packet));
            }
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        let at = Some(micros(position));
        for part in &mut self.parts {
            part.restart(at);
        }
        self.position = at;
        Ok(())
    }

    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError> {
        self.active = Some(streams.to_vec());
        // Another language starts where the reader is.
        self.choose_parts();
        if let Some(v) = self.video_variant() {
            let shared = &self.session.shared;
            let mut state = lock(&shared.state);
            if state.wanted != v {
                state.wanted = v;
                // The new variant's playlist is read again before its segments are fetched (a live one moved on).
                if state.live {
                    if let Some(at) = state.loaded.get_mut(v) {
                        *at = None;
                    }
                }
                shared.changed.notify_all();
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
        let m = parse_master("https://tv.example/live/master.m3u8?t=1", MASTER).expect("supported");
        assert!(
            m.audio.is_empty(),
            "closed captions aren't a rendition to fetch"
        );
        let v = m.variants;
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
        for rendition in [
            "#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID=\"s\",NAME=\"en\",URI=\"s.m3u8\"",
            "#EXT-X-MEDIA:TYPE=VIDEO,GROUP-ID=\"v\",NAME=\"angle\",URI=\"v.m3u8\"",
        ] {
            assert_eq!(
                parse_master(url, &format!("{MASTER}{rendition}\n")),
                Err(Unsupported::SeparateRendition),
                "{rendition}"
            );
        }
        let two_groups = format!(
            "{MASTER}#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",NAME=\"en\",URI=\"en.m3u8\"\n\
             #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"b\",NAME=\"en\",URI=\"en2.m3u8\"\n"
        );
        assert_eq!(
            parse_master(url, &two_groups),
            Err(Unsupported::SeparateRendition),
            "sound renditions in two groups"
        );
        let local = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nfile:///etc/passwd\n\
                     #EXT-X-STREAM-INF:BANDWIDTH=2\nb.m3u8\n";
        assert_eq!(parse_master(url, local), Err(Unsupported::NotWeb));
        for (tag, why) in [
            (
                "#EXT-X-KEY:METHOD=SAMPLE-AES,URI=\"k\"",
                Unsupported::Encrypted,
            ),
            (
                "#EXT-X-KEY:METHOD=AES-128,URI=\"skd://k\",KEYFORMAT=\"com.apple.streamingkeydelivery\"",
                Unsupported::Encrypted,
            ),
            ("#EXT-X-KEY:METHOD=AES-128", Unsupported::Encrypted),
            ("#EXT-X-KEY:METHOD=AES-128,URI=\"k\",IV=0x12", Unsupported::Encrypted),
            ("#EXT-X-KEY:METHOD=AES-128,URI=\"file:///k\"", Unsupported::NotWeb),
            (
                "#EXT-X-KEY:METHOD=AES-128,URI=\"k\"\n#EXT-X-MAP:URI=\"init.mp4\"",
                Unsupported::Encrypted,
            ),
            ("#EXT-X-MAP:URI=\"file:///init.mp4\"", Unsupported::NotWeb),
            ("#EXT-X-MAP:URI=\"i.mp4\",BYTERANGE=\"720@0\"", Unsupported::ByteRange),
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

    #[test]
    fn fmp4_and_aes_128_segments_carry_their_init_segment_and_key() {
        let body = "#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:7\n#EXT-X-MAP:URI=\"init.mp4\"\n\
#EXTINF:2,\na.m4s\n#EXT-X-DISCONTINUITY\n#EXT-X-MAP:URI=\"ad/init.mp4\"\n#EXTINF:2,\nad/b.m4s\n";
        let p = parse_media("https://h/v/index.m3u8", body).expect("fMP4 is played");
        let inits: Vec<_> = p.segments.iter().map(|s| s.init.as_deref()).collect();
        assert_eq!(
            inits,
            [
                Some("https://h/v/init.mp4"),
                Some("https://h/v/ad/init.mp4")
            ]
        );
        assert!(p.segments.iter().all(|s| s.key.is_none()));
        let body = "#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:258\n\
#EXT-X-KEY:METHOD=AES-128,URI=\"https://keys.example/k1\"\n#EXTINF:2,\na.ts\n\
#EXT-X-KEY:METHOD=AES-128,URI=\"k2\",IV=0x000102030405060708090A0B0C0D0E0F\n#EXTINF:2,\nb.ts\n\
#EXT-X-KEY:METHOD=NONE\n#EXTINF:2,\nc.ts\n";
        let p = parse_media("https://h/v/index.m3u8", body).expect("AES-128 is played");
        let keys: Vec<_> = p.segments.iter().map(|s| s.key.clone()).collect();
        let mut seq_iv = [0u8; 16];
        seq_iv[14..].copy_from_slice(&[1, 2]);
        assert_eq!(
            keys,
            [
                Some(Key {
                    uri: "https://keys.example/k1".into(),
                    iv: seq_iv,
                }),
                Some(Key {
                    uri: "https://h/v/k2".into(),
                    iv: std::array::from_fn(|i| i as u8),
                }),
                None,
            ],
            "no IV: the sequence number (258 = 0x0102)"
        );
    }

    #[test]
    fn sound_renditions_of_one_group_are_listed_with_their_languages() {
        let body = format!(
            "{MASTER}#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"English\",LANGUAGE=\"en\",DEFAULT=YES,URI=\"en.m3u8\"\n\
             #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"Français\",LANGUAGE=\"fr\",URI=\"fr/a.m3u8\"\n\
             #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"muxed\",LANGUAGE=\"de\"\n"
        );
        let m = parse_master("https://tv.example/m.m3u8", &body).expect("supported");
        assert_eq!(m.variants.len(), 2);
        assert_eq!(
            m.audio,
            [
                Rendition {
                    uri: "https://tv.example/en.m3u8".into(),
                    name: Some("English".into()),
                    language: Some("en".into()),
                    default: true,
                },
                Rendition {
                    uri: "https://tv.example/fr/a.m3u8".into(),
                    name: Some("Français".into()),
                    language: Some("fr".into()),
                    default: false,
                },
            ],
            "one without a URI is in the variants"
        );
        let many: String = (0..100)
            .map(|i| {
                format!("#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"{i}\",URI=\"{i}.m3u8\"\n")
            })
            .collect();
        let m = parse_master("https://tv.example/m.m3u8", &format!("{MASTER}{many}"))
            .expect("supported");
        assert_eq!(m.audio.len(), MAX_RENDITIONS, "a hundred aren't all probed");
    }

    /// FFmpeg's AES against a known answer (NIST SP 800-38A F.2.2, CBC-AES128 decrypt), then PKCS#7 padding.
    #[test]
    fn aes_128_decrypts_known_blocks_and_refuses_a_wrong_key() {
        let hex = |s: &str| -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        };
        let key: [u8; 16] = hex("2b7e151628aed2a6abf7158809cf4f3c").try_into().unwrap();
        let iv: [u8; 16] = hex("000102030405060708090a0b0c0d0e0f").try_into().unwrap();
        let mut data = hex("7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b2");
        crate::ffmpeg_media::aes_128_cbc_decrypt(&key, &iv, &mut data, false).expect("decrypt");
        assert_eq!(
            data,
            hex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51")
        );
        // A prefix (a probe) decrypts up to its last whole block.
        let mut prefix = hex("7649abac8119b246cee98e9b12e9197d50");
        crate::ffmpeg_media::aes_128_cbc_decrypt(&key, &iv, &mut prefix, false).expect("decrypt");
        assert_eq!(prefix, hex("6bc1bee22e409f96e93d7e117393172a"));
        // The whole of a segment: its padding must be right, which a wrong key makes it not (or odd lengths).
        let mut wrong = hex("7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b2");
        let other = [7u8; 16];
        assert!(crate::ffmpeg_media::aes_128_cbc_decrypt(&other, &iv, &mut wrong, true).is_err());
        for len in [0, 15, 17] {
            let mut odd = vec![0u8; len];
            assert!(
                crate::ffmpeg_media::aes_128_cbc_decrypt(&key, &iv, &mut odd, true).is_err(),
                "{len} bytes"
            );
        }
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
            "#EXT-X-KEY:METHOD=AES-128,URI=\"k\",IV=0x",
            "#EXT-X-MAP:URI=\"",
            "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"a\",URI=\"",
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
            if let Ok(m) = parse_master("https://h/m.m3u8", &body) {
                let v = m.variants;
                assert!(v.len() >= 2 && v.iter().all(|v| v.uri.as_deref().is_some_and(is_web)));
                assert!(m.audio.len() <= MAX_RENDITIONS && m.audio.iter().all(|r| is_web(&r.uri)));
            }
        }
    }
}
