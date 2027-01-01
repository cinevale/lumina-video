use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::abr::{AbrController, AbrDecision};
use crate::audio::AudioSamples;
use crate::audio_policy::{self, AudioCodec, Playability, SinkCaps, TrackDesc};
use crate::decode_path::{DecodePathInfo, DecodePathReason, StreamParams};
use crate::media_backend::{
    ticks_to_duration, AudioDecode, AudioDecoderProvider, AudioOutput, ContainerInfo,
    DecoderOptions, Deinterlace, Demuxer, MediaError, MediaProviders, Packet, RawVideoDecoder,
    RawVideoSpec, Receive, StreamInfo, StreamKind, SubtitleDecode, VideoDecode,
};
use crate::media_info::{
    normalize_language, strip_markup, subtitle_flags_from_title, validate_speed, AudioTrack,
    Chapter, EmbeddedCue, MediaInfoHandle, SubtitleKind, SubtitleTrackInfo, Variant,
};
use crate::video::{HwAccelType, VideoDecoderBackend, VideoError, VideoFrame, VideoMetadata};

pub fn open_raw_decoder(
    providers: &MediaProviders,
    spec: &RawVideoSpec,
    hardware_disabled: bool,
) -> Result<(RawVideoDecoder, DecodePathInfo), MediaError> {
    let mut reason = if hardware_disabled {
        DecodePathReason::HardwareDisabledByHost
    } else if providers.hardware_video.is_empty() {
        DecodePathReason::CapabilityQuery("no hardware decoder on this platform".into())
    } else {
        DecodePathReason::CapabilityQuery("no hardware decoder supports this stream".into())
    };
    if !hardware_disabled {
        for hw in &providers.hardware_video {
            match hw.supports_raw(spec.codec) {
                Ok(()) => match hw.open_raw(spec) {
                    Ok(raw) => return Ok((raw, DecodePathInfo::hardware(hw.name()))),
                    Err(e) => {
                        tracing::warn!("{} failed to open: {e}", hw.name());
                        reason = DecodePathReason::HardwareOpenFailed(e.to_string());
                    }
                },
                Err(why) => reason = DecodePathReason::CapabilityQuery(why),
            }
        }
    }
    providers
        .software_video
        .supports_raw(spec.codec)
        .map_err(MediaError::Unsupported)?;
    let raw = providers.software_video.open_raw(spec)?;
    Ok((raw, DecodePathInfo::software(reason)))
}

fn video_error(e: MediaError) -> VideoError {
    match e {
        MediaError::Open(s) => VideoError::OpenFailed(s),
        MediaError::Unsupported(s) => VideoError::UnsupportedFormat(s),
        MediaError::Decode(s) => VideoError::DecodeFailed(s),
        MediaError::Seek(s) => VideoError::SeekFailed(s),
    }
}

pub fn stream_params(stream: &StreamInfo) -> StreamParams {
    StreamParams {
        codec: stream.codec.clone(),
        profile: stream.profile.clone(),
        bit_depth: stream.bit_depth.unwrap_or(8),
        width: stream.width,
        height: stream.height,
    }
}

/// The program whose sound is listed: an adaptive stream's lowest variant (each variant repeats the sound); for a
/// recording of several channels, the one holding the video playing (`video`, the stream asked for, else the best).
fn reference_program(info: &ContainerInfo, video: Option<usize>) -> Option<usize> {
    if let Some(lowest) = info
        .programs
        .iter()
        .filter(|p| p.bit_rate > 0)
        .min_by_key(|p| p.bit_rate)
    {
        return Some(lowest.index);
    }
    let playing = chosen_video_stream(info, video).map(|s| s.index);
    info.programs
        .iter()
        .find(|p| playing.is_some_and(|v| p.streams.contains(&v)))
        .or_else(|| info.programs.first())
        .map(|p| p.index)
}

/// The sound streams listed as tracks, with `video` the video stream asked for (see [`reference_program`]).
pub fn audio_track_indices(info: &ContainerInfo, video: Option<usize>) -> Vec<usize> {
    let reference = reference_program(info, video);
    let in_reference = |index: usize| {
        reference.is_some_and(|r| {
            info.programs
                .iter()
                .any(|p| p.index == r && p.streams.contains(&index))
        })
    };
    let in_other_program = |index: usize| {
        info.programs
            .iter()
            .any(|p| Some(p.index) != reference && p.streams.contains(&index))
    };
    info.streams_of(StreamKind::Audio)
        .map(|s| s.index)
        .filter(|&i| in_reference(i) || !in_other_program(i))
        .collect()
}

pub fn initial_audio_stream(info: &ContainerInfo, video: Option<usize>) -> Option<&StreamInfo> {
    let tracks = audio_track_indices(info, video);
    let streams: Vec<&StreamInfo> = tracks.iter().filter_map(|&i| info.streams.get(i)).collect();
    streams
        .iter()
        .find(|s| s.default)
        .or_else(|| streams.first())
        .copied()
}

const SINK_CHANNELS: u32 = 2;

fn sink_caps() -> SinkCaps {
    SinkCaps::pcm(SINK_CHANNELS)
}

fn audio_candidates(info: &ContainerInfo, video: Option<usize>) -> Vec<&StreamInfo> {
    audio_track_indices(info, video)
        .into_iter()
        .filter_map(|i| info.streams.get(i))
        .collect()
}

fn track_descs(candidates: &[&StreamInfo]) -> Vec<TrackDesc> {
    candidates
        .iter()
        .enumerate()
        .map(|(i, s)| TrackDesc {
            index: i as u32,
            codec: AudioCodec::classify(&s.codec),
            channels: if s.channels > 0 { s.channels } else { 2 },
            language: s.language.as_deref().and_then(normalize_language),
            default: s.default,
        })
        .collect()
}

fn decoder_query<'a>(
    candidates: &'a [&'a StreamInfo],
    provider: &'a dyn AudioDecoderProvider,
) -> impl Fn(&TrackDesc) -> bool + 'a {
    move |track| {
        candidates
            .get(track.index as usize)
            .is_some_and(|s| provider.supports(s).is_ok())
    }
}

pub fn preferred_audio_stream(
    info: &ContainerInfo,
    provider: &dyn AudioDecoderProvider,
    video: Option<usize>,
) -> Option<usize> {
    let candidates = audio_candidates(info, video);
    let descs = track_descs(&candidates);
    let has_decoder = decoder_query(&candidates, provider);
    let pick = audio_policy::choose_track(&descs, &sink_caps(), None, &has_decoder);
    pick.and_then(|i| candidates.get(i as usize))
        .map(|s| s.index)
        .or_else(|| initial_audio_stream(info, video).map(|s| s.index))
        .or_else(|| info.best(StreamKind::Audio).map(|s| s.index))
}

/// The video stream to play: the one asked for when it's a video stream in `info`, else the best.
pub fn chosen_video_stream(info: &ContainerInfo, asked: Option<usize>) -> Option<&StreamInfo> {
    asked
        .and_then(|i| {
            info.streams
                .iter()
                .find(|s| s.index == i && s.kind == StreamKind::Video)
        })
        .or_else(|| info.best(StreamKind::Video))
}

pub fn tracks_from_info(
    info: &ContainerInfo,
    media: &MediaInfoHandle,
    audio_provider: &dyn AudioDecoderProvider,
    video: Option<usize>,
) {
    let candidates = audio_candidates(info, video);
    let descs = track_descs(&candidates);
    let sink = sink_caps();
    let has_decoder = decoder_query(&candidates, audio_provider);
    let audio: Vec<AudioTrack> = candidates
        .iter()
        .zip(&descs)
        .map(|(s, d)| AudioTrack {
            index: d.index,
            id: s.index.to_string(),
            language: s.language.as_deref().and_then(normalize_language),
            title: s.title.clone(),
            codec: Some(s.codec.clone()),
            channels: (s.channels > 0).then_some(s.channels),
            sample_rate: (s.sample_rate > 0).then_some(s.sample_rate),
            bitrate: (s.bit_rate > 0).then_some(s.bit_rate as u32),
            default: s.default,
            unavailable: match audio_policy::playability(d, &sink, &has_decoder) {
                Playability::Unavailable(why) => Some(why),
                Playability::Playable { .. } => None,
            },
        })
        .collect();
    let subs: Vec<SubtitleTrackInfo> = info
        .streams_of(StreamKind::Subtitle)
        .enumerate()
        .map(|(i, s)| {
            let (forced, sdh) = subtitle_flags_from_title(s.title.as_deref().unwrap_or(""));
            SubtitleTrackInfo {
                index: i as u32,
                id: s.index.to_string(),
                language: s.language.as_deref().and_then(normalize_language),
                title: s.title.clone(),
                codec: Some(s.codec.clone()),
                kind: if s.bitmap_subtitle {
                    SubtitleKind::Bitmap
                } else {
                    SubtitleKind::Text
                },
                forced: forced || s.forced,
                sdh: sdh || s.hearing_impaired,
                default: s.default,
            }
        })
        .collect();
    let chapters: Vec<Chapter> = info
        .chapters
        .iter()
        .map(|c| Chapter {
            start: c.start,
            end: c.end,
            title: c.title.clone(),
        })
        .collect();
    let selected = audio_policy::choose_track(&descs, &sink, None, &has_decoder)
        .or_else(|| audio.iter().find(|t| t.default).map(|t| t.index))
        .or_else(|| audio.first().map(|t| t.index));
    media.update(|m| {
        m.audio_tracks = audio;
        m.subtitle_tracks = subs;
        m.chapters = chapters;
        m.selected_audio = selected;
        m.selected_subtitle = None;
    });
}

#[derive(Debug, Clone, PartialEq)]
pub struct VariantMap {
    pub variants: Vec<Variant>,
    pub program_of: Vec<usize>,
}

pub fn variant_map(info: &ContainerInfo) -> VariantMap {
    variant_map_with(info, &[])
}

/// The variants of `info`'s programs, best first, each mapped back to its program; a size FFmpeg doesn't know yet
/// (a variant it hasn't decoded) is taken from `declared`, the master playlist's variants, matched by bandwidth.
pub fn variant_map_with(info: &ContainerInfo, declared: &[Variant]) -> VariantMap {
    let declared_size = |bitrate: u64| {
        declared
            .iter()
            .find(|d| d.bitrate == bitrate)
            .map(|d| (d.width, d.height))
    };
    let found: Vec<Variant> = info
        .programs
        .iter()
        .filter(|p| p.bit_rate > 0 && program_video_stream(info, p.index).is_some())
        .map(|p| {
            let (width, height) = match (p.width, p.height) {
                (Some(w), Some(h)) => (Some(w), Some(h)),
                _ => declared_size(p.bit_rate).unwrap_or((p.width, p.height)),
            };
            Variant {
                index: 0,
                bitrate: p.bit_rate,
                width,
                height,
                codecs: None,
                uri: Some(p.index.to_string()),
            }
        })
        .collect();
    let variants = crate::media_info::finish_variants(found);
    let program_of = variants
        .iter()
        .map(|v| {
            v.uri
                .as_deref()
                .and_then(|u| u.parse().ok())
                .unwrap_or_default()
        })
        .collect();
    let variants = variants
        .into_iter()
        .map(|mut v| {
            v.uri = None;
            v
        })
        .collect();
    VariantMap {
        variants,
        program_of,
    }
}

fn program_video_stream(info: &ContainerInfo, program: usize) -> Option<usize> {
    info.programs
        .get(program)?
        .streams
        .iter()
        .copied()
        .find(|&i| {
            info.streams
                .get(i)
                .is_some_and(|s| s.kind == StreamKind::Video)
        })
}

struct Adaptive {
    map: VariantMap,
    abr: AbrController,
    pinned: Option<usize>,
    active: usize,
}

pub struct MediaVideoDecoder {
    cancel: Arc<AtomicBool>,
    providers: Arc<MediaProviders>,
    demuxer: Box<dyn Demuxer>,
    info: ContainerInfo,
    video: StreamInfo,
    decoder: Box<dyn VideoDecode>,
    metadata: VideoMetadata,
    media: MediaInfoHandle,
    subtitle: Option<(usize, Box<dyn SubtitleDecode>)>,
    subtitle_streams: Vec<usize>,
    origin: Duration,
    discard_until: Option<Duration>,
    last_pts: Option<Duration>,
    last_side: crate::colour::FrameColour,
    hdr10_plus_by_pts: BTreeMap<Duration, crate::colour::Hdr10Plus>,
    eof_sent: bool,
    eof: bool,
    hardware_disabled: bool,
    software_fallback: bool,
    path: DecodePathInfo,
    path_handle: crate::decode_path::DecodePathHandle,
    hardware_errors: u32,
    hardware_silent_packets: u32,
    key_seen: bool,
    packets_since_key: u32,
    key_interval_packets: u32,
    adaptive: Option<Adaptive>,
    /// A variant change waiting for the new variant's first packet, and that packet once it came (the old decoder
    /// is drained first): on a demuxer that switches at segment boundaries.
    boundary: Option<BoundarySwitch>,
    held: Option<Packet>,
    /// Decoding slower than the picture plays: the decoder skips what it can, and still far behind, packets are
    /// dropped up to the next keyframe (see [`keep_up_verdict`]).
    hurry: bool,
    catch_up: bool,
    /// Where the decode rate is measured from (wall time, frame time), and whether pacing held a frame back since.
    /// The rate, not lateness against the sound's clock: the clock waits for a picture that runs dry (so lateness
    /// never shows), and at the start it can read ahead of the picture by a file's pre-roll.
    rate_from: Option<(Instant, Duration)>,
    waited: bool,
    /// Closed captions in the video: their subtitle stream once some showed up (an index past the container's),
    /// and, while it's the one chosen, their bytes waiting for their frame to come out.
    caption_stream: Option<StreamInfo>,
    captions: crate::captions::Reorder,
    pending: Option<VideoFrame>,
    anchor: Option<(Instant, Duration)>,
    /// The last frame pacing released, to spot a jump in the timestamps.
    released_pts: Option<Duration>,
    speed: f32,
    paced: bool,
    /// The sound's clock, once its worker starts (empty without sound): with it running, pacing follows it.
    clock: Arc<std::sync::OnceLock<crate::audio::AudioHandle>>,
}

const PACING_LEAD: Duration = Duration::from_millis(300);
/// How long the decode rate is measured over.
const RATE_WINDOW: Duration = Duration::from_secs(1);
/// Frames coming at less than this share of the speed (none held back) are behind; hurrying and still under
/// [`CATCH_UP_RATE`], packets are dropped up to the next keyframe.
const BEHIND_RATE: f64 = 0.95;
const CATCH_UP_RATE: f64 = 0.6;

/// Whether to hurry and whether to drop up to the next keyframe: at the end of a rate window, from the rate as a
/// share of the speed and whether pacing held a frame back in it; `waited`: whether pacing held one back in the window
/// so far (ahead, so hurrying can stop at once).
fn keep_up_verdict(hurrying: bool, window: Option<(f64, bool)>, waited: bool) -> (bool, bool) {
    match window {
        Some((rate, false)) if rate < BEHIND_RATE => (true, hurrying && rate < CATCH_UP_RATE),
        Some((_, true)) => (false, false),
        None if waited => (false, false),
        _ => (hurrying, false),
    }
}

/// The decoder for a variant the demuxer starts at its next segment boundary.
struct BoundarySwitch {
    variant: usize,
    stream: StreamInfo,
    decoder: Box<dyn VideoDecode>,
    path: DecodePathInfo,
}
/// How long opening waits for the master playlist's declared variant sizes (a small, usually cached request).
const DECLARED_SIZES_DEADLINE: Duration = Duration::from_secs(2);
const MAX_PENDING_HDR10_PLUS: usize = 64;
const PACING_SLICE: Duration = Duration::from_millis(10);
/// A forward jump this big between released frames is picture the file or the stream lost (a dropout, an outage), not
/// time to wait out: pacing restarts at the frame after it. The same threshold the sound uses (`ring_feed`).
const PACING_GAP: Duration = Duration::from_millis(500);
const HARDWARE_MAX_CONSECUTIVE_ERRORS: u32 = 3;
const H264_MAX_DPB_FRAMES: u32 = 16;
const HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT: u32 = 3 * H264_MAX_DPB_FRAMES;

/// The anchor pacing measures `pts` from: kept, or restarted at `now` for the first frame and after a forward jump
/// over [`PACING_GAP`] from the last released frame, so a hole in the timestamps isn't waited out in real time.
fn pacing_anchor(
    anchor: Option<(Instant, Duration)>,
    released: Option<Duration>,
    pts: Duration,
    now: Instant,
) -> Option<(Instant, Duration)> {
    match anchor {
        Some(kept) if !released.is_some_and(|last| pts > last + PACING_GAP) => Some(kept),
        _ => Some((now, pts)),
    }
}

/// How long a frame waits before release: until it's within [`PACING_LEAD`] (at the playback speed) of the sound's
/// clock while that runs, which is what the picture follows; otherwise the same on the wall clock from `anchor`.
fn pacing_wait(
    anchor: Option<(Instant, Duration)>,
    clock: Option<Duration>,
    pts: Duration,
    speed: f32,
    now: Instant,
) -> Option<Duration> {
    let speed = speed.max(0.01);
    if let Some(clock) = clock.filter(|c| !c.is_zero()) {
        let ahead = pts.saturating_sub(clock.saturating_add(PACING_LEAD.mul_f32(speed)));
        return (!ahead.is_zero()).then(|| ahead.div_f32(speed));
    }
    let (wall, base) = anchor?;
    let media_ahead = pts.saturating_sub(base);
    let due = wall + media_ahead.div_f32(speed);
    let release_at = due.checked_sub(PACING_LEAD).unwrap_or(wall);
    release_at
        .checked_duration_since(now)
        .filter(|d| !d.is_zero())
}

impl MediaVideoDecoder {
    pub fn open(url: &str, providers: Arc<MediaProviders>) -> Result<Self, VideoError> {
        Self::open_with(url, providers, false)
    }

    pub fn open_with(
        url: &str,
        providers: Arc<MediaProviders>,
        hardware_disabled: bool,
    ) -> Result<Self, VideoError> {
        Self::open_with_cancel(
            url,
            providers,
            hardware_disabled,
            Arc::new(AtomicBool::new(false)),
        )
    }

    pub fn open_with_cancel(
        url: &str,
        providers: Arc<MediaProviders>,
        hardware_disabled: bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, VideoError> {
        let mut demuxer = providers
            .demuxer
            .open_cancellable(url, Arc::clone(&cancel))
            .map_err(video_error)?;
        let info = demuxer.info().clone();
        let mut map = variant_map(&info);
        // FFmpeg knows the sizes only of the variants it decoded while opening: the others' come from the master
        // playlist (one small request, bounded; without it they're listed by bitrate alone).
        if map.variants.len() > 1
            && map.variants.iter().any(|v| v.height.is_none())
            && !cancel.load(Ordering::Acquire)
        {
            let declared = crate::network::fetch_variants_within(url, DECLARED_SIZES_DEADLINE);
            if !declared.is_empty() {
                map = variant_map_with(&info, &declared);
            }
        }
        let adaptive = AbrController::new(&map.variants).map(|abr| {
            let active = abr.current();
            Adaptive {
                map,
                abr,
                pinned: None,
                active,
            }
        });
        let video = match &adaptive {
            Some(a) => a
                .map
                .program_of
                .get(a.active)
                .and_then(|&p| program_video_stream(&info, p))
                .and_then(|i| info.streams.get(i))
                .cloned(),
            None => chosen_video_stream(&info, providers.video_stream).cloned(),
        }
        .ok_or_else(|| VideoError::OpenFailed("No video stream found".to_string()))?;
        let (decoder, path) = Self::pick_decoder(&providers, &video, hardware_disabled)?;
        let media = MediaInfoHandle::new();
        tracks_from_info(
            &info,
            &media,
            providers.audio.as_ref(),
            providers.video_stream,
        );
        let variants = adaptive
            .as_ref()
            .map(|a| a.map.variants.clone())
            .unwrap_or_default();
        let active = adaptive.as_ref().map(|a| a.active as u32);
        media.update(|m| {
            m.variants = variants;
            m.active_variant = active;
        });
        let metadata = VideoMetadata {
            width: video.width,
            height: video.height,
            duration: info.duration,
            frame_rate: video.frame_rate.unwrap_or(30.0),
            codec: video.codec.clone(),
            pixel_aspect_ratio: video.pixel_aspect_ratio.unwrap_or(1.0),
            start_time: None,
        };
        let subtitle_streams = info
            .streams_of(StreamKind::Subtitle)
            .map(|s| s.index)
            .collect();
        let origin = info.origin();
        demuxer
            .set_active_streams(&[video.index])
            .map_err(video_error)?;
        Ok(Self {
            cancel,
            providers,
            demuxer,
            info,
            video,
            decoder,
            metadata,
            media,
            subtitle: None,
            subtitle_streams,
            origin,
            discard_until: None,
            last_pts: None,
            last_side: Default::default(),
            hdr10_plus_by_pts: BTreeMap::new(),
            eof_sent: false,
            eof: false,
            hardware_disabled,
            software_fallback: true,
            path_handle: crate::decode_path::DecodePathHandle::new(path.clone()),
            path,
            hardware_errors: 0,
            hardware_silent_packets: 0,
            key_seen: false,
            packets_since_key: 0,
            key_interval_packets: 0,
            adaptive,
            boundary: None,
            held: None,
            hurry: false,
            catch_up: false,
            rate_from: None,
            waited: false,
            caption_stream: None,
            captions: crate::captions::Reorder::default(),
            pending: None,
            anchor: None,
            released_pts: None,
            speed: 1.0,
            paced: false,
            clock: Arc::default(),
        })
    }

    fn pick_decoder(
        providers: &MediaProviders,
        video: &StreamInfo,
        hardware_disabled: bool,
    ) -> Result<(Box<dyn VideoDecode>, DecodePathInfo), VideoError> {
        let options = DecoderOptions {
            threads: std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(2),
            deinterlace: providers.deinterlace,
        };
        // Deinterlacing is done on the CPU: a stream it applies to skips hardware decoding.
        let deinterlacing = match providers.deinterlace {
            Deinterlace::Off => false,
            Deinterlace::Auto => providers.software_video.interlaced(video),
            Deinterlace::On => true,
        };
        let hardware_disabled = hardware_disabled || deinterlacing;
        let mut reason = if deinterlacing {
            DecodePathReason::CapabilityQuery("deinterlacing decodes in software".into())
        } else if hardware_disabled {
            DecodePathReason::HardwareDisabledByHost
        } else if providers.hardware_video.is_empty() {
            DecodePathReason::CapabilityQuery("no hardware decoder on this platform".into())
        } else {
            DecodePathReason::CapabilityQuery("no hardware decoder supports this stream".into())
        };
        if !hardware_disabled {
            for hw in &providers.hardware_video {
                match hw.supports(video) {
                    Ok(()) => match hw.open(video, options) {
                        Ok(decoder) => {
                            let label =
                                hw.hardware_label(video).unwrap_or_else(|| hw.name().into());
                            return Ok((decoder, DecodePathInfo::hardware(label)));
                        }
                        Err(e) => {
                            tracing::warn!("{} failed to open: {e}", hw.name());
                            reason = DecodePathReason::HardwareOpenFailed(e.to_string());
                        }
                    },
                    Err(why) => reason = DecodePathReason::CapabilityQuery(why),
                }
            }
        }
        tracing::info!("software decode path: {reason:?}");
        let decoder = providers
            .software_video
            .open(video, options)
            .map_err(video_error)?;
        Ok((decoder, DecodePathInfo::software(reason)))
    }

    fn selected_subtitle_stream(&self) -> Option<usize> {
        let sel = self.media.snapshot().selected_subtitle?;
        self.subtitle_streams.get(sel as usize).copied()
    }

    fn apply_active_streams(&mut self) -> Result<(), VideoError> {
        // A variant waiting for its boundary comes first: it's the one the demuxer fetches.
        let mut active: Vec<usize> = self.boundary.iter().map(|b| b.stream.index).collect();
        active.push(self.video.index);
        if let Some(s) = self.selected_subtitle_stream() {
            active.push(s);
        }
        self.demuxer
            .set_active_streams(&active)
            .map_err(video_error)
    }

    pub fn stream_params(&self) -> StreamParams {
        stream_params(&self.video)
    }

    pub fn container(&self) -> &ContainerInfo {
        &self.info
    }

    #[cfg(all(
        feature = "ffmpeg",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    pub fn colour(&self) -> Option<crate::colour::ColourInfo> {
        crate::ffmpeg_media::stream_colour(&self.video).map(|c| c.with_frame(&self.last_side))
    }

    pub fn active_variant(&self) -> Option<u32> {
        self.adaptive.as_ref().map(|a| a.active as u32)
    }

    pub fn abr_current(&self) -> Option<usize> {
        self.adaptive.as_ref().map(|a| a.abr.current())
    }

    fn resync_abr_to_active(&mut self) {
        if let Some(a) = self.adaptive.as_mut() {
            a.abr.pin(a.active);
        }
    }

    fn switch_variant(&mut self, variant: usize) -> Result<(), VideoError> {
        let Some(adaptive) = self.adaptive.as_ref() else {
            return Ok(());
        };
        if variant == adaptive.active {
            if self.boundary.take().is_some() {
                self.apply_active_streams()?;
            }
            return Ok(());
        }
        let stream = adaptive
            .map
            .program_of
            .get(variant)
            .and_then(|&p| program_video_stream(&self.info, p))
            .and_then(|i| self.info.streams.get(i))
            .cloned()
            .ok_or_else(|| VideoError::Generic(format!("no variant {variant}")))?;
        let (decoder, path) = Self::pick_decoder(&self.providers, &stream, self.hardware_disabled)
            .inspect_err(|_| self.resync_abr_to_active())?;
        if !self.software_fallback && path.is_software() {
            self.resync_abr_to_active();
            return Err(VideoError::Generic(format!(
                "variant {variant} needs software decode and software fallback is off"
            )));
        }
        if self.demuxer.switches_at_boundaries() {
            tracing::info!(
                "variant switch {:?} -> {variant} ({}x{}) at the next segment",
                self.adaptive.as_ref().map(|a| a.active),
                stream.width,
                stream.height
            );
            self.boundary = Some(BoundarySwitch {
                variant,
                stream,
                decoder,
                path,
            });
            return self.apply_active_streams();
        }
        tracing::info!(
            "variant switch {:?} -> {variant} ({}x{})",
            self.adaptive.as_ref().map(|a| a.active),
            stream.width,
            stream.height
        );
        let previous = (
            std::mem::replace(&mut self.video, stream),
            std::mem::replace(&mut self.decoder, decoder),
            std::mem::replace(&mut self.path, path),
            self.eof_sent,
            self.discard_until,
            (self.metadata.width, self.metadata.height),
        );
        self.metadata.width = self.video.width;
        self.metadata.height = self.video.height;
        self.eof_sent = false;
        self.discard_until = self.last_pts;
        let applied = self
            .apply_active_streams()
            .and_then(|()| match self.last_pts {
                Some(resume) => self
                    .demuxer
                    .seek(resume.saturating_add(self.origin))
                    .map_err(video_error),
                None => Ok(()),
            });
        if let Err(e) = applied {
            tracing::warn!("variant switch to {variant} refused, staying on the current one: {e}");
            let (video, decoder, path, eof_sent, discard_until, (width, height)) = previous;
            self.video = video;
            self.decoder = decoder;
            self.path = path;
            self.path_handle.set(self.path.clone());
            self.eof_sent = eof_sent;
            self.discard_until = discard_until;
            self.metadata.width = width;
            self.metadata.height = height;
            let _ = self.apply_active_streams();
            if let Some(a) = self.adaptive.as_mut() {
                a.abr.pin(a.active);
            }
            return Err(e);
        }
        if let Some(a) = self.adaptive.as_mut() {
            a.active = variant;
        }
        self.last_side = Default::default();
        self.hdr10_plus_by_pts.clear();
        self.path_handle.set(self.path.clone());
        self.hardware_errors = 0;
        self.hardware_silent_packets = 0;
        self.restart_key_tracking();
        self.media
            .update(|m| m.active_variant = Some(variant as u32));
        Ok(())
    }

    /// Closed captions in a video packet: the first ones list the captions as a subtitle track; while that track is
    /// chosen, they wait for their frame (packets come in decode order, captions play in display order).
    fn note_captions(&mut self, packet: &Packet) {
        let codec = self.video.codec.as_str();
        if codec != "h264" && codec != "hevc" {
            return;
        }
        let chosen = match &self.caption_stream {
            Some(c) => self.selected_subtitle_stream() == Some(c.index),
            None => false,
        };
        if self.caption_stream.is_some() && !chosen {
            return;
        }
        let length = if codec == "h264" {
            crate::captions::h264_length_size(&self.video.extradata)
        } else {
            crate::colour_parse::hevc_length_size(&self.video.extradata)
        };
        let cc = crate::captions::cc_data(packet.bytes(), codec, length);
        if cc.is_empty() {
            return;
        }
        if self.caption_stream.is_none() {
            if crate::captions::has_608(&cc) {
                self.add_caption_track();
            }
            return;
        }
        if let Some(at) = packet
            .pts
            .and_then(|t| ticks_to_duration(t, self.video.time_base))
        {
            self.captions.push(at, cc);
        }
    }

    #[cfg(all(
        feature = "ffmpeg",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    fn add_caption_track(&mut self) {
        let index = self.info.streams.len();
        match crate::ffmpeg_media::caption_stream(index) {
            Ok(stream) => {
                tracing::info!("closed captions in the video: listed as a subtitle track");
                self.subtitle_streams.push(index);
                self.caption_stream = Some(stream);
                self.media.update(|m| {
                    let track = m.subtitle_tracks.len() as u32;
                    m.subtitle_tracks.push(SubtitleTrackInfo {
                        index: track,
                        id: index.to_string(),
                        language: None,
                        title: Some("Closed captions".into()),
                        codec: Some("eia_608".into()),
                        kind: SubtitleKind::Text,
                        forced: false,
                        sdh: true,
                        default: false,
                    });
                });
            }
            Err(e) => tracing::debug!("closed captions: {e}"),
        }
    }

    #[cfg(not(all(
        feature = "ffmpeg",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    )))]
    fn add_caption_track(&mut self) {}

    /// The captions of every frame up to the one coming out (at `shown`) go to the caption decoder.
    fn flush_captions(&mut self, shown: Duration) {
        #[cfg(all(
            feature = "ffmpeg",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        if let Some(index) = self.caption_stream.as_ref().map(|c| c.index) {
            for (at, bytes) in self.captions.up_to(shown) {
                self.subtitle_packet(&crate::ffmpeg_media::caption_packet(index, at, &bytes));
            }
        }
        #[cfg(not(all(
            feature = "ffmpeg",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        )))]
        let _ = shown;
    }

    fn subtitle_packet(&mut self, packet: &Packet) {
        let Some(wanted) = self.selected_subtitle_stream() else {
            return;
        };
        if wanted != packet.stream {
            return;
        }
        if self.subtitle.as_ref().is_none_or(|(i, _)| *i != wanted) {
            let caption = self.caption_stream.as_ref().filter(|c| c.index == wanted);
            let Some(stream) = caption.or_else(|| self.info.streams.get(wanted)) else {
                return;
            };
            match self.providers.subtitle.open(stream) {
                Ok(dec) => self.subtitle = Some((wanted, dec)),
                Err(e) => {
                    tracing::warn!("subtitle decoder: {e}");
                    return;
                }
            }
        }
        let Some((_, dec)) = self.subtitle.as_mut() else {
            return;
        };
        let id = wanted.to_string();
        let captions = self
            .caption_stream
            .as_ref()
            .is_some_and(|c| c.index == wanted);
        if let Ok(cues) = dec.decode(packet) {
            for cue in cues {
                if captions {
                    // Live captions: a change (or a clear, with no text) ends what was showing.
                    self.media
                        .end_cues_at(cue.start.saturating_sub(self.origin), Some(&id));
                    if cue.text.is_empty() {
                        continue;
                    }
                }
                self.media.push_cue(EmbeddedCue {
                    start: cue.start.saturating_sub(self.origin),
                    end: cue.end.saturating_sub(self.origin),
                    text: strip_markup(&cue.text),
                    stream: Some(id.clone()),
                });
            }
        }
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        let started = Instant::now();
        let packet = self.demuxer.read().map_err(video_error)?;
        let downloads = self.demuxer.take_downloads();
        let decision = match (&packet, self.adaptive.as_mut(), downloads) {
            // A demuxer that fetches segments itself: their downloads are the measure (reading packets on a live
            // stream only ever goes as fast as the stream plays).
            (_, Some(a), Some(downloads)) if a.pinned.is_none() => downloads
                .into_iter()
                .map(|(bytes, took)| a.abr.record_read(bytes, took))
                .fold(AbrDecision::Stay, |last, d| match d {
                    AbrDecision::Switch(_) => d,
                    AbrDecision::Stay => last,
                }),
            (Some(p), Some(a), None) if a.pinned.is_none() => {
                a.abr.record_read(p.bytes().len(), started.elapsed())
            }
            _ => AbrDecision::Stay,
        };
        if let AbrDecision::Switch(target) = decision {
            if let Err(e) = self.switch_variant(target) {
                tracing::debug!("automatic variant switch skipped: {e}");
            }
        }
        Ok(packet)
    }
}

impl MediaVideoDecoder {
    pub fn paced(mut self) -> Self {
        self.paced = true;
        self
    }

    /// Paced by the sound's clock once `clock` is set (the player sets it when its sound starts), by the wall clock
    /// until then or without sound.
    pub fn paced_by(mut self, clock: Arc<std::sync::OnceLock<crate::audio::AudioHandle>>) -> Self {
        self.paced = true;
        self.clock = clock;
        self
    }

    pub fn without_software_fallback(mut self) -> Self {
        self.software_fallback = false;
        self
    }

    fn release(&mut self, frame: VideoFrame) -> Option<VideoFrame> {
        if !self.paced {
            return Some(frame);
        }
        let now = Instant::now();
        self.anchor = pacing_anchor(self.anchor, self.released_pts, frame.pts, now);
        let clock = self
            .clock
            .get()
            .map(crate::audio::AudioHandle::position_for_sync);
        self.keep_up(frame.pts, now);
        match pacing_wait(self.anchor, clock, frame.pts, self.speed, now) {
            Some(wait) => {
                self.waited = true;
                std::thread::sleep(wait.min(PACING_SLICE));
                self.pending = Some(frame);
                None
            }
            None => {
                self.released_pts = Some(frame.pts);
                Some(frame)
            }
        }
    }

    /// Decoding slower than the picture plays (heavy video at a high speed): skip work rather than fall behind.
    /// Behind shows as a frame late for the sound's clock, or, as the clock waits for the picture when it runs dry,
    /// as frames coming slower than the speed with none held back by pacing (measured over [`RATE_WINDOW`]).
    fn keep_up(&mut self, pts: Duration, now: Instant) {
        let window = match self.rate_from {
            Some((wall, from)) if now.saturating_duration_since(wall) >= RATE_WINDOW => {
                let rate = pts.saturating_sub(from).as_secs_f64()
                    / now.saturating_duration_since(wall).as_secs_f64();
                self.rate_from = Some((now, pts));
                Some((
                    rate / f64::from(self.speed.max(0.01)),
                    std::mem::take(&mut self.waited),
                ))
            }
            Some(_) => None,
            None => {
                self.rate_from = Some((now, pts));
                self.waited = false;
                None
            }
        };
        let (hurry, catch_up) = keep_up_verdict(self.hurry, window, self.waited);
        if hurry != self.hurry {
            tracing::debug!(
                "video decoding {} (rate {window:?})",
                if hurry { "hurries" } else { "back on time" }
            );
            self.hurry = hurry;
            self.decoder.set_hurry(hurry);
        }
        if catch_up && !self.catch_up {
            tracing::debug!("video behind (rate {window:?}): dropping up to the next keyframe");
            self.catch_up = true;
        }
    }

    /// The new variant's decoder takes over (the old one drained), starting with the packet that came for it.
    fn finish_boundary(&mut self) -> Result<(), VideoError> {
        let Some(next) = self.boundary.take() else {
            return Ok(());
        };
        tracing::info!("variant {} playing from its segment boundary", next.variant);
        self.video = next.stream;
        self.decoder = next.decoder;
        self.path = next.path;
        self.metadata.width = self.video.width;
        self.metadata.height = self.video.height;
        if let Some(a) = self.adaptive.as_mut() {
            a.active = next.variant;
        }
        self.eof_sent = false;
        self.last_side = Default::default();
        self.hdr10_plus_by_pts.clear();
        self.path_handle.set(self.path.clone());
        self.hardware_errors = 0;
        self.hardware_silent_packets = 0;
        self.restart_key_tracking();
        self.media
            .update(|m| m.active_variant = Some(next.variant as u32));
        self.apply_active_streams()?;
        if let Some(p) = self.held.take() {
            self.note_hdr10_plus(&p);
            self.note_captions(&p);
            if let Err(e) = self.decoder.send(&p) {
                tracing::debug!("video packet rejected: {e}");
            }
            self.note_packet_sent(p.keyframe, p.pts.is_some_and(|t| t < 0))?;
        }
        Ok(())
    }

    fn seek_raw(&mut self, position: Duration) -> Result<(), VideoError> {
        // After a seek the demuxer reads the variant waiting for its boundary: its decoder takes over now.
        self.held = None;
        self.finish_boundary()?;
        self.demuxer
            .seek(position.saturating_add(self.origin))
            .map_err(video_error)?;
        self.decoder.flush();
        self.catch_up = false;
        if self.hurry {
            self.hurry = false;
            self.decoder.set_hurry(false);
        }
        self.hardware_errors = 0;
        self.hardware_silent_packets = 0;
        self.restart_key_tracking();
        self.eof = false;
        self.eof_sent = false;
        self.discard_until = Some(position);
        self.last_pts = None;
        self.hdr10_plus_by_pts.clear();
        self.last_side.hdr10_plus = None;
        self.media.clear_cues();
        self.captions.clear();
        Ok(())
    }

    fn hand_over_to_software(&mut self, why: String) -> Result<(), VideoError> {
        if !self.software_fallback {
            return Err(VideoError::Generic(format!(
                "hardware decoder failed and software fallback is off: {why}"
            )));
        }
        tracing::warn!("hardware decoder failed, switching to software: {why}");
        let options = DecoderOptions {
            threads: std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(2),
            deinterlace: self.providers.deinterlace,
        };
        let decoder = self
            .providers
            .software_video
            .open(&self.video, options)
            .map_err(video_error)?;
        let resume = self.last_pts;
        let seek_to = resume.or(self.discard_until).unwrap_or(Duration::ZERO);
        self.demuxer
            .seek(seek_to.saturating_add(self.origin))
            .map_err(video_error)?;
        self.decoder = decoder;
        self.discard_until = resume.or(self.discard_until);
        self.pending = None;
        self.anchor = None;
        self.rate_from = None;
        self.eof = false;
        self.eof_sent = false;
        self.hardware_disabled = true;
        self.hardware_errors = 0;
        self.hardware_silent_packets = 0;
        self.path = DecodePathInfo {
            path: crate::decode_path::DecodePath::Software,
            reason: DecodePathReason::HardwareFailedDuringPlayback(why),
            switched_at: resume,
        };
        self.path_handle.set(self.path.clone());
        Ok(())
    }

    fn on_decoder_error(&mut self, e: MediaError) -> Result<(), VideoError> {
        if self.path.is_software() {
            return Err(video_error(e));
        }
        self.hardware_errors += 1;
        if self.hardware_errors >= HARDWARE_MAX_CONSECUTIVE_ERRORS {
            return self.hand_over_to_software(e.to_string());
        }
        Ok(())
    }

    fn restart_key_tracking(&mut self) {
        self.key_seen = false;
        self.packets_since_key = 0;
        self.key_interval_packets = 0;
    }

    fn silent_packet_limit(&self) -> u32 {
        HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT.max(self.key_interval_packets.saturating_mul(2))
    }

    /// `lead_in`: the packet is before the stream's start (negative time, an edit list's lead-in); it's decoded as a
    /// reference only and no frame comes of it, so it doesn't count as hardware silence.
    fn note_packet_sent(&mut self, keyframe: bool, lead_in: bool) -> Result<(), VideoError> {
        if self.path.is_software() {
            return Ok(());
        }
        if keyframe {
            if self.key_seen && self.packets_since_key > 0 {
                self.key_interval_packets = self.packets_since_key;
            }
            self.key_seen = true;
            self.packets_since_key = 0;
        } else {
            self.packets_since_key = self.packets_since_key.saturating_add(1);
        }
        if !self.key_seen || lead_in {
            return Ok(());
        }
        self.hardware_silent_packets += 1;
        if self.hardware_silent_packets >= self.silent_packet_limit() {
            return self.hand_over_to_software(format!(
                "no frame after {} packets",
                self.hardware_silent_packets
            ));
        }
        Ok(())
    }

    fn note_hdr10_plus(&mut self, packet: &Packet) {
        if self.video.codec != "hevc" {
            return;
        }
        let Some(ticks) = packet.pts else {
            return;
        };
        let Some(at) = ticks_to_duration(ticks, self.video.time_base) else {
            return;
        };
        let length_size = crate::colour_parse::hevc_length_size(&self.video.extradata);
        if let Some(h) =
            crate::colour_parse::hdr10_plus_from_hevc_packet(packet.bytes(), length_size)
        {
            if self.hdr10_plus_by_pts.len() >= MAX_PENDING_HDR10_PLUS {
                self.hdr10_plus_by_pts.pop_first();
            }
            self.hdr10_plus_by_pts.insert(at, h);
        }
    }

    fn decode_raw(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            let received = match self.decoder.receive() {
                Ok(received) => received,
                Err(e) => {
                    self.on_decoder_error(e)?;
                    continue;
                }
            };
            match received {
                Receive::Item(mut frame) => {
                    self.hardware_errors = 0;
                    self.hardware_silent_packets = 0;
                    frame.side.hdr10_plus = self.hdr10_plus_by_pts.remove(&frame.pts);
                    self.flush_captions(frame.pts);
                    let pts = frame.pts.saturating_sub(self.origin);
                    if let Some(target) = self.discard_until {
                        if pts < target || (pts <= target && self.last_pts.is_some()) {
                            continue;
                        }
                        self.discard_until = None;
                    }
                    self.last_pts = Some(pts);
                    let carried = std::mem::take(&mut self.last_side);
                    self.last_side = crate::colour::FrameColour {
                        mastering: frame.side.mastering.or(carried.mastering),
                        content_light: frame.side.content_light.or(carried.content_light),
                        dolby_vision_rpu: frame.side.dolby_vision_rpu.or(carried.dolby_vision_rpu),
                        hdr10_plus: frame.side.hdr10_plus.clone(),
                    };
                    return Ok(Some(VideoFrame::new(pts, frame.frame)));
                }
                Receive::Finished | Receive::NeedInput if self.held.is_some() => {
                    self.finish_boundary()?;
                }
                Receive::Finished => {
                    self.eof = true;
                    return Ok(None);
                }
                Receive::NeedInput => {
                    if self.eof_sent {
                        self.eof = true;
                        return Ok(None);
                    }
                    match self.read_packet()? {
                        Some(p)
                            if self
                                .boundary
                                .as_ref()
                                .is_some_and(|b| b.stream.index == p.stream) =>
                        {
                            // The new variant's first packet: the old decoder gives what it holds, then hands over.
                            self.held = Some(p);
                            self.decoder.drain();
                        }
                        Some(p) if p.stream == self.video.index && self.catch_up && !p.keyframe => {
                        }
                        Some(p) if p.stream == self.video.index => {
                            self.catch_up = false;
                            self.note_hdr10_plus(&p);
                            self.note_captions(&p);
                            if let Err(e) = self.decoder.send(&p) {
                                tracing::debug!("video packet rejected: {e}");
                            }
                            self.note_packet_sent(p.keyframe, p.pts.is_some_and(|t| t < 0))?;
                        }
                        Some(p) => self.subtitle_packet(&p),
                        None => {
                            self.decoder.drain();
                            self.eof_sent = true;
                        }
                    }
                }
            }
        }
    }
}

impl VideoDecoderBackend for MediaVideoDecoder {
    fn cancel_handle(&self) -> Option<Arc<AtomicBool>> {
        Some(Arc::clone(&self.cancel))
    }

    fn open(url: &str) -> Result<Self, VideoError>
    where
        Self: Sized,
    {
        let providers = crate::media_backend::default_providers()
            .ok_or_else(|| VideoError::DecoderInit("no media backend built".into()))?;
        Self::open(url, Arc::new(providers))
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        if let Some(frame) = self.pending.take() {
            return Ok(self.release(frame));
        }
        match self.decode_raw()? {
            Some(frame) => Ok(self.release(frame)),
            None => Ok(None),
        }
    }

    fn pause(&mut self) -> Result<(), VideoError> {
        self.anchor = None;
        self.rate_from = None;
        Ok(())
    }

    fn resume(&mut self) -> Result<(), VideoError> {
        self.anchor = None;
        self.rate_from = None;
        Ok(())
    }

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        self.pending = None;
        self.anchor = None;
        self.rate_from = None;
        self.seek_raw(position)
    }

    fn seek_keyframe(&mut self, position: Duration) -> Result<(), VideoError> {
        self.seek(position)?;
        // The demuxer landed on the keyframe at or before `position`: its frames show, none dropped.
        self.discard_until = None;
        Ok(())
    }

    fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    fn is_eof(&self) -> bool {
        self.eof && self.pending.is_none()
    }

    fn hw_accel_type(&self) -> HwAccelType {
        if self.path.is_software() {
            HwAccelType::None
        } else {
            HwAccelType::platform_default()
        }
    }

    fn media_info(&self) -> Option<MediaInfoHandle> {
        Some(self.media.clone())
    }

    fn decode_path(&self) -> DecodePathInfo {
        self.path.clone()
    }

    fn decode_path_handle(&self) -> Option<crate::decode_path::DecodePathHandle> {
        Some(self.path_handle.clone())
    }

    fn select_audio_track(&mut self, index: u32) -> Result<(), VideoError> {
        if !self
            .media
            .snapshot()
            .audio_tracks
            .iter()
            .any(|t| t.index == index)
        {
            return Err(VideoError::Generic(format!("no audio track {index}")));
        }
        self.media.update(|m| m.selected_audio = Some(index));
        Ok(())
    }

    fn select_subtitle_track(&mut self, index: Option<u32>) -> Result<(), VideoError> {
        if let Some(i) = index {
            let info = self
                .media
                .snapshot()
                .subtitle_tracks
                .into_iter()
                .find(|t| t.index == i)
                .ok_or_else(|| VideoError::Generic(format!("no subtitle track {i}")))?;
            if info.kind == SubtitleKind::Bitmap {
                return Err(VideoError::UnsupportedFormat(
                    "bitmap subtitles cannot be drawn as text".into(),
                ));
            }
        }
        self.subtitle = None;
        self.media.clear_cues();
        self.media.update(|m| m.selected_subtitle = index);
        self.apply_active_streams()?;
        match self.last_pts {
            Some(position) if index.is_some() && !self.path.is_software() => {
                self.seek_raw(position)
            }
            _ => Ok(()),
        }
    }

    fn select_variant(&mut self, index: Option<u32>) -> Result<(), VideoError> {
        let Some(adaptive) = self.adaptive.as_ref() else {
            return Err(VideoError::UnsupportedFormat(
                "stream is not adaptive".to_string(),
            ));
        };
        let previous = (adaptive.pinned, self.media.snapshot().selected_variant);
        let Some(adaptive) = self.adaptive.as_mut() else {
            return Ok(());
        };
        match index {
            None => adaptive.pinned = None,
            Some(i) => {
                if adaptive.map.variants.get(i as usize).is_none() {
                    return Err(VideoError::Generic(format!("no variant {i}")));
                }
                adaptive.pinned = Some(i as usize);
                adaptive.abr.pin(i as usize);
            }
        }
        self.media.update(|m| m.selected_variant = index);
        if let Some(i) = index {
            if let Err(e) = self.switch_variant(i as usize) {
                if let Some(a) = self.adaptive.as_mut() {
                    a.pinned = previous.0;
                }
                self.media.update(|m| m.selected_variant = previous.1);
                return Err(e);
            }
        }
        Ok(())
    }

    fn set_speed(&mut self, speed: f32) -> Result<(), VideoError> {
        validate_speed(speed).map_err(VideoError::Generic)?;
        self.speed = speed;
        self.anchor = self.last_pts.map(|p| (Instant::now(), p));
        self.rate_from = None;
        self.media.update(|m| m.speed = speed);
        Ok(())
    }
}

pub struct MediaAudioDecoder {
    providers: Arc<MediaProviders>,
    demuxer: Box<dyn Demuxer>,
    decoder: Box<dyn AudioDecode>,
    stream: StreamInfo,
    audio_streams: Vec<usize>,
    output: AudioOutput,
    origin: Duration,
    relative: bool,
    eof_sent: bool,
    eof: bool,
    seeking: bool,
    empty_after_seek: u32,
}

const MAX_EMPTY_AFTER_SEEK: u32 = 100;

impl MediaAudioDecoder {
    pub fn open(
        url: &str,
        providers: Arc<MediaProviders>,
        output: AudioOutput,
        relative: bool,
    ) -> Result<Self, MediaError> {
        Self::open_cancellable(
            url,
            providers,
            output,
            relative,
            Arc::new(AtomicBool::new(false)),
        )
    }

    pub fn open_cancellable(
        url: &str,
        providers: Arc<MediaProviders>,
        output: AudioOutput,
        relative: bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, MediaError> {
        let mut demuxer = providers.demuxer.open_cancellable(url, cancel)?;
        let info = demuxer.info().clone();
        let tracks = audio_track_indices(&info, providers.video_stream);
        let stream =
            preferred_audio_stream(&info, providers.audio.as_ref(), providers.video_stream)
                .and_then(|i| info.streams.get(i))
                .cloned()
                .ok_or_else(|| MediaError::Open("No audio stream found".into()))?;
        providers
            .audio
            .supports(&stream)
            .map_err(MediaError::Unsupported)?;
        let decoder = providers.audio.open(&stream, output)?;
        demuxer.set_active_streams(&[stream.index])?;
        Ok(Self {
            providers,
            demuxer,
            decoder,
            stream,
            audio_streams: tracks,
            output,
            origin: info.origin(),
            relative,
            eof_sent: false,
            eof: false,
            seeking: false,
            empty_after_seek: 0,
        })
    }

    pub fn stream(&self) -> &StreamInfo {
        &self.stream
    }

    pub fn output(&self) -> AudioOutput {
        self.output
    }

    pub fn duration(&self) -> Option<Duration> {
        self.demuxer.info().duration
    }

    pub fn set_output_rate(&mut self, sample_rate: u32) {
        self.output.sample_rate = sample_rate.max(1);
        self.decoder.set_output_rate(sample_rate);
    }

    pub fn set_output_channels(&mut self, channels: u16) {
        self.decoder.set_output_channels(channels);
        self.output.channels = channels;
    }

    pub fn select_track(&mut self, track: u32) -> Result<(), MediaError> {
        let index = *self
            .audio_streams
            .get(track as usize)
            .ok_or_else(|| MediaError::Unsupported(format!("no audio track {track}")))?;
        let stream = self
            .demuxer
            .info()
            .streams
            .get(index)
            .cloned()
            .ok_or_else(|| MediaError::Unsupported(format!("no stream {index}")))?;
        self.providers
            .audio
            .supports(&stream)
            .map_err(MediaError::Unsupported)?;
        let decoder = self.providers.audio.open(&stream, self.output)?;
        self.demuxer.set_active_streams(&[index])?;
        self.decoder = decoder;
        self.stream = stream;
        self.eof = false;
        self.eof_sent = false;
        Ok(())
    }

    pub fn decode_next(&mut self) -> Result<Option<AudioSamples>, MediaError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            match self.decoder.receive()? {
                Receive::Item(mut samples) => {
                    self.seeking = false;
                    self.empty_after_seek = 0;
                    if self.relative {
                        samples.pts = samples.pts.saturating_sub(self.origin);
                    }
                    return Ok(Some(samples));
                }
                Receive::Finished => {
                    self.eof = true;
                    return Ok(None);
                }
                Receive::NeedInput => {
                    if self.eof_sent {
                        self.eof = true;
                        return Ok(None);
                    }
                    match self.demuxer.read()? {
                        Some(p) if p.stream == self.stream.index => {
                            if let Err(e) = self.decoder.send(&p) {
                                tracing::debug!("audio packet rejected: {e}");
                            }
                        }
                        Some(_) => {}
                        None => {
                            if self.seeking {
                                self.empty_after_seek += 1;
                                if self.empty_after_seek >= MAX_EMPTY_AFTER_SEEK {
                                    self.seeking = false;
                                    self.eof = true;
                                }
                                return Ok(None);
                            }
                            self.decoder.drain();
                            self.eof_sent = true;
                        }
                    }
                }
            }
        }
    }

    pub fn is_eof(&self) -> bool {
        self.eof
    }

    pub fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        let target = if self.relative {
            position.saturating_add(self.origin)
        } else {
            position
        };
        self.demuxer.seek(target)?;
        self.decoder.flush();
        self.eof = false;
        self.eof_sent = false;
        self.seeking = true;
        self.empty_after_seek = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_backend::ProgramInfo;

    fn video(index: usize, h: u32) -> StreamInfo {
        StreamInfo {
            index,
            kind: StreamKind::Video,
            codec: "h264".into(),
            extradata: Vec::new(),
            native: Default::default(),
            profile: None,
            bit_depth: Some(8),
            language: None,
            title: None,
            default: false,
            forced: false,
            hearing_impaired: false,
            bitmap_subtitle: false,
            width: h * 16 / 9,
            height: h,
            frame_rate: None,
            pixel_aspect_ratio: None,
            channels: 0,
            sample_rate: 0,
            bit_rate: 0,
            time_base: (1, 90_000),
            start_time: None,
        }
    }

    fn hls_info() -> ContainerInfo {
        ContainerInfo {
            streams: vec![video(0, 360), video(1, 180), video(2, 270)],
            programs: vec![
                ProgramInfo {
                    index: 0,
                    bit_rate: 1_500_000,
                    width: Some(640),
                    height: Some(360),
                    streams: vec![0],
                },
                ProgramInfo {
                    index: 1,
                    bit_rate: 400_000,
                    width: Some(320),
                    height: Some(180),
                    streams: vec![1],
                },
                ProgramInfo {
                    index: 2,
                    bit_rate: 800_000,
                    width: Some(480),
                    height: Some(270),
                    streams: vec![2],
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn variants_are_ordered_by_height_and_map_back_to_programs() {
        let map = variant_map(&hls_info());
        let heights: Vec<_> = map.variants.iter().map(|v| v.height).collect();
        assert_eq!(heights, vec![Some(360), Some(270), Some(180)]);
        assert_eq!(map.program_of, vec![0, 2, 1]);
        assert!(map.variants.iter().all(|v| v.uri.is_none()));
        assert_eq!(map.variants[1].index, 1);
    }

    /// Regression: a live channel's variants that FFmpeg hadn't decoded at open had no height (read as 0), so the
    /// quality list said "0p" three times and ordered them below 360p though they were 480p to 1080p. Sizes missing
    /// from FFmpeg now come from the master playlist's declarations (matched by bandwidth), and the best comes first
    /// by bitrate even where a size is unknown.
    #[test]
    fn missing_sizes_come_from_the_master_playlist_and_the_best_comes_first() {
        let mut info = hls_info();
        for p in &mut info.programs[1..] {
            (p.width, p.height) = (None, None);
        }
        // Without declarations: by bitrate, the unknown sizes still in their place.
        let bare = variant_map(&info);
        let rates: Vec<_> = bare.variants.iter().map(|v| v.bitrate).collect();
        assert_eq!(rates, vec![1_500_000, 800_000, 400_000]);
        assert_eq!(bare.variants[1].height, None);
        assert_eq!(bare.program_of, vec![0, 2, 1]);
        // With the master's declarations: every size known.
        let declared = crate::media_info::parse_hls_master(
            "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=400000,RESOLUTION=320x180\nlow.m3u8\n\
             #EXT-X-STREAM-INF:BANDWIDTH=800000,RESOLUTION=480x270\nmid.m3u8\n",
        );
        let filled = variant_map_with(&info, &declared);
        let heights: Vec<_> = filled.variants.iter().map(|v| v.height).collect();
        assert_eq!(heights, vec![Some(360), Some(270), Some(180)]);
        assert_eq!(filled.program_of, vec![0, 2, 1]);
    }

    #[test]
    fn program_video_stream_finds_the_video_of_a_program() {
        let info = hls_info();
        assert_eq!(program_video_stream(&info, 2), Some(2));
        assert_eq!(program_video_stream(&info, 9), None);
    }

    fn audio(index: usize) -> StreamInfo {
        StreamInfo {
            kind: StreamKind::Audio,
            codec: "aac".into(),
            width: 0,
            height: 0,
            channels: 2,
            sample_rate: 48_000,
            ..video(index, 0)
        }
    }

    fn program(
        index: usize,
        bit_rate: u64,
        height: Option<u32>,
        streams: Vec<usize>,
    ) -> ProgramInfo {
        ProgramInfo {
            index,
            bit_rate,
            width: height.map(|h| h * 16 / 9),
            height,
            streams,
        }
    }

    #[test]
    fn an_audio_only_program_is_not_a_video_variant() {
        let info = ContainerInfo {
            streams: vec![audio(0), video(1, 360), audio(2), video(3, 180), audio(4)],
            programs: vec![
                program(0, 64_000, None, vec![0]),
                program(1, 1_500_000, Some(360), vec![1, 2]),
                program(2, 400_000, Some(180), vec![3, 4]),
            ],
            ..Default::default()
        };
        let map = variant_map(&info);
        assert_eq!(map.program_of, vec![1, 2]);
        assert!(map
            .program_of
            .iter()
            .all(|&p| program_video_stream(&info, p).is_some()));
        let abr = AbrController::new(&map.variants).expect("two video variants");
        let start = map.program_of[abr.current()];
        assert!(program_video_stream(&info, start).is_some());
    }

    #[test]
    fn a_shared_audio_rendition_stays_in_the_track_list() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), video(1, 180), audio(2)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 2]),
                program(1, 400_000, Some(180), vec![1, 2]),
            ],
            ..Default::default()
        };
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &FakeAudioProvider, None);
        assert_eq!(media.snapshot().audio_tracks.len(), 1);
        assert_eq!(audio_track_indices(&info, None), vec![2]);
    }

    #[test]
    fn muxed_audio_of_each_variant_lists_only_the_cheapest_programs_track() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), video(2, 180), audio(3)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3]),
            ],
            ..Default::default()
        };
        assert_eq!(audio_track_indices(&info, None), vec![3]);
    }

    #[test]
    fn the_audio_decoder_starts_on_the_cheapest_programs_audio() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), video(2, 180), audio(3)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3]),
            ],
            ..Default::default()
        };
        assert_eq!(initial_audio_stream(&info, None).map(|s| s.index), Some(3));
    }

    #[test]
    fn the_default_audio_track_wins_inside_the_cheapest_program() {
        let mut dub = audio(4);
        dub.default = true;
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), video(2, 180), audio(3), dub],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3, 4]),
            ],
            ..Default::default()
        };
        assert_eq!(initial_audio_stream(&info, None).map(|s| s.index), Some(4));
    }

    struct BytesPayload(Vec<u8>);

    impl crate::media_backend::PacketPayload for BytesPayload {
        fn bytes(&self) -> &[u8] {
            &self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    struct FakeDemuxer {
        info: ContainerInfo,
        seek_works: bool,
        read_count: u64,
        first_key_at: u64,
        active: Arc<std::sync::Mutex<Vec<usize>>>,
    }

    impl Demuxer for FakeDemuxer {
        fn info(&self) -> &ContainerInfo {
            &self.info
        }
        fn read(&mut self) -> Result<Option<Packet>, crate::media_backend::MediaError> {
            self.read_count += 1;
            let stream = self
                .active
                .lock()
                .map(|a| a.first().copied().unwrap_or(0))
                .unwrap_or(0);
            Ok(Some(Packet {
                stream,
                pts: Some(self.read_count as i64 * 40),
                dts: None,
                duration: 40,
                keyframe: self.read_count >= self.first_key_at,
                payload: Box::new(BytesPayload(vec![0u8; 64])),
            }))
        }
        fn seek(&mut self, _: Duration) -> Result<(), crate::media_backend::MediaError> {
            if self.seek_works {
                Ok(())
            } else {
                Err(crate::media_backend::MediaError::Seek(
                    "not seekable".into(),
                ))
            }
        }
        fn set_active_streams(
            &mut self,
            streams: &[usize],
        ) -> Result<(), crate::media_backend::MediaError> {
            if let Ok(mut active) = self.active.lock() {
                *active = streams.to_vec();
            }
            Ok(())
        }
    }

    struct FakeDecoder {
        queued: Option<Duration>,
        height: u32,
    }

    impl VideoDecode for FakeDecoder {
        fn send(&mut self, packet: &Packet) -> Result<(), crate::media_backend::MediaError> {
            self.queued = Some(Duration::from_millis(packet.pts.unwrap_or(0) as u64));
            Ok(())
        }
        fn drain(&mut self) {}
        fn receive(
            &mut self,
        ) -> Result<Receive<crate::media_backend::DecodedVideo>, crate::media_backend::MediaError>
        {
            match self.queued.take() {
                Some(pts) => Ok(Receive::Item(crate::media_backend::DecodedVideo {
                    pts,
                    frame: crate::video::DecodedFrame::Cpu(crate::video::CpuFrame {
                        full_range: false,
                        format: crate::video::PixelFormat::Yuv420p,
                        width: self.height * 16 / 9,
                        height: self.height,
                        planes: Vec::new(),
                    }),
                    side: Default::default(),
                })),
                None => Ok(Receive::NeedInput),
            }
        }
        fn flush(&mut self) {
            self.queued = None;
        }
    }

    struct FakeVideoProvider;

    impl crate::media_backend::VideoDecoderProvider for FakeVideoProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Ok(())
        }
        fn supports_raw(&self, _: crate::media_backend::RawCodec) -> Result<(), String> {
            Err("raw not supported".into())
        }
        fn open_raw(
            &self,
            _: &crate::media_backend::RawVideoSpec,
        ) -> Result<crate::media_backend::RawVideoDecoder, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported("raw".into()))
        }
        fn open(
            &self,
            stream: &StreamInfo,
            _: crate::media_backend::DecoderOptions,
        ) -> Result<Box<dyn VideoDecode>, crate::media_backend::MediaError> {
            Ok(Box::new(FakeDecoder {
                queued: None,
                height: stream.height,
            }))
        }
    }

    struct FakeAudioProvider;

    struct CodecAudioProvider(&'static [&'static str]);

    struct RejectsStreamsProvider(&'static [usize]);

    impl crate::media_backend::AudioDecoderProvider for RejectsStreamsProvider {
        fn name(&self) -> &str {
            "rejects-streams"
        }
        fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
            if self.0.contains(&stream.index) {
                Err(format!("stream {} is not supported", stream.index))
            } else {
                Ok(())
            }
        }
        fn open(
            &self,
            _: &StreamInfo,
            _: AudioOutput,
        ) -> Result<Box<dyn crate::media_backend::AudioDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "audio".into(),
            ))
        }
    }

    impl crate::media_backend::AudioDecoderProvider for CodecAudioProvider {
        fn name(&self) -> &str {
            "codecs"
        }
        fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
            if self.0.contains(&stream.codec.as_str()) {
                Ok(())
            } else {
                Err(format!("no decoder for {}", stream.codec))
            }
        }
        fn open(
            &self,
            _: &StreamInfo,
            _: AudioOutput,
        ) -> Result<Box<dyn crate::media_backend::AudioDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "audio".into(),
            ))
        }
    }

    fn audio_codec(index: usize, codec: &str) -> StreamInfo {
        StreamInfo {
            codec: codec.into(),
            ..audio(index)
        }
    }

    #[test]
    fn the_provider_skips_a_default_track_it_cannot_decode() {
        let mut dts = audio_codec(1, "dts");
        dts.default = true;
        let info = ContainerInfo {
            streams: vec![video(0, 360), dts, audio(2)],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(preferred_audio_stream(&info, &provider, None), Some(2));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider, None);
        let snap = media.snapshot();
        assert!(snap.audio_tracks[0].unavailable.is_some());
        assert!(snap.audio_tracks[1].unavailable.is_none());
        assert_eq!(snap.selected_audio, Some(1));
    }

    #[test]
    fn support_is_judged_per_stream_not_per_codec() {
        let mut first = audio_codec(1, "dts");
        first.default = true;
        let second = audio_codec(2, "dts");
        let info = ContainerInfo {
            streams: vec![video(0, 360), first, second],
            ..Default::default()
        };
        let provider = RejectsStreamsProvider(&[1]);
        assert_eq!(preferred_audio_stream(&info, &provider, None), Some(2));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider, None);
        let snap = media.snapshot();
        assert!(snap.audio_tracks[0].unavailable.is_some());
        assert!(snap.audio_tracks[1].unavailable.is_none());
        assert_eq!(snap.selected_audio, Some(1));
    }

    #[test]
    fn the_provider_keeps_the_default_track_when_it_can_decode_it() {
        let mut dub = audio(2);
        dub.default = true;
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), dub],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(preferred_audio_stream(&info, &provider, None), Some(2));
    }

    #[test]
    fn the_provider_choice_stays_inside_the_cheapest_program() {
        let info = ContainerInfo {
            streams: vec![
                video(0, 360),
                audio_codec(1, "opus"),
                video(2, 180),
                audio_codec(3, "ac3"),
                audio(4),
            ],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3, 4]),
            ],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac", "opus"]);
        assert_eq!(audio_track_indices(&info, None), vec![3, 4]);
        assert_eq!(preferred_audio_stream(&info, &provider, None), Some(4));
    }

    #[test]
    fn a_shared_rendition_the_provider_cannot_take_is_listed_unavailable() {
        let info = ContainerInfo {
            streams: vec![
                video(0, 360),
                video(1, 180),
                audio_codec(2, "eac3"),
                audio(3),
            ],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 2]),
                program(1, 400_000, Some(180), vec![1, 2, 3]),
            ],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(audio_track_indices(&info, None), vec![2, 3]);
        assert_eq!(preferred_audio_stream(&info, &provider, None), Some(3));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider, None);
        let snap = media.snapshot();
        assert_eq!(snap.audio_tracks.len(), 2);
        assert_eq!(snap.audio_tracks[0].id, "2");
        assert!(snap.audio_tracks[0].unavailable.is_some());
        assert_eq!(snap.selected_audio, Some(1));
    }

    #[test]
    fn a_lone_shared_rendition_the_provider_cannot_take_is_still_the_start_track() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), video(1, 180), audio_codec(2, "eac3")],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 2]),
                program(1, 400_000, Some(180), vec![1, 2]),
            ],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(preferred_audio_stream(&info, &provider, None), Some(2));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider, None);
        let snap = media.snapshot();
        assert_eq!(snap.audio_tracks.len(), 1);
        assert!(snap.audio_tracks[0].unavailable.is_some());
    }

    impl crate::media_backend::AudioDecoderProvider for FakeAudioProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Err("no audio".into())
        }
        fn open(
            &self,
            _: &StreamInfo,
            _: AudioOutput,
        ) -> Result<Box<dyn crate::media_backend::AudioDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "audio".into(),
            ))
        }
    }

    struct FakeSubtitleProvider;

    impl crate::media_backend::SubtitleDecoderProvider for FakeSubtitleProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Err("no subtitles".into())
        }
        fn open(
            &self,
            _: &StreamInfo,
        ) -> Result<Box<dyn crate::media_backend::SubtitleDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "subtitle".into(),
            ))
        }
    }

    struct FakeDemuxerProvider {
        info: ContainerInfo,
        seek_works: bool,
        first_key_at: u64,
    }

    impl crate::media_backend::DemuxerProvider for FakeDemuxerProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn open(&self, _: &str) -> Result<Box<dyn Demuxer>, crate::media_backend::MediaError> {
            let first = program_video_stream(&self.info, 1).unwrap_or(0);
            Ok(Box::new(FakeDemuxer {
                info: self.info.clone(),
                seek_works: self.seek_works,
                read_count: 0,
                first_key_at: self.first_key_at,
                active: Arc::new(std::sync::Mutex::new(vec![first])),
            }))
        }
    }

    fn fake_providers(info: ContainerInfo, seek_works: bool) -> Arc<MediaProviders> {
        Arc::new(MediaProviders {
            demuxer: Arc::new(FakeDemuxerProvider {
                info,
                seek_works,
                first_key_at: 0,
            }),
            hardware_video: Vec::new(),
            software_video: Arc::new(FakeVideoProvider),
            audio: Arc::new(FakeAudioProvider),
            subtitle: Arc::new(FakeSubtitleProvider),
            video_stream: None,
            deinterlace: Deinterlace::Off,
        })
    }

    fn two_variant_info() -> ContainerInfo {
        ContainerInfo {
            streams: vec![video(0, 360), video(1, 180)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0]),
                program(1, 400_000, Some(180), vec![1]),
            ],
            ..Default::default()
        }
    }

    fn pull_frames(decoder: &mut MediaVideoDecoder, n: usize) {
        for _ in 0..n {
            decoder.decode_next().expect("decode").expect("frame");
        }
    }

    struct FlakyHardwareDecoder {
        queued: Option<Duration>,
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
        delivered: u32,
        sent: u32,
        synced: bool,
        height: u32,
    }

    impl VideoDecode for FlakyHardwareDecoder {
        fn send(&mut self, packet: &Packet) -> Result<(), crate::media_backend::MediaError> {
            self.sent += 1;
            if packet.keyframe {
                self.synced = true;
            }
            if self.synced {
                self.queued = Some(Duration::from_millis(packet.pts.unwrap_or(0) as u64));
            }
            Ok(())
        }
        fn drain(&mut self) {}
        fn receive(
            &mut self,
        ) -> Result<Receive<crate::media_backend::DecodedVideo>, crate::media_backend::MediaError>
        {
            if let Some(limit) = self.frames_before_failure {
                if self.delivered >= limit {
                    return Err(crate::media_backend::MediaError::Decode(
                        "device lost".into(),
                    ));
                }
            }
            if let Some(limit) = self.stall_after {
                if self.delivered >= limit {
                    self.queued = None;
                    return Ok(Receive::NeedInput);
                }
            }
            match self.queued.take() {
                Some(pts) => {
                    self.delivered += 1;
                    Ok(Receive::Item(crate::media_backend::DecodedVideo {
                        pts,
                        frame: crate::video::DecodedFrame::Cpu(crate::video::CpuFrame {
                            full_range: false,
                            format: crate::video::PixelFormat::Yuv420p,
                            width: self.height * 16 / 9,
                            height: self.height,
                            planes: Vec::new(),
                        }),
                        side: Default::default(),
                    }))
                }
                None => Ok(Receive::NeedInput),
            }
        }
        fn flush(&mut self) {
            self.queued = None;
        }
    }

    struct FlakyHardwareProvider {
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
    }

    impl crate::media_backend::VideoDecoderProvider for FlakyHardwareProvider {
        fn name(&self) -> &str {
            "flaky-hw"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Ok(())
        }
        fn supports_raw(&self, _: crate::media_backend::RawCodec) -> Result<(), String> {
            Err("raw not supported".into())
        }
        fn open_raw(
            &self,
            _: &crate::media_backend::RawVideoSpec,
        ) -> Result<crate::media_backend::RawVideoDecoder, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported("raw".into()))
        }
        fn open(
            &self,
            stream: &StreamInfo,
            _: crate::media_backend::DecoderOptions,
        ) -> Result<Box<dyn VideoDecode>, crate::media_backend::MediaError> {
            Ok(Box::new(FlakyHardwareDecoder {
                queued: None,
                frames_before_failure: self.frames_before_failure,
                stall_after: self.stall_after,
                delivered: 0,
                sent: 0,
                synced: false,
                height: stream.height,
            }))
        }
    }

    fn flaky_providers(
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
    ) -> Arc<MediaProviders> {
        flaky_providers_joined_at(frames_before_failure, stall_after, 0)
    }

    fn flaky_providers_joined_at(
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
        join_at: u64,
    ) -> Arc<MediaProviders> {
        Arc::new(MediaProviders {
            demuxer: Arc::new(FakeDemuxerProvider {
                info: two_variant_info(),
                seek_works: true,
                first_key_at: join_at,
            }),
            hardware_video: vec![Arc::new(FlakyHardwareProvider {
                frames_before_failure,
                stall_after,
            })],
            software_video: Arc::new(FakeVideoProvider),
            audio: Arc::new(FakeAudioProvider),
            subtitle: Arc::new(FakeSubtitleProvider),
            video_stream: None,
            deinterlace: Deinterlace::Off,
        })
    }

    fn pull_pts(decoder: &mut MediaVideoDecoder, n: usize) -> Vec<Duration> {
        (0..n)
            .map(|_| decoder.decode_next().expect("decode").expect("frame").pts)
            .collect()
    }

    #[test]
    fn a_hardware_decoder_that_fails_after_open_hands_over_to_software() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(Some(5), None)).expect("open");
        assert!(!decoder.decode_path().is_software());
        let pts = pull_pts(&mut decoder, 12);
        assert!(pts.windows(2).all(|w| w[1] > w[0]), "{pts:?}");
        let info = decoder.decode_path();
        assert!(info.is_software());
        assert!(matches!(
            info.reason,
            DecodePathReason::HardwareFailedDuringPlayback(ref why) if why.contains("device lost")
        ));
        assert_eq!(info.switched_at, Some(pts[4]));
        assert_eq!(decoder.hw_accel_type(), HwAccelType::None);
    }

    #[test]
    fn the_published_path_follows_a_handover_and_a_variant_switch() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(Some(5), None)).expect("open");
        let handle = decoder.decode_path_handle().expect("handle");
        assert!(!handle.get().is_software());
        pull_pts(&mut decoder, 12);
        let published = handle.get();
        assert!(published.is_software());
        assert!(matches!(
            published.reason,
            DecodePathReason::HardwareFailedDuringPlayback(_)
        ));
        assert_eq!(published, decoder.decode_path());
    }

    #[test]
    fn a_handover_before_the_first_frame_after_a_seek_keeps_the_seek_target() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(None, None)).expect("open");
        decoder.seek(Duration::from_secs(30)).expect("seek");
        assert_eq!(decoder.last_pts, None);
        decoder
            .hand_over_to_software("lost".into())
            .expect("handover");
        assert_eq!(decoder.discard_until, Some(Duration::from_secs(30)));
        assert_eq!(decoder.last_pts, None);
    }

    #[test]
    fn a_new_decoder_from_a_variant_switch_starts_with_a_clean_watchdog() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(None, None)).expect("open");
        pull_pts(&mut decoder, 2);
        decoder.hardware_silent_packets = HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT - 1;
        decoder.hardware_errors = HARDWARE_MAX_CONSECUTIVE_ERRORS - 1;
        decoder.select_variant(Some(0)).expect("switch");
        assert_eq!(decoder.hardware_silent_packets, 0);
        assert_eq!(decoder.hardware_errors, 0);
    }

    #[test]
    fn the_caller_supplied_cancel_flag_is_the_one_the_decoder_exposes() {
        let cancel = Arc::new(AtomicBool::new(false));
        let decoder = MediaVideoDecoder::open_with_cancel(
            "fake://vod",
            flaky_providers(None, None),
            false,
            Arc::clone(&cancel),
        )
        .expect("open");
        assert!(Arc::ptr_eq(
            &decoder.cancel_handle().expect("flag"),
            &cancel
        ));
    }

    #[test]
    fn a_decoder_without_software_fallback_reports_hardware_failure_instead_of_switching() {
        let mut decoder = MediaVideoDecoder::open("fake://vod", flaky_providers(Some(5), None))
            .expect("open")
            .without_software_fallback();
        let mut failure = None;
        for _ in 0..12 {
            if let Err(e) = decoder.decode_next() {
                failure = Some(e);
                break;
            }
        }
        assert!(failure.is_some());
        assert!(!decoder.decode_path().is_software());
    }

    #[test]
    fn a_hardware_decoder_that_stops_producing_frames_hands_over_to_software() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(None, Some(3))).expect("open");
        let pts = pull_pts(&mut decoder, 10);
        assert!(pts.windows(2).all(|w| w[1] > w[0]), "{pts:?}");
        let info = decoder.decode_path();
        assert!(info.is_software());
        assert!(matches!(
            info.reason,
            DecodePathReason::HardwareFailedDuringPlayback(ref why) if why.contains("no frame")
        ));
    }

    #[test]
    fn a_live_join_in_the_middle_of_a_gop_stays_on_hardware_until_the_key_frame() {
        let join_at = 3 * HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT as u64;
        let mut decoder = MediaVideoDecoder::open(
            "fake://live",
            flaky_providers_joined_at(None, None, join_at),
        )
        .expect("open");
        let pts = pull_pts(&mut decoder, 5);
        assert!(pts.windows(2).all(|w| w[1] > w[0]), "{pts:?}");
        assert!(!decoder.decode_path().is_software());
    }

    #[test]
    fn a_lead_in_before_the_start_is_not_hardware_silence() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(None, None)).expect("open");
        assert!(!decoder.decode_path().is_software());
        decoder.note_packet_sent(true, true).expect("key frame");
        for _ in 0..3 * HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT {
            decoder.note_packet_sent(false, true).expect("lead-in");
        }
        assert_eq!(decoder.hardware_silent_packets, 0);
        assert!(!decoder.decode_path().is_software());
        for _ in 0..HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT {
            decoder.note_packet_sent(false, false).expect("hand over");
        }
        assert!(decoder.decode_path().is_software());
    }

    #[test]
    fn a_long_key_frame_interval_widens_the_silence_tolerance() {
        let mut decoder =
            MediaVideoDecoder::open("fake://live", flaky_providers(None, None)).expect("open");
        decoder.key_interval_packets = 200;
        assert_eq!(decoder.silent_packet_limit(), 400);
        decoder.key_interval_packets = 5;
        assert_eq!(
            decoder.silent_packet_limit(),
            HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT
        );
    }

    #[test]
    fn a_software_decoder_error_is_still_reported() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", fake_providers(two_variant_info(), true))
                .expect("open");
        assert!(decoder.decode_next().is_ok());
        assert!(decoder.decode_path().is_software());
    }

    #[test]
    fn a_refused_manual_switch_does_not_leave_the_stream_pinned() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        pull_frames(&mut decoder, 2);
        assert!(decoder.select_variant(Some(0)).is_err());
        let snap = decoder.media_info().expect("media").snapshot();
        assert_eq!(snap.selected_variant, None);
        assert_eq!(snap.active_variant, Some(1));
        assert!(decoder
            .adaptive
            .as_ref()
            .is_some_and(|a| a.pinned.is_none()));
    }

    #[test]
    fn pinning_the_active_variant_still_establishes_the_pin() {
        let providers = fake_providers(two_variant_info(), true);
        let mut decoder = MediaVideoDecoder::open("fake://vod", providers).expect("open");
        pull_frames(&mut decoder, 2);
        decoder.select_variant(Some(1)).expect("pin");
        let snap = decoder.media_info().expect("media").snapshot();
        assert_eq!(snap.selected_variant, Some(1));
        assert!(decoder
            .adaptive
            .as_ref()
            .is_some_and(|a| a.pinned == Some(1)));
    }

    #[test]
    fn the_abr_follows_the_active_variant_when_no_decoder_can_open_the_target() {
        let mut providers = fake_providers(two_variant_info(), true);
        if let Some(p) = Arc::get_mut(&mut providers) {
            p.software_video = Arc::new(OpensOnlyHeight(180));
        }
        let mut decoder = MediaVideoDecoder::open("fake://vod", providers).expect("open");
        pull_frames(&mut decoder, 2);
        assert_eq!(decoder.abr_current(), Some(1));
        if let Some(a) = decoder.adaptive.as_mut() {
            a.abr.pin(0);
        }
        assert_eq!(decoder.abr_current(), Some(0));
        assert!(decoder.switch_variant(0).is_err());
        assert_eq!(decoder.active_variant(), Some(1));
        assert_eq!(decoder.abr_current(), Some(1));
    }

    struct OpensOnlyHeight(u32);

    impl crate::media_backend::VideoDecoderProvider for OpensOnlyHeight {
        fn name(&self) -> &str {
            "one-height"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Ok(())
        }
        fn supports_raw(&self, _: crate::media_backend::RawCodec) -> Result<(), String> {
            Err("raw not supported".into())
        }
        fn open_raw(
            &self,
            _: &crate::media_backend::RawVideoSpec,
        ) -> Result<crate::media_backend::RawVideoDecoder, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported("raw".into()))
        }
        fn open(
            &self,
            stream: &StreamInfo,
            _: crate::media_backend::DecoderOptions,
        ) -> Result<Box<dyn VideoDecode>, crate::media_backend::MediaError> {
            if stream.height != self.0 {
                return Err(crate::media_backend::MediaError::Unsupported(
                    "height".into(),
                ));
            }
            Ok(Box::new(FakeDecoder {
                queued: None,
                height: stream.height,
            }))
        }
    }

    #[test]
    fn a_variant_switch_whose_seek_is_refused_keeps_the_current_variant() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        assert_eq!(decoder.active_variant(), Some(1));
        pull_frames(&mut decoder, 3);
        let before = decoder.metadata().height;
        let switched = decoder.select_variant(Some(0));
        assert!(switched.is_err());
        assert_eq!(decoder.active_variant(), Some(1));
        assert_eq!(decoder.metadata().height, before);
        decoder.decode_next().expect("decode").expect("frame");
        assert_eq!(
            decoder
                .media_info()
                .expect("media")
                .snapshot()
                .active_variant,
            Some(1)
        );
    }

    #[test]
    fn a_variant_switch_with_a_working_seek_moves_to_the_new_variant() {
        let providers = fake_providers(two_variant_info(), true);
        let mut decoder = MediaVideoDecoder::open("fake://vod", providers).expect("open");
        pull_frames(&mut decoder, 3);
        decoder.select_variant(Some(0)).expect("switch");
        assert_eq!(decoder.active_variant(), Some(0));
        assert_eq!(decoder.metadata().height, 360);
    }

    #[test]
    fn a_variant_switch_drops_the_old_stream_metadata_only_when_it_succeeds() {
        let mastering = Some(crate::colour::MasteringDisplay::default());
        let mut decoder =
            MediaVideoDecoder::open("fake://live", fake_providers(two_variant_info(), false))
                .expect("open");
        pull_frames(&mut decoder, 2);
        decoder.last_side.mastering = mastering;
        assert!(decoder.switch_variant(0).is_err());
        assert_eq!(decoder.last_side.mastering, mastering);

        let mut decoder =
            MediaVideoDecoder::open("fake://vod", fake_providers(two_variant_info(), true))
                .expect("open");
        pull_frames(&mut decoder, 3);
        decoder.last_side.mastering = mastering;
        decoder.select_variant(Some(0)).expect("switch");
        assert_eq!(decoder.last_side.mastering, None);
    }

    #[test]
    fn a_refused_automatic_switch_does_not_stop_playback() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        pull_frames(&mut decoder, 2);
        let target = decoder.adaptive.as_ref().map(|a| a.map.variants.len() - 1);
        assert_eq!(target, Some(1));
        if let Some(a) = decoder.adaptive.as_mut() {
            a.abr.pin(0);
        }
        let result = decoder.switch_variant(0);
        assert!(result.is_err());
        pull_frames(&mut decoder, 5);
        assert_eq!(decoder.active_variant(), Some(1));
    }

    #[test]
    fn the_abr_is_told_to_go_back_when_a_switch_fails() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        pull_frames(&mut decoder, 2);
        let _ = decoder.select_variant(Some(0));
        assert_eq!(decoder.abr_current(), Some(1));
    }

    #[test]
    fn a_file_without_programs_lists_every_audio_stream() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), audio(2)],
            ..Default::default()
        };
        assert_eq!(audio_track_indices(&info, None), vec![1, 2]);
    }

    #[test]
    fn markup_is_stripped_once_so_an_escaped_heart_survives() {
        let raw = "I &lt;3 you <i>so</i> much";
        let once = strip_markup(raw);
        assert_eq!(once, "I <3 you so much");
        let twice = strip_markup(&once);
        assert_ne!(
            twice, once,
            "a second pass eats the text, so the pipeline must strip once"
        );
    }

    #[test]
    fn pacing_waits_until_the_frame_is_nearly_due() {
        let t0 = Instant::now();
        let anchor = Some((t0, Duration::from_secs(10)));
        assert!(pacing_wait(None, None, Duration::from_secs(11), 1.0, t0).is_none());
        let wait = pacing_wait(anchor, None, Duration::from_millis(11_000), 1.0, t0).unwrap();
        assert!(wait > Duration::from_millis(650) && wait <= Duration::from_millis(700));
        assert!(pacing_wait(anchor, None, Duration::from_millis(10_200), 1.0, t0).is_none());
        let later = t0 + Duration::from_millis(800);
        assert!(pacing_wait(anchor, None, Duration::from_millis(11_000), 1.0, later).is_none());
    }

    /// A 5 s hole in the timestamps (a dropout in a TS file) used to hold the next frame back for 5 s, emptying the
    /// picture queue: the scheduler took it for an outage and paused the sound, so playback froze at the hole.
    #[test]
    fn pacing_restarts_after_a_jump_in_the_timestamps() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let anchor = Some((t0, ms(0)));
        let later = t0 + ms(5_000);
        // The next frame on: the anchor holds.
        assert_eq!(
            pacing_anchor(anchor, Some(ms(4_967)), ms(5_000), later),
            anchor
        );
        // A hole from 5 s to 10 s: pacing restarts at the frame after it, which is due now.
        let restarted = pacing_anchor(anchor, Some(ms(5_000)), ms(10_000), later);
        assert_eq!(restarted, Some((later, ms(10_000))));
        assert_eq!(pacing_wait(restarted, None, ms(10_000), 1.0, later), None);
        // A seek back or a small gap keeps it; the first frame sets it.
        assert_eq!(
            pacing_anchor(anchor, Some(ms(5_000)), ms(5_400), later),
            anchor
        );
        assert_eq!(pacing_anchor(None, None, ms(7), t0), Some((t0, ms(7))));
    }

    /// Regression: pacing followed its own wall clock, restarted at each speed change, while the sound changed speed
    /// only once what was queued at the old speed had played (about 200 ms). Leaving 4x, that sound carried 800 ms
    /// of media while the decoder moved at 1x, and its 300 ms lead never caught up: the picture stayed over half a
    /// second behind the sound (and a sound card's clock drifting from the wall would do the same over a film). With
    /// the sound's clock running, frames are released by it.
    #[test]
    fn with_sound_pacing_follows_the_sound_not_the_wall() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        // Restarted at 14.0 s by a speed change, but the sound has since moved on to 14.6 s.
        let anchor = Some((t0, ms(14_000)));
        let clock = Some(ms(14_600));
        assert_eq!(
            pacing_wait(anchor, clock, ms(14_800), 1.0, t0),
            None,
            "a frame due with the sound was held back by the wall clock"
        );
        // Still capped ahead of the sound: 300 ms of lead at the playback speed.
        let wait = pacing_wait(anchor, clock, ms(15_600), 1.0, t0).unwrap();
        assert!(wait > ms(650) && wait <= ms(700), "{wait:?}");
        assert!(pacing_wait(anchor, clock, ms(15_600), 4.0, t0).is_none());
        // Before the sound starts (a zero clock), the wall clock paces.
        assert!(pacing_wait(anchor, Some(Duration::ZERO), ms(15_000), 1.0, t0).is_some());
    }

    /// A decoder that remembers what it was told: packets sent (by pts), and whether to hurry.
    struct Recording {
        queued: Option<Duration>,
        log: Arc<std::sync::Mutex<(Vec<i64>, Vec<bool>)>>,
        /// How long decoding a frame takes.
        slow: Duration,
    }

    impl VideoDecode for Recording {
        fn send(&mut self, packet: &Packet) -> Result<(), crate::media_backend::MediaError> {
            self.queued = Some(Duration::from_millis(packet.pts.unwrap_or(0) as u64));
            self.log.lock().unwrap().0.push(packet.pts.unwrap_or(0));
            Ok(())
        }
        fn drain(&mut self) {}
        fn receive(
            &mut self,
        ) -> Result<Receive<crate::media_backend::DecodedVideo>, crate::media_backend::MediaError>
        {
            if self.queued.is_some() {
                std::thread::sleep(self.slow);
            }
            let mut fake = FakeDecoder {
                queued: self.queued.take(),
                height: 360,
            };
            fake.receive()
        }
        fn flush(&mut self) {}
        fn set_hurry(&mut self, hurry: bool) {
            self.log.lock().unwrap().1.push(hurry);
        }
    }

    struct RecordingProvider(Arc<std::sync::Mutex<(Vec<i64>, Vec<bool>)>>, Duration);

    impl crate::media_backend::VideoDecoderProvider for RecordingProvider {
        fn name(&self) -> &str {
            "recording"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Ok(())
        }
        fn supports_raw(&self, _: crate::media_backend::RawCodec) -> Result<(), String> {
            Err("raw not supported".into())
        }
        fn open_raw(
            &self,
            _: &crate::media_backend::RawVideoSpec,
        ) -> Result<crate::media_backend::RawVideoDecoder, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported("raw".into()))
        }
        fn open(
            &self,
            _: &StreamInfo,
            _: crate::media_backend::DecoderOptions,
        ) -> Result<Box<dyn VideoDecode>, crate::media_backend::MediaError> {
            Ok(Box::new(Recording {
                queued: None,
                log: Arc::clone(&self.0),
                slow: self.1,
            }))
        }
    }

    /// 25 frames a second (pts in ms), a keyframe a second.
    struct KeyEverySecond(ContainerInfo, i64);

    impl Demuxer for KeyEverySecond {
        fn info(&self) -> &ContainerInfo {
            &self.0
        }
        fn read(&mut self) -> Result<Option<Packet>, crate::media_backend::MediaError> {
            self.1 += 1;
            Ok(Some(Packet {
                stream: 0,
                pts: Some(self.1 * 40),
                dts: None,
                duration: 40,
                keyframe: self.1 % 25 == 0,
                payload: Box::new(BytesPayload(vec![0u8; 64])),
            }))
        }
        fn seek(&mut self, _: Duration) -> Result<(), crate::media_backend::MediaError> {
            Ok(())
        }
        fn set_active_streams(
            &mut self,
            _: &[usize],
        ) -> Result<(), crate::media_backend::MediaError> {
            Ok(())
        }
    }

    struct KeyEverySecondProvider(ContainerInfo);

    impl crate::media_backend::DemuxerProvider for KeyEverySecondProvider {
        fn name(&self) -> &str {
            "keys"
        }
        fn open(&self, _: &str) -> Result<Box<dyn Demuxer>, crate::media_backend::MediaError> {
            Ok(Box::new(KeyEverySecond(self.0.clone(), 0)))
        }
    }

    fn keys_decoder(
        log: &Arc<std::sync::Mutex<(Vec<i64>, Vec<bool>)>>,
        slow: Duration,
    ) -> MediaVideoDecoder {
        let info = ContainerInfo {
            streams: vec![video(0, 360)],
            ..Default::default()
        };
        let providers = Arc::new(MediaProviders {
            demuxer: Arc::new(KeyEverySecondProvider(info)),
            hardware_video: Vec::new(),
            software_video: Arc::new(RecordingProvider(Arc::clone(log), slow)),
            audio: Arc::new(FakeAudioProvider),
            subtitle: Arc::new(FakeSubtitleProvider),
            video_stream: None,
            deinterlace: Deinterlace::Off,
        });
        MediaVideoDecoder::open("fake://", providers).expect("open")
    }

    /// Regression: at the start of a file with a pre-roll the sound's clock read 3.3 s while the picture was at 0.4 s;
    /// taken as 2.9 s late, the decoder dropped everything up to the keyframe at 5.7 s.
    #[test]
    fn a_sound_clock_ahead_at_the_start_drops_nothing() {
        let log = Arc::new(std::sync::Mutex::new((Vec::new(), Vec::new())));
        let clock = Arc::new(std::sync::OnceLock::new());
        let sound = crate::audio::AudioHandle::new();
        sound.set_audio_format(48_000, 2);
        sound.set_audio_base_pts(Duration::from_millis(3_300));
        sound.enable_playback_epoch();
        sound.add_samples_played(1);
        assert!(clock.set(sound).is_ok());
        let mut decoder = keys_decoder(&log, Duration::ZERO).paced_by(clock);
        let mut frames = 0;
        while frames < 60 {
            if decoder.decode_next().expect("decode").is_some() {
                frames += 1;
            }
        }
        let (sent, hurried) = log.lock().unwrap().clone();
        assert!(hurried.is_empty(), "told to hurry: {hurried:?}");
        assert!(
            sent.windows(2).all(|w| w[1] == w[0] + 40),
            "packets skipped: {sent:?}"
        );
    }

    /// Software decoding of heavy video at 4x decoded every frame and fell ever further behind (the sound waiting for
    /// it, so playback slowed). Frames slower than the speed make the decoder hurry, and still too slow, packets go
    /// unsent up to the next keyframe.
    #[test]
    fn a_decoder_slower_than_the_speed_hurries_then_skips_to_a_keyframe() {
        let log = Arc::new(std::sync::Mutex::new((Vec::new(), Vec::new())));
        // 50 ms a frame (hurried or not) for 40 ms frames at 2x: 40 % of the speed.
        let mut decoder = keys_decoder(&log, Duration::from_millis(50)).paced();
        decoder.set_speed(2.0).expect("speed");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !log.lock().unwrap().0.windows(2).any(|w| w[1] > w[0] + 40) {
            assert!(
                Instant::now() < deadline,
                "never skipped: {:?}",
                log.lock().unwrap()
            );
            decoder.decode_next().expect("decode");
        }
        let (sent, hurried) = log.lock().unwrap().clone();
        assert_eq!(hurried.first(), Some(&true), "hurried first: {hurried:?}");
        let jump = sent.windows(2).find(|w| w[1] > w[0] + 40).expect("a skip");
        assert_eq!(
            jump[1] % 1_000,
            0,
            "the skip lands on a keyframe (one a second): {jump:?}"
        );
    }

    /// With the sound clock waiting for a picture that runs dry, frames are never late for it: only their rate shows
    /// the decoder can't keep up.
    #[test]
    fn frames_slower_than_the_speed_make_the_decoder_hurry_then_skip() {
        assert_eq!(keep_up_verdict(false, None, false), (false, false));
        assert_eq!(
            keep_up_verdict(false, Some((0.7, false)), false),
            (true, false),
            "behind: hurry"
        );
        assert_eq!(
            keep_up_verdict(true, Some((0.5, false)), false),
            (true, true),
            "still far behind: skip"
        );
        assert_eq!(
            keep_up_verdict(false, Some((0.5, false)), false),
            (true, false),
            "hurry first"
        );
        assert_eq!(
            keep_up_verdict(true, Some((0.9, true)), true),
            (false, false),
            "held back: on time"
        );
        assert_eq!(
            keep_up_verdict(true, None, true),
            (false, false),
            "held back: on time"
        );
        assert_eq!(
            keep_up_verdict(true, None, false),
            (true, false),
            "stays until shown on time"
        );
        assert_eq!(
            keep_up_verdict(true, Some((0.97, false)), false),
            (true, false),
            "only just keeping up by hurrying: keeps hurrying"
        );
    }

    #[test]
    fn pacing_scales_with_speed() {
        let t0 = Instant::now();
        let anchor = Some((t0, Duration::ZERO));
        let normal = pacing_wait(anchor, None, Duration::from_secs(4), 1.0, t0).unwrap();
        let double = pacing_wait(anchor, None, Duration::from_secs(4), 2.0, t0).unwrap();
        assert!(double < normal);
        assert!(double > Duration::from_millis(1600) && double <= Duration::from_millis(1700));
    }

    /// Regression: in a recording of two channels (programs without bitrates), choosing the second's video still played
    /// and listed the first's sound: the listed sound was always the first program's.
    #[test]
    fn the_sound_listed_is_the_program_of_the_video_playing() {
        let info = ContainerInfo {
            streams: vec![video(0, 240), audio(1), video(2, 120), audio(3)],
            programs: vec![
                program(0, 0, None, vec![0, 1]),
                program(1, 0, None, vec![2, 3]),
            ],
            ..Default::default()
        };
        assert_eq!(
            audio_track_indices(&info, Some(2)),
            vec![3],
            "the second channel's sound"
        );
        assert_eq!(
            initial_audio_stream(&info, Some(2)).map(|s| s.index),
            Some(3)
        );
        assert_eq!(
            preferred_audio_stream(&info, &FakeAudioProvider, Some(2)),
            Some(3)
        );
        assert_eq!(
            audio_track_indices(&info, Some(0)),
            vec![1],
            "the first channel's"
        );
        assert_eq!(
            audio_track_indices(&info, None),
            vec![1],
            "nothing asked for: the best video's (the first)"
        );
    }

    #[test]
    fn programs_without_a_bitrate_are_not_variants() {
        let mut info = hls_info();
        for p in &mut info.programs {
            p.bit_rate = 0;
        }
        assert!(variant_map(&info).variants.is_empty());
    }
}
