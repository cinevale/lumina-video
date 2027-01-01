use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ffmpeg_next as ffmpeg;
use ffmpeg_next::ffi;

use crate::audio::AudioSamples;
use crate::media_backend::{
    ticks_to_duration, AudioDecode, AudioDecoderProvider, AudioOutput, ChapterInfo, ContainerInfo,
    DecodedVideo, DecoderOptions, Deinterlace, Demuxer, DemuxerProvider, MediaError,
    MediaProviders, NativeHandle, Packet, PacketFactory, PacketPayload, ProgramInfo, RawCodec,
    RawVideoDecoder, RawVideoSpec, Receive, StreamInfo, StreamKind, SubtitleCue, SubtitleDecode,
    SubtitleDecoderProvider, VideoDecode, VideoDecoderProvider,
};
use crate::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};

pub fn providers() -> MediaProviders {
    MediaProviders {
        demuxer: Arc::new(FfmpegDemuxerProvider::default()),
        hardware_video: Vec::new(),
        software_video: Arc::new(FfmpegVideoProvider),
        audio: Arc::new(FfmpegAudioProvider),
        subtitle: Arc::new(FfmpegSubtitleProvider),
        video_stream: None,
        deinterlace: Deinterlace::Off,
    }
}

fn init() -> Result<(), MediaError> {
    ffmpeg::init().map_err(|e| MediaError::Open(format!("FFmpeg init failed: {e}")))
}

struct SharedParameters(Mutex<ffmpeg::codec::Parameters>);

fn parameters_of(stream: &StreamInfo) -> Result<ffmpeg::codec::Parameters, MediaError> {
    let shared = stream
        .native
        .get::<SharedParameters>()
        .ok_or_else(|| MediaError::Unsupported("stream does not come from FFmpeg".into()))?;
    Ok(shared.0.lock().unwrap_or_else(|e| e.into_inner()).clone())
}

fn meta_get(meta: &ffmpeg::DictionaryRef<'_>, key: &str) -> Option<String> {
    meta.get(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn checked_pixel_format(raw: i32) -> Option<ffmpeg::format::Pixel> {
    let mut descriptor = std::ptr::null();
    loop {
        // SAFETY: av_pix_fmt_desc_next walks libavutil's static descriptor table and
        // accepts null for the first entry; it returns null after the last one.
        descriptor = unsafe { ffi::av_pix_fmt_desc_next(descriptor) };
        if descriptor.is_null() {
            return None;
        }
        // SAFETY: descriptor is a non null pointer returned by libavutil just above.
        let format = unsafe { ffi::av_pix_fmt_desc_get_id(descriptor) };
        if format as i32 == raw {
            return Some(ffmpeg::format::Pixel::from(format));
        }
    }
}

fn bit_depth_of(format: ffmpeg::format::Pixel) -> u8 {
    let Some(descriptor) = format.descriptor() else {
        return 8;
    };
    // SAFETY: the descriptor wraps a non null pointer to a static AVPixFmtDescriptor owned by libavutil.
    let depth = unsafe { (*descriptor.as_ptr()).comp[0].depth };
    u8::try_from(depth).ok().filter(|d| *d > 0).unwrap_or(8)
}

fn stream_info(stream: &ffmpeg::Stream<'_>) -> StreamInfo {
    let meta = stream.metadata();
    let params = stream.parameters();
    let disposition = stream.disposition();
    let kind = match params.medium() {
        ffmpeg::media::Type::Video => StreamKind::Video,
        ffmpeg::media::Type::Audio => StreamKind::Audio,
        ffmpeg::media::Type::Subtitle => StreamKind::Subtitle,
        _ => StreamKind::Other,
    };
    let tb = stream.time_base();
    let (width, height, channels, sample_rate, extradata, profile, depth, sar) = {
        // SAFETY: params wraps the AVCodecParameters owned by this stream, which outlives
        // the borrow, and every field read here is plain data set by avformat.
        let (raw_format, width, height, channels, sample_rate, extra, profile_id, sar) = unsafe {
            let p = params.as_ptr();
            let extra = if (*p).extradata.is_null() || (*p).extradata_size <= 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts((*p).extradata, (*p).extradata_size as usize).to_vec()
            };
            (
                (*p).format,
                (*p).width.max(0) as u32,
                (*p).height.max(0) as u32,
                (*p).ch_layout.nb_channels.max(0) as u32,
                (*p).sample_rate.max(0) as u32,
                extra,
                (*p).profile,
                (*p).sample_aspect_ratio,
            )
        };
        let depth = if kind == StreamKind::Video {
            checked_pixel_format(raw_format).map(bit_depth_of)
        } else {
            None
        };
        (
            width,
            height,
            channels,
            sample_rate,
            extra,
            format!(
                "{:?}",
                ffmpeg::codec::Profile::from((params.id(), profile_id))
            ),
            depth,
            sar,
        )
    };
    let rate = stream.avg_frame_rate();
    let fps = rate.numerator() as f32 / rate.denominator().max(1) as f32;
    StreamInfo {
        index: stream.index(),
        kind,
        codec: params.id().name().to_string(),
        extradata,
        native: NativeHandle(Some(Arc::new(SharedParameters(Mutex::new(params.clone()))))),
        profile: Some(profile),
        bit_depth: depth,
        language: meta_get(&meta, "language"),
        title: meta_get(&meta, "title"),
        default: disposition.contains(ffmpeg::format::stream::Disposition::DEFAULT),
        forced: disposition.contains(ffmpeg::format::stream::Disposition::FORCED),
        hearing_impaired: disposition
            .contains(ffmpeg::format::stream::Disposition::HEARING_IMPAIRED),
        bitmap_subtitle: matches!(
            params.id(),
            ffmpeg::codec::Id::DVD_SUBTITLE
                | ffmpeg::codec::Id::HDMV_PGS_SUBTITLE
                | ffmpeg::codec::Id::DVB_SUBTITLE
                | ffmpeg::codec::Id::XSUB
        ),
        width,
        height,
        frame_rate: (fps.is_finite() && fps > 0.0).then_some(fps),
        pixel_aspect_ratio: (sar.num > 0 && sar.den > 0).then_some(sar.num as f32 / sar.den as f32),
        channels,
        sample_rate,
        bit_rate: params.bit_rate().max(0) as u64,
        time_base: (tb.numerator(), tb.denominator()),
        start_time: ticks_to_duration(stream.start_time(), (tb.numerator(), tb.denominator())),
    }
}

fn container_info(input: &ffmpeg::format::context::Input) -> ContainerInfo {
    let streams: Vec<StreamInfo> = input.streams().map(|s| stream_info(&s)).collect();
    let chapters = input
        .chapters()
        .filter_map(|ch| {
            let base = ch.time_base();
            let tb = (base.numerator(), base.denominator());
            Some(ChapterInfo {
                start: ticks_to_duration(ch.start(), tb)?,
                end: ticks_to_duration(ch.end(), tb),
                title: meta_get(&ch.metadata(), "title"),
            })
        })
        .collect();
    let mut programs = Vec::new();
    // SAFETY: input owns a fully opened AVFormatContext, so nb_programs, programs and each
    // program's stream_index table are valid for the loop, and null entries are skipped.
    unsafe {
        let ctx = input.as_ptr();
        for i in 0..(*ctx).nb_programs as usize {
            let program = *(*ctx).programs.add(i);
            if program.is_null() {
                continue;
            }
            let dict = ffmpeg::DictionaryRef::wrap((*program).metadata);
            let bit_rate = dict
                .get("variant_bitrate")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let ids: Vec<usize> = (0..(*program).nb_stream_indexes as usize)
                .map(|j| *(*program).stream_index.add(j) as usize)
                .collect();
            let video = ids
                .iter()
                .filter_map(|&idx| streams.get(idx))
                .find(|s| s.kind == StreamKind::Video);
            programs.push(ProgramInfo {
                index: i,
                bit_rate,
                // Zero until FFmpeg decodes the variant: not known, rather than 0 pixels.
                width: video.map(|v| v.width).filter(|&w| w > 0),
                height: video.map(|v| v.height).filter(|&h| h > 0),
                streams: ids,
            });
        }
    }
    ContainerInfo {
        duration: (input.duration() > 0).then(|| {
            Duration::from_micros(
                (input.duration() as f64 * 1_000_000.0 / ffi::AV_TIME_BASE as f64) as u64,
            )
        }),
        streams,
        chapters,
        programs,
    }
}

struct FfPacket(ffmpeg::Packet);

impl PacketPayload for FfPacket {
    fn bytes(&self) -> &[u8] {
        self.0.data().unwrap_or(&[])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    // Reference-counted by FFmpeg: a copy shares the data.
    fn clone_payload(&self) -> Option<Box<dyn PacketPayload>> {
        Some(Box::new(FfPacket(self.0.clone())))
    }
}

/// The subtitle stream of the closed captions in a video ([`crate::captions`]): CEA-608, times in µs.
pub(crate) fn caption_stream(index: usize) -> Result<StreamInfo, MediaError> {
    init()?;
    let mut params = ffmpeg::codec::Parameters::new();
    // SAFETY: params owns a freshly allocated AVCodecParameters; codec_type and codec_id are plain fields.
    unsafe {
        let p = params.as_mut_ptr();
        (*p).codec_type = ffi::AVMediaType::AVMEDIA_TYPE_SUBTITLE;
        (*p).codec_id = ffi::AVCodecID::AV_CODEC_ID_EIA_608;
    }
    Ok(StreamInfo {
        index,
        kind: StreamKind::Subtitle,
        codec: "eia_608".into(),
        extradata: Vec::new(),
        native: NativeHandle(Some(Arc::new(SharedParameters(Mutex::new(params))))),
        profile: None,
        bit_depth: None,
        language: None,
        title: Some("Closed captions".into()),
        default: false,
        forced: false,
        hearing_impaired: true,
        bitmap_subtitle: false,
        width: 0,
        height: 0,
        frame_rate: None,
        pixel_aspect_ratio: None,
        channels: 0,
        sample_rate: 0,
        bit_rate: 0,
        time_base: (1, 1_000_000),
        start_time: None,
    })
}

/// A packet of caption bytes for [`caption_stream`], at `pts`.
pub(crate) fn caption_packet(stream: usize, pts: Duration, bytes: &[u8]) -> Packet {
    let mut packet = ffmpeg::Packet::copy(bytes);
    let micros = i64::try_from(pts.as_micros()).unwrap_or(i64::MAX);
    packet.set_pts(Some(micros));
    packet.set_dts(Some(micros));
    Packet {
        stream,
        pts: Some(micros),
        dts: Some(micros),
        duration: 0,
        keyframe: true,
        payload: Box::new(FfPacket(packet)),
    }
}

/// The FFmpeg packet behind a packet from one of lumina's FFmpeg demuxers (the cache's and the HLS engine's too), to
/// remux it (recording what the player reads); `None` for a packet from elsewhere.
pub fn ffmpeg_packet(packet: &Packet) -> Option<&ffmpeg::Packet> {
    ff_packet(packet).ok()
}

/// The FFmpeg parameters of a stream from one of lumina's FFmpeg demuxers, to set up a muxer's stream; `None` for a
/// stream from elsewhere.
pub fn ffmpeg_parameters(stream: &StreamInfo) -> Option<ffmpeg::codec::Parameters> {
    parameters_of(stream).ok()
}

fn ff_packet(packet: &Packet) -> Result<&ffmpeg::Packet, MediaError> {
    packet
        .payload
        .as_any()
        .downcast_ref::<FfPacket>()
        .map(|p| &p.0)
        .ok_or_else(|| MediaError::Unsupported("packet does not come from FFmpeg".into()))
}

/// FFmpeg's demuxer, opening what the URL names, with `network` for network locations.
#[derive(Debug, Clone, Default)]
pub struct FfmpegDemuxerProvider {
    /// How network sources are opened.
    pub network: NetworkOptions,
}

impl FfmpegDemuxerProvider {
    /// A demuxer provider opening network sources with `network`.
    pub fn with_network(network: NetworkOptions) -> Self {
        Self { network }
    }
}

/// How a network source is opened: the request's headers and whether the server's TLS certificate is checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkOptions {
    /// The `Referer` header (some IPTV servers want one). Line breaks are removed and it's cut to
    /// [`HEADER_MAX`] bytes.
    pub referer: Option<String>,
    /// The `User-Agent` header; as `referer`.
    pub user_agent: Option<String>,
    /// Check the server's certificate (on by default). Off only for an open the user asked for, knowing it's
    /// unchecked ("Open anyway").
    pub verify_tls: bool,
}

impl Default for NetworkOptions {
    fn default() -> Self {
        Self {
            referer: None,
            user_agent: None,
            verify_tls: true,
        }
    }
}

/// The longest header value sent.
pub const HEADER_MAX: usize = 500;

/// The protocols a network source may use, and everything it refers to (an HLS playlist's segments and keys): never
/// `file` or other local ones, so a remote playlist can't make FFmpeg read this computer's files.
pub const NETWORK_PROTOCOLS: &str = "http,https,tls,tcp,crypto,httpproxy";

/// A header value as sent: line breaks removed (no header injection), cut to [`HEADER_MAX`] bytes on a character
/// boundary.
pub(crate) fn header_value(value: &str) -> String {
    let flat: String = value
        .chars()
        .filter(|c| *c != '\r' && *c != '\n' && *c != '\0')
        .collect();
    let mut end = flat.len().min(HEADER_MAX);
    while !flat.is_char_boundary(end) {
        end -= 1;
    }
    flat[..end].to_string()
}

fn is_web_location(location: &str) -> bool {
    location.split_once("://").is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    })
}

/// FFmpeg's open options for `location` with `network`: a read timeout, TLS checked or not, the headers and the
/// protocol whitelist for network locations; probe limits for live tuner streams; nothing for files.
pub fn open_options(location: &str, network: &NetworkOptions) -> Vec<(&'static str, String)> {
    let mut options = Vec::new();
    if is_network_location(location) {
        options.push(("rw_timeout", NETWORK_READ_TIMEOUT_US.to_string()));
        options.push(("timeout", NETWORK_READ_TIMEOUT_US.to_string()));
        options.push((
            "tls_verify",
            if network.verify_tls { "1" } else { "0" }.to_string(),
        ));
        // Web sources only: rtmp, rtsp or udp sources use their own protocols.
        if is_web_location(location) {
            options.push(("protocol_whitelist", NETWORK_PROTOCOLS.to_string()));
            // HLS segments listed without a media extension (ad-tracking links that redirect to the `.ts`, as live
            // channels' servers use) are refused by FFmpeg unless it isn't picky. What that check guards against,
            // a playlist reaching beyond the web, the whitelist above already stops (FFmpeg's own advice for it).
            options.push(("extension_picky", "0".to_string()));
        }
        if let Some(referer) = network
            .referer
            .as_deref()
            .map(header_value)
            .filter(|v| !v.is_empty())
        {
            options.push(("referer", referer));
        }
        if let Some(agent) = network
            .user_agent
            .as_deref()
            .map(header_value)
            .filter(|v| !v.is_empty())
        {
            options.push(("user_agent", agent));
        }
    }
    if is_live_tuner_location(location) {
        options.push(("analyzeduration", live_analyze_us().to_string()));
        options.push(("probesize", live_probe_bytes().to_string()));
    }
    options
}

/// [`open_options`] as FFmpeg's dictionary.
pub fn open_dictionary(location: &str, network: &NetworkOptions) -> ffmpeg::Dictionary<'static> {
    let mut dictionary = ffmpeg::Dictionary::new();
    for (key, value) in open_options(location, network) {
        dictionary.set(key, &value);
    }
    dictionary
}

pub fn video_format(stream: &StreamInfo) -> Option<crate::annexb::VideoFormat> {
    let kind = crate::annexb::NalCodec::of(&stream.codec)?;
    let (profile, level) = stream
        .native
        .get::<SharedParameters>()
        .map(|shared| {
            let params = shared.0.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: params wraps an AVCodecParameters owned by the shared clone; profile and
            // level are plain integers.
            unsafe { ((*params.as_ptr()).profile, (*params.as_ptr()).level) }
        })
        .unwrap_or((-99, -99));
    Some(crate::annexb::format_of(
        kind,
        &stream.extradata,
        profile,
        level,
    ))
}

pub fn input_location(url: &str) -> std::borrow::Cow<'_, str> {
    use std::borrow::Cow;
    match url.strip_prefix("file://") {
        Some(path) => {
            let path = if cfg!(windows) {
                path.strip_prefix('/')
                    .filter(|p| p.get(1..2) == Some(":"))
                    .unwrap_or(path)
            } else {
                path
            };
            Cow::Owned(percent_decode(path))
        }
        None => Cow::Borrowed(url),
    }
}

fn percent_decode(path: &str) -> String {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        let hex = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
        let escaped = (b == b'%')
            .then(|| {
                let hi = bytes.get(i + 1).copied().and_then(hex)?;
                let lo = bytes.get(i + 2).copied().and_then(hex)?;
                Some(hi * 16 + lo)
            })
            .flatten();
        match escaped {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| path.to_string())
}

const NETWORK_READ_TIMEOUT_US: &str = "15000000";

fn is_network_location(location: &str) -> bool {
    location
        .split_once("://")
        .is_some_and(|(scheme, _)| !scheme.eq_ignore_ascii_case("file"))
}

const LIVE_GOP_US: u64 = 960_000;
const LIVE_PMT_REPEAT_US: u64 = 500_000;
const LIVE_MAX_BYTES_PER_SEC: u64 = 2_000_000;

fn live_analyze_us() -> u64 {
    LIVE_GOP_US + LIVE_PMT_REPEAT_US
}

fn live_probe_bytes() -> u64 {
    live_analyze_us() * LIVE_MAX_BYTES_PER_SEC / 1_000_000
}

fn is_live_tuner_location(location: &str) -> bool {
    let Some((scheme, rest)) = location.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    rest.split_once('?').is_some_and(|(_, query)| {
        query
            .split('&')
            .any(|p| p.starts_with("freq=") || p.starts_with("msys="))
    })
}

impl FfmpegDemuxerProvider {
    /// Opens `url`; `interrupt` returning true makes a blocking open or read return at once (FFmpeg's interrupt
    /// callback).
    pub fn open_with_interrupt(
        &self,
        url: &str,
        interrupt: Box<dyn FnMut() -> bool + Send>,
    ) -> Result<Box<dyn Demuxer>, MediaError> {
        init()?;
        let location = input_location(url);
        let location = location.as_ref();
        if location.contains('\0') {
            return Err(MediaError::Open(format!(
                "Failed to open {url}: embedded NUL"
            )));
        }
        let options = open_dictionary(location, &self.network);
        let input =
            ffmpeg::format::input_with_interrupt_and_dictionary(location, interrupt, options)
                .map_err(|e| MediaError::Open(format!("Failed to open {url}: {e}")))?;
        let info = container_info(&input);
        Ok(Box::new(FfmpegDemuxer { input, info }))
    }
}

/// A cache for network sources over FFmpeg, opening them with `network` (gpui-video G2): see
/// [`crate::demux_cache`].
pub fn caching_provider(
    network: NetworkOptions,
    settings: crate::demux_cache::CacheSettings,
) -> crate::demux_cache::CachingDemuxerProvider {
    let ffmpeg = FfmpegDemuxerProvider::with_network(network.clone());
    let opener: Arc<crate::demux_cache::Opener> =
        Arc::new(move |url, interrupt| ffmpeg.open_with_interrupt(url, interrupt));
    let hls = Arc::new(crate::hls::Engine::new(network));
    crate::demux_cache::CachingDemuxerProvider::new(
        opener,
        |url| is_network_location(input_location(url).as_ref()),
        settings,
    )
    .with_front(hls)
}

impl DemuxerProvider for FfmpegDemuxerProvider {
    fn name(&self) -> &str {
        "ffmpeg"
    }

    fn open(&self, url: &str) -> Result<Box<dyn Demuxer>, MediaError> {
        self.open_cancellable(url, Arc::new(AtomicBool::new(false)))
    }

    fn open_cancellable(
        &self,
        url: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn Demuxer>, MediaError> {
        self.open_with_interrupt(url, Box::new(move || cancel.load(Ordering::Acquire)))
    }
}

/// The bytes a [`ByteSourceDemuxerProvider`] hands to FFmpeg. A read may block until data arrives; whoever owns
/// the source must be able to end such a read (return an error) before dropping the player, whose threads are
/// joined on drop.
pub trait ByteSource: std::io::Read + std::io::Seek + Send {}

impl<T: std::io::Read + std::io::Seek + Send> ByteSource for T {}

type OpenSource = dyn Fn(&str) -> std::io::Result<Box<dyn ByteSource>> + Send + Sync;

/// A demuxer over bytes from Rust instead of a URL FFmpeg opens itself (a torrent file being downloaded, say):
/// FFmpeg reads and seeks them through custom I/O (`AVIOContext`), so packets and streams are the same as the
/// [`FfmpegDemuxerProvider`]'s and every FFmpeg decoder takes them.
pub struct ByteSourceDemuxerProvider {
    open: Box<OpenSource>,
}

impl ByteSourceDemuxerProvider {
    /// `open` is called with the player's URL for every open (video, audio, and each reopen) and returns a fresh
    /// source positioned anywhere: FFmpeg seeks it before reading.
    pub fn new(
        open: impl Fn(&str) -> std::io::Result<Box<dyn ByteSource>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            open: Box::new(open),
        }
    }
}

impl DemuxerProvider for ByteSourceDemuxerProvider {
    fn name(&self) -> &str {
        "ffmpeg byte source"
    }

    fn open(&self, url: &str) -> Result<Box<dyn Demuxer>, MediaError> {
        self.open_cancellable(url, Arc::new(AtomicBool::new(false)))
    }

    fn open_cancellable(
        &self,
        url: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn Demuxer>, MediaError> {
        init()?;
        let failed =
            |e: &dyn std::fmt::Display| MediaError::Open(format!("Failed to open {url}: {e}"));
        let source = (self.open)(url).map_err(|e| failed(&e))?;
        let io =
            ffmpeg::format::context::StreamIo::from_read_seek(source).map_err(|e| failed(&e))?;
        // The cancel flag is checked before every read and seek of the source, not during one.
        let input = ffmpeg::format::input_from_stream_with_interrupt(io, None, None, move || {
            cancel.load(Ordering::Acquire)
        })
        .map_err(|e| failed(&e))?;
        let info = container_info(&input);
        Ok(Box::new(FfmpegDemuxer { input, info }))
    }
}

/// Decrypts HLS's `METHOD=AES-128` (AES-128-CBC) in place, with FFmpeg's AES. `whole`: `data` is the whole segment
/// and its PKCS#7 padding comes off (a wrong key shows there); else it's a prefix, decrypted up to its last whole
/// block, for a probe.
pub(crate) fn aes_128_cbc_decrypt(
    key: &[u8; 16],
    iv: &[u8; 16],
    data: &mut Vec<u8>,
    whole: bool,
) -> Result<(), String> {
    if whole && (data.is_empty() || data.len() % 16 != 0) {
        return Err(format!("{} encrypted bytes, not whole blocks", data.len()));
    }
    data.truncate(data.len() / 16 * 16);
    let blocks =
        std::ffi::c_int::try_from(data.len() / 16).map_err(|_| "segment too big".to_owned())?;
    let mut iv = *iv;
    // SAFETY: the context is checked non-null before use and freed once; `key` is 16 bytes (128 bits), and `data`
    // holds `blocks` 16-byte blocks, decrypted in place, which av_aes_crypt allows (dst may equal src); `iv` is 16
    // bytes it updates.
    unsafe {
        let aes = ffi::av_aes_alloc();
        if aes.is_null() {
            return Err("no memory for AES".into());
        }
        let ok = ffi::av_aes_init(aes, key.as_ptr(), 128, 1) >= 0;
        if ok {
            let at = data.as_mut_ptr();
            ffi::av_aes_crypt(aes, at, at, blocks, iv.as_mut_ptr(), 1);
        }
        ffi::av_free(aes.cast());
        if !ok {
            return Err("AES key refused".into());
        }
    }
    if whole {
        let pad = usize::from(data.last().copied().unwrap_or(0));
        let body = data
            .len()
            .checked_sub(pad)
            .filter(|_| (1..=16).contains(&pad));
        match body {
            Some(body)
                if data
                    .get(body..)
                    .is_some_and(|tail| tail.iter().all(|&b| usize::from(b) == pad)) =>
            {
                data.truncate(body);
            }
            _ => return Err("decryption failed (wrong key?)".into()),
        }
    }
    Ok(())
}

/// An MPEG-TS or fMP4 stream read from `source` as it arrives, for lumina's HLS ([`crate::hls`]): the segments of the variant
/// playing, one after another. Each packet comes with its byte position in the stream, which tells the segment it's
/// from. `stop` ends a read that's waiting for bytes.
pub(crate) struct TsStream {
    input: ffmpeg::format::context::Input,
    info: ContainerInfo,
}

impl TsStream {
    pub(crate) fn open(
        source: impl std::io::Read + Send + 'static,
        stop: Arc<AtomicBool>,
    ) -> Result<Self, MediaError> {
        init()?;
        let failed = |e: &dyn std::fmt::Display| MediaError::Open(format!("HLS stream: {e}"));
        let io = ffmpeg::format::context::StreamIo::from_read(source).map_err(|e| failed(&e))?;
        // Enough to find the streams at a segment's start (its keyframe), not seconds of it: the open is the wait.
        let mut options = ffmpeg::Dictionary::new();
        options.set("analyzeduration", "1500000");
        options.set("probesize", "2000000");
        let input = ffmpeg::format::input_from_stream_with_interrupt(
            io,
            Some("stream.ts"),
            Some(options),
            move || stop.load(Ordering::Acquire),
        )
        .map_err(|e| failed(&e))?;
        // Raw AAC or AC-3 segments time themselves in an ID3 tag FFmpeg's demuxers for them don't read.
        let format = input.format().name().to_owned();
        if !(format == "mpegts" || format.starts_with("mov,")) {
            return Err(MediaError::Open(format!("HLS segments in {format}")));
        }
        let info = container_info(&input);
        Ok(Self { input, info })
    }

    pub(crate) fn info(&self) -> &ContainerInfo {
        &self.info
    }

    /// The next packet and its byte position in the stream (`None` at the stream's end).
    pub(crate) fn read(&mut self) -> Result<Option<(Packet, i64)>, MediaError> {
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(&mut self.input) {
            Ok(()) => {
                let position = i64::try_from(packet.position()).unwrap_or(-1);
                Ok(Some((
                    Packet {
                        stream: packet.stream(),
                        pts: packet.pts(),
                        dts: packet.dts(),
                        duration: packet.duration(),
                        keyframe: packet.is_key(),
                        payload: Box::new(FfPacket(packet)),
                    },
                    position,
                )))
            }
            Err(ffmpeg::Error::Eof) => Ok(None),
            Err(e) => Err(MediaError::Decode(format!("read: {e}"))),
        }
    }
}

struct FfmpegDemuxer {
    input: ffmpeg::format::context::Input,
    info: ContainerInfo,
}

impl Demuxer for FfmpegDemuxer {
    fn info(&self) -> &ContainerInfo {
        &self.info
    }

    fn read(&mut self) -> Result<Option<Packet>, MediaError> {
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(&mut self.input) {
            Ok(()) => Ok(Some(Packet {
                stream: packet.stream(),
                pts: packet.pts(),
                dts: packet.dts(),
                duration: packet.duration(),
                keyframe: packet.is_key(),
                payload: Box::new(FfPacket(packet)),
            })),
            Err(ffmpeg::Error::Eof) => Ok(None),
            Err(e) => Err(MediaError::Decode(format!("read: {e}"))),
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        let ts = position.as_micros() as i64;
        self.input
            .seek(ts, ..ts)
            .or_else(|_| self.input.seek(ts, ..))
            .map_err(|e| MediaError::Seek(format!("{e}")))
    }

    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError> {
        // SAFETY: self.input owns an opened AVFormatContext whose streams table has
        // nb_streams valid entries, and discard is a plain field avformat reads per packet.
        unsafe {
            let ctx = self.input.as_mut_ptr();
            for i in 0..(*ctx).nb_streams as usize {
                let stream = *(*ctx).streams.add(i);
                (*stream).discard = if streams.contains(&i) {
                    ffi::AVDiscard::AVDISCARD_DEFAULT
                } else {
                    ffi::AVDiscard::AVDISCARD_ALL
                };
            }
        }
        Ok(())
    }
}

pub struct FfmpegVideoProvider;

impl VideoDecoderProvider for FfmpegVideoProvider {
    fn name(&self) -> &str {
        "ffmpeg-software"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        let id = stream_codec_id(stream)?;
        software_decoder(id)
            .map(|_| ())
            .map_err(|why| format!("{why} ({})", stream.codec))
    }

    fn interlaced(&self, stream: &StreamInfo) -> bool {
        let Ok(params) = parameters_of(stream) else {
            return false;
        };
        // SAFETY: params owns its AVCodecParameters for this borrow; field_order is plain data set by avformat.
        let order = unsafe { (*params.as_ptr()).field_order };
        !matches!(
            order,
            ffmpeg::ffi::AVFieldOrder::AV_FIELD_UNKNOWN
                | ffmpeg::ffi::AVFieldOrder::AV_FIELD_PROGRESSIVE
        )
    }

    fn supports_raw(&self, codec: RawCodec) -> Result<(), String> {
        software_decoder(raw_codec_id(codec)).map(|_| ())
    }

    fn open_raw(&self, spec: &RawVideoSpec) -> Result<RawVideoDecoder, MediaError> {
        init()?;
        let codec = software_decoder(raw_codec_id(spec.codec)).map_err(MediaError::Unsupported)?;
        let mut context = ffmpeg::codec::context::Context::new_with_codec(codec);
        if !spec.extradata.is_empty() {
            context.set_extradata(Some(&spec.extradata));
        }
        if spec.low_latency {
            context.set_flags(ffmpeg::codec::Flags::LOW_DELAY);
            context.set_threading(ffmpeg::threading::Config::kind(
                ffmpeg::threading::Type::None,
            ));
        }
        let decoder = context
            .decoder()
            .video()
            .map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(RawVideoDecoder {
            decoder: Box::new(FfmpegVideoDecode {
                decoder,
                scaler: None,
                time_base: (1, 1_000_000),
                deinterlace: Deinterlace::Off,
                deinterlacer: None,
                filtered: VecDeque::new(),
            }),
            packets: Box::new(FfPacketFactory::new()),
        })
    }

    fn open(
        &self,
        stream: &StreamInfo,
        options: DecoderOptions,
    ) -> Result<Box<dyn VideoDecode>, MediaError> {
        init()?;
        let mut context = ffmpeg::codec::context::Context::from_parameters(parameters_of(stream)?)
            .map_err(|e| MediaError::Open(format!("codec context: {e}")))?;
        let mut threading = ffmpeg::threading::Config::kind(ffmpeg::threading::Type::Frame);
        threading.count = options.threads;
        context.set_threading(threading);
        let decoder = context
            .decoder()
            .video()
            .map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(Box::new(FfmpegVideoDecode {
            decoder,
            scaler: None,
            time_base: stream.time_base,
            deinterlace: options.deinterlace,
            deinterlacer: None,
            filtered: VecDeque::new(),
        }))
    }
}

fn raw_codec_id(codec: RawCodec) -> ffmpeg::codec::Id {
    match codec {
        RawCodec::H264 => ffmpeg::codec::Id::H264,
        RawCodec::H265 => ffmpeg::codec::Id::HEVC,
        RawCodec::Av1 => ffmpeg::codec::Id::AV1,
        RawCodec::Vp9 => ffmpeg::codec::Id::VP9,
    }
}

struct FfPacketFactory {
    reusable: Option<Packet>,
    allocations: Arc<std::sync::atomic::AtomicU64>,
}

impl FfPacketFactory {
    fn new() -> Self {
        Self {
            reusable: None,
            allocations: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    fn fresh(&self, data: &[u8], pts_us: u64, keyframe: bool) -> Packet {
        let mut packet = ffmpeg::Packet::copy(data);
        let ts = i64::try_from(pts_us).ok();
        packet.set_pts(ts);
        packet.set_dts(ts);
        if keyframe {
            packet.set_flags(ffmpeg::codec::packet::Flags::KEY);
        }
        Packet {
            stream: 0,
            pts: ts,
            dts: ts,
            duration: 0,
            keyframe,
            payload: Box::new(FfPacket(packet)),
        }
    }

    fn overwrite_in_place(packet: &mut ffmpeg::Packet, data: &[u8]) -> bool {
        let padding = ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize;
        // SAFETY: the packet owns its AVBufferRef, so buf, its data and its size are valid; the buffer is rewritten only when this packet holds the sole reference, so the decoder cannot still read it, and the copy plus zeroed padding stay inside the buffer size that was just checked.
        unsafe {
            let raw = ffmpeg::packet::Mut::as_mut_ptr(packet);
            let buf = (*raw).buf;
            if buf.is_null() || ffi::av_buffer_get_ref_count(buf) != 1 {
                return false;
            }
            if (*buf).size < data.len() + padding || (*raw).data.is_null() {
                return false;
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), (*raw).data, data.len());
            std::ptr::write_bytes((*raw).data.add(data.len()), 0, padding);
            (*raw).size = data.len() as i32;
        }
        true
    }
}

impl PacketFactory for FfPacketFactory {
    fn packet(&self, data: &[u8], pts_us: u64, keyframe: bool) -> Packet {
        self.fresh(data, pts_us, keyframe)
    }

    fn fill(&mut self, data: &[u8], pts_us: u64, keyframe: bool) -> &Packet {
        let ts = i64::try_from(pts_us).ok();
        let reused = match self.reusable.as_mut() {
            Some(existing) => match existing.payload.as_any_mut().downcast_mut::<FfPacket>() {
                Some(ff) => {
                    if Self::overwrite_in_place(&mut ff.0, data) {
                        ff.0.set_pts(ts);
                        ff.0.set_dts(ts);
                        ff.0.set_flags(if keyframe {
                            ffmpeg::codec::packet::Flags::KEY
                        } else {
                            ffmpeg::codec::packet::Flags::empty()
                        });
                        existing.pts = ts;
                        existing.dts = ts;
                        existing.keyframe = keyframe;
                        true
                    } else {
                        false
                    }
                }
                None => false,
            },
            None => false,
        };
        if !reused {
            self.allocations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.reusable = Some(self.fresh(data, pts_us, keyframe));
        }
        self.reusable
            .as_ref()
            .unwrap_or_else(|| unreachable!("a packet was just stored"))
    }

    fn buffer_allocations(&self) -> u64 {
        self.allocations.load(std::sync::atomic::Ordering::Relaxed)
    }
}

fn needs_hardware_device(decoder_name: &str) -> bool {
    decoder_name == "av1"
}

fn software_decoder(id: ffmpeg::codec::Id) -> Result<ffmpeg::Codec, String> {
    let codec =
        ffmpeg::decoder::find(id).ok_or_else(|| format!("no software decoder built for {id:?}"))?;
    if needs_hardware_device(codec.name()) {
        return Err(format!(
            "the only {id:?} decoder built is {}, which needs a hardware device; build FFmpeg with libdav1d",
            codec.name()
        ));
    }
    Ok(codec)
}

fn stream_codec_id(stream: &StreamInfo) -> Result<ffmpeg::codec::Id, String> {
    let params = parameters_of(stream).map_err(|e| e.to_string())?;
    Ok(params.id())
}

pub fn stream_colour(stream: &StreamInfo) -> Option<crate::colour::ColourInfo> {
    if stream.kind != StreamKind::Video {
        return None;
    }
    let params = parameters_of(stream).ok()?;
    // SAFETY: params owns a valid AVCodecParameters for the duration of this call; the side
    // data array and every entry it points at are owned by it and only read here.
    unsafe {
        let p = params.as_ptr();
        let mut mastering: Option<&[u8]> = None;
        let mut light: Option<&[u8]> = None;
        let mut dovi: Option<&[u8]> = None;
        let count = (*p).nb_coded_side_data.max(0) as usize;
        if !(*p).coded_side_data.is_null() {
            let entries = std::slice::from_raw_parts((*p).coded_side_data, count);
            for e in entries {
                if e.data.is_null() || e.size == 0 || e.size > 4096 {
                    continue;
                }
                let bytes = std::slice::from_raw_parts(e.data, e.size);
                match e.type_ {
                    ffi::AVPacketSideDataType::AV_PKT_DATA_MASTERING_DISPLAY_METADATA => {
                        mastering = Some(bytes)
                    }
                    ffi::AVPacketSideDataType::AV_PKT_DATA_CONTENT_LIGHT_LEVEL => {
                        light = Some(bytes)
                    }
                    ffi::AVPacketSideDataType::AV_PKT_DATA_DOVI_CONF => dovi = Some(bytes),
                    _ => {}
                }
            }
        }
        let range = match (*p).color_range {
            ffi::AVColorRange::AVCOL_RANGE_MPEG => 1,
            ffi::AVColorRange::AVCOL_RANGE_JPEG => 2,
            _ => 0,
        };
        Some(crate::colour_parse::colour_from_stream(
            &crate::colour_parse::StreamColourTags {
                primaries: (*p).color_primaries as u8,
                transfer: (*p).color_trc as u8,
                matrix: (*p).color_space as u8,
                range,
                bit_depth: stream.bit_depth.unwrap_or(8),
                width: stream.width,
                mastering,
                content_light: light,
                dovi_config: dovi,
            },
        ))
    }
}

fn frame_side_data(frame: &ffmpeg::frame::Video) -> crate::colour::FrameColour {
    let mut out = crate::colour::FrameColour::default();
    // SAFETY: frame wraps a valid AVFrame; side_data points at nb_side_data entries owned by
    // it, each with data of the stated size, and all of it is only read here.
    unsafe {
        let f = frame.as_ptr();
        let count = (*f).nb_side_data.max(0) as usize;
        if (*f).side_data.is_null() || count == 0 {
            return out;
        }
        for &entry in std::slice::from_raw_parts((*f).side_data, count.min(64)) {
            if entry.is_null() {
                continue;
            }
            let e = &*entry;
            if e.data.is_null() || e.size == 0 || e.size > 65_536 {
                continue;
            }
            let bytes = std::slice::from_raw_parts(e.data, e.size);
            match e.type_ {
                ffi::AVFrameSideDataType::AV_FRAME_DATA_MASTERING_DISPLAY_METADATA => {
                    out.mastering = crate::colour_parse::parse_ffmpeg_mastering(bytes)
                        .ok()
                        .filter(crate::colour::MasteringDisplay::is_present);
                }
                ffi::AVFrameSideDataType::AV_FRAME_DATA_CONTENT_LIGHT_LEVEL => {
                    out.content_light = crate::colour_parse::parse_ffmpeg_content_light(bytes).ok();
                }
                ffi::AVFrameSideDataType::AV_FRAME_DATA_DOVI_RPU_BUFFER => {
                    let body = if bytes.first() == Some(&0x19) {
                        &bytes[1..]
                    } else {
                        bytes
                    };
                    out.dolby_vision_rpu = crate::colour_parse::parse_rpu_header(body).ok();
                }
                _ => {}
            }
        }
    }
    out
}

struct FfmpegVideoDecode {
    decoder: ffmpeg::decoder::Video,
    scaler: Option<ffmpeg::software::scaling::Context>,
    time_base: (i32, i32),
    deinterlace: Deinterlace,
    /// Built at the first frame it applies to; dropped on a flush (seek) so no old field reaches the new place.
    deinterlacer: Option<Deinterlacer>,
    /// Frames out of the deinterlacer, in order, before the decoder's next.
    filtered: VecDeque<ffmpeg::frame::Video>,
}

/// FFmpeg's bwdif (VLC's and mpv's usual choice), one frame out per frame in, for frames of one format and size.
struct Deinterlacer {
    graph: ffmpeg::filter::Graph,
    input: (ffmpeg::format::Pixel, u32, u32),
}

impl Deinterlacer {
    fn new(frame: &ffmpeg::frame::Video, time_base: (i32, i32)) -> Result<Self, MediaError> {
        let filter_error = |e: ffmpeg::Error| MediaError::Decode(format!("deinterlacer: {e}"));
        let mut graph = ffmpeg::filter::Graph::new();
        let aspect = frame.aspect_ratio();
        let (aspect_num, aspect_den) = if aspect.numerator() > 0 && aspect.denominator() > 0 {
            (aspect.numerator(), aspect.denominator())
        } else {
            (1, 1)
        };
        let args = format!(
            "video_size={}x{}:pix_fmt={}:time_base={}/{}:pixel_aspect={aspect_num}/{aspect_den}",
            frame.width(),
            frame.height(),
            ffmpeg::ffi::AVPixelFormat::from(frame.format()) as i32,
            time_base.0,
            time_base.1.max(1),
        );
        let (Some(buffer), Some(sink)) = (
            ffmpeg::filter::find("buffer"),
            ffmpeg::filter::find("buffersink"),
        ) else {
            return Err(MediaError::Unsupported(
                "FFmpeg has no buffer filters".into(),
            ));
        };
        graph.add(&buffer, "in", &args).map_err(filter_error)?;
        graph.add(&sink, "out", "").map_err(filter_error)?;
        graph
            .output("in", 0)
            .and_then(|p| p.input("out", 0))
            .and_then(|p| p.parse("bwdif=mode=send_frame:parity=auto:deint=all"))
            .map_err(filter_error)?;
        graph.validate().map_err(filter_error)?;
        Ok(Self {
            graph,
            input: (frame.format(), frame.width(), frame.height()),
        })
    }

    /// Gives it `frame` (or the end, with `None`) and moves what it has ready to `out`.
    fn run(
        &mut self,
        frame: Option<&ffmpeg::frame::Video>,
        out: &mut VecDeque<ffmpeg::frame::Video>,
    ) -> Result<(), MediaError> {
        let filter_error = |e: ffmpeg::Error| MediaError::Decode(format!("deinterlacer: {e}"));
        let Some(mut source) = self.graph.get("in") else {
            return Err(MediaError::Decode("deinterlacer has no input".into()));
        };
        match frame {
            Some(frame) => source.source().add(frame).map_err(filter_error)?,
            None => source.source().flush().map_err(filter_error)?,
        }
        let Some(mut sink) = self.graph.get("out") else {
            return Err(MediaError::Decode("deinterlacer has no output".into()));
        };
        loop {
            let mut filtered = ffmpeg::frame::Video::empty();
            match sink.sink().frame(&mut filtered) {
                Ok(()) => out.push_back(filtered),
                Err(ffmpeg::Error::Eof) => return Ok(()),
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                    return Ok(())
                }
                Err(e) => return Err(filter_error(e)),
            }
        }
    }
}

// SAFETY: the decoder and scaler are owned by this value alone and are only used
// through &mut self, so moving it to another thread cannot alias them.
unsafe impl Send for FfmpegVideoDecode {}

impl FfmpegVideoDecode {
    /// A decoded (or deinterlaced) frame as lumina's.
    fn item(&mut self, frame: &ffmpeg::frame::Video) -> Result<Receive<DecodedVideo>, MediaError> {
        let ts = frame.timestamp().or(frame.pts()).unwrap_or(0);
        let pts = ticks_to_duration(ts, self.time_base).unwrap_or(Duration::ZERO);
        Ok(Receive::Item(DecodedVideo {
            pts,
            side: frame_side_data(frame),
            frame: DecodedFrame::Cpu(self.convert(frame)?),
        }))
    }

    /// Ends the deinterlacer, if any: the frame it holds for its neighbour comes out into `filtered`.
    fn end_deinterlacer(&mut self) -> Result<(), MediaError> {
        match self.deinterlacer.take() {
            Some(mut d) => d.run(None, &mut self.filtered),
            None => Ok(()),
        }
    }

    fn convert(&mut self, frame: &ffmpeg::frame::Video) -> Result<CpuFrame, MediaError> {
        match frame.format() {
            // yuvj420p is yuv420p in full range; copy_planes carries the range on the frame.
            ffmpeg::format::Pixel::YUV420P | ffmpeg::format::Pixel::YUVJ420P => {
                Ok(copy_planes(frame, PixelFormat::Yuv420p, 3))
            }
            ffmpeg::format::Pixel::NV12 => Ok(copy_planes(frame, PixelFormat::Nv12, 2)),
            ffmpeg::format::Pixel::YUV420P10LE => Ok(copy_planes(frame, PixelFormat::Yuv420p10, 3)),
            ffmpeg::format::Pixel::P010LE => Ok(copy_planes(frame, PixelFormat::P010, 2)),
            src => {
                let (width, height) = (frame.width(), frame.height());
                let stale = self.scaler.as_ref().is_none_or(|s| {
                    let i = s.input();
                    i.format != src || i.width != width || i.height != height
                });
                if stale {
                    self.scaler = Some(
                        ffmpeg::software::scaling::Context::get(
                            src,
                            width,
                            height,
                            ffmpeg::format::Pixel::RGBA,
                            width,
                            height,
                            ffmpeg::software::scaling::Flags::BILINEAR,
                        )
                        .map_err(|e| MediaError::Decode(format!("scaler: {e}")))?,
                    );
                }
                let Some(scaler) = self.scaler.as_mut() else {
                    return Err(MediaError::Decode("scaler missing".into()));
                };
                let mut out = ffmpeg::frame::Video::empty();
                scaler
                    .run(frame, &mut out)
                    .map_err(|e| MediaError::Decode(format!("scale: {e}")))?;
                Ok(copy_planes(&out, PixelFormat::Rgba, 1))
            }
        }
    }
}

fn copy_planes(frame: &ffmpeg::frame::Video, format: PixelFormat, planes: usize) -> CpuFrame {
    let planes = (0..planes)
        .map(|i| {
            let stride = frame.stride(i);
            let rows = frame.plane_height(i) as usize;
            let row_bytes = match format {
                PixelFormat::Rgba | PixelFormat::Bgra => frame.width() as usize * 4,
                PixelFormat::Rgb24 => frame.width() as usize * 3,
                PixelFormat::Nv12 if i == 1 => frame.plane_width(i) as usize * 2,
                PixelFormat::P010 if i == 1 => frame.plane_width(i) as usize * 4,
                PixelFormat::P010 | PixelFormat::Yuv420p10 => frame.plane_width(i) as usize * 2,
                _ => frame.plane_width(i) as usize,
            };
            let data = frame.data(i);
            let mut out = Vec::with_capacity(row_bytes * rows);
            for y in 0..rows {
                let start = y * stride;
                if let Some(row) = data.get(start..start + row_bytes) {
                    out.extend_from_slice(row);
                }
            }
            Plane {
                data: out,
                stride: row_bytes,
            }
        })
        .collect();
    CpuFrame {
        full_range: frame.color_range() == ffmpeg::color::Range::JPEG,
        ..CpuFrame::new(format, frame.width(), frame.height(), planes)
    }
}

impl VideoDecode for FfmpegVideoDecode {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError> {
        self.decoder
            .send_packet(ff_packet(packet)?)
            .map_err(|e| MediaError::Decode(format!("send packet: {e}")))
    }

    fn drain(&mut self) {
        self.decoder.send_eof().ok();
    }

    fn set_hurry(&mut self, hurry: bool) {
        let (frames, filter) = if hurry {
            (
                ffi::AVDiscard::AVDISCARD_NONREF,
                ffi::AVDiscard::AVDISCARD_ALL,
            )
        } else {
            (
                ffi::AVDiscard::AVDISCARD_DEFAULT,
                ffi::AVDiscard::AVDISCARD_DEFAULT,
            )
        };
        // SAFETY: the decoder owns an opened AVCodecContext; skip_frame and skip_loop_filter are plain fields the
        // decoder reads per frame, set here on the thread that decodes.
        unsafe {
            let ctx = self.decoder.as_mut_ptr();
            (*ctx).skip_frame = frames;
            (*ctx).skip_loop_filter = filter;
        }
    }

    fn receive(&mut self) -> Result<Receive<DecodedVideo>, MediaError> {
        loop {
            if let Some(frame) = self.filtered.pop_front() {
                return self.item(&frame);
            }
            let mut frame = ffmpeg::frame::Video::empty();
            match self.decoder.receive_frame(&mut frame) {
                Ok(()) => {
                    let applies = match self.deinterlace {
                        Deinterlace::Off => false,
                        Deinterlace::Auto => frame.is_interlaced(),
                        Deinterlace::On => true,
                    };
                    if !applies {
                        // The frame held back for its neighbour comes out first, in order.
                        self.end_deinterlacer()?;
                        if self.filtered.is_empty() {
                            return self.item(&frame);
                        }
                        self.filtered.push_back(frame);
                        continue;
                    }
                    let same = self.deinterlacer.as_ref().is_some_and(|d| {
                        d.input == (frame.format(), frame.width(), frame.height())
                    });
                    if !same {
                        self.end_deinterlacer()?;
                        self.deinterlacer = Some(Deinterlacer::new(&frame, self.time_base)?);
                    }
                    if let Some(d) = self.deinterlacer.as_mut() {
                        d.run(Some(&frame), &mut self.filtered)?;
                    }
                }
                Err(ffmpeg::Error::Eof) => {
                    if self.deinterlacer.is_none() {
                        return Ok(Receive::Finished);
                    }
                    self.end_deinterlacer()?;
                }
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                    return Ok(Receive::NeedInput)
                }
                Err(e) => return Err(MediaError::Decode(format!("decode: {e}"))),
            }
        }
    }

    fn flush(&mut self) {
        self.decoder.flush();
        self.deinterlacer = None;
        self.filtered.clear();
    }
}

pub struct FfmpegAudioProvider;

impl AudioDecoderProvider for FfmpegAudioProvider {
    fn name(&self) -> &str {
        "ffmpeg"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        let id = stream_codec_id(stream)?;
        ffmpeg::decoder::find(id)
            .map(|_| ())
            .ok_or_else(|| format!("no audio decoder built for {}", stream.codec))
    }

    fn open(
        &self,
        stream: &StreamInfo,
        output: AudioOutput,
    ) -> Result<Box<dyn AudioDecode>, MediaError> {
        init()?;
        let context = ffmpeg::codec::context::Context::from_parameters(parameters_of(stream)?)
            .map_err(|e| MediaError::Open(format!("codec context: {e}")))?;
        let decoder = context
            .decoder()
            .audio()
            .map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(Box::new(FfmpegAudioDecode {
            decoder,
            resampler: None,
            output: AudioOutput {
                channels: supported_output_channels(output.channels),
                ..output
            },
            time_base: stream.time_base,
            next_pts: None,
        }))
    }
}

struct FfmpegAudioDecode {
    decoder: ffmpeg::decoder::Audio,
    resampler: Option<ffmpeg::software::resampling::Context>,
    output: AudioOutput,
    time_base: (i32, i32),
    next_pts: Option<i64>,
}

// SAFETY: the decoder and resampler are owned by this value alone and are only used
// through &mut self, so moving it to another thread cannot alias them.
unsafe impl Send for FfmpegAudioDecode {}

impl FfmpegAudioDecode {
    fn output_layout(&self) -> ffmpeg::ChannelLayout {
        ffmpeg_layout(self.output.channels)
    }

    fn ensure_resampler(&mut self, frame: &ffmpeg::frame::Audio) -> Result<(), MediaError> {
        let stale = self.resampler.as_ref().is_none_or(|r| {
            let i = r.input();
            i.format != frame.format()
                || i.rate != frame.rate()
                || i.channel_layout != frame.channel_layout()
        });
        if stale {
            let layout = self.output_layout();
            self.resampler = Some(
                ffmpeg::software::resampling::Context::get(
                    frame.format(),
                    frame.channel_layout(),
                    frame.rate(),
                    ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
                    layout,
                    self.output.sample_rate,
                )
                .map_err(|e| MediaError::Decode(format!("resampler: {e}")))?,
            );
        }
        Ok(())
    }
}

impl FfmpegAudioDecode {
    fn flush_resampler_tail(&mut self) -> Option<AudioSamples> {
        let mut resampler = self.resampler.take()?;
        let layout = self.output_layout();
        let capacity = resampler.delay().map_or(0, |d| d.output.max(0) as usize) + 64;
        let mut out = ffmpeg::frame::Audio::new(
            ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
            capacity,
            layout,
        );
        resampler.flush(&mut out).ok()?;
        let channels = self.output.channels.max(1) as usize;
        let wanted = out.samples() * channels;
        if wanted == 0 {
            return None;
        }
        let data: Vec<f32> = out
            .data(0)
            .as_chunks::<4>()
            .0
            .iter()
            .take(wanted)
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        let pts = self
            .next_pts
            .and_then(|t| ticks_to_duration(t, self.time_base))
            .unwrap_or(Duration::ZERO);
        Some(AudioSamples {
            data,
            sample_rate: self.output.sample_rate,
            channels: self.output.channels,
            pts,
        })
    }
}

impl AudioDecode for FfmpegAudioDecode {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError> {
        self.decoder
            .send_packet(ff_packet(packet)?)
            .map_err(|e| MediaError::Decode(format!("send packet: {e}")))
    }

    fn drain(&mut self) {
        self.decoder.send_eof().ok();
    }

    fn receive(&mut self) -> Result<Receive<AudioSamples>, MediaError> {
        let mut frame = ffmpeg::frame::Audio::empty();
        match self.decoder.receive_frame(&mut frame) {
            Ok(()) => {
                self.ensure_resampler(&frame)?;
                let layout = self.output_layout();
                let Some(resampler) = self.resampler.as_mut() else {
                    return Err(MediaError::Decode("resampler missing".into()));
                };
                let capacity = (frame.samples() as u64 * self.output.sample_rate as u64
                    / frame.rate().max(1) as u64) as usize
                    + resampler.delay().map_or(0, |d| d.output.max(0) as usize)
                    + 64;
                let mut out = ffmpeg::frame::Audio::new(
                    ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
                    capacity,
                    layout,
                );
                resampler
                    .run(&frame, &mut out)
                    .map_err(|e| MediaError::Decode(format!("resample: {e}")))?;
                let channels = self.output.channels.max(1) as usize;
                let wanted = out.samples() * channels;
                let data: Vec<f32> = out
                    .data(0)
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(wanted)
                    .map(|b| f32::from_ne_bytes(*b))
                    .collect();
                let ts = frame.pts().unwrap_or(0);
                self.next_pts = Some(ts + frame.samples() as i64);
                Ok(Receive::Item(AudioSamples {
                    data,
                    sample_rate: self.output.sample_rate,
                    channels: self.output.channels,
                    pts: ticks_to_duration(ts, self.time_base).unwrap_or(Duration::ZERO),
                }))
            }
            Err(ffmpeg::Error::Eof) => match self.flush_resampler_tail() {
                Some(tail) => Ok(Receive::Item(tail)),
                None => Ok(Receive::Finished),
            },
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                Ok(Receive::NeedInput)
            }
            Err(e) => Err(MediaError::Decode(format!("decode: {e}"))),
        }
    }

    fn flush(&mut self) {
        self.decoder.flush();
        self.resampler = None;
        self.next_pts = None;
    }

    fn set_output_rate(&mut self, sample_rate: u32) {
        self.output.sample_rate = sample_rate.max(1);
        self.resampler = None;
    }

    fn set_output_channels(&mut self, channels: u16) {
        self.output.channels = supported_output_channels(channels);
        self.resampler = None;
    }
}

fn supported_output_channels(channels: u16) -> u16 {
    crate::audio_passthrough::ChannelLayout::largest_within(channels).channels()
}

fn ffmpeg_layout(channels: u16) -> ffmpeg::ChannelLayout {
    match supported_output_channels(channels) {
        1 => ffmpeg::ChannelLayout::MONO,
        6 => ffmpeg::ChannelLayout::_5POINT1,
        8 => ffmpeg::ChannelLayout::_7POINT1,
        _ => ffmpeg::ChannelLayout::STEREO,
    }
}

pub struct FfmpegSubtitleProvider;

impl SubtitleDecoderProvider for FfmpegSubtitleProvider {
    fn name(&self) -> &str {
        "ffmpeg"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        if stream.bitmap_subtitle {
            return Err("bitmap subtitles cannot be drawn as text".into());
        }
        let id = stream_codec_id(stream)?;
        ffmpeg::decoder::find(id)
            .map(|_| ())
            .ok_or_else(|| format!("no subtitle decoder built for {}", stream.codec))
    }

    fn open(&self, stream: &StreamInfo) -> Result<Box<dyn SubtitleDecode>, MediaError> {
        init()?;
        let mut context = ffmpeg::codec::context::Context::from_parameters(parameters_of(stream)?)
            .map_err(|e| MediaError::Open(format!("codec context: {e}")))?;
        // The packets' clock: decoders that time a cue from several packets (closed captions) need it, and every
        // subtitle's pts is set from it.
        // SAFETY: context owns an allocated AVCodecContext not yet opened; pkt_timebase is a plain field.
        unsafe {
            (*context.as_mut_ptr()).pkt_timebase = ffi::AVRational {
                num: stream.time_base.0,
                den: stream.time_base.1,
            };
        }
        let captions = stream.codec == "eia_608";
        let opened = if captions {
            // Live captions: each change of the screen as it happens (otherwise a caption comes out only when the
            // next one replaces it, seconds after it should show).
            let mut options = ffmpeg::Dictionary::new();
            options.set("real_time", "1");
            let codec = ffmpeg::decoder::find(ffmpeg::codec::Id::EIA_608)
                .ok_or_else(|| MediaError::Unsupported("no closed caption decoder built".into()))?;
            context
                .decoder()
                .open_as_with(codec, options)
                .and_then(ffmpeg::codec::decoder::Opened::subtitle)
        } else {
            context.decoder().subtitle()
        };
        let decoder = opened.map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(Box::new(FfmpegSubtitleDecode {
            decoder,
            time_base: stream.time_base,
            captions,
        }))
    }
}

/// A subtitle starts at most this long before the packet that completes it.
const MAX_CUE_LEAD: Duration = Duration::from_secs(60);

/// A closed caption shows at most this long without a change.
const MAX_CAPTION: Duration = Duration::from_secs(15);

struct FfmpegSubtitleDecode {
    decoder: ffmpeg::decoder::Subtitle,
    time_base: (i32, i32),
    /// Closed captions in real time: each cue lasts until the next (an empty cue is a clear).
    captions: bool,
}

// SAFETY: the decoder is owned by this value alone and is only used through &mut self.
unsafe impl Send for FfmpegSubtitleDecode {}

struct SubtitleGuard(ffmpeg::Subtitle);

impl SubtitleGuard {
    fn new() -> Self {
        Self(ffmpeg::Subtitle::new())
    }
}

impl Drop for SubtitleGuard {
    fn drop(&mut self) {
        // SAFETY: the guard owns the AVSubtitle, which was either zeroed or filled by avcodec_decode_subtitle2, and avsubtitle_free accepts both.
        unsafe { ffi::avsubtitle_free(self.0.as_mut_ptr()) };
    }
}

impl SubtitleDecode for FfmpegSubtitleDecode {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<SubtitleCue>, MediaError> {
        let ff = ff_packet(packet)?;
        let mut guard = SubtitleGuard::new();
        let sub = &mut guard.0;
        if !self.decoder.decode(ff, sub).unwrap_or(false) {
            return Ok(Vec::new());
        }
        // The subtitle's own start (µs) when the decoder gives one, else its packet's. A start long before its packet
        // is a caption joined halfway (FFmpeg's caption decoder then says 0): it's timed from the packet.
        let at_packet = packet
            .pts
            .and_then(|p| ticks_to_duration(p, self.time_base));
        let own = sub
            .pts()
            .and_then(|p| u64::try_from(p).ok())
            .map(Duration::from_micros)
            .filter(|own| at_packet.is_none_or(|at| at.saturating_sub(*own) < MAX_CUE_LEAD));
        let joined_halfway = own.is_none() && sub.pts().is_some();
        // Real-time captions are stamped with the change before; the packet that changed the screen has the time.
        let base = if self.captions {
            at_packet.or(own)
        } else {
            own.or(at_packet)
        }
        .unwrap_or(Duration::ZERO);
        let start = base + Duration::from_millis(sub.start() as u64);
        let end = if self.captions {
            start + MAX_CAPTION
        } else if sub.end() > sub.start() && !joined_halfway {
            base + Duration::from_millis(sub.end() as u64)
        } else if packet.duration > 0 {
            start
                + ticks_to_duration(packet.duration, self.time_base)
                    .unwrap_or(Duration::from_secs(3))
        } else {
            start + Duration::from_secs(3)
        };
        let mut cues = Vec::new();
        for rect in sub.rects() {
            let text = match rect {
                ffmpeg::codec::subtitle::Rect::Text(t) => t.get().to_string(),
                ffmpeg::codec::subtitle::Rect::Ass(a) => ass_text(a.get()),
                _ => continue,
            };
            if !crate::media_info::strip_markup(&text).is_empty() {
                cues.push(SubtitleCue { start, end, text });
            }
        }
        if self.captions && cues.is_empty() {
            cues.push(SubtitleCue {
                start,
                end: start,
                text: String::new(),
            });
        }
        Ok(cues)
    }
}

fn ass_text(line: &str) -> String {
    let body = line.splitn(9, ',').nth(8).unwrap_or(line);
    let mut out = String::new();
    let mut in_override = false;
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' => in_override = true,
            '}' => in_override = false,
            '\\' if !in_override => match chars.peek() {
                Some('N') | Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                // A hard space: captions indent with them; the indent goes below.
                Some('h') => {
                    chars.next();
                    out.push(' ');
                }
                _ => out.push(c),
            },
            c if !in_override => out.push(c),
            _ => {}
        }
    }
    out.lines().map(str::trim).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    fn streams_with_parameters(
        file: &std::path::Path,
        analyze_us: u64,
        probe_bytes: u64,
    ) -> (usize, usize) {
        let mut options = ffmpeg::Dictionary::new();
        options.set("analyzeduration", &analyze_us.to_string());
        options.set("probesize", &probe_bytes.to_string());
        let input = ffmpeg::format::input_with_dictionary(file, options).expect("open");
        let video = input
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg::media::Type::Video)
            .filter(|s| {
                ffmpeg::codec::context::Context::from_parameters(s.parameters())
                    .ok()
                    .and_then(|c| c.decoder().video().ok())
                    .is_some_and(|v| v.width() > 0)
            })
            .count();
        let audio = input
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg::media::Type::Audio)
            .filter(|s| {
                ffmpeg::codec::context::Context::from_parameters(s.parameters())
                    .ok()
                    .and_then(|c| c.decoder().audio().ok())
                    .is_some_and(|a| a.rate() > 0)
            })
            .count();
        (video, audio)
    }

    fn late_audio_ts(late_secs: f64) -> Option<std::path::PathBuf> {
        let path =
            std::env::temp_dir().join(format!("lumina-live-probe-{}.ts", std::process::id()));
        let ok = std::process::Command::new("ffmpeg")
            .args(["-loglevel", "error", "-y"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=25:duration=6",
            ])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=6"])
            .args([
                "-itsoffset",
                &late_secs.to_string(),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=880:duration=5",
            ])
            .args(["-map", "0:v", "-map", "1:a", "-map", "2:a"])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-g",
                "24",
                "-c:a",
                "mp2",
                "-f",
                "mpegts",
            ])
            .arg(&path)
            .status()
            .ok()?
            .success();
        ok.then_some(path)
    }

    #[test]
    fn the_live_probe_still_finds_a_second_audio_track_that_starts_a_pmt_repeat_after_the_first_key_frame(
    ) {
        let Some(file) = late_audio_ts(1.2) else {
            eprintln!("skipped: no ffmpeg");
            return;
        };
        ffmpeg::init().unwrap();
        let found =
            streams_with_parameters(&file, super::live_analyze_us(), super::live_probe_bytes());
        let too_short = streams_with_parameters(&file, 500_000, 500_000);
        let _ = std::fs::remove_file(&file);
        assert_eq!(
            found,
            (1, 2),
            "derived probe {} us",
            super::live_analyze_us()
        );
        assert!(
            too_short.1 < 2,
            "a 0.5 s probe should miss the late track: {too_short:?}"
        );
    }

    #[test]
    fn the_live_probe_is_one_gop_plus_the_longest_pmt_repeat() {
        assert_eq!(super::live_analyze_us(), 1_460_000);
        assert_eq!(super::live_probe_bytes(), 2_920_000);
    }

    #[test]
    fn a_tuner_url_gets_the_short_live_probe_and_a_file_or_server_url_does_not() {
        use super::is_live_tuner_location as live;
        assert!(live("http://10.0.0.2:8875/?src=1&freq=10773&msys=dvbs2"));
        assert!(!live("http://media.example/Videos/1/stream?static=true"));
        assert!(!live("https://10.0.0.2/?freq=1&msys=dvbs2"));
        assert!(!live("file:///a.ts"));
        assert!(!live("/tmp/a.ts"));
    }

    use super::*;

    /// Every frame of `file`'s best video stream, decoded with `deinterlace`, with its time.
    fn decode_all(file: &str, deinterlace: Deinterlace) -> Vec<(Duration, CpuFrame)> {
        let path = format!("{}/tests/fixtures/{file}", env!("CARGO_MANIFEST_DIR"));
        let mut demuxer = FfmpegDemuxerProvider::default().open(&path).expect("open");
        let stream = demuxer
            .info()
            .best(StreamKind::Video)
            .expect("video")
            .clone();
        demuxer.set_active_streams(&[stream.index]).expect("active");
        let options = DecoderOptions {
            threads: 1,
            deinterlace,
        };
        let mut decoder = FfmpegVideoProvider.open(&stream, options).expect("decoder");
        let mut frames = Vec::new();
        let take = |decoder: &mut Box<dyn VideoDecode>, frames: &mut Vec<(Duration, CpuFrame)>| loop {
            match decoder.receive().expect("decodes") {
                Receive::Item(DecodedVideo {
                    pts,
                    frame: DecodedFrame::Cpu(cpu),
                    ..
                }) => frames.push((pts, cpu)),
                Receive::Item(_) => panic!("software frames are on the CPU"),
                Receive::NeedInput | Receive::Finished => return,
            }
        };
        while let Some(packet) = demuxer.read().expect("reads") {
            if packet.stream == stream.index {
                decoder.send(&packet).expect("sends");
                take(&mut decoder, &mut frames);
            }
        }
        decoder.drain();
        take(&mut decoder, &mut frames);
        frames
    }

    /// How much neighbouring rows disagree with the rows between them (interlacing's comb), averaged over the luma.
    fn combing(frame: &CpuFrame) -> f64 {
        let plane = &frame.planes[0];
        let (w, h) = (frame.width as usize, frame.height as usize);
        let row = |y: usize| &plane.data[y * plane.stride..y * plane.stride + w];
        let mut total = 0.0;
        for y in 1..h - 1 {
            for x in 0..w {
                let between = (f64::from(row(y - 1)[x]) + f64::from(row(y + 1)[x])) / 2.0;
                total += (f64::from(row(y)[x]) - between).abs();
            }
        }
        total / ((h - 2) * w) as f64
    }

    /// Fixture: `ffmpeg -f lavfi -i testsrc2=size=320x240:rate=50 -t 1 -vf
    /// "tinterlace=mode=interleave_top,setfield=tff" -c:v libx264 -preset veryfast -crf 18 -flags +ildct+ilme
    /// -x264-params tff=1 -pix_fmt yuv420p interlaced_h264.mkv`: 25 interlaced frames of moving pictures, each
    /// weaving two moments.
    #[test]
    fn deinterlacing_takes_the_comb_out_of_interlaced_frames_and_keeps_them_all() {
        assert!(FfmpegVideoProvider.interlaced(&video_stream("interlaced_h264.mkv")));
        assert!(!FfmpegVideoProvider.interlaced(&video_stream("counter_h264.mkv")));
        let woven = decode_all("interlaced_h264.mkv", Deinterlace::Off);
        let clean = decode_all("interlaced_h264.mkv", Deinterlace::On);
        let auto = decode_all("interlaced_h264.mkv", Deinterlace::Auto);
        assert_eq!(woven.len(), 25);
        assert_eq!(
            clean.len(),
            woven.len(),
            "one frame out per frame in, the last one included"
        );
        assert_eq!(auto.len(), woven.len());
        let times =
            |frames: &[(Duration, CpuFrame)]| frames.iter().map(|(t, _)| *t).collect::<Vec<_>>();
        assert_eq!(times(&clean), times(&woven), "the same times");
        let comb = |frames: &[(Duration, CpuFrame)]| {
            frames.iter().map(|(_, f)| combing(f)).sum::<f64>() / frames.len() as f64
        };
        let (before, after, auto_after) = (comb(&woven), comb(&clean), comb(&auto));
        eprintln!("combing: {before:.2} woven, {after:.2} deinterlaced, {auto_after:.2} auto");
        assert!(after < before / 2.0, "{before:.2} -> {after:.2}");
        assert!(
            (auto_after - after).abs() < 0.01,
            "Auto deinterlaces frames flagged interlaced"
        );
        // Auto leaves progressive video alone: the same pixels as off.
        let progressive = decode_all("counter_h264.mkv", Deinterlace::Off);
        let auto_progressive = decode_all("counter_h264.mkv", Deinterlace::Auto);
        assert_eq!(progressive.len(), auto_progressive.len());
        assert!(progressive
            .iter()
            .zip(&auto_progressive)
            .all(|((_, a), (_, b))| a.planes[0].data == b.planes[0].data));
    }

    /// Fixture: `ffmpeg -f lavfi -i testsrc=size=320x180:rate=25 -f lavfi -i smptebars=size=160x90:rate=25 -map 0
    /// -map 1 -t 1 -c:v libx264 -preset veryfast -pix_fmt yuv420p two_video_streams.mkv`.
    #[test]
    fn the_video_stream_asked_for_is_chosen_when_its_a_video_stream() {
        let path = format!(
            "{}/tests/fixtures/two_video_streams.mkv",
            env!("CARGO_MANIFEST_DIR")
        );
        let demuxer = FfmpegDemuxerProvider::default().open(&path).expect("open");
        let info = demuxer.info();
        let size = |asked| {
            crate::media_decoder::chosen_video_stream(info, asked)
                .map(|s| (s.index, s.width, s.height))
        };
        assert_eq!(size(None), Some((0, 320, 180)), "the best");
        assert_eq!(size(Some(1)), Some((1, 160, 90)));
        assert_eq!(
            size(Some(7)),
            Some((0, 320, 180)),
            "no such stream: the best"
        );
    }

    fn video_stream(file: &str) -> StreamInfo {
        let path = format!("{}/tests/fixtures/{file}", env!("CARGO_MANIFEST_DIR"));
        let demuxer = FfmpegDemuxerProvider::default().open(&path).expect("open");
        let info = demuxer.info().clone();
        info.best(StreamKind::Video).expect("video").clone()
    }

    #[test]
    fn the_video_format_comes_from_the_container_without_a_video_decoder() {
        use crate::annexb::VideoFormat;
        let h264 = video_format(&video_stream("counter_h264.mkv")).unwrap();
        assert_eq!(
            h264,
            VideoFormat {
                profile_idc: Some(100),
                level_idc: Some(20),
                chroma_format_idc: Some(1),
                bit_depth: Some(8),
            }
        );
        let hevc = video_format(&video_stream("counter_hevc_10bit.mkv")).unwrap();
        assert_eq!(hevc.profile_idc, Some(2));
        assert_eq!(hevc.chroma_format_idc, Some(1));
        assert_eq!(hevc.bit_depth, Some(10));
        assert!(hevc.level_idc.is_some_and(|l| l > 0));
    }

    #[test]
    fn file_urls_become_plain_paths() {
        assert_eq!(input_location("http://h/x.m3u8"), "http://h/x.m3u8");
        assert_eq!(input_location("/tmp/a.mp4"), "/tmp/a.mp4");
        if cfg!(windows) {
            assert_eq!(input_location("file://C:\\v\\a.mp4"), "C:\\v\\a.mp4");
            assert_eq!(input_location("file:///C:/v/a.mp4"), "C:/v/a.mp4");
        } else {
            assert_eq!(input_location("file:///tmp/a.mp4"), "/tmp/a.mp4");
        }
    }

    #[test]
    fn web_sources_get_checked_tls_the_whitelist_and_clean_headers() {
        let network = NetworkOptions {
            referer: Some("http://site.example/\r\nX-Evil: 1".into()),
            user_agent: Some("é".repeat(400)),
            verify_tls: true,
        };
        let options = open_options("https://tv.example/live.m3u8", &network);
        let get = |key: &str| {
            options
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.clone())
        };
        assert_eq!(get("tls_verify").as_deref(), Some("1"));
        assert_eq!(
            get("protocol_whitelist").as_deref(),
            Some(NETWORK_PROTOCOLS)
        );
        assert!(
            !NETWORK_PROTOCOLS.split(',').any(|p| p == "file"),
            "never local files"
        );
        assert_eq!(
            get("extension_picky").as_deref(),
            Some("0"),
            "segments without an extension, held to the web protocols"
        );
        assert_eq!(
            get("referer").as_deref(),
            Some("http://site.example/X-Evil: 1"),
            "no line breaks"
        );
        let agent = get("user_agent").expect("sent");
        assert!(
            agent.len() <= HEADER_MAX && agent.chars().all(|c| c == 'é'),
            "cut on a character boundary"
        );
        // Open anyway: unchecked, only when asked.
        let unchecked = NetworkOptions {
            verify_tls: false,
            ..NetworkOptions::default()
        };
        let options = open_options("https://tv.example/a.ts", &unchecked);
        assert!(options.contains(&("tls_verify", "0".to_string())));
        assert!(
            !options
                .iter()
                .any(|(k, _)| *k == "referer" || *k == "user_agent"),
            "no empty headers"
        );
        // Other network protocols keep theirs; files get nothing.
        assert!(!open_options("rtmp://h/live", &NetworkOptions::default())
            .iter()
            .any(|(k, _)| *k == "protocol_whitelist" || *k == "extension_picky"));
        assert!(open_options("/tmp/a.mp4", &network).is_empty());
        assert!(open_options("file:///tmp/a.mp4", &network).is_empty());
    }

    #[test]
    fn only_network_locations_get_a_read_timeout() {
        assert!(is_network_location("http://h/a.mp4"));
        assert!(is_network_location("https://h/a.m3u8"));
        assert!(is_network_location("rtmp://h/live"));
        assert!(!is_network_location("file:///tmp/a.mp4"));
        assert!(!is_network_location("/tmp/a.mp4"));
        assert!(!is_network_location("C:\\v\\a.mp4"));
    }

    #[test]
    fn a_raised_cancel_flag_stops_an_open_that_would_block() {
        use std::io::Read;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (requested_tx, requested_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut socket) = stream else { continue };
                let requested_tx = requested_tx.clone();
                std::thread::spawn(move || {
                    let mut request = [0u8; 1024];
                    let _ = socket.read(&mut request);
                    let _ = requested_tx.send(());
                    std::thread::sleep(Duration::from_secs(60));
                });
            }
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let raise = Arc::clone(&cancel);
        std::thread::spawn(move || {
            if requested_rx.recv_timeout(Duration::from_secs(10)).is_ok() {
                std::thread::sleep(Duration::from_millis(300));
                raise.store(true, Ordering::Release);
            }
        });
        let started = std::time::Instant::now();
        let result = FfmpegDemuxerProvider::default()
            .open_cancellable(&format!("http://127.0.0.1:{port}/a.mp4"), cancel);
        assert!(result.is_err());
        assert!(
            started.elapsed() >= Duration::from_millis(300),
            "open failed after {:?}, before the request reached the stalled server",
            started.elapsed()
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "open took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn unknown_pixel_format_numbers_are_not_turned_into_an_enum() {
        assert!(checked_pixel_format(i32::MAX).is_none());
        assert!(checked_pixel_format(-12345).is_none());
        assert!(checked_pixel_format(1_000_000).is_none());
    }

    #[test]
    fn known_pixel_formats_keep_their_bit_depth() {
        let yuv420p = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P as i32;
        let yuv420p10 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P10LE as i32;
        let yuv420p12 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P12LE as i32;
        assert_eq!(checked_pixel_format(yuv420p).map(bit_depth_of), Some(8));
        assert_eq!(checked_pixel_format(yuv420p10).map(bit_depth_of), Some(10));
        assert_eq!(checked_pixel_format(yuv420p12).map(bit_depth_of), Some(12));
        let yuv420p14 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P14LE as i32;
        let yuv444p16 = ffi::AVPixelFormat::AV_PIX_FMT_YUV444P16LE as i32;
        let yuv420p9 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P9LE as i32;
        assert_eq!(checked_pixel_format(yuv420p14).map(bit_depth_of), Some(14));
        assert_eq!(checked_pixel_format(yuv444p16).map(bit_depth_of), Some(16));
        assert_eq!(checked_pixel_format(yuv420p9).map(bit_depth_of), Some(9));
    }

    #[test]
    fn an_escaped_nul_in_a_file_url_is_an_open_error_not_a_panic() {
        let result = FfmpegDemuxerProvider::default()
            .open_cancellable("file:///tmp/a%00b.mp4", Arc::new(AtomicBool::new(false)));
        assert!(matches!(result, Err(MediaError::Open(_))));
    }

    #[test]
    fn file_urls_are_decoded_into_paths() {
        assert_eq!(
            input_location("file:///tmp/my%20clip.mp4"),
            "/tmp/my clip.mp4"
        );
        assert_eq!(input_location("/tmp/my%20clip.mp4"), "/tmp/my%20clip.mp4");
        assert_eq!(
            input_location("https://host/a%20b.mp4"),
            "https://host/a%20b.mp4"
        );
    }

    #[test]
    fn every_unsafe_block_in_this_file_has_a_safety_comment() {
        let source = include_str!("ffmpeg_media.rs");
        let lines: Vec<&str> = source.lines().collect();
        let mut missing = Vec::new();
        for (n, line) in lines.iter().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            let opens = code.contains("unsafe {") || code.contains("unsafe impl");
            if !opens || line.trim_start().starts_with("//") || code.contains("\"unsafe") {
                continue;
            }
            let documented = lines[..n]
                .iter()
                .rev()
                .take_while(|l| l.trim_start().starts_with("//"))
                .any(|l| l.contains("SAFETY:"));
            if !documented {
                missing.push(n + 1);
            }
        }
        assert!(
            missing.is_empty(),
            "unsafe without SAFETY at lines {missing:?}"
        );
    }

    #[test]
    fn only_the_native_av1_decoder_needs_a_hardware_device() {
        assert!(needs_hardware_device("av1"));
        assert!(!needs_hardware_device("libdav1d"));
        assert!(!needs_hardware_device("libaom-av1"));
        assert!(!needs_hardware_device("h264"));
        assert!(!needs_hardware_device("hevc"));
        assert!(!needs_hardware_device("vp9"));
    }

    #[test]
    fn the_software_decoder_choice_agrees_with_what_is_built() {
        let built = ffmpeg::decoder::find(ffmpeg::codec::Id::AV1).map(|c| c.name().to_string());
        let chosen = software_decoder(ffmpeg::codec::Id::AV1);
        match built {
            Some(name) if needs_hardware_device(&name) => assert!(chosen.is_err()),
            Some(_) => assert!(chosen.is_ok()),
            None => assert!(chosen.is_err()),
        }
        assert!(software_decoder(ffmpeg::codec::Id::H264).is_ok());
    }

    #[test]
    fn ass_dialogue_text_is_extracted() {
        let line = "0,0,Default,,0,0,0,,{\\i1}Hello\\Nthere{\\i0}";
        assert_eq!(ass_text(line), "Hello\nthere");
        // Closed captions indent with hard spaces.
        let caption = "0,0,Default,,0,0,0,,-I don't know!\\N\\h\\h\\h-I don't";
        assert_eq!(ass_text(caption), "-I don't know!\n-I don't");
    }

    #[test]
    fn tick_helpers_agree_with_the_backend_trait() {
        let tb = (1, 90_000);
        assert_eq!(
            crate::media_backend::duration_to_ticks(Duration::from_secs(1), tb),
            90_000
        );
    }
}
