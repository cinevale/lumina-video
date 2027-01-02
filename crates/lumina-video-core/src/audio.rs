//! Audio playback for video player.
//!
//! This module handles audio decoding and playback for video files.
//! It provides A/V synchronization, volume control, and mute toggle.
//!
//! # Architecture
//!
//! The audio system consists of:
//! - `AudioDecoder`: Extracts audio frames from video stream via FFmpeg
//! - `AudioPlayer`: Handles audio output via cpal with a lock-free ring buffer
//! - `AudioSync`: Synchronizes audio playback with video presentation
//!
//! Audio serves as the master clock for A/V sync - video frames are
//! presented relative to the audio playback position.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

pub use crate::equalizer::{Equalizer, EQ_BANDS, EQ_BANDS_HZ, EQ_MAX_DB, EQ_PRESETS};

/// Audio playback state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioState {
    /// Audio is not initialized
    Uninitialized,
    /// Audio is playing
    Playing,
    /// Audio is paused
    Paused,
    /// Audio playback error
    Error,
}

/// Configuration for audio playback.
#[derive(Debug, Clone)]
pub struct AudioConfig {
    /// Sample rate in Hz
    pub sample_rate: u32,
    /// Number of channels (1 = mono, 2 = stereo)
    pub channels: u16,
    /// Buffer size in samples
    pub buffer_size: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48000,
            channels: 2,
            buffer_size: 1024,
        }
    }
}

/// The highest volume: twice the source's own level, as VLC allows.
pub const MAX_VOLUME: u32 = 200;

/// The furthest the user's audio delay goes either way: ten seconds.
pub const MAX_USER_DELAY_US: i64 = 10_000_000;

/// Audio player handle for volume and mute control.
///
/// This is a lightweight handle that can be cloned and shared
/// between the video player and UI controls.
#[derive(Clone)]
pub struct AudioHandle {
    inner: Arc<AudioHandleInner>,
}

struct AudioHandleInner {
    /// Volume level (0-100)
    volume: AtomicU32,
    /// Whether audio is muted
    muted: AtomicBool,
    /// Whether audio is available for this video
    available: AtomicBool,
    /// Shared playback epoch (microseconds since UNIX epoch, 0 = not started)
    /// Set by video system when first frame is displayed, used by audio for position calculation
    playback_epoch_us: AtomicU64,
    /// Total samples played (consumed by audio callback) - for accurate position tracking
    samples_played: AtomicU64,
    /// Sample rate for converting samples to time
    sample_rate: AtomicU32,
    /// Number of channels (for sample-to-frame conversion)
    channels: AtomicU32,
    /// Base PTS of audio stream (first queued sample's PTS) + 1, for position calculation.
    /// Stored as value+1 so that PTS=0 is distinguishable from "unset" (which is 0).
    audio_base_pts_us_plus1: AtomicU64,
    /// Stream PTS offset in microseconds: (audio_start_time - video_start_time).
    /// Used to normalize audio position when comparing against video PTS.
    /// Positive = audio stream starts after video, negative = audio starts before video.
    stream_pts_offset_us: AtomicI64,
    /// The user's audio delay in microseconds (VLC's): positive plays the sound later than the picture (the pump
    /// plays that much silence first, counted as played, so the picture's clock runs on); negative moves the
    /// picture's clock back.
    user_delay_us: AtomicI64,
    /// Video stream start time (stored as us+1, 0 = not set).
    /// Set by video player after video decoder init.
    video_start_time_us_plus1: AtomicU64,
    /// Direct position override in microseconds (for native platforms like macOS).
    /// When non-zero, position() returns this value instead of calculating from samples.
    /// This allows native players (AVPlayer, ExoPlayer) to directly report their position.
    native_position_us: AtomicU64,
    /// True when cpal callback detects sustained ring buffer underrun.
    /// Set by cpal callback (audio thread), read by FrameScheduler (UI thread).
    audio_stalled: AtomicBool,
    bitstream: AtomicBool,
    speed_bits: AtomicU32,
    media_elapsed_q16: AtomicU64,
    output_delay_us: AtomicU64,
    /// The equalizer's settings: on or off, then the preamp and each band in dB (as `f32` bits). A seqlock: a
    /// writer (holding `eq_write`) makes `eq_seq` odd, stores, then even again; the audio callback reads without
    /// locking and keeps its old settings if `eq_seq` moved meanwhile.
    eq_on: AtomicBool,
    eq_db: [AtomicU32; 1 + EQ_BANDS],
    eq_seq: AtomicU64,
    eq_write: Mutex<()>,
    /// The audio effects ([`crate::audio_effects::AudioEffects`]) in one word, read together by the callback: bit 0
    /// the compressor, bit 1 the normaliser, the high 32 bits the widening (`f32` bits).
    effects: AtomicU64,
    /// The stereo mode ([`crate::audio_effects::StereoMode`]) as a byte, read by the callback once per buffer.
    stereo_mode: AtomicU8,
    /// The most channels the output device takes, once the audio worker has asked it (0 before).
    device_channels: AtomicU32,
    /// The channels the decoder makes for the device (more than the device gets with binaural; 0 before).
    decoded_channels: AtomicU32,
}

impl AudioHandle {
    /// Creates a new audio handle.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(AudioHandleInner {
                volume: AtomicU32::new(100),
                muted: AtomicBool::new(false),
                available: AtomicBool::new(false),
                playback_epoch_us: AtomicU64::new(0),
                samples_played: AtomicU64::new(0),
                sample_rate: AtomicU32::new(48000), // Default, updated when audio starts
                channels: AtomicU32::new(2),        // Default stereo
                audio_base_pts_us_plus1: AtomicU64::new(0),
                stream_pts_offset_us: AtomicI64::new(0),
                user_delay_us: AtomicI64::new(0),
                video_start_time_us_plus1: AtomicU64::new(0),
                native_position_us: AtomicU64::new(0),
                audio_stalled: AtomicBool::new(false),
                bitstream: AtomicBool::new(false),
                speed_bits: AtomicU32::new(1.0f32.to_bits()),
                media_elapsed_q16: AtomicU64::new(0),
                output_delay_us: AtomicU64::new(0),
                eq_on: AtomicBool::new(false),
                eq_db: std::array::from_fn(|_| AtomicU32::new(0)),
                eq_seq: AtomicU64::new(0),
                eq_write: Mutex::new(()),
                effects: AtomicU64::new(0),
                stereo_mode: AtomicU8::new(0),
                device_channels: AtomicU32::new(0),
                decoded_channels: AtomicU32::new(0),
            }),
        }
    }

    /// Returns the current volume (0 to [`MAX_VOLUME`]; 100 is the source's own level).
    pub fn volume(&self) -> u32 {
        self.inner.volume.load(Ordering::Relaxed)
    }

    /// Sets the volume, 0 to [`MAX_VOLUME`] (higher values are taken as the most). Above 100 the sound is
    /// amplified, as VLC's volume goes up to 200 %: samples are limited to full scale.
    pub fn set_volume(&self, volume: u32) {
        self.inner
            .volume
            .store(volume.min(MAX_VOLUME), Ordering::Relaxed);
    }

    /// Returns whether audio is muted.
    pub fn is_muted(&self) -> bool {
        self.inner.muted.load(Ordering::Relaxed)
    }

    /// Sets the mute state.
    pub fn set_muted(&self, muted: bool) {
        self.inner.muted.store(muted, Ordering::Relaxed);
    }

    /// Toggles the mute state.
    pub fn toggle_mute(&self) {
        // Use fetch_xor for atomic toggle to avoid TOCTOU race condition
        self.inner.muted.fetch_xor(true, Ordering::Relaxed);
    }

    /// Returns the effective volume (0.0-1.0) accounting for mute.
    pub fn volume_applies(&self) -> bool {
        !self.inner.bitstream.load(Ordering::Relaxed)
    }

    pub fn set_bitstream(&self, bitstream: bool) {
        self.inner.bitstream.store(bitstream, Ordering::Relaxed);
    }

    pub fn effective_volume(&self) -> f32 {
        if self.is_muted() {
            0.0
        } else {
            self.volume() as f32 / 100.0
        }
    }

    /// Turns VLC's equalizer on with these settings (brought within range, see [`Equalizer::clamped`]), or off with
    /// `None`: off, the sound passes untouched. Applies to decoded sound, not to a bitstream passed through.
    pub fn set_equalizer(&self, settings: Option<Equalizer>) {
        let inner = &self.inner;
        // The lock only orders writers; the audio callback never takes it.
        let _writer = inner
            .eq_write
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let seq = inner.eq_seq.load(Ordering::Relaxed);
        inner.eq_seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        let settings = settings.map(Equalizer::clamped);
        inner.eq_on.store(settings.is_some(), Ordering::Relaxed);
        let eq = settings.unwrap_or(Equalizer::FLAT);
        let values = std::iter::once(eq.preamp_db).chain(eq.bands_db);
        for (slot, db) in inner.eq_db.iter().zip(values) {
            slot.store(db.to_bits(), Ordering::Relaxed);
        }
        inner.eq_seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    /// Turns VLC's audio effects on or off (the widening brought within 0 to 1; not a number is 0). Applies to decoded
    /// sound, not to a bitstream passed through.
    pub fn set_audio_effects(&self, effects: crate::audio_effects::AudioEffects) {
        let widening = if effects.widening.is_nan() {
            0.0
        } else {
            effects.widening.clamp(0.0, 1.0)
        };
        let word = u64::from(effects.compressor)
            | (u64::from(effects.normalize) << 1)
            | (u64::from(widening.to_bits()) << 32);
        self.inner.effects.store(word, Ordering::Release);
    }

    /// The audio effects on.
    pub fn audio_effects(&self) -> crate::audio_effects::AudioEffects {
        effects_of(self.effects_word())
    }

    /// Which channel each speaker plays for stereo sound (VLC's stereo mode), from the next audio buffer.
    pub fn set_stereo_mode(&self, mode: crate::audio_effects::StereoMode) {
        self.inner
            .stereo_mode
            .store(mode.to_byte(), Ordering::Release);
    }

    /// The stereo mode.
    pub fn stereo_mode(&self) -> crate::audio_effects::StereoMode {
        crate::audio_effects::StereoMode::from_byte(self.inner.stereo_mode.load(Ordering::Acquire))
    }

    /// The most channels the output device takes, as the audio worker found when it opened it; `None` before.
    pub fn device_channels(&self) -> Option<u16> {
        u16::try_from(self.inner.device_channels.load(Ordering::Acquire))
            .ok()
            .filter(|&n| n > 0)
    }

    /// The channels the decoder makes: what the device gets, or 6 / 8 folded to 2 with binaural; `None` before the
    /// audio worker has started.
    pub fn decoded_channels(&self) -> Option<u16> {
        u16::try_from(self.inner.decoded_channels.load(Ordering::Acquire))
            .ok()
            .filter(|&n| n > 0)
    }

    pub(crate) fn set_decoded_channels(&self, channels: u16) {
        self.inner
            .decoded_channels
            .store(u32::from(channels), Ordering::Release);
    }

    pub(crate) fn set_device_channels(&self, channels: u16) {
        self.inner
            .device_channels
            .store(u32::from(channels), Ordering::Release);
    }

    pub(crate) fn effects_word(&self) -> u64 {
        self.inner.effects.load(Ordering::Acquire)
    }

    /// The equalizer's settings, `None` when it's off.
    pub fn equalizer(&self) -> Option<Equalizer> {
        let _writer = self
            .inner
            .eq_write
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.read_equalizer()
    }

    fn read_equalizer(&self) -> Option<Equalizer> {
        let inner = &self.inner;
        if !inner.eq_on.load(Ordering::Relaxed) {
            return None;
        }
        let db = |i: usize| {
            inner
                .eq_db
                .get(i)
                .map_or(0.0, |v| f32::from_bits(v.load(Ordering::Relaxed)))
        };
        Some(Equalizer {
            preamp_db: db(0),
            bands_db: std::array::from_fn(|i| db(i + 1)),
        })
    }

    /// Changes whenever the equalizer's settings do: the pump compares it to what it last read.
    pub(crate) fn equalizer_seq(&self) -> u64 {
        self.inner.eq_seq.load(Ordering::Acquire)
    }

    /// The equalizer's settings as of `seq` (from [`Self::equalizer_seq`]), without locking, or `Err` if they were
    /// being changed meanwhile (read again later).
    pub(crate) fn equalizer_at(&self, seq: u64) -> Result<Option<Equalizer>, ()> {
        if seq % 2 == 1 {
            return Err(());
        }
        let settings = self.read_equalizer();
        std::sync::atomic::fence(Ordering::Acquire);
        if self.inner.eq_seq.load(Ordering::Relaxed) == seq {
            Ok(settings)
        } else {
            Err(())
        }
    }

    /// The sound's sample rate, in Hz.
    pub(crate) fn sample_rate(&self) -> u32 {
        self.inner.sample_rate.load(Ordering::Relaxed)
    }

    /// Returns the current playback position.
    ///
    /// For native platforms (macOS AVPlayer), uses directly set position.
    /// For FFmpeg+cpal path, computes as: base_pts + samples_played_duration.
    /// Returns Duration::ZERO if playback epoch hasn't started (video not ready)
    /// or if base PTS hasn't been set yet.
    pub fn position(&self) -> Duration {
        // Gate on playback epoch - don't advance until video starts
        if self.inner.playback_epoch_us.load(Ordering::Acquire) == 0 {
            return Duration::ZERO;
        }

        // For native platforms, use directly set position if available
        let native_pos = self.inner.native_position_us.load(Ordering::Relaxed);
        if native_pos > 0 {
            return Duration::from_micros(native_pos);
        }

        // base_pts stored as value+1, so 0 means "unset" and PTS=0 works correctly
        let base_plus1 = self.inner.audio_base_pts_us_plus1.load(Ordering::Relaxed);
        if base_plus1 == 0 {
            return Duration::ZERO;
        }

        let base = Duration::from_micros(base_plus1 - 1);
        base + self.media_elapsed()
    }

    fn media_elapsed(&self) -> Duration {
        let sample_rate = self.inner.sample_rate.load(Ordering::Relaxed) as u128;
        let channels = self.inner.channels.load(Ordering::Relaxed) as u128;
        if sample_rate == 0 || channels == 0 {
            return Duration::ZERO;
        }
        let q16 = self.inner.media_elapsed_q16.load(Ordering::Relaxed) as u128;
        let us = q16 * 1_000_000 / ((sample_rate * channels) << 16);
        Duration::from_micros(us.min(u64::MAX as u128) as u64)
    }

    pub fn speed(&self) -> f32 {
        f32::from_bits(self.inner.speed_bits.load(Ordering::Relaxed))
    }

    pub fn set_speed(&self, speed: f32) {
        if crate::media_info::validate_speed(speed).is_ok() {
            self.inner
                .speed_bits
                .store(speed.to_bits(), Ordering::Relaxed);
        }
    }

    fn reset_speed_anchor(&self) {
        self.inner.media_elapsed_q16.store(0, Ordering::Relaxed);
    }

    /// Returns true if position is coming from native player (AVPlayer, ExoPlayer).
    ///
    /// Native players set position directly via set_native_position().
    /// FFmpeg audio calculates position from samples_played.
    pub fn is_using_native_position(&self) -> bool {
        self.inner.native_position_us.load(Ordering::Relaxed) > 0
    }

    /// Sets the audio position directly (for native platforms like macOS).
    ///
    /// Native video players handle audio internally, so we can't track samples played.
    /// Instead, the video player updates this position based on its internal clock.
    /// For AVPlayer, this should be set from video frame PTS since AVPlayer keeps A/V in sync.
    pub fn set_native_position(&self, position: Duration) {
        self.inner
            .native_position_us
            .store(position.as_micros() as u64, Ordering::Relaxed);
    }

    /// Clears the native position (for seek/stop).
    pub fn clear_native_position(&self) {
        self.inner.native_position_us.store(0, Ordering::Relaxed);
    }

    /// Sets the base PTS for audio position calculation (first sample's PTS).
    pub fn set_audio_base_pts(&self, pts: Duration) {
        let us = pts.as_micros() as u64;
        self.inner
            .audio_base_pts_us_plus1
            .store(us.saturating_add(1), Ordering::Relaxed);
    }

    /// Returns the base PTS if set, or None.
    pub fn audio_base_pts(&self) -> Option<Duration> {
        let v = self.inner.audio_base_pts_us_plus1.load(Ordering::Relaxed);
        if v == 0 {
            None
        } else {
            Some(Duration::from_micros(v - 1))
        }
    }

    /// Clears the base PTS (for seek/stop).
    pub fn clear_audio_base_pts(&self) {
        self.inner
            .audio_base_pts_us_plus1
            .store(0, Ordering::Relaxed);
    }

    /// Sets the stream PTS offset (audio_start_time - video_start_time).
    ///
    /// This offset is used to normalize audio position when comparing against video PTS
    /// for A/V sync calculation. Call this after opening both audio and video streams.
    ///
    /// # Arguments
    /// * `audio_start` - Start time of the audio stream (first PTS)
    /// * `video_start` - Start time of the video stream (first PTS)
    pub fn set_stream_pts_offset(
        &self,
        audio_start: Option<Duration>,
        video_start: Option<Duration>,
    ) {
        let offset_us = match (audio_start, video_start) {
            (Some(a), Some(v)) => a.as_micros() as i64 - v.as_micros() as i64,
            _ => 0, // No offset if either stream lacks start time
        };
        self.inner
            .stream_pts_offset_us
            .store(offset_us, Ordering::Relaxed);

        if offset_us != 0 {
            tracing::info!(
                "Stream PTS offset: {}ms (audio_start={:?}, video_start={:?})",
                offset_us / 1000,
                audio_start,
                video_start
            );
        }
    }

    /// Returns the stream PTS offset in microseconds.
    pub fn stream_pts_offset_us(&self) -> i64 {
        self.inner.stream_pts_offset_us.load(Ordering::Relaxed)
    }

    /// Returns the audio position normalized to the video timeline.
    ///
    /// This adjusts the raw audio position by subtracting the stream PTS offset,
    /// making it directly comparable to video PTS for drift calculation.
    /// Use this for A/V sync comparison instead of raw `position()`.
    pub fn position_for_sync(&self) -> Duration {
        let raw_pos = self.position();
        let offset_us = self.inner.stream_pts_offset_us.load(Ordering::Relaxed);
        // Sound later is played by the pump (silence first, counted as played); only sound earlier moves this clock.
        let delay_us = self.inner.user_delay_us.load(Ordering::Relaxed).min(0);

        if delay_us != 0 {
            // Before the sound starts it stays at zero: the stall checks read zero as "not started".
            if raw_pos.is_zero() {
                return raw_pos;
            }
            let raw_us = i64::try_from(raw_pos.as_micros()).unwrap_or(i64::MAX);
            let normalized_us = raw_us.saturating_sub(offset_us).saturating_add(delay_us);
            return Duration::from_micros(u64::try_from(normalized_us.max(1)).unwrap_or(1));
        }

        if offset_us == 0 {
            return raw_pos;
        }

        // Normalize: audio_position - offset = position_in_video_timeline
        let raw_us = raw_pos.as_micros() as i64;
        let normalized_us = raw_us - offset_us;
        Duration::from_micros(normalized_us.max(0) as u64)
    }

    /// Plays the sound `delay` later than the picture (earlier when negative): VLC's audio delay, for a file
    /// whose sound is out of step. Microseconds, within ±[`MAX_USER_DELAY_US`].
    pub fn set_user_delay_us(&self, delay_us: i64) {
        self.inner.user_delay_us.store(
            delay_us.clamp(-MAX_USER_DELAY_US, MAX_USER_DELAY_US),
            Ordering::Relaxed,
        );
    }

    /// The user's audio delay, in microseconds.
    pub fn user_delay_us(&self) -> i64 {
        self.inner.user_delay_us.load(Ordering::Relaxed)
    }

    /// A positive delay as interleaved samples of the sound's format, whole frames only (zero when none or
    /// negative): what the output pump holds the sound back by.
    pub(crate) fn later_by_samples(&self) -> u64 {
        let delay_us = u64::try_from(self.user_delay_us()).unwrap_or(0);
        let rate = u64::from(self.inner.sample_rate.load(Ordering::Relaxed));
        let channels = u64::from(self.inner.channels.load(Ordering::Relaxed)).max(1);
        delay_us.saturating_mul(rate) / 1_000_000 * channels
    }

    /// Clears the stream PTS offset (for new video).
    pub fn clear_stream_pts_offset(&self) {
        self.inner.stream_pts_offset_us.store(0, Ordering::Relaxed);
    }

    /// Sets the video stream start time (call from video player after decoder init).
    ///
    /// This is stored so the audio thread can compute the PTS offset when it
    /// has the audio start time.
    pub fn set_video_start_time(&self, start_time: Option<Duration>) {
        let us_plus1 = start_time.map(|d| d.as_micros() as u64 + 1).unwrap_or(0);
        self.inner
            .video_start_time_us_plus1
            .store(us_plus1, Ordering::Relaxed);
    }

    /// Finalizes the stream PTS offset using the stored video start time.
    ///
    /// Call this from the audio thread after the audio decoder is initialized.
    /// This computes offset = audio_start - video_start.
    pub fn finalize_stream_pts_offset(&self, audio_start: Option<Duration>) {
        let video_us_plus1 = self.inner.video_start_time_us_plus1.load(Ordering::Relaxed);
        let video_start = if video_us_plus1 > 0 {
            Some(Duration::from_micros(video_us_plus1 - 1))
        } else {
            None
        };

        self.set_stream_pts_offset(audio_start, video_start);
    }

    /// Returns whether audio is available for this video.
    pub fn is_available(&self) -> bool {
        self.inner.available.load(Ordering::Relaxed)
    }

    /// Sets whether audio is available (internal use).
    pub fn set_available(&self, available: bool) {
        self.inner.available.store(available, Ordering::Relaxed);
    }

    /// Returns true when cpal callback detects sustained ring buffer underrun.
    pub fn output_delay(&self) -> Duration {
        Duration::from_micros(self.inner.output_delay_us.load(Ordering::Relaxed))
    }

    pub fn set_output_delay(&self, delay: Duration) {
        self.inner
            .output_delay_us
            .store(delay.as_micros() as u64, Ordering::Relaxed);
    }

    pub fn is_audio_stalled(&self) -> bool {
        self.inner.audio_stalled.load(Ordering::Acquire)
    }

    /// Sets the audio stall state (called from cpal callback or lifecycle resets).
    pub fn set_audio_stalled(&self, stalled: bool) {
        self.inner.audio_stalled.store(stalled, Ordering::Release);
    }

    /// Starts the shared playback epoch (call when first video frame is displayed).
    /// This coordinates audio and video clocks so they start from the same moment.
    ///
    /// Resets samples_played to 0 so we only count samples from this point forward,
    /// avoiding drift from samples played while waiting for video's first frame.
    pub fn start_playback_epoch(&self) {
        use std::time::{SystemTime, UNIX_EPOCH};

        // Reset sample counter - only count samples from epoch start
        self.inner.samples_played.store(0, Ordering::Release);
        self.reset_speed_anchor();

        let now_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        self.inner
            .playback_epoch_us
            .store(now_us, Ordering::Release);
    }

    /// Enables the playback epoch gate without resetting samples_played.
    ///
    /// Use this for late-binding (e.g., MoQ audio handle acquired after video
    /// already started). The cpal callback has been incrementing samples_played
    /// since audio began — resetting would erase real playback time and create
    /// a permanent offset.
    pub fn enable_playback_epoch(&self) {
        use std::time::{SystemTime, UNIX_EPOCH};

        // Don't reset samples_played — preserve the count from cpal callback
        if self.inner.playback_epoch_us.load(Ordering::Acquire) == 0 {
            let now_us = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64;
            self.inner
                .playback_epoch_us
                .store(now_us, Ordering::Release);
        }
    }

    /// Returns the playback epoch as an Instant-like duration since UNIX epoch.
    /// Returns None if epoch hasn't been set yet.
    pub fn playback_epoch(&self) -> Option<u64> {
        let epoch_us = self.inner.playback_epoch_us.load(Ordering::Acquire);
        if epoch_us == 0 {
            None
        } else {
            Some(epoch_us)
        }
    }

    /// Clears the playback epoch (for seek/stop).
    pub fn clear_playback_epoch(&self) {
        self.inner.playback_epoch_us.store(0, Ordering::Release);
    }

    // ========================================================================
    // Sample-based position tracking (callback-accurate)
    // ========================================================================

    /// Sets the audio format for sample-to-time conversion.
    pub fn set_audio_format(&self, sample_rate: u32, channels: u32) {
        self.inner.sample_rate.store(sample_rate, Ordering::Relaxed);
        self.inner.channels.store(channels, Ordering::Relaxed);
    }

    /// Returns the current audio channel count used for sample accounting.
    pub fn channels(&self) -> u32 {
        self.inner.channels.load(Ordering::Relaxed)
    }

    /// Increments the samples-played counter (called by audio callback).
    /// This should be called for each sample consumed by the audio device.
    #[inline]
    pub fn add_samples_played(&self, samples: u64) {
        self.inner
            .samples_played
            .fetch_add(samples, Ordering::Relaxed);
        let speed_q16 = (self.speed().max(0.0) as f64 * 65536.0) as u64;
        self.inner
            .media_elapsed_q16
            .fetch_add(samples.saturating_mul(speed_q16), Ordering::Relaxed);
    }

    /// Returns the total samples played since start/seek.
    pub fn samples_played(&self) -> u64 {
        self.inner.samples_played.load(Ordering::Relaxed)
    }

    /// Resets the samples-played counter (for seek/stop).
    pub fn reset_samples_played(&self) {
        self.inner.samples_played.store(0, Ordering::Relaxed);
        self.reset_speed_anchor();
    }

    pub fn samples_played_duration(&self) -> Duration {
        self.samples_duration(self.inner.samples_played.load(Ordering::Relaxed))
    }

    fn samples_duration(&self, samples: u64) -> Duration {
        let sample_rate = self.inner.sample_rate.load(Ordering::Relaxed) as u64;
        let channels = self.inner.channels.load(Ordering::Relaxed) as u64;

        if sample_rate == 0 || channels == 0 {
            return Duration::ZERO;
        }

        // samples is total individual samples, divide by channels for frames
        let frames = samples / channels;
        // Convert frames to microseconds: frames * 1_000_000 / sample_rate
        let us = frames * 1_000_000 / sample_rate;
        Duration::from_micros(us)
    }
}

impl Default for AudioHandle {
    fn default() -> Self {
        Self::new()
    }
}

/// Audio synchronization helper.
///
/// Uses audio playback position as the master clock for video frame timing.
/// When audio is not available, falls back to wall-clock time.
pub struct AudioSync {
    /// Audio handle for getting playback position
    audio: AudioHandle,
    /// Whether to use audio as master clock
    use_audio_clock: bool,
    /// Fallback start time when audio is not available
    fallback_start: std::time::Instant,
}

impl AudioSync {
    /// Creates a new audio sync helper.
    pub fn new(audio: AudioHandle) -> Self {
        Self {
            audio,
            use_audio_clock: true,
            fallback_start: std::time::Instant::now(),
        }
    }

    /// Returns the current playback position for frame timing.
    pub fn position(&self) -> Duration {
        if self.use_audio_clock && self.audio.is_available() {
            self.audio.position()
        } else {
            // Fallback to wall-clock time from start
            self.fallback_start.elapsed()
        }
    }

    /// Sets whether to use audio as the master clock.
    pub fn set_use_audio_clock(&mut self, use_audio: bool) {
        self.use_audio_clock = use_audio;
    }

    /// Returns whether audio clock is being used.
    pub fn using_audio_clock(&self) -> bool {
        self.use_audio_clock && self.audio.is_available()
    }
}

/// Decoded audio samples ready for playback.
#[derive(Clone)]
pub struct AudioSamples {
    /// Interleaved samples (f32, -1.0 to 1.0)
    pub data: Vec<f32>,
    /// Sample rate
    pub sample_rate: u32,
    /// Number of channels
    pub channels: u16,
    /// Presentation timestamp
    pub pts: Duration,
}

impl std::fmt::Debug for AudioSamples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioSamples")
            .field("data_len", &self.data.len())
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .field("pts", &self.pts)
            .finish()
    }
}

// ============================================================================
// cpal-based audio player (macOS, Linux, Android)
// ============================================================================

#[cfg(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
))]
mod cpal_impl {
    use super::*;
    use crate::audio_pump::OutputPump;
    use crate::audio_ring_buffer::{
        audio_ring_buffer, RingBufferConfig, RingBufferConsumer, RingBufferProducer,
    };
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{FromSample, SampleFormat, SizedSample, I24};

    /// The output device chosen by the app (cpal's stable device id), or `None` for the system's default. New
    /// streams open on it; a device that's gone falls back to the default.
    static PREFERRED_OUTPUT: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

    /// Chooses the output device new audio streams open on (`None`: the system's default). Streams already
    /// playing keep theirs.
    pub fn set_preferred_output_device(id: Option<String>) {
        // A poisoned lock still holds a whole Option: take it.
        *PREFERRED_OUTPUT
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = id;
    }

    /// The output device chosen with [`set_preferred_output_device`].
    #[must_use]
    pub fn preferred_output_device() -> Option<String> {
        PREFERRED_OUTPUT
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// The output devices, as (stable id, name), in the host's order. Empty when none can be listed.
    #[must_use]
    pub fn output_devices() -> Vec<(String, String)> {
        let host = cpal::default_host();
        host.output_devices()
            .map(|devices| {
                devices
                    .filter_map(|d| Some((d.id().ok()?.to_string(), d.to_string())))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The device new streams open on: the preferred one if it's still there, else the default.
    fn output_device(host: &cpal::Host) -> Option<cpal::Device> {
        preferred_output_device()
            .and_then(|id| id.parse::<cpal::DeviceId>().ok())
            .and_then(|id| host.device_by_id(&id))
            .or_else(|| host.default_output_device())
    }

    /// cpal-based audio player backed by a ring buffer.
    pub struct AudioPlayer {
        /// Shared audio handle for volume/mute/position control.
        handle: AudioHandle,
        /// The cpal output stream (kept alive; audio stops when dropped).
        _stream: cpal::Stream,
        /// Device output sample rate in Hz.
        device_sample_rate: u32,
        channels: u16,
        /// Current playback state.
        state: AudioState,
        /// Shared flag: true while playback is active (read by cpal callback).
        playing: Arc<AtomicBool>,
    }

    impl AudioPlayer {
        /// Creates a new audio player backed by a ring buffer.
        ///
        /// `output_sample_rate` overrides the stream sample rate. When `Some(rate)`,
        /// the cpal stream runs at that rate and the OS audio system (CoreAudio,
        /// PulseAudio) resamples to the device's native rate transparently. Use this
        /// for MoQ where decoded audio is at the stream's rate. When `None`, the
        /// device's default rate is used (appropriate for VOD where FFmpeg already
        /// resamples to the device rate).
        ///
        /// Returns `(AudioPlayer, RingBufferProducer)` — the caller writes decoded PCM
        /// samples to the producer; the cpal callback reads from the consumer.
        ///
        /// The callback is dispatched to the device's native sample format at runtime
        /// (f32/i16/u16/etc.) based on `default_output_config().sample_format()`.
        pub fn new_ring_buffer(
            ring_config: RingBufferConfig,
            external_handle: Option<AudioHandle>,
            output_sample_rate: Option<u32>,
        ) -> Result<(Self, RingBufferProducer), String> {
            Self::new_ring_buffer_with_channels(ring_config, external_handle, output_sample_rate, 2)
        }

        pub fn device_max_channels() -> Result<u16, String> {
            let host = cpal::default_host();
            let device = output_device(&host)
                .ok_or_else(|| "No audio output device available".to_string())?;
            let default = device
                .default_output_config()
                .map_err(|e| format!("Failed to get default output config: {e}"))?;
            let max = device
                .supported_output_configs()
                .map(|configs| {
                    configs
                        .filter(|c| c.sample_format() == default.sample_format())
                        .map(|c| c.channels())
                        .max()
                        .unwrap_or(default.channels())
                })
                .unwrap_or(default.channels());
            Ok(max.max(default.channels()))
        }

        pub fn new_ring_buffer_with_channels(
            ring_config: RingBufferConfig,
            external_handle: Option<AudioHandle>,
            output_sample_rate: Option<u32>,
            wanted_channels: u16,
        ) -> Result<(Self, RingBufferProducer), String> {
            let host = cpal::default_host();
            let device = output_device(&host)
                .ok_or_else(|| "No audio output device available".to_string())?;

            let supported_config = device
                .default_output_config()
                .map_err(|e| format!("Failed to get default output config: {e}"))?;

            let device_sample_rate = supported_config.sample_rate();
            let sample_format = supported_config.sample_format();
            let device_channels = if wanted_channels > 2
                && is_sample_rate_supported(
                    &device,
                    wanted_channels,
                    sample_format,
                    output_sample_rate.unwrap_or(device_sample_rate),
                ) {
                wanted_channels
            } else {
                supported_config.channels().clamp(1, 2)
            };
            let mut stream_sample_rate = output_sample_rate.unwrap_or(device_sample_rate);

            if stream_sample_rate != device_sample_rate
                && !is_sample_rate_supported(
                    &device,
                    device_channels,
                    sample_format,
                    stream_sample_rate,
                )
            {
                tracing::warn!(
                    "Requested stream sample rate {}Hz not supported for {:?}/{}ch, falling back to device rate {}Hz",
                    stream_sample_rate,
                    sample_format,
                    device_channels,
                    device_sample_rate,
                );
                stream_sample_rate = device_sample_rate;
            }

            if device_channels < 2 {
                tracing::warn!(
                    "Audio device supports only {} channel(s), stereo will be downmixed",
                    device_channels
                );
            }

            // Build stream config: use device channels (clamped to 1-2).
            // Sample rate is either the caller's override (MoQ content rate) or device native.
            // cpal/OS audio handles resampling if stream rate != device native rate.
            #[cfg(target_os = "linux")]
            let stream_config = cpal::StreamConfig {
                channels: device_channels,
                sample_rate: stream_sample_rate,
                buffer_size: cpal::BufferSize::Fixed(1024),
            };
            #[cfg(not(target_os = "linux"))]
            let stream_config = cpal::StreamConfig {
                channels: device_channels,
                sample_rate: stream_sample_rate,
                buffer_size: cpal::BufferSize::Default,
            };

            let handle = external_handle.unwrap_or_default();
            handle.set_available(true);

            let (producer, consumer) = audio_ring_buffer(ring_config);

            let playing = Arc::new(AtomicBool::new(false));
            let stream = build_cpal_stream(
                &device,
                &stream_config,
                sample_format,
                consumer,
                handle.clone(),
                playing.clone(),
            )?;

            if stream_sample_rate != device_sample_rate {
                tracing::info!(
                    "Audio player initialized (cpal, stream={}Hz, device={}Hz, {}ch, OS resampling)",
                    stream_sample_rate,
                    device_sample_rate,
                    device_channels,
                );
            } else {
                tracing::info!(
                    "Audio player initialized (cpal, {}Hz, {}ch)",
                    device_sample_rate,
                    device_channels,
                );
            }

            let player = Self {
                handle,
                _stream: stream,
                device_sample_rate: stream_sample_rate,
                channels: device_channels,
                state: AudioState::Paused,
                playing,
            };

            Ok((player, producer))
        }

        /// Queries the default output device sample rate without creating a stream.
        pub fn query_device_sample_rate() -> Result<u32, String> {
            let host = cpal::default_host();
            let device = output_device(&host)
                .ok_or_else(|| "No audio output device available".to_string())?;
            let config = device
                .default_output_config()
                .map_err(|e| format!("Failed to get default output config: {e}"))?;
            Ok(config.sample_rate())
        }

        /// Returns the device sample rate.
        pub fn device_sample_rate(&self) -> u32 {
            self.device_sample_rate
        }

        pub fn channels(&self) -> u16 {
            self.channels
        }

        /// Returns the audio handle for control.
        pub fn handle(&self) -> AudioHandle {
            self.handle.clone()
        }

        /// Returns the current state.
        pub fn state(&self) -> AudioState {
            self.state
        }

        /// Starts audio playback.
        pub fn play(&mut self) {
            self.playing.store(true, Ordering::Release);
            if let Err(e) = self._stream.play() {
                tracing::error!("cpal stream play failed: {e}");
            }
            self.state = AudioState::Playing;
        }

        /// Pauses audio playback.
        pub fn pause(&mut self) {
            self.playing.store(false, Ordering::Release);
            // pause() may not be supported on all platforms — the playing atomic
            // in the callback handles it by filling silence
            let _ = self._stream.pause();
            self.state = AudioState::Paused;
        }
    }

    fn build_cpal_stream(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        sample_format: SampleFormat,
        consumer: RingBufferConsumer,
        handle: AudioHandle,
        playing: Arc<AtomicBool>,
    ) -> Result<cpal::Stream, String> {
        match sample_format {
            SampleFormat::I8 => {
                build_cpal_stream_typed::<i8>(device, config, consumer, handle, playing)
            }
            SampleFormat::I16 => {
                build_cpal_stream_typed::<i16>(device, config, consumer, handle, playing)
            }
            SampleFormat::I24 => {
                build_cpal_stream_typed::<I24>(device, config, consumer, handle, playing)
            }
            SampleFormat::I32 => {
                build_cpal_stream_typed::<i32>(device, config, consumer, handle, playing)
            }
            SampleFormat::I64 => {
                build_cpal_stream_typed::<i64>(device, config, consumer, handle, playing)
            }
            SampleFormat::U8 => {
                build_cpal_stream_typed::<u8>(device, config, consumer, handle, playing)
            }
            SampleFormat::U16 => {
                build_cpal_stream_typed::<u16>(device, config, consumer, handle, playing)
            }
            SampleFormat::U32 => {
                build_cpal_stream_typed::<u32>(device, config, consumer, handle, playing)
            }
            SampleFormat::U64 => {
                build_cpal_stream_typed::<u64>(device, config, consumer, handle, playing)
            }
            SampleFormat::F32 => {
                build_cpal_stream_typed::<f32>(device, config, consumer, handle, playing)
            }
            SampleFormat::F64 => {
                build_cpal_stream_typed::<f64>(device, config, consumer, handle, playing)
            }
            other => Err(format!("Unsupported output sample format: {other:?}")),
        }
    }

    fn build_cpal_stream_typed<T>(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        consumer: RingBufferConsumer,
        handle: AudioHandle,
        playing: Arc<AtomicBool>,
    ) -> Result<cpal::Stream, String>
    where
        T: SizedSample + FromSample<f32>,
    {
        let mut pump = OutputPump::new(consumer, handle, config.channels as usize);
        let samples_per_sec = u64::from(config.sample_rate) * u64::from(config.channels);

        let stream = device
            .build_output_stream(
                *config,
                move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
                    let ts = info.timestamp();
                    let delay = ts.playback.saturating_duration_since(ts.callback);
                    pump.set_device_delay(delay, device_delay_samples(delay, samples_per_sec));
                    pump.fill_with(data, playing.load(Ordering::Acquire), T::from_sample);
                },
                |err| tracing::error!("cpal audio error: {err}"),
                None,
            )
            .map_err(|e| format!("Failed to build cpal stream: {e}"))?;

        stream.pause().ok(); // Start paused
        Ok(stream)
    }

    fn device_delay_samples(delay: Duration, samples_per_sec: u64) -> u64 {
        (delay.as_micros() as u64).saturating_mul(samples_per_sec) / 1_000_000
    }

    fn is_sample_rate_supported(
        device: &cpal::Device,
        channels: u16,
        sample_format: SampleFormat,
        sample_rate: u32,
    ) -> bool {
        let Ok(configs) = device.supported_output_configs() else {
            return false;
        };

        configs.into_iter().any(|cfg| {
            cfg.channels() == channels
                && cfg.sample_format() == sample_format
                && sample_rate >= cfg.min_sample_rate()
                && sample_rate <= cfg.max_sample_rate()
        })
    }

    #[cfg(test)]
    mod device_tests {
        use super::*;

        /// The preference is one per process: these tests take turns with it.
        static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

        #[test]
        fn a_preferred_device_thats_gone_falls_back_to_the_default() {
            let _turn = TURN
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let host = cpal::default_host();
            let Some(default) = host.default_output_device() else {
                eprintln!("SKIPPED: no output device here");
                return;
            };
            set_preferred_output_device(Some("not-a-device".to_owned()));
            let picked = output_device(&host).map(|d| d.to_string());
            set_preferred_output_device(None);
            assert_eq!(picked, Some(default.to_string()));
        }

        #[test]
        fn a_listed_device_is_the_one_picked() {
            let _turn = TURN
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let host = cpal::default_host();
            let devices = output_devices();
            let Some((id, name)) = devices.last().cloned() else {
                eprintln!("SKIPPED: no output device here");
                return;
            };
            set_preferred_output_device(Some(id));
            let picked = output_device(&host).map(|d| d.to_string());
            set_preferred_output_device(None);
            assert_eq!(picked, Some(name));
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn the_device_delay_counts_interleaved_samples_still_queued_in_the_server() {
            assert_eq!(
                device_delay_samples(Duration::from_millis(250), 96_000),
                24_000
            );
            assert_eq!(device_delay_samples(Duration::ZERO, 96_000), 0);
            assert_eq!(device_delay_samples(Duration::from_micros(10), 2), 0);
        }
    }
}

// ============================================================================
// Placeholder implementation (platforms without cpal support)
// ============================================================================

#[cfg(not(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
)))]
mod placeholder_impl {
    use super::*;

    /// Placeholder audio player for unsupported platforms.
    pub struct AudioPlayer {
        handle: AudioHandle,
        #[allow(dead_code)]
        state: AudioState,
    }

    impl AudioPlayer {
        /// Returns the device sample rate (placeholder: returns 48000Hz).
        pub fn device_sample_rate(&self) -> u32 {
            48000
        }

        /// Returns the audio handle for control.
        pub fn handle(&self) -> AudioHandle {
            self.handle.clone()
        }

        /// Starts audio playback (no-op).
        pub fn play(&mut self) {}

        /// Pauses audio playback (no-op).
        pub fn pause(&mut self) {}

        /// Returns the current state.
        pub fn state(&self) -> AudioState {
            AudioState::Uninitialized
        }
    }
}

// Re-export the appropriate implementation
#[cfg(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
))]
pub use cpal_impl::{
    output_devices, preferred_output_device, set_preferred_output_device, AudioPlayer,
};

#[cfg(not(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
)))]
pub use placeholder_impl::AudioPlayer;

/// No output devices without device audio.
#[cfg(not(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
)))]
#[must_use]
pub fn output_devices() -> Vec<(String, String)> {
    Vec::new()
}

/// Nothing to choose without device audio.
#[cfg(not(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
)))]
pub fn set_preferred_output_device(_id: Option<String>) {}

/// Always the default without device audio.
#[cfg(not(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
)))]
#[must_use]
pub fn preferred_output_device() -> Option<String> {
    None
}

/// The audio effects a word from [`AudioHandle::effects_word`] holds.
pub(crate) fn effects_of(word: u64) -> crate::audio_effects::AudioEffects {
    crate::audio_effects::AudioEffects {
        compressor: word & 1 != 0,
        normalize: word & 2 != 0,
        widening: f32::from_bits(u32::try_from(word >> 32).unwrap_or(0)),
    }
}

pub fn fill_interleaved<T: Copy>(
    data: &mut [T],
    channels: usize,
    convert: impl Fn(f32) -> T,
    mut next: impl FnMut() -> Option<f32>,
) -> bool {
    let silence = convert(0.0);
    let mut any_whole = false;
    for frame in data.chunks_mut(channels.max(1)) {
        let mut whole = true;
        for sample in frame.iter_mut() {
            match next() {
                Some(s) => *sample = convert(s),
                None => {
                    whole = false;
                    break;
                }
            }
        }
        if !whole {
            frame.fill(silence);
        }
        any_whole |= whole;
    }
    any_whole
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_users_audio_delay_moves_the_picture_clock() {
        let h = AudioHandle::new();
        h.start_playback_epoch();
        h.set_native_position(Duration::from_secs(10));
        assert_eq!(h.position_for_sync(), Duration::from_secs(10));
        // Sound 0.5 s later: played late by the pump, the picture's clock doesn't move.
        h.set_user_delay_us(500_000);
        assert_eq!(h.position_for_sync(), Duration::from_secs(10));
        assert_eq!(h.later_by_samples(), 24_000 * 2, "48 kHz stereo");
        h.set_user_delay_us(-2_000_000);
        assert_eq!(h.position_for_sync(), Duration::from_secs(8));
        h.set_user_delay_us(-20_000_000);
        assert_eq!(h.user_delay_us(), -MAX_USER_DELAY_US, "capped");
        assert_eq!(
            h.position_for_sync(),
            Duration::from_micros(1),
            "never zero while playing"
        );
        h.set_user_delay_us(0);
        assert_eq!(h.position_for_sync(), Duration::from_secs(10));
    }

    #[test]
    fn speed_scales_the_audio_clock() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(11));
        h.set_speed(2.0);
        assert_eq!(h.speed(), 2.0);
        assert_eq!(h.position(), Duration::from_secs(11));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(13));
        h.set_speed(f32::NAN);
        h.set_speed(0.0);
        h.set_speed(-1.0);
        assert_eq!(h.speed(), 2.0);
    }

    #[test]
    fn the_audio_clock_stays_continuous_when_speed_changes() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2 * 60);
        assert_eq!(h.position(), Duration::from_secs(70));
        h.set_speed(2.0);
        assert_eq!(h.position(), Duration::from_secs(70));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(72));
        h.set_speed(1.0);
        assert_eq!(h.position(), Duration::from_secs(72));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(73));
        h.set_speed(0.5);
        assert_eq!(h.position(), Duration::from_secs(73));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_millis(73_500));
    }

    #[test]
    fn a_seek_at_double_speed_keeps_the_clock_at_double_speed() {
        let h = AudioHandle::new();
        h.set_speed(2.0);
        h.reset_samples_played();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(12));
    }

    #[test]
    fn starting_the_playback_epoch_drops_the_speed_history() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2 * 5);
        h.set_speed(2.0);
        h.start_playback_epoch();
        h.set_audio_base_pts(Duration::from_secs(100));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(102));
    }

    #[test]
    fn speeds_outside_the_supported_range_are_ignored() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::ZERO);
        h.enable_playback_epoch();
        h.set_speed(f32::MAX);
        h.set_speed(4.5);
        h.set_speed(0.2);
        assert_eq!(h.speed(), 1.0);
        h.add_samples_played(48_000 * 2 * 2);
        assert_eq!(h.position(), Duration::from_secs(2));
        h.set_speed(4.0);
        h.set_speed(0.25);
        assert_eq!(h.speed(), 0.25);
    }

    #[test]
    fn a_reset_during_a_speed_change_cannot_leave_a_stale_clock() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2 * 60);
        h.set_speed(2.0);
        h.reset_samples_played();
        h.set_speed(1.0);
        assert_eq!(h.position(), Duration::from_secs(10));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(11));
    }

    #[test]
    fn wide_frames_are_copied_in_order_with_volume() {
        let mut source = (1..=12).map(|v| v as f32);
        let mut out = [0.0f32; 12];
        assert!(fill_interleaved(&mut out, 6, |s| s * 0.5, || source.next()));
        assert_eq!(
            out,
            [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
        );
    }

    #[test]
    fn a_short_wide_frame_is_silenced_and_stops_reading() {
        let mut source = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].into_iter();
        let mut reads = 0;
        let mut out = [9.0f32; 12];
        assert!(fill_interleaved(
            &mut out,
            6,
            |s| s,
            || {
                reads += 1;
                source.next()
            }
        ));
        assert_eq!(&out[..6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(&out[6..], &[0.0; 6]);
        assert_eq!(reads, 9);
        let mut empty = std::iter::empty::<f32>();
        let mut wide = [1.0f32; 16];
        assert!(!fill_interleaved(&mut wide, 8, |s| s, || empty.next()));
        assert_eq!(wide, [0.0; 16]);
    }

    #[test]
    fn equalizer_settings_round_trip_within_range() {
        let h = AudioHandle::new();
        assert_eq!(h.equalizer(), None, "off by default");
        let seq = h.equalizer_seq();
        let mut eq = Equalizer::FLAT;
        eq.bands_db[2] = 99.0;
        eq.preamp_db = f32::NAN;
        h.set_equalizer(Some(eq));
        assert_ne!(h.equalizer_seq(), seq, "the pump sees a change");
        let got = h.equalizer().expect("on");
        assert_eq!(got.bands_db[2], EQ_MAX_DB);
        assert_eq!(got.preamp_db, 0.0);
        assert_eq!(h.equalizer_at(h.equalizer_seq()), Ok(Some(got)));
        assert_eq!(h.equalizer_at(seq), Err(()), "an old reading is refused");
        h.set_equalizer(None);
        assert_eq!(h.equalizer(), None);
    }

    #[test]
    fn volume_does_not_apply_to_a_bitstream() {
        let h = AudioHandle::new();
        assert!(h.volume_applies());
        h.set_bitstream(true);
        assert!(!h.volume_applies());
        h.set_bitstream(false);
        assert!(h.volume_applies());
    }

    #[test]
    fn test_audio_handle_volume() {
        let handle = AudioHandle::new();
        assert_eq!(handle.volume(), 100);

        handle.set_volume(50);
        assert_eq!(handle.volume(), 50);

        // Above full, up to MAX_VOLUME (VLC's 200 %).
        handle.set_volume(150);
        assert_eq!(handle.volume(), 150);
        assert!((handle.effective_volume() - 1.5).abs() < f32::EPSILON);
        handle.set_volume(500);
        assert_eq!(handle.volume(), MAX_VOLUME);
    }

    #[test]
    fn test_audio_handle_mute() {
        let handle = AudioHandle::new();
        assert!(!handle.is_muted());
        assert_eq!(handle.effective_volume(), 1.0);

        handle.set_muted(true);
        assert!(handle.is_muted());
        assert_eq!(handle.effective_volume(), 0.0);

        handle.toggle_mute();
        assert!(!handle.is_muted());
    }
}
