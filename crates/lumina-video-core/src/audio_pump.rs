use crate::audio::{fill_interleaved, AudioHandle};
use crate::audio_effects::EffectsDsp;
use crate::audio_ring_buffer::{ReadSample, RingBufferConsumer};
use crate::equalizer::EqFilter;

/// The most channels the effects handle in one frame (7.1 is 8).
const MAX_EFFECT_CHANNELS: usize = 16;

const FLUSH_SAMPLES: u64 = 256;
const STALL_CALLBACK_THRESHOLD: u32 = 3;

pub(crate) struct OutputPump {
    consumer: RingBufferConsumer,
    handle: AudioHandle,
    pending: u64,
    consumed: u64,
    reported: u64,
    device_delay_samples: u64,
    output_channels: usize,
    empty_callback_count: u32,
    /// How far the sound is held back now, and how far it should be (the user's positive delay), in interleaved
    /// samples: silence counted as played makes up the difference, or sound skipped uncounted takes it back. Set
    /// at the start of a callback, a frame boundary, so the channels stay in order.
    held_back: u64,
    hold_back: u64,
    /// The equalizer, `None` when off (the sound then passes untouched), and the settings and rate it was set up
    /// for. Read from the handle at the start of a callback.
    eq: Option<EqFilter>,
    eq_seq: u64,
    eq_rate: u32,
    /// The audio effects, `None` when all are off, and the settings word and rate they were set up for.
    fx: Option<EffectsDsp>,
    fx_word: u64,
    fx_rate: u32,
}

impl OutputPump {
    pub(crate) fn new(
        consumer: RingBufferConsumer,
        handle: AudioHandle,
        output_channels: usize,
    ) -> Self {
        Self {
            consumer,
            handle,
            pending: 0,
            consumed: 0,
            reported: 0,
            device_delay_samples: 0,
            output_channels: output_channels.max(1),
            empty_callback_count: 0,
            held_back: 0,
            hold_back: 0,
            eq: None,
            eq_seq: 0,
            eq_rate: 0,
            fx: None,
            fx_word: 0,
            fx_rate: 0,
        }
    }

    pub(crate) fn set_device_delay(&mut self, delay: std::time::Duration, samples: u64) {
        self.device_delay_samples = samples;
        self.handle.set_output_delay(delay);
    }

    /// Takes up new equalizer settings or a new rate; does nothing (no maths) when neither changed.
    fn update_equalizer(&mut self) {
        // A bitstream isn't samples: it passes untouched, like the volume.
        if !self.handle.volume_applies() {
            self.eq = None;
            self.eq_rate = 0;
            return;
        }
        let seq = self.handle.equalizer_seq();
        let rate = self.handle.sample_rate();
        if seq == self.eq_seq && rate == self.eq_rate {
            return;
        }
        // Being changed right now: the old settings play on, and the next callback reads again.
        let Ok(settings) = self.handle.equalizer_at(seq) else {
            return;
        };
        self.eq = match (settings, self.eq.take()) {
            (None, _) => None,
            (Some(settings), Some(mut eq)) if rate == self.eq_rate => {
                eq.set(&settings, rate);
                Some(eq)
            }
            // Just turned on, or another sound: no history from before.
            (Some(settings), _) => Some(EqFilter::new(&settings, rate)),
        };
        self.eq_seq = seq;
        self.eq_rate = rate;
    }

    /// Takes up new effect settings or a new rate; nothing to do when neither changed.
    fn update_effects(&mut self) {
        if !self.handle.volume_applies() {
            self.fx = None;
            self.fx_rate = 0;
            return;
        }
        let word = self.handle.effects_word();
        let rate = self.handle.sample_rate();
        if word == self.fx_word && rate == self.fx_rate {
            return;
        }
        let effects = crate::audio::effects_of(word);
        self.fx = match (effects.any(), self.fx.take()) {
            (false, _) => None,
            (true, Some(mut fx)) if rate == self.fx_rate => {
                fx.set(effects);
                Some(fx)
            }
            (true, _) => Some(EffectsDsp::new(effects, rate)),
        };
        self.fx_word = word;
        self.fx_rate = rate;
    }

    fn flush_pending(&mut self) {
        if self.pending > 0 {
            self.consumed += self.pending;
            self.pending = 0;
        }
        let audible = self.consumed.saturating_sub(self.device_delay_samples);
        if audible > self.reported {
            self.handle.add_samples_played(audible - self.reported);
            self.reported = audible;
        }
    }

    fn apply_due_rate_changes(&mut self) {
        while let Some(speed) = self.consumer.take_due_rate() {
            self.flush_pending();
            self.handle.set_speed(speed);
        }
        // The sound before a gap has been read: the clock moves to the timestamp after it. Like a flush, the count
        // restarts here, so the clock holds at `pts` for the device delay while that sound leaves the speakers.
        while let Some(pts) = self.consumer.take_due_rebase() {
            self.flush_pending();
            self.consumed = 0;
            self.reported = 0;
            self.handle.reset_samples_played();
            self.handle.set_audio_base_pts(pts);
        }
    }

    pub(crate) fn fill_with<T: Copy>(
        &mut self,
        data: &mut [T],
        playing: bool,
        convert: impl Fn(f32) -> T,
    ) {
        let zero = convert(0.0f32);
        if !playing {
            data.fill(zero);
            return;
        }

        if self.handle.playback_epoch().is_none() {
            data.fill(zero);
            return;
        }

        let vol = self.handle.effective_volume();
        self.update_equalizer();
        self.update_effects();
        self.hold_back = self.handle.later_by_samples();
        let source_wide = self.handle.channels() as usize;
        self.consumer.set_frame_channels(source_wide);
        if source_wide > 2
            && source_wide == self.output_channels
            && self.fx.is_some()
            && source_wide <= MAX_EFFECT_CHANNELS
        {
            // With effects, a whole frame is read, then processed, then written.
            let channels = self.output_channels;
            let mut any_valid = false;
            let mut buffer = [0.0f32; MAX_EFFECT_CHANNELS];
            for frame in data.chunks_mut(channels) {
                self.apply_due_rate_changes();
                let mut whole = true;
                for (channel, slot) in buffer.iter_mut().take(channels).enumerate() {
                    let Some(sample) = self.read_source_sample() else {
                        whole = false;
                        break;
                    };
                    *slot = match self.eq.as_mut() {
                        Some(eq) => eq.process(channel, sample),
                        None => sample,
                    };
                }
                if whole {
                    if let Some(fx) = self.fx.as_mut() {
                        fx.process(buffer.get_mut(..channels).unwrap_or_default());
                    }
                    for (out, sample) in frame.iter_mut().zip(buffer) {
                        *out = convert(gain(sample, vol));
                    }
                } else {
                    frame.fill(zero);
                }
                any_valid |= whole;
            }
            self.flush_pending();
            self.track_stall(any_valid);
            return;
        }
        if source_wide > 2 && source_wide == self.output_channels {
            let channels = self.output_channels;
            let mut any_valid = false;
            for frame in data.chunks_mut(channels) {
                self.apply_due_rate_changes();
                let mut channel = 0;
                any_valid |= fill_interleaved(
                    frame,
                    channels,
                    |s| convert(gain(s, vol)),
                    || {
                        let sample = self.read_source_sample()?;
                        let sample = match self.eq.as_mut() {
                            Some(eq) => eq.process(channel, sample),
                            None => sample,
                        };
                        channel += 1;
                        Some(sample)
                    },
                );
            }
            self.flush_pending();
            self.track_stall(any_valid);
            return;
        }
        let source_channels = self.handle.channels().clamp(1, 2) as usize;
        let output_channels = self.output_channels;
        let mut any_valid_in_callback = false;
        // A bitstream passed through to a receiver is data, not sound: left as it is, as the effects are.
        let stereo_mode = if self.handle.volume_applies() {
            self.handle.stereo_mode()
        } else {
            crate::audio_effects::StereoMode::Stereo
        };

        for frame in data.chunks_mut(output_channels) {
            self.apply_due_rate_changes();
            let (left, right, valid) = if source_channels == 1 {
                match self.read_source_sample() {
                    Some(mono) => (mono, mono, true),
                    None => (0.0, 0.0, false),
                }
            } else {
                let left = self.read_source_sample();
                let right = left.and_then(|_| self.read_source_sample());
                match (left, right) {
                    (Some(l), Some(r)) => (l, r, true),
                    _ => (0.0, 0.0, false),
                }
            };

            if valid {
                any_valid_in_callback = true;
            }
            let (left, right) = match self.eq.as_mut() {
                Some(eq) if valid && source_channels == 1 => {
                    let mono = eq.process(0, left);
                    (mono, mono)
                }
                Some(eq) if valid => (eq.process(0, left), eq.process(1, right)),
                _ => (left, right),
            };
            let (left, right) = match self.fx.as_mut() {
                Some(fx) if valid => {
                    let mut pair = [left, right];
                    if source_channels == 1 {
                        // One channel: processed as one, so the widening leaves it alone.
                        fx.process(&mut pair[..1]);
                        (pair[0], pair[0])
                    } else {
                        fx.process(&mut pair);
                        (pair[0], pair[1])
                    }
                }
                _ => (left, right),
            };
            // A stereo mode picks which channel each speaker plays (a mono device mixes both anyway).
            let (left, right) = stereo_mode.apply(left, right);

            if !valid {
                for sample in frame.iter_mut() {
                    *sample = zero;
                }
            } else if output_channels == 1 {
                let mono = if source_channels == 1 {
                    left
                } else {
                    (left + right) * 0.5
                };
                if let Some(s) = frame.get_mut(0) {
                    *s = convert(gain(mono, vol));
                }
            } else {
                if let Some(s) = frame.get_mut(0) {
                    *s = convert(gain(left, vol));
                }
                if let Some(s) = frame.get_mut(1) {
                    *s = convert(gain(right, vol));
                }
            }

            if self.pending >= FLUSH_SAMPLES {
                self.flush_pending();
            }
        }
        self.flush_pending();
        self.track_stall(any_valid_in_callback);
    }

    fn track_stall(&mut self, any_valid_in_callback: bool) {
        if !any_valid_in_callback {
            self.empty_callback_count = self.empty_callback_count.saturating_add(1);
            if self.empty_callback_count >= STALL_CALLBACK_THRESHOLD {
                self.handle.set_audio_stalled(true);
            }
        } else {
            if self.empty_callback_count >= STALL_CALLBACK_THRESHOLD {
                self.handle.set_audio_stalled(false);
            }
            self.empty_callback_count = 0;
        }
    }

    #[inline]
    fn read_source_sample(&mut self) -> Option<f32> {
        // Sound later: silence first, counted as played, so the picture's clock runs on while the sound waits.
        if self.held_back < self.hold_back {
            self.held_back += 1;
            self.pending += 1;
            return Some(0.0);
        }
        // Less later than before: the sound that far ahead is skipped, not counted, and catches up.
        while self.held_back > self.hold_back {
            match self.consumer.read_sample() {
                ReadSample::Sample(_) => self.held_back -= 1,
                other => return self.on_read(other),
            }
        }
        let read = self.consumer.read_sample();
        self.on_read(read)
    }

    /// A read's sample, or what its absence means (a flush, the end, an underrun).
    #[inline]
    fn on_read(&mut self, read: ReadSample) -> Option<f32> {
        match read {
            ReadSample::Sample(s) => {
                self.pending += 1;
                Some(s)
            }
            ReadSample::Flushed => {
                self.pending = 0;
                self.consumed = 0;
                self.reported = 0;
                // After a seek the sound starts again from the new place: held back afresh.
                self.held_back = 0;
                if let Some(eq) = self.eq.as_mut() {
                    eq.reset();
                }
                self.handle.reset_samples_played();
                self.consumer.acknowledge_flush();
                None
            }
            // After the end of the sound, silence counts as played: the clock runs on, so video longer than
            // its sound plays to its end instead of waiting for audio that never comes.
            ReadSample::Empty if self.consumer.finished() => {
                self.pending += 1;
                Some(0.0)
            }
            ReadSample::Empty => None,
        }
    }
}

/// A sample at volume `vol`: limited to full scale when amplified (above 1), so an output that doesn't clip
/// floats itself (and integer formats) never wraps or overflows.
#[inline]
fn gain(sample: f32, vol: f32) -> f32 {
    if vol > 1.0 {
        (sample * vol).clamp(-1.0, 1.0)
    } else {
        sample * vol
    }
}

#[cfg(test)]
mod gain_tests {
    use super::gain;

    #[test]
    fn amplified_samples_stop_at_full_scale_and_others_pass_unchanged() {
        assert!((gain(0.4, 2.0) - 0.8).abs() < f32::EPSILON);
        assert!((gain(0.8, 2.0) - 1.0).abs() < f32::EPSILON, "limited");
        assert!(
            (gain(-0.8, 2.0) + 1.0).abs() < f32::EPSILON,
            "limited below too"
        );
        assert!((gain(0.9, 1.0) - 0.9).abs() < f32::EPSILON);
        assert!((gain(0.5, 0.5) - 0.25).abs() < f32::EPSILON);
    }
}

#[cfg(test)]
mod delay_tests {
    use std::time::Duration;

    use super::OutputPump;
    use crate::audio::AudioHandle;
    use crate::audio_ring_buffer::{audio_ring_buffer, RingBufferConfig};

    /// 1 kHz stereo, so a millisecond is one frame (two samples).
    fn rig() -> (
        AudioHandle,
        crate::audio_ring_buffer::RingBufferProducer,
        OutputPump,
    ) {
        let handle = AudioHandle::new();
        handle.set_audio_format(1000, 2);
        handle.set_audio_base_pts(Duration::ZERO);
        let (producer, consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 12,
            prefill_samples: 2,
        });
        let pump = OutputPump::new(consumer, handle.clone(), 2);
        handle.start_playback_epoch();
        (handle, producer, pump)
    }

    /// Samples 1, 2, 3...: which of the sound came out, and where.
    fn counting(from: usize, samples: usize) -> Vec<f32> {
        (from..from + samples).map(|i| i as f32).collect()
    }

    #[test]
    fn sound_later_plays_silence_first_and_the_clock_runs_through_it() {
        let (handle, producer, mut pump) = rig();
        handle.set_user_delay_us(10_000);
        producer.write(&counting(1, 40));
        let mut out = vec![-1.0f32; 60];
        pump.fill_with(&mut out, true, |s| s);
        assert_eq!(&out[..20], &[0.0; 20], "10 ms of silence");
        assert_eq!(
            &out[20..],
            counting(1, 40).as_slice(),
            "then the sound, in order"
        );
        // The picture's clock counted the silence: 30 ms in, while the sound is at 20 ms.
        assert_eq!(handle.position_for_sync(), Duration::from_millis(30));
    }

    #[test]
    fn less_delay_skips_the_sound_in_between_and_a_seek_holds_it_back_again() {
        let (handle, producer, mut pump) = rig();
        handle.set_user_delay_us(10_000);
        producer.write(&counting(1, 200));
        pump.fill_with(&mut [0.0f32; 40], true, |s| s);
        // No delay now: the 10 ms the sound was behind is skipped, uncounted, so it's in step with the clock.
        handle.set_user_delay_us(0);
        let mut out = vec![0.0f32; 4];
        pump.fill_with(&mut out, true, |s| s);
        assert_eq!(out, counting(41, 4));
        assert_eq!(handle.position_for_sync(), Duration::from_millis(22));
        // A seek: the new place's sound is held back again from its start.
        handle.set_user_delay_us(2_000);
        producer.request_flush();
        producer.write(&counting(1000, 8));
        let mut out = vec![-1.0f32; 12];
        pump.fill_with(&mut out, true, |s| s);
        let sound_at = out
            .iter()
            .position(|&s| s == 1000.0)
            .expect("the new sound plays");
        assert!(out[..sound_at].iter().all(|&s| s == 0.0));
        assert!(
            sound_at >= 4,
            "held back 2 ms (4 samples) after the seek: {out:?}"
        );
    }
}

#[cfg(test)]
mod equalizer_tests {
    use std::time::Duration;

    use super::OutputPump;
    use crate::audio::{AudioHandle, Equalizer};
    use crate::audio_ring_buffer::{audio_ring_buffer, RingBufferConfig, RingBufferProducer};

    fn rig() -> (AudioHandle, RingBufferProducer, OutputPump) {
        let handle = AudioHandle::new();
        handle.set_audio_format(48_000, 2);
        handle.set_audio_base_pts(Duration::ZERO);
        let (producer, consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 16,
            prefill_samples: 2,
        });
        let pump = OutputPump::new(consumer, handle.clone(), 2);
        handle.start_playback_epoch();
        (handle, producer, pump)
    }

    /// A stereo 1 kHz tone, as interleaved samples.
    fn tone(frames: usize) -> Vec<f32> {
        (0..frames)
            .flat_map(|i| {
                let s = 0.5 * (2.0 * std::f32::consts::PI * i as f32 / 48.0).sin();
                [s, -s]
            })
            .collect()
    }

    fn boosted() -> Equalizer {
        let mut eq = Equalizer::FLAT;
        eq.bands_db[4] = 20.0;
        eq
    }

    #[test]
    fn off_passes_the_sound_bit_exact() {
        let (handle, producer, mut pump) = rig();
        let sound = tone(256);
        let mut out = vec![0.0f32; sound.len()];
        // On for a while, then off: what was filtered before leaves no trace.
        handle.set_equalizer(Some(boosted()));
        producer.write(&sound);
        pump.fill_with(&mut out, true, |s| s);
        handle.set_equalizer(None);
        producer.write(&sound);
        pump.fill_with(&mut out, true, |s| s);
        assert_eq!(out, sound);
    }

    #[test]
    fn on_changes_the_sound_and_a_bitstream_is_left_alone() {
        let (handle, producer, mut pump) = rig();
        handle.set_equalizer(Some(boosted()));
        let sound = tone(256);
        producer.write(&sound);
        let mut out = vec![0.0f32; sound.len()];
        pump.fill_with(&mut out, true, |s| s);
        assert_ne!(out, sound);
        assert!(out.iter().all(|s| s.abs() <= 1.0));

        handle.set_bitstream(true);
        producer.write(&sound);
        pump.fill_with(&mut out, true, |s| s);
        assert_eq!(out, sound);
    }

    #[test]
    fn a_seek_leaves_no_sound_ringing_from_before() {
        let (handle, producer, mut pump) = rig();
        handle.set_equalizer(Some(boosted()));
        producer.write(&tone(4800));
        pump.fill_with(&mut vec![0.0f32; 9600], true, |s| s);
        // The new place is silent: so is what plays.
        producer.request_flush();
        producer.write(&[0.0; 512]);
        let mut out = vec![-1.0f32; 512];
        pump.fill_with(&mut out, true, |s| s);
        assert!(out.iter().all(|&s| s == 0.0), "{:?}", &out[..16]);
    }
}

#[cfg(test)]
mod effects_tests {
    use std::time::Duration;

    use super::OutputPump;
    use crate::audio::AudioHandle;
    use crate::audio_effects::AudioEffects;
    use crate::audio_ring_buffer::{audio_ring_buffer, RingBufferConfig, RingBufferProducer};

    fn rig(channels: u32) -> (AudioHandle, RingBufferProducer, OutputPump) {
        let handle = AudioHandle::new();
        handle.set_audio_format(48_000, channels);
        handle.set_audio_base_pts(Duration::ZERO);
        let (producer, consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 18,
            prefill_samples: 2,
        });
        let pump = OutputPump::new(consumer, handle.clone(), channels as usize);
        handle.start_playback_epoch();
        (handle, producer, pump)
    }

    fn quiet(frames: usize, channels: usize) -> Vec<f32> {
        (0..frames)
            .flat_map(|i| {
                let s = 0.05 * (2.0 * std::f32::consts::PI * i as f32 / 48.0).sin();
                std::iter::repeat_n(s, channels)
            })
            .collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
    }

    /// The compressor's makeup gain raises a quiet sound, in stereo and in 5.1; off, it passes bit exact; a bitstream
    /// is left alone.
    #[test]
    fn effects_apply_to_stereo_and_surround_and_off_is_bit_exact() {
        for channels in [2u32, 6] {
            let (handle, producer, mut pump) = rig(channels);
            let sound = quiet(9_600, channels as usize);
            let mut out = vec![0.0f32; sound.len()];
            handle.set_audio_effects(AudioEffects {
                compressor: true,
                ..Default::default()
            });
            assert!(handle.audio_effects().compressor);
            producer.write(&sound);
            pump.fill_with(&mut out, true, |s| s);
            let tail = out.len() / 2;
            assert!(
                rms(&out[tail..]) > rms(&sound[tail..]) * 1.5,
                "{channels} channels louder"
            );
            handle.set_audio_effects(AudioEffects::default());
            producer.write(&sound);
            pump.fill_with(&mut out, true, |s| s);
            assert_eq!(out, sound, "{channels} channels: off is untouched");
            handle.set_audio_effects(AudioEffects {
                compressor: true,
                ..Default::default()
            });
            handle.set_bitstream(true);
            producer.write(&sound);
            pump.fill_with(&mut out, true, |s| s);
            assert_eq!(out, sound, "a bitstream passes as it is");
        }
        let handle = AudioHandle::new();
        handle.set_audio_effects(AudioEffects {
            widening: f32::NAN,
            normalize: true,
            compressor: false,
        });
        assert_eq!(
            handle.audio_effects(),
            AudioEffects {
                widening: 0.0,
                normalize: true,
                compressor: false
            }
        );
    }

    /// Each stereo mode through the callback: which channel each speaker plays, taking effect on the next buffer; the
    /// effects are left as they were; a bitstream passes untouched.
    #[test]
    fn stereo_modes_pick_the_channel_each_speaker_plays() {
        use crate::audio_effects::StereoMode;
        let (handle, producer, mut pump) = rig(2);
        handle.set_audio_effects(AudioEffects {
            widening: 0.5,
            ..Default::default()
        });
        let before = handle.audio_effects();
        handle.set_audio_effects(AudioEffects::default());
        // Left at 0.5, right at -0.25, for a while.
        let sound: Vec<f32> = (0..4_800).flat_map(|_| [0.5f32, -0.25]).collect();
        let mut out = vec![0.0f32; sound.len()];
        for (mode, want) in [
            (StereoMode::Stereo, (0.5, -0.25)),
            (StereoMode::Mono, (0.125, 0.125)),
            (StereoMode::Left, (0.5, 0.5)),
            (StereoMode::Right, (-0.25, -0.25)),
            (StereoMode::Reverse, (-0.25, 0.5)),
        ] {
            handle.set_stereo_mode(mode);
            assert_eq!(handle.stereo_mode(), mode);
            producer.write(&sound);
            pump.fill_with(&mut out, true, |s| s);
            for frame in out.chunks(2) {
                assert_eq!((frame[0], frame[1]), want, "{mode:?}");
            }
        }
        // Effects and the stereo mode are set apart: neither changes the other.
        handle.set_audio_effects(before);
        handle.set_stereo_mode(StereoMode::Left);
        assert_eq!(handle.audio_effects(), before);
        handle.set_audio_effects(AudioEffects::default());
        assert_eq!(handle.stereo_mode(), StereoMode::Left);
        // A bitstream (the volume doesn't apply): untouched.
        handle.set_bitstream(true);
        producer.write(&sound);
        pump.fill_with(&mut out, true, |s| s);
        assert_eq!(out, sound, "a bitstream passes as it is");
    }
}
