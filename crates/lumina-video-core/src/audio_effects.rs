//! VLC's audio effects beside the equalizer: a dynamic range compressor, stereo widening and volume normalisation.
//! They run in the audio callback, after the equalizer and before the volume, on decoded sound only (a bitstream
//! passes untouched). No allocation or lock per sample; the settings are atomics the callback reads.

/// Which effects are on.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AudioEffects {
    /// VLC's Compressor with its defaults: loud parts brought down, quiet parts up.
    pub compressor: bool,
    /// VLC's Stereo Widening: how much wider the stereo image gets, 0 (off) to 1.
    pub widening: f32,
    /// VLC's Volume Normalizer: loudness evened out over a few seconds, at most twice as loud.
    pub normalize: bool,
}

impl AudioEffects {
    /// Whether any effect is on (none: the sound passes untouched).
    #[must_use]
    pub fn any(&self) -> bool {
        self.compressor || self.normalize || self.widening > 0.0
    }
}

/// VLC's stereo modes (Audio ▸ Stereo Mode; `src/audio_output/output.c`, applied by its remap filter): which channel
/// each speaker plays, for stereo sound. Applied after the effects and before the volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StereoMode {
    /// As it is.
    #[default]
    Stereo,
    /// Both speakers play the two channels mixed: (left + right) / 2.
    Mono,
    /// Both speakers play the left channel (one language of a dual-language broadcast, a karaoke voice).
    Left,
    /// Both speakers play the right channel.
    Right,
    /// Left and right swapped.
    Reverse,
}

impl StereoMode {
    /// One frame's (left, right) as the speakers get them.
    #[must_use]
    pub fn apply(self, left: f32, right: f32) -> (f32, f32) {
        match self {
            Self::Stereo => (left, right),
            Self::Mono => {
                let mono = (left + right) * 0.5;
                (mono, mono)
            }
            Self::Left => (left, left),
            Self::Right => (right, right),
            Self::Reverse => (right, left),
        }
    }

    /// As one byte, for the callback's atomic.
    #[must_use]
    pub(crate) fn to_byte(self) -> u8 {
        match self {
            Self::Stereo => 0,
            Self::Mono => 1,
            Self::Left => 2,
            Self::Right => 3,
            Self::Reverse => 4,
        }
    }

    /// From [`StereoMode::to_byte`]; anything else is `Stereo`.
    #[must_use]
    pub(crate) fn from_byte(byte: u8) -> Self {
        match byte {
            1 => Self::Mono,
            2 => Self::Left,
            3 => Self::Right,
            4 => Self::Reverse,
            _ => Self::Stereo,
        }
    }
}

/// VLC's compressor defaults (`modules/audio_filter/compressor.c`).
const THRESHOLD_DB: f32 = -11.0;
const RATIO: f32 = 4.0;
const KNEE_DB: f32 = 5.0;
const MAKEUP_DB: f32 = 7.0;
const ATTACK_S: f32 = 0.025;
const RELEASE_S: f32 = 0.1;
/// The normaliser: the loudness aimed for (RMS, dBFS), the most it amplifies (VLC's `norm-max-level` 2), and how
/// slowly it follows (its window, about VLC's 20 buffers).
const NORMAL_RMS_DB: f32 = -20.0;
const NORMAL_MAX_GAIN: f32 = 2.0;
const NORMAL_WINDOW_S: f32 = 3.0;
/// Below this the sound is silence: the normaliser doesn't raise it.
const SILENCE_RMS: f32 = 1e-4;

fn db_to_gain(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

fn gain_to_db(gain: f32) -> f32 {
    20.0 * gain.max(1e-9).log10()
}

/// A one-pole smoothing coefficient for a time constant at a sample rate.
fn coefficient(seconds: f32, rate: u32) -> f32 {
    (-1.0 / (seconds * rate.max(1) as f32)).exp()
}

/// The effects' running state for one sound (its rate).
pub(crate) struct EffectsDsp {
    effects: AudioEffects,
    envelope: f32,
    attack: f32,
    release: f32,
    mean_square: f32,
    window: f32,
    normal_gain: f32,
}

impl EffectsDsp {
    pub(crate) fn new(effects: AudioEffects, rate: u32) -> Self {
        Self {
            effects,
            envelope: 0.0,
            attack: coefficient(ATTACK_S, rate),
            release: coefficient(RELEASE_S, rate),
            mean_square: 0.0,
            window: coefficient(NORMAL_WINDOW_S, rate),
            normal_gain: 1.0,
        }
    }

    /// Other settings, the state kept (no jump in the sound).
    pub(crate) fn set(&mut self, effects: AudioEffects) {
        self.effects = effects;
    }

    /// The compressor's gain (linear) for a level (linear peak), soft-kneed.
    fn compressor_gain(level: f32) -> f32 {
        let input = gain_to_db(level);
        let over = input - THRESHOLD_DB;
        let reduction = if over <= -KNEE_DB / 2.0 {
            0.0
        } else if over >= KNEE_DB / 2.0 {
            over - over / RATIO
        } else {
            // Inside the knee: the reduction eases in.
            let x = over + KNEE_DB / 2.0;
            (1.0 - 1.0 / RATIO) * x * x / (2.0 * KNEE_DB)
        };
        db_to_gain(MAKEUP_DB - reduction)
    }

    /// One frame of samples (each channel's), in place. Stereo widening applies to two channels only.
    pub(crate) fn process(&mut self, frame: &mut [f32]) {
        // A sample that isn't a number, or far out of range (broken media), mustn't stick in the running levels.
        for sample in frame.iter_mut() {
            *sample = if sample.is_finite() {
                sample.clamp(-4.0, 4.0)
            } else {
                0.0
            };
        }
        if frame.len() == 2 && self.effects.widening > 0.0 {
            if let [left, right] = frame {
                let mid = (*left + *right) * 0.5;
                let side = (*left - *right) * 0.5 * (1.0 + self.effects.widening.min(1.0) * 1.5);
                *left = mid + side;
                *right = mid - side;
            }
        }
        let peak = frame.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        if self.effects.normalize {
            let square = frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32;
            self.mean_square = self.window * self.mean_square + (1.0 - self.window) * square;
            let rms = self.mean_square.sqrt();
            let wanted = if rms < SILENCE_RMS {
                self.normal_gain
            } else {
                (db_to_gain(NORMAL_RMS_DB) / rms).clamp(0.25, NORMAL_MAX_GAIN)
            };
            // The gain follows as slowly as the measure, so it never pumps.
            self.normal_gain = self.window * self.normal_gain + (1.0 - self.window) * wanted;
        }
        let mut gain = if self.effects.normalize {
            self.normal_gain
        } else {
            1.0
        };
        if self.effects.compressor {
            let level = peak * gain;
            let smoothing = if level > self.envelope {
                self.attack
            } else {
                self.release
            };
            self.envelope = smoothing * self.envelope + (1.0 - smoothing) * level;
            gain *= Self::compressor_gain(self.envelope);
        }
        for sample in frame.iter_mut() {
            // Made louder, it's kept within range rather than clipped by the device.
            *sample = (*sample * gain).clamp(-1.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_stereo_mode_maps_the_channels_as_vlc() {
        let modes = [
            (StereoMode::Stereo, (1.0, 0.0), (0.2, -0.6)),
            (StereoMode::Mono, (0.5, 0.5), (-0.2, -0.2)),
            (StereoMode::Left, (1.0, 1.0), (0.2, 0.2)),
            (StereoMode::Right, (0.0, 0.0), (-0.6, -0.6)),
            (StereoMode::Reverse, (0.0, 1.0), (-0.6, 0.2)),
        ];
        for (mode, one, two) in modes {
            assert_eq!(mode.apply(1.0, 0.0), one, "{mode:?}");
            let (l, r) = mode.apply(0.2, -0.6);
            assert!(
                (l - two.0).abs() < 1e-6 && (r - two.1).abs() < 1e-6,
                "{mode:?}: {l}, {r}"
            );
            assert_eq!(StereoMode::from_byte(mode.to_byte()), mode);
        }
        assert_eq!(
            StereoMode::from_byte(200),
            StereoMode::Stereo,
            "an unknown byte"
        );
    }

    const RATE: u32 = 48_000;

    /// The RMS of a stereo sine at `amplitude`, `seconds` long, through `effects`, measured over its last second.
    fn run(effects: AudioEffects, amplitude: f32, seconds: f32, anti_phase: bool) -> (f32, f32) {
        let mut dsp = EffectsDsp::new(effects, RATE);
        let n = (seconds * RATE as f32) as usize;
        let (mut sum_mid, mut sum_side, mut count) = (0.0f64, 0.0f64, 0usize);
        for i in 0..n {
            let s = amplitude * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / RATE as f32).sin();
            let mut frame = [s, if anti_phase { -s * 0.5 } else { s }];
            dsp.process(&mut frame);
            if i + RATE as usize >= n {
                sum_mid += f64::from((frame[0] + frame[1]) * 0.5).powi(2);
                sum_side += f64::from((frame[0] - frame[1]) * 0.5).powi(2);
                count += 1;
            }
        }
        (
            ((sum_mid / count as f64).sqrt()) as f32,
            ((sum_side / count as f64).sqrt()) as f32,
        )
    }

    #[test]
    fn nothing_on_leaves_the_sound_as_it_was() {
        let (mid, _) = run(AudioEffects::default(), 0.5, 1.5, false);
        assert!((mid - 0.5 / 2f32.sqrt()).abs() < 1e-3, "{mid}");
        assert!(!AudioEffects::default().any());
    }

    #[test]
    fn the_compressor_brings_loud_and_quiet_closer() {
        let on = AudioEffects {
            compressor: true,
            ..Default::default()
        };
        let (loud, _) = run(on, 0.9, 2.0, false);
        let (quiet, _) = run(on, 0.05, 2.0, false);
        let before = gain_to_db(0.9 / 0.05);
        let after = gain_to_db(loud / quiet);
        assert!(
            after < before - 4.0,
            "range {before} dB before, {after} dB after"
        );
        assert!(
            loud <= 1.0 / 2f32.sqrt() + 1e-3,
            "kept within range: {loud}"
        );
        assert!(
            quiet > 0.05 / 2f32.sqrt() * 1.5,
            "quiet parts up (makeup gain): {quiet}"
        );
    }

    #[test]
    fn widening_raises_the_side_and_keeps_the_middle() {
        let wide = AudioEffects {
            widening: 1.0,
            ..Default::default()
        };
        let (mid_off, side_off) = run(AudioEffects::default(), 0.3, 1.5, true);
        let (mid_on, side_on) = run(wide, 0.3, 1.5, true);
        assert!(
            (mid_on - mid_off).abs() < 1e-3,
            "middle kept: {mid_off} {mid_on}"
        );
        assert!(
            side_on > side_off * 2.0,
            "side wider: {side_off} -> {side_on}"
        );
        let (_, mono_side) = run(wide, 0.3, 1.5, false);
        assert!(mono_side < 1e-4, "a mono sound stays mono: {mono_side}");
    }

    #[test]
    fn normalizing_evens_out_loudness_but_never_raises_silence() {
        let on = AudioEffects {
            normalize: true,
            ..Default::default()
        };
        let (quiet, _) = run(on, 0.02, 20.0, false);
        let (loud, _) = run(on, 0.8, 20.0, false);
        assert!(
            quiet > 0.02 / 2f32.sqrt() * 1.8,
            "a quiet sound up to twice: {quiet}"
        );
        assert!(loud < 0.8 / 2f32.sqrt() * 0.5, "a loud one down: {loud}");
        let (silence, _) = run(on, 0.0, 5.0, false);
        assert!(silence == 0.0, "{silence}");
    }

    #[test]
    fn odd_samples_stay_in_range() {
        let all = AudioEffects {
            compressor: true,
            widening: 1.0,
            normalize: true,
        };
        let mut dsp = EffectsDsp::new(all, RATE);
        for s in [
            f32::MAX,
            -f32::MAX,
            f32::NAN,
            f32::INFINITY,
            0.0,
            1.0,
            -1.0,
            1e-30,
        ] {
            let mut frame = [s, -s];
            dsp.process(&mut frame);
            assert!(
                frame.iter().all(|v| v.is_finite() && v.abs() <= 1.0),
                "{s}: {frame:?}"
            );
        }
        // And the levels recover: an ordinary sound afterwards isn't stuck quiet.
        let mut frame = [0.0f32; 2];
        for i in 0..RATE as usize * 10 {
            let v = 0.1 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / RATE as f32).sin();
            frame = [v, v];
            dsp.process(&mut frame);
        }
        assert!(frame.iter().all(|v| v.is_finite()));
        assert!(
            dsp.normal_gain > 0.5,
            "normal gain recovered: {}",
            dsp.normal_gain
        );
    }
}
