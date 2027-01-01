//! VLC's 10-band audio equalizer: its bands, presets and filter, so a setting or preset sounds as it does in VLC.
//!
//! Each band is a band-pass filter an octave wide (VLC's, from equ-xmms) whose output is mixed back with a quarter of
//! the source: a band at 0 dB adds nothing, and the preamp's VLC default of 12 dB brings the mix back to about the
//! source's own level. The settings reach the output pump through [`crate::audio::AudioHandle::set_equalizer`].

/// How many bands the equalizer has.
pub const EQ_BANDS: usize = 10;

/// The centre of each band, in Hz: VLC's classic set (not its ISO one).
pub const EQ_BANDS_HZ: [f32; EQ_BANDS] = [
    60.0, 170.0, 310.0, 600.0, 1000.0, 3000.0, 6000.0, 12000.0, 14000.0, 16000.0,
];

/// The furthest a band or the preamp goes either way, in dB.
pub const EQ_MAX_DB: f32 = 20.0;

/// How much of the source VLC mixes with the bands' output (`EQZ_IN_FACTOR`); a band's gain is scaled the same.
const IN_FACTOR: f32 = 0.25;

/// Equalizer settings: a preamp and a gain per band of [`EQ_BANDS_HZ`], in dB, each within ±[`EQ_MAX_DB`].
/// The preamp is VLC's: 12 dB with every band at 0 is about the source's own level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Equalizer {
    /// Gain before the bands, in dB.
    pub preamp_db: f32,
    /// Gain of each band, in dB, in the order of [`EQ_BANDS_HZ`].
    pub bands_db: [f32; EQ_BANDS],
}

impl Equalizer {
    /// VLC's Flat preset: every band at 0 dB, preamp 12 dB.
    pub const FLAT: Self = Self {
        preamp_db: 12.0,
        bands_db: [0.0; EQ_BANDS],
    };

    /// The same settings with every value brought within ±[`EQ_MAX_DB`] (a value that isn't a number is 0).
    #[must_use]
    pub fn clamped(self) -> Self {
        let db = |v: f32| {
            if v.is_nan() {
                0.0
            } else {
                v.clamp(-EQ_MAX_DB, EQ_MAX_DB)
            }
        };
        Self {
            preamp_db: db(self.preamp_db),
            bands_db: self.bands_db.map(db),
        }
    }
}

impl Default for Equalizer {
    fn default() -> Self {
        Self::FLAT
    }
}

const fn preset(preamp_db: f32, bands_db: [f32; EQ_BANDS]) -> Equalizer {
    Equalizer {
        preamp_db,
        bands_db,
    }
}

/// VLC's presets, with their names as VLC shows them, from VLC's `modules/audio_filter/equalizer_presets.h`. VLC
/// writes some zero bands as -1.11022e-15 (rounding noise); they are 0 here.
pub const EQ_PRESETS: &[(&str, Equalizer)] = &[
    ("Flat", Equalizer::FLAT),
    (
        "Classical",
        preset(12.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -7.2, -7.2, -7.2, -9.6]),
    ),
    (
        "Club",
        preset(6.0, [0.0, 0.0, 8.0, 5.6, 5.6, 5.6, 3.2, 0.0, 0.0, 0.0]),
    ),
    (
        "Dance",
        preset(5.0, [9.6, 7.2, 2.4, 0.0, 0.0, -5.6, -7.2, -7.2, 0.0, 0.0]),
    ),
    (
        "Full bass",
        preset(
            5.0,
            [-8.0, 9.6, 9.6, 5.6, 1.6, -4.0, -8.0, -10.4, -11.2, -11.2],
        ),
    ),
    (
        "Full bass and treble",
        preset(4.0, [7.2, 5.6, 0.0, -7.2, -4.8, 1.6, 8.0, 11.2, 12.0, 12.0]),
    ),
    (
        "Full treble",
        preset(
            3.0,
            [-9.6, -9.6, -9.6, -4.0, 2.4, 11.2, 16.0, 16.0, 16.0, 16.8],
        ),
    ),
    (
        "Headphones",
        preset(4.0, [4.8, 11.2, 5.6, -3.2, -2.4, 1.6, 4.8, 9.6, 12.8, 14.4]),
    ),
    (
        "Large Hall",
        preset(5.0, [10.4, 10.4, 5.6, 5.6, 0.0, -4.8, -4.8, -4.8, 0.0, 0.0]),
    ),
    (
        "Live",
        preset(7.0, [-4.8, 0.0, 4.0, 5.6, 5.6, 5.6, 4.0, 2.4, 2.4, 2.4]),
    ),
    (
        "Party",
        preset(6.0, [7.2, 7.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.2, 7.2]),
    ),
    (
        "Pop",
        preset(6.0, [-1.6, 4.8, 7.2, 8.0, 5.6, 0.0, -2.4, -2.4, -1.6, -1.6]),
    ),
    (
        "Reggae",
        preset(8.0, [0.0, 0.0, 0.0, -5.6, 0.0, 6.4, 6.4, 0.0, 0.0, 0.0]),
    ),
    (
        "Rock",
        preset(
            5.0,
            [8.0, 4.8, -5.6, -8.0, -3.2, 4.0, 8.8, 11.2, 11.2, 11.2],
        ),
    ),
    (
        "Ska",
        preset(6.0, [-2.4, -4.8, -4.0, 0.0, 4.0, 5.6, 8.8, 9.6, 11.2, 9.6]),
    ),
    (
        "Soft",
        preset(5.0, [4.8, 1.6, 0.0, -2.4, 0.0, 4.0, 8.0, 9.6, 11.2, 12.0]),
    ),
    (
        "Soft rock",
        preset(7.0, [4.0, 4.0, 2.4, 0.0, -4.0, -5.6, -3.2, 0.0, 2.4, 8.8]),
    ),
    (
        "Techno",
        preset(5.0, [8.0, 5.6, 0.0, -5.6, -4.8, 0.0, 8.0, 9.6, 9.6, 8.8]),
    ),
];

/// The widest sound filtered: 7.1. Channels past it (none in practice) pass unfiltered.
const MAX_CHANNELS: usize = 8;

#[derive(Debug, Clone, Copy, Default)]
struct Band {
    alpha: f32,
    beta: f32,
    gamma: f32,
    /// The band's gain as VLC mixes it: `IN_FACTOR * (10^(dB/20) - 1)`, 0 at 0 dB.
    amp: f32,
}

/// The filter the output pump runs, one history per channel per band. Owned by the pump (the audio callback's
/// thread); fixed size, so setting it up or running it never allocates.
#[derive(Debug, Clone)]
pub(crate) struct EqFilter {
    bands: [Band; EQ_BANDS],
    /// Bands below Nyquist at the current rate; [`EQ_BANDS_HZ`] ascends, so they're the first `active`.
    active: usize,
    preamp: f32,
    /// Each channel's last two inputs, newest first.
    x: [[f32; 2]; MAX_CHANNELS],
    /// Each channel's and band's last two outputs, newest first.
    y: [[[f32; 2]; EQ_BANDS]; MAX_CHANNELS],
}

fn linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

impl EqFilter {
    pub(crate) fn new(settings: &Equalizer, sample_rate: u32) -> Self {
        let mut filter = Self {
            bands: [Band::default(); EQ_BANDS],
            active: 0,
            preamp: 1.0,
            x: [[0.0; 2]; MAX_CHANNELS],
            y: [[[0.0; 2]; EQ_BANDS]; MAX_CHANNELS],
        };
        filter.set(settings, sample_rate);
        filter
    }

    /// New settings or rate; the history is kept, as VLC does, so moving a slider doesn't click.
    pub(crate) fn set(&mut self, settings: &Equalizer, sample_rate: u32) {
        let settings = settings.clamped();
        let rate = sample_rate.max(1) as f32;
        // VLC's coefficients for a band an octave wide (equ-xmms).
        let octave = 2.0f32.powf(0.5);
        let octave_1 = 0.5 * (octave + 1.0);
        let octave_2 = 0.5 * (octave - 1.0);
        self.active = 0;
        for ((band, &hz), &db) in self
            .bands
            .iter_mut()
            .zip(EQ_BANDS_HZ.iter())
            .zip(settings.bands_db.iter())
        {
            if hz >= 0.5 * rate {
                break;
            }
            let theta_1 = 2.0 * std::f32::consts::PI * hz / rate;
            let theta_2 = theta_1 / octave;
            let sin = theta_2.sin();
            let sin_prd = (theta_2 * octave_1).sin() * (theta_2 * octave_2).sin();
            let sin_hlf = sin * 0.5;
            let den = sin_hlf + sin_prd;
            *band = Band {
                alpha: sin_prd / den,
                beta: (sin_hlf - sin_prd) / den,
                gamma: sin * theta_1.cos() / den,
                amp: IN_FACTOR * (linear(db) - 1.0),
            };
            self.active += 1;
        }
        self.preamp = linear(settings.preamp_db);
    }

    /// Forgets the sound so far: after a seek, the old place's sound mustn't ring into the new one.
    pub(crate) fn reset(&mut self) {
        self.x = [[0.0; 2]; MAX_CHANNELS];
        self.y = [[[0.0; 2]; EQ_BANDS]; MAX_CHANNELS];
    }

    /// One sample of channel `channel`, filtered and limited to full scale.
    #[inline]
    pub(crate) fn process(&mut self, channel: usize, sample: f32) -> f32 {
        let (Some(xs), Some(ys)) = (self.x.get_mut(channel), self.y.get_mut(channel)) else {
            return sample;
        };
        // A sample that isn't a number would stay in the history and silence everything after it.
        let x = if sample.is_finite() { sample } else { 0.0 };
        let mut bands_out = 0.0;
        for (band, y) in self.bands.iter().zip(ys.iter_mut()).take(self.active) {
            let out = band.alpha * (x - xs[1]) + band.gamma * y[0] - band.beta * y[1];
            *y = [out, y[0]];
            bands_out += out * band.amp;
        }
        *xs = [x, xs[0]];
        (self.preamp * (IN_FACTOR * x + bands_out)).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn sine(hz: f32, amplitude: f32, samples: usize) -> impl Iterator<Item = f32> {
        (0..samples).map(move |i| {
            amplitude * (2.0 * std::f32::consts::PI * hz * i as f32 / RATE as f32).sin()
        })
    }

    /// The level change in dB a setting gives a sine at `hz`, measured after a second to settle.
    fn gain_db(settings: &Equalizer, hz: f32, amplitude: f32) -> f32 {
        let mut filter = EqFilter::new(settings, RATE);
        let (mut sum_in, mut sum_out) = (0.0f64, 0.0f64);
        for (i, s) in sine(hz, amplitude, 2 * RATE as usize).enumerate() {
            let out = filter.process(0, s);
            if i >= RATE as usize {
                sum_in += f64::from(s * s);
                sum_out += f64::from(out * out);
            }
        }
        (10.0 * (sum_out / sum_in).log10()) as f32
    }

    fn with_band(band: usize, db: f32) -> Equalizer {
        let mut eq = Equalizer::FLAT;
        eq.bands_db[band] = db;
        eq
    }

    #[test]
    fn flat_is_about_the_source_level_everywhere() {
        for hz in [40.0, 100.0, 1000.0, 5000.0, 15000.0] {
            let db = gain_db(&Equalizer::FLAT, hz, 0.1);
            assert!(db.abs() < 0.1, "{hz} Hz: {db} dB");
        }
    }

    #[test]
    fn a_boosted_band_raises_its_frequency_and_leaves_a_far_one() {
        let eq = with_band(4, 12.0); // 1 kHz
        let at = gain_db(&eq, 1000.0, 0.05);
        assert!((at - 12.0).abs() < 0.5, "at the band: {at} dB");
        let far = gain_db(&eq, 60.0, 0.05);
        assert!(far.abs() < 0.5, "far away: {far} dB");
    }

    #[test]
    fn a_cut_band_lowers_its_frequency_and_leaves_a_far_one() {
        let eq = with_band(0, -12.0); // 60 Hz
        let at = gain_db(&eq, 60.0, 0.5);
        assert!((at + 12.0).abs() < 0.5, "at the band: {at} dB");
        let far = gain_db(&eq, 6000.0, 0.5);
        assert!(far.abs() < 0.5, "far away: {far} dB");
    }

    #[test]
    fn the_preamp_scales_the_whole_sound() {
        let mut eq = Equalizer::FLAT;
        eq.preamp_db = 6.0;
        for hz in [100.0, 3000.0] {
            let db = gain_db(&eq, hz, 0.1);
            assert!((db + 6.0).abs() < 0.2, "{hz} Hz: {db} dB, 6 dB under flat");
        }
    }

    #[test]
    fn output_stays_within_full_scale() {
        let eq = Equalizer {
            preamp_db: EQ_MAX_DB,
            bands_db: [EQ_MAX_DB; EQ_BANDS],
        };
        let mut filter = EqFilter::new(&eq, RATE);
        for s in sine(1000.0, 1.0, RATE as usize) {
            let out = filter.process(0, s);
            assert!(out.abs() <= 1.0, "{out}");
        }
        // A sample that isn't a number is taken as silence and leaves the history a number.
        assert!(filter.process(0, f32::NAN).is_finite());
        assert!(filter.process(0, f32::INFINITY).is_finite());
        assert!(filter.process(0, 0.0).is_finite());
        assert_eq!(EqFilter::new(&eq, RATE).process(0, f32::NAN), 0.0);
    }

    #[test]
    fn bands_at_or_above_nyquist_are_skipped() {
        let filter = EqFilter::new(&Equalizer::FLAT, 24_000);
        assert_eq!(
            filter.active, 7,
            "12 kHz and up are at or above 12 kHz Nyquist"
        );
        let mut filter = EqFilter::new(
            &Equalizer {
                preamp_db: 0.0,
                bands_db: [EQ_MAX_DB; EQ_BANDS],
            },
            22_050,
        );
        for i in 0..22_050 {
            assert!(filter
                .process(0, if i % 2 == 0 { 0.5 } else { -0.5 })
                .is_finite());
        }
    }

    #[test]
    fn reset_forgets_the_sound_so_far() {
        let mut filter = EqFilter::new(&with_band(4, 20.0), RATE);
        for s in sine(1000.0, 0.5, 4800) {
            filter.process(0, s);
        }
        assert_ne!(filter.process(0, 0.0), 0.0, "the band still rings");
        filter.reset();
        assert_eq!(filter.process(0, 0.0), 0.0);
    }

    #[test]
    fn channels_are_filtered_apart() {
        let mut filter = EqFilter::new(&with_band(4, 20.0), RATE);
        for s in sine(1000.0, 0.5, 4800) {
            filter.process(0, s);
        }
        assert_eq!(filter.process(1, 0.0), 0.0, "channel 1 heard nothing");
        assert_eq!(
            filter.process(MAX_CHANNELS, 0.25),
            0.25,
            "past 7.1: unfiltered"
        );
    }

    #[test]
    fn presets_are_vlcs_eighteen_within_range() {
        assert_eq!(EQ_PRESETS.len(), 18);
        assert_eq!(EQ_PRESETS.first().map(|p| p.0), Some("Flat"));
        for (name, eq) in EQ_PRESETS {
            assert_eq!(*eq, eq.clamped(), "{name} is within range");
        }
        let rock = EQ_PRESETS.iter().find(|p| p.0 == "Rock").map(|p| p.1);
        assert_eq!(
            rock.map(|r| (r.preamp_db, r.bands_db[3])),
            Some((5.0, -8.0))
        );
    }

    #[test]
    fn clamped_brings_values_within_range() {
        let eq = Equalizer {
            preamp_db: 50.0,
            bands_db: [
                -50.0,
                f32::NAN,
                3.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                f32::INFINITY,
            ],
        }
        .clamped();
        assert_eq!(eq.preamp_db, EQ_MAX_DB);
        assert_eq!(&eq.bands_db[..3], &[-EQ_MAX_DB, 0.0, 3.0]);
        assert_eq!(eq.bands_db[9], EQ_MAX_DB);
    }
}
