//! VLC's audio mix modes (Audio ▸ Mix Mode; `src/audio_output/output.c`): how many channels the decoder makes and
//! the device gets, and the headphone virtualiser for Binaural (VLC's `modules/audio_filter/channel_mixer/headphone.c`
//! model: speakers in a room, each reaching each ear with its own delay and gain). Pure: channel counts and samples
//! in, a plan and samples out.

/// How the sound's channels reach the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MixMode {
    /// The source's own channels, up to what the device takes.
    Original,
    /// Everything folded to two channels (the decoder's downmix).
    #[default]
    Stereo,
    /// Surround sound made to sound like speakers around you, on two channels (headphones); stereo is unchanged.
    Binaural,
    /// The output forced to 5.1 (offered only when the device takes six channels).
    Surround51,
    /// The output forced to 7.1 (offered only when the device takes eight).
    Surround71,
}

/// What the decoder makes, what the device is opened with, and whether the virtualiser folds one into the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixPlan {
    /// Channels out of the decoder: 1, 2, 6 or 8.
    pub decode: u16,
    /// Channels the device is opened with.
    pub device: u16,
    /// Binaural: the decoder's `decode` channels folded to the device's two by [`Virtualiser`].
    pub binaural: bool,
}

/// The plan for a source of `source` channels on a device taking up to `device_max`. Anything the device can't take
/// is stereo, as today.
#[must_use]
pub fn plan_mix(source: u16, device_max: u16, mix: MixMode) -> MixPlan {
    let stereo = MixPlan {
        decode: 2,
        device: 2,
        binaural: false,
    };
    let within = |n: u16| crate::audio_passthrough::ChannelLayout::largest_within(n).channels();
    match mix {
        MixMode::Stereo => stereo,
        MixMode::Original => {
            // Mono plays on both speakers, as today.
            let n = within(source.min(device_max)).max(2);
            MixPlan {
                decode: n,
                device: n,
                binaural: false,
            }
        }
        MixMode::Binaural if source > 2 => MixPlan {
            decode: if source >= 8 { 8 } else { 6 },
            device: 2,
            binaural: true,
        },
        MixMode::Binaural => stereo,
        MixMode::Surround51 if device_max >= 6 => MixPlan {
            decode: 6,
            device: 6,
            binaural: false,
        },
        MixMode::Surround71 if device_max >= 8 => MixPlan {
            decode: 8,
            device: 8,
            binaural: false,
        },
        MixMode::Surround51 | MixMode::Surround71 => stereo,
    }
}

/// The mix modes a device taking up to `device_max` channels can use: Original, Stereo and Binaural always; 5.1 and
/// 7.1 when it takes that many.
#[must_use]
pub fn available_mix_modes(device_max: u16) -> Vec<MixMode> {
    let mut modes = vec![MixMode::Original, MixMode::Stereo, MixMode::Binaural];
    if device_max >= 6 {
        modes.push(MixMode::Surround51);
    }
    if device_max >= 8 {
        modes.push(MixMode::Surround71);
    }
    modes
}

/// VLC's `headphone-dim`: the virtual room's size, in metres (the front speakers this far ahead and to each side).
const ROOM_M: f64 = 10.0;
/// The speed of sound VLC uses, m/s.
const SOUND_MS: f64 = 340.0;
/// Each ear this far from the middle of the head, m (VLC's ±0.1).
const EAR_M: f64 = 0.1;

/// One speaker reaching one ear: from input channel `channel` to ear `ear` (0 left, 1 right), `delay` frames late,
/// times `gain`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Path {
    channel: usize,
    ear: usize,
    delay: usize,
    gain: f32,
}

/// Folds 6 (5.1) or 8 (7.1) channels in `FFmpeg`'s order (FL FR FC LFE, then SL SR for 5.1, BL BR SL SR for 7.1) to
/// two, as speakers in a room heard on headphones (VLC's headphone filter). Delays are measured from the centre
/// speaker, so speech isn't made later (VLC's `headphone-compensate`, which VLC leaves off: 42 ms late there).
#[derive(Debug, Clone)]
pub struct Virtualiser {
    channels: usize,
    paths: Vec<Path>,
    /// The last `length` frames of input, a ring.
    history: Vec<f32>,
    length: usize,
    at: usize,
}

impl Virtualiser {
    /// For `channels` input channels (6 or 8; anything else is `None`) at `rate` frames a second.
    #[must_use]
    pub fn new(channels: u16, rate: u32) -> Option<Self> {
        // VLC's speaker places (`headphone.c` Init): x to the right, z ahead, in metres; and its gains, each over 9
        // (VLC divides by max(channels, 9), so 9 for any layout it takes).
        let x = ROOM_M;
        let z = ROOM_M;
        let rear = -ROOM_M / 3.0;
        let front = 2.0 / 9.0;
        let side = 1.5 / 9.0;
        // Speakers: (input channel, x, z, gain). The centre is two speakers a fifth of the way out ("increases the
        // spatialization effect"); LFE behind the head at 5/9.
        let mut speakers: Vec<(usize, f64, f64, f64)> = vec![
            (0, -x, z, front),
            (1, x, z, front),
            (2, x / 5.0, z, 0.75 / 9.0),
            (2, -x / 5.0, z, 0.75 / 9.0),
            (3, 0.0, rear, 5.0 / 9.0),
        ];
        match channels {
            6 => speakers.extend([(4, -x, 0.0, side), (5, x, 0.0, side)]),
            8 => speakers.extend([
                (4, -x, rear, side),
                (5, x, rear, side),
                (6, -x, 0.0, side),
                (7, x, 0.0, side),
            ]),
            _ => return None,
        }
        let frames = |metres: f64| metres / SOUND_MS * f64::from(rate);
        let distance = |sx: f64, sz: f64, ear_x: f64| ((ear_x - sx).powi(2) + sz.powi(2)).sqrt();
        // The centre speaker's nearer ear arrives at once.
        let start = frames(distance(x / 5.0, z, EAR_M));
        let mut paths = Vec::with_capacity(speakers.len() * 2);
        for (channel, sx, sz, gain) in speakers {
            for (ear, ear_x) in [(0usize, -EAR_M), (1, EAR_M)] {
                // The nearer ear ×1.1, the farther ×0.9, each half the speaker's gain (VLC's
                // ComputeChannelOperations); a speaker straight ahead or behind, half each.
                let side = if sx == 0.0 {
                    1.0
                } else if (sx < 0.0) == (ear == 0) {
                    1.1
                } else {
                    0.9
                };
                // Rounded down to whole frames as VLC's cast; never before the centre (the LFE behind the head).
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a few thousand frames"
                )]
                let delay = (frames(distance(sx, sz, ear_x)) - start).max(0.0) as usize;
                #[allow(clippy::cast_possible_truncation, reason = "gains under 1")]
                let gain = (gain * side / 2.0) as f32;
                paths.push(Path {
                    channel,
                    ear,
                    delay,
                    gain,
                });
            }
        }
        let length = paths.iter().map(|p| p.delay).max().unwrap_or(0) + 1;
        let channels = usize::from(channels);
        Some(Self {
            channels,
            paths,
            history: vec![0.0; length * channels],
            length,
            at: 0,
        })
    }

    /// The channels it takes.
    #[must_use]
    pub fn channels(&self) -> u16 {
        u16::try_from(self.channels).unwrap_or(u16::MAX)
    }

    /// Interleaved input frames in, interleaved stereo out (the same number of frames) into `out`, which is cleared
    /// first; a partial frame at the end is dropped.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.reserve(input.len() / self.channels.max(1) * 2);
        for frame in input.chunks_exact(self.channels.max(1)) {
            let row = self.at * self.channels;
            if let Some(slot) = self.history.get_mut(row..row + self.channels) {
                slot.copy_from_slice(frame);
            }
            let mut ears = [0.0f32; 2];
            for path in &self.paths {
                let back = (self.at + self.length - path.delay) % self.length;
                let sample = self
                    .history
                    .get(back * self.channels + path.channel)
                    .copied()
                    .unwrap_or(0.0);
                if let Some(ear) = ears.get_mut(path.ear) {
                    *ear += sample * path.gain;
                }
            }
            out.extend_from_slice(&ears);
            self.at = (self.at + 1) % self.length;
        }
    }

    /// Forgets the sound before (a seek or a flush): no tail of the old sound after.
    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.at = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn impulse(channels: usize, channel: usize, frames: usize) -> Vec<f32> {
        let mut v = vec![0.0; channels * frames];
        v[channel] = 1.0;
        v
    }

    /// The frame each ear first hears something, and how loud.
    fn arrival(out: &[f32]) -> [(usize, f32); 2] {
        [0, 1].map(|ear| {
            out.chunks(2)
                .enumerate()
                .find(|(_, f)| f[ear] != 0.0)
                .map_or((usize::MAX, 0.0), |(i, f)| (i, f[ear]))
        })
    }

    fn frames(metres: f64) -> f64 {
        metres / SOUND_MS * f64::from(RATE)
    }

    #[test]
    fn the_plan_follows_the_mode_and_the_device() {
        let plan = |decode, device, binaural| MixPlan {
            decode,
            device,
            binaural,
        };
        for (source, device, mix, want) in [
            (6, 2, MixMode::Stereo, plan(2, 2, false)),
            (6, 6, MixMode::Stereo, plan(2, 2, false)),
            (6, 6, MixMode::Original, plan(6, 6, false)),
            (8, 6, MixMode::Original, plan(6, 6, false)),
            (6, 2, MixMode::Original, plan(2, 2, false)),
            (1, 2, MixMode::Original, plan(2, 2, false)),
            (6, 2, MixMode::Binaural, plan(6, 2, true)),
            (8, 2, MixMode::Binaural, plan(8, 2, true)),
            (3, 2, MixMode::Binaural, plan(6, 2, true)),
            (2, 2, MixMode::Binaural, plan(2, 2, false)),
            (2, 6, MixMode::Surround51, plan(6, 6, false)),
            (6, 2, MixMode::Surround51, plan(2, 2, false)),
            (6, 8, MixMode::Surround71, plan(8, 8, false)),
            (6, 6, MixMode::Surround71, plan(2, 2, false)),
            // A 24-channel track: at most 7.1.
            (24, 8, MixMode::Original, plan(8, 8, false)),
        ] {
            assert_eq!(
                plan_mix(source, device, mix),
                want,
                "{source} on {device} {mix:?}"
            );
        }
        assert_eq!(available_mix_modes(2).len(), 3);
        assert_eq!(available_mix_modes(6).last(), Some(&MixMode::Surround51));
        assert_eq!(available_mix_modes(8).last(), Some(&MixMode::Surround71));
    }

    #[test]
    fn front_left_reaches_the_left_ear_first_and_louder() {
        let mut v = Virtualiser::new(6, RATE).expect("5.1");
        let mut out = Vec::new();
        v.process(&impulse(6, 0, 4_000), &mut out);
        let [(left_at, left), (right_at, right)] = arrival(&out);
        // From the geometry: the speaker at (-10, 10), the ears at ∓0.1, delays from the centre's nearer ear.
        let start = frames(((0.1f64 - 2.0).powi(2) + 100.0).sqrt());
        let near = frames(((-0.1f64 + 10.0).powi(2) + 100.0).sqrt()) - start;
        let far = frames(((0.1f64 + 10.0).powi(2) + 100.0).sqrt()) - start;
        assert_eq!(left_at, near as usize);
        assert_eq!(right_at, far as usize);
        assert!(right_at > left_at, "the far ear later");
        assert!((left - 2.0 / 9.0 * 1.1 / 2.0).abs() < 1e-6, "{left}");
        assert!((right - 2.0 / 9.0 * 0.9 / 2.0).abs() < 1e-6, "{right}");
    }

    #[test]
    fn the_centre_is_even_and_on_time() {
        let mut v = Virtualiser::new(6, RATE).expect("5.1");
        let mut out = Vec::new();
        v.process(&impulse(6, 2, 4_000), &mut out);
        let [(left_at, _), (right_at, _)] = arrival(&out);
        assert_eq!((left_at, right_at), (0, 0), "speech isn't made later");
        let left: f32 = out.chunks(2).map(|f| f[0]).sum();
        let right: f32 = out.chunks(2).map(|f| f[1]).sum();
        assert!((left - right).abs() < 1e-6, "{left} vs {right}");
    }

    #[test]
    fn surround_at_minus_12_dbfs_never_clips() {
        for channels in [6u16, 8] {
            let mut v = Virtualiser::new(channels, RATE).expect("a layout");
            let amplitude = 10f32.powf(-12.0 / 20.0);
            let n = usize::from(channels);
            let input: Vec<f32> = (0..RATE as usize)
                .flat_map(|i| {
                    let s = amplitude
                        * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / RATE as f32).sin();
                    std::iter::repeat_n(s, n)
                })
                .collect();
            let mut out = Vec::new();
            v.process(&input, &mut out);
            assert_eq!(out.len(), RATE as usize * 2);
            let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            assert!(
                peak < 1.0 && peak > 0.05,
                "{channels} channels: peak {peak}"
            );
        }
    }

    #[test]
    fn reset_leaves_no_tail_and_silence_stays_silent() {
        let mut v = Virtualiser::new(8, RATE).expect("7.1");
        let mut out = Vec::new();
        v.process(&impulse(8, 0, 10), &mut out);
        v.reset();
        v.process(&vec![0.0; 8 * 4_000], &mut out);
        assert!(
            out.iter().all(|s| *s == 0.0),
            "nothing of the impulse after a reset"
        );
        assert!(Virtualiser::new(2, RATE).is_none() && Virtualiser::new(4, RATE).is_none());
    }

    /// Any length of input (partial frames included), any values: two channels out per whole frame, all finite.
    #[test]
    fn two_channels_out_for_every_whole_frame_and_finite() {
        // A fixed pseudo-random sequence (no dependency, the same every run).
        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for channels in [6u16, 8] {
            let mut v = Virtualiser::new(channels, 44_100).expect("a layout");
            for len in (0..200).chain([4_095, 4_096, 9_999]) {
                let samples: Vec<f32> = (0..len).map(|_| next()).collect();
                let mut out = Vec::new();
                v.process(&samples, &mut out);
                assert_eq!(out.len(), len / usize::from(channels) * 2);
                assert!(out.iter().all(|s| s.is_finite()));
            }
        }
    }
}
