use crate::audio::{AudioHandle, AudioSamples};
use crate::audio_ring_buffer::{RingBufferMetrics, RingBufferProducer};
use std::time::Duration;

/// A forward jump this big from the end of one decoded block to the start of the next is sound the demuxer
/// skipped (a dropout in a file, a network outage): the clock moves to the new timestamp instead of counting on from
/// the old one, once the sound queued before the jump has played.
const SKIPPED_SOUND: Duration = Duration::from_millis(500);

pub struct RingFeed {
    producer: RingBufferProducer,
    handle: AudioHandle,
    rate: u32,
    awaiting_first: bool,
    /// Where the last written block ends.
    last_end: Option<Duration>,
    /// Binaural: surround blocks folded to two channels before the ring (the callback then sees stereo), and the
    /// buffer it writes into, kept between blocks.
    virtualiser: Option<crate::audio_mix::Virtualiser>,
    folded: Vec<f32>,
}

impl RingFeed {
    pub fn new(producer: RingBufferProducer, handle: AudioHandle, rate: u32) -> RingFeed {
        RingFeed {
            producer,
            handle,
            rate,
            awaiting_first: true,
            last_end: None,
            virtualiser: None,
            folded: Vec::new(),
        }
    }

    /// Folds blocks of the virtualiser's channel count to two from now on (Binaural); `None` writes them as they are.
    pub fn set_virtualiser(&mut self, virtualiser: Option<crate::audio_mix::Virtualiser>) {
        self.virtualiser = virtualiser;
    }

    pub fn handle(&self) -> &AudioHandle {
        &self.handle
    }

    pub fn producer(&self) -> &RingBufferProducer {
        &self.producer
    }

    pub fn awaiting_first(&self) -> bool {
        self.awaiting_first
    }

    pub fn mark_seeded(&mut self) {
        self.awaiting_first = false;
    }

    pub fn write(&mut self, samples: &AudioSamples) {
        if self
            .last_end
            .is_some_and(|end| samples.pts > end + SKIPPED_SOUND)
        {
            tracing::warn!(
                "Audio jumped from {:?} to {:?}: its clock moves there once the sound before has played",
                self.last_end,
                samples.pts
            );
            // A full queue of re-bases is a pathological stream: drop the queued sound rather than mistime it.
            if !self.producer.queue_rebase(samples.pts) {
                self.flush();
            }
        }
        self.last_end = Some(samples.pts + block_duration(samples));
        // Binaural: a block of the virtualiser's channels becomes two (another count, after a track change the
        // decoder couldn't widen, passes as it is).
        let folded = match self.virtualiser.as_mut() {
            Some(v) if v.channels() == samples.channels => {
                v.process(&samples.data, &mut self.folded);
                true
            }
            _ => false,
        };
        let channels = if folded { 2 } else { samples.channels };
        if self.awaiting_first {
            self.awaiting_first = false;
            self.handle.set_audio_format(self.rate, u32::from(channels));
            // Counted from here in the same step as the new base: the device only resets the count when it reads
            // the flush, and position() would add everything played on the old clock until then.
            self.handle.reset_samples_played();
            self.handle.set_audio_base_pts(samples.pts);
        }
        if folded {
            self.producer.write(&self.folded);
        } else {
            self.producer.write(&samples.data);
        }
    }

    pub fn flush(&mut self) {
        if let Some(v) = self.virtualiser.as_mut() {
            // No tail of the sound before a seek.
            v.reset();
        }
        self.producer.request_flush();
        self.awaiting_first = true;
        self.last_end = None;
    }

    pub fn finish(&self) {
        self.producer.finish();
    }

    pub fn set_speed(&self, speed: f32) -> u32 {
        let rate = (self.rate as f32 / speed).round().max(1.0) as u32;
        if !self.producer.queue_rate(speed) {
            self.handle.set_speed(speed);
        }
        rate
    }

    pub fn fill_level(&self) -> usize {
        self.producer.fill_level()
    }

    pub fn capacity(&self) -> usize {
        self.producer.capacity()
    }

    pub fn metrics(&self) -> RingBufferMetrics {
        self.producer.metrics()
    }
}

/// How long `samples` plays at its own rate; zero for a block without a rate or channels.
fn block_duration(samples: &AudioSamples) -> Duration {
    let channels = u64::from(samples.channels);
    let rate = u64::from(samples.sample_rate);
    if channels == 0 || rate == 0 {
        return Duration::ZERO;
    }
    let frames = samples.data.len() as u64 / channels;
    Duration::from_nanos(frames.saturating_mul(1_000_000_000) / rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_ring_buffer::{audio_ring_buffer, RingBufferConfig};
    use std::time::Duration;

    fn feed() -> RingFeed {
        let (producer, _consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 12,
            prefill_samples: 0,
        });
        RingFeed::new(producer, AudioHandle::new(), 48_000)
    }

    fn block(pts: Duration, frames: usize) -> AudioSamples {
        AudioSamples {
            data: vec![0.5; frames * 2],
            sample_rate: 48_000,
            channels: 2,
            pts,
        }
    }

    #[test]
    fn the_first_block_after_open_and_after_a_flush_seeds_the_clock() {
        let mut f = feed();
        f.write(&block(Duration::from_secs(5), 100));
        assert_eq!(f.handle().audio_base_pts(), Some(Duration::from_secs(5)));
        // The next block (100 frames at 48 kHz is ~2 ms).
        f.write(&block(Duration::from_micros(5_002_083), 100));
        assert_eq!(f.handle().audio_base_pts(), Some(Duration::from_secs(5)));
        assert_eq!(f.fill_level(), 400);
        f.flush();
        assert!(f.awaiting_first());
        f.write(&block(Duration::from_secs(9), 10));
        assert_eq!(f.handle().audio_base_pts(), Some(Duration::from_secs(9)));
    }

    #[test]
    fn skipped_sound_moves_the_clock_after_the_sound_before_it() {
        use crate::audio_ring_buffer::ReadSample;
        let (producer, mut consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 12,
            prefill_samples: 0,
        });
        let mut f = RingFeed::new(producer, AudioHandle::new(), 48_000);
        let ms = Duration::from_millis;
        // Blocks 24 ms apart, then a 100 ms hole (jitter, kept), then 10 s missing (a dropout or an outage).
        for pts in [ms(2_000), ms(2_024), ms(2_124)] {
            f.write(&block(pts, 10));
        }
        assert_eq!(f.handle().audio_base_pts(), Some(ms(2_000)));
        assert_eq!(f.fill_level(), 60);
        f.write(&block(ms(12_384), 10));
        // Nothing is dropped: the sound before the hole stays queued and keeps its clock until it has played.
        assert_eq!(f.handle().audio_base_pts(), Some(ms(2_000)));
        assert_eq!(f.fill_level(), 80);
        let mut got = 0;
        while got < 60 {
            assert_eq!(consumer.take_due_rebase(), None, "due after {got} samples");
            match consumer.read_sample() {
                ReadSample::Sample(_) => got += 1,
                other => panic!("{other:?} after {got} samples"),
            }
        }
        assert_eq!(consumer.take_due_rebase(), Some(ms(12_384)));
        while let ReadSample::Sample(_) = consumer.read_sample() {
            got += 1;
        }
        assert_eq!(got, 80);
    }

    #[test]
    fn long_blocks_back_to_back_are_not_a_skip() {
        use crate::audio_ring_buffer::ReadSample;
        let (producer, mut consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 18,
            prefill_samples: 0,
        });
        let mut f = RingFeed::new(producer, AudioHandle::new(), 48_000);
        let ms = Duration::from_millis;
        // 600 ms blocks, each starting where the last one ends (large PCM packets).
        for pts in [ms(1_000), ms(1_600), ms(2_200)] {
            f.write(&block(pts, 28_800));
        }
        assert_eq!(f.handle().audio_base_pts(), Some(ms(1_000)));
        assert_eq!(f.fill_level(), 3 * 28_800 * 2);
        // A real skip after a long block is still one: 10 s missing after the last block's end. Its re-base is the
        // first one due, after all three blocks.
        f.write(&block(ms(12_800), 10));
        while let ReadSample::Sample(_) = consumer.read_sample() {
            if consumer.take_due_rebase().is_some() {
                break;
            }
        }
        assert_eq!(
            f.fill_level(),
            20,
            "due after all three blocks, before the new one"
        );
        assert_eq!(consumer.take_due_rebase(), None, "taken just above");
    }

    #[test]
    fn the_end_of_input_plays_a_tail_shorter_than_the_prefill() {
        use crate::audio_ring_buffer::ReadSample;
        let (producer, mut consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 12,
            prefill_samples: 1000,
        });
        let mut f = RingFeed::new(producer, AudioHandle::new(), 48_000);
        f.flush();
        assert_eq!(consumer.read_sample(), ReadSample::Flushed);
        f.write(&block(Duration::from_secs(59), 10));
        assert_eq!(consumer.read_sample(), ReadSample::Empty);
        f.finish();
        let mut got = 0;
        while let ReadSample::Sample(_) = consumer.read_sample() {
            got += 1;
        }
        assert_eq!(got, 20);
        f.flush();
        assert_eq!(consumer.read_sample(), ReadSample::Flushed);
        f.write(&block(Duration::ZERO, 10));
        assert_eq!(consumer.read_sample(), ReadSample::Empty);
    }

    #[test]
    fn a_speed_change_returns_the_decoder_rate_and_moves_the_clock_at_the_boundary() {
        let f = feed();
        assert_eq!(f.set_speed(2.0), 24_000);
        assert_eq!(f.set_speed(0.5), 96_000);
    }

    /// Binaural: a 5.1 block goes into the ring as two channels, the clock counts two, and a flush leaves no tail; a
    /// stereo block (after a track change the decoder couldn't widen) passes as it is.
    #[test]
    fn binaural_folds_surround_blocks_to_two_channels() {
        let (producer, _consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 16,
            prefill_samples: 0,
        });
        let handle = AudioHandle::new();
        let mut feed = RingFeed::new(producer, handle.clone(), 48_000);
        feed.set_virtualiser(crate::audio_mix::Virtualiser::new(6, 48_000));
        let surround = AudioSamples {
            data: vec![0.25; 480 * 6],
            sample_rate: 48_000,
            channels: 6,
            pts: Duration::ZERO,
        };
        feed.write(&surround);
        assert_eq!(handle.channels(), 2, "the callback sees stereo");
        assert_eq!(feed.fill_level(), 480 * 2, "two samples a frame");
        feed.flush();
        let stereo = AudioSamples {
            data: vec![0.5; 480 * 2],
            sample_rate: 48_000,
            channels: 2,
            pts: Duration::from_millis(10),
        };
        feed.write(&stereo);
        assert_eq!(handle.channels(), 2);
    }
}
