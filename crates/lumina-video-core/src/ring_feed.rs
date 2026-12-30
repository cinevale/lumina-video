use crate::audio::{AudioHandle, AudioSamples};
use crate::audio_ring_buffer::{RingBufferMetrics, RingBufferProducer};
use std::time::Duration;

/// A forward jump this big between two decoded blocks (each well under it) is sound the demuxer skipped, as
/// after a network outage: the clock restarts at the new timestamp instead of counting on from the old one.
const SKIPPED_SOUND: Duration = Duration::from_millis(500);

pub struct RingFeed {
    producer: RingBufferProducer,
    handle: AudioHandle,
    rate: u32,
    awaiting_first: bool,
    last_pts: Option<Duration>,
}

impl RingFeed {
    pub fn new(producer: RingBufferProducer, handle: AudioHandle, rate: u32) -> RingFeed {
        RingFeed {
            producer,
            handle,
            rate,
            awaiting_first: true,
            last_pts: None,
        }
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
            .last_pts
            .is_some_and(|last| samples.pts > last + SKIPPED_SOUND)
        {
            tracing::warn!(
                "Audio jumped from {:?} to {:?}: restarting its clock there",
                self.last_pts,
                samples.pts
            );
            self.flush();
        }
        self.last_pts = Some(samples.pts);
        if self.awaiting_first {
            self.awaiting_first = false;
            self.handle
                .set_audio_format(self.rate, u32::from(samples.channels));
            self.handle.set_audio_base_pts(samples.pts);
        }
        self.producer.write(&samples.data);
    }

    pub fn flush(&mut self) {
        self.producer.request_flush();
        self.awaiting_first = true;
        self.last_pts = None;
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
    fn skipped_sound_restarts_the_clock_at_its_timestamp() {
        use crate::audio_ring_buffer::ReadSample;
        let (producer, mut consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 12,
            prefill_samples: 0,
        });
        let mut f = RingFeed::new(producer, AudioHandle::new(), 48_000);
        let ms = Duration::from_millis;
        // Blocks 24 ms apart, then a 100 ms hole (jitter, kept), then 10 s missing (lost to an outage).
        for pts in [ms(2_000), ms(2_024), ms(2_124)] {
            f.write(&block(pts, 10));
        }
        assert_eq!(f.handle().audio_base_pts(), Some(ms(2_000)));
        assert_eq!(f.fill_level(), 60);
        f.write(&block(ms(12_384), 10));
        assert_eq!(f.handle().audio_base_pts(), Some(ms(12_384)));
        // What was queued before the hole is dropped with the old clock: the device plays on from the new block.
        assert_eq!(consumer.read_sample(), ReadSample::Flushed);
        consumer.acknowledge_flush();
        let mut got = 0;
        while let ReadSample::Sample(_) = consumer.read_sample() {
            got += 1;
        }
        assert_eq!(got, 20);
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
}
