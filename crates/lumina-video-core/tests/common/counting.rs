//! Providers that report every demuxer and audio decoder open on a channel.

// Not every test file that includes this uses every helper.
#![allow(dead_code)]

use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::media_backend::{
    AudioDecode, AudioDecoderProvider, AudioOutput, Demuxer, DemuxerProvider, MediaError,
    MediaProviders, StreamInfo,
};

pub const WAIT: Duration = Duration::from_secs(10);

/// Wraps FFmpeg's demuxer and audio providers and reports every open on a channel.
struct Counting<T: ?Sized> {
    inner: Arc<T>,
    opened: Sender<&'static str>,
}

impl DemuxerProvider for Counting<dyn DemuxerProvider> {
    fn name(&self) -> &str {
        "counting"
    }
    fn open(&self, url: &str) -> Result<Box<dyn Demuxer>, MediaError> {
        let _ = self.opened.send("demuxer");
        self.inner.open(url)
    }
    fn open_cancellable(
        &self,
        url: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn Demuxer>, MediaError> {
        let _ = self.opened.send("demuxer");
        self.inner.open_cancellable(url, cancel)
    }
}

impl AudioDecoderProvider for Counting<dyn AudioDecoderProvider> {
    fn name(&self) -> &str {
        "counting"
    }
    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        self.inner.supports(stream)
    }
    fn open(
        &self,
        stream: &StreamInfo,
        output: AudioOutput,
    ) -> Result<Box<dyn AudioDecode>, MediaError> {
        let _ = self.opened.send("audio");
        self.inner.open(stream, output)
    }
}

pub fn counting_providers() -> (Arc<MediaProviders>, Receiver<&'static str>) {
    let (tx, rx) = channel();
    let mut p = lumina_video_core::ffmpeg_media::providers();
    p.demuxer = Arc::new(Counting::<dyn DemuxerProvider> {
        inner: p.demuxer,
        opened: tx.clone(),
    });
    p.audio = Arc::new(Counting::<dyn AudioDecoderProvider> {
        inner: p.audio,
        opened: tx,
    });
    (Arc::new(p), rx)
}

pub fn wait_for(rx: &Receiver<&'static str>, what: &str) {
    let deadline = Instant::now() + WAIT;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(got) if got == what => return,
            Ok(_) => continue,
            Err(e) => panic!("no {what} open through our providers within {WAIT:?}: {e}"),
        }
    }
}
