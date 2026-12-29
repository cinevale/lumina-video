#![cfg(all(feature = "ffmpeg", any(target_os = "linux", target_os = "macos")))]

mod common;

#[path = "common/counting.rs"]
mod counting;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use counting::{counting_providers, wait_for, WAIT};
use lumina_video_core::audio_decoder::AudioDecoder;
use lumina_video_core::media_backend::{Demuxer, DemuxerProvider, MediaError, MediaProviders};
use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

fn clip() -> Option<std::path::PathBuf> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    Some(common::rich_mkv(&common::scratch_dir("providers-hook")))
}

fn started(url: &str, providers: Arc<MediaProviders>) -> CorePlayer {
    let mut player = CorePlayer::with_providers(url, providers);
    player.init_decoder();
    player
}

/// Polls `check_init_complete`, which also starts the audio thread.
fn wait_init(player: &mut CorePlayer) {
    let deadline = Instant::now() + WAIT;
    while !player.check_init_complete() {
        assert!(
            Instant::now() < deadline,
            "player init did not complete within {WAIT:?}"
        );
        std::thread::park_timeout(Duration::from_millis(1));
    }
}

fn wait_ready(player: &mut CorePlayer) {
    wait_init(player);
    assert!(
        matches!(player.state(), VideoState::Ready),
        "init failed: {:?}",
        player.state()
    );
}

#[test]
fn with_providers_opens_through_our_demuxer() {
    let Some(mkv) = clip() else { return };
    let (providers, opened) = counting_providers();
    let mut player = started(mkv.to_str().unwrap(), providers);
    // Before `check_init_complete`, so no audio thread exists yet to open the demuxer.
    wait_for(&opened, "demuxer");
    wait_ready(&mut player);
}

#[test]
#[ignore = "needs an audio output device"]
fn with_providers_audio_thread_uses_our_providers() {
    let Some(mkv) = clip() else { return };
    let (providers, opened) = counting_providers();
    let mut player = started(mkv.to_str().unwrap(), providers);
    wait_ready(&mut player);
    wait_for(&opened, "audio");
}

#[test]
fn audio_decoder_uses_given_providers() {
    let Some(mkv) = clip() else { return };
    let (providers, opened) = counting_providers();
    let mut audio = AudioDecoder::new_on_video_timeline_with_providers(
        mkv.to_str().unwrap(),
        48_000,
        Arc::new(AtomicBool::new(false)),
        Some(providers),
    )
    .expect("audio open");
    let got: Vec<_> = opened.try_iter().collect();
    assert!(got.contains(&"demuxer"), "opens seen: {got:?}");
    assert!(got.contains(&"audio"), "opens seen: {got:?}");
    assert!(audio.decode_next().expect("decode").is_some());
}

struct RefusingDemuxer;

impl DemuxerProvider for RefusingDemuxer {
    fn name(&self) -> &str {
        "refusing"
    }
    fn open(&self, _url: &str) -> Result<Box<dyn Demuxer>, MediaError> {
        Err(MediaError::Open("refused by the test provider".into()))
    }
}

#[test]
fn a_provider_error_at_open_becomes_the_player_error() {
    let Some(mkv) = clip() else { return };
    let mut providers = lumina_video_core::ffmpeg_media::providers();
    providers.demuxer = Arc::new(RefusingDemuxer);
    let mut player = started(mkv.to_str().unwrap(), Arc::new(providers));
    wait_init(&mut player);
    let VideoState::Error(e) = player.state() else {
        panic!("expected an error state, got {:?}", player.state());
    };
    assert!(
        e.to_string().contains("refused by the test provider"),
        "error does not say why: {e}"
    );
}
