use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
use hwmedia::NativeKind;
pub use hwmedia::OutputPreference;
use hwmedia::{
    Backend, Chunk, Codec, ConfigInfo, Direction, Event, FlushId, FrameData, Media, NativeFrame,
    Packaging, PixelFormat as HwFormat, Plane as HwPlane, SideData, SubmitError, VideoDecoder,
    VideoDecoderConfig, VideoFrame as HwFrame,
};

use crate::media_backend::{
    ticks_to_us, DecodedVideo, DecoderOptions, MediaError, Packet, RawCodec, RawVideoDecoder,
    RawVideoSpec, Receive, StreamInfo, VideoDecode, VideoDecoderProvider,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use crate::video::MacOSGpuSurface;
use crate::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};
#[cfg(target_os = "linux")]
use crate::video::{DmaBufPlane, LinuxGpuSurface};

#[cfg(not(target_arch = "wasm32"))]
const POLL_IDLE: Duration = Duration::from_micros(200);
#[cfg(not(target_arch = "wasm32"))]
const STALL_LIMIT: Duration = Duration::from_secs(5);
/// Packets kept here once the decoder reports its queue full, before `receive` waits for output instead of asking
/// for more. Past this, every packet still counts towards the decoder's "no frame after N packets" silence check
/// (`media_decoder.rs`, `HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT` = 48) while the decoder can't take it: with
/// VideoToolbox, which takes 16 (`QUEUE_DEPTH`) and decodes asynchronously, 32 here reached exactly 48 before its
/// first frame came back, so every clip longer than that fell back to software.
#[cfg(not(target_arch = "wasm32"))]
const PENDING_LIMIT: usize = 1;

#[cfg(any(target_os = "macos", target_os = "ios"))]
const OUTPUT: OutputPreference = OutputPreference::Native;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
const OUTPUT: OutputPreference = OutputPreference::Cpu(HwFormat::Nv12);

use crate::annexb::{headers_of, AnnexB, NalCodec as Kind};

fn hw_codec(kind: Kind) -> Codec {
    match kind {
        Kind::Avc => Codec::H264,
        Kind::Hevc => Codec::Hevc,
    }
}

struct Plan {
    config: VideoDecoderConfig,
    /// How packets become samples: Annex B for H.264 and HEVC; `None` passes them as they are (AV1's OBUs).
    annex_b: Option<AnnexB>,
}

fn plan_for(stream: &StreamInfo, output: OutputPreference) -> Result<Plan, String> {
    let av1 = stream.codec == "av1";
    let kind = if av1 {
        None
    } else {
        Some(Kind::of(&stream.codec).ok_or_else(|| {
            format!(
                "hwmedia route plays H.264, HEVC and AV1, not {}",
                stream.codec
            )
        })?)
    };
    let headers = kind.and_then(|kind| headers_of(kind, &stream.extradata));
    let depth = headers
        .as_ref()
        .map_or(0, |h| h.bit_depth)
        .max(stream.bit_depth.unwrap_or(8));
    if depth > 10 {
        return Err(format!(
            "hwmedia route plays 8 and 10 bit video, this stream is {depth} bit"
        ));
    }
    // NV12 can't hold 10 bits: hwmedia gives 10 bit CPU frames as P010.
    let output = match output {
        OutputPreference::Cpu(HwFormat::Nv12) if depth > 8 => OutputPreference::Cpu(HwFormat::P010),
        other => other,
    };
    // AV1's configuration is the container's av1C record (Matroska's CodecPrivate, MP4's av1C box), as VideoToolbox
    // takes it; H.264 and HEVC give their parameter sets.
    let side_data = match &headers {
        _ if av1 && !stream.extradata.is_empty() => vec![SideData::Raw(stream.extradata.clone())],
        Some(h) if !h.sets.is_empty() => vec![SideData::ParameterSets(h.sets.clone())],
        _ => Vec::new(),
    };
    let config = VideoDecoderConfig {
        codec: kind.map_or(Codec::Av1, hw_codec),
        width: stream.width,
        height: stream.height,
        bit_depth: depth,
        packaging: Packaging::AnnexB,
        side_data,
        output,
        allow_not_hardware: false,
        ..Default::default()
    };
    Ok(Plan {
        config,
        annex_b: kind.map(|kind| AnnexB::new(kind, headers.as_ref())),
    })
}

fn map_frame(frame: HwFrame) -> Result<DecodedVideo, MediaError> {
    let pts = Duration::from_micros(frame.pts_us.max(0) as u64);
    let (width, height) = (frame.width, frame.height);
    let format = match &frame.data {
        FrameData::Native(native) => {
            return Ok(DecodedVideo {
                pts,
                frame: native_surface(native, width, height)?,
                side: Default::default(),
            })
        }
        FrameData::Cpu { format, .. } => *format,
    };
    let FrameData::Cpu { planes, .. } = frame.data else {
        return Err(MediaError::Unsupported("unexpected frame kind".into()));
    };
    let mut planes = planes.into_iter();
    let first = planes
        .next()
        .ok_or_else(|| MediaError::Decode("hwmedia frame has no plane".into()))?;
    let cpu = match format {
        HwFormat::Rgba8 => CpuFrame::new(
            PixelFormat::Rgba,
            frame.width,
            frame.height,
            vec![Plane {
                data: first.data,
                stride: first.stride,
            }],
        ),
        HwFormat::Nv12 | HwFormat::P010 => {
            let (luma, chroma) = match planes.next() {
                Some(chroma) => (first, chroma),
                None => split_contiguous(first, frame.height as usize)?,
            };
            CpuFrame::new(
                if format == HwFormat::P010 {
                    PixelFormat::P010
                } else {
                    PixelFormat::Nv12
                },
                frame.width,
                frame.height,
                vec![
                    Plane {
                        data: luma.data,
                        stride: luma.stride,
                    },
                    Plane {
                        data: chroma.data,
                        stride: chroma.stride,
                    },
                ],
            )
        }
        other => {
            return Err(MediaError::Unsupported(format!(
                "hwmedia frame format {other:?}"
            )))
        }
    };
    Ok(DecodedVideo {
        pts,
        frame: DecodedFrame::Cpu(cpu),
        side: Default::default(),
    })
}

#[cfg(target_os = "linux")]
fn drm_pixel_format(fourcc: u32) -> Option<PixelFormat> {
    match &fourcc.to_le_bytes() {
        b"NV12" => Some(PixelFormat::Nv12),
        b"P010" => Some(PixelFormat::P010),
        b"YU12" => Some(PixelFormat::Yuv420p),
        b"AR24" | b"XR24" => Some(PixelFormat::Bgra),
        b"AB24" | b"XB24" => Some(PixelFormat::Rgba),
        _ => None,
    }
}

fn native_surface(
    native: &NativeFrame,
    width: u32,
    height: u32,
) -> Result<DecodedFrame, MediaError> {
    match native.kind {
        #[cfg(target_os = "linux")]
        NativeKind::DmaBuf => {
            let format = drm_pixel_format(native.drm_fourcc).ok_or_else(|| {
                MediaError::Unsupported(format!(
                    "DMABuf fourcc {:#x} has no lumina pixel format",
                    native.drm_fourcc
                ))
            })?;
            let owner = native
                .owner
                .clone()
                .ok_or_else(|| MediaError::Decode("DMABuf frame without an owner".into()))?;
            let planes: Vec<DmaBufPlane> = native
                .dma_planes
                .iter()
                .map(|p| DmaBufPlane {
                    fd: p.fd,
                    offset: u64::from(p.offset),
                    stride: p.stride,
                    size: 0,
                })
                .collect();
            let single_fd = planes.len() > 1 && planes.iter().all(|p| p.fd == planes[0].fd);
            // SAFETY: the owner holds the exported surface and its file descriptors for as long as the surface lives.
            let surface = unsafe {
                LinuxGpuSurface::new(
                    planes,
                    width,
                    height,
                    format,
                    native.drm_modifier,
                    single_fd,
                    None,
                    owner,
                )
            };
            Ok(DecodedFrame::Linux(surface))
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        NativeKind::IoSurface | NativeKind::CvPixelBuffer => {
            let surface = hwmedia::apple::io_surface_handle(native)
                .filter(|h| *h != 0)
                .ok_or_else(|| MediaError::Decode("frame has no IOSurface behind it".into()))?;
            let owner = native
                .owner
                .clone()
                .ok_or_else(|| MediaError::Decode("native frame without an owner".into()))?;
            // A VideoToolbox frame's handle is its CVPixelBuffer, kept alive by `owner` (hwmedia
            // `apple/frames.rs:197-201`): take our own reference, for renderers that draw it directly.
            let pixel_buffer = (native.kind == NativeKind::CvPixelBuffer)
                .then(|| {
                    std::ptr::NonNull::new(native.handle as *mut objc2_core_video::CVPixelBuffer)
                })
                .flatten()
                // SAFETY: the pointer is a live CVPixelBuffer while `owner` lives (held above); retaining it gives
                // this surface its own reference, independent of `owner`.
                .map(|buffer| unsafe { objc2_core_foundation::CFRetained::retain(buffer) });
            // 10-bit frames come as P010 (x420 / xf20); everything else VideoToolbox hands out here is NV12.
            let format = match pixel_buffer
                .as_deref()
                .map(objc2_core_video::CVPixelBufferGetPixelFormatType)
            {
                Some(objc2_core_video::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
                | Some(objc2_core_video::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) => {
                    PixelFormat::P010
                }
                _ => PixelFormat::Nv12,
            };
            // SAFETY: the owner keeps the CVPixelBuffer, and with it the IOSurface, alive for the surface's lifetime.
            let surface = unsafe {
                MacOSGpuSurface::new(
                    surface as *mut std::ffi::c_void,
                    width,
                    height,
                    format,
                    None,
                    owner,
                )
            };
            let surface = match pixel_buffer {
                Some(buffer) => surface.with_pixel_buffer(buffer),
                None => surface,
            };
            Ok(DecodedFrame::MacOS(surface))
        }
        kind => Err(MediaError::Unsupported(format!(
            "hwmedia {kind:?} frames ({width}x{height}) are not imported on this platform yet"
        ))),
    }
}

fn split_contiguous(mut first: HwPlane, height: usize) -> Result<(HwPlane, HwPlane), MediaError> {
    let luma_len = first.stride * height;
    if first.data.len() < luma_len {
        return Err(MediaError::Decode("short NV12/P010 frame".into()));
    }
    let chroma = HwPlane {
        data: first.data.split_off(luma_len),
        stride: first.stride,
    };
    Ok((first, chroma))
}

pub struct HwmediaVideoProvider {
    backend: OnceLock<Arc<dyn Backend>>,
    output: OutputPreference,
}

impl HwmediaVideoProvider {
    pub fn new() -> Self {
        Self {
            backend: OnceLock::new(),
            output: OUTPUT,
        }
    }

    pub fn with_backend(backend: Arc<dyn Backend>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(backend);
        Self {
            backend: cell,
            output: OUTPUT,
        }
    }

    /// Asks hwmedia for frames as `output` instead of the platform default (CPU NV12 on Linux).
    /// `OutputPreference::Native` gives DMABuf frames from VA-API. NVDEC's native frames are CUDA
    /// memory, which this provider refuses (playback then hands over to software), so on a machine
    /// with both pin VA-API: `with_backend(Arc::new(hwmedia::VaapiBackend::probe()))`.
    pub fn with_output(mut self, output: OutputPreference) -> Self {
        self.output = output;
        self
    }

    fn backend(&self) -> &Arc<dyn Backend> {
        self.backend.get_or_init(hwmedia::default_backend)
    }

    fn capable(&self, plan: &Plan) -> Result<(), String> {
        self.backend()
            .capabilities()
            .check(Media::Video, Direction::Decode, &plan.config)
            .map_err(|e| format!("hwmedia: {e}"))
    }
}

impl Default for HwmediaVideoProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoDecoderProvider for HwmediaVideoProvider {
    fn name(&self) -> &str {
        "hwmedia"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        self.capable(&plan_for(stream, self.output)?)
    }

    fn hardware_label(&self, stream: &StreamInfo) -> Option<String> {
        let plan = plan_for(stream, self.output).ok()?;
        let caps = self.backend().capabilities();
        let entry = caps
            .find(Media::Video, Direction::Decode, plan.config.codec())
            .into_iter()
            .find(|e| {
                e.implementation == hwmedia::Implementation::Hardware && plan.config.fits(e).is_ok()
            })?;
        let provider = if entry.provider.is_empty() {
            caps.backend.clone()
        } else {
            entry.provider.clone()
        };
        Some(format!("hwmedia:{provider}"))
    }

    fn supports_raw(&self, _codec: RawCodec) -> Result<(), String> {
        Err("hwmedia does not decode live MoQ streams yet".into())
    }

    fn open_raw(&self, _spec: &RawVideoSpec) -> Result<RawVideoDecoder, MediaError> {
        Err(MediaError::Unsupported(
            "hwmedia does not decode live MoQ streams yet".into(),
        ))
    }

    fn open(
        &self,
        stream: &StreamInfo,
        _options: DecoderOptions,
    ) -> Result<Box<dyn VideoDecode>, MediaError> {
        let plan = plan_for(stream, self.output).map_err(MediaError::Unsupported)?;
        self.capable(&plan).map_err(MediaError::Unsupported)?;
        let decoder = self
            .backend()
            .open_video_decoder(plan.config)
            .map_err(|e| MediaError::Open(format!("hwmedia: {e}")))?;
        Ok(Box::new(HwmediaVideoDecode {
            decoder,
            pending: VecDeque::new(),
            flush: None,
            draining: false,
            annex_b: plan.annex_b,
            time_base: stream.time_base,
        }))
    }
}

struct HwmediaVideoDecode {
    decoder: Box<VideoDecoder>,
    pending: VecDeque<Chunk>,
    flush: Option<FlushId>,
    draining: bool,
    annex_b: Option<AnnexB>,
    time_base: (i32, i32),
}

impl HwmediaVideoDecode {
    fn chunk_of(&self, packet: &Packet) -> Result<Chunk, MediaError> {
        let ticks = packet.pts.or(packet.dts).unwrap_or(0);
        // Signed: frames before the start (an edit list's lead-in) keep their negative time, so `receive` drops them.
        let pts_us = ticks_to_us(ticks, self.time_base).unwrap_or(0);
        let (data, key) = match &self.annex_b {
            Some(annex_b) => annex_b
                .access_unit(packet.bytes(), packet.keyframe)
                .map_err(MediaError::Decode)?,
            None => (packet.bytes().to_vec(), packet.keyframe),
        };
        Ok(Chunk::new(data, pts_us, key))
    }

    fn pump(&mut self) -> Result<(), MediaError> {
        while let Some(chunk) = self.pending.pop_front() {
            match self.decoder.submit(chunk) {
                Ok(()) => {}
                Err(SubmitError::Full(chunk)) => {
                    self.pending.push_front(chunk);
                    return Ok(());
                }
                Err(SubmitError::Failed(e, _)) => {
                    return Err(MediaError::Decode(format!("hwmedia submit: {e}")))
                }
            }
        }
        if self.draining && self.flush.is_none() {
            self.flush = Some(
                self.decoder
                    .flush()
                    .map_err(|e| MediaError::Decode(format!("hwmedia flush: {e}")))?,
            );
        }
        Ok(())
    }
}

impl VideoDecode for HwmediaVideoDecode {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError> {
        let chunk = self.chunk_of(packet)?;
        self.pending.push_back(chunk);
        self.pump()
    }

    fn drain(&mut self) {
        self.draining = true;
    }

    fn receive(&mut self) -> Result<Receive<DecodedVideo>, MediaError> {
        #[cfg(not(target_arch = "wasm32"))]
        let started = Instant::now();
        loop {
            self.pump()?;
            match self.decoder.poll() {
                // Decoded only as a reference for later frames; FFmpeg drops these too (its packets are marked
                // discard).
                Some(Event::Output(frame)) if frame.pts_us < 0 => {}
                Some(Event::Output(frame)) => return Ok(Receive::Item(map_frame(frame)?)),
                Some(Event::Flushed(id)) if Some(id) == self.flush => return Ok(Receive::Finished),
                Some(Event::Error(e)) => return Err(MediaError::Decode(format!("hwmedia: {e}"))),
                Some(_) => {}
                None => {
                    #[cfg(target_arch = "wasm32")]
                    return Ok(Receive::NeedInput);
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let waiting = self.draining || self.pending.len() >= PENDING_LIMIT;
                        if !waiting {
                            return Ok(Receive::NeedInput);
                        }
                        if started.elapsed() > STALL_LIMIT {
                            return Err(MediaError::Decode("hwmedia decoder stalled".into()));
                        }
                        thread::sleep(POLL_IDLE);
                    }
                }
            }
        }
    }

    fn flush(&mut self) {
        let _ = self.decoder.reset();
        self.pending.clear();
        self.flush = None;
        self.draining = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn drm_fourccs_map_to_lumina_formats() {
        let fourcc = |c: &[u8; 4]| u32::from_le_bytes(*c);
        assert_eq!(drm_pixel_format(fourcc(b"P010")), Some(PixelFormat::P010));
        assert_eq!(drm_pixel_format(fourcc(b"NV12")), Some(PixelFormat::Nv12));
        assert_eq!(drm_pixel_format(fourcc(b"P016")), None);
    }

    fn video(codec: &str, extradata: Vec<u8>, bit_depth: Option<u8>) -> StreamInfo {
        StreamInfo {
            index: 0,
            kind: crate::media_backend::StreamKind::Video,
            codec: codec.into(),
            extradata,
            native: crate::media_backend::NativeHandle::default(),
            profile: None,
            bit_depth,
            language: None,
            title: None,
            default: true,
            forced: false,
            hearing_impaired: false,
            bitmap_subtitle: false,
            width: 3840,
            height: 2160,
            frame_rate: Some(24.0),
            pixel_aspect_ratio: None,
            channels: 0,
            sample_rate: 0,
            bit_rate: 0,
            time_base: (1, 1000),
            start_time: None,
        }
    }

    /// AV1 went to software even where VideoToolbox decodes it (Apple M3 and later): this route only knew H.264 and
    /// HEVC. It now goes to hwmedia as the container stores it, the av1C record as the configuration.
    #[test]
    fn av1_plans_for_the_hardware_decoder_with_its_av1c_record() {
        // av1C: version 1, main profile, level 5.1, 8 bit 4:2:0.
        let av1c = vec![0x81, 0x0d, 0x0c, 0x00];
        let plan = plan_for(
            &video("av1", av1c.clone(), Some(8)),
            OutputPreference::Native,
        )
        .expect("AV1 is planned for hardware");
        assert_eq!(plan.config.codec, Codec::Av1);
        assert_eq!(plan.config.side_data, vec![SideData::Raw(av1c)]);
        assert_eq!(plan.config.bit_depth, 8);
        // 10 bit is planned as 10 bit; 12 bit isn't.
        let ten = plan_for(
            &video("av1", Vec::new(), Some(10)),
            OutputPreference::Native,
        )
        .unwrap();
        assert_eq!(ten.config.bit_depth, 10);
        assert!(ten.config.side_data.is_empty());
        assert!(plan_for(
            &video("av1", Vec::new(), Some(12)),
            OutputPreference::Native
        )
        .is_err());
        assert!(plan_for(&video("vp9", Vec::new(), Some(8)), OutputPreference::Native).is_err());
    }
}
