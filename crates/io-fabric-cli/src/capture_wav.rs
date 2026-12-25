//! Zero-dependency native audio capture helper writing standard 44-byte `RIFF`/`WAVE` `PCM16`
//! files (`io-fabric capture-wav`).

use io_fabric_audio::{DEFAULT_FRAME_SAMPLES, DEFAULT_SAMPLE_RATE_HZ};
use serde::Serialize;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Default capture duration in milliseconds when `--duration-ms` is omitted.
pub(crate) const DEFAULT_CAPTURE_DURATION_MS: u64 = 3_000;
/// Maximum allowed capture duration in milliseconds (10 minutes).
pub(crate) const MAX_CAPTURE_DURATION_MS: u64 = 600_000;
/// Extra safety headroom added to the capture deadline so a stalled stream never hangs.
const CAPTURE_DEADLINE_GRACE_MS: u64 = 5_000;
/// Standard `RIFF`/`WAVE` canonical `PCM16` header size in bytes.
const WAV_HEADER_LEN: usize = 44;
/// Bytes per signed 16-bit PCM sample.
const PCM16_SAMPLE_BYTES: usize = 2;

/// Configuration for `io-fabric capture-wav`.
#[derive(Debug, Clone)]
pub(crate) struct CaptureWavConfig {
    pub(crate) out: PathBuf,
    pub(crate) duration_ms: u64,
    pub(crate) device: Option<String>,
    pub(crate) system_audio: bool,
    pub(crate) json: bool,
}

#[derive(Debug, Serialize)]
struct CaptureWavReport {
    started_unix_ms: u128,
    first_frame_unix_ms: Option<u128>,
    finished_unix_ms: u128,
    out_path: String,
    sample_rate_hz: u32,
    channels: u16,
    frames_captured: u64,
    duration_ms: u64,
    device: String,
    system_audio: bool,
}

#[derive(Debug)]
struct RawCaptureResult {
    started_unix_ms: u128,
    first_frame_unix_ms: Option<u128>,
    pcm_s16le: Vec<u8>,
    device: String,
}

/// Validate that capture duration is within `1..=600_000` milliseconds.
pub(crate) fn validate_duration_ms(duration_ms: u64) -> Result<(), String> {
    if !(1..=MAX_CAPTURE_DURATION_MS).contains(&duration_ms) {
        return Err(format!(
            "duration_ms must be between 1 and {MAX_CAPTURE_DURATION_MS}, got {duration_ms}"
        ));
    }
    Ok(())
}

/// Encode interleaved little-endian 16-bit PCM samples into a canonical 44-byte `RIFF`/`WAVE` file.
pub(crate) fn encode_wav_pcm16(
    sample_rate_hz: u32,
    channels: u16,
    pcm_s16le: &[u8],
) -> Result<Vec<u8>, String> {
    if sample_rate_hz == 0 {
        return Err("sample_rate_hz must be greater than zero".to_owned());
    }
    if channels != 1 && channels != 2 {
        return Err(format!("channels must be 1 or 2, got {channels}"));
    }

    let block_align_u16 = channels
        .checked_mul(PCM16_SAMPLE_BYTES as u16)
        .ok_or_else(|| "block_align overflow".to_owned())?;
    let frame_bytes = usize::from(block_align_u16);
    if !pcm_s16le.len().is_multiple_of(frame_bytes) {
        return Err(format!(
            "pcm_s16le byte length ({}) is not a multiple of frame size ({frame_bytes})",
            pcm_s16le.len()
        ));
    }

    let byte_rate = sample_rate_hz
        .checked_mul(u32::from(block_align_u16))
        .ok_or_else(|| "WAV byte_rate exceeds u32".to_owned())?;
    let data_len = u32::try_from(pcm_s16le.len())
        .map_err(|_| "WAV data chunk exceeds u32 maximum size".to_owned())?;
    let riff_size = data_len
        .checked_add(36)
        .ok_or_else(|| "WAV RIFF chunk size exceeds u32 maximum size".to_owned())?;

    let mut out = Vec::with_capacity(
        WAV_HEADER_LEN
            .checked_add(pcm_s16le.len())
            .ok_or_else(|| "WAV output buffer size overflow".to_owned())?,
    );
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes()); // BitsPerSample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm_s16le);
    Ok(out)
}

/// Encode and write interleaved little-endian 16-bit PCM samples as a `RIFF`/`WAVE` file.
pub(crate) fn write_wav_pcm16(
    path: &Path,
    sample_rate_hz: u32,
    channels: u16,
    pcm_s16le: &[u8],
) -> Result<(), String> {
    let wav = encode_wav_pcm16(sample_rate_hz, channels, pcm_s16le)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create parent directory {}: {e}", parent.display()))?;
    }
    let mut file = File::create(path)
        .map_err(|e| format!("create output WAV file {}: {e}", path.display()))?;
    file.write_all(&wav)
        .map_err(|e| format!("write output WAV file {}: {e}", path.display()))?;
    file.flush()
        .map_err(|e| format!("flush output WAV file {}: {e}", path.display()))?;
    Ok(())
}

fn now_unix_ms() -> Result<u128, String> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .map_err(|e| format!("system clock before UNIX epoch: {e}"))
}

fn emit_started_line(started_unix_ms: u128) -> Result<(), String> {
    println!("started_unix_ms={started_unix_ms}");
    std::io::stdout()
        .flush()
        .map_err(|e| format!("flush stdout: {e}"))
}

fn compute_target_bytes(
    sample_rate_hz: u32,
    channels: u16,
    duration_ms: u64,
) -> Result<usize, String> {
    let frame_bytes = usize::from(channels) * PCM16_SAMPLE_BYTES;
    let target_frames = u64::from(sample_rate_hz)
        .checked_mul(duration_ms)
        .ok_or_else(|| "capture duration frame count overflow".to_owned())?
        .div_ceil(1_000);
    let target_frames_usize = usize::try_from(target_frames)
        .map_err(|_| "capture target frame count exceeds usize".to_owned())?;
    target_frames_usize
        .checked_mul(frame_bytes)
        .ok_or_else(|| "capture target byte count overflow".to_owned())
}

fn finalize_pcm_bytes(
    mut pcm_bytes: Vec<u8>,
    target_bytes: usize,
    frame_bytes: usize,
    stop_reason: Option<String>,
) -> Result<Vec<u8>, String> {
    let capped = pcm_bytes.len().min(target_bytes);
    let aligned = capped - (capped % frame_bytes);
    if aligned == 0 {
        return Err(stop_reason
            .unwrap_or_else(|| "audio capture ended with zero frames captured".to_owned()));
    }
    if let Some(reason) = stop_reason {
        eprintln!("warning: {reason} (keeping {aligned} bytes captured)");
    }
    pcm_bytes.truncate(aligned);
    Ok(pcm_bytes)
}

/// Execute `io-fabric capture-wav` using the native OS audio capture backend.
pub(crate) async fn run_capture_wav(cfg: CaptureWavConfig) -> Result<(), String> {
    validate_duration_ms(cfg.duration_ms)?;
    let channels: u16 = if cfg.system_audio { 2 } else { 1 };
    let sample_rate_hz = DEFAULT_SAMPLE_RATE_HZ;
    let frame_bytes = usize::from(channels) * PCM16_SAMPLE_BYTES;
    let target_bytes = compute_target_bytes(sample_rate_hz, channels, cfg.duration_ms)?;

    let raw = capture_native(&cfg, sample_rate_hz, channels, target_bytes).await?;
    let finished_unix_ms = now_unix_ms()?;

    write_wav_pcm16(&cfg.out, sample_rate_hz, channels, &raw.pcm_s16le)?;

    let frames_captured = (raw.pcm_s16le.len() / frame_bytes) as u64;
    let captured_duration_ms = frames_captured.saturating_mul(1_000) / u64::from(sample_rate_hz);
    let out_path = cfg.out.display().to_string();

    if cfg.json {
        let report = CaptureWavReport {
            started_unix_ms: raw.started_unix_ms,
            first_frame_unix_ms: raw.first_frame_unix_ms,
            finished_unix_ms,
            out_path,
            sample_rate_hz,
            channels,
            frames_captured,
            duration_ms: captured_duration_ms,
            device: raw.device,
            system_audio: cfg.system_audio,
        };
        let encoded = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("serialize capture-wav report: {e}"))?;
        println!("{encoded}");
    } else {
        let first_ms = raw.first_frame_unix_ms.unwrap_or(0);
        println!(
            "captured_frames={frames_captured} sample_rate_hz={sample_rate_hz} channels={channels} first_frame_unix_ms={first_ms} out={out_path}"
        );
    }

    Ok(())
}

#[cfg(target_os = "linux")]
async fn capture_native(
    cfg: &CaptureWavConfig,
    sample_rate_hz: u32,
    channels: u16,
    target_bytes: usize,
) -> Result<RawCaptureResult, String> {
    let channels_u8 =
        u8::try_from(channels).map_err(|_| format!("channels {channels} exceeds u8"))?;
    let mut cap = io_fabric_audio::linux::LinuxAudioCapture::spawn(
        cfg.device.as_deref(),
        cfg.system_audio,
        sample_rate_hz,
        channels_u8,
    )
    .map_err(|e| format!("start Linux audio capture: {e}"))?;

    let started_unix_ms = match now_unix_ms() {
        Ok(ts) => ts,
        Err(err) => {
            cap.close().await;
            return Err(err);
        }
    };
    if !cfg.json
        && let Err(err) = emit_started_line(started_unix_ms)
    {
        cap.close().await;
        return Err(err);
    }

    let device = cfg.device.clone().unwrap_or_else(|| {
        if cfg.system_audio {
            "default-monitor".to_owned()
        } else {
            "default-input".to_owned()
        }
    });

    let frame_bytes = usize::from(channels) * PCM16_SAMPLE_BYTES;
    let chunk_bytes = DEFAULT_FRAME_SAMPLES * frame_bytes;
    let deadline = tokio::time::Instant::now()
        + Duration::from_millis(cfg.duration_ms.saturating_add(CAPTURE_DEADLINE_GRACE_MS));

    let mut pcm_bytes = Vec::with_capacity(target_bytes.saturating_add(chunk_bytes));
    let mut first_frame_unix_ms: Option<u128> = None;
    let mut chunk = vec![0_u8; chunk_bytes];
    let mut stop_reason: Option<String> = None;
    let mut clock_err: Option<String> = None;

    while pcm_bytes.len() < target_bytes {
        match tokio::time::timeout_at(deadline, cap.read_exact(&mut chunk)).await {
            Ok(Ok(())) => {
                if first_frame_unix_ms.is_none() {
                    match now_unix_ms() {
                        Ok(ts) => first_frame_unix_ms = Some(ts),
                        Err(err) => {
                            clock_err = Some(err);
                            break;
                        }
                    }
                }
                pcm_bytes.extend_from_slice(&chunk);
            }
            Ok(Err(err)) => {
                stop_reason = Some(format!("Linux audio capture stopped early: {err}"));
                break;
            }
            Err(_) => {
                stop_reason = Some(
                    "Linux audio capture timed out before reaching requested duration".to_owned(),
                );
                break;
            }
        }
    }

    cap.close().await;

    if let Some(err) = clock_err {
        return Err(err);
    }
    let pcm_s16le = finalize_pcm_bytes(pcm_bytes, target_bytes, frame_bytes, stop_reason)?;
    Ok(RawCaptureResult {
        started_unix_ms,
        first_frame_unix_ms,
        pcm_s16le,
        device,
    })
}

#[cfg(target_os = "macos")]
async fn capture_native(
    cfg: &CaptureWavConfig,
    sample_rate_hz: u32,
    channels: u16,
    target_bytes: usize,
) -> Result<RawCaptureResult, String> {
    enum MacCaptureHandle {
        System(io_fabric_audio::macos_capture::MacOsSystemAudioCapture),
        Mic(io_fabric_audio::macos::MacAudioCapture),
    }

    impl MacCaptureHandle {
        fn device_label(&self) -> String {
            match self {
                Self::System(cap) => cap.target_name().to_owned(),
                Self::Mic(cap) => cap.device_name().to_owned(),
            }
        }

        async fn recv_frame(&mut self) -> Option<Vec<u8>> {
            match self {
                Self::System(cap) => cap.recv_frame().await,
                Self::Mic(cap) => cap.recv_frame().await,
            }
        }
    }

    let mut cap = if cfg.system_audio {
        MacCaptureHandle::System(
            io_fabric_audio::macos_capture::MacOsSystemAudioCapture::start(
                cfg.device.as_deref(),
                sample_rate_hz,
                DEFAULT_FRAME_SAMPLES,
            )
            .map_err(|e| format!("start macOS system audio capture: {e}"))?,
        )
    } else {
        MacCaptureHandle::Mic(
            io_fabric_audio::macos::MacAudioCapture::start(
                cfg.device.as_deref(),
                sample_rate_hz,
                DEFAULT_FRAME_SAMPLES,
            )
            .map_err(|e| format!("start macOS mic capture: {e}"))?,
        )
    };

    let started_unix_ms = now_unix_ms()?;
    if !cfg.json {
        emit_started_line(started_unix_ms)?;
    }
    let device = cap.device_label();

    let frame_bytes = usize::from(channels) * PCM16_SAMPLE_BYTES;
    let deadline = tokio::time::Instant::now()
        + Duration::from_millis(cfg.duration_ms.saturating_add(CAPTURE_DEADLINE_GRACE_MS));

    let mut pcm_bytes = Vec::with_capacity(target_bytes);
    let mut first_frame_unix_ms: Option<u128> = None;
    let mut stop_reason: Option<String> = None;
    let mut clock_err: Option<String> = None;

    while pcm_bytes.len() < target_bytes {
        match tokio::time::timeout_at(deadline, cap.recv_frame()).await {
            Ok(Some(chunk)) => {
                if chunk.is_empty() {
                    continue;
                }
                if first_frame_unix_ms.is_none() {
                    match now_unix_ms() {
                        Ok(ts) => first_frame_unix_ms = Some(ts),
                        Err(err) => {
                            clock_err = Some(err);
                            break;
                        }
                    }
                }
                pcm_bytes.extend_from_slice(&chunk);
            }
            Ok(None) => {
                stop_reason = Some("macOS audio capture stream ended early".to_owned());
                break;
            }
            Err(_) => {
                stop_reason = Some(
                    "macOS audio capture timed out before reaching requested duration".to_owned(),
                );
                break;
            }
        }
    }

    drop(cap);

    if let Some(err) = clock_err {
        return Err(err);
    }
    let pcm_s16le = finalize_pcm_bytes(pcm_bytes, target_bytes, frame_bytes, stop_reason)?;
    Ok(RawCaptureResult {
        started_unix_ms,
        first_frame_unix_ms,
        pcm_s16le,
        device,
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
async fn capture_native(
    _cfg: &CaptureWavConfig,
    _sample_rate_hz: u32,
    _channels: u16,
    _target_bytes: usize,
) -> Result<RawCaptureResult, String> {
    Err("capture-wav is only supported on Linux and macOS".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples_to_le_bytes(samples: &[i16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn le_bytes_to_samples(bytes: &[u8]) -> Vec<i16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect()
    }

    fn assert_wav_header(wav: &[u8], expected_rate: u32, expected_channels: u16, data_len: usize) {
        assert_eq!(wav.len(), WAV_HEADER_LEN + data_len);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]),
            36 + data_len as u32
        );
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes([wav[16], wav[17], wav[18], wav[19]]), 16);
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1);
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), expected_channels);
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            expected_rate
        );
        let expected_block_align = expected_channels * 2;
        let expected_byte_rate = expected_rate * u32::from(expected_block_align);
        assert_eq!(
            u32::from_le_bytes([wav[28], wav[29], wav[30], wav[31]]),
            expected_byte_rate
        );
        assert_eq!(u16::from_le_bytes([wav[32], wav[33]]), expected_block_align);
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
            data_len as u32
        );
    }

    #[test]
    fn encodes_mono_48khz_wav_header_and_samples() {
        let samples: Vec<i16> = vec![0, 1000, -1000, i16::MAX, i16::MIN, 42];
        let pcm = samples_to_le_bytes(&samples);
        let wav = encode_wav_pcm16(48_000, 1, &pcm).expect("encode mono wav");
        assert_wav_header(&wav, 48_000, 1, pcm.len());
        assert_eq!(le_bytes_to_samples(&wav[WAV_HEADER_LEN..]), samples);
    }

    #[test]
    fn encodes_stereo_48khz_wav_header_and_samples() {
        let samples: Vec<i16> = vec![100, -100, 2000, -2000, i16::MAX, i16::MIN];
        let pcm = samples_to_le_bytes(&samples);
        let wav = encode_wav_pcm16(48_000, 2, &pcm).expect("encode stereo wav");
        assert_wav_header(&wav, 48_000, 2, pcm.len());
        assert_eq!(le_bytes_to_samples(&wav[WAV_HEADER_LEN..]), samples);
    }

    #[test]
    fn write_wav_pcm16_round_trips_and_creates_parent_dirs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nested").join("dir").join("out.wav");
        let samples: Vec<i16> = vec![1, -2, 3, -4, 5, -6, 7, -8];
        let pcm = samples_to_le_bytes(&samples);

        write_wav_pcm16(&path, 48_000, 2, &pcm).expect("write wav");
        let raw = fs::read(&path).expect("read wav back");
        assert_wav_header(&raw, 48_000, 2, pcm.len());
        assert_eq!(le_bytes_to_samples(&raw[WAV_HEADER_LEN..]), samples);
    }

    #[test]
    fn rejects_invalid_wav_and_duration_inputs() {
        assert!(validate_duration_ms(0).is_err());
        assert!(validate_duration_ms(MAX_CAPTURE_DURATION_MS + 1).is_err());
        assert!(validate_duration_ms(1).is_ok());
        assert!(validate_duration_ms(MAX_CAPTURE_DURATION_MS).is_ok());

        assert!(encode_wav_pcm16(0, 1, &[]).is_err());
        assert!(encode_wav_pcm16(48_000, 0, &[]).is_err());
        assert!(encode_wav_pcm16(48_000, 3, &[]).is_err());
        assert!(encode_wav_pcm16(48_000, 1, &[0_u8]).is_err());
        assert!(encode_wav_pcm16(48_000, 2, &[0_u8, 0_u8]).is_err());
    }

    #[test]
    fn finalize_pcm_bytes_aligns_and_rejects_empty() {
        assert!(finalize_pcm_bytes(Vec::new(), 16, 4, None).is_err());
        assert!(finalize_pcm_bytes(vec![1, 2, 3], 16, 4, None).is_err());
        let trimmed = finalize_pcm_bytes(vec![1, 2, 3, 4, 5, 6], 16, 4, None).expect("align");
        assert_eq!(trimmed, vec![1, 2, 3, 4]);
        let capped = finalize_pcm_bytes(vec![1; 20], 8, 4, None).expect("cap");
        assert_eq!(capped.len(), 8);
    }
}
