//! `IOA2`/`IOA1` audio packet framing, pure-Rust packet-independent IMA-ADPCM codec,
//! pitch-preserving packet loss concealment (PLC), and integrated stream decoder.

use std::f32::consts::PI;

use bytes::{BufMut, Bytes, BytesMut};
use thiserror::Error;

/// 4-byte magic tag for backward-compatible `io-fabric` v1 raw PCM audio datagrams.
pub const IOA1_MAGIC: [u8; 4] = *b"IOA1";
/// 4-byte magic tag for `io-fabric` v2 codec- and DTX-aware audio datagrams.
pub const IOA2_MAGIC: [u8; 4] = *b"IOA2";
/// Fixed header size: `magic(4) + track_id(4) + seq(4) + sample_rate_hz(4) + channels(1) + codec(1) + flags(2)`.
pub const AUDIO_PACKET_HEADER_LEN: usize = 20;
/// Maximum payload bytes per unreliable QUIC audio datagram.
pub const MAX_AUDIO_PACKET_PAYLOAD_LEN: usize = 1120;
/// Packet flag marking a DTX sustained-silence keepalive packet.
pub const FLAG_DTX_SILENCE: u16 = 0x0001;
/// Packet flag marking an in-band piggyback FEC trailer (`IOA2`).
pub const FLAG_HAS_FEC: u16 = 0x0002;

const MAX_CHANNELS: usize = 8;
const MAX_OVERLAP_FRAMES: usize = 64;
const DEFAULT_MAX_CONCEAL_FRAMES: u32 = 8;
const MAX_FADE_LOSS_FRAMES: u32 = 12;

/// Canonical 89-entry IMA/DVI-ADPCM quantizer step-size table.
const STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10_442, 11_487, 12_635, 13_899, 15_289, 16_818, 18_500, 20_350, 22_385, 24_623, 27_086, 29_794,
    32_767,
];

/// Canonical 16-entry IMA/DVI-ADPCM step-index adjustment table.
const INDEX_TABLE: [i8; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// Errors returned by `IOA2`/`IOA1` framing, IMA-ADPCM coding, and stream decoding.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum CodecError {
    #[error("invalid audio packet magic")]
    InvalidMagic,
    #[error("truncated audio frame ({0} bytes)")]
    TruncatedFrame(usize),
    #[error("unsupported audio codec id {0}")]
    UnsupportedCodec(u8),
    #[error("invalid channel count {0}")]
    InvalidChannelCount(u8),
    #[error("audio payload length {len} exceeds maximum {max}")]
    PayloadTooLarge { len: usize, max: usize },
    #[error("invalid IMA-ADPCM payload: {0}")]
    InvalidAdpcmPayload(String),
    #[error("invalid FEC payload: {0}")]
    InvalidFecPayload(String),
}

/// Wire codec identifier carried inside `IOA2`/`IOA1` datagrams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AudioCodec {
    /// Raw little-endian signed 16-bit interleaved PCM (zero-codec LAN fast path).
    Pcm16 = 0,
    /// Pure-Rust packet-independent IMA-ADPCM (4:1 compression, ~384–400 kbps stereo).
    /// Wire ID `2` avoids colliding with `WireCodec::Opus = 1`.
    ImaAdpcm = 2,
}

impl AudioCodec {
    /// Return the wire byte identifier for this codec.
    pub const fn wire_id(self) -> u8 {
        self as u8
    }

    /// Parse a wire byte identifier into an [`AudioCodec`].
    pub fn from_wire_id(id: u8) -> Result<Self, CodecError> {
        match id {
            0 => Ok(Self::Pcm16),
            2 => Ok(Self::ImaAdpcm),
            other => Err(CodecError::UnsupportedCodec(other)),
        }
    }

    /// Parse a codec name case-insensitively (`pcm`, `pcm16`, `adpcm`, `ima-adpcm`, `ima_adpcm`).
    pub fn from_str_name(s: &str) -> Result<Self, CodecError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pcm" | "pcm16" => Ok(Self::Pcm16),
            "adpcm" | "ima-adpcm" | "ima_adpcm" => Ok(Self::ImaAdpcm),
            _ => Err(CodecError::UnsupportedCodec(u8::MAX)),
        }
    }

    /// Return the canonical short name for this codec.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pcm16 => "pcm",
            Self::ImaAdpcm => "adpcm",
        }
    }
}

/// Single `IOA1` or `IOA2` unreliable audio datagram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioPacket {
    pub is_v2: bool,
    pub track_id: u32,
    pub seq: u32,
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub codec: AudioCodec,
    pub flags: u16,
    pub payload: Bytes,
}

impl AudioPacket {
    /// Return `true` if `FLAG_DTX_SILENCE` is set on this packet.
    pub const fn is_dtx_silence(&self) -> bool {
        (self.flags & FLAG_DTX_SILENCE) != 0
    }

    /// Return `true` if `FLAG_HAS_FEC` is set on this packet.
    pub const fn has_fec(&self) -> bool {
        (self.flags & FLAG_HAS_FEC) != 0
    }

    /// Encode this packet using `IOA2` framing.
    pub fn encode_ioa2(&self) -> Result<Bytes, CodecError> {
        self.encode_with_magic(IOA2_MAGIC)
    }

    /// Encode this packet using legacy `IOA1` framing (requires [`AudioCodec::Pcm16`]).
    pub fn encode_ioa1(&self) -> Result<Bytes, CodecError> {
        if self.has_fec() {
            return Err(CodecError::InvalidFecPayload(
                "FEC requires IOA2 framing".to_owned(),
            ));
        }
        if self.codec != AudioCodec::Pcm16 {
            return Err(CodecError::UnsupportedCodec(self.codec.wire_id()));
        }
        self.encode_with_magic(IOA1_MAGIC)
    }

    fn encode_with_magic(&self, magic: [u8; 4]) -> Result<Bytes, CodecError> {
        if !(1..=MAX_CHANNELS as u8).contains(&self.channels) {
            return Err(CodecError::InvalidChannelCount(self.channels));
        }
        if self.payload.len() > MAX_AUDIO_PACKET_PAYLOAD_LEN {
            return Err(CodecError::PayloadTooLarge {
                len: self.payload.len(),
                max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
            });
        }
        let mut buf = BytesMut::with_capacity(AUDIO_PACKET_HEADER_LEN + self.payload.len());
        buf.put_slice(&magic);
        buf.put_u32_le(self.track_id);
        buf.put_u32_le(self.seq);
        buf.put_u32_le(self.sample_rate_hz);
        buf.put_u8(self.channels);
        buf.put_u8(self.codec.wire_id());
        buf.put_u16_le(self.flags);
        buf.put_slice(&self.payload);
        Ok(buf.freeze())
    }

    /// Decode either an `IOA1` (legacy raw PCM16) or `IOA2` audio packet without copying the payload.
    pub fn decode(raw: &Bytes) -> Result<Self, CodecError> {
        if raw.len() < AUDIO_PACKET_HEADER_LEN {
            return Err(CodecError::TruncatedFrame(raw.len()));
        }
        let magic = &raw[0..4];
        let is_v2 = if magic == IOA2_MAGIC {
            true
        } else if magic == IOA1_MAGIC {
            false
        } else {
            return Err(CodecError::InvalidMagic);
        };

        let track_id = u32::from_le_bytes(raw[4..8].try_into().expect("4 bytes"));
        let seq = u32::from_le_bytes(raw[8..12].try_into().expect("4 bytes"));
        let sample_rate_hz = u32::from_le_bytes(raw[12..16].try_into().expect("4 bytes"));
        let channels = raw[16];
        if !(1..=MAX_CHANNELS as u8).contains(&channels) {
            return Err(CodecError::InvalidChannelCount(channels));
        }
        let codec_id = raw[17];
        let codec = if is_v2 {
            AudioCodec::from_wire_id(codec_id)?
        } else if codec_id == AudioCodec::Pcm16.wire_id() {
            AudioCodec::Pcm16
        } else {
            return Err(CodecError::UnsupportedCodec(codec_id));
        };
        let flags = u16::from_le_bytes(raw[18..20].try_into().expect("2 bytes"));
        let payload = raw.slice(AUDIO_PACKET_HEADER_LEN..);
        if payload.len() > MAX_AUDIO_PACKET_PAYLOAD_LEN {
            return Err(CodecError::PayloadTooLarge {
                len: payload.len(),
                max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
            });
        }
        Ok(Self {
            is_v2,
            track_id,
            seq,
            sample_rate_hz,
            channels,
            codec,
            flags,
            payload,
        })
    }
}

#[inline]
fn decode_nibble(nibble: u8, predictor: &mut i32, step_index: &mut usize) -> i16 {
    let step = STEP_TABLE[*step_index];
    let mut diff = step >> 3;
    if (nibble & 4) != 0 {
        diff += step;
    }
    if (nibble & 2) != 0 {
        diff += step >> 1;
    }
    if (nibble & 1) != 0 {
        diff += step >> 2;
    }
    if (nibble & 8) != 0 {
        *predictor -= diff;
    } else {
        *predictor += diff;
    }
    *predictor = (*predictor).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    let next_index = (*step_index as i32) + i32::from(INDEX_TABLE[usize::from(nibble & 0x0F)]);
    *step_index = next_index.clamp(0, (STEP_TABLE.len() - 1) as i32) as usize;
    *predictor as i16
}

#[inline]
fn encode_sample(sample: i16, predictor: &mut i32, step_index: &mut usize) -> u8 {
    let step = STEP_TABLE[*step_index];
    let mut diff = i32::from(sample) - *predictor;
    let mut nibble = 0u8;
    if diff < 0 {
        nibble = 8;
        diff = -diff;
    }
    let mut rem = step;
    if diff >= rem {
        nibble |= 4;
        diff -= rem;
    }
    rem >>= 1;
    if diff >= rem {
        nibble |= 2;
        diff -= rem;
    }
    rem >>= 1;
    if diff >= rem {
        nibble |= 1;
    }
    // Reuse decoder step update so encoder and decoder predictors remain bit-exact.
    let _ = decode_nibble(nibble, predictor, step_index);
    nibble
}

/// Stateful, packet-independent pure-Rust IMA-ADPCM encoder.
///
/// Each encoded packet carries exact initial samples and step indices per channel, so
/// losing any datagram never desynchronizes subsequent packets.
#[derive(Clone, Debug)]
pub struct ImaAdpcmEncoder {
    channels: usize,
    step_indices: Vec<usize>,
}

impl ImaAdpcmEncoder {
    /// Construct a new IMA-ADPCM encoder for `channels` (`1..=8`, clamped).
    pub fn new(channels: usize) -> Self {
        let channels = channels.clamp(1, MAX_CHANNELS);
        Self {
            channels,
            step_indices: vec![0; channels],
        }
    }

    /// Encode interleaved `i16` PCM samples into a self-contained IMA-ADPCM payload.
    pub fn encode_i16(&mut self, interleaved: &[i16]) -> Result<Vec<u8>, CodecError> {
        if !interleaved.len().is_multiple_of(self.channels) {
            return Err(CodecError::InvalidAdpcmPayload(format!(
                "sample count {} is not a multiple of {} channels",
                interleaved.len(),
                self.channels
            )));
        }
        let frame_count = interleaved.len() / self.channels;
        if frame_count > usize::from(u16::MAX) {
            return Err(CodecError::InvalidAdpcmPayload(format!(
                "frame count {frame_count} exceeds u16::MAX"
            )));
        }

        let nibble_count = frame_count.saturating_sub(1);
        let bytes_per_channel = nibble_count.div_ceil(2);
        let header_len = 2 + self.channels * 4;
        let mut out = Vec::with_capacity(header_len + self.channels * bytes_per_channel);
        out.extend_from_slice(&(frame_count as u16).to_le_bytes());

        if frame_count == 0 {
            for &step_index in self.step_indices.iter().take(self.channels) {
                out.extend_from_slice(&0i16.to_le_bytes());
                out.push(step_index as u8);
                out.push(0);
            }
            return Ok(out);
        }

        for ch in 0..self.channels {
            let initial = interleaved[ch];
            let step_index = self.step_indices[ch].min(STEP_TABLE.len() - 1);
            out.extend_from_slice(&initial.to_le_bytes());
            out.push(step_index as u8);
            out.push(0);
        }

        for ch in 0..self.channels {
            let mut predictor = i32::from(interleaved[ch]);
            let mut step_index = self.step_indices[ch].min(STEP_TABLE.len() - 1);
            let mut packed = 0u8;
            let mut has_low = false;

            for frame in 1..frame_count {
                let sample = interleaved[frame * self.channels + ch];
                let nibble = encode_sample(sample, &mut predictor, &mut step_index);
                if has_low {
                    packed |= nibble << 4;
                    out.push(packed);
                    has_low = false;
                } else {
                    packed = nibble;
                    has_low = true;
                }
            }
            if has_low {
                out.push(packed);
            }
            self.step_indices[ch] = step_index;
        }

        Ok(out)
    }

    /// Encode interleaved raw S16LE PCM bytes into a self-contained IMA-ADPCM payload.
    pub fn encode_s16le(&mut self, pcm_bytes: &[u8]) -> Result<Vec<u8>, CodecError> {
        let frame_bytes = self.channels * 2;
        if !pcm_bytes.len().is_multiple_of(frame_bytes) {
            return Err(CodecError::InvalidAdpcmPayload(format!(
                "PCM byte length {} is not a multiple of {} bytes/frame",
                pcm_bytes.len(),
                frame_bytes
            )));
        }
        let samples: Vec<i16> = pcm_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c))
            .collect();
        self.encode_i16(&samples)
    }

    /// Reset carried step indices back to zero.
    pub fn reset(&mut self) {
        self.step_indices.fill(0);
    }
}

/// Stateless per-packet pure-Rust IMA-ADPCM decoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct ImaAdpcmDecoder;

impl ImaAdpcmDecoder {
    /// Decode a self-contained IMA-ADPCM payload into interleaved `i16` PCM samples.
    pub fn decode_to_i16(payload: &[u8], channels: usize) -> Result<Vec<i16>, CodecError> {
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(CodecError::InvalidChannelCount(channels as u8));
        }
        let header_len = 2 + channels * 4;
        if payload.len() < header_len {
            return Err(CodecError::InvalidAdpcmPayload(format!(
                "payload length {} shorter than header {header_len}",
                payload.len()
            )));
        }
        let frame_count = usize::from(u16::from_le_bytes([payload[0], payload[1]]));
        if frame_count == 0 {
            return Ok(Vec::new());
        }

        let nibble_count = frame_count.saturating_sub(1);
        let bytes_per_channel = nibble_count.div_ceil(2);
        let expected_len = header_len + channels * bytes_per_channel;
        if payload.len() < expected_len {
            return Err(CodecError::InvalidAdpcmPayload(format!(
                "payload length {} shorter than expected {expected_len}",
                payload.len()
            )));
        }

        let mut out = vec![0i16; frame_count * channels];
        let data = &payload[header_len..];

        for ch in 0..channels {
            let h_off = 2 + ch * 4;
            let initial = i16::from_le_bytes([payload[h_off], payload[h_off + 1]]);
            let mut predictor = i32::from(initial);
            let mut step_index = usize::from(payload[h_off + 2]).min(STEP_TABLE.len() - 1);
            out[ch] = initial;

            let ch_data = &data[ch * bytes_per_channel..(ch + 1) * bytes_per_channel];
            for idx in 0..nibble_count {
                let byte = ch_data[idx / 2];
                let nibble = if idx % 2 == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                out[(idx + 1) * channels + ch] =
                    decode_nibble(nibble, &mut predictor, &mut step_index);
            }
        }

        Ok(out)
    }

    /// Decode a self-contained IMA-ADPCM payload into interleaved S16LE PCM bytes.
    pub fn decode_to_s16le(payload: &[u8], channels: usize) -> Result<Vec<u8>, CodecError> {
        let samples = Self::decode_to_i16(payload, channels)?;
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        Ok(bytes)
    }
}

/// Pitch-preserving waveform-overlap packet loss concealer (PLC).
#[derive(Clone, Debug)]
pub struct PacketLossConcealer {
    sample_rate_hz: u32,
    channels: usize,
    frame_samples: usize,
    history_frames: usize,
    history: Vec<i16>,
    consecutive_losses: u32,
    estimated_period: usize,
    conceal_read_offset: usize,
    recovery_tail: Vec<i16>,
}

impl PacketLossConcealer {
    /// Construct a new PLC instance retaining roughly 20 ms of recent decoded history.
    pub fn new(sample_rate_hz: u32, channels: usize, frame_samples: usize) -> Self {
        let channels = channels.clamp(1, MAX_CHANNELS);
        let frame_samples = frame_samples.max(1);
        let history_frames = (sample_rate_hz as usize / 50).max(frame_samples * 4);
        Self {
            sample_rate_hz: sample_rate_hz.max(1),
            channels,
            frame_samples,
            history_frames,
            history: Vec::with_capacity(history_frames * channels),
            consecutive_losses: 0,
            estimated_period: frame_samples,
            conceal_read_offset: 0,
            recovery_tail: Vec::with_capacity(MAX_OVERLAP_FRAMES * channels),
        }
    }

    /// Feed a successfully decoded frame into history, crossfading the start boundary
    /// if recovering from a packet loss burst.
    pub fn feed_good_frame(&mut self, samples: &mut [i16]) {
        let in_frames = samples.len() / self.channels;
        if !self.recovery_tail.is_empty() && in_frames > 0 {
            let tail_frames = self.recovery_tail.len() / self.channels;
            let blend_frames = tail_frames.min(in_frames);
            for i in 0..blend_frames {
                let w = 0.5 * (1.0 - (PI * (i as f32 + 0.5) / blend_frames as f32).cos());
                for ch in 0..self.channels {
                    let idx = i * self.channels + ch;
                    let tail = f32::from(self.recovery_tail[idx]);
                    let good = f32::from(samples[idx]);
                    samples[idx] = (tail * (1.0 - w) + good * w)
                        .round()
                        .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                        as i16;
                }
            }
            self.recovery_tail.clear();
        }
        self.consecutive_losses = 0;
        self.conceal_read_offset = 0;
        self.push_history(samples);
    }

    /// Synthesize one concealed frame into `out` with raised-cosine boundary smoothing
    /// and gradual exponential fade-out over consecutive losses.
    pub fn conceal_frame(&mut self, out: &mut [i16]) {
        let out_frames = out.len() / self.channels;
        let history_frames = self.history.len() / self.channels;
        if out_frames == 0 {
            return;
        }
        if history_frames == 0 {
            out.fill(0);
            self.recovery_tail.clear();
            self.consecutive_losses = self.consecutive_losses.saturating_add(1);
            return;
        }

        if self.consecutive_losses == 0 {
            self.estimated_period = self.estimate_pitch_period();
            self.conceal_read_offset = 0;
        }

        let period = self.estimated_period.clamp(1, history_frames);
        let loop_start = history_frames - period;
        let overlap = (period / 4)
            .min(self.frame_samples / 2)
            .min(MAX_OVERLAP_FRAMES);

        let gain_start = Self::loss_gain(self.consecutive_losses);
        let gain_end = Self::loss_gain(self.consecutive_losses.saturating_add(1));

        let mut start_delta = [0.0_f32; MAX_CHANNELS];
        if self.consecutive_losses == 0 {
            for (ch, delta) in start_delta.iter_mut().take(self.channels).enumerate() {
                let last = f32::from(self.history[(history_frames - 1) * self.channels + ch]);
                let expected = if history_frames >= 2 {
                    let prev = f32::from(self.history[(history_frames - 2) * self.channels + ch]);
                    (2.0 * last - prev).clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                } else {
                    last
                };
                let first_loop = f32::from(self.history[loop_start * self.channels + ch]);
                *delta = expected - first_loop;
            }
        }

        for i in 0..out_frames {
            let frac = i as f32 / out_frames as f32;
            let gain = gain_start + (gain_end - gain_start) * frac;
            let read_pos = loop_start + ((self.conceal_read_offset + i) % period);
            let anchor_weight = if self.consecutive_losses == 0 && overlap > 0 && i < overlap {
                f32::midpoint(1.0, (PI * i as f32 / overlap as f32).cos())
            } else {
                0.0
            };
            for ch in 0..self.channels {
                let base = f32::from(self.history[read_pos * self.channels + ch]);
                let val = (base + start_delta[ch] * anchor_weight) * gain;
                out[i * self.channels + ch] =
                    val.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            }
        }

        self.conceal_read_offset = (self.conceal_read_offset + out_frames) % period;

        self.recovery_tail.clear();
        for i in 0..overlap {
            let read_pos = loop_start + ((self.conceal_read_offset + i) % period);
            for ch in 0..self.channels {
                let val = f32::from(self.history[read_pos * self.channels + ch]) * gain_end;
                self.recovery_tail
                    .push(val.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16);
            }
        }

        self.consecutive_losses = self.consecutive_losses.saturating_add(1);
    }

    /// Return the number of consecutive lost frames concealed since the last good frame.
    pub fn consecutive_losses(&self) -> u32 {
        self.consecutive_losses
    }

    /// Clear history, loss counters, and any pending recovery crossfade tail.
    pub fn reset(&mut self) {
        self.history.clear();
        self.consecutive_losses = 0;
        self.estimated_period = self.frame_samples;
        self.conceal_read_offset = 0;
        self.recovery_tail.clear();
    }

    fn loss_gain(loss_index: u32) -> f32 {
        if loss_index >= MAX_FADE_LOSS_FRAMES {
            0.0
        } else {
            0.88_f32.powi(loss_index as i32)
        }
    }

    fn push_history(&mut self, samples: &[i16]) {
        let cap = self.history_frames * self.channels;
        if samples.len() >= cap {
            self.history.clear();
            self.history
                .extend_from_slice(&samples[samples.len() - cap..]);
            return;
        }
        let excess = (self.history.len() + samples.len()).saturating_sub(cap);
        if excess > 0 {
            self.history.drain(0..excess);
        }
        self.history.extend_from_slice(samples);
    }

    fn estimate_pitch_period(&self) -> usize {
        let history_frames = self.history.len() / self.channels;
        let fallback = self.frame_samples.clamp(1, history_frames);
        let min_lag = (self.sample_rate_hz as usize / 500).max(8);
        let raw_max_lag = (self.sample_rate_hz as usize / 65).max(min_lag + 1);
        let corr_win = (history_frames / 4).min(self.frame_samples).max(min_lag);
        if history_frames < min_lag + corr_win {
            return fallback;
        }
        let max_lag = raw_max_lag.min(history_frames - corr_win);
        if max_lag <= min_lag {
            return fallback;
        }

        let ref_start = history_frames - corr_win;
        let mut ref_energy = 0.0_f64;
        for k in 0..corr_win {
            let s = f64::from(self.history[(ref_start + k) * self.channels]) / 32_768.0;
            ref_energy += s * s;
        }
        if ref_energy / (corr_win as f64) < 1e-5 {
            return fallback;
        }

        let mut best_lag = fallback;
        let mut best_corr = f64::NEG_INFINITY;
        let mut older_corr = f64::NEG_INFINITY;
        let mut prev_corr = f64::NEG_INFINITY;

        for lag in min_lag..=max_lag {
            let cand_start = ref_start - lag;
            let mut dot = 0.0_f64;
            let mut cand_energy = 0.0_f64;
            for k in 0..corr_win {
                let r = f64::from(self.history[(ref_start + k) * self.channels]) / 32_768.0;
                let c = f64::from(self.history[(cand_start + k) * self.channels]) / 32_768.0;
                dot += r * c;
                cand_energy += c * c;
            }
            let denom = (ref_energy * cand_energy).sqrt();
            let corr = if denom > 1e-12 { dot / denom } else { 0.0 };

            if corr > best_corr {
                best_corr = corr;
                best_lag = lag;
            }

            // Pick the first strong local autocorrelation peak so we lock to the
            // fundamental pitch period rather than a higher integer multiple.
            if lag >= min_lag + 2
                && prev_corr >= older_corr
                && prev_corr >= corr
                && prev_corr >= 0.90
            {
                return lag - 1;
            }
            older_corr = prev_corr;
            prev_corr = corr;
        }

        if best_corr >= 0.50 {
            best_lag
        } else {
            fallback
        }
    }
}

/// Output produced by [`AudioStreamDecoder::decode_frame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedAudioChunk {
    /// Any PLC-synthesized frames emitted to bridge missing sequence numbers before `seq`.
    pub concealed_frames: Vec<Vec<i16>>,
    /// Decoded PCM samples for this packet (`None` for DTX silence keepalives or out-of-order drops).
    pub audio: Option<Vec<i16>>,
    /// `true` if this packet carried `FLAG_DTX_SILENCE`.
    pub is_dtx_silence: bool,
    /// Number of sequence numbers skipped before this packet (`0` after DTX silence).
    pub packets_lost: u32,
    /// `true` if this packet was a duplicate or arrived out of order and was ignored.
    pub out_of_order: bool,
}

/// Integrated decoder combining codec decoding, sequence gap detection, PLC, and DTX handling.
#[derive(Clone, Debug)]
pub struct AudioStreamDecoder {
    channels: usize,
    frame_samples: usize,
    max_conceal_frames: u32,
    plc: PacketLossConcealer,
    last_seq: Option<u32>,
    last_was_dtx_silence: bool,
}

impl AudioStreamDecoder {
    /// Construct a new stream decoder using default max concealment of 8 frames per gap.
    pub fn new(sample_rate_hz: u32, channels: usize, frame_samples: usize) -> Self {
        let channels = channels.clamp(1, MAX_CHANNELS);
        let frame_samples = frame_samples.max(1);
        Self {
            channels,
            frame_samples,
            max_conceal_frames: DEFAULT_MAX_CONCEAL_FRAMES,
            plc: PacketLossConcealer::new(sample_rate_hz, channels, frame_samples),
            last_seq: None,
            last_was_dtx_silence: false,
        }
    }

    /// Override the maximum number of PLC frames synthesized for a single sequence gap.
    pub fn set_max_conceal_frames(&mut self, max_frames: u32) {
        self.max_conceal_frames = max_frames;
    }

    /// Reset sequence tracking, DTX state, and PLC history.
    pub fn reset(&mut self) {
        self.plc.reset();
        self.last_seq = None;
        self.last_was_dtx_silence = false;
    }

    /// Decode a received audio packet payload, synthesizing PLC frames on unexpected gaps
    /// while treating wake-ups after DTX silence as loss-free.
    pub fn decode_frame(
        &mut self,
        seq: u32,
        codec: AudioCodec,
        is_dtx_silence: bool,
        payload: &[u8],
    ) -> Result<DecodedAudioChunk, CodecError> {
        if let Some(prev_seq) = self.last_seq {
            let diff = seq.wrapping_sub(prev_seq);
            if diff == 0 || diff >= 0x8000_0000 {
                return Ok(DecodedAudioChunk {
                    concealed_frames: Vec::new(),
                    audio: None,
                    is_dtx_silence,
                    packets_lost: 0,
                    out_of_order: true,
                });
            }
        }

        if is_dtx_silence {
            self.last_seq = Some(seq);
            self.last_was_dtx_silence = true;
            self.plc.reset();
            return Ok(DecodedAudioChunk {
                concealed_frames: Vec::new(),
                audio: None,
                is_dtx_silence: true,
                packets_lost: 0,
                out_of_order: false,
            });
        }

        let mut pcm = match codec {
            AudioCodec::Pcm16 => {
                let frame_bytes = self.channels * 2;
                if !payload.len().is_multiple_of(frame_bytes) {
                    return Err(CodecError::TruncatedFrame(payload.len()));
                }
                payload
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| i16::from_le_bytes(c))
                    .collect()
            }
            AudioCodec::ImaAdpcm => ImaAdpcmDecoder::decode_to_i16(payload, self.channels)?,
        };

        let mut packets_lost = 0u32;
        let mut concealed_frames = Vec::new();
        if let Some(prev_seq) = self.last_seq {
            let diff = seq.wrapping_sub(prev_seq);
            if !self.last_was_dtx_silence && diff > 1 {
                packets_lost = diff - 1;
                let to_conceal = packets_lost.min(self.max_conceal_frames);
                concealed_frames.reserve(to_conceal as usize);
                for _ in 0..to_conceal {
                    let mut concealed = vec![0i16; self.frame_samples * self.channels];
                    self.plc.conceal_frame(&mut concealed);
                    concealed_frames.push(concealed);
                }
            }
        }

        self.plc.feed_good_frame(&mut pcm);
        self.last_seq = Some(seq);
        self.last_was_dtx_silence = false;

        Ok(DecodedAudioChunk {
            concealed_frames,
            audio: Some(pcm),
            is_dtx_silence: false,
            packets_lost,
            out_of_order: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;

    fn synth_interleaved(
        frames: usize,
        sample_rate_hz: u32,
        channels: usize,
        freqs: &[f64],
        amplitude: f64,
        phase_offset_frames: usize,
    ) -> Vec<i16> {
        let mut out = Vec::with_capacity(frames * channels);
        for f in 0..frames {
            let idx = (phase_offset_frames + f) as f64;
            for ch in 0..channels {
                let freq = freqs[ch % freqs.len()];
                let s = (TAU * freq * idx / f64::from(sample_rate_hz)).sin()
                    * amplitude
                    * f64::from(i16::MAX);
                out.push(s.round() as i16);
            }
        }
        out
    }

    fn snr_db(reference: &[i16], decoded: &[i16]) -> f64 {
        assert_eq!(reference.len(), decoded.len());
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        for (&r, &d) in reference.iter().zip(decoded.iter()) {
            let rf = f64::from(r);
            let df = f64::from(d);
            sig += rf * rf;
            err += (rf - df) * (rf - df);
        }
        if err <= 1e-12 {
            return f64::INFINITY;
        }
        10.0 * (sig / err).log10()
    }

    fn i16_to_s16le(samples: &[i16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn ioa1_backward_compat_and_ioa2_roundtrip() {
        let pcm_payload = Bytes::from_static(&[1, 0, 2, 0, 3, 0, 4, 0]);
        let v1 = AudioPacket {
            is_v2: false,
            track_id: 7,
            seq: 42,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: AudioCodec::Pcm16,
            flags: 0,
            payload: pcm_payload.clone(),
        };
        let encoded_v1 = v1.encode_ioa1().unwrap();
        assert_eq!(&encoded_v1[0..4], &IOA1_MAGIC);
        let decoded_v1 = AudioPacket::decode(&encoded_v1).unwrap();
        assert!(!decoded_v1.is_v2);
        assert_eq!(decoded_v1, v1);

        let v2_pcm = AudioPacket {
            is_v2: true,
            track_id: 9,
            seq: 100,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: AudioCodec::Pcm16,
            flags: 0,
            payload: pcm_payload,
        };
        let enc_v2_pcm = v2_pcm.encode_ioa2().unwrap();
        assert_eq!(&enc_v2_pcm[0..4], &IOA2_MAGIC);
        assert_eq!(AudioPacket::decode(&enc_v2_pcm).unwrap(), v2_pcm);

        let v2_adpcm = AudioPacket {
            is_v2: true,
            track_id: 9,
            seq: 101,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: AudioCodec::ImaAdpcm,
            flags: 0,
            payload: Bytes::from_static(&[0xF0, 0x00, 0x11, 0x22, 0x33, 0x44]),
        };
        assert!(v2_adpcm.encode_ioa1().is_err());
        let enc_v2_adpcm = v2_adpcm.encode_ioa2().unwrap();
        assert_eq!(AudioPacket::decode(&enc_v2_adpcm).unwrap(), v2_adpcm);

        let v2_dtx = AudioPacket {
            is_v2: true,
            track_id: 9,
            seq: 102,
            sample_rate_hz: 48_000,
            channels: 2,
            codec: AudioCodec::ImaAdpcm,
            flags: FLAG_DTX_SILENCE,
            payload: Bytes::new(),
        };
        let enc_v2_dtx = v2_dtx.encode_ioa2().unwrap();
        let dec_v2_dtx = AudioPacket::decode(&enc_v2_dtx).unwrap();
        assert!(dec_v2_dtx.is_dtx_silence());
        assert_eq!(dec_v2_dtx, v2_dtx);

        assert_eq!(
            AudioCodec::from_str_name("PCM16").unwrap(),
            AudioCodec::Pcm16
        );
        assert_eq!(
            AudioCodec::from_str_name("ima-adpcm").unwrap(),
            AudioCodec::ImaAdpcm
        );
        assert_eq!(
            AudioCodec::from_str_name("ima_adpcm").unwrap(),
            AudioCodec::ImaAdpcm
        );
        assert_eq!(AudioCodec::Pcm16.as_str(), "pcm");
        assert_eq!(AudioCodec::ImaAdpcm.as_str(), "adpcm");
    }

    #[test]
    fn ima_adpcm_roundtrip_snr_and_compression_ratio() {
        for (channels, freqs) in [(1usize, vec![440.0]), (2usize, vec![440.0, 880.0])] {
            let mut encoder = ImaAdpcmEncoder::new(channels);
            let mut total_raw = 0usize;
            let mut total_encoded = 0usize;
            let mut all_ref = Vec::new();
            let mut all_dec = Vec::new();

            for i in 0..100 {
                let frame = synth_interleaved(240, 48_000, channels, &freqs, 0.5, i * 240);
                let payload = encoder.encode_i16(&frame).unwrap();
                let decoded = ImaAdpcmDecoder::decode_to_i16(&payload, channels).unwrap();
                total_raw += frame.len() * 2;
                total_encoded += payload.len();
                all_ref.extend_from_slice(&frame);
                all_dec.extend_from_slice(&decoded);
            }

            let ratio = total_encoded as f64 / total_raw as f64;
            let snr = snr_db(&all_ref, &all_dec);
            assert!(
                ratio < 0.30,
                "channels={channels}: expected encoded/raw < 0.30, got {ratio:.3}"
            );
            assert!(
                snr > 30.0,
                "channels={channels}: expected SNR > 30 dB, got {snr:.2} dB"
            );
        }
    }

    #[test]
    fn ima_adpcm_independent_packet_decode_after_loss() {
        let mut encoder = ImaAdpcmEncoder::new(2);
        let mut all_ref = Vec::new();
        let mut all_dec = Vec::new();

        for i in 0..100 {
            let frame = synth_interleaved(240, 48_000, 2, &[440.0, 880.0], 0.5, i * 240);
            let payload = encoder.encode_i16(&frame).unwrap();
            if i % 5 == 4 {
                continue; // Drop every 5th packet.
            }
            let decoded = ImaAdpcmDecoder::decode_to_i16(&payload, 2).unwrap();
            all_ref.extend_from_slice(&frame);
            all_dec.extend_from_slice(&decoded);
        }

        let snr = snr_db(&all_ref, &all_dec);
        assert!(
            snr > 30.0,
            "expected remaining packets SNR > 30 dB after 20% packet loss, got {snr:.2} dB"
        );
    }

    #[test]
    fn plc_eliminates_clicks_under_2_percent_packet_loss() {
        let frames = 500;
        let frame_samples = 240;
        let sample_rate_hz = 48_000;
        let mut decoder = AudioStreamDecoder::new(sample_rate_hz, 1, frame_samples);
        let mut plc_stream = Vec::with_capacity(frames * frame_samples);
        let mut zero_fill_stream = Vec::with_capacity(frames * frame_samples);

        for seq in 0..frames {
            let frame = synth_interleaved(
                frame_samples,
                sample_rate_hz,
                1,
                &[440.0],
                0.5,
                seq * frame_samples,
            );
            // Deterministic 2% loss: drop 10 frames out of 500.
            let dropped = seq % 50 == 25;
            if dropped {
                zero_fill_stream.extend(std::iter::repeat_n(0i16, frame_samples));
                continue;
            }
            zero_fill_stream.extend_from_slice(&frame);
            let payload = i16_to_s16le(&frame);
            let chunk = decoder
                .decode_frame(seq as u32, AudioCodec::Pcm16, false, &payload)
                .unwrap();
            for concealed in chunk.concealed_frames {
                plc_stream.extend_from_slice(&concealed);
            }
            if let Some(audio) = chunk.audio {
                plc_stream.extend_from_slice(&audio);
            }
        }

        assert_eq!(plc_stream.len(), zero_fill_stream.len());

        let max_jump = |buf: &[i16]| -> f64 {
            buf.windows(2)
                .map(|w| (f64::from(w[1]) - f64::from(w[0])).abs() / 32_768.0)
                .fold(0.0_f64, f64::max)
        };

        let plc_jump = max_jump(&plc_stream);
        let zero_jump = max_jump(&zero_fill_stream);

        assert!(
            zero_jump > 0.35,
            "expected zero-fill to produce hard click > 0.35, got {zero_jump:.4}"
        );
        assert!(
            plc_jump < 0.08,
            "expected PLC max jump < 0.08 normalized, got {plc_jump:.4} (zero-fill was {zero_jump:.4})"
        );
    }

    #[test]
    fn stream_decoder_skips_plc_across_dtx_silence_gap() {
        let mut decoder = AudioStreamDecoder::new(48_000, 1, 240);
        let f0 = synth_interleaved(240, 48_000, 1, &[440.0], 0.5, 0);
        let c0 = decoder
            .decode_frame(0, AudioCodec::Pcm16, false, &i16_to_s16le(&f0))
            .unwrap();
        assert_eq!(c0.concealed_frames, Vec::<Vec<i16>>::new());

        let silence = decoder
            .decode_frame(1, AudioCodec::Pcm16, true, &[])
            .unwrap();
        assert!(silence.is_dtx_silence);
        assert!(silence.audio.is_none());

        // Jump from seq 1 -> seq 100 after DTX silence must NOT synthesize PLC frames.
        let wake = synth_interleaved(240, 48_000, 1, &[440.0], 0.5, 240);
        let c_wake = decoder
            .decode_frame(100, AudioCodec::Pcm16, false, &i16_to_s16le(&wake))
            .unwrap();
        assert_eq!(c_wake.packets_lost, 0);
        assert_eq!(c_wake.concealed_frames, Vec::<Vec<i16>>::new());
        assert_eq!(c_wake.audio.unwrap(), wake);
    }
}
