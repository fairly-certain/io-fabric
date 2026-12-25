//! 1-packet in-band piggyback `IMA-ADPCM` forward error correction (FEC) for `IOA2` audio
//! datagrams, with strict MTU discipline and PLC fallback on burst loss or corrupt trailers.

use bytes::Bytes;

use crate::codec::{
    AUDIO_PACKET_HEADER_LEN, AudioCodec, CodecError, FLAG_DTX_SILENCE, FLAG_HAS_FEC,
    ImaAdpcmDecoder, ImaAdpcmEncoder, MAX_AUDIO_PACKET_PAYLOAD_LEN, PacketLossConcealer,
};

/// Maximum `IOA2` UDP/QUIC datagram size in bytes including the 20-byte header.
pub const FEC_MTU_MAX_BYTES: usize = 1200;
/// Sequence delta between a carrier packet (`seq`) and its piggybacked previous frame (`seq - 1`).
pub const FEC_SEQ_DELTA_PREV: u8 = 1;
/// Framing overhead bytes inside a `FLAG_HAS_FEC` payload:
/// `u16 primary_len LE (2) + u8 fec_codec_id (1) + u8 fec_seq_delta (1)`.
pub const FEC_FRAMING_OVERHEAD_BYTES: usize = 4;

const MAX_CHANNELS: usize = 8;
const DEFAULT_MAX_CONCEAL_FRAMES: u32 = 8;

/// Zero-copy borrowed view over a parsed `FLAG_HAS_FEC` `IOA2` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FecPayloadView<'a> {
    pub primary: &'a [u8],
    pub fec_codec: AudioCodec,
    pub fec_seq_delta: u8,
    pub fec: &'a [u8],
}

/// Encoded packet emitted by [`FecAudioSender`], ready to wrap in an `IOA2` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedFecPacket {
    pub codec: AudioCodec,
    pub flags: u16,
    pub payload: Bytes,
}

/// Cumulative receiver telemetry for FEC recovery, PLC fallback, and framing hygiene.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FecReceiverStats {
    pub packets_received: u64,
    pub packets_lost: u64,
    pub fec_recovered_frames: u64,
    pub plc_concealed_frames: u64,
    pub fec_corrupt_trailers: u64,
    pub out_of_order_packets: u64,
}

/// Output produced by [`FecAudioReceiver::decode_frame`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FecDecodedChunk {
    /// Preceding missing frames ordered chronologically (`PLC` first, then FEC-recovered `seq - 1`).
    pub recovered_or_concealed_frames: Vec<Vec<i16>>,
    /// Decoded PCM samples for `seq` (`None` for DTX silence keepalives or out-of-order drops).
    pub audio: Option<Vec<i16>>,
    /// `true` if this packet carried `FLAG_DTX_SILENCE`.
    pub is_dtx_silence: bool,
    /// Number of sequence numbers skipped before `seq` (`0` after DTX silence).
    pub packets_lost: u32,
    /// Number of missing frames recovered from the in-band FEC trailer (`0` or `1`).
    pub fec_recovered: u32,
    /// Number of missing frames synthesized via PLC fallback.
    pub plc_concealed: u32,
    /// `true` if this packet was a duplicate or arrived out of order and was ignored.
    pub out_of_order: bool,
}

#[inline]
const fn fits_mtu(payload_len: usize) -> bool {
    payload_len <= MAX_AUDIO_PACKET_PAYLOAD_LEN
        && match AUDIO_PACKET_HEADER_LEN.checked_add(payload_len) {
            Some(total) => total <= FEC_MTU_MAX_BYTES,
            None => false,
        }
}

/// Encode a length-prefixed `IOA2` `FLAG_HAS_FEC` payload:
/// `[u16 primary_len LE][primary][u8 fec_codec_id][u8 fec_seq_delta][fec]`.
pub fn encode_fec_payload(
    primary: &[u8],
    fec_codec: AudioCodec,
    fec_seq_delta: u8,
    fec: &[u8],
) -> Result<Vec<u8>, CodecError> {
    if primary.len() > usize::from(u16::MAX) {
        return Err(CodecError::InvalidFecPayload(format!(
            "primary length {} exceeds u16::MAX",
            primary.len()
        )));
    }
    if fec_seq_delta < 1 {
        return Err(CodecError::InvalidFecPayload(
            "fec_seq_delta must be >= 1".to_owned(),
        ));
    }
    if fec.is_empty() {
        return Err(CodecError::InvalidFecPayload(
            "FEC bytes must not be empty".to_owned(),
        ));
    }
    let total_len = FEC_FRAMING_OVERHEAD_BYTES
        .checked_add(primary.len())
        .and_then(|n| n.checked_add(fec.len()))
        .ok_or_else(|| CodecError::InvalidFecPayload("FEC payload length overflow".to_owned()))?;
    let max_payload =
        MAX_AUDIO_PACKET_PAYLOAD_LEN.min(FEC_MTU_MAX_BYTES.saturating_sub(AUDIO_PACKET_HEADER_LEN));
    if total_len > max_payload {
        return Err(CodecError::PayloadTooLarge {
            len: total_len,
            max: max_payload,
        });
    }

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&(primary.len() as u16).to_le_bytes());
    out.extend_from_slice(primary);
    out.push(fec_codec.wire_id());
    out.push(fec_seq_delta);
    out.extend_from_slice(fec);
    Ok(out)
}

/// Parse and strictly bounds-check a `FLAG_HAS_FEC` `IOA2` payload without copying.
pub fn parse_fec_payload(payload: &[u8]) -> Result<FecPayloadView<'_>, CodecError> {
    if payload.len() < 2 {
        return Err(CodecError::InvalidFecPayload(format!(
            "payload length {} shorter than 2-byte primary length prefix",
            payload.len()
        )));
    }
    let primary_len = usize::from(u16::from_le_bytes([payload[0], payload[1]]));
    let trailer_start = 2usize
        .checked_add(primary_len)
        .ok_or_else(|| CodecError::InvalidFecPayload("primary length overflow".to_owned()))?;
    if trailer_start > payload.len() {
        return Err(CodecError::InvalidFecPayload(format!(
            "primary length {primary_len} exceeds available {} bytes",
            payload.len() - 2
        )));
    }
    let primary = &payload[2..trailer_start];
    let trailer = &payload[trailer_start..];
    if trailer.len() < 2 {
        return Err(CodecError::InvalidFecPayload(format!(
            "FEC trailer length {} shorter than 2-byte header",
            trailer.len()
        )));
    }
    let fec_codec = AudioCodec::from_wire_id(trailer[0]).map_err(|_| {
        CodecError::InvalidFecPayload(format!("unsupported FEC codec id {}", trailer[0]))
    })?;
    let fec_seq_delta = trailer[1];
    if fec_seq_delta != FEC_SEQ_DELTA_PREV {
        return Err(CodecError::InvalidFecPayload(format!(
            "unsupported fec_seq_delta {fec_seq_delta} (expected {FEC_SEQ_DELTA_PREV})"
        )));
    }
    let fec = &trailer[2..];
    if fec.is_empty() {
        return Err(CodecError::InvalidFecPayload(
            "FEC trailer bytes must not be empty".to_owned(),
        ));
    }
    Ok(FecPayloadView {
        primary,
        fec_codec,
        fec_seq_delta,
        fec,
    })
}

fn i16_to_s16le(samples: &[i16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

fn s16le_to_i16(pcm_bytes: &[u8], channels: usize) -> Result<Vec<i16>, CodecError> {
    let frame_bytes = channels * 2;
    if !pcm_bytes.len().is_multiple_of(frame_bytes) {
        return Err(CodecError::TruncatedFrame(pcm_bytes.len()));
    }
    Ok(pcm_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| i16::from_le_bytes(chunk))
        .collect())
}

fn decode_raw_payload(
    codec: AudioCodec,
    payload: &[u8],
    channels: usize,
) -> Result<Vec<i16>, CodecError> {
    match codec {
        AudioCodec::Pcm16 => s16le_to_i16(payload, channels),
        AudioCodec::ImaAdpcm => ImaAdpcmDecoder::decode_to_i16(payload, channels),
    }
}

fn try_decode_fec_trailer(trailer: &[u8], channels: usize) -> Option<Vec<i16>> {
    if trailer.len() < 2 {
        return None;
    }
    let fec_codec = AudioCodec::from_wire_id(trailer[0]).ok()?;
    if trailer[1] != FEC_SEQ_DELTA_PREV {
        return None;
    }
    let fec_bytes = &trailer[2..];
    if fec_bytes.is_empty() {
        return None;
    }
    let decoded = decode_raw_payload(fec_codec, fec_bytes, channels).ok()?;
    if decoded.is_empty() {
        return None;
    }
    Some(decoded)
}

/// Sender state machine producing MTU-bounded `IOA2` packets with optional 1-packet
/// in-band piggyback `IMA-ADPCM` FEC trailers.
#[derive(Clone, Debug)]
pub struct FecAudioSender {
    channels: usize,
    fec_enabled: bool,
    adpcm_encoder: ImaAdpcmEncoder,
    prev_fec: Option<Vec<u8>>,
    prev_seq: Option<u32>,
}

impl FecAudioSender {
    /// Construct a new FEC-capable sender for `channels` (`1..=8`, clamped).
    pub fn new(channels: usize, fec_enabled: bool) -> Self {
        let channels = channels.clamp(1, MAX_CHANNELS);
        Self {
            channels,
            fec_enabled,
            adpcm_encoder: ImaAdpcmEncoder::new(channels),
            prev_fec: None,
            prev_seq: None,
        }
    }

    /// Enable or disable piggyback FEC. Disabling clears any cached previous frame.
    pub fn set_fec_enabled(&mut self, enabled: bool) {
        self.fec_enabled = enabled;
        if !enabled {
            self.prev_fec = None;
            self.prev_seq = None;
        }
    }

    /// Return whether piggyback FEC is currently enabled.
    pub const fn fec_enabled(&self) -> bool {
        self.fec_enabled
    }

    /// Reset the internal `IMA-ADPCM` encoder and discard any cached previous frame.
    pub fn reset(&mut self) {
        self.adpcm_encoder.reset();
        self.prev_fec = None;
        self.prev_seq = None;
    }

    /// Clear cached previous active audio so the next packet after DTX silence never
    /// piggybacks stale audio across a silence gap.
    pub fn on_dtx_silence(&mut self) {
        self.prev_fec = None;
        self.prev_seq = None;
    }

    /// Encode interleaved `i16` PCM samples with optional piggyback FEC for `seq - 1`.
    pub fn encode_i16(
        &mut self,
        seq: u32,
        preferred_codec: AudioCodec,
        interleaved: &[i16],
    ) -> Result<EncodedFecPacket, CodecError> {
        if !interleaved.len().is_multiple_of(self.channels) {
            return Err(CodecError::InvalidAdpcmPayload(format!(
                "sample count {} is not a multiple of {} channels",
                interleaved.len(),
                self.channels
            )));
        }

        if !self.fec_enabled {
            self.prev_fec = None;
            self.prev_seq = None;
            return match preferred_codec {
                AudioCodec::Pcm16 => {
                    let pcm = i16_to_s16le(interleaved);
                    if !fits_mtu(pcm.len()) {
                        return Err(CodecError::PayloadTooLarge {
                            len: pcm.len(),
                            max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
                        });
                    }
                    Ok(EncodedFecPacket {
                        codec: AudioCodec::Pcm16,
                        flags: 0,
                        payload: Bytes::from(pcm),
                    })
                }
                AudioCodec::ImaAdpcm => {
                    let adpcm = self.adpcm_encoder.encode_i16(interleaved)?;
                    if !fits_mtu(adpcm.len()) {
                        return Err(CodecError::PayloadTooLarge {
                            len: adpcm.len(),
                            max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
                        });
                    }
                    Ok(EncodedFecPacket {
                        codec: AudioCodec::ImaAdpcm,
                        flags: 0,
                        payload: Bytes::from(adpcm),
                    })
                }
            };
        }

        let current_adpcm = self.adpcm_encoder.encode_i16(interleaved)?;
        let prev_is_contiguous = self.prev_seq == Some(seq.wrapping_sub(1));
        let prev_fec = if prev_is_contiguous {
            self.prev_fec.as_deref()
        } else {
            None
        };

        let packet = match (preferred_codec, prev_fec) {
            (AudioCodec::Pcm16, Some(prev)) => {
                let pcm_byte_len = interleaved.len() * 2;
                let pcm_with_fec_len = FEC_FRAMING_OVERHEAD_BYTES
                    .saturating_add(pcm_byte_len)
                    .saturating_add(prev.len());
                if fits_mtu(pcm_with_fec_len) {
                    let pcm = i16_to_s16le(interleaved);
                    let payload =
                        encode_fec_payload(&pcm, AudioCodec::ImaAdpcm, FEC_SEQ_DELTA_PREV, prev)?;
                    EncodedFecPacket {
                        codec: AudioCodec::Pcm16,
                        flags: FLAG_HAS_FEC,
                        payload: Bytes::from(payload),
                    }
                } else {
                    let adpcm_with_fec_len = FEC_FRAMING_OVERHEAD_BYTES
                        .saturating_add(current_adpcm.len())
                        .saturating_add(prev.len());
                    if fits_mtu(adpcm_with_fec_len) {
                        let payload = encode_fec_payload(
                            &current_adpcm,
                            AudioCodec::ImaAdpcm,
                            FEC_SEQ_DELTA_PREV,
                            prev,
                        )?;
                        EncodedFecPacket {
                            codec: AudioCodec::ImaAdpcm,
                            flags: FLAG_HAS_FEC,
                            payload: Bytes::from(payload),
                        }
                    } else if fits_mtu(pcm_byte_len) {
                        EncodedFecPacket {
                            codec: AudioCodec::Pcm16,
                            flags: 0,
                            payload: Bytes::from(i16_to_s16le(interleaved)),
                        }
                    } else if fits_mtu(current_adpcm.len()) {
                        EncodedFecPacket {
                            codec: AudioCodec::ImaAdpcm,
                            flags: 0,
                            payload: Bytes::from(current_adpcm.clone()),
                        }
                    } else {
                        return Err(CodecError::PayloadTooLarge {
                            len: current_adpcm.len(),
                            max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
                        });
                    }
                }
            }
            (AudioCodec::ImaAdpcm, Some(prev)) => {
                let adpcm_with_fec_len = FEC_FRAMING_OVERHEAD_BYTES
                    .saturating_add(current_adpcm.len())
                    .saturating_add(prev.len());
                if fits_mtu(adpcm_with_fec_len) {
                    let payload = encode_fec_payload(
                        &current_adpcm,
                        AudioCodec::ImaAdpcm,
                        FEC_SEQ_DELTA_PREV,
                        prev,
                    )?;
                    EncodedFecPacket {
                        codec: AudioCodec::ImaAdpcm,
                        flags: FLAG_HAS_FEC,
                        payload: Bytes::from(payload),
                    }
                } else if fits_mtu(current_adpcm.len()) {
                    EncodedFecPacket {
                        codec: AudioCodec::ImaAdpcm,
                        flags: 0,
                        payload: Bytes::from(current_adpcm.clone()),
                    }
                } else {
                    return Err(CodecError::PayloadTooLarge {
                        len: current_adpcm.len(),
                        max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
                    });
                }
            }
            (AudioCodec::Pcm16, None) => {
                let pcm_byte_len = interleaved.len() * 2;
                if fits_mtu(pcm_byte_len) {
                    EncodedFecPacket {
                        codec: AudioCodec::Pcm16,
                        flags: 0,
                        payload: Bytes::from(i16_to_s16le(interleaved)),
                    }
                } else if fits_mtu(current_adpcm.len()) {
                    EncodedFecPacket {
                        codec: AudioCodec::ImaAdpcm,
                        flags: 0,
                        payload: Bytes::from(current_adpcm.clone()),
                    }
                } else {
                    return Err(CodecError::PayloadTooLarge {
                        len: current_adpcm.len(),
                        max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
                    });
                }
            }
            (AudioCodec::ImaAdpcm, None) => {
                if !fits_mtu(current_adpcm.len()) {
                    return Err(CodecError::PayloadTooLarge {
                        len: current_adpcm.len(),
                        max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
                    });
                }
                EncodedFecPacket {
                    codec: AudioCodec::ImaAdpcm,
                    flags: 0,
                    payload: Bytes::from(current_adpcm.clone()),
                }
            }
        };

        self.prev_fec = Some(current_adpcm);
        self.prev_seq = Some(seq);
        Ok(packet)
    }

    /// Encode interleaved raw S16LE PCM bytes with optional piggyback FEC for `seq - 1`.
    pub fn encode_s16le(
        &mut self,
        seq: u32,
        preferred_codec: AudioCodec,
        pcm_bytes: &[u8],
    ) -> Result<EncodedFecPacket, CodecError> {
        let frame_bytes = self.channels * 2;
        if !pcm_bytes.len().is_multiple_of(frame_bytes) {
            return Err(CodecError::InvalidAdpcmPayload(format!(
                "PCM byte length {} is not a multiple of {frame_bytes} bytes/frame",
                pcm_bytes.len()
            )));
        }
        if !self.fec_enabled && preferred_codec == AudioCodec::Pcm16 {
            self.prev_fec = None;
            self.prev_seq = None;
            if !fits_mtu(pcm_bytes.len()) {
                return Err(CodecError::PayloadTooLarge {
                    len: pcm_bytes.len(),
                    max: MAX_AUDIO_PACKET_PAYLOAD_LEN,
                });
            }
            return Ok(EncodedFecPacket {
                codec: AudioCodec::Pcm16,
                flags: 0,
                payload: Bytes::copy_from_slice(pcm_bytes),
            });
        }
        let samples: Vec<i16> = pcm_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| i16::from_le_bytes(chunk))
            .collect();
        self.encode_i16(seq, preferred_codec, &samples)
    }
}

/// Integrated receiver combining `IOA2`/`IOA1` payload decoding, 1-packet piggyback FEC
/// recovery, PLC fallback on multi-packet bursts or corrupt trailers, and DTX handling.
#[derive(Clone, Debug)]
pub struct FecAudioReceiver {
    channels: usize,
    frame_samples: usize,
    max_conceal_frames: u32,
    plc: PacketLossConcealer,
    last_seq: Option<u32>,
    last_was_dtx_silence: bool,
    stats: FecReceiverStats,
}

impl FecAudioReceiver {
    /// Construct a new FEC-capable receiver using default max concealment of 8 frames per gap.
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
            stats: FecReceiverStats::default(),
        }
    }

    /// Override the maximum number of PLC frames synthesized for a single sequence gap.
    pub fn set_max_conceal_frames(&mut self, max_frames: u32) {
        self.max_conceal_frames = max_frames;
    }

    /// Reset sequence tracking, DTX state, PLC history, and telemetry counters.
    pub fn reset(&mut self) {
        self.plc.reset();
        self.last_seq = None;
        self.last_was_dtx_silence = false;
        self.stats = FecReceiverStats::default();
    }

    /// Return a snapshot of cumulative receiver telemetry counters.
    pub const fn stats(&self) -> FecReceiverStats {
        self.stats
    }

    fn conceal_frames(&mut self, missing: u32, out: &mut Vec<Vec<i16>>) -> u32 {
        let to_conceal = missing.min(self.max_conceal_frames);
        let mut concealed_count = 0u32;
        out.reserve(to_conceal as usize);
        for _ in 0..to_conceal {
            let mut concealed = vec![0i16; self.frame_samples * self.channels];
            self.plc.conceal_frame(&mut concealed);
            out.push(concealed);
            concealed_count = concealed_count.saturating_add(1);
            self.stats.plc_concealed_frames = self.stats.plc_concealed_frames.saturating_add(1);
        }
        concealed_count
    }

    /// Decode an `IOA2`/`IOA1` audio payload, recovering `seq - 1` from an in-band FEC
    /// trailer on packet loss and falling back cleanly to PLC when needed.
    pub fn decode_frame(
        &mut self,
        seq: u32,
        codec: AudioCodec,
        flags: u16,
        payload: &[u8],
    ) -> Result<FecDecodedChunk, CodecError> {
        let is_dtx_silence = (flags & FLAG_DTX_SILENCE) != 0;
        let has_fec = (flags & FLAG_HAS_FEC) != 0;

        if let Some(prev_seq) = self.last_seq {
            let diff = seq.wrapping_sub(prev_seq);
            if diff == 0 || diff >= 0x8000_0000 {
                self.stats.out_of_order_packets = self.stats.out_of_order_packets.saturating_add(1);
                return Ok(FecDecodedChunk {
                    recovered_or_concealed_frames: Vec::new(),
                    audio: None,
                    is_dtx_silence,
                    packets_lost: 0,
                    fec_recovered: 0,
                    plc_concealed: 0,
                    out_of_order: true,
                });
            }
        }

        if is_dtx_silence {
            self.stats.packets_received = self.stats.packets_received.saturating_add(1);
            self.last_seq = Some(seq);
            self.last_was_dtx_silence = true;
            self.plc.reset();
            return Ok(FecDecodedChunk {
                recovered_or_concealed_frames: Vec::new(),
                audio: None,
                is_dtx_silence: true,
                packets_lost: 0,
                fec_recovered: 0,
                plc_concealed: 0,
                out_of_order: false,
            });
        }

        let (primary_slice, trailer_opt) = if has_fec {
            if payload.len() < 2 {
                return Err(CodecError::InvalidFecPayload(format!(
                    "payload length {} shorter than 2-byte primary length prefix",
                    payload.len()
                )));
            }
            let primary_len = usize::from(u16::from_le_bytes([payload[0], payload[1]]));
            let trailer_start = 2usize.checked_add(primary_len).ok_or_else(|| {
                CodecError::InvalidFecPayload("primary length overflow".to_owned())
            })?;
            if trailer_start > payload.len() {
                return Err(CodecError::InvalidFecPayload(format!(
                    "primary length {primary_len} exceeds available {} bytes",
                    payload.len() - 2
                )));
            }
            (&payload[2..trailer_start], Some(&payload[trailer_start..]))
        } else {
            (payload, None)
        };

        let mut primary_pcm = decode_raw_payload(codec, primary_slice, self.channels)?;
        self.stats.packets_received = self.stats.packets_received.saturating_add(1);

        let mut packets_lost = 0u32;
        let mut fec_recovered = 0u32;
        let mut plc_concealed = 0u32;
        let mut recovered_or_concealed_frames = Vec::new();

        if let Some(prev_seq) = self.last_seq {
            let diff = seq.wrapping_sub(prev_seq);
            if !self.last_was_dtx_silence && diff > 1 {
                packets_lost = diff - 1;
                self.stats.packets_lost = self
                    .stats
                    .packets_lost
                    .saturating_add(u64::from(packets_lost));

                if let Some(trailer) = trailer_opt {
                    if let Some(mut recovered_pcm) = try_decode_fec_trailer(trailer, self.channels)
                    {
                        plc_concealed =
                            self.conceal_frames(diff - 2, &mut recovered_or_concealed_frames);
                        self.plc.feed_good_frame(&mut recovered_pcm);
                        recovered_or_concealed_frames.push(recovered_pcm);
                        fec_recovered = 1;
                        self.stats.fec_recovered_frames =
                            self.stats.fec_recovered_frames.saturating_add(1);
                    } else {
                        self.stats.fec_corrupt_trailers =
                            self.stats.fec_corrupt_trailers.saturating_add(1);
                        plc_concealed =
                            self.conceal_frames(packets_lost, &mut recovered_or_concealed_frames);
                    }
                } else {
                    plc_concealed =
                        self.conceal_frames(packets_lost, &mut recovered_or_concealed_frames);
                }
            }
        }

        self.plc.feed_good_frame(&mut primary_pcm);
        self.last_seq = Some(seq);
        self.last_was_dtx_silence = false;

        Ok(FecDecodedChunk {
            recovered_or_concealed_frames,
            audio: Some(primary_pcm),
            is_dtx_silence: false,
            packets_lost,
            fec_recovered,
            plc_concealed,
            out_of_order: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use crate::codec::{AudioPacket, IOA2_MAGIC};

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

    #[test]
    fn isolated_2_percent_loss_recovers_above_30db_with_zero_plc() {
        let frames = 500usize;
        let frame_samples = 240usize;
        let sample_rate_hz = 48_000u32;

        for (channels, freqs) in [(1usize, vec![440.0]), (2usize, vec![440.0, 880.0])] {
            let mut sender = FecAudioSender::new(channels, true);
            let mut receiver = FecAudioReceiver::new(sample_rate_hz, channels, frame_samples);
            let mut full_ref = Vec::with_capacity(frames * frame_samples * channels);
            let mut full_dec = Vec::with_capacity(frames * frame_samples * channels);
            let mut dropped_ref = Vec::new();
            let mut recovered_dec = Vec::new();
            let mut dropped_count = 0u64;

            for seq in 0..frames {
                let frame = synth_interleaved(
                    frame_samples,
                    sample_rate_hz,
                    channels,
                    &freqs,
                    0.5,
                    seq * frame_samples,
                );
                full_ref.extend_from_slice(&frame);
                let pkt = sender
                    .encode_i16(seq as u32, AudioCodec::Pcm16, &frame)
                    .unwrap();

                assert!(pkt.payload.len() <= MAX_AUDIO_PACKET_PAYLOAD_LEN);
                assert!(AUDIO_PACKET_HEADER_LEN + pkt.payload.len() <= FEC_MTU_MAX_BYTES);

                if seq > 0 {
                    assert_ne!(pkt.flags & FLAG_HAS_FEC, 0);
                    if channels == 2 {
                        assert_eq!(pkt.codec, AudioCodec::ImaAdpcm);
                    } else {
                        assert_eq!(pkt.codec, AudioCodec::Pcm16);
                    }
                }

                // Deterministic 2% isolated loss (10 dropped packets out of 500).
                if seq % 50 == 25 {
                    dropped_count += 1;
                    dropped_ref.extend_from_slice(&frame);
                    continue;
                }

                let chunk = receiver
                    .decode_frame(seq as u32, pkt.codec, pkt.flags, &pkt.payload)
                    .unwrap();
                for rec in chunk.recovered_or_concealed_frames {
                    recovered_dec.extend_from_slice(&rec);
                    full_dec.extend_from_slice(&rec);
                }
                if let Some(audio) = chunk.audio {
                    full_dec.extend_from_slice(&audio);
                }
            }

            let stats = receiver.stats();
            assert_eq!(dropped_count, 10);
            assert_eq!(stats.packets_lost, dropped_count);
            assert_eq!(stats.fec_recovered_frames, dropped_count);
            assert_eq!(stats.plc_concealed_frames, 0);
            assert_eq!(stats.fec_corrupt_trailers, 0);

            let stream_snr = snr_db(&full_ref, &full_dec);
            let recovered_snr = snr_db(&dropped_ref, &recovered_dec);
            println!(
                "fec_2pct_loss channels={channels} dropped={dropped_count} fec_recovered={} plc_concealed={} stream_snr_db={stream_snr:.2} recovered_frame_snr_db={recovered_snr:.2}",
                stats.fec_recovered_frames, stats.plc_concealed_frames
            );
            assert!(
                stream_snr > 30.0,
                "channels={channels}: expected stream SNR > 30 dB, got {stream_snr:.2} dB"
            );
            assert!(
                recovered_snr > 30.0,
                "channels={channels}: expected recovered-frame SNR > 30 dB, got {recovered_snr:.2} dB"
            );
        }
    }

    #[test]
    fn mtu_discipline_and_ioa2_packet_roundtrip() {
        let frame_samples = 240usize;
        let sample_rate_hz = 48_000u32;

        for (channels, preferred, expect_downgrade) in [
            (1usize, AudioCodec::Pcm16, false),
            (1usize, AudioCodec::ImaAdpcm, false),
            (2usize, AudioCodec::Pcm16, true),
            (2usize, AudioCodec::ImaAdpcm, false),
        ] {
            let mut sender = FecAudioSender::new(channels, true);
            for seq in 0..4u32 {
                let frame = synth_interleaved(
                    frame_samples,
                    sample_rate_hz,
                    channels,
                    &[440.0, 660.0],
                    0.4,
                    seq as usize * frame_samples,
                );
                let pkt = sender.encode_i16(seq, preferred, &frame).unwrap();
                assert!(pkt.payload.len() <= MAX_AUDIO_PACKET_PAYLOAD_LEN);
                assert!(AUDIO_PACKET_HEADER_LEN + pkt.payload.len() <= FEC_MTU_MAX_BYTES);

                if seq > 0 {
                    assert_ne!(pkt.flags & FLAG_HAS_FEC, 0);
                    let view = parse_fec_payload(&pkt.payload).unwrap();
                    assert_eq!(view.fec_codec, AudioCodec::ImaAdpcm);
                    assert_eq!(view.fec_seq_delta, FEC_SEQ_DELTA_PREV);
                    if expect_downgrade {
                        assert_eq!(pkt.codec, AudioCodec::ImaAdpcm);
                    } else {
                        assert_eq!(pkt.codec, preferred);
                    }
                }

                let wire = AudioPacket {
                    is_v2: true,
                    track_id: 7,
                    seq,
                    sample_rate_hz,
                    channels: channels as u8,
                    codec: pkt.codec,
                    flags: pkt.flags,
                    payload: pkt.payload.clone(),
                };
                if (pkt.flags & FLAG_HAS_FEC) != 0 {
                    assert!(wire.has_fec());
                    assert!(wire.encode_ioa1().is_err());
                }
                let encoded = wire.encode_ioa2().unwrap();
                assert_eq!(&encoded[0..4], &IOA2_MAGIC);
                assert!(encoded.len() <= FEC_MTU_MAX_BYTES);
                let decoded = AudioPacket::decode(&encoded).unwrap();
                assert_eq!(decoded, wire);
            }
        }
    }

    #[test]
    fn corrupt_and_truncated_fec_payloads_never_panic() {
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![0],
            vec![10, 0, 1, 2, 3],       // primary_len exceeds payload
            vec![2, 0, 1, 2],           // missing trailer
            vec![2, 0, 1, 2, 2],        // 1-byte trailer
            vec![2, 0, 1, 2, 99, 1, 5], // unknown fec_codec_id
            vec![2, 0, 1, 2, 2, 0, 5],  // fec_seq_delta == 0
            vec![2, 0, 1, 2, 2, 2, 5],  // fec_seq_delta == 2
            vec![2, 0, 1, 2, 2, 1],     // empty FEC bytes
        ];
        for bad in &cases {
            assert!(parse_fec_payload(bad).is_err(), "expected err for {bad:?}");
        }

        // Valid primary with truncated/corrupt FEC trailer must fall back to PLC.
        let mut sender = FecAudioSender::new(1, true);
        let f0 = synth_interleaved(240, 48_000, 1, &[440.0], 0.5, 0);
        let f1 = synth_interleaved(240, 48_000, 1, &[440.0], 0.5, 240);
        let f2 = synth_interleaved(240, 48_000, 1, &[440.0], 0.5, 480);
        let p0 = sender.encode_i16(0, AudioCodec::Pcm16, &f0).unwrap();
        let _p1 = sender.encode_i16(1, AudioCodec::Pcm16, &f1).unwrap();
        let p2 = sender.encode_i16(2, AudioCodec::Pcm16, &f2).unwrap();

        let primary_len = usize::from(u16::from_le_bytes([p2.payload[0], p2.payload[1]]));
        let valid_primary = &p2.payload[2..2 + primary_len];
        let mut bad_trailers: Vec<Vec<u8>> = vec![
            vec![],
            vec![2],
            vec![99, 1, 0xAA],
            vec![2, 0, 0xAA],
            vec![2, 2, 0xAA],
            vec![2, 1, 0x05, 0x00], // truncated ADPCM header
        ];
        // Valid-looking trailer truncated to half its length.
        let mut half = p2.payload[2 + primary_len..].to_vec();
        half.truncate(half.len() / 2);
        bad_trailers.push(half);

        for trailer in bad_trailers {
            let mut rx = FecAudioReceiver::new(48_000, 1, 240);
            rx.decode_frame(0, p0.codec, p0.flags, &p0.payload).unwrap();

            let mut crafted = Vec::with_capacity(2 + valid_primary.len() + trailer.len());
            crafted.extend_from_slice(&(valid_primary.len() as u16).to_le_bytes());
            crafted.extend_from_slice(valid_primary);
            crafted.extend_from_slice(&trailer);

            let chunk = rx
                .decode_frame(2, AudioCodec::Pcm16, FLAG_HAS_FEC, &crafted)
                .unwrap();
            assert_eq!(chunk.packets_lost, 1);
            assert_eq!(chunk.fec_recovered, 0);
            assert_eq!(chunk.plc_concealed, 1);
            assert_eq!(rx.stats().fec_corrupt_trailers, 1);
            assert_eq!(chunk.recovered_or_concealed_frames.len(), 1);
        }

        // Malformed primary length prefix returns Err cleanly without mutating receiver state.
        let mut rx = FecAudioReceiver::new(48_000, 1, 240);
        assert!(
            rx.decode_frame(0, AudioCodec::Pcm16, FLAG_HAS_FEC, &[])
                .is_err()
        );
        assert!(
            rx.decode_frame(0, AudioCodec::Pcm16, FLAG_HAS_FEC, &[0])
                .is_err()
        );
        assert!(
            rx.decode_frame(0, AudioCodec::Pcm16, FLAG_HAS_FEC, &[10, 0, 1, 2])
                .is_err()
        );
        assert_eq!(rx.stats().packets_received, 0);
    }

    #[test]
    fn burst_2_packet_loss_and_dtx_silence_transition() {
        let frame_samples = 240usize;
        let sample_rate_hz = 48_000u32;
        let mut sender = FecAudioSender::new(1, true);
        let mut receiver = FecAudioReceiver::new(sample_rate_hz, 1, frame_samples);

        let frames: Vec<Vec<i16>> = (0..6)
            .map(|i| synth_interleaved(frame_samples, sample_rate_hz, 1, &[440.0], 0.5, i * 240))
            .collect();

        let p0 = sender.encode_i16(0, AudioCodec::Pcm16, &frames[0]).unwrap();
        let _p1 = sender.encode_i16(1, AudioCodec::Pcm16, &frames[1]).unwrap();
        let _p2 = sender.encode_i16(2, AudioCodec::Pcm16, &frames[2]).unwrap();
        let p3 = sender.encode_i16(3, AudioCodec::Pcm16, &frames[3]).unwrap();

        receiver
            .decode_frame(0, p0.codec, p0.flags, &p0.payload)
            .unwrap();
        // Drop seq 1 and seq 2; seq 3 recovers seq 2 via FEC after concealing seq 1 with PLC.
        let c3 = receiver
            .decode_frame(3, p3.codec, p3.flags, &p3.payload)
            .unwrap();
        assert_eq!(c3.packets_lost, 2);
        assert_eq!(c3.plc_concealed, 1);
        assert_eq!(c3.fec_recovered, 1);
        assert_eq!(c3.recovered_or_concealed_frames.len(), 2);
        assert!(snr_db(&frames[2], &c3.recovered_or_concealed_frames[1]) > 30.0);

        // DTX silence must clear stale cached FEC on sender (even for contiguous seq 4)
        // and skip PLC on receiver wake-up across a sequence jump.
        sender.on_dtx_silence();
        let silence = receiver
            .decode_frame(4, AudioCodec::Pcm16, FLAG_DTX_SILENCE, &[])
            .unwrap();
        assert!(silence.is_dtx_silence);
        assert!(silence.audio.is_none());

        let p4 = sender
            .encode_s16le(4, AudioCodec::Pcm16, &i16_to_s16le(&frames[4]))
            .unwrap();
        assert_eq!(p4.flags & FLAG_HAS_FEC, 0);
        let c10 = receiver
            .decode_frame(10, p4.codec, p4.flags, &p4.payload)
            .unwrap();
        assert_eq!(c10.packets_lost, 0);
        assert_eq!(c10.fec_recovered, 0);
        assert_eq!(c10.plc_concealed, 0);
        assert_eq!(c10.audio.unwrap(), frames[4]);

        // Toggling FEC off disables piggybacking cleanly.
        sender.set_fec_enabled(false);
        assert!(!sender.fec_enabled());
        let p5 = sender
            .encode_s16le(5, AudioCodec::Pcm16, &i16_to_s16le(&frames[5]))
            .unwrap();
        assert_eq!(p5.flags, 0);
        assert_eq!(p5.codec, AudioCodec::Pcm16);
    }
}
