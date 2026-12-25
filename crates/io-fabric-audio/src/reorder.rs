//! Zero-allocation fixed-size sequence reorder buffer for unreliable audio datagrams.
//!
//! Pre-allocates [`REORDER_SLOTS`] packet buffers on the heap once at construction time so
//! steady-state receive and drain paths perform zero heap allocations, keep [`ReorderBuffer`]'s
//! stack footprint small, and use O(1) power-of-two slot indexing.

use std::fmt;

use crate::codec::{AudioCodec, FLAG_DTX_SILENCE, MAX_AUDIO_PACKET_PAYLOAD_LEN};

/// Default hold window before declaring a missing sequence number lost (milliseconds).
pub const DEFAULT_REORDER_HOLD_MS: u64 = 25;

/// Fixed power-of-two number of reorder slots.
///
/// Indexed in O(1) via `(seq as usize) & (REORDER_SLOTS - 1)`.
pub const REORDER_SLOTS: usize = 16;

const SLOT_MASK: usize = REORDER_SLOTS - 1;
const REORDER_SLOTS_U32: u32 = REORDER_SLOTS as u32;
const HALF_SEQ_SPACE: u32 = 0x8000_0000;
const RELEASED_MASK_BITS: u32 = 64;

const _: () = assert!(REORDER_SLOTS.is_power_of_two() && REORDER_SLOTS >= 2);
const _: () = assert!(REORDER_SLOTS <= u32::MAX as usize);

/// Cumulative reorder buffer outcome counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReorderStats {
    /// Packets emitted without being strictly behind `max_seq_seen` on arrival.
    pub in_order: u64,
    /// Out-of-order packets rescued before gap expiry (strictly behind `max_seq_seen` on arrival).
    pub reordered_recovered: u64,
    /// Packets dropped because they arrived after their sequence slot was declared lost
    /// (or more than 64 packets behind the current expected sequence).
    pub late_dropped: u64,
    /// Duplicate packets dropped while buffered or within the 64-packet released history.
    pub duplicates_dropped: u64,
    /// Missing sequence numbers declared lost due to hold-window expiry or window overflow.
    pub gaps_declared: u64,
}

/// Ordered audio packet yielded by [`ReorderBuffer::push_and_drain`] or
/// [`ReorderBuffer::flush_expired`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderedPacket<'a> {
    /// Wrapping 32-bit wire sequence number.
    pub seq: u32,
    /// Wire audio codec identifier.
    pub codec: AudioCodec,
    /// Full wire header flags (including `FLAG_DTX_SILENCE` and `FLAG_HAS_FEC`).
    pub flags: u16,
    /// Whether the packet carried the DTX silence keepalive flag.
    pub is_dtx_silence: bool,
    /// Borrowed payload bytes (caller slice on in-order fast path, pre-allocated slot otherwise).
    pub payload: &'a [u8],
    /// Number of missing sequence numbers declared lost immediately before this packet.
    pub skipped_before: u32,
}

#[derive(Clone, Copy)]
struct IncomingPacket<'a> {
    seq: u32,
    codec: AudioCodec,
    flags: u16,
    is_dtx_silence: bool,
    payload: &'a [u8],
    was_reordered: bool,
}

#[derive(Clone)]
struct ReorderSlot {
    occupied: bool,
    seq: u32,
    codec: AudioCodec,
    flags: u16,
    is_dtx_silence: bool,
    arrived_ms: u64,
    was_reordered: bool,
    payload_len: usize,
    payload: [u8; MAX_AUDIO_PACKET_PAYLOAD_LEN],
}

impl ReorderSlot {
    const EMPTY: Self = Self {
        occupied: false,
        seq: 0,
        codec: AudioCodec::Pcm16,
        flags: 0,
        is_dtx_silence: false,
        arrived_ms: 0,
        was_reordered: false,
        payload_len: 0,
        payload: [0; MAX_AUDIO_PACKET_PAYLOAD_LEN],
    };

    fn clear(&mut self) {
        self.occupied = false;
        self.seq = 0;
        self.codec = AudioCodec::Pcm16;
        self.flags = 0;
        self.is_dtx_silence = false;
        self.arrived_ms = 0;
        self.was_reordered = false;
        self.payload_len = 0;
    }
}

/// Fixed-size, zero-allocation-per-packet reorder buffer for wrapping `u32` audio sequences.
pub struct ReorderBuffer {
    slots: Box<[ReorderSlot]>,
    max_hold_ms: u64,
    next_expected: Option<u32>,
    max_seq_seen: Option<u32>,
    /// Bit `k` (`0..64`) is `1` iff `next_expected.wrapping_sub(1 + k)` was emitted.
    /// Bits cleared to `0` represent declared gaps (or pre-start positions).
    released_mask: u64,
    buffered_count: usize,
    gap_since_ms: Option<u64>,
    stats: ReorderStats,
}

impl fmt::Debug for ReorderBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReorderBuffer")
            .field("max_hold_ms", &self.max_hold_ms)
            .field("next_expected", &self.next_expected)
            .field("max_seq_seen", &self.max_seq_seen)
            .field("buffered_count", &self.buffered_count)
            .field("gap_since_ms", &self.gap_since_ms)
            .field(
                "released_mask",
                &format_args!("{:#018x}", self.released_mask),
            )
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl Default for ReorderBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_REORDER_HOLD_MS)
    }
}

impl ReorderBuffer {
    /// Allocate a reorder buffer with [`REORDER_SLOTS`] pre-allocated packet slots.
    pub fn new(max_hold_ms: u64) -> Self {
        let slots = vec![ReorderSlot::EMPTY; REORDER_SLOTS].into_boxed_slice();
        Self {
            slots,
            max_hold_ms,
            next_expected: None,
            max_seq_seen: None,
            released_mask: 0,
            buffered_count: 0,
            gap_since_ms: None,
            stats: ReorderStats::default(),
        }
    }

    /// Return the configured maximum gap hold window in milliseconds.
    pub const fn max_hold_ms(&self) -> u64 {
        self.max_hold_ms
    }

    /// Update the maximum gap hold window in milliseconds.
    pub const fn set_max_hold_ms(&mut self, max_hold_ms: u64) {
        self.max_hold_ms = max_hold_ms;
    }

    /// Return the number of future packets currently held in reorder slots.
    pub const fn buffered_count(&self) -> usize {
        self.buffered_count
    }

    /// Return a snapshot of cumulative reorder buffer counters.
    pub const fn stats(&self) -> ReorderStats {
        self.stats
    }

    /// Clear all buffered packets, sequence tracking state, and counters while keeping
    /// `max_hold_ms` unchanged.
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.clear();
        }
        self.next_expected = None;
        self.max_seq_seen = None;
        self.released_mask = 0;
        self.buffered_count = 0;
        self.gap_since_ms = None;
        self.stats = ReorderStats::default();
    }

    /// Ingest an arriving audio packet and emit any ready packets in sequence order.
    ///
    /// Packets with `payload.len() > MAX_AUDIO_PACKET_PAYLOAD_LEN` are dropped silently before
    /// updating sequence state. In-order packets are passed directly to `on_packet` from the
    /// caller's `payload` slice without copying. Expired gaps are also flushed at the end of the
    /// call.
    pub fn push_and_drain<F>(
        &mut self,
        seq: u32,
        codec: AudioCodec,
        is_dtx_silence: bool,
        payload: &[u8],
        now_ms: u64,
        on_packet: F,
    ) where
        F: FnMut(OrderedPacket<'_>),
    {
        let flags = if is_dtx_silence { FLAG_DTX_SILENCE } else { 0 };
        self.push_and_drain_with_flags(seq, codec, flags, payload, now_ms, on_packet);
    }

    /// Ingest an arriving audio packet carrying full wire header `flags` (such as
    /// `FLAG_DTX_SILENCE` and `FLAG_HAS_FEC`) and emit ready packets in sequence order.
    pub fn push_and_drain_with_flags<F>(
        &mut self,
        seq: u32,
        codec: AudioCodec,
        flags: u16,
        payload: &[u8],
        now_ms: u64,
        mut on_packet: F,
    ) where
        F: FnMut(OrderedPacket<'_>),
    {
        if payload.len() > MAX_AUDIO_PACKET_PAYLOAD_LEN {
            return;
        }
        let is_dtx_silence = (flags & FLAG_DTX_SILENCE) != 0;

        let Some(mut expected) = self.next_expected else {
            self.next_expected = Some(seq.wrapping_add(1));
            self.max_seq_seen = Some(seq);
            self.released_mask = 1;
            self.stats.in_order += 1;
            on_packet(OrderedPacket {
                seq,
                codec,
                flags,
                is_dtx_silence,
                payload,
                skipped_before: 0,
            });
            return;
        };

        let ahead = seq.wrapping_sub(expected);

        if ahead >= HALF_SEQ_SPACE {
            let behind = expected.wrapping_sub(seq);
            let is_duplicate = (1..=RELEASED_MASK_BITS).contains(&behind)
                && ((self.released_mask >> (behind - 1)) & 1) == 1;
            if is_duplicate {
                self.stats.duplicates_dropped += 1;
            } else {
                self.stats.late_dropped += 1;
            }
            self.flush_expired(now_ms, &mut on_packet);
            return;
        }

        let was_reordered = self.is_strictly_behind_max(seq);
        let pkt = IncomingPacket {
            seq,
            codec,
            flags,
            is_dtx_silence,
            payload,
            was_reordered,
        };

        if ahead == 0 {
            self.emit_direct(pkt, 0, &mut on_packet);
            expected = seq.wrapping_add(1);
            self.drain_contiguous(&mut expected, &mut on_packet);
            self.refresh_gap_since();
            self.flush_expired(now_ms, &mut on_packet);
            return;
        }

        if ahead < REORDER_SLOTS_U32 {
            let idx = slot_index(seq);
            if self.slots[idx].occupied && self.slots[idx].seq == seq {
                self.stats.duplicates_dropped += 1;
                self.flush_expired(now_ms, &mut on_packet);
                return;
            }
            self.store_slot(idx, pkt, now_ms);
            self.gap_since_ms = Some(self.gap_since_ms.map_or(now_ms, |t| t.min(now_ms)));
            self.flush_expired(now_ms, &mut on_packet);
            return;
        }

        // Window overflow: seq is at least REORDER_SLOTS ahead of expected.
        while seq.wrapping_sub(expected) >= REORDER_SLOTS_U32 {
            if let Some((min_ahead, idx)) = self.find_earliest_slot(expected) {
                self.declare_gaps(&mut expected, min_ahead);
                self.emit_slot(idx, min_ahead, &mut on_packet);
                expected = expected.wrapping_add(1);
                self.drain_contiguous(&mut expected, &mut on_packet);
            } else {
                let skipped = seq.wrapping_sub(expected);
                self.declare_gaps(&mut expected, skipped);
                self.emit_direct(pkt, skipped, &mut on_packet);
                self.gap_since_ms = None;
                return;
            }
        }

        if seq == expected {
            self.emit_direct(pkt, 0, &mut on_packet);
            expected = seq.wrapping_add(1);
            self.drain_contiguous(&mut expected, &mut on_packet);
            self.refresh_gap_since();
            self.flush_expired(now_ms, &mut on_packet);
            return;
        }

        let idx = slot_index(seq);
        if self.slots[idx].occupied && self.slots[idx].seq == seq {
            self.stats.duplicates_dropped += 1;
            self.refresh_gap_since();
            self.flush_expired(now_ms, &mut on_packet);
            return;
        }
        self.store_slot(idx, pkt, now_ms);
        self.refresh_gap_since();
        self.flush_expired(now_ms, &mut on_packet);
    }

    /// Release any buffered packets whose oldest pending gap has reached `max_hold_ms`.
    pub fn flush_expired<F>(&mut self, now_ms: u64, mut on_packet: F)
    where
        F: FnMut(OrderedPacket<'_>),
    {
        while self.buffered_count > 0
            && self
                .gap_since_ms
                .is_some_and(|since| now_ms.saturating_sub(since) >= self.max_hold_ms)
        {
            let Some(mut expected) = self.next_expected else {
                break;
            };
            let Some((min_ahead, idx)) = self.find_earliest_slot(expected) else {
                self.gap_since_ms = None;
                break;
            };

            self.declare_gaps(&mut expected, min_ahead);
            self.emit_slot(idx, min_ahead, &mut on_packet);
            expected = expected.wrapping_add(1);
            self.drain_contiguous(&mut expected, &mut on_packet);
            self.refresh_gap_since();
        }
    }

    fn is_strictly_behind_max(&self, seq: u32) -> bool {
        self.max_seq_seen.is_some_and(|max_seq| {
            let delta = max_seq.wrapping_sub(seq);
            delta != 0 && delta < HALF_SEQ_SPACE
        })
    }

    fn update_max_seq_seen(&mut self, seq: u32) {
        let should_update = self.max_seq_seen.is_none_or(|max_seq| {
            let delta = seq.wrapping_sub(max_seq);
            delta != 0 && delta < HALF_SEQ_SPACE
        });
        if should_update {
            self.max_seq_seen = Some(seq);
        }
    }

    fn declare_gaps(&mut self, expected: &mut u32, count: u32) {
        self.stats.gaps_declared += u64::from(count);
        self.released_mask = shift_left_zero_fill(self.released_mask, count);
        *expected = expected.wrapping_add(count);
        self.next_expected = Some(*expected);
    }

    fn emit_direct<F>(&mut self, pkt: IncomingPacket<'_>, skipped_before: u32, on_packet: &mut F)
    where
        F: FnMut(OrderedPacket<'_>),
    {
        self.update_max_seq_seen(pkt.seq);
        self.released_mask = (self.released_mask << 1) | 1;
        self.next_expected = Some(pkt.seq.wrapping_add(1));
        if pkt.was_reordered {
            self.stats.reordered_recovered += 1;
        } else {
            self.stats.in_order += 1;
        }
        on_packet(OrderedPacket {
            seq: pkt.seq,
            codec: pkt.codec,
            flags: pkt.flags,
            is_dtx_silence: pkt.is_dtx_silence,
            payload: pkt.payload,
            skipped_before,
        });
    }

    fn store_slot(&mut self, idx: usize, pkt: IncomingPacket<'_>, arrived_ms: u64) {
        self.update_max_seq_seen(pkt.seq);
        let slot = &mut self.slots[idx];
        debug_assert!(!slot.occupied);
        slot.occupied = true;
        slot.seq = pkt.seq;
        slot.codec = pkt.codec;
        slot.flags = pkt.flags;
        slot.is_dtx_silence = pkt.is_dtx_silence;
        slot.arrived_ms = arrived_ms;
        slot.was_reordered = pkt.was_reordered;
        slot.payload_len = pkt.payload.len();
        slot.payload[..pkt.payload.len()].copy_from_slice(pkt.payload);
        self.buffered_count += 1;
    }

    fn emit_slot<F>(&mut self, idx: usize, skipped_before: u32, on_packet: &mut F)
    where
        F: FnMut(OrderedPacket<'_>),
    {
        let (seq, codec, flags, is_dtx_silence, was_reordered, payload_len) = {
            let slot = &mut self.slots[idx];
            slot.occupied = false;
            (
                slot.seq,
                slot.codec,
                slot.flags,
                slot.is_dtx_silence,
                slot.was_reordered,
                slot.payload_len,
            )
        };
        self.buffered_count -= 1;
        self.released_mask = (self.released_mask << 1) | 1;
        self.next_expected = Some(seq.wrapping_add(1));
        if was_reordered {
            self.stats.reordered_recovered += 1;
        } else {
            self.stats.in_order += 1;
        }
        on_packet(OrderedPacket {
            seq,
            codec,
            flags,
            is_dtx_silence,
            payload: &self.slots[idx].payload[..payload_len],
            skipped_before,
        });
    }

    fn drain_contiguous<F>(&mut self, expected: &mut u32, on_packet: &mut F)
    where
        F: FnMut(OrderedPacket<'_>),
    {
        while self.buffered_count > 0 {
            let idx = slot_index(*expected);
            if !self.slots[idx].occupied || self.slots[idx].seq != *expected {
                break;
            }
            self.emit_slot(idx, 0, on_packet);
            *expected = expected.wrapping_add(1);
        }
    }

    fn find_earliest_slot(&self, expected: u32) -> Option<(u32, usize)> {
        let mut best: Option<(u32, usize)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if !slot.occupied {
                continue;
            }
            let ahead = slot.seq.wrapping_sub(expected);
            if ahead != 0 && ahead < HALF_SEQ_SPACE && best.is_none_or(|(b, _)| ahead < b) {
                best = Some((ahead, idx));
            }
        }
        best
    }

    fn refresh_gap_since(&mut self) {
        if self.buffered_count == 0 {
            self.gap_since_ms = None;
        } else {
            self.gap_since_ms = self
                .slots
                .iter()
                .filter(|slot| slot.occupied)
                .map(|slot| slot.arrived_ms)
                .min();
        }
    }
}

const fn slot_index(seq: u32) -> usize {
    (seq as usize) & SLOT_MASK
}

const fn shift_left_zero_fill(mask: u64, steps: u32) -> u64 {
    if steps >= RELEASED_MASK_BITS {
        0
    } else {
        mask << steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct OwnedPacket {
        seq: u32,
        codec: AudioCodec,
        is_dtx_silence: bool,
        payload: Vec<u8>,
        skipped_before: u32,
    }

    fn push_collect(
        buf: &mut ReorderBuffer,
        seq: u32,
        payload: &[u8],
        now_ms: u64,
    ) -> Vec<OwnedPacket> {
        let mut out = Vec::new();
        buf.push_and_drain(seq, AudioCodec::ImaAdpcm, false, payload, now_ms, |pkt| {
            out.push(OwnedPacket {
                seq: pkt.seq,
                codec: pkt.codec,
                is_dtx_silence: pkt.is_dtx_silence,
                payload: pkt.payload.to_vec(),
                skipped_before: pkt.skipped_before,
            });
        });
        out
    }

    #[test]
    fn adjacent_swap_recovers_with_zero_drops() {
        let mut buf = ReorderBuffer::default();
        let mut emitted = Vec::new();

        for (seq, t) in [(1, 0), (3, 5), (2, 10), (4, 15)] {
            emitted.extend(push_collect(&mut buf, seq, &[seq as u8], t));
        }

        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![1, 2, 3, 4]);
        assert!(emitted.iter().all(|p| p.skipped_before == 0));
        assert_eq!(buf.buffered_count(), 0);
        assert_eq!(
            buf.stats(),
            ReorderStats {
                in_order: 3,
                reordered_recovered: 1,
                late_dropped: 0,
                duplicates_dropped: 0,
                gaps_declared: 0,
            }
        );
    }

    #[test]
    fn multi_packet_15ms_jitter_burst_recovers_all() {
        let mut buf = ReorderBuffer::new(DEFAULT_REORDER_HOLD_MS);
        let mut emitted = Vec::new();

        // 5-packet burst arriving over 15 ms (well inside the 25 ms hold window).
        let arrivals: &[(u32, u64)] = &[
            (10, 0),
            (14, 5),
            (12, 8),
            (15, 11),
            (13, 14),
            (11, 15),
            (16, 20),
        ];

        for &(seq, t) in arrivals {
            let payload = vec![seq as u8, (seq.wrapping_mul(7)) as u8, 0xAB];
            emitted.extend(push_collect(&mut buf, seq, &payload, t));
        }

        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![10, 11, 12, 13, 14, 15, 16]);
        for pkt in &emitted {
            assert_eq!(
                pkt.payload,
                vec![pkt.seq as u8, (pkt.seq.wrapping_mul(7)) as u8, 0xAB]
            );
            assert_eq!(pkt.skipped_before, 0);
        }
        assert_eq!(buf.buffered_count(), 0);
        let stats = buf.stats();
        assert_eq!(stats.late_dropped, 0);
        assert_eq!(stats.duplicates_dropped, 0);
        assert_eq!(stats.gaps_declared, 0);
        assert!(stats.reordered_recovered > 0);
        assert_eq!(stats.in_order + stats.reordered_recovered, 7);
    }

    #[test]
    fn duplicate_suppression_in_window_and_after_release() {
        let mut buf = ReorderBuffer::default();
        let mut emitted = Vec::new();

        emitted.extend(push_collect(&mut buf, 1, b"p1", 0));
        // Duplicate of already-released packet 1.
        emitted.extend(push_collect(&mut buf, 1, b"p1-dup", 2));
        // Buffer future packet 3, then send duplicate of 3 while still buffered.
        emitted.extend(push_collect(&mut buf, 3, b"p3", 5));
        emitted.extend(push_collect(&mut buf, 3, b"p3-dup", 7));
        // Release 2 and buffered 3.
        emitted.extend(push_collect(&mut buf, 2, b"p2", 10));
        // Duplicate of both 2 and 3 after release.
        emitted.extend(push_collect(&mut buf, 2, b"p2-dup", 12));
        emitted.extend(push_collect(&mut buf, 3, b"p3-dup2", 14));

        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![1, 2, 3]);
        assert_eq!(emitted[0].payload, b"p1");
        assert_eq!(emitted[1].payload, b"p2");
        assert_eq!(emitted[2].payload, b"p3");

        let stats = buf.stats();
        assert_eq!(stats.duplicates_dropped, 4);
        assert_eq!(stats.late_dropped, 0);
        assert_eq!(stats.gaps_declared, 0);
    }

    #[test]
    fn sequence_wraparound_u32_max_to_zero() {
        let mut buf = ReorderBuffer::default();
        let mut emitted = Vec::new();

        let arrivals = [
            (u32::MAX - 2, 0),
            (u32::MAX - 1, 5),
            (0, 10),
            (u32::MAX, 15),
            (1, 20),
            (2, 25),
        ];

        for (seq, t) in arrivals {
            emitted.extend(push_collect(&mut buf, seq, &seq.to_le_bytes(), t));
        }

        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![u32::MAX - 2, u32::MAX - 1, u32::MAX, 0, 1, 2]);
        for pkt in &emitted {
            assert_eq!(pkt.payload, pkt.seq.to_le_bytes());
            assert_eq!(pkt.skipped_before, 0);
        }

        let stats = buf.stats();
        assert_eq!(stats.late_dropped, 0);
        assert_eq!(stats.duplicates_dropped, 0);
        assert_eq!(stats.gaps_declared, 0);
        assert_eq!(stats.reordered_recovered, 1);
        assert_eq!(stats.in_order, 5);
    }

    #[test]
    fn genuine_lost_packet_releases_after_max_hold_ms_and_marks_late_arrival() {
        let mut buf = ReorderBuffer::new(25);
        let mut emitted = Vec::new();

        emitted.extend(push_collect(&mut buf, 1, b"p1", 0));
        // Packet 2 is lost; 3 and 4 arrive and are held.
        emitted.extend(push_collect(&mut buf, 3, b"p3", 5));
        emitted.extend(push_collect(&mut buf, 4, b"p4", 10));
        assert_eq!(buf.buffered_count(), 2);

        // Before max_hold_ms (25 ms from arrival of 3 at t=5 -> deadline is t=30).
        let mut early = Vec::new();
        buf.flush_expired(29, |pkt| early.push(pkt.seq));
        assert_eq!(early, Vec::<u32>::new());
        assert_eq!(buf.buffered_count(), 2);

        // Exactly at deadline t=30, release 3 (skipped_before=1) and 4 (skipped_before=0).
        buf.flush_expired(30, |pkt| {
            emitted.push(OwnedPacket {
                seq: pkt.seq,
                codec: pkt.codec,
                is_dtx_silence: pkt.is_dtx_silence,
                payload: pkt.payload.to_vec(),
                skipped_before: pkt.skipped_before,
            });
        });

        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![1, 3, 4]);
        assert_eq!(emitted[1].skipped_before, 1);
        assert_eq!(emitted[2].skipped_before, 0);
        assert_eq!(buf.buffered_count(), 0);
        assert_eq!(
            buf.stats(),
            ReorderStats {
                in_order: 3,
                reordered_recovered: 0,
                late_dropped: 0,
                duplicates_dropped: 0,
                gaps_declared: 1,
            }
        );

        // Late arrival of missing packet 2 must count as late_dropped, not duplicates_dropped.
        let late = push_collect(&mut buf, 2, b"p2-late", 35);
        assert_eq!(late, Vec::new());
        assert_eq!(buf.stats().late_dropped, 1);
        assert_eq!(buf.stats().duplicates_dropped, 0);

        // Already-delivered packet 1 must still count as duplicates_dropped.
        let dup = push_collect(&mut buf, 1, b"p1-dup", 36);
        assert_eq!(dup, Vec::new());
        assert_eq!(buf.stats().duplicates_dropped, 1);
        assert_eq!(buf.stats().late_dropped, 1);
    }

    #[test]
    fn large_sequence_jump_overflows_window_cleanly() {
        let mut buf = ReorderBuffer::new(25);
        let mut emitted = Vec::new();

        emitted.extend(push_collect(&mut buf, 0, b"p0", 0));
        // Gap at 1, buffer 2 and 4.
        emitted.extend(push_collect(&mut buf, 2, b"p2", 2));
        emitted.extend(push_collect(&mut buf, 4, b"p4", 4));
        assert_eq!(buf.buffered_count(), 2);

        // Jump far beyond REORDER_SLOTS (16).
        emitted.extend(push_collect(&mut buf, 40, b"p40", 6));

        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![0, 2, 4, 40]);
        assert_eq!(emitted[0].skipped_before, 0);
        assert_eq!(emitted[1].skipped_before, 1); // skipped 1
        assert_eq!(emitted[2].skipped_before, 1); // skipped 3
        assert_eq!(emitted[3].skipped_before, 35); // skipped 5..=39
        assert_eq!(buf.buffered_count(), 0);
        assert_eq!(buf.stats().gaps_declared, 37);

        // Following in-order packet works normally.
        let next = push_collect(&mut buf, 41, b"p41", 8);
        assert_eq!(next.len(), 1);
        assert_eq!(next[0].seq, 41);
        assert_eq!(next[0].skipped_before, 0);
    }

    #[test]
    fn oversized_payload_is_ignored_without_advancing_state() {
        let mut buf = ReorderBuffer::default();
        let oversized = vec![0xFF; MAX_AUDIO_PACKET_PAYLOAD_LEN + 1];

        let dropped = push_collect(&mut buf, 0, &oversized, 0);
        assert_eq!(dropped, Vec::new());
        assert_eq!(buf.stats(), ReorderStats::default());

        let ok = push_collect(&mut buf, 0, b"ok", 5);
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].seq, 0);

        let dropped_in_order = push_collect(&mut buf, 1, &oversized, 10);
        assert_eq!(dropped_in_order, Vec::new());
        let recovered = push_collect(&mut buf, 1, b"ok1", 12);
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].seq, 1);
    }

    #[test]
    fn multiple_independent_gaps_keep_full_hold_window() {
        let mut buf = ReorderBuffer::new(25);
        let mut emitted = Vec::new();

        emitted.extend(push_collect(&mut buf, 1, b"p1", 0));
        // Gap 1 at seq 2 (3 arrived at t=5).
        emitted.extend(push_collect(&mut buf, 3, b"p3", 5));
        // Gap 2 at seq 4 (5 arrived at t=20).
        emitted.extend(push_collect(&mut buf, 5, b"p5", 20));

        // At t=30, only gap 1 (since t=5) has expired; seq 5 (since t=20) still has 15 ms left.
        emitted.extend(push_collect(&mut buf, 6, b"p6", 30));
        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![1, 3]);
        assert_eq!(buf.buffered_count(), 2);

        // At t=44, gap 2 has not expired yet.
        let mut none = Vec::new();
        buf.flush_expired(44, |pkt| none.push(pkt.seq));
        assert_eq!(none, Vec::<u32>::new());

        // At t=45, gap 2 expires and emits 5 then contiguous 6.
        buf.flush_expired(45, |pkt| {
            emitted.push(OwnedPacket {
                seq: pkt.seq,
                codec: pkt.codec,
                is_dtx_silence: pkt.is_dtx_silence,
                payload: pkt.payload.to_vec(),
                skipped_before: pkt.skipped_before,
            });
        });
        let seqs: Vec<u32> = emitted.iter().map(|p| p.seq).collect();
        assert_eq!(seqs, vec![1, 3, 5, 6]);
        assert_eq!(emitted[2].skipped_before, 1);
        assert_eq!(emitted[3].skipped_before, 0);
        assert_eq!(buf.buffered_count(), 0);
        assert_eq!(buf.stats().gaps_declared, 2);
    }

    #[test]
    fn reset_and_debug_and_small_stack_footprint() {
        let mut buf = ReorderBuffer::new(40);
        let _ = push_collect(&mut buf, 1, b"hello", 0);
        let _ = push_collect(&mut buf, 3, b"secret-payload", 5);

        let dbg = format!("{buf:?}");
        assert!(dbg.contains("ReorderBuffer"));
        assert!(!dbg.contains("secret-payload"));
        assert!(std::mem::size_of::<ReorderBuffer>() < 128);

        buf.reset();
        assert_eq!(buf.max_hold_ms(), 40);
        assert_eq!(buf.buffered_count(), 0);
        assert_eq!(buf.stats(), ReorderStats::default());
        buf.set_max_hold_ms(15);
        assert_eq!(buf.max_hold_ms(), 15);
    }
}
