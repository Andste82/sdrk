//! Fragments (seed 956): payloads of 1 to 1152 bytes go as packets of at most
//! `MAX_PACKET_BYTES` with the same index, every one but the last flagged `CONTINUED`, and
//! `packet::Assembler` joins them again; a lost fragment that ends a payload drops it and
//! counts it, and with an expected length so does a lost first or middle fragment; `CONTINUED`
//! keeps the bit of the earlier `pulses::CONTINUED` (bit 16), so the packets of `pulses` are
//! unchanged on the wire.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation
)]

use sdrk_proto::packet::{Assembler, fragments};
use sdrk_proto::pulses::{self, HEADER_BYTES, Header, MAX_PAIRS, Modulation, Pair};
use sdrk_proto::{MAX_PACKET_BYTES, Packet, PacketFlags};
use sdrk_testkit::rng::Pcg32;

const SEED: u64 = 956;

fn payload(rng: &mut Pcg32, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.next_u32() as u8).collect()
}

#[test]
fn payloads_of_1_to_1152_bytes_reassemble() {
    let mut rng = Pcg32::new(SEED, 0);
    let mut asm = Assembler::new(vec![0u8; 1152]);
    for len in 1..=1152usize {
        let data = payload(&mut rng, len);
        let flags = PacketFlags::CRC_OK | PacketFlags::CORRECTED;
        let parts: Vec<Packet> = fragments(len as u64, flags, &data)
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(parts.len(), len.div_ceil(MAX_PACKET_BYTES));
        assert_eq!(fragments(0, flags, &data).len(), parts.len());
        for (i, p) in parts.iter().enumerate() {
            let last = i + 1 == parts.len();
            assert_eq!(p.index, len as u64);
            assert_eq!(p.flags.contains(PacketFlags::CONTINUED), !last);
            assert!(p.flags.contains(flags));
            if !last {
                assert_eq!(p.len(), MAX_PACKET_BYTES);
            }
            let j = asm.push(p);
            assert_eq!(j.is_some(), last, "payload {len}, fragment {i}");
            if let Some(j) = j {
                assert_eq!((j.index, j.flags, j.data), (len as u64, flags, &data[..]));
            }
        }
        assert!(!asm.is_open());
    }
    assert_eq!(asm.dropped(), 0);
    // An empty payload is one packet without CONTINUED.
    let p: Vec<Packet> = fragments(3, PacketFlags::NONE, &[])
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!((p.len(), p[0].len(), p[0].flags), (1, 0, PacketFlags::NONE));
    // A storage smaller than the payload marks it TRUNCATED.
    let mut small = Assembler::new([0u8; 300]);
    let data = payload(&mut rng, 600);
    let mut joined = None;
    for p in fragments(1, PacketFlags::NONE, &data) {
        if let Some(j) = small.push(&p.unwrap()) {
            joined = Some((j.flags, j.data.to_vec()));
        }
    }
    let (flags, got) = joined.unwrap();
    assert_eq!(flags, PacketFlags::TRUNCATED);
    assert_eq!(got, &data[..300]);
}

#[test]
fn a_lost_fragment_drops_its_payload_and_is_counted() {
    let mut rng = Pcg32::new(SEED, 1);
    let mut asm = Assembler::new(vec![0u8; 1152]);
    let mut want_dropped = 0;
    for k in 0..200u64 {
        let len = 257 + rng.below(1152 - 257) as usize;
        let data = payload(&mut rng, len);
        let parts: Vec<Packet> = fragments(k, PacketFlags::NONE, &data)
            .collect::<Result<_, _>>()
            .unwrap();
        // Every third payload loses its last fragment: the next payload (another index) shows
        // the loss.
        let lose_last = k % 3 == 1;
        let mut joined = None;
        for (i, p) in parts.iter().enumerate() {
            if lose_last && i + 1 == parts.len() {
                want_dropped += 1;
                continue;
            }
            if let Some(j) = asm.push(p) {
                joined = Some(j.data.to_vec());
            }
        }
        if lose_last {
            assert!(joined.is_none());
            assert!(asm.is_open());
        } else {
            assert_eq!(joined.unwrap(), data, "payload {k}");
        }
    }
    // The payload open at the end is not counted until the next packet shows the loss.
    assert_eq!(asm.dropped(), want_dropped - u64::from(199 % 3 == 1));
    asm.reset();
    assert!(!asm.is_open());
}

#[test]
fn pulses_packets_are_unchanged_on_the_wire() {
    assert_eq!(PacketFlags::CONTINUED.bits(), 1 << 16);
    let mut rng = Pcg32::new(SEED, 2);
    let header = Header {
        modulation: Modulation::Ook,
        channel: 3,
        freq_offset_hz: -1200,
        level_db10: -300,
        noise_db10: -700,
        rate_hz: 250_000,
    };
    let pairs: Vec<Pair> = (0..(2 * MAX_PAIRS + 5))
        .map(|_| Pair {
            pulse: rng.below(5000),
            gap: rng.below(5000),
        })
        .collect();
    let parts: Vec<Packet> = pulses::packets(9, PacketFlags::NONE, &header, &pairs)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(parts.len(), 3);
    // Each packet is the encoding of its pairs with the header; CONTINUED is bit 16 of the
    // flags of every packet but the last.
    for (i, p) in parts.iter().enumerate() {
        let part = &pairs[i * MAX_PAIRS..((i + 1) * MAX_PAIRS).min(pairs.len())];
        let mut want = vec![0u8; pulses::payload_len(part.len())];
        let n = pulses::encode(&header, part, &mut want).unwrap();
        assert_eq!(p.data(), &want[..n]);
        assert_eq!(p.flags.bits() >> 16 & 1, u32::from(i + 1 < parts.len()));
    }
    let mut asm = Assembler::with_header(vec![0u8; pulses::payload_len(pairs.len())], HEADER_BYTES);
    let mut joined = None;
    for p in &parts {
        if let Some(j) = asm.push(p) {
            joined = Some(j.data.to_vec());
        }
    }
    let joined = joined.unwrap();
    let train = pulses::decode(&joined).unwrap();
    assert_eq!(train.len(), pairs.len());
    assert_eq!(train.header(), header);
}

/// Joined payloads as (index, data).
type Joins = Vec<(u64, Vec<u8>)>;

/// Sends three payloads of `len` bytes (indices 0, 1, 2) without the fragment `lost` of
/// payload 1; returns the joined payloads as (index, data), the payloads sent and the count of
/// the dropped ones.
fn join_with_loss(
    asm: &mut Assembler<Vec<u8>>,
    rng: &mut Pcg32,
    len: usize,
    lost: usize,
) -> (Joins, Vec<Vec<u8>>, u64) {
    let before = asm.dropped();
    let mut sent = Vec::new();
    let mut joined = Vec::new();
    for k in 0..3u64 {
        let data = payload(rng, len);
        for (i, p) in fragments(k, PacketFlags::NONE, &data).enumerate() {
            if k == 1 && i == lost {
                continue;
            }
            if let Some(j) = asm.push(&p.unwrap()) {
                joined.push((j.index, j.data.to_vec()));
            }
        }
        sent.push(data);
    }
    (joined, sent, asm.dropped() - before)
}

#[test]
fn a_lost_first_or_middle_fragment_gives_a_short_payload_without_an_expected_length() {
    let mut rng = Pcg32::new(SEED, 3);
    // 700 bytes: fragments of 256, 256 and 188 bytes.
    for lost in 0..2 {
        let mut asm = Assembler::new(vec![0u8; 1152]);
        assert_eq!(asm.expected_len(), None);
        let (joined, sent, dropped) = join_with_loss(&mut asm, &mut rng, 700, lost);
        assert_eq!(dropped, 0, "lost fragment {lost}");
        assert_eq!(joined.len(), 3);
        assert_eq!(joined[0], (0, sent[0].clone()));
        assert_eq!(joined[1].0, 1);
        assert_eq!(joined[1].1.len(), 700 - 256);
        let mut short = sent[1][..lost * 256].to_vec();
        short.extend_from_slice(&sent[1][(lost + 1) * 256..]);
        assert_eq!(joined[1].1, short);
        assert_eq!(joined[2], (2, sent[2].clone()));
    }
}

#[test]
fn a_lost_last_fragment_is_dropped_with_and_without_an_expected_length() {
    let mut rng = Pcg32::new(SEED, 4);
    for expected in [None, Some(700)] {
        let mut asm = Assembler::new(vec![0u8; 1152]);
        asm.set_expected_len(expected);
        let (joined, sent, dropped) = join_with_loss(&mut asm, &mut rng, 700, 2);
        assert_eq!(dropped, 1, "expected {expected:?}");
        assert_eq!(joined, vec![(0, sent[0].clone()), (2, sent[2].clone())]);
    }
}

#[test]
fn an_expected_length_drops_a_join_with_a_lost_first_or_middle_fragment() {
    let mut rng = Pcg32::new(SEED, 5);
    for lost in 0..2 {
        let mut asm = Assembler::new(vec![0u8; 1152]);
        asm.set_expected_len(Some(700));
        assert_eq!(asm.expected_len(), Some(700));
        let (joined, sent, dropped) = join_with_loss(&mut asm, &mut rng, 700, lost);
        assert_eq!(dropped, 1, "lost fragment {lost}");
        assert_eq!(joined, vec![(0, sent[0].clone()), (2, sent[2].clone())]);
        assert!(!asm.is_open());
    }
}

#[test]
fn an_expected_length_delivers_payloads_of_exactly_that_length() {
    let mut rng = Pcg32::new(SEED, 6);
    let mut asm = Assembler::new(vec![0u8; 1152]);
    for len in [1usize, 255, 256, 257, 512, 513, 1152] {
        asm.set_expected_len(Some(len));
        for other in [len + 1, len, len - 1] {
            let data = payload(&mut rng, other);
            let mut joined = None;
            for p in fragments(len as u64, PacketFlags::CRC_OK, &data) {
                if let Some(j) = asm.push(&p.unwrap()) {
                    joined = Some((j.flags, j.data.to_vec()));
                }
            }
            assert_eq!(
                joined.is_some(),
                other == len,
                "expected {len}, joined {other}"
            );
            if let Some((flags, got)) = joined {
                assert_eq!((flags, got), (PacketFlags::CRC_OK, data));
            }
        }
    }
    // Two wrong lengths per expected length.
    assert_eq!(asm.dropped(), 14);
    // The length counts the bytes beyond the storage: a payload of the expected length is
    // returned truncated, one of another length is dropped.
    let mut small = Assembler::new(vec![0u8; 300]);
    small.set_expected_len(Some(600));
    for (len, joined) in [(600, true), (599, false)] {
        let data = payload(&mut rng, len);
        let mut got = None;
        for p in fragments(7, PacketFlags::NONE, &data) {
            if let Some(j) = small.push(&p.unwrap()) {
                got = Some((j.flags, j.data.to_vec()));
            }
        }
        assert_eq!(got.is_some(), joined, "length {len}");
        if let Some((flags, got)) = got {
            assert_eq!((flags, got), (PacketFlags::TRUNCATED, data[..300].to_vec()));
        }
    }
    assert_eq!(small.dropped(), 1);
    // With a header the length counts the header once.
    let mut asm = Assembler::with_header(vec![0u8; 64], 2);
    asm.set_expected_len(Some(5));
    assert!(
        asm.push(&Packet::new(3, PacketFlags::CONTINUED, &[9, 9, 1, 2]).unwrap())
            .is_none()
    );
    let j = asm.push(&Packet::new(3, PacketFlags::NONE, &[9, 9, 3]).unwrap());
    assert_eq!(j.map(|j| j.data.to_vec()), Some(vec![9, 9, 1, 2, 3]));
}

#[test]
fn the_expected_length_changes_at_run_time() {
    let mut rng = Pcg32::new(SEED, 7);
    let mut asm = Assembler::new(vec![0u8; 1152]);
    let push_all = |asm: &mut Assembler<Vec<u8>>, index: u64, data: &[u8]| {
        let mut joined = None;
        for p in fragments(index, PacketFlags::NONE, data) {
            if let Some(j) = asm.push(&p.unwrap()) {
                joined = Some(j.data.len());
            }
        }
        joined
    };
    asm.set_expected_len(Some(432));
    assert_eq!(push_all(&mut asm, 0, &payload(&mut rng, 432)), Some(432));
    assert_eq!(push_all(&mut asm, 1, &payload(&mut rng, 864)), None);
    // The frame size changes: the new length holds from the next payload that ends.
    asm.set_expected_len(Some(864));
    assert_eq!(push_all(&mut asm, 2, &payload(&mut rng, 864)), Some(864));
    assert_eq!(push_all(&mut asm, 3, &payload(&mut rng, 432)), None);
    // A change while a payload is open applies to it.
    let data = payload(&mut rng, 432);
    let parts: Vec<Packet> = fragments(4, PacketFlags::NONE, &data)
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(asm.push(&parts[0]).is_none());
    asm.set_expected_len(Some(432));
    assert_eq!(asm.push(&parts[1]).map(|j| j.data.len()), Some(432));
    // Back to payloads of any length.
    asm.set_expected_len(None);
    assert_eq!(push_all(&mut asm, 5, &payload(&mut rng, 100)), Some(100));
    assert_eq!(asm.dropped(), 2);
}
