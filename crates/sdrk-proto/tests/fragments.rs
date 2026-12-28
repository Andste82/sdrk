//! Fragments (seed 956): payloads of 1 to 1152 bytes go as packets of at most
//! `MAX_PACKET_BYTES` with the same index, every one but the last flagged `CONTINUED`, and
//! `packet::Assembler` joins them again; a lost fragment that ends a payload drops it and
//! counts it; `CONTINUED` keeps the bit of the earlier `pulses::CONTINUED` (bit 16), so the
//! packets of `pulses` are unchanged on the wire.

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
