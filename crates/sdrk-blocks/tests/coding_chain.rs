//! The coding chain of DAB (seed 955): random bytes per logical frame -> `additive_scramble`
//! (the energy dispersal, a restart per payload) -> `convolutional_encode` (the DAB mother code,
//! k = 7, rate 1/4) -> `puncture` (EEP-3A, 96 kbit/s) -> `bit_interleave` (the DAB time
//! interleaving) -> AWGN at Eb/N0 2 to 6 dB -> `bit_deinterleave` -> `depuncture` -> `viterbi`
//! -> `additive_descramble` -> `packet::Assembler`: no bit error over 10^6 bits at 6 dB, and the
//! bit error rate of every Eb/N0 printed (`--nocapture`).
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::large_stack_frames,
    clippy::print_stdout,
    reason = "the curve of the bit error rate is printed for the record (`--nocapture`)"
)]

mod common;

use common::VecStorage;
use sdrk_blocks::{
    AdditiveDescrambleBlock, AdditiveScrambleBlock, AdditiveScrambleConfig, BitDeinterleaveBlock,
    BitInterleaveBlock, BitInterleaveConfig, Block, DepunctureBlock, Packet, ParamValue,
    PunctureBlock, PunctureConfig, ViterbiBlock, ViterbiConfig,
};
use sdrk_core::kernels::conv::{ConvCode, ConvolutionalEncode};
use sdrk_kernels::{Rate, Sdrk};
use sdrk_proto::packet::{Assembler, fragments};
use sdrk_proto::{PacketFlags, dab};
use sdrk_testkit::Pcg32;

const SEED: u64 = 955;
/// The decoded bits of a logical frame at 96 kbit/s (24 ms).
const FRAME_BITS: usize = 96 * 24;
const FRAME_BYTES: usize = FRAME_BITS / 8;
/// The capacity units of EEP-3A at 96 kbit/s (6 n, n = 96 / 8) and the coded bits of a frame.
const SIZE: u32 = 72;
const CODED_BITS: usize = SIZE as usize * 64;
/// The mother bits of a frame: (2304 + 6) 4.
const MOTHER_BITS: usize = (FRAME_BITS + 6) * 4;
/// The logical frames the time interleaving delays (max D = 15).
const DELAY_FRAMES: usize = 15;

fn rate() -> Rate {
    Rate::hz(CODED_BITS as u64 * 1000 / 24).unwrap()
}

fn puncture_config() -> PunctureConfig {
    let mut c = PunctureConfig::default();
    c.set("profile", ParamValue::Choice(2)).unwrap(); // dab_eep
    c.set("dab_protection", ParamValue::Choice(2)).unwrap(); // 3a
    c.set("dab_size", ParamValue::I64(i64::from(SIZE))).unwrap();
    c.validate().unwrap();
    c
}

fn interleave_config() -> BitInterleaveConfig {
    let mut c = BitInterleaveConfig::default();
    c.set("unit", ParamValue::I64((CODED_BITS / 16) as i64))
        .unwrap();
    c.validate().unwrap();
    c
}

/// Pushes `input` through `block` completely and returns the output.
fn stream<B: Block<In = f32, Out = f32>>(block: &mut B, input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len() * 4 + 64];
    let mut pos = 0;
    let mut produced = 0;
    loop {
        let p = block.process(&input[pos..], &mut out[produced..]).unwrap();
        pos += p.consumed;
        produced += p.produced;
        if p.consumed == 0 && p.produced == 0 {
            break;
        }
    }
    assert_eq!(pos, input.len());
    out.truncate(produced);
    out
}

/// Runs the chain over `frames` logical frames at `ebn0_db`; returns the bit errors and the
/// compared bits (the frames after the delay of the time interleaving).
fn chain(frames: usize, ebn0_db: f64, rng: &mut Pcg32) -> (u64, u64) {
    let code = ConvCode::new(dab::MOTHER_CODE_K, &dab::MOTHER_CODE_GENERATORS, 0).unwrap();
    let rate = rate();
    let scr_cfg = AdditiveScrambleConfig::default();
    let mut scramble = AdditiveScrambleBlock::new(&scr_cfg, rate, &mut VecStorage).unwrap();
    let mut descramble = AdditiveDescrambleBlock::new(&scr_cfg, rate, &mut VecStorage).unwrap();
    let pcfg = puncture_config();
    let mut puncture = PunctureBlock::new(&pcfg, rate, &mut VecStorage).unwrap();
    let mut depuncture = DepunctureBlock::new(&pcfg, rate, &mut VecStorage).unwrap();
    let icfg = interleave_config();
    let mut interleave = BitInterleaveBlock::new(&icfg, rate, &mut VecStorage).unwrap();
    let mut deinterleave = BitDeinterleaveBlock::new(&icfg, rate, &mut VecStorage).unwrap();
    let mut vcfg = ViterbiConfig::default();
    vcfg.set("code", ParamValue::Choice(2)).unwrap();
    vcfg.set("block_bits", ParamValue::I64(MOTHER_BITS as i64))
        .unwrap();
    let mut viterbi = ViterbiBlock::new(&vcfg, rate, &mut VecStorage).unwrap();
    let mut assembler = Assembler::new(vec![0u8; FRAME_BYTES]);
    // Rate 2304 / 4608: Eb/N0 = 1 / (2 R sigma^2) for the amplitude 1.
    let r = FRAME_BITS as f64 / CODED_BITS as f64;
    let sigma = (1.0 / (2.0 * r * 10f64.powf(ebn0_db / 10.0))).sqrt();
    let mut sent: Vec<Vec<u8>> = Vec::new();
    let (mut errors, mut compared) = (0u64, 0u64);
    for f in 0..frames {
        let payload: Vec<u8> = (0..FRAME_BYTES).map(|_| rng.next_u32() as u8).collect();
        sent.push(payload.clone());
        // Scramble the payload as its fragments.
        let mut scrambled = Vec::new();
        for p in fragments(f as u64, PacketFlags::NONE, &payload) {
            let p = p.unwrap();
            let mut out = [Packet::default(); 1];
            let pr = scramble.process(&[p], &mut out).unwrap();
            assert_eq!((pr.consumed, pr.produced), (1, 1));
            scrambled.extend_from_slice(out[0].data());
        }
        let mut bits: Vec<u8> = scrambled
            .iter()
            .flat_map(|b| (0..8).rev().map(move |k| (b >> k) & 1))
            .collect();
        bits.extend_from_slice(&[0; 6]);
        let mut coded = vec![0u8; MOTHER_BITS];
        Sdrk.convolutional_encode(&code, &bits, &mut coded).unwrap();
        let mother: Vec<f32> = coded
            .iter()
            .map(|&c| if c == 1 { 1.0 } else { -1.0 })
            .collect();
        let punctured = stream(&mut puncture, &mother);
        assert_eq!(punctured.len(), CODED_BITS);
        let tx = stream(&mut interleave, &punctured);
        let rx: Vec<f32> = tx
            .iter()
            .map(|&x| (f64::from(x) + sigma * rng.normal()) as f32)
            .collect();
        let deint = stream(&mut deinterleave, &rx);
        let soft = stream(&mut depuncture, &deint);
        assert_eq!(soft.len(), MOTHER_BITS);
        let mut packets = [Packet::default(); 4];
        let pr = viterbi.process(&soft, &mut packets).unwrap();
        assert_eq!((pr.consumed, pr.produced), (MOTHER_BITS, 2));
        let mut descrambled = [Packet::default(); 2];
        let pr = descramble.process(&packets[..2], &mut descrambled).unwrap();
        assert_eq!(pr.produced, 2);
        assert_eq!(descrambled[0].index, (f * MOTHER_BITS) as u64);
        let mut joined = None;
        for p in &descrambled {
            if let Some(j) = assembler.push(p) {
                joined = Some(j.data.to_vec());
            }
        }
        let got = joined.unwrap();
        if f >= DELAY_FRAMES {
            let want = &sent[f - DELAY_FRAMES];
            errors += want
                .iter()
                .zip(&got)
                .map(|(a, b)| u64::from((a ^ b).count_ones()))
                .sum::<u64>();
            compared += FRAME_BITS as u64;
        }
    }
    assert_eq!(assembler.dropped(), 0);
    (errors, compared)
}

#[test]
fn the_dab_coding_chain_has_no_error_at_6_db() {
    let mut rng = Pcg32::new(SEED, 0);
    // 10^6 bits: 435 frames after the delay of 15.
    let frames = 1_000_000usize.div_ceil(FRAME_BITS) + DELAY_FRAMES;
    let (errors, compared) = chain(frames, 6.0, &mut rng);
    assert!(compared >= 1_000_000);
    assert_eq!(errors, 0, "{errors} bit errors in {compared} bits at 6 dB");
}

#[test]
fn the_bit_error_rate_falls_with_eb_n0() {
    let mut rng = Pcg32::new(SEED, 1);
    let mut last = f64::INFINITY;
    for db in [2.0, 3.0, 4.0, 5.0, 6.0] {
        let (errors, compared) = chain(DELAY_FRAMES + 40, db, &mut rng);
        let ber = errors as f64 / compared as f64;
        println!("Eb/N0 {db} dB: {errors} bit errors in {compared} bits, BER {ber:.3e}");
        assert!(ber <= last, "the bit error rate rises at {db} dB");
        last = ber;
    }
    assert!(last < 1e-4, "BER {last} at 6 dB");
}
