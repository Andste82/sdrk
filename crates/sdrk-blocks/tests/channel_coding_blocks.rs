//! The channel-coding blocks of #367: `puncture`, `depuncture`, `bit_interleave`,
//! `bit_deinterleave`, `viterbi`, `additive_scramble` and `additive_descramble`.
//!
//! - profiles (seed 953): for every DAB profile (the FIC, every EEP profile at every size, the 64
//!   UEP entries) and every DVB-T rate `depuncture(puncture(v))` keeps the kept values and erases
//!   the rest; the code rate equals the table value; the coded bits of a DAB sub-channel per
//!   logical frame are its size in capacity units times 64;
//! - interleaver (seed 954): `bit_deinterleave(bit_interleave(x))` is `x` delayed by
//!   `max D · unit` rows for the delay lines (and one block of each for the block rules); the
//!   first outputs are erasures with `filled` false; a reset in the middle restarts the fill;
//! - runtime change (seed 956): a profile change and a `unit` change at a block boundary: after
//!   the fill the new configuration is exact and nothing of the old one leaks;
//! - block-size invariance (seed 957, R076): every kind in 20 chunk plans equals the whole run;
//! - the descriptions, exact storage, `Send` and `Sync`.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::large_stack_frames,
    clippy::many_single_char_names,
    clippy::assert_is_empty,
    clippy::too_many_lines,
    clippy::items_after_statements
)]

mod common;

use common::VecStorage;
use common::{check_block, check_exact_storage, rate, twenty_plans};
use sdrk_blocks::{
    AdditiveDescrambleBlock, AdditiveDescrambleRealBlock, AdditiveScrambleBlock,
    AdditiveScrambleConfig, AdditiveScrambleRealBlock, ArenaStorage, BitDeinterleaveBlock,
    BitInterleaveBlock, BitInterleaveConfig, Block, DepunctureBlock, Packet, ParamValue,
    PunctureBlock, PunctureConfig, ViterbiBlock, ViterbiCode, ViterbiConfig, all_descriptions,
};
use sdrk_core::kernels::conv::{ConvCode, ConvolutionalEncode};
use sdrk_kernels::Sdrk;
use sdrk_proto::dab::{self, EepProfile};
use sdrk_proto::fec::PatternPuncture;
use sdrk_proto::{PacketFlags, dvb, tetra};
use sdrk_testkit::Pcg32;

const SEED_PROFILES: u64 = 953;
const SEED_INTERLEAVER: u64 = 954;
const SEED_RUNTIME: u64 = 956;
const SEED_INVARIANCE: u64 = 957;

/// `n` soft bits of random sign and magnitude 0.25 to 2.75 in steps of 1/32 (exact in the `i8`
/// store at scale 32), never 0.
fn soft(rng: &mut Pcg32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            let m = (8 + rng.below(81)) as f32 / 32.0;
            if rng.below(2) == 1 { m } else { -m }
        })
        .collect()
}

/// Pushes `input` through `block` completely (output room 4 times the input).
fn stream<B: Block<In = f32, Out = f32>>(block: &mut B, input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len() * 4 + 64];
    let (mut pos, mut produced) = (0, 0);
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

/// The configuration of the profile `p`, which a protocol chooses in its own module.
fn with(p: &PatternPuncture) -> PunctureConfig {
    let mut c = PunctureConfig::default();
    c.set_profile(p).unwrap();
    c
}

/// Every DAB and DVB profile as a configuration: (name, config, the table's mother and coded
/// bits per block).
fn profiles() -> Vec<(String, PunctureConfig, usize, usize)> {
    let mut v = Vec::new();
    v.push(("fic".to_string(), with(&dab::fic().unwrap()), 3096, 2304));
    for profile in EepProfile::ALL {
        let per = profile.units_per_n();
        for n in 1..=dab::CAPACITY_UNITS_MAX / per {
            let c = with(&dab::eep(profile, per * n).unwrap());
            let kbps = (profile.kbps_per_n() * n) as usize;
            v.push((
                format!("eep {profile:?} size {}", per * n),
                c,
                4 * (24 * kbps + 6),
                (per * n) as usize * 64,
            ));
        }
    }
    for (index, e) in dab::UEP.iter().enumerate() {
        let c = with(&dab::uep(index).unwrap());
        let kbps = usize::from(e.kbps);
        v.push((
            format!("uep {index}"),
            c,
            4 * (24 * kbps + 6),
            usize::from(e.size) * 64,
        ));
    }
    for rate in dvb::CodeRate::ALL {
        let c = with(&dvb::puncture(rate).unwrap());
        let (bits, sent) = rate.ratio();
        v.push((format!("dvb {rate:?}"), c, 2 * bits as usize, sent as usize));
    }
    v
}

#[test]
fn every_profile_keeps_the_kept_values_and_has_the_table_rate() {
    let mut rng = Pcg32::new(SEED_PROFILES, 0);
    let r = rate(48_000);
    let list = profiles();
    assert_eq!(
        list.len(),
        1 + 72 + 108 + 144 + 216 + 32 + 41 + 48 + 57 + 64 + 5
    );
    for (name, cfg, mother, coded) in list {
        cfg.validate().unwrap();
        let p = cfg.profile().unwrap();
        // The parameters hold the profile of the protocol exactly.
        assert_eq!(with(&p), cfg, "{name}");
        assert_eq!((p.mother_len(), p.coded_len()), (mother, coded), "{name}");
        // Two blocks, so that the second starts where the first ends.
        let v = soft(&mut rng, 2 * mother);
        let mut pu = PunctureBlock::new(&cfg, r, &mut VecStorage).unwrap();
        let sent = stream(&mut pu, &v);
        assert_eq!(sent.len(), 2 * coded, "{name}: coded length");
        let mut de = DepunctureBlock::new(&cfg, r, &mut VecStorage).unwrap();
        let back = stream(&mut de, &sent);
        assert_eq!(back.len(), 2 * mother, "{name}: mother length");
        let mut keep = vec![0u8; mother];
        p.depuncture(&vec![1u8; coded], &mut keep).unwrap();
        for (i, (&b, &x)) in back.iter().zip(&v).enumerate() {
            let kept = keep[i % mother] == 1;
            let want = if kept { x } else { 0.0 };
            assert_eq!(b.to_bits(), want.to_bits(), "{name}: mother bit {i}");
        }
    }
}

fn delay_lines(branches: i64, linear: bool, m: i64, unit: i64, group: i64) -> BitInterleaveConfig {
    let mut c = BitInterleaveConfig::default();
    c.set("branches", ParamValue::I64(branches)).unwrap();
    c.set("delays", ParamValue::Choice(u16::from(!linear)))
        .unwrap();
    c.set("m", ParamValue::I64(m)).unwrap();
    c.set("unit", ParamValue::I64(unit)).unwrap();
    c.set("group", ParamValue::I64(group)).unwrap();
    c.validate().unwrap();
    c
}

/// The interleaver configurations of the tests: DAB at two units, Forney, a small linear one
/// with groups, the multiplicative and the row-column rule; both stores.
fn interleavers() -> Vec<(String, BitInterleaveConfig)> {
    let mut v = vec![
        ("dab unit 24".to_string(), delay_lines(16, false, 1, 24, 1)),
        ("dab unit 3".to_string(), delay_lines(16, false, 1, 3, 1)),
        ("forney".to_string(), delay_lines(12, true, 17, 1, 8)),
        (
            "linear 3 m 2 group 2".to_string(),
            delay_lines(3, true, 2, 2, 2),
        ),
    ];
    let mut mult = BitInterleaveConfig::default();
    mult.set("rule", ParamValue::Choice(0)).unwrap();
    mult.validate().unwrap();
    v.push(("multiplicative".to_string(), mult));
    let mut rc = BitInterleaveConfig::default();
    rc.set("rule", ParamValue::Choice(1)).unwrap();
    rc.set("rows", ParamValue::I64(6)).unwrap();
    rc.set("cols", ParamValue::I64(10)).unwrap();
    rc.validate().unwrap();
    v.push(("row_column".to_string(), rc));
    let mut all = Vec::new();
    for (name, c) in v {
        for store in [0u16, 1] {
            let mut c = c;
            c.set("store", ParamValue::Choice(store)).unwrap();
            all.push((format!("{name} store {store}"), c));
        }
    }
    all
}

#[test]
fn deinterleave_of_interleave_is_the_input_delayed() {
    let mut rng = Pcg32::new(SEED_INTERLEAVER, 0);
    let r = rate(48_000);
    for (name, cfg) in interleavers() {
        let delay = cfg.delay(false) + cfg.delay(true);
        let x = soft(&mut rng, 3 * delay + 1000);
        let mut il = BitInterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
        let mut de = BitDeinterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
        assert_eq!(il.reading(0), Some(("filled", 0.0)), "{name}");
        let y = stream(&mut il, &x);
        let z = stream(&mut de, &y);
        assert!(il.filled() && de.filled(), "{name}");
        assert!(
            z[..delay].iter().all(|&v| v == 0.0),
            "{name}: erasures first"
        );
        assert_eq!(&z[delay..], &x[..x.len() - delay], "{name}: delayed input");
        // The delay of the delay lines is max D · unit rows of branches · group values.
        if cfg.delay(false) == 0 {
            let lines = cfg.lines().unwrap();
            assert_eq!(
                delay,
                lines.max() as usize * cfg.unit * cfg.branches * cfg.group,
                "{name}"
            );
        }
        // filled is false until the lines are full.
        let mut de2 = BitDeinterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
        let own = cfg.delay(true);
        if own > 1 {
            stream(&mut de2, &y[..own - 1]);
            assert!(!de2.filled(), "{name}: filled too early");
            assert_eq!(de2.reading(0), Some(("filled", 0.0)));
        }
        // A reset in the middle restarts the fill: the output is again erasures, then the input
        // after the reset.
        let cut = delay + 37;
        let mut il = BitInterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
        let mut de = BitDeinterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
        stream(&mut de, &stream(&mut il, &x[..cut]));
        il.reset();
        de.reset();
        assert!(!de.filled() || delay == 0, "{name}: reset");
        let rest = &x[cut..];
        let z = stream(&mut de, &stream(&mut il, rest));
        assert!(
            z[..delay].iter().all(|&v| v == 0.0),
            "{name}: erasures after the reset"
        );
        assert_eq!(
            &z[delay..],
            &rest[..rest.len() - delay],
            "{name}: after the reset"
        );
    }
}

#[test]
fn a_profile_change_takes_the_next_block_and_nothing_old_leaks() {
    let mut rng = Pcg32::new(SEED_RUNTIME, 0);
    let r = rate(48_000);
    // EEP 3-A at 96 kbit/s to 64 kbit/s: 69 to 45 blocks of 128 mother bits in the first
    // segment, the repeat of its pattern of 32 bits 276 to 180.
    let a = with(&dab::eep(EepProfile::A3, 72).unwrap());
    let b = with(&dab::eep(EepProfile::A3, 48).unwrap());
    assert_eq!((a.repeat[0], b.repeat[0]), (276, 180));
    let (pa, pb) = (a.profile().unwrap(), b.profile().unwrap());
    let mut pu = PunctureBlock::new(&a, r, &mut VecStorage).unwrap();
    let mut de = DepunctureBlock::new(&a, r, &mut VecStorage).unwrap();
    // The first block with the old profile; the change arrives in the middle of the second
    // block and takes the third.
    let v1 = soft(&mut rng, 2 * pa.mother_len());
    let mut sent = stream(&mut pu, &v1[..pa.mother_len() + 100]);
    let mut back = stream(&mut de, &sent);
    // The parameter on one side, the whole profile on the other.
    pu.set_param("repeat", ParamValue::I64(180)).unwrap();
    de.set_profile(&pb).unwrap();
    assert_eq!(pu.param("repeat").unwrap(), ParamValue::I64(180));
    assert_eq!(de.config(), b);
    let s = stream(&mut pu, &v1[pa.mother_len() + 100..]);
    back.extend(stream(&mut de, &s));
    sent.extend(s);
    assert_eq!(sent.len(), 2 * pa.coded_len());
    let v2 = soft(&mut rng, 2 * pb.mother_len());
    let s = stream(&mut pu, &v2);
    assert_eq!(s.len(), 2 * pb.coded_len(), "the new profile");
    back.extend(stream(&mut de, &s));
    let mut keep_a = vec![0u8; pa.mother_len()];
    pa.depuncture(&vec![1u8; pa.coded_len()], &mut keep_a)
        .unwrap();
    let mut keep_b = vec![0u8; pb.mother_len()];
    pb.depuncture(&vec![1u8; pb.coded_len()], &mut keep_b)
        .unwrap();
    let mut want: Vec<f32> = v1
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            if keep_a[i % keep_a.len()] == 1 {
                x
            } else {
                0.0
            }
        })
        .collect();
    want.extend(v2.iter().enumerate().map(|(i, &x)| {
        if keep_b[i % keep_b.len()] == 1 {
            x
        } else {
            0.0
        }
    }));
    assert_eq!(back, want);

    // unit: at a block (logical frame) boundary both sides change; after the new fill the
    // output is the input after the change, before it erasures only.
    let mut cfg = delay_lines(16, false, 1, 24, 1);
    cfg.set("max_unit", ParamValue::I64(48)).unwrap();
    for store in [0u16, 1] {
        cfg.set("store", ParamValue::Choice(store)).unwrap();
        let mut il = BitInterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
        let mut de = BitDeinterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
        let x = soft(&mut rng, 20 * 384);
        stream(&mut de, &stream(&mut il, &x));
        assert!(de.filled());
        il.set_param("unit", ParamValue::I64(48)).unwrap();
        de.set_param("unit", ParamValue::I64(48)).unwrap();
        assert!(!de.filled(), "a unit change restarts the fill");
        assert!(
            de.set_param("unit", ParamValue::I64(49)).is_err(),
            "above max_unit"
        );
        let x2 = soft(&mut rng, 20 * 768);
        let z = stream(&mut de, &stream(&mut il, &x2));
        let delay = 15 * 768;
        assert!(
            z[..delay].iter().all(|&v| v == 0.0),
            "store {store}: old values leak"
        );
        assert_eq!(&z[delay..], &x2[..x2.len() - delay], "store {store}");
    }
}

/// Runs `block` (packets out) over `input` in the chunk sizes of `plan` (whole when `None`),
/// with an output room of `room` packets; returns the packets.
fn run_packets<B: Block<In = f32, Out = sdrk_blocks::Packets>>(
    block: &mut B,
    input: &[f32],
    plan: Option<sdrk_testkit::ChunkPlan>,
    room: usize,
) -> Vec<Packet> {
    let mut out = Vec::new();
    let mut slots = vec![Packet::default(); room];
    let mut sizes = plan.map(|p| p.sizes());
    let mut pos = 0;
    while pos < input.len() {
        let n = sizes
            .as_mut()
            .map_or(input.len(), |s| s.next().unwrap())
            .min(input.len() - pos);
        let mut chunk = &input[pos..pos + n];
        loop {
            let p = block.process(chunk, &mut slots).unwrap();
            out.extend_from_slice(&slots[..p.produced]);
            chunk = &chunk[p.consumed..];
            if p.consumed == 0 && p.produced == 0 {
                break;
            }
            if chunk.is_empty() && p.produced < slots.len() {
                break;
            }
        }
        assert!(chunk.is_empty());
        pos += n;
    }
    out
}

/// The soft bits of `blocks` blocks of the DAB code with `bits` decoded bits each, with noise.
fn coded_blocks(rng: &mut Pcg32, code: &ConvCode, bits: usize, blocks: usize) -> Vec<f32> {
    let mut soft = Vec::new();
    for _ in 0..blocks {
        let mut b: Vec<u8> = (0..bits).map(|_| rng.below(2) as u8).collect();
        b.extend_from_slice(&[0; 6]);
        let mut c = vec![0u8; b.len() * code.outputs()];
        Sdrk.convolutional_encode(code, &b, &mut c).unwrap();
        soft.extend(c.iter().map(|&x| {
            let s = if x == 1 { 1.0 } else { -1.0 };
            s + 0.6 * (rng.normal() as f32)
        }));
    }
    soft
}

#[test]
fn every_kind_in_twenty_chunk_plans_equals_the_whole_run() {
    let mut rng = Pcg32::new(SEED_INVARIANCE, 0);
    let r = rate(48_000);
    // puncture and depuncture: EEP-3A at 32 kbit/s, a UEP entry with padding, DVB-T 3/4 in mode
    // stream, the index rule.
    let mut cfgs = Vec::new();
    cfgs.push(with(&dab::eep(EepProfile::A3, 24).unwrap()));
    cfgs.push(with(&dab::uep(4).unwrap()));
    let mut c = with(&dvb::puncture(dvb::CodeRate::R3_4).unwrap());
    c.set("mode", ParamValue::Choice(1)).unwrap();
    cfgs.push(c);
    let mut c = PunctureConfig::default();
    c.set("rule", ParamValue::Choice(0)).unwrap();
    c.set("index_block", ParamValue::I64(432)).unwrap();
    cfgs.push(c);
    for cfg in cfgs {
        cfg.validate().unwrap();
        let x = soft(&mut rng, 5000);
        let want = stream(
            &mut PunctureBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &x,
        );
        check_block(
            &want,
            &x,
            SEED_INVARIANCE,
            || PunctureBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            "puncture",
        );
        let y = soft(&mut rng, 3000);
        let want = stream(
            &mut DepunctureBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &y,
        );
        check_block(
            &want,
            &y,
            SEED_INVARIANCE,
            || DepunctureBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            "depuncture",
        );
    }
    for (name, cfg) in interleavers() {
        let x = soft(&mut rng, 4000);
        let want = stream(
            &mut BitInterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &x,
        );
        check_block(
            &want,
            &x,
            SEED_INVARIANCE,
            || BitInterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &format!("bit_interleave {name}"),
        );
        let want = stream(
            &mut BitDeinterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &x,
        );
        check_block(
            &want,
            &x,
            SEED_INVARIANCE,
            || BitDeinterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &format!("bit_deinterleave {name}"),
        );
    }
    for restart in [0u16, 1] {
        let mut cfg = AdditiveScrambleConfig::default();
        cfg.set("restart", ParamValue::Choice(restart)).unwrap();
        cfg.set("block_bits", ParamValue::I64(777)).unwrap();
        let x = soft(&mut rng, 5000);
        let want = stream(
            &mut AdditiveScrambleRealBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &x,
        );
        check_block(
            &want,
            &x,
            SEED_INVARIANCE,
            || AdditiveScrambleRealBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            "additive_scramble",
        );
        let back = stream(
            &mut AdditiveDescrambleRealBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &want,
        );
        assert_eq!(back, x, "the descrambler undoes the scrambler");
        check_block(
            &back,
            &want,
            SEED_INVARIANCE,
            || AdditiveDescrambleRealBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            "additive_descramble",
        );
    }
    // viterbi: blocks of 300 decoded bits (38 bytes) and of 2304 (two fragments).
    let code = ConvCode::new(dab::MOTHER_CODE_K, &dab::MOTHER_CODE_GENERATORS, 0).unwrap();
    for bits in [300usize, 2304] {
        let mut cfg = ViterbiConfig::default();
        cfg.set("code", ParamValue::Choice(2)).unwrap();
        cfg.set("block_bits", ParamValue::I64(((bits + 6) * 4) as i64))
            .unwrap();
        let x = coded_blocks(&mut rng, &code, bits, 3);
        let want = run_packets(
            &mut ViterbiBlock::new(&cfg, r, &mut VecStorage).unwrap(),
            &x,
            None,
            16,
        );
        assert_eq!(want.len(), 3 * bits.div_ceil(8).div_ceil(256));
        for (i, plan) in twenty_plans(SEED_INVARIANCE).into_iter().enumerate() {
            let mut v = ViterbiBlock::new(&cfg, r, &mut VecStorage).unwrap();
            let got = run_packets(&mut v, &x, Some(plan), 1 + i % 3);
            assert_eq!(got.len(), want.len(), "viterbi {bits}: plan {i}");
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(
                    (a.index, a.flags, a.data()),
                    (b.index, b.flags, b.data()),
                    "viterbi {bits}: plan {i}"
                );
            }
        }
    }
}

#[test]
fn the_viterbi_codes_are_the_mother_codes_the_protocols_choose() {
    // The kind names its codes by constraint length and rate; TETRA and DAB choose them
    // by their generators in their own modules.
    assert_eq!(
        ViterbiCode::K5R4.code().unwrap(),
        ConvCode::new(tetra::MOTHER_CODE_K, &tetra::MOTHER_CODE_GENERATORS, 0).unwrap()
    );
    assert_eq!(
        ViterbiCode::K7R4.code().unwrap(),
        ConvCode::new(dab::MOTHER_CODE_K, &dab::MOTHER_CODE_GENERATORS, 0).unwrap()
    );
    assert_eq!(ViterbiCode::K7R2.code().unwrap(), ConvCode::K7_R2);
    // The register of the default is the energy dispersal of DAB.
    let mut cfg = AdditiveScrambleConfig::default();
    let default = cfg;
    cfg.set_register(&dab::energy_dispersal().unwrap());
    assert_eq!(cfg, default);
    cfg.set_register(&dvb::energy_dispersal().unwrap());
    assert_eq!((cfg.degree, cfg.taps, cfg.seed), (15, 0xC000, 0b1010_1001));
}

#[test]
fn viterbi_decodes_flags_corrections_and_reads_the_margin() {
    let r = rate(48_000);
    let code = ConvCode::new(dab::MOTHER_CODE_K, &dab::MOTHER_CODE_GENERATORS, 0).unwrap();
    let mut rng = Pcg32::new(SEED_INVARIANCE, 1);
    let bits: Vec<u8> = (0..2304).map(|_| rng.below(2) as u8).collect();
    let mut b = bits.clone();
    b.extend_from_slice(&[0; 6]);
    let mut c = vec![0u8; b.len() * 4];
    Sdrk.convolutional_encode(&code, &b, &mut c).unwrap();
    let clean: Vec<f32> = c.iter().map(|&x| if x == 1 { 1.0 } else { -1.0 }).collect();
    let mut cfg = ViterbiConfig::default();
    cfg.set("code", ParamValue::Choice(2)).unwrap();
    cfg.set("block_bits", ParamValue::I64(clean.len() as i64))
        .unwrap();
    let mut v = ViterbiBlock::new(&cfg, r, &mut VecStorage).unwrap();
    let mut out = [Packet::default(); 4];
    let p = v.process(&clean, &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (clean.len(), 2));
    assert_eq!(out[0].flags, PacketFlags::CONTINUED);
    assert_eq!(out[1].flags, PacketFlags::NONE);
    assert_eq!((out[0].len(), out[1].len()), (256, 32));
    let mut bytes = out[0].data().to_vec();
    bytes.extend_from_slice(out[1].data());
    let want: Vec<u8> = bits
        .chunks(8)
        .map(|c| c.iter().fold(0u8, |a, &b| a << 1 | b))
        .collect();
    assert_eq!(bytes, want);
    let margin = v.reading(0).unwrap();
    assert_eq!(margin.0, "margin");
    assert!(margin.1 > 0.0);
    // Two flipped soft bits and an erasure: still decoded, CORRECTED set.
    let mut bad = clean.clone();
    bad[100] = -bad[100];
    bad[5000] = -bad[5000];
    bad[7000] = 0.0;
    let p = v.process(&bad, &mut out).unwrap();
    assert_eq!(p.produced, 2);
    assert_eq!(
        out[0].flags,
        PacketFlags::CONTINUED | PacketFlags::CORRECTED
    );
    assert_eq!(out[1].flags, PacketFlags::CORRECTED);
    assert_eq!(out[0].index, clean.len() as u64);
    let mut again = out[0].data().to_vec();
    again.extend_from_slice(out[1].data());
    assert_eq!(again, want);
    assert!(v.reading(0).unwrap().1 > 0.0);
    // block_bits at run time takes the next block; above max_block_bits it is refused.
    assert!(v.set_param("block_bits", ParamValue::I64(9244)).is_err());
    v.set_param("block_bits", ParamValue::I64(4 * 106)).unwrap();
    assert!(v.check_param("scale", &ParamValue::F64(2.5)).is_err());
    v.set_param("scale", ParamValue::F64(16.0)).unwrap();
    let p = v.process(&clean[..4 * 106], &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (4 * 106, 1));
    assert_eq!(out[0].len(), 13);
    // scale takes the next block: a block cut by the change is quantised with the old one, the
    // next with the new one (the margin grows with the scale).
    let margin_at = |scale: f64| {
        let mut c = cfg;
        c.set("scale", ParamValue::F64(scale)).unwrap();
        let mut v = ViterbiBlock::new(&c, r, &mut VecStorage).unwrap();
        v.process(&clean, &mut out.clone()).unwrap();
        v.reading(0).unwrap().1
    };
    let (m32, m8) = (margin_at(32.0), margin_at(8.0));
    assert!(m32 > m8);
    let mut v = ViterbiBlock::new(&cfg, r, &mut VecStorage).unwrap();
    v.process(&clean[..1000], &mut out).unwrap();
    v.set_param("scale", ParamValue::F64(8.0)).unwrap();
    v.process(&clean[1000..], &mut out).unwrap();
    assert_eq!(
        v.reading(0).unwrap().1,
        m32,
        "the block in progress keeps its scale"
    );
    v.process(&clean, &mut out).unwrap();
    assert_eq!(
        v.reading(0).unwrap().1,
        m8,
        "the next block takes the new scale"
    );
    // A full output leaves the input; reset restarts the index.
    let mut v = ViterbiBlock::new(&cfg, r, &mut VecStorage).unwrap();
    let p = v.process(&clean, &mut out[..1]).unwrap();
    assert_eq!((p.consumed, p.produced), (clean.len(), 1));
    // The second fragment goes first; the next block is taken and waits for room.
    let p = v.process(&clean, &mut out[..1]).unwrap();
    assert_eq!((p.consumed, p.produced), (clean.len(), 1));
    assert_eq!((out[0].index, out[0].len()), (0, 32));
    let p = v.process(&clean, &mut out[..1]).unwrap();
    assert_eq!(
        (p.consumed, p.produced),
        (0, 1),
        "no input while packets wait"
    );
    assert_eq!(
        (out[0].index, out[0].flags),
        (clean.len() as u64, PacketFlags::CONTINUED)
    );
    v.reset();
    let p = v.process(&clean, &mut out).unwrap();
    assert_eq!((p.produced, out[0].index), (2, 0));
}

#[test]
fn the_packet_scramblers_join_fragments_and_restart_per_payload() {
    let r = rate(1000);
    let cfg = AdditiveScrambleConfig::default();
    let mut s = AdditiveScrambleBlock::new(&cfg, r, &mut VecStorage).unwrap();
    let mut d = AdditiveDescrambleBlock::new(&cfg, r, &mut VecStorage).unwrap();
    let mut rng = Pcg32::new(SEED_INVARIANCE, 2);
    for len in [1usize, 255, 256, 257, 600, 1152] {
        let payload: Vec<u8> = (0..len).map(|_| rng.next_u32() as u8).collect();
        let mut whole = Vec::new();
        for p in sdrk_proto::packet::fragments(7, PacketFlags::CRC_OK, &payload) {
            let p = p.unwrap();
            let mut o = [Packet::default(); 1];
            s.process(&[p], &mut o).unwrap();
            assert_eq!(o[0].flags, p.flags);
            let mut back = [Packet::default(); 1];
            d.process(&o, &mut back).unwrap();
            assert_eq!(back[0].data(), p.data());
            whole.extend_from_slice(o[0].data());
        }
        // One register run over the whole payload: the same as scrambling it in one piece.
        let mut l = dab::energy_dispersal().unwrap();
        let want: Vec<u8> = payload
            .iter()
            .map(|&b| b ^ (0..8).fold(0u8, |a, _| a << 1 | l.next_bit()))
            .collect();
        assert_eq!(whole, want, "payload of {len} bytes");
    }
    // Configuration errors: skip_bytes not below skip_period, a register without its top bit.
    let mut bad = AdditiveScrambleConfig::default();
    bad.set("skip_bytes", ParamValue::I64(188)).unwrap();
    assert!(AdditiveScrambleBlock::new(&bad, r, &mut VecStorage).is_err());
    let mut bad = AdditiveScrambleConfig::default();
    bad.set("taps", ParamValue::I64(0b11)).unwrap();
    assert!(AdditiveScrambleBlock::new(&bad, r, &mut VecStorage).is_err());
    assert!(s.set_param("restart", ParamValue::Choice(1)).is_err());
}

#[test]
fn without_max_unit_the_bound_is_the_unit_of_the_build() {
    // max_unit 0: the storage holds the unit of the build; a smaller unit and back is fine, above
    // it is refused by check_param and set_param alike; scale is fixed at the build.
    let r = rate(48_000);
    let cfg = delay_lines(16, false, 1, 24, 1);
    let mut de = BitDeinterleaveBlock::new(&cfg, r, &mut VecStorage).unwrap();
    de.set_param("unit", ParamValue::I64(12)).unwrap();
    de.check_param("unit", &ParamValue::I64(24)).unwrap();
    de.set_param("unit", ParamValue::I64(24)).unwrap();
    assert!(de.check_param("unit", &ParamValue::I64(25)).is_err());
    assert!(de.set_param("unit", ParamValue::I64(25)).is_err());
    assert_eq!(de.param("unit").unwrap(), ParamValue::I64(24));
    assert!(de.set_param("scale", ParamValue::F64(16.0)).is_err());
}

#[test]
fn an_invalid_combination_keeps_the_last_valid_profile_running() {
    // 0b1101 of 4 bits (rate 2/3) to 0b110110 of 6 bits (rate 3/4) over a code of rate 1/2:
    // pattern first leaves 0b110110 in 4 bits, an invalid combination, so the old profile runs
    // on until pattern_bits completes it; the parameters read back as set, and the new profile
    // takes the next block (B-depuncture-1). The profile of the parameters is the same in
    // either order of pattern_bits and repeat.
    let r = rate(48_000);
    let mut a = PunctureConfig::default();
    a.set("outputs", ParamValue::I64(2)).unwrap();
    a.set("pattern", ParamValue::I64(0b1101)).unwrap();
    a.set("repeat", ParamValue::I64(50)).unwrap();
    let mut b = a;
    b.set("pattern", ParamValue::I64(0b11_0110)).unwrap();
    b.set("pattern_bits", ParamValue::I64(6)).unwrap();
    b.set("repeat", ParamValue::I64(30)).unwrap();
    let (pa, pb) = (a.profile().unwrap(), b.profile().unwrap());
    let rest = [
        [
            ("pattern_bits", ParamValue::I64(6)),
            ("repeat", ParamValue::I64(30)),
        ],
        [
            ("repeat", ParamValue::I64(30)),
            ("pattern_bits", ParamValue::I64(6)),
        ],
    ];
    for (order, step) in rest.iter().enumerate() {
        let mut rng = Pcg32::new(SEED_RUNTIME, 1 + order as u64);
        let mut pu = PunctureBlock::new(&a, r, &mut VecStorage).unwrap();
        let mut de = DepunctureBlock::new(&a, r, &mut VecStorage).unwrap();
        let v1 = soft(&mut rng, 2 * pa.mother_len());
        let mut sent = stream(&mut pu, &v1[..pa.mother_len() + 100]);
        let mut back = stream(&mut de, &sent);
        let first = ("pattern", ParamValue::I64(0b11_0110));
        pu.check_param(first.0, &first.1).unwrap();
        pu.set_param(first.0, first.1).unwrap();
        de.set_param(first.0, first.1).unwrap();
        assert_eq!(pu.param(first.0).unwrap(), first.1);
        assert!(pu.config().validate().is_err(), "an invalid combination");
        // Still invalid: the rest of the second block with the old profile.
        let s = stream(&mut pu, &v1[pa.mother_len() + 100..]);
        back.extend(stream(&mut de, &s));
        sent.extend(s);
        assert_eq!(sent.len(), 2 * pa.coded_len(), "order {order}");
        for (name, value) in step {
            pu.set_param(name, *value).unwrap();
            de.set_param(name, *value).unwrap();
        }
        assert_eq!(pu.config(), b, "order {order}");
        let v2 = soft(&mut rng, 2 * pb.mother_len());
        let s = stream(&mut pu, &v2);
        assert_eq!(
            s.len(),
            2 * pb.coded_len(),
            "order {order}: the new profile"
        );
        back.extend(stream(&mut de, &s));
        let keep = |p: &sdrk_proto::fec::PatternPuncture| {
            let mut k = vec![0u8; p.mother_len()];
            p.depuncture(&vec![1u8; p.coded_len()], &mut k).unwrap();
            k
        };
        let (ka, kb) = (keep(&pa), keep(&pb));
        let mask = |v: &[f32], k: &[u8]| -> Vec<f32> {
            v.iter()
                .enumerate()
                .map(|(i, &x)| if k[i % k.len()] == 1 { x } else { 0.0 })
                .collect()
        };
        let mut want = mask(&v1, &ka);
        want.extend(mask(&v2, &kb));
        assert_eq!(back, want, "order {order}");
    }
}

#[test]
fn a_lost_last_fragment_drops_only_its_own_payload_in_the_descrambler() {
    // R129: payload A loses its last fragment; B, with another index, restarts the register and
    // comes out whole, and the Assembler drops A alone.
    let r = rate(1000);
    let cfg = AdditiveScrambleConfig::default();
    let mut s = AdditiveScrambleBlock::new(&cfg, r, &mut VecStorage).unwrap();
    let mut d = AdditiveDescrambleBlock::new(&cfg, r, &mut VecStorage).unwrap();
    let mut rng = Pcg32::new(SEED_INVARIANCE, 3);
    let a: Vec<u8> = (0..600).map(|_| rng.next_u32() as u8).collect();
    let b: Vec<u8> = (0..600).map(|_| rng.next_u32() as u8).collect();
    let scramble = |s: &mut AdditiveScrambleBlock<VecStorage>, index, payload: &[u8]| {
        sdrk_proto::packet::fragments(index, PacketFlags::CRC_OK, payload)
            .map(|p| {
                let mut o = [Packet::default(); 1];
                s.process(&[p.unwrap()], &mut o).unwrap();
                o[0]
            })
            .collect::<Vec<_>>()
    };
    let mut sent = scramble(&mut s, 7, &a);
    assert_eq!(sent.len(), 3);
    sent.pop();
    s.reset();
    sent.extend(scramble(&mut s, 9, &b));
    let mut asm = sdrk_proto::packet::Assembler::new(vec![0u8; 1152]);
    let mut joined = Vec::new();
    for p in &sent {
        let mut o = [Packet::default(); 1];
        d.process(core::slice::from_ref(p), &mut o).unwrap();
        if let Some(j) = asm.push(&o[0]) {
            joined.push((j.index, j.data.to_vec()));
        }
    }
    assert_eq!(asm.dropped(), 1);
    assert_eq!(joined, [(9, b)]);
}

#[test]
fn descriptions_storage_and_threads() {
    let kinds = [
        "puncture",
        "depuncture",
        "bit_interleave",
        "bit_deinterleave",
        "viterbi",
        "additive_scramble",
        "additive_descramble",
    ];
    for kind in kinds {
        let d = all_descriptions().iter().find(|d| d.kind == kind).unwrap();
        assert!(!d.params.is_empty(), "{kind}");
    }
    let r = rate(48_000);
    let cfg = BitInterleaveConfig::default();
    check_exact_storage(
        BitInterleaveBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, r).unwrap(),
        |st| BitInterleaveBlock::new(&cfg, r, st).map(|_| ()),
    );
    check_exact_storage(
        BitDeinterleaveBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, r).unwrap(),
        |st| BitDeinterleaveBlock::new(&cfg, r, st).map(|_| ()),
    );
    let mut cfg = ViterbiConfig::default();
    cfg.set("max_block_bits", ParamValue::I64(9240)).unwrap();
    check_exact_storage(
        ViterbiBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, r).unwrap(),
        |st| ViterbiBlock::new(&cfg, r, st).map(|_| ()),
    );
    let p = PunctureConfig::default();
    assert_eq!(
        PunctureBlock::<ArenaStorage<'_>>::storage_bytes(&p, r).unwrap(),
        0
    );
    assert_eq!(
        DepunctureBlock::<ArenaStorage<'_>>::storage_bytes(&p, r).unwrap(),
        0
    );
    fn send_sync<T: Send + Sync>() {}
    send_sync::<PunctureBlock<VecStorage>>();
    send_sync::<DepunctureBlock<VecStorage>>();
    send_sync::<BitInterleaveBlock<VecStorage>>();
    send_sync::<BitDeinterleaveBlock<VecStorage>>();
    send_sync::<ViterbiBlock<VecStorage>>();
    send_sync::<AdditiveScrambleBlock<VecStorage>>();
    send_sync::<AdditiveScrambleRealBlock<VecStorage>>();
    send_sync::<AdditiveDescrambleBlock<VecStorage>>();
    send_sync::<AdditiveDescrambleRealBlock<VecStorage>>();
}
