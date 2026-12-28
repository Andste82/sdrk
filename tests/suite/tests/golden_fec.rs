//! Golden tests of channel coding part 2 (seeds 950 to 952, `tests/golden/vectors/fec`, the
//! models of `tests/golden/sdrk_golden/cases/fec.py`), all exact:
//!
//! - `puncture_profiles`: `PI_1` to `PI_24` and `PI_X` of `sdrk_proto::dab`, the kept mother
//!   bits of the FIC profile, of every EEP profile at three sizes and of ten UEP entries
//!   (through `PatternPuncture::depuncture` of a block of ones), with their mother and coded
//!   lengths; the DVB-T patterns of `sdrk_proto::dvb`;
//! - `dab_time_interleaving` (20 logical frames) and `dvb_outer_interleaving` (21 packets of 204
//!   bytes): the blocks `bit_interleave` and `bit_deinterleave` with the `i8` and the `f32`
//!   store, whole and in 20 chunk plans;
//! - `energy_dispersal`: the registers of `sdrk_proto::dab` and `sdrk_proto::dvb`, and the block
//!   `additive_scramble` on zero bytes (DVB-T: 8 packets, the sync bytes passed).
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::large_stack_frames
)]

use sdrk_blocks::{
    AdditiveScrambleBlock, AdditiveScrambleConfig, BitDeinterleaveBlock, BitInterleaveBlock,
    BitInterleaveConfig, Block, Packet, ParamValue,
};
use sdrk_kernels::Rate;
use sdrk_proto::dab::{self, EepProfile};
use sdrk_proto::fec::PatternPuncture;
use sdrk_proto::{PacketFlags, dvb};
use sdrk_suite::VecStorage;
use sdrk_testkit::ChunkPlan;
use sdrk_testkit::golden::{self, Array, GoldenCase, Tolerance};

fn u8s<'a>(c: &'a GoldenCase, name: &str) -> &'a [u8] {
    match c.array(name).unwrap() {
        Array::U8(v) => v,
        other => panic!("{name}: u8 expected, got {}", other.dtype()),
    }
}

fn soft(c: &GoldenCase, name: &str) -> Vec<f32> {
    match c.array(name).unwrap() {
        Array::I8(v) => v.iter().map(|&x| f32::from(x)).collect(),
        other => panic!("{name}: i8 expected, got {}", other.dtype()),
    }
}

fn param_pair(c: &GoldenCase, name: &str) -> Vec<u64> {
    c.params[name]
        .as_array()
        .unwrap_or_else(|| panic!("{name}"))
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect()
}

/// The kept mother bits of `p`, packed most significant first.
fn kept(p: &PatternPuncture) -> Vec<u8> {
    let ones = vec![1u8; p.coded_len()];
    let mut mother = vec![0u8; p.mother_len()];
    p.depuncture(&ones, &mut mother).unwrap();
    mother
        .chunks(8)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |a, (k, &b)| a | (b << (7 - k)))
        })
        .collect()
}

fn check_profile(c: &GoldenCase, key: &str, p: &PatternPuncture) {
    let lens = param_pair(c, key);
    assert_eq!(
        (p.mother_len() as u64, p.coded_len() as u64),
        (lens[0], lens[1]),
        "{key}: lengths"
    );
    assert_eq!(kept(p), u8s(c, key), "{key}: kept bits");
}

#[test]
fn dab_and_dvb_puncturing_profiles_match_the_tables() {
    let c = golden::load("fec", "puncture_profiles").unwrap();
    assert_eq!(c.tolerance, Tolerance::BitExact);
    let pi: Vec<u64> = c.params["pi"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(pi, dab::PI.map(u64::from));
    assert_eq!(c.param_u64("pi_x").unwrap(), u64::from(dab::PI_X));
    for i in 1..=24u32 {
        let s = dab::pi(i).unwrap();
        assert_eq!(
            (s.pattern(), s.bits(), s.ones()),
            (dab::PI[i as usize - 1], 32, 8 + i)
        );
    }
    check_profile(&c, "fic", &dab::fic().unwrap());
    let names = ["1a", "2a", "3a", "4a", "1b", "2b", "3b", "4b"];
    let mut eep = 0;
    for (profile, name) in EepProfile::ALL.into_iter().zip(names) {
        let per = profile.units_per_n();
        for n in 1..=dab::CAPACITY_UNITS_MAX / per {
            let key = format!("eep_{name}_{}", per * n);
            if c.params.get(&key).is_some() {
                check_profile(&c, &key, &dab::eep(profile, per * n).unwrap());
                eep += 1;
            }
        }
    }
    assert_eq!(eep, 24, "every EEP profile at three sizes");
    let mut uep = 0;
    for index in 0..64usize {
        let key = format!("uep_{index}");
        if c.params.get(&key).is_some() {
            check_profile(&c, &key, &dab::uep(index).unwrap());
            let lens = param_pair(&c, &key);
            let e = dab::UEP[index];
            assert_eq!(
                (u64::from(e.size), u64::from(e.level), u64::from(e.kbps)),
                (lens[2], lens[3], lens[4]),
                "{key}"
            );
            uep += 1;
        }
    }
    assert_eq!(uep, 10);
    for (rate, name) in dvb::CodeRate::ALL
        .into_iter()
        .zip(["1_2", "2_3", "3_4", "5_6", "7_8"])
    {
        let want = param_pair(&c, &format!("dvb_{name}"));
        let (pattern, bits) = rate.pattern();
        assert_eq!(
            (u64::from(pattern), u64::from(bits)),
            (want[0], want[1]),
            "{name}"
        );
        let p = dvb::puncture(rate).unwrap();
        let (k, sent) = rate.ratio();
        assert_eq!(
            (p.mother_len(), p.coded_len()),
            (2 * k as usize, sent as usize),
            "{name}"
        );
    }
}

/// Runs `block` over `input` whole and in 20 chunk plans; every run equals `want`.
fn check_stream<B: Block<In = f32, Out = f32>>(
    mut make: impl FnMut() -> B,
    input: &[f32],
    want: &[f32],
    what: &str,
) {
    let mut whole = make();
    let mut out = vec![9.0f32; input.len()];
    let p = whole.process(input, &mut out).unwrap();
    assert_eq!(
        (p.consumed, p.produced),
        (input.len(), input.len()),
        "{what}"
    );
    assert_eq!(out, want, "{what}: whole");
    for (i, m) in [
        1usize, 2, 3, 7, 16, 33, 100, 255, 256, 257, 300, 512, 700, 1000, 1500, 4000, 5, 11, 64,
        128,
    ]
    .into_iter()
    .enumerate()
    {
        let mut b = make();
        let mut sizes = ChunkPlan::new(95_400 + i as u64, m).sizes();
        let mut got = Vec::with_capacity(input.len());
        let mut pos = 0;
        let mut room = vec![0.0f32; m];
        while pos < input.len() {
            let n = sizes.next().unwrap().min(input.len() - pos);
            let p = b.process(&input[pos..pos + n], &mut room[..n]).unwrap();
            assert_eq!((p.consumed, p.produced), (n, n));
            got.extend_from_slice(&room[..n]);
            pos += n;
        }
        assert_eq!(got, want, "{what}: chunk plan {i}");
    }
}

fn interleavers(cfg: &BitInterleaveConfig, c: &GoldenCase, what: &str) {
    let input = soft(c, "input");
    let interleaved = soft(c, "interleaved");
    let deinterleaved = soft(c, "deinterleaved");
    let rate = Rate::hz(1000).unwrap();
    for store in [0u16, 1] {
        let mut cfg = *cfg;
        cfg.set("store", ParamValue::Choice(store)).unwrap();
        cfg.validate().unwrap();
        let what = format!("{what}, store {store}");
        check_stream(
            || BitInterleaveBlock::new(&cfg, rate, &mut VecStorage).unwrap(),
            &input,
            &interleaved,
            &format!("{what}: bit_interleave"),
        );
        check_stream(
            || BitDeinterleaveBlock::new(&cfg, rate, &mut VecStorage).unwrap(),
            &interleaved,
            &deinterleaved,
            &format!("{what}: bit_deinterleave"),
        );
    }
}

#[test]
fn the_dab_time_interleaving_matches_the_frame_model() {
    let c = golden::load("fec", "dab_time_interleaving").unwrap();
    assert_eq!(c.tolerance, Tolerance::BitExact);
    let delays: Vec<u64> = c.params["delays"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    let lines = dab::time_interleaving().unwrap();
    assert_eq!(
        delays,
        lines
            .delays()
            .iter()
            .map(|&d| u64::from(d))
            .collect::<Vec<_>>()
    );
    let frame = c.param_u64("frame_bits").unwrap() as usize;
    let unit = dab::time_interleaving_unit(frame).unwrap();
    assert_eq!(unit as u64, c.param_u64("unit").unwrap());
    let mut cfg = BitInterleaveConfig::default();
    cfg.set("unit", ParamValue::I64(unit as i64)).unwrap();
    interleavers(&cfg, &c, "dab");
}

#[test]
fn the_dvb_outer_interleaver_matches_the_fifo_model() {
    let c = golden::load("fec", "dvb_outer_interleaving").unwrap();
    assert_eq!(c.tolerance, Tolerance::BitExact);
    let lines = dvb::outer_interleaving().unwrap();
    assert_eq!(lines.branches() as u64, c.param_u64("branches").unwrap());
    assert_eq!(
        u64::from(lines.delays()[1]),
        c.param_u64("m").unwrap(),
        "D[1] = M"
    );
    let mut cfg = BitInterleaveConfig::default();
    cfg.set("branches", ParamValue::I64(12)).unwrap();
    cfg.set("delays", ParamValue::Choice(0)).unwrap(); // linear
    cfg.set("m", ParamValue::I64(17)).unwrap();
    cfg.set("group", ParamValue::I64(8)).unwrap();
    interleavers(&cfg, &c, "dvb");
}

#[test]
fn the_energy_dispersal_sequences_match_the_registers() {
    let c = golden::load("fec", "energy_dispersal").unwrap();
    assert_eq!(c.tolerance, Tolerance::BitExact);
    let ensemble_bits = u8s(&c, "dab");
    let mut l = dab::energy_dispersal().unwrap();
    let got: Vec<u8> = (0..ensemble_bits.len()).map(|_| l.next_bit()).collect();
    assert_eq!(got, ensemble_bits, "dab register");
    let transport_bits = u8s(&c, "dvb");
    let mut l = dvb::energy_dispersal().unwrap();
    let got: Vec<u8> = (0..transport_bits.len()).map(|_| l.next_bit()).collect();
    assert_eq!(got, transport_bits, "dvb register");
    let bytes = |bits: &[u8]| -> Vec<u8> {
        bits.chunks(8)
            .map(|c| c.iter().fold(0u8, |a, &b| a << 1 | b))
            .collect()
    };
    let rate = Rate::hz(1000).unwrap();
    // DAB: the payload of a logical frame of 288 bytes as two fragments, one block.
    let mut cfg = AdditiveScrambleConfig::default();
    cfg.set_register(&dab::energy_dispersal().unwrap());
    let mut s = AdditiveScrambleBlock::new(&cfg, rate, &mut VecStorage).unwrap();
    let zeros = [0u8; 288];
    let mut got = Vec::new();
    for p in sdrk_proto::packet::fragments(0, PacketFlags::NONE, &zeros) {
        let mut out = [Packet::default(); 1];
        s.process(&[p.unwrap()], &mut out).unwrap();
        got.extend_from_slice(out[0].data());
    }
    assert_eq!(got, bytes(ensemble_bits), "additive_scramble dab");
    // DVB-T: 8 packets of 188 zero bytes, the sync bytes passed, the register restarted after 8.
    let mut cfg = AdditiveScrambleConfig::default();
    cfg.set_register(&dvb::energy_dispersal().unwrap());
    cfg.set("block_bytes", ParamValue::I64(1504)).unwrap();
    cfg.set("skip_bytes", ParamValue::I64(1)).unwrap();
    cfg.set("skip_period", ParamValue::I64(188)).unwrap();
    let mut s = AdditiveScrambleBlock::new(&cfg, rate, &mut VecStorage).unwrap();
    let seq = bytes(transport_bits);
    for round in 0..2 {
        let mut got = Vec::new();
        for k in 0..8u64 {
            let p = Packet::new(k, PacketFlags::NONE, &[0u8; 188]).unwrap();
            let mut out = [Packet::default(); 1];
            s.process(&[p], &mut out).unwrap();
            got.extend_from_slice(out[0].data());
        }
        for (i, &b) in got.iter().enumerate() {
            let want = if i % 188 == 0 { 0 } else { seq[i - 1] };
            assert_eq!(b, want, "additive_scramble dvb, round {round}, byte {i}");
        }
    }
}
