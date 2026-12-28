//! The kinds of channel coding part 2 (#367): `puncture`, `depuncture`, `bit_interleave`,
//! `bit_deinterleave`, `viterbi`, `additive_scramble` and `additive_descramble`.
//!
//! - seed 958: every kind is registered, validates with its defaults, lists its parameters with
//!   the description, refuses a wrong input type and an invalid combination at validation;
//! - seed 959: the DAB receive chain `bit_deinterleave` -> `depuncture` -> `viterbi` ->
//!   `additive_descramble` as a flow equals the blocks wired by hand, and the runtime
//!   parameters change through the pipeline.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::large_stack_frames,
    clippy::many_single_char_names,
    clippy::needless_pass_by_value
)]

mod common;

use common::build;
use sdrk_blocks::{
    AdditiveDescrambleBlock, AdditiveScrambleConfig, BitDeinterleaveBlock, BitInterleaveConfig,
    Block, DepunctureBlock, Packet, ParamValue, PunctureConfig, ViterbiBlock, ViterbiConfig,
};
use sdrk_kernels::Rate;
use sdrk_pipeline::{BuildOptions, DiagCode, InputData, Registry, VecStorage};
use sdrk_testkit::Pcg32;
use serde_json::{Value, json};

const KINDS: [&str; 7] = [
    "puncture",
    "depuncture",
    "bit_interleave",
    "bit_deinterleave",
    "viterbi",
    "additive_scramble",
    "additive_descramble",
];

fn single(kind: &str, ty: &str, params: Value, out: &str) -> Value {
    json!({
        "sdrk": 1, "name": "t", "settings": { "precision": "f32", "max_chunk": 1024 },
        "inputs": { "in": { "type": ty, "rate_hz": 192_000 } },
        "nodes": { "n": { "kind": kind, "params": params } },
        "edges": [ { "from": "in", "to": "n" }, { "from": "n", "to": "out" } ],
        "outputs": { "out": { "type": out } }
    })
}

fn validate(doc: &Value) -> sdrk_pipeline::Report {
    Registry::standard().validate_json(&doc.to_string(), &BuildOptions::default())
}

#[test]
fn every_kind_validates_and_lists_its_parameters() {
    let registry = Registry::standard();
    assert_eq!(registry.descriptions().count(), 92);
    let schema = registry.json_schema().to_string();
    for kind in KINDS {
        let f = registry.factory(kind).unwrap();
        let d = f.description();
        assert_eq!(d.kind, kind);
        assert!(!d.params.is_empty(), "{kind}");
        assert!(
            schema.contains(&format!("\"{kind}\"")),
            "{kind} in the schema"
        );
        let out = if kind == "viterbi" {
            "packets"
        } else {
            "stream"
        };
        let report = validate(&single(kind, "f32", json!({}), out));
        assert!(report.is_ok(), "{kind}: {}", report.to_json());
        // A complex input is a type mismatch.
        let report = validate(&single(kind, "c32", json!({}), out));
        assert_eq!(report.errors[0].code, DiagCode::TypeMismatch, "{kind}");
    }
    for kind in ["additive_scramble", "additive_descramble"] {
        let report = validate(&single(kind, "packets", json!({}), "packets"));
        assert!(report.is_ok(), "{kind}: {}", report.to_json());
    }
    assert_eq!(
        registry.factory("viterbi").unwrap().kernels(),
        ["viterbi", "convert_out_real"]
    );
    // Invalid combinations are refused at validation, whatever the order of the parameters.
    for (kind, params) in [
        ("depuncture", json!({ "profile": "dab_eep", "dab_size": 7 })),
        ("depuncture", json!({ "profile": "dvb_3_4" })),
        ("puncture", json!({ "pattern_bits": 5, "pattern": 31 })),
        ("viterbi", json!({ "block_bits": 2061 })),
        ("viterbi", json!({ "scale": 2.5 })),
        (
            "bit_deinterleave",
            json!({ "delays": "bit_reverse", "branches": 12 }),
        ),
        ("bit_interleave", json!({ "unit": 4, "max_unit": 2 })),
        ("additive_descramble", json!({ "skip_bytes": 188 })),
    ] {
        let out = if kind == "viterbi" {
            "packets"
        } else {
            "stream"
        };
        let report = validate(&single(kind, "f32", params.clone(), out));
        assert!(!report.is_ok(), "{kind} {params}");
    }
    // The DVB-T profiles need the 2 outputs of K7_R2.
    let report = validate(&single(
        "depuncture",
        "f32",
        json!({ "outputs": 2, "profile": "dvb_3_4" }),
        "stream",
    ));
    assert!(report.is_ok(), "{}", report.to_json());
}

const FRAME_BITS: usize = 2304;
const CODED_BITS: usize = 72 * 64;
const MOTHER_BITS: usize = (FRAME_BITS + 6) * 4;

#[test]
fn the_dab_receive_flow_equals_the_blocks() {
    let mut rng = Pcg32::new(959, 0);
    let frames = 18;
    let input: Vec<f32> = (0..frames * CODED_BITS)
        .map(|_| (rng.normal() * 1.5) as f32)
        .collect();
    let r = Rate::hz(192_000).unwrap();
    // The blocks by hand.
    let mut icfg = BitInterleaveConfig::default();
    icfg.set("unit", ParamValue::I64((CODED_BITS / 16) as i64))
        .unwrap();
    let mut pcfg = PunctureConfig::default();
    pcfg.set("profile", ParamValue::Choice(2)).unwrap();
    pcfg.set("dab_size", ParamValue::I64(72)).unwrap();
    let mut vcfg = ViterbiConfig::default();
    vcfg.set("code", ParamValue::Choice(2)).unwrap();
    vcfg.set("block_bits", ParamValue::I64(MOTHER_BITS as i64))
        .unwrap();
    let scfg = AdditiveScrambleConfig::default();
    let mut de = BitDeinterleaveBlock::new(&icfg, r, &mut VecStorage).unwrap();
    let mut dp = DepunctureBlock::new(&pcfg, r, &mut VecStorage).unwrap();
    let mut vi = ViterbiBlock::new(&vcfg, r, &mut VecStorage).unwrap();
    let mut ds = AdditiveDescrambleBlock::new(&scfg, r, &mut VecStorage).unwrap();
    let mut a = vec![0.0f32; input.len()];
    de.process(&input, &mut a).unwrap();
    let mut b = vec![0.0f32; frames * MOTHER_BITS];
    let p = dp.process(&a, &mut b).unwrap();
    assert_eq!(p.produced, b.len());
    let mut packets = vec![Packet::default(); 2 * frames];
    let p = vi.process(&b, &mut packets).unwrap();
    assert_eq!(p.produced, 2 * frames);
    let mut want = vec![Packet::default(); 2 * frames];
    ds.process(&packets, &mut want).unwrap();
    // The flow.
    let doc = json!({
        "sdrk": 1, "name": "dab", "settings": { "precision": "f32", "max_chunk": 1024 },
        "inputs": { "in": { "type": "f32", "rate_hz": 192_000 } },
        "nodes": {
            "deinterleave": { "kind": "bit_deinterleave", "params": { "unit": CODED_BITS / 16 } },
            "depuncture": { "kind": "depuncture",
                "params": { "profile": "dab_eep", "dab_protection": "3a", "dab_size": 72 } },
            "viterbi": { "kind": "viterbi",
                "params": { "code": "k7_r4", "block_bits": MOTHER_BITS, "max_block_bits": 4 * MOTHER_BITS } },
            "descramble": { "kind": "additive_descramble", "params": { "sequence": "dab" } }
        },
        "edges": [
            { "from": "in", "to": "deinterleave" },
            { "from": "deinterleave", "to": "depuncture" },
            { "from": "depuncture", "to": "viterbi" },
            { "from": "viterbi", "to": "descramble" },
            { "from": "descramble", "to": "frames" }
        ],
        "outputs": { "frames": { "type": "packets", "queue": 64 } }
    });
    let report = validate(&doc);
    assert!(report.is_ok(), "{}", report.to_json());
    let mut p = build(&doc.to_string());
    let mut got = Vec::new();
    let mut room = vec![Packet::default(); 64];
    for piece in input.chunks(1000) {
        p.push("in", InputData::F32(piece)).unwrap();
        let n = p.read_packets("frames", &mut room).unwrap();
        got.extend_from_slice(&room[..n]);
    }
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert_eq!((g.index, g.flags, g.data()), (w.index, w.flags, w.data()));
    }
    // Runtime parameters through the pipeline; build parameters are refused.
    p.set_param("depuncture", "dab_size", json!(48)).unwrap();
    p.set_param("viterbi", "block_bits", json!((64 * 24 + 6) * 4))
        .unwrap();
    p.set_param("viterbi", "scale", json!(16.0)).unwrap();
    p.set_param("deinterleave", "unit", json!(48 * 64 / 16))
        .unwrap();
    assert!(
        p.set_param("viterbi", "block_bits", json!(5 * MOTHER_BITS))
            .is_err()
    );
    assert!(p.set_param("viterbi", "code", json!("k7_r2")).is_err());
    assert!(
        p.set_param("descramble", "restart", json!("never"))
            .is_err()
    );
}
