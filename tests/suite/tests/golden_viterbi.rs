//! Golden tests of the kernel `viterbi` and of `convolutional_encode` through the facade `Sdrk`
//! (the SIMD level of the build), `Scalar` and `Reference`.
//!
//! Every case of `tests/golden/vectors/viterbi` (the exact-integer model of
//! `tests/golden/sdrk_golden/cases/conv.py`) is decoded alone, and in 20 orders of the
//! independent blocks of all cases (seed 910) with one decisions buffer reused from block to
//! block: the decisions, the output and the `margin` equal the golden values every time. The
//! encoder gives the coded bits of every case.
#![cfg(feature = "std")]
#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use sdrk_core::Reference;
use sdrk_core::kernels::conv::{ConvCode, ConvolutionalEncode, Viterbi};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::golden::{self, Array, GoldenCase};

const CASES: [&str; 7] = [
    "tetra_clean",
    "tetra_noisy",
    "tetra_punctured",
    "k7_r2",
    "k7_r4",
    "k3_r2",
    "k9_r4",
];
/// The seed of the block orders.
const ORDER_SEED: u64 = 910;
/// Orders per implementation.
const ORDERS: u64 = 20;

/// One golden block.
struct Block {
    name: &'static str,
    code: ConvCode,
    bits: Vec<u8>,
    coded: Vec<u8>,
    soft: Vec<i8>,
    decisions: Vec<u32>,
    output: Vec<u8>,
    margin: i32,
}

fn u8s(c: &GoldenCase, name: &str) -> Vec<u8> {
    match c.array(name).unwrap() {
        Array::U8(v) => v.clone(),
        other => panic!("{name}: u8 expected, got {}", other.dtype()),
    }
}

fn load(name: &'static str) -> Block {
    let c = golden::load("viterbi", name).unwrap();
    let k = u32::try_from(c.param_u64("k").unwrap()).unwrap();
    let generators: Vec<u16> = c.params["generators"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| u16::try_from(g.as_u64().unwrap()).unwrap())
        .collect();
    let code = ConvCode::new(k, &generators, 0).unwrap();
    let soft = match c.array("soft").unwrap() {
        Array::I8(v) => v.clone(),
        other => panic!("soft: i8 expected, got {}", other.dtype()),
    };
    let decisions = match c.array("decisions").unwrap() {
        Array::I32(v) => v.iter().map(|&w| w as u32).collect(),
        other => panic!("decisions: i32 expected, got {}", other.dtype()),
    };
    Block {
        name,
        code,
        bits: u8s(&c, "bits"),
        coded: u8s(&c, "coded"),
        soft,
        decisions,
        output: u8s(&c, "output"),
        margin: i32::try_from(c.params["margin"].as_i64().unwrap()).unwrap(),
    }
}

/// Decodes `b` with the decisions buffer `dec` (of any earlier content) and compares.
fn check(be: &dyn Viterbi, b: &Block, dec: &mut [u32], what: &str) {
    let mut out = vec![9u8; b.output.len()];
    let info = be
        .viterbi_zero_tail(&b.code, &b.soft, dec, &mut out)
        .unwrap();
    assert_eq!(out, b.output, "{what} {}: output", b.name);
    assert_eq!(info.margin, b.margin, "{what} {}: margin", b.name);
    assert_eq!(
        &dec[..b.decisions.len()],
        &b.decisions[..],
        "{what} {}: decisions",
        b.name
    );
}

/// A permutation of `0..n` from the seed (Fisher–Yates over a xorshift).
fn order(seed: u64, n: usize) -> Vec<usize> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.swap(i, (s % (i as u64 + 1)) as usize);
    }
    v
}

fn run(be: &dyn Viterbi, what: &str) {
    let blocks: Vec<Block> = CASES.into_iter().map(load).collect();
    for b in &blocks {
        let mut dec = vec![0u32; b.decisions.len()];
        check(be, b, &mut dec, what);
    }
    let longest = blocks.iter().map(|b| b.decisions.len()).max().unwrap();
    let mut dec = vec![0xA5A5_A5A5u32; longest];
    for o in 0..ORDERS {
        for i in order(ORDER_SEED * 100 + o, blocks.len()) {
            check(be, &blocks[i], &mut dec, what);
        }
    }
}

#[test]
fn golden_viterbi_facade() {
    run(&Sdrk, "facade");
}

#[test]
fn golden_viterbi_scalar() {
    run(&Scalar, "scalar");
}

#[test]
fn golden_viterbi_reference() {
    run(&Reference, "reference");
}

#[test]
fn golden_convolutional_encode() {
    let encoders: [(&dyn ConvolutionalEncode, &str); 3] = [
        (&Sdrk, "facade"),
        (&Scalar, "scalar"),
        (&Reference, "reference"),
    ];
    for name in CASES {
        let b = load(name);
        for (e, what) in encoders {
            let mut coded = vec![9u8; b.coded.len()];
            e.convolutional_encode(&b.code, &b.bits, &mut coded)
                .unwrap();
            assert_eq!(coded, b.coded, "{what} {name}");
        }
    }
}
