//! `viterbi` against the scalar at the level of the running build (seed 918): the presets and
//! codes of every constraint length 3 to 9 with 2, 3 and 4 outputs, every step count from
//! `k − 1` to 67 and 774, random soft values over the full `i8` range, all-erasure input and
//! the extremes −128 and 127; decisions, output and `margin` bit for bit, the decision words
//! after the last step untouched.
#![allow(clippy::indexing_slicing, clippy::unwrap_used, clippy::panic)]

mod common;

use common::Rng;
use sdrk_core::Reference;
use sdrk_core::kernels::conv::{ConvCode, Viterbi};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

const SEED: u64 = 918;
/// The value the decision words start with, to see that no word beyond the steps is written.
const FILL: u32 = 0xDEAD_BEEF;

/// A code of constraint length `k` with `n` random generators (bits 0 and `k − 1` set).
fn random_code(rng: &mut Rng, k: u32, n: usize) -> ConvCode {
    let top = 1u16 << (k - 1);
    let g: Vec<u16> = (0..n)
        .map(|_| (rng.next_u32() as u16 & (top - 1)) | 1 | top)
        .collect();
    let inverted = (rng.next_u32() as u8) & ((1 << n) - 1);
    ConvCode::new(k, &g, inverted).unwrap()
}

/// The codes of the test: K = 5 of rate 1/4 (`1 + D + D^4`, `1 + D^2 + D^3 + D^4`,
/// `1 + D + D^2 + D^4`, `1 + D + D^3 + D^4`), the preset `K7_R2`, K = 7 of rate 1/4 (133, 171,
/// 145, 133 octal, bit-reversed), K = 3 (7, 5 octal) and per `k` and `n` a random one.
fn codes(rng: &mut Rng) -> Vec<ConvCode> {
    let mut v = vec![
        ConvCode::new(5, &[0b10011, 0b11101, 0b10111, 0b11011], 0).unwrap(),
        ConvCode::K7_R2,
        ConvCode::new(7, &[0o155, 0o117, 0o123, 0o155], 0).unwrap(),
        ConvCode::new(3, &[0b111, 0b101], 0).unwrap(),
    ];
    for k in 3..=9 {
        for n in 2..=4 {
            v.push(random_code(rng, k, n));
        }
    }
    v
}

/// The soft inputs of `len` values: random over the full range, all erasures, all −128, all
/// 127, and a mixture of the extremes and erasures.
fn inputs(rng: &mut Rng, len: usize) -> Vec<Vec<i8>> {
    vec![
        (0..len).map(|_| rng.next_u32() as i8).collect(),
        vec![0; len],
        vec![-128; len],
        vec![127; len],
        (0..len)
            .map(|_| match rng.next_u32() % 3 {
                0 => -128,
                1 => 127,
                _ => 0,
            })
            .collect(),
    ]
}

fn run(be: &dyn Viterbi, code: &ConvCode, soft: &[i8], steps: usize) -> (Vec<u32>, Vec<u8>, i32) {
    let words = code.decision_words();
    let mut dec = vec![FILL; steps * words + 3];
    let mut out = vec![7u8; steps];
    let info = be
        .viterbi_zero_tail(code, soft, &mut dec, &mut out)
        .unwrap();
    assert!(
        dec[steps * words..].iter().all(|&w| w == FILL),
        "a word after the steps was written"
    );
    (dec, out, info.margin)
}

#[test]
fn viterbi_simd_equals_scalar_bit_for_bit() {
    let mut rng = Rng::new(SEED);
    for code in codes(&mut rng) {
        let k = code.constraint_length() as usize;
        let n = code.outputs();
        let mut counts: Vec<usize> = (k - 1..=67).collect();
        counts.push(774);
        for steps in counts {
            for soft in inputs(&mut rng, n * steps) {
                let want = run(&Scalar, &code, &soft, steps);
                let got = run(&Simd, &code, &soft, steps);
                assert_eq!(got, want, "{code:?} {steps} steps");
            }
        }
    }
}

#[test]
fn viterbi_simd_equals_reference_on_random_input() {
    let mut rng = Rng::new(SEED + 1000);
    for code in codes(&mut rng) {
        let n = code.outputs();
        for steps in [code.constraint_length() as usize - 1, 40, 129] {
            let soft: Vec<i8> = (0..n * steps).map(|_| rng.next_u32() as i8).collect();
            assert_eq!(
                run(&Simd, &code, &soft, steps),
                run(&Reference, &code, &soft, steps),
                "{code:?} {steps} steps"
            );
        }
    }
}

#[test]
fn viterbi_simd_errors_in_order() {
    let code = ConvCode::K7_R2;
    let mut dec = vec![0u32; 100];
    let mut out = vec![0u8; 5];
    assert!(
        Simd.viterbi_zero_tail(&code, &[0; 10], &mut dec, &mut out)
            .is_err()
    );
    let mut out = vec![0u8; 10];
    assert!(matches!(
        Simd.viterbi_zero_tail(&code, &[0; 19], &mut dec, &mut out),
        Err(sdrk_core::Error::LengthMismatch { .. })
    ));
    assert!(matches!(
        Simd.viterbi_zero_tail(&code, &[0; 20], &mut dec[..9], &mut out),
        Err(sdrk_core::Error::BufferTooSmall { .. })
    ));
}
