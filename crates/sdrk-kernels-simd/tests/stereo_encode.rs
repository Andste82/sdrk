//! `stereo_encode` and `stereo_encode_rds` against the scalar (K-stereo_encode-5): bit-exact at every
//! length from 0 to 130, at several start offsets and start phases, at the increments of the
//! lowest and the highest pilot frequency and rate, for split calls, and for inputs with NaN,
//! infinities, `-0` and denormals (where two NaNs meet, see [`same`]); the phase after the call
//! equals the scalar's, and a length mismatch changes nothing.
#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::many_single_char_names
)]

mod common;

use common::{Rng, c32_noise};
use sdrk_core::kernels::stereo::{
    StereoEncode, StereoEncodeRds, StereoEncodeRdsState, StereoEncodeState,
};
use sdrk_core::{C32, Error, Rate};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

const MAX_LEN: usize = 130;
const OFFSETS: [usize; 4] = [0, 1, 3, 7];
const PHASES: [u32; 5] = [0, 1, 0x7FFF_FFFF, 0xFFF0_0001, 0xFFFF_FFFF];

/// `(pilot_hz, main, pilot, rds, rate_hz)` of the states.
const SETTINGS: [(f64, f32, f32, f32, u64); 4] = [
    (19_000.0, 0.9, 0.09, 0.04, 192_000),
    (18_000.0, 1.0, 0.2, 0.2, 120_000),
    (20_000.0, 0.5, 0.0, 0.0, 120_000),
    (19_000.0, 0.87, 0.09, 0.04, 1_000_000),
];

fn states(s: (f64, f32, f32, f32, u64), phase: u32) -> (StereoEncodeState, StereoEncodeRdsState) {
    let rate = Rate::hz(s.4).unwrap();
    let mut e = StereoEncodeState::new(s.0, s.1, s.2, rate).unwrap();
    let mut r = StereoEncodeRdsState::new(s.0, s.1, s.2, s.3, rate).unwrap();
    e.set_phase(phase);
    r.set_phase(phase);
    (e, r)
}

/// The output bits of the scalar, `want`, and of the SIMD path, `got`, of the inputs `x` and
/// `b` (empty without RDS). Where two NaNs meet in an operation, which of them the result
/// carries depends on the operand order that the compiler chose, in the scalar as well, and no
/// contract fixes it: there, and only for a sample with a non-finite input, both must be NaN
/// and `got` must carry the bits of `want`, of a quieted input NaN of the sample or of the NaN
/// that the machine generates (`inf - inf`). Every other sample is compared bit for bit.
fn same(x: &[C32], b: &[f32], want: &[f32], got: &[f32], what: &str) {
    let (inf, other) = std::hint::black_box((f32::INFINITY, f32::INFINITY));
    let generated = (inf - other).to_bits();
    for (k, (w, g)) in want.iter().zip(got).enumerate() {
        if w.to_bits() == g.to_bits() {
            continue;
        }
        let inputs = [x[k].re, x[k].im, b.get(k).copied().unwrap_or(0.0)];
        let special = inputs.iter().any(|v| !v.is_finite());
        let from_inputs = inputs
            .iter()
            .any(|v| v.is_nan() && (v.to_bits() | 0x0040_0000) == g.to_bits());
        assert!(
            special && w.is_nan() && g.is_nan() && (from_inputs || g.to_bits() == generated),
            "{what}: sample {k}: {w:e} ({:#x}) against {g:e} ({:#x})",
            w.to_bits(),
            g.to_bits()
        );
    }
}

fn check(x: &[C32], b: &[f32], s: (f64, f32, f32, f32, u64), phase: u32, what: &str) {
    let n = x.len();
    let (mut e0, mut r0) = states(s, phase);
    let (mut e1, mut r1) = states(s, phase);
    let (mut want, mut got) = (vec![0.0f32; n], vec![0.0f32; n]);
    Scalar.stereo_encode(&mut e0, x, &mut want).unwrap();
    Simd.stereo_encode(&mut e1, x, &mut got).unwrap();
    same(x, &[], &want, &got, &format!("stereo_encode {what}"));
    assert_eq!(e0, e1, "stereo_encode {what}: state");
    Scalar.stereo_encode_rds(&mut r0, x, b, &mut want).unwrap();
    Simd.stereo_encode_rds(&mut r1, x, b, &mut got).unwrap();
    same(x, b, &want, &got, &format!("stereo_encode_rds {what}"));
    assert_eq!(r0, r1, "stereo_encode_rds {what}: state");
}

#[test]
fn both_encoders_are_bit_exact_at_every_length_offset_and_phase() {
    let mut rng = Rng::new(9300);
    let x = c32_noise(&mut rng, MAX_LEN + 8, 1.0);
    let b: Vec<f32> = (0..MAX_LEN + 8).map(|_| rng.unit() * 1.06).collect();
    for s in SETTINGS {
        for phase in PHASES {
            for n in 0..=MAX_LEN {
                for off in OFFSETS {
                    let what = format!("{s:?} phase={phase:#x} n={n} offset={off}");
                    check(&x[off..off + n], &b[off..off + n], s, phase, &what);
                }
            }
        }
    }
}

#[test]
fn split_calls_give_the_bits_of_one_call() {
    let mut rng = Rng::new(9301);
    let n = 4096;
    let x = c32_noise(&mut rng, n, 1.0);
    let b: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
    let s = SETTINGS[0];
    let (mut e0, mut r0) = states(s, 0x1234_5678);
    let (mut e1, mut r1) = states(s, 0x1234_5678);
    let (mut want, mut got) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut want_rds = vec![0.0f32; n];
    Scalar.stereo_encode(&mut e0, &x, &mut want).unwrap();
    Scalar
        .stereo_encode_rds(&mut r0, &x, &b, &mut want_rds)
        .unwrap();
    let mut got_rds = vec![0.0f32; n];
    let mut at = 0;
    while at < n {
        let len = (1 + rng.below(70)).min(n - at);
        let r = at..at + len;
        Simd.stereo_encode(&mut e1, &x[r.clone()], &mut got[r.clone()])
            .unwrap();
        Simd.stereo_encode_rds(&mut r1, &x[r.clone()], &b[r.clone()], &mut got_rds[r])
            .unwrap();
        at += len;
    }
    same(&x, &[], &want, &got, "stereo_encode split");
    same(&x, &b, &want_rds, &got_rds, "stereo_encode_rds split");
    assert_eq!((e0, r0), (e1, r1));
}

#[test]
fn special_values_give_the_bits_of_the_scalar() {
    let v = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE / 4.0,
        1.0e-40,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7FA0_0001),
        1.0,
        -1.0,
        0.5,
    ];
    let x: Vec<C32> = v
        .iter()
        .flat_map(|&re| v.iter().map(move |&im| C32::new(re, im)))
        .collect();
    let b: Vec<f32> = (0..x.len()).map(|k| v[k % v.len()]).collect();
    for s in SETTINGS {
        check(&x, &b, s, 0x8000_0000, &format!("{s:?} special values"));
    }
}

#[test]
fn a_length_mismatch_changes_nothing() {
    let (mut e, mut r) = states(SETTINGS[0], 77);
    let (e0, r0) = (e, r);
    let x = [C32::new(0.5, -0.5); 9];
    let mut out = [1.0f32; 8];
    assert!(matches!(
        Simd.stereo_encode(&mut e, &x, &mut out),
        Err(Error::LengthMismatch { .. })
    ));
    assert!(matches!(
        Simd.stereo_encode_rds(&mut r, &x, &[0.0; 9], &mut out),
        Err(Error::LengthMismatch { .. })
    ));
    assert!(matches!(
        Simd.stereo_encode_rds(&mut r, &x[..8], &[0.0; 9], &mut out),
        Err(Error::LengthMismatch { .. })
    ));
    assert_eq!((e, r, out), (e0, r0, [1.0; 8]));
}
