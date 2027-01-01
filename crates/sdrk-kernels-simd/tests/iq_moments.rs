//! `iq_moments` against the scalar, bit for bit (a NaN is a NaN) at the level of the machine,
//! `C32` and `CQ15`: every length up to 80, around the runs of the paths and the longest slice,
//! offsets into the input, shifts, clipping thresholds, special values in every position of a
//! block, and the corners of `CQ15`.
#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod common;

use common::{Rng, c32_noise, cq, cq15_noise};
use sdrk_core::kernels::iq_moments::{
    IQ_MOMENTS_MAX_LEN, IqMoments, IqMomentsParams, IqMomentsSums,
};
use sdrk_core::{C32, CQ15};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

/// The seed of the signals.
const SEED: u64 = 1121;

/// The bits, every NaN the same.
fn b32(v: f32) -> u32 {
    if v.is_nan() { u32::MAX } else { v.to_bits() }
}

fn bits(s: &IqMomentsSums<C32>) -> [u32; 15] {
    [
        b32(s.sum_i),
        b32(s.sum_q),
        b32(s.sum_ii),
        b32(s.sum_qq),
        b32(s.sum_iq),
        b32(s.sum_d1),
        b32(s.sum_d2),
        b32(s.sum_d3),
        b32(s.sum_d4),
        b32(s.min_p),
        b32(s.max_p),
        b32(s.max_abs),
        s.count,
        s.clip,
        s.bad,
    ]
}

const SPECIAL: [f32; 9] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    -0.0,
    1.0,
    f32::MAX,
    1e-45,
    0.99,
    3e19,
];

fn check_c32(x: &[C32], p: &IqMomentsParams<C32>, what: &str) {
    let want = Scalar.iq_moments(x, p).unwrap();
    let got = Simd.iq_moments(x, p).unwrap();
    assert_eq!(bits(&got), bits(&want), "{what}: n {}", x.len());
}

fn check_cq15(x: &[CQ15], p: &IqMomentsParams<CQ15>, what: &str) {
    let want = Scalar.iq_moments(x, p).unwrap();
    let got = Simd.iq_moments(x, p).unwrap();
    assert_eq!(got, want, "{what}: n {}", x.len());
}

#[test]
fn c32_is_the_scalar() {
    let mut rng = Rng::new(SEED);
    let x = c32_noise(&mut rng, IQ_MOMENTS_MAX_LEN + 8, 0.7);
    let params = [
        (0.0f32, 1.0f32, 0.99f32),
        (0.98, 1.0 / 0.98, 0.5),
        (1e-3, 1e3, 0.0),
        (-1.0, -2.0, f32::INFINITY),
        (0.5, 2.0, f32::NAN),
        (0.5, 2.0, -0.5),
        (0.5, 2.0, -0.0),
    ];
    for p in params.map(|(shift, scale, clip)| IqMomentsParams::<C32> { shift, scale, clip }) {
        for off in [0usize, 1, 3] {
            for n in (0..=80).chain([127, 129, 255, 256, 257, 264, 300, 1023, IQ_MOMENTS_MAX_LEN]) {
                check_c32(&x[off..off + n], &p, "noise");
            }
        }
    }
}

#[test]
fn c32_special_values_in_every_lane() {
    let mut rng = Rng::new(SEED + 1);
    let p = IqMomentsParams::<C32> {
        shift: 0.5,
        scale: 2.0,
        clip: 0.99,
    };
    for &v in &SPECIAL {
        for pos in 0..24 {
            for im in [false, true] {
                let mut x = c32_noise(&mut rng, 40, 0.5);
                if im {
                    x[pos].im = v;
                } else {
                    x[pos].re = v;
                }
                check_c32(&x, &p, "special");
                check_c32(&x[..=pos], &p, "special, cut");
            }
        }
    }
    // All of them at once, also as both components.
    let x: Vec<C32> = SPECIAL
        .iter()
        .flat_map(|&a| SPECIAL.iter().map(move |&b| C32::new(a, b)))
        .collect();
    check_c32(&x, &p, "pairs");
}

/// A special value in every lane of the first and the last block of every run of 256 samples, and
/// in each of the 13 samples after the last whole run: a block of a short run, then five samples
/// that the path adds one by one.
#[test]
fn c32_special_values_in_every_run() {
    let mut rng = Rng::new(SEED + 3);
    let x = c32_noise(&mut rng, 3 * 256 + 13, 0.5);
    for clip in [0.99f32, f32::NAN, -0.5] {
        let p = IqMomentsParams::<C32> {
            shift: 0.5,
            scale: 2.0,
            clip,
        };
        for &v in &SPECIAL {
            for run in 0..4 {
                for pos in (0..13).chain(248..256) {
                    let at = run * 256 + pos;
                    if at >= x.len() {
                        continue;
                    }
                    let (mut re, mut im) = (x.clone(), x.clone());
                    re[at].re = v;
                    im[at].im = v;
                    check_c32(&re, &p, "special in re");
                    check_c32(&im, &p, "special in im");
                }
            }
        }
    }
}

#[test]
fn cq15_is_the_scalar() {
    let mut rng = Rng::new(SEED + 2);
    let x = cq15_noise(&mut rng, IQ_MOMENTS_MAX_LEN + 8);
    let corners: Vec<CQ15> = (0..IQ_MOMENTS_MAX_LEN)
        .map(|i| {
            let v = [i16::MIN, i16::MAX, i16::MIN + 1, 0, -1, 1];
            cq(v[i % 6], v[(i / 6 + i) % 6])
        })
        .collect();
    let all_min = vec![cq(i16::MIN, i16::MIN); IQ_MOMENTS_MAX_LEN];
    for clip in [32440u16, 32768, 32767, 0, 1, 16384, 40000, u16::MAX] {
        for (shift, scale) in [(0.0f32, 1.0f32), (0.6, 1.0 / 0.6), (2.0, -3.0)] {
            let p = IqMomentsParams::<CQ15> { shift, scale, clip };
            for off in [0usize, 1, 5] {
                for n in
                    (0..=80).chain([127, 129, 255, 256, 257, 264, 300, 1023, IQ_MOMENTS_MAX_LEN])
                {
                    check_cq15(&x[off..off + n], &p, "noise");
                }
            }
            for n in [1usize, 8, 9, 63, IQ_MOMENTS_MAX_LEN] {
                check_cq15(&corners[..n], &p, "corners");
                check_cq15(&all_min[..n], &p, "all -32768");
            }
        }
    }
}

#[test]
fn longer_slices_are_refused() {
    let x = vec![C32::new(0.0, 0.0); IQ_MOMENTS_MAX_LEN + 1];
    let p = IqMomentsParams::<C32> {
        shift: 0.0,
        scale: 1.0,
        clip: 1.0,
    };
    assert!(Simd.iq_moments(&x, &p).is_err());
    let y = vec![CQ15::default(); IQ_MOMENTS_MAX_LEN + 1];
    let q = IqMomentsParams::<CQ15> {
        shift: 0.0,
        scale: 1.0,
        clip: 1,
    };
    assert!(Simd.iq_moments(&y, &q).is_err());
}
