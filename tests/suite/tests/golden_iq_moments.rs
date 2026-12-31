//! Golden tests of the kernel `iq_moments` (K-iq_moments-1) through the facade `Sdrk`, `Scalar`
//! and `Reference`: every slice of every case must give the figures of the golden file, the
//! `f32` figures bit for bit (a NaN by its class), the integer figures of `CQ15` exactly, and the
//! counts.
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use sdrk_core::kernels::iq_moments::{IQ_MOMENTS_PARTIALS, IqMoments, IqMomentsParams};
use sdrk_core::{C32, CQ15, Reference};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::golden::{self, Array, GoldenCase};

const CASES: [&str; 11] = [
    "c32_full_scale",
    "c32_noise",
    "c32_noise_shift",
    "c32_silence",
    "c32_special",
    "c32_tone",
    "cq15_full_scale",
    "cq15_noise",
    "cq15_noise_shift",
    "cq15_silence",
    "cq15_tone",
];

#[test]
fn the_iq_moments_cases_are_present() {
    assert_eq!(golden::list("iq_moments").unwrap(), CASES);
}

fn lengths(case: &GoldenCase) -> Vec<usize> {
    assert_eq!(
        case.param_u64("partials").unwrap(),
        IQ_MOMENTS_PARTIALS as u64
    );
    case.params["lengths"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
        .collect()
}

fn f32s<'a>(case: &'a GoldenCase, name: &str) -> &'a [f32] {
    let Array::F32(v) = case.array(name).unwrap() else {
        panic!("{}: f32 array {name} expected", case.case);
    };
    v
}

fn counts(case: &GoldenCase) -> &[i32] {
    let Array::I32(v) = case.array("counts").unwrap() else {
        panic!("{}: i32 array counts expected", case.case);
    };
    v
}

/// The bits of `v`, every NaN the same.
fn class(v: f32) -> u32 {
    if v.is_nan() { u32::MAX } else { v.to_bits() }
}

fn check_c32<K: IqMoments<C32>>(kernel: &K, what: &str, case: &GoldenCase) {
    let Array::CF32(x) = case.array("input").unwrap() else {
        panic!("{}: cf32 input expected", case.case);
    };
    let p = IqMomentsParams::<C32> {
        shift: case.param_f64("shift").unwrap() as f32,
        scale: case.param_f64("scale").unwrap() as f32,
        clip: case.param_f64("clip").unwrap() as f32,
    };
    let (want, cnt) = (f32s(case, "expected"), counts(case));
    let mut at = 0;
    for (k, n) in lengths(case).into_iter().enumerate() {
        let s = kernel.iq_moments(&x[at..at + n], &p).unwrap();
        let got = [
            s.sum_i, s.sum_q, s.sum_ii, s.sum_qq, s.sum_iq, s.sum_d1, s.sum_d2, s.sum_d3, s.sum_d4,
            s.min_p, s.max_p, s.max_abs,
        ];
        let w = &want[12 * k..12 * k + 12];
        assert_eq!(
            got.map(class),
            core::array::from_fn(|i| class(w[i])),
            "{what} {} n {n}",
            case.case
        );
        let c = [s.count, s.clip, s.bad].map(|v| i32::try_from(v).unwrap());
        assert_eq!(c[..], cnt[3 * k..3 * k + 3], "{what} {} n {n}", case.case);
        at += n;
    }
    assert_eq!(at, x.len());
}

fn check_cq15<K: IqMoments<CQ15>>(kernel: &K, what: &str, case: &GoldenCase) {
    let Array::CI16(x) = case.array("input").unwrap() else {
        panic!("{}: ci16 input expected", case.case);
    };
    let Array::F64(ints) = case.array("expected_int").unwrap() else {
        panic!("{}: f64 expected_int expected", case.case);
    };
    let p = IqMomentsParams::<CQ15> {
        shift: case.param_f64("shift").unwrap() as f32,
        scale: case.param_f64("scale").unwrap() as f32,
        clip: u16::try_from(case.param_u64("clip").unwrap()).unwrap(),
    };
    let (want, cnt) = (f32s(case, "expected"), counts(case));
    let mut at = 0;
    for (k, n) in lengths(case).into_iter().enumerate() {
        let s = kernel.iq_moments(&x[at..at + n], &p).unwrap();
        let got = [s.sum_d1, s.sum_d2, s.sum_d3, s.sum_d4];
        let w = &want[4 * k..4 * k + 4];
        assert_eq!(
            got.map(class),
            core::array::from_fn(|i| class(w[i])),
            "{what} {} n {n}",
            case.case
        );
        let gi = [
            s.sum_i as f64,
            s.sum_q as f64,
            s.sum_ii as f64,
            s.sum_qq as f64,
            s.sum_iq as f64,
            f64::from(s.min_p),
            f64::from(s.max_p),
            f64::from(s.max_abs),
        ];
        assert_eq!(gi[..], ints[8 * k..8 * k + 8], "{what} {} n {n}", case.case);
        let c = [s.count, s.clip, s.bad].map(|v| i32::try_from(v).unwrap());
        assert_eq!(c[..], cnt[3 * k..3 * k + 3], "{what} {} n {n}", case.case);
        at += n;
    }
    assert_eq!(at, x.len());
}

#[test]
fn iq_moments_golden() {
    for name in CASES {
        let case = golden::load("iq_moments", name).unwrap();
        if name.starts_with("c32") {
            check_c32(&Reference, "Reference", &case);
            check_c32(&Scalar, "Scalar", &case);
            check_c32(&Sdrk, "Sdrk", &case);
        } else {
            check_cq15(&Reference, "Reference", &case);
            check_cq15(&Scalar, "Scalar", &case);
            check_cq15(&Sdrk, "Sdrk", &case);
        }
    }
}
