//! `differential_detect` against the scalar, bit for bit (a NaN is a NaN) at every level: the
//! lengths of every tail, the lags and widths of a stream and of lanes, unaligned buffers, special
//! values in every position, the state after every call, chunk plans and invalid calls.
#![allow(clippy::indexing_slicing, clippy::unwrap_used)]

mod common;

use common::{Rng, c32_noise};
use sdrk_core::C32;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

/// The seed of the signals.
const SEED: u64 = 934;
/// The seed of the chunk plans.
const SEED_PLANS: u64 = 937;

const LAGS: [usize; 4] = [1, 2, 7, 2048];
const WIDTHS: [usize; 4] = [1, 3, 1536, 2048];

/// Values whose products and sums are NaN, infinite, subnormal, a signed zero or rounded there.
const SPECIAL: [f32; 14] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    0.0,
    -0.0,
    1.0,
    -1.0,
    f32::MAX,
    f32::MIN,
    f32::MIN_POSITIVE,
    1e-45,
    -1e-40,
    1e-20,
    -3e-23,
];

type State = DifferentialState<Vec<C32>>;

fn state(lag: usize, width: usize) -> State {
    DifferentialState::new(lag, width, vec![C32::default(); lag * width]).unwrap()
}

/// The bits of the samples, every NaN the same.
fn bits(x: &[C32]) -> Vec<(u32, u32)> {
    let b = |v: f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
    x.iter().map(|v| (b(v.re), b(v.im))).collect()
}

fn assert_same(a: &[C32], b: &[C32], what: &str) {
    // The comparison of the bits first: the vectors of a failure only.
    let b32 = |v: f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
    let same = a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| b32(x.re) == b32(y.re) && b32(x.im) == b32(y.im));
    if !same {
        assert_eq!(bits(a), bits(b), "{what}");
    }
}

fn assert_same_state(a: &State, b: &State, what: &str) {
    assert_same(a.history().0, b.history().0, what);
    assert_same(a.history().1, b.history().1, what);
}

/// One call of both implementations; the output starts at `offset` samples into its buffer.
fn call(a: &mut State, b: &mut State, x: &[C32], offset: usize, what: &str) {
    let mark = C32::new(77.0, 77.0);
    let mut ya = vec![mark; x.len() + offset + 1];
    let mut yb = ya.clone();
    let range = offset..offset + x.len();
    Scalar
        .differential_detect(a, x, &mut ya[range.clone()])
        .unwrap();
    Simd.differential_detect(b, x, &mut yb[range]).unwrap();
    assert_same(&ya, &yb, what);
    assert_same_state(a, b, what);
}

/// Noise with a special value in about every fifth component.
fn mixed(rng: &mut Rng, n: usize) -> Vec<C32> {
    let mut x = c32_noise(rng, n, 2.0);
    for v in &mut x {
        for c in [&mut v.re, &mut v.im] {
            if rng.below(5) == 0 {
                *c = SPECIAL[rng.below(SPECIAL.len())];
            }
        }
    }
    x
}

#[test]
fn every_length_lag_and_width_gives_the_bits_of_the_scalar() {
    let mut rng = Rng::new(SEED);
    let noise = c32_noise(&mut rng, 3 * 68 * 2048, 1.0);
    let special = mixed(&mut rng, 3 * 68 * 2048);
    for lag in LAGS {
        for width in WIDTHS {
            // The long lag on wide steps has a test of its own.
            if lag * width > 16_384 {
                continue;
            }
            for signal in [&noise, &special] {
                let (mut a, mut b) = (state(lag, width), state(lag, width));
                // Steps per call; on a stream every length from 0 to 67 and 4096 samples.
                let last = if width > 3 { 4 } else { 67 };
                for steps in (0..=last).chain([4096 / width + 1]) {
                    let n = if width == 1 && steps == 4097 {
                        4096
                    } else {
                        steps * width
                    };
                    let at = rng.below(signal.len() - n);
                    let what = format!("lag {lag} width {width} length {n}");
                    call(&mut a, &mut b, &signal[at..at + n], n % 5, &what);
                }
            }
        }
    }
}

/// The histories of 2048 steps of 1536 and 2048 lanes (up to 32 MiB): the start, a call longer
/// than the history and one that starts inside it.
#[test]
fn the_long_lag_on_wide_steps_gives_the_bits_of_the_scalar() {
    let mut rng = Rng::new(SEED + 2);
    for width in [1536, 2048] {
        let noise = mixed(&mut rng, 5 * width + 1);
        let x: Vec<C32> = noise.iter().copied().cycle().take(2050 * width).collect();
        let (mut a, mut b) = (state(2048, width), state(2048, width));
        for steps in [3, 2050, 2] {
            let what = format!("width {width} steps {steps}");
            call(&mut a, &mut b, &x[..steps * width], 0, &what);
        }
    }
}

/// Runs of every length up to 67 with the history on one side: the products of a fresh state
/// against a loaded step.
#[test]
fn a_loaded_step_of_every_width() {
    let mut rng = Rng::new(SEED + 1);
    for width in (1..=67).chain([255, 257, 1536, 2048, 4096]) {
        let (mut a, mut b) = (state(1, width), state(1, width));
        let reference = mixed(&mut rng, width);
        a.load(&reference).unwrap();
        b.load(&reference).unwrap();
        let x = mixed(&mut rng, 3 * width);
        call(&mut a, &mut b, &x, 1, &format!("width {width}"));
    }
}

/// Every pair of special values as every pair of components, in every lane.
#[test]
fn special_values_in_every_lane() {
    let count = SPECIAL.len();
    let mut inputs = Vec::new();
    let mut before = Vec::new();
    for i in 0..count.pow(4) {
        let at = |k: u32| SPECIAL[i / count.pow(k) % count];
        inputs.push(C32::new(at(0), at(1)));
        before.push(C32::new(at(2), at(3)));
    }
    // A shift of one sample moves every pair to another lane.
    for shift in 0..8 {
        let (x, p) = (&inputs[shift..], &before[shift..]);
        let (mut a, mut b) = (state(1, x.len()), state(1, x.len()));
        a.load(p).unwrap();
        b.load(p).unwrap();
        call(&mut a, &mut b, x, 0, &format!("shift {shift}"));
    }
}

#[test]
fn any_chunk_plan_gives_the_bits_of_one_scalar_call() {
    for (lag, width) in [(1, 1), (2, 1), (7, 1), (2048, 1), (1, 3), (7, 3), (2, 48)] {
        let mut rng = Rng::new(SEED_PLANS);
        let x = mixed(&mut rng, 6000 / width * width);
        let mut want = vec![C32::default(); x.len()];
        let mut whole = state(lag, width);
        Scalar
            .differential_detect(&mut whole, &x, &mut want)
            .unwrap();
        for plan in 0..20 {
            let mut rng = Rng::new(SEED_PLANS * 1000 + plan);
            let mut s = state(lag, width);
            let mut y = vec![C32::default(); x.len()];
            let mut pos = 0;
            while pos < x.len() {
                let n = (rng.below(150) * width).min(x.len() - pos);
                Simd.differential_detect(&mut s, &x[pos..pos + n], &mut y[pos..pos + n])
                    .unwrap();
                pos += n;
            }
            let what = format!("lag {lag} width {width} plan {plan}");
            assert_same(&y, &want, &what);
            let one = |s: &State| [s.history().0, s.history().1].concat();
            assert_same(&one(&s), &one(&whole), &what);
        }
    }
}

#[test]
fn invalid_calls_give_the_errors_of_the_scalar_and_write_nothing() {
    let x = [C32::new(1.0, 2.0); 9];
    for (n, m) in [(6, 5), (5, 5), (0, 3), (9, 6), (1, 1)] {
        let (mut a, mut b) = (state(2, 3), state(2, 3));
        let (mut ya, mut yb) = ([C32::default(); 9], [C32::default(); 9]);
        let want = Scalar.differential_detect(&mut a, &x[..n], &mut ya[..m]);
        let got = Simd.differential_detect(&mut b, &x[..n], &mut yb[..m]);
        assert!(want.is_err(), "{n} {m}");
        assert_eq!(got, want, "{n} {m}");
        assert_eq!(yb, [C32::default(); 9]);
        assert_same_state(&a, &b, "invalid call");
    }
}
