//! `differential_detect`: the rules of `DifferentialState` (construction, history, `load`,
//! `reset`), the length checks, the formula against a model that keeps every input, block-size
//! invariance, the extremes (silence, full scale, NaN, infinities) and the bits of `Reference`.

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::{C32, Delay, Error, Ratio, Reference, Timing};
use sdrk_kernels_scalar::Scalar;

/// The seed of the signals.
const SEED: u64 = 930;
/// The seed of the chunk plans.
const SEED_PLANS: u64 = 937;

/// Deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() as f64 / (1u64 << 52) as f64 - 1.0) as f32
    }

    fn signal(&mut self, n: usize) -> Vec<C32> {
        (0..n).map(|_| C32::new(self.unit(), self.unit())).collect()
    }
}

/// The bits of the samples, every NaN the same.
fn bits(x: &[C32]) -> Vec<(u32, u32)> {
    let b = |v: f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
    x.iter().map(|v| (b(v.re), b(v.im))).collect()
}

fn state(lag: usize, width: usize) -> DifferentialState<Vec<C32>> {
    DifferentialState::new(lag, width, vec![C32::new(9.0, 9.0); lag * width]).unwrap()
}

/// The history of the state in one piece, oldest first.
fn history(s: &DifferentialState<Vec<C32>>) -> Vec<C32> {
    let (older, newer) = s.history();
    [older, newer].concat()
}

/// The contract on a whole stream `x` after `d` samples of zero.
fn model(x: &[C32], d: usize) -> Vec<C32> {
    let at = |i: usize| if i < d { C32::default() } else { x[i - d] };
    x.iter()
        .enumerate()
        .map(|(i, x)| {
            let p = at(i);
            let (rr, ii) = (x.re * p.re, x.im * p.im);
            let (ir, ri) = (x.im * p.re, x.re * p.im);
            C32::new(rr + ii, ir - ri)
        })
        .collect()
}

#[test]
fn the_constructor_checks_the_lag_the_width_and_the_storage() {
    for (lag, width) in [(0, 1), (65_537, 1), (1, 0), (1, 65_537), (0, 0)] {
        let r = DifferentialState::new(lag, width, vec![C32::default(); 1]);
        assert!(
            matches!(r, Err(Error::InvalidParameter(_))),
            "{lag} {width}"
        );
    }
    for (lag, width, got) in [(1, 1, 0), (1, 1, 2), (3, 5, 14), (3, 5, 16), (65_536, 1, 1)] {
        assert_eq!(
            DifferentialState::new(lag, width, vec![C32::default(); got]).err(),
            Some(Error::LengthMismatch {
                expected: lag * width,
                got
            })
        );
    }
    // The largest product does not wrap, also where `usize` has 32 bits.
    assert!(matches!(
        DifferentialState::new(65_536, 65_536, Vec::<C32>::new()),
        Err(Error::LengthMismatch { got: 0, .. })
    ));
    for (lag, width) in [(1, 1), (65_536, 1), (1, 65_536), (7, 3)] {
        let s = state(lag, width);
        assert_eq!((s.lag(), s.width()), (lag, width));
        assert_eq!(history(&s), vec![C32::default(); lag * width]);
    }
}

#[test]
fn the_state_is_send_and_sync_and_reports_its_timing() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DifferentialState<Vec<C32>>>();
    let s = state(2, 3);
    assert_eq!(s.ratio(), Ratio::ONE);
    assert_eq!(s.group_delay(), Delay::ZERO);
}

#[test]
fn a_wrong_length_gives_length_mismatch_and_writes_nothing() {
    let mut rng = Rng::new(SEED);
    let x = rng.signal(12);
    let mut s = state(2, 3);
    let mut y = vec![C32::default(); 6];
    Scalar.differential_detect(&mut s, &x[..6], &mut y).unwrap();
    let before = history(&s);
    let mark = C32::new(5.0, 5.0);
    for (input, output, expected, got) in [
        (6, 3, 6, 3),
        (3, 6, 3, 6),
        (4, 4, 6, 4),
        (1, 1, 3, 1),
        (0, 3, 0, 3),
    ] {
        let mut out = vec![mark; output];
        assert_eq!(
            Scalar.differential_detect(&mut s, &x[..input], &mut out),
            Err(Error::LengthMismatch { expected, got }),
            "{input} {output}"
        );
        assert_eq!(out, vec![mark; output]);
        assert_eq!(history(&s), before);
    }
    for n in [0, 1, 2, 4, 6] {
        assert_eq!(
            s.load(&x[..n]),
            Err(Error::LengthMismatch {
                expected: 3,
                got: n
            })
        );
        assert_eq!(history(&s), before);
    }
}

#[test]
fn the_output_is_the_formula_and_the_history_the_last_inputs() {
    let mut rng = Rng::new(SEED + 1);
    for (lag, width) in [
        (1, 1),
        (2, 1),
        (7, 1),
        (504, 1),
        (1, 3),
        (7, 3),
        (2, 128),
        (1, 1536),
    ] {
        let d = lag * width;
        for steps in [0, 1, 2, 3, 7, 8, 20, 1100 / width] {
            let x = rng.signal(steps * width);
            let mut s = state(lag, width);
            let mut y = vec![C32::default(); x.len()];
            Scalar.differential_detect(&mut s, &x, &mut y).unwrap();
            assert_eq!(bits(&y), bits(&model(&x, d)), "{lag} {width} {steps}");
            let mut all = vec![C32::default(); d];
            all.extend(&x);
            assert_eq!(history(&s), all[all.len() - d..], "{lag} {width} {steps}");
        }
    }
}

#[test]
fn a_quarter_turn_per_step_gives_plus_j() {
    let turns = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
    let x: Vec<C32> = turns.iter().map(|&(re, im)| C32::new(re, im)).collect();
    let mut y = vec![C32::default(); 4];
    Scalar
        .differential_detect(&mut state(1, 1), &x, &mut y)
        .unwrap();
    assert_eq!(y[1..], [C32::new(0.0, 1.0); 3]);
}

#[test]
fn load_is_an_input_without_an_output() {
    let mut rng = Rng::new(SEED + 2);
    for (lag, width) in [(1, 1), (3, 1), (1, 8), (3, 8)] {
        let x = rng.signal(10 * width);
        // Every step once by `load`, the others through the kernel: the same outputs and history.
        for loaded in 0..10 {
            let (mut a, mut b) = (state(lag, width), state(lag, width));
            let (mut ya, mut yb) = (vec![C32::default(); x.len()], vec![C32::default(); x.len()]);
            Scalar.differential_detect(&mut a, &x, &mut ya).unwrap();
            for (i, (step, out)) in x.chunks(width).zip(yb.chunks_mut(width)).enumerate() {
                if i == loaded {
                    b.load(step).unwrap();
                    out.copy_from_slice(&ya[i * width..][..width]);
                } else {
                    Scalar.differential_detect(&mut b, step, out).unwrap();
                }
            }
            assert_eq!(bits(&ya), bits(&yb), "{lag} {width} {loaded}");
            assert_eq!(history(&a), history(&b));
        }
    }
}

#[test]
fn reset_gives_a_new_state() {
    let mut rng = Rng::new(SEED + 3);
    let x = rng.signal(50);
    let mut s = state(7, 2);
    let mut y = vec![C32::default(); 50];
    Scalar.differential_detect(&mut s, &x, &mut y).unwrap();
    let mut again = vec![C32::default(); 50];
    s.reset();
    assert_eq!(history(&s), vec![C32::default(); 14]);
    Scalar.differential_detect(&mut s, &x, &mut again).unwrap();
    assert_eq!(bits(&y), bits(&again));
}

#[test]
fn any_chunk_plan_gives_the_output_of_one_call() {
    for (lag, width) in [(1, 1), (7, 1), (504, 1), (1, 3), (2, 48), (3, 48)] {
        let mut rng = Rng::new(SEED_PLANS);
        let steps = 3000 / width;
        let x = rng.signal(steps * width);
        let mut whole = vec![C32::default(); x.len()];
        let mut end = state(lag, width);
        Scalar
            .differential_detect(&mut end, &x, &mut whole)
            .unwrap();
        for plan in 0..20 {
            let mut rng = Rng::new(SEED_PLANS * 1000 + plan);
            let mut c = state(lag, width);
            let mut y = vec![C32::default(); x.len()];
            let mut pos = 0;
            while pos < x.len() {
                // Also empty calls, and calls longer than the history.
                let n = ((rng.next() as usize % (2 * lag + 10)) * width).min(x.len() - pos);
                Scalar
                    .differential_detect(&mut c, &x[pos..pos + n], &mut y[pos..pos + n])
                    .unwrap();
                pos += n;
            }
            assert_eq!(bits(&y), bits(&whole), "{lag} {width} plan {plan}");
            assert_eq!(history(&c), history(&end), "{lag} {width} plan {plan}");
        }
    }
}

#[test]
fn silence_full_scale_and_non_finite_samples() {
    let run = |x: &[C32]| {
        let mut y = vec![C32::default(); x.len()];
        Scalar
            .differential_detect(&mut state(5, 1), x, &mut y)
            .unwrap();
        y
    };
    assert_eq!(bits(&run(&[C32::default(); 300])), vec![(0, 0); 300]);
    let y = run(&[C32::new(1.0, -1.0); 300]);
    assert_eq!(y[5..], vec![C32::new(2.0, 0.0); 295]);
    let y = run(&[C32::new(f32::MAX, f32::MAX); 300]);
    assert!(
        y[5..]
            .iter()
            .all(|v| v.re == f32::INFINITY && v.im.is_nan())
    );
    // One bad sample is in the output it enters by and in the one a lag later, nowhere else.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = vec![C32::new(0.5, 0.25); 300];
        x[100].re = bad;
        for (i, v) in run(&x).iter().enumerate() {
            let finite = v.re.is_finite() && v.im.is_finite();
            assert_eq!(finite, i != 100 && i != 105, "{bad} {i}");
        }
    }
}

#[test]
fn the_reference_gives_the_bits_of_the_scalar() {
    let mut rng = Rng::new(SEED + 4);
    for (lag, width) in [(1, 1), (7, 1), (300, 1), (1, 3), (2, 100)] {
        let (mut a, mut b) = (state(lag, width), state(lag, width));
        for steps in [0, 1, 5, 2, 400] {
            let mut x = rng.signal(steps * width);
            for v in x.iter_mut().step_by(37) {
                v.im = f32::from_bits((rng.next() >> 8) as u32);
            }
            let (mut ya, mut yb) = (vec![C32::default(); x.len()], vec![C32::default(); x.len()]);
            Scalar.differential_detect(&mut a, &x, &mut ya).unwrap();
            Reference.differential_detect(&mut b, &x, &mut yb).unwrap();
            assert_eq!(bits(&ya), bits(&yb), "{lag} {width} {steps}");
            assert_eq!(bits(&history(&a)), bits(&history(&b)));
        }
    }
    let mut y = [C32::default(); 4];
    let mut s = state(1, 3);
    for (n, expected, got) in [(4, 6, 4), (3, 3, 4)] {
        assert_eq!(
            Reference.differential_detect(&mut s, &[C32::default(); 4][..n], &mut y),
            Err(Error::LengthMismatch { expected, got })
        );
    }
}
