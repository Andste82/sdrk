//! `moving_sum`: the rules of `MovingSumState` (construction, history, `reset`, the inputs per
//! output), the segment schedule against a model that keeps every input, also across calls that
//! end inside a segment, decimation and mean, block-size invariance, the extremes (silence, full
//! scale, NaN and infinities, which leave with the next segment) and the bits of `Reference`.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::many_single_char_names
)]

use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::{C32, Delay, Error, Progress, Ratio, Reference, Sample, Timing};
use sdrk_kernels_scalar::Scalar;

/// The seed of the signals.
const SEED: u64 = 931;
/// The seed of the chunk plans.
const SEED_PLANS: u64 = 937;

const LENGTHS: [usize; 7] = [1, 2, 7, 8, 9, 504, 2656];
const SUM: MovingSumOutput = MovingSumOutput::Sum;
const MEAN: MovingSumOutput = MovingSumOutput::Mean;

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

    fn signal<T: Parts>(&mut self, n: usize) -> Vec<T> {
        (0..n).map(|_| T::of([self.unit(), self.unit()])).collect()
    }
}

/// A sample as its parts; `f32` has the first only.
trait Parts: Sample {
    fn of(parts: [f32; 2]) -> Self;
    fn parts(self) -> [f32; 2];
}

impl Parts for f32 {
    fn of(parts: [f32; 2]) -> Self {
        parts[0]
    }
    fn parts(self) -> [f32; 2] {
        [self, 0.0]
    }
}

impl Parts for C32 {
    fn of(parts: [f32; 2]) -> Self {
        C32::new(parts[0], parts[1])
    }
    fn parts(self) -> [f32; 2] {
        [self.re, self.im]
    }
}

/// The bits of the samples, every NaN the same.
fn bits<T: Parts>(x: &[T]) -> Vec<[u32; 2]> {
    let b = |v: f32| if v.is_nan() { u32::MAX } else { v.to_bits() };
    x.iter().map(|v| v.parts().map(b)).collect()
}

type State<T> = MovingSumState<T, Vec<T>>;

fn state<T: Parts>(length: usize, output: MovingSumOutput, decimation: usize) -> State<T> {
    MovingSumState::new(length, output, decimation, vec![T::of([9.0, 9.0]); length]).unwrap()
}

/// The history of the state in one piece, oldest first.
fn history<T: Parts>(s: &State<T>) -> Vec<T> {
    let (older, newer) = s.history();
    [older, newer].concat()
}

/// The contract on one component of a whole stream: every sum, by index from the first sample.
fn model(x: &[f32], length: usize) -> Vec<f32> {
    let at = |n: usize, back: usize| if back > n { 0.0 } else { x[n - back] };
    let mut sums = Vec::with_capacity(x.len());
    let mut s = 0.0f32;
    for (n, newest) in x.iter().enumerate() {
        if n % length == 0 {
            let mut acc = [0.0f32; 8];
            for i in 0..length {
                acc[i % 8] += at(n, i);
            }
            let s4: Vec<f32> = (0..4).map(|k| acc[k] + acc[k + 4]).collect();
            s = (s4[0] + s4[2]) + (s4[1] + s4[3]);
        } else {
            s = (s + newest) - at(n, length);
        }
        sums.push(s);
    }
    sums
}

/// [`model`] per component.
fn model_of<T: Parts>(x: &[T], length: usize) -> Vec<T> {
    let part = |k: usize| model(&x.iter().map(|v| v.parts()[k]).collect::<Vec<_>>(), length);
    let (re, im) = (part(0), part(1));
    re.iter().zip(im).map(|(&re, im)| T::of([re, im])).collect()
}

/// One call with room for every output.
fn call<T: Parts>(s: &mut State<T>, x: &[T]) -> Vec<T>
where
    Scalar: MovingSum<T>,
{
    let mut y = vec![T::ZERO; x.len()];
    let p = Scalar.moving_sum(s, x, &mut y).unwrap();
    assert_eq!(p.consumed, x.len());
    y.truncate(p.produced);
    y
}

#[test]
fn the_constructor_checks_the_length_the_decimation_and_the_storage() {
    for (length, decimation) in [(0, 1), (65_537, 1), (1, 0), (1, 65_537)] {
        let r = MovingSumState::new(length, SUM, decimation, vec![0.0f32; 1]);
        assert!(
            matches!(r, Err(Error::InvalidParameter(_))),
            "{length} {decimation}"
        );
    }
    for (length, got) in [(1, 0), (1, 2), (504, 503), (504, 505), (65_536, 1)] {
        assert_eq!(
            MovingSumState::new(length, SUM, 1, vec![0.0f32; got]).err(),
            Some(Error::LengthMismatch {
                expected: length,
                got
            })
        );
    }
    for (length, decimation) in [(1, 1), (65_536, 65_536), (7, 3)] {
        let s = state::<C32>(length, MEAN, decimation);
        assert_eq!((s.length(), s.decimation()), (length, decimation));
        assert_eq!((s.output(), s.position()), (MEAN, 0));
        assert_eq!((s.countdown(), s.sum()), (decimation - 1, C32::ZERO));
        assert_eq!(history(&s), vec![C32::ZERO; length]);
    }
}

#[test]
fn the_state_is_send_and_sync_and_reports_its_timing() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<State<f32>>();
    assert_send_sync::<State<C32>>();
    let s = state::<f32>(504, SUM, 5);
    assert_eq!(s.ratio(), Ratio::new(1, 5).unwrap());
    assert_eq!(s.group_delay(), Delay::new(503, 2).unwrap());
}

fn follows_the_schedule<T: Parts>()
where
    Scalar: MovingSum<T>,
{
    let mut rng = Rng::new(SEED);
    for length in LENGTHS {
        let x: Vec<T> = rng.signal(3 * length + 100);
        let want = model_of(&x, length);
        // Calls that end before, at and after a segment start.
        for first in [
            0,
            1,
            length - 1,
            length,
            length + 1,
            2 * length + 5,
            x.len(),
        ] {
            let mut s = state(length, SUM, 1);
            let mut y = call(&mut s, &x[..first]);
            assert_eq!(s.position(), first % length);
            let last = first.checked_sub(1).map_or(T::ZERO, |n| want[n]);
            assert_eq!(bits(&[s.sum()]), bits(&[last]), "{length} {first}");
            let mut all = vec![T::ZERO; length];
            all.extend(&x[..first]);
            assert_eq!(history(&s), all[first..], "{length} {first}");
            y.extend(call(&mut s, &x[first..]));
            assert_eq!(bits(&y), bits(&want), "{length} {first}");
        }
    }
}

#[test]
fn every_sum_follows_the_segment_schedule() {
    follows_the_schedule::<f32>();
    follows_the_schedule::<C32>();
}

/// The order of a segment start on values that show it: from the newest sample to the oldest.
#[test]
fn a_segment_start_adds_from_the_newest_sample_on() {
    // L = 17: at n = 17 the terms 0, 8 and 16, the samples 17, 9 and 1, are one partial sum.
    let big = 33_554_432.0f32;
    let start = |newest: f32, middle: f32, oldest: f32| {
        let mut x = [0.0f32; 18];
        (x[17], x[9], x[1]) = (newest, middle, oldest);
        call(&mut state(17, SUM, 1), &x)[17]
    };
    // 1 + 2^25 rounds to 2^25; 2^25 - 2^25 + 1 is exact.
    assert_eq!(start(1.0, big, -big), 0.0);
    assert_eq!(start(-big, big, 1.0), 1.0);
}

#[test]
fn decimation_picks_the_sums_and_the_mean_divides_them() {
    let mut rng = Rng::new(SEED + 1);
    for length in LENGTHS {
        let x: Vec<C32> = rng.signal(2 * length + 211);
        let want = model_of(&x, length);
        for d in [1, 2, 5, 8, 64, 505, 65_536] {
            let picked: Vec<C32> = want.iter().skip(d - 1).step_by(d).copied().collect();
            let mut s = state(length, SUM, d);
            assert_eq!(bits(&call(&mut s, &x)), bits(&picked), "{length} {d}");
            assert_eq!(s.countdown(), d - 1 - x.len() % d);
            let l = length as f32;
            let mean: Vec<C32> = picked
                .iter()
                .map(|v| C32::new(v.re / l, v.im / l))
                .collect();
            let mut s = state(length, MEAN, d);
            assert_eq!(bits(&call(&mut s, &x)), bits(&mean), "{length} {d}");
            // The state keeps the sum, not the mean.
            assert_eq!(bits(&[s.sum()]), bits(&want[want.len() - 1..]));
        }
    }
}

/// With less room than outputs the kernel stops before the input that would give the next one.
#[test]
fn a_full_output_leaves_the_rest_of_the_input() {
    let mut rng = Rng::new(SEED + 2);
    for (length, d) in [(1, 1), (9, 1), (9, 4), (504, 7), (4, 9)] {
        let x: Vec<f32> = rng.signal(1000);
        let picked: Vec<f32> = model(&x, length)
            .into_iter()
            .skip(d - 1)
            .step_by(d)
            .collect();
        let mut s = state(length, SUM, d);
        let (mut pos, mut y) = (0, Vec::<f32>::new());
        for room in [0, 1, 0, 3, 11, 0, 2, 1000] {
            let mut out = vec![5.0f32; room];
            let want = Progress {
                consumed: (x.len() - pos).min(s.max_input_for_output(room)),
                produced: room.min(picked.len() - y.len()),
            };
            assert_eq!(s.progress(x.len() - pos, room), want);
            let p = Scalar.moving_sum(&mut s, &x[pos..], &mut out).unwrap();
            assert_eq!(p, want, "{length} {d} {room}");
            assert!(out[p.produced..].iter().all(|&v| v == 5.0));
            pos += p.consumed;
            y.extend(&out[..p.produced]);
        }
        assert_eq!(pos, x.len());
        assert_eq!(bits(&y), bits(&picked), "{length} {d}");
    }
}

#[test]
fn reset_gives_a_new_state() {
    let mut rng = Rng::new(SEED + 3);
    let x: Vec<C32> = rng.signal(50);
    let mut s = state(7, SUM, 3);
    let y = call(&mut s, &x);
    s.reset();
    assert_eq!(history(&s), vec![C32::ZERO; 7]);
    assert_eq!((s.position(), s.countdown(), s.sum()), (0, 2, C32::ZERO));
    assert_eq!(bits(&call(&mut s, &x)), bits(&y));
}

#[test]
fn any_chunk_plan_gives_the_output_of_one_call() {
    for (length, d) in [
        (1, 1),
        (7, 1),
        (8, 3),
        (9, 1),
        (504, 1),
        (504, 5),
        (2656, 1),
    ] {
        let mut rng = Rng::new(SEED_PLANS);
        let x: Vec<C32> = rng.signal(6000);
        let mut end = state(length, SUM, d);
        let whole = call(&mut end, &x);
        for plan in 0..20 {
            let mut rng = Rng::new(SEED_PLANS * 1000 + plan);
            let mut s = state(length, SUM, d);
            let (mut pos, mut y) = (0, Vec::new());
            while pos < x.len() {
                // Also empty calls, and calls longer than a segment.
                let n = (rng.next() as usize % (2 * length + 10)).min(x.len() - pos);
                y.extend(call(&mut s, &x[pos..pos + n]));
                pos += n;
            }
            assert_eq!(bits(&y), bits(&whole), "{length} {d} plan {plan}");
            assert_eq!(history(&s), history(&end), "{length} {d} plan {plan}");
            assert_eq!(bits(&[s.sum()]), bits(&[end.sum()]));
        }
    }
}

#[test]
fn silence_and_full_scale() {
    for length in LENGTHS {
        let n = 2 * length + 3;
        let y = call(&mut state(length, SUM, 1), &vec![0.0f32; n]);
        assert_eq!(bits(&y), vec![[0, 0]; n]);
        // Integers: every sum is exact.
        let y = call(&mut state(length, SUM, 1), &vec![C32::new(1.0, -1.0); n]);
        for (i, v) in y.iter().enumerate() {
            let k = (i + 1).min(length) as f32;
            assert_eq!(*v, C32::new(k, -k), "{length} {i}");
        }
        let y = call(&mut state(length, MEAN, 1), &vec![1.0f32; n]);
        assert_eq!(y[length - 1..], vec![1.0f32; n - length + 1]);
    }
    let y = call(&mut state(4, SUM, 1), &[f32::MAX; 9]);
    assert_eq!(y[0], f32::MAX);
    assert!(y[1..4].iter().all(|v| *v == f32::INFINITY));
}

/// A bad sample is in the sums from its own on. It leaves the window after `L` samples, the sums
/// with the next segment start.
#[test]
fn a_bad_sample_leaves_with_the_next_segment() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for length in LENGTHS {
            for at in [0, 1, length - 1, length, length + 1, 2 * length - 1] {
                let mut x = vec![C32::new(0.5, 0.25); 4 * length + 2];
                x[at].re = bad;
                let y = call(&mut state(length, SUM, 1), &x);
                let clean = (at + length).next_multiple_of(length);
                for (i, v) in y.iter().enumerate() {
                    let what = format!("{bad} length {length} at {at} output {i}");
                    assert_eq!(v.re.is_finite(), i < at || i >= clean, "{what}");
                    assert_eq!(v.im, 0.25 * (i + 1).min(length) as f32, "{what}");
                }
            }
        }
    }
}

fn the_reference_agrees<T: Parts>()
where
    Scalar: MovingSum<T>,
    Reference: MovingSum<T>,
{
    let mut rng = Rng::new(SEED + 4);
    for length in LENGTHS {
        for (d, output) in [(1, SUM), (1, MEAN), (6, SUM), (505, MEAN)] {
            let (mut a, mut b) = (state(length, output, d), state(length, output, d));
            for n in [0, 1, 5, 2 * length, 700] {
                let mut x: Vec<T> = rng.signal(n);
                for v in x.iter_mut().step_by(389) {
                    let raw = f32::from_bits((rng.next() >> 8) as u32);
                    *v = T::of([raw, 1.0]);
                }
                for room in [n / (2 * d), n] {
                    let (mut ya, mut yb) = (vec![T::ZERO; room], vec![T::ZERO; room]);
                    let p = Scalar.moving_sum(&mut a, &x, &mut ya).unwrap();
                    assert_eq!(Reference.moving_sum(&mut b, &x, &mut yb), Ok(p));
                    assert_eq!(bits(&ya), bits(&yb), "{length} {d} {n}");
                    assert_eq!(bits(&history(&a)), bits(&history(&b)));
                    assert_eq!(bits(&[a.sum()]), bits(&[b.sum()]));
                    assert_eq!((a.position(), a.countdown()), (b.position(), b.countdown()));
                }
            }
        }
    }
}

#[test]
fn the_reference_gives_the_bits_of_the_scalar() {
    the_reference_agrees::<f32>();
    the_reference_agrees::<C32>();
}
