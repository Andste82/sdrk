//! `moving_sum` against the scalar, bit for bit (a NaN is a NaN) at every level, `f32` and `C32`:
//! every call length up to 67 and 4096 from every kind of position in a segment, the lengths of
//! the window around the eight partial sums, the short ones and those of DAB, calls over many segments, decimation
//! and mean, special values, the state after every call, chunk plans and a full output.
#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::panic,
    clippy::many_single_char_names
)]

mod common;

use common::{Rng, c32_noise};
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::{C32, Sample};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

/// The seed of the signals.
const SEED: u64 = 934;
/// The seed of the chunk plans.
const SEED_PLANS: u64 = 937;

const LENGTHS: [usize; 14] = [1, 2, 3, 7, 8, 9, 16, 23, 43, 44, 87, 88, 504, 2656];
const SUM: MovingSumOutput = MovingSumOutput::Sum;
const MEAN: MovingSumOutput = MovingSumOutput::Mean;

const SPECIAL: [f32; 12] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    0.0,
    -0.0,
    1.0,
    f32::MAX,
    f32::MIN,
    f32::MIN_POSITIVE,
    1e-45,
    -1e-40,
    3e7,
];

/// The two sample types, made from complex samples.
trait Part: Sample {
    fn of(x: C32) -> Self;
    fn bits(self) -> [u32; 2];
}

/// The bits, every NaN the same.
fn b32(v: f32) -> u32 {
    if v.is_nan() { u32::MAX } else { v.to_bits() }
}

impl Part for f32 {
    fn of(x: C32) -> f32 {
        x.re
    }
    fn bits(self) -> [u32; 2] {
        [b32(self), 0]
    }
}

impl Part for C32 {
    fn of(x: C32) -> C32 {
        x
    }
    fn bits(self) -> [u32; 2] {
        [b32(self.re), b32(self.im)]
    }
}

type State<T> = MovingSumState<T, Vec<T>>;

fn state<T: Sample>(length: usize, output: MovingSumOutput, decimation: usize) -> State<T> {
    MovingSumState::new(length, output, decimation, vec![T::ZERO; length]).unwrap()
}

fn assert_same<T: Part>(a: &[T], b: &[T], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x.bits() != y.bits()) {
        panic!("{what}: value {i} is {:?}, not {:?}", b[i], a[i]);
    }
}

fn assert_same_state<T: Part>(a: &State<T>, b: &State<T>, what: &str) {
    assert_same(a.history().0, b.history().0, what);
    assert_same(a.history().1, b.history().1, what);
    assert_same(&[a.sum()], &[b.sum()], what);
    assert_eq!(
        (a.position(), a.countdown()),
        (b.position(), b.countdown()),
        "{what}"
    );
}

/// One call of both implementations with `room` outputs, one sample into the buffers.
fn call<T: Part>(a: &mut State<T>, b: &mut State<T>, x: &[T], room: usize, what: &str)
where
    Scalar: MovingSum<T>,
    Simd: MovingSum<T>,
{
    let mark = T::of(C32::new(77.0, 77.0));
    let mut ya = vec![mark; room + 2];
    let mut yb = ya.clone();
    let p = Scalar.moving_sum(a, x, &mut ya[1..=room]);
    assert_eq!(Simd.moving_sum(b, x, &mut yb[1..=room]), p, "{what}");
    assert_same(&ya, &yb, what);
    assert_same_state(a, b, what);
}

fn noise<T: Part>(rng: &mut Rng, n: usize) -> Vec<T> {
    c32_noise(rng, n, 1.0).into_iter().map(T::of).collect()
}

/// Noise with a special value in one of `every` components.
fn mixed<T: Part>(rng: &mut Rng, n: usize, every: usize) -> Vec<T> {
    let mut x = c32_noise(rng, n, 2.0);
    for v in &mut x {
        for c in [&mut v.re, &mut v.im] {
            if rng.below(every) == 0 {
                *c = SPECIAL[rng.below(SPECIAL.len())];
            }
        }
    }
    x.into_iter().map(T::of).collect()
}

/// Every call length after each other, so that the calls start and end everywhere in the segments.
fn every_length<T: Part>()
where
    Scalar: MovingSum<T>,
    Simd: MovingSum<T>,
{
    let mut rng = Rng::new(SEED);
    let x: Vec<T> = noise(&mut rng, 80_000);
    for length in LENGTHS {
        let (mut a, mut b) = (state(length, SUM, 1), state(length, SUM, 1));
        for n in (0..=67).chain([4096, 503, 504, 505, 2656, 1, 4096, 4095]) {
            let at = rng.below(x.len() - n);
            let what = format!("L {length} length {n}");
            call(&mut a, &mut b, &x[at..at + n], n, &what);
        }
    }
}

#[test]
fn every_call_length_gives_the_bits_of_the_scalar() {
    every_length::<f32>();
    every_length::<C32>();
}

/// Calls of up to 19 segments (more than two rounds of the widest lanes) from the positions of
/// the first segment that matter, with ends before, at and after a segment start.
fn over_segments<T: Part>()
where
    Scalar: MovingSum<T>,
    Simd: MovingSum<T>,
{
    let mut rng = Rng::new(SEED + 1);
    // Every length of a short window (K-moving_sum-9), and longer ones.
    for length in (1..=90).chain([130, 504]) {
        let x: Vec<T> = noise(&mut rng, 21 * length + 1);
        for position in [0, 1, 2, length / 2, length - 1] {
            for segments in [0, 1, 2, 3, 4, 5, 8, 9, 10, 17, 19] {
                for end in [0, 1, length / 3, length - 1] {
                    let (mut a, mut b) = (state(length, SUM, 1), state(length, SUM, 1));
                    let what = format!("L {length} from {position}, {segments} and {end}");
                    call(&mut a, &mut b, &x[..position], position, &what);
                    let n = segments * length + end;
                    call(&mut a, &mut b, &x[position..position + n], n, &what);
                }
            }
        }
    }
    // The long window over every lane, and the longest one.
    for (length, n) in [(2656, 10 * 2656 + 77), (65_536, 3 * 65_536 - 5)] {
        let x: Vec<T> = noise(&mut rng, n);
        let (mut a, mut b) = (state(length, SUM, 1), state(length, SUM, 1));
        for (from, to) in [(0, 1000), (1000, n)] {
            call(
                &mut a,
                &mut b,
                &x[from..to],
                to - from,
                &format!("L {length}"),
            );
        }
    }
}

#[test]
fn calls_over_many_segments_give_the_bits_of_the_scalar() {
    over_segments::<f32>();
    over_segments::<C32>();
}

fn decimated<T: Part>()
where
    Scalar: MovingSum<T>,
    Simd: MovingSum<T>,
{
    let mut rng = Rng::new(SEED + 2);
    let x: Vec<T> = noise(&mut rng, 12_000);
    for length in LENGTHS {
        for d in [1, 2, 3, 8, 63, 505, 5000] {
            for output in [SUM, MEAN] {
                let (mut a, mut b) = (state(length, output, d), state(length, output, d));
                for (from, to) in [(0, 5), (5, 18), (18, 4114), (4114, 12_000)] {
                    // With less room the kernel leaves inputs, which the next call skips here.
                    for room in [(to - from) / d / 3, to - from] {
                        let what = format!("L {length} d {d} {output:?} {from} room {room}");
                        call(&mut a, &mut b, &x[from..to], room, &what);
                    }
                }
            }
        }
    }
}

#[test]
fn decimation_the_mean_and_a_full_output_give_the_bits_of_the_scalar() {
    decimated::<f32>();
    decimated::<C32>();
}

fn special_values<T: Part>()
where
    Scalar: MovingSum<T>,
    Simd: MovingSum<T>,
{
    let mut rng = Rng::new(SEED + 3);
    for length in LENGTHS {
        // Rare ones, so that most segments are finite, and many.
        for every in [3000, 100, 4] {
            let (mut a, mut b) = (state(length, SUM, 1), state(length, SUM, 1));
            for n in [1, 4096, 30, 9000] {
                let x: Vec<T> = mixed(&mut rng, n, every);
                let what = format!("L {length} length {n}, one in {every}");
                call(&mut a, &mut b, &x, n, &what);
            }
        }
    }
}

#[test]
fn special_values_give_the_values_of_the_scalar() {
    special_values::<f32>();
    special_values::<C32>();
}

/// A bad sample is in no sum after the segment in which it leaves the window, whatever lane its
/// segments took.
#[test]
fn a_bad_sample_leaves_with_the_next_segment() {
    for length in LENGTHS {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 1, length, 3 * length - 1, 3 * length + length / 2] {
                let mut x = vec![C32::new(0.5, 0.25); 10 * length];
                x[at].im = bad;
                let mut y = vec![C32::ZERO; x.len()];
                Simd.moving_sum(&mut state(length, SUM, 1), &x, &mut y)
                    .unwrap();
                let clean = (at + length).next_multiple_of(length);
                for (i, v) in y.iter().enumerate() {
                    let what = format!("{bad} L {length} at {at} output {i}");
                    assert_eq!(v.im.is_finite(), i < at || i >= clean, "{what}");
                    assert!(v.re.is_finite(), "{what}");
                }
            }
        }
    }
}

fn chunk_plans<T: Part>()
where
    Scalar: MovingSum<T>,
    Simd: MovingSum<T>,
{
    for (length, d) in [
        (1, 1),
        (7, 1),
        (8, 3),
        (9, 1),
        (16, 1),
        (43, 1),
        (43, 7),
        (87, 2),
        (504, 1),
        (504, 5),
        (2656, 1),
    ] {
        let mut rng = Rng::new(SEED_PLANS);
        let x: Vec<T> = mixed(&mut rng, 20_000, 5000);
        let mut want = vec![T::ZERO; x.len()];
        let mut whole = state(length, SUM, d);
        let p = Scalar.moving_sum(&mut whole, &x, &mut want).unwrap();
        for plan in 0..20 {
            let mut rng = Rng::new(SEED_PLANS * 1000 + plan);
            let mut s = state(length, SUM, d);
            let mut y = vec![T::ZERO; x.len()];
            let (mut pos, mut produced) = (0, 0);
            while pos < x.len() {
                let n = rng.below(5 * length + 40).min(x.len() - pos);
                let q = Simd.moving_sum(&mut s, &x[pos..pos + n], &mut y[produced..]);
                pos += n;
                produced += q.unwrap().produced;
            }
            let what = format!("L {length} d {d} plan {plan}");
            assert_eq!(produced, p.produced, "{what}");
            assert_same(&want, &y, &what);
            assert_same_state(&whole, &s, &what);
        }
    }
}

#[test]
fn any_chunk_plan_gives_the_bits_of_one_scalar_call() {
    chunk_plans::<f32>();
    chunk_plans::<C32>();
}
