//! Suite cases: the kernel `moving_sum` (`f32` and `C32`) and its extreme inputs.
//!
//! The kernel is bit-exact and accelerated by the SIMD backend (the facade delegates to it), so
//! `Scalar` and the facade must give the bits and the state of `Reference`: with windows around the
//! eight partial sums and the guard interval of DAB, with decimation and the mean, in one call over
//! several segments and in 20 chunk plans (seed 937). The signals are noise from `Pcg32`
//! (seed 934).

#![allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]

use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::{C32, Reference, Sample};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::arena::{Arena, Carver};
use sdrk_testkit::failure::Failure;
use sdrk_testkit::invariance::ChunkPlan;
use sdrk_testkit::rng::Pcg32;

use super::ensure;

/// The seed of the signals.
const SEED: u64 = 934;
/// The seed of the chunk plans.
const PLAN_SEED: u64 = 937;
/// Chunk plans per shape.
const PLANS: u64 = 20;
/// Samples per signal: four segments of the longest window and a part.
const N: usize = 2100;
/// The longest window.
const LONGEST: usize = 504;

/// The window `L`, the decimation and the output.
type Shape = (usize, usize, MovingSumOutput);

const SHAPES: [Shape; 8] = [
    (1, 1, MovingSumOutput::Sum),
    (7, 1, MovingSumOutput::Sum),
    (8, 3, MovingSumOutput::Mean),
    (9, 1, MovingSumOutput::Mean),
    (130, 1, MovingSumOutput::Sum),
    (130, 64, MovingSumOutput::Sum),
    (LONGEST, 1, MovingSumOutput::Sum),
    (LONGEST, 5, MovingSumOutput::Mean),
];

/// A sample type of the kernel, made from two components.
trait Part: Sample {
    fn of(re: f32, im: f32) -> Self;
    /// Bit equality; NaN equals NaN.
    fn same(self, other: Self) -> bool;
}

fn same_f32(p: f32, q: f32) -> bool {
    p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan())
}

impl Part for f32 {
    fn of(re: f32, _: f32) -> Self {
        re
    }
    fn same(self, other: Self) -> bool {
        same_f32(self, other)
    }
}

impl Part for C32 {
    fn of(re: f32, im: f32) -> Self {
        C32::new(re, im)
    }
    fn same(self, other: Self) -> bool {
        same_f32(self.re, other.re) && same_f32(self.im, other.im)
    }
}

type State<'a, T> = MovingSumState<T, &'a mut [T]>;

fn same<T: Part>(a: &[T], b: &[T]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same(*y))
}

fn same_state<T: Part>(a: &State<'_, T>, b: &State<'_, T>) -> bool {
    a.position() == b.position()
        && a.countdown() == b.countdown()
        && a.sum().same(b.sum())
        && same(a.history().0, b.history().0)
        && same(a.history().1, b.history().1)
}

fn get<X>(s: &[X], from: usize, to: usize) -> Result<&[X], Failure> {
    s.get(from..to)
        .ok_or_else(|| Failure::new("moving_sum", "slice range"))
}

fn get_mut<X>(s: &mut [X], from: usize, to: usize) -> Result<&mut [X], Failure> {
    s.get_mut(from..to)
        .ok_or_else(|| Failure::new("moving_sum", "slice range"))
}

/// The buffers of a comparison.
struct Buffers<'a, T> {
    /// The output of `Reference`.
    want: &'a mut [T],
    /// The output under test.
    out: &'a mut [T],
    /// The history of `Reference`.
    want_hist: &'a mut [T],
    /// The history under test.
    hist: &'a mut [T],
}

impl<'a, T: Part> Buffers<'a, T> {
    fn new(c: &mut Carver<'a>, n: usize, longest: usize) -> Result<Self, Failure> {
        Ok(Self {
            want: c.take::<T>(n)?,
            out: c.take::<T>(n)?,
            want_hist: c.take::<T>(longest)?,
            hist: c.take::<T>(longest)?,
        })
    }
}

/// `Reference` on `x` in one call, `Scalar` and the facade against it in one call, and the facade
/// in chunk plans.
fn agree<T: Part>(
    case: &'static str,
    (length, decimation, output): Shape,
    x: &[T],
    plans: u64,
    b: &mut Buffers<'_, T>,
) -> Result<(), Failure>
where
    Reference: MovingSum<T>,
    Scalar: MovingSum<T>,
    Sdrk: MovingSum<T>,
{
    let fail = |msg| {
        Failure::new(case, msg).detail(format_args!("length {length}, decimation {decimation}"))
    };
    let want = get_mut(b.want, 0, x.len() / decimation)?;
    let out = get_mut(b.out, 0, x.len() / decimation)?;
    let hist = get_mut(b.want_hist, 0, length)?;
    let mut reference = MovingSumState::new(length, output, decimation, hist)?;
    let p = Reference.moving_sum(&mut reference, x, want)?;
    ensure(p.consumed == x.len() && p.produced == want.len(), || {
        fail("the reference stopped early")
    })?;

    let hist = get_mut(b.hist, 0, length)?;
    let mut st = MovingSumState::new(length, output, decimation, hist)?;
    let q = Scalar.moving_sum(&mut st, x, out)?;
    ensure(
        p == q && same(want, out) && same_state(&reference, &st),
        || fail("the scalar differs from the reference"),
    )?;
    st.reset();
    out.fill(T::ZERO);
    let q = Sdrk.moving_sum(&mut st, x, out)?;
    ensure(
        p == q && same(want, out) && same_state(&reference, &st),
        || fail("the facade differs from the reference"),
    )?;
    for k in 0..plans {
        st.reset();
        out.fill(T::ZERO);
        let (mut pos, mut produced) = (0usize, 0usize);
        let mut sizes = ChunkPlan::new(PLAN_SEED * 1000 + k, 3 * length + 9).sizes();
        while pos < x.len() {
            let n = sizes.next().unwrap_or(1).max(1).min(x.len() - pos);
            let to = get_mut(out, produced, want.len())?;
            let q = Sdrk.moving_sum(&mut st, get(x, pos, pos + n)?, to)?;
            ensure(q.consumed == n, || fail("a chunk was not consumed"))?;
            pos += n;
            produced += q.produced;
        }
        ensure(same(want, out) && same_state(&reference, &st), || {
            fail("a chunk plan differs from one call")
        })?;
    }
    Ok(())
}

/// Noise with every shape, whole and in chunks, and short calls of every length.
fn noise<T: Part>(case: &'static str, arena: &mut Arena<'_>) -> Result<(), Failure>
where
    Reference: MovingSum<T>,
    Scalar: MovingSum<T>,
    Sdrk: MovingSum<T>,
{
    let mut c = arena.carver();
    let x = c.take::<T>(N)?;
    let mut b = Buffers::new(&mut c, N, LONGEST)?;
    let mut rng = Pcg32::new(SEED, 1);
    for v in x.iter_mut() {
        *v = T::of(rng.normal() as f32, rng.normal() as f32);
    }
    for shape in SHAPES {
        agree(case, shape, x, PLANS, &mut b)?;
    }
    for n in 0..68 {
        let x = get(x, 0, n)?;
        agree(case, (9, 1, MovingSumOutput::Sum), x, 0, &mut b)?;
        agree(case, (33, 1, MovingSumOutput::Sum), x, 0, &mut b)?;
    }
    Ok(())
}

pub(super) fn moving_sum_f32(arena: &mut Arena<'_>) -> Result<(), Failure> {
    noise::<f32>("moving_sum_f32", arena)
}

pub(super) fn moving_sum_c32(arena: &mut Arena<'_>) -> Result<(), Failure> {
    noise::<C32>("moving_sum_c32", arena)
}

/// Empty input, silence, full scale, the largest and the smallest numbers, NaN and infinities in
/// one sample, which are in no sum after the segment in which they leave the window, and an output
/// without room.
pub(super) fn extremes_moving_sum(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "extremes_moving_sum";
    const M: usize = 400;
    const LENGTH: usize = 33;
    const SHAPE: Shape = (LENGTH, 1, MovingSumOutput::Sum);
    let mut c = arena.carver();
    let x = c.take::<C32>(M)?;
    let mut b = Buffers::new(&mut c, M, LENGTH)?;
    agree(CASE, SHAPE, &[], 0, &mut b)?;
    for v in [0.0, -0.0, 1.0, -1.0, f32::MAX, f32::MIN_POSITIVE, 1e-45] {
        x.fill(C32::new(v, -v));
        agree(CASE, SHAPE, x, 1, &mut b)?;
        agree(CASE, (8, 3, MovingSumOutput::Mean), x, 1, &mut b)?;
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in [0, 1, LENGTH, 77, M - 1] {
            x.fill(C32::new(0.5, -0.25));
            if let Some(v) = x.get_mut(at) {
                v.im = bad;
            }
            agree(CASE, SHAPE, x, 1, &mut b)?;
            let clean = (at + LENGTH).next_multiple_of(LENGTH);
            ensure(
                b.out
                    .iter()
                    .enumerate()
                    .all(|(i, y)| y.re.is_finite() && y.im.is_finite() == (i < at || i >= clean)),
                || Failure::new(CASE, "a bad sample in another output"),
            )?;
        }
    }
    let mut st = MovingSumState::new(4, MovingSumOutput::Sum, 3, get_mut(b.hist, 0, 4)?)?;
    let p = Sdrk.moving_sum(&mut st, x, &mut [])?;
    ensure((p.consumed, p.produced) == (2, 0), || {
        Failure::new(CASE, "an output without room took an input")
    })
}
