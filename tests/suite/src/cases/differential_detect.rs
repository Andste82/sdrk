//! Suite cases: the kernel `differential_detect` and its extreme inputs.
//!
//! The kernel is bit-exact and accelerated by the SIMD backend (the facade delegates to it), so
//! `Scalar` and the facade must give the bits and the history of `Reference`: on a stream and on
//! lanes, in one call and in 20 chunk plans of whole steps (seed 937). The signals are uniform
//! noise from `Pcg32` (seed 934).

#![allow(clippy::cast_possible_truncation)]

use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::{C32, Error, Reference};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::arena::Arena;
use sdrk_testkit::failure::Failure;
use sdrk_testkit::invariance::ChunkPlan;
use sdrk_testkit::rng::Pcg32;

use super::ensure;

/// The seed of the signals.
const SEED: u64 = 934;
/// The seed of the chunk plans.
const PLAN_SEED: u64 = 937;
/// Chunk plans per lag and width.
const PLANS: u64 = 20;
/// Samples per signal.
const N: usize = 1536;
/// The longest history `lag · width`.
const HISTORY: usize = 512;
/// The lags and widths: a stream, and lanes with a lag of one and of several steps.
const SHAPES: [(usize, usize); 6] = [(1, 1), (7, 1), (HISTORY, 1), (1, 3), (1, 512), (4, 128)];

type State<'a> = DifferentialState<&'a mut [C32]>;

/// Bit equality; NaN equals NaN.
fn same(a: &[C32], b: &[C32]) -> bool {
    let eq = |p: f32, q: f32| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan());
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| eq(x.re, y.re) && eq(x.im, y.im))
}

/// Whether both states hold the same last inputs, wherever their rings start.
fn same_history(a: &State<'_>, b: &State<'_>) -> bool {
    let samples = |s: &State<'_>| {
        let (older, newer) = s.history();
        older.len() + newer.len()
    };
    let (a0, a1) = a.history();
    let (b0, b1) = b.history();
    samples(a) == samples(b)
        && a0
            .iter()
            .chain(a1)
            .zip(b0.iter().chain(b1))
            .all(|(x, y)| same(&[*x], &[*y]))
}

fn get<X>(s: &[X], from: usize, to: usize) -> Result<&[X], Failure> {
    s.get(from..to)
        .ok_or_else(|| Failure::new("differential_detect", "slice range"))
}

fn get_mut<X>(s: &mut [X], from: usize, to: usize) -> Result<&mut [X], Failure> {
    s.get_mut(from..to)
        .ok_or_else(|| Failure::new("differential_detect", "slice range"))
}

/// The buffers of a comparison.
struct Buffers<'a> {
    /// The output of `Reference`.
    want: &'a mut [C32],
    /// The output under test.
    out: &'a mut [C32],
    /// The history of `Reference`.
    want_hist: &'a mut [C32],
    /// The history under test.
    hist: &'a mut [C32],
}

impl<'a> Buffers<'a> {
    fn new(
        c: &mut sdrk_testkit::arena::Carver<'a>,
        n: usize,
        history: usize,
    ) -> Result<Self, Failure> {
        Ok(Self {
            want: c.take::<C32>(n)?,
            out: c.take::<C32>(n)?,
            want_hist: c.take::<C32>(history)?,
            hist: c.take::<C32>(history)?,
        })
    }
}

/// `Reference` on `x` in one call, `Scalar` and the facade against it in one call, and the facade
/// in chunk plans.
fn agree(
    case: &'static str,
    (lag, width): (usize, usize),
    x: &[C32],
    plans: u64,
    b: &mut Buffers<'_>,
) -> Result<(), Failure> {
    let d = lag * width;
    let fail = |msg| Failure::new(case, msg).detail(format_args!("lag {lag}, width {width}"));
    let want = get_mut(b.want, 0, x.len())?;
    let out = get_mut(b.out, 0, x.len())?;
    let mut reference = DifferentialState::new(lag, width, get_mut(b.want_hist, 0, d)?)?;
    Reference.differential_detect(&mut reference, x, want)?;

    let mut st = DifferentialState::new(lag, width, get_mut(b.hist, 0, d)?)?;
    Scalar.differential_detect(&mut st, x, out)?;
    ensure(same(want, out) && same_history(&reference, &st), || {
        fail("the scalar differs from the reference")
    })?;
    st.reset();
    Sdrk.differential_detect(&mut st, x, out)?;
    ensure(same(want, out) && same_history(&reference, &st), || {
        fail("the facade differs from the reference")
    })?;
    for k in 0..plans {
        st.reset();
        let mut pos = 0usize;
        let mut sizes = ChunkPlan::new(PLAN_SEED * 1000 + k, 2 * lag + 9).sizes();
        while pos < x.len() {
            let steps = sizes.next().unwrap_or(1).max(1);
            let end = (pos + steps * width).min(x.len());
            Sdrk.differential_detect(&mut st, get(x, pos, end)?, get_mut(out, pos, end)?)?;
            pos = end;
        }
        ensure(same(want, out) && same_history(&reference, &st), || {
            fail("a chunk plan differs from one call")
        })?;
    }
    Ok(())
}

/// Noise on a stream and on lanes, whole and in chunks, and a loaded reference step.
pub(super) fn differential_detect_c32(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "differential_detect_c32";
    let mut c = arena.carver();
    let x = c.take::<C32>(N)?;
    let mut b = Buffers::new(&mut c, N, HISTORY)?;
    let mut rng = Pcg32::new(SEED, 1);
    for v in x.iter_mut() {
        *v = C32::new(rng.normal() as f32, rng.normal() as f32);
    }
    for shape in SHAPES {
        agree(CASE, shape, x, PLANS, &mut b)?;
    }
    // Every tail of the vector loops, also of the runs against the history.
    for n in 0..68 {
        agree(CASE, (5, 1), get(x, 0, n)?, 0, &mut b)?;
    }
    // A loaded step is the reference of the next one: x conj(x) = |x|^2.
    let mut st = DifferentialState::new(1, HISTORY, get_mut(b.hist, 0, HISTORY)?)?;
    let step = get(x, 0, HISTORY)?;
    let out = get_mut(b.out, 0, HISTORY)?;
    st.load(step)?;
    Sdrk.differential_detect(&mut st, step, out)?;
    ensure(
        step.iter()
            .zip(out.iter())
            .all(|(x, y)| y.re == x.re * x.re + x.im * x.im && y.im == 0.0),
        || Failure::new(CASE, "a step against itself is not its power"),
    )
}

/// Empty input, silence, full scale, the largest and the smallest numbers, NaN and infinities in
/// one sample, and calls that are no whole steps.
pub(super) fn extremes_differential_detect(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "extremes_differential_detect";
    const M: usize = 300;
    const LAG: usize = 6;
    let mut c = arena.carver();
    let x = c.take::<C32>(M)?;
    let mut b = Buffers::new(&mut c, M, LAG)?;
    agree(CASE, (LAG, 1), &[], 0, &mut b)?;
    for v in [0.0, 1.0, -1.0, f32::MAX, f32::MIN_POSITIVE, 1e-45] {
        x.fill(C32::new(v, -v));
        agree(CASE, (LAG, 1), x, 1, &mut b)?;
        agree(CASE, (2, 3), x, 1, &mut b)?;
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in [0, 1, 77, M - 1] {
            x.fill(C32::new(0.5, -0.25));
            if let Some(v) = x.get_mut(at) {
                v.im = bad;
            }
            agree(CASE, (LAG, 1), x, 1, &mut b)?;
            // The sample is in two outputs: its own and the one a lag later.
            ensure(
                b.out.iter().enumerate().all(|(i, y)| {
                    (y.re.is_finite() && y.im.is_finite()) == (i != at && i != at + LAG)
                }),
                || Failure::new(CASE, "a bad sample in another output"),
            )?;
        }
    }
    let mut st = DifferentialState::new(2, 3, get_mut(b.hist, 0, LAG)?)?;
    let out = get_mut(b.out, 0, 4)?;
    ensure(
        matches!(
            Sdrk.differential_detect(&mut st, get(x, 0, 4)?, out),
            Err(Error::LengthMismatch { .. })
        ) && matches!(
            Sdrk.differential_detect(&mut st, get(x, 0, 3)?, out),
            Err(Error::LengthMismatch { .. })
        ),
        || Failure::new(CASE, "a wrong length was accepted"),
    )
}
