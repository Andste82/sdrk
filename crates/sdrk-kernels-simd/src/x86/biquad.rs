//! `biquad` `CQ15` at plain SSE2 (K-biquad-8; no switch to the scalar, R032): the code that LLVM
//! generates for the scalar at this level, written out (its `Q15` form only for the tests;
//! `biquad_real` `Q15` at plain SSE2 runs the pairs in lanes, K-biquad-15). That code is not vectorized: LLVM keeps the
//! recursion of the scalar (`q15_wide` in `sdrk-core`) in general-purpose registers, five
//! `imul r64` per section and component and step (no `xmm` instruction in the hot loop), so
//! this module is the same integer arithmetic: direct form I with the carried partial sums
//! `s = b1 x1 + b2 x2 - a1 y1 - a2 y2 + 2^13` and `q = b2 x1 - a2 y1 + 2^13`, the step
//! `y = sat16((b0 x + s) >> 14)`, `s' = (b1 x + q) - a1 y`, `q' = b2 x - a2 y + 2^13` in `i64`
//! (every sum exact, so the bits of the specification), `Q15` sections in pairs (each sample
//! through both, two chains in flight), `CQ15` one section per pass with both components; the
//! history is moved only by the last two samples of a buffer. An SSE2 vector form has no
//! signed 32 x 32 -> 64-bit product (`pmuldq` is SSE4.1) and no 16-bit form of `-a1 = 32768`
//! for `pmaddwd`, and its product with the output lies on the recursion chain (K-biquad-8), so
//! there are no lane shuffles to save: the gain of this path is that it is compiled here, as the
//! explicit form of the level (R035), not that it is faster.

use sdrk_core::kernels::biquad::BiquadSample;
use sdrk_core::{CQ15, Error, Q15, Result, Sample};

/// The lengths of `input` and `output` must be equal.
#[inline(always)]
fn check_len(a: usize, b: usize) -> Result<()> {
    crate::util::check_len(a, b)
}

/// `f(x)` of every sample: from `input` to `output`, or in place if `input` is `None`.
#[inline(always)]
fn apply<T: Copy>(input: Option<&[T]>, output: &mut [T], mut f: impl FnMut(T) -> T) {
    match input {
        Some(input) => {
            for (o, x) in output.iter_mut().zip(input) {
                *o = f(*x);
            }
        }
        None => {
            for o in output.iter_mut() {
                *o = f(*o);
            }
        }
    }
}

/// `input` split at `n` (an empty tail if it is shorter).
#[inline(always)]
fn split<T>(input: Option<&[T]>, n: usize) -> (Option<&[T]>, Option<&[T]>) {
    match input {
        Some(x) => {
            let (a, b) = x.split_at(n.min(x.len()));
            (Some(a), Some(b))
        }
        None => (None, None),
    }
}

/// The rounding constant of `round_shift(acc, 14)`.
const ROUND: i64 = 1 << 13;

/// One Q15 component of one section: direct form I with the history `x1, x2, y1, y2` and two
/// carried partial sums, `s = b1 x1 + b2 x2 - a1 y1 - a2 y2 + 2^13` (the part of the next
/// accumulator that is known before the next input) and `q = b2 x1 - a2 y1 + 2^13` (the part
/// of the `s` after it that is known before the next output).
///
/// `y = sat16((b0 x + s) >> 14)` is `sat16(round_shift(b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2,
/// 14))` of the specification: the five products of 16-bit values sum to less than 2^33 in
/// magnitude, every sum is exact in `i64`, so the grouping does not change the value. It
/// changes the dependency chain from one output to the next to one product, a subtraction,
/// the addition of `b0 x` and the shift: the next `s` is `(b1 x + q) - a1 y`, with `y` in a
/// single term. The compiler regroups the terms of one expression (written as one sum, it
/// adds `a1 y1 + a2 y2` first and the rounding constant after the subtraction, three more
/// steps in the chain), but not across the iterations of the loop, so the carried sums keep
/// their grouping.
///
/// The step needs only `s` and `q`. The history `x1, x2, y1, y2` is the caller's state; it
/// is kept up to date only by the steps of the last two samples of a buffer
/// ([`Df1::step_tracked`]), so that the loop does not move it every sample (on wasm32 every
/// move is an instruction).
#[derive(Clone, Copy)]
pub(crate) struct Df1 {
    x1: i64,
    x2: i64,
    y1: i64,
    y2: i64,
    s: i64,
    q: i64,
}

impl Df1 {
    #[inline(always)]
    fn new(c: &[i64; 5], [x1, x2, y1, y2]: [i64; 4]) -> Df1 {
        let [_, b1, b2, a1, a2] = *c;
        Df1 {
            x1,
            x2,
            y1,
            y2,
            s: b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2 + ROUND,
            q: b2 * x1 - a2 * y1 + ROUND,
        }
    }

    #[inline(always)]
    fn history(&self) -> [i64; 4] {
        [self.x1, self.x2, self.y1, self.y2]
    }

    /// One sample; the history is left behind (see [`Df1::step_tracked`]).
    #[inline(always)]
    fn step(&mut self, c: &[i64; 5], x: i64) -> i64 {
        let [b0, b1, b2, a1, a2] = *c;
        let y = ((b0 * x + self.s) >> 14).clamp(-32768, 32767);
        self.s = (b1 * x + self.q) - a1 * y;
        self.q = b2 * x - a2 * y + ROUND;
        y
    }

    /// [`Df1::step`] that also moves the history; the last two samples of a buffer take it,
    /// so that the history is that of the last two samples afterwards (or, after a shorter
    /// buffer, moved on by its samples).
    #[inline(always)]
    fn step_tracked(&mut self, c: &[i64; 5], x: i64) -> i64 {
        let y = self.step(c, x);
        self.x2 = self.x1;
        self.y2 = self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

/// One section of a Q15 sample type (`Q15`, `CQ15`): direct form I, the state as `i64`.
pub(crate) trait Q15Section: Sample + BiquadSample<Coef = i16> {
    /// Whether the cascade runs two sections per pass: `Q15` has one dependency chain per
    /// section, so a pair keeps two in flight; `CQ15` already has two (its components).
    const PAIRED: bool;
    type State: Copy;

    fn load(c: &[i64; 5], hist: &[Self]) -> Option<Self::State>;
    fn store(state: &Self::State, hist: &mut [Self]);
    /// One sample; the history is complete only after [`Q15Section::step_tracked`] of the
    /// last two samples.
    fn step(c: &[i64; 5], state: &mut Self::State, x: Self) -> Self;
    /// One sample that moves the history (the last two samples of a buffer).
    fn step_tracked(c: &[i64; 5], state: &mut Self::State, x: Self) -> Self;
}

/// An `i64` that holds an `i16` (the output of `sat16`).
#[inline(always)]
#[allow(clippy::cast_possible_truncation, reason = "the value is within i16")]
fn to_i16(v: i64) -> i16 {
    v as i16
}

impl Q15Section for Q15 {
    const PAIRED: bool = true;
    type State = Df1;

    #[inline]
    fn load(c: &[i64; 5], hist: &[Q15]) -> Option<Df1> {
        let [x1, x2, y1, y2] = *hist else { return None };
        Some(Df1::new(c, [x1, x2, y1, y2].map(|v| i64::from(v.0))))
    }

    #[inline]
    fn store(state: &Df1, hist: &mut [Q15]) {
        for (h, v) in hist.iter_mut().zip(state.history()) {
            *h = Q15(to_i16(v));
        }
    }

    #[inline(always)]
    fn step(c: &[i64; 5], state: &mut Df1, x: Q15) -> Q15 {
        Q15(to_i16(state.step(c, i64::from(x.0))))
    }

    #[inline(always)]
    fn step_tracked(c: &[i64; 5], state: &mut Df1, x: Q15) -> Q15 {
        Q15(to_i16(state.step_tracked(c, i64::from(x.0))))
    }
}

impl Q15Section for CQ15 {
    const PAIRED: bool = false;
    type State = [Df1; 2];

    #[inline]
    fn load(c: &[i64; 5], hist: &[CQ15]) -> Option<[Df1; 2]> {
        let [x1, x2, y1, y2] = *hist else { return None };
        let h = [x1, x2, y1, y2];
        Some([
            Df1::new(c, h.map(|v| i64::from(v.re.0))),
            Df1::new(c, h.map(|v| i64::from(v.im.0))),
        ])
    }

    #[inline]
    fn store(state: &[Df1; 2], hist: &mut [CQ15]) {
        let [re, im] = state;
        for ((h, r), i) in hist.iter_mut().zip(re.history()).zip(im.history()) {
            *h = CQ15 {
                re: Q15(to_i16(r)),
                im: Q15(to_i16(i)),
            };
        }
    }

    #[inline(always)]
    fn step(c: &[i64; 5], state: &mut [Df1; 2], x: CQ15) -> CQ15 {
        let [re, im] = state;
        CQ15 {
            re: Q15(to_i16(re.step(c, i64::from(x.re.0)))),
            im: Q15(to_i16(im.step(c, i64::from(x.im.0)))),
        }
    }

    #[inline(always)]
    fn step_tracked(c: &[i64; 5], state: &mut [Df1; 2], x: CQ15) -> CQ15 {
        let [re, im] = state;
        CQ15 {
            re: Q15(to_i16(re.step_tracked(c, i64::from(x.re.0)))),
            im: Q15(to_i16(im.step_tracked(c, i64::from(x.im.0)))),
        }
    }
}

/// `f(x, tracked)` of every sample, `tracked` being `true` for the last two only: from
/// `input` to `output`, or in place in `output` if `input` is `None`.
#[inline(always)]
fn apply_tracked<T: Copy>(input: Option<&[T]>, output: &mut [T], mut f: impl FnMut(T, bool) -> T) {
    let (head, tail) = output.split_at_mut(output.len().saturating_sub(2));
    let (xh, xt) = split(input, head.len());
    apply(xh, head, |x| f(x, false));
    apply(xt, tail, |x| f(x, true));
}

pub(crate) fn cascade_q15<T: Q15Section>(
    coefs: &[[i16; 5]],
    hist: &mut [T],
    input: &[T],
    output: &mut [T],
) -> Result<()> {
    check_len(input.len(), output.len())?;
    let internal = || Error::Internal("biquad history");
    let per = if T::PAIRED { 2 } else { 1 };
    for (j, (c, h)) in coefs.chunks(per).zip(hist.chunks_mut(4 * per)).enumerate() {
        let src = (j == 0).then_some(input);
        match c {
            [a, b] => {
                let (ca, cb) = (a.map(i64::from), b.map(i64::from));
                let (ha, hb) = h.split_at_mut(4.min(h.len()));
                let mut sa = T::load(&ca, ha).ok_or_else(internal)?;
                let mut sb = T::load(&cb, hb).ok_or_else(internal)?;
                apply_tracked(src, output, |x, tracked| {
                    if tracked {
                        let y = T::step_tracked(&ca, &mut sa, x);
                        T::step_tracked(&cb, &mut sb, y)
                    } else {
                        let y = T::step(&ca, &mut sa, x);
                        T::step(&cb, &mut sb, y)
                    }
                });
                T::store(&sa, ha);
                T::store(&sb, hb);
            }
            [a] => {
                let ca = a.map(i64::from);
                let mut sa = T::load(&ca, h).ok_or_else(internal)?;
                apply_tracked(src, output, |x, tracked| {
                    if tracked {
                        T::step_tracked(&ca, &mut sa, x)
                    } else {
                        T::step(&ca, &mut sa, x)
                    }
                });
                T::store(&sa, h);
            }
            _ => return Err(internal()),
        }
    }
    Ok(())
}
