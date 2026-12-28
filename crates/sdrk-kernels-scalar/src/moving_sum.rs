//! Scalar implementation of `moving_sum`: the call cut at the segment starts, each start the sum of
//! its window in eight partial sums, the sums after it the recursion of the contract.
//!
//! The ring of the state is indexed by the position in the segment, so one run of a segment reads
//! the samples that leave the window from consecutive values and writes its inputs over them.

use core::ops::{Add, Div, Sub};

use crate::Scalar;
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumParts, MovingSumState};
use sdrk_core::{C32, Error, Progress, Result, Sample};

/// The arithmetic of the kernel: per component, one rounding per operation.
trait Term: Sample + Add<Output = Self> + Sub<Output = Self> + Div<f32, Output = Self> {
    /// Whether [`update`] moves the inputs into the ring after the sums (K-moving_sum-8).
    const RING_AFTER: bool;
}
impl Term for f32 {
    const RING_AFTER: bool = true;
}
impl Term for C32 {
    const RING_AFTER: bool = false;
}

/// The sum of a window at a segment start: `newest`, then `older` (oldest first) from its end.
///
/// The samples of a block of eight stay in their order: value `r` of `acc` is the partial sum
/// `(8 - r) mod 8` of the contract. A partial sum starts at `+0.0` and is never `-0.0`, so the
/// zeros that fill up the oldest block change none.
#[inline]
fn formed_anew<T: Term>(newest: T, older: &[T]) -> T {
    let mut acc = [T::ZERO; 8];
    let [first, ..] = &mut acc;
    *first = *first + newest;
    let (oldest, blocks) = older.as_rchunks::<8>();
    for block in blocks.iter().rev() {
        for (a, x) in acc.iter_mut().zip(block) {
            *a = *a + *x;
        }
    }
    for (a, x) in acc.iter_mut().rev().zip(oldest.iter().rev()) {
        *a = *a + *x;
    }
    let [a0, a7, a6, a5, a4, a3, a2, a1] = acc;
    let (s0, s1, s2, s3) = (a0 + a4, a1 + a5, a2 + a6, a3 + a7);
    (s0 + s2) + (s1 + s3)
}

/// The sums of a run inside a segment: `leaving` holds the samples that leave the window and takes
/// the inputs in their place; `write` gets every sum.
#[inline]
fn update<T: Term>(sum: T, x: &[T], leaving: &mut [T], out: &mut [T], write: impl Fn(T) -> T) -> T {
    if T::RING_AFTER {
        let sum = sums(sum, x, leaving, out, write);
        leaving.copy_from_slice(x);
        return sum;
    }
    let mut sum = sum;
    for ((x, old), o) in x.iter().zip(leaving).zip(out) {
        sum = (sum + *x) - *old;
        *old = *x;
        *o = write(sum);
    }
    sum
}

/// The sums of [`update`] alone. A function of its own: the copy of the ring is a call on wasm32,
/// and with the sum alive across it the loop keeps the sum on the stack (K-moving_sum-8).
#[inline(never)]
fn sums<T: Term>(sum: T, x: &[T], leaving: &[T], out: &mut [T], write: impl Fn(T) -> T) -> T {
    let mut sum = sum;
    for ((x, old), o) in x.iter().zip(leaving).zip(out) {
        sum = (sum + *x) - *old;
        *o = write(sum);
    }
    sum
}

/// [`update`] without an output.
#[inline]
fn skip<T: Term>(sum: T, x: &[T], leaving: &mut [T]) -> T {
    let mut sum = sum;
    for (x, old) in x.iter().zip(leaving) {
        sum = (sum + *x) - *old;
        *old = *x;
    }
    sum
}

/// The whole call, whose outputs fill `output`; `write` turns a sum into an output.
#[inline]
fn run<T: Term>(
    p: &mut MovingSumParts<'_, T>,
    input: &[T],
    output: &mut [T],
    write: impl Fn(T) -> T + Copy,
) -> Result<()> {
    const RANGE: Error = Error::Internal("moving sum range");
    let (mut x, mut out) = (input, output);
    let mut sum = *p.sum;
    while let Some(&newest) = x.first() {
        let at = *p.position;
        // The inputs of this step: a segment start alone, else at `d = 1` the rest of the
        // segment, else at most the inputs up to the next output.
        let most = match (at, p.decimation) {
            (0, _) => 1,
            (_, 1) => p.hist.len() - at,
            _ => (p.hist.len() - at).min(*p.countdown + 1),
        };
        let n = x.len().min(most);
        let (now, rest) = x.split_at_checked(n).ok_or(RANGE)?;
        x = rest;
        let next = if at > 0 && p.decimation == 1 {
            let leaving = p.hist.get_mut(at..at + n).ok_or(RANGE)?;
            let (o, rest) = out.split_at_mut_checked(n).ok_or(RANGE)?;
            out = rest;
            sum = update(sum, now, leaving, o, write);
            0
        } else {
            sum = if at == 0 {
                let (first, older) = p.hist.split_first_mut().ok_or(RANGE)?;
                *first = newest;
                formed_anew(newest, older)
            } else {
                skip(sum, now, p.hist.get_mut(at..at + n).ok_or(RANGE)?)
            };
            if let Some(left) = p.countdown.checked_sub(n) {
                left
            } else {
                let (o, rest) = out.split_first_mut().ok_or(RANGE)?;
                *o = write(sum);
                out = rest;
                p.decimation - 1
            }
        };
        *p.countdown = next;
        *p.position = if at + n == p.hist.len() { 0 } else { at + n };
    }
    *p.sum = sum;
    Ok(())
}

macro_rules! impl_moving_sum {
    ($($t:ty),*) => {$(
        impl MovingSum<$t> for Scalar {
            #[inline]
            fn moving_sum<S: AsRef<[$t]> + AsMut<[$t]>>(
                &self,
                state: &mut MovingSumState<$t, S>,
                input: &[$t],
                output: &mut [$t],
            ) -> Result<Progress> {
                const RANGE: Error = Error::Internal("moving sum range");
                let done = state.progress(input.len(), output.len());
                let input = input.get(..done.consumed).ok_or(RANGE)?;
                let output = output.get_mut(..done.produced).ok_or(RANGE)?;
                let p = &mut state.parts_mut();
                // At most 65 536, exact in `f32`.
                let length = p.hist.len() as f32;
                match p.output {
                    MovingSumOutput::Sum => run(p, input, output, |s| s)?,
                    MovingSumOutput::Mean => run(p, input, output, |s| s / length)?,
                }
                Ok(done)
            }
        }
    )*};
}
impl_moving_sum!(f32, C32);
