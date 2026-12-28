//! Reference implementation of `moving_sum`: the formula of the contract in `f32`, one input at a
//! time, the class of the kernel being bit-exact.

use core::ops::{Add, Div, Sub};

use crate::Reference;
use crate::error::{Error, Result};
use crate::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use crate::timing::Progress;
use crate::types::{C32, Sample};

/// `(sum of the window)` in the order of a segment start: `newest`, then `older` from its end.
fn formed_anew<T: Sample + Add<Output = T>>(newest: T, older: &[T]) -> T {
    let mut acc = [T::ZERO; 8];
    for (i, x) in core::iter::once(&newest)
        .chain(older.iter().rev())
        .enumerate()
    {
        for (k, a) in acc.iter_mut().enumerate() {
            if k == i % 8 {
                *a = *a + *x;
            }
        }
    }
    let [a0, a1, a2, a3, a4, a5, a6, a7] = acc;
    let (s0, s1, s2, s3) = (a0 + a4, a1 + a5, a2 + a6, a3 + a7);
    (s0 + s2) + (s1 + s3)
}

fn run<T, S>(state: &mut MovingSumState<T, S>, input: &[T], output: &mut [T]) -> Result<Progress>
where
    T: Sample + Add<Output = T> + Sub<Output = T> + Div<f32, Output = T>,
    S: AsRef<[T]> + AsMut<[T]>,
{
    const POSITION: Error = Error::Internal("moving sum position");
    let p = state.parts_mut();
    let length = p.hist.len();
    let (mut consumed, mut produced) = (0, 0);
    for &x in input {
        if *p.countdown == 0 && produced == output.len() {
            break;
        }
        // Value 0 of the ring leaves the window at a segment start; the others are the inputs of
        // the segment before, in order.
        *p.sum = if *p.position == 0 {
            formed_anew(x, p.hist.get(1..).ok_or(POSITION)?)
        } else {
            (*p.sum + x) - *p.hist.get(*p.position).ok_or(POSITION)?
        };
        *p.hist.get_mut(*p.position).ok_or(POSITION)? = x;
        *p.position = (*p.position + 1) % length;
        consumed += 1;
        if *p.countdown == 0 {
            *output.get_mut(produced).ok_or(POSITION)? = match p.output {
                MovingSumOutput::Sum => *p.sum,
                MovingSumOutput::Mean => *p.sum / length as f32,
            };
            produced += 1;
            *p.countdown = p.decimation;
        }
        *p.countdown -= 1;
    }
    Ok(Progress { consumed, produced })
}

macro_rules! impl_moving_sum {
    ($($t:ty),*) => {$(
        impl MovingSum<$t> for Reference {
            fn moving_sum<S: AsRef<[$t]> + AsMut<[$t]>>(
                &self,
                state: &mut MovingSumState<$t, S>,
                input: &[$t],
                output: &mut [$t],
            ) -> Result<Progress> {
                run(state, input, output)
            }
        }
    )*};
}
impl_moving_sum!(f32, C32);
