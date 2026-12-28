//! Reference implementation of `differential_detect`: the formula of the contract in `f32`, one
//! step at a time, each step into the history after its outputs.

use crate::Reference;
use crate::error::{Error, Result};
use crate::kernels::check_len;
use crate::kernels::differential::{DifferentialDetect, DifferentialState};
use crate::types::C32;

impl DifferentialDetect<C32> for Reference {
    fn differential_detect<S: AsRef<[C32]> + AsMut<[C32]>>(
        &self,
        state: &mut DifferentialState<S>,
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()> {
        check_len(input.len(), output.len())?;
        let width = state.width();
        if !input.len().is_multiple_of(width) {
            return Err(Error::LengthMismatch {
                expected: input.len().next_multiple_of(width),
                got: input.len(),
            });
        }
        for (step, out) in input.chunks(width).zip(output.chunks_mut(width)) {
            for ((o, x), p) in out.iter_mut().zip(step).zip(state.history().0) {
                let (rr, ii) = (x.re * p.re, x.im * p.im);
                let (ir, ri) = (x.im * p.re, x.re * p.im);
                *o = C32::new(rr + ii, ir - ri);
            }
            state.load(step)?;
        }
        Ok(())
    }
}
