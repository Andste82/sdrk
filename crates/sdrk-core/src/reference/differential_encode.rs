//! Reference implementation of `differential_encode`: the formula of the contract in `f32`, one
//! step at a time, each output step into the state before the next one.

use crate::Reference;
use crate::error::Result;
use crate::kernels::differential_encode::{
    DifferentialEncode, DifferentialEncodeState, FRAME_START,
};
use crate::types::C32;

impl DifferentialEncode<C32> for Reference {
    fn differential_encode<S: AsRef<[C32]> + AsMut<[C32]>, R: AsRef<[C32]>>(
        &self,
        state: &mut DifferentialEncodeState<S, R>,
        tags: &[u32],
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()> {
        state.check_call(tags, input.len(), output.len())?;
        let width = state.width();
        let mut tags = tags.iter();
        for (step, out) in input.chunks(width).zip(output.chunks_mut(width)) {
            if tags.next().is_some_and(|tag| tag & FRAME_START != 0) {
                state.reset();
            }
            for ((o, x), p) in out.iter_mut().zip(step).zip(state.last()) {
                let (rr, ii) = (p.re * x.re, p.im * x.im);
                let (ri, ir) = (p.re * x.im, p.im * x.re);
                *o = C32::new(rr - ii, ri + ir);
            }
            state.load(out)?;
        }
        Ok(())
    }
}
