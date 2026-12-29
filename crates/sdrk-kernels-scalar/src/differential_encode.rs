//! Scalar implementation of `differential_encode`.

use super::block::{self, LANES_32};
use crate::Scalar;
use sdrk_core::kernels::differential_encode::{DifferentialEncode, DifferentialEncodeState};
use sdrk_core::{C32, Result};

/// Runs per block: four runs of [`LANES_32`] samples (K-differential_encode-4).
const RUNS: usize = 4;

impl DifferentialEncode<C32> for Scalar {
    #[inline]
    fn differential_encode<S: AsRef<[C32]> + AsMut<[C32]>, R: AsRef<[C32]>>(
        &self,
        state: &mut DifferentialEncodeState<S, R>,
        tags: &[u32],
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()> {
        state.encode_with(tags, input, output, products, |x, p, out| {
            products(x, p, out);
            p.copy_from_slice(out);
        })
    }
}

/// `out = p x` of every sample, the four products before the difference and the sum.
fn products(x: &[C32], p: &[C32], out: &mut [C32]) {
    block::zip::<_, _, _, RUNS, LANES_32>(x, p, out, |x: C32, p: C32| {
        let (rr, ii) = (p.re * x.re, p.im * x.im);
        let (ri, ir) = (p.re * x.im, p.im * x.re);
        C32::new(rr - ii, ri + ir)
    });
}
