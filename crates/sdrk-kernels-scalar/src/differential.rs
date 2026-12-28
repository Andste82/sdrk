//! Scalar implementation of `differential_detect`.

use super::block::{self, LANES_32};
use crate::Scalar;
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::{C32, Result};

/// Runs per block: four runs of [`LANES_32`] samples (K-differential_detect-2).
const RUNS: usize = 4;

impl DifferentialDetect<C32> for Scalar {
    #[inline]
    fn differential_detect<S: AsRef<[C32]> + AsMut<[C32]>>(
        &self,
        state: &mut DifferentialState<S>,
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()> {
        state.detect_with(input, output, conj_products, |x, p, out| {
            conj_products(x, p, out);
            p.copy_from_slice(x);
        })
    }
}

/// `out = x conj(p)` of every sample, the four products before the sum and the difference.
fn conj_products(x: &[C32], p: &[C32], out: &mut [C32]) {
    block::zip::<_, _, _, RUNS, LANES_32>(x, p, out, |x: C32, p: C32| {
        let (rr, ii) = (x.re * p.re, x.im * p.im);
        let (ir, ri) = (x.im * p.re, x.re * p.im);
        C32::new(rr + ii, ir - ri)
    });
}
