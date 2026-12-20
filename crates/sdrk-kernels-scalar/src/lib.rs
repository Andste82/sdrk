//! Portable, optimised-scalar implementations of all kernels.
//!
//! Layer `kernels-scalar`, heap-free; of the project's crates it needs `sdrk-core` and `sdrk-io`
//! only. The base below the SIMD paths: `sdrk-kernels-simd` runs it for the remainder loops and
//! the levels without SIMD, and on targets without SIMD (microcontrollers included) it is the code.
#![no_std]
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::indexing_slicing
)]

#[cfg(test)]
extern crate std;

use sdrk_core::Result;
use sdrk_core::kernels::basic::Scale;
use sdrk_core::map_kernel;
use sdrk_core::{C32, CQ15, Q15};

/// The portable implementation of every kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct Scalar;

/// Samples per block of `scale` `C32` ([`block`], O6c).
const SCALE_C32_BLOCK: usize = 16;

impl Scale<C32> for Scalar {
    fn scale(&self, input: &[C32], output: &mut [C32], gain: f32) -> Result<()> {
        sdrk_core::kernels::check_len(input.len(), output.len())?;
        block::map::<_, _, SCALE_C32_BLOCK, { block::CONSECUTIVE }>(input, output, |x: C32| {
            C32::new(x.re * gain, x.im * gain)
        });
        Ok(())
    }
}

impl Scale<CQ15> for Scalar {
    fn scale(&self, input: &[CQ15], output: &mut [CQ15], gain: Q15) -> Result<()> {
        // `q15_mul` in `i32`: the product is at most 2^30 in magnitude, so the rounding cannot
        // overflow, and the result is at least -32768, so only 32768 (-1 * -1) needs the
        // saturation. The same values as `q15_mul`, in a form the compiler vectorizes.
        let g = i32::from(gain.0);
        let mul = |x: Q15| Q15(((i32::from(x.0) * g + (1 << 14)) >> 15).min(32767) as i16);
        map_kernel!(input, output, |x: CQ15| CQ15 {
            re: mul(x.re),
            im: mul(x.im),
        })
    }
}

mod agc;
mod auto_notch;
mod biquad;
mod block;
mod channelize;
mod constellation;
mod convert;
mod convert_out;
pub(crate) mod costas;
mod decim;
mod demod;
pub(crate) mod dot;
mod equalize;
mod examples;
mod fft;
mod filter;
mod fused;
mod halfband;
mod interp;
mod math;
pub(crate) mod mix;
pub(crate) mod modulate;
mod noise;
mod noise_blank;
mod preemph_limit;
mod rds;
mod scramble;
mod spectrum;
mod squelch;
mod stereo;
mod symbol_sync;
mod target;
mod xcorr;

#[cfg(test)]
mod tests {
    use super::*;
    use sdrk_core::num::q15_mul;
    use std::vec::Vec;

    #[test]
    fn scale_cq15_is_q15_mul_for_every_value() {
        let values: Vec<i16> = (i16::MIN..=i16::MAX).collect();
        let input: Vec<CQ15> = values
            .iter()
            .zip(values.iter().rev())
            .map(|(&re, &im)| CQ15 {
                re: Q15(re),
                im: Q15(im),
            })
            .collect();
        for gain in [
            i16::MIN,
            i16::MIN + 1,
            -12345,
            -1,
            0,
            1,
            16384,
            24064,
            i16::MAX,
        ] {
            // Odd lengths and offsets: the head and the tail of the vector loop.
            for (start, len) in [(0usize, input.len()), (1, 7), (3, 1000), (5, 0)] {
                let x = &input[start..start + len];
                let mut out = std::vec![CQ15::default(); len];
                Scalar
                    .scale(x, &mut out, Q15(gain))
                    .unwrap_or_else(|_| unreachable!());
                for (o, s) in out.iter().zip(x) {
                    assert_eq!(o.re, q15_mul(s.re, Q15(gain)), "{gain} {s:?}");
                    assert_eq!(o.im, q15_mul(s.im, Q15(gain)), "{gain} {s:?}");
                }
            }
        }
        let mut short = [CQ15::default(); 2];
        assert!(Scalar.scale(&input[..3], &mut short, Q15(1)).is_err());
    }
}
