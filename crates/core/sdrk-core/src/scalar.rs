//! Portable, optimised-scalar implementations of all kernels.

use crate::error::Result;
use crate::kernels::basic::Scale;
use crate::map_kernel;
use crate::types::{C32, CQ15, Q15};

/// The portable implementation of every kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct Scalar;

impl Scale<C32> for Scalar {
    fn scale(&self, input: &[C32], output: &mut [C32], gain: f32) -> Result<()> {
        map_kernel!(input, output, |x: C32| C32::new(x.re * gain, x.im * gain))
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
mod channelize;
mod constellation;
mod convert;
mod convert_out;
pub(crate) mod costas;
mod decim;
mod demod;
pub(crate) mod dot;
mod equalize;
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
/// `core::arch` for the `Q15` / `CQ15` scalars on x86-64 (`pmaddwd`, `vpmulhrsw`, the packs of
/// `deinterleave`) and the AVX-512 `mag_sq` of IO1-7 (the maintainer's decision D3017; D3101 to
/// D3103).
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, reason = "x86 intrinsics of the Q15 scalars, D3017")]
mod q15_x86;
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
    use crate::num::q15_mul;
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
