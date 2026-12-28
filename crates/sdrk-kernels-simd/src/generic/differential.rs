//! `differential_detect`, with the bits of the scalar on every level: `x conj(p)`, the four
//! products first, then `re = xr pr + xi pi` and `im = xi pr - xr pi`, one rounding each and
//! nothing fused (K-differential_detect-1).
//!
//! The state cuts a call into runs of inputs and the samples one lag before them
//! ([`DifferentialState::detect_with`]); [`detect`] is one run, the whole of it in
//! [`whole_zip_token`]: groups of eight steps (two on NEON, four on SIMD128), single steps and
//! an overlapping last step. A step loads the samples of two vectors split into real and imaginary parts:
//! SSE2 and SIMD128 with the zips of the token (this file), AVX2 and AVX-512 with the shuffles
//! within the 128-bit lanes of 256-bit vectors; NEON those of four vectors with `ld4` and `st4`.
//! SSE4.2 multiplies the interleaved samples of one vector instead.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::{C32, Result};

use crate::Simd;
use crate::generic::math::whole_zip_token;
use crate::generic::mix::{Portable, Split};
use crate::level::dispatch_fn;

/// `x conj(p)` of one vector of each part.
#[inline(always)]
pub(crate) fn conj_mul<V>(xr: V, xi: V, pr: V, pi: V) -> (V, V)
where
    V: Copy + core::ops::Mul<Output = V> + core::ops::Add<Output = V> + core::ops::Sub<Output = V>,
{
    (xr * pr + xi * pi, xi * pr - xr * pi)
}

/// `x conj(p)` of one sample, for the runs shorter than one step.
#[inline(always)]
pub(crate) fn conj_mul_sample([xr, xi]: [f32; 2], [pr, pi]: [f32; 2]) -> [f32; 2] {
    let (re, im) = conj_mul(xr, xi, pr, pi);
    [re, im]
}

/// One step of two vectors split by `split`: `out = x conj(p)`.
#[inline(always)]
pub(crate) fn split_step<S: SimdToken, L: Split<S>>(
    simd: S,
    split: L,
    x: &[[f32; 2]],
    p: &[[f32; 2]],
    out: &mut [[f32; 2]],
) {
    let (xr, xi) = split.load(simd, x.as_flattened());
    let (pr, pi) = split.load(simd, p.as_flattened());
    let (re, im) = conj_mul(xr, xi, pr, pi);
    split.store(simd, re, im, out.as_flattened_mut());
}

/// `out = x conj(p)` of a whole run at the level of `simd`.
#[inline(always)]
fn detect<S: SimdToken>(simd: S, x: &[[f32; 2]], p: &[[f32; 2]], out: &mut [[f32; 2]]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        // Also at AVX-512, whose level answers for AVX2 (K-differential_detect-3).
        if let Some(t) = level.as_avx2() {
            return crate::x86::differential::detect_avx2(t, x, p, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::differential::detect_sse4_2(t, x, p, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::differential::detect_neon(t, x, p, out);
    }
    let _ = level;
    whole_zip_token(
        S::f32s::LEN,
        // LLVM writes out four steps on wasm32 and keeps eight as a loop.
        if cfg!(target_arch = "wasm32") { 4 } else { 8 },
        x,
        p,
        out,
        |x, p, o| split_step(simd, Portable, x, p, o),
        conj_mul_sample,
    );
}

dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_detect(x: &[[f32; 2]], p: &[[f32; 2]], out: &mut [[f32; 2]]) => detect);

impl DifferentialDetect<C32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn differential_detect<S: AsRef<[C32]> + AsMut<[C32]>>(
        &self,
        state: &mut DifferentialState<S>,
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()> {
        state.detect_with(input, output, |x, p, out| {
            run_detect(
                bytemuck::cast_slice(x),
                bytemuck::cast_slice(p),
                bytemuck::cast_slice_mut(out),
            );
        })
    }
}
