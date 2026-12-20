//! `agc` `C32`.
//!
//! The gain is a recursion over the samples, so only what does not depend on it is vectorized:
//! the magnitudes `|x|` of a vector of samples before the recursion and the products `y = g x`
//! after it, in one loop with the recursion over the same samples (O5, D3361), so that the vector
//! work of a vector runs in the shadow of the recursion's chain of dependent operations. The
//! recursion is the one of `sdrk_core` ([`AgcState::<C32>::gains_with`]), which takes the output
//! level as `g |x|`; the square root is correctly rounded on every level and the sums have no
//! fused multiply-add, so the values are those of the scalar bit for bit.
//!
//! Every level runs this loop, AArch64 (`neon`) included (D3362; the switch of D335 to the
//! scalar there is removed). `CQ15` stays with the scalar in the facade.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::agc::{Agc, AgcState};
use sdrk_core::{C32, Result};

use crate::Simd;
use crate::level::dispatch;
use crate::util::check_len;

/// `sqrt(re*re + im*im)` of one vector of `2 l` interleaved floats into `l` magnitudes, the
/// operations of the scalar (see `mag`); returns the sums of the squares.
#[inline(always)]
fn mag_vector<S: SimdToken>(simd: S, i: &[f32], m: &mut [f32]) -> S::f32s {
    let l = S::f32s::LEN;
    let (a, b) = i.split_at(l);
    let a = S::f32s::from_slice(simd, a);
    let b = S::f32s::from_slice(simd, b);
    let (sa, sb) = (a * a, b * b);
    let sum = sa.unzip_low(sb) + sa.unzip_high(sb);
    sum.sqrt().store_slice(m);
    sum
}

/// `y = g x` for one vector of `l` gains and `2 l` interleaved floats.
#[inline(always)]
fn scale_vector<S: SimdToken>(simd: S, g: &[f32], i: &[f32], o: &mut [f32]) {
    let l = S::f32s::LEN;
    let g = S::f32s::from_slice(simd, g);
    let (a, b) = i.split_at(l);
    let (oa, ob) = o.split_at_mut(l);
    (S::f32s::from_slice(simd, a) * g.zip_low(g)).store_slice(oa);
    (S::f32s::from_slice(simd, b) * g.zip_high(g)).store_slice(ob);
}

/// The root of the scalar rest of [`agc_f32`], the same bits as `sdrk_core::num::sqrt_f32`.
/// Outside wasm32 it is `libm::sqrtf` (inline assembly on x86-64 and AArch64), which the
/// compiler does not vectorize: with the vectorizable `f32::sqrt` of `sqrt_f32` (feature `std`
/// of `sdrk-core`) it turns the rest of fewer than a vector into a vector loop of its own,
/// whose registers cost spills in the recursion inlined into the same function (`avx2`,
/// `znver3` / `alderlake`, whole-loop: 14.22 / 16.24 instead of 13.18 / 14.47 cycles per
/// sample). On wasm32 `libm` is software, and `sqrt_f32` was vectorizable there before.
#[inline(always)]
fn tail_sqrt(x: f32) -> f32 {
    #[cfg(not(target_arch = "x86_64"))]
    {
        sdrk_core::num::sqrt_f32(x)
    }
    #[cfg(target_arch = "x86_64")]
    {
        libm::sqrtf(x)
    }
}

/// The recursion with the minimum and the maximum of the caller (the operands are never NaN and
/// never two zeros, so `f32::min` and `f32::max` with their NaN rule are not needed) as a compare
/// and a branch over a move, the form of the scalar's code (D3361): `if a > b { b } else { a }`
/// and `if a < b { b } else { a }`, the side that returns the limit `b` through [`kept`]. The
/// limits of the gain bind rarely, and a `minss` / `maxss` of them sat on the chain of the gain
/// at the end of every step (the clamp to `g_max` that all three updates end with; four cycles
/// on the Intel models). The minimum also limits the divisor of the attack to `hi`, as a branch
/// there as well (the scalar's `if level > hi { hi } else { level }` is a branch in
/// Cranelift's code and a `minss` on x86-64); `sse2`, cachegrind: 0.25 mispredictions per sample
/// against 0.30 of the scalar.
///
/// On wasm32 Cranelift turns only the form `if a < b { a } else { b }` into `minss` (and its
/// mirror into `maxss`), every other select of two floats into a compare and a branch over a
/// move; on x86-64 LLVM makes a `minss` / `maxss` of every such select unless one side cannot be
/// executed speculatively ([`kept`]). On AArch64 LLVM, with the plain value, turns the whole
/// step into selects (`fcsel`): every sample then computes all three updates, both divisions
/// included, and the attack's division sits on the chain of the gain (`neon`, simulated cycles
/// per sample on `cortex-a72` / `cortex-a76`: 46.86 / 31.57 against 24.63 / 16.45 of the
/// scalar); with [`kept`] the step keeps its branches (D3362).
#[inline(always)]
fn gains_level(
    state: &mut AgcState<C32>,
    mag: &[f32],
    gains: &mut [f32],
    positive: bool,
) -> Result<()> {
    state.gains_with(
        mag,
        gains,
        positive,
        // Eight gains per pass on AArch64 (32 floating-point registers), four elsewhere (the
        // 16 of x86-64): the form of the backend's target (O6b moved the choice out of the
        // scalar code).
        cfg!(target_arch = "aarch64"),
        |a, b| if a > b { kept(b) } else { a },
        |a, b| if a < b { kept(b) } else { a },
    )
}

/// `v` on the rare side of a limit test, as a value that LLVM does not execute speculatively, so
/// that the side of a branch that returns it stays a branch. On x86-64 through
/// [`core::hint::black_box`]: the value goes through the stack only when the limit binds (an
/// empty `asm!` block in a register until O9, D3647; `agc` at `avx2` 7.41 / 16.55 against
/// 15.19 / 16.51 cycles per sample, the other x86 levels within 0.4 %; the 7.41 on `znver3` was
/// the lost dependency of an eliminated `vmovaps` on the chain of the gain, corrected by D3660
/// of O10 to 15.36, against which the run-time build takes 15.46). On AArch64 the empty
/// `asm!` block in a `v` register stays (open item IDOC-1, D3647): `black_box` cost 22.31 /
/// 13.41 against 21.99 / 13.11 cycles per sample on `cortex-a72` / `cortex-a76` (CI run
/// 49164156615, +1.5 % / +2.2 %), the value itself, which LLVM turns into a select on the chain
/// of the recursion, 46.86 / 31.57 (CI run 49172551766). On wasm32, where Cranelift keeps the
/// branch, the value itself.
#[inline(always)]
fn kept(v: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        core::hint::black_box(v)
    }
    #[cfg(target_arch = "aarch64")]
    {
        kept_asm::keep(v)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        v
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod kept_asm {
    use core::arch::asm;

    /// `v` through an empty `asm!` block in a `v` register.
    #[inline(always)]
    pub(super) fn keep(v: f32) -> f32 {
        let mut r = v;
        // SAFETY: an empty block: no instruction, no memory, stack or flags.
        unsafe {
            asm!(
                "/* {r:s} */",
                r = inout(vreg) r,
                options(nomem, nostack, preserves_flags)
            );
        };
        r
    }
}

/// The most lanes of an `f32` vector of a level (AVX-512).
const MAX_LANES: usize = 16;

/// One loop over the vectors of the input: per iteration the magnitudes of one vector of
/// samples, the recursion over them and the products, so that the vector work of a sample
/// runs in the shadow of the recursion of the samples before it (the recursion is one chain of
/// dependent operations per sample; in separate passes the vector work added to it). The rest
/// of fewer than a vector of samples is scalar.
#[inline(always)]
fn agc_f32<S: SimdToken>(
    simd: S,
    state: &mut AgcState<C32>,
    input: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let l = S::f32s::LEN;
    let mut mag = [0.0_f32; MAX_LANES];
    let mut gains = [0.0_f32; MAX_LANES];
    let (mag, _) = mag.split_at_mut(l.min(MAX_LANES));
    let (gains, _) = gains.split_at_mut(l.min(MAX_LANES));
    let whole = input.len() - input.len() % (2 * l);
    let (xv, xr) = input.split_at(whole);
    let (ov, or) = out.split_at_mut(whole);
    let zero = S::f32s::splat(simd, 0.0);
    for (i, o) in xv.chunks_exact(2 * l).zip(ov.chunks_exact_mut(2 * l)) {
        let sum = mag_vector(simd, i, mag);
        gains_level(state, mag, gains, sum.simd_gt(zero).all_true())?;
        scale_vector(simd, gains, i, o);
    }
    let n = xr.len() / 2;
    let (mag, _) = mag.split_at_mut(n.min(l));
    let (gains, _) = gains.split_at_mut(n.min(l));
    let mut positive = true;
    for (m, x) in mag.iter_mut().zip(xr.chunks_exact(2)) {
        if let [re, im] = *x {
            let sum = re * re + im * im;
            positive &= sum > 0.0;
            *m = tail_sqrt(sum);
        }
    }
    gains_level(state, mag, gains, positive)?;
    for ((o, x), &g) in or
        .chunks_exact_mut(2)
        .zip(xr.chunks_exact(2))
        .zip(gains.iter())
    {
        if let ([o0, o1], &[re, im]) = (o, x) {
            *o0 = g * re;
            *o1 = g * im;
        }
    }
    Ok(())
}

impl Agc<C32> for Simd {
    fn agc(&self, state: &mut AgcState<C32>, input: &[C32], output: &mut [C32]) -> Result<()> {
        check_len(input.len(), output.len())?;
        let x: &[f32] = bytemuck::cast_slice(input);
        let y: &mut [f32] = bytemuck::cast_slice_mut(output);
        dispatch!(simd => agc_f32(simd, state, x, y))
    }
}
