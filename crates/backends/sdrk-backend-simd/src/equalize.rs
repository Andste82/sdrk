//! `dot_complex` `C32` and `equalize` (M43).
//!
//! `dot_complex` is bit-exact: the vector lanes are the eight partial sums of the contract
//! (`docs/kernels.md`), each fed in the order of the scalar, and the final tree is the one of
//! the contract. A block of eight samples (sixteen floats of `x` and of `w`) is split into its
//! real and imaginary parts, the products are formed per lane in the order of the contract
//! (`x.re w.re - x.im w.im`, `x.re w.im + x.im w.re`, no fused multiply-add) and added to the
//! lane of their partial sum. The samples after the last whole block are copied into a
//! zero-padded block: a zero sample with a zero weight gives the product `+0`, and adding `+0`
//! to a partial sum does not change it (a partial sum that starts at `+0` is never `-0` under
//! round-to-nearest), so the bits are those of the scalar.
//!
//! - Generic code (SSE2, SSE4.2, SIMD128 and the scalar level): two 128-bit vectors per
//!   component, partial sums 0 to 3 and 4 to 7; `deinterleave` of two vectors of interleaved
//!   samples gives the parts of four samples in order.
//! - NEON (`neon` below, O16): the same lanes and the same products, but each half of a block
//!   is one `ld2` (`vld2q_f32`), which loads four interleaved samples split into their parts,
//!   instead of two loads and `uzp1` / `uzp2` (on `cortex-a72` the permutes share the
//!   floating-point pipes with the products).
//! - AVX2 and AVX-512 (one path, `x86` below): one 256-bit vector per component.
//!   `_mm256_shuffle_ps` splits the parts within each 128-bit half (one shuffle per part
//!   instead of the two permutations of a full deinterleave), so the lanes hold the samples
//!   `0 1 4 5 2 3 6 7` of the block; the lanes are put back in the order of the partial sums
//!   before the tree. AVX-512 has no wider form: sixteen samples per vector would need sixteen
//!   partial sums, and the contract fixes eight.
//!
//! `equalize` has a loop of its own at every level ([`eq`], O8, D3572, superseding D841): the
//! filter of the linear path keeps the order of the eight partial sums of `dot_complex` in
//! registers instead of a dispatched call per symbol, the step and the decision run on vectors
//! of the two components, the joint path calls the `dot_complex` of the level.

use fearless_simd::{Simd as SimdToken, f32x4, prelude::*};
use sdrk_core::kernels::dot::{DOT_COMPLEX_PARTIALS, DotComplex};
use sdrk_core::kernels::equalize::{Equalize, EqualizeState};
use sdrk_core::{C32, Result};

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

mod eq;

/// Floats of `x` (and of `w`) per block: eight interleaved samples.
const BLOCK: usize = 2 * DOT_COMPLEX_PARTIALS;

/// The partial sums of one component, in the order of the contract.
type Partials = [f32; DOT_COMPLEX_PARTIALS];

/// The final tree of the contract: `s[k] = a[k] + a[k + 4]`, `t[k] = s[k] + s[k + 2]`,
/// `t[0] + t[1]`.
#[inline(always)]
fn tree(a: Partials) -> f32 {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let (s0, s1, s2, s3) = (a0 + a4, a1 + a5, a2 + a6, a3 + a7);
    (s0 + s2) + (s1 + s3)
}

/// The zero-padded block of the samples after the last whole block (`rest` has fewer than
/// [`BLOCK`] floats).
#[inline(always)]
fn padded(rest: &[f32]) -> [f32; BLOCK] {
    let mut b = [0.0f32; BLOCK];
    for (d, &s) in b.iter_mut().zip(rest) {
        *d = s;
    }
    b
}

/// Adds the products of one block to the partial sums: `acc[0]`/`acc[1]` the real/imaginary
/// parts of the partial sums 0 to 3, `acc[2]`/`acc[3]` those of 4 to 7.
#[inline(always)]
fn block_generic<S: SimdToken>(
    simd: S,
    acc: &mut [f32x4<S>; 4],
    x: &[f32; BLOCK],
    w: &[f32; BLOCK],
) {
    let (xq, _) = x.as_chunks::<8>();
    let (wq, _) = w.as_chunks::<8>();
    // Each half of the block (the partial sums 0 to 3, then 4 to 7) loads its own four
    // vectors.
    for (pair, (xh, wh)) in acc.chunks_exact_mut(2).zip(xq.iter().zip(wq)) {
        let (xl, xh) = xh.split_at(4);
        let (wl, wh) = wh.split_at(4);
        let (xa, xb) = (f32x4::from_slice(simd, xl), f32x4::from_slice(simd, xh));
        let (wa, wb) = (f32x4::from_slice(simd, wl), f32x4::from_slice(simd, wh));
        let (xr, xi) = simd.deinterleave_f32x4(xa, xb);
        let (wr, wi) = simd.deinterleave_f32x4(wa, wb);
        if let [re, im] = pair {
            *re += xr * wr - xi * wi;
            *im += xr * wi + xi * wr;
        }
    }
}

/// `dot_complex` with the generic vectors (see the module documentation).
#[inline(always)]
fn dot_complex_generic<S: SimdToken>(simd: S, x: &[f32], w: &[f32]) -> (Partials, Partials) {
    let zero = f32x4::splat(simd, 0.0);
    let (xb, xr) = x.as_chunks::<BLOCK>();
    let (wb, wr) = w.as_chunks::<BLOCK>();
    // The zero-padded last block is built before the sums are: its copies can be calls
    // (`memory.copy`, `memory.fill` on wasm32), and Cranelift keeps a vector that lives across a
    // call in memory, which on SIMD128 moved the four sums through the stack in every iteration
    // of the loop (O5). The sums still take the blocks in order.
    let tail = (!xr.is_empty()).then(|| (padded(xr), padded(wr)));
    let mut acc = [zero; 4];
    if cfg!(target_arch = "wasm32") {
        // SIMD128 (O5): the loop form of `crate::util::groups3` (a counter of its own, a
        // pointer per stream), whose offsets fold into the loads.
        let (mut ix, mut iw) = (xb.iter(), wb.iter());
        let mut left = ix.len().min(iw.len());
        while left != 0 {
            left -= 1;
            let (Some(xs), Some(ws)) = (ix.next(), iw.next()) else {
                break;
            };
            block_generic(simd, &mut acc, xs, ws);
        }
    } else {
        for (xs, ws) in xb.iter().zip(wb) {
            block_generic(simd, &mut acc, xs, ws);
        }
    }
    if let Some((xp, wp)) = &tail {
        block_generic(simd, &mut acc, xp, wp);
    }
    let lanes = acc.map(|v| {
        let mut a = [0.0f32; 4];
        a.copy_from_slice(v.as_slice());
        a
    });
    let [r0, i0, r1, i1] = lanes;
    let join = |lo: [f32; 4], hi: [f32; 4]| -> Partials {
        let [a0, a1, a2, a3] = lo;
        let [a4, a5, a6, a7] = hi;
        [a0, a1, a2, a3, a4, a5, a6, a7]
    };
    (join(r0, r1), join(i0, i1))
}

/// The partial sums of `dot_complex` at the level of `simd` (`x` and `w`: `2 n` interleaved
/// floats each).
#[inline(always)]
fn dot_complex_partials<S: SimdToken>(simd: S, x: &[f32], w: &[f32]) -> (Partials, Partials) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = simd.level().as_avx2() {
        return x86::dot_complex_avx2(t, x, w);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return neon::dot_complex_neon(t, x, w);
    }
    dot_complex_generic(simd, x, w)
}

#[inline(always)]
fn dot_complex_c32<S: SimdToken>(simd: S, x: &[f32], w: &[f32], out: &mut (f32, f32)) {
    let (re, im) = dot_complex_partials(simd, x, w);
    *out = (tree(re), tree(im));
}

dispatch_fn!(fn run_dot_complex(x: &[f32], w: &[f32], out: &mut (f32, f32)) => dot_complex_c32);

impl DotComplex<C32> for Simd {
    #[inline]
    fn dot_complex(&self, x: &[C32], w: &[C32]) -> Result<C32> {
        check_len(x.len(), w.len())?;
        let mut out = (0.0, 0.0);
        run_dot_complex(bytemuck::cast_slice(x), bytemuck::cast_slice(w), &mut out);
        Ok(C32::new(out.0, out.1))
    }
}

impl Equalize for Simd {
    fn equalize<W, H>(
        &self,
        s: &mut EqualizeState<W, H>,
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()>
    where
        W: AsRef<[C32]> + AsMut<[C32]>,
        H: AsRef<[C32]> + AsMut<[C32]>,
    {
        check_len(input.len(), output.len())?;
        eq::equalize(&mut s.parts_mut(), input, output)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! The AVX2 path of `dot_complex` (also run at AVX-512): one 256-bit vector per component.

    use core::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_shuffle_ps, _mm256_sub_ps,
    };
    use fearless_simd::f32x8;
    use fearless_simd::prelude::*;

    use super::{BLOCK, Partials, padded};

    // `dot_complex_avx2` returns the partial sums `(re, im)` in the order of the contract.

    fearless_simd::kernel!(
        pub(super) fn dot_complex_avx2(t: Avx2, x: &[f32], w: &[f32]) -> (Partials, Partials) {
            let mut re = _mm256_setzero_ps();
            let mut im = _mm256_setzero_ps();
            // Lanes `0 1 4 5 2 3 6 7` of the block: within each 128-bit half the even floats
            // (`0x88`) and the odd floats (`0xdd`) of the two halves of the block.
            let mut block = |xs: &[f32; BLOCK], ws: &[f32; BLOCK]| {
                let (xa, xb) = xs.split_at(BLOCK / 2);
                let (wa, wb) = ws.split_at(BLOCK / 2);
                let xa: __m256 = f32x8::from_slice(t, xa).into();
                let xb: __m256 = f32x8::from_slice(t, xb).into();
                let wa: __m256 = f32x8::from_slice(t, wa).into();
                let wb: __m256 = f32x8::from_slice(t, wb).into();
                let xr = _mm256_shuffle_ps::<0x88>(xa, xb);
                let xi = _mm256_shuffle_ps::<0xdd>(xa, xb);
                let wr = _mm256_shuffle_ps::<0x88>(wa, wb);
                let wi = _mm256_shuffle_ps::<0xdd>(wa, wb);
                let pr = _mm256_sub_ps(_mm256_mul_ps(xr, wr), _mm256_mul_ps(xi, wi));
                let pi = _mm256_add_ps(_mm256_mul_ps(xr, wi), _mm256_mul_ps(xi, wr));
                re = _mm256_add_ps(re, pr);
                im = _mm256_add_ps(im, pi);
            };
            let (xb, xr) = x.as_chunks::<BLOCK>();
            let (wb, wr) = w.as_chunks::<BLOCK>();
            // Two blocks per iteration: the accumulation order is that of the contract, and
            // the loop control is paid once per two blocks (the run-time build of the level
            // does not unroll this loop by itself).
            let (mut xp, mut wp) = (xb.chunks_exact(2), wb.chunks_exact(2));
            for (x2, w2) in xp.by_ref().zip(wp.by_ref()) {
                // `chunks_exact(2)` yields pairs only.
                if let ([xa, xb], [wa, wb]) = (x2, w2) {
                    block(xa, wa);
                    block(xb, wb);
                }
            }
            for (xs, ws) in xp.remainder().iter().zip(wp.remainder()) {
                block(xs, ws);
            }
            if !xr.is_empty() {
                block(&padded(xr), &padded(wr));
            }
            let order = |v: __m256| -> Partials {
                let v = f32x8::simd_from(t, v);
                let mut a = [0.0f32; 8];
                a.copy_from_slice(v.as_slice());
                let [l0, l1, l2, l3, l4, l5, l6, l7] = a;
                // Lane j holds partial sum `[0, 1, 4, 5, 2, 3, 6, 7][j]`.
                [l0, l1, l4, l5, l2, l3, l6, l7]
            };
            (order(re), order(im))
        }
    );
}

#[cfg(target_arch = "aarch64")]
mod neon {
    //! The NEON path of `dot_complex` (O16): the lanes of the generic code, loaded with `ld2`.
    #![allow(unsafe_code)]

    use core::arch::aarch64::{
        float32x4_t, vaddq_f32, vdupq_n_f32, vld2q_f32, vmulq_f32, vst1q_f32, vsubq_f32,
    };

    use super::{BLOCK, Partials, padded};

    /// Adds the products of four samples (eight interleaved floats of `x` and of `w`, read by
    /// `vld2q_f32` into their real and imaginary parts) to the partial sums `re` and `im`, in
    /// the order of the contract and without a fused multiply-add. A macro, not a function: the
    /// intrinsics must be called inside the `#[target_feature]` function of the path.
    macro_rules! quad {
        ($re:expr, $im:expr, $x:expr, $w:expr) => {{
            let (x, w): (&[f32; 8], &[f32; 8]) = ($x, $w);
            // SAFETY: `x` and `w` hold the eight floats that `vld2q_f32` reads.
            let (xv, wv) = unsafe { (vld2q_f32(x.as_ptr()), vld2q_f32(w.as_ptr())) };
            let pr = vsubq_f32(vmulq_f32(xv.0, wv.0), vmulq_f32(xv.1, wv.1));
            let pi = vaddq_f32(vmulq_f32(xv.0, wv.1), vmulq_f32(xv.1, wv.0));
            $re = vaddq_f32($re, pr);
            $im = vaddq_f32($im, pi);
        }};
    }

    fearless_simd::kernel!(
        /// The partial sums `(re, im)` of `dot_complex` in the order of the contract: per block
        /// of eight samples the first four go to the partial sums 0 to 3, the last four to 4 to
        /// 7, as in the generic code; the zero-padded last block adds `+0` where the samples
        /// end.
        pub(super) fn dot_complex_neon(_t: Neon, x: &[f32], w: &[f32]) -> (Partials, Partials) {
            let zero = vdupq_n_f32(0.0);
            let (mut r0, mut i0, mut r1, mut i1) = (zero, zero, zero, zero);
            let (xb, xr) = x.as_chunks::<BLOCK>();
            let (wb, wr) = w.as_chunks::<BLOCK>();
            let mut block = |xs: &[f32; BLOCK], ws: &[f32; BLOCK]| {
                let ((xl, _), (wl, _)) = (xs.as_chunks::<8>(), ws.as_chunks::<8>());
                if let ([xa, xh], [wa, wh]) = (xl, wl) {
                    quad!(r0, i0, xa, wa);
                    quad!(r1, i1, xh, wh);
                }
            };
            for (xs, ws) in xb.iter().zip(wb) {
                block(xs, ws);
            }
            if !xr.is_empty() {
                block(&padded(xr), &padded(wr));
            }
            let lanes = |v: float32x4_t| -> [f32; 4] {
                let mut a = [0.0f32; 4];
                // SAFETY: `a` holds the four floats that `vst1q_f32` writes.
                unsafe { vst1q_f32(a.as_mut_ptr(), v) };
                a
            };
            let join = |lo: float32x4_t, hi: float32x4_t| -> Partials {
                let [a0, a1, a2, a3] = lanes(lo);
                let [a4, a5, a6, a7] = lanes(hi);
                [a0, a1, a2, a3, a4, a5, a6, a7]
            };
            (join(r0, r1), join(i0, i1))
        }
    );
}
