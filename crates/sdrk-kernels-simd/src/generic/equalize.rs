//! `dot_complex` `C32` and `equalize`.
//!
//! `dot_complex` is bit-exact: the vector lanes are the eight partial sums of the contract
//! (K-dot_complex-2), each fed in the order of the scalar, and the final tree is the one of
//! the contract. A block of eight samples (sixteen floats of `x` and of `w`) is split into its
//! real and imaginary parts (not on AVX2 and AVX-512, see below), the products are formed per
//! lane in the order of the contract (`x.re w.re - x.im w.im`, `x.re w.im + x.im w.re`,
//! no fused multiply-add) and added to the lane of their partial sum. The samples after the last
//! whole block are copied into a zero-padded block: a zero sample with a zero weight gives the
//! product `+0`, and adding `+0` to a partial sum does not change it (a partial sum that starts at
//! `+0` is never `-0` under round-to-nearest), so the bits are those of the scalar.
//!
//! - Generic code (SSE2, SSE4.2, SIMD128 and the scalar level): two 128-bit vectors per
//!   component, partial sums 0 to 3 and 4 to 7; `deinterleave` of two vectors of interleaved
//!   samples gives the parts of four samples in order.
//! - NEON (`neon` below, K-dot_complex-5): the same lanes and the same products, but each half
//!   of a block is one `ld2` (`vld2q_f32`), which loads four interleaved samples split into
//!   their parts, instead of two loads and `uzp1` / `uzp2` (on `cortex-a72` the permutes share
//!   the floating-point pipes with the products). Groups of four blocks take their first halves,
//!   then their second halves.
//! - AVX2 and AVX-512 (one path, `x86` below): two 256-bit vectors of four interleaved
//!   partial sums each. The products of the real and of the imaginary parts of `x` are combined
//!   by `addsub`, so nothing is deinterleaved; the parts are separated after the loop. AVX-512
//!   has no wider form: sixteen samples per vector would need sixteen partial sums, and the
//!   contract fixes eight.
//!
//! `equalize` has a loop of its own at every level ([`eq`], K-equalize-19): the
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
pub(crate) const BLOCK: usize = 2 * DOT_COMPLEX_PARTIALS;

/// The partial sums of one component, in the order of the contract.
pub(crate) type Partials = [f32; DOT_COMPLEX_PARTIALS];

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
pub(crate) fn padded(rest: &[f32]) -> [f32; BLOCK] {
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
    // of the loop. The sums still take the blocks in order.
    let tail = (!xr.is_empty()).then(|| (padded(xr), padded(wr)));
    let mut acc = [zero; 4];
    if cfg!(target_arch = "wasm32") {
        // SIMD128: the loop form of `crate::util::groups3` (a counter of its own, a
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
        // Two blocks per iteration, so that the loop control is paid once per two blocks.
        let (x2, xb) = xb.as_chunks::<2>();
        let (w2, wb) = wb.as_chunks::<2>();
        for ([xa, xb], [wa, wb]) in x2.iter().zip(w2) {
            block_generic(simd, &mut acc, xa, wa);
            block_generic(simd, &mut acc, xb, wb);
        }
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
        return crate::x86::equalize::dot_complex_avx2(t, x, w);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return crate::aarch64::equalize::dot_complex_neon(t, x, w);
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
