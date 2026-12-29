//! `differential_encode`, with the bits of the scalar on every level: `p x`, the four products
//! first, then `re = pr xr - pi xi` and `im = pr xi + pi xr`, one rounding each and nothing fused
//! (K-differential_encode-2).
//!
//! The state hands over whole steps ([`DifferentialEncodeState::encode_with`]): the lanes of a
//! step depend on the step before only, so [`encode`] is the element-wise product of two slices,
//! in the runs of `differential_detect` ([`whole_run`]). In a call of one step the products
//! replace the last output step in the state in the same pass, on NEON with a copy after it
//! (K-differential_encode-5). A step loads the samples of two vectors split into real and
//! imaginary parts: SSE2 and SIMD128 with the zips of the token (this file), AVX-512 with the
//! shuffles within the 128-bit lanes; NEON those of four vectors with `ld4` and `st4`. SSE4.2 and
//! AVX2 multiply the interleaved samples of one vector instead.

use fearless_simd::Simd as SimdToken;
use sdrk_core::kernels::differential_encode::{DifferentialEncode, DifferentialEncodeState};
use sdrk_core::{C32, Result};

use crate::Simd;
use crate::generic::differential::{Before, exchange_groups};
use crate::generic::math::whole_zip_token;
use crate::generic::mix::{Portable, Split};
use crate::level::dispatch_fn;

/// `p x` of one sample, for the runs shorter than one step.
#[inline(always)]
pub(crate) fn mul_sample([xr, xi]: [f32; 2], [pr, pi]: [f32; 2]) -> [f32; 2] {
    [pr * xr - pi * xi, pr * xi + pi * xr]
}

/// `out = p x` of a whole run with `step`, which does so for `L` samples, or with `replace`, which
/// also leaves the products in `p`: groups of `G` samples, single steps and an overlapping last
/// step, runs below `L` sample by sample.
#[inline(always)]
pub(crate) fn whole_run<const L: usize, const G: usize>(
    x: &[[f32; 2]],
    p: Before<'_>,
    out: &mut [[f32; 2]],
    step: impl Fn(&[[f32; 2]], &[[f32; 2]], &mut [[f32; 2]]),
    replace: impl Fn(&[[f32; 2]], &mut [[f32; 2]], &mut [[f32; 2]]),
) {
    match p {
        Before::Read(p) => whole_zip_token(L, G / L, x, p, out, step, mul_sample),
        Before::Replace(p) => whole_replace::<L, G>(x, p, out, step, replace),
    }
}

/// [`whole_run`] with the products left in `p` (K-differential_encode-5).
#[inline(always)]
fn whole_replace<const L: usize, const G: usize>(
    x: &[[f32; 2]],
    p: &mut [[f32; 2]],
    out: &mut [[f32; 2]],
    step: impl Fn(&[[f32; 2]], &[[f32; 2]], &mut [[f32; 2]]),
    replace: impl Fn(&[[f32; 2]], &mut [[f32; 2]], &mut [[f32; 2]]),
) {
    let n = x.len();
    if n < L {
        for ((x, p), o) in x.iter().zip(p).zip(out) {
            *o = mul_sample(*x, *p);
            *p = *o;
        }
        return;
    }
    // The overlapping last step first, while its `p` are still there.
    let rest = n % L;
    let last = match (x.last_chunk::<L>(), p.last_chunk::<L>()) {
        (Some(x), Some(p)) if rest > 0 => {
            let mut last = [[0.0f32; 2]; L];
            step(x, p, &mut last);
            Some(last)
        }
        _ => None,
    };
    let steps = |x: &[[f32; 2]], p: &mut [[f32; 2]], o: &mut [[f32; 2]]| {
        for ((x, p), o) in x
            .as_chunks::<L>()
            .0
            .iter()
            .zip(p.as_chunks_mut::<L>().0)
            .zip(o.as_chunks_mut::<L>().0)
        {
            replace(x, p, o);
        }
    };
    let ((xg, xr), (pg, pr), (og, or)) = (
        x.as_chunks::<G>(),
        p.as_chunks_mut::<G>(),
        out.as_chunks_mut::<G>(),
    );
    // A zip has one index for the three streams; Cranelift wants a pointer per stream.
    if cfg!(target_arch = "wasm32") {
        exchange_groups(xg, pg, og, |x, p, o| steps(x, p, o));
    } else {
        for ((x, p), o) in xg.iter().zip(pg).zip(og) {
            steps(x, p, o);
        }
    }
    steps(xr, pr, or);
    if let Some(last) = last {
        let (_, y) = last.split_at(L - rest);
        for to in [pr, or] {
            to.as_chunks_mut::<L>().1.copy_from_slice(y);
        }
    }
}

/// `p x` of two vectors of samples split by `split`, as its real and imaginary parts.
#[inline(always)]
fn split_product<S: SimdToken, L: Split<S>>(
    simd: S,
    split: L,
    x: &[[f32; 2]],
    p: &[[f32; 2]],
) -> (S::f32s, S::f32s) {
    let (xr, xi) = split.load(simd, x.as_flattened());
    let (pr, pi) = split.load(simd, p.as_flattened());
    (pr * xr - pi * xi, pr * xi + pi * xr)
}

/// One step of two vectors split by `split`: `out = p x`.
#[inline(always)]
pub(crate) fn split_step<S: SimdToken, L: Split<S>>(
    simd: S,
    split: L,
    x: &[[f32; 2]],
    p: &[[f32; 2]],
    out: &mut [[f32; 2]],
) {
    let (re, im) = split_product(simd, split, x, p);
    split.store(simd, re, im, out.as_flattened_mut());
}

/// [`split_step`] that leaves the products in `p` too.
#[inline(always)]
pub(crate) fn split_replace<S: SimdToken, L: Split<S>>(
    simd: S,
    split: L,
    x: &[[f32; 2]],
    p: &mut [[f32; 2]],
    out: &mut [[f32; 2]],
) {
    let (re, im) = split_product(simd, split, x, p);
    split.store(simd, re, im, p.as_flattened_mut());
    split.store(simd, re, im, out.as_flattened_mut());
}

/// `out = p x` of a whole run at the level of `simd`.
#[inline(always)]
fn encode<S: SimdToken>(simd: S, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::differential_encode::encode_avx512(t, x, p, out);
        }
        if let Some(t) = level.as_avx2() {
            return crate::x86::differential_encode::encode_avx2(t, x, p, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return crate::x86::differential_encode::encode_sse4_2(t, x, p, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return crate::aarch64::differential_encode::encode_neon(t, x, p, out);
    }
    let _ = level;
    let step = |x: &[[f32; 2]], p: &[[f32; 2]], o: &mut [[f32; 2]]| {
        split_step(simd, Portable, x, p, o);
    };
    let replace = |x: &[[f32; 2]], p: &mut [[f32; 2]], o: &mut [[f32; 2]]| {
        split_replace(simd, Portable, x, p, o);
    };
    // Eight steps; on wasm32 four, which LLVM writes out, and it keeps eight as a loop.
    if cfg!(target_arch = "wasm32") {
        whole_run::<4, 16>(x, p, out, step, replace);
    } else {
        whole_run::<4, 32>(x, p, out, step, replace);
    }
}

dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_encode(x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) => encode);

impl DifferentialEncode<C32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn differential_encode<S: AsRef<[C32]> + AsMut<[C32]>, R: AsRef<[C32]>>(
        &self,
        state: &mut DifferentialEncodeState<S, R>,
        tags: &[u32],
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()> {
        state.encode_with(
            tags,
            input,
            output,
            |x, p, out| {
                run_encode(
                    bytemuck::cast_slice(x),
                    Before::Read(bytemuck::cast_slice(p)),
                    bytemuck::cast_slice_mut(out),
                );
            },
            |x, p, out| {
                run_encode(
                    bytemuck::cast_slice(x),
                    Before::Replace(bytemuck::cast_slice_mut(p)),
                    bytemuck::cast_slice_mut(out),
                );
            },
        )
    }
}
