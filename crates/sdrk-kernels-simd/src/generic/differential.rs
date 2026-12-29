//! `differential_detect`, with the bits of the scalar on every level: `x conj(p)`, the four
//! products first, then `re = xr pr + xi pi` and `im = xi pr - xr pi`, one rounding each and
//! nothing fused (K-differential_detect-1).
//!
//! The state cuts a call into runs of inputs and the samples one lag before them
//! ([`DifferentialState::detect_with`]); [`detect`] is one run, the whole of it in [`whole_run`]:
//! groups of eight steps (two on NEON, four on SIMD128), single steps and an overlapping last step.
//! Where the inputs replace the samples of the history, the step that reads them writes them too,
//! on NEON a copy after the run (K-differential_detect-8). A step loads the samples of two vectors
//! split into real and imaginary parts: SSE2 and SIMD128 with the zips of the token (this file),
//! AVX2 and AVX-512 with the shuffles within the 128-bit lanes of their vectors; NEON those of four
//! vectors with `ld4` and `st4`. SSE4.2 multiplies the interleaved samples of one vector instead.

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

/// [`split_step`] that leaves `x` in `p`. The vectors of `x` are loaded once, for the product and
/// for the store: a copy between the slices is a second load (K-differential_detect-8).
#[inline(always)]
pub(crate) fn split_exchange<S: SimdToken, L: Split<S>>(
    simd: S,
    split: L,
    x: &[[f32; 2]],
    p: &mut [[f32; 2]],
    out: &mut [[f32; 2]],
) {
    let load = |x| S::f32s::from_slice(simd, x);
    let (xa, xb) = x.as_flattened().split_at(S::f32s::LEN);
    let (pa, pb) = p.as_flattened_mut().split_at_mut(S::f32s::LEN);
    let ((xa, xb), (qa, qb)) = ((load(xa), load(xb)), (load(pa), load(pb)));
    xa.store_slice(pa);
    xb.store_slice(pb);
    let (xr, xi) = split.split(simd, xa, xb);
    let (pr, pi) = split.split(simd, qa, qb);
    let (re, im) = conj_mul(xr, xi, pr, pi);
    split.store(simd, re, im, out.as_flattened_mut());
}

/// The samples `p` that the inputs of a run multiply, equally many: those one lag before the
/// inputs, in `differential_encode` the output step before them.
pub(crate) enum Before<'a> {
    /// Samples of the call.
    Read(&'a [[f32; 2]]),
    /// Those of the state that the run replaces, with its inputs or, in `differential_encode`,
    /// with its products.
    Replace(&'a mut [[f32; 2]]),
}

/// `out = x conj(p)` of a whole run with `step`, which does so for `L` samples, or with `exchange`,
/// which also leaves `x` in `p`: groups of `G` samples, single steps and an overlapping last step,
/// runs below `L` sample by sample.
#[inline(always)]
pub(crate) fn whole_run<const L: usize, const G: usize>(
    x: &[[f32; 2]],
    p: Before<'_>,
    out: &mut [[f32; 2]],
    step: impl Fn(&[[f32; 2]], &[[f32; 2]], &mut [[f32; 2]]),
    exchange: impl Fn(&[[f32; 2]], &mut [[f32; 2]], &mut [[f32; 2]]),
) {
    match p {
        Before::Read(p) => whole_zip_token(L, G / L, x, p, out, step, conj_mul_sample),
        Before::Replace(p) => whole_exchange::<L, G>(x, p, out, step, exchange),
    }
}

/// [`whole_run`] with `x` left in `p` (K-differential_detect-8).
#[inline(always)]
fn whole_exchange<const L: usize, const G: usize>(
    x: &[[f32; 2]],
    p: &mut [[f32; 2]],
    out: &mut [[f32; 2]],
    step: impl Fn(&[[f32; 2]], &[[f32; 2]], &mut [[f32; 2]]),
    exchange: impl Fn(&[[f32; 2]], &mut [[f32; 2]], &mut [[f32; 2]]),
) {
    let n = x.len();
    if n < L {
        for ((x, p), o) in x.iter().zip(p).zip(out) {
            *o = conj_mul_sample(*x, *p);
            *p = *x;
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
    let ((xg, xr), (pg, pr), (og, or)) = (
        x.as_chunks::<G>(),
        p.as_chunks_mut::<G>(),
        out.as_chunks_mut::<G>(),
    );
    exchange_groups(xg, pg, og, |x, p, o| {
        for ((x, p), o) in x
            .as_chunks::<L>()
            .0
            .iter()
            .zip(p.as_chunks_mut::<L>().0)
            .zip(o.as_chunks_mut::<L>().0)
        {
            exchange(x, p, o);
        }
    });
    let ((xs, xr), (ps, pr), (os, or)) = (
        xr.as_chunks::<L>(),
        pr.as_chunks_mut::<L>(),
        or.as_chunks_mut::<L>(),
    );
    for ((x, p), o) in xs.iter().zip(ps).zip(os) {
        exchange(x, p, o);
    }
    if let Some(last) = last {
        or.copy_from_slice(last.split_at(L - rest).1);
        pr.copy_from_slice(xr);
    }
}

/// `body` on the groups, in the loop form of [`groups3`](crate::util::groups3) with a second
/// stream that is written.
#[inline(always)]
pub(crate) fn exchange_groups<const G: usize>(
    x: &[[[f32; 2]; G]],
    p: &mut [[[f32; 2]; G]],
    out: &mut [[[f32; 2]; G]],
    body: impl Fn(&[[f32; 2]; G], &mut [[f32; 2]; G], &mut [[f32; 2]; G]),
) {
    let mut left = x.len();
    let (mut x, mut p, mut out) = (x.iter(), p.iter_mut(), out.iter_mut());
    while left != 0 {
        left -= 1;
        let (Some(x), Some(p), Some(o)) = (x.next(), p.next(), out.next()) else {
            break;
        };
        body(x, p, o);
    }
}

/// `out = x conj(p)` of a whole run at the level of `simd`.
#[inline(always)]
fn detect<S: SimdToken>(simd: S, x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx512() {
            return crate::x86::differential::detect_avx512(t, x, p, out);
        }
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
    let step = |x: &[[f32; 2]], p: &[[f32; 2]], o: &mut [[f32; 2]]| {
        split_step(simd, Portable, x, p, o);
    };
    let exchange = |x: &[[f32; 2]], p: &mut [[f32; 2]], o: &mut [[f32; 2]]| {
        split_exchange(simd, Portable, x, p, o);
    };
    // Eight steps; on wasm32 four, which LLVM writes out, and it keeps eight as a loop.
    if cfg!(target_arch = "wasm32") {
        whole_run::<4, 16>(x, p, out, step, exchange);
    } else {
        whole_run::<4, 32>(x, p, out, step, exchange);
    }
}

dispatch_fn!(#[cfg_attr(not(target_arch = "wasm32"), inline)] fn run_detect(x: &[[f32; 2]], p: Before<'_>, out: &mut [[f32; 2]]) => detect);

impl DifferentialDetect<C32> for Simd {
    #[cfg_attr(not(target_arch = "wasm32"), inline)]
    fn differential_detect<S: AsRef<[C32]> + AsMut<[C32]>>(
        &self,
        state: &mut DifferentialState<S>,
        input: &[C32],
        output: &mut [C32],
    ) -> Result<()> {
        state.detect_with(
            input,
            output,
            |x, p, out| {
                run_detect(
                    bytemuck::cast_slice(x),
                    Before::Read(bytemuck::cast_slice(p)),
                    bytemuck::cast_slice_mut(out),
                );
            },
            |x, p, out| {
                run_detect(
                    bytemuck::cast_slice(x),
                    Before::Replace(bytemuck::cast_slice_mut(p)),
                    bytemuck::cast_slice_mut(out),
                );
            },
        )
    }
}
