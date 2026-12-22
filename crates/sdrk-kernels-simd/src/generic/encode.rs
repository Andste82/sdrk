//! `stereo_encode` and `stereo_encode_rds`: the FM stereo multiplex, bit-exact with the scalar.
//!
//! Neither kernel has feedback: the pilot phase of sample `k` of a call is `phase + k inc`
//! (wrapping `u32`), so a vector of samples takes its phases from one vector add, and every
//! sample is the scalar's arithmetic at its own phase (K-stereo_encode-5).
//!
//! Per lane the sines are those of the scalar's `nco_sin_f32` at the phases `p`, `2 p` (and
//! `3 p` with RDS): `s + d (c - s h)` with `c = COS_F32[p >> 20]`,
//! `s = COS_F32[((p >> 20) + 3072) mod 4096]`, `d = (p & 0xF_FFFF) PHASE_UNIT_F32` (the
//! conversion of a 20-bit integer is exact) and `h = d / 2`; then
//! `(main m + (main d) s2) + pilot s1` (`+ (level b) s3`), with `m = (l + r) / 2` and
//! `d = (l - r) / 2`, each operation rounded on its own (no fused multiply-add) and in the
//! order of the scalar. The phases `2 p` and `3 p` are `p + p` and `2 p + p`, the wrapping
//! products of the scalar.
//!
//! The table reads: one 64-bit read per lane and sine of the pair `(c, s)` from
//! `NCO_PAIRS_F32` where the vectors have four or eight lanes and the backend has its tables
//! (`sse2`, `sse4.2`, `avx2` and `neon` in the facade), at the index `q >> 20` of the phase `q`
//! of the lane as a scalar (the phases `q` and `2 q` as two sequences of their own, `3 q` from
//! `q`), else one read per lane and table value, as the scalar (K-stereo_encode-5,
//! K-stereo_encode-6).
//! The samples of a call that do not fill a vector run the scalar.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::stereo::{
    StereoEncode, StereoEncodeRds, StereoEncodeRdsState, StereoEncodeState,
};
use sdrk_core::tables::{COS_F32, PHASE_UNIT_F32};
use sdrk_core::{C32, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// The lanes of the scalar phases `q` (the first `LEN` of them).
type Phases = [u32; 16];

/// The table values `COS_F32[i]` and `COS_F32[(i + 3072) mod 4096]` of the phases `p` (the
/// same phases as `k q` with the phases `q` as scalars, `i = (k q) >> 20`, so that every
/// sine takes its indices from the one set of scalar phases): the cosine and the sine of the
/// table point of every lane.
///
/// With the entry tables (feature `nco-tables`) and vectors of four or eight lanes, the word of
/// `NCO_PAIRS_F32` holds both values: one 64-bit read per lane, at the index `(k q) >> 20`
/// computed from the scalar phase (an extraction of the index from the
/// vector is two micro-operations on x86, one of them on the shuffle port), and one unzip of
/// the two vectors of pairs gives `C` and `S`. Elsewhere one read per lane and value. At `avx2`
/// (eight lanes) the reads of single values built the vectors with sixteen `vinsertps` and
/// eight `vpextrd` per sine, which loaded the shuffle port of `alderlake` (43 of its 45
/// cycles per eight samples of `stereo_encode`); with the pairs the loop takes 22.0 / 27.6
/// instead of 45.4 / 44.6 cycles per eight samples on `znver3` / `alderlake` (`llvm-mca`,
/// K-stereo_encode-6). At sixteen lanes (`avx512`) the reads of single values stay.
#[inline(always)]
fn table_points<S: SimdToken>(simd: S, p: S::u32s, q: &Phases, k: u32) -> (S::f32s, S::f32s) {
    #[cfg(feature = "nco-tables")]
    if S::f32s::LEN == 4 || S::f32s::LEN == 8 {
        let pairs = &crate::generic::table::NCO_PAIRS_F32;
        let h = S::u64s::LEN;
        let word = |l: usize| {
            let i = q.get(l).copied().unwrap_or(0).wrapping_mul(k) >> 20;
            pairs.get(i as usize).copied().unwrap_or(0)
        };
        let lo: S::f32s = S::u64s::from_fn(simd, word).bitcast();
        let hi: S::f32s = S::u64s::from_fn(simd, |l| word(l + h)).bitcast();
        return lo.deinterleave(hi);
    }
    let _ = (q, k);
    let idx = p >> 20u32;
    let is = idx.as_slice();
    let at = |l: usize| is.get(l).copied().unwrap_or(0) as usize & 0xFFF;
    let read = |i: usize| COS_F32.get(i).copied().unwrap_or(0.0);
    (
        S::f32s::from_fn(simd, |l| read(at(l))),
        S::f32s::from_fn(simd, |l| read((at(l) + 3072) & 0xFFF)),
    )
}

/// `nco_sin_f32` of the scalar for every lane of `p` (`p = k q` for the phases `q` as
/// scalars).
#[inline(always)]
fn sine<S: SimdToken>(simd: S, p: S::u32s, q: &Phases, k: u32) -> S::f32s {
    let frac: S::i32s = (p & 0xF_FFFFu32).bitcast();
    let d = frac.to_float::<S::f32s>() * PHASE_UNIT_F32;
    let h = d * 0.5;
    let (c, s) = table_points(simd, p, q, k);
    s + d * (c - s * h)
}

/// The gains of the multiplex: `main`, `pilot` and the RDS level (unused without RDS).
#[derive(Clone, Copy)]
struct Gains {
    main: f32,
    pilot: f32,
    rds: f32,
}

/// The multiplex of whole vectors of samples from the phase `phase` on; `rds` is empty without
/// RDS. Returns the number of samples done.
#[inline(always)]
fn encode<S: SimdToken, const RDS: bool>(
    simd: S,
    phase: u32,
    inc: u32,
    g: Gains,
    x: &[f32],
    rds: &[f32],
    out: &mut [f32],
) -> usize {
    let l = S::f32s::LEN;
    let ramp = S::u32s::from_fn(simd, |i| (i as u32).wrapping_mul(inc));
    let mut offsets: Phases = [0; 16];
    for (k, o) in offsets.iter_mut().enumerate() {
        *o = (k as u32).wrapping_mul(inc);
    }
    let step = (l as u32).wrapping_mul(inc);
    let (main, pilot, level) = (
        S::f32s::splat(simd, g.main),
        S::f32s::splat(simd, g.pilot),
        S::f32s::splat(simd, g.rds),
    );
    let half = S::f32s::splat(simd, 0.5);
    let n = (x.len() / (2 * l)).min(out.len() / l);
    let n = if RDS { n.min(rds.len() / l) } else { n };
    let (x, _) = x.split_at(n * 2 * l);
    let (out, _) = out.split_at_mut(n * l);
    let mut base = phase;
    // The phases of the double angle as a sequence of their own: `2 q` from the phases `q`
    // would take a mask of the index (`(2 q) >> 20 = (q >> 19) & 0xFFF`).
    let mut base2 = phase.wrapping_add(phase);
    let mut b = rds.chunks_exact(l);
    for (xs, o) in x.chunks_exact(2 * l).zip(out.chunks_exact_mut(l)) {
        let p = S::u32s::splat(simd, base) + ramp;
        let p2 = p + p;
        let mut q: Phases = [0; 16];
        let mut q2: Phases = [0; 16];
        for ((a, b), &o) in q.iter_mut().zip(q2.iter_mut()).zip(&offsets).take(l) {
            *a = base.wrapping_add(o);
            *b = base2.wrapping_add(o.wrapping_add(o));
        }
        let s1 = sine(simd, p, &q, 1);
        let s2 = sine(simd, p2, &q2, 1);
        let (xa, xb) = xs.split_at(l);
        let (re, im) = S::f32s::from_slice(simd, xa).deinterleave(S::f32s::from_slice(simd, xb));
        let m = (re + im) * half;
        let d = (re - im) * half;
        let mut y = (main * m + main * d * s2) + pilot * s1;
        if RDS {
            let s3 = sine(simd, p2 + p, &q, 3);
            let bs = b.next().unwrap_or_default();
            y += (level * S::f32s::from_slice(simd, bs)) * s3;
        }
        y.store_slice(o);
        base = base.wrapping_add(step);
        base2 = base2.wrapping_add(step.wrapping_add(step));
    }
    n * l
}

dispatch_fn!(fn run_encode(phase: u32, inc: u32, g: Gains, x: &[f32], out: &mut [f32], done: &mut usize) => encode_entry);
dispatch_fn!(fn run_encode_rds(phase: u32, inc: u32, g: Gains, x: &[f32], rds: &[f32], out: &mut [f32], done: &mut usize) => encode_rds_entry);

#[inline(always)]
fn encode_entry<S: SimdToken>(
    simd: S,
    phase: u32,
    inc: u32,
    g: Gains,
    x: &[f32],
    out: &mut [f32],
    done: &mut usize,
) {
    *done = encode::<S, false>(simd, phase, inc, g, x, &[], out);
}

#[inline(always)]
fn encode_rds_entry<S: SimdToken>(
    simd: S,
    phase: u32,
    inc: u32,
    g: Gains,
    x: &[f32],
    rds: &[f32],
    out: &mut [f32],
    done: &mut usize,
) {
    *done = encode::<S, true>(simd, phase, inc, g, x, rds, out);
}

impl StereoEncode for Simd {
    fn stereo_encode(
        &self,
        state: &mut StereoEncodeState,
        input: &[C32],
        output: &mut [f32],
    ) -> Result<()> {
        check_len(input.len(), output.len())?;
        let (phase, inc) = (state.phase(), state.increment());
        let g = Gains {
            main: state.main(),
            pilot: state.pilot(),
            rds: 0.0,
        };
        let mut done = 0;
        run_encode(
            phase,
            inc,
            g,
            bytemuck::cast_slice(input),
            output,
            &mut done,
        );
        state.set_phase(phase.wrapping_add((done as u32).wrapping_mul(inc)));
        match (input.get(done..), output.get_mut(done..)) {
            (Some(i), Some(o)) if !i.is_empty() => Scalar.stereo_encode(state, i, o),
            _ => Ok(()),
        }
    }
}

impl StereoEncodeRds for Simd {
    fn stereo_encode_rds(
        &self,
        state: &mut StereoEncodeRdsState,
        input: &[C32],
        rds: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        check_len(input.len(), rds.len())?;
        check_len(input.len(), output.len())?;
        let (phase, inc) = (state.phase(), state.increment());
        let g = Gains {
            main: state.main(),
            pilot: state.pilot(),
            rds: state.rds(),
        };
        let mut done = 0;
        run_encode_rds(
            phase,
            inc,
            g,
            bytemuck::cast_slice(input),
            rds,
            output,
            &mut done,
        );
        state.set_phase(phase.wrapping_add((done as u32).wrapping_mul(inc)));
        match (input.get(done..), rds.get(done..), output.get_mut(done..)) {
            (Some(i), Some(r), Some(o)) if !i.is_empty() => {
                Scalar.stereo_encode_rds(state, i, r, o)
            }
            _ => Ok(()),
        }
    }
}
