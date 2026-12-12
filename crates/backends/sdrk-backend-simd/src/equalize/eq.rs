//! The SIMD path of `equalize` (O8): the arithmetic of the contract (`docs/kernels.md`,
//! "`equalize`") symbol by symbol, bit-exact with the scalar and `Reference`, in vectors of the
//! level.
//!
//! - **The linear path** (no feedback taps, every entry of the measurements) runs in runs of
//!   [`RUN`] symbols on a working copy of the state ([`Work`]): the history split into its parts,
//!   newest first, with symbol `k` of a run at `RUN - 1 - k`, so the window of a symbol is a slice
//!   and nothing moves per symbol; the weights split and padded with zero weights to whole
//!   quads of four lanes. The start of a run inserts the symbols, and computes `|x|²` of every
//!   value, the window powers of all symbols side by side (each in ascending order from `+0.0`,
//!   the order of the contract) and the steps `mu / (P + eps)` in vectors.
//! - **The update is fused with the next filter** ([`update_filter`]): one pass over the
//!   quads of the weights computes the new weights of symbol `k`, `flush_denormal(w - g conj(x))`
//!   masked to `+0` on the padding, stores them and adds the products of the window of symbol
//!   `k + 1` with them to the partial sums of that symbol. Each operation is the one of the update
//!   followed by the filter, so the bits are the same; the weights are loaded once. A symbol
//!   without an update, the first symbol of a run and a symbol after an update with a non-finite
//!   weight (the start weights again) take the plain filter ([`filter`]).
//! - **The filter** keeps the eight partial sums of `dot_complex` (D803): lanes 0 to 3 of a
//!   block of eight samples go to the partial sums 0 to 3, lanes 4 to 7 to 4 to 7, a last half
//!   block to 0 to 3; the padding adds `+0` or `-0` products, which leave a partial sum as it is.
//!   The tree of the contract runs on both parts in one vector ([`tree2`]).
//! - **The decisions** are lane compares and selects on the two components in one vector
//!   ([`Dec`]): QPSK the sign test, 16-QAM the three thresholds of the scalar's 16-QAM loop,
//!   64-QAM the select tree of `Qam::decide` on `t = v (√E / 2) + 4`; no data-dependent branch.
//! - **The finite test of the update** is an `or` of lane compares of the magnitude bits against
//!   those of `f32::MAX`, one test per symbol.
//! - **The joint path** (feedback taps) and **the blind start of the square grids** (the
//!   multi-modulus cost) move the joint history by one per symbol, as the contract states them,
//!   with the filter of `dot_complex` of this level, the window power in ascending order and the
//!   weight update in vectors.
//! - `mse` and the tracker are a recursion from symbol to symbol (D608): plain `f32` code with
//!   the tracker of `costas` ([`track`]).

use bytemuck::cast_slice;
use fearless_simd::{Simd as SimdToken, f32x4, f64x2, i32x4, mask32x4, prelude::*, u32x4};
use sdrk_core::kernels::constellation::{QAM16_LEVELS, QAM64_LEVELS, QAM64_SQRT_E, Qam};
use sdrk_core::kernels::costas::{derotate, octant_point};
use sdrk_core::kernels::equalize::{
    CMA_CLIP, CMA_R2, EqConstellation, EqMode, EqualizeParts, MSE_ALPHA, NLMS_EPS, QAM16_T1,
    QAM16_T2, QAM16_T3, QPSK_A, advance, clip, rotate, track,
};
use sdrk_core::num::flush_denormal;
use sdrk_core::tables::COS_F32;
use sdrk_core::{C32, Error, Result};

use super::{dot_complex_partials, tree};
use crate::level::dispatch;

/// Symbols per run of the linear path.
const RUN: usize = 64;
/// The most forward taps rounded up to a multiple of [`QUAD`].
const PADDED_MAX: usize = 64;
/// The lanes of a vector of the linear path; the taps are padded to a multiple of it.
const QUAD: usize = 4;
/// The values of the split history: a run, then the window before it.
const HIST: usize = RUN + PADDED_MAX;
/// The bits of `f32::MAX`: a value is not finite when its magnitude bits are above.
const MAX_BITS: i32 = 0x7f7f_ffff;
/// The magnitude bits of an `f32`.
const ABS_BITS: u32 = 0x7fff_ffff;
/// The threshold of `flush_denormal`.
const FLUSH: f32 = 1e-30;
/// The sign bit of an `f32`.
const SIGN_BIT: u32 = 0x8000_0000;

/// The internal error of an index out of range (never at run time: every slice is in range by
/// construction).
fn index() -> Error {
    Error::Internal("equalizer index")
}

/// The equalizer of `Equalize::equalize` at the level of the running build (the lengths are
/// checked by the caller).
pub(super) fn equalize(p: &mut EqualizeParts<'_>, input: &[C32], output: &mut [C32]) -> Result<()> {
    match p.constellation {
        EqConstellation::Qam16 => dispatch!(simd => mma_start(simd, p, Qam16Dec, input, output)),
        EqConstellation::Qam64 => dispatch!(simd => mma_start(simd, p, Qam64Dec, input, output)),
        EqConstellation::Qam256 => {
            dispatch!(simd => mma_start(simd, p, GridDec(Qam::Qam256), input, output))
        }
        EqConstellation::Qam1024 => {
            dispatch!(simd => mma_start(simd, p, GridDec(Qam::Qam1024), input, output))
        }
        EqConstellation::Bpsk => dispatch!(simd => paths(simd, p, BpskDec, input, output)),
        EqConstellation::Psk8 => dispatch!(simd => paths(simd, p, Psk8Dec, input, output)),
        _ => dispatch!(simd => paths(simd, p, QpskDec, input, output)),
    }
}

// ------------------------------------------------------------------------------- decisions

/// The decision of one constellation, a type per loop.
trait Dec: Copy {
    /// The CMA radius of the constant-modulus error: 1 for the PSK constellations; the square
    /// grids never run the constant-modulus branch (their blind symbols take the multi-modulus
    /// cost), their value is that of the scalar's loops.
    fn r2(self) -> f32;
    /// The decision of `[z.re, z.im, z.re, z.im]` (`EqConstellation::decide`) as
    /// `[d.re, d.im, d.re, d.im]`.
    fn decide_v<S: SimdToken>(self, simd: S, z: f32x4<S>) -> f32x4<S>;
    /// `EqConstellation::decide` of `z`.
    #[inline(always)]
    fn decide<S: SimdToken>(self, simd: S, z: C32) -> C32 {
        lanes01(self.decide_v(simd, pair(simd, z)))
    }
}

/// `[z.re, z.im, z.re, z.im]`.
#[inline(always)]
fn pair<S: SimdToken>(simd: S, z: C32) -> f32x4<S> {
    f32x4::simd_from(simd, [z.re, z.im, z.re, z.im])
}

/// Lanes 0 and 1 of `v` as a complex value.
#[inline(always)]
fn lanes01<S: SimdToken>(v: f32x4<S>) -> C32 {
    let [re, im, _, _]: [f32; 4] = v.into();
    C32::new(re, im)
}

/// Every value of `v` splatted to a vector. No closure: with the level detected at run time
/// a closure is compiled without the target features of the level, so the vector operations in
/// it would stay calls.
#[inline(always)]
fn splat_all<S: SimdToken, const N: usize>(simd: S, v: [f32; N]) -> [f32x4<S>; N] {
    let mut out = [f32x4::splat(simd, 0.0); N];
    for (o, &l) in out.iter_mut().zip(&v) {
        *o = f32x4::splat(simd, l);
    }
    out
}

/// `select(v >= c, a, b)` per lane (NaN fails the comparison).
#[inline(always)]
fn pick<S: SimdToken>(simd: S, v: f32x4<S>, c: f32, a: f32x4<S>, b: f32x4<S>) -> f32x4<S> {
    simd.select_f32x4(v.simd_ge(f32x4::splat(simd, c)), a, b)
}

/// BPSK: `+1` for `re >= 0` (`-0.0` and NaN included), else `-1`; the imaginary part `+0`.
#[derive(Clone, Copy)]
struct BpskDec;

impl Dec for BpskDec {
    #[inline(always)]
    fn r2(self) -> f32 {
        CMA_R2
    }

    #[inline(always)]
    fn decide_v<S: SimdToken>(self, simd: S, z: f32x4<S>) -> f32x4<S> {
        // The sign of the real part in every lane.
        let re = simd.unzip_low_f32x4(z, z);
        let neg = re.simd_lt(f32x4::splat(simd, 0.0));
        let minus = f32x4::simd_from(simd, [-1.0, 0.0, -1.0, 0.0]);
        let plus = f32x4::simd_from(simd, [1.0, 0.0, 1.0, 0.0]);
        simd.select_f32x4(neg, minus, plus)
    }
}

/// QPSK: the sign test of each component (as BPSK), scaled by `1 / sqrt(2)`.
#[derive(Clone, Copy)]
struct QpskDec;

impl Dec for QpskDec {
    #[inline(always)]
    fn r2(self) -> f32 {
        CMA_R2
    }

    #[inline(always)]
    fn decide_v<S: SimdToken>(self, simd: S, z: f32x4<S>) -> f32x4<S> {
        let neg = z.simd_lt(f32x4::splat(simd, 0.0));
        simd.select_f32x4(neg, f32x4::splat(simd, -QPSK_A), f32x4::splat(simd, QPSK_A))
    }
}

/// 8PSK: the point of the octant of `costas` (not measured; the shared rule).
#[derive(Clone, Copy)]
struct Psk8Dec;

impl Dec for Psk8Dec {
    #[inline(always)]
    fn r2(self) -> f32 {
        CMA_R2
    }

    #[inline(always)]
    fn decide_v<S: SimdToken>(self, simd: S, z: f32x4<S>) -> f32x4<S> {
        let (re, im) = octant_point(lanes01(z));
        pair(simd, C32::new(re, im))
    }
}

/// 16-QAM: the level of each component by the three thresholds of the 16-QAM decision
/// (`v >= QAM16_Tk` is `t >= k` of `Qam::decide` with `t = v (√E / 2) + 2`): the lower pair by
/// `T1`, the upper pair by `T3`, the pair by `T2`; NaN fails every test and takes level 0.
#[derive(Clone, Copy)]
struct Qam16Dec;

impl Dec for Qam16Dec {
    #[inline(always)]
    fn r2(self) -> f32 {
        const R2: f32 = Qam::Qam16.cma_r2() as f32;
        R2
    }

    #[inline(always)]
    fn decide_v<S: SimdToken>(self, simd: S, v: f32x4<S>) -> f32x4<S> {
        let [l0, l1, l2, l3] = splat_all(simd, QAM16_LEVELS);
        let lo = pick(simd, v, QAM16_T1, l1, l0);
        let hi = pick(simd, v, QAM16_T3, l3, l2);
        pick(simd, v, QAM16_T2, hi, lo)
    }
}

/// `√E / 2` of 64-QAM rounded once to `f32`: half of the `f32` of `√E` (a halving is exact, so
/// both roundings give the same value).
const QAM64_HALF_SQRT_E: f32 = QAM64_SQRT_E * 0.5;

/// `t(v) = v (√E / 2) + 4` in `f32`, the argument of the 64-QAM decision of `Qam::decide`.
const fn qam64_arg(v: f32) -> f32 {
    v * QAM64_HALF_SQRT_E + 4.0
}

/// The finite `f32` of the order key `k` (`-0x7f7f_ffff ..= 0x7f7f_ffff`, the key of `-0` and
/// `+0` is 0): ascending keys are ascending values.
#[allow(
    clippy::cast_sign_loss,
    reason = "the magnitude of a key within the finite range"
)]
const fn from_key(k: i64) -> f32 {
    if k < 0 {
        f32::from_bits(0x8000_0000 | (-k) as u32)
    } else {
        f32::from_bits(k as u32)
    }
}

/// The smallest finite `v` with `t(v) >= c` ([`qam64_arg`]). `t` rises with `v` (a product
/// with a positive factor and a sum, each rounded to nearest, never fall), so `t(v) >= c` holds
/// exactly for `v >=` this threshold, for every `v` including the infinities, and fails for
/// NaN. A binary search over the order keys of the finite values; the build fails if the
/// threshold does not separate.
const fn qam64_threshold(c: f32) -> f32 {
    let (mut lo, mut hi) = (-0x7f7f_ffff_i64, 0x7f7f_ffff_i64);
    assert!(qam64_arg(from_key(hi)) >= c && qam64_arg(from_key(lo)) < c);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if qam64_arg(from_key(mid)) >= c {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert!(qam64_arg(from_key(lo)) < c && qam64_arg(from_key(hi)) >= c);
    from_key(hi)
}

/// `t >= k` of the 64-QAM decision as `v >= QAM64_T[k - 1]`, `k` = 1 to 7.
const QAM64_T: [f32; 7] = [
    qam64_threshold(1.0),
    qam64_threshold(2.0),
    qam64_threshold(3.0),
    qam64_threshold(4.0),
    qam64_threshold(5.0),
    qam64_threshold(6.0),
    qam64_threshold(7.0),
];

/// 64-QAM: the select tree of `Qam::decide` for both components in one vector, each test
/// `t >= k` (`t = v (√E / 2) + 4`) as the equivalent `v >= QAM64_T[k - 1]` (no product and sum
/// on the chain from one symbol to the next); NaN fails every test and takes level 0. The bits
/// of the level table of the scalar.
#[derive(Clone, Copy)]
struct Qam64Dec;

impl Dec for Qam64Dec {
    #[inline(always)]
    fn r2(self) -> f32 {
        const R2: f32 = Qam::Qam64.cma_r2() as f32;
        R2
    }

    #[inline(always)]
    fn decide_v<S: SimdToken>(self, simd: S, v: f32x4<S>) -> f32x4<S> {
        let [t1, t2, t3, t4, t5, t6, t7] = QAM64_T;
        let [l0, l1, l2, l3, l4, l5, l6, l7] = splat_all(simd, QAM64_LEVELS);
        let q0 = pick(simd, v, t1, l1, l0);
        let q1 = pick(simd, v, t3, l3, l2);
        let q2 = pick(simd, v, t5, l5, l4);
        let q3 = pick(simd, v, t7, l7, l6);
        let lo = pick(simd, v, t2, q1, q0);
        let hi = pick(simd, v, t6, q3, q2);
        pick(simd, v, t4, hi, lo)
    }
}

/// 256-QAM and 1024-QAM: `Qam::decide` (the index form of the grid; not measured).
#[derive(Clone, Copy)]
struct GridDec(Qam);

impl Dec for GridDec {
    #[inline(always)]
    fn r2(self) -> f32 {
        self.0.cma_r2() as f32
    }

    #[inline(always)]
    fn decide_v<S: SimdToken>(self, simd: S, z: f32x4<S>) -> f32x4<S> {
        pair(simd, self.0.decide(lanes01(z)))
    }
}

// ------------------------------------------------------------------------------- the step

/// `(cos, sin)` of the tracker phase `p` from the table of `rotate` with the interpolation of
/// `costas` (the cosine at `p` and at `p - quarter`, the fraction computed once); exactly
/// `(1, 0)` at phase 0 (the table's sine at 0 is not exactly 0).
#[inline(always)]
fn cos_sin(p: u32) -> Result<(f32, f32)> {
    if p == 0 {
        return Ok((1.0, 0.0));
    }
    let table = || Error::Internal("cosine table index");
    let idx = (p >> 20) as usize;
    let sidx = (idx + 3072) & 4095;
    let f = (p & 0xF_FFFF) as f32 * (1.0 / 1_048_576.0);
    let a = *COS_F32.get(idx).ok_or_else(table)?;
    let b = *COS_F32.get(idx + 1).ok_or_else(table)?;
    let sa = *COS_F32.get(sidx).ok_or_else(table)?;
    let sb = *COS_F32.get(sidx + 1).ok_or_else(table)?;
    Ok((a + (b - a) * f, sa + (sb - sa) * f))
}

/// The result of one symbol after a finite filter output: the output `z`, the value to feed
/// back and the factor `g` of the update (`None` when it is not finite or the forward window is
/// silent).
struct Stepped {
    z: C32,
    feedback: C32,
    g: Option<C32>,
}

/// Steps 2, 3, 4 (with the given `forward` power and step `m`) and 6 of the contract for the
/// filter output `y` (finite) in the mode `mode`: the derotation, the decision, `mse`, the error
/// of the mode, `g = m e` and the tracker.
#[inline(always)]
fn step<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    mode: EqMode,
    y: C32,
    forward: f32,
    m: f32,
) -> Result<Stepped> {
    let (c, s) = cos_sin(*p.phase)?;
    let z = derotate(y, c, s);
    let d = k.decide(simd, z);
    let ed = C32::new(z.re - d.re, z.im - d.im);
    let pe = ed.re * ed.re + ed.im * ed.im;
    if pe.is_finite() {
        *p.mse = flush_denormal(*p.mse + MSE_ALPHA * (pe - *p.mse));
    }
    let (e, feedback) = match mode {
        EqMode::Cma => {
            let f = (y.re * y.re + y.im * y.im) - k.r2();
            let e = C32::new(clip(y.re * f, CMA_CLIP), clip(y.im * f, CMA_CLIP));
            (e, C32::new(0.0, 0.0))
        }
        EqMode::Decision => (rotate(ed, c, s), rotate(d, c, s)),
    };
    let g = C32::new(m * e.re, m * e.im);
    track(p.phase, p.freq, p.kp, p.ki, z, d);
    // A forward window of silence adapts nothing and feeds nothing back (D839).
    let live = forward != 0.0;
    Ok(Stepped {
        z,
        feedback: if live { feedback } else { C32::new(0.0, 0.0) },
        g: (live && g.re.is_finite() && g.im.is_finite()).then_some(g),
    })
}

/// One blind symbol of the multi-modulus start (the square grids) after the finite filter
/// output `y`, with the radius `r` of one axis: the derotation, the decision and `mse` (as
/// [`step`]), `e = (clip(z.re (z.re² - r)), clip(z.im (z.im² - r))) e^(j theta)`, `g = m e` and
/// the tracker; the fed-back value is 0.
#[inline(always)]
fn step_mma<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    r: f32,
    y: C32,
    forward: f32,
    m: f32,
) -> Result<Stepped> {
    let (c, s) = cos_sin(*p.phase)?;
    let z = derotate(y, c, s);
    let d = k.decide(simd, z);
    let ed = C32::new(z.re - d.re, z.im - d.im);
    let pe = ed.re * ed.re + ed.im * ed.im;
    if pe.is_finite() {
        *p.mse = flush_denormal(*p.mse + MSE_ALPHA * (pe - *p.mse));
    }
    let ez = C32::new(
        clip(z.re * (z.re * z.re - r), CMA_CLIP),
        clip(z.im * (z.im * z.im - r), CMA_CLIP),
    );
    let e = rotate(ez, c, s);
    let g = C32::new(m * e.re, m * e.im);
    track(p.phase, p.freq, p.kp, p.ki, z, d);
    let live = forward != 0.0;
    Ok(Stepped {
        z,
        feedback: C32::new(0.0, 0.0),
        g: (live && g.re.is_finite() && g.im.is_finite()).then_some(g),
    })
}

/// The result of [`step_vec`]: the output `z` and the update factor `g` with its lanes
/// `[g.re, g.im, g.re, g.im]` (`None` when it is not finite or the forward window is silent).
struct SteppedV<S: SimdToken> {
    z: C32,
    g: Option<f32x4<S>>,
}

/// [`step`] of the linear path on vectors of the two components in decision mode, from the
/// filter output `y = [y.re, y.im, y.re, y.im]` (finite), with `cv = [c, c, c, c]`,
/// `sv = [s, -s, s, -s]` and `rev` the lanes reversed (`[im, re, im, re]`):
/// `z = y cv + rev(y) sv` is the derotation of the contract, `(y.re c + y.im s,
/// y.im c - y.re s)` (`x - y` is `x + (-y)` and `y.re (-s)` is `-(y.re s)` exactly, sums and
/// products commute); the decision in lanes, `ed = z - d`, `e = ed cv - rev(ed) sv`, that is
/// `(ed.re c - ed.im s, ed.im c + ed.re s)` = `ed e^(j theta)` of the contract, and `g = m e`;
/// `mse` and the tracker from the lanes, as in [`step`]. CMA mode takes [`step`].
#[inline(always)]
fn step_vec<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    y: f32x4<S>,
    forward: f32,
    m: f32,
) -> Result<SteppedV<S>> {
    if *p.mode == EqMode::Cma {
        let st = step(simd, p, k, EqMode::Cma, lanes01(y), forward, m)?;
        return Ok(SteppedV {
            z: st.z,
            // Not `Option::map`: a closure loses the target features of the level detected
            // at run time (see `splat_all`).
            g: st
                .g
                .is_some()
                .then_some(pair(simd, st.g.unwrap_or_default())),
        });
    }
    let (c, s) = cos_sin(*p.phase)?;
    let cv = f32x4::splat(simd, c);
    let odd = u32x4::simd_from(simd, [0, SIGN_BIT, 0, SIGN_BIT]);
    let sv: f32x4<S> = (f32x4::splat(simd, s).bitcast::<u32x4<S>>() ^ odd).bitcast();
    let nsv: f32x4<S> = (sv.bitcast::<u32x4<S>>() ^ u32x4::splat(simd, SIGN_BIT)).bitcast();
    let zv = y * cv + y.reverse() * sv;
    let dv = k.decide_v(simd, zv);
    let edv = zv - dv;
    let ev = edv * cv + edv.reverse() * nsv;
    let gv = f32x4::splat(simd, m) * ev;
    let (z, d, ed, g) = (lanes01(zv), lanes01(dv), lanes01(edv), lanes01(gv));
    let pe = ed.re * ed.re + ed.im * ed.im;
    if pe.is_finite() {
        *p.mse = flush_denormal(*p.mse + MSE_ALPHA * (pe - *p.mse));
    }
    track(p.phase, p.freq, p.kp, p.ki, z, d);
    // A forward window of silence adapts nothing (D839).
    let live = forward != 0.0;
    Ok(SteppedV {
        z,
        g: (live && g.re.is_finite() && g.im.is_finite()).then_some(gv),
    })
}

// ------------------------------------------------------------------------------- vectors

/// The constants of the weight update in lanes.
#[derive(Clone, Copy)]
struct UpdateConsts<S: SimdToken> {
    gr: f32x4<S>,
    gi: f32x4<S>,
    zero: f32x4<S>,
    flush: f32x4<S>,
    abs: u32x4<S>,
    max: i32x4<S>,
}

impl<S: SimdToken> UpdateConsts<S> {
    /// The constants of the update with `g = [g.re, g.im, g.re, g.im]`.
    #[inline(always)]
    fn new(simd: S, g: f32x4<S>) -> Self {
        Self {
            gr: simd.unzip_low_f32x4(g, g),
            gi: simd.unzip_high_f32x4(g, g),
            zero: f32x4::splat(simd, 0.0),
            flush: f32x4::splat(simd, FLUSH),
            abs: u32x4::splat(simd, ABS_BITS),
            max: i32x4::splat(simd, MAX_BITS),
        }
    }

    /// `flush_denormal(v)` per lane, then the lanes of `mask` (all ones or zero) kept: `+0`
    /// below the threshold and on the padding, NaN kept.
    #[inline(always)]
    fn flush_masked(self, simd: S, v: f32x4<S>, mask: u32x4<S>) -> f32x4<S> {
        let bits: u32x4<S> = v.bitcast();
        let mag: f32x4<S> = (bits & self.abs).bitcast();
        let small = mag.simd_lt(self.flush);
        let kept = simd.select_f32x4(small, self.zero, v);
        (kept.bitcast::<u32x4<S>>() & mask).bitcast()
    }

    /// The lanes of `v` that are not finite (the magnitude bits above those of `f32::MAX`).
    #[inline(always)]
    fn not_finite(self, v: f32x4<S>) -> mask32x4<S> {
        let mag: i32x4<S> = (v.bitcast::<u32x4<S>>() & self.abs).bitcast();
        mag.simd_gt(self.max)
    }

    /// The new weights of one quad: `flush_denormal(w - g conj(x))` per component with
    /// `g conj(x) = (g.re x.re + g.im x.im, g.im x.re - g.re x.im)`, masked.
    #[inline(always)]
    fn weights(
        self,
        simd: S,
        (xr, xi): (f32x4<S>, f32x4<S>),
        (wr, wi): (f32x4<S>, f32x4<S>),
        mask: u32x4<S>,
    ) -> (f32x4<S>, f32x4<S>) {
        let cr = self.gr * xr + self.gi * xi;
        let ci = self.gi * xr - self.gr * xi;
        (
            self.flush_masked(simd, wr - cr, mask),
            self.flush_masked(simd, wi - ci, mask),
        )
    }
}

/// The partial sums of the filter of one symbol: `re[0]`/`im[0]` the partial sums 0 to 3 of
/// the real/imaginary part, `re[1]`/`im[1]` those of 4 to 7.
#[derive(Clone, Copy)]
struct Sums<S: SimdToken> {
    re: [f32x4<S>; 2],
    im: [f32x4<S>; 2],
}

/// The tree of the contract on both parts in one vector: `s[k] = a[k] + a[k + 4]`,
/// `t[k] = s[k] + s[k + 2]`, `t[0] + t[1]`; returns `[y.re, y.im, y.re, y.im]`.
#[inline(always)]
fn tree2<S: SimdToken>(simd: S, a: Sums<S>) -> f32x4<S> {
    let [r0, r1] = a.re;
    let [i0, i1] = a.im;
    let sr: f64x2<S> = (r0 + r1).bitcast();
    let si: f64x2<S> = (i0 + i1).bitcast();
    // `[s0, s1]` of both parts and `[s2, s3]` of both parts.
    let lo: f32x4<S> = simd.zip_low_f64x2(sr, si).bitcast();
    let hi: f32x4<S> = simd.zip_high_f64x2(sr, si).bitcast();
    // `[t0.re, t1.re, t0.im, t1.im]`.
    let t = lo + hi;
    simd.unzip_low_f32x4(t, t) + simd.unzip_high_f32x4(t, t)
}

// ------------------------------------------------------------------------------- linear path

/// The working copy of the linear path.
struct Work {
    /// The history, newest first: symbol `k` of a run at `RUN - 1 - k`, the history before the
    /// run from `RUN` on.
    xr: [f32; HIST],
    xi: [f32; HIST],
    /// The weights, zero after the `N` forward taps.
    wr: [f32; PADDED_MAX],
    wi: [f32; PADDED_MAX],
    /// All ones for the `N` weights, zero for the padding.
    mask: [u32; PADDED_MAX],
    /// `|x|²` of the history values.
    mag: [f32; HIST],
    /// The window power and the step `mu / (P + eps)` of the symbol at each position of a run.
    power: [f32; RUN],
    steps: [f32; RUN],
}

impl Work {
    /// All zero (the padding stays so).
    const ZERO: Self = Self {
        xr: [0.0; HIST],
        xi: [0.0; HIST],
        wr: [0.0; PADDED_MAX],
        wi: [0.0; PADDED_MAX],
        mask: [0; PADDED_MAX],
        mag: [0.0; HIST],
        power: [0.0; RUN],
        steps: [0.0; RUN],
    };

    /// The state into the working copy.
    fn load(&mut self, p: &EqualizeParts<'_>) {
        let hist = self.xr.iter_mut().zip(self.xi.iter_mut()).skip(RUN);
        for ((r, i), h) in hist.zip(p.hist.iter()) {
            (*r, *i) = (h.re, h.im);
        }
        let weights = self
            .wr
            .iter_mut()
            .zip(self.wi.iter_mut())
            .zip(self.mask.iter_mut());
        for (((r, i), m), w) in weights.zip(p.weights.iter()) {
            (*r, *i, *m) = (w.re, w.im, u32::MAX);
        }
    }

    /// The working copy back into the state.
    fn store(&self, p: &mut EqualizeParts<'_>) {
        for ((w, &r), &i) in p.weights.iter_mut().zip(&self.wr).zip(&self.wi) {
            *w = C32::new(r, i);
        }
        let hist = self.xr.iter().zip(&self.xi).skip(RUN);
        for (h, (&r, &i)) in p.hist.iter_mut().zip(hist) {
            *h = C32::new(r, i);
        }
    }

    /// The start weights (the centre forward tap 1, the others 0; the padding stays 0).
    fn start(&mut self, taps: usize) {
        let centre = taps / 2;
        for (i, (r, im)) in self
            .wr
            .iter_mut()
            .zip(self.wi.iter_mut())
            .take(taps)
            .enumerate()
        {
            *r = if i == centre { 1.0 } else { 0.0 };
            *im = 0.0;
        }
    }
}

/// One quad of a pass over the weights ([`pass`]): with `UPD` the new weights of the quad from
/// the window values `x` (stored, and added to the finite test `bad`), then the products of the
/// window values `fx` with the (new) weights added to the partial sums `(re, im)` of the quad.
#[allow(
    clippy::too_many_arguments,
    reason = "the streams of one quad, inlined"
)]
#[inline(always)]
fn quad<S: SimdToken, const UPD: bool>(
    simd: S,
    u: &UpdateConsts<S>,
    bad: &mut mask32x4<S>,
    (re, im): (&mut f32x4<S>, &mut f32x4<S>),
    (xr, xi): (&[f32; QUAD], &[f32; QUAD]),
    (fr, fi): (&[f32; QUAD], &[f32; QUAD]),
    (wr, wi): (&mut [f32; QUAD], &mut [f32; QUAD]),
    m: &[u32; QUAD],
) {
    let mut wv = (f32x4::simd_from(simd, *wr), f32x4::simd_from(simd, *wi));
    if UPD {
        let x = (f32x4::simd_from(simd, *xr), f32x4::simd_from(simd, *xi));
        let (nr, ni) = u.weights(simd, x, wv, u32x4::simd_from(simd, *m));
        *bad = *bad | u.not_finite(nr) | u.not_finite(ni);
        *wr = nr.into();
        *wi = ni.into();
        wv = (nr, ni);
    }
    let (ar, ai) = (f32x4::simd_from(simd, *fr), f32x4::simd_from(simd, *fi));
    let (br, bi) = wv;
    *re += ar * br - ai * bi;
    *im += ar * bi + ai * br;
}

/// The two halves of a block of eight lanes.
#[inline(always)]
fn halves<T>(v: &[T; 8]) -> Option<(&[T; QUAD], &[T; QUAD])> {
    let (a, b) = v.split_first_chunk::<QUAD>()?;
    Some((a, b.first_chunk::<QUAD>()?))
}

/// [`halves`] of a mutable block.
#[inline(always)]
fn halves_mut<T>(v: &mut [T; 8]) -> Option<(&mut [T; QUAD], &mut [T; QUAD])> {
    let (a, b) = v.split_first_chunk_mut::<QUAD>()?;
    Some((a, b.first_chunk_mut::<QUAD>()?))
}

/// A pass over the `lanes` padded weights (a multiple of [`QUAD`]): with `UPD` the update of
/// the weights with the window from `at` (step 5); then the filter of the window from `fat`
/// with the (new) weights, in the order of `dot_complex` (lanes 0 to 3 of a block of eight to
/// the partial sums 0 to 3, lanes 4 to 7 to 4 to 7, a last half block to 0 to 3). Returns
/// whether a new weight is not finite and the filter output `[y.re, y.im, y.re, y.im]`.
#[allow(
    clippy::large_stack_frames,
    reason = "the lint counts the slices, chunks and vectors of the inlined quads before \
              optimization; the pass keeps them in registers"
)]
#[inline(always)]
fn pass<S: SimdToken, const UPD: bool>(
    simd: S,
    w: &mut Work,
    at: usize,
    fat: usize,
    lanes: usize,
    g: f32x4<S>,
) -> Option<(bool, f32x4<S>)> {
    let u = UpdateConsts::new(simd, g);
    let mut bad = mask32x4::splat(simd, false);
    let z = f32x4::splat(simd, 0.0);
    let (mut r0, mut i0, mut r1, mut i1) = (z, z, z, z);
    let Work {
        xr,
        xi,
        wr,
        wi,
        mask,
        ..
    } = w;
    let (xr8, xr4) = xr.get(at..at + lanes)?.as_chunks::<8>();
    let (xi8, xi4) = xi.get(at..at + lanes)?.as_chunks::<8>();
    let (fr8, fr4) = xr.get(fat..fat + lanes)?.as_chunks::<8>();
    let (fi8, fi4) = xi.get(fat..fat + lanes)?.as_chunks::<8>();
    let (wr8, wr4) = wr.get_mut(..lanes)?.as_chunks_mut::<8>();
    let (wi8, wi4) = wi.get_mut(..lanes)?.as_chunks_mut::<8>();
    let (m8, m4) = mask.get(..lanes)?.as_chunks::<8>();
    let blocks = xr8
        .iter()
        .zip(xi8)
        .zip(fr8.iter().zip(fi8))
        .zip(wr8.iter_mut().zip(wi8.iter_mut()))
        .zip(m8);
    for ((((xr, xi), (fr, fi)), (wr, wi)), m) in blocks {
        let ((xr0, xr1), (xi0, xi1)) = (halves(xr)?, halves(xi)?);
        let ((fr0, fr1), (fi0, fi1)) = (halves(fr)?, halves(fi)?);
        let ((wr0, wr1), (wi0, wi1)) = (halves_mut(wr)?, halves_mut(wi)?);
        let (m0, m1) = halves(m)?;
        quad::<S, UPD>(
            simd,
            &u,
            &mut bad,
            (&mut r0, &mut i0),
            (xr0, xi0),
            (fr0, fi0),
            (wr0, wi0),
            m0,
        );
        quad::<S, UPD>(
            simd,
            &u,
            &mut bad,
            (&mut r1, &mut i1),
            (xr1, xi1),
            (fr1, fi1),
            (wr1, wi1),
            m1,
        );
    }
    if let (Some(xr), Some(xi), Some(fr), Some(fi), Some(wr), Some(wi), Some(m)) = (
        xr4.first_chunk::<QUAD>(),
        xi4.first_chunk::<QUAD>(),
        fr4.first_chunk::<QUAD>(),
        fi4.first_chunk::<QUAD>(),
        wr4.first_chunk_mut::<QUAD>(),
        wi4.first_chunk_mut::<QUAD>(),
        m4.first_chunk::<QUAD>(),
    ) {
        quad::<S, UPD>(
            simd,
            &u,
            &mut bad,
            (&mut r0, &mut i0),
            (xr, xi),
            (fr, fi),
            (wr, wi),
            m,
        );
    }
    let sums = Sums {
        re: [r0, r1],
        im: [i0, i1],
    };
    Some((bad.any_true(), tree2(simd, sums)))
}

/// The filter of the window from `at` over `lanes` (a multiple of [`QUAD`]) padded weights.
#[inline(always)]
fn filter<S: SimdToken>(simd: S, w: &mut Work, at: usize, lanes: usize) -> Option<f32x4<S>> {
    Some(pass::<S, false>(simd, w, at, at, lanes, f32x4::splat(simd, 0.0))?.1)
}

/// The update of the weights with the window from `at` (step 5): returns whether a new weight
/// is not finite.
#[inline(always)]
fn update<S: SimdToken>(
    simd: S,
    w: &mut Work,
    at: usize,
    lanes: usize,
    g: f32x4<S>,
) -> Option<bool> {
    Some(pass::<S, true>(simd, w, at, at, lanes, g)?.0)
}

/// The update of the weights with the window from `at` fused with the filter of the window from
/// `at - 1` (the next symbol) with the new weights: returns whether a new weight is not finite
/// and the filter output of the next symbol (`[y.re, y.im, y.re, y.im]`; not used when a weight
/// is not finite).
#[inline(always)]
fn update_filter<S: SimdToken>(
    simd: S,
    w: &mut Work,
    at: usize,
    lanes: usize,
    g: f32x4<S>,
) -> Option<(bool, f32x4<S>)> {
    pass::<S, true>(simd, w, at, at.checked_sub(1)?, lanes, g)
}

/// The update of the weights with the window from `at` (step 5) as a loop of its own over the
/// quads of the padded weights, without the filter: returns whether a new weight is not finite.
#[inline(always)]
fn update_loop<S: SimdToken>(
    simd: S,
    w: &mut Work,
    at: usize,
    lanes: usize,
    g: f32x4<S>,
) -> Option<bool> {
    let u = UpdateConsts::new(simd, g);
    let mut bad = mask32x4::splat(simd, false);
    let Work {
        xr,
        xi,
        wr,
        wi,
        mask,
        ..
    } = w;
    let (xr4, _) = xr.get(at..at + lanes)?.as_chunks::<QUAD>();
    let (xi4, _) = xi.get(at..at + lanes)?.as_chunks::<QUAD>();
    let (wr4, _) = wr.get_mut(..lanes)?.as_chunks_mut::<QUAD>();
    let (wi4, _) = wi.get_mut(..lanes)?.as_chunks_mut::<QUAD>();
    let (m4, _) = mask.get(..lanes)?.as_chunks::<QUAD>();
    let quads = xr4
        .iter()
        .zip(xi4)
        .zip(wr4.iter_mut().zip(wi4.iter_mut()))
        .zip(m4);
    for (((xr, xi), (wr, wi)), m) in quads {
        let x = (f32x4::simd_from(simd, *xr), f32x4::simd_from(simd, *xi));
        let wv = (f32x4::simd_from(simd, *wr), f32x4::simd_from(simd, *wi));
        let (nr, ni) = u.weights(simd, x, wv, u32x4::simd_from(simd, *m));
        bad = bad | u.not_finite(nr) | u.not_finite(ni);
        *wr = nr.into();
        *wi = ni.into();
    }
    Some(bad.any_true())
}

/// Whether the level fuses the update of a symbol with the filter of the next one
/// ([`update_filter`]) or runs the update as a loop of its own ([`update_loop`]) and the filter
/// of every symbol on its own, chosen per level by cycles.
#[inline(always)]
fn fused<S: SimdToken>(_simd: S) -> bool {
    false
}

/// The four lanes from `at` of `v` as a vector.
#[inline(always)]
fn load4<S: SimdToken>(simd: S, v: &[f32], at: usize) -> Option<f32x4<S>> {
    Some(f32x4::from_slice(simd, v.get(at..at + QUAD)?))
}

/// `v`, or zero when a component is not finite (the value the history stores).
#[inline(always)]
fn sanitize(v: C32) -> C32 {
    if v.re.is_finite() && v.im.is_finite() {
        v
    } else {
        C32::new(0.0, 0.0)
    }
}

/// The start of a run: the symbols `xs` into the history (from `first` on, newest first),
/// `|x|²` of every value of the windows of the run, the window powers of all symbols side by
/// side (each in ascending order from `+0.0`) and the steps `mu / (P + eps)` of the run (the
/// symbols before `cma_left` in CMA mode, the rule of `advance`).
#[inline(always)]
fn prepare_run<S: SimdToken>(
    simd: S,
    p: &EqualizeParts<'_>,
    w: &mut Work,
    xs: &[C32],
    first: usize,
) -> Option<()> {
    let n = p.taps;
    let fresh =
        w.xr.get_mut(first..RUN)?
            .iter_mut()
            .zip(w.xi.get_mut(first..RUN)?.iter_mut())
            .rev();
    for ((r, i), &x) in fresh.zip(xs) {
        let v = sanitize(x);
        (*r, *i) = (v.re, v.im);
    }
    // |x|² of the values `first..RUN + n - 1`, by whole quads from the quad boundary below
    // `first` (the values outside are history or stale, finite, and not used).
    let used = RUN + n - 1;
    let below = first - first % QUAD;
    let mut j = below;
    while j < used {
        let (r, i) = (load4(simd, &w.xr, j)?, load4(simd, &w.xi, j)?);
        (r * r + i * i).store_slice(w.mag.get_mut(j..j + QUAD)?);
        j += QUAD;
    }
    // The window powers: position `q` sums `mag[q..q + n]` in ascending order, the positions of
    // a quad side by side; the steps after them.
    let cma_left = match *p.mode {
        EqMode::Decision => 0,
        EqMode::Cma if p.cma_symbols == u32::MAX => RUN,
        EqMode::Cma => p.cma_symbols.saturating_sub(*p.count) as usize,
    };
    let eps = f32x4::splat(simd, NLMS_EPS);
    // The positions from `first` down to the quad boundary below it, so that the quads are
    // whole: the positions below `first` are computed on stale values and never used.
    let mut q = below;
    while q < RUN {
        let mut pw = f32x4::splat(simd, 0.0);
        for i in 0..n {
            pw += load4(simd, &w.mag, q + i)?;
        }
        pw.store_slice(w.power.get_mut(q..q + QUAD)?);
        // Position `q + l` holds symbol `RUN - 1 - q - l` of the run.
        let mut mus = [p.mu_dd; QUAD];
        for (l, mu) in mus.iter_mut().enumerate() {
            if RUN - 1 - (q + l) < cma_left {
                *mu = p.mu_cma;
            }
        }
        let mu = f32x4::simd_from(simd, mus);
        (mu / (pw + eps)).store_slice(w.steps.get_mut(q..q + QUAD)?);
        q += QUAD;
    }
    Some(())
}

/// The equalizer without feedback taps: runs of [`RUN`] symbols on the working copy.
#[inline(always)]
fn linear<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    input: &[C32],
    output: &mut [C32],
) -> Result<()> {
    let mut w = Work::ZERO;
    w.load(p);
    let result = linear_runs(simd, p, k, &mut w, input, output);
    // The state is written back also after an (internal) error.
    w.store(p);
    result
}

/// The runs of [`linear`]; on return the history is at `RUN..RUN + N`.
#[inline(always)]
fn linear_runs<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    w: &mut Work,
    input: &[C32],
    output: &mut [C32],
) -> Result<()> {
    let n = p.taps;
    let lanes = n.next_multiple_of(QUAD);
    for (xs, ys) in input.chunks(RUN).zip(output.chunks_mut(RUN)) {
        let first = RUN - xs.len();
        prepare_run(simd, p, w, xs, first).ok_or_else(index)?;
        // The filter output of the next symbol from the fused pass, if it ran.
        let mut pending: Option<f32x4<S>> = None;
        for (j, (o, &raw)) in ys.iter_mut().zip(xs).enumerate() {
            let at = RUN - 1 - j;
            let yv = match pending.take() {
                Some(v) => v,
                None => filter(simd, w, at, lanes).ok_or_else(index)?,
            };
            let y = lanes01(yv);
            let finite = raw.re.is_finite() && raw.im.is_finite();
            *o = if finite && y.re.is_finite() && y.im.is_finite() {
                let (&pq, &m) = w.power.get(at).zip(w.steps.get(at)).ok_or_else(index)?;
                let st = step_vec(simd, p, k, yv, pq, m)?;
                if let Some(g) = st.g {
                    if !fused(simd) {
                        if update_loop(simd, w, at, lanes, g).ok_or_else(index)? {
                            w.start(n);
                        }
                    } else if at > first {
                        let (bad, next) = update_filter(simd, w, at, lanes, g).ok_or_else(index)?;
                        if bad {
                            w.start(n);
                        } else {
                            pending = Some(next);
                        }
                    } else if update(simd, w, at, lanes, g).ok_or_else(index)? {
                        w.start(n);
                    }
                }
                st.z
            } else {
                C32::new(0.0, 0.0)
            };
            advance(p.mode, p.count, p.cma_symbols);
        }
        // The window of the last symbol becomes the history before the next run.
        w.xr.copy_within(first..first + n, RUN);
        w.xi.copy_within(first..first + n, RUN);
    }
    Ok(())
}

// ------------------------------------------------------------------------------- joint path

/// `dot_complex` of the joint history and the weights at the level of `simd` (the order of the
/// contract), as `[y.re, y.im]`.
#[inline(always)]
fn dot<S: SimdToken>(simd: S, x: &[C32], w: &[C32]) -> C32 {
    let (re, im) = dot_complex_partials(simd, cast_slice(x), cast_slice(w));
    C32::new(tree(re), tree(im))
}

/// The window power `P = Σ (x.re x.re + x.im x.im)` in ascending order from `+0.0` and its
/// value after the first `n` elements (the forward part).
#[inline(always)]
fn window_power(x: &[C32], n: usize) -> (f32, f32) {
    let mut pw = 0.0f32;
    let mut forward = 0.0f32;
    for (i, v) in x.iter().enumerate() {
        pw += v.re * v.re + v.im * v.im;
        if i + 1 == n {
            forward = pw;
        }
    }
    (forward, pw)
}

/// The start weights of the joint vector (`taps` forward taps).
fn start_weights(w: &mut [C32], taps: usize) {
    let centre = taps / 2;
    for (i, v) in w.iter_mut().enumerate() {
        *v = if i == centre {
            C32::new(1.0, 0.0)
        } else {
            C32::new(0.0, 0.0)
        };
    }
}

/// Step 5 on the interleaved joint vector: four weights per step split into their parts in
/// lanes, the rest one by one; the start weights when a new weight is not finite.
#[inline(always)]
fn update_joint<S: SimdToken>(simd: S, w: &mut [C32], x: &[C32], g: C32, taps: usize) {
    let u = UpdateConsts::new(simd, pair(simd, g));
    let all = u32x4::splat(simd, u32::MAX);
    let mut bad = mask32x4::splat(simd, false);
    let wf: &mut [f32] = bytemuck::cast_slice_mut(w);
    let xf: &[f32] = cast_slice(x);
    let (wb, wrest) = wf.as_chunks_mut::<8>();
    let (xb, xrest) = xf.as_chunks::<8>();
    for (ws, xs) in wb.iter_mut().zip(xb) {
        let (xa, xc) = xs.split_at(4);
        let x = simd.deinterleave_f32x4(f32x4::from_slice(simd, xa), f32x4::from_slice(simd, xc));
        let (wa, wc) = ws.split_at(4);
        let wt = simd.deinterleave_f32x4(f32x4::from_slice(simd, wa), f32x4::from_slice(simd, wc));
        let (nr, ni) = u.weights(simd, x, wt, all);
        bad = bad | u.not_finite(nr) | u.not_finite(ni);
        let (wa, wc) = ws.split_at_mut(4);
        simd.zip_low_f32x4(nr, ni).store_slice(wa);
        simd.zip_high_f32x4(nr, ni).store_slice(wc);
    }
    let mut rest_bad = false;
    let (wq, _) = wrest.as_chunks_mut::<2>();
    let (xq, _) = xrest.as_chunks::<2>();
    for (wv, &[a, b]) in wq.iter_mut().zip(xq) {
        let cr = g.re * a + g.im * b;
        let ci = g.im * a - g.re * b;
        let [wr, wi] = *wv;
        let v = [flush_denormal(wr - cr), flush_denormal(wi - ci)];
        rest_bad |= !(v[0].is_finite() && v[1].is_finite());
        *wv = v;
    }
    if rest_bad || bad.any_true() {
        start_weights(w, taps);
    }
}

/// The equalizer with feedback taps: the joint history moves by one per symbol.
#[inline(always)]
fn joint<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    input: &[C32],
    output: &mut [C32],
) -> Result<()> {
    let n = p.taps;
    let len = p.hist.len();
    for (o, &raw) in output.iter_mut().zip(input) {
        let finite = raw.re.is_finite() && raw.im.is_finite();
        p.hist.copy_within(..n.saturating_sub(1), 1);
        if let Some(first) = p.hist.first_mut() {
            *first = sanitize(raw);
        }
        let y = dot(simd, p.hist, p.weights);
        let mode = *p.mode;
        let mut feedback = C32::new(0.0, 0.0);
        *o = if finite && y.re.is_finite() && y.im.is_finite() {
            let (forward, power) = window_power(p.hist, n);
            let mu = match mode {
                EqMode::Cma => p.mu_cma,
                EqMode::Decision => p.mu_dd,
            };
            let st = step(simd, p, k, mode, y, forward, mu / (power + NLMS_EPS))?;
            if let Some(g) = st.g {
                update_joint(simd, p.weights, p.hist, g, n);
            }
            feedback = st.feedback;
            st.z
        } else {
            C32::new(0.0, 0.0)
        };
        if len > n {
            p.hist.copy_within(n..len - 1, n + 1);
            if let Some(slot) = p.hist.get_mut(n) {
                *slot = feedback;
            }
        }
        advance(p.mode, p.count, p.cma_symbols);
    }
    Ok(())
}

/// The blind symbols of the multi-modulus start (the square grids): the joint vector moves by
/// one per symbol (any number of feedback taps; the fed-back values are 0 in this mode).
#[inline(always)]
fn mma<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    input: &[C32],
    output: &mut [C32],
) -> Result<()> {
    let n = p.taps;
    let len = p.hist.len();
    let r = p.constellation.mma_r2();
    for (o, &raw) in output.iter_mut().zip(input) {
        let finite = raw.re.is_finite() && raw.im.is_finite();
        p.hist.copy_within(..n.saturating_sub(1), 1);
        if let Some(first) = p.hist.first_mut() {
            *first = sanitize(raw);
        }
        let y = dot(simd, p.hist, p.weights);
        *o = if finite && y.re.is_finite() && y.im.is_finite() {
            let (forward, power) = window_power(p.hist, n);
            let st = step_mma(simd, p, k, r, y, forward, p.mu_cma / (power + NLMS_EPS))?;
            if let Some(g) = st.g {
                update_joint(simd, p.weights, p.hist, g, n);
            }
            st.z
        } else {
            C32::new(0.0, 0.0)
        };
        if len > n {
            p.hist.copy_within(n..len - 1, n + 1);
            if let Some(slot) = p.hist.get_mut(n) {
                *slot = C32::new(0.0, 0.0);
            }
        }
        advance(p.mode, p.count, p.cma_symbols);
    }
    Ok(())
}

/// The linear path without feedback taps, the joint path with them.
#[inline(always)]
fn paths<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    input: &[C32],
    output: &mut [C32],
) -> Result<()> {
    if p.hist.len() == p.taps {
        linear(simd, p, k, input, output)
    } else {
        joint(simd, p, k, input, output)
    }
}

/// The square grids: the blind symbols of the input with the multi-modulus cost ([`mma`]), the
/// rest in decision mode ([`paths`]).
#[inline(always)]
fn mma_start<S: SimdToken, K: Dec>(
    simd: S,
    p: &mut EqualizeParts<'_>,
    k: K,
    input: &[C32],
    output: &mut [C32],
) -> Result<()> {
    let blind = match *p.mode {
        EqMode::Decision => 0,
        EqMode::Cma if p.cma_symbols == u32::MAX => input.len(),
        EqMode::Cma => {
            usize::try_from(p.cma_symbols.saturating_sub(*p.count)).unwrap_or(usize::MAX)
        }
    };
    let split = blind.min(input.len());
    let (blind_in, rest_in) = input.split_at(split);
    let (blind_out, rest_out) = output.split_at_mut(split);
    if !blind_in.is_empty() {
        mma(simd, p, k, blind_in, blind_out)?;
    }
    if rest_in.is_empty() {
        Ok(())
    } else {
        paths(simd, p, k, rest_in, rest_out)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::vec::Vec;

    use fearless_simd::Simd as SimdToken;
    use sdrk_core::C32;
    use sdrk_core::kernels::constellation::Qam;
    use sdrk_core::kernels::equalize::EqConstellation;

    use super::{
        BpskDec, Dec, GridDec, Psk8Dec, QAM16_T1, QAM16_T2, QAM16_T3, QAM64_T, Qam16Dec, Qam64Dec,
        QpskDec, from_key,
    };
    use crate::level::dispatch;

    /// The order key of a finite `f32` (the inverse of [`from_key`]).
    fn key(v: f32) -> i64 {
        if v.is_sign_negative() {
            -i64::from(v.to_bits() & 0x7fff_ffff)
        } else {
            i64::from(v.to_bits())
        }
    }

    /// The values to test: around every threshold, the special values and a sweep of bit
    /// patterns.
    fn values() -> Vec<f32> {
        let mut v = Vec::new();
        for t in QAM64_T
            .into_iter()
            .chain([QAM16_T1, QAM16_T2, QAM16_T3, 0.0])
        {
            for k in key(t) - 2048..key(t) + 2048 {
                v.push(from_key(k));
            }
        }
        v.extend([
            0.0,
            -0.0,
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ]);
        let mut b = 0u32;
        while let Some(next) = b.checked_add(4099) {
            v.push(f32::from_bits(b));
            b = next;
        }
        v
    }

    fn check<S: SimdToken, K: Dec>(simd: S, k: K, c: EqConstellation, vals: &[f32]) {
        let bits = |d: C32| (d.re.to_bits(), d.im.to_bits());
        for (i, &a) in vals.iter().enumerate() {
            let b = vals[(i * 7 + 3) % vals.len()];
            let z = C32::new(a, b);
            assert_eq!(
                bits(k.decide(simd, z)),
                bits(c.decide(z)),
                "{c:?} {a:e} {b:e}"
            );
        }
    }

    /// Every vector decision has the bits of `EqConstellation::decide` (and so of
    /// `Qam::decide`) at the level of the running build.
    #[test]
    fn the_vector_decisions_give_the_bits_of_the_contract() {
        let vals = values();
        dispatch!(simd => {
            check(simd, BpskDec, EqConstellation::Bpsk, &vals);
            check(simd, QpskDec, EqConstellation::Qpsk, &vals);
            check(simd, Psk8Dec, EqConstellation::Psk8, &vals);
            check(simd, Qam16Dec, EqConstellation::Qam16, &vals);
            check(simd, Qam64Dec, EqConstellation::Qam64, &vals);
            check(simd, GridDec(Qam::Qam256), EqConstellation::Qam256, &vals);
            check(simd, GridDec(Qam::Qam1024), EqConstellation::Qam1024, &vals);
        });
    }
}
