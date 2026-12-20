//! `rds_shape`: the shaped biphase baseband of RDS, bit-exact with the scalar.
//!
//! The shaper has no feedback: the position of sample `n` is `x = (n 1187.5) / fs` (`f64`, a
//! product and a division, each rounded), and its value sums the pulse table at the offsets of
//! the four bits of a window that moves only when `floor(x) + 2` reaches the next bit (about
//! every 162 samples at 192 kHz). So a vector of samples computes its positions in `f64` lanes
//! and its values in `f32` lanes, with the scalar's operations in the scalar's order (O9,
//! IDOC-3):
//!
//! - `n` as `f64`: the scalar converts through `i64`, which is the correctly rounded value of
//!   `n`; the lanes form `(hi 2^32 - 2^52) + (2^52 + lo)` from the two 32-bit halves of `n`
//!   (both terms exact, one rounding), the same value for every `n`.
//! - `f = floor(x)`: the scalar's `(x as i64 - 1) + 1` for `0 <= x < 2^63` (`x <= 2^62` here,
//!   since `fs >= 4750`). Plain SSE2 has no rounding instruction; there `floor` is
//!   `t = (x + 2^52) - 2^52`, minus one where `t > x`, and `x` itself from `2^52` on (every
//!   such `x` is an integer).
//! - The offsets `x - (f - 1)`, `x - f`, `x - (f + 1)`, `x - (f + 2)` and
//!   `u = (d + 2) 256` as in the scalar; the scalar's index `min(u as u32, 1023)` is
//!   `floor(u)` clamped to `[0, 1023]` (the saturating cast gives 0 for a negative `u`
//!   and a NaN), and `fr = (u - idx) as f32` is the narrowing of the lanes.
//! - The integer index is the low bits of `idx + 2^52` (exact for an integer below `2^52`);
//!   `t[i] + (t[i + 1] - t[i]) fr` and the sum `(((0 + a0 v0) + a1 v1) + a2 v2) + a3 v3` in
//!   `f32` lanes. Where a vector has four lanes, the pair `t[i]`, `t[i + 1]` of a lane is one
//!   64-bit read and one unzip of two vectors of pairs splits them; wider vectors read every
//!   value on its own.
//! - The division: the IEEE quotient, at NEON by the reciprocal and two fused corrections
//!   (see [`divide`]).
//!
//! The exact range `4 <= x < 2^52` (every vector after the first `4 fs / 1187.5` samples of a
//! state, about 650 at 192 kHz): there `ulp(x) >= 2^-50`, and every step of the scalar after
//! `f` is exact. `d1 = x - f` is the fraction of `x` (a multiple of `ulp(x)` in `[0, 1)`); the
//! offsets `x - (f + j - 1)` are `d1 + 1 - j`, multiples of `2^-50` below 2 in magnitude, so
//! representable; `d + 2` lies in `[0, 4)`, a multiple of `2^-50`, and the product with 256 is
//! exact. So the scalar's `u` of the offset `j` is `256 d1 + 256 (3 - j)` exactly (below 1024,
//! the clamp never acts), its index `floor(256 d1) + 256 (3 - j)` and its fraction
//! `256 d1 - floor(256 d1)`, the same for the four offsets. The vector computes `w = 256 d1`
//! (exact), `floor(w)` and `w - floor(w)` once and reads the four pairs at the indices
//! `floor(w) + 768`, `+ 512`, `+ 256` and `+ 0`: the scalar's values bit for bit. Outside that
//! range (the first samples of a state, and positions from `2^52` on, which a state reaches
//! only after more than `2^54` samples) the vector takes the scalar's steps one by one.
//!
//! The window: where the last sample of a vector does not reach the next bit, the window is
//! the same for every sample of the vector (the positions do not decrease with `n`: the
//! product and the quotient of a larger `n` round to a value that is not smaller); otherwise
//! the window is moved sample by sample, with the callback called exactly as the scalar
//! calls it (the same number of calls in the same order), and every lane takes the window of
//! its sample. The samples of a call that do not fill a vector run the scalar.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::rds::{RDS_BIT_RATE_HZ, RDS_TABLE_LEN, RdsShape, RdsShapeState};
use sdrk_core::{Error, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;

/// `2^52`: from here on every `f64` is an integer.
const TWO_52: f64 = 4_503_599_627_370_496.0;

/// The bits of `2^52`.
const TWO_52_BITS: u64 = 0x4330_0000_0000_0000;

/// The bits of `2^84`.
const TWO_84_BITS: u64 = 0x4530_0000_0000_0000;

/// `2^84 + 2^52`.
const TWO_84_52: f64 = 19_342_813_118_337_666_422_669_312.0;

/// The highest table index of an interpolation.
const LAST: f64 = (RDS_TABLE_LEN - 2) as f64;

/// The state of the shaper during a call: the sample index, the next bit and the window.
struct Run<'a> {
    n: &'a mut u64,
    next: &'a mut i64,
    fifo: &'a mut [f32; 4],
}

/// `n` as `f64` in every lane (the value of the scalar's `to_f64`).
#[inline(always)]
fn to_f64<S: SimdToken>(simd: S, n: S::u64s) -> S::f64s {
    let hi: S::f64s = ((n >> 32u32) | TWO_84_BITS).bitcast();
    let lo: S::f64s = ((n & 0xFFFF_FFFFu64) | TWO_52_BITS).bitcast();
    (hi - S::f64s::splat(simd, TWO_84_52)) + lo
}

/// `floor(v)` of every lane of `v >= 0` (and of every `v` where the level rounds).
#[inline(always)]
fn floor<S: SimdToken>(simd: S, v: S::f64s) -> S::f64s {
    if crate::level::is_sse2_baseline(simd) {
        let big = S::f64s::splat(simd, TWO_52);
        let t = (v + big) - big;
        let t = t.simd_gt(v).select(t - 1.0, t);
        v.simd_ge(big).select(v, t)
    } else {
        v.floor()
    }
}

/// The fraction `u - i` and the index `i + 2^52` of the offsets `d`: `u = (d + 2) 256` and
/// `i = floor(u)` clamped to `[0, 1023]` (a NaN gives 0), the scalar's
/// `min(u as u32, 1023)`.
#[inline(always)]
fn offset_index<S: SimdToken>(simd: S, d: S::f64s) -> (S::f64s, S::f64s) {
    let u = (d + 2.0) * 256.0;
    let i = floor(simd, u);
    let i = i.simd_gt(0.0).select(i, S::f64s::splat(simd, 0.0));
    let i = i.simd_gt(LAST).select(S::f64s::splat(simd, LAST), i);
    (u - i, i + TWO_52)
}

/// The table pair `[t[k], t[k + 1]]` of `k = i + add` for the index `i + 2^52` of every lane
/// of `i`, as one 64-bit word per lane (`t[k]` in the low half).
#[inline(always)]
fn pair_words<S: SimdToken>(
    simd: S,
    table: &[f32; RDS_TABLE_LEN],
    i: S::f64s,
    add: usize,
) -> S::u64s {
    let i: S::u64s = i.bitcast();
    let is = i.as_slice();
    S::u64s::from_fn(simd, |l| {
        let k = (is.get(l).copied().unwrap_or(0) as usize + add) & 0x3FF;
        match table.get(k..k + 2) {
            Some(&[a, b]) => u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32),
            _ => 0,
        }
    })
}

/// `t[k] + (t[k + 1] - t[k]) fr` with `k = i + add` for the indices `i + 2^52` of two vectors
/// of positions (`il`: the lanes of the first, `ih`: of the second).
#[inline(always)]
fn interp<S: SimdToken>(
    simd: S,
    table: &[f32; RDS_TABLE_LEN],
    il: S::f64s,
    ih: S::f64s,
    fr: S::f32s,
    add: usize,
) -> S::f32s {
    let (a, b) = if S::f32s::LEN == 4 {
        // Vectors of four samples: one 64-bit read of the pair per sample, split by one
        // unzip of each half.
        let lo: S::f32s = pair_words(simd, table, il, add).bitcast();
        let hi: S::f32s = pair_words(simd, table, ih, add).bitcast();
        lo.deinterleave(hi)
    } else {
        let (il, ih): (S::u64s, S::u64s) = (il.bitcast(), ih.bitcast());
        let (il, ih) = (il.as_slice(), ih.as_slice());
        let h = S::f64s::LEN;
        let at = |l: usize| {
            let v = if l < h { il.get(l) } else { ih.get(l - h) };
            (v.copied().unwrap_or(0) as usize + add) & 0x3FF
        };
        let read = |i: usize| table.get(i).copied().unwrap_or(0.0);
        (
            S::f32s::from_fn(simd, |l| read(at(l))),
            S::f32s::from_fn(simd, |l| read(at(l) + 1)),
        )
    };
    a + (b - a) * fr
}

/// The interpolated table value of the offsets `lo` and `hi` of two vectors of positions, by
/// the steps of the scalar.
#[inline(always)]
fn interp_offsets<S: SimdToken>(
    simd: S,
    table: &[f32; RDS_TABLE_LEN],
    lo: S::f64s,
    hi: S::f64s,
) -> S::f32s {
    let (fl, il) = offset_index(simd, lo);
    let (fh, ih) = offset_index(simd, hi);
    interp(simd, table, il, ih, fl.narrow(fh), 0)
}

/// The rates for which [`divide`] may take the reciprocal form: finite and at most `2^500`,
/// so that no quotient, product or remainder of a position under- or overflows.
#[cfg(target_arch = "aarch64")]
const RECIPROCAL_MAX_RATE: f64 = f64::from_bits(0x5F30_0000_0000_0000);

/// `y / fs` of every lane, the IEEE quotient.
///
/// On AArch64 (`r = 1 / fs`, the IEEE quotient, from the caller, and `fs` finite and at most
/// `2^500`) by the reciprocal and two corrections with fused multiply-adds:
/// `q0 = y r`, `q1 = q0 + (y - fs q0) r`, `q = q1 + (y - fs q1) r`, each fused operation
/// rounded once. `q0` lies within 1.5 ulp of `y / fs` (two roundings of relative size
/// `2^-53`); the exact value of the first correction differs from `y / fs` by at most
/// `1.5 ulp 2^-52`, so `q1` is a faithful quotient. Then `y - fs q1` is exact and, by
/// Markstein's theorem (radix 2, `r` the correctly rounded reciprocal, `q1` faithful, no
/// underflow), `q1 + (y - fs q1) r` rounded once is the correctly rounded quotient `y / fs`.
/// A vector division of two `f64` takes 64 cycles on `cortex-a72` and two scalar divisions
/// 32 (`llvm-mca` 23.1.1 with D942), where the five fused operations take 10 issue slots;
/// on `cortex-a76` the vector division takes 7 cycles. Elsewhere, and for other rates, the
/// vector division (lane by lane at NEON, above `2^500`).
#[inline(always)]
fn divide<S: SimdToken>(simd: S, y: S::f64s, fs: f64, r: f64) -> S::f64s {
    #[cfg(target_arch = "aarch64")]
    if simd.level().as_neon().is_some() {
        if fs <= RECIPROCAL_MAX_RATE {
            let (b, r) = (S::f64s::splat(simd, fs), S::f64s::splat(simd, r));
            let q0 = y * r;
            let q1 = (-q0).mul_add_precise(b, y).mul_add_precise(r, q0);
            return (-q1).mul_add_precise(b, y).mul_add_precise(r, q1);
        }
        let ys = y.as_slice();
        return S::f64s::from_fn(simd, |l| ys.get(l).copied().unwrap_or(0.0) / fs);
    }
    let _ = r;
    y / S::f64s::splat(simd, fs)
}

/// The shaper over whole vectors of samples; returns the number of samples done.
#[inline(always)]
fn shape<S: SimdToken>(
    simd: S,
    table: &[f32; RDS_TABLE_LEN],
    fs: f64,
    run: &mut Run<'_>,
    bits: &mut dyn FnMut() -> i8,
    out: &mut [f32],
) -> usize {
    let l = S::f32s::LEN;
    let h = S::f64s::LEN;
    let rate = S::f64s::splat(simd, RDS_BIT_RATE_HZ);
    let recip = 1.0 / fs;
    let ramp = S::u64s::from_fn(simd, |i| i as u64);
    let (mut next, mut fifo) = (*run.next, *run.fifo);
    let mut n = *run.n;
    let groups = out.len() / l;
    let (body, _) = out.split_at_mut(groups * l);
    for o in body.chunks_exact_mut(l) {
        let n0 = S::u64s::splat(simd, n) + ramp;
        let n1 = S::u64s::splat(simd, n.wrapping_add(h as u64)) + ramp;
        let (x0, x1) = (
            divide(simd, to_f64(simd, n0) * rate, fs, recip),
            divide(simd, to_f64(simd, n1) * rate, fs, recip),
        );
        let (f0, f1) = (floor(simd, x0), floor(simd, x1));
        let f1_last = f1.as_slice().get(h - 1).copied().unwrap_or(0.0);
        let last = f1_last as i64;
        let a: [S::f32s; 4] = if next > last + 2 {
            [
                S::f32s::splat(simd, fifo[0]),
                S::f32s::splat(simd, fifo[1]),
                S::f32s::splat(simd, fifo[2]),
                S::f32s::splat(simd, fifo[3]),
            ]
        } else {
            // The window moves within this vector: sample by sample, as the scalar.
            let (fs0, fs1) = (f0.as_slice(), f1.as_slice());
            let mut w = [[0.0f32; 4]; 16];
            for (k, wk) in w.iter_mut().enumerate().take(l) {
                let f = if k < h { fs0.get(k) } else { fs1.get(k - h) };
                let k0 = f.copied().unwrap_or(0.0) as i64 - 1;
                while next <= k0 + 3 {
                    let a = if next >= 0 { f32::from(bits()) } else { 0.0 };
                    fifo = [fifo[1], fifo[2], fifo[3], a];
                    next += 1;
                }
                *wk = fifo;
            }
            core::array::from_fn(|j| {
                S::f32s::from_fn(simd, |k| {
                    w.get(k).and_then(|wk| wk.get(j)).copied().unwrap_or(0.0)
                })
            })
        };
        let first = x0.as_slice().first().copied().unwrap_or(0.0);
        let (v0, v1, v2, v3) = if first >= 4.0 && f1_last < TWO_52 {
            // `4 <= x < 2^52`: the steps of the scalar are exact (see the module
            // documentation), so the four offsets share the fraction and differ in the index
            // by 256.
            let (w0, w1) = ((x0 - f0) * 256.0, (x1 - f1) * 256.0);
            let (i0, i1) = (floor(simd, w0), floor(simd, w1));
            let fr: S::f32s = (w0 - i0).narrow(w1 - i1);
            let (k0, k1) = (i0 + TWO_52, i1 + TWO_52);
            (
                interp(simd, table, k0, k1, fr, 768),
                interp(simd, table, k0, k1, fr, 512),
                interp(simd, table, k0, k1, fr, 256),
                interp(simd, table, k0, k1, fr, 0),
            )
        } else {
            (
                interp_offsets(simd, table, x0 - (f0 - 1.0), x1 - (f1 - 1.0)),
                interp_offsets(simd, table, x0 - f0, x1 - f1),
                interp_offsets(simd, table, x0 - (f0 + 1.0), x1 - (f1 + 1.0)),
                interp_offsets(simd, table, x0 - (f0 + 2.0), x1 - (f1 + 2.0)),
            )
        };
        let zero = S::f32s::splat(simd, 0.0);
        let y = (((zero + a[0] * v0) + a[1] * v1) + a[2] * v2) + a[3] * v3;
        y.store_slice(o);
        n = n.wrapping_add(l as u64);
    }
    *run.n = n;
    *run.next = next;
    *run.fifo = fifo;
    groups * l
}

dispatch_fn!(fn run_shape(table: &[f32; RDS_TABLE_LEN], fs: f64, run: &mut Run<'_>, bits: &mut dyn FnMut() -> i8, out: &mut [f32], done: &mut usize) => shape_entry);

#[inline(always)]
fn shape_entry<S: SimdToken>(
    simd: S,
    table: &[f32; RDS_TABLE_LEN],
    fs: f64,
    run: &mut Run<'_>,
    bits: &mut dyn FnMut() -> i8,
    out: &mut [f32],
    done: &mut usize,
) {
    *done = shape(simd, table, fs, run, bits, out);
}

impl RdsShape for Simd {
    fn rds_shape<Tab: AsRef<[f32]>>(
        &self,
        s: &mut RdsShapeState<Tab>,
        bits: &mut dyn FnMut() -> i8,
        output: &mut [f32],
    ) -> Result<()> {
        let done = {
            let p = s.parts_mut();
            let table: &[f32; RDS_TABLE_LEN] = p
                .table
                .try_into()
                .map_err(|_| Error::Internal("rds pulse table index"))?;
            let mut run = Run {
                n: p.n,
                next: p.next,
                fifo: p.fifo,
            };
            let mut done = 0;
            run_shape(table, p.fs, &mut run, bits, output, &mut done);
            done
        };
        match output.get_mut(done..) {
            Some(o) if !o.is_empty() => Scalar.rds_shape(s, bits, o),
            _ => Ok(()),
        }
    }
}
