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
//! - The integer index is the low bits of `idx + 2^52` (exact for an integer below `2^52`),
//!   the table reads one load per lane and value; `t[i] + (t[i + 1] - t[i]) fr` and the sum
//!   `(((0 + a0 v0) + a1 v1) + a2 v2) + a3 v3` in `f32` lanes.
//!
//! The window: where the last sample of a vector does not reach the next bit, the window is
//! the same for every sample of the vector (the positions do not decrease with `n`: the
//! product and the quotient of a larger `n` round to a value that is not smaller); otherwise
//! the window is moved sample by sample, with the callback called exactly as the scalar
//! calls it (the same number of calls in the same order), and every lane takes the window of
//! its sample. The samples of a call that do not fill a vector run the scalar.

use fearless_simd::{Simd as SimdToken, prelude::*};
use sdrk_core::kernels::rds::{RDS_BIT_RATE_HZ, RDS_TABLE_LEN, RdsShape, RdsShapeState};
use sdrk_core::{Error, Result, Scalar};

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

/// The table pair `[t[i], t[i + 1]]` of the index `i + 2^52` of every lane of `i`, as one
/// 64-bit word per lane (`t[i]` in the low half).
#[inline(always)]
fn pair_words<S: SimdToken>(simd: S, table: &[f32; RDS_TABLE_LEN], i: S::f64s) -> S::u64s {
    let i: S::u64s = i.bitcast();
    let is = i.as_slice();
    S::u64s::from_fn(simd, |l| {
        let k = is.get(l).copied().unwrap_or(0) as usize & 0x3FF;
        match table.get(k..k + 2) {
            Some(&[a, b]) => u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32),
            _ => 0,
        }
    })
}

/// The interpolated table values of the offsets `d` of two vectors of positions: the lanes
/// of `lo`, then those of `hi`.
#[inline(always)]
fn interp<S: SimdToken>(
    simd: S,
    table: &[f32; RDS_TABLE_LEN],
    lo: S::f64s,
    hi: S::f64s,
) -> S::f32s {
    let (fl, il) = offset_index(simd, lo);
    let (fh, ih) = offset_index(simd, hi);
    let fr: S::f32s = fl.narrow(fh);
    let (a, b) = if S::f32s::LEN == 4 {
        // Vectors of four samples: one 64-bit read of the pair per sample, split by one
        // unzip of each half.
        let lo: S::f32s = pair_words(simd, table, il).bitcast();
        let hi: S::f32s = pair_words(simd, table, ih).bitcast();
        lo.deinterleave(hi)
    } else {
        let (il, ih): (S::u64s, S::u64s) = (il.bitcast(), ih.bitcast());
        let (il, ih) = (il.as_slice(), ih.as_slice());
        let h = S::f64s::LEN;
        let at = |l: usize| {
            let v = if l < h { il.get(l) } else { ih.get(l - h) };
            v.copied().unwrap_or(0) as usize & 0x3FF
        };
        let read = |i: usize| table.get(i).copied().unwrap_or(0.0);
        (
            S::f32s::from_fn(simd, |l| read(at(l))),
            S::f32s::from_fn(simd, |l| read(at(l) + 1)),
        )
    };
    a + (b - a) * fr
}

/// `y / fs` of every lane. On AArch64 two scalar divisions per vector of two lanes: the
/// division of a vector of two `f64` takes 64 cycles on `cortex-a72`, two scalar divisions 32
/// (`llvm-mca` 23.1.1 with D942); `cortex-a76` divides the vector in 7 cycles and two scalars in
/// 14. Every lane is the IEEE quotient either way.
#[inline(always)]
fn divide<S: SimdToken>(simd: S, y: S::f64s, fs: f64) -> S::f64s {
    #[cfg(target_arch = "aarch64")]
    if simd.level().as_neon().is_some() {
        let ys = y.as_slice();
        return S::f64s::from_fn(simd, |l| ys.get(l).copied().unwrap_or(0.0) / fs);
    }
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
    let ramp = S::u64s::from_fn(simd, |i| i as u64);
    let (mut next, mut fifo) = (*run.next, *run.fifo);
    let mut n = *run.n;
    let groups = out.len() / l;
    let (body, _) = out.split_at_mut(groups * l);
    for o in body.chunks_exact_mut(l) {
        let n0 = S::u64s::splat(simd, n) + ramp;
        let n1 = S::u64s::splat(simd, n.wrapping_add(h as u64)) + ramp;
        let (x0, x1) = (
            divide(simd, to_f64(simd, n0) * rate, fs),
            divide(simd, to_f64(simd, n1) * rate, fs),
        );
        let (f0, f1) = (floor(simd, x0), floor(simd, x1));
        let last = f1.as_slice().get(h - 1).copied().unwrap_or(0.0) as i64;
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
            core::array::from_fn(|j| S::f32s::from_fn(simd, |k| w.get(k).map_or(0.0, |wk| wk[j])))
        };
        let v0 = interp(simd, table, x0 - (f0 - 1.0), x1 - (f1 - 1.0));
        let v1 = interp(simd, table, x0 - f0, x1 - f1);
        let v2 = interp(simd, table, x0 - (f0 + 1.0), x1 - (f1 + 1.0));
        let v3 = interp(simd, table, x0 - (f0 + 2.0), x1 - (f1 + 2.0));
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
