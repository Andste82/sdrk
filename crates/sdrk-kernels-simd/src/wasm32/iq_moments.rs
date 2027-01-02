//! The SIMD128 paths of `iq_moments` (K-iq_moments-2). `C32` reads the slice
//! twice (the sums of the components, then the power moments), the parts split by
//! `i32x4.shuffle`; `f32x4.pmin(m, p)` and `f32x4.pmax(m, p)` are the select of the contract
//! (`p < m ? p : m`, `m < p ? p : m`). `CQ15` multiplies with `i32x4.dot_i16x8_s` (`pmaddwd`) as
//! `x86` does, with the same splits, thresholds and corner of the power.

#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers (R061 is checked on the \
              optimised code)"
)]

use core::arch::wasm32::{
    f32x4_abs, f32x4_add, f32x4_convert_i32x4, f32x4_ge, f32x4_le, f32x4_mul, f32x4_pmax,
    f32x4_pmin, f32x4_splat, f32x4_sub, i16x8_gt, i16x8_lt, i16x8_max, i16x8_min, i16x8_splat,
    i32x4_add, i32x4_dot_i16x8, i32x4_eq, i32x4_max, i32x4_min, i32x4_shl, i32x4_shr,
    i32x4_shuffle, i32x4_splat, i32x4_sub, u32x4_shr, v128, v128_and, v128_not, v128_or,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, i16x8, i32x4};
use sdrk_core::kernels::iq_moments::IqMomentsParams;
use sdrk_core::{C32, CQ15};

use crate::generic::iq_moments::{C32Part, Cq15Part, L, cq15_ints, first, join, thresholds};

/// Floats (or 16-bit values) of a block: eight interleaved samples.
const BLOCK_F: usize = 2 * L;

fearless_simd::kernel!(
    /// `C32` (the module documentation).
    pub(crate) fn c32_simd128(t: WasmSimd128, x: &[f32], p: &IqMomentsParams<C32>) -> C32Part {
        let (blocks, _) = x.as_chunks::<BLOCK_F>();
        let mut part = C32Part::EMPTY;
        part.done = blocks.len() * L;
        let lanes = |v: v128| -> [f32; 4] { first(f32x4::simd_from(t, v).as_slice()) };
        let ints = |v: v128| -> [i32; 4] { first(i32x4::simd_from(t, v).as_slice()) };
        let parts = |h: &[f32]| -> (v128, v128) {
            let (a, b) = h.split_at(4);
            let a: v128 = f32x4::from_slice(t, a).into();
            let b: v128 = f32x4::from_slice(t, b).into();
            (
                i32x4_shuffle::<0, 2, 4, 6>(a, b),
                i32x4_shuffle::<1, 3, 5, 7>(a, b),
            )
        };
        let z = f32x4_splat(0.0);
        let clip = f32x4_splat(p.clip);
        let (mut s0, mut s1) = ([z; 5], [z; 5]);
        // The largest component, one vector per part: half the latency of one chain.
        let (mut ma, mut mb) = (z, z);
        let mut cnt = i32x4_splat(0);
        let mut comp = |s: &mut [v128; 5], h: &[f32]| {
            let (re, im) = parts(h);
            let (a, c) = (f32x4_abs(re), f32x4_abs(im));
            cnt = i32x4_sub(cnt, v128_or(f32x4_ge(a, clip), f32x4_ge(c, clip)));
            ma = f32x4_pmax(ma, a);
            mb = f32x4_pmax(mb, c);
            s[0] = f32x4_add(s[0], re);
            s[1] = f32x4_add(s[1], im);
            s[2] = f32x4_add(s[2], f32x4_mul(re, re));
            s[3] = f32x4_add(s[3], f32x4_mul(im, im));
            s[4] = f32x4_add(s[4], f32x4_mul(re, im));
        };
        for b in blocks {
            let (h0, h1) = b.split_at(L);
            comp(&mut s0, h0);
            comp(&mut s1, h1);
        }
        let shift = f32x4_splat(p.shift);
        let scale = f32x4_splat(p.scale);
        let fmax = f32x4_splat(f32::MAX);
        let (mut d0, mut d1) = ([z; 4], [z; 4]);
        let mut mn = f32x4_splat(f32::INFINITY);
        let mut mx = z;
        let mut bad = i32x4_splat(0);
        let mut pow = |d: &mut [v128; 4], h: &[f32]| {
            let (re, im) = parts(h);
            let pp = f32x4_add(f32x4_mul(re, re), f32x4_mul(im, im));
            let e = f32x4_mul(f32x4_sub(pp, shift), scale);
            let e2 = f32x4_mul(e, e);
            mn = f32x4_pmin(mn, pp);
            mx = f32x4_pmax(mx, pp);
            bad = i32x4_sub(bad, v128_not(f32x4_le(pp, fmax)));
            d[0] = f32x4_add(d[0], e);
            d[1] = f32x4_add(d[1], e2);
            d[2] = f32x4_add(d[2], f32x4_mul(e2, e));
            d[3] = f32x4_add(d[3], f32x4_mul(e2, e2));
        };
        for b in blocks {
            let (h0, h1) = b.split_at(L);
            pow(&mut d0, h0);
            pow(&mut d1, h1);
        }
        for (k, sum) in part.sums.iter_mut().enumerate().take(5) {
            if let (Some(&a), Some(&b)) = (s0.get(k), s1.get(k)) {
                *sum = join(lanes(a), lanes(b));
            }
        }
        for (k, sum) in part.sums.iter_mut().skip(5).enumerate() {
            if let (Some(&a), Some(&b)) = (d0.get(k), d1.get(k)) {
                *sum = join(lanes(a), lanes(b));
            }
        }
        let four = |v: v128| join(lanes(v), [f32::NAN; 4]);
        // No lane of `ma` and `mb` is NaN.
        part.join(&four(mn), &four(mx), &four(f32x4_pmax(ma, mb)));
        part.clip = ints(cnt).iter().map(|&v| v as u32).sum();
        part.bad = ints(bad).iter().map(|&v| v as u32).sum();
        part
    }
);

fearless_simd::kernel!(
    /// `CQ15` (the module documentation).
    pub(crate) fn cq15_simd128(t: WasmSimd128, x: &[i16], p: &IqMomentsParams<CQ15>) -> Cq15Part {
        let (blocks, _) = x.as_chunks::<BLOCK_F>();
        let mut part = Cq15Part::EMPTY;
        part.done = blocks.len() * L;
        let ints = |v: v128| -> [i32; 4] { first(i32x4::simd_from(t, v).as_slice()) };
        let words = |v: v128| -> [i16; 8] { first(i16x8::simd_from(t, v).as_slice()) };
        let lanes = |v: v128| -> [f32; 4] { first(f32x4::simd_from(t, v).as_slice()) };
        let load = |h: &[i16]| -> v128 { i16x8::from_slice(t, h).into() };
        let zi = i32x4_splat(0);
        let low = i32x4_splat(0xffff);
        let (hi, lo) = thresholds(p.clip);
        let (hi, lo) = (i16x8_splat(hi), i16x8_splat(lo));
        let mut s = [zi; 8];
        let (mut vmax, mut vmin, mut uncl) = (zi, zi, zi);
        for b in blocks {
            let (h0, h1) = b.split_at(L);
            for h in [h0, h1] {
                let v = load(h);
                let m = v128_and(v, low);
                let rr = i32x4_dot_i16x8(m, m);
                let pp = i32x4_dot_i16x8(v, v);
                let up = i32x4_shl(v, 16);
                let ri = i32x4_dot_i16x8(v, up);
                s[0] = i32x4_add(s[0], i32x4_shr(up, 16));
                s[1] = i32x4_add(s[1], i32x4_shr(v, 16));
                s[2] = i32x4_add(s[2], u32x4_shr(rr, 16));
                s[3] = i32x4_add(s[3], v128_and(rr, low));
                s[4] = i32x4_add(s[4], u32x4_shr(pp, 16));
                s[5] = i32x4_add(s[5], v128_and(pp, low));
                s[6] = i32x4_add(s[6], i32x4_shr(ri, 16));
                s[7] = i32x4_add(s[7], v128_and(ri, low));
                let g = v128_or(i16x8_gt(v, hi), i16x8_lt(v, lo));
                uncl = i32x4_sub(uncl, i32x4_eq(g, zi));
                vmax = i16x8_max(vmax, v);
                vmin = i16x8_min(vmin, v);
            }
        }
        let z = f32x4_splat(0.0);
        let shift = f32x4_splat(p.shift);
        let scale = f32x4_splat(p.scale);
        let q30 = f32x4_splat(1.0 / 1_073_741_824.0);
        let (mut d0, mut d1) = ([z; 4], [z; 4]);
        let mut mn = i32x4_splat(i32::MAX);
        let mut mx = zi;
        let mut pow = |d: &mut [v128; 4], h: &[i16]| {
            let v = load(h);
            let pp = i32x4_dot_i16x8(v, v);
            let q = i32x4_sub(pp, u32x4_shr(pp, 31));
            mn = i32x4_min(mn, q);
            mx = i32x4_max(mx, q);
            let pf = f32x4_mul(f32x4_convert_i32x4(q), q30);
            let e = f32x4_mul(f32x4_sub(pf, shift), scale);
            let e2 = f32x4_mul(e, e);
            d[0] = f32x4_add(d[0], e);
            d[1] = f32x4_add(d[1], e2);
            d[2] = f32x4_add(d[2], f32x4_mul(e2, e));
            d[3] = f32x4_add(d[3], f32x4_mul(e2, e2));
        };
        for b in blocks {
            let (h0, h1) = b.split_at(L);
            pow(&mut d0, h0);
            pow(&mut d1, h1);
        }
        for ((d, a), b) in part.d.iter_mut().zip(d0).zip(d1) {
            *d = join(lanes(a), lanes(b));
        }
        let lanes8 = s.map(|v| {
            let [a, b, c, d] = ints(v);
            [a, b, c, d, 0, 0, 0, 0]
        });
        cq15_ints(
            &mut part,
            &lanes8,
            &words(vmax),
            &words(vmin),
            &ints(mn),
            &ints(mx),
            &ints(uncl),
        );
        part
    }
);
