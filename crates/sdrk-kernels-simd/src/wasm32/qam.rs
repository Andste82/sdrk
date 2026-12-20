//! The soft bits per component lane, interleaved by `i32x4.shuffle` (256-QAM and 1024-QAM:
//! transposed); a loop for the scale 1 without the products, as on x86.
#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the slices of the unrolled bodies before optimization; the loops \
              keep them in registers"
)]
use core::arch::wasm32::{
    f32x4_abs, f32x4_add, f32x4_mul, f32x4_splat, f32x4_sub, i32x4_shuffle, i64x2_shuffle,
    u32x4_splat, v128, v128_and, v128_or,
};
use core::hint::black_box;

use crate::generic::qam::blocks;
use crate::util::groups2;
use fearless_simd::f32x4;
use fearless_simd::prelude::*;

/// `$v` times the scale `$sv`, or `$v` itself in the loop of the scale 1.
macro_rules! scaled {
    (true, $sv:expr, $v:expr) => {
        $v
    };
    (false, $sv:expr, $v:expr) => {
        f32x4_mul($sv, $v)
    };
}

fearless_simd::kernel!(
    pub(crate) fn qam16(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv, two) = (f32x4_splat(s), f32x4_splat(c), f32x4_splat(2.0));
        macro_rules! run {
            ($unit:tt) => {
                blocks!(x, out, 4, 8, 2, |i, o| {
                    let xv: v128 = f32x4::from_slice(t, i).into();
                    let v = f32x4_mul(xv, cv);
                    let b0 = scaled!($unit, sv, v);
                    let b1 = scaled!($unit, sv, f32x4_sub(two, f32x4_abs(v)));
                    let (o0, o1) = o.split_at_mut(4);
                    f32x4::simd_from(t, i32x4_shuffle::<0, 4, 1, 5>(b0, b1)).store_slice(o0);
                    f32x4::simd_from(t, i32x4_shuffle::<2, 6, 3, 7>(b0, b1)).store_slice(o1);
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

fearless_simd::kernel!(
    pub(crate) fn qam64(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
        let (two, four) = (f32x4_splat(2.0), f32x4_splat(4.0));
        macro_rules! run {
            ($unit:tt) => {
                blocks!(x, out, 4, 12, 2, |i, o| {
                    let xv: v128 = f32x4::from_slice(t, i).into();
                    let v = f32x4_mul(xv, cv);
                    let u = f32x4_sub(four, f32x4_abs(v));
                    let b0 = scaled!($unit, sv, v);
                    let b1 = scaled!($unit, sv, u);
                    let b2 = scaled!($unit, sv, f32x4_sub(two, f32x4_abs(u)));
                    // a0 b0 c0 a1 | b1 c1 a2 b2 | c2 a3 b3 c3
                    let ab0 = i32x4_shuffle::<0, 4, 0, 1>(b0, b1);
                    let ab1 = i32x4_shuffle::<5, 2, 6, 0>(b0, b1);
                    let ab2 = i32x4_shuffle::<0, 3, 7, 0>(b0, b1);
                    let (o0, rest) = o.split_at_mut(4);
                    let (o1, o2) = rest.split_at_mut(4);
                    f32x4::simd_from(t, i32x4_shuffle::<0, 1, 4, 3>(ab0, b2)).store_slice(o0);
                    f32x4::simd_from(t, i32x4_shuffle::<0, 5, 1, 2>(ab1, b2)).store_slice(o1);
                    f32x4::simd_from(t, i32x4_shuffle::<6, 1, 2, 7>(ab2, b2)).store_slice(o2);
                })
            };
        }
        if s == 1.0 { run!(true) } else { run!(false) }
    }
);

/// The generic instance of `$b` bits per axis (M44.2 §2): `v` in the output layout of
/// [`crate::generic::qam::spread`] (one `i8x16.shuffle` per output vector), the steps of the
/// recursion with the constants of [`crate::generic::qam::ladder`], then the products with the
/// scale.
macro_rules! generic {
    ($name:ident, $b:literal) => {
        fearless_simd::kernel!(
            pub(crate) fn $name(
                t: WasmSimd128,
                x: &[f32],
                out: &mut [f32],
                s: f32,
                c: f32,
            ) -> usize {
                const B: usize = $b;
                const IDX: [[usize; 4]; B] = crate::generic::qam::spread::<4, B>();
                const LADDER: [[[[f32; 4]; 2]; 4]; B] = crate::generic::qam::ladder::<4, B>();
                let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
                let ld = |r: &[f32; 4]| -> v128 { f32x4::from_slice(t, r).into() };
                let consts: [[(v128, v128); 4]; B] =
                    LADDER.map(|q| q.map(|[m, k]| (ld(&m), ld(&k))));
                macro_rules! run {
                    ($unit:tt) => {
                        blocks!(x, out, 4, { 4 * B }, 2, |i, o| {
                            let xv: v128 = f32x4::from_slice(t, i).into();
                            let v: [f32; 4] = f32x4::simd_from(t, f32x4_mul(xv, cv)).into();
                            let (os, _) = o.as_chunks_mut::<4>();
                            for ((o, idx), cq) in os.iter_mut().zip(&IDX).zip(&consts) {
                                let d = idx.map(|j| v.get(j).copied().unwrap_or(0.0));
                                let mut y: v128 = f32x4::simd_from(t, d).into();
                                for &(m, k) in cq.iter().take(B - 1) {
                                    y = f32x4_add(v128_or(y, m), k);
                                }
                                f32x4::simd_from(t, scaled!($unit, sv, y)).store_slice(o);
                            }
                        })
                    };
                }
                if s == 1.0 { run!(true) } else { run!(false) }
            }
        );
    };
}
generic!(g1, 1);

/// The recursion of `$b` soft bits per component lane (`t_0 = x c`, `t_i = 2^(B - i) -
/// |t_(i - 1)|`), each times the scale unless `$unit`. The absolute value is a `v128.and`
/// with `$abs`, a mask that LLVM cannot see (`black_box` once per call): `f32x4.abs`
/// becomes two instructions in Cranelift's code that rebuild the mask (`vpcmpeqd`,
/// `vpsrld`) before the `vandps`, every time.
macro_rules! ladder {
    ($unit:tt, $b:literal, $sv:expr, $cv:expr, $abs:expr, $knees:expr, $xv:expr) => {{
        let knees: &[v128; 4] = $knees;
        let mut v = f32x4_mul($xv, $cv);
        let mut r = [v; $b];
        for (r, &k) in r.iter_mut().skip(1).zip(knees) {
            v = f32x4_sub(k, v128_and(v, $abs));
            *r = v;
        }
        r.map(|v| scaled!($unit, $sv, v))
    }};
}

/// The transposed first four streams of four components: `[r0 r1 r2 r3]` of the components
/// 0, 1, 2 and 3 (`i32x4.shuffle` of the low and high halves, then of the 64-bit halves:
/// `vpunpckldq`, `vpunpckhdq`, `vpunpcklqdq`, `vpunpckhqdq` in Cranelift's code).
#[inline(always)]
fn transpose(r0: v128, r1: v128, r2: v128, r3: v128) -> [v128; 4] {
    let (l01, h01) = (
        i32x4_shuffle::<0, 4, 1, 5>(r0, r1),
        i32x4_shuffle::<2, 6, 3, 7>(r0, r1),
    );
    let (l23, h23) = (
        i32x4_shuffle::<0, 4, 1, 5>(r2, r3),
        i32x4_shuffle::<2, 6, 3, 7>(r2, r3),
    );
    [
        i64x2_shuffle::<0, 2>(l01, l23),
        i64x2_shuffle::<1, 3>(l01, l23),
        i64x2_shuffle::<0, 2>(h01, h23),
        i64x2_shuffle::<1, 3>(h01, h23),
    ]
}

fearless_simd::kernel!(
    /// 256-QAM: the recursion per component lane ([`ladder!`]) and the transposed soft bits
    /// ([`transpose`]), eight components per step in the loop form of [`groups2`] (the
    /// offsets of the stores fold into their addresses). The scalar's loop is LLVM's
    /// interleave of four streams: byte shuffles, two `vpshufb` and a `vpor` each.
    pub(crate) fn qam256(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
        let abs = black_box(u32x4_splat(0x7fff_ffff));
        let knees = [
            f32x4_splat(8.0),
            f32x4_splat(4.0),
            f32x4_splat(2.0),
            f32x4_splat(1.0),
        ];
        macro_rules! run {
            ($unit:tt) => {
                groups2::<f32, f32, 8, 32>(x, out, |i, o| {
                    let (ih, _) = i.as_chunks::<4>();
                    let (oh, _) = o.as_chunks_mut::<16>();
                    for (i, o) in ih.iter().zip(oh) {
                        let xv: v128 = f32x4::from_slice(t, i).into();
                        let [r0, r1, r2, r3] = ladder!($unit, 4, sv, cv, abs, &knees, xv);
                        let (os, _) = o.as_chunks_mut::<4>();
                        for (o, v) in os.iter_mut().zip(transpose(r0, r1, r2, r3)) {
                            f32x4::simd_from(t, v).store_slice(o);
                        }
                    }
                })
            };
        }
        8 * if s == 1.0 { run!(true) } else { run!(false) }
    }
);

fearless_simd::kernel!(
    /// 1024-QAM: as [`qam256`], the first four streams transposed and stored at `o[5 j]`;
    /// the fifth stored whole at `o[4]`, `o[8]`, `o[12]` and `o[16]` before them, so that
    /// the transposed vectors overwrite its other lanes and lane `j` lands on `o[5 j + 4]`
    /// without a shuffle (LLVM may order the stores otherwise, keeping what each byte
    /// holds at the end).
    pub(crate) fn qam1024(t: WasmSimd128, x: &[f32], out: &mut [f32], s: f32, c: f32) -> usize {
        let (sv, cv) = (f32x4_splat(s), f32x4_splat(c));
        let abs = black_box(u32x4_splat(0x7fff_ffff));
        let knees = [
            f32x4_splat(16.0),
            f32x4_splat(8.0),
            f32x4_splat(4.0),
            f32x4_splat(2.0),
        ];
        let put = |o: &mut [f32; 20], at: usize, v: v128| {
            if let Some(d) = o.get_mut(at..at + 4) {
                f32x4::simd_from(t, v).store_slice(d);
            }
        };
        macro_rules! run {
            ($unit:tt) => {
                groups2::<f32, f32, 8, 40>(x, out, |i, o| {
                    let (ih, _) = i.as_chunks::<4>();
                    let (oh, _) = o.as_chunks_mut::<20>();
                    for (i, o) in ih.iter().zip(oh) {
                        let xv: v128 = f32x4::from_slice(t, i).into();
                        let [r0, r1, r2, r3, r4] = ladder!($unit, 5, sv, cv, abs, &knees, xv);
                        for at in [4, 8, 12, 16] {
                            put(o, at, r4);
                        }
                        for (j, v) in transpose(r0, r1, r2, r3).into_iter().enumerate() {
                            put(o, 5 * j, v);
                        }
                    }
                })
            };
        }
        8 * if s == 1.0 { run!(true) } else { run!(false) }
    }
);
