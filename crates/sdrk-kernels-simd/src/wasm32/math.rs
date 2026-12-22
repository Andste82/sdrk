use core::arch::wasm32::{
    i16x8_narrow_i32x4, i16x8_q15mulr_sat, i16x8_shuffle, i32x4_add, i32x4_dot_i16x8, i32x4_eq,
    i32x4_shr, i32x4_splat, v128, v128_xor,
};
use fearless_simd::i16x8;
use fearless_simd::prelude::*;

use crate::generic::math::{mul_cq15_sample, mul_q15, whole_zip_token};

fearless_simd::kernel!(
    /// The `Q15` product of real streams (`i16x8.q15mulr_sat`), the whole call in
    /// [`whole_zip_token`].
    pub(crate) fn mul_real(t: WasmSimd128, a: &[i16], b: &[i16], out: &mut [i16]) {
        whole_zip_token(
            8,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let r = i16x8_q15mulr_sat(
                    i16x8::from_slice(t, a).into(),
                    i16x8::from_slice(t, b).into(),
                );
                i16x8::simd_from(t, r).store_slice(o);
            },
            mul_q15,
        );
    }
);

fearless_simd::kernel!(
    /// The `CQ15` complex product (K-mul-7), the form of the SSE4.2 path on the `(I, Q)`
    /// pairs: `i32x4.dot_i16x8_s` (`pmaddwd`) of `(ar, ai)` with `(br, !bi)` plus `ai` is
    /// the exact `ar br - ai bi` (the wrap of the dot product cancels in the sum, which
    /// fits), the dot product with `(bi, br)` is `ar bi + ai br`, which wraps to `i32::MIN`
    /// only for `2^31` (all four parts `-32768`); the rounding term, the arithmetic shift by
    /// 15 and `i16x8.narrow_i32x4_s` (`packssdw`) are `sat16(round_shift(…, 15))`, and the
    /// wrapped lane is turned from `-32768` into `32767` by the narrowed mask. Eight samples
    /// per step (two vectors of each stream): the real parts of both vectors are narrowed
    /// into one vector, the imaginary parts into another, and the two shuffles that Cranelift
    /// lowers to `punpcklwd` / `punpckhwd` interleave them. The whole call in
    /// [`whole_zip_token`] (on `wasm32` the groups of eight steps run in the loop of
    /// `groups3`, whose offsets fold into the loads and stores).
    pub(crate) fn mul_cq15(t: WasmSimd128, a: &[[i16; 2]], b: &[[i16; 2]], out: &mut [[i16; 2]]) {
        let not_im = i32x4_splat(!0xFFFF);
        let (min, round) = (i32x4_splat(i32::MIN), i32x4_splat(1 << 14));
        // `[re, im]` of four samples (`x` and `y`, one vector each) to the 32-bit real and
        // imaginary parts before the rounding (`im` wrapped to `i32::MIN` for `2^31`).
        let parts = |x: v128, y: v128| -> (v128, v128) {
            let re = i32x4_add(i32x4_dot_i16x8(x, v128_xor(y, not_im)), i32x4_shr(x, 16));
            let ys = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(y, y);
            (re, i32x4_dot_i16x8(x, ys))
        };
        let shift = |v: v128| i32x4_shr(i32x4_add(v, round), 15);
        whole_zip_token(
            8,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let (a0, a1) = a.as_flattened().split_at(8);
                let (b0, b1) = b.as_flattened().split_at(8);
                let x0: v128 = i16x8::from_slice(t, a0).into();
                let x1: v128 = i16x8::from_slice(t, a1).into();
                let y0: v128 = i16x8::from_slice(t, b0).into();
                let y1: v128 = i16x8::from_slice(t, b1).into();
                let (re0, im0) = parts(x0, y0);
                let (re1, im1) = parts(x1, y1);
                let ovf = i16x8_narrow_i32x4(i32x4_eq(im0, min), i32x4_eq(im1, min));
                let re = i16x8_narrow_i32x4(shift(re0), shift(re1));
                let im = v128_xor(i16x8_narrow_i32x4(shift(im0), shift(im1)), ovf);
                let lo = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(re, im);
                let hi = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(re, im);
                let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
                i16x8::simd_from(t, lo).store_slice(o0);
                i16x8::simd_from(t, hi).store_slice(o1);
            },
            mul_cq15_sample,
        );
    }
);

/// The `simd128` paths of `interleave` and `deinterleave`: the zips and unzips of the token, in
/// the unrolled loop with the overlapping last step of [`whole_int`] and [`whole_deint`] (the
/// plain loop of the token keeps four pointers and a counter per vector; the engine counts every
/// instruction).
pub(crate) mod split_wasm {
    use core::arch::wasm32::{
        i16x8_narrow_i32x4, i32x4_shr, i32x4_splat, u16x8_narrow_i32x4, v128, v128_and,
    };
    use fearless_simd::prelude::*;
    use fearless_simd::{f32x4, i16x8};

    use crate::generic::math::{blocks3, blocks3m, split_scalar, whole_deint, whole_int};

    fearless_simd::kernel!(
        pub(crate) fn int_f32(t: WasmSimd128, re: &[f32], im: &[f32], out: &mut [f32]) {
            whole_int!(
                re,
                im,
                out,
                4,
                8,
                |r: &[f32; 4], i: &[f32; 4], o: &mut [f32; 8]| {
                    let (r, i) = (f32x4::from_slice(t, r), f32x4::from_slice(t, i));
                    let (o0, o1) = o.split_at_mut(4);
                    r.zip_low(i).store_slice(o0);
                    r.zip_high(i).store_slice(o1);
                }
            );
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn deint_f32(t: WasmSimd128, input: &[f32], re: &mut [f32], im: &mut [f32]) {
            whole_deint!(
                input,
                re,
                im,
                4,
                8,
                |c: &[f32; 8], r: &mut [f32; 4], i: &mut [f32; 4]| {
                    let (a, b) = c.split_at(4);
                    let (a, b) = (f32x4::from_slice(t, a), f32x4::from_slice(t, b));
                    a.unzip_low(b).store_slice(r);
                    a.unzip_high(b).store_slice(i);
                }
            );
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn int_i16(t: WasmSimd128, re: &[i16], im: &[i16], out: &mut [i16]) {
            whole_int!(
                re,
                im,
                out,
                8,
                16,
                |r: &[i16; 8], i: &[i16; 8], o: &mut [i16; 16]| {
                    let (r, i) = (i16x8::from_slice(t, r), i16x8::from_slice(t, i));
                    let (o0, o1) = o.split_at_mut(8);
                    r.zip_low(i).store_slice(o0);
                    r.zip_high(i).store_slice(o1);
                }
            );
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn deint_i16(t: WasmSimd128, input: &[i16], re: &mut [i16], im: &mut [i16]) {
            whole_deint!(
                input,
                re,
                im,
                8,
                16,
                |c: &[i16; 16], r: &mut [i16; 8], i: &mut [i16; 8]| {
                    // K-deinterleave-1: the parts from the 32-bit lanes of the samples, narrowed
                    // (`packusdw`, `packssdw` exactly, every value fits): the real part is the
                    // low half (masked, unsigned), the imaginary part the high half (shifted
                    // arithmetically). Cranelift lowers each unzip of the token to two
                    // `pshufb` with constants and a `por`.
                    let (a, b) = c.split_at(8);
                    let a: v128 = i16x8::from_slice(t, a).into();
                    let b: v128 = i16x8::from_slice(t, b).into();
                    let low = i32x4_splat(0xffff);
                    let re = u16x8_narrow_i32x4(v128_and(a, low), v128_and(b, low));
                    let im = i16x8_narrow_i32x4(i32x4_shr(a, 16), i32x4_shr(b, 16));
                    i16x8::simd_from(t, re).store_slice(r);
                    i16x8::simd_from(t, im).store_slice(i);
                }
            );
        }
    );
}

/// The SIMD128 paths of the oscillator (see [`osc_x86`]): `C32` and `CQ15`, four samples per
/// step on the phases kept in a register. With the entry tables (`nco-tables`, which the facade
/// enables on wasm32 too, K-oscillate-4) the `C32` path reads one entry per sample
/// (`nco_f32_x4`), faster than the scalar. Without them (the backend built without the facade) it reads the
/// table points `C` and `S` of each lane from `COS_F32` at byte offsets computed from the phases
/// of the lanes in general-purpose registers (K-oscillate-4): `(q >> 18) & 0x3FFC` for `C` and the
/// same of the phase a quarter turn back for `S`, with no shift for the address and no move of a
/// lane out of the vector (two micro-operations each in the native code of Cranelift); the
/// Taylor step runs on the four lanes. That form stays slower than the scalar (3.55 / 3.45
/// against 3.23 / 3.22 cycles per sample, CI run 50054416092); it is not the judged
/// configuration.
pub(crate) mod osc_wasm {
    use core::arch::wasm32::{i32x4_add, u32x4, u32x4_splat};

    use fearless_simd::{f32x4, i16x8, prelude::*};

    #[cfg(not(feature = "nco-tables"))]
    use sdrk_core::tables::COS_F32;

    use crate::wasm32::table::{cos_sin_q15_x4, nco_f32_x4};

    #[cfg(feature = "nco-tables")]
    fearless_simd::kernel!(
        pub(crate) fn f32(t: WasmSimd128, phase: u32, step: u32, out: &mut [f32]) -> usize {
            let s = |k: u32| phase.wrapping_add(k.wrapping_mul(step));
            let mut p = u32x4(s(0), s(1), s(2), s(3));
            let inc = u32x4_splat(step.wrapping_mul(4));
            let (vectors, _) = out.as_chunks_mut::<8>();
            for y in vectors.iter_mut() {
                let (o0, o1) = nco_f32_x4(t, p);
                let (d0, d1) = y.split_at_mut(4);
                f32x4::simd_from(t, o0).store_slice(d0);
                f32x4::simd_from(t, o1).store_slice(d1);
                p = i32x4_add(p, inc);
            }
            vectors.len() * 4
        }
    );

    #[cfg(not(feature = "nco-tables"))]
    fearless_simd::kernel!(
        pub(crate) fn f32(t: WasmSimd128, phase: u32, step: u32, out: &mut [f32]) -> usize {
            let s = |k: u32| phase.wrapping_add(k.wrapping_mul(step));
            let mut p = u32x4(s(0), s(1), s(2), s(3));
            let inc = u32x4_splat(step.wrapping_mul(4));
            let mut q = phase;
            // The table point at the byte offset `o` (a multiple of 4 below 4 * 4096, inside the
            // 4097 entries of the table).
            let at = |o: u32| COS_F32.get((o / 4) as usize).copied().unwrap_or(0.0);
            let (vectors, _) = out.as_chunks_mut::<8>();
            for y in vectors.iter_mut() {
                // The phases of the four lanes one after the other (a chain of additions, which
                // LLVM's SLP vectorizer leaves in general-purpose registers), the byte offsets
                // of their cosine points and of their sine points, those of the phases a quarter
                // turn back (`(i + 3072) mod 4096`).
                let (mut co, mut so) = ([0u32; 4], [0u32; 4]);
                for (c, s) in co.iter_mut().zip(&mut so) {
                    *c = (q >> 18) & 0x3FFC;
                    *s = (q.wrapping_sub(1 << 30) >> 18) & 0x3FFC;
                    q = q.wrapping_add(step);
                }
                let c = f32x4::simd_from(t, co.map(at)).into();
                let s = f32x4::simd_from(t, so.map(at)).into();
                let (o0, o1) = nco_f32_x4(p, c, s);
                let (d0, d1) = y.split_at_mut(4);
                f32x4::simd_from(t, o0).store_slice(d0);
                f32x4::simd_from(t, o1).store_slice(d1);
                p = i32x4_add(p, inc);
            }
            vectors.len() * 4
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn q15(t: WasmSimd128, phase: u32, step: u32, out: &mut [i16]) -> usize {
            let s = |k: u32| phase.wrapping_add(k.wrapping_mul(step));
            let mut p = u32x4(s(0), s(1), s(2), s(3));
            let inc = u32x4_splat(step.wrapping_mul(4));
            let (vectors, _) = out.as_chunks_mut::<8>();
            for y in vectors.iter_mut() {
                i16x8::simd_from(t, cos_sin_q15_x4(p)).store_slice(y);
                p = i32x4_add(p, inc);
            }
            vectors.len() * 4
        }
    );
}
