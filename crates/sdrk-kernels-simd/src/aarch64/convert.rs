use core::arch::aarch64::{
    float32x4x4_t, uint8x16_t, uint16x8x4_t, vaddq_u16, vaddw_high_u16, vaddw_u16, vcvtq_n_f32_s32,
    vdupq_n_f32, vdupq_n_u16, vdupq_n_u32, vget_low_s16, vget_low_u8, vget_low_u16, vmovl_high_s16,
    vmovl_s16, vqtbl1q_u8, vreinterpretq_f32_u32, vreinterpretq_s16_u8, vreinterpretq_s32_u8,
    vshll_high_n_u8, vshll_n_u8, vst1q_f32_x4, vst1q_u16_x4, vsubq_f32,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x16, u8x16};

use crate::generic::convert::{HIGH_U8_I16, Kind, U8_MAGIC, run};

/// Output vectors per iteration of the main loops (`unrolled8` writes out eight units of
/// four).
const UNROLL: usize = 32;

/// A table index beyond the table: the lookup gives 0.
const Z: u8 = 0xff;
/// `I8`: the table indices that put byte `4g + k` at the top of 32-bit lane `k` (`x << 24`)
/// for the group `g`, with zeros below.
const I8_INDEX: [[u8; 16]; 4] = [
    [Z, Z, Z, 0, Z, Z, Z, 1, Z, Z, Z, 2, Z, Z, Z, 3],
    [Z, Z, Z, 4, Z, Z, Z, 5, Z, Z, Z, 6, Z, Z, Z, 7],
    [Z, Z, Z, 8, Z, Z, Z, 9, Z, Z, Z, 10, Z, Z, Z, 11],
    [Z, Z, Z, 12, Z, Z, Z, 13, Z, Z, Z, 14, Z, Z, Z, 15],
];
/// [`run`] for `unit` (16 bytes to 16 values) with eight units per iteration written out:
/// LLVM does not unroll a loop over table lookups (`tbl`) by itself. Returns the number of
/// values done.
#[inline(always)]
fn unrolled8(
    bytes: &[u8],
    out: &mut [f32],
    mut unit: impl FnMut(&[u8; 16], &mut [f32; 16]),
) -> usize {
    let done = run::<_, _, 1, _>(bytes, out, |q: &[u8; 128], p: &mut [f32; 128]| {
        if let ([q0, q1, q2, q3, q4, q5, q6, q7], [p0, p1, p2, p3, p4, p5, p6, p7]) =
            (q.as_chunks().0, p.as_chunks_mut().0)
        {
            unit(q0, p0);
            unit(q1, p1);
            unit(q2, p2);
            unit(q3, p3);
            unit(q4, p4);
            unit(q5, p5);
            unit(q6, p6);
            unit(q7, p7);
        }
    });
    let bytes = bytes.get(done..).unwrap_or_default();
    let out = out.get_mut(done..).unwrap_or_default();
    done + run::<_, _, 1, _>(bytes, out, unit)
}

fearless_simd::kernel!(
    /// NEON over whole vectors; returns the number of values done.
    #[inline(always)]
    pub(crate) fn neon(t: Neon, kind: Kind, bytes: &[u8], out: &mut [f32]) -> usize {
        let load = |q: &[u8; 16]| u8x16::load_array_ref(t, q).into();
        let store4 = |p: &mut [f32; 16], a, b, c, d| {
            f32x16::simd_from(t, float32x4x4_t(a, b, c, d)).store_array(p);
        };
        match kind {
            // Two vectors of bytes per unit, the 16 values out with one `st1` of four
            // registers (K-convert-6): the pairs of `stp` that LLVM makes of the stores of
            // two vectors cost more micro-ops on `cortex-a72` and `cortex-a76`, and the
            // stores bound the loop there (`llvm-mca`: 19.1 against 21.3 cycles per 64 bytes
            // on `cortex-a72`, 15.0 against 17.0 on `cortex-a76`).
            Kind::I16 => {
                run::<_, _, { UNROLL / 4 }, _>(bytes, out, |q: &[u8; 32], p: &mut [f32; 16]| {
                    let (q0, q1) = q.split_at(16);
                    let (Ok(q0), Ok(q1)) = (<&[u8; 16]>::try_from(q0), <&[u8; 16]>::try_from(q1))
                    else {
                        return;
                    };
                    let (v0, v1) = (
                        vreinterpretq_s16_u8(load(q0)),
                        vreinterpretq_s16_u8(load(q1)),
                    );
                    let r = float32x4x4_t(
                        vcvtq_n_f32_s32::<15>(vmovl_s16(vget_low_s16(v0))),
                        vcvtq_n_f32_s32::<15>(vmovl_high_s16(v0)),
                        vcvtq_n_f32_s32::<15>(vmovl_s16(vget_low_s16(v1))),
                        vcvtq_n_f32_s32::<15>(vmovl_high_s16(v1)),
                    );
                    // SAFETY: `p` is the 16 floats that the store writes.
                    unsafe { vst1q_f32_x4(p.as_mut_ptr(), r) };
                })
            }
            Kind::I8 => {
                let [i0, i1, i2, i3]: [uint8x16_t; 4] =
                    I8_INDEX.map(|i| u8x16::simd_from(t, i).into());
                unrolled8(bytes, out, |q, p| {
                    let v = load(q);
                    let f = |i| vcvtq_n_f32_s32::<31>(vreinterpretq_s32_u8(vqtbl1q_u8(v, i)));
                    store4(p, f(i0), f(i1), f(i2), f(i3));
                })
            }
            Kind::U8 => {
                // Through `black_box`: with the constant visible LLVM proves the bits of
                // the sum disjoint and turns each `uaddw` into `uxtl` and `orr`.
                let high = core::hint::black_box(vdupq_n_u32(u32::from(HIGH_U8_I16) << 16));
                let magic = vdupq_n_f32(U8_MAGIC);
                unrolled8(bytes, out, |q, p| {
                    let v = load(q);
                    // `u << 8` in 16-bit lanes (`shll`), added to `0x4380_0000` in 32-bit
                    // lanes (`uaddw`): the bits `0x4380_uu00`. The two-register `tbl` that
                    // built them in one step costs five micro-ops on `cortex-a72`, and
                    // the four results go out with one `st1`, which costs fewer
                    // micro-ops than the two `stp` LLVM makes of a store of the four.
                    let lo = vshll_n_u8::<8>(vget_low_u8(v));
                    let hi = vshll_high_n_u8::<8>(v);
                    let f = |w| vsubq_f32(vreinterpretq_f32_u32(w), magic);
                    let r = float32x4x4_t(
                        f(vaddw_u16(high, vget_low_u16(lo))),
                        f(vaddw_high_u16(high, lo)),
                        f(vaddw_u16(high, vget_low_u16(hi))),
                        f(vaddw_high_u16(high, hi)),
                    );
                    // SAFETY: `p` is the 16 floats that the store writes.
                    unsafe { vst1q_f32_x4(p.as_mut_ptr(), r) };
                })
            }
        }
    }
);

fearless_simd::kernel!(
    /// `CU8` to Q15 at NEON over whole blocks of 64 bytes (K-convert-7): `(2x - 255) << 7`
    /// is `(x << 8) - 32640`, one `shll` and one `add` of `0x8080` per eight values (the
    /// same in wrapping 16-bit arithmetic), and the 32 values of two loads go out with one
    /// `st1` of four registers: the `stp` pairs of the generic code cost more micro-ops
    /// than the loop's arithmetic on `cortex-a76`, where the scalar's loop of the same
    /// instructions was faster (`llvm-mca`: 16.1 against 19.1 cycles per 64 bytes on
    /// `cortex-a72`, 15.1 against 19.1 on `cortex-a76`). Returns the number of values done.
    #[inline(always)]
    pub(crate) fn u8_q15(t: Neon, bytes: &[u8], out: &mut [i16]) -> usize {
        let (ib, _) = bytes.as_chunks::<64>();
        let (ob, _) = out.as_chunks_mut::<64>();
        let n = ib.len().min(ob.len());
        // Through `black_box`, as the `U8` path above: with the constant visible LLVM may
        // fold the addition into the shifts.
        let offset = core::hint::black_box(vdupq_n_u16(0x8080));
        let unit = |q: &[u8; 16]| {
            let v: uint8x16_t = u8x16::load_array_ref(t, q).into();
            (
                vaddq_u16(vshll_n_u8::<8>(vget_low_u8(v)), offset),
                vaddq_u16(vshll_high_n_u8::<8>(v), offset),
            )
        };
        for (q, p) in ib.iter().zip(ob.iter_mut()) {
            let (qs, _) = q.as_chunks::<16>();
            let (ps, _) = p.as_chunks_mut::<32>();
            for (pair, p) in qs.as_chunks::<2>().0.iter().zip(ps) {
                let [q0, q1] = pair;
                let ((a, b), (c, d)) = (unit(q0), unit(q1));
                let r = uint16x8x4_t(a, b, c, d);
                // SAFETY: `p` is the 32 values that the store writes; `i16` and `u16`
                // have the same size and alignment.
                unsafe { vst1q_u16_x4(p.as_mut_ptr().cast::<u16>(), r) };
            }
        }
        n * 64
    }
);
