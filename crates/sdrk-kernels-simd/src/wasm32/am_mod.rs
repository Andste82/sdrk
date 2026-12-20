use crate::generic::am_mod::blocks;
use core::arch::wasm32::{
    f32x4_add, f32x4_eq, f32x4_mul, f32x4_pmax, f32x4_pmin, f32x4_splat, i16x8_add_sat,
    i16x8_q15mulr_sat, i16x8_splat, i32x4_shuffle, u32x4_extend_high_u16x8, u32x4_extend_low_u16x8,
    v128, v128_and,
};
use fearless_simd::prelude::*;
use fearless_simd::{WasmSimd128, f32x4, i16x8};

/// `C32` of one vector of four samples into four pairs (see [`am_c32`]).
#[inline(always)]
fn unit(t: WasmSimd128, dv: v128, cv: v128, i: &[f32; 4], o: &mut [f32; 8]) {
    let (lo, hi, zero) = (f32x4_splat(-1.0), f32x4_splat(1.0), f32x4_splat(0.0));
    let x: v128 = f32x4::from_slice(t, i).into();
    let c = v128_and(f32x4_pmin(f32x4_pmax(x, lo), hi), f32x4_eq(x, x));
    let re = f32x4_mul(cv, f32x4_add(hi, f32x4_mul(dv, c)));
    let (o0, o1) = o.split_at_mut(4);
    f32x4::simd_from(t, i32x4_shuffle::<0, 4, 1, 5>(re, zero)).store_slice(o0);
    f32x4::simd_from(t, i32x4_shuffle::<2, 6, 3, 7>(re, zero)).store_slice(o1);
}

fearless_simd::kernel!(
    /// `C32` on whole blocks of sixteen samples in the loop of [`crate::util::groups2`],
    /// whose offsets fold into the `offset` immediates of the loads and stores (before O5 a
    /// function of its own per block did that, at the cost of a call per block in
    /// Cranelift's code), then whole vectors: `f32x4.eq` of `x` with itself (the mask of
    /// the scalar), `f32x4.pmax` / `f32x4.pmin` with -1 and 1 (the clamp on every value
    /// that is not NaN; the mask takes NaN to `+0`), `v128.and`, `depth x'`, `1 + t`,
    /// `carrier u`, and two `i32x4.shuffle` with zero for the pairs `(re, 0)`. The
    /// operations of the scalar in its order, so the same bits. Returns the number of
    /// samples done.
    pub(crate) fn am_c32(
        t: WasmSimd128,
        carrier: f32,
        depth: f32,
        input: &[f32],
        out: &mut [[f32; 2]],
    ) -> usize {
        let (dv, cv) = (f32x4_splat(depth), f32x4_splat(carrier));
        let out = out.as_flattened_mut();
        let g = crate::util::groups2::<_, _, 16, 32>(input, out, |i, o| {
            let (i, _) = i.as_chunks::<4>();
            let (o, _) = o.as_chunks_mut::<8>();
            for (i, o) in i.iter().zip(o) {
                unit(t, dv, cv, i, o);
            }
        });
        let (_, ir) = input.split_at((16 * g).min(input.len()));
        let (_, or) = out.split_at_mut((32 * g).min(out.len()));
        let (ir, _) = ir.as_chunks::<4>();
        let (or, _) = or.as_chunks_mut::<8>();
        let mut n = 16 * g;
        for (i, o) in ir.iter().zip(or) {
            unit(t, dv, cv, i, o);
            n += 4;
        }
        n
    }
);

fearless_simd::kernel!(
    pub(crate) fn am(t: WasmSimd128, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
        let (cv, mv) = (i16x8_splat(c), i16x8_splat(m));
        blocks!(input, out, 8, |i, o| {
            let x = i16x8::from_slice(t, i).into();
            let r = i16x8_q15mulr_sat(i16x8_q15mulr_sat(x, mv), cv);
            let re = i16x8_add_sat(r, cv);
            let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
            i16x8::simd_from(t, u32x4_extend_low_u16x8(re)).store_slice(o0);
            i16x8::simd_from(t, u32x4_extend_high_u16x8(re)).store_slice(o1);
        })
    }
);
