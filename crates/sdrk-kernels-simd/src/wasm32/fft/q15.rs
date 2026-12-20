//! [`radix4::Radix4`] on wasm32 with `simd128`.

use core::arch::wasm32::{
    i16x8_narrow_i32x4, i16x8_q15mulr_sat, i16x8_shuffle, i16x8_splat, i32x4_dot_i16x8,
    i32x4_shuffle, i64x2_shuffle, u16x8_avgr, u32x4_max,
};
use fearless_simd::prelude::*;
use fearless_simd::{SimdFrom, WasmSimd128, i16x8, i32x4, u32x4};

use crate::generic::fft::q15::method;
use crate::generic::fft::q15::radix4::{Radix4, madd_pairs};

fearless_simd::kernel!(
    /// The 4 x 4 transposition of four vectors.
    #[inline(always)]
    fn transpose4(t: WasmSimd128, x: [i16x8<WasmSimd128>; 4]) -> [i16x8<WasmSimd128>; 4] {
        let [x0, x1, x2, x3] = x.map(Into::into);
        let (t0, t1) = (
            i32x4_shuffle::<0, 4, 1, 5>(x0, x1),
            i32x4_shuffle::<0, 4, 1, 5>(x2, x3),
        );
        let (t2, t3) = (
            i32x4_shuffle::<2, 6, 3, 7>(x0, x1),
            i32x4_shuffle::<2, 6, 3, 7>(x2, x3),
        );
        [
            i64x2_shuffle::<0, 2>(t0, t1),
            i64x2_shuffle::<1, 3>(t0, t1),
            i64x2_shuffle::<0, 2>(t2, t3),
            i64x2_shuffle::<1, 3>(t2, t3),
        ]
        .map(|v| i16x8::simd_from(t, v))
    }
);

impl Radix4 for WasmSimd128 {
    /// `(wr, wr)` and `(-wi, wi)` (forward) or `(wi, -wi)` (inverse) per sample.
    type Twiddle = (i16x8<WasmSimd128>, i16x8<WasmSimd128>);

    method!(WasmSimd128, fn twiddle(t, w: i16x8<WasmSimd128>, inverse: bool, _s: ()) -> (i16x8<WasmSimd128>, i16x8<WasmSimd128>) {
        let w = w.into();
        let sign = i16x8::from_fn(t, |i| if (i % 2 == 0) == inverse { 1 } else { -1 });
        (
            i16x8::simd_from(t, i16x8_shuffle::<0, 0, 2, 2, 4, 4, 6, 6>(w, w)),
            i16x8::simd_from(t, i16x8_shuffle::<1, 1, 3, 3, 5, 5, 7, 7>(w, w)) * sign,
        )
    });
    #[inline(always)]
    fn twiddle_exact(
        self,
        w: i16x8<WasmSimd128>,
        inverse: bool,
        s: (),
    ) -> (i16x8<WasmSimd128>, i16x8<WasmSimd128>) {
        madd_pairs(self, w, inverse, s)
    }
    #[inline(always)]
    fn product(
        self,
        c: i16x8<WasmSimd128>,
        w: (i16x8<WasmSimd128>, i16x8<WasmSimd128>),
        shift: u32,
    ) -> [i32x4<WasmSimd128>; 2] {
        [self.madd(c, w.0) >> shift, self.madd(c, w.1) >> shift]
    }
    method!(WasmSimd128, fn madd(t, a: i16x8<WasmSimd128>, b: i16x8<WasmSimd128>) -> i32x4<WasmSimd128> {
        i32x4::simd_from(t, i32x4_dot_i16x8(a.into(), b.into()))
    });
    method!(WasmSimd128, fn narrow2(t, a: [i32x4<WasmSimd128>; 2], b: [i32x4<WasmSimd128>; 2]) -> (i16x8<WasmSimd128>, i16x8<WasmSimd128>) {
        let re = i16x8_narrow_i32x4((a[0] >> 14u32).into(), (b[0] >> 14u32).into());
        let im = i16x8_narrow_i32x4((a[1] >> 14u32).into(), (b[1] >> 14u32).into());
        (
            i16x8::simd_from(t, i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(re, im)),
            i16x8::simd_from(t, i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(re, im)),
        )
    });
    type Swap = ();
    #[inline(always)]
    fn swap_pattern(self) {}
    method!(WasmSimd128, fn cmul(t, c: i16x8<WasmSimd128>, w: (i16x8<WasmSimd128>, i16x8<WasmSimd128>), _s: ()) -> i16x8<WasmSimd128> {
        let c = c.into();
        let rr = i16x8_q15mulr_sat(c, w.0.into());
        let swapped = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(c, c);
        let ii = i16x8_q15mulr_sat(swapped, w.1.into());
        i16x8::simd_from(t, rr).saturating_add(i16x8::simd_from(t, ii))
    });
    method!(WasmSimd128, fn swap(t, v: i16x8<WasmSimd128>, _s: ()) -> i16x8<WasmSimd128> {
        let v = v.into();
        i16x8::simd_from(t, i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(v, v))
    });
    method!(WasmSimd128, fn avg_u(t, a: i16x8<WasmSimd128>, b: i16x8<WasmSimd128>) -> i16x8<WasmSimd128> {
        i16x8::simd_from(t, u16x8_avgr(a.into(), b.into()))
    });
    method!(WasmSimd128, fn scale(t, v: i16x8<WasmSimd128>, shift: u32) -> i16x8<WasmSimd128> {
        let factor = i16x8_splat(1 << (15 - shift));
        i16x8::simd_from(t, i16x8_q15mulr_sat(v.into(), factor))
    });
    #[inline(always)]
    fn norm_bound(self, acc: u32x4<WasmSimd128>) -> u64 {
        u64::from(acc.reduce_max())
    }
    method!(WasmSimd128, fn max_norm(t, acc: u32x4<WasmSimd128>, v: i16x8<WasmSimd128>) -> u32x4<WasmSimd128> {
        let v = v.into();
        u32x4::simd_from(t, u32x4_max(acc.into(), i32x4_dot_i16x8(v, v)))
    });
    type Tile = [i16x8<WasmSimd128>; 4];
    #[inline(always)]
    fn tile(self, v: i16x8<WasmSimd128>) -> Self::Tile {
        [v; 4]
    }
    #[inline(always)]
    fn transpose(self, x: &mut [i16x8<WasmSimd128>; 4]) {
        *x = transpose4(self, *x);
    }
    // A vector is one block: no stage regroups whole blocks.
    #[inline(always)]
    fn quarters(self, x: [i16x8<WasmSimd128>; 4]) -> [i16x8<WasmSimd128>; 4] {
        x
    }
    #[inline(always)]
    fn unquarters(self, x: [i16x8<WasmSimd128>; 4]) -> [i16x8<WasmSimd128>; 4] {
        x
    }
}
