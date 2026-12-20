//! [`radix4::Radix4`] on x86.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_add_epi32, _mm_adds_epi16, _mm_avg_epu16, _mm_cvtsi32_si128,
    _mm_madd_epi16, _mm_max_epi16, _mm_max_epu32, _mm_mulhrs_epi16, _mm_packs_epi32,
    _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8, _mm_shuffle_epi8, _mm_shufflehi_epi16,
    _mm_shufflelo_epi16, _mm_sra_epi16, _mm_srai_epi32, _mm_srli_epi32, _mm_unpackhi_epi16,
    _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    _mm_unpacklo_epi64, _mm256_avg_epu16, _mm256_madd_epi16, _mm256_max_epu32, _mm256_mulhrs_epi16,
    _mm256_packs_epi32, _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_setr_epi8,
    _mm256_shuffle_epi8, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
    _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64, _mm512_avg_epu16,
    _mm512_broadcast_i32x4, _mm512_madd_epi16, _mm512_max_epu32, _mm512_mulhrs_epi16,
    _mm512_packs_epi32, _mm512_rol_epi32, _mm512_set1_epi16, _mm512_shuffle_epi8,
    _mm512_shuffle_i64x2, _mm512_unpackhi_epi16, _mm512_unpackhi_epi32, _mm512_unpackhi_epi64,
    _mm512_unpacklo_epi16, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64,
};
use fearless_simd::prelude::*;
use fearless_simd::{
    Avx2, Avx512, SimdFrom, Sse2, Sse4_2, i16x8, i16x16, i16x32, i32x4, i32x8, i32x16, u32x4,
    u32x8, u32x16,
};

use crate::generic::fft::q15::method;
use crate::generic::fft::q15::radix4::{Radix4, madd_pairs};

/// The [`Radix4`] methods of [`crate::generic::fft::q15::EXACT`] of one level: `madd` and `narrow2`
/// with the `pmaddwd`, `packssdw` and `punpck*wd` of the vector width (`narrow2` packs within each
/// block, so the samples keep their order), `twiddle_exact` and `product` from them.
macro_rules! exact_methods {
    ($level:ident, $i16:ident, $i32:ident, $madd:ident, $packs:ident, $lo:ident, $hi:ident) => {
        #[inline(always)]
        fn twiddle_exact(
            self,
            w: $i16<$level>,
            inverse: bool,
            s: Self::Swap,
        ) -> ($i16<$level>, $i16<$level>) {
            madd_pairs(self, w, inverse, s)
        }
        #[inline(always)]
        fn product(
            self,
            c: $i16<$level>,
            w: ($i16<$level>, $i16<$level>),
            shift: u32,
        ) -> [$i32<$level>; 2] {
            [self.madd(c, w.0) >> shift, self.madd(c, w.1) >> shift]
        }
        method!($level, fn madd(t, a: $i16<$level>, b: $i16<$level>) -> $i32<$level> {
            $i32::simd_from(t, $madd(a.into(), b.into()))
        });
        method!($level, fn narrow2(t, a: [$i32<$level>; 2], b: [$i32<$level>; 2]) -> ($i16<$level>, $i16<$level>) {
            let re = $packs((a[0] >> 14u32).into(), (b[0] >> 14u32).into());
            let im = $packs((a[1] >> 14u32).into(), (b[1] >> 14u32).into());
            ($i16::simd_from(t, $lo(re, im)), $i16::simd_from(t, $hi(re, im)))
        });
    };
}

/// `pshufb` patterns within a block: both lanes of every sample exchanged, the real part in
/// both lanes, the imaginary part in both lanes.
#[target_feature(enable = "sse2")]
#[inline]
fn swap_pattern() -> __m128i {
    _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13)
}
/// See [`swap_pattern`].
#[target_feature(enable = "sse2")]
#[inline]
fn re_pattern() -> __m128i {
    _mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13)
}
/// See [`swap_pattern`].
#[target_feature(enable = "sse2")]
#[inline]
fn im_pattern() -> __m128i {
    _mm_setr_epi8(2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15)
}

/// The 4 x 4 transposition of the 32-bit elements of the blocks of four vectors, with the
/// unpack instructions `$lo32`, `$hi32`, `$lo64`, `$hi64` of the vector width.
macro_rules! transpose {
    ($x:expr, $lo32:ident, $hi32:ident, $lo64:ident, $hi64:ident) => {{
        let [x0, x1, x2, x3] = $x;
        let (t0, t1) = ($lo32(x0, x1), $lo32(x2, x3));
        let (t2, t3) = ($hi32(x0, x1), $hi32(x2, x3));
        [$lo64(t0, t1), $hi64(t0, t1), $lo64(t2, t3), $hi64(t2, t3)]
    }};
}

/// The 4 x 4 transposition of four vectors of one block.
macro_rules! transpose4_128 {
    ($name:ident, $level:ident) => {
        fearless_simd::kernel!(
            #[inline(always)]
            fn $name(t: $level, x: [i16x8<$level>; 4]) -> [i16x8<$level>; 4] {
                let [x0, x1, x2, x3] = x.map(Into::into);
                transpose!(
                    [x0, x1, x2, x3],
                    _mm_unpacklo_epi32,
                    _mm_unpackhi_epi32,
                    _mm_unpacklo_epi64,
                    _mm_unpackhi_epi64
                )
                .map(|v| i16x8::simd_from(t, v))
            }
        );
    };
}
transpose4_128!(transpose4_sse2, Sse2);
transpose4_128!(transpose4_sse4_2, Sse4_2);

impl Radix4 for Sse2 {
    /// The coefficient pairs of `pmaddwd` for the real and the imaginary part.
    type Twiddle = (i16x8<Sse2>, i16x8<Sse2>);

    #[inline(always)]
    fn twiddle(self, w: i16x8<Sse2>, inverse: bool, _s: ()) -> Self::Twiddle {
        let alternate =
            |re: i16, im: i16| i16x8::from_fn(self, |i| if i % 2 == 0 { re } else { im });
        let swapped = self.swap(w, ());
        // Forward: re = (wr, -wi) . (cr, ci), im = (wi, wr) . (cr, ci); inverse: (wr, wi)
        // and (-wi, wr).
        if inverse {
            (w, swapped * alternate(-1, 1))
        } else {
            (w * alternate(1, -1), swapped)
        }
    }
    exact_methods!(
        Sse2,
        i16x8,
        i32x4,
        _mm_madd_epi16,
        _mm_packs_epi32,
        _mm_unpacklo_epi16,
        _mm_unpackhi_epi16
    );
    type Swap = ();
    #[inline(always)]
    fn swap_pattern(self) {}
    method!(Sse2, fn cmul(t, c: i16x8<Sse2>, w: (i16x8<Sse2>, i16x8<Sse2>), _s: ()) -> i16x8<Sse2> {
        // The two products of a part summed exactly and rounded once.
        let round = _mm_set1_epi32(1 << 14);
        let c = c.into();
        let re = _mm_srai_epi32::<15>(_mm_add_epi32(_mm_madd_epi16(c, w.0.into()), round));
        let im = _mm_srai_epi32::<15>(_mm_add_epi32(_mm_madd_epi16(c, w.1.into()), round));
        i16x8::simd_from(t, _mm_unpacklo_epi16(_mm_packs_epi32(re, re), _mm_packs_epi32(im, im)))
    });
    method!(Sse2, fn cmul2(t, a: (i16x8<Sse2>, (i16x8<Sse2>, i16x8<Sse2>)), b: (i16x8<Sse2>, (i16x8<Sse2>, i16x8<Sse2>)), _s: ()) -> (i16x8<Sse2>, i16x8<Sse2>) {
        // The real parts of both products narrowed into one vector, the imaginary parts into
        // another, then interleaved.
        let round = _mm_set1_epi32(1 << 14);
        let part = |c: __m128i, w: i16x8<Sse2>| {
            _mm_srai_epi32::<15>(_mm_add_epi32(_mm_madd_epi16(c, w.into()), round))
        };
        let (ca, cb) = (a.0.into(), b.0.into());
        let re = _mm_packs_epi32(part(ca, a.1.0), part(cb, b.1.0));
        let im = _mm_packs_epi32(part(ca, a.1.1), part(cb, b.1.1));
        (
            i16x8::simd_from(t, _mm_unpacklo_epi16(re, im)),
            i16x8::simd_from(t, _mm_unpackhi_epi16(re, im)),
        )
    });
    method!(Sse2, fn swap(t, v: i16x8<Sse2>, _s: ()) -> i16x8<Sse2> {
        i16x8::simd_from(t, _mm_shufflehi_epi16::<0xB1>(_mm_shufflelo_epi16::<0xB1>(v.into())))
    });
    method!(Sse2, fn avg_u(t, a: i16x8<Sse2>, b: i16x8<Sse2>) -> i16x8<Sse2> {
        i16x8::simd_from(t, _mm_avg_epu16(a.into(), b.into()))
    });
    method!(Sse2, fn scale(t, v: i16x8<Sse2>, shift: u32) -> i16x8<Sse2> {
        // (v + 2^(shift - 1)) >> shift; the add saturates, which rounds the few values
        // within 2^(shift - 1) of 32767 down by one.
        let round = _mm_set1_epi16(1 << (shift - 1));
        let v = _mm_adds_epi16(v.into(), round);
        i16x8::simd_from(t, _mm_sra_epi16(v, _mm_cvtsi32_si128(shift as i32)))
    });
    // SSE2 has no unsigned (or signed) 32-bit maximum: `(re^2 + im^2) >> 1 < 2^30`, so the
    // signed 16-bit maximum of its upper halves bounds it (the lower halves are ignored).
    method!(Sse2, fn max_norm(t, acc: u32x4<Sse2>, v: i16x8<Sse2>) -> u32x4<Sse2> {
        let v = v.into();
        let half = _mm_srli_epi32::<1>(_mm_madd_epi16(v, v));
        u32x4::simd_from(t, _mm_max_epi16(acc.into(), half))
    });
    #[inline(always)]
    fn norm_bound(self, acc: u32x4<Sse2>) -> u64 {
        (u64::from((acc >> 16u32).reduce_max()) + 1) << 17
    }
    type Tile = [i16x8<Sse2>; 4];
    #[inline(always)]
    fn tile(self, v: i16x8<Sse2>) -> Self::Tile {
        [v; 4]
    }
    #[inline(always)]
    fn transpose(self, x: &mut [i16x8<Sse2>; 4]) {
        *x = transpose4_sse2(self, *x);
    }
    // A vector is one block: no stage regroups whole blocks.
    #[inline(always)]
    fn quarters(self, x: [i16x8<Sse2>; 4]) -> [i16x8<Sse2>; 4] {
        x
    }
    #[inline(always)]
    fn unquarters(self, x: [i16x8<Sse2>; 4]) -> [i16x8<Sse2>; 4] {
        x
    }
}

/// The `pshufb` patterns of SSE4.2: swap, real parts, imaginary parts.
type Patterns128 = (i16x8<Sse4_2>, i16x8<Sse4_2>, i16x8<Sse4_2>);

impl Radix4 for Sse4_2 {
    /// `(wr, wr)` and `(-wi, wi)` (forward) or `(wi, -wi)` (inverse) per sample.
    type Twiddle = (i16x8<Sse4_2>, i16x8<Sse4_2>);

    method!(Sse4_2, fn twiddle(t, w: i16x8<Sse4_2>, inverse: bool, s: Patterns128) -> (i16x8<Sse4_2>, i16x8<Sse4_2>) {
        let w = w.into();
        let sign = i16x8::from_fn(t, |i| if (i % 2 == 0) == inverse { 1 } else { -1 });
        (
            i16x8::simd_from(t, _mm_shuffle_epi8(w, s.1.into())),
            i16x8::simd_from(t, _mm_shuffle_epi8(w, s.2.into())) * sign,
        )
    });
    exact_methods!(
        Sse4_2,
        i16x8,
        i32x4,
        _mm_madd_epi16,
        _mm_packs_epi32,
        _mm_unpacklo_epi16,
        _mm_unpackhi_epi16
    );
    /// The patterns of [`swap_pattern`], [`re_pattern`] and [`im_pattern`].
    type Swap = Patterns128;
    method!(Sse4_2, fn swap_pattern(t) -> Patterns128 {
        (
            i16x8::simd_from(t, swap_pattern()),
            i16x8::simd_from(t, re_pattern()),
            i16x8::simd_from(t, im_pattern()),
        )
    });
    method!(Sse4_2, fn cmul(t, c: i16x8<Sse4_2>, w: (i16x8<Sse4_2>, i16x8<Sse4_2>), s: Patterns128) -> i16x8<Sse4_2> {
        let c = c.into();
        let rr = _mm_mulhrs_epi16(c, w.0.into());
        let ii = _mm_mulhrs_epi16(_mm_shuffle_epi8(c, s.0.into()), w.1.into());
        i16x8::simd_from(t, rr).saturating_add(i16x8::simd_from(t, ii))
    });
    method!(Sse4_2, fn swap(t, v: i16x8<Sse4_2>, s: Patterns128) -> i16x8<Sse4_2> {
        i16x8::simd_from(t, _mm_shuffle_epi8(v.into(), s.0.into()))
    });
    method!(Sse4_2, fn avg_u(t, a: i16x8<Sse4_2>, b: i16x8<Sse4_2>) -> i16x8<Sse4_2> {
        i16x8::simd_from(t, _mm_avg_epu16(a.into(), b.into()))
    });
    method!(Sse4_2, fn scale(t, v: i16x8<Sse4_2>, shift: u32) -> i16x8<Sse4_2> {
        let factor = _mm_set1_epi16(1 << (15 - shift));
        i16x8::simd_from(t, _mm_mulhrs_epi16(v.into(), factor))
    });
    #[inline(always)]
    fn norm_bound(self, acc: u32x4<Sse4_2>) -> u64 {
        u64::from(acc.reduce_max())
    }
    method!(Sse4_2, fn max_norm(t, acc: u32x4<Sse4_2>, v: i16x8<Sse4_2>) -> u32x4<Sse4_2> {
        let v = v.into();
        u32x4::simd_from(t, _mm_max_epu32(acc.into(), _mm_madd_epi16(v, v)))
    });
    type Tile = [i16x8<Sse4_2>; 4];
    #[inline(always)]
    fn tile(self, v: i16x8<Sse4_2>) -> Self::Tile {
        [v; 4]
    }
    #[inline(always)]
    fn transpose(self, x: &mut [i16x8<Sse4_2>; 4]) {
        *x = transpose4_sse4_2(self, *x);
    }
    // A vector is one block: no stage regroups whole blocks.
    #[inline(always)]
    fn quarters(self, x: [i16x8<Sse4_2>; 4]) -> [i16x8<Sse4_2>; 4] {
        x
    }
    #[inline(always)]
    fn unquarters(self, x: [i16x8<Sse4_2>; 4]) -> [i16x8<Sse4_2>; 4] {
        x
    }
}

/// The `pshufb` pattern of [`swap_pattern`] (and its friends) in every block of a 256-bit
/// vector.
macro_rules! pattern256 {
    ($a:expr, $b:expr, $c:expr, $d:expr) => {
        _mm256_setr_epi8(
            $a,
            $a + 1,
            $b,
            $b + 1,
            $c,
            $c + 1,
            $d,
            $d + 1,
            $a + 8,
            $a + 9,
            $b + 8,
            $b + 9,
            $c + 8,
            $c + 9,
            $d + 8,
            $d + 9,
            $a,
            $a + 1,
            $b,
            $b + 1,
            $c,
            $c + 1,
            $d,
            $d + 1,
            $a + 8,
            $a + 9,
            $b + 8,
            $b + 9,
            $c + 8,
            $c + 9,
            $d + 8,
            $d + 9,
        )
    };
}

fearless_simd::kernel!(
    /// The 4 x 4 transpositions within the blocks of four vectors.
    #[inline(always)]
    fn transpose4_avx2(t: Avx2, x: [i16x16<Avx2>; 4]) -> [i16x16<Avx2>; 4] {
        let [x0, x1, x2, x3] = x.map(Into::into);
        transpose!(
            [x0, x1, x2, x3],
            _mm256_unpacklo_epi32,
            _mm256_unpackhi_epi32,
            _mm256_unpacklo_epi64,
            _mm256_unpackhi_epi64
        )
        .map(|v| i16x16::simd_from(t, v))
    }
);

fearless_simd::kernel!(
    /// The low blocks of `a` and `b`, and the high ones.
    #[inline(always)]
    fn exchange_avx2(t: Avx2, a: i16x16<Avx2>, b: i16x16<Avx2>) -> (i16x16<Avx2>, i16x16<Avx2>) {
        let (a, b) = (a.into(), b.into());
        (
            i16x16::simd_from(t, _mm256_permute2x128_si256::<0x20>(a, b)),
            i16x16::simd_from(t, _mm256_permute2x128_si256::<0x31>(a, b)),
        )
    }
);

/// The `pshufb` patterns of AVX2: swap, real parts, imaginary parts.
type Patterns256 = (i16x16<Avx2>, i16x16<Avx2>, i16x16<Avx2>);

impl Radix4 for Avx2 {
    /// `(wr, wr)` and `(-wi, wi)` (forward) or `(wi, -wi)` (inverse) per sample.
    type Twiddle = (i16x16<Avx2>, i16x16<Avx2>);

    method!(Avx2, fn twiddle(t, w: i16x16<Avx2>, inverse: bool, s: Patterns256) -> (i16x16<Avx2>, i16x16<Avx2>) {
        let w = w.into();
        let sign = i16x16::from_fn(t, |i| if (i % 2 == 0) == inverse { 1 } else { -1 });
        (
            i16x16::simd_from(t, _mm256_shuffle_epi8(w, s.1.into())),
            i16x16::simd_from(t, _mm256_shuffle_epi8(w, s.2.into())) * sign,
        )
    });
    exact_methods!(
        Avx2,
        i16x16,
        i32x8,
        _mm256_madd_epi16,
        _mm256_packs_epi32,
        _mm256_unpacklo_epi16,
        _mm256_unpackhi_epi16
    );
    /// The patterns of [`swap_pattern`], [`re_pattern`] and [`im_pattern`] in every block.
    type Swap = Patterns256;
    method!(Avx2, fn swap_pattern(t) -> Patterns256 {
        (
            i16x16::simd_from(t, pattern256!(2, 0, 6, 4)),
            i16x16::simd_from(t, pattern256!(0, 0, 4, 4)),
            i16x16::simd_from(t, pattern256!(2, 2, 6, 6)),
        )
    });
    method!(Avx2, fn cmul(t, c: i16x16<Avx2>, w: (i16x16<Avx2>, i16x16<Avx2>), s: Patterns256) -> i16x16<Avx2> {
        let c = c.into();
        let rr = _mm256_mulhrs_epi16(c, w.0.into());
        let swapped = _mm256_shuffle_epi8(c, s.0.into());
        let ii = _mm256_mulhrs_epi16(swapped, w.1.into());
        i16x16::simd_from(t, rr).saturating_add(i16x16::simd_from(t, ii))
    });
    method!(Avx2, fn swap(t, v: i16x16<Avx2>, s: Patterns256) -> i16x16<Avx2> {
        i16x16::simd_from(t, _mm256_shuffle_epi8(v.into(), s.0.into()))
    });
    method!(Avx2, fn avg_u(t, a: i16x16<Avx2>, b: i16x16<Avx2>) -> i16x16<Avx2> {
        i16x16::simd_from(t, _mm256_avg_epu16(a.into(), b.into()))
    });
    method!(Avx2, fn scale(t, v: i16x16<Avx2>, shift: u32) -> i16x16<Avx2> {
        let factor = _mm256_set1_epi16(1 << (15 - shift));
        i16x16::simd_from(t, _mm256_mulhrs_epi16(v.into(), factor))
    });
    #[inline(always)]
    fn norm_bound(self, acc: u32x8<Avx2>) -> u64 {
        u64::from(acc.reduce_max())
    }
    method!(Avx2, fn max_norm(t, acc: u32x8<Avx2>, v: i16x16<Avx2>) -> u32x8<Avx2> {
        let v = v.into();
        u32x8::simd_from(t, _mm256_max_epu32(acc.into(), _mm256_madd_epi16(v, v)))
    });
    type Tile = [i16x16<Avx2>; 8];
    #[inline(always)]
    fn tile(self, v: i16x16<Avx2>) -> Self::Tile {
        [v; 8]
    }
    // The 4 x 4 transpositions within the blocks of rows 0-3 and 4-7, then the blocks
    // exchanged.
    #[inline(always)]
    fn transpose(self, x: &mut [i16x16<Avx2>; 8]) {
        let [x0, x1, x2, x3, x4, x5, x6, x7] = *x;
        let [a0, a1, a2, a3] = transpose4_avx2(self, [x0, x1, x2, x3]);
        let [b0, b1, b2, b3] = transpose4_avx2(self, [x4, x5, x6, x7]);
        let (c0, d0) = exchange_avx2(self, a0, b0);
        let (c1, d1) = exchange_avx2(self, a1, b1);
        let (c2, d2) = exchange_avx2(self, a2, b2);
        let (c3, d3) = exchange_avx2(self, a3, b3);
        *x = [c0, c1, c2, c3, d0, d1, d2, d3];
    }
    // Groups of two vectors: the quarters 0, 1 are the blocks of the first one.
    method!(Avx2, fn quarters(t, x: [i16x16<Avx2>; 4]) -> [i16x16<Avx2>; 4] {
        let [x0, x1, x2, x3]: [__m256i; 4] = x.map(Into::into);
        [
            _mm256_permute2x128_si256::<0x20>(x0, x2),
            _mm256_permute2x128_si256::<0x31>(x0, x2),
            _mm256_permute2x128_si256::<0x20>(x1, x3),
            _mm256_permute2x128_si256::<0x31>(x1, x3),
        ]
        .map(|v| i16x16::simd_from(t, v))
    });
    method!(Avx2, fn unquarters(t, y: [i16x16<Avx2>; 4]) -> [i16x16<Avx2>; 4] {
        let [y0, y1, y2, y3]: [__m256i; 4] = y.map(Into::into);
        [
            _mm256_permute2x128_si256::<0x20>(y0, y1),
            _mm256_permute2x128_si256::<0x20>(y2, y3),
            _mm256_permute2x128_si256::<0x31>(y0, y1),
            _mm256_permute2x128_si256::<0x31>(y2, y3),
        ]
        .map(|v| i16x16::simd_from(t, v))
    });
}

/// A 128-bit `pshufb` pattern in every block of a 512-bit vector.
#[target_feature(enable = "avx512f")]
#[inline]
fn pattern512(p: __m128i) -> __m512i {
    _mm512_broadcast_i32x4(p)
}

fearless_simd::kernel!(
    /// The 4 x 4 transpositions within the blocks of four vectors, in place.
    #[inline(always)]
    fn transpose4_avx512(
        t: Avx512,
        a: &mut i16x32<Avx512>,
        b: &mut i16x32<Avx512>,
        c: &mut i16x32<Avx512>,
        d: &mut i16x32<Avx512>,
    ) {
        let (x0, x1, x2, x3) = ((*a).into(), (*b).into(), (*c).into(), (*d).into());
        let (t0, t1) = (_mm512_unpacklo_epi32(x0, x1), _mm512_unpacklo_epi32(x2, x3));
        let (t2, t3) = (_mm512_unpackhi_epi32(x0, x1), _mm512_unpackhi_epi32(x2, x3));
        *a = i16x32::simd_from(t, _mm512_unpacklo_epi64(t0, t1));
        *b = i16x32::simd_from(t, _mm512_unpackhi_epi64(t0, t1));
        *c = i16x32::simd_from(t, _mm512_unpacklo_epi64(t2, t3));
        *d = i16x32::simd_from(t, _mm512_unpackhi_epi64(t2, t3));
    }
);

fearless_simd::kernel!(
    /// The 4 x 4 transposition of the blocks of four vectors, in place.
    #[inline(always)]
    fn blocks4_avx512(
        t: Avx512,
        a: &mut i16x32<Avx512>,
        b: &mut i16x32<Avx512>,
        c: &mut i16x32<Avx512>,
        d: &mut i16x32<Avx512>,
    ) {
        let (x0, x1, x2, x3) = ((*a).into(), (*b).into(), (*c).into(), (*d).into());
        let u0 = _mm512_shuffle_i64x2::<0b01_00_01_00>(x0, x1);
        let u1 = _mm512_shuffle_i64x2::<0b11_10_11_10>(x0, x1);
        let u2 = _mm512_shuffle_i64x2::<0b01_00_01_00>(x2, x3);
        let u3 = _mm512_shuffle_i64x2::<0b11_10_11_10>(x2, x3);
        *a = i16x32::simd_from(t, _mm512_shuffle_i64x2::<0b10_00_10_00>(u0, u2));
        *b = i16x32::simd_from(t, _mm512_shuffle_i64x2::<0b11_01_11_01>(u0, u2));
        *c = i16x32::simd_from(t, _mm512_shuffle_i64x2::<0b10_00_10_00>(u1, u3));
        *d = i16x32::simd_from(t, _mm512_shuffle_i64x2::<0b11_01_11_01>(u1, u3));
    }
);

impl Radix4 for Avx512 {
    /// `(wr, wr)` and `(-wi, wi)` (forward) or `(wi, -wi)` (inverse) per sample.
    type Twiddle = (i16x32<Avx512>, i16x32<Avx512>);

    method!(Avx512, fn twiddle(t, w: i16x32<Avx512>, inverse: bool, _s: ()) -> (i16x32<Avx512>, i16x32<Avx512>) {
        let w = w.into();
        let sign = i16x32::from_fn(t, |i| if (i % 2 == 0) == inverse { 1 } else { -1 });
        (
            i16x32::simd_from(t, _mm512_shuffle_epi8(w, pattern512(re_pattern()))),
            i16x32::simd_from(t, _mm512_shuffle_epi8(w, pattern512(im_pattern()))) * sign,
        )
    });
    exact_methods!(
        Avx512,
        i16x32,
        i32x16,
        _mm512_madd_epi16,
        _mm512_packs_epi32,
        _mm512_unpacklo_epi16,
        _mm512_unpackhi_epi16
    );
    type Swap = ();
    #[inline(always)]
    fn swap_pattern(self) {}
    method!(Avx512, fn cmul(t, c: i16x32<Avx512>, w: (i16x32<Avx512>, i16x32<Avx512>), _s: ()) -> i16x32<Avx512> {
        let c = c.into();
        let rr = _mm512_mulhrs_epi16(c, w.0.into());
        let ii = _mm512_mulhrs_epi16(_mm512_rol_epi32::<16>(c), w.1.into());
        i16x32::simd_from(t, rr).saturating_add(i16x32::simd_from(t, ii))
    });
    method!(Avx512, fn swap(t, v: i16x32<Avx512>, _s: ()) -> i16x32<Avx512> {
        i16x32::simd_from(t, _mm512_rol_epi32::<16>(v.into()))
    });
    method!(Avx512, fn avg_u(t, a: i16x32<Avx512>, b: i16x32<Avx512>) -> i16x32<Avx512> {
        i16x32::simd_from(t, _mm512_avg_epu16(a.into(), b.into()))
    });
    method!(Avx512, fn scale(t, v: i16x32<Avx512>, shift: u32) -> i16x32<Avx512> {
        let factor = _mm512_set1_epi16(1 << (15 - shift));
        i16x32::simd_from(t, _mm512_mulhrs_epi16(v.into(), factor))
    });
    #[inline(always)]
    fn norm_bound(self, acc: u32x16<Avx512>) -> u64 {
        u64::from(acc.reduce_max())
    }
    method!(Avx512, fn max_norm(t, acc: u32x16<Avx512>, v: i16x32<Avx512>) -> u32x16<Avx512> {
        let v = v.into();
        u32x16::simd_from(t, _mm512_max_epu32(acc.into(), _mm512_madd_epi16(v, v)))
    });
    type Tile = [i16x32<Avx512>; 16];
    #[inline(always)]
    fn tile(self, v: i16x32<Avx512>) -> Self::Tile {
        [v; 16]
    }
    // The 4 x 4 transpositions within the blocks of the rows 4g..4g + 4, then the 4 x 4
    // transpositions of the blocks of the rows j, 4 + j, 8 + j, 12 + j (see `quarters`).
    #[inline(always)]
    fn transpose(self, x: &mut [i16x32<Avx512>; 16]) {
        let [
            x0,
            x1,
            x2,
            x3,
            x4,
            x5,
            x6,
            x7,
            x8,
            x9,
            x10,
            x11,
            x12,
            x13,
            x14,
            x15,
        ] = x;
        transpose4_avx512(self, x0, x1, x2, x3);
        transpose4_avx512(self, x4, x5, x6, x7);
        transpose4_avx512(self, x8, x9, x10, x11);
        transpose4_avx512(self, x12, x13, x14, x15);
        blocks4_avx512(self, x0, x4, x8, x12);
        blocks4_avx512(self, x1, x5, x9, x13);
        blocks4_avx512(self, x2, x6, x10, x14);
        blocks4_avx512(self, x3, x7, x11, x15);
    }
    // Groups of one vector: the 4 x 4 transposition of the blocks.
    #[inline(always)]
    fn quarters(self, x: [i16x32<Avx512>; 4]) -> [i16x32<Avx512>; 4] {
        let [mut a, mut b, mut c, mut d] = x;
        blocks4_avx512(self, &mut a, &mut b, &mut c, &mut d);
        [a, b, c, d]
    }
    #[inline(always)]
    fn unquarters(self, y: [i16x32<Avx512>; 4]) -> [i16x32<Avx512>; 4] {
        self.quarters(y)
    }
}
