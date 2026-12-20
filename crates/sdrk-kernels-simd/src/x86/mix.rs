//! [`Split`] on x86: the deinterleave of `fearless_simd` is right for SSE; on AVX2 and AVX-512
//! it crosses the 128-bit blocks (two shuffles more each way), so those levels use `shufps`
//! and `unpcklps`/`unpckhps`, which stay within the blocks, and the lane order of
//! [`lane_sample`].

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    _mm256_shuffle_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps, _mm512_shuffle_ps,
    _mm512_unpackhi_ps, _mm512_unpacklo_ps,
};
use fearless_simd::prelude::*;
use fearless_simd::{Avx2, Avx512, SimdFrom, f32x8, f32x16};

use crate::generic::mix::Split;

/// [`Split`] of AVX2 and AVX-512 with the in-lane shuffles.
#[derive(Clone, Copy)]
pub(crate) struct InLane;

impl Split<Avx2> for InLane {
    const IN_LANE: bool = true;

    #[inline(always)]
    fn load(self, simd: Avx2, x: &[f32]) -> (f32x8<Avx2>, f32x8<Avx2>) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn kernel(t: Avx2, a: f32x8<Avx2>, b: f32x8<Avx2>) -> (f32x8<Avx2>, f32x8<Avx2>) {
                let (a, b) = (a.into(), b.into());
                (
                    f32x8::simd_from(t, _mm256_shuffle_ps::<0x88>(a, b)),
                    f32x8::simd_from(t, _mm256_shuffle_ps::<0xDD>(a, b)),
                )
            }
        );
        let (a, b) = x.split_at(8);
        kernel(simd, f32x8::from_slice(simd, a), f32x8::from_slice(simd, b))
    }

    #[inline(always)]
    fn store(self, simd: Avx2, re: f32x8<Avx2>, im: f32x8<Avx2>, y: &mut [f32]) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn kernel(t: Avx2, re: f32x8<Avx2>, im: f32x8<Avx2>) -> (f32x8<Avx2>, f32x8<Avx2>) {
                let (re, im) = (re.into(), im.into());
                (
                    f32x8::simd_from(t, _mm256_unpacklo_ps(re, im)),
                    f32x8::simd_from(t, _mm256_unpackhi_ps(re, im)),
                )
            }
        );
        let (a, b) = kernel(simd, re, im);
        let (ya, yb) = y.split_at_mut(8);
        a.store_slice(ya);
        b.store_slice(yb);
    }
}

impl Split<Avx512> for InLane {
    const IN_LANE: bool = true;

    #[inline(always)]
    fn load(self, simd: Avx512, x: &[f32]) -> (f32x16<Avx512>, f32x16<Avx512>) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn kernel(
                t: Avx512,
                a: f32x16<Avx512>,
                b: f32x16<Avx512>,
            ) -> (f32x16<Avx512>, f32x16<Avx512>) {
                let (a, b) = (a.into(), b.into());
                (
                    f32x16::simd_from(t, _mm512_shuffle_ps::<0x88>(a, b)),
                    f32x16::simd_from(t, _mm512_shuffle_ps::<0xDD>(a, b)),
                )
            }
        );
        let (a, b) = x.split_at(16);
        kernel(
            simd,
            f32x16::from_slice(simd, a),
            f32x16::from_slice(simd, b),
        )
    }

    #[inline(always)]
    fn store(self, simd: Avx512, re: f32x16<Avx512>, im: f32x16<Avx512>, y: &mut [f32]) {
        fearless_simd::kernel!(
            #[inline(always)]
            fn kernel(
                t: Avx512,
                re: f32x16<Avx512>,
                im: f32x16<Avx512>,
            ) -> (f32x16<Avx512>, f32x16<Avx512>) {
                let (re, im) = (re.into(), im.into());
                (
                    f32x16::simd_from(t, _mm512_unpacklo_ps(re, im)),
                    f32x16::simd_from(t, _mm512_unpackhi_ps(re, im)),
                )
            }
        );
        let (a, b) = kernel(simd, re, im);
        let (ya, yb) = y.split_at_mut(16);
        a.store_slice(ya);
        b.store_slice(yb);
    }
}

/// The `CQ15` paths of x86.
///
/// The oscillator is the table lookup of `table::x86` (bit-exact with the scalar), except
/// that the byte offsets of the entries go from the vector to the general registers through
/// one store and scalar loads instead of `movd`/`pextrd`: those are two micro-ops each on the
/// ports that also serve the vector loads on Zen (`FP45`), which bounded the loop there.
///
/// The complex multiplication uses `pmaddwd` on the `(I, Q)` pairs of the samples and the
/// oscillator. With `x = (xr, xi)` and the oscillator `(c, s)` in one 32-bit lane,
/// `pmaddwd(x, (s, c))` is `xr s + xi c` and `pmaddwd(x, (c, !s))` is `xr c + xi (-s - 1)`, so
/// that adding `xi` gives `xr c - xi s`: `!s` is the negation that cannot overflow (`s` can be
/// -32768). The sums are exact in `i32` (`|x| |(c, s)| < 2^31`), and the arithmetic shift by 15
/// after adding `2^14` with the saturating pack is the `round_shift` and `sat16` of
/// `cq15_mul`, bit for bit.
#[cfg(feature = "nco-tables")]
#[allow(unsafe_code)]
pub(crate) mod x86_q15 {
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::{
        __m128, __m128i, __m256i, __m512i, _mm_add_epi16, _mm_add_epi32, _mm_and_si128,
        _mm_castpd_si128, _mm_castps_si128, _mm_castsi128_pd, _mm_castsi128_ps, _mm_loadh_pd,
        _mm_loadl_epi64, _mm_madd_epi16, _mm_mulhrs_epi16, _mm_or_si128, _mm_packs_epi32,
        _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8, _mm_shuffle_epi8, _mm_shuffle_ps,
        _mm_shufflehi_epi16, _mm_shufflelo_epi16, _mm_slli_epi32, _mm_srai_epi32, _mm_srli_epi32,
        _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64,
        _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_xor_si128, _mm256_add_epi16, _mm256_add_epi32,
        _mm256_and_si256, _mm256_castps_si256, _mm256_castsi128_si256, _mm256_castsi256_ps,
        _mm256_inserti128_si256, _mm256_madd_epi16, _mm256_mulhrs_epi16, _mm256_packs_epi32,
        _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_shuffle_epi8,
        _mm256_shuffle_ps, _mm256_slli_epi32, _mm256_srai_epi32, _mm256_srli_epi32,
        _mm256_storeu_si256, _mm256_xor_si256, _mm512_add_epi32, _mm512_broadcast_i32x4,
        _mm512_madd_epi16, _mm512_packs_epi32, _mm512_rol_epi32, _mm512_set1_epi32,
        _mm512_shuffle_epi8, _mm512_srai_epi32, _mm512_xor_si512,
    };

    use fearless_simd::{SimdFrom, i16x8, i16x16, i16x32, prelude::*, u32x4, u32x8, u32x16};

    use crate::generic::mix::{q15_vectors, ramp};
    use crate::generic::table::COS_SIN_Q15;
    use crate::x86::table::cos_sin_q15_x16;

    /// `!0xFFFF`: the mask that turns `(c, s)` into `(c, !s)`.
    const NOT_SIN: i32 = !0xFFFF;
    /// The rounding term of the shift by 15.
    const ROUND: i32 = 1 << 14;

    /// The byte offsets `8 * (p >> 20)` of the table entries of four phases.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn offsets_x4(p: __m128i) -> [u32; 4] {
        let o = _mm_and_si128(_mm_srli_epi32::<17>(p), _mm_set1_epi32(0x7FF8));
        let mut buf = [0u32; 4];
        let ptr = buf.as_mut_ptr();
        // SAFETY: `buf` is the 16 bytes that the store writes and the four `u32` that the
        // loads read; the volatile loads keep the compiler from turning them into extracts.
        unsafe {
            _mm_storeu_si128(ptr.cast(), o);
            core::array::from_fn(|k| core::ptr::read_volatile(ptr.add(k)))
        }
    }

    /// The byte offsets `8 * (p >> 20)` of the table entries of eight phases.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn offsets_x8(p: __m256i) -> [u32; 8] {
        let o = _mm256_and_si256(_mm256_srli_epi32::<17>(p), _mm256_set1_epi32(0x7FF8));
        let mut buf = [0u32; 8];
        let ptr = buf.as_mut_ptr();
        // SAFETY: `buf` is the 32 bytes that the store writes and the eight `u32` that the
        // loads read; the volatile loads keep the compiler from turning them into extracts.
        unsafe {
            _mm256_storeu_si256(ptr.cast(), o);
            core::array::from_fn(|k| core::ptr::read_volatile(ptr.add(k)))
        }
    }

    /// The table entries at the byte offsets `a` and `b` (from [`offsets_x4`] or
    /// [`offsets_x8`]) as the low and the high half of a vector.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn pair(a: u32, b: u32) -> __m128 {
        let base = core::ptr::from_ref(&COS_SIN_Q15).cast::<u8>();
        // SAFETY: the offsets are lanes masked with `0x7FF8`, multiples of 8 below 32 KiB,
        // so each 8-byte load reads one entry of the 32 KiB table.
        unsafe {
            let lo = _mm_loadl_epi64(base.add(a as usize).cast());
            let v = _mm_loadh_pd(_mm_castsi128_pd(lo), base.add(b as usize).cast());
            _mm_castsi128_ps(_mm_castpd_si128(v))
        }
    }

    /// The table values `a` (the pairs `(cos, sin)`) and the differences `d` of four phases.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn entries_x4(p: __m128i) -> (__m128i, __m128i) {
        let [i0, i1, i2, i3] = offsets_x4(p);
        let (e01, e23) = (pair(i0, i1), pair(i2, i3));
        (
            _mm_castps_si128(_mm_shuffle_ps::<0x88>(e01, e23)),
            _mm_castps_si128(_mm_shuffle_ps::<0xDD>(e01, e23)),
        )
    }

    /// `(cos, sin)` as a `CQ15` pair per lane of four phases, with `pmulhrsw`, as
    /// `cos_sin_q15_x4` of the table.
    #[target_feature(enable = "sse4.2")]
    #[inline]
    fn lookup_x4(p: __m128i) -> __m128i {
        let (a, d) = entries_x4(p);
        // The fractions `(p >> 5) & 0x7FFF` in both halves: bytes 1 and 2 of `p << 3`.
        let dup = _mm_setr_epi8(1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9, 10, 13, 14, 13, 14);
        let f = _mm_shuffle_epi8(_mm_slli_epi32::<3>(p), dup);
        let f = _mm_and_si128(f, _mm_set1_epi16(0x7FFF));
        _mm_add_epi16(a, _mm_mulhrs_epi16(d, f))
    }

    /// [`lookup_x4`] on SSE2, as `cos_sin_q15_x4_sse2` of the table: the rounding product
    /// with `pmaddwd` on the pairs `(d, 1) * (f15, 2^14)`, a shift and a pack.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn lookup_x4_sse2(p: __m128i) -> __m128i {
        let (a, d) = entries_x4(p);
        let f = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi32::<5>(p), _mm_set1_epi32(0x7FFF)),
            _mm_set1_epi32(1 << 30),
        );
        let one = _mm_set1_epi16(1);
        let lo = _mm_madd_epi16(_mm_unpacklo_epi16(d, one), _mm_unpacklo_epi32(f, f));
        let hi = _mm_madd_epi16(_mm_unpackhi_epi16(d, one), _mm_unpackhi_epi32(f, f));
        let r = _mm_packs_epi32(_mm_srai_epi32::<15>(lo), _mm_srai_epi32::<15>(hi));
        _mm_add_epi16(a, r)
    }

    /// `(cos, sin)` as a `CQ15` pair per lane of eight phases, as `cos_sin_q15_x8` of the
    /// table.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn lookup_x8(p: __m256i) -> __m256i {
        let [i0, i1, i2, i3, i4, i5, i6, i7] = offsets_x8(p);
        let quad = |a: u32, b: u32, c: u32, d: u32| {
            let lo = _mm256_castsi128_si256(_mm_castps_si128(pair(a, b)));
            _mm256_castsi256_ps(_mm256_inserti128_si256::<1>(
                lo,
                _mm_castps_si128(pair(c, d)),
            ))
        };
        // [e0 e1 | e4 e5], [e2 e3 | e6 e7]: one in-lane shuffle gives samples 0 to 7 in order.
        let e0 = quad(i0, i1, i4, i5);
        let e1 = quad(i2, i3, i6, i7);
        let a = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(e0, e1));
        let d = _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(e0, e1));
        let dup = _mm256_setr_epi8(
            1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9, 10, 13, 14, 13, 14, 1, 2, 1, 2, 5, 6, 5, 6, 9, 10, 9,
            10, 13, 14, 13, 14,
        );
        let f = _mm256_shuffle_epi8(_mm256_slli_epi32::<3>(p), dup);
        let f = _mm256_and_si256(f, _mm256_set1_epi16(0x7FFF));
        _mm256_add_epi16(a, _mm256_mulhrs_epi16(d, f))
    }

    /// The byte shuffle that swaps the 16-bit halves of every 32-bit lane.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn swap_bytes() -> __m128i {
        _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13)
    }

    /// The byte shuffle that interleaves `[r0 r1 r2 r3 i0 i1 i2 i3]` to `[r0 i0 r1 i1 ...]`.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn zip_bytes() -> __m128i {
        _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)
    }

    /// The rotated samples `x` (four) with the oscillator `cs` and its swapped form `sc`, as
    /// `[re0 re1 re2 re3 im0 im1 im2 im3]`.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn cmul_x4(x: __m128i, cs: __m128i, sc: __m128i) -> __m128i {
        let round = _mm_set1_epi32(ROUND);
        let cn = _mm_xor_si128(cs, _mm_set1_epi32(NOT_SIN));
        let re = _mm_add_epi32(
            _mm_madd_epi16(x, cn),
            _mm_add_epi32(_mm_srai_epi32::<16>(x), round),
        );
        let im = _mm_add_epi32(_mm_madd_epi16(x, sc), round);
        _mm_packs_epi32(_mm_srai_epi32::<15>(re), _mm_srai_epi32::<15>(im))
    }

    /// Four samples on SSSE3 and later: the halves swapped and interleaved with `pshufb`.
    #[target_feature(enable = "sse4.2")]
    #[inline]
    fn rotate_x4(x: __m128i, cs: __m128i) -> __m128i {
        let v = cmul_x4(x, cs, _mm_shuffle_epi8(cs, swap_bytes()));
        _mm_shuffle_epi8(v, zip_bytes())
    }

    /// Four samples on SSE2: the halves swapped with `pshuflw`/`pshufhw`, interleaved with an
    /// unpack.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn rotate_x4_sse2(x: __m128i, cs: __m128i) -> __m128i {
        let sc = _mm_shufflehi_epi16::<0xB1>(_mm_shufflelo_epi16::<0xB1>(cs));
        let v = cmul_x4(x, cs, sc);
        _mm_unpacklo_epi16(v, _mm_unpackhi_epi64(v, v))
    }

    /// The `vpshufb` control that swaps the 16-bit halves of every 32-bit lane, hidden from
    /// the optimiser. Without tuning for a CPU with a fast `pshufb` (the build with run-time
    /// detection) LLVM lowers the visible constant to `vpshuflw` and `vpshufhw`, one
    /// instruction more per vector; the opaque value costs one load per call.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn swap_x8() -> __m256i {
        core::hint::black_box(_mm256_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11,
            8, 9, 14, 15, 12, 13,
        ))
    }

    /// Eight samples; `swap` is [`swap_x8`].
    #[target_feature(enable = "avx2")]
    #[inline]
    fn rotate_x8(x: __m256i, cs: __m256i, swap: __m256i) -> __m256i {
        let zip = _mm256_setr_epi8(
            0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5,
            12, 13, 6, 7, 14, 15,
        );
        let round = _mm256_set1_epi32(ROUND);
        let cn = _mm256_xor_si256(cs, _mm256_set1_epi32(NOT_SIN));
        let sc = _mm256_shuffle_epi8(cs, swap);
        let re = _mm256_add_epi32(
            _mm256_madd_epi16(x, cn),
            _mm256_add_epi32(_mm256_srai_epi32::<16>(x), round),
        );
        let im = _mm256_add_epi32(_mm256_madd_epi16(x, sc), round);
        let v = _mm256_packs_epi32(_mm256_srai_epi32::<15>(re), _mm256_srai_epi32::<15>(im));
        _mm256_shuffle_epi8(v, zip)
    }

    /// Sixteen samples.
    #[target_feature(enable = "avx512f,avx512bw")]
    #[inline]
    fn rotate_x16(x: __m512i, cs: __m512i) -> __m512i {
        let zip = _mm512_broadcast_i32x4(zip_bytes());
        let round = _mm512_set1_epi32(ROUND);
        let cn = _mm512_xor_si512(cs, _mm512_set1_epi32(NOT_SIN));
        let sc = _mm512_rol_epi32::<16>(cs);
        let re = _mm512_add_epi32(
            _mm512_madd_epi16(x, cn),
            _mm512_add_epi32(_mm512_srai_epi32::<16>(x), round),
        );
        let im = _mm512_add_epi32(_mm512_madd_epi16(x, sc), round);
        let v = _mm512_packs_epi32(_mm512_srai_epi32::<15>(re), _mm512_srai_epi32::<15>(im));
        _mm512_shuffle_epi8(v, zip)
    }

    fearless_simd::kernel!(
        pub(crate) fn rotate_sse2(t: Sse2, phase: u32, inc: u32, x: &[i16], y: &mut [i16]) {
            let mut p: __m128i = u32x4::from_slice(t, &ramp::<4>(phase, inc)).into();
            let step = _mm_set1_epi32(inc.wrapping_mul(4) as i32);
            q15_vectors::<8>(x, y, |xv, yv| {
                let v = rotate_x4_sse2(i16x8::from_slice(t, xv).into(), lookup_x4_sse2(p));
                i16x8::simd_from(t, v).store_slice(yv);
                p = _mm_add_epi32(p, step);
            });
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn rotate_sse4_2(t: Sse4_2, phase: u32, inc: u32, x: &[i16], y: &mut [i16]) {
            let mut p: __m128i = u32x4::from_slice(t, &ramp::<4>(phase, inc)).into();
            let step = _mm_set1_epi32(inc.wrapping_mul(4) as i32);
            q15_vectors::<8>(x, y, |xv, yv| {
                let v = rotate_x4(i16x8::from_slice(t, xv).into(), lookup_x4(p));
                i16x8::simd_from(t, v).store_slice(yv);
                p = _mm_add_epi32(p, step);
            });
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn rotate_avx2(t: Avx2, phase: u32, inc: u32, x: &[i16], y: &mut [i16]) {
            let mut p: __m256i = u32x8::from_slice(t, &ramp::<8>(phase, inc)).into();
            let step = _mm256_set1_epi32(inc.wrapping_mul(8) as i32);
            let swap = swap_x8();
            q15_vectors::<16>(x, y, |xv, yv| {
                let v = rotate_x8(i16x16::from_slice(t, xv).into(), lookup_x8(p), swap);
                i16x16::simd_from(t, v).store_slice(yv);
                p = _mm256_add_epi32(p, step);
            });
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn rotate_avx512(t: Avx512, phase: u32, inc: u32, x: &[i16], y: &mut [i16]) {
            let mut p: __m512i = u32x16::from_slice(t, &ramp::<16>(phase, inc)).into();
            let step = _mm512_set1_epi32(inc.wrapping_mul(16) as i32);
            q15_vectors::<32>(x, y, |xv, yv| {
                let v = rotate_x16(i16x32::from_slice(t, xv).into(), cos_sin_q15_x16(p));
                i16x32::simd_from(t, v).store_slice(yv);
                p = _mm512_add_epi32(p, step);
            });
        }
    );
}
