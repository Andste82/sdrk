use core::arch::x86_64::{
    __m128, __m256, _mm_add_epi32, _mm_addsub_ps, _mm_cmpeq_epi16, _mm_cmpeq_epi32, _mm_madd_epi16,
    _mm_movehdup_ps, _mm_moveldup_ps, _mm_mul_ps, _mm_mulhrs_epi16, _mm_packs_epi32,
    _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8,
    _mm_shuffle_ps, _mm_shufflehi_epi16, _mm_shufflelo_epi16, _mm_srai_epi32, _mm_srli_si128,
    _mm_unpacklo_epi16, _mm_xor_si128, _mm256_add_epi32, _mm256_cmpeq_epi16, _mm256_cmpeq_epi32,
    _mm256_fmaddsub_ps, _mm256_madd_epi16, _mm256_movehdup_ps, _mm256_moveldup_ps, _mm256_mul_ps,
    _mm256_mulhrs_epi16, _mm256_packs_epi32, _mm256_permute_ps, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_srai_epi32, _mm256_xor_si256, _mm512_cmpeq_epi16_mask, _mm512_mask_blend_epi16,
    _mm512_mulhrs_epi16, _mm512_set1_epi16,
};
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8, i16x8, i16x16, i16x32};

use crate::generic::math::blocks3;
use crate::generic::math::{mul_cq15_sample, mul_q15, whole_zip_token};
use crate::util::q15_mul_sse2;

fearless_simd::kernel!(
    /// The `C32` product of AVX2 on the interleaved floats, four samples per vector:
    /// `(ai, ai) * (bi, br)` (`vmovshdup`, `vpermilps`), then `vfmaddsub` with
    /// `(ar, ar)` (`vmovsldup`) and `(br, bi)` gives `fms(ar, br, ai bi)` and
    /// `fma(ar, bi, ai br)` (K-mul-4, the form of [`crate::generic::math::cmul`] with FMA). In the
    /// unrolled groups of [`blocks3`]; the number of floats done.
    pub(crate) fn mul_c32_avx2(t: Avx2, a: &[f32], b: &[f32], out: &mut [f32]) -> usize {
        blocks3!(a, 8, b, 8, out, 8, |x, y, z| {
            let x: __m256 = f32x8::from_slice(t, x).into();
            let y: __m256 = f32x8::from_slice(t, y).into();
            // The products (ar br, ar bi) and (ai bi, ai br) of every sample. The three
            // shuffles come first: written that way LLVM gives the swap of `y` a register of
            // its own; with each product written next to its shuffle it reuses the register
            // of `y`, and `znver3` simulates 16.1 instead of 13.4 cycles per eight steps.
            let ar = _mm256_moveldup_ps(x);
            let ai = _mm256_movehdup_ps(x);
            let ys = _mm256_permute_ps::<0xB1>(y);
            let r = _mm256_fmaddsub_ps(ar, y, _mm256_mul_ps(ai, ys));
            f32x8::simd_from(t, r).store_slice(z);
        }) * 8
    }
);

fearless_simd::kernel!(
    /// The `C32` product of AVX-512 in the form of [`mul_c32_avx2`], four samples per 256-bit
    /// vector, the same instructions and values (K-mul-5). The split `zmm` form (deinterleave,
    /// fused products, interleave on 512 bits) simulated 0.58 / 0.39 cycles per sample on
    /// `znver4` / `sapphirerapids`, slower than the scalar's groups of four samples in 256-bit
    /// vectors (0.53 / 0.54) on `znver4`; this form is faster than that scalar on both models
    /// (0.45 / 0.51; `llvm-mca` of the written-out loop 0.44 / 0.50). In the unrolled groups of
    /// [`blocks3`]; the number of floats done.
    pub(crate) fn mul_c32_avx512(t: Avx512, a: &[f32], b: &[f32], out: &mut [f32]) -> usize {
        blocks3!(a, 8, b, 8, out, 8, |x, y, z| {
            let x: __m256 = f32x8::from_slice(t, x).into();
            let y: __m256 = f32x8::from_slice(t, y).into();
            // The shuffles first, as in `mul_c32_avx2`.
            let ar = _mm256_moveldup_ps(x);
            let ai = _mm256_movehdup_ps(x);
            let ys = _mm256_permute_ps::<0xB1>(y);
            let r = _mm256_fmaddsub_ps(ar, y, _mm256_mul_ps(ai, ys));
            f32x8::simd_from(t, r).store_slice(z);
        }) * 8
    }
);

fearless_simd::kernel!(
    /// The `C32` product of SSE4.2 in the form of [`mul_c32_avx2`] (`movsldup`, `movshdup`,
    /// `shufps`, two `mulps`, `addsubps` of SSE3), two samples per vector, in the unrolled
    /// groups of [`blocks3`]; the number of floats done (K-mul-5).
    pub(crate) fn mul_c32_sse4_2(t: Sse4_2, a: &[f32], b: &[f32], out: &mut [f32]) -> usize {
        blocks3!(a, 4, b, 4, out, 4, |x, y, z| {
            let x: __m128 = f32x4::from_slice(t, x).into();
            let y: __m128 = f32x4::from_slice(t, y).into();
            let ar = _mm_moveldup_ps(x);
            let ai = _mm_movehdup_ps(x);
            let ys = _mm_shuffle_ps::<0xB1>(y, y);
            let r = _mm_addsub_ps(_mm_mul_ps(ar, y), _mm_mul_ps(ai, ys));
            f32x4::simd_from(t, r).store_slice(z);
        }) * 4
    }
);

fearless_simd::kernel!(
    /// The `Q15` product of real streams of SSE4.2 (`pmulhrsw`, then the fix-up of
    /// `-32768 * -32768`), the whole call in [`whole_zip_token`].
    #[inline]
    pub(crate) fn mul_real_sse4_2(t: Sse4_2, a: &[i16], b: &[i16], out: &mut [i16]) {
        let min = _mm_set1_epi16(i16::MIN);
        whole_zip_token(
            8,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let r = _mm_mulhrs_epi16(
                    i16x8::from_slice(t, a).into(),
                    i16x8::from_slice(t, b).into(),
                );
                i16x8::simd_from(t, _mm_xor_si128(r, _mm_cmpeq_epi16(r, min))).store_slice(o);
            },
            mul_q15,
        );
    }
);

fearless_simd::kernel!(
    /// [`mul_real_sse4_2`] in SSE2 instructions: `q15_mul` itself ([`q15_mul_sse2!`], the
    /// rounding high multiplication with saturating additions, so no fix-up; K-mul-8).
    #[inline]
    pub(crate) fn mul_real_sse2(t: Sse2, a: &[i16], b: &[i16], out: &mut [i16]) {
        whole_zip_token(
            8,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let r = q15_mul_sse2!(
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
    /// [`mul_real_sse4_2`] on 256 bits.
    #[inline]
    pub(crate) fn mul_real_avx2(t: Avx2, a: &[i16], b: &[i16], out: &mut [i16]) {
        let min = _mm256_set1_epi16(i16::MIN);
        whole_zip_token(
            16,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let r = _mm256_mulhrs_epi16(
                    i16x16::from_slice(t, a).into(),
                    i16x16::from_slice(t, b).into(),
                );
                i16x16::simd_from(t, _mm256_xor_si256(r, _mm256_cmpeq_epi16(r, min)))
                    .store_slice(o);
            },
            mul_q15,
        );
    }
);

fearless_simd::kernel!(
    /// [`mul_real_sse4_2`] on 512 bits, the fix-up as a masked blend.
    #[inline]
    pub(crate) fn mul_real_avx512(t: Avx512, a: &[i16], b: &[i16], out: &mut [i16]) {
        let min = _mm512_set1_epi16(i16::MIN);
        let max = _mm512_set1_epi16(i16::MAX);
        whole_zip_token(
            32,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let r = _mm512_mulhrs_epi16(
                    i16x32::from_slice(t, a).into(),
                    i16x32::from_slice(t, b).into(),
                );
                let m = _mm512_cmpeq_epi16_mask(r, min);
                i16x32::simd_from(t, _mm512_mask_blend_epi16(m, r, max)).store_slice(o);
            },
            mul_q15,
        );
    }
);

fearless_simd::kernel!(
    /// The `CQ15` complex product of SSE4.2 on the `(I, Q)` pairs (`pmaddwd`, see the module
    /// documentation), four samples per vector, the whole call in [`whole_zip_token`].
    pub(crate) fn mul_cq15_sse4_2(t: Sse4_2, a: &[[i16; 2]], b: &[[i16; 2]], out: &mut [[i16; 2]]) {
        let not_im = _mm_set1_epi32(!0xFFFF);
        let swap = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        let weave = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
        let (min, round, zero) = (
            _mm_set1_epi32(i32::MIN),
            _mm_set1_epi32(1 << 14),
            _mm_setzero_si128(),
        );
        whole_zip_token(
            4,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let x = i16x8::from_slice(t, a.as_flattened()).into();
                let y = i16x8::from_slice(t, b.as_flattened()).into();
                let re = _mm_add_epi32(
                    _mm_madd_epi16(x, _mm_xor_si128(y, not_im)),
                    _mm_srai_epi32::<16>(x),
                );
                let im = _mm_madd_epi16(x, _mm_shuffle_epi8(y, swap));
                let ovf = _mm_cmpeq_epi32(im, min);
                let re = _mm_srai_epi32::<15>(_mm_add_epi32(re, round));
                let im = _mm_srai_epi32::<15>(_mm_add_epi32(im, round));
                let p = _mm_xor_si128(_mm_packs_epi32(re, im), _mm_packs_epi32(zero, ovf));
                i16x8::simd_from(t, _mm_shuffle_epi8(p, weave)).store_slice(o.as_flattened_mut());
            },
            mul_cq15_sample,
        );
    }
);

fearless_simd::kernel!(
    /// [`mul_cq15_sse4_2`] in SSE2 instructions (K-mul-7): the halves of every pair swapped by
    /// `pshuflw` and `pshufhw`, the packed parts `re0 .. re3 im0 .. im3` interleaved by
    /// `punpcklwd` with the vector shifted by 8 bytes. The same values in every lane.
    pub(crate) fn mul_cq15_sse2(t: Sse2, a: &[[i16; 2]], b: &[[i16; 2]], out: &mut [[i16; 2]]) {
        const SWAP: i32 = 0b10_11_00_01;
        let not_im = _mm_set1_epi32(!0xFFFF);
        let (min, round, zero) = (
            _mm_set1_epi32(i32::MIN),
            _mm_set1_epi32(1 << 14),
            _mm_setzero_si128(),
        );
        whole_zip_token(
            4,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let x = i16x8::from_slice(t, a.as_flattened()).into();
                let y = i16x8::from_slice(t, b.as_flattened()).into();
                let re = _mm_add_epi32(
                    _mm_madd_epi16(x, _mm_xor_si128(y, not_im)),
                    _mm_srai_epi32::<16>(x),
                );
                let ys = _mm_shufflehi_epi16::<SWAP>(_mm_shufflelo_epi16::<SWAP>(y));
                let im = _mm_madd_epi16(x, ys);
                let ovf = _mm_cmpeq_epi32(im, min);
                let re = _mm_srai_epi32::<15>(_mm_add_epi32(re, round));
                let im = _mm_srai_epi32::<15>(_mm_add_epi32(im, round));
                let p = _mm_xor_si128(_mm_packs_epi32(re, im), _mm_packs_epi32(zero, ovf));
                i16x8::simd_from(t, _mm_unpacklo_epi16(p, _mm_srli_si128::<8>(p)))
                    .store_slice(o.as_flattened_mut());
            },
            mul_cq15_sample,
        );
    }
);

fearless_simd::kernel!(
    /// [`mul_cq15_sse4_2`] on 256 bits, eight samples per vector (AVX-512 runs it too).
    /// The `vpshufb` control that swaps the halves of every pair passes through
    /// `core::hint::black_box`, as `swap_x8` of `mix.rs`: in the build with run-time
    /// detection (generic tuning) LLVM lowers the visible constant to `vpshuflw` and
    /// `vpshufhw`, one instruction more per vector (K-mul-7). Out of line, so that the
    /// constants stay in registers across the loop (inlined into the caller, LLVM loaded
    /// three of them again in every group).
    pub(crate) fn mul_cq15_avx2(t: Avx2, a: &[[i16; 2]], b: &[[i16; 2]], out: &mut [[i16; 2]]) {
        let not_im = _mm256_set1_epi32(!0xFFFF);
        let swap = core::hint::black_box(_mm256_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10, 11,
            8, 9, 14, 15, 12, 13,
        ));
        let weave = _mm256_setr_epi8(
            0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5,
            12, 13, 6, 7, 14, 15,
        );
        let (min, round, zero) = (
            _mm256_set1_epi32(i32::MIN),
            _mm256_set1_epi32(1 << 14),
            _mm256_setzero_si256(),
        );
        whole_zip_token(
            8,
            8,
            a,
            b,
            out,
            |a, b, o| {
                let x = i16x16::from_slice(t, a.as_flattened()).into();
                let y = i16x16::from_slice(t, b.as_flattened()).into();
                let re = _mm256_add_epi32(
                    _mm256_madd_epi16(x, _mm256_xor_si256(y, not_im)),
                    _mm256_srai_epi32::<16>(x),
                );
                let im = _mm256_madd_epi16(x, _mm256_shuffle_epi8(y, swap));
                let ovf = _mm256_cmpeq_epi32(im, min);
                let re = _mm256_srai_epi32::<15>(_mm256_add_epi32(re, round));
                let im = _mm256_srai_epi32::<15>(_mm256_add_epi32(im, round));
                let p = _mm256_xor_si256(_mm256_packs_epi32(re, im), _mm256_packs_epi32(zero, ovf));
                i16x16::simd_from(t, _mm256_shuffle_epi8(p, weave))
                    .store_slice(o.as_flattened_mut());
            },
            mul_cq15_sample,
        );
    }
);

/// The x86 paths of `interleave` and `deinterleave`: the in-lane unpacks and shuffles of the level,
/// with the cross-lane permutation of AVX2 where the lanes of 128 bits have to be put in order
/// (`vperm2f128`/`vperm2i128` of two vectors for `interleave`, `vpermpd` of one for
/// `deinterleave`); on AVX-512 one two-source permutation per output vector (`vpermt2ps`,
/// `vpermt2w`). Each function does the whole call ([`whole_int`], [`whole_deint`]); a level without
/// a function here runs the generic code of the token. The AVX2 paths of `interleave` (`i16`) and
/// `deinterleave` (`f32`) tie the scalar's loop, which LLVM vectorizes with the same instructions
/// (0.99 to 1.01 of it); they stay as the explicit form, which keeps the speed independent of the
/// compiler's auto-vectorisation (K-interleave-3, R035). The AVX2 path of `interleave` `f32` takes
/// one `vpermps` per four samples (K-interleave-2). The `f32` paths of AVX2 and AVX-512 and
/// `interleave` `i16` at AVX-512 are `#[inline]` (K-interleave-2; `interleave` `f32` at AVX2 only
/// without the run-time detection): where the level is fixed at compile time, the call into them
/// and its frame go away (a few cycles per call; the loops of `interleave` at `avx512` and of
/// `deinterleave` at `avx2` run at the bound of the stores, that of `interleave` `i16` on
/// `sapphirerapids` at the bound of the shuffles, where the scalar's vectorised loop runs too).
pub(crate) mod split_x86 {
    use core::arch::x86_64::{
        __m128, __m128i, _mm_madd_epi16, _mm_packs_epi32, _mm_set1_epi32, _mm_setr_epi8,
        _mm_shuffle_epi8, _mm_shuffle_ps, _mm_srai_epi32, _mm_unpackhi_epi16, _mm_unpackhi_epi64,
        _mm_unpackhi_ps, _mm_unpacklo_epi16, _mm_unpacklo_epi64, _mm_unpacklo_ps,
        _mm256_blend_epi32, _mm256_castpd_ps, _mm256_castps_pd, _mm256_castps128_ps256,
        _mm256_insertf128_ps, _mm256_permute2x128_si256, _mm256_permute4x64_epi64,
        _mm256_permute4x64_pd, _mm256_permutevar8x32_ps, _mm256_setr_epi8, _mm256_shuffle_epi8,
        _mm256_shuffle_ps, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16, _mm512_permutex2var_epi16,
        _mm512_permutex2var_ps,
    };
    use fearless_simd::prelude::*;
    use fearless_simd::{f32x4, f32x8, f32x16, i16x8, i16x16, i16x32, i32x8, i32x16};

    use crate::generic::math::split_scalar;

    pub(crate) mod int_f32 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3, whole_int};

        // `vpermps` indices: the real parts in the low half, the imaginary parts in the high
        // half (index 4 + k is `i[k]`), in the order `r0, i0, r1, i1, ...`.
        const ZIP: [i32; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

        fearless_simd::kernel!(
            // Inline only where the level is fixed at compile time: inlined into the dispatch of
            // the run-time detection (`std`), the same loop measured 0.52 cycles per sample on
            // `znver3` against 0.26 as a function of its own (CI runs 50007877847 and
            // 50011901819).
            #[cfg_attr(not(feature = "std"), inline)]
            pub(crate) fn avx2(t: Avx2, re: &[f32], im: &[f32], out: &mut [f32]) {
                // Per four samples one vector of the four real parts and, inserted from memory
                // into its high half (`vinsertf128` with a memory operand: a load and an
                // operation of any vector port), the four imaginary parts; one `vpermps` puts
                // them in order. One shuffle of port 5 per four samples, where the in-lane
                // unpacks and the lane permutations of two sources (the form tried before, and the
                // scalar's vectorised loop) took four per eight samples: `alderlake` runs every
                // shuffle on port 5 (K-interleave-2). The indices pass through
                // `core::hint::black_box` once per call: with them known, LLVM turns the insert
                // and the permutation into a broadcast of each half, two in-lane permutations
                // (`vpermilps`, port 5) and a blend, two shuffles per four samples.
                let zip = i32x8::from_slice(t, &core::hint::black_box(ZIP)).into();
                whole_int!(
                    re,
                    im,
                    out,
                    8,
                    16,
                    |r: &[f32; 8], i: &[f32; 8], o: &mut [f32; 16]| {
                        let ((r0, r1), (i0, i1)) = (r.split_at(4), i.split_at(4));
                        let (o0, o1) = o.split_at_mut(8);
                        let half = |r: &[f32], i: &[f32]| {
                            let r: __m128 = f32x4::from_slice(t, r).into();
                            let i: __m128 = f32x4::from_slice(t, i).into();
                            let ri = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(r), i);
                            f32x8::simd_from(t, _mm256_permutevar8x32_ps(ri, zip))
                        };
                        half(r0, i0).store_slice(o0);
                        half(r1, i1).store_slice(o1);
                    }
                );
            }
        );

        fearless_simd::kernel!(
            pub(crate) fn sse2(t: Sse2, re: &[f32], im: &[f32], out: &mut [f32]) {
                whole_int!(
                    re,
                    im,
                    out,
                    4,
                    8,
                    |r: &[f32; 4], i: &[f32; 4], o: &mut [f32; 8]| {
                        let r = f32x4::from_slice(t, r).into();
                        let i = f32x4::from_slice(t, i).into();
                        let (o0, o1) = o.split_at_mut(4);
                        f32x4::simd_from(t, _mm_unpacklo_ps(r, i)).store_slice(o0);
                        f32x4::simd_from(t, _mm_unpackhi_ps(r, i)).store_slice(o1);
                    }
                );
            }
        );
    }

    pub(crate) mod int_f32_512 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3, whole_int};

        // `vpermt2ps` indices: `r0, i0, r1, i1, ...` (index 16 + k is `i[k]`).
        const LO: [i32; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
        const HI: [i32; 16] = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];

        fearless_simd::kernel!(
            #[allow(
                clippy::large_stack_frames,
                reason = "the lint counts the 64-byte temporaries of the eight inlined steps before \
                          optimization; the loop keeps them in registers"
            )]
            #[inline]
            pub(crate) fn avx512(t: Avx512, re: &[f32], im: &[f32], out: &mut [f32]) {
                // One two-source permutation per output vector (`vpermt2ps`): the AVX2 unpacks
                // and lane permutations compiled for AVX-512 become `vpmovzxdq` and a 256-bit
                // `vpermt2ps` per output, which the `znver4` model runs at 2.4 times VOLK's AVX
                // loop.
                let (lo, hi) = (
                    i32x16::from_slice(t, &LO).into(),
                    i32x16::from_slice(t, &HI).into(),
                );
                whole_int!(
                    re,
                    im,
                    out,
                    16,
                    32,
                    |r: &[f32; 16], i: &[f32; 16], o: &mut [f32; 32]| {
                        let r = f32x16::from_slice(t, r).into();
                        let i = f32x16::from_slice(t, i).into();
                        let (o0, o1) = o.split_at_mut(16);
                        f32x16::simd_from(t, _mm512_permutex2var_ps(r, lo, i)).store_slice(o0);
                        f32x16::simd_from(t, _mm512_permutex2var_ps(r, hi, i)).store_slice(o1);
                    }
                );
            }
        );
    }

    pub(crate) mod deint_f32_512 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3m, whole_deint};

        // `vpermt2ps` indices: the even and the odd values of `a` and then `b` (16 + k is `b[k]`).
        const EVEN: [i32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
        const ODD: [i32; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];

        fearless_simd::kernel!(
            #[allow(
                clippy::large_stack_frames,
                reason = "the lint counts the 64-byte temporaries of the eight inlined steps before \
                          optimization; the loop keeps them in registers"
            )]
            pub(crate) fn avx512(t: Avx512, input: &[f32], re: &mut [f32], im: &mut [f32]) {
                let (even, odd) = (
                    i32x16::from_slice(t, &EVEN).into(),
                    i32x16::from_slice(t, &ODD).into(),
                );
                whole_deint!(
                    input,
                    re,
                    im,
                    16,
                    32,
                    |c: &[f32; 32], r: &mut [f32; 16], i: &mut [f32; 16]| {
                        let (a, b) = c.split_at(16);
                        let a = f32x16::from_slice(t, a).into();
                        let b = f32x16::from_slice(t, b).into();
                        f32x16::simd_from(t, _mm512_permutex2var_ps(a, even, b)).store_slice(r);
                        f32x16::simd_from(t, _mm512_permutex2var_ps(a, odd, b)).store_slice(i);
                    }
                );
            }
        );
    }

    pub(crate) mod int_i16_512 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3, whole_int};

        // `vpermt2w` indices, as for `f32` with 32 values per vector.
        const LO: [i16; 32] = [
            0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43,
            12, 44, 13, 45, 14, 46, 15, 47,
        ];
        const HI: [i16; 32] = [
            16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55, 24, 56, 25, 57, 26, 58,
            27, 59, 28, 60, 29, 61, 30, 62, 31, 63,
        ];

        fearless_simd::kernel!(
            #[allow(
                clippy::large_stack_frames,
                reason = "the lint counts the 64-byte temporaries of the eight inlined steps before \
                          optimization; the loop keeps them in registers"
            )]
            #[inline]
            pub(crate) fn avx512(t: Avx512, re: &[i16], im: &[i16], out: &mut [i16]) {
                let (lo, hi) = (
                    i16x32::from_slice(t, &LO).into(),
                    i16x32::from_slice(t, &HI).into(),
                );
                whole_int!(
                    re,
                    im,
                    out,
                    32,
                    64,
                    |r: &[i16; 32], i: &[i16; 32], o: &mut [i16; 64]| {
                        let r = i16x32::from_slice(t, r).into();
                        let i = i16x32::from_slice(t, i).into();
                        let (o0, o1) = o.split_at_mut(32);
                        i16x32::simd_from(t, _mm512_permutex2var_epi16(r, lo, i)).store_slice(o0);
                        i16x32::simd_from(t, _mm512_permutex2var_epi16(r, hi, i)).store_slice(o1);
                    }
                );
            }
        );
    }

    pub(crate) mod deint_i16_512 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3m, whole_deint};

        // `vpermt2w` indices, as for `f32` with 32 values per vector.
        const EVEN: [i16; 32] = [
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44,
            46, 48, 50, 52, 54, 56, 58, 60, 62,
        ];
        const ODD: [i16; 32] = [
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45,
            47, 49, 51, 53, 55, 57, 59, 61, 63,
        ];

        fearless_simd::kernel!(
            #[allow(
                clippy::large_stack_frames,
                reason = "the lint counts the 64-byte temporaries of the eight inlined steps before \
                          optimization; the loop keeps them in registers"
            )]
            pub(crate) fn avx512(t: Avx512, input: &[i16], re: &mut [i16], im: &mut [i16]) {
                let (even, odd) = (
                    i16x32::from_slice(t, &EVEN).into(),
                    i16x32::from_slice(t, &ODD).into(),
                );
                whole_deint!(
                    input,
                    re,
                    im,
                    32,
                    64,
                    |c: &[i16; 64], r: &mut [i16; 32], i: &mut [i16; 32]| {
                        let (a, b) = c.split_at(32);
                        let a = i16x32::from_slice(t, a).into();
                        let b = i16x32::from_slice(t, b).into();
                        i16x32::simd_from(t, _mm512_permutex2var_epi16(a, even, b)).store_slice(r);
                        i16x32::simd_from(t, _mm512_permutex2var_epi16(a, odd, b)).store_slice(i);
                    }
                );
            }
        );
    }

    pub(crate) mod deint_f32 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3m, whole_deint};

        fearless_simd::kernel!(
            #[inline]
            pub(crate) fn avx2(t: Avx2, input: &[f32], re: &mut [f32], im: &mut [f32]) {
                whole_deint!(
                    input,
                    re,
                    im,
                    8,
                    16,
                    |c: &[f32; 16], r: &mut [f32; 8], i: &mut [f32; 8]| {
                        let (a, b) = c.split_at(8);
                        let a = f32x8::from_slice(t, a).into();
                        let b = f32x8::from_slice(t, b).into();
                        // Samples 0, 1, 4, 5 | 2, 3, 6, 7, then the lanes in order.
                        let lo = _mm256_shuffle_ps::<0x88>(a, b);
                        let hi = _mm256_shuffle_ps::<0xDD>(a, b);
                        let lo =
                            _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(lo)));
                        let hi =
                            _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(hi)));
                        f32x8::simd_from(t, lo).store_slice(r);
                        f32x8::simd_from(t, hi).store_slice(i);
                    }
                );
            }
        );

        fearless_simd::kernel!(
            pub(crate) fn sse2(t: Sse2, input: &[f32], re: &mut [f32], im: &mut [f32]) {
                whole_deint!(
                    input,
                    re,
                    im,
                    4,
                    8,
                    |c: &[f32; 8], r: &mut [f32; 4], i: &mut [f32; 4]| {
                        let (a, b) = c.split_at(4);
                        let a = f32x4::from_slice(t, a).into();
                        let b = f32x4::from_slice(t, b).into();
                        f32x4::simd_from(t, _mm_shuffle_ps::<0x88>(a, b)).store_slice(r);
                        f32x4::simd_from(t, _mm_shuffle_ps::<0xDD>(a, b)).store_slice(i);
                    }
                );
            }
        );
    }

    pub(crate) mod int_i16 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3, whole_int};

        fearless_simd::kernel!(
            pub(crate) fn avx2(t: Avx2, re: &[i16], im: &[i16], out: &mut [i16]) {
                whole_int!(
                    re,
                    im,
                    out,
                    16,
                    32,
                    |r: &[i16; 16], i: &[i16; 16], o: &mut [i16; 32]| {
                        let r = i16x16::from_slice(t, r).into();
                        let i = i16x16::from_slice(t, i).into();
                        // As `int_f32`: the in-lane unpacks, then `vperm2i128`.
                        let (lo, hi) = (_mm256_unpacklo_epi16(r, i), _mm256_unpackhi_epi16(r, i));
                        let (o0, o1) = o.split_at_mut(16);
                        i16x16::simd_from(t, _mm256_permute2x128_si256::<0x20>(lo, hi))
                            .store_slice(o0);
                        i16x16::simd_from(t, _mm256_permute2x128_si256::<0x31>(lo, hi))
                            .store_slice(o1);
                    }
                );
            }
        );

        fearless_simd::kernel!(
            pub(crate) fn sse2(t: Sse2, re: &[i16], im: &[i16], out: &mut [i16]) {
                whole_int!(
                    re,
                    im,
                    out,
                    8,
                    16,
                    |r: &[i16; 8], i: &[i16; 8], o: &mut [i16; 16]| {
                        let r = i16x8::from_slice(t, r).into();
                        let i = i16x8::from_slice(t, i).into();
                        let (o0, o1) = o.split_at_mut(8);
                        i16x8::simd_from(t, _mm_unpacklo_epi16(r, i)).store_slice(o0);
                        i16x8::simd_from(t, _mm_unpackhi_epi16(r, i)).store_slice(o1);
                    }
                );
            }
        );
    }

    pub(crate) mod deint_i16 {
        #[allow(
            clippy::wildcard_imports,
            reason = "the intrinsics and vector types of the parent"
        )]
        use super::*;
        use crate::generic::math::{blocks3m, whole_deint};

        fearless_simd::kernel!(
            pub(crate) fn avx2(t: Avx2, input: &[i16], re: &mut [i16], im: &mut [i16]) {
                // Per lane of the first vector: four real parts, then four imaginary parts; of
                // the second: the imaginary parts first. A blend of the two vectors (`vpblendd`,
                // no shuffle port) then holds the real parts of both and another the imaginary
                // parts, and one `vpermq` each puts the four quarters in order: four shuffles
                // per 16 samples where `vpunpck*qdq` needed six (eight as compiled).
                let split = _mm256_setr_epi8(
                    0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13,
                    2, 3, 6, 7, 10, 11, 14, 15,
                );
                let swap = _mm256_setr_epi8(
                    2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14,
                    15, 0, 1, 4, 5, 8, 9, 12, 13,
                );
                whole_deint!(
                    input,
                    re,
                    im,
                    16,
                    32,
                    |c: &[i16; 32], r: &mut [i16; 16], i: &mut [i16; 16]| {
                        let (a, b) = c.split_at(16);
                        let a = _mm256_shuffle_epi8(i16x16::from_slice(t, a).into(), split);
                        let b = _mm256_shuffle_epi8(i16x16::from_slice(t, b).into(), swap);
                        // Quarters (a re | b re), (a re | b re) and (b im | a im), (b im | a im).
                        let lo = _mm256_blend_epi32::<0xCC>(a, b);
                        let hi = _mm256_blend_epi32::<0x33>(a, b);
                        i16x16::simd_from(t, _mm256_permute4x64_epi64::<0xD8>(lo)).store_slice(r);
                        i16x16::simd_from(t, _mm256_permute4x64_epi64::<0x8D>(hi)).store_slice(i);
                    }
                );
            }
        );

        fearless_simd::kernel!(
            pub(crate) fn sse4_2(t: Sse4_2, input: &[i16], re: &mut [i16], im: &mut [i16]) {
                let split = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
                whole_deint!(
                    input,
                    re,
                    im,
                    8,
                    16,
                    |c: &[i16; 16], r: &mut [i16; 8], i: &mut [i16; 8]| {
                        let (a, b) = c.split_at(8);
                        let a = _mm_shuffle_epi8(i16x8::from_slice(t, a).into(), split);
                        let b = _mm_shuffle_epi8(i16x8::from_slice(t, b).into(), split);
                        i16x8::simd_from(t, _mm_unpacklo_epi64(a, b)).store_slice(r);
                        i16x8::simd_from(t, _mm_unpackhi_epi64(a, b)).store_slice(i);
                    }
                );
            }
        );

        fearless_simd::kernel!(
            pub(crate) fn sse2(t: Sse2, input: &[i16], re: &mut [i16], im: &mut [i16]) {
                // `pmaddwd` with `(1, 0)` per pair is the real part sign-extended to 32 bits
                // (`re * 1 + im * 0`, exact), the arithmetic shift by 16 the imaginary part;
                // `packssdw` packs both back without saturating anything. Two multiplications,
                // two shifts and two packs per eight samples: the three rounds of unpacks, which
                // LLVM turns into shifts and packs of both parts, kept the one shift pipe of
                // `znver2` busy (0.76 cycles per sample against 0.64 of the scalar;
                // K-deinterleave-1).
                let real = _mm_set1_epi32(1);
                whole_deint!(
                    input,
                    re,
                    im,
                    8,
                    16,
                    |c: &[i16; 16], r: &mut [i16; 8], i: &mut [i16; 8]| {
                        let (a, b) = c.split_at(8);
                        let a: __m128i = i16x8::from_slice(t, a).into();
                        let b: __m128i = i16x8::from_slice(t, b).into();
                        let (ra, rb) = (_mm_madd_epi16(a, real), _mm_madd_epi16(b, real));
                        i16x8::simd_from(t, _mm_packs_epi32(ra, rb)).store_slice(r);
                        let (ia, ib) = (_mm_srai_epi32::<16>(a), _mm_srai_epi32::<16>(b));
                        i16x8::simd_from(t, _mm_packs_epi32(ia, ib)).store_slice(i);
                    }
                );
            }
        );
    }
}

/// The level-specific paths of the `C32` oscillator: the vector lookups `nco_f32_*` of
/// `table.rs` (the Taylor step of the scalar from the entries of `NCO_F32`, bit-exact with
/// the scalar), on the phases `phase + n step` kept in a register and advanced by one vector
/// add per vector.
#[cfg(feature = "nco-tables")]
pub(crate) mod osc_x86 {
    use core::arch::x86_64::{
        __m128, __m128i, __m256, __m256i, _mm_add_epi32, _mm_set1_epi32, _mm_setr_epi32,
        _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256, _mm256_castpd_ps, _mm256_castps_pd,
        _mm256_castps128_ps256, _mm256_cvtepi32_ps, _mm256_extract_epi32, _mm256_insertf128_ps,
        _mm256_mul_ps, _mm256_permutevar8x32_ps, _mm256_set1_epi32, _mm256_setr_epi32,
        _mm256_srli_epi32, _mm256_unpackhi_pd, _mm256_unpacklo_pd, _mm512_add_epi32,
        _mm512_set1_epi32, _mm512_setr_epi32,
    };
    use core::arch::x86_64::{_mm256_set1_ps, _mm256_sub_ps};

    use fearless_simd::{Simd as SimdToken, f32x4, f32x8, f32x16, prelude::*};
    use sdrk_core::tables::PHASE_UNIT_F32;

    use crate::generic::table::nco_entry_f32_at;
    use crate::x86::table::{nco_f32_x4, nco_f32_x16};

    /// The phases `phase + k step` of the lanes `k = 0..4` and the step of one vector.
    #[target_feature(enable = "sse2")]
    #[inline]
    fn ramp_x4(phase: u32, step: u32) -> (__m128i, __m128i) {
        let s = |k: u32| phase.wrapping_add(k.wrapping_mul(step)) as i32;
        (
            _mm_setr_epi32(s(0), s(1), s(2), s(3)),
            _mm_set1_epi32(step.wrapping_mul(4) as i32),
        )
    }

    /// The oscillator over vectors of four samples (SSE2 and SSE4.2): the number of samples
    /// done.
    macro_rules! f32_x4 {
        ($t:ident, $phase:ident, $step:ident, $out:ident) => {{
            let (mut p, inc) = ramp_x4($phase, $step);
            let (vectors, _) = $out.as_chunks_mut::<8>();
            for y in vectors.iter_mut() {
                let (o0, o1) = nco_f32_x4($t, p);
                let (d0, d1) = y.split_at_mut(4);
                f32x4::simd_from($t, o0).store_slice(d0);
                f32x4::simd_from($t, o1).store_slice(d1);
                p = _mm_add_epi32(p, inc);
            }
            vectors.len() * 4
        }};
    }

    fearless_simd::kernel!(
        pub(crate) fn f32_sse2(t: Sse2, phase: u32, step: u32, out: &mut [f32]) -> usize {
            f32_x4!(t, phase, step, out)
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn f32_sse4_2(t: Sse4_2, phase: u32, step: u32, out: &mut [f32]) -> usize {
            f32_x4!(t, phase, step, out)
        }
    );

    /// The `NCO_F32` entry at the byte offset `o` as one vector.
    #[inline(always)]
    fn load_f32<S: SimdToken>(simd: S, o: i32) -> __m128 {
        f32x4::simd_from(simd, nco_entry_f32_at(o as u32)).into()
    }

    /// `[lo | hi]` of two 128-bit vectors.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn pair(lo: __m128, hi: __m128) -> __m256 {
        _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
    }

    /// Interleaved `(cos, sin)` of eight phases (samples 0 to 3, samples 4 to 7): the lookups
    /// of `nco_f32_x4` with the Taylor step on 256-bit vectors. The entries of samples `j` and
    /// `j + 2` share a vector, so that the in-lane unpacks of two such vectors give `V` and
    /// `W` of four samples in output order.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn nco_f32_x8<S: SimdToken>(simd: S, p: __m256i) -> (__m256, __m256) {
        let f = _mm256_cvtepi32_ps(_mm256_and_si256(p, _mm256_set1_epi32(0xF_FFFF)));
        let d = _mm256_mul_ps(f, _mm256_set1_ps(PHASE_UNIT_F32));
        let o = _mm256_and_si256(_mm256_srli_epi32::<16>(p), _mm256_set1_epi32(0xFFF0));
        let e = |k: i32| load_f32(simd, k);
        let (e0, e1) = (
            e(_mm256_extract_epi32::<0>(o)),
            e(_mm256_extract_epi32::<1>(o)),
        );
        let (e2, e3) = (
            e(_mm256_extract_epi32::<2>(o)),
            e(_mm256_extract_epi32::<3>(o)),
        );
        let (e4, e5) = (
            e(_mm256_extract_epi32::<4>(o)),
            e(_mm256_extract_epi32::<5>(o)),
        );
        let (e6, e7) = (
            e(_mm256_extract_epi32::<6>(o)),
            e(_mm256_extract_epi32::<7>(o)),
        );
        let taylor = |x: __m256, y: __m256, idx: __m256i| {
            let (x, y) = (_mm256_castps_pd(x), _mm256_castps_pd(y));
            let v = _mm256_castpd_ps(_mm256_unpacklo_pd(x, y));
            let w = _mm256_castpd_ps(_mm256_unpackhi_pd(x, y));
            let d = _mm256_permutevar8x32_ps(d, idx);
            let h = _mm256_mul_ps(d, _mm256_set1_ps(0.5));
            _mm256_sub_ps(v, _mm256_mul_ps(d, _mm256_add_ps(w, _mm256_mul_ps(v, h))))
        };
        (
            taylor(
                pair(e0, e2),
                pair(e1, e3),
                _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3),
            ),
            taylor(
                pair(e4, e6),
                pair(e5, e7),
                _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7),
            ),
        )
    }

    fearless_simd::kernel!(
        pub(crate) fn f32_avx2(t: Avx2, phase: u32, step: u32, out: &mut [f32]) -> usize {
            let s = |k: u32| phase.wrapping_add(k.wrapping_mul(step)) as i32;
            let mut p = _mm256_setr_epi32(s(0), s(1), s(2), s(3), s(4), s(5), s(6), s(7));
            let inc = _mm256_set1_epi32(step.wrapping_mul(8) as i32);
            let (vectors, _) = out.as_chunks_mut::<16>();
            for y in vectors.iter_mut() {
                let (o0, o1) = nco_f32_x8(t, p);
                let (d0, d1) = y.split_at_mut(8);
                f32x8::simd_from(t, o0).store_slice(d0);
                f32x8::simd_from(t, o1).store_slice(d1);
                p = _mm256_add_epi32(p, inc);
            }
            vectors.len() * 8
        }
    );

    fearless_simd::kernel!(
        pub(crate) fn f32_avx512(t: Avx512, phase: u32, step: u32, out: &mut [f32]) -> usize {
            let s = |k: u32| phase.wrapping_add(k.wrapping_mul(step)) as i32;
            let mut p = _mm512_setr_epi32(
                s(0),
                s(1),
                s(2),
                s(3),
                s(4),
                s(5),
                s(6),
                s(7),
                s(8),
                s(9),
                s(10),
                s(11),
                s(12),
                s(13),
                s(14),
                s(15),
            );
            let inc = _mm512_set1_epi32(step.wrapping_mul(16) as i32);
            let (vectors, _) = out.as_chunks_mut::<32>();
            for y in vectors.iter_mut() {
                let (o0, o1) = nco_f32_x16(p);
                let (d0, d1) = y.split_at_mut(16);
                f32x16::simd_from(t, o0).store_slice(d0);
                f32x16::simd_from(t, o1).store_slice(d1);
                p = _mm512_add_epi32(p, inc);
            }
            vectors.len() * 16
        }
    );
}
