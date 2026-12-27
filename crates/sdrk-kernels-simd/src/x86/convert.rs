#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

use arch::{
    __m128i, _mm_castsi128_ps, _mm_cvtepi8_epi32, _mm_cvtepi16_epi32, _mm_cvtepi32_ps,
    _mm_cvtsi32_si128, _mm_maskz_loadu_epi8, _mm_mul_ps, _mm_set_epi64x, _mm_set1_epi8,
    _mm_set1_epi16, _mm_set1_ps, _mm_setzero_si128, _mm_sub_ps, _mm_unpackhi_epi8,
    _mm_unpackhi_epi16, _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_xor_si128, _mm256_cvtepi8_epi32,
    _mm256_cvtepi16_epi32, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_fmadd_ps,
    _mm256_maskz_loadu_epi16, _mm256_mul_ps, _mm256_set1_ps, _mm512_cvtepi8_epi32,
    _mm512_cvtepi16_epi32, _mm512_cvtepi32_ps, _mm512_cvtepu8_epi32, _mm512_fmadd_ps,
    _mm512_mask_permutexvar_epi8, _mm512_mask_storeu_ps, _mm512_mul_ps, _mm512_set1_epi8,
    _mm512_set1_ps, _mm512_xor_si512,
};
use core::hint::black_box;
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8, f32x16, i16x32, u8x16, u8x32, u8x64};

use crate::generic::convert::{
    HIGH_I8, HIGH_U8_I16, I8_MAGIC, I16_MAGIC, INV_128, INV_32768, Kind, U8_MAGIC, U8_OFFSET, rest,
    run,
};

/// Output vectors per iteration of the main loops.
const UNROLL: usize = 16;

fearless_simd::kernel!(
    /// AVX-512, the whole call (K-convert-10), the last partial vector with masked loads and
    /// stores.
    #[inline(always)]
    pub(crate) fn avx512(t: Avx512, kind: Kind, bytes: &[u8], out: &mut [f32]) {
        let store = |p: &mut [f32; 16], v| f32x16::simd_from(t, v).store_array(p);
        let s16 = _mm512_set1_ps(INV_32768);
        let s8 = _mm512_set1_ps(INV_128);
        let offset = _mm512_set1_ps(-U8_OFFSET);
        let i16_f32 = |v| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v)), s16);
        let i8_f32 = |v| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v)), s8);
        let u8_f32 = |v| _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(v)), s8, offset);
        let done = match kind {
            Kind::I16 => run::<_, _, UNROLL, _>(bytes, out, |q: &[u8; 32], p| {
                store(p, i16_f32(u8x32::load_array_ref(t, q).into()));
            }),
            // Units of 32 bytes (K-convert-8): the first 16 in one 512-bit vector, the other
            // 16 in two 256-bit ones (`vpmovsxbd` of 8 bytes each, the load folded in), so
            // that the sign extensions share the vector pipes of both core models; the rest
            // in units of 16. The same conversion and product of every value.
            Kind::I8 => {
                let s8y = _mm256_set1_ps(INV_128);
                let low64 = |q: &[u8; 8]| _mm_set_epi64x(0, i64::from_le_bytes(*q));
                let i8_f32y = |q: &[u8; 8]| {
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(low64(q))), s8y)
                };
                let d = run::<_, _, { UNROLL / 2 }, _>(
                    bytes,
                    out,
                    |q: &[u8; 32], p: &mut [f32; 32]| {
                        let (q, _) = q.as_chunks::<16>();
                        let (p, _) = p.as_chunks_mut::<16>();
                        if let ([qa, qb], [pa, pb]) = (q, p) {
                            store(pa, i8_f32(u8x16::load_array_ref(t, qa).into()));
                            let (qb, _) = qb.as_chunks::<8>();
                            let (pb, _) = pb.as_chunks_mut::<8>();
                            for (q, p) in qb.iter().zip(pb) {
                                f32x8::simd_from(t, i8_f32y(q)).store_array(p);
                            }
                        }
                    },
                );
                let b = bytes.get(d..).unwrap_or_default();
                let o = out.get_mut(d..).unwrap_or_default();
                d + run::<_, _, UNROLL, _>(b, o, |q: &[u8; 16], p| {
                    store(p, i8_f32(u8x16::load_array_ref(t, q).into()));
                })
            }
            Kind::U8 => run::<_, _, UNROLL, _>(bytes, out, |q: &[u8; 16], p| {
                store(p, u8_f32(u8x16::load_array_ref(t, q).into()));
            }),
        };
        if done == out.len() {
            return;
        }
        let (Some(b), Some(o)) = (bytes.get(done * kind.width()..), out.get_mut(done..)) else {
            return;
        };
        let n = o.len().min(b.len() / kind.width()).min(15);
        if n == 0 {
            return;
        }
        let k = (1u16 << n) - 1;
        // The lanes of the mask `k` are the first `n` values of `b`, which are in bounds.
        let v = match kind {
            Kind::I16 => {
                // SAFETY: the `n` masked `i16` lanes are in `b` (see above); masked-off
                // lanes are neither read nor faulted on.
                i16_f32(unsafe { _mm256_maskz_loadu_epi16(k, b.as_ptr().cast()) })
            }
            Kind::I8 => {
                // SAFETY: the `n` masked bytes are in `b`; masked-off lanes are neither read
                // nor faulted on.
                i8_f32(unsafe { _mm_maskz_loadu_epi8(k, b.as_ptr().cast()) })
            }
            Kind::U8 => {
                // SAFETY: as for `I8`.
                u8_f32(unsafe { _mm_maskz_loadu_epi8(k, b.as_ptr().cast()) })
            }
        };
        // SAFETY: `o` holds at least `n` floats, the lanes of the mask `k`; the store is
        // unaligned and writes nothing for masked-off lanes.
        unsafe { _mm512_mask_storeu_ps(o.as_mut_ptr(), k, v) };
    }
);

/// The high byte of every 16-bit lane.
const HIGH_BYTES: u64 = 0xAAAA_AAAA_AAAA_AAAA;

fearless_simd::kernel!(
    /// `CU8` to Q15 at AVX-512 over whole vectors of 64 bytes; returns the number of values
    /// done. `(2x - 255) << 7 = (x << 8) + 0x8080` in 16 bits is the word with the high byte
    /// `x ^ 0x80` and the low byte `0x80`: one `vpxord` with the load folded in flips the 64
    /// bytes, and one `vpermb` per output vector puts 32 of them into the high bytes of words
    /// of `0x8080` (K-convert-9).
    #[inline(always)]
    pub(crate) fn u8_q15_avx512(t: Avx512, bytes: &[u8], out: &mut [i16]) -> usize {
        // The `vpermb` indices of the 32 bytes from `first` on, each in the high byte of a word
        // (in the low byte too, which the mask leaves out). Opaque, once per call: with them
        // known, LLVM rewrites the masked `vpermb` into a permutation of two sources, two
        // shuffles of port 5 instead of one.
        let words = |first: u8| {
            let idx: [u8; 64] = core::array::from_fn(|k| first + (k / 2) as u8);
            u8x64::load_array_ref(t, &black_box(idx)).into()
        };
        let (lo, hi) = (words(0), words(32));
        let flip = _mm512_set1_epi8(i8::MIN);
        run::<_, _, 4, _>(bytes, out, |q: &[u8; 64], p: &mut [i16; 64]| {
            let x = _mm512_xor_si512(u8x64::load_array_ref(t, q).into(), flip);
            let (p, _) = p.as_chunks_mut::<32>();
            if let [p0, p1] = p {
                let word = |idx| _mm512_mask_permutexvar_epi8(flip, HIGH_BYTES, idx, x);
                i16x32::simd_from(t, word(lo)).store_array(p0);
                i16x32::simd_from(t, word(hi)).store_array(p1);
            }
        })
    }
);

fearless_simd::kernel!(
    /// AVX2, the whole call (K-convert-10): whole vectors, then the scalar formulas.
    #[inline(always)]
    pub(crate) fn avx2(t: Avx2, kind: Kind, bytes: &[u8], out: &mut [f32]) {
        let store = |p: &mut [f32; 8], v| f32x8::simd_from(t, v).store_array(p);
        // The 8 bytes as the low half of a vector (the load folds into `vpmovsx`/`vpmovzx`).
        let low64 = |q: &[u8; 8]| _mm_set_epi64x(0, i64::from_le_bytes(*q));
        let done = match kind {
            Kind::I16 => {
                let scale = _mm256_set1_ps(INV_32768);
                run::<_, _, UNROLL, _>(bytes, out, |q: &[u8; 16], p| {
                    let v = _mm256_cvtepi16_epi32(u8x16::load_array_ref(t, q).into());
                    store(p, _mm256_mul_ps(_mm256_cvtepi32_ps(v), scale));
                })
            }
            Kind::I8 => {
                let scale = _mm256_set1_ps(INV_128);
                run::<_, _, UNROLL, _>(bytes, out, |q: &[u8; 8], p| {
                    let v = _mm256_cvtepi8_epi32(low64(q));
                    store(p, _mm256_mul_ps(_mm256_cvtepi32_ps(v), scale));
                })
            }
            Kind::U8 => {
                let scale = _mm256_set1_ps(INV_128);
                let offset = _mm256_set1_ps(-U8_OFFSET);
                run::<_, _, UNROLL, _>(bytes, out, |q: &[u8; 8], p| {
                    let v = _mm256_cvtepu8_epi32(low64(q));
                    store(p, _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), scale, offset));
                })
            }
        };
        rest(kind, done, bytes, out);
    }
);

fearless_simd::kernel!(
    /// SSE4.2 of `I16` (`wide`) or `I8`, the whole call (K-convert-10). `U8` takes the SSE2
    /// path, which is one instruction per 16 values shorter.
    #[inline(always)]
    pub(crate) fn sse4_2(t: Sse4_2, wide: bool, bytes: &[u8], out: &mut [f32]) {
        let store = |p: &mut [f32; 4], v| f32x4::simd_from(t, v).store_array(p);
        let done = if wide {
            let scale = _mm_set1_ps(INV_32768);
            // 32 vectors per iteration (K-convert-6): the loop of four instructions per
            // vector is bound by the dispatch of its micro-ops, so the three of the loop
            // counter count; LLVM makes the scalar loop of the same instructions with 32.
            run::<_, _, { 2 * UNROLL }, _>(bytes, out, |q: &[u8; 8], p| {
                // The 8 bytes as the low half of a vector: the load folds into `pmovsxwd`.
                let v = _mm_cvtepi16_epi32(_mm_set_epi64x(0, i64::from_le_bytes(*q)));
                store(p, _mm_mul_ps(_mm_cvtepi32_ps(v), scale));
            })
        } else {
            let scale = _mm_set1_ps(INV_128);
            run::<_, _, UNROLL, _>(bytes, out, |q: &[u8; 4], p| {
                let v = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes(*q)));
                store(p, _mm_mul_ps(_mm_cvtepi32_ps(v), scale));
            })
        };
        let kind = if wide { Kind::I16 } else { Kind::I8 };
        rest(kind, done, bytes, out);
    }
);

fearless_simd::kernel!(
    /// SSE2, the whole call (K-convert-10), building the float bits (see the module
    /// documentation). Also the path of `U8` at SSE4.2.
    #[inline(always)]
    pub(crate) fn sse2(t: Sse2, kind: Kind, bytes: &[u8], out: &mut [f32]) {
        let zero = _mm_setzero_si128();
        let store = |p: &mut [f32], v| f32x4::simd_from(t, v).store_slice(p);
        let done = match kind {
            Kind::I16 => {
                let flip = _mm_set1_epi16(i16::MIN);
                let high = _mm_set1_epi16(HIGH_U8_I16 as i16);
                let magic = _mm_set1_ps(I16_MAGIC);
                run::<_, _, { UNROLL / 2 }, _>(bytes, out, |q: &[u8; 16], p: &mut [f32; 8]| {
                    let u = _mm_xor_si128(u8x16::load_array_ref(t, q).into(), flip);
                    let lo = _mm_castsi128_ps(_mm_unpacklo_epi16(u, high));
                    let hi = _mm_castsi128_ps(_mm_unpackhi_epi16(u, high));
                    let (pl, ph) = p.split_at_mut(4);
                    store(pl, _mm_sub_ps(lo, magic));
                    store(ph, _mm_sub_ps(hi, magic));
                })
            }
            Kind::I8 | Kind::U8 => {
                let signed = kind == Kind::I8;
                let flip = _mm_set1_epi8(i8::MIN);
                let high = _mm_set1_epi16(if signed { HIGH_I8 } else { HIGH_U8_I16 } as i16);
                let magic = _mm_set1_ps(if signed { I8_MAGIC } else { U8_MAGIC });
                run::<_, _, { UNROLL / 4 }, _>(bytes, out, |q: &[u8; 16], p: &mut [f32; 16]| {
                    let v: __m128i = u8x16::load_array_ref(t, q).into();
                    // `I8`: the byte `x + 128` in byte 0 of the 32-bit lane; `U8`: the
                    // byte in byte 1.
                    let (w_lo, w_hi) = if signed {
                        let u = _mm_xor_si128(v, flip);
                        (_mm_unpacklo_epi8(u, zero), _mm_unpackhi_epi8(u, zero))
                    } else {
                        (_mm_unpacklo_epi8(zero, v), _mm_unpackhi_epi8(zero, v))
                    };
                    let (p01, p23) = p.split_at_mut(8);
                    let (p0, p1) = p01.split_at_mut(4);
                    let (p2, p3) = p23.split_at_mut(4);
                    let f = |w| _mm_sub_ps(_mm_castsi128_ps(w), magic);
                    store(p0, f(_mm_unpacklo_epi16(w_lo, high)));
                    store(p1, f(_mm_unpackhi_epi16(w_lo, high)));
                    store(p2, f(_mm_unpacklo_epi16(w_hi, high)));
                    store(p3, f(_mm_unpackhi_epi16(w_hi, high)));
                })
            }
        };
        rest(kind, done, bytes, out);
    }
);
