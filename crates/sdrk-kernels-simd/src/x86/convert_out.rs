#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

use arch::{
    __m128, __m128i, __m256, __m256i, __m512, __m512i, _CMP_LT_OQ, _CMP_ORD_Q, _mm_add_epi8,
    _mm_and_ps, _mm_and_si128, _mm_castps_si128, _mm_cmpeq_epi8, _mm_cmpeq_ps, _mm_cmplt_ps,
    _mm_cmpord_ps, _mm_cvtps_epi32, _mm_load_ps, _mm_min_ps, _mm_mul_ps, _mm_packs_epi16,
    _mm_packs_epi32, _mm_set1_epi8, _mm_set1_ps, _mm_sub_ps, _mm_xor_si128, _mm256_and_ps,
    _mm256_and_si256, _mm256_castps_si256, _mm256_cmp_ps, _mm256_cvtps_epi32, _mm256_fmadd_ps,
    _mm256_min_epi8, _mm256_min_epu8, _mm256_min_ps, _mm256_mul_ps, _mm256_or_si256,
    _mm256_packs_epi16, _mm256_packs_epi32, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32,
    _mm256_set1_epi8, _mm256_set1_ps, _mm256_setr_epi32, _mm256_sub_ps, _mm256_xor_si256,
    _mm512_cmp_ps_mask, _mm512_cvtsepi32_epi8, _mm512_cvtsepi32_epi16, _mm512_fmadd_ps,
    _mm512_mask_cvtsepi32_storeu_epi8, _mm512_mask_cvtsepi32_storeu_epi16, _mm512_mask_min_epi8,
    _mm512_mask_min_epi32, _mm512_mask_min_epu8, _mm512_maskz_cvtps_epi32, _mm512_maskz_loadu_ps,
    _mm512_min_ps, _mm512_mul_ps, _mm512_packs_epi16, _mm512_packs_epi32, _mm512_permutexvar_epi32,
    _mm512_set1_epi8, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setr_epi32, _mm512_xor_si512,
};
use core::hint::black_box;
use fearless_simd::prelude::*;
use fearless_simd::{f32x4, f32x8, f32x16, u8x16, u8x32, u8x64};

use crate::generic::convert::Kind;
use crate::generic::convert_out::{BELOW, C, S8, S16, TINY, blocks, quarters, run, tail};

fearless_simd::kernel!(
    /// AVX-512 over all values (the last partial vector with masked loads and stores);
    /// returns the number of floats done. `vcvtps2dq` rounds to even, its zero-masking
    /// clears NaN, `vpmovsdw`/`vpmovsdb` saturate.
    #[inline(always)]
    pub(crate) fn avx512(t: Avx512, kind: Kind, input: &[f32], out: &mut [u8]) -> usize {
        let s16 = _mm512_set1_ps(S16);
        let s8 = _mm512_set1_ps(S8);
        let one = _mm512_set1_ps(1.0);
        let minus_c = _mm512_set1_ps(-C);
        let below = _mm512_set1_ps(BELOW);
        let minus_one = _mm512_set1_epi32(-1);
        let sign = _mm_set1_epi8(i8::MIN);
        // `rint(v)`, NaN as 0 (mask `k`), capped at `s`.
        let signed = |v: __m512, s: __m512| -> __m512i {
            let k = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(v, v);
            _mm512_maskz_cvtps_epi32(k, _mm512_min_ps(v, s))
        };
        // The `CU8` value minus 128 of `x` (see the module documentation): `rint(y - C)`
        // of `y = min(x, 1) * 128` in one `vfmadd`, NaN as 0 (mask `ord`; `vminps` gives 1
        // for NaN, so the conversion cannot overflow) and bounded by -1 where `x < -2^-54`
        // (mask `neg`).
        let offset = |x: __m512| -> __m512i {
            let ord = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
            let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, below);
            let r =
                _mm512_maskz_cvtps_epi32(ord, _mm512_fmadd_ps(_mm512_min_ps(x, one), s8, minus_c));
            _mm512_mask_min_epi32(r, neg, r, minus_one)
        };
        // The same without the cap and the bound: `rint(y - C)` of `y = x * 128` (NaN as
        // 0, `i32::MIN` where `y - C >= 2^31`), and the mask `neg` of the bound.
        let unbounded = |x: __m512| -> (__m512i, u16) {
            let ord = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
            let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, below);
            (
                _mm512_maskz_cvtps_epi32(ord, _mm512_fmadd_ps(x, s8, minus_c)),
                neg,
            )
        };
        let load = |x: &[f32]| -> __m512 { f32x16::from_slice(t, x).into() };
        let i8_bytes = |x: __m512, u8_out: bool| -> __m128i {
            if u8_out {
                _mm_xor_si128(_mm512_cvtsepi32_epi8(offset(x)), sign)
            } else {
                _mm512_cvtsepi32_epi8(signed(_mm512_mul_ps(x, s8), s8))
            }
        };
        let done = match kind {
            Kind::I16 => run(input, out, 16, 32, 8, |i, o| {
                let q = _mm512_cvtsepi32_epi16(signed(_mm512_mul_ps(load(i), s16), s16));
                let q: u8x32<_> = q.simd_into(t);
                q.store_slice(o);
            }),
            Kind::I8 => run(input, out, 16, 16, 4, |i, o| {
                let q: u8x16<_> = i8_bytes(load(i), false).simd_into(t);
                q.store_slice(o);
            }),
            // `CU8`: 64 floats per step, the four vectors narrowed by `vpackssdw` and
            // `vpacksswb` (both saturate, as `vpmovsdb` does), which work within the 128-bit
            // lanes, and put in order by one `vpermd`; the bound by -1 is applied once to
            // the 64 bytes (`vpminsb` under the four masks `neg` side by side; the bound
            // commutes with the saturation) instead of to each vector of `i32` (K-convert_out-9).
            // Then 16 floats per step.
            Kind::U8 => {
                let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                let sign64 = _mm512_set1_epi8(i8::MIN);
                let low64 = _mm512_set1_epi8(i8::MAX);
                let wide = blocks(input, out, 64, 64, |i, o| {
                    let (ab, cd) = i.split_at(32);
                    let (a, b) = ab.split_at(16);
                    let (c, d) = cd.split_at(16);
                    let [(a, na), (b, nb), (c, nc), (d, nd)] =
                        [a, b, c, d].map(|x| unbounded(load(x)));
                    // The four masks side by side, `na` in the low bits (`kunpckwd`,
                    // `kunpckdq`; written by the compiler, the masks went through general
                    // registers, `vpinsrw` and the stack).
                    let neg: u64;
                    // SAFETY: the three instructions read and write mask registers only; no
                    // memory, no stack, no flags, and AVX-512BW is a target feature here.
                    unsafe {
                        core::arch::asm!(
                            "kunpckwd {ab}, {nb}, {na}",
                            "kunpckwd {cd}, {nd}, {nc}",
                            "kunpckdq {k}, {cd}, {ab}",
                            k = lateout(kreg) neg,
                            ab = out(kreg) _,
                            cd = out(kreg) _,
                            na = in(kreg) na,
                            nb = in(kreg) nb,
                            nc = in(kreg) nc,
                            nd = in(kreg) nd,
                            options(pure, nomem, nostack, preserves_flags)
                        );
                    }
                    let lo = _mm512_packs_epi32(a, b);
                    let hi = _mm512_packs_epi32(c, d);
                    let q = _mm512_permutexvar_epi32(order, _mm512_packs_epi16(lo, hi));
                    // Where `x >= -2^-54` (and NaN, whose byte is 0) the byte is the value
                    // in 0 to 127 or -128 from `i32::MIN`, which the unsigned minimum with
                    // 127 turns into 127; where `x < -2^-54` the signed minimum with -1.
                    let q = _mm512_mask_min_epu8(q, !neg, q, low64);
                    let q = _mm512_mask_min_epi8(q, neg, q, minus_one);
                    let q: u8x64<_> = _mm512_xor_si512(q, sign64).simd_into(t);
                    q.store_slice(o);
                });
                let i = input.get(wide..).unwrap_or_default();
                let o = out.get_mut(wide..).unwrap_or_default();
                wide + run(i, o, 16, 16, 1, |i, o| {
                    let q: u8x16<_> = i8_bytes(load(i), true).simd_into(t);
                    q.store_slice(o);
                })
            }
        };
        let rest = input.get(done..).unwrap_or_default();
        let n = rest.len().min(15);
        let Some(o) = out.get_mut(done * kind.width()..) else {
            return done;
        };
        if n == 0 || o.len() < n * kind.width() {
            return done;
        }
        let k = (1u16 << n) - 1;
        // SAFETY: the lanes of the mask `k` are the first `n` floats of `rest`, which are in
        // bounds; masked-off lanes are neither read nor faulted on.
        let x = unsafe { _mm512_maskz_loadu_ps(k, rest.as_ptr()) };
        match kind {
            Kind::I16 => {
                let q = signed(_mm512_mul_ps(x, s16), s16);
                // SAFETY: `o` holds at least `2 n` bytes, the `n` masked `i16` lanes; the
                // store is unaligned and writes nothing for masked-off lanes.
                unsafe { _mm512_mask_cvtsepi32_storeu_epi16(o.as_mut_ptr().cast(), k, q) };
            }
            Kind::I8 => {
                let q = signed(_mm512_mul_ps(x, s8), s8);
                // SAFETY: `o` holds at least `n` bytes, the `n` masked `i8` lanes; the store
                // is unaligned and writes nothing for masked-off lanes.
                unsafe { _mm512_mask_cvtsepi32_storeu_epi8(o.as_mut_ptr().cast(), k, q) };
            }
            Kind::U8 => {
                let q: [u8; 16] = u8x16::simd_from(t, i8_bytes(x, true)).into();
                if let (Some(d), Some(s)) = (o.get_mut(..n), q.get(..n)) {
                    d.copy_from_slice(s);
                }
            }
        }
        done + n
    }
);

fearless_simd::kernel!(
    /// AVX2 over whole vectors; returns the number of floats done. `vcvtps2dq` rounds to
    /// even; for `CS16` and `CS8` the upper side is capped before it and NaN cleared after
    /// it (it gives `i32::MIN` for both), the packs saturate, the byte bound of the module
    /// documentation finishes `CU8` and `vpermq`/`vpermd` undo the in-lane order of the
    /// packs.
    #[inline(always)]
    pub(crate) fn avx2(t: Avx2, kind: Kind, input: &[f32], out: &mut [u8]) -> usize {
        let s16 = _mm256_set1_ps(S16);
        let s8 = _mm256_set1_ps(S8);
        let tiny = _mm256_set1_ps(TINY);
        let half_down = _mm256_set1_ps(C);
        let low = _mm256_set1_epi8(i8::MAX);
        let sign = _mm256_set1_epi8(i8::MIN);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let load = |x: &[f32]| -> __m256 { f32x8::from_slice(t, x).into() };
        // `vminps` returns its second operand where one is NaN: `min(s, v)` caps `v` at `s`
        // and keeps NaN, which `vcvtps2dq` turns into `i32::MIN`; the lane mask of `x`
        // ordered, computed beside the product, clears it.
        let signed = |x: &[f32], s: __m256| -> __m256i {
            let x = load(x);
            let ordered = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_ORD_Q>(x, x));
            let r = _mm256_cvtps_epi32(_mm256_min_ps(s, _mm256_mul_ps(x, s)));
            _mm256_and_si256(r, ordered)
        };
        // `w = x * 128 + 2^-47` with NaN as 0, and `rint(w - C)`.
        let offset = |x: &[f32]| -> __m256 {
            let w = _mm256_fmadd_ps(load(x), s8, tiny);
            _mm256_and_ps(w, _mm256_cmp_ps::<_CMP_ORD_Q>(w, w))
        };
        let rounded = |w: __m256| _mm256_cvtps_epi32(_mm256_sub_ps(w, half_down));
        let bits = _mm256_castps_si256;
        match kind {
            Kind::I16 => run(input, out, 16, 32, 8, |i, o| {
                let (a, b) = i.split_at(8);
                let q = _mm256_packs_epi32(signed(a, s16), signed(b, s16));
                let q: u8x32<_> = _mm256_permute4x64_epi64::<0xd8>(q).simd_into(t);
                q.store_slice(o);
            }),
            Kind::I8 | Kind::U8 => run(input, out, 32, 32, 4, |i, o| {
                let (ab, cd) = i.split_at(16);
                let (a, b) = ab.split_at(8);
                let (c, d) = cd.split_at(8);
                let q = if kind == Kind::U8 {
                    let [a, b, c, d] = [a, b, c, d].map(offset);
                    let lo = _mm256_packs_epi32(rounded(a), rounded(b));
                    let hi = _mm256_packs_epi32(rounded(c), rounded(d));
                    let q = _mm256_packs_epi16(lo, hi);
                    let lo = _mm256_packs_epi32(bits(a), bits(b));
                    let hi = _mm256_packs_epi32(bits(c), bits(d));
                    let limit = _mm256_or_si256(_mm256_packs_epi16(lo, hi), low);
                    let q = _mm256_min_epi8(_mm256_min_epu8(q, limit), limit);
                    _mm256_xor_si256(q, sign)
                } else {
                    let lo = _mm256_packs_epi32(signed(a, s8), signed(b, s8));
                    let hi = _mm256_packs_epi32(signed(c, s8), signed(d, s8));
                    _mm256_packs_epi16(lo, hi)
                };
                let q: u8x32<_> = _mm256_permutevar8x32_epi32(q, order).simd_into(t);
                q.store_slice(o);
            }),
        }
    }
);

/// How a vector of the 128-bit path clears NaN from its 4 floats `x` (see [`sse`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    /// `cmpordps` of `x` with a second read of `x` into the register of that read, `andps`
    /// with `x`: `x` stays in its register.
    Fresh,
    /// `cmpordps` of `x` with itself, over `x`, and `andps` with a second read folded in.
    Folded,
    /// `cmpeqps` of `x` with a second read folded in (`x == x`, false only for NaN), over
    /// `x`, and `andps` with a third read folded in.
    Equal,
}
use Form::{Equal, Folded, Fresh};

/// The 128-bit path, for a token of SSE2 or of SSE4.2, over whole vectors; returns the
/// number of floats done. Both levels run the same code: the `CU8` bytes (the value minus
/// 128, saturated) are corrected with a byte compare instead of the bound `b` of the module
/// documentation (K-convert_out-9).
///
/// The first values up to a 16-byte boundary of the input go through the scalar formulas.
/// NaN is cleared from `x` with a compare and `andps`, which read `x` more than once; the
/// second and third reads are aligned loads from addresses the compiler cannot prove equal
/// to the first (offset by an opaque zero), so that they fold into the instructions or
/// give a register of their own instead of costing register copies. The vectors of a
/// block take different [`Form`]s: `Folded` and `Equal` need the fewest instructions, the
/// loads that `Fresh` and `Equal` issue early keep the instructions of the vector unit from
/// waiting long in its scheduler (on Zen 2 it fills up with the `Folded` form only), and
/// `Fresh` keeps `x` for the compare `x < -2^-54` that `CU8` needs. `CS16` and `CS8` mix
/// the forms, `CU8` takes `Fresh` for all four vectors of a block (K-convert_out-9). The forms of each
/// format are the fastest in simulated cycles on both Skylake and Zen 2 that keep the
/// instruction count within the gate against VOLK. `cvtps2dq` rounds to even, the upper side of `CS16`
/// and `CS8` is capped before it (it gives `i32::MIN` there) and the packs saturate.
macro_rules! sse {
    ($name:ident, $token:ident) => {
        fearless_simd::kernel!(
            #[inline(always)]
            pub(crate) fn $name(t: $token, kind: Kind, input: &[f32], out: &mut [u8]) -> usize {
                let width = kind.width();
                let head = (input.as_ptr().addr().wrapping_neg() % 16 / 4)
                    .min(input.len())
                    .min(out.len() / width);
                let (first, input) = input.split_at(head);
                let (first_out, out) = out.split_at_mut(head * width);
                tail(kind, first, first_out);
                let zero = black_box(0);
                let s16 = _mm_set1_ps(S16);
                let s8 = _mm_set1_ps(S8);
                let half_down = _mm_set1_ps(C);
                let below = _mm_set1_ps(BELOW);
                let load = |x: &[f32]| -> __m128 { f32x4::from_slice(t, x).into() };
                // A further read of the 4 floats of `x` (`k` = 1, 2 for the second and the
                // third, which the compiler cannot merge either).
                let again = |x: &[f32], k: usize| -> __m128 {
                    // SAFETY: `zero` is 0 (`black_box` returns its argument), so this reads
                    // the 4 floats of `x` (every block of `run` has a multiple of 4 floats);
                    // they start at a 16-byte boundary, as the input after `head` does.
                    unsafe { _mm_load_ps(x.as_ptr().wrapping_add(k * zero)) }
                };
                // `v`, the floats of `x`, with NaN as 0.
                let clean = |v: __m128, x: &[f32], form: Form| match form {
                    Fresh => _mm_and_ps(_mm_cmpord_ps(again(x, 1), v), v),
                    Folded => _mm_and_ps(_mm_cmpord_ps(v, v), again(x, 1)),
                    Equal => _mm_and_ps(_mm_cmpeq_ps(v, again(x, 1)), again(x, 2)),
                };
                let signed = |x: &[f32], s: __m128, form: Form| -> __m128i {
                    _mm_cvtps_epi32(_mm_min_ps(_mm_mul_ps(clean(load(x), x, form), s), s))
                };
                // `rint(y - C)` of `y = x * 128` with NaN as 0 (the `Fresh` form), and the
                // mask of `cmpltps` of `x`, set exactly where `x < -2^-54` (NaN: clear).
                let offset = |x: &[f32]| -> (__m128i, __m128i) {
                    let v = load(x);
                    let y = _mm_mul_ps(clean(v, x, Fresh), s8);
                    let r = _mm_cvtps_epi32(_mm_sub_ps(y, half_down));
                    (r, _mm_castps_si128(_mm_cmplt_ps(v, below)))
                };
                let store = |o: &mut [u8], q: __m128i| {
                    let q: u8x16<_> = q.simd_into(t);
                    q.store_slice(o);
                };
                head + match kind {
                    Kind::I16 => run(input, out, 8, 16, 8, |i, o| {
                        let (a, b) = i.split_at(4);
                        store(
                            o,
                            _mm_packs_epi32(signed(a, s16, Equal), signed(b, s16, Folded)),
                        );
                    }),
                    Kind::I8 => run(input, out, 16, 16, 8, |i, o| {
                        let [a, b, c, d] = quarters(i);
                        let lo = _mm_packs_epi32(signed(a, s8, Equal), signed(b, s8, Equal));
                        let hi = _mm_packs_epi32(signed(c, s8, Equal), signed(d, s8, Folded));
                        store(o, _mm_packs_epi16(lo, hi));
                    }),
                    // Bounded by -1 where `x < -2^-54` (see the module documentation).
                    Kind::U8 => run(input, out, 16, 16, 4, |i, o| {
                        let [a, b, c, d] = quarters(i);
                        let [(a, na), (b, nb), (c, nc), (d, nd)] =
                            [offset(a), offset(b), offset(c), offset(d)];
                        let q = _mm_packs_epi16(_mm_packs_epi32(a, b), _mm_packs_epi32(c, d));
                        let n = _mm_packs_epi16(_mm_packs_epi32(na, nb), _mm_packs_epi32(nc, nd));
                        // The bytes with the sign bit flipped, minus 1 where they are wrong:
                        // 0x80 under the mask (the 0 of a value that must be -1) and 0x00
                        // outside it (the -128 of `i32::MIN`, which must be 127).
                        let sign = _mm_set1_epi8(i8::MIN);
                        let biased = _mm_xor_si128(q, sign);
                        let wrong = _mm_cmpeq_epi8(biased, _mm_and_si128(n, sign));
                        store(o, _mm_add_epi8(biased, wrong));
                    }),
                }
            }
        );
    };
}
sse!(sse2, Sse2);
sse!(sse4_2, Sse4_2);
