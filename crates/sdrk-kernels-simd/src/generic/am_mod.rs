//! `am_mod`, bit-exact with the scalar (the contract of the kernel is bit-exact,
//! `docs/kernels.md`).
//!
//! `C32`: `carrier * (1 + depth * x')` with `x'` the clamped input and NaN masked to 0, the pair
//! `(re, 0)` per sample, the operations of the scalar in its order (two products and a sum
//! without fusion).
//!
//! - NEON (O2, D2970): `fcmeq` of `x` with itself for the mask, `fmax` / `fmin` with -1 and 1
//!   instead of the compare-and-select pairs that LLVM makes of the clamp of the scalar, and
//!   `st2` of the values with a zero vector for the pairs, two vectors per iteration.
//! - SIMD128 (O2, D2970): the instructions of the compiled scalar (`f32x4.eq`, `f32x4.pmax` /
//!   `pmin`, `v128.and`, the products and the sum, two shuffles with zero), in blocks of four
//!   vectors in the loop of `crate::util::groups2`, so that the addresses fold into the offsets
//!   of the loads and stores (the compiled loop adds every address; O5 replaced the function of
//!   its own per block, whose call cost more in Cranelift's code than the folding saved).
//! - x86 (O9, D3645; until then the loop of the scalar compiled at the level of the dispatch,
//!   D2970): paths of their own in the layout of the input, which give the pairs `(re, 0)` with
//!   fewer shuffles or fewer instructions than the compiled scalar loop:
//!   - SSE2 and SSE4.2: `cmpordps` of a second load of the input (no copy of `x` for the
//!     two-operand compare), `maxps`, `minps`, `andps`, the products and the sum, `unpcklps` /
//!     `unpckhps` with zero, four vectors per iteration;
//!   - AVX2: the same operations on eight lanes, `vunpcklps` / `vunpckhps` with zero and four
//!     128-bit stores of their halves (two shuffles per eight samples against the three of the
//!     scalar's `vextracti128` and two `vpmovzxdq`);
//!   - AVX-512: the clamp in one `vrangeps`, NaN masked by the zero mask of `cmpordps` on the
//!     product `depth x'`, the pairs by two `vpermps` with the zero mask of the odd lanes.
//!
//!   The rest of a call, shorter than one iteration, runs the loop of the scalar at the level
//!   of the dispatch.
//!
//! `CQ15`: the `i32` form of the scalar, `re = sat16(c + round_shift(c t, 15))` with
//! `t = round_shift(m x, 15)` (`c`, `m` the `Q15` gains of carrier and depth, both 0 to 32767;
//! the proof that this equals the `i64` formula of the contract is at the scalar), on whole
//! vectors of 16-bit lanes: the two rounding products are the rounding high multiplication of
//! the level (`pmulhrsw`, SSSE3, so SSE4.2, AVX2 and AVX-512 on the AVX2 path; at SSE2 its six
//! SSE2 instructions of [`crate::util::mulhrs_sse2!`], the same bits, D3008; `sqrdmulh` on
//! NEON, which computes `(2 a b + 2^15) >> 16`, the same value; `i16x8.q15mulr_sat_s` on
//! SIMD128). Each computes `(a b + 2^14) >> 15` exactly; the only product outside the 16-bit
//! range, `-32768 * -32768`, cannot occur because `m` and `c` are at most 32767. `t` lies in
//! `[-32767, 32766]`, the sum `c + round_shift(c t, 15)` in `[0, 65532]`, so the saturating
//! 16-bit addition (`paddsw`, `sqadd`, `i16x8.add_sat_s`) is `sat16` of the sum. The samples
//! `(re, 0)` are the zero extension of `re` to 32 bits: `punpcklwd` / `punpckhwd` with zero
//! (SSE2, SSE4.2), `vpmovzxwd` of each half (AVX2), `zip1` / `zip2` with zero (NEON),
//! `i32x4.extend_low/high_i16x8_u` (SIMD128). The rest of the call, shorter than one vector, runs
//! the `i32` loop of the scalar at the level of the dispatch.

use fearless_simd::Simd as SimdToken;
use sdrk_core::kernels::modulate::AmMod;
use sdrk_core::{C32, CQ15, Q15, Result};
use sdrk_kernels_scalar::Scalar;

use crate::Simd;
use crate::level::dispatch_fn;
use crate::util::check_len;

/// Whether `carrier` and `depth` are valid (`0 ..= 1`); invalid calls go to the scalar for its
/// error.
#[inline(always)]
fn valid(carrier: f32, depth: f32) -> bool {
    (0.0..=1.0).contains(&carrier) && (0.0..=1.0).contains(&depth)
}

/// The `Q15` gain of the scalar: `floor(v * 32768 + 0.5)` limited to 32767 for `v` in
/// `0 ..= 1` (the truncation of a positive value is its floor).
#[inline(always)]
fn gain(v: f32) -> i16 {
    ((f64::from(v) * 32768.0 + 0.5) as i32).min(32767) as i16
}

/// The `C32` value of the scalar, the same operations in the same order.
#[inline(always)]
fn am_f32(carrier: f32, depth: f32, x: f32) -> f32 {
    let mask = 0u32.wrapping_sub(u32::from(!x.is_nan()));
    let x = f32::from_bits(x.clamp(-1.0, 1.0).to_bits() & mask);
    let t = depth * x;
    let u = 1.0 + t;
    carrier * u
}

/// The `CQ15` value of the scalar in `i32`.
#[inline(always)]
fn am_q15(c: i32, m: i32, x: i16) -> i16 {
    let t = (m * i32::from(x) + (1 << 14)) >> 15;
    let r = (c * t + (1 << 14)) >> 15;
    (c + r).min(32767) as i16
}

/// The level-specific `C32` path for the current level, if there is one: returns the number of
/// leading samples done.
#[inline(always)]
fn am_c32_level<S: SimdToken>(
    simd: S,
    carrier: f32,
    depth: f32,
    input: &[f32],
    out: &mut [[f32; 2]],
) -> usize {
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = simd.level().as_neon() {
        return neon::am_c32(t, carrier, depth, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = simd.level().as_wasm_simd128() {
        return wasm::am_c32(t, carrier, depth, input, out);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let level = simd.level();
        if let Some(t) = level.as_avx512() {
            return x86::am_c32_avx512(t, carrier, depth, input, out);
        }
        if let Some(t) = level.as_avx2() {
            return x86::am_c32_avx2(t, carrier, depth, input, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return x86::am_c32_sse4_2(t, carrier, depth, input, out);
        }
        if let Some(t) = level.as_sse2() {
            return x86::am_c32_sse2(t, carrier, depth, input, out);
        }
    }
    let _ = (simd, carrier, depth, input, out);
    0
}

/// The whole `C32` call: the path of the level, then the loop of the scalar at the level of
/// `simd` for the rest (shorter than one block of the path; the whole call where the level
/// has no path).
#[inline(always)]
fn am_c32<S: SimdToken>(simd: S, carrier: f32, depth: f32, input: &[f32], out: &mut [[f32; 2]]) {
    let done = am_c32_level(simd, carrier, depth, input, out);
    let rest = out
        .get_mut(done..)
        .unwrap_or_default()
        .iter_mut()
        .zip(input.get(done..).unwrap_or_default());
    for (o, &x) in rest {
        *o = [am_f32(carrier, depth, x), 0.0];
    }
}

/// The level-specific `CQ15` path for the current level, if there is one: returns the number of
/// leading samples done.
#[inline(always)]
fn am_cq15_level<S: SimdToken>(
    simd: S,
    c: i16,
    m: i16,
    input: &[i16],
    out: &mut [[i16; 2]],
) -> usize {
    let level = simd.level();
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(t) = level.as_avx2() {
            return x86::avx2(t, c, m, input, out);
        }
        if let Some(t) = level.as_sse4_2() {
            return x86::sse4_2(t, c, m, input, out);
        }
        if let Some(t) = level.as_sse2() {
            return x86::sse2(t, c, m, input, out);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = level.as_neon() {
        return neon::am(t, c, m, input, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = level.as_wasm_simd128() {
        return wasm::am(t, c, m, input, out);
    }
    let _ = (level, c, m, input, out);
    0
}

/// The whole `CQ15` call: the path of the level, then the `i32` loop for the rest.
#[inline(always)]
fn am_cq15<S: SimdToken>(simd: S, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) {
    let done = am_cq15_level(simd, c, m, input, out);
    let (c, m) = (i32::from(c), i32::from(m));
    let rest = out
        .get_mut(done..)
        .unwrap_or_default()
        .iter_mut()
        .zip(input.get(done..).unwrap_or_default());
    for (o, &x) in rest {
        *o = [am_q15(c, m, x), 0];
    }
}

// The entries, one function per level (see `dispatch_fn!`).
dispatch_fn!(fn run_c32(carrier: f32, depth: f32, input: &[f32], out: &mut [[f32; 2]]) => am_c32);
dispatch_fn!(fn run_cq15(c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) => am_cq15);

impl AmMod<C32> for Simd {
    fn am_mod(&self, carrier: f32, depth: f32, input: &[f32], output: &mut [C32]) -> Result<()> {
        if !valid(carrier, depth) {
            return Scalar.am_mod(carrier, depth, input, output);
        }
        check_len(input.len(), output.len())?;
        run_c32(carrier, depth, input, bytemuck::cast_slice_mut(output));
        Ok(())
    }
}

impl AmMod<CQ15> for Simd {
    fn am_mod(&self, carrier: f32, depth: f32, input: &[Q15], output: &mut [CQ15]) -> Result<()> {
        if !valid(carrier, depth) {
            return Scalar.am_mod(carrier, depth, input, output);
        }
        check_len(input.len(), output.len())?;
        run_cq15(
            gain(carrier),
            gain(depth),
            bytemuck::cast_slice(input),
            bytemuck::cast_slice_mut(output),
        );
        Ok(())
    }
}

/// `$body` with `$i` the blocks of `$v` input values and `$o` the blocks of `$v` output samples;
/// evaluates to the number of samples done (a multiple of `$v`).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! blocks {
    ($input:expr, $out:expr, $v:literal, |$i:ident, $o:ident| $body:block) => {{
        let n = $input.len().min($out.len()) / $v * $v;
        let (input, _) = $input.split_at(n);
        let (out, _) = $out.split_at_mut(n);
        let body = |$i: &[i16; $v], $o: &mut [[i16; 2]; $v]| $body;
        let (ib, _) = input.as_chunks::<$v>();
        let (ob, _) = out.as_chunks_mut::<$v>();
        for (i, o) in ib.iter().zip(ob) {
            body(i, o);
        }
        n
    }};
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::{
        __m128, __m256, __m512, _CMP_ORD_Q, _mm_add_ps, _mm_adds_epi16, _mm_and_ps, _mm_cmpord_ps,
        _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_mulhrs_epi16, _mm_set1_epi16, _mm_set1_ps,
        _mm_setzero_ps, _mm_setzero_si128, _mm_unpackhi_epi16, _mm_unpackhi_ps, _mm_unpacklo_epi16,
        _mm_unpacklo_ps, _mm256_add_ps, _mm256_adds_epi16, _mm256_and_ps, _mm256_castps256_ps128,
        _mm256_castsi256_si128, _mm256_cmp_ps, _mm256_cvtepu16_epi32, _mm256_extractf128_ps,
        _mm256_extracti128_si256, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_mulhrs_epi16,
        _mm256_set1_epi16, _mm256_set1_ps, _mm256_setzero_ps, _mm256_unpackhi_ps,
        _mm256_unpacklo_ps, _mm512_add_ps, _mm512_cmp_ps_mask, _mm512_maskz_mul_ps,
        _mm512_maskz_permutexvar_ps, _mm512_mul_ps, _mm512_range_ps, _mm512_set1_ps,
        _mm512_setr_epi32,
    };
    use fearless_simd::prelude::*;
    use fearless_simd::{f32x4, f32x8, f32x16, i16x8, i16x16};

    use crate::util::mulhrs_sse2;

    /// `$body` with `$i` the blocks of `$v` input values and `$o` the blocks of `2 $v` output
    /// floats, in groups of `$u` blocks per iteration of the loop (whole groups only);
    /// evaluates to the number of samples done (a multiple of `$u $v`).
    macro_rules! groups {
        ($input:expr, $out:expr, $v:literal, $u:literal, |$i:ident, $o:ident| $body:block) => {{
            let (input, out): (&[f32], &mut [[f32; 2]]) = ($input, $out);
            let (ig, _) = input.as_chunks::<{ $u * $v }>();
            let (og, _) = out.as_flattened_mut().as_chunks_mut::<{ 2 * $u * $v }>();
            let n = ig.len().min(og.len());
            for (ig, og) in ig.iter().zip(og) {
                let (ib, _) = ig.as_chunks::<$v>();
                let (ob, _) = og.as_chunks_mut::<{ 2 * $v }>();
                for ($i, $o) in ib.iter().zip(ob) $body
            }
            n * $u * $v
        }};
    }

    /// The `C32` value of the vector `$x` (`$and` to `$add` the intrinsics of its width),
    /// `carrier (1 + depth x')` with `x'` the input clamped to `[-1, 1]` and NaN masked to `+0`
    /// (`$keep` is `cmpordps` of `x` with itself; the `and` after `maxps` and `minps`, which give
    /// the clamp on every value that is not NaN), the products and the sum without fusion: the
    /// operations of the scalar in its order.
    macro_rules! am {
        ($x:expr, $keep:expr, $dv:expr, $cv:expr, $lo:expr, $one:expr, $and:ident, $min:ident, $max:ident, $mul:ident, $add:ident) => {{
            let c = $and($min($max($x, $lo), $one), $keep);
            $mul($add($mul(c, $dv), $one), $cv)
        }};
    }

    /// `C32` at SSE2 and SSE4.2 (O9, D3645): four samples per vector in the layout of the
    /// input ([`am!`]), the pairs `(re, 0)` by `unpcklps` / `unpckhps` with zero, in groups of
    /// four vectors per iteration of the loop. The input of the NaN mask is a second load of
    /// the same values, through a view of the input that the compiler cannot relate to it
    /// (`black_box`): from one load the two-operand `cmpordps` needs a copy of `x`, and a load
    /// costs no vector port where the copy takes one of the three that the eleven operations
    /// per vector share on `skylake`.
    macro_rules! am_c32_sse {
        ($name:ident, $token:ident) => {
            fearless_simd::kernel!(
                pub(super) fn $name(
                    t: $token,
                    carrier: f32,
                    depth: f32,
                    input: &[f32],
                    out: &mut [[f32; 2]],
                ) -> usize {
                    let (dv, cv, zero) =
                        (_mm_set1_ps(depth), _mm_set1_ps(carrier), _mm_setzero_ps());
                    let (lo, one) = (_mm_set1_ps(-1.0), _mm_set1_ps(1.0));
                    let again: &[f32] = core::hint::black_box(input);
                    let (ig, _) = input.as_chunks::<16>();
                    let (ag, _) = again.as_chunks::<16>();
                    let (og, _) = out.as_flattened_mut().as_chunks_mut::<32>();
                    let n = ig.len().min(ag.len()).min(og.len());
                    for ((ig, ag), og) in ig.iter().zip(ag).zip(og) {
                        let (ib, _) = ig.as_chunks::<4>();
                        let (ab, _) = ag.as_chunks::<4>();
                        let (ob, _) = og.as_chunks_mut::<8>();
                        for ((i, a), o) in ib.iter().zip(ab).zip(ob) {
                            let x: __m128 = f32x4::from_slice(t, i).into();
                            let y: __m128 = f32x4::from_slice(t, a).into();
                            let re = am!(
                                x,
                                _mm_cmpord_ps(y, y),
                                dv,
                                cv,
                                lo,
                                one,
                                _mm_and_ps,
                                _mm_min_ps,
                                _mm_max_ps,
                                _mm_mul_ps,
                                _mm_add_ps
                            );
                            let (o0, o1) = o.split_at_mut(4);
                            f32x4::simd_from(t, _mm_unpacklo_ps(re, zero)).store_slice(o0);
                            f32x4::simd_from(t, _mm_unpackhi_ps(re, zero)).store_slice(o1);
                        }
                    }
                    16 * n
                }
            );
        };
    }
    am_c32_sse!(am_c32_sse2, Sse2);
    am_c32_sse!(am_c32_sse4_2, Sse4_2);

    /// The pairs `(re, 0)` of the eight values of `$re` into `$o` (16 floats): `vunpcklps` /
    /// `vunpckhps` with zero give the pairs of samples 0, 1, 4, 5 and 2, 3, 6, 7, whose
    /// 128-bit halves are stored where they belong (`vmovups` of the low halves,
    /// `vextractf128` to memory of the high ones). Two shuffles and four 128-bit stores per
    /// eight samples instead of the three shuffles (`vextracti128`, two `vpmovzxdq`) of the
    /// compiled scalar loop. `$k` is 4, the distance of the halves in floats, read once per
    /// call through `black_box` (see [`am_c32_avx2`]): with constant offsets LLVM merges the
    /// four stores into two 256-bit stores and rebuilds them with `vinsertf128` and
    /// `vperm2f128`, four shuffles on the one shuffle port of `alderlake`.
    macro_rules! pairs8 {
        ($t:expr, $re:expr, $o:expr, $k:expr) => {{
            let (re, zero, k) = ($re, _mm256_setzero_ps(), $k);
            let (a, b) = (_mm256_unpacklo_ps(re, zero), _mm256_unpackhi_ps(re, zero));
            let o: &mut [f32; 16] = $o;
            let store = |o: &mut [f32], v: __m128| {
                if let Some(o) = o.get_mut(..4) {
                    f32x4::simd_from($t, v).store_slice(o);
                }
            };
            store(&mut o[..], _mm256_castps256_ps128(a));
            store(
                o.get_mut(k..).unwrap_or_default(),
                _mm256_castps256_ps128(b),
            );
            store(
                o.get_mut(2 * k..).unwrap_or_default(),
                _mm256_extractf128_ps::<1>(a),
            );
            store(
                o.get_mut(3 * k..).unwrap_or_default(),
                _mm256_extractf128_ps::<1>(b),
            );
        }};
    }

    fearless_simd::kernel!(
        /// `C32` at AVX2 (O9, D3645): the operations of [`am!`] on eight samples, the pairs by
        /// [`pairs8!`], in groups of four vectors per iteration of the loop.
        pub(super) fn am_c32_avx2(
            t: Avx2,
            carrier: f32,
            depth: f32,
            input: &[f32],
            out: &mut [[f32; 2]],
        ) -> usize {
            let (dv, cv) = (_mm256_set1_ps(depth), _mm256_set1_ps(carrier));
            let (lo, one) = (_mm256_set1_ps(-1.0), _mm256_set1_ps(1.0));
            // The distance of the 128-bit halves of the pairs, 4 floats, as a value the
            // compiler cannot see (see [`pairs8!`]); at most 4, so that the stores need no
            // bounds checks in the loop.
            let k = core::hint::black_box(4usize).min(4);
            groups!(input, out, 8, 4, |i, o| {
                let x: __m256 = f32x8::from_slice(t, i).into();
                let re = am!(
                    x,
                    _mm256_cmp_ps::<_CMP_ORD_Q>(x, x),
                    dv,
                    cv,
                    lo,
                    one,
                    _mm256_and_ps,
                    _mm256_min_ps,
                    _mm256_max_ps,
                    _mm256_mul_ps,
                    _mm256_add_ps
                );
                pairs8!(t, re, o, k);
            })
        }
    );

    fearless_simd::kernel!(
        /// `C32` at AVX-512 (O9, D3645), sixteen samples per vector: the clamp in one
        /// `vrangeps` (imm 2: the smaller magnitude of `x` and 1 with the sign of `x`, which is
        /// `x` for `|x| <= 1` and `±1` beyond, the clamp of the scalar on every value that is
        /// not NaN), NaN masked by the zero mask of `cmpordps` on the product `depth x'`
        /// (`+0` there, as `depth · +0` of the scalar, so `1 + t` is 1 either way), the sum and
        /// the product with the carrier, and the pairs `(re, 0)` by two `vpermps` with the zero
        /// mask of the odd lanes (one shuffle per output vector, against the extraction and
        /// two `vpmovzxdq` per sixteen samples of the compiled scalar loop and its separate
        /// `maxps` and `minps`). Groups of two vectors per iteration of the loop.
        pub(super) fn am_c32_avx512(
            t: Avx512,
            carrier: f32,
            depth: f32,
            input: &[f32],
            out: &mut [[f32; 2]],
        ) -> usize {
            let (dv, cv, one) = (
                _mm512_set1_ps(depth),
                _mm512_set1_ps(carrier),
                _mm512_set1_ps(1.0),
            );
            let lo = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
            let hi = _mm512_setr_epi32(8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15);
            groups!(input, out, 16, 2, |i, o| {
                let x: __m512 = f32x16::from_slice(t, i).into();
                let keep = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
                let c = _mm512_range_ps::<2>(x, one);
                let re = _mm512_mul_ps(_mm512_add_ps(_mm512_maskz_mul_ps(keep, c, dv), one), cv);
                let (o0, o1) = o.split_at_mut(16);
                f32x16::simd_from(t, _mm512_maskz_permutexvar_ps(0x5555, lo, re)).store_slice(o0);
                f32x16::simd_from(t, _mm512_maskz_permutexvar_ps(0x5555, hi, re)).store_slice(o1);
            })
        }
    );

    fearless_simd::kernel!(
        pub(super) fn sse4_2(
            t: Sse4_2,
            c: i16,
            m: i16,
            input: &[i16],
            out: &mut [[i16; 2]],
        ) -> usize {
            let (cv, mv, zero) = (_mm_set1_epi16(c), _mm_set1_epi16(m), _mm_setzero_si128());
            blocks!(input, out, 8, |i, o| {
                let x = i16x8::from_slice(t, i).into();
                let r = _mm_mulhrs_epi16(_mm_mulhrs_epi16(x, mv), cv);
                let re = _mm_adds_epi16(r, cv);
                let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
                i16x8::simd_from(t, _mm_unpacklo_epi16(re, zero)).store_slice(o0);
                i16x8::simd_from(t, _mm_unpackhi_epi16(re, zero)).store_slice(o1);
            })
        }
    );

    fearless_simd::kernel!(
        /// [`sse4_2`] with `pmulhrsw` in SSE2 instructions ([`mulhrs_sse2!`], decision D3008).
        pub(super) fn sse2(t: Sse2, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
            let (cv, mv, zero) = (_mm_set1_epi16(c), _mm_set1_epi16(m), _mm_setzero_si128());
            blocks!(input, out, 8, |i, o| {
                let x = i16x8::from_slice(t, i).into();
                let r = mulhrs_sse2!(mulhrs_sse2!(x, mv), cv);
                let re = _mm_adds_epi16(r, cv);
                let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
                i16x8::simd_from(t, _mm_unpacklo_epi16(re, zero)).store_slice(o0);
                i16x8::simd_from(t, _mm_unpackhi_epi16(re, zero)).store_slice(o1);
            })
        }
    );

    fearless_simd::kernel!(
        pub(super) fn avx2(t: Avx2, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
            let (cv, mv) = (_mm256_set1_epi16(c), _mm256_set1_epi16(m));
            blocks!(input, out, 16, |i, o| {
                let x = i16x16::from_slice(t, i).into();
                let r = _mm256_mulhrs_epi16(_mm256_mulhrs_epi16(x, mv), cv);
                let re = _mm256_adds_epi16(r, cv);
                let (o0, o1) = o.as_flattened_mut().split_at_mut(16);
                let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(re));
                let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(re));
                i16x16::simd_from(t, lo).store_slice(o0);
                i16x16::simd_from(t, hi).store_slice(o1);
            })
        }
    );
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use core::arch::aarch64::{
        float32x4_t, float32x4x2_t, vaddq_f32, vandq_u32, vceqq_f32, vdupq_n_f32, vdupq_n_s16,
        vmaxq_f32, vminq_f32, vmulq_n_f32, vqaddq_s16, vqrdmulhq_s16, vreinterpretq_f32_u32,
        vreinterpretq_u32_f32, vst2q_f32, vzip1q_s16, vzip2q_s16,
    };
    use fearless_simd::prelude::*;
    use fearless_simd::{f32x4, i16x8};

    fearless_simd::kernel!(
        /// `C32` on whole blocks of four samples, two per iteration: `fcmeq` of `x` with itself
        /// (the mask of the scalar), `fmax` / `fmin` with -1 and 1 (they equal the clamp on
        /// every value that is not NaN, and the mask takes NaN to `+0` whatever they give), the
        /// `and`, then `depth x'`, `+ 1` and `carrier u` without fusion, and `st2` of the values
        /// with a zero vector writes the pairs `(re, 0)`. The operations and their order are the
        /// scalar's on every lane, so the bits are the same. Returns the number of samples
        /// done.
        pub(super) fn am_c32(
            t: Neon,
            carrier: f32,
            depth: f32,
            input: &[f32],
            out: &mut [[f32; 2]],
        ) -> usize {
            let (lo, hi, zero) = (vdupq_n_f32(-1.0), vdupq_n_f32(1.0), vdupq_n_f32(0.0));
            let am = |x: float32x4_t| {
                let keep = vceqq_f32(x, x);
                let c = vminq_f32(vmaxq_f32(x, lo), hi);
                let c = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(c), keep));
                vmulq_n_f32(vaddq_f32(vmulq_n_f32(c, depth), hi), carrier)
            };
            let step = |i: &[f32; 4], o: &mut [[f32; 2]; 4]| {
                let re = am(f32x4::from_slice(t, i).into());
                // SAFETY: `o` is exactly 4 pairs (8 floats), which `vst2q_f32` writes.
                unsafe { vst2q_f32(o.as_flattened_mut().as_mut_ptr(), float32x4x2_t(re, zero)) };
            };
            let n = input.len().min(out.len()) / 4 * 4;
            let (ib, _) = input.split_at(n);
            let (ob, _) = out.split_at_mut(n);
            let (ib, _) = ib.as_chunks::<4>();
            let (ob, _) = ob.as_chunks_mut::<4>();
            let (i2, ir) = ib.as_chunks::<2>();
            let (o2, or) = ob.as_chunks_mut::<2>();
            for ([i0, i1], [o0, o1]) in i2.iter().zip(o2) {
                step(i0, o0);
                step(i1, o1);
            }
            for (i, o) in ir.iter().zip(or) {
                step(i, o);
            }
            n
        }
    );

    fearless_simd::kernel!(
        pub(super) fn am(t: Neon, c: i16, m: i16, input: &[i16], out: &mut [[i16; 2]]) -> usize {
            let (cv, mv, zero) = (vdupq_n_s16(c), vdupq_n_s16(m), vdupq_n_s16(0));
            blocks!(input, out, 8, |i, o| {
                let x = i16x8::from_slice(t, i).into();
                let r = vqrdmulhq_s16(vqrdmulhq_s16(x, mv), cv);
                let re = vqaddq_s16(r, cv);
                let (o0, o1) = o.as_flattened_mut().split_at_mut(8);
                i16x8::simd_from(t, vzip1q_s16(re, zero)).store_slice(o0);
                i16x8::simd_from(t, vzip2q_s16(re, zero)).store_slice(o1);
            })
        }
    );
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use core::arch::wasm32::{
        f32x4_add, f32x4_eq, f32x4_mul, f32x4_pmax, f32x4_pmin, f32x4_splat, i16x8_add_sat,
        i16x8_q15mulr_sat, i16x8_splat, i32x4_shuffle, u32x4_extend_high_u16x8,
        u32x4_extend_low_u16x8, v128, v128_and,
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
        pub(super) fn am_c32(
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
        pub(super) fn am(
            t: WasmSimd128,
            c: i16,
            m: i16,
            input: &[i16],
            out: &mut [[i16; 2]],
        ) -> usize {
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
}
