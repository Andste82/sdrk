# `mul`

`mul` (`C32`, `CQ15`) and `mul_real` (`f32`, `Q15`), element-wise products of two streams of equal length.

## Contract

- `C32`: the float32 model `re = ar br - ai bi`, `im = ar bi + ai br`, the four products first, then the difference and the sum, no FMA; where both terms of the imaginary sum are NaN the result is the NaN of `ar bi`. The scalar and the `Reference` give its bits; a tolerance kernel (K-mul-4).
- `CQ15`: `re = sat16(round_shift(ar br - ai bi, 15))`, `im = sat16(round_shift(ar bi + ai br, 15))` on the exact sums, one rounding per component (`(-1)(-1) = 32767`); bit-exact.
- `mul_real`: `a b` (`f32`) and `sat16(round_shift(a b, 15))` (`Q15`); bit-exact.

## Decisions

- **K-mul-1 The `Reference` computes in `f32` in the written order.** The products are rounded to `f32` before the difference or sum, as the float32 model of the contract; the `f64` value rounded once would disagree with it. The NaN rule of the imaginary sum (`sum_in_order`) is the NaN that the additions of x86 and Arm return for their first source, so that a scalar in groups gives the bits of the `Reference`.
- **K-mul-2 The scalar `C32` in groups of eight samples.** The four products of every sample before its two sums, the last samples padded to a group, one form on every target. In a plain loop LLVM swapped the operands of the imaginary sum at `avx512` and gave the NaN of the second term; groups of four vectorised badly. The groups leave the loop scalar at `neon` (SLP trees only, slower than without the vectorizers) and at `simd128`; the forms that vectorise there lose the NaN rule or were rejected (Forms tried), so this state is accepted.
- **K-mul-3 The exact `CQ15` sums in `i32`.** `ar br - ai bi + 2^14` fits `i32`; `ar bi + ai br` reaches `2^31`, so the imaginary part is computed negated, `-(((-ar) bi - ai br + 2^14 - 1) >> 15)`, the bits of the `i64` form. Products of 16-bit values in 32-bit lanes vectorise on every target; `mul_real` `Q15` is in `i32` too. The scalar takes steps of eight samples in runs of 32 lanes, which the loop vectorizer takes.
- **K-mul-4 The SIMD `C32` fuses one product of each part.** AVX2, AVX-512 and NEON compute `re = fms(ar, br, ai bi)`, `im = fma(ar, bi, ai br)` on x86-64 (the complex product of `rotate`) and `re = fnma(ai, bi, ar br)` (`fmls`) on NEON, so that the comparison with the fused libraries is like with like (R006). The samples after the last whole step go through one zero-padded step, so the bits of a sample do not depend on its position in the call. SSE2, SSE4.2 and SIMD128 do not fuse and give the bits of the scalar.
- **K-mul-5 The SIMD `C32` forms per level.** SSE4.2 and AVX2 multiply the interleaved pairs `(ar, ar) (br, bi)` and `(ai, ai) (bi, br)` (`movsldup`, `movshdup`, a swap of `b`), then `addsubps` (SSE4.2) or `vfmaddsub` of the first with the rounded second (AVX2); AVX-512 runs the AVX2 form in 256-bit vectors, faster than the scalar on both models where the split `zmm` form was not; NEON loads the operands deinterleaved (`ld2`, `st2`). SSE4.2, AVX2, AVX-512 and NEON run the whole steps in unrolled groups of eight; SSE2 and SIMD128 run the split form of the generic code, SIMD128 with four steps per iteration in the loop of `util::groups3`, whose offsets fold into the loads and stores.
- **K-mul-6 `mul` at `sse2` keeps the split form.** The shuffles of the interleaved format on port 5 of `skylake` bound it, and the SSE2 form of the SSE4.2 path is slower.
- **K-mul-7 The SIMD `CQ15` paths.** x86 (SSE2, SSE4.2, AVX2; AVX-512 runs the AVX2 path) and SIMD128: `pmaddwd` (`i32x4.dot_i16x8_s`) of the `(I, Q)` pairs with `(br, !bi)` plus `ai` is the exact real part, with `(bi, br)` the imaginary part, which wraps only when all four values are -32768 and is fixed by a compare after the sum; then the rounding term, the shift by 15 and the saturating pack. SSE2 swaps the halves of the pairs with `pshuflw` / `pshufhw` instead of `pshufb`; SIMD128 takes eight samples per step. NEON: `ld2`, `smull` / `smlsl`, `sqadd`, `sqrshrn`, `st2`. The dispatched function does the whole call; the `CQ15` kernels of SSE4.2, AVX2 and NEON stay out of line (inlined, LLVM loaded three constants again in every group), and the AVX2 one takes its pair-swapping `vpshufb` control through `black_box` (with the constant visible the build with run-time detection lowered it to `vpshuflw` and `vpshufhw`).
- **K-mul-8 The SIMD `mul_real`.** `f32`: one multiplication per float in the whole-call loop of `add` (K-add-2). `Q15`: the rounding high multiplication (`pmulhrsw`, `sqrdmulh`, `i16x8.q15mulr_sat_s`) with the lane of `-32768 * -32768` corrected; SSE2 computes `q15_mul` in six SSE2 instructions with saturating additions, so that lane needs no correction. The entries and dispatched functions are `#[inline]` (not on wasm32).

## Forms tried

- `C32` at `avx512`: the split `zmm` form (in-lane shuffles, fused products on 512 bits) and the interleaved `vfmaddsub` form on 512 bits, each slower on one model (CI run 46050916654).
- `C32` at `avx2`: each product written next to its shuffle; LLVM then reuses the register of `b` for its swap, slower on `znver3`.
- `CQ15` at `neon`: the loop of the token inlined into the entry, faster on `cortex-a72` and slower on `cortex-a76`.
- Scalar `C32` in two runs of 64 lanes (CI run 49930177098): vectorises at every level, but much slower at `avx2` and the NaN of the second term at `avx512`.
- Scalar `C32` in groups of 16 samples with planar arrays (CI run 50021949250): a trade with losses beyond R031, rejected by the maintainer.
- Scalar `C32` in groups of four samples for AVX-512 only, and `mul_real` `Q15` with `vpmulhrsw` in an x86 module of the scalar: removed for one portable form (R029).
