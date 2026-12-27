# `mul`

`mul` (`C32`, `CQ15`) and `mul_real` (`f32`, `Q15`), element-wise products of two streams of equal length.

## Contract

- `C32`: the float32 model `re = ar br - ai bi`, `im = ar bi + ai br`, the four products first, then the difference and the sum, no FMA; where both terms of the imaginary sum are NaN the result is the NaN of `ar bi`. The scalar and the `Reference` give its bits; a tolerance kernel (K-mul-4).
- `CQ15`: `re = sat16(round_shift(ar br - ai bi, 15))`, `im = sat16(round_shift(ar bi + ai br, 15))` on the exact sums, one rounding per component (`(-1)(-1) = 32767`); bit-exact.
- `mul_real`: `a b` (`f32`) and `sat16(round_shift(a b, 15))` (`Q15`); bit-exact.

## Decisions

- **K-mul-1 The `Reference` computes in `f32` in the written order.** The products are rounded to `f32` before the difference or sum, as the float32 model of the contract; the NaN of the imaginary sum is the one the additions of x86 and Arm return for their first source, so that the scalar in groups gives the bits of the `Reference`.
- **K-mul-2 The scalar `C32` in groups of eight samples.** The four products of every sample before its two sums, the last samples padded to a group: in a plain loop LLVM swapped the operands of the imaginary sum at `avx512` and gave the NaN of the second term. At `avx512` the loop vectorizer takes the loop over the groups with a gather and a scatter per member of a group (`mul_scalar` 2.55 / 0.54 cycles per sample on `sapphirerapids` / `znver4`, #400), where with the loop vectorizer off the SLP trees of the groups gave about 0.51 on both (the hot loop, the patched `llvm-mca`); no plain form found yet that keeps the groups from the loop vectorizer and costs nothing elsewhere (Forms tried). The groups stay, as the forms without gathers break K-mul-1 or lose at `avx2`; the search for a form without them is #404.
- **K-mul-3 The exact `CQ15` sums in `i32`.** `ar bi + ai br` reaches `2^31`, so the imaginary part is computed negated, `-(((-ar) bi - ai br + 2^14 - 1) >> 15)`: the bits of the `i64` form, in 32-bit lanes that vectorise on every target.
- **K-mul-4 The SIMD `C32` fuses one product of each part.** AVX2, AVX-512 and NEON fuse, so that the comparison is like with like (R006); the samples after the last whole step go through one zero-padded step, so that the bits of a sample do not depend on its position in the call. SSE2, SSE4.2 and SIMD128 do not fuse and give the bits of the scalar.
- **K-mul-5 The SIMD `C32` forms per level.** SSE4.2, AVX2 and AVX-512 multiply the interleaved pairs, AVX-512 in 256-bit vectors, faster than the scalar on both models where the split `zmm` form was not; NEON loads the operands deinterleaved; SSE2 and SIMD128 run the split form of the generic code.
- **K-mul-6 `mul` at `sse2` keeps the split form.** The shuffles of the interleaved form bind port 5 of `skylake`.
- **K-mul-7 The SIMD `CQ15` paths.** x86 and SIMD128 take `pmaddwd` (`i32x4.dot_i16x8_s`) of the `(I, Q)` pairs, exact except for the one imaginary sum of four -32768, which a compare fixes; SSE2 swaps the halves of the pairs with `pshuflw` / `pshufhw` instead of `pshufb`. The kernels of SSE4.2, AVX2 and NEON stay out of line: inlined, LLVM loaded three constants again in every group.
- **K-mul-8 The SIMD `mul_real`.** `Q15` takes the rounding high multiplication of the level with the lane of `-32768 * -32768` corrected; SSE2 computes `q15_mul` in six SSE2 instructions with saturating additions, so that lane needs no correction.

## Forms tried

- `C32` at `avx512`: the split `zmm` form (in-lane shuffles, fused products on 512 bits) and the interleaved `vfmaddsub` form on 512 bits, each slower on one model (CI run 46050916654).
- `C32` at `avx2`: each product written next to its shuffle; LLVM then reuses the register of `b` for its swap, slower on `znver3`.
- `CQ15` at `neon`: the loop of the token inlined into the entry, faster on `cortex-a72` and slower on `cortex-a76`.
- Scalar `C32` as a lane loop over single samples: gives up the order of the NaN of the imaginary sum (K-mul-2).
- Scalar `C32` in two runs of 64 lanes (CI run 49930177098): vectorises at every level, but much slower at `avx2` and the NaN of the second term at `avx512`.
- For #400 (the hot loop of the vector code, the patched `llvm-mca`, cycles per sample): scalar `C32` in eight runs of 32 lanes, no gather at `avx512` and 0.75 on `znver4` and `sapphirerapids`, but the NaN of the second term there and 1.00 / 1.13 at `avx2` on `znver3` / `alderlake` against 0.51 / 0.53; groups of 64 samples, 0.91 / 0.75 at `avx512` and 1.19 at `avx2` on `znver3`; the loop over the groups with one exit per slice, which the loop vectorizer does not take, 0.98 on `znver4` (the bookkeeping of the exits); the store of a group through `copy_from_slice`, the same code as before.
- Scalar `C32` in groups of 16 samples with planar arrays (CI run 50021949250): a trade with losses beyond R031, rejected by the maintainer.
- Scalar `C32` in groups of four samples for AVX-512 only, and `mul_real` `Q15` with `vpmulhrsw` in an x86 module of the scalar: removed for one portable form (R029).
