# `dot_complex`

## Contract

- `DotComplex<T>::dot_complex(x, w)` returns `sum x[i] w[i]` with complex weights, the product not conjugated; only `C32`. The lengths must be equal (`LengthMismatch { expected: x.len(), got: w.len() }`), empty slices give `+0`. Bit-exact: every backend and level gives the bits of the scalar; a NaN result is NaN, its sign and payload are not part of the contract.
- The order, in `f32` without FMA: eight partial sums per component (`DOT_COMPLEX_PARTIALS`), each from `+0.0`; for `i` ascending the product `p = (x.re w.re - x.im w.im, x.re w.im + x.im w.re)` (both products before the difference or sum) is added to partial sum `k = i mod 8`; then per component `s[k] = acc[k] + acc[k + 4]` (`k` 0 to 3), `t[k] = s[k] + s[k + 2]` (`k` 0 and 1), the result `t[0] + t[1]`. The `Reference` follows the same order step by step.

## Decisions

- **K-dot_complex-1 A kernel of its own.** `dot` multiplies by real taps and its `C32` SIMD paths reorder and fuse, so it can give neither the sum of `equalize` nor its bit-exact class. No conjugated variant until a user needs one.
- **K-dot_complex-2 Eight partial sums.** One order for every backend and level: eight lanes of both components fill two 256-bit vectors or four 128-bit vectors; fewer would leave AVX2 a single chain of additions, more would add to the tree, the zero padding of short filters and the register pressure of the scalar on a Cortex-M4F. The SIMD paths pad the last block with zeros, an exact `+0` product that changes no partial sum.
- **K-dot_complex-3 No `CQ15`.** Out of the scope of `equalize`; the trait is generic over the sample type, so one can be added without an API change.
- **K-dot_complex-4 The scalar takes a single block in two passes.** For the blocks after the last group of K-dot_complex-6: the samples 0 to 3 of a block into the partial sums 0 to 3, then the samples 4 to 7, the same products in the same order: in one pass the sixteen sums and the 32 values of a block spilled the floating-point registers of AArch64.
- **K-dot_complex-5 The SIMD paths.** The eight partial sums are vector lanes, the products in the order of the contract without FMA, the final tree in scalar code. AVX2 one path, also run at AVX-512: the partial sums stay interleaved in two vectors, `addsub` combines the products, and the imaginary parts of `x` come from a load one float later, which folds into its duplication; this needs one shuffle per vector and relieves the shuffle ports of Intel, and on Zen it is slower than the deinterleaving form, an accepted trade. NEON takes groups of four blocks, the first halves before the second, and loads samples and weights with `vld2q_f32`, which replaces the permutes that shared the floating-point pipes of `cortex-a72` with the products.
- **K-dot_complex-6 The scalar takes groups of four blocks.** One loop over the eight partial sums, each adding its products of the four blocks in ascending order: the order of the contract, and a loop over independent lanes that the loop vectorizer takes, where a loop over the samples of one block leaves only trees of straight-line code. At `simd128` the scalar is slower than in the two passes of K-dot_complex-4, because the loads of four blocks need address arithmetic of their own; the maintainer accepted that for the gains at the other levels.

## Forms tried

- Scalar with the components of four samples apart before the products (CI run 50021949250): no change.
- Scalar, other groupings of the blocks, simulated cycles per sample (this and the next entries measured locally) at `neon` (`cortex-a72` / `cortex-a76`, four blocks: 2.94 / 1.74): two blocks 4.27 / 4.96 and three 6.69 / 4.89, four blocks with the halves apart 6.62 / 4.93, one loop per component 6.12 / 4.64, all unrolled before the loop vectorizer; the products of 64 samples in a buffer first 4.66 / 4.18. Eight blocks 3.06 / 1.89, and at `simd128` (`znver3` / `alderlake`) 2.02 / 1.65 against 1.41 / 1.38.
- AVX2 path with the components deinterleaved by `shuffle_ps`: at `avx512` 0.46 / 0.58 (`znver4` / `sapphirerapids`), on `sapphirerapids` slower than the scalar (0.51).
- AVX2 path with `addsub` and both duplicates from one load of `x`: at `avx512` 0.53 / 0.78 (`znver4` / `sapphirerapids`).
- AVX-512 path, one interleaved block per 512-bit vector, the sign by `fmaddsub` with one or a masked subtraction: at `avx512` 0.77 / 0.51 (`znver4` / `sapphirerapids`), on `znver4` far slower than the 256-bit forms.
