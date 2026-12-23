# `dot_complex`

## Contract

- `DotComplex<T>::dot_complex(x, w)` returns `sum x[i] w[i]` with complex weights, the product not conjugated; only `C32`. The lengths must be equal (`LengthMismatch { expected: x.len(), got: w.len() }`), empty slices give `+0`. Bit-exact: every backend and level gives the bits of the scalar; a NaN result is NaN, its sign and payload are not part of the contract.
- The order, in `f32` without FMA: eight partial sums per component (`DOT_COMPLEX_PARTIALS`), each from `+0.0`; for `i` ascending the product `p = (x.re w.re - x.im w.im, x.re w.im + x.im w.re)` (both products before the difference or sum) is added to partial sum `k = i mod 8`; then per component `s[k] = acc[k] + acc[k + 4]` (`k` 0 to 3), `t[k] = s[k] + s[k + 2]` (`k` 0 and 1), the result `t[0] + t[1]`. The `Reference` follows the same order step by step.

## Decisions

- **K-dot_complex-1 A kernel of its own.** `dot` multiplies by real taps and its `C32` SIMD paths reorder and fuse, so it can give neither the sum of `equalize` nor its bit-exact class. No conjugated variant until a user needs one.
- **K-dot_complex-2 Eight partial sums.** One order for every backend and level: eight lanes fill one 256-bit vector per component or two 128-bit vectors; fewer would leave the lanes of AVX2 half empty, more would add to the tree, the zero padding of short filters and the register pressure of the scalar on a Cortex-M4F. The SIMD paths pad the last block with zeros, an exact `+0` product that changes no partial sum.
- **K-dot_complex-3 No `CQ15`.** Out of the scope of `equalize`; the trait is generic over the sample type, so one can be added without an API change.
- **K-dot_complex-4 The scalar takes a block in two passes.** The samples 0 to 3 of a block into the partial sums 0 to 3, then the samples 4 to 7, the same products in the same order: in one pass the sixteen sums and the 32 values of a block spilled the floating-point registers of AArch64.
- **K-dot_complex-5 The SIMD paths.** The eight partial sums are vector lanes, the products in the order of the contract without FMA, the final tree in scalar code. AVX2 one path, also run at AVX-512; NEON loads samples and weights with `vld2q_f32`, which replaces the permutes that shared the floating-point pipes of `cortex-a72` with the products.

## Forms tried

- Scalar with the components of four samples apart before the products (CI run 50021949250): no change.
