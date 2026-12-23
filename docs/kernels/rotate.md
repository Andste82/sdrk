# `rotate`

## Contract

- `Rotate<T>::rotate(&mut Nco, input, output)` multiplies by `exp(j 2 pi phase_n / 2^32)`, the phase model of `Nco`; `C32` and `CQ15` are tolerance kernels against the `f64` golden. The tables: `COS_F32[k] = cos(2 pi k / 4096)` as `f32` and `COS_Q15[k]` the same `f64` value rounded by the Q15 rule, `k = 0..=4096`; the sine is the cosine at `phase - 2^30`.
- Scalar `C32`: the oscillator of `oscillate` `C32` at `phase_n` (`c`, `s`), then `(re c - im s, re s + im c)` in `f32` without FMA.
- Scalar `CQ15`: `f15 = (phase >> 5) & 0x7FFF`, `c = sat16(a + round_shift((b - a) * f15, 15))`, then `cq15_mul`.
- `Reference`: `theta = 2 pi phase / 2^32` in `f64`, `libm::cos` / `sin`, the `f64` complex product, rounded once.
- Rotation by zero: `COS_Q15[0] = 32767`, so `CQ15` is the identity only for `|x| <= 16384` and within one LSB above; in `C32` the sine of angle 0 is the table entry of `3 pi / 2` (about -1.8e-16), so an input with `re = 0` and `im != 0` receives a residue of about 1e-16.
- A rotated `CQ15` sample whose magnitude exceeds 1 saturates one component.

## Decisions

- **K-rotate-1 The normative table wins over the identity.** The specification fixes `COS_Q15[0] = 32767` and `COS_F32[3072] = cos(3 pi / 2) as f32`, which conflicts with an exact identity for large or zero-real inputs; the identity tests keep inside the bounds of the contract and one test pins the one-LSB bound.
- **K-rotate-2 The scalar `CQ15` in `i32`.** The interpolation lies between `a` and `b`, so the saturation never acts, and `|x| |(c, s)| < 1.52e9` fits: the same values as the `i64` formula, which vectorise.
- **K-rotate-3 The SIMD `C32` block oscillator.** The anchor of each block is computed in `f64` (a polynomial, no `libm`) and rounded once, each vector the anchor times a table power times a power of `E = e^{j 2 pi h inc / 2^32}`: at most two complex products per vector and no chain from vector to vector, which made the loop latency-bound on `znver3`; AArch64 keeps the chain of steps `E v`, faster on `cortex-a76`. An output is a function of `(phase_n, inc)` and the input, so it does not depend on the split into calls; the in-lane deinterleave of AVX2 and AVX-512 (`x86::mix::InLane`) and the `ld2` / `st2` of NEON are bit-identical with the portable split.
- **K-rotate-4 The SIMD `CQ15` paths, bit-exact.** The table lookup and the integer interpolation of the scalar, the complex product by the multiply-add of the `(I, Q)` pairs with `(c, !s)` (`!s` because `s` can be -32768) and `(s, c)`. At SSE2, SSE4.2 and AVX2 the entry offsets reach the general registers through one vector store and scalar loads, as `movd` / `pextrd` were the bound on Zen; AVX-512 keeps the 64-bit gathers (Forms tried).
- **K-rotate-5 The scalar `CQ15` keeps the table lookups in the loop.** The form with the lookups of a run apart lost (Forms tried).
- **K-rotate-6 `rotate` gets no further accuracy work** (`C32`, `CQ15`) below the optimum, an exception to R025 decided by the maintainer ([method.md](../method.md#accuracy)). Table values tuned for the linear interpolation would change the bits of `rotate`, `fm_mod`, `ddc`, `duc` and the chains for no gain.

## Forms tried

- Scalar `CQ15`: a branch-free clamp at `sse2`, slower.
- Scalar `CQ15` with the table lookups of a run of 16 lanes first, then the arithmetic in a loop of its own (CI run 50011932517): vectorises, gaining at `neon`, `sse4.2` and `avx512`, losing at `sse2`, `avx2` and `simd128`: a trade beyond R031, rejected by the maintainer.
- SIMD `C32` with per-lane table loads and linear interpolation: more instructions than the polynomials.
- SIMD `CQ15` at AVX-512 without gathers: slower on `znver4`, faster on `sapphirerapids`.
