# am_mod

## Contract

- `AmMod<T>::am_mod(carrier, depth, input, output)`: stateless, `out[n] = (c (1 + m x[n]), 0)`.
- `C32` (input `f32`): bit-exact. `x' = clamp(x, -1, 1)` with NaN giving 0 (so `+-inf` give `+-1`), `t = depth x'`, `u = 1 + t`, `re = carrier u` in `f32` in that order without FMA, `im = +0`.
- `CQ15` (input `Q15`): bit-exact. `c_q = round(carrier 32768)`, `m_q = round(depth 32768)`, each limited to 32767; `t = round_shift(m_q x, 15)`, `u = 32768 + t`, `re = sat16(round_shift(c_q u, 15))` in `i64`, `im = 0`; `re` lies in `[0, 32767]`.

## Decisions

- **K-am_mod-1 Parameters first, gains rounded half up.** `carrier` and `depth` must lie in `0 ..= 1` (`-0` included), else `InvalidParameter`, checked before the lengths; `round` is `floor(v 32768 + 0.5)` in `f64`. The order of `oscillate` and the `f32` to `Q15` conversion of the numeric conventions.
- **K-am_mod-2 The scalar `CQ15` computes in `i32`.** `min(c_q + round_shift(c_q t, 15), 32767)` and the gains by the truncating conversion of `v 32768 + 0.5`: the bits of the `i64` formula (`c_q 32768` is a multiple of `2^15`, the sum is never negative), with two products of 16-bit values that vectorise and map to the rounding high multiplications of the SIMD levels.
- **K-am_mod-3 The scalar `C32` masks NaN without a branch.** The clamped value is masked with the bits of `x == x`: with a branch LLVM left the loop scalar.
- **K-am_mod-4 `CQ15` SIMD: two rounding high multiplications and a saturating add.** `pmulhrsw`, `sqrdmulh` and `i16x8.q15mulr_sat_s` are exactly `round_shift(a b, 15)` because the gains are at most 32767, and the sum lies in `[0, 65532]`, so the saturating 16-bit addition is `sat16`; then the zero extension to `(re, 0)`; paths at SSE2, SSE4.2, AVX2 (also run at AVX-512), NEON and SIMD128. SSE2 forms `pmulhrsw` from SSE2 instructions with the same bits.
- **K-am_mod-5 `C32` at `neon`: `fcmeq` for the NaN mask**, `fmax`/`fmin` with -1 and 1 instead of the compare-and-select pairs LLVM makes of the scalar's clamp, `st2` with a zero vector.
- **K-am_mod-6 The `neon` path stays with its small gain** over the compiled scalar, which vectorises to nearly the same code; accepted by the maintainer (R035).
- **K-am_mod-7 `C32` at `simd128` in the loop of `groups2`:** blocks of four vectors whose addresses fold into the offsets of the loads and stores; Cranelift folds a constant offset but not an `i32.add`.
- **K-am_mod-8 `C32` at `sse2`, `sse4.2`, `avx2` and `avx512` has paths of its own**, bit-exact with the scalar, with fewer shuffles or copies than the scalar loop compiled at the level: at SSE2 and SSE4.2 the NaN mask from a second load of the input (no copy for the two-operand `cmpordps`); at AVX2 four 128-bit stores whose distance is read through `black_box`, so LLVM does not merge them into 256-bit stores with lane-crossing shuffles (R036); at AVX-512 the clamp in one `vrangeps`, the NaN mask as the zero mask of the product `depth x'`.

## Forms tried

- Scalar `C32`, the `fmaxnm` clamp at `neon` (local `llvm-mca`): no gain on both cores.
- `C32` at `sse4.2`, `pmovzxdq` for the low pairs (CI run 49150578264): LLVM rewrites it into `unpcklps` and a copy.
- `C32` at `avx2` (CI run 49150578264): the input permuted by `vpermpd`, `vpermps` with `vblendps`, the output layout from `vpmovzxdq` loads: slower than the form taken.
