# `mag`

## Contract

- `C32`: a tolerance kernel; `sqrtf(re * re + im * im)` without FMA, the correctly rounded root (`sdrk_core::num::sqrt_f32`, the value of `libm::sqrtf`); components above about `1.8e19` overflow the square to `+inf`, NaN gives NaN. Every SIMD level gives the bits of the scalar: IEEE `sqrt` is correctly rounded on every level.
- `CQ15`: bit-exact; `s = re^2 + im^2` of the raw values (at most `2^31`), `r = isqrt(s)`, `y = r + (s - r^2 > r ? 1 : 0)` (the root rounded to the nearest integer; a tie is impossible for integers), output `sat16(y)`; the full-scale corners saturate. `y` is the smallest `y` with `y (y + 1) >= s`.

## Decisions

| # | Decision |
| --- | --- |
| K-mag-1 | **The `CQ15` reference rounds by bisection on `y (y + 1) >= s`** instead of calling `isqrt_u64`: the reference should not share code with the scalar it checks; both formulations are equal for integers. |
| K-mag-2 | **The scalar `CQ15` root comes from the single-precision root of `s`**, rounded to an integer by the addition of `2^23`, within one of the result, then one step up where `y (y + 1) < s` or down where `(y - 1) y >= s`; a part of -32768 is limited to -32767 first (it saturates either way). In `i32` without calls, so the loop vectorises; the same bits as `isqrt_u64`. |
| K-mag-3 | **The SIMD `CQ15` root**: an estimate within one of `y` from the vector square root of `s`, corrected by compare masks, `s` from `smull`/`smlal` on NEON. x86 and wasm32 limit the input to -32767 and the estimate to 32768 and take the maximum with 0 after the narrowing (the only negative result is the -1 of `s = 0`); the generic code limits the sum to `2^30` as an unsigned minimum. One step each way is exact because the estimate is within 0.01 of the root plus one half. Proven by the sweep over all `2^32` raw pairs. |
| K-mag-4 | **`CQ15` at `neon`: the root from `frsqrte` and two `frsqrts` steps**, `s e - 1/4` in one `fmla`, rounded by the addition of `2^23`, then one comparison `s > y (y + 1)`: the vector `fsqrt` bounds the loop on `cortex-a72`, and the estimate and the steps run on the free pipes. The estimate is within 0.02 of `sqrt(s)`, so the rounded value is `y` or `y - 1`, never above; `frsqrte` and `frsqrts` are defined bit for bit by the architecture. |
| K-mag-5 | **`CQ15` at `simd128`: the root rounded by the addition of `2^23` and limited as an integer** (`i32x4.min_s`) instead of `trunc_sat` and `f32x4.min`, which Cranelift lowers to six and seven instructions for NaN and overflow that cannot occur here. |
| K-mag-6 | **`C32` has no level-specific path**: the loop of `mag_sq` with a vector `sqrt` on every level; at `avx512` and `neon` the correctly rounded vector square root is the bound, accepted by the maintainer. |
| K-mag-7 | **The scalar `C32` takes two runs of 16 pairs** (`block::map_pairs`, 64 samples per block): the form weighed across the proxy and the vector code of `avx2`, `neon` and `simd128` (R031). |

## Forms tried

- `C32` at `avx512` and `neon`: a correctly rounded Newton form instead of the vector square root gains only on `sapphirerapids` and `cortex-a72`.
- Scalar `C32` in runs of 16 samples (CI run 48040511172): slower on the proxy.
- Scalar `C32` in one pair per step in runs of 64: slower on `cortex-a76` than the two runs of 16 pairs.
