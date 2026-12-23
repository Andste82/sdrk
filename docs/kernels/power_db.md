# `power_db`

## Contract

- A tolerance kernel for `f32` and `Q15`: `10 * log10f(max(p, 1e-20)) + offset` in f32 with the bits of `libm::log10f` on the floored power; negative, zero and NaN input count as `1e-20` (so -200 dB plus the offset), and the kernel never panics. Every SIMD level gives the bits of the scalar.

## Decisions

| # | Decision |
| --- | --- |
| K-power_db-1 | **Validation and the `Q15` input**: the same length check as the other same-rate kernels (`LengthMismatch { expected: input.len(), got }`); the `Q15` power converts `raw / 32768` exactly in f32, and the floor is the f32 constant `1e-20`. |
| K-power_db-2 | **The SIMD paths port `libm::log10f` step by step without FMA**, bit-exact with the scalar: VOLK's polynomial `log2` is cheaper but less accurate, and matching it would give accuracy away (R025). |
| K-power_db-3 | **The scalar evaluates the steps of `libm::log10f` without its special cases**, which cannot occur after the floor (subnormal, zero, negative, NaN): the loop vectorises without branches, one form on every target (R029); the bits are those of `libm::log10f`. |
| K-power_db-4 | **The SIMD loop forms per level.** The steps form one chain longer than the out-of-order window, so each level has the form that cuts it best in simulated cycles: blocks of four vectors in three passes over stack buffers (`f32` at `sse2`, `avx2` and `simd128`, `Q15` at `sse2`, `sse4.2` and `avx2`), a software pipeline of two stages in registers (`f32` at `sse4.2`, both types at `avx512` and `neon`), one pass elsewhere. Every level takes `k` as one arithmetic shift and the divisor as `m + 1`, and carries `+inf` in `k`. On wasm32 the floor is `f32x4.pmax` and the infinity is added under a mask instead of two selects, which are `vpblendvb` in Cranelift's code. |

## Forms tried

- A pipeline of three stages at `sse4.2`: faster in simulated cycles, but one more register move per vector.
- A division by `frecpe` and Newton steps on NEON: slower on both models.
- Three passes for `f32` on NEON: slower on `cortex-a76`.
