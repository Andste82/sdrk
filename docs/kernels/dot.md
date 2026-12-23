# `dot`

`dot` (`C32`, `CQ15`, real taps) and `dot_real` (`f32`, `Q15`).

## Contract

- `Dot<T>::dot(x, taps)` (`taps: &[T::Real]`) and `DotReal<T>::dot_real(x, taps)` return `sum x[i] * taps[i]` over ascending `i`; the lengths must be equal (`LengthMismatch { expected: x.len(), got: taps.len() }`), and empty slices give zero.
- `f32` and `C32`: the scalar accumulates in `f32` per component, ascending, without FMA (the rule of `fir`); a tolerance kernel. `Q15` and `CQ15`: the Q30 products accumulate in `Acc64`, with one `round_shift(.., 15)` and saturation at the end, so a sum whose partial sums leave the Q15 range but whose total does not is exact; bit-exact. The `Reference` sums in `f64` (`f32`) and `i64` (`Q15`).

## Decisions

- **K-dot-1 The scalar `f32` sum stays one chain in the order of the contract.** The order is the contract's; `dot_real` forms the products of a block of 32 samples first and then adds them in order, the same roundings with fewer instructions.
- **K-dot-2 The exact integer sums of the scalar.** The products are widened to `i64` and summed with `wrapping_add` in runs of `2^31` samples, whose sums stay below `2^61`, and the runs with the saturation of `Acc64`: the bits of the sample-by-sample `Acc64` sum. A checked `i64` addition is miscompiled for `thumbv7em` when LLVM fuses it into `smlalbb`. A run is summed in four independent `i64` sums, as integer sums are exact in any order: `dot_real` `Q15` in four runs of 256 lanes, one step taking sample `i` of every run, so that the loop over the lanes is a loop of consecutive samples that the loop vectorizer takes, combined as `(a0 + a2) + (a1 + a3)`; `dot` `CQ15` in blocks of two samples (K-dot-3).
- **K-dot-3 `dot` `CQ15` keeps the blocks of two samples.** One `i64` sum per component and sample of a block; its runs of lanes and one plain loop lost (Forms tried).
- **K-dot-4 The SIMD `C32` and `f32` sums.** Eight vector accumulators on every level, fused where the level has FMA: within the tolerance of the contract and closer to the optimum than the single chain.
- **K-dot-5 The SIMD `CQ15` and `Q15` sums, bit-exact.** Each sample is split into its signed high and unsigned low byte, so that the multiply-add of adjacent pairs (`pmaddwd`, `i32x4.dot_i16x8_s`) gives exact 32-bit sums, flushed to `i64` every 64 vectors, on every x86 level and SIMD128 (at AVX-512 `dot` only; `dot_real` runs the AVX2 path there). NEON multiplies with `smull` and adds pairwise into 64-bit sums with `sadalp`, which fills both vector pipes in equal numbers on both cores.
- **K-dot-6 `dot` and `dot_real` get no further accuracy work** (`f32`, `C32`) below the optimum, an exception to R025 decided by the maintainer ([method.md](../method.md#accuracy)).

## Forms tried

- Scalar `dot` `CQ15` with the byte split for `pmaddwd` on x86, and the products of `dot_real` `f32` first at `sse2` and `sse4.2`: removed for one portable form (R029), or slower.
- Scalar `dot_real` `f32` with the products in blocks of eight: slower on `cortex-a76` than its chain of additions.
- Scalar `Q15` and `CQ15` in runs of 32 and 128 lanes (CI runs 48247399493, 48254719950): slower on the proxy than runs of 256 (`Q15`) or the blocks of two (`CQ15`); `CQ15` also at `neon` and `simd128`. A split of the run into four contiguous parts: register-offset loads, two micro-operations each on `cortex-a72`.
- Scalar `dot` `CQ15` as one plain loop with two `i64` sums (CI run 50021949250): faster at the x86 levels and `neon` but far slower at `simd128`, a trade beyond R031, rejected by the maintainer.
- SIMD `CQ15` at NEON with `uzp1` / `uzp2`: slower than the scalar on one model.
- SIMD128 real-tap `dot` with four accumulators (CI run 47531848834): faster, less accurate; not taken.
