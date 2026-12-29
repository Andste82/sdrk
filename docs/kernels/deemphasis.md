# deemphasis

## Contract

- `DeemphasisState<T>::new(tau_s, rate)` needs a finite, positive `tau_s` (`InvalidParameter` otherwise), computes `alpha = 1 - exp(-1 / (fs tau))` in `f64` and rounds it to the sample type.
- `f32`: `y += alpha * (x - y)` without FMA, then `flush_denormal`. `Q15`: `d = x - y` in `i64`, `y = sat16(y + round_shift(alpha d, 15))`; the round-half-up update has a dead band, so a decaying signal ends at a small constant instead of zero.

## Decisions

- **K-deemphasis-1 A non-finite time constant is rejected, a non-finite input poisons the state.** An infinite or NaN `tau_s` has no meaning; a NaN or infinite `f32` input poisons the state until `reset()`: flushing only denormals is the specified feedback rule, and sanitising NaN is not part of the contract.
- **K-deemphasis-2 The `f32` SIMD path is a tolerance kernel with an `f64` block scan.** `y = a y + u` with `a = 1 - alpha`, `u = alpha x`: per block the outputs are a lower-triangular Toeplitz matrix of the powers of `a` times `u` plus the powers of `a` times the carried output, so the only chain from block to block is one multiply-add (and a select that flushes the carried value below `1e-30`). All in `f64`, the result is near the `f64` optimum instead of the error the recursion amplifies in the `f32` loop; the bits depend on the level and on the split into calls (the regression guards of the golden cases bound them). Calls with a NaN or infinity in the input or the state, and poles below `1e-8`, run the scalar. `Q15` and the scalar stay bit-exact; no SIMD library has this recursion.
- **K-deemphasis-3 The scalar keeps its contract loop.** `y += alpha (x - y)` in `f32` without FMA stays below an opponent that computes in double precision and is another filter (the bilinear transform adds a zero at `z = -1`); the gap is accepted.
- **K-deemphasis-4 The accuracy of the scalar against GNU Radio's `fm_deemph` is reported, not judged.** That opponent does other work (R026): another filter (the prewarped bilinear transform adds a zero at `z = -1`) with double taps, accumulator and state, so it ends one rounding from its own `f64` model. The `f32` one-pole of the same transfer function, KFR's one-section `iir` `[alpha, 0, 0; alpha - 1, 0]`, is as accurate as the scalar against our `f64` model: the same accuracy class. Between them and the optimum (an `f64` state rounded once per output) lies the form of GNU Radio's `single_pole_iir_filter_ff` (double taps, `f32` state). The distance to the optimum is the `f32` loop of the contract (K-deemphasis-3), which only new bits close (R027); the check against the `f64` reference holds (R025).

## Forms tried

- Scalar `f32` and `Q15` with a second form of the recursion, the same bits with a shorter chain from one output to the next (`f32`: the flush off the chain, a compare of the unflushed value selects; `Q15`: the input terms and the rounding constant added in `i32` before the product), chosen per target: faster at `avx2` (the form taken -> this form, `f32` 12.03 / 16.05 -> 9.54 / 11.57 cycles per sample on `znver3` / `alderlake`), but 5 to 10 % slower on `cortex-a72`; one portable form (R029) keeps the loop of the contract.
- Scalar `f32` with the two operands of the last sum selected apart, for x86-64 below AVX2 (the select on the chain cost two operations per sample on `skylake`): removed for one portable form (R029); from AVX2 on it unrolls into a longer chain.
- Scalar `f32` with more precision in the state, simulated on uniform noise of 0.5 (65536 samples): `f64` taps with an `f32` state (the form of GNU Radio's `single_pole_iir_filter_ff`) 148.2 dB, an `f64` state rounded once per output 151.9 dB (the optimum), the scalar 144.95 dB. Not taken: both change the bits of the contract (R027, K-deemphasis-3).
