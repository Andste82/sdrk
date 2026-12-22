# deemphasis

## Contract

- `DeemphasisState<T>::new(tau_s, rate)` needs a finite, positive `tau_s` (`InvalidParameter` otherwise), computes `alpha = 1 - exp(-1 / (fs tau))` in `f64` and rounds it to the sample type.
- `f32`: `y += alpha * (x - y)` without FMA, then `flush_denormal`. `Q15`: `d = x - y` in `i64`, `y = sat16(y + round_shift(alpha d, 15))`; the round-half-up update has a dead band, so a decaying signal ends at a small constant instead of zero.

## Decisions

- **K-deemphasis-1 A non-finite time constant is rejected, a non-finite input poisons the state.** An infinite or NaN `tau_s` has no meaning; a NaN or infinite `f32` input poisons the state until `reset()`: flushing only denormals is the specified feedback rule, and sanitising NaN is not part of the contract.
- **K-deemphasis-2 The `f32` SIMD path is a tolerance kernel with an `f64` block scan.** `y = a y + u` with `a = 1 - alpha`, `u = alpha x`: per block the outputs are a lower-triangular Toeplitz matrix of the powers of `a` times `u` plus the powers of `a` times the carried output, so the only chain from block to block is one multiply-add (and a select that flushes the carried value below `1e-30`). All in `f64`, the result is near the `f64` optimum instead of the error the recursion amplifies in the `f32` loop; the bits depend on the level and on the split into calls (the regression guards of the golden cases bound them). Calls with a NaN or infinity in the input or the state, and poles below `1e-8`, run the scalar. `Q15` and the scalar stay bit-exact; no SIMD library has this recursion.
- **K-deemphasis-3 The scalar keeps its contract loop.** `y += alpha (x - y)` in `f32` without FMA stays below an opponent that computes in double precision and is another filter (the bilinear transform adds a zero at `z = -1`); the gap is accepted.
