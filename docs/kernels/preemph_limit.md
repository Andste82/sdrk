# preemph_limit

`preemph_limit` (`f32`, `Q15`) and `preemph_limit_stereo` (`C32`, left in `re`, right in `im`).

## Contract

- `f32`, `Q15` and the stereo `C32`: bit-exact.
- `PreemphLimitState<T>::new(coefs, limit, hold_s, release_s, rate)` with `coefs = [b0, b1, a1]` of `H(z) = (b0 + b1 z^-1) / (1 + a1 z^-1)`: `H = floor(hold_s fs + 0.5)` samples, `r = exp(-1 / (fs release_s))` in `f64`, `T = limit`. `InvalidParameter` (NaN and infinities included) for a `limit` outside `(0, 1]`, a `release_s` that is not finite and positive, a `hold_s` that is negative or not finite, `H > 2^31`, a coefficient that is not finite or has `|c| >= 2^14`, and a release that never completes.
- `f32` per sample, no FMA, in this order: `x` is the input, 0 when it is NaN or infinite, clamped to `[-1024, 1024]`; `v = (b0 x + b1 x1) - a1 v1`; `x1 = x`, `v1 = flush_denormal(v)`; `m = |v|`; if `m >= env` then `env = m` and `hold = H`, else if `hold > 0` then `hold -= 1`, else `env = flush_denormal(env r)`; `y = v (T / env)` (the gain `limit / env`) when `env > T`, else `v`; the output is `y` clamped to `[-T, T]`.
- `Q15`: Q24 coefficients (`floor(c 2^24 + 0.5)`); `v = round_shift((b0 x + b1 x1) 2^15 - a1 v1, 24)` in `i128`, kept in Q30 in `i64` and saturated to `+-2^62`; the release `env = round_shift(env r_q31, 31)` with `r_q31 = floor(r 2^31 + 0.5)`, the product in `i128`; with `T_q30 = floor(T 2^30 + 0.5)`, `y = div_round(v T_q30, env)` when `env > T_q30` (`div_round(n, d) = sign(n) floor((|n| + floor(d / 2)) / d)`), else `y = v`; the output `sat16(round_shift(y, 15))` clamped to `+-T_q15`, `T_q15 = min(floor(T 32768 + 0.5), 32767)`.
- Stereo: each component takes the input rule and the pre-emphasis of the `f32` kernel (`re` first); one envelope and hold counter follow `m = |v.re|` when `|v.re| > |v.im|`, else `|v.im|`; when `env > T` both channels are multiplied by `g = T / env`, computed once; each channel is clamped to `[-T, T]`. With `re == im` each channel equals the mono kernel bit for bit.
- The golden cases come from the exact float32 model and the integer model, not an `f64` reference: the limiter compares and switches.

## Decisions

- **K-preemph_limit-1 -32768 is never a `Q15` output:** the clamp to `+-T_q15` is symmetric, also with the limiter idle at limit 1.0. A limiter must not output a larger magnitude than its positive limit; one LSB at the negative corner is below the quantisation of any audio path.
- **K-preemph_limit-2 A release that never completes is rejected, and the `Q15` pre-emphasised value saturates at `+-2^62`.** The factor `r` rounds to 1 in the representation of `T` (`f32`, or Q31 for `Q15`) from some `fs release_s` on, and the envelope would then stay at its peak; the saturation keeps the unstable coefficients that `|c| < 2^14` still admits from overflowing `i64` (no panic).
- **K-preemph_limit-3 The `Q15` scalar divides in `u64` while `|v| T_q30 < 2^63`, else in `u128`**, the same quotient; the 64-bit division is much cheaper on x86-64 and the soft division of the microcontrollers. The loop is not split by limiter state: every state needs the same pre-emphasis and clamp.
- **K-preemph_limit-4 `PREEMPHASIS_MIN_RATE_HZ` and `PREEMPHASIS_MAX_TAU_S`** in `sdrk_blocks::design` name the limits of `preemphasis_coefs`: the block, the pipeline kind and the tests need the same limits.
- **K-preemph_limit-5 The `f32` input is clamped to `[-1024, 1024]` after NaN and infinities become 0:** a corrupted sample must not leave a transmitter on NaN until the stream is reset; the clamp costs one compare and changes no valid input.
- **K-preemph_limit-6 `preemph_limit_stereo` applies the whole mono input rule to each component**, the clamp included, so that `re == im` equals the mono kernel bit for bit and a corrupted input keeps the state finite.
- **K-preemph_limit-7 The stereo envelope peak is a select**, not `f32::max`: one `max` instruction on x86-64 and AArch64, the same bits in `Reference` and `Scalar`; `v` is finite with the input clamp.
- **K-preemph_limit-8 `PreemphLimitStereoState::new` shares the parameter checks of the mono state** (one crate-private function) with the `f32` release rule, so both kernels cannot drift apart.
- **K-preemph_limit-9 `PreemphLimitStereo` has no sample-type parameter**; the facade delegates it by hand.
- **K-preemph_limit-10 The stereo golden cases store the `f64` regression guard:** the SNR of the model output against the same loop in float64 (float64 coefficients, release factor and limit, no flush) minus 1 dB, rounded down to 0.1 dB, checked by its own float64 loop.
