# `noise_blank`

## Contract

- `C32` and `CQ15`: bit-exact, `Reference` runs the arithmetic below step by step (R111): the impulse decision is discrete, so an `f64` model could blank one sample more or less.

`NoiseBlankState<T, Hist>::new(threshold_db, tau_s, hold_s, history, rate)` (`T` is `C32` or `CQ15`) removes short impulses from a complex signal. `threshold_db` (6 to 40) is the level by which the power of an impulse sample exceeds the average power; `tau_s` (0.001 to 1) is the time constant of the average; `hold_s` (0 to 0.01) the blanking time after the last impulse sample; `history` holds exactly `D` samples, the lookahead (`D <= floor(0.001 fs + 0.5)`). Coefficients in f64: `alpha = 1 - exp(-1 / (fs tau_s))`, which must lie in `(0, 0.5]`; `k = 10^(threshold_db / 10)`; `H = floor(hold_s fs + 0.5)`. `C32`: `alpha` and `k` cast to `f32`. `CQ15`: `alpha_q = floor(alpha 2^31 + 0.5)` (Q31, must not be zero) and `k_q = floor(k 2^16 + 0.5)` (Q16, at most `10^4 2^16 < 2^30`). Every violation, also NaN and infinity, gives `InvalidParameter`.

- The state starts with a zero delay line, `p = 0`, `c = 0`; `reset()` returns to that and clears `blanked()`, the number of output samples set to zero; `set_threshold_db` validates like `new` and applies from the next sample; `threshold_db()`, `tau_s()`, `hold_s()`, `lookahead()`, `hold()`, `average_power()` (linear, full scale 1.0) read the state. Timing: ratio `1/1`, group delay `D`.

Per sample `x`, in this order (`p` the average power, `c` the counter): power average, impulse test, delay line of `D` samples, output.

1. the power `q`;
2. **impulse** when `q` is not finite, or when the average is positive and `q > k p`: `c = D + H + 1` and the average moves towards the target `k p`; **otherwise**, when the average is positive, it moves towards `q`, and when it is zero it starts at `q`;
3. `y` is the oldest sample of the delay line (input `n - D`; zero during the first `D` samples; `x` itself for `D = 0`), and the delay line takes `x`;
4. when `c > 0` the output is zero and `c = c - 1`; otherwise the output is `y`.

An impulse at input `n` sets the outputs of the inputs `n - D` to `n + H` to zero, `D + H + 1` output samples; a further impulse within that span restarts the count. A signal without impulses passes unchanged, delayed by `D`.

- `C32` (all f32 operations one at a time, no FMA): `q = re*re + im*im`; impulse `= !(q <= f32::MAX) || (p > 0 && q > k*p)`; impulse: `p = flush_denormal(p + alpha * (k*p - p))`; else if `p > 0`: `p = flush_denormal(p + alpha * (q - p))`; else `p = flush_denormal(q)`. NaN and infinity count as impulses and never reach the output (they are blanked when they leave the delay line).
- `CQ15` (`i64`): `q = re^2 + im^2` of the raw values (Q30, at most `2^31`); `p` is Q61 and `p30 = p >> 31` (arithmetic shift, Q30); impulse `= p30 > 0 && q 2^16 > k_q p30`; impulse: `p = p + alpha_q (((k_q p30) >> 16) - round_shift(p, 31))`; else if `p30 > 0`: `p = p + alpha_q (q - round_shift(p, 31))`; else `p = q 2^31`. The average stays at most `2^62 + 2^29`.

## Decisions

- **K-noise_blank-1 An impulse moves the average towards the threshold power `k p`.** With an average that does not move on impulse samples any step of the signal power by more than `k` (a station keying up in the band) makes every later sample an impulse and the output stays zero until `reset`; with the target `k p` the average follows a step by the factor `1 + alpha (k - 1)` per sample, and short impulses raise it only slightly. The power of the impulse itself never enters the average.
- **K-noise_blank-2 An average of zero starts at the first power.** With `p = alpha q` after the first sample the second sample of a steady signal is an impulse for every usual setting (`k alpha < 1`); `CQ15` tests "the average is positive" as `p30 > 0`, because a decaying Q61 average stops one step before zero, where `p > 0` would make every later sample an impulse.
- **K-noise_blank-3 An impulse sets the counter to `D + H + 1`.** With `D + H` the impulse sample itself passes when the hold is 0, and a NaN would reach the output; the lookahead covers the rising edge and the hold the time after the last impulse sample, together `D + 1 + H` samples.
- **K-noise_blank-4 The constructor takes the delay line.** `new` takes the caller's `history` of exactly `D` samples, so the kernel allocates nothing; `alpha <= 0.5` keeps the `CQ15` average non-negative, as for `squelch`, and the threshold is a run-time parameter.
- **K-noise_blank-5 The `CQ15` impulse test is evaluated in `i64`** by the scalar (`Reference` in `i128`): both are exact, since `q 2^16 <= 2^47`, `k_q < 2^30` and `p30 <= 2^31`, so the product is below `2^61`.
- **K-noise_blank-6 The `C32` scalar runs a call at once, the `CQ15` scalar in sections of 128 samples.** The call or each section first copies the input delayed by `D` to the output (the old delay line, then the input), then runs the recursion of the average and the counter, which zeroes the blanked samples. `C32` without sections is faster on every model at every level; `CQ15` without sections ties or is faster on most models but slower beyond R031 on `alderlake` at `avx2` and `avx2-runtime` and on `sapphirerapids` at `avx512` (Forms tried), so it keeps them.
- **K-noise_blank-7 K-noise_blank-1 to K-noise_blank-3 are part of the contract.** Without them the blanker locks after start-up and after any step of the power above the threshold.

## Forms tried

- One pass that reads the delayed sample in the loop, without a copy: slower at `neon`.
- Copying in fixed chunks of 16 samples: the compiler joins them into one `memcpy`.
- `C32` in sections of 128 samples: slower; without them it is 1.4 to 5.8 % faster on every model at every level (CI run 52154793484).
- `CQ15` without sections: 1.2 to 1.7 % slower on `alderlake` at `avx2` and `avx2-runtime` and on `sapphirerapids` at `avx512`, at most 0.3 % slower or up to 4.6 % faster on the other models (CI run 52154793484).
