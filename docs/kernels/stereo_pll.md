# `stereo_pll`

## Contract

- `f32` and `Q15`: bit-exact, `Reference` runs the arithmetic below step by step (R111).

The multiplex signal of ITU-R BS.450 is `m(t) = 0.45 (L + R) + 0.45 (L - R) sin(2 w_p t) + a_p sin(w_p t)` with `w_p = 2 pi 19 kHz` and the pilot amplitude `a_p` of 0.08 to 0.10. The subcarrier and the pilot cross zero together with positive slope, so the receiver's subcarrier is `sin(2 theta)` when the pilot is `a_p sin(theta)`.

`StereoPllState<T>::new(pilot_hz, natural_hz, pilot_level, rate)` (`T` is `f32` or `Q15`) needs `0 < pilot_hz < fs / 4`, `0 < natural_hz <= pilot_hz / 100`, `0 < pilot_level <= 1` (NaN and infinities are rejected) and gives `InvalidParameter` otherwise, and also when the `f32` coefficients are not finite and non-zero, or, for `Q15`, when `kp_q 2^30 + imax_q` or `ki_q 2^30 + imax_q` does not fit in `i64` or `ki_q` or the Q31 lock coefficient is zero.

- The coefficients in f64: `kd = pilot_level / 2` (the detector output for a small phase error `phi` is `kd sin(phi)`), damping `1 / sqrt(2)`, `wn = 2 pi natural_hz / fs`, `kp = 2 zeta wn / (kd 2 pi)` and `ki = wn^2 / (kd 2 pi)` in turns per sample per unit of detector output, `step0 = floor(pilot_hz / fs 2^32 + 0.5)`, the integrator limit `imax = 50 / fs` turns per sample (+-50 Hz), the lock detector `beta = 1 - exp(-1 / (fs 0.05))`, on at `level >= 0.6 kd`, off at `level < 0.3 kd`. `coefficients()` returns them; `integrator_limit()` is the limit the active sample type clamps to (`f64::from(imax as f32)` for `f32`, `imax_q / 2^64` for `Q15`).
- The state starts at phase 0, integrator 0, level 0, not stereo and enabled; `reset()` returns to that and keeps `enabled`; `set_enabled(false)` zeroes the difference output from the next sample while the loop and the lock decision keep running; `is_stereo()` is the lock decision of the last sample (independent of `enabled`); `phase()`, `integrator()`, `lock_level()` read the loop. Timing: ratio `1/1`, group delay 0.

`StereoPll::stereo_pll(state, mpx, pilot, output)` writes `output[n] = (mpx[n], mpx[n] sin(2 theta))` while the state is stereo and enabled, else `(mpx[n], 0)`; `pilot` is the multiplex signal through the pilot band-pass. All lengths must be equal (`LengthMismatch`, nothing changes). Sine and cosine come from `COS_F32` and `COS_Q15` with the linear interpolation of `fm_mod`: `c = cos(phase)`, `s = sin(phase)` (the cosine at `phase - 2^30`), `s2 = sin(2 phase)` with the phase `phase.wrapping_mul(2)`. Per sample:

- `f32` per sample (no FMA): if `p` is finite, `e = p c`, `q = p s`, `level = flush_denormal(level + beta (q - level))` and the decision (on at `level >= on`, off at `level < off`, else unchanged); otherwise `e = 0` and the level and the decision stay. `output = (x, x s2)` when stereo and enabled, else `(x, +0.0)`. `integ = clamp(flush_denormal(integ + ki e), -imax, imax)`, `f = kp e + integ`, `phase = phase + step0 + (floor(f 2^32 + 0.5) as i64 as u32)` with wrapping additions. `kp`, `ki`, `imax`, `beta`, `on`, `off` are the f64 values cast to `f32`.
- `Q15` per sample: `e = p c`, `q = p s` in `i64` (Q30); `level = level + beta_q31 (q - round_shift(level, 31))` (Q61 with the Q31 coefficient of the `CQ15` `squelch`); `on_q61`, `off_q61`; `output.im = sat16(round_shift(x s2, 15))`; `kp_q = floor(kp 2^34 + 0.5)`, `ki_q` likewise, `imax_q = floor(imax 2^64 + 0.5)`; `integ = clamp(integ + ki_q e, -imax_q, imax_q)`, `f = kp_q e + integ`, `phase = phase + step0 + (round_shift(f, 32) as u32)`.

## Decisions

- **K-stereo_pll-1 No SIMD branch.** The phase of every sample depends on the detector output of the sample before, and the kernel is bit-exact, so no block form with another result is allowed.
- **K-stereo_pll-2 The scalar forms.** The scalar shares the interpolation of `rotate` (`interp_f32`, `interp_q15`) and computes only the sine of the doubled phase; the cosine and the sine of the phase come from one fraction (`interp_f32_pair`: the low 20 bits of `theta - pi/2` equal those of `theta`); the clamps are compare chains (equal to `clamp` for the non-negative limit, a NaN passes through) without the bound check of `clamp`; one pass over the pilot decides whether any sample is non-finite, and the loop runs without the per-sample test when none is; the loop is specialized for `set_enabled`. `Reference` keeps its own interpolation from the public tables and calls `libm::floor`.
- **K-stereo_pll-3 Coefficients that vanish are rejected.** A pilot level of `1e-300` or a rate that makes `beta` vanish would otherwise run a loop with infinite or zero gains, for both types.
- **K-stereo_pll-4 `integrator_limit()` is the limit of the sample type.** The `f32` loop clamps to `imax as f32`, above the f64 value by about one `f32` ulp at some rates, so a saturated integrator would exceed the f64 coefficient.
- **K-stereo_pll-5 The `f32` lock level is not guarded against overflow.** A pilot alternating near `+-f32::MAX` makes `q - level` infinite and the level NaN, and the flag keeps its last value until `reset()`; a pilot after the band-pass of a normalised signal cannot reach these magnitudes, and a clamp would cost every sample.
- **K-stereo_pll-6 The flush of the integrator is tested beside its clamp.** `flush_clamp(v, limit) = |v| < 1e-30 ? +0 : clamp(v, limit)` equals `clamp(flush(v), limit)` for every `v` and every non-negative limit, NaN included; so the clamp does not wait for the flush on the chain of the phase.
- **K-stereo_pll-7 Stereo switches on at `0.6 kd`.** Noise without a carrier keeps the lock level below it; the margin alone suffices, so no minimum duration (a counter per sample) is added, and the stereo signal still switches within the time allowed.

## Forms tried

- Testing the enabled flag per sample on x86-64 below AVX-512, where it simulated faster: a form of one instruction set in the scalar code (R029).
