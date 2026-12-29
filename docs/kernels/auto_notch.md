# auto_notch

## Contract

- `AutoNotchState<W, X>::new(weights, history, delay, mu)`: a normalized LMS line enhancer for `f32`. It predicts the input from the samples `delay` and more back and outputs the prediction error, so steady tones are removed while noise and speech pass.
- `L = weights.len()` 8 to 256, `delay` 1 to 64, `mu` 0.0001 to 0.1 (`InvalidParameter` otherwise, also for NaN); `history.len()` must be `L + delay` (`LengthMismatch`). `set_mu` validates like `new` and applies from the next sample.
- Bit-exact: per sample, with `u[i] = x[n - delay - i]`, `y = sum w[i] u[i]` and `P = sum u[i] u[i]`, the error `e = x[n] - y` (the output), `f = (mu e) / (P + 1e-6)` once, `w[i] = flush_denormal(w[i] + f u[i])`; every `f32` operation one at a time, no FMA. The golden cases come from the exact float32 model.

## Decisions

- **K-auto_notch-1 A non-finite input is stored as `0.0`, gives `+0.0` and leaves the weights.** Running the update with `x = 0` would adapt the weights to an error `-y` that is not the output, and `w + 0 * u` would turn `-0.0` weights into `+0.0`.
- **K-auto_notch-2 The trait has no sample-type parameter.** Only `f32` exists, so the facade implements `AutoNotch` by hand delegating to the scalar, like `RealFft`; the kernel is a per-sample recursion.
- **K-auto_notch-3 Both sums start at `+0.0` and add in ascending `i`; the history is a ring of `L + delay` inputs.** The start value fixes the sign of a zero prediction, which the float32 model must reproduce; with `L + delay` elements no sample has to be moved per input.
- **K-auto_notch-4 An overflowing update is skipped.** A finite input whose `f` is not finite leaves the weights unchanged, and a non-finite `e` gives the output `+0.0`: one huge sample (`1e35` after silence, `f32::MAX` in a tone) turned every weight and every later output into NaN until `reset`; with `mu <= 0.1` a finite `f` cannot overflow `f u[i]`.
- **K-auto_notch-5 The prediction and the power stay scalar loops.** Each is one `f32` sum in the order of the contract, which is part of the bits (R027).

## Forms tried

None recorded.
