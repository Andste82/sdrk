# `stereo_pll`

## Contract

- The kernel `stereo_pll` with the loop state of `fm_stereo_demod`: with the same parameters and the same two inputs (the multiplex at port `a`, the pilot band-pass output at port `b`) its output equals the loop inside `fm_stereo_demod` bit for bit.

## Decisions

- **B-stereo_pll-1 The shared rules in `validate`, the type rules at construction.** `StereoPllConfig::validate` checks the ranges of the description and builds a scratch `f32` loop state, which adds the rules of the kernel that depend on the rate (the pilot below a quarter of the rate, `natural_hz` at most a hundredth of the pilot, non-zero coefficients). `new`, `storage_bytes` and `rate_out` build the state of their own sample type, so the rules of the `Q15` loop (coefficients that overflow or round to 0) are errors there; the kernel error is wrapped as `Error::Core`. Without the type only the shared rules can be checked.
