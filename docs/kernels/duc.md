# duc

## Contract

- `duc_chained(k, fir_interp, nco, input, output, scratch)`: `fir_interpolate` followed by `rotate`. It interpolates `min(input.len(), output.len() / L, scratch.len() / L)` whole input samples into `scratch`, rotates the interpolated samples into `output` and returns the `Progress` of the interpolator.

## Decisions

- **K-duc-1 `duc_chained` rotates exactly the samples that the interpolator produced**, so a pending output from an earlier direct call cannot corrupt the phase.
- **K-duc-2 The scalar has no form of its own:** its gain of the vectorisation is that of its interpolator and `rotate`.
- **K-duc-3 `CQ15` keeps its form:** the interpolator sums exactly in `i64`, and a 128-bit vector holds two `i64` lanes, which is not faster than the scalar multiply-add chains at `neon`.

## Forms tried

- One dispatch per call (commit 01aeff5a): not taken, as for `ddc`.
