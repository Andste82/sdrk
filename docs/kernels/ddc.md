# ddc

## Contract

- `ddc_chained(k, nco, fir, input, output, scratch)`: `rotate` followed by `fir_decimate`. It takes `n_in = min(input.len(), scratch.len(), fir.max_input_for_output(output.len()))` samples, rotates exactly `input[..n_in]` into `scratch[..n_in]`, decimates that block and returns `Progress { consumed: n_in, produced }`.

## Decisions

- **K-ddc-1 `ddc_chained` returns `Internal` if the decimator does not consume the whole rotated block:** the oscillator advances by exactly `n_in`, so its phase stays exact however small the output buffer is.

## Forms tried

- One dispatch per call of the fused kernel, every part on one token (its results in commit 01aeff5a): faster on both models only at some levels, more than 1 % slower at others; not taken, also not for one chain alone.
