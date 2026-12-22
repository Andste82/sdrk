# `spectrum`

## Contract

- The FFT of `C32` is unnormalised. `FrameMeta.first_sample` is the input index of the first sample of the first averaged window, counted since construction or the last `reset`.

## Decisions

- **B-spectrum-1 The reference from the stored window, the `CQ15` power in `f32`.** The reference level is `-20 log10(sum w)` dB with `sum w` the sum of the window values as stored (`f32` or Q15, summed in `f64`), which equals `fft_size * coherent_gain`; using the stored window makes the Q15 level exact for the Q15 window. The `CQ15` power is `(re^2 + im^2) * ldexp(1, 2 * exponent - 30)` in `f32` with the exponent of the FFT, not `mag_sq` of Q15, which saturates for large bins and rounds weak bins to zero. `SpectrumWindow` is an enum (`Hann`, `BlackmanHarris`, `Kaiser`) and the parameter `window` is its index.
