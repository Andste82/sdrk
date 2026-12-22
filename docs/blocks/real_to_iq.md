# `real_to_iq`

## Contract

- `RealToIqBlock<T>` (`f32` to `C32`, `Q15` to `CQ15`) around the kernel `real_to_complex`, with the design, the parameters and the configuration of `halfband_decimate` (B-halfband_decimate-1). The mirror component at `-f` is at least `attenuation_db - 3` dB down. The counter `n` of the shift by `(-j)^n` runs on across calls and restarts at `reset`.
