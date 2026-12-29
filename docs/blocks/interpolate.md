# `interpolate`

## Contract

- `InterpolateBlock<T>` (`C32`, `CQ15`) and `InterpolateRealBlock<T>` (`f32`, `Q15`) around `fir_interpolate` and `fir_interpolate_real`, with the taps designed at the output rate and multiplied by `factor`, exactly as in `duc`. Storage: the taps, `ceil(taps / factor)` history samples and the `work_len(taps, factor)` taps of the kernel's work storage (K-resample-8; none for `C32` and `f32`).

## Decisions

- **B-interpolate-1 The exact stop-band inequality.** `cutoff_hz + transition_hz / 2 > fs / 2` (the input rate) is `OutOfRange` at `cutoff_hz`, without a tolerance, as B-decimate-1.
- **B-interpolate-2 The block designs its own taps.** There is no constructor with taps from the caller: the modulators shape their symbols with `pulse_shape`, which holds the kernel state itself.
