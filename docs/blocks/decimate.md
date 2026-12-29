# `decimate`

## Contract

- `DecimateBlock<T>` (`C32`, `CQ15`) calls `fir_decimate`, `DecimateRealBlock<T>` (`f32`, `Q15`) calls `resample_real` with `L = 1`, the kernel of the audio stage of `fm_demod` and `am_demod`, so a plan of those blocks stays bit-identical. The low-pass is designed at the input rate exactly as in `fir`. Storage: the taps and a history of `taps - 1` complex or `taps` real samples; `DecimateRealBlock` also the `work_len(taps, 1)` taps of the work storage of `resample_real` (K-resample-8; none for `f32`).

## Decisions

- **B-decimate-1 The exact stop-band inequality.** `cutoff_hz + transition_hz / 2 > fs / (2 factor)` is `OutOfRange` at `cutoff_hz`, without the tolerance that `fm_demod` applies to its audio filter: the defaults put the stop band at 0.45 of the output rate so that no valid default is hit by rounding, and a stop band exactly at the Nyquist frequency is accepted.
