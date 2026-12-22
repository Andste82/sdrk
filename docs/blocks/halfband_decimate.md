# `halfband_decimate`

## Contract

- `HalfbandDecimateBlock<T>` (`C32`, `CQ15`) and `HalfbandDecimateRealBlock<T>` (`f32`, `Q15`) around the kernels `halfband_decimate` and `halfband_decimate_real`. The design has `halfband_len(transition_hz, attenuation_db, fs)` taps (at most `max_taps`) with `beta = kaiser_beta(attenuation_db)`, converted one tap at a time to `f32` or Q15; the zero taps stay exactly zero. The storage holds the `N` taps and `N - 1` history values.

## Decisions

- **B-halfband_decimate-1 One configuration for the halfband blocks.** `halfband_decimate` and `real_to_iq` share `HalfbandDecimateConfig`: `transition_hz` defaults to `0.1 * fs`, resolved at construction so that `param` reads the value in use, and must lie in `(0, fs / 2)`, since a halfband needs `fs / 4 - transition / 2 > 0`; `max_taps` has the minimum 3, the smallest halfband.
