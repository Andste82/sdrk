# `duc`

## Contract

- The fused kernel `duc`: `fir_interpolate` by `interpolation`, then `rotate` with `Nco::new(frequency_hz, fs_out)` at the output rate `fs_out = interpolation * fs`. The taps are designed at the *output* rate and multiplied by `L` (the interpolation) before the quantization; the history holds `ceil(N / L)` samples, and the storage plan adds the `work_len(N, L)` taps of the kernel's work storage (K-resample-8; none for `C32`).

## Decisions

- **B-duc-1 The filter at the output rate, the defaults from the input rate.** The image filter acts at the output rate, so the taps are designed there; the default cutoff and transition (0.4 and 0.1 of the input rate) mirror those of `ddc` seen from the narrow side. `frequency_hz` lies within plus or minus half the output rate, and `max_chunk` counts output samples and must be at least `interpolation`.
