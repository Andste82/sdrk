# `spectrum_reduce`

## Contract

- Output bin `i` of `m` is the largest finite input bin of `floor(i n / m)` to `ceil((i + 1) n / m)` exclusive, `n` the `fft_size`, the bounds in integers. Every input bin lies in some range; where `m` does not divide `n` neighbouring ranges share a bin. A range without a finite value gives NaN.
- One frame in, one frame out, the `FrameMeta` of the input passed on. Timing: ratio 1 frame per frame, `Variable`, delay 0. No storage.

## Decisions

- **B-spectrum_reduce-1 The maximum, not the mean.** A display column shows the strongest bin it covers, so a narrow carrier stays visible at any position and any reduction; a mean of dB values would lower it by the width of the range.
- **B-spectrum_reduce-2 `bins` has no default.** It is the width of the display the flow draws on; the configuration default of the crate holds the typical 1000.

## Forms tried

None recorded.
