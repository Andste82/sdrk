# `spectrum_smooth`

## Contract

- Per bin `y += alpha (x - y)` on the dB values in `f32` (`(1 - alpha) y + alpha x` where `x - y` overflows, so the state stays finite), a result below `1e-30` in magnitude flushed to zero (R077); a NaN, +inf or -inf input leaves its bin as it is, and a bin that is NaN takes the first finite input as it is. NaN after the construction, a `reset` or a gap of the flow.
- `alpha` changes at run time from the next frame on; frames are not split.
- One frame in, one frame out, the `FrameMeta` of the input passed on. Timing: ratio 1 frame per frame, `Variable`, delay 0. Storage: `fft_size` `f32` values.

## Decisions

- **B-spectrum_smooth-1 The average of dB values, for the eye.** It lies below the average of the power and is not a measurement; the averaging parameter `averaging` of `spectrum` averages the power.
- **B-spectrum_smooth-2 `alpha` from `1e-6` to 1.** 0 would freeze the display; 1 follows every frame up to the rounding of `y + (x - y)`.

## Forms tried

None recorded.
