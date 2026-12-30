# `spectrum_hold`

## Contract

- Per bin `y = max(y, x)` over the finite input values since the construction, the last `reset` or a gap of the flow; NaN while a bin has seen none, and a NaN, +inf or -inf input leaves its bin as it is. The output frame is the state after the input frame.
- One frame in, one frame out, the `FrameMeta` of the input passed on. Timing: ratio 1 frame per frame, `Variable`, delay 0. Storage: `fft_size` `f32` values.

## Decisions

- **B-spectrum_hold-1 +inf and -inf are no value.** A bin of +inf would hold for ever, and a bin that sees only -inf (`spectrum` gives it for a bin of power zero) would hold -inf instead of showing that it has no value. Both are skipped like NaN, so the state holds only finite values or NaN.

## Forms tried

None recorded.
