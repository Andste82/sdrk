# `to_lanes`

## Contract

- One lane step of `fft_size` samples per kept symbol, copied without a change: the samples from `guard_len + window_offset` on of a symbol of `guard_len + fft_size` samples. The guard interval is discarded, whether it is a cyclic prefix (`cp`) or silence (`zp`); the block does not look at it.
- `frame` is the list of the segments of one frame; it repeats from the input sample `frame_start` on. A kept segment is exactly one symbol, a dropped one has any length. The tag of a step holds the index of the symbol within the frame; the first one has the frame-start bit and the index 0. Without `frame` every symbol is kept and every tag is 0.
- Timing: ratio kept symbols per frame length, `Variable` with a frame, `Constant` without one; delay 0. Storage: `fft_size` samples and four bytes per segment.

## Decisions

- **B-to_lanes-1 The frame is a list of segments, not a null length and a count.** One form holds a null symbol at any place, several pauses and frames whose symbols are not all wanted. A kept segment of another length than one symbol is `InvalidParameter` of `frame` instead of being cut or filled. A frame has at most 65 536 kept symbols, the range of the index in the tag.
- **B-to_lanes-2 `frame_start` counts the input samples since the construction or the last `reset`.** A write discards the input up to that sample, a symbol in progress included, and restarts the pattern there. A sample that the block has read cannot come back: a value before the position is `OutOfRange` with the position as `min`, and nothing changes. Writing the value that the parameter has is allowed at any time and does nothing, so a flow that sets all its parameters again keeps its frames.
- **B-to_lanes-3 `reset` returns to the `frame_start` of the construction.** A value written since counted from the start before the reset and means another sample after it.
- **B-to_lanes-4 `window_offset` acts from the next symbol on.** A window in progress keeps its place, so a step is never made of two windows.
- **B-to_lanes-5 The last sample of a window stays in the input until the output has room for the step.** No finished step waits in the block, and an output that is full never loses a symbol.
- **B-to_lanes-6 The presets take their numbers from `sdrk_proto::dab`.** `dab_mode1` sets `fft_size`, `guard`, `guard_len` and `frame`. A parameter given beside a preset wins, whatever the order in the flow; `preset` reads back as `dab_mode1` only while all its values hold. `fft_size` has no default and is not in the list of the required parameters, since the preset gives it; without both it is `missing_param`.
