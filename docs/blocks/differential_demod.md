# `differential_demod`

## Contract

- `y[n] = x[n] conj(x[n - lag])` by the kernel `differential_detect`, the samples before the first one 0. On a stream `n` counts samples (`DifferentialDemodBlock`); on lanes it counts steps, for every lane by itself (`DifferentialDemodLanesBlock`), and the output has the width of the input.
- `reset_on_frame`, for lanes only: a step whose tag has the frame-start bit goes into the history and gives no output. The first output after it carries the frame-start bit together with the index of its own symbol (`0x8000_0001`); every other tag passes unchanged.
- Timing: delay 0; ratio 1 and `Constant`, with `reset_on_frame` `Variable` and the ratio of B-differential_demod-4. Storage: `lag` steps.

## Decisions

- **B-differential_demod-1 The frame start moves to the first output step.** The reference step carries the bit but has no output; without the move nothing behind the block could see where a frame begins. The index stays that of the symbol, so a frame of 76 symbols counts from 1 to 75. A step with the bit is a reference even if the step before it was one too.
- **B-differential_demod-3 `reset_on_frame` on a stream is `InvalidParameter`.** A stream has no tags, and a parameter without an effect would hide the mistake.
- **B-differential_demod-4 The rate leaves the reference steps out where the length of a frame is known.** `to_lanes` with a frame says how many steps a frame has, and the lane stream carries the number to this block (`with_frame`): `F` steps give `F - 1` outputs, which is the exact ratio, and the index mapping leaves out the reference steps to come as well as those read. A frame of one step has no output and is `InvalidParameter` of `reset_on_frame`. Without the number the ratio is 1, an upper bound, and the mapping knows only the reference steps read so far. A frame cut short by a write of `frame_start` shows itself only at the next reference step; until then the mapping expects the reference at its old place, so an anchor is early by up to one symbol.
