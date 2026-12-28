# `differential_demod`

## Contract

- `y[n] = x[n] conj(x[n - lag])` by the kernel `differential_detect`, the samples before the first one 0. On a stream `n` counts samples (`DifferentialDemodBlock`); on lanes it counts steps, for every lane by itself (`DifferentialDemodLanesBlock`), and the output has the width of the input.
- `reset_on_frame`, for lanes only: a step whose tag has the frame-start bit goes into the history and gives no output. The first output after it carries the frame-start bit together with the index of its own symbol (`0x8000_0001`); every other tag passes unchanged.
- Timing: ratio 1, delay 0; `Variable` with `reset_on_frame`, else `Constant`. Storage: `lag` steps.

## Decisions

- **B-differential_demod-1 The frame start moves to the first output step.** The reference step carries the bit but has no output; without the move nothing behind the block could see where a frame begins. The index stays that of the symbol, so a frame of 76 symbols counts from 1 to 75. A step with the bit is a reference even if the step before it was one too.
- **B-differential_demod-2 The rate leaves the reference steps out of the account.** The block does not know the length of a frame, so its output rate is the step rate of the input, an upper bound; the output index counts the steps that were written. `ofdm_demod` knows the frame and has the exact rate.
- **B-differential_demod-3 `reset_on_frame` on a stream is `InvalidParameter`.** A stream has no tags, and a parameter without an effect would hide the mistake.
