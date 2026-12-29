# `subcarrier_map`

## Contract

- `K` values become one step of width `fft_size` in the order that `ifft` reads without `shift`: value `i` goes to the lane from which `subcarrier_demap` reads its output `i`, copied without a change; `active`, `skip_dc` and `permutation` mean what they mean there, and both blocks take the same table. Every other lane is `+0 + j0`.
- `frame_len` above 0: the tag of a step is its index in the frame, the first one with the frame-start bit; the first value after the construction or a `reset` begins a frame. `frame_len` 0: every tag is 0.
- Timing: ratio `1 / K`, constant, delay 0. Storage: `K` samples and a table of `K` lanes, two bytes each.

## Decisions

- **B-subcarrier_map-1 The width is the parameter `fft_size`.** The input is a plain stream, so nothing in front of the block says how wide a step is. `ifft` and `from_lanes` take the width of the stream.
- **B-subcarrier_map-2 An `lcg` whose modulus is not `fft_size` is `InvalidParameter` of `permutation`.** Both are parameters of this block, unlike in `subcarrier_demap`, where the width comes from outside (B-subcarrier_demap-3).
- **B-subcarrier_map-3 The last value of a step stays in the input until the output has room for the step.** The values before it are held, so an input of any length makes progress, and no finished step waits in the block.
