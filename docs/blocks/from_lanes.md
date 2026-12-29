# `from_lanes`

## Contract

- Every step of a lane stream of width `fft_size` becomes one symbol of `guard_len + fft_size` samples: the guard interval, a copy of the last `guard_len` samples of the step (`cp`) or silence (`zp`), then the step, copied without a change. With the same `fft_size`, `guard`, `guard_len` and `frame`, `to_lanes` gives the steps back bit for bit.
- `frame` is the list of `to_lanes` (B-to_lanes-1) and repeats: a kept segment is the symbol of one step, a dropped one is silence of its length.
- `window_len` `W` from 0 to `guard_len`: the taper is `w[i] = (1 - cos(pi (2 i + 1) / (2 W))) / 2` for `i` from 0 to `W - 1`, computed in `f64` and rounded once to `f32`. The first `W` samples of a symbol are multiplied by `w`. The first `W` samples of its useful part, the cyclic continuation behind its end, are multiplied by the reverse of `w` and lie on the `W` samples that follow the symbol. `W = 0` is the plain guard interval, without a product.
- Timing: ratio length of a frame per kept symbol, `Variable` with a frame, `Constant` without one; delay 0. Step `n` maps to the first sample of its symbol, the samples of a symbol to their step, spread evenly, and the samples of a dropped segment to the start of the symbol behind it.
- Storage: four bytes per segment, and per sample of `window_len` 16 bytes (two values of the taper, one held sample).

## Decisions

- **B-from_lanes-1 The edge is a raised cosine, put together by the kernels `window` and `add`.** `w` and its reverse add up to 1, so a signal that continues from symbol to symbol keeps its level through the edge. The rising edge lies inside the guard interval: a receiver whose window leaves out the first `window_len` samples of the guard interval sees the steps unchanged, and `window_len` is what the edge takes from the reach of the guard interval against echoes. Both kernels give the same bits on every platform, so the block does too.
- **B-from_lanes-2 The falling edge lies on whatever follows the symbol.** Behind the last symbol before a dropped segment it runs out into the silence, and the first symbol behind a silence has only its rising edge. The length of a frame and the place of every symbol do not depend on `window_len`. An edge that is longer than the dropped segment goes on in the symbol behind it.
- **B-from_lanes-3 `window_len` needs `guard` `cp`.** The edges are parts of the cyclic extension of the symbol. With `zp` the guard interval is silence and there is nothing to raise; the combination is `InvalidParameter` of `window_len` instead of an edge with another meaning.
- **B-from_lanes-4 The frame counts the steps, not the tags.** The first step after the construction or a `reset` is the first symbol of a frame. The length of the output then follows from the number of steps alone, which the index mapping relies on, and a stream without tags works.
- **B-from_lanes-5 A dropped segment is written in front of the symbol behind it.** It begins when the step of that symbol is there, so the output ends with the last symbol, and a dropped segment at the end of `frame` comes out with the next frame. The falling edge of the last symbol waits in the same way.
- **B-from_lanes-6 The step stays in the input until its last sample is written.** The block holds no symbol, and any room in the output is enough to go on.
