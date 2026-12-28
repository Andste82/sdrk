# `moving_sum`

## Contract

- `s[n] = x[n] + x[n - 1] + ... + x[n - L + 1]` for `f32` and `C32` (per component), `L` 1 to 65 536, the inputs before the first one 0. `n` counts from `new` or `reset`, never from the start of a call.
- The segment schedule, in `f32` without FMA. For `n = m L` the sum is formed anew: eight partial sums from `+0.0`, for `i = 0 .. L - 1` ascending the term `x[n - i]`, the newest sample first, to partial sum `i mod 8`, then the tree of K-dot_complex-2. For every other `n`: `s[n] = (s[n - 1] + x[n]) - x[n - L]`. Bit-exact: the `Reference`, the scalar and every level give the same bits; a NaN result is NaN, its sign and payload are not part of the contract.
- The rounding errors of at most one segment add up. A NaN or an infinity is in the sums from its own on, leaves the window after `L` samples and the sums with the next segment start.
- `decimation` `d` (1 to 65 536): every sum is formed, `s[n]` is written for `n mod d = d - 1`. The output is the sum or the mean, `s[n] / L` with one `f32` division per component; the recursion goes on from the sum. The kernel consumes input as far as the output space allows, as `fir_decimate`.
- `MovingSumState` keeps the last `L` inputs in storage of exactly that length, the position in the segment, the last sum and the inputs up to the next output. The ratio is `1 / d`, the declared group delay `(L - 1) / 2` inputs.

## Decisions

- **K-moving_sum-1 A fixed segment schedule.** The running sum drifts in `f32`. Forming it anew at every multiple of `L` of the output index bounds the drift by one segment, costs about one addition per output, is independent of the calls (R076), and makes the segments independent of each other, which is what the lanes use.
- **K-moving_sum-2 The newest sample first at a segment start.** Term `i` of the window is the term `i` of the formula, `x[n - i]`. The implementations walk the window backwards in blocks of eight that keep the order of the memory, so partial sum `i mod 8` is value `(8 - r) mod 8` of a block and no sample is moved. The zeros that fill up the oldest block change no partial sum.
- **K-moving_sum-3 The history is a ring indexed by the position in the segment.** The sample that leaves the window is at the position of the input that replaces it, so a run inside a segment reads and writes consecutive values, and the window of a segment start is the whole ring in order.
- **K-moving_sum-4 The lanes take the segments of the call.** Every lane runs one segment, or the part of it that the call has: the first one goes on from the last sum of the state, the others from their own start. A lane whose segment ends takes the next one, so segments of different lengths need not wait for each other. Inside a segment the sums are a recursion, which no form can split without other bits: a call without a segment start after its first input, the last segment that runs alone and the last few steps of a segment run the scalar formula. The lanes work wherever a call of at least 256 inputs has parts of two segments: from `L + 1` inputs on every call, below that the calls that cross a segment start; all four lanes are full from `4 L` inputs on, all eight from `8 L`.
- **K-moving_sum-5 Eight lanes of `f32` and four of `C32` on AVX2, else four.** With 128-bit vectors four segments of `C32` take two vectors. AVX2 takes four lanes for the `f32` calls of at most four segments, where more would stay empty. AVX-512 runs the AVX2 paths: sixteen segments are longer than usual calls, and the time of a step is the latency of its two additions at any width.
- **K-moving_sum-6 Calls below 256 inputs and windows below 32 samples run segment by segment.** There the set-up of the lanes and the starts of the segments take longer than the lanes save. The starts are formed in vectors there too.
- **K-moving_sum-7 The starts of several segments in one loop.** The partial sums of one window are a chain of additions; those of four windows (two of `C32`) take the time of one.

## Forms tried

- The scalar with the inputs moved into the ring by a loop of their own after the sums of a run: a second pass over the inputs, which gained nothing on a real x86-64 machine and was slower for `C32`.
- The last steps of a segment on copies of the lanes filled up with zeros: slower than the scalar formula for them.
- The lanes for every call and window: far slower than the scalar for windows of eight samples and for calls of 100 inputs.
