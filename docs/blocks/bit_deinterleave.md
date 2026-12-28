# bit_deinterleave

`bit_interleave` and `bit_deinterleave` are a symmetric pair; what they share stands here.

## Contract

- `f32` soft bits in and out, one per value. Rule `delay_lines`: `sdrk_proto::fec::DelayLineInterleaver`; the stream is cut into rows of `branches` B elements of `group` G values, element `b` of a row leaves `D[b] · unit` rows later, the deinterleaver uses `max D − D[b]`, so the pair delays every value by `max D · unit · B · G` values. `delays`: `linear` (`D[b] = b m`) or `bit_reverse` (`D[b]` the `log2 B` bits of `b` reversed); presets: the DAB time interleaving (16 branches, `bit_reverse`, `unit` the bits of a logical frame / 16, `sdrk_proto::dab::time_interleaving`), the DVB-T outer interleaver (12 branches, `linear` 17, `group` 8, `sdrk_proto::dvb::outer_interleaving`). An explicit list of delays is `DelayLines::new`, in Rust only.
- The block rules `multiplicative` (`sdrk_proto::fec::MultiplicativeInterleaver`, `k`, `a`) and `row_column` (`rows`, `cols`) permute blocks: a block is written while the block before it is read, a delay of one block. `table` (a permutation list) is `sdrk_proto::fec::TableInterleaver`, in Rust only.
- Reading 0 `filled`: 1 once every line (or the first block) is full since the start, the last `reset` or the last change of `unit`; before, the output is erasures (`0.0`).
- Storage: `max_unit · Σ D[b] · G` values for the lines (`max_unit` 0: `unit`), two blocks for the block rules; `i8` or `f32` (`store`).

## Decisions

- **B-bit_deinterleave-1 The store is `i8` by default.** The soft bits are quantised once on the way in by `convert_out_real` with the full scale `scale` (an integer, `q = sat8(round(x scale))`) and read back as `q / scale`, the quantisation that `viterbi` does anyway (K-viterbi-4): the DAB time interleaving of the largest sub-channel holds 7.5 · 55 296 values, 405 KiB in `i8` instead of 1.6 MiB in `f32`. `store` `f32` keeps the values.
- **B-bit_deinterleave-2 `unit` is a runtime parameter, the storage is built for `max_unit`.** A DAB service change changes the bits per logical frame; the lines cannot grow at run time (R059), so the arena holds the largest unit of the flow. A change of `unit` or a `reset` erases the lines and restarts the fill: nothing of the old sub-channel leaks into the new one. With `max_unit` 0 the bound is the `unit` of the build, also after a smaller `unit`. `scale` is a build parameter: the stored values hold the scale they were written with, and a change at run time would read them back with another one.
- **B-bit_deinterleave-3 The fill is erasures, not a gap.** The output keeps the rate of the input from the first value on (ratio 1, a constant delay for the timing of the flow); the decoder behind sees `0.0`, which carries no information, and `filled` tells when the output is real.
