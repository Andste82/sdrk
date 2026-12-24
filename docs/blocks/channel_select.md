# `channel_select`

## Contract

- No kernel: the copy of lane `channel mod M` of every time step of an input of `M` lanes. `channel` is signed (0 the centre, -1 the channel below); `ChannelSelectBlock::new(&config, width)` takes the width of its input, the pipeline kind learns it through `Kind::input_width`, and an input of another width is `LengthMismatch`.

## Decisions

- **B-channel_select-1 No gather kernel.** The copy is one load and one store per output sample with no arithmetic: a gather of every `M`-th value gives SIMD nothing to compute, and its cost is small against the channelizer it reads. Its counting-allocator test, with a global allocator of its own, stays beside the pipeline test of the lane kinds.
- **B-channel_select-2 One step after the other, the lane checked once.** `process` walks the steps (`chunks_exact(width)`) with the lane checked once against the width before the loop: the iterator chain of `skip` and `step_by` kept a check of the remaining length per element and a separate counter. This code has no SIMD path of its own, so its form decides on every target.
- **B-channel_select-3 `channel` has no bound in the description.** `i64::MIN` to `i64::MAX`, so every channel outside `-floor(M/2)` to `ceil(M/2) - 1` reaches `ChannelSelectConfig::lane` and is `rate_unsupported` at `params.channel` with the width and its range: the width decides the range, so the description has none to give.
- **B-channel_select-4 The gather of `avx512` accepted.** With the width known in the call, LLVM vectorizes the copy of the steps; at `avx512` the 64-bit copies become `vpgatherdq`, which `sapphirerapids` models with a long latency and serializes. The maintainer accepts the cost on that model, since the form wins on every other.
- **B-channel_select-5 The lane as a one-element slice.** Each step copies `step.get(lane..=lane)` with `copy_from_slice` into the output sample, a 64-bit copy that the compiler keeps whole instead of splitting it into two strided `f32` streams (the maintainer's choice); the values are bit-identical to the other forms.

## Forms tried

- `iter().skip(lane).step_by(width)`, every level (commit 1effbc48): a check of the remaining length per element.
- The step loop with `*o = *v` from `step.get(lane)`, every level (commit 45232059): the `f32` pairs vectorized as two interleaved strided streams, bound by the shuffle port of `alderlake` at `avx2` and by serialized gathers on `sapphirerapids` at `avx512`.
- Four steps per iteration through one step iterator, every level (commit 45232059): not vectorized, bound by the chain of the remaining length.
