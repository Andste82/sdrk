# `channelize`

## Contract

- The kernel `channelize`, one call per `process`, with the prototype of `M L` taps of `design::channelizer_prototype(channels, taps_per_branch, passband, stopband, attenuation_db)`, computed in `f64` and rounded once to `f32`. The check that `channels · taps_per_branch` is at least the Kaiser estimate is `ChannelizeConfig::required_taps_per_branch`; the configuration does not depend on the sample rate.
- `process` fills whole time steps of the lane view (its width must be `channels`, otherwise `LengthMismatch`); a partial hop stays in the history. The kind takes `c32` only: any other input, `cq15` included, is `type_mismatch`.

## Decisions

- **B-channelize-1 No new diagnostic code for a configuration that depends on the input.** A prototype shorter than the Kaiser estimate is `OutOfRange` of `taps_per_branch` with the required taps per branch as `min` (and 32 as `max`, also when the estimate is larger), and the pipeline reports it as `rate_unsupported` at `params.taps_per_branch` with a message, rewritten in `Kind::adjust`, that names the required number (and, beyond 32, asks for a wider transition band or a lower attenuation). A channel count that is not a power of two and crossed or too wide edges stay `invalid_value`. `rate_unsupported` already means "the block rejects its configuration for what arrives at its input"; a new code would change the code table for one kind.
