# fm_demod

## Contract

- `fm_demod_chained(k, quad, deemph, input, output_audio, scratch_real, gain)`: `quad_demod` into `scratch_real`, then `deemphasis` into `output_audio`.

## Decisions

- **K-fm_demod-1 `fm_demod_chained` works in pieces of `scratch_real.len()` samples** with both states carried over, so the result does not depend on the scratch size; an `output_audio` of another length than the input is `LengthMismatch`, an empty scratch for a non-empty input `BufferTooSmall`.

## Forms tried

- One dispatch per call (commit 01aeff5a): not taken, as for `ddc`.
