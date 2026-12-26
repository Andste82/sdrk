# fm_demod

## Contract

- `fm_demod_chained(k, quad, deemph, input, output_audio, scratch_real, gain)`: `quad_demod` into `scratch_real`, then `deemphasis` into `output_audio`.

## Decisions

- **K-fm_demod-1 `fm_demod_chained` works in pieces of `scratch_real.len()` samples** with both states carried over, so the result does not depend on the scratch size, except for the bits of `C32` with the SIMD backend, which follow the split of its `deemphasis` (K-deemphasis-2) and equal the chain of that backend's single kernels with the same pieces; an `output_audio` of another length than the input is `LengthMismatch`, an empty scratch for a non-empty input `BufferTooSmall`.
- **K-fm_demod-2 The accuracy of the scalar against its composed opponent is reported, not judged.** The opponent ends in GNU Radio's `fm_deemph`, which does other work (K-deemphasis-4); its first stage is judged with `quad_demod_scalar` (143.56 dB against 144.19 dB of VOLK's generic protokernels at `scalar-a72`), and the `f32` one-pole of the same transfer function is as accurate as our de-emphasis (K-deemphasis-4). The check against the `f64` reference holds (R025).

## Forms tried

- One dispatch per call (its results in commit 01aeff5a): not taken, as for `ddc`.
