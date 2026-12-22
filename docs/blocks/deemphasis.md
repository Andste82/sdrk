# `deemphasis`

## Contract

- Real samples: `DeemphasisRealBlock<T>` (`f32`, `Q15`) around the kernel `deemphasis` with `DeemphasisState::new(tau_us * 1e-6, fs)`. Complex samples (stereo audio): `DeemphasisBlock<T>` (`C32`, `CQ15`) around the kernel `biquad`. The pipeline kind takes the block by the input type; the group delay is reported as 0.

## Decisions

- **B-deemphasis-1 The chunked `f32` runs within 120 dB.** The chunked runs of the `f32` block are compared with the whole run with an SNR of at least 120 dB, not bit for bit, since the `f32` kernel of the SIMD backend is a tolerance kernel whose bits depend on the chunk plan; the whole run still equals the kernel bit for bit, and `Q15` is compared bit for bit.
- **B-deemphasis-2 Stereo audio with the section of `fm_stereo_demod`.** The complex block runs the one section `[alpha, 0, 0, -(1 - alpha), 0]` of `fm_stereo_demod` (the shared helper `deemphasis_section`), so it gives the samples of that decoder bit for bit: a stereo receiver from primitives needs that de-emphasis, and `deemphasis` is where one looks for it. No new kernel.
