# `quad_demod`

## Contract

- The kernel `quad_demod` with the gain of `fm_demod`: `fs / (2 pi deviation_hz)` for `C32`, raw 32767 for `CQ15`.

## Decisions

- **B-quad_demod-1 Any positive deviation, checked for both types.** `deviation_hz` only has to be positive (the description from 1e-6, as the other positive frequency parameters), unlike the minimum 1 of `fm_demod`; it is validated for `CQ15` too, although unused there, so that one flow stays valid for both types.
