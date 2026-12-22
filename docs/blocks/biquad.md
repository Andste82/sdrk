# `biquad`

## Contract

- `BiquadBlock<T>` (`C32`, `CQ15`) and `BiquadRealBlock<T>` (`f32`, `Q15`) around the kernels `biquad` and `biquad_real`. A runtime change of `cutoff_hz` or `q` designs the cascade again and writes the coefficients into the running filter with `set_coefs`; the history is kept. The storage is `5 * sections` coefficients and `4 * sections` history values of the sample type.
- `CQ15` and `Q15` reject a low-pass or high-pass with `cutoff_hz < fs / 500` (`OutOfRange`, at construction and as a runtime change) and a design whose coefficients do not fit Q2.14.

## Decisions

- **B-biquad-1 The Q15 rest at silence is bounded by the tests where the specification names it.** The constant DC rest of a Q15 high-pass is the rounding amplification `1 / |1 + a1 + a2|` of the feedback, and the limit cycle of the fourth-order Butterworth low-pass grows as the cutoff falls; the tests assert a bound on the DC rest of the high-pass at `fs / 100` and on the limit cycle of the low-pass of the golden case, and record the lower cutoffs without asserting them.
- **B-biquad-2 One validation.** `BiquadConfig::validate` (cutoff in `(0, fs / 2)`, even order 2 to 8 for low-pass and high-pass, order 2 otherwise, `q > 0`, the Q15 guard) serves `new`, `storage_bytes`, `rate_out` and every runtime change; a runtime change designs first and writes the coefficients only on success, so a rejected `set_param` changes nothing. The default `q` is the literal 0.7071 of the specification.
- **B-biquad-3 The Q15 guard stays `fs / 500`.** It bounds the DC rounding amplification (50 dB), not the limit cycle; a guard near `fs / 30` would reject Q15 designs that work as filters. A Q15 low cutoff that must be silent uses `f32`.
