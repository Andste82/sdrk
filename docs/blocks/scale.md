# `scale`

## Contract

- `gain_db` becomes the real gain `10^(gain_db / 20)`, computed with `libm::pow` in `f64` and rounded once to the sample type with `RealSample::from_f64_round`.

## Decisions

- **B-scale-1 One conversion rule for both sample types.** The gain is rounded to the sample type, so for `CQ15` 0 dB is the largest Q15 value; a `gain_db` above `T::MAX_GAIN_DB` is `OutOfRange` at construction and as a runtime change alike.
