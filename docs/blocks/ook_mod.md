# ook_mod

## Contract

- Per piece of at most `max(256, samples_per_symbol)` output samples: the level map in Rust (`level` for a soft bit above 0, else 0), `fir_interpolate_real` with the factor `samples_per_symbol` and `samples_per_symbol` taps of exactly 1.0, then `interleave` with the imaginary part 0; so every output sample is exactly `level as f32` or 0.
- A call takes whole symbols, `min(input.len(), output.len() / samples_per_symbol)`. Constant ratio `samples_per_symbol`, delay `(samples_per_symbol - 1) / 2` output samples.

## Decisions

- **B-ook_mod-1 `samples_per_symbol` 1 to 4096 and `level` 0 to 1:** the OOK loop at 1 MHz needs 500 samples per symbol, and 1 is the full scale of the integer output formats. Taps of 1.0 make the boxcar exact; the piece size is that of `fsk_mod`.
