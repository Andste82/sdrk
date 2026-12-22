# pulse_match

## Contract

- Filters a `C32` stream at the input rate with the kernel `fir` and the `span n + 1` taps `rrc(rolloff, n, span) / sqrt(n)` (`design::rrc` in `f64`, each tap rounded once to `f32`).
- `n` is `PulseMatchConfig::samples_per_symbol(rate)`: `n = floor(fs / symbol_rate_hz + 0.5)`, which must lie within 1 % of `fs / symbol_rate_hz` and in 2 to 1024, otherwise `InvalidParameter` of `symbol_rate_hz` with the hint to put a `resample` before it (`rate_unsupported` in a flow).
- A call takes `min(input, output)` samples. Timing: constant ratio 1, delay `span n / 2` samples. Storage: the taps, then `span n` samples of history.

## Decisions

- **B-pulse_match-1 The matched filter of `qam_demod` as a building block.** `PulseMatchBlock` holds the kernel state of `fir`, the symbol rate, the roll-off and `n` (a `u16`); the rate rule belongs to it, the building block that derives `n`. `qam_demod` checks its own ranges first, then this rule (so the reason of that error names the matched filter), builds the stage `pulse` from `QamDemodConfig::pulse()` and reads `n` and the number of taps from it. The taps, the kernel and the pieces are those of `qam_demod` before, so its output stays bit-identical. The default `symbol_rate_hz` 1200 is a placeholder of a required parameter.
