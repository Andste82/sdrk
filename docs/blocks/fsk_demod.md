# fsk_demod

## Contract

- Per piece of at most `FSK_DEMOD_CHUNK` (256) input samples, each kernel once: (1) `quad_demod` with the gain `fs / (2 pi deviation_hz)`, so the outer levels read ±1; (2) the matched filter, `round(sps)` taps `1 / round(sps)` through `resample_real` with L = M = 1 (for GFSK the same boxcar; the Gaussian is not inverted); (3) `symbol_sync` (`f32`, Gardner) at `symbol_rate_hz` with `loop_bw`, damping 0.7071, `max_deviation` 0.005 and `ted_gain` `TED_GAIN_2FSK` or `TED_GAIN_4FSK` (B-fsk_demod-1); (4) the slicer: with 2 levels the level is the soft bit, with 4 levels the `fsk4` pair of `symbol_demap`, `-v` and `|v| - 2/3`.
- Timing `Variable` with the nominal ratio `bits_per_symbol symbol_rate / fs`, delay `round(sps) / 2 + 1` input samples; `min_input` is that of `symbol_sync`. The output stream has the nominal rate `bits_per_symbol symbol_rate_hz`.

## Decisions

- **B-fsk_demod-1 No `ted_gain` parameter:** the inner `symbol_sync` takes the measured Gardner slope per symbol of the boxcar-filtered discriminator output of rectangular FSK (`TED_GAIN_2FSK`, and `TED_GAIN_4FSK`, lower by the mean power of the levels), so `loop_bw` keeps its nominal meaning. With a Gaussian pulse the slope is lower and the loop that much narrower than `loop_bw`; the block has no `bt`, so this is not corrected: raise `loop_bw` for GFSK.
- **B-fsk_demod-2 4 to 1024 samples per symbol** (`OutOfRange` of `symbol_rate_hz`, `rate_unsupported` in a flow) and a `deviation_hz` above 0 and at most half the sample rate: 1024 bounds the boxcar (taps and history) for small devices and the symbols per piece of B-fsk_demod-3.
- **B-fsk_demod-3 A call consumes every piece it starts:** the discriminator and the filter have advanced over the piece, so `symbol_sync` takes all of it. The symbols that do not fit the output wait in the first work buffer (at most one piece) and come out first in the next call, and a new piece starts only when nothing waits; 2-FSK writes its symbols straight into the output when it has room for the most strobes of a piece, `floor(m / (0.75 sps (1 - 0.005))) + 1`. So the output does not depend on the call or output sizes, at no cost of storage.
