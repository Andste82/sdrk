# ook_demod

## Contract

- Per piece of at most `OOK_DEMOD_CHUNK` (256) input samples, each kernel once: `mag`; the matched filter, `round(sps)` taps `1 / round(sps)` through `resample_real` with L = M = 1; the gain `1 / max(hi - lo, OOK_MIN_SWING)` (one multiply per sample, in Rust); `symbol_sync` (`f32`, Gardner) with the loop bandwidth 0.01, damping 0.7071, `max_deviation` 0.005 and `ted_gain` `TED_GAIN_OOK`; then the level trackers and the threshold (B-ook_demod-3, B-ook_demod-4) on the symbols divided by the gain again.
- The gain is fixed at the first sample of each block of 256 input samples counted since construction or `reset` (1 before the first symbol); no piece crosses such a block, so the result does not depend on the chunking.
- The tracker steps `d = 1 - exp(-1 / (0.5 track_symbols))` (on level) and `1 - exp(-1 / (8 track_symbols))` (off level) are computed in `f64` and rounded once to `f32`; the trackers start at 0.
- Timing `Variable` with the nominal ratio `symbol_rate / fs`, delay `(round(sps) + 1) / 2` input samples.

## Decisions

- **B-ook_demod-1 No `ted_gain` parameter:** the inner `symbol_sync` takes `TED_GAIN_OOK`, the measured Gardner slope per symbol of the boxcar-filtered envelope of on-off keying with a swing of 1 (a quarter of the 2-FSK slope: half the swing, and the detector multiplies two differences), as `fsk_demod` does (B-fsk_demod-1). The gain of the contract keeps the swing at about 1, so the loop runs at its nominal bandwidth at any input level.
- **B-ook_demod-2 The ranges and the loop:** 4 to 1024 samples per symbol as in `fsk_demod` (B-fsk_demod-2), `track_symbols` 1 to 100000; the loop takes the defaults of the block `symbol_sync`, as no loop parameter is given. The trackers run in `f32` and are flushed (R077); a NaN symbol leaves them unchanged and gives a NaN soft bit. The waiting soft bits and the kernel calls per piece are those of `fsk_demod` (B-fsk_demod-3).
- **B-ook_demod-3 Decision-directed level means after `rtl_433`** (`pulse_detect_package`, the maintainer's choice of reference): after a lead-in of `track_symbols` symbols with peak trackers (`hi = max(v, hi - d (hi - lo))`, `lo = min(v, lo + d (hi - lo))`, the soft bit from the values after the update), a symbol above the threshold is a 1 and moves `hi` by `d` of its distance towards it, any other symbol is a 0 and moves `lo` with the slow step (`OOK_LOW_RATIO`, the ratio of the high and low estimators of `rtl_433`); after more than `track_symbols` equal decisions in a row the other level also moves towards the symbol with the slow step, so the trackers recover from a step of the noise floor. The time constants count symbols, since the boxcar already averages one symbol. The means reach the packet error rate of the ideal fixed threshold; the lead-in starts them without assuming an idle channel.
- **B-ook_demod-4 The threshold is `t = lo + OOK_THRESHOLD (hi - lo)`** below the middle: the envelope of an on symbol (Rician) spreads more in noise than that of an off symbol (Rayleigh), so at the midpoint most errors were a 1 read as 0; `OOK_THRESHOLD` lies in the middle of the measured optimum. The lead-in keeps the midpoint.

## Forms tried

- Peak trackers over the whole stream (commit b7cbbb40): a higher packet error rate than the means.
- The hysteresis of an eighth of the threshold of `rtl_433` (commit b7cbbb40): on symbol decisions it exceeds the eye and raised the packet error rate.
- A timing loop bandwidth of 0.003 (commit b7cbbb40): a burst after silence no longer locks within the 32 preamble bits.
- The threshold 0.40 (commit b7cbbb40): more errors than 0.45.
