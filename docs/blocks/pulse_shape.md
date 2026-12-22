# pulse_shape

## Contract

- Interpolates `C32` symbols by `samples_per_symbol` with the kernel `fir_interpolate` and the `span sps + 1` taps `rrc(rolloff, sps, span) sqrt(sps)` (`design::rrc` in `f64`, each tap rounded once to `f32`), so that the matched filter of `pulse_match` and `psk_demod` gives amplitude 1 at the symbol centres; `span` follows from the number of taps.
- A call fills as much of the output as the input allows (a symbol may be split across calls). Timing: constant ratio `sps`, delay `span / 2` input symbols. Storage: the taps, then the history of `ceil((span sps + 1) / sps)` symbols.

## Decisions

- **B-pulse_shape-1 The interpolation of the modulators as a building block.** `PulseShapeBlock` holds the kernel state of `fir_interpolate` and the roll-off, with the design of `psk_mod` and `qam_mod` moved into it (derived values belong to the building block that uses them): the output of both composites stays bit-identical. Its descriptions of `samples_per_symbol`, `rolloff` and `span` are those of `qam_mod` and `qam_frame_encode`; `psk_mod` keeps its own texts with the same ranges. The composites still cut to whole symbols before it.
