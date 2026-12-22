# `ddc`

## Contract

- The fused kernel `ddc`: `rotate` with `Nco::new(-frequency_hz, fs)` at the input rate, so a signal at `+frequency_hz` moves to 0 Hz, then `fir_decimate` by `decimation`, through a scratch buffer of `max_chunk` samples. The taps are the low-pass designed at the input rate, quantized per tap to the sample type; `param` reads the cutoff and transition in use.

## Decisions

- **B-ddc-1 The loop, the reset and the minimum input.** `process` calls the kernel until the input is used up or a call consumes nothing; `reset` also restarts the oscillator phase, since a reset that keeps the phase makes the output after a gap depend on the history ("reset equals fresh"); `min_input` is `decimation`.
- **B-ddc-2 A frequency change acts from the next sample.** A change at input sample `n` advances the oscillator of sample `n` with the old frequency (the behaviour of `Nco::set_frequency`), so the output equals the block split by hand at `n` bit for bit, and the pipeline reports the change at output `ceil(n / decimation)`.
