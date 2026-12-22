# `nco`

## Contract

- The kernel `oscillate`: one output sample `exp(j 2 pi k phase)` per input sample, `k` the harmonic; the input values are never read, so a NaN clock does not change the output.

## Decisions

- **B-nco-1 Two block types for the four clock types.** `NcoBlock<T>` takes a complex clock (`C32` or `CQ15`, `In = T`) and `NcoRealBlock<T>` a real clock (`f32` or `Q15`, `In = T::Real`); both output `T` and share one description and `NcoConfig`. `Block::In` is one Rust type, and a third generic parameter for the clock could not be inferred in `Block::<T, _>::new(..)` calls.
- **B-nco-2 The strict frequency bound and the start phase.** `|frequency_hz| < fs / 2` strictly, since at `fs / 2` the tone is not defined by its frequency. The start phase is `floor(phase_turns 2^32 + 0.5)` modulo `2^32` (1.0 turn equals 0), and `reset` returns to it, not to 0, so that a reset gap restarts the same signal. `NcoConfig::default()` has 0 Hz although the description requires `frequency_hz`.
