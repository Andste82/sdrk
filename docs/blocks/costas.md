# costas

## Contract

- Runs the kernel `costas` on one `C32` sample per symbol with `CostasState::new(constellation, loop_bw, damping, max_offset)`; ratio 1, delay 0, no storage; a call takes `min(input, output)` symbols.
- The control calls of a composite: `set_frequency(f64)` (the integrator as `f32`, clamped to `max_offset`, NaN gives 0, the phase and the lock detector kept) and `restart()` (as `reset`); `config()` reads the configuration from the state.

## Decisions

- **B-costas-1 The parameters are those of the kernel.** `constellation`, `loop_bw`, `damping` and `max_offset`, all build parameters, with the names and ranges of `CostasState::new`; the default `damping` is the literal 0.7071 of B-symbol_sync-3.
- **B-costas-2 The constellations of `symbol_map`.** Its `constellation` takes the list of `symbol_map`, one constant: names and indices cannot drift; `qam256` and `qam1024` at 5 and 6.
