# symbol_sync

## Contract

- `SymbolSyncBlock<T>` (`C32` or `f32`) runs the kernel `symbol_sync` with `SymbolSyncState::new(sps, ted, loop_bw, damping, max_deviation, ted_gain)`, where `sps` comes from `symbol_rate_hz` (B-symbol_sync-1) and the other arguments are the parameters of the same names.
- Its output stream has the nominal rate `symbol_rate_hz` (rounded to 1/1000 Hz); the timing is `Variable` with the exact nominal ratio `symbol_rate / fs` and a delay of 1 input sample.
- A call consumes all input while the output has room (the last 3 samples stay in the history of the kernel) and stops when the output is full; the caller resubmits the rest.
- `restart()` starts the loop again as `reset`; `config()` reads the loop parameters from the state.
- The loop gain is proportional to the signal power, so the input amplitude must be about 1: an `agc` before the matched filter.

## Decisions

- **B-symbol_sync-1 The samples per symbol are an exact fraction.** `symbol_rate_hz` is rounded to mHz with `floor(x 1000 + 0.5)`, the ratio `symbol_rate / fs` is reduced in `u128`, and 2 to 10^6 samples per symbol are checked on that fraction in integers (outside: `OutOfRange` of `symbol_rate_hz` with `min = fs / 10^6`, `max = fs / 2`, `rate_unsupported` in a flow); the kernel gets `sps = den / num` rounded once to `f64` (`SymbolSyncConfig::sps`). So 1187.5 and 2375 Bd are exact, the boundary 2.0 lies exactly where it is, and `sps` is the correctly rounded `fs / symbol_rate` that tests and receivers compute.
- **B-symbol_sync-2 `ted_gain` lies in 10^-6 to 10^6.** The kernel takes any finite positive value; a description needs closed limits, and these cover the detector slopes of every level and `sps` up to 10^6.
- **B-symbol_sync-3 The default `damping` is the literal 0.7071**, not the `f64` nearest to 1/√2: the golden cases use the block defaults, and the difference moves the loop constants in the fifth digit only. `costas`, `psk_demod` and `qam_demod` take the same value.
- **B-symbol_sync-4 `min_input` is `ceil(1.25 sps (1 + max_deviation)) + 3`**: the largest strobe step `1.25 omega` with `omega` at its upper limit, plus the interpolation window, so that a call of that size surely yields a symbol. `map_index` keeps the default of the `Block` trait with the nominal ratio: the strobe positions depend on the loop and are not known before the call.
