# equalize

## Contract

- Runs the kernel `equalize` on one `C32` symbol per sample with `EqualizeState::new(weights, history, EqParams { .. })` from `taps`, `feedback_taps`, `constellation`, `mu_cma()`, `mu_dd`, `cma_symbols()` and `phase_bw`; the step sizes as `f32`. A call takes `min(input, output)` symbols. Timing: ratio 1, delay `(taps - 1) / 2` symbols. Storage: the `taps + feedback_taps` weights, then the history of as many values.
- `mu_cma` and `mu_dd` are runtime parameters, applied from the next symbol and kept by `reset`.
- The control calls of a composite forward to `EqualizeState`: `set_frequency(f64)` (the frequency integrator of the tracker as `f32`), `set_phase(u32)` (its phase in units of `2^-32` turn), `set_phase_bw(f64)` (its bandwidth, the phase and the frequency kept), `restart()` (as `reset`) and `weight_energy()` (`sum |w|^2`, 1 for the start weights).
- Its chain position: after `symbol_sync` and before `costas` (B-psk_demod-9).

## Decisions

- **B-equalize-1 The parameters of the block are those of the kernel.** The weights come first, then the history, from the storage; `taps` must be odd (an even count inside 3 to 63 is `InvalidParameter`, as the PSK orders that are none, `invalid_value` in a flow); `cma_symbols` is an `I64` from 0 to 4294967295 whose largest value, the sentinel of the kernel, means CMA only, so no second parameter is needed; the constellation names are those of `symbol_map`. `sdrk-blocks` re-exports `EqConstellation` and `EqMode`.
- **B-equalize-2 The defaults** `mu_dd` 0.02 and `phase_bw` 0.02, and for the circular constellations `mu_cma` 0.05 over 1000 blind symbols, chosen by measurement on the output of `symbol_sync` through the multipath channels of the tests; they lie in liquid-dsp's range. The switch from the blind mode to decisions is a fixed symbol count, as in GNU Radio and MATLAB.
- **B-equalize-3 The square grids.** `qam16` to `qam1024` decide with the grid decision of `Qam`, which the reference uses too.
- **B-equalize-4 The constellations of `symbol_map`.** Its `constellation` takes the list of `symbol_map`, one constant: names and indices cannot drift; qam256 and qam1024 at 5 and 6.
- **B-equalize-5 The blind start is derived from the constellation.** `mu_cma` and `cma_symbols` are `Option`s in `EqualizeConfig`: `None` takes `EqualizeConfig::blind_start` of the constellation, which `mu_cma()` and `cma_symbols()` give; the descriptions have no static default, and `config()` keeps a default unset, so a rebuild with another constellation takes the defaults of that one. A derived default belongs to the building block that uses it; with one static default a flow with `qam1024` would get a blind start that does not converge.
- **B-equalize-6 No measured switch to the decision mode.** The switch stays the count `cma_symbols`: a measured switch cost cycles of `equalize` at every order for a gain at 256-QAM only, and the multi-modulus start of the square grids removed the false states it was to prevent.
