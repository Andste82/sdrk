# qam_mod

## Contract

- `symbol_map` (its `constellation`: `qpsk`, `qam16`, `qam64`, `qam256` or `qam1024`) then `pulse_shape` (`QamModConfig::pulse()`), as a `Chain` whose buffer holds `QAM_MOD_CHUNK` (256) symbols; a call cuts input and output to `min(input / bits, output / sps)` whole symbols before the chain, so a lone bit waits for the next call (`min_input` the bits per symbol).
- `QAM_MOD_PARAMS`: stage `0` `symbol_map` (`constellation`), stage `1` `pulse_shape` (`samples_per_symbol`, `rolloff`, `span`).
- Timing: constant ratio `sps / bits`, delay `span bits / 2` input samples, reported unreduced.
