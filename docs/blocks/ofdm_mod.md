# `ofdm_mod`

## Contract

- The chain `symbol_map` -> `subcarrier_map` -> `differential_mod` -> `ifft` -> `from_lanes`, bit for bit, one OFDM symbol after the other. `modulation` `coherent` leaves `differential_mod` out. `ofdm_demod` with the same parameters (`equalize` `differential` for `modulation` `differential`, `none` for `coherent`) gives the soft bits back as far as B-ofdm_mod-3 says.
- Fixed: `shift` of `ifft` is off, `differential` of `symbol_map` is off and its `variant` is `plain`. `fft_size` goes to `from_lanes` and `subcarrier_map`, and `frame_len` follows from `frame`. Every other parameter of the building blocks is a parameter here under its own name.
- Timing: ratio samples of a frame over its soft bits, exact, `Variable` with a frame or a reference symbol; delay 0. `min_input`: the soft bits of a symbol. A soft bit maps to the first sample of its OFDM symbol; the samples of a symbol lie spread over its soft bits, silence and the reference symbol at the first soft bit of the symbol behind them. Storage: that of the building blocks, the active carriers of one symbol, two lane steps, and a third with `modulation` `differential`.

## Decisions

- **B-ofdm_mod-1 `frame_len` is derived, not a parameter.** `frame` already says how many symbols a frame has; with `start` `reference` the first kept one is the reference, the others carry bits. A second number could only contradict it, and `ofdm_demod` has none either.
- **B-ofdm_mod-2 `differential` and `variant` of `symbol_map` are not parameters.** They act from symbol to symbol of the stream, which here is from carrier to carrier, and `ofdm_demod` has no counterpart. Differential modulation from one OFDM symbol to the next is `modulation`.
- **B-ofdm_mod-3 With `start` `ones` the first symbol of a frame carries bits that `ofdm_demod` does not give.** Its receiver takes the first kept symbol of a frame as the reference. `start` `reference` sends one there and loses nothing.
- **B-ofdm_mod-4 The last soft bit of a symbol stays in the input until its last sample is written.** A full output holds the block back without a finished symbol that `reset` or an index mapping would have to know about.
- **B-ofdm_mod-5 What cannot fit is found when the block is built.** `start` `reference` with `modulation` `coherent` is `InvalidParameter` of `start`, a reference without `fft_size` values one of `reference`, and a frame whose only kept symbol is the reference one of `frame`. `planar_block` divides the number of active carriers, so every symbol ends with a whole block.
- **B-ofdm_mod-6 Without a frame the reference symbol is sent once.** It precedes the first symbol after the construction or a `reset`; the nominal ratio leaves it out, the index mapping counts it.
