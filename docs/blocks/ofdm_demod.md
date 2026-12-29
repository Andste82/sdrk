# `ofdm_demod`

## Contract

- The chain `to_lanes` -> `fft` -> `differential_demod` -> `subcarrier_demap` -> `symbol_demap`, bit for bit, one symbol after the other. `shift` of `fft` is off, `lag` is 1, `reset_on_frame` is on and `output` of `subcarrier_demap` is `stream`; every other parameter of the building blocks is a parameter here. `equalize` `none` leaves `differential_demod` out.
- The outputs are the soft bits and, on the port `tags`, the packets of `subcarrier_demap` with their `index` counted in soft bits: that of the first soft bit of the symbol. With a frame and `equalize` `differential` that is one packet per frame, whose tag is the frame-start bit with the index 1.
- Timing: ratio soft bits per frame over the samples of a frame, exact, without the reference symbol of `equalize` `differential`; delay 0. `min_input`: the most input between the ends of two symbols with soft bits. Storage: that of the building blocks, two lane steps and the active carriers of one symbol.

## Decisions

- **B-ofdm_demod-1 Two parameters have names of their own.** `scale` belongs to `fft` and to `symbol_demap`; here they are `fft_scale` and `soft_scale`.
- **B-ofdm_demod-2 The last sample of a symbol stays in the input until its last soft bit is written.** A full output holds the block back without a finished symbol that `reset` or an index mapping would have to know about.
- **B-ofdm_demod-3 What cannot fit is found when the block is built.** With `equalize` `differential` a frame of one kept symbol has no soft bits and is `InvalidParameter` of `frame`. `planar_block` divides the number of active carriers, so every symbol ends with a whole block. The modulus of an `lcg` permutation is `fft_size`; another one is `InvalidParameter` of `permutation`, since the block has no width that could be wrong. The constellations for real samples (`real`, `fsk4`) are `InvalidParameter` of `constellation`, and so is a QAM with `equalize` `differential`, as in `ofdm_mod` (B-ofdm_mod-5): the product of two symbols has the product of their magnitudes, so the levels of a QAM are lost.
- **B-ofdm_demod-4 At most one packet per symbol.** The packet buffer of a flow is sized by the symbol rate, not by the sample rate of the input.
