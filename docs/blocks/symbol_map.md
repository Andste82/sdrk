# symbol_map

## Contract

- Soft bits to one `C32` point per symbol, no pulse shaping: `> 0` is a 1, NaN a 0, the first bit the most significant.
- `bpsk`, `qpsk` and `8psk` give the sixteen constant `f32` points at multiples of `pi / 8` (B-psk_mod-3), 8PSK with the Gray code `PSK8_GRAY` of `symbol_demap`; `qam16` to `qam1024` the points of `Qam` (`sdrk_core::kernels::constellation`).
- `differential` keeps the phase as a multiple of `pi / 8` (modulo 16), advanced by the phase of the mapped symbol from the start phase 0; a counter in the struct, which `reset` sets to 0. `variant` `pi4` takes the phase steps of pi/4-DQPSK (B-psk_mod-3).
- `validate` checks the combination: `differential` needs `bpsk`, `qpsk` or `8psk`, otherwise `InvalidParameter` of `differential`; `pi4` needs `qpsk` with `differential`, otherwise `InvalidParameter` of `variant`.
- `invert` swaps the bits 0 and 1 before the mapping, the counterpart of `invert` of `symbol_demap` (B-symbol_demap-7).
- `bit_order` `planar` with `qpsk` reads blocks of `2 planar_block` bits, the bits `b0` of all symbols of the block and then their bits `b1`: the order that `symbol_demap` writes with the same parameters. The points are those of the interleaved order with the same options. `bpsk` has one bit per symbol and is not affected; with any other constellation, and with `qpsk` and `planar_block` 0, `validate` fails as for `symbol_demap`.
- A call takes `min(input / bits, output)` whole symbols; with `planar` it reads the first half of a block without any room in the output, and each bit of the second half gives a symbol.
- Storage: none; with `planar` and `qpsk` four bytes per symbol of a block.

## Decisions

- **B-symbol_map-1 Enums of its own.** `SymbolMapConstellation` (`bpsk`, `qpsk`, `8psk`, `qam16`, `qam64`, `qam256`, `qam1024`) and `SymbolMapVariant` (`plain`, `pi4`), not those of `symbol_demap` and `psk_mod`: `real` and `fsk4` have no transmit mapping and `offset` is `iq_offset`, not a mapping, and a choice that lists only valid names lets the schema reject the others.
- **B-symbol_map-2 One lookup per symbol.** The kind cost is one table lookup per symbol; the kind takes `f32` input only (`type_mismatch` otherwise).
- **B-symbol_map-3 One type for the `constellation` of every composite.** The configurations of `psk_mod`, `psk_demod`, `qam_mod`, `qam_demod`, `qam_frame_encode` and `qam_frame_decode` take `SymbolMapConstellation` and list its whole choice; a value outside a block's set is `InvalidParameter` of `constellation` (`invalid_value` in a flow). The building blocks get it through `From<SymbolMapConstellation>` for `CostasConstellation`, `EqConstellation` and `SymbolDemapConstellation`: a choice is an index into its list, so a value passes unchanged only where the lists agree at every index.
- **B-symbol_map-4 `qam256` and `qam1024` at the indices 5 and 6**, in `symbol_map` and with it in every composite that takes its choice; `costas` and `equalize` take the list of `symbol_map` (one constant), so names and indices cannot drift.
- **B-symbol_map-5 The dense grids are computed per axis.** For `qam256` and `qam1024` the first half of the soft bits gives the Gray code of the in-phase level and the second half that of the quadrature level, each looked up in a table of the levels by Gray code (built at compile time from `Qam`); the same bits as the point table, faster on every core model but one, and without the 10 KiB of point tables in the block. `qam16` and `qam64` keep the point table.
- **B-symbol_map-6 `qpsk` is the 4-QAM grid.** The points of `symbol_map` `qpsk` and of `equalize` `qpsk` are those of `Qam::Qpsk` bit for bit, so one name keeps one meaning in the PSK and the QAM blocks.
- **B-symbol_map-7 `planar` holds the first half of a block only.** A bit `b1` stays in the input until its symbol has room, so the ratio is one symbol per two bits over a whole block and no finished symbol waits. A bit maps to its symbol, so the index mapping goes back at the middle of a block. The symbols of a block lie evenly over its bits as in the interleaved order: each takes a bit of either half, so neither bit alone says when it is sent, and a block that reads the symbols sees them at an even pace. The time behind it is then exact at the start of every block.
