# symbol_demap

## Contract

- Soft bits, positive for a 1, each the `f32` product with `scale` (rounded once to `f32`), the first bit the most significant:
  - `real` (`f32`): `scale x`; `bpsk`: `scale re`;
  - `qpsk`, `qam16` to `qam1024`: the kernel `qam_soft_bits` per axis (`qpsk` in the grid units of every square QAM, so an ideal point gives `+-scale`);
  - `8psk`: the max-log soft bits of B-symbol_demap-3 for the Gray table `000 -> 0, 001 -> 1, 011 -> 2, 010 -> 3, 110 -> 4, 111 -> 5, 101 -> 6, 100 -> 7` (`PSK8_GRAY`, shared with `psk_mod`) of the points `exp(j (2 pi k / 8 + pi / 8))`;
  - `fsk4` (`f32`, the levels of `fsk_mod`): `scale (-v)`, then `scale (|v| - 2/3)`.
- `invert` negates every soft bit: the bits 0 and 1 of the constellation change places, a soft bit above 0 still means a 1.
- `bit_order` `planar` (`qpsk`): per block of `planar_block` symbols first the soft bits of the real parts, then those of the imaginary parts, the same values as `interleaved`. `bpsk` has one bit per symbol and is unchanged; every other constellation is `InvalidParameter` of `bit_order`, `qpsk` without a `planar_block` `InvalidParameter` of `planar_block`.
- A call takes `min(input, output / bits_per_symbol)` whole symbols; no state, no storage. `planar` with `qpsk` holds the soft bits of the imaginary parts of one block, writes single soft bits and begins a block after `reset`; its index mapping goes to the soft bit of the real part, the first one of the symbol.

## Decisions

- **B-symbol_demap-1 One generic block.** `SymbolDemapBlock<T>` with `T` `f32` or `C32` (`SymbolDemapElem`), not one block per constellation: the `Block` trait fixes the input type per type, so the type is a parameter and a constellation that does not take `T` is `InvalidParameter` of `constellation` (`invalid_value` in a flow). One `f32` product per bit is the cheapest exact map and makes the soft bits bit-reproducible.
- **B-symbol_demap-2 `scale` lies in 10^-9 to 10^9.** A positive lower limit keeps the sign of the soft bit (0 or a negative scale would zero or invert every bit), and 10^9 covers the log-likelihood factor `2 / sigma^2` down to sigma of about 4.5e-5.
- **B-symbol_demap-3 The 8PSK soft bits.** For bit `i`, `scale ((m0 - m1) * 0.25)` with `m0` (`m1`) the smallest squared distance `dr dr + di di` to the `f32` points whose bit is 0 (1); each minimum starts at the first point of its set in index order and takes a later one only when `d < m`, so a tie keeps the lower index and NaN propagates. An infinite symbol gives `inf - inf`, a NaN soft bit: it follows from the max-log formula and is documented instead of special-cased.
- **B-symbol_demap-4 The option is named `8psk`**, as the specification writes it; a choice option may begin with a digit (they are JSON strings, not identifiers), while parameter and kind names keep snake case without one.
- **B-symbol_demap-5 The choice starts with the constellations of `symbol_map`** at their indices (B-symbol_map-4), then `real` (7) and `fsk4` (8), so that one name has one index in every block (one name, one meaning) and `qam_demod` passes its `constellation` unchanged.
- **B-symbol_demap-6 With `planar` the last symbol of a block stays in the input until its last bit is written.** The second half of a block then leaves the block while there is input, and nothing finished waits for the next push. The block needs the room of one soft bit, not of a whole block, so it runs with any buffer.
- **B-symbol_demap-7 A mapping with the bit 0 at the positive level is `invert`, not a constellation of its own.** `qpsk` puts the bit 1 there, some transmissions (DAB for example) the bit 0; the two differ by the sign of every soft bit. `invert` puts the sign into `scale` once per call, so it costs nothing, and it serves every constellation; `symbol_map` has the same parameter.
- **B-symbol_demap-8 The kernel is not used for `planar`.** `qam_soft_bits` writes the two bits of a symbol side by side; the planar order takes the same two products per symbol straight to their places. The soft bits are the same bit for bit.
