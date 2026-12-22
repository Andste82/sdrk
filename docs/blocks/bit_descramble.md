# bit_descramble

The pair's shared contract and decisions stand in `bit_scramble.md`.

## Contract

- The descrambler gives `x[n] = r[n] ^ r[n - A] ^ r[n - B]`, its register holding the bits it receives.

## Decisions

- **B-bit_descramble-1 The descrambler of the symmetric pair needs no frame reference:** from any start it gives the input of the scrambler after `A` bits, and a wrong bit on the air gives 3 wrong bits (at the bit and `B` and `A` bits later).
- **B-bit_descramble-2 With delays in symbols a quarter turn commutes with the descrambler** (B-bit_scramble-2), so the turn of the carrier loop is resolved by `frame_decode` after it.
- **B-bit_descramble-3 The descrambler runs the element-wise loop of B-bit_scramble-3 in one piece,** as it has no feedback.
- **B-bit_descramble-4 `qam16_receiver` runs the default descrambler** with `x23_x18`, the mirror of B-bit_scramble-4.
- **B-bit_descramble-5 `process_in_place` copies each piece of 256 bits to the stack:** slower than the two-slice `process`; a faster form needs a window of storage the block does not size (the maintainer's decision).
