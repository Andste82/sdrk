# additive_scramble

`additive_scramble` and `additive_descramble` are a symmetric pair; what they share stands here.

## Contract

- No kernel, no storage. The sequence of a Fibonacci register `sdrk_proto::lfsr::Lfsr` (`degree`, `taps` and `seed`, by default `x^9 + x^5 + 1` with all stages 1) added modulo 2: on byte packets 8 sequence bits per byte, the first the most significant bit; on `f32` soft bits the sign of every value whose sequence bit is 1 flips (`0 − v`: an erasure stays `0.0`, the magnitude stays). Both kinds do the same operation, which is its own inverse; packets keep their index and flags.
- A protocol chooses its register in its own module and writes it into the parameters with `AdditiveScrambleConfig::set_register` (`sdrk_proto::dab::energy_dispersal`, `sdrk_proto::dvb::energy_dispersal`); the kinds offer no register by protocol name.
- `restart` `block`: the register restarts at every block, on packets each payload (its fragments, R129, are one block; a packet with another index than the open payload starts a new one, so a lost last fragment costs only its own payload) for `block_bytes` 0 or every `block_bytes` bytes counted across the packets, on soft bits every `block_bits` values (0: never); `never`: it runs from the start or the last `reset` on.

## Decisions

- **B-additive_scramble-1 Bytes that pass the scrambler, with the register running over them:** `skip_bytes` of every `skip_period` bytes of a block pass unchanged; the register starts with the first byte it scrambles and runs over every byte after it. This is the energy dispersal of DVB-T (EN 300 744 clause 4.3.1: `block_bytes` 1504, `skip_bytes` 1, `skip_period` 188, the sync bytes not scrambled while the sequence goes on). The inversion of the first sync byte of the 8 packets is part of the transport multiplex adaptation, not of the scrambler.
- **B-additive_scramble-2 One kind per direction on both inputs:** the input type decides between the byte form and the soft-bit form (`AdditiveScrambleBlock`, `AdditiveScrambleRealBlock`), as the protocol needs it: DAB descrambles the decoded bytes of `viterbi`, a soft-bit stream can be descrambled before the decoder.
