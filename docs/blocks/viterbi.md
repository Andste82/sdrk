# viterbi

## Contract

- The kernel `viterbi` (`viterbi_zero_tail`, `docs/kernels/viterbi.md`) and `convolutional_encode`, through `sdrk_kernels::Sdrk`; the quantiser `convert_out_real`.
- `f32` soft bits in (above 0 is a 1, `0.0` an erasure), `block_bits` values per block, the `n` outputs of every step in order, counted from the start or the last `reset`. Every block is quantised into the storage as it arrives (`scale`, K-viterbi-4) and decoded by one call of the kernel when it is full; the decoded bits without the `k − 1` tail bits leave as bytes, most significant bit first, the last byte filled with 0 bits.
- One packet per block with the input index of the first soft bit of the block; a payload above 256 bytes leaves as fragments of the same index, every one but the last flagged `CONTINUED` (R129). `CORRECTED` when the re-encoded path differs from the sign of a received soft bit that is not an erasure. Reading 0 `margin`: the margin of the last block.
- `code`: `k5_r4`, `k7_r2`, `k7_r4` (named by constraint length and rate, their generators held by the block: `k5_r4` `1 + D + D^4`, `1 + D^2 + D^3 + D^4`, `1 + D + D^2 + D^4`, `1 + D + D^3 + D^4`; `k7_r2` `ConvCode::K7_R2`; `k7_r4` `1 + D^2 + D^3 + D^5 + D^6`, `1 + D + D^2 + D^3 + D^6`, `1 + D + D^4 + D^6`, `1 + D^2 + D^3 + D^5 + D^6`; a test checks them against the mother codes `sdrk_proto::tetra` and `sdrk_proto::dab` choose); `termination` `zero_tail`. `block_bits` and `scale` are runtime parameters; a new value takes the next block (a block is quantised with one scale), `block_bits` at most `max_block_bits` (the storage). While packets of a block wait for output room, no input is taken. Timing `Packets` with the fragments of a block per `block_bits` input values.

## Decisions

- **B-viterbi-1 Soft bits stay streams, decoded bytes are packets.** A block of `N` soft bits is the next `N` values of the stream, so no soft bit travels in a packet and the depuncturer and the deinterleaver in front stay stream blocks; the decoded block is a unit of the protocol above and leaves as one packet (or its fragments).
- **B-viterbi-2 One kernel call per block:** the block quantises into its own `i8` storage while the block fills, then decodes it at once, so the cost per decoded bit is that of the kernel plus the re-encoding and the packing, independent of how the stream is cut.
- **B-viterbi-3 `CORRECTED` by re-encoding:** the decoder corrected a bit when the code word of the decoded path differs from the hard decision of a received value; erasures do not count. This needs one `convolutional_encode` per block and no state of the kernel.
