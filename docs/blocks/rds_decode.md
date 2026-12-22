# `rds_decode`

## Contract

- Every sample is sliced (`> 0` is a 1, NaN a 0) into a 26-bit register, and its syndrome is updated per bit with `S' = x S + b x^325 + v25 x^351 mod g(x)` (`x^325 mod g = 0x31B`, `x^351 = x^10 mod g = 0x1B9`, `v25` the bit that leaves the register), which equals `sdrk_proto::rds::syndrome` of the register.
- Search: the valid offset and information word of each of the last 26 bit positions are kept in a ring; a valid block whose offset may follow the one 26 bits before (A B C-or-C' D A) synchronizes. Synchronized: a block is read every 26 bits; more than `max_bad` invalid blocks in the window of the last 50 end the synchronization.
- A group leaves as a packet of 8 bytes (A, B, C, D big-endian) with the validity of the four blocks and `VERSION_B` when the third block matched C'; `index` is the input index of the first bit of block A. The pipeline kind is a packet decoder like `frame_decode`: a `PacketOutNode` with `Packets { max_per_input: 1/104 }`, one packet per group.

## Decisions

- **B-rds_decode-1 A private decoder.** The block synchronization is a private type of `sdrk-blocks`; `sdrk_proto::rds` keeps what a decoder and an encoder share (checkwords, syndromes, offsets, the group and text logic). It is a few lines of state on `Offset::from_syndrome` with a single user, and a public decoder would be API to keep stable without a second caller.
- **B-rds_decode-2 The validity window starts at the synchronization.** It is cleared when the decoder synchronizes; otherwise the invalid blocks of a dropout would end the new synchronization at once.
- **B-rds_decode-3 A group needs its block A.** A group is output only if its block A was read at its position since the synchronization: synchronizing on A B keeps A, on D A starts the group with that A, on B C or C D drops the partial group; a group without block A would carry an unknown PI. `VERSION_B` is what the syndrome of the third block shows (C or C'), independent of block B.
- **B-rds_decode-4 The syndrome step per bit.** The recurrence takes 4 to 6 operations per bit instead of 26 row XORs; it follows from `syndrome(v) = v(x) x^325 mod g`.
- **B-rds_decode-5 No SIMD code of its own.** A bit-serial GF(2) recurrence at 1187.5 bit/s; a SIMD form would need several independent streams that one RDS signal does not have. The per-bit path (shift, syndrome step, countdown) is inlined into the block loop, the block ends and the search are separate functions.
