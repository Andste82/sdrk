# `dab_fic_decode`

## Contract

- The soft bits of the transmission frames of DAB mode I and the frame starts in, the groups (FIGs) of the fast information channel as JSON text out, by the table `dab_fib` of `bitfield_parse`.
- `field_demux` cuts the channel out of the frame; each of its 4 blocks is quantised as in `viterbi` with its default `scale`, depunctured (`sdrk_proto::dab::fic`), decoded by the kernel `viterbi_zero_tail` and descrambled from the start of the register. Only an information block (FIB) whose CRC is correct is parsed.
- The index of a packet is the soft bit at which its block of the channel begins, so a reader knows the part of the frame (CIF) it belongs to. While packets wait for room, the last soft bit read is not reported as consumed, so a caller comes again at the end of a stream.

## Decisions

- **B-dab_fic_decode-1 The steps behind the cut run on a whole block, without the blocks `depuncture`, `viterbi` and `additive_descramble`.** The length of a block is fixed, so their queues, packets and runtime parameters would only take room: with them the composite `dab_demod` does not stay within the size of a composite block. The kernel, the quantiser, the puncturing and the register are the same code as in those blocks.
- **B-dab_fic_decode-2 The groups leave every time they are sent.** `DabService` keeps the ensemble and reports the changes.
