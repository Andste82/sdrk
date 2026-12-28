# `subcarrier_demap`

## Contract

- The input is in the order of `fft` without `shift`: lane `k mod N` holds the carrier `k` of `-N / 2` to `N / 2 - 1`. The output is the `K` active carriers of every step in the order of the permutation, copied without a change.
- `active` is a list of ranges of carriers, both ends included, without overlap; an empty list means every carrier. `skip_dc` takes carrier 0 out. The active carriers are numbered from 0 in the order of the ranges.
- `permutation`: `none`; `bit_reverse` (`K` a power of two); `table`, output `i` is the active carrier number `table[i]`; `lcg`, the values of `P(0) = 0`, `P(i) = (a P(i - 1) + c) mod modulus` from `keep_min` to `keep_max` without `skip`, in this order, each the carrier `P - modulus / 2`.
- `output` `stream` (`SubcarrierDemapBlock`): `K` samples per step, and packets on the port `tags`. `output` `lanes` (`SubcarrierDemapLanesBlock`): one step of width `K` with the tag of its input step, no packets.
- Storage: a table of `K` lanes, two bytes each.

## Decisions

- **B-subcarrier_demap-1 The packets of `tags`.** A step whose tag has the frame-start bit or the index 0 gives one packet: `index` is the stream index of the first carrier of the step, `data` the tag as four bytes, little-endian. The frame-start bit counts by itself, because a block that takes the first step of a frame as a reference puts the bit on the step after it, whose index is not 0; a frame so gives one packet in either case. Without a frame every tag is 0 and every step gives a packet.
- **B-subcarrier_demap-2 The table is checked when the block is built.** Every permutation names every active carrier once: a table with a number twice or above `K - 1`, and a recursion that keeps other carriers than `active` or one of them twice, are `InvalidParameter` of `permutation`. A gather then reads inside the step without a test that could fail.
- **B-subcarrier_demap-3 The modulus of `lcg` is the width of the input.** Another width means that the `fft` in front does not fit the transmission: the pipeline reports `type_mismatch` at the node, not a wrong parameter.
- **B-subcarrier_demap-4 A step may leave in parts.** While the output has less room than `K` samples, the step stays in the input and the block keeps its place in it. A step with a packet does not begin before there is room for the packet, so a packet never comes after its samples.
