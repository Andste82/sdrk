# `bitfield_parse`

## Contract

- Packets of bytes in (the most significant bit first), packets of JSON text out: one flat object per element of the innermost repetition of the description table, with the fields of the levels around it, at most 256 bytes, the index and the flag `CRC_OK` of the input packet. Packets with `CRC_FAIL` are skipped. No kernel.
- The elements of a table and their kinds: `sdrk_proto::bit_fields`. A value without a case and bytes behind the last element leave as `raw` in hexadecimal; an element that ends before its last bit, goes beyond the bytes around it or does not fit into a text leaves as `raw` with `error`, and the walk goes on behind the element with a length of its own around it.
- The block keeps nothing from one packet to the next. A packet whose texts do not fit into the output is parsed again at the next call, behind the texts that are written.

## Decisions

- **B-bitfield_parse-1 Tables are `const` Rust data.** A message needs a table and no code, no parser of a table format runs on the target, and the compiler checks the types of the elements. A flow names a table of the list `TABLES`; a Rust caller can give any other.
- **B-bitfield_parse-2 What the table does not know is passed on.** Reserved values and new extensions reach the reader as `raw`, so a table can be extended from a recording of its output, and a damaged element does not hide the ones behind it.
- **B-bitfield_parse-3 One text per element, complete in itself.** The texts have a bounded length whatever the length of the list, and a reader needs no state to know where an element belongs.
- **B-bitfield_parse-4 No comparison with the tables before.** What counts as a change depends on the protocol (repetition, versions, announced changes), so the block writes every element each time it arrives, and the controller of the protocol reports the changes (`DabService`: `DabEvent::Changed`).
