# hdlc_decode

## Contract

- No kernel. One soft bit per sample (above 0 is a 1), NRZI-decoded with `nrzi` against a previous level that starts low after construction and `reset`, feeds `sdrk_proto::hdlc::Decoder`: a flag opens a frame, the next flag closes it and opens the next, a stuffed 0 is removed, seven 1s abort. A frame of 2 to 256 payload bytes with a matching FCS is a packet without its FCS with `CRC_OK`; with `emit_bad` a frame of valid length with a wrong FCS also, with `CRC_FAIL`; anything else between two flags is dropped.
- `index` is the input index of the first bit after the opening flag, since construction or `reset`.
- Timing `Packets { max_per_input: 1/40 }` (8 flag bits and 4 bytes with a shared flag), delay 0.

## Decisions

- **B-hdlc_decode-1 The per-sample loop is generic over `nrzi`,** so the hot loop has no branch on it. A call stops right after the bit that fills the last output slot and consumes nothing without room, as in `frame_decode` (B-frame_decode-1).
