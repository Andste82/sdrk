# hdlc_encode

## Contract

- No kernel. Every packet is one HDLC frame of `sdrk_proto::hdlc` (AX.25): `preamble_flags` flags `0x7E`, the payload and its FCS (CRC-16/IBM-SDLC, `sdrk_proto::crc::crc16_ibm_sdlc`, low byte first, computed once per frame) with a 0 stuffed after every five 1s, then `tail_flags` flags; bytes least significant bit first, one sample of +1.0 or -1.0 per bit.
- With `nrzi` a 0 changes the level and a 1 keeps it; the level starts at -1.0 and runs on across frames and idle flags. Idle calls send flags whose bit phase continues across calls.
- Timing `Source` with the ratio `hdlc::max_bits(256, preamble_flags, tail_flags)` samples per packet, delay 0.

## Decisions

- **B-hdlc_encode-1 At least one flag on each side and bounded counts:** `preamble_flags` 1 to 1024, `tail_flags` 1 to 64, so every frame opens and closes and the ratio, and with it the pipeline buffers, stays bounded. An idle call drops a frame in progress, and a packet of fewer than 2 bytes is `Proto` when it is the first packet of a call (otherwise the call stops before it), as in `frame_encode` (B-frame_encode-1).
