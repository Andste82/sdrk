# frame_encode

## Contract

- Every packet is one frame of the test framing of `sdrk_proto::frame` (`frame::encode_bytes`, with `whitening`), one output sample per bit, most significant bit first: `+1.0` for 1, `-1.0` for 0.
- The idle signal between frames: `zero` 0.0, `preamble` the alternating bits of `0x55` (`-1, +1, ...`) and `pn9` the PN9 bits (B-frame_encode-5); `preamble` and `pn9` run on across calls and restart at `reset`.
- Timing `Source` with the ratio `8 (preamble_bytes + 260)` samples per packet (the longest frame), delay 0. The output rate is the `rate_hz` of the packet input.

## Decisions

- **B-frame_encode-1 A packet is consumed after the last sample of its frame.** A frame cut by a full output continues in the next call, which starts with the same packet; a call with an empty input is idle: it drops a frame in progress and fills the output with the idle signal (the pipeline makes such calls in pull mode only). A payload above 253 bytes is `Proto(TooLong)` when it is the first packet of a call, otherwise the call stops before it. The caller resubmits unconsumed input, so no bit is stranded and no packet is lost; an error after other packets would lose their samples.
- **B-frame_encode-2 The frame of the current packet is built once as packed bytes** in the state of the block and written as whole bytes from a 16-entry nibble table (two copies of four samples per byte). The work per sample is a store, and a table copy is its vector form.
- **B-frame_encode-3 Port `a` reads only a packet input of the pipeline**, never the packets of a decoder (`type_mismatch` at the edge). The output rate is the `rate_hz` of a packet input, and a decoder's packet stream has only a nominal rate in the clock domain of the receiver. A relay reads the decoder's packets out and pushes them into a packet input with its own `rate_hz`.
- **B-frame_encode-4 `idle` `pn9` is a random idle signal**, on which the timing loop, the frequency acquisition and the blind equalizer of a QAM or PSK receiver keep training; `zero` and `preamble` are one constant symbol. The QAM flows use it.
- **B-frame_encode-5 The `pn9` idle signal never starts a frame.** It sends the bytes of `sdrk_proto::whiten::pn9_byte` from the seed `0x1FF` (`FF E1 1D 9A ...`); its position continues from one idle gap to the next (frames in between do not move it) and is set to 0 only by `reset`. Over its period it differs from the sync word in at least 6 bits at every position, for both polarities and for the four rotations of `frame_decode` at 2, 4 and 6 bits per symbol and every symbol phase, so it starts no frame even with `max_sync_errors` 4.
- **B-frame_encode-6 `qpsk_transmitter` and `gfsk_transmitter` keep the idle `preamble`.** `pn9` delivered no more packets in the QPSK loop, whose Costas loop and Gardner detector run on the constant idle symbol, and the GFSK frequency acquisition is specified on the `0x55` preamble.

## Forms tried

- The bit iterator `FrameBits`, one bit per sample (commit 4b36dd20): several times slower than the byte table.
- A byte table `[[f32; 8]; 256]` (8 KiB, commit 4b36dd20): its `const fn` exceeds the stack limit of R061.
