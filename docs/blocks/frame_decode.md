# frame_decode

## Contract

- Every sample is sliced (`> 0` is a 1; 0, negative values and NaN are 0) and fed to `sdrk_proto::frame::Decoder` (`normal`; `both` with `with_both_polarities`) or `sdrk_proto::frame::RotatingDecoder` (`four`). A frame with a matching CRC is a packet with `CRC_OK`; with `emit_bad` a frame with a wrong CRC also, with `CRC_FAIL`. With `whitening` `pn9` every byte after the sync word is de-whitened when it is complete, before the length is read and the CRC checked.
- `index` is the input index of the first sync word bit since construction or `reset`.
- Timing `Packets { max_per_input: 1/56 }` (the shortest frame without preamble has 56 bits), delay 0.

## Decisions

- **B-frame_decode-1 No packet is lost and the cut of the stream does not matter.** A call that fills the last free output slot stops right after the bit that completed that packet, and a call without output room consumes nothing; `min_input` is 1. After every frame the decoder hunts again with 32 fresh bits, so a call of `n` samples completes at most `ceil(n / 56)` packets. The threshold at 0 is the natural slicer of `±1` soft bits, and NaN must not panic.
- **B-frame_decode-2 No SIMD:** the block feeds the bit-serial `frame::Decoder`, whose `push_bit` is `#[inline(always)]`, so that the decoder costs no call per bit in a binary that also holds the decoder entry.
- **B-frame_decode-3 `rotations` `both` tries the normal sync word first, then the inverted word** with the same `max_sync_errors`; the bits of a frame found inverted are inverted before they are read, and the polarity is found anew for every frame. This resolves the 180 degree ambiguity of a coherent `psk_demod`; the decoder is the place that knows the hunt.
- **B-frame_decode-4 `four` is a decoder type of its own,** and the block runs one bit loop per decoder type, chosen once per call, so `normal` and `both` keep their cost. The bits are grouped into symbols counted from the first bit after construction or `reset` (the symbol clock of the demodulator in front); a symbol is read when its last bit arrives, and its four inverse quarter turns (`sdrk_proto::frame::rotate_group`, tried in the order 0, 1, 2, 3) feed four hunting registers, the first with the sync word wins; the frame is read under that inverse turn, and the packet flags carry the turns in bits 16 and 17 (`ROTATION_MASK`, `rotation_of`), so `CRC_OK` alone still means turn 0; `normal` and `both` report none. A soft bit is inverted on its hard bit (a soft bit of exactly 0 becomes a 1). `rotate_group` repeats `sdrk_core::kernels::constellation::rotate_symbol` because `sdrk-proto` depends only on `sdrk-io` (R055).
- **B-frame_decode-5 One block for `normal`, `both` and `four`; no separate block for one level:** no level with a core model got slower, and a block for one level would split the kind.
- **B-frame_decode-6 `four` takes the bits per symbol from `constellation`** (the names of `symbol_map`), the same name the demodulator in front takes, so no composite converts a value; it needs a square constellation, otherwise `InvalidParameter` of `constellation`. `rotations` stays a parameter beside it, as the constellation does not decide it: a differential link needs `normal`, a coherent BPSK link `both`, and the flow `qpsk_receiver` keeps `both` behind a coherent QPSK `psk_demod`.
- **B-frame_decode-7 `four` takes symbols of up to 10 bits** (`qpsk`, `qam16`, `qam64`, `qam256`, `qam1024`); the rotation map works over the bits per axis.

## Forms tried

- The rule of `four` checked inside `Decoder::push_bit` (commit d07f773d): the plain decoder lost the register promotion of its state; not taken.
