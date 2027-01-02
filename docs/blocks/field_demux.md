# `field_demux`

## Contract

- Soft bits and packets with the frame starts in, the soft bits of the fields out, in the order of their offsets. `index` of a packet counts the soft bits of port a. No kernel.
- The bits before the first start are dropped; behind a frame the next one begins at once. A start inside a frame cuts it. `every` counts the frames from the first start, and anew from a start that cuts a frame: the receiver has found the frames again, and how many lie between is not known.
- `offset` and `length` take the next frame.

## Decisions

- **B-field_demux-1 The frame starts are packets on a port of their own.** They come from the block that knows the frames (`subcarrier_demap`) at the sample they belong to, so the block searches nothing and follows a receiver that loses and finds its lock.
- **B-field_demux-2 A cut frame is filled with erasures.** The missing bits of its fields leave as `0.0`, so every frame gives the same number of bits, and a decoder that counts blocks keeps its boundaries without a reset.
- **B-field_demux-3 Runtime offset and length for all fields together.** A sub-channel has the same place in every part of a frame, so one pair of numbers moves it; fields that move on their own need a block each.
