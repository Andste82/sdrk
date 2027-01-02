# `frame_clock`

## Contract

- Packets in, of which only the index (the start of a frame) is read; one packet of JSON text per period out, for a frame that is missing with `predicted` true at the expected start. After more than `max_misses` missing frames or a start beside the grid a packet with `lost` true, then a new grid. No kernel.
- The expected start is the average of the grid of the last 16 starts. A start more than an eighth of a period beside it begins a new grid.
- The counters are the digits of one number, the last one the fastest, which grows by `step` per period, also over a loss. `count` sets the number of the last frame written. What a start does is fixed before its first packet, so a change of `max_misses` takes the next start.

## Decisions

- **B-frame_clock-1 Time is the index of the packets.** The block has no stream beside the packets, so the frames that are missing leave when the next start arrives. A reader that needs them at their time asks the clock (`FrameClockBlock::periods_to`) with an index that it knows.
- **B-frame_clock-2 The grid is an average, the packets keep their own index.** The jitter of the starts does not add up over a gap, and a start that arrived is passed on as it was measured.
- **B-frame_clock-3 The counters are one number.** A transmission that sends its count in two parts carries from one part to the other, so one parameter sets both and a gap moves both.
