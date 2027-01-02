# `dab_demod`

## Contract

- The samples of one ensemble at exactly 2.048 MS/s in; on `bits` the soft bits of the data symbols, 230 400 per frame, from the first frame that is found; on `fic` JSON texts whose index counts these soft bits: the start of every frame (`frame`, `locked`, with a lock also `cfo_hz`, `clock_ppm`, `quality`), then with `fic` true the groups of the fast information channel as `dab_fic_decode` gives them.
- `ofdm_sync` and `ofdm_demod` with the numbers of transmission mode I (`sdrk_proto::dab`), then the decoder of `dab_fic_decode`. The parameters are those of `ofdm_sync` that do not belong to the standard.
- Without a lock the frames go on by their length with `locked` false; their bits mean nothing. A new lock cuts the frame in progress short.
- While packets or soft bits wait for room, the last sample read is not reported as consumed, so a caller comes again at the end of a stream.

## Decisions

- **B-dab_demod-1 The composite writes the timing of `to_lanes`.** `ofdm_sync` announces a frame before its samples; the composite passes the samples up to the start of that frame, then sets `frame_start` and `window_offset`. Both take effect at the sample they are meant for, however the input is cut.
- **B-dab_demod-2 Two outputs, the frames as texts in `fic`.** A block has at most two output ports. The state of the synchronisation is a text of the same kind as the groups, in the order of the soft bits, and a reader tells it by the field `frame`. A block that takes every packet as the start of a frame (`field_demux`, `dab_fic_decode`) needs `fic` false, which leaves the frames alone in the output.
- **B-dab_demod-3 The soft bits are passed on beside the decoding of the channel.** A receiver of a service needs both, and the channel is a small part of the work; `fic` false leaves it out.
