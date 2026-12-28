# depuncture

`puncture` and `depuncture` are a symmetric pair; what they share stands here.

## Contract

- No kernel, no storage. `f32` in and out: `puncture` takes mother-code bits and sends those whose pattern bit is 1; `depuncture` takes the received soft bits and gives the mother-code soft bits, an erased position exactly `0.0`. The padding bits of a block (DAB UEP) are written as `0.0` by `puncture` and dropped by `depuncture`.
- Rule `pattern`: a profile `sdrk_proto::fec::PatternPuncture`, segments `{ pattern, bits, repeat }` of at most 32 bits (most significant first, over the `outputs` of the mother code), then the padding. `mode` `block` runs the whole profile over every block (a DAB logical frame or FIC block, the tail included), counted from the start or the last `reset`; `mode` `stream` repeats the one segment of the profile (DVB-T, 802.11). The presets: `pattern` (`pattern`, `pattern_bits`, `repeat`), `dab_fic`, `dab_eep` (`dab_protection`, `dab_size`), `dab_uep` (`dab_uep_index`) and `dvb_1_2` to `dvb_7_8` of `sdrk_proto::dab` and `sdrk_proto::dvb`. A profile of several segments of one's own (no preset) is `PunctureConfig::explicit`, in Rust only: a parameter has no list values.
- Rule `index`: `sdrk_proto::fec::IndexPuncture` (the TETRA form, `k = 8 ((i - 1) div t) + P(i - t ((i - 1) div t))`), the coefficients `P` as the bit mask `index_mask`, restarted every `index_block` mother bits (0: never).
- `depuncture` writes the erasures in front of the next received value at once, and starts a new block only when input is at hand; so the output of a cut stream is the output of the whole stream (B-depuncture-2). Timing `Variable` with the code rate of the active profile, delay 0, `min_input` 1.

## Decisions

- **B-depuncture-1 A profile is a runtime parameter and takes the next block start.** DAB changes the sub-channel, and with it the profile, while it runs. A change arriving inside a block waits until the block ends (`PatternCursor::at_block_end`), then the new profile starts with the next block; at a block start it applies at once. The combination of the parameters is checked when the block is built and when a parameter is set (`PunctureConfig::validate`), not in `set`, so that the parameters of a flow can come in any order.
- **B-depuncture-2 One cursor for both directions:** `PatternCursor` walks segment, application and bit; `depuncture` and `puncture` differ only in which side has a value per step. The erasures and the padding are taken eagerly, a new block lazily, so a block boundary at the end of a call does not depend on the cut.
- **B-depuncture-3 The presets name their standard** (`dab_*`, `dvb_*`): the profiles are those of `sdrk_proto::dab` and `sdrk_proto::dvb`, each with its clause, and the generic part (`pattern`, `index`) is named by its mathematics.
