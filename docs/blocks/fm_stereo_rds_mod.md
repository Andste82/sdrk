# `fm_stereo_rds_mod`

## Contract

- The kernel `stereo_encode_rds`: the multiplex of `fm_stereo_mod` plus the RDS baseband on the carrier at three times the pilot phase; `rds` at run time calls `set_rds` from the next sample. Inputs: the stereo audio (`c32`) at port `a` (`audio`) and the `f32` baseband of `rds_encode` at port `b` (`rds`), from the same clock domain, so the pair checks of rate, clock and alignment apply; unequal lengths are `LengthMismatch`.
- Chain: `resample` up to 192 kHz or more, `preemph_limit` (stereo), this kind with `rds_encode` clocked by the same stream, then `fm_mod` with `deviation_hz` 75000. The defaults sum to `main + pilot + rds = 1.0` (not enforced).

## Decisions

- **B-fm_stereo_rds_mod-1 The parameters and ports of `fm_stereo_mod`, plus `rds`.** `pilot_hz`, `main` and the runtime `pilot` as in `fm_stereo_mod`, and the runtime `rds`; the lowest rate 120 kHz as for `fm_stereo_mod`, since the RDS band ends at 59.4 kHz, below the limit the difference band sets; no storage.
- **B-fm_stereo_rds_mod-2 No count entry of its own.** The block is one call of the counted kernel `stereo_encode_rds` per piece, so an entry of the block would repeat the kernel's figures.
