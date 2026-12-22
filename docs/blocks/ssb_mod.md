# `ssb_mod`

## Contract

- `interleave` (`re = x`, imaginary part 0), `rotate` (NCO `Nco::new(-s * c, fs)`), `fir`, `rotate` (NCO `Nco::new(s * c, fs)`), all at the audio rate from phase 0, in pieces of `SSB_MOD_CHUNK` (256) samples: the mirror of `ssb_demod` without decimation. `c`, `s`, the low-pass and the validation (`high_hz + transition_hz / 2 <= fs / 2`) are those of `ssb_demod`; every tap is multiplied by 2 before the quantization (`TunedElem::tap(2 h)`), so a real tone of amplitude A comes out with amplitude A.

## Decisions

- **B-ssb_mod-1 The sideband flips both oscillators.** NCO 1 rotates by `-s c` and NCO 2 by `+s c`, as in `ssb_demod`; the LSB output is the complex conjugate of the USB output. Flipping NCO 2 only would put an LSB tone at `f` at `f - 2c` instead of `-f`; flipping both mirrors `ssb_demod` and keeps both phases continuous when the sideband changes at run time.
- **B-ssb_mod-2 The pieces of `ssb_demod`, shared.** `SsbSideband` and the helpers `band_centre_hz`, `band_spec` and `check_band` live in the module of `ssb_demod` and serve both blocks: a second sideband enum would be an alias of the first.
