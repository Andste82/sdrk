# fsk_mod

## Contract

- Per piece of at most `FSK_MOD_CHUNK` (256) output samples: (1) the level map in Rust: `levels` 2 gives `+1` for a 1 and `-1` for a 0; `levels` 4 takes two bits `b0 b1` per symbol (`b0` first) and gives `01 -> +1`, `00 -> +1/3`, `10 -> -1/3`, `11 -> -1`; (2) `fir_interpolate_real` with the factor `samples_per_symbol` and the pulse taps: `samples_per_symbol` ones for `bt` 0, otherwise the boxcar convolved with `design::gaussian(bt, sps, span)`, `(span + 1) sps` taps (B-fsk_mod-1); (3) `fm_mod` with `deviation_hz`, so level `+1` is `+deviation_hz`.
- A call takes whole symbols, `min(input / bits_per_symbol, output / samples_per_symbol)`; an odd bit of 4-FSK waits for the next call (`min_input` is the bits per symbol).
- Timing: the constant ratio `samples_per_symbol / bits_per_symbol`, delay `(taps - 1) / 2` output samples.
- `levels` 3 and a `bt` between 0 and 0.2 are refused in `validate`: a parameter description has ranges, not sets.

## Decisions

- **B-fsk_mod-1 The pulse is computed in `f64` tap by tap** (tap `k` the sum of the Gaussian taps `k - sps + 1 ..= k`, through the tap-at-a-time `Gaussian` of `design`), scaled by `sps / sum` and rounded once to `f32`; the level 1/3 is the `f32` nearest to it, and a soft bit of 0 or NaN maps like a 0. So no `f64` buffer lies on the stack or in the storage, and every polyphase branch sums to 1, so a constant level keeps its value (exactly with `bt` 0).
