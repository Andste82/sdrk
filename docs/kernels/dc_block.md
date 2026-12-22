# dc_block

`dc_block` (`C32`, `CQ15`) and `dc_block_real` (`f32`, `Q15`).

## Contract

- `DcBlockState<T>::new(r)` and `DcBlockRealState<T: RealSample>::new(r)` need `0 < r < 1` (`Q15`: raw 1 to 32767; anything else, NaN included, is `InvalidParameter`).
- Per component `y = (x - x_prev) + r * y_prev`. `f32`: without FMA; the stored `y_prev` is flushed with `flush_denormal`, the returned sample is not. `Q15`: `y = sat16((x - x_prev) + round_shift(r * y_prev, 15))`; its round-half-up feedback has a dead band, so a constant input settles within `floor(0.5 / (1 - r_q15))` LSB instead of zero.

## Decisions

- **K-dc_block-1 The reference keeps its state in the sample type.** `new` validates `r` through `to_f64` for both types; the reference computes each step in `f64` from a state of the sample type, which costs a little precision against the pure `f64` recursion: the reference needs a state of the sample type.
- **K-dc_block-2 A NaN stays in the state until `reset()`.** `flush_denormal` leaves NaN unchanged and the recursion feeds `y_prev` back; `dc_block_real` keeps the rule of `dc_block`.
- **K-dc_block-3 The `f32` and `C32` SIMD paths run the `f64` block scan.** The scan of K-deemphasis-2 with `a = r` and `u = x[n] - x[n-1]` (exact in `f64`); `C32` keeps its components interleaved, a column broadcasting the pair of a sample. `Q15` and `CQ15` and the scalar stay bit-exact.
- **K-dc_block-4 `wasm32` runs the scan too.** In cycles the scan is faster than the scalar on both core models; the switch to the scalar had been chosen on wasm instruction counts.
