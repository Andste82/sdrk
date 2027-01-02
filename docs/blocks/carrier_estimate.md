# `carrier_estimate`

## Contract

The segments, the spectrum, the floor, the lines, the refinement and the precision are those of the line engine in `symbol_rate_estimate.md`; this file holds what is the block's own.

- **Ports.** `c32` in, `packets` out; a sink of the stream. The emission is mixed near 0 Hz and filtered to its band first, so that the centroid is that of the emission.
- **Transform.** The samples of a segment are copied into a segment buffer (`N` `C32`). At its end, in one pass with eight partial sums per component in the order of K-dot_complex-2, added in `f64` to the sums of the estimate: `P = sum |x|^2` and `R1 = sum x[n] conj(x[n - 1])`, the pair across the segment boundary with the last sample of the previous segment (none for the first sample after construction or `reset`). The segment is not finite when `P` is not, and silent (not added, not `bad`) when `P / N < 1e-30`. Else `g = sqrt(N / P)` (`f64`, rounded once to `f32`) and the forming loop writes `(g x[i])^p w[i]`, the power by `log2 p` complex squarings in `f32` without FMA. The gamma order of the floor is `K = A`.
- **Line.** The search runs over all `N` bins, circularly (the floor and the neighbours modulo `N`); with `max_offset_hz > 0` and `p max_offset_hz < fs / 2` over the bins with `|f(k)| <= p max_offset_hz` only. The strongest line gives `f_p` (its refined frequency wrapped into `[-fs / 2, fs / 2)`), `strength_db` and `precision_hz`, the precision of the engine divided by `p`.
- **The `1 / p` ambiguity.** The candidates are `c_j = f_p / p + j fs / p`, `j = 0` to `p - 1`, each wrapped into `[-fs / 2, fs / 2)`; with `max_offset_hz > 0` only those with `|c_j| <= max_offset_hz`. The centroid `centroid_hz = fs atan2(Im R1, Re R1) / (2 pi)`, valid when `R1` is finite and not 0. One candidate (also `power` 1 and the restricted search): it is chosen, `resolved` true. Several with a centroid: the nearest to the centroid on the circle of `fs` (equal: the smaller `|c_j|`), `resolved` when its distance is at most `fs / (4 p)`. Several without a centroid: the smallest `|c_j|`, `resolved` false. `offset_hz = c - tone_hz`; `tone_hz` other than 0 needs `power` 1.
- **Figures.** `offset_hz` and `precision_hz` need a line, `precision_hz` also the validity of the engine; `strength_db` as in `symbol_rate_estimate`; `resolved` is false when `offset_hz` is `null`. With `used = 0` every real figure is `null`.
- **Records.** JSON text packets, flags `NONE`, `index` the first sample of the estimate, no spaces, an invalid figure `null`: per estimate `{"type":"carrier","n","power","bin_hz","offset_hz","precision_hz","strength_db","centroid_hz","resolved","bad"}`. The longest record is 189 bytes.
- **Output room.** A record that does not fit waits, written from the figures of the estimate; a call writes it first and takes no input while it waits. Timing: `Packets { max_per_input }` `1 / (A N)`, delay 0.
- **Run time.** `max_offset_hz` and `min_strength_db` apply to the estimates that end from the next call on. `reset` clears the segments, the sums and the last sample; the parameters stay.
- **Figures in Rust.** `last_figures()` gives the figures of the last record unrounded.
- **Storage.** The line engine and the segment buffer: `32 N` bytes.

## Decisions

- **B-carrier_estimate-1 The boundary pair needs a finite sample.** The last sample of a segment is kept for the lag-one pair of the next only when it is finite, so that one bad sample does not make the next segment bad as well.
- **B-carrier_estimate-2 `R1` counts only the added segments.** A silent or bad segment adds neither to the spectrum nor to `R1`, so the centroid is that of the segments the line comes from.
- **B-carrier_estimate-3 The restricted search gives its candidate directly.** With the search cut to `|f| <= p max_offset_hz`, the line leaves one candidate, `f_p / p`; it is taken without the check against `max_offset_hz`, so the refinement may put it up to half a bin of the line beyond the limit, where a check would lose the line.

## Forms tried

None recorded.
