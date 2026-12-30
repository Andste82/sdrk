# `noise_floor`

## Contract

- **Shared.** The estimator is also the floor of `emission_detect`, with the same parameters and the same code; `emission_detect.md` holds only what is specific to the detection.
- **Input.** Frames of `N = fft_size` dB values in the order of `spectrum` (bins from -fs/2 to +fs/2, DC at `N / 2`), `K = max(1, averaged)` from their `FrameMeta`. The rate of the frames is the sample rate of the capture, at most 2^32 Hz (a build error above). A value that is not finite is no value: stage 1 skips it and counts it.
- **Model of a noise bin.** `mu g` in linear power with `g ~ Gamma(K, 1/K)`. With `q = time_quantile`, computed in `f64` at the first frame and again whenever `K` or `q` changes: `x_q` with `P(K, K x_q) = q` (`P` by its power series, the terms summed until one is below `1e-17` of the sum; 64 halvings of `[0, 1]`), `b = 10 log10(x_q)` (0 for `bias: none`), `f = g_K(x_q) x_q ln(10) / 10` with `g_K(x) = exp(K ln K + (K - 1) ln x - K x - lgamma(K))`. Rounded once to `f32`: `b32`, `inv_f32 = 1 / f`, `q32`.
- **Stage 1, per bin over time.** `m[k]` (`f32`, NaN at the start) and `c[k]` (`u32`, saturating). For every finite `x[k]`: `c += 1`; at `c = 1` `m = x`, else `m += ((q32 - [x < m]) * inv_f32) / min(c, T)` with `T = time_frames`. The step at `c >= T` is the same expression computed once per frame, the same bits.
- **Stage 2, over frequency.** `S = max(1, floor(N / segment_bins))` segments `[floor(j N / S), floor((j + 1) N / S))`, centres `(s_j + s_(j+1) - 1) / 2`. `mu_j`: the order statistic of rank `floor((M - 1) / 2)` of the `M` finite `m` of the segment; `G`: that of rank `floor((M - 1) / 4)` of all finite `m`. A segment with `mu_j > G + occupied_db` (in `f32`) is dropped. `floor[k]`: linear interpolation in `f32` of the remaining `mu_j` over their centres (`mu_a + slope (k - c_a)`, the slope once per pair of centres), held constant before the first and after the last, minus `b32`; `G - b32` without a remaining segment; NaN without any finite `m`.
- **Output.** One frame of `N` floor values per input frame, the `FrameMeta` passed on. Timing: one frame per frame, `Variable`, delay 0. `reset` clears `m` and `c`; the parameters stay.
- **Run time.** `time_quantile`, `time_frames` and `occupied_db` change from the next frame on; `fft_size`, `segment_bins` and `bias` are build parameters.
- **Speed of the floor.** Upward `q32 inv_f32 / T` dB per frame, downward `(1 - q32) inv_f32 / T` (0.079 and 0.24 dB at `K = 1`, `q = 0.25`, `T = 64`).
- **Bursts.** A signal present in a bin less than `1 - q` of the time does not lift `m` to its own level, but it shifts the quantile of the noise that `m` tracks: at `K = 1` a bin that holds an emission half of the time has the median of the noise as its 0.25 quantile, 10 log10(ln 2 / ln(4/3)) = 3.8 dB higher. A narrow burst leaves the segment median alone; one that covers whole segments lifts their floor by that much unless their medians lie more than `occupied_db` above `G`.
- **Storage.** `m`, `c` and the scratch of the selections `N` values each, `S` segment medians: `12 N + 4 S` bytes (12 544 at the defaults).

## Decisions

- **B-noise_floor-1 A quantile tracker per bin over minimum statistics.** One value per bin instead of one per sub-window; its bias is the quantile of one known distribution, independent of a window length; at the same time constant it spreads less than the minimum of a window of frames.
- **B-noise_floor-2 Segment medians and occupied segments over frequency.** A bin whose emission never stops keeps that emission in any estimator over time; the median of a segment ignores an emission narrower than half of it, and a wider one marks its segments occupied against `G` (the floor needs a quarter of the bins free), so a continuous carrier or station has no part in the floor from the first frame on. A roll-off at the band edges lies below `G` and stays local.
- **B-noise_floor-3 The bias by the gamma model of a bin of `spectrum`.** The floor is the mean power of a noise bin, the scale on which `spectrum` reads noise; frames of other producers (`spectrum_smooth`, `spectrum_hold`, `spectrum_reduce`) have another distribution per bin, and `bias: none` is the honest choice there.
- **B-noise_floor-4 The order statistics are selected in place.** `select_nth_unstable_by` with `total_cmp` on a scratch in the storage: the rank names one value, so the selection changes no bit, and no function holds a frame on its stack.
- **B-noise_floor-5 The floor is a frame, the level of a display is elsewhere.** The floor per bin has the layout of the spectrum, so a display draws it and every `spectrum_*` kind reads it; the one level value for the range of a display is `level_db` of the summary of `emission_detect`.

## Forms tried

None recorded.
