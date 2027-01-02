# `cumulants`

## Contract

### The cumulant sums

`cumulants` and `modulation_estimate` share the sums, moments and cumulants of `blocks/cumulant_sums.rs`; their contract stands here (R123).

- **Gain.** A window is scaled by the gain `g = (1 / P)^(1/2)`, `P` the mean power `M21` of the window before in input units where that is finite and at least `1e-30`; `g = 1` after construction or `reset` and where `P` is smaller; behind a window with a value that is not finite the gain is kept. `g` is formed in `f64` and rounded once to `f32`; `u = g x` in `f32`.
- **Sums.** Per value `u2 = u u`, `p = |u|^2`, and the sums of `u`, `u2`, `p`, `u2 u2`, `u2 p`, `p p` and `p p p`, with the count of the values whose `p p p` is not finite (NaN, ±∞ or an overflow of `f32`). The stream sums are formed in eight `f32` lanes by the position of the value in its window (`i mod 8`) and added to `f64` every 1024 values of the window and at its end; the lane sums are `f64` per lane, one step at a time over all lanes.
- **Moments and cumulants** (`f64`, the means over the window in the units of `u`): `M10`, `M20`, `M21`, `M40`, `M41`, `M42`, `M63` of the sums above; `C20 = M20`, `C21 = M21`, `C40 = M40 - 3 M20^2`, `C41 = M41 - 3 M20 M21`, `C42 = M42 - |M20|^2 - 2 M21^2`, `C63 = M63 - 9 M21 M42 + 12 M21^3 - 6 Re(M20 conj(M41)) + 18 |M20|^2 M21` (the zero-mean formulas; the mean is reported, not removed).
- **Noise.** Circular Gaussian noise of power `s2` adds `s2` to `C21` alone. With `s = g^2 s2` the signal power is `S = C21 - s`; `c20 = |C20| / S`, `c40 = |C40| / S^2`, `c41 = |C41| / S^2`, `c42 = C42 / S^2`, `c63 = C63 / S^3` (`c20`, `c40`, `c41` magnitudes, their phase that of the carrier). At no noise: BPSK `c20` 1, `c40` 2, `c41` 2, `c42` −2, `c63` 16; QPSK 0, 1, 0, −1, 4; 8PSK 0, 0, 0, −1, 4; 16-QAM 0, 0.68, 0, −0.68, 2.08; 64-QAM 0, 0.619, 0, −0.619, 1.797; Gaussian 0.

### The block

- **Ports.** `CumulantsBlock`: `c32` in, one sample per symbol. `CumulantsLanesBlock`: `lanes<c32>` of width `Wl` in, one symbol per lane and step (behind `to_lanes` and `fft`). Both `packets` out; sinks of the stream. `cq15` is `type_mismatch`. The windows of `W` = `window` symbols (steps) count from construction or `reset`.
- **Noise power.** `noise` `none`: `s2 = 0`; `power`: `s2` = `noise_power`; `inactive_lanes` (lanes only, `invalid_value` on a stream): the mean of `C21_l / g_l^2` over the inactive lanes without a bad value, 0 without one.
- **Figures** of a window (lane): `power_dbfs = 10 log10(C21 / g^2)`, `snr_db = 10 log10(S / s)`, `c20` … `c63`, `dc_db = 10 log10(|M10|^2 / C21)`.
- **Lanes.** Every lane has its own gain, sums and figures. At the end of a window a lane is active when it has no bad value and its power `C21_l / g_l^2` is above 0 and at least `max 10^(-min_lane_db / 10)`, the maximum over the lanes without a bad value. A group (`group_lanes` consecutive lanes, the last the rest, 0 one group) pools its active lanes: `power_dbfs` of the mean power, `snr_db` of the mean signal power over `s2`, `c20`, `c40`, `c42`, `c63` the means of the normalised lane values, `c42_std` the standard deviation of the `c42_l`; `c41` is not pooled. A group without an active lane has `null` figures.
- **Validity.** A window (lane) with a bad value has `null` for every real figure and keeps its gain; `bad` counts the values. Otherwise `power_dbfs`, `dc_db` need `C21 > 0`; `c20` … `c63` also `S >= 0.2 C21`; `snr_db` that and `s > 0`.
- **Records.** JSON text packets, flags `NONE`, no spaces, an invalid figure `null`, `index` the first symbol (step) of the window, per window; the cumulants `{:.4e}`, dB one decimal. Stream: `{"type":"cumulants","n","power_dbfs","snr_db","c20","c40","c41","c42","c63","dc_db","bad"}`. Lanes, per group ascending: `{"type":"cumulant_group","group","first","lanes","active","power_dbfs","snr_db","c20","c40","c42","c63","c42_std","bad"}`, then with `lane_records` per active lane of the group ascending `{"type":"cumulant_lane","lane","power_dbfs","c20","c40","c42","c63","bad"}`. The longest records are 203 (`cumulants`), 229 (`cumulant_group`) and 146 bytes (`cumulant_lane`).
- **Output room.** The records of a window wait until there is room, written from the figures of the window; a call writes them first and takes no input while one waits. Timing: `Packets { max_per_input }` `1 / W` (stream), `(G + Wl) / W` per step with `lane_records` and `G / W` without (`G` the groups), delay 0.
- **Run time.** `noise`, `noise_power` and `min_lane_db` apply to the windows that end from the next call on. `reset` clears the gains, the sums and the window; the parameters stay.
- **Figures in Rust.** `last_figures()` gives the figures of the last stream or group record unrounded; `group_figures(g)`, `lane_figures(l)` and `lane_active(l)` those of the last window until the next takes its first step.
- **Storage.** Stream: 384 bytes of lane sums. Lanes: 100 bytes per lane.

## Decisions

- **B-cumulants-1 The noise bias through `C21` alone.** Circular Gaussian noise has no cumulant above the second order, so removing `s` from `C21` removes the whole bias of the normalised figures; the higher cumulants are formed as measured.
- **B-cumulants-2 The stream sums live in the storage.** The eight `f32` lanes of the sums would take the block beyond the size a pipeline node moves on the stack; they are loaded into a local copy for a call and stored back, as the lane sums of `constellation_stats` (B-constellation_stats-1).
- **B-cumulants-3 A silent lane is not active.** A lane of power 0 (an unused carrier of an exact `fft`) has no normalised figure; with `min_lane_db` 60 and a maximum of 0 it would otherwise pass the level test.
- **B-cumulants-4 The lane sums in `f64` per lane.** The lanes are summed one step at a time over all lanes into `f64`; the figures of a lane agree with those of the stream block on the same symbols to the rounding of the `f32` lanes of the stream, not bit for bit.

## Forms tried

None recorded.
