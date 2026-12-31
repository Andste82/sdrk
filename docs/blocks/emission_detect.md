# `emission_detect`

## Contract

- **Floor.** `n[k]` is the estimator of `noise_floor.md`, run inside the block with the same parameters; it equals the frame of a `noise_floor` with the same parameters bit for bit.
- **Input and rate.** As `noise_floor`; the rate of the frames is 1 Hz to 2^32 Hz (a build error outside). `f(b) = (b - floor(N / 2)) fs / N` Hz relative to the centre of the capture, exact for frames of `spectrum`, off by less than half an output bin for frames of `spectrum_reduce`.
- **Detection.** `d[k]` where `x[k]` and `n[k]` are finite and `x[k] - n[k] >= threshold_db` (in `f64`, exact for two `f32` values). The maximal runs of detected bins are joined over gaps of at most `merge_bins` undetected bins, the gap included; a joined run `[a, b]` of at least `min_bins` bins is an emission. `detected` (`J`) counts them.
- **Shares.** The bins between two neighbouring emissions are split in the middle: `lo_1 = 0`, `lo_i = floor((b_(i-1) + a_i) / 2) + 1`, `hi_i = floor((b_i + a_(i+1)) / 2)`, `hi_J = N - 1`. Every search of an emission stays in its share.
- **Figures** (in `f64` from the `f32` values):
  - peak `kp`: the largest finite `x` of `[a, b]`, the lowest bin at a tie; `peak_db = x[kp]`, `floor_db = n[kp]`; `peak_hz = f(kp + delta)`, `delta = 0.5 (x[kp-1] - x[kp+1]) / den` clamped to `[-0.5, 0.5]` where both neighbours are in the frame and finite and `den = x[kp-1] - 2 x[kp] + x[kp+1] < 0`, else 0;
  - extent `R = [r_lo, r_hi]`: from `[a, b]` outward inside the share while the next bin has finite `x >= n`;
  - over `R`: `s_k = max(10^(x/10) - 10^(n/10), 0)` (0 for a bin without value), `P = sum s_k`, `Q = sum 10^(n/10)`, `snr_db = 10 log10(P / Q)`, `centroid_hz = f(sum k s_k / P)`;
  - widths at `L` = 3, 6, 10, 20 dB, level `l = peak_db - L`: the first bin `k` of `(kp, hi]` below `l` (a bin without value before it: no edge), `r = (k - 1) + (x[k-1] - l) / (x[k-1] - x[k])`, and down in `[lo, kp)` likewise; `bwL_hz = (r - l_pos) fs / N`; `center_hz = f((l_pos + r) / 2)` of the -6 dB edges;
  - `bw99_hz`: each `s_k` spread over `[k - 0.5, k + 0.5]`, the positions where the running sum from `r_lo` reaches `0.005 P` and `0.995 P`;
  - `ripple_db`: `max x - min x` over the bins within a quarter of the -10 dB width of its centre.
- **Validity** (an invalid or non-finite figure is `null`): `snr_db >= 3`; `bwL_hz` with both edges found and `l - n[k] >= 10` dB at both bins that ended the searches; `center_hz` with `bw6_hz`; `centroid_hz` at `snr_db >= 10`; `bw99_hz` at `snr_db >= 20` with `r_lo > lo` and `r_hi < hi`; `ripple_db` with `bw10_hz` and at least 3 bins.
- **Rank and limit.** By `P`, largest first, the lower `a` first at equal `P`; the block keeps the best `max_emissions` while it scans (a sorted list of that length, one run of lookahead for the shares).
- **Level.** `level_db`: the order statistic of rank `floor(level_quantile (M - 1))` of the `M` finite `n[k]`.
- **Records.** One JSON text packet per record, at most 256 bytes, `index` the `first_sample` of the frame, no flags; the keys in this order, no spaces. Hz to `max(0, ceil(log10(100 N / fs)))` decimals (fixed per block: at most 0.01 bin), dB to one decimal clamped to `[-999.9, 999.9]`, `-0` as `0`, integers as integers, an invalid figure `null`.
  - summary, first in every frame: `count` (`min(J, max_emissions)`), `detected` (`J`), `level_db` (`null` without a floor), `bins` (`N`), `rate_hz` (`fs`, an integer unless it has a fraction of a hertz), `averaged` (`K`), `no_value_bins` (the non-finite values of the frame);
  - emission, one per reported emission by rank: `rank`, `center_hz`, `peak_hz`, `centroid_hz`, `peak_db`, `floor_db`, `snr_db`, `bw3_hz`, `bw6_hz`, `bw10_hz`, `bw20_hz`, `bw99_hz`, `ripple_db`.
  - The longest emission record is 256 bytes (rank 64, the frequencies of `fs = 2^32` Hz, every dB value at -999.9), the longest summary 125 bytes. The centre in bins is `N / 2 + center_hz N / fs`.
- **Output room.** The figures of a frame stay in the storage until all its packets are written; the frame is taken (`consumed: 1`) with the call that writes the last of them, so any packet buffer works and the records do not depend on its size. Timing: ratio 1, `Packets { max_per_input: 1 + max_emissions }`, delay 0. In a flow the packet stream has the nominal rate `fs (1 + max_emissions) / fft_size`.
- **Run time.** `threshold_db`, `min_bins`, `merge_bins`, `level_quantile` and the run-time parameters of the floor change from the next frame on; `max_emissions` is a build parameter. `reset` clears the floor and drops the packets of a frame not yet written.
- **Figures in Rust.** `emissions()` gives the figures of the last frame unrounded (NaN where invalid), `floor()` its floor.
- **Storage.** The floor (`12 N + 4 S` bytes), `n` (`4 N`) and `112 max_emissions` bytes for the kept emissions: 18 432 bytes at the defaults.

## Decisions

- **B-emission_detect-1 The floor inside the block.** Reading the floor from a second frame input needs two aligned frame inputs, which the pipeline does not have; one module and the same parameters give the floor of `noise_floor` bit for bit.
- **B-emission_detect-2 Shares and the extent.** Splitting the gap between two emissions in the middle keeps every search to its own emission; the extent ends where a bin holds less than the floor, so the power sums take only the bins of the emission.
- **B-emission_detect-3 Validity by the distance to the floor.** Where a level lies well above the floor, the noise barely moves its crossing, so the widths drop out from the widest down as the SNR falls; the 99 % width needs a high SNR and an extent that ended at the floor, where an error of the floor barely moves its tails.
- **B-emission_detect-4 Ranked by power.** `P` is the power of the emission: a wide emission of low density can carry more than a narrow one with a higher peak.
- **B-emission_detect-5 The record budget.** No validity flags (an invalid figure is `null`) and no centre in bins, so the longest record fits its 256 bytes; frequencies to 0.01 bin, dB to 0.1.
- **B-emission_detect-6 `min_bins` 3 by default.** The neighbouring bins of a Hann spectrum of noise are correlated, so a noise peak above the threshold often spans two bins; a third bin removes those, at the price of a carrier just above the threshold whose side bins lie below it (decided by the maintainer; see Forms tried).
- **B-emission_detect-8 The widths are taken from the largest bin.** The peak of a noisy flat top lies above its mean, so the -3 and -6 dB widths of a noise-like emission come out short unless many windows are averaged; the widths follow the specification's definition from `peak_db`, and an emission with a flat top needs a high `averaging` for them (decided by the maintainer).
- **B-emission_detect-7 The rate from 1 Hz.** Below it a frequency to a hundredth of a bin needs more decimals than the record budget holds.
- **B-emission_detect-9 Work only for what is reported, numbers written by integers.** An emission outside the best `max_emissions` is counted after its power and gets no other figure; the 99 % width is summed only where it is valid; the edges of each level start where the higher level stopped; a scan chunk without a detected bin is skipped by a fold without branches. A number is written from `round(|v| 10^d)`, computed exactly on the mantissa and rounded half to even, which is the text of the formatter of `core` at a fraction of its work (the formatter where the integer does not fit).

## Forms tried

- **`min_bins` 2.** On white noise at one window per frame, `threshold_db` 10, 1000 frames of 1024 bins (seed 16), the floor 0.12 dB below the noise level on average: 9 emissions of two bins with SNRs of 3.7 to 8.3 dB, against none with 3; the power of neighbouring Hann bins of noise is correlated by 4/9. A carrier centred on a bin, whose side bins lie 6 dB below it, is reported with 3 only from about 16 dB above the floor. Host test, no level or core model.
- **The detection in `f32` over every bin, all figures of every emission and the formatter of `core`.** `emission_detect_block` 101.26 simulated cycles per bin at `avx2` on `znver3` (101.69 on `alderlake`), 181.45 at `neon` on `cortex-a72`, against 72.80 (72.26) and 141.18 with the forms of B-emission_detect-9 and the floor of `noise_floor` without branches (CI runs 52847974162 and 52861877386). The formatter took about a fifth of the instructions of the block over its floor, the integer form half of that (Valgrind, host build).
