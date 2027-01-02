# `symbol_rate_estimate`

## Contract

### The line engine

`symbol_rate_estimate`, `carrier_estimate`, `rolloff_estimate`, `modulation_estimate` and `cyclic_spectrum` share one line engine (`blocks/line_spectrum.rs`); its contract stands here, and the files of the others hold only what is their own (R123).

- **Segments.** Segment `s` holds the input samples `s N` to `(s + 1) N - 1` (`N` = `fft_size`, counted from construction or `reset`); an estimate is made from the segments `e A` to `(e + 1) A - 1` (`A` = `averages`), `n = A N` samples. A segment is formed and transformed when its last sample arrives: its transform `y` (per kind) is written into the FFT buffer as `y[i] w[i]`, `w` the periodic Hann window in `f32`, transformed in place by the kernel `fft` (forward, unnormalised), its power by `mag_sq` added to the sum `acc` of `N` `f32`. A segment whose transform is not finite is not added and counts in `bad`; an estimate is made over the `used` segments that were added, and has no line with `used = 0`.
- **Spectrum.** At the end of an estimate `S[k] = acc[k] / used`; bin `k` has the signed frequency `f(k) = k' fs / N`, `k' = k` below `N / 2` and `k - N` from there on.
- **Local floor.** For a bin `k` of the search range `R`: the bins `k - 32` to `k + 32` without `k - 2` to `k + 2`, clipped to `R` (folded search) or taken modulo `N` (circular search); their lower median `m` (rank `floor((M - 1) / 2)` of the `M` values, by selection in 60 `f32` on the stack); the floor `F(k) = m / x_K`, `x_K` the median of a gamma variable of order `K` and mean 1 (`noise_model(K, 0.5)` of `noise_floor`, once at construction), so that `F` is the mean noise power of a bin. The strength is `r(k) = S[k] / F(k)`, `strength_db = 10 log10 r`; a floor of 0 or a non-finite `S` gives no strength at that bin.
- **Lines.** The local maxima of `S` in `R` (`S[k] > S[k - 1]` and `S[k] >= S[k + 1]`), ranked by `r` (equal: the lower `k`); a maximum within two bins of a higher-ranked one is dropped (the Hann main lobe); at most `max_lines` are kept while scanning. The lines are the kept maxima with `strength_db >= min_strength_db`.
- **Refinement.** With `a, b, c` the logarithms of `S` at `k - 1, k, k + 1`: `delta = 0.5 (a - c) / (a - 2 b + c)` where the denominator is negative and finite, else 0, clamped to ±0.5; the line frequency is `(k' + delta) fs / N`.
- **Precision.** `precision_hz = (fs / N) sqrt(0.36 / (K (r - 1)) + 0.015^2)`, the spread of a peak in noise of `K` averages with a floor of 0.015 bins for the bias of the interpolation; valid when `r > 1` and `precision_hz <= fs / N`.
- **Profiles.** The floor, the search and the refinement are functions of a profile: a slice of non-negative values with a model of its noise, which gives per bin the median `x_K` of its gamma order and whether the bin is searched, enters the floors, and whether a maximum of strength `r` is kept (the spectrum of an estimate: one order `K` for all bins, every bin of the range, every maximum). The search range is folded (the floor clipped to the range), linear (the floor clipped to a range of its own) or circular (the floor and the neighbours modulo the length). An engine whose segments per estimate vary takes its order per estimate.
- **Numbers.** The `_hz` fields have `max(0, ceil(log10(1e5 / fs)))` decimals, fixed per block; `fs` above `2^32` Hz is refused.
- **Storage.** The FFT buffer (`N` `C32`), the power and the sum (`N` `f32` each), the window (`N` `f32`) and the twiddles (`N / 2` `C32`): `24 N` bytes.

### The block

- **Ports.** `c32` in, `packets` out; a sink of the stream.
- **Transform.** `power`: `y = |x|^2` by `mag_sq` into the power buffer at the offset of the sample in its segment; at the segment end `mu = sum y / N` (`f64`, ascending, rounded once to `f32`), and the forming loop writes `((y[i] - mu) w[i], 0)`. `delay_product`: `y[n] = x[n] conj(x[n - lag])` by `differential_detect` (its history across calls and segments, the samples before the first 0) into a segment buffer of `N` `C32`; at the segment end the complex mean `mu` (`f64`, ascending), and the forming loop writes `(y[i] - mu) w[i]`. A segment is not finite when `mu` is not.
- **Search.** The spectrum folded over the sign, `S'[k] = S[k] + S[N - k]` for `k = 1` to `N / 2 - 1`; `R = [k_lo, k_hi]` with `k_lo = max(3, ceil(min_rate_hz N / fs))` and `k_hi = N / 2 - 2` for `max_rate_hz` 0, else `min(N / 2 - 2, floor(max_rate_hz N / fs))`; `k_hi - k_lo < 8` is `InvalidParameter`, at build and for a run-time change. The gamma order is `K = A` for `power` and `2 A` for `delay_product`.
- **Figures.** The strongest line is the symbol rate: `rate_hz`, its `strength_db` and `precision_hz`; the runner-up lines follow as `line` records. `bin_hz = fs / N` is always valid. `rate_hz` and `precision_hz` need a line; `strength_db` is the strength of the highest-ranked local maximum, also below `min_strength_db`, `null` without a local maximum or a floor. With `used = 0` every real figure is `null`.
- **Records.** JSON text packets, flags `NONE`, `index` the first sample of the estimate, no spaces, an invalid figure `null`: per estimate `{"type":"rate","n","bin_hz","rate_hz","precision_hz","strength_db","lines","bad"}`, then per line by rank `{"type":"line","k","freq_hz","strength_db"}` (`k` 0 the rate line; `lines` the count of `line` records, `bad` the segments not added). The longest records are 142 (`rate`) and 65 bytes (`line`).
- **Output room.** The records of an estimate wait until there is room, written from the figures of the estimate; a call writes them first and takes no input while one waits. Timing: `Packets { max_per_input }` `17 / (A N)`, delay 0.
- **Run time.** `min_rate_hz`, `max_rate_hz`, `min_strength_db` and `max_lines` apply to the estimates that end from the next call on. `reset` clears the segments, the sums and the history; the parameters stay.
- **Figures in Rust.** `last_figures()` gives the figures of the last `rate` record unrounded, `line_figures(k)` those of its line `k`.
- **Storage.** The line engine, the figures of 16 lines (256 bytes) and, for `delay_product`, the segment buffer (`8 N` bytes) and the history of `differential_detect` (`8 lag` bytes).

## Decisions

- **B-symbol_rate_estimate-1 A local maximum compares with the real neighbouring bins.** At the ends of the search range the neighbours of a bin are the adjacent bins of the folded spectrum outside the range, not the range edge, so a slope that rises out of the range is not taken for a line.
- **B-symbol_rate_estimate-2 The line figures live in the storage.** The figures of up to 16 lines would take the block beyond the size a pipeline node moves on the stack; they are kept in the storage and read through `line_figures(k)`.
- **B-symbol_rate_estimate-3 A maximum that cannot enter the full list has no median.** Once the list holds its `max_lines` maxima (one for `carrier_estimate`), a maximum with fewer than `floor((M - 1) / 2) + 1` of its floor bins below `S[k] x_K / r_last` (with a relative margin of `1e-9`) has a floor at least that high, so its strength ranks strictly below the last kept one and its offer changes nothing; a count of the 60 values, which vectorises, replaces the selection for it. The lines are those of the full search, bit for bit.

## Forms tried

None recorded.
