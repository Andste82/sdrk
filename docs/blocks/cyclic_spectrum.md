# `cyclic_spectrum`

## Contract

- **Ports.** `c32` in (one emission mixed near 0 Hz and filtered to its band), `packets` out; a sink of the stream. `cq15` is `type_mismatch`. `method` `fam` builds `CyclicSpectrumBlock`, `lag` builds `CyclicSpectrumLagBlock`; the parameters of the other method have no effect.
- **Significance.** Every search forms a profile `Z` whose values in noise alone are gamma variables of a known order `K` about a local level; the strength `r = Z / F` over the local floor `F` of the line engine of `symbol_rate_estimate` (the lower median of the 60 neighbours without ±2, over the median `x_K` of the order). A line is significant when the upper tail `Q(K, K r)` of noise alone is at most `false_alarm / R`, `R` the bins searched, so that noise alone gives a line in an estimate with a probability of at most `false_alarm`. `strength_db = 10 log10 r`; the lines are the local maxima ranked by `r`, a maximum within two bins of a higher one dropped, at most `max_lines`.

### `method: fam`

- **Channels.** At every hop `m` (the samples `m L` to `m L + N' - 1`, `N'` = `channels`, `L = N' / 4`, counted from construction or `reset`) the FFT of `N'` points of `x w'` (`w'` periodic Hann), turned to the time of the hop: `X_m(k) = FFT(k) (-j)^(k' m mod 4)`, `k'` the signed index. The `P` = `hops` hops of a block are kept channel by channel.
- **Block.** At its end `S0(k) = sum_m |X_m(k)|^2 / P` and the used channels `U`: `S0(k) > 0` and at least `max S0 10^(-min_channel_db / 10)`. For every pair `k, l` of `U` with `d = k' - l' >= 0`: `Y = FFT_P(X(k) conj(X(l)) g)` (`g` periodic Hann of `P`), and for `|q| <= P / 8` the coherence `C2 = |Y[q]|^2 / ((P / 2)^2 S0(k) S0(l))` at the cyclic bin `j = d P / 4 + q` (`alpha = j fs / (P L)`), added to the sum `G[j]` and counted in `J[j]`; per bin the frequency `(k' + l') fs / (2 N')` of the pair with the largest `C2` of the estimate is kept. A block with a sample that is not finite is not added and counts in `bad`.
- **Profile.** At the end of an estimate (`B` = `blocks` blocks, `n = B P L` samples): `Z[j] = G[j] / J[j]`, the mean coherence over the pairs; the bins below `-P / 8` mirror those above (`Z` and `J` symmetric in `alpha`). The search runs over `j >= 4` with `J[j] >= 4 B` and at least 48 of its 60 floor neighbours with `J >= 4 B`, the floor over those neighbours; the order of bin `j` is `K = max(B, J[j] / 4)`.
- **Figures.** Per line `alpha_hz` (refined by the interpolation of the engine), `freq_hz` of its largest pair, `coherence = Z[j]`, `strength_db`; the summary `lines`, `channels` (`|U|` of the last block added), `bad`. An estimate without a block added gives `lines` 0.
- **Records.** Per estimate, `index` its first sample: `{"type":"cycles","n","lines","channels","bad"}`, then per line by rank `{"type":"cycle","k","alpha_hz","freq_hz","coherence","strength_db"}`. The longest records are 85 (`cycles`) and 108 bytes (`cycle`). Timing: `Packets { max_per_input }` `17 / (B P L)`, delay 0.
- **Storage.** `X` (`8 N' P` bytes), the pair buffer, its twiddles and its window (`16 P`), the channel FFT, its twiddles, its window and `S0` (`28 N'`), and per cyclic bin (`N' P / 2 + P` bins) `G`, `J`, the largest coherence and its frequency (14 bytes) and the profile (4 bytes, with 64 mirrored bins), the cache of the medians (6 KiB).

### `method: lag`

- **Lag scan.** Segment `s` holds the samples `s M` to `(s + 1) M - 1` (`M` = `max_lag`, at most 32 768); it is transformed when segment `s + 1` is complete: `R_s = IFFT(FFT(a) conj(FFT(b)))` over `2 M` points, `a` the segments `s` and `s + 1`, `b` segment `s` with `M` zeros, so `R_s(tau) = sum_{i < M} x[s M + i + tau] conj(x[s M + i])` for `tau` 0 to `M` with `M` terms each. Estimate `e` takes the segments `e A` to `(e + 1) A - 1` (`A` = `averages`, `n = A M`; its records wait for the segment after its last): `Rc = sum_s R_s`, `Rf = sum_s |R_s|^2` in `f64`. A segment with a sample that is not finite (or its successor) is not added and counts in `bad`.
- **Coherent lags.** `Z(tau) = |Rc(tau)|^2` over `tau = min_lag … M`, `K = 1`: per line `lag`, `rho = |Rc(lag)| / Rc(0)` and `offset_hz = -arg(Rc(lag)) fs / (2 pi lag)`, valid with `Rc(0) > 0`.
- **Fluctuation lags.** `Z(tau) = Rf(tau)` over the same lags, `K` the segments added: a code that repeats with data on it has its line in the magnitude of the correlation of each segment.
- **OFDM.** With `N` = `lag`, or the strongest coherent lag of the estimate before: the delay product `x[n] conj(x[n - N])` (by `differential_detect`, its history) through a folded line engine of `Nc` = `cycle_fft_size` (the mean of each segment removed, `K = 2 A_c`, `A_c = floor(n / Nc)` segments per estimate). The fundamental `alpha_1` is the strongest line over the folded bins `ceil(Nc / (2 N))` to `floor(Nc / (N + 1))`; the harmonics `h = 1 … 8` (while `round(h alpha_1 Nc / fs) + 2 < Nc / 2`) the largest bin within ±1 of `round(h alpha_1 Nc / fs)`, those of at least 6 dB in the fit with the squared precision of the engine: `alpha_0 = sum h alpha_h / sigma_h^2 / sum h^2 / sigma_h^2`, `period = fs / alpha_0` samples, `period_precision = (fs / alpha_0^2) (sum h^2 / sigma_h^2)^(-1/2)`, `harmonics` their count, `fft_len = N`, `guard_len = round(period) - N` with `period_precision <= 0.25`, else `null`, `strength_db` of the fundamental. The record needs an `N`, a harmonic in the fit and `period` within `N + 1` to `2 N`.
- **Records.** Per estimate, `index` its first sample: `{"type":"cyclic","n","lags","fluctuations","bad"}`, per coherent line by rank `{"type":"lag","k","lag","rho","strength_db","offset_hz"}`, per fluctuation line `{"type":"fluctuation","k","lag","strength_db"}`, then `{"type":"ofdm","fft_len","period","period_precision","guard_len","strength_db","harmonics"}` when valid. The longest records are 87 (`cyclic`), 91 (`lag`), 62 (`fluctuation`) and 134 bytes (`ofdm`). Timing: `Packets { max_per_input }` `(2 max_lines + 2) / (A M)`, delay 0.
- **Storage.** The segments, the FFT buffers and the twiddles (`56 M` bytes), `Rc`, `Rf` and the profile (`28 (M + 1)`), the history of `differential_detect` (`8 M`), the line engine of `Nc` (`24 Nc`) and the figures of the lines (768 bytes).

### Both

- **Output room.** The records of an estimate wait until there is room, written from its figures; a call writes them first and takes no input while one waits.
- **Run time.** `false_alarm`, `max_lines`, `min_channel_db`, `min_lag` and `lag` apply to the estimates that end from the next call on. `reset` clears the segments, the sums, the history and the lag of the estimate before; the parameters stay.
- **Figures in Rust.** `last_figures()` gives the figures of the last summary unrounded, `line_figures(k)` those of its line `k`; `lag` also `fluctuation_figures(k)` and `ofdm_figures()`.

## Decisions

- **B-cyclic_spectrum-1 The profile of `fam` is the mean coherence over the pairs.** The features of the signals in view cover the occupied band, so the mean keeps them while the noise averages down; it has a noise model, with a quarter of the pairs at a bin counted as independent, and the maximum over correlated pairs has none.
- **B-cyclic_spectrum-2 The pairs with `k' >= l'` only.** The non-conjugate correlation is symmetric in `alpha`; the pairs with `d < 0` would only fill the mirrored bins, which are copied for the floor of the smallest searched bins.
- **B-cyclic_spectrum-3 The gamma medians of `fam` are cached by the pairs of a bin.** Many bins share a count of pairs; their medians are computed once per estimate into a cache of 512 entries in the storage instead of once per floor.
- **B-cyclic_spectrum-4 The test by the tail of the noise.** `Q(K, K r) <= false_alarm / R` is the test `r >= t_K` of the quantile without the search of the quantile per order.
- **B-cyclic_spectrum-5 The largest lag is 32 768.** The transform of `2 M` points is at most the largest FFT of the kernel, 65 536 points.
- **B-cyclic_spectrum-6 The lag of the OFDM analysis comes from the estimate before.** No samples are kept for a second pass; the `ofdm` record appears from the second estimate on, or from the first with `lag` set.
- **B-cyclic_spectrum-7 The pair product of `fam` in plain Rust.** One product per element beside the `log2 P` butterflies of its FFT; a kernel would not carry its apparatus for a measurable gain.

## Forms tried

None recorded.
