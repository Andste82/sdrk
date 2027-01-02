# `rolloff_estimate`

## Contract

- **Ports.** `c32` in (one emission mixed near 0 Hz and filtered to its band), `packets` out; a sink of the stream. `cq15` is `type_mismatch`.
- **Spectrum.** The line engine of `symbol_rate_estimate` with the transform `y = x` and no folding (`N` = `fft_size`, `A` = `averages`, `n = A N` samples per estimate): `S[k] = acc[k] / used`, `f(k)` the signed frequency of bin `k`. A segment with a sample that is not finite is not added and counts in `bad`.
- **Centre.** `q` the value of rank `floor(N / 4)` of `S` (the lower quartile); weights `v_k = max(S[k] - 2 q, 0)`; `fc = sum f(k) v_k / sum v_k` over all bins, then twice over the bins with `|f(k) - fc| <= Rs` only (`Rs` = `symbol_rate_hz`). Valid when `sum v_k > 0` and `|fc| + 1.1 Rs <= fs / 2`.
- **Model.** Over the `M` bins `F` with `u_k = |f(k) - fc| <= 1.1 Rs`, for a roll-off `b`: `H_b(u) = 1` up to `(1 - b) Rs / 2`, `(1 + cos(pi (u - (1 - b) Rs / 2) / (b Rs))) / 2` up to `(1 + b) Rs / 2`, 0 beyond (`b = 0` the rectangle); `P_b = H_b` for `pulse` `rrc` (the signal of an RRC transmitter) and `H_b^2` for `rc` (after a matched filter, or a raised-cosine transmitter); the model `m_k = a P_b(u_k) + c`.
- **Fit** (`f64`). For `b_i = i / 100`, `i = 0 … 100`: `(a, c)` by least squares over `F`, then twice by least squares of `v_k (S[k] - m_k)` with `v_k = 1 / (max(m_k, 0) + 0.03 a)` from the solution before, and the cost `J_i = sum v_k^2 (S[k] - m_k)^2` (infinite for `a <= 0` or a singular system). `i*` the smallest `J` (equal: the lower `i`); with `0 < i* < 100` and `d2 = J_{i*-1} - 2 J_{i*} + J_{i*+1} > 0` the parabola `delta = (J_{i*-1} - J_{i*+1}) / (2 d2)` clamped to ±0.5, else 0.
- **Figures.** `rolloff = clamp((i* + delta) / 100, 0, 1)`; `precision = 1.6 sqrt(2 (J_{i*} / (M - 4)) / (d2 / 0.01^2))`; `center_hz = fc`; `snr_db = 10 log10(a sum_F P_b(u_k) / (c Rs N / fs))` (Es/N0 for `rrc`; for `rc` the power of the filtered signal).
- **Validity.** `center_hz` as the centre; `rolloff` also `a > 0`, `c > 0` and `snr_db >= 3`; `precision` also `0 < i* < 100`, `d2 > 0` and `precision <= 0.1`; `snr_db` `a > 0` and `c > 0`. With `used = 0` every real figure is `null`.
- **Records.** JSON text packets, flags `NONE`, no spaces, an invalid figure `null`, `index` the first sample of the estimate: per estimate `{"type":"rolloff","n","rate_hz","rolloff","precision","center_hz","snr_db","bad"}` (`rate_hz` the `symbol_rate_hz` of the estimate, `rolloff` three decimals, `precision` four). The longest record is 156 bytes.
- **Output room.** The record of an estimate waits until there is room, written from its figures; a call writes it first and takes no input while it waits. Timing: `Packets { max_per_input }` `1 / (A N)`, delay 0.
- **Run time.** `symbol_rate_hz` (`32 fs / N` to `fs / 2.5`, refused outside at build and at a change) and `pulse` apply to the estimates that end from the next call on. `reset` clears the segments and the sums; the parameters stay.
- **Figures in Rust.** `last_figures()` gives the figures of the last record unrounded.
- **Storage.** The line engine: `24 N` bytes.

## Decisions

- **B-rolloff_estimate-1 The quartile by selection in the periodogram buffer.** The rank `floor(N / 4)` of `S` is found by selection in the buffer of the engine that holds the power of a segment, which is free at the end of an estimate; no further buffer of `N` values.
- **B-rolloff_estimate-2 A weighted fit of the raised-cosine spectrum.** The cost weighs every bin by its relative error with the term `0.03 a` that keeps the stop band from ruling where the model and the spectrum part below the floor. The unweighted fit is ruled by the passband bins, the weights `1 / model` alone are pulled by the stop band at a high SNR, and the power outside `±Rs / 2` spreads twice as much and depends on the noise level.

## Forms tried

None recorded.
