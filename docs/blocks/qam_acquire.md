# qam_acquire

## Contract

- The frequency acquisition of `qam_demod` as a block: `C32` symbols in, `C32` symbols out, one sample per symbol. While a window runs, per symbol `p = flush(p + (|x|^2 - p) / 64)` (finite values only, from 0); from symbol `QAM_ACQUISITION_SKIP` (256) of a search or a verify window on, `QAM_ACQUISITION_SYMBOLS` (512) values `q = x^4 / (p p)` in `f32` (0 when not finite or `p <= 0`), zero-padded to 1024 points through the kernel `fft`.
- The first largest bin `k` counts when `|X_k|^2 >= 12 sum |q|^2` (the window is *clear*); `delta = 0.5 (a - c) / (a - 2b + c)` from the `f64` magnitudes of the bins `k - 1`, `k`, `k + 1` (0 when the denominator is not negative), `f = ((k + delta) / 1024 wrapped into [-0.5, 0.5)) / 4`, the range `[-0.125, 0.125)` cycles per symbol. The estimate has the 90 degree ambiguity of the square grid and cannot resolve a quarter cycle per symbol.
- A search takes windows until one is clear, each after the last at once (without the skip), then holds its estimate and takes no further window; `search()` drops the estimate and begins again after the skip, the power kept; `verify()` takes one window after the skip whose result does not replace the estimate. The fourth powers fill slots 0 to 511, the padding slots 512 to 1023 (B-qam_acquire-5).
- `correct` `false` gives the input bit for bit; `true` turns every symbol back, `x[n] exp(-j 2 pi phi[n])` with `phi` a `u32` phase in units of `2^-32` turn advancing by `round(f 2^32)` per symbol (`libm::sinf`, `libm::cosf` of the phase as an `i32` turn), continuous across estimates, a new estimate from the symbol after its window.
- Storage: the 1024 `C32` of the FFT and its 512 twiddles.

## Decisions

- **B-qam_acquire-1 A window is returned, not kept.** The block holds the estimate of the last clear search window (NaN while searching) and no estimate of a verify window: `process_in_place` returns the window that completed in the call (`AcquireWindow`: its estimate when clear, whether it was a verify window), `window_clear()` keeps the tri-state (`None` before the first window), and the controller of `qam_demod` keeps the last estimate that went to the loops for `acquired_frequency()`, so it keeps its meaning over a restart. The return value carries the verify estimate to the one caller that needs it, and the block alone reports a verify window through `window_clear()` and the return value.
- **B-qam_acquire-2 The kind cost** covers the normalized fourth power with its two divisions and the 1024-point `fft` with the peak search per window of 512 symbols, and with `correct` also a sine, a cosine and the complex product per symbol.
- **B-qam_acquire-3 No `constellation`.** The fourth-power estimate does not depend on the constellation, so the `constellation` of `qam_demod` goes to `costas`, `equalize` and `symbol_demap`, not here.
- **B-qam_acquire-4 One window for every order.** The window of 512 symbols and the threshold 12 hold from `qpsk` to `qam1024`: the fourth-power line of the denser grids gives about the self-noise of 64-QAM, so they are detected and estimated as well, and a longer window would only delay the acquisition.
- **B-qam_acquire-5 The padding is written per symbol.** `collect` writes a zero to slot `i + 512` together with the fourth power to slot `i` of the same symbol; the same bits as a `fill` of the padding before the FFT. The `fill` is slower at `sse2` on `znver2` and at `avx2` on `znver3` and `alderlake`, faster at `sse2` on `skylake` and at `neon` on `cortex-a76`; the store per symbol stays, as the losses of the `fill` are not outweighed elsewhere (Forms tried).

## Forms tried

- The padding as a `fill` before the FFT (CI run 52388395664, `qam_acquire_block`, cycles per sample, store per symbol -> `fill`): 1.1 % slower at `sse2` on `znver2` (44.08 -> 44.57), 0.9 % / 0.5 % at `avx2` on `znver3` / `alderlake` (27.08 -> 27.33, 32.75 -> 32.93); 2.5 % faster at `sse2` on `skylake` (52.13 -> 50.81), the other levels at most 0.7 % slower and up to 6.1 % faster (`neon` on `cortex-a76` 48.39 -> 45.43).
