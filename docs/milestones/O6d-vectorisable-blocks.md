# O6d — Block forms that the loop vectorizer recognises

> Plan: [O6c](O6c-scalar-forms.md) (one scalar form per kernel, fast on the microcontroller proxy `scalar-a72`) · Open items it works on: IO6c-1, IO6c-4, IO6c-6, IO6c-7 (b, c), IO6-3, IO6-10 ([open-items.md](../open-items.md))

> **Status: done (2026-12-08, merged with PR #243; the O6 series closed on 2026-12-11 by D3519: IO6d-1 handed to round O7, IO6d-8 stays open outside the series, the other IO6d items closed before, see [the close](O6e-remaining-forms.md#the-close-of-the-o6-series-d3519))**: the maintainer's go of 2026-12-08 ("machen"), branch `o6d-vectorisable-blocks`. Step 1 done (D3480 to D3482). Step 2 done for the element-wise family (D3483 to D3486), not for the filters, `dot`, `dot_complex` and `biquad_cq15` (IO6d-5). Step 3 (D3487, D3488): the forms of `equalize` and `halfband_decimate_real_q15` reached the targets on the proxy but made the vector code slower, so the O6c forms stay (IO6d-6, IO6d-7); `biquad`, `rfft_1024`, `fir_decimate_cq15` above 1.10 on the counter model only (IO6d-8). Step 3, item 4 (D3490): the causes, IO6d-9. Step 4 (D3489): composed opponents for `ddc`, `duc` and `fm_demod`, judged on the proxy. Step 5 (D3491): the causes per kernel in IO6-3 and IO6-10. Step 6 (D3492): the complete measurement of CI run 48087456982. The independent review (D3493): every remaining gap of the changed kernels with its cause in IO6d-3, the waiver texts and the `fm_demod` opponent text corrected (`fm_demod` measured again, CI run 48138397987). Results below. Decision numbers D3480 to D3493, open items IO6d-1 to IO6d-9. No seeds.

## Goal

The goal of O6c, in the maintainer's words of 2026-12-07 (rendered in English): a scalar form that the compiler vectorises **and** that is fast without vectorisation, **without any switch**. O6c reached the second half: on the proxy the entries above 1.10 fell from 36 to 13. It missed the first half in many kernels: the block forms of O6c (`scalar/block.rs`, blocks of 2 to 16 samples) are often not taken by LLVM's loop vectorizer, only by the SLP vectorizer or not at all. The vector code of the scalar entries got slower, e.g. `add_cq15_scalar` at `simd128` 0.39 → 5.93, `fir_scalar` at `sse2` 38.0 → 147.8, `mul_cq15_scalar` at `avx2` 1.73 → 5.89 cycles per sample (IO6c-1, IO6c-4). The maintainer decided on 2026-12-08 to look for block forms that keep the proxy figures of O6c and get the vector code back.

## Rules

- All rules of O6c stay: one form per kernel, **no switch of any kind for speed**, no intrinsics, no `asm!`, no `unsafe`; the SIMD gate D321 with honest waivers; switching a SIMD entry to the scalar code is forbidden; contracts unchanged — including the two the maintainer confirmed on 2026-12-08: the order of the `f32` sums (IO6-9) and rounding with saturation instead of truncation (IO6c-2).
- **The bar for a form** (both on the reference and the counter model):
  - the proxy `scalar-a72` not slower than the O6c form on main (noise: 0.5 %);
  - the vector code of the scalar entry at `avx2`, `neon` and `simd128` back to at least main's figure before O6c (63db4174) where reachable, and in any case a gain of the vectorisation of at least 1.05 at every level where the kernel is expected to vectorise.
  - Where both cannot be reached, the proxy keeps the O6c figure and the gap is reported with its cause.
- **Measure first:** step 1 fixes the vectorisation report, so that its verdict is trustworthy before forms are judged by it.
- Techniques to try: the block body written as a loop over the lanes of a fixed-size array (`for i in 0..N` on `[T; N]`), which LLVM can vectorise as a loop and unroll for the proxy; `as_chunks` with blocks whose size is a multiple of the vector width of every level (8 or 16); the remainder in a separate, simple loop; no `#[inline(never)]` and no function boundary inside the hot block; the outer loop kept countable (no early exit).
- Speed is cycles per sample on both models; measurements in CI; never loosen a test, limit, bound or guard; an independent review before the merge.

## Scope

| # | Item | Today (main c0cefa4e) | Target |
| --- | --- | --- | --- |
| 1 | IO6c-1 (f): `cargo xtask vectorize` cannot tell a block loop from the remainder loop after it (same source location), so `add_cq15` and `add_real_q15` show "vectorised" at `simd128` while their block loops stay scalar | `note` entries in `benches/vectorize.json` | the report per loop (block or remainder), with a test; the `note` entries replaced by real verdicts |
| 2 | IO6c-1, IO6c-4: block forms of O6c whose vector code was lost or got weaker (element-wise kernels, conversions, `interleave`, `deinterleave`, `mul` C32 / CQ15, `window`, `mag`; filters with the ring of D3455, `dot` Q15 / CQ15, `scramble`, `stereo_matrix`, `dot_complex`, `biquad_cq15`) at every level with SIMD code | e.g. the three figures in the goal | the bar above |
| 3 | IO6c-6: proxy entries above 1.10 that are not bound by a contract: the five `equalize` entries (about 1.55, above the dev limit: the weight update with the flush of denormals, the finite test by bit masks and the moves between floating-point and integer registers), `halfband_decimate_real_q15` 1.26 / 1.15, `biquad_scalar` 0.79 / 1.14, `rfft_1024_scalar` 1.04 / 1.13, `fir_decimate_cq15_scalar` 0.91 / 1.16 | dev with waivers | at most 1.10, else the cause and an open item; `equalize` at least below 1.50 |
| 4 | IO6c-7 (b): the vectorisation makes `duc_scalar` (`neon`, `cortex-a72`, gain 0.84), `duc_cq15_scalar`, `noise_blank_scalar` and `fm_demod_scalar` (`avx2`, gains 0.92 to 0.97) slower | gain below 1 | gain ≥ 1 or the cause reported |
| 5 | IO6c-7 (c): no plain scalar C opponents for the fused chains `ddc`, `duc`, `fm_demod`; their scalar entries are information against our own scalar | information | composed plain-C opponents (the CMSIS-DSP / liquid stages the chain consists of, built as for the proxy), judged on the proxy |
| 6 | IO6-3, IO6-10: kernels that are not recursions and stay scalar at a level, or whose work stays scalar while a copy or SLP trees vectorise | listed in the items | a vectorised hot loop or the cause |

## Not in O6d

- The SIMD paths flagged by the gate: IO6-8 (5 `Q15` / `CQ15` paths at `simd128`), IO6c-3 (`mag_sq` at `avx512`, `convert_cq15_cu8` at `neon`), IO6c-5 (`biquad_real` `Q15` at `neon`), IO6c-7 (a) (`qam_soft_bits_qam16` at `neon`) — a SIMD round of their own.
- Contract changes (IO6-9, IO6c-2: the maintainer keeps the contracts).
- IO6-12 and IO6-13 (measured in O6c; IO6-13 waits for the embedded round).
- The restructuring of the project; resuming the embedded CI.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Item 1: the vectorisation report per loop; the committed report regenerated | the true baseline of the vector code of every scalar kernel |
| 2 | Item 2, kernel family by family: analyse (remarks, llvm-mca of the hot loop on `cortex-a72` and on the vector levels), write the form, measure proxy, gain and vector code in CI | per kernel: proxy O6c → now, vector code before O6c / O6c / now per level, gate |
| 3 | Items 3 and 4 | per kernel the figures or the cause |
| 4 | Item 5: the composed opponents, the entries judged on the proxy | statuses |
| 5 | Item 6 | per kernel the figures or the cause |
| 6 | Records (one full measurement), `benches/limits.json`, `benches/vectorize.json`, docs, the overview page, decisions, open items; independent review; PR | the maintainer merges |

## Acceptance

- no new switch in the scalar code; the proxy of no entry slower than on main;
- the vectorisation report tells block from remainder loops; every kernel expected to vectorise has a gain of at least 1.05 at each such level, or an open item with the cause;
- the vector code of the scalar entries back at main's figures before O6c wherever reachable, every remaining gap listed with its cause;
- the proxy entries above 1.10 that are not bound by a contract reduced as far as reachable.

## Results

Cycles per sample, reference / counter model (`cortex-a72` / `cortex-a76` on the proxy and at `neon`, `znver3` / `alderlake` at `avx2` and `simd128`), CI runs 48087456982 (complete) and 48107778100 (`equalize`, `halfband_decimate_real`).

Step 4, the composed opponents on the proxy `scalar-a72` (D3489):

| Entry | Ours | Opponent | Ratio | Status |
| --- | --- | --- | --- | --- |
| `ddc_scalar` | 45.21 / 54.31 | 55.24 / 63.68 | 0.82 / 0.85 | release |
| `ddc_cq15_scalar` | 56.27 / 52.82 | 132.10 / 112.94 | 0.43 / 0.47 | release |
| `duc_scalar` | 176.23 / 194.98 | 155.37 / 171.72 | 1.13 / 1.14 | dev (IO6c-6) |
| `duc_cq15_scalar` | 154.91 / 156.85 | 229.50 / 224.02 | 0.67 / 0.70 | release |
| `fm_demod_scalar` | 93.00 / 85.09 | 128.70 / 111.64 | 0.72 / 0.76 | release (accuracy waiver) |
| `fm_demod_cq15_scalar` | 131.58 / 131.91 | own scalar | 1.00 / 1.00 | info (no `Q15` de-emphasis opponent) |

Step 3, the forms measured and dropped (the O6c form stays, D3487, D3488):

| Entry, form | Proxy O6c | Proxy with the form | Vector code that got slower (O6c, which equals main before O6c → form) |
| --- | --- | --- | --- |
| `equalize_scalar`, double buffer and window powers in blocks | 375.85 / 458.03 | 341.70 / 389.11 | `neon` 216.21 / 183.98 → 260.14 / 217.81, `simd128` 125.34 / 112.14 → 160.52 / 141.74, `sse4.2` 135.40 / 133.75 → 160.81 / 157.83 |
| `equalize_scalar`, window powers in blocks only | 375.85 / 458.03 | 361.50 / 426.95 | `sse2` 160.50 / 156.20 → 164.40 / 163.34; `equalize_qam64_scalar` `avx2` 147.07 / 139.13 → 151.23 / 147.90 |
| `halfband_decimate_real_q15_scalar`, sums straight from the window | 30.17 / 28.16 | 21.46 / 20.64 | `avx2` 11.33 / 9.74 → 17.54 / 19.30, `simd128` 17.51 / 16.65 → 24.11 / 23.44, `sse4.2` 16.50 / 16.82 → 18.66 / 25.83 |

Remarks: no core code of steps 3 to 5 is merged; the forms are in the history of the branch (934c5c10, 45136949). The gains below 1 (item 4) and the kernels that stay scalar (item 6) have their causes in IO6d-9, IO6-3 and IO6-10.
