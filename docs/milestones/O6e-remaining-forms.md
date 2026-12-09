# O6e — The remaining scalar forms: vectorised and fast without vectorisation

> Plan: [O6c](O6c-scalar-forms.md), [O6d](O6d-vectorisable-blocks.md) (runs of lanes, D3483) · Open items it works on: IO6d-2, IO6d-3, IO6d-4, IO6d-5, IO6d-7, IO6d-9, IO6c-1, IO6c-4 ([open-items.md](../open-items.md))

> **Status: steps 1 to 3 done (2026-12-09)**, steps 4 and 5 open. Step 1: the filters with the ring of D3455 take blocks of taps and steps of outputs (D3500), `dot_real` `Q15` runs of lanes (D3501, D3505); `fir_interpolate_short`, `dot` `CQ15`, `dot_complex` and `biquad_cq15` keep their form with the gaps of IO6e-1 to IO6e-4 (D3502 to D3505). Step 2: loops over pairs in `scalar/block.rs` (D3506); the `U8` conversions take runs of pairs (`convert`) and runs of lanes (`convert_out`), the signed conversions keep their form (D3507, IO6e-6); the `f32` and `C32` element-wise kernels keep the blocks of O6c (D3508, IO6e-5). Step 3: the halfband decimators split the window once per run of groups (D3509, IO6d-7 closed); the gaps of the kernels O6d changed stay with their causes (D3510, IO6e-7); `duc_scalar` reaches a gain of the vectorisation above 1 with the filter form of D3500, the other gains below 1 stay with their causes (D3511, IO6e-8). Decision numbers D3500 to D3549, open items IO6e-1 …. No seeds.

## Goal

The maintainer's order of 2026-12-08: finish the goal of O6c for the kernels O6d did not reach — one scalar form per kernel that the compiler vectorises **and** that is fast without vectorisation (the proxy `scalar-a72`), **without any switch**. O6d found the cause for the element-wise `Q15` / `CQ15` kernels (LLVM unrolls the blocks fully before the loop vectorizer, D3483) and fixed it with runs of lanes; the families below still have the weak vector code of O6c, e.g. `fir_scalar` at `sse2` 38.0 → 147.8, `convert_cs16_scalar` at `sse2` 0.78 → 3.65 cycles per sample.

The maintainer's decisions of 2026-12-08 that bind this round: `equalize` keeps the O6c form (IO6d-6, not in scope); the contracts stay (the order of the `f32` sums, IO6-9; rounding with saturation, IO6c-2); the SIMD paths that the gate flags go to round O7 after O6e.

## Rules

The rules of O6d stay unchanged: one form per kernel, no switch of any kind for speed, no intrinsics / `asm!` / `unsafe` in `sdrk-core`; contracts unchanged; the SIMD gate D321 with honest waivers, switching a SIMD entry to the scalar code is forbidden, SIMD paths are not optimised (O7); never loosen a test, limit, bound or guard; cycles per sample on both models, measured in CI; an independent review before the merge.

**The bar for a form** (both models), as in O6d: the proxy not slower than main (noise 0.5 %); the vector code of the scalar entry at `avx2`, `neon` and `simd128` back to at least the figure before O6c (63db4174) where reachable, and a gain of the vectorisation of at least 1.05 at every level where the kernel is expected to vectorise; where both cannot be reached the proxy keeps main's figure and the gap is reported with its cause.

## Scope

| # | Item | What O6d found | Target |
| --- | --- | --- | --- |
| 1 | IO6d-5: the filters with the ring of D3455 (`fir`, `fir_interpolate`, `fir_interpolate_real`, short interpolate), `dot` `Q15` / `CQ15`, `dot_complex`, `biquad_cq15` | not analysed | the bar |
| 2 | IO6d-2: the `f32` / `C32` element-wise kernels (`add`, `add_real`, `mul`, `mul_real`, `interleave`, `deinterleave`, `scale`, `window`, `mag_sq`, `mag`) | runs of lanes break the paired loads (`ldp`) of `cortex-a72`, the proxy got slower | a form that keeps the pairs (e.g. runs of pairs of consecutive samples) and vectorises |
| 3 | IO6d-4: the conversions (`convert`, `convert_real`, `convert_out`, `convert_out_real`) | inconclusive | the bar |
| 4 | IO6d-3: the remaining gaps of the kernels O6d changed (`stereo_matrix`, `scramble`, `deinterleave` `CQ15` at `neon`, `add` `CQ15` / `mag_sq` `Q15` at `simd128`, the block step) | causes known | closed where a form reaches the bar, else kept with the cause |
| 5 | IO6d-7: `halfband_decimate_real_q15` (proxy 1.26 / 1.15) | the direct window reads lose the vector code | e.g. deinterleave the window once per block |
| 6 | IO6d-9: gains of the vectorisation below 1 (`duc`, `duc_cq15`, `noise_blank`, `fm_demod`) | causes known (model cost of 128-bit `fmul` on `cortex-a72`, recursions) | a form with gain ≥ 1, else the cause stays |

## Not in O6e

`equalize` (IO6d-6, the maintainer keeps the O6c form); the counter-model-only gaps of IO6d-8 (recursions and port-bound loops); contract changes; all SIMD paths (round O7: IO6-8, IO6c-3, IO6c-5, IO6c-7 a, IO6d-1); the restructuring; the embedded CI.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Item 1, family by family: analyse with `cargo xtask vectorize` (per loop, D3481) and llvm-mca of the hot loop on `cortex-a72` and the vector levels; write the form; measure in CI | per kernel: proxy main → now, vector code before O6c / main / now per level, gain, gate |
| 2 | Items 2 and 3 | as step 1 |
| 3 | Items 4 to 6 | as step 1, or the cause |
| 4 | One full measurement, records, `benches/limits.json`, `benches/vectorize.json`, docs, the overview page, decisions, open items; the list of SIMD paths that the gate now flags, handed to O7 | `cargo xtask check` passes, `verify_cycles_page.py --doc` 0 differences |
| 5 | Independent review; PR | the maintainer merges |

## Acceptance

- no new switch in the scalar code; the proxy of no entry slower than on main;
- for every kernel of the scope: the bar reached, or the gap with its cause and an open item;
- the list of flagged SIMD paths for O7 complete.
