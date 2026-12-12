# O8 — SIMD paths of `equalize`

> Plan: [O7](O7-simd-paths.md) (decision D3539: IO7-8 a round of its own) · Open item: IO7-8 ([open-items.md](../open-items.md))

> **Status: in progress (2026-12-12)**, the maintainer's go of 2026-12-12 ("1 ja, 2 ja" to "#256 mergen und O8 starten?"). Step 1 done (D3570, D3571). Steps 2 and 3 done (D3572, D3573): a SIMD loop of its own at every level, bit-exact, the switch removed; the [result of step 2](#result-of-step-2-d3573); three levels still slower than the scalar on a model (IO8-1 `sse4.2`, IO8-2 `neon` on `cortex-a72`, IO8-3 `simd128`). Step 4 done (D3574, CI run 48992642031): the complete measurement merged, the same figures as step 2, nine `cycle_waiver`s naming IO8-1 to IO8-3, IO7-8 closed; the [result of step 4](#result-of-step-4-d3574). Step 5: review done, its fixes in D3575 (the 256-QAM select tree at `sse2`, `sse4.2` and `avx512`, the `f32` step for the grids at `neon`, the two changes of step 2 separated; CI run 49005101192): 24 of 30 entries and levels pass D321, six `cycle_waiver`s remain (IO8-1 `sse4.2` `equalize`; IO8-2 `neon` `equalize`, `equalize_qam16`; IO8-3 `simd128` `equalize`, `equalize_qam16`, `equalize_qam64`); the [result of the review](#result-of-the-review-d3575). PR #264 replaced by the pull request of the branch `o8-equalize-simd-2`, rebased onto main (rule 38; D841 moved to decisions-obsolete.md as superseded by D3572), the maintainer merges. Decision numbers D3570 to D3619, open items IO8-1 …. No seeds.

## Goal

`equalize`, `equalize_qam16` and `equalize_qam64` have no SIMD path of their own: at every SIMD level `Simd` runs the scalar's loop (`<sdrk_core::Scalar as Equalize>::equalize`, `crates/backends/sdrk-backend-simd/src/equalize.rs`), and the facade delegates to `Scalar` (D841 of M43, 2026-11-06: a dispatched `dot_complex` call per symbol cost more than the scalar's filter loop). That is a switch of SIMD entries to the scalar code, which the maintainer forbade on 2026-12-05; the rule postdates D841.

It also ties every level to the scalar form. When O6b removed the x86 forms of the QAM decision from the scalar code (D1602 and D1614, reversed by D3408), `equalize_qam64` at `avx2` went from 123.9 / 138.1 to 147.1 / 139.1 cycles per symbol, because it is the same code as `equalize_qam64_scalar`.

O8 gives `equalize*` **a real SIMD path at every SIMD level**, faster than its scalar on both models, and removes the switch.

## Rules

- **Real SIMD code** in `crates/backends/sdrk-backend-simd`, per level (`sse2`, `sse4.2`, `avx2`, `avx512`, `neon`, `simd128`).
  - **Forbidden:**
    - calling the scalar's loop or a scalar step function for the main work of a symbol;
    - making the scalar code slower;
    - changing the scalar forms of O6c to O6e.
  - The scalar code (`crates/core/sdrk-core`) stays as it is. Shared helpers in `kernels/equalize.rs` may be exposed to the backend only if their code does not change.
- **Normal code over `asm!`**: intrinsics or `fearless_simd` only; no new `asm!`.
- **The contract is unchanged** (`docs/kernels.md`, "`equalize`"):
  - bit-exact with the scalar and `Reference`, which follows the float32 model step by step;
  - no FMA;
  - the order of `dot_complex` (eight partial sums, D803);
  - the window power summed in ascending order;
  - the decisions of `Qam::decide` and the PSK rules;
  - the tracker of `costas`.
- **No loosening:** never loosen a test, bound or guard, and never re-point a reference. No special cases by input class or entry name.
- **If the contract blocks a fast SIMD form:** report it with figures as an open item (IO8-n), for example the serial window power of step 4. A contract change is decided by the maintainer only.
- **The x86 QAM decision forms** (branch-free selects, index decisions, D1602 / D1614) may return, but only in the SIMD path of their level, never in the scalar code.
  - Data-dependent branches are judged by `cycles + mispredictions × penalty` (D1611, D1614). Measure them with `cargo measure <entry> --branches`.
- **Speed** is cycles per symbol on both models of each level:
  - llvm-mca 23.1.1 with D942 + D3353; `simd128` through wasmtime / Cranelift as in O4;
  - check first that `costas` reproduces 86.13 / 54.10 at `neon`;
  - measured in CI.
- **Targets per entry:**
  - (a) faster than its scalar on both models (D321);
  - (b) the release limit against GNU Radio with VOLK kept;
  - (c) `equalize_qam64` at `avx2` at least as fast as before O6b (123.9 / 138.1).
- **If a level cannot beat its scalar** after an honest attempt: keep the best real SIMD form, report the cause, and give it a `cycle_waiver` naming an open item. Never fall back to the scalar's loop.
- **Reporting:** name every kernel with its variant (`equalize_qam16_scalar`, `equalize_qam16` + level). An independent review comes before the merge.

## Baseline (main 54b2e874)

Cycles per symbol, reference model / counter model. The SIMD entry has the same figures as its scalar at every level, because it runs the same code. GNU Radio is `linear_equalizer` with `adaptive_algorithm_nlms` and VOLK (D2543); at `simd128` the opponent is our scalar.

| Level | Models | `equalize` | `equalize_qam16` | `equalize_qam64` | GNU Radio (QPSK / QAM) |
| --- | --- | --- | --- | --- | --- |
| sse2 | skylake / znver2 | 160.50 / 156.20 | 175.46 / 168.17 | 189.61 / 180.29 | 355.18 / 390.47; 357.76 / 396.73 |
| sse4.2 | skylake / znver2 | 135.40 / 133.75 | 149.09 / 146.32 | 167.15 / 157.84 | 271.02 / 292.38; 273.34 / 297.82 |
| avx2 | znver3 / alderlake | 111.94 / 115.97 | 122.03 / 125.05 | 147.07 / 139.13 | 1074.99 / 288.37; 1088.28 / 293.14 |
| avx512 | znver4 / sapphirerapids | 104.01 / 110.71 | 110.35 / 121.85 | 124.34 / 135.92 | 1094.85 / 303.72; 1100.18 / 308.56 |
| neon | cortex-a72 / a76 | 216.21 / 183.98 | 221.29 / 184.09 | 244.37 / 189.01 | 329.80 / 359.68; 357.37 / 388.90 |
| simd128 | znver3 / alderlake | 125.34 / 112.14 | 128.94 / 112.10 | 125.92 / 128.71 | (our scalar) |

The scalar entries at `scalar-a72` (378.85 to 402.94 against GNU Radio as plain C, IO6d-6) are not part of O8.

## Analysis (step 1, D3570)

**Method.** `cargo measure equalize` per level on main 1824686f (the code of the baseline; the commit after it changed only this file), locally, with `SDRK_MCA_DEBUG=2` (every simulated unit with its instructions), whole-loop mode, llvm-mca 23.1.1 with D942 and D3353. First the reproduction of `costas` at `neon`: 86.13 / 54.10, passed. The workload is the one of the baseline: 11 forward taps, no feedback taps, decision mode, so every entry runs the linear path of the scalar (`equalize_linear`: runs of 64 symbols on the split working copy, D840). The SIMD entry and its scalar run the same code at every level (D841), so the units below are those of both.

The local totals differ from the CI baseline by up to 4 % at `avx2` (local `equalize` 107.88 / 108.02, CI 111.94 / 115.97; `equalize_qam64` 145.02 / 144.08, CI 147.07 / 139.13); at the other levels by at most 1.3 %. The split below is from the local runs; the judged figures stay those of CI.

The units are the whole-loop regions of llvm-mca: each loop path, simulated back to back with itself, weighted by how often it runs per symbol. The symbol path is one region per symbol (the filter, the step, the 8-lane body of the weight update at `avx2` and `avx512`); the weight update outside it is a loop of its own.

### Where the cycles go: `equalize` (QPSK)

Cycles per symbol, whole-loop, local runs.

| Part | sse2 `skylake` | sse2 `znver2` | sse4.2 `skylake` | sse4.2 `znver2` | avx2 `znver3` | avx2 `alderlake` | avx512 `znver4` | avx512 `sapphirerapids` | neon `cortex-a72` | neon `cortex-a76` | simd128 `znver3` | simd128 `alderlake` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Symbol path | 103.13 | 96.12 | 94.16 | 90.14 | 70.17 | 72.28 | 69.17 | 77.22 | 130.09 | 108.03 | 83.84 | 69.17 |
| Weight update loop | 46.83 | 45.78 | 26.37 | 28.29 | 26.48 | 26.72 | 26.48 | 26.04 | 54.39 | 48.27 | 24.33 | 25.14 |
| History insert of a run | 4.06 | 5.32 | 4.39 | 5.32 | 5.06 | 3.77 | 1.07 | 1.24 | 6.72 | 8.04 | 5.53 | 5.53 |
| Window powers of a run | 3.19 | 3.88 | 3.19 | 3.88 | 2.08 | 1.30 | 2.08 | 1.30 | 9.71 | 11.05 | 4.81 | 5.83 |
| Steps `mu / (P + eps)` of a run | 1.65 | 2.28 | 1.66 | 2.09 | 1.40 | 1.97 | in the rest | in the rest | 11.03 | 4.53 | 2.29 | 2.40 |
| Per-run code and the rest | 3.71 | 4.10 | 3.65 | 4.09 | 2.69 | 1.98 | 3.23 | 2.52 | 4.30 | 4.11 | 5.36 | 4.15 |
| Total (local) | 162.57 | 157.48 | 133.42 | 133.81 | 107.88 | 108.02 | 102.03 | 108.32 | 216.24 | 184.03 | 126.16 | 112.22 |

Remarks:

- The weight update loop: at `sse2`, `sse4.2`, `neon` and `simd128` the update of the 12 padded taps is a vector loop of three iterations of four lanes outside the symbol path (51, 36, 33 and 41 instructions per iteration). At `avx2` and `avx512` the compiler vectorizes it with 8 lanes: one iteration of 8 lanes inside the symbol path and the 4 remaining lanes as a scalar loop of 4 iterations with a branch per component (`flush_denormal` as a compare and a jump, 37 instructions per iteration). That scalar remainder costs 26 cycles per symbol, a quarter of the total.
- At `sse2` the update loop takes 15.6 cycles per iteration: SSE2 has no unsigned maximum, so the finite test of the scalar (`not_finite_acc`, D1417, one form since O6b) is emulated with `pxor`, `pcmpgtd` and a blend per component and lane.
- At `avx512` the history insert is vectorized (gathers and `vpermps`, 8 symbols per iteration, a scalar rest); the steps are among the units below the 99 % coverage.
- At `neon` the divisions of the steps cost 11.03 cycles on `cortex-a72` (vector `fdiv`, 44.13 cycles per four steps) and 4.53 on `cortex-a76`; the window powers 9.71 / 11.05.

### The symbol path by part

Each part's instructions simulated alone (back to back with themselves; the parts overlap in the path, so the column does not add up to the path).

| Part | neon instructions | neon `cortex-a72` | neon `cortex-a76` | avx2 instructions | avx2 `znver3` | avx2 `alderlake` | sse2 instructions | sse2 `skylake` | sse2 `znver2` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Filter (two passes of 12 lanes, the tree of each part) | 85 | 57.12 | 39.08 | 80 | 15.15 | 17.17 | 103 | 19.69 | 27.39 |
| Step: finite tests, phase, derotation, decision, `mse`, error, `g`, tracker | 132 | 46.84 | 50.57 | 148 | 49.51 | 59.57 | 166 | 65.15 | 48.17 |
| Update: the 8-lane body (`avx2`), the reduction of the finite test (`sse2`) | — | — | — | 62 | 12.94 | 12.60 | 56 | 11.35 | 14.54 |
| Output, mode, loop control | 22 | 8.05 | 8.03 | 13 | 2.54 | 2.42 | — | — | — |
| The path (as one region) | 269 | 130.09 | 108.03 | 336 | 70.17 | 72.28 | 357 | 103.13 | 96.12 |

Remarks:

- The step's figure is the sum of its parts; at `avx2` its `mse` part alone reads 25.05 / 30.12, the chain through the stored `mse`, which the path hides.
- The QPSK symbol path is close to its port bound at `neon` (efficiency 0.84 / 0.95), `avx2` (0.81 / 0.85) and on `znver2` (0.96), so instructions count there; less so at `avx512` (0.79 / 0.72) and on `skylake` (0.62 at `sse2`, 0.64 at `sse4.2`), where the chain from symbol to symbol shows. The 64-QAM path is latency-bound (below).
- The filter is two passes of 4-lane vectors on every level, `avx2` and `avx512` included (`xmm`): per part a block loop of one iteration, the half block, then the tree of that part alone (two shuffles and two additions per part at `avx2`, three `dup` and three additions per part at `neon`).

### The decision: the symbol path per constellation

Cycles per symbol of the symbol path, whole-loop, local runs.

| Level | Models | QPSK | 16-QAM | 64-QAM |
| --- | --- | --- | --- | --- |
| sse2 | `skylake` | 103.13 | 112.16 | 131.16 |
| sse2 | `znver2` | 96.12 | 108.11 | 119.14 |
| sse4.2 | `skylake` | 94.16 | 108.17 | 128.16 |
| sse4.2 | `znver2` | 90.14 | 101.15 | 115.64 |
| avx2 | `znver3` | 70.17 | 79.18 | 107.16 |
| avx2 | `alderlake` | 72.28 | 86.24 | 108.22 |
| avx512 | `znver4` | 69.17 | 74.19 | 89.68 |
| avx512 | `sapphirerapids` | 77.22 | 83.25 | 101.26 |
| neon | `cortex-a72` | 130.09 | 134.09 | 157.09 |
| neon | `cortex-a76` | 108.03 | 107.05 | 112.06 |
| simd128 | `znver3` | 83.84 | 88.19 | 85.17 |
| simd128 | `alderlake` | 69.17 | 70.33 | 86.83 |

Remarks:

- 64-QAM (the table form `Qam64Table` on every target since O6b): per component `max`, `min`, a conversion to an integer and a table load, on the chain from one symbol to the next; the path is latency-bound (`avx2` 107.16 cycles against a port bound of 63.00). This is the loss of O6b at `avx2` (123.9 / 138.1 before, D1602).
- 16-QAM at `sse2`: the selects of `Qam16Decide` compile to data-dependent branches (ten paths of 4 % to 17 % of the symbols); llvm-mca does not price their mispredictions (D1611).
- QPSK at `simd128`: Cranelift compiles the two sign decisions to branches (four paths of about 25 % each), mispredicted on random symbols; the same costs are not in the cycles.
- The decision alone (simulated as above): `neon` QPSK with the derotation 18 instructions, 6.07 / 6.04 cycles; 16-QAM 13 instructions, 13.02 / 9.02; 64-QAM 27 instructions, 25.11 / 13.07.

### What the compiler vectorizes

| Step | `sse2` | `sse4.2` | `avx2` | `avx512` | `neon` | `simd128` |
| --- | --- | --- | --- | --- | --- | --- |
| Filter | 4 lanes, two passes | 4 lanes, two passes | 4 lanes (`xmm`), two passes | 4 lanes (`xmm`), two passes | 4 lanes, two passes | 4 lanes, two passes |
| Tree | per part | per part | per part | per part | per part | per part |
| Weight update | 4-lane loop, emulated unsigned maximum | 4-lane loop | 8 lanes, scalar remainder with branches | 8 lanes, scalar remainder with branches | 4-lane loop | 4-lane loop |
| Window powers of a run | across windows | across windows | across windows | across windows | across windows | across windows |
| Steps of a run | 4-lane divisions | 4-lane divisions | 8-lane divisions | in the rest | 4-lane divisions | 4-lane divisions |
| History insert | scalar | scalar | scalar | 8 lanes (gathers) | scalar | scalar |
| Phase, derotation, decision, `mse`, error, tracker | scalar | scalar | scalar | scalar | scalar | scalar |
| History move (once per run) | `memmove` | `memmove` | `memmove` | `memmove` | `memmove` | `memmove` |

### What the contract allows and what it costs

- **The chain from symbol to symbol is the algorithm, not the contract:** the weights of symbol `k + 1` depend on `g` of symbol `k`, and its output on those weights. At `avx2` the chain is about 55 cycles on `znver3` (an estimate: the sum of the latencies of its operations) (`g` → product → difference → `flush_denormal` → product with the window → partial sum → tree → derotation → decision → error → `g`). Every form must run it in order.
- **Step 4 (the window power in ascending order from `+0.0`)** forbids a sliding sum (`P + |x_new|² - |x_old|²`), but the scalar already computes all windows of a run side by side (D840), vectorized across windows: 2.08 to 3.88 cycles per symbol on x86, 4.81 / 5.83 at `simd128`, 9.71 / 11.05 at `neon`. A sliding form would save at most these figures less about two operations per symbol; at `neon` at most 5 % of the total, elsewhere at most 4 %. Not a blocker of the targets; no open item now (one is opened if step 2 shows otherwise).
- **The division `mu / (P + 1e-6)`** has no bit-exact cheaper form; the scalar already divides 4 or 8 steps per instruction once per run. Its cost at `neon` `cortex-a72` (11.03) is the price of the contract; not a blocker.
- **The order of `dot_complex`** (element `i` to partial sum `i mod 8`, the tree) is no obstacle: 8 lanes at `avx2` are exactly the eight partial sums, 4 lanes are half of them, and the tree of both parts can run in one vector.

## Plan of the SIMD form (step 1, D3571)

The SIMD path is its own code in `crates/backends/sdrk-backend-simd/src/equalize.rs`: the linear path (`M = 0`) in runs of 64 symbols on a split working copy as the scalar (the same arithmetic per symbol, so the same bits), the joint path (`M > 0`) and the blind start of the square grids. The scalar code stays as it is; from `sdrk-core` only shared helpers are exposed with their code unchanged (the table pair of the tracker `interp_f32_pair` or its table, `integrate`, `phase_step_f32`, `not_finite`, `flush_denormal`, `Qam` levels and thresholds, the constants), never `step`, `step_mma`, `update_split`, `dot_split`, the loops or `Equalize for Scalar`. Every form is checked bit for bit against the scalar and `Reference` at every level (natively, `neon` under QEMU, `simd128` under wasmtime, `avx512` under SDE).

**The common form (every level):**

1. **The update fused with the next filter.** One pass over the padded taps computes for symbol `k` the new weights `w' = flush_denormal(w - g conj(x_k))` (masked to `+0` on the padding), stores them, and adds the products `w' x_(k+1)` of the next window (one element further, the same history) to the eight partial sums of symbol `k + 1`. Each operation is the scalar's, so the bits are those of the update followed by the filter; the weights are loaded once instead of twice and the loop control and the separate update loop disappear (the update loop is 24 to 54 cycles per symbol now, the filter 80 to 103 instructions). A symbol without an update (`g` not finite, a silent window, a non-finite input or output) runs the plain filter pass; an update with a non-finite weight restores the start weights and runs the plain filter of the next symbol again (the rare path of D806).
2. **The tree of both parts in one vector:** the partial sums of the real and the imaginary part side by side, `s[k] = a[k] + a[k + 4]`, `t[k] = s[k] + s[k + 2]`, `t[0] + t[1]` for both parts with two shuffles and three additions in all (now per part).
3. **The step on vectors of the two components** where it pays (by cycles per level): the derotation and the rotation of the error as products of `(re, im)` with `(c, c)` and the swapped vector with `(s, -s)` (`x - y` is `x + (-y)` exactly, `(-a) b` is `-(a b)`), the decision per component in lanes, `ed`, `g = m e`. `mse` and the tracker stay serial (a recursion, D608) with the shared helpers of `costas`.
4. **The finite test of the update** as an or of lane compares of the magnitude bits against `0x7f7f_ffff` (no unsigned maximum; the same outcome as `not_finite_acc`), one test per symbol.
5. **The start of a run** (insert, window powers, steps) in explicit vectors of the level, in the order of the contract.

**Per level:**

| Level | Lanes of the fused pass | 16-QAM decision | 64-QAM decision | Finite test | Expected gain (where from) |
| --- | --- | --- | --- | --- | --- |
| `sse2` | 4 (`f32x4`, three blocks for 12 taps) | branch-free selects: compares with `QAM16_T1..T3`, `and` / `andnot` / `or` | the index form of D1602 on lanes (`cvttps2dq` of the clamped `t`) and the select tree, the cheaper by cycles + mispredictions (D1611) | `pcmpgtd` on the magnitude bits | the update loop with its emulated maximum (46.83 / 45.78), the 16-QAM branches |
| `sse4.2` | 4 | `blendvps` selects | the index form with `pshufb` on the level bytes or the select tree (D1611) | `pcmpgtd` + `ptest` | the update loop (26.37 / 28.29), the 64-QAM chain |
| `avx2` | 8 (`ymm` = the eight partial sums) + 4 (`xmm`) for 12 taps | `vblendvps` selects | the index form with `vpermps` on the 8 levels (one instruction per lane vector) | `vpcmpgtd` + `vptest` | the scalar remainder of the update (26.48 / 26.72), the 64-QAM chain (107.16 / 108.22 symbol path); target `equalize_qam64` 123.9 / 138.1 or better |
| `avx512` | 16 lanes with a mask for the products (12 taps in one `zmm`), the sums added per block in order (lanes 0 to 7, then 8 to 15) | mask selects | `vpermps` index form | mask compare | the scalar remainder of the update (26.48 / 26.04) |
| `neon` | 4 | `fcmge` + `bsl` | `fcvtzu` of the clamped `t` and `tbl` on the level bytes, or the select tree | `cmhi` on the magnitude bits + `umaxv` once per symbol | instructions (throughput-bound on both models): the update loop (54.39 / 48.27), the filter's 85 instructions, the 64-QAM chain on `cortex-a72` |
| `simd128` | 4 | `f32x4` compares + `v128.bitselect` | `i32x4.trunc_sat` of the clamped `t` and `i8x16.swizzle` on the level bytes, or the select tree | `i32x4.gt_u` + `v128.any_true` | the update loop (24.33 / 25.14), the branches of the QPSK and QAM decisions under Cranelift; no vector across a call (O5) |

Written once against `fearless_simd` where its operations suffice (the 4-lane form of `sse2`, `sse4.2`, `neon` and `simd128`: the fused pass, the tree, the step on two lanes), with paths per level for the decisions, the finite test and the 8- and 16-lane forms of `avx2` and `avx512` (`fearless_simd::kernel!`, intrinsics only, no `asm!`). The PSK loop takes the decision per constellation as the scalar (one loop per decision type), the QAM loops one each.

**Order of the work (step 2):** `avx2` first (the largest losses and target (c)), then `avx512`, `sse4.2`, `sse2`, `neon`, `simd128`; each level measured in CI against its scalar before the next. If a level cannot beat its scalar on both models after an honest attempt, its best real SIMD form stays with a `cycle_waiver` naming an IO8 item.

**As built (D3573, D3575):** one generic form on `f32x4`, monomorphized per level; the fused pass was slower and is removed; the 8 + 4 and 16-lane forms of `avx2` and `avx512` and the index decisions through `fearless_simd::kernel!` were not built (12 padded lanes are three quads either way, and `avx2` and `avx512` meet their targets with the 4-lane form); they stay an untried option of IO8-1 to IO8-3. Chosen per level by cycles: the step (vectors or `f32` components, per decision at `neon`), the 256-QAM decision (select tree or the shared rule), the mask on every quad of the update.

## Result of step 2 (D3573)

Cycles per symbol, whole-loop, CI run 48988427816. SIMD is the entry of the level, scalar its `_scalar` entry; the ratio is SIMD over scalar.

| Entry | Level | Models | SIMD before (= scalar) | SIMD now | Ratio | D321 |
| --- | --- | --- | --- | --- | --- | --- |
| `equalize` | `sse2` | skylake / znver2 | 160.50 / 156.20 | 149.08 / 153.15 | 0.93 / 0.98 | pass |
| `equalize` | `sse4.2` | skylake / znver2 | 135.40 / 133.75 | 143.02 / 147.12 | 1.06 / 1.10 | fail (IO8-1) |
| `equalize` | `avx2` | znver3 / alderlake | 111.94 / 115.97 | 96.30 / 88.59 | 0.86 / 0.76 | pass |
| `equalize` | `avx512` | znver4 / sapphirerapids | 104.01 / 110.71 | 82.33 / 88.58 | 0.79 / 0.80 | pass |
| `equalize` | `neon` | cortex-a72 / cortex-a76 | 216.21 / 183.98 | 222.01 / 157.64 | 1.03 / 0.86 | fail (IO8-2) |
| `equalize` | `simd128` | znver3 / alderlake | 125.34 / 112.14 | 125.79 / 116.40 | 1.00 / 1.04 | fail (IO8-3) |
| `equalize_qam16` | `sse2` | skylake / znver2 | 175.46 / 168.17 | 150.82 / 154.73 | 0.86 / 0.92 | pass |
| `equalize_qam16` | `sse4.2` | skylake / znver2 | 149.09 / 146.32 | 146.77 / 142.59 | 0.98 / 0.97 | pass |
| `equalize_qam16` | `avx2` | znver3 / alderlake | 122.03 / 125.05 | 96.87 / 92.64 | 0.79 / 0.74 | pass |
| `equalize_qam16` | `avx512` | znver4 / sapphirerapids | 110.35 / 121.85 | 83.31 / 91.08 | 0.75 / 0.75 | pass |
| `equalize_qam16` | `neon` | cortex-a72 / cortex-a76 | 221.29 / 184.09 | 228.52 / 164.15 | 1.03 / 0.89 | fail (IO8-2) |
| `equalize_qam16` | `simd128` | znver3 / alderlake | 128.94 / 112.10 | 128.08 / 117.49 | 0.99 / 1.05 | fail (IO8-3) |
| `equalize_qam64` | `sse2` | skylake / znver2 | 189.61 / 180.29 | 153.81 / 157.72 | 0.81 / 0.87 | pass |
| `equalize_qam64` | `sse4.2` | skylake / znver2 | 167.15 / 157.84 | 147.77 / 145.58 | 0.88 / 0.92 | pass |
| `equalize_qam64` | `avx2` | znver3 / alderlake | 147.07 / 139.13 | 100.53 / 97.93 | 0.68 / 0.70 | pass (target 123.9 / 138.1 met) |
| `equalize_qam64` | `avx512` | znver4 / sapphirerapids | 124.34 / 135.92 | 87.82 / 95.11 | 0.71 / 0.70 | pass |
| `equalize_qam64` | `neon` | cortex-a72 / cortex-a76 | 244.37 / 189.01 | 235.30 / 174.86 | 0.96 / 0.93 | pass |
| `equalize_qam64` | `simd128` | znver3 / alderlake | 125.92 / 128.71 | 130.14 / 123.36 | 1.03 / 0.96 | fail (IO8-3) |
| `equalize_qam256` | `sse2` | skylake / znver2 | 181.95 / 177.05 | 165.89 / 169.70 | 0.91 / 0.96 | pass |
| `equalize_qam256` | `sse4.2` | skylake / znver2 | 159.18 / 158.86 | 159.79 / 155.62 | 1.00 / 0.98 | fail (IO8-1) |
| `equalize_qam256` | `avx2` | znver3 / alderlake | 142.06 / 134.12 | 112.30 / 105.76 | 0.79 / 0.79 | pass |
| `equalize_qam256` | `avx512` | znver4 / sapphirerapids | 125.31 / 132.91 | 98.36 / 102.96 | 0.79 / 0.77 | pass |
| `equalize_qam256` | `neon` | cortex-a72 / cortex-a76 | 252.46 / 186.09 | 275.76 / 178.21 | 1.09 / 0.96 | fail (IO8-2) |
| `equalize_qam256` | `simd128` | znver3 / alderlake | 149.03 / 123.19 | 146.14 / 121.42 | 0.98 / 0.99 | pass |

Remarks:

- `equalize_qam1024` is within 2 % of `equalize_qam256` at every level (the same loop with the 1024-QAM grid); at `neon` 275.76 / 178.21 (1.09 / 0.96, IO8-2).
- `avx2-runtime` is within 2.5 % of `avx2` on every entry.
- The forms tried and the reasons for the choices are in D3573: the fused pass of the plan was slower at every level and is removed.
- The composites gain: `qam_demod_block` per input sample, main → now, `sse2` 111.45 / 101.24 → 107.95 / 99.13, `avx2` 62.73 / 65.74 → 59.31 / 61.34.

## Result of step 4 (D3574)

Cycles per symbol, whole-loop, the complete measurement of every entry at every level, CI run 48992642031 (head 563ea4b5; the reproduction of `costas` at `neon` 86.13 / 54.10 passed), merged into `benches/results/cycles`. Reference model / counter model; "before" is main 1824686f, where the SIMD entry ran the scalar's loop; the ratio is SIMD now over scalar.

| Entry | Level | Models | SIMD before (= scalar) | SIMD now | Scalar | Ratio | D321 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `equalize` | `sse2` | skylake / znver2 | 160.50 / 156.20 | 149.08 / 153.15 | 160.50 / 156.20 | 0.93 / 0.98 | pass |
| `equalize` | `sse4.2` | skylake / znver2 | 135.40 / 133.75 | 143.02 / 147.12 | 135.40 / 133.75 | 1.06 / 1.10 | waiver, IO8-1 |
| `equalize` | `avx2` | znver3 / alderlake | 111.94 / 115.97 | 96.30 / 88.59 | 111.94 / 115.97 | 0.86 / 0.76 | pass |
| `equalize` | `avx512` | znver4 / sapphirerapids | 104.01 / 110.71 | 82.33 / 88.58 | 104.01 / 110.71 | 0.79 / 0.80 | pass |
| `equalize` | `neon` | cortex-a72 / cortex-a76 | 216.21 / 183.98 | 222.01 / 157.64 | 216.21 / 183.98 | 1.03 / 0.86 | waiver, IO8-2 |
| `equalize` | `simd128` | znver3 / alderlake | 125.34 / 112.14 | 125.79 / 116.40 | 125.34 / 112.14 | 1.004 / 1.04 | waiver, IO8-3 |
| `equalize_qam16` | `sse2` | skylake / znver2 | 175.46 / 168.17 | 150.82 / 154.73 | 175.46 / 168.17 | 0.86 / 0.92 | pass |
| `equalize_qam16` | `sse4.2` | skylake / znver2 | 149.09 / 146.32 | 146.77 / 142.59 | 149.09 / 146.32 | 0.98 / 0.97 | pass |
| `equalize_qam16` | `avx2` | znver3 / alderlake | 122.03 / 125.05 | 96.87 / 92.64 | 122.03 / 125.05 | 0.79 / 0.74 | pass |
| `equalize_qam16` | `avx512` | znver4 / sapphirerapids | 110.35 / 121.85 | 83.31 / 91.08 | 110.35 / 121.85 | 0.75 / 0.75 | pass |
| `equalize_qam16` | `neon` | cortex-a72 / cortex-a76 | 221.29 / 184.09 | 228.52 / 164.15 | 221.29 / 184.09 | 1.03 / 0.89 | waiver, IO8-2 |
| `equalize_qam16` | `simd128` | znver3 / alderlake | 128.94 / 112.10 | 128.08 / 117.49 | 128.94 / 112.10 | 0.993 / 1.05 | waiver, IO8-3 |
| `equalize_qam64` | `sse2` | skylake / znver2 | 189.61 / 180.29 | 153.81 / 157.72 | 189.61 / 180.29 | 0.81 / 0.87 | pass |
| `equalize_qam64` | `sse4.2` | skylake / znver2 | 167.15 / 157.84 | 147.77 / 145.58 | 167.15 / 157.84 | 0.88 / 0.92 | pass |
| `equalize_qam64` | `avx2` | znver3 / alderlake | 147.07 / 139.13 | 100.53 / 97.93 | 147.07 / 139.13 | 0.68 / 0.70 | pass |
| `equalize_qam64` | `avx512` | znver4 / sapphirerapids | 124.34 / 135.92 | 87.82 / 95.11 | 124.34 / 135.92 | 0.71 / 0.70 | pass |
| `equalize_qam64` | `neon` | cortex-a72 / cortex-a76 | 244.37 / 189.01 | 235.30 / 174.86 | 244.37 / 189.01 | 0.96 / 0.93 | pass |
| `equalize_qam64` | `simd128` | znver3 / alderlake | 125.92 / 128.71 | 130.14 / 123.36 | 125.92 / 128.71 | 1.03 / 0.96 | waiver, IO8-3 |
| `equalize_qam256` | `sse2` | skylake / znver2 | 181.95 / 177.05 | 165.89 / 169.70 | 181.95 / 177.05 | 0.91 / 0.96 | pass |
| `equalize_qam256` | `sse4.2` | skylake / znver2 | 159.18 / 158.86 | 159.79 / 155.62 | 159.18 / 158.86 | 1.004 / 0.98 | waiver, IO8-1 |
| `equalize_qam256` | `avx2` | znver3 / alderlake | 142.06 / 134.12 | 112.30 / 105.76 | 142.06 / 134.12 | 0.79 / 0.79 | pass |
| `equalize_qam256` | `avx512` | znver4 / sapphirerapids | 125.31 / 132.91 | 98.36 / 102.96 | 125.31 / 132.91 | 0.78 / 0.77 | pass |
| `equalize_qam256` | `neon` | cortex-a72 / cortex-a76 | 252.46 / 186.09 | 275.76 / 178.21 | 252.46 / 186.09 | 1.09 / 0.96 | waiver, IO8-2 |
| `equalize_qam256` | `simd128` | znver3 / alderlake | 149.03 / 123.19 | 146.14 / 121.42 | 149.03 / 123.19 | 0.98 / 0.99 | pass |
| `equalize_qam1024` | `sse2` | skylake / znver2 | 181.95 / 177.05 | 165.88 / 169.69 | 181.95 / 177.05 | 0.91 / 0.96 | pass |
| `equalize_qam1024` | `sse4.2` | skylake / znver2 | 159.18 / 158.86 | 156.80 / 154.61 | 159.18 / 158.86 | 0.99 / 0.97 | pass |
| `equalize_qam1024` | `avx2` | znver3 / alderlake | 142.06 / 134.12 | 112.30 / 105.76 | 142.06 / 134.12 | 0.79 / 0.79 | pass |
| `equalize_qam1024` | `avx512` | znver4 / sapphirerapids | 125.31 / 132.91 | 98.36 / 102.96 | 125.31 / 132.91 | 0.78 / 0.77 | pass |
| `equalize_qam1024` | `neon` | cortex-a72 / cortex-a76 | 252.46 / 186.09 | 275.76 / 178.21 | 252.46 / 186.09 | 1.09 / 0.96 | waiver, IO8-2 |
| `equalize_qam1024` | `simd128` | znver3 / alderlake | 149.03 / 123.19 | 146.63 / 122.83 | 149.03 / 123.19 | 0.98 / 0.997 | pass |

Remarks:

- The figures are those of step 2 (run 48988427816) to the hundredth; no `_scalar` entry changed.
- 21 of the 30 entries and levels pass D321 on both models; the nine others keep their best SIMD form with a `cycle_waiver` naming IO8-1 (`sse4.2`), IO8-2 (`neon` on `cortex-a72`) or IO8-3 (`simd128`).
- Target (c): `equalize_qam64` at `avx2` 100.53 / 97.93, below 123.9 / 138.1.
- Target (b): every `equalize*` entry is `info` against GNU Radio with VOLK and far below it (`avx2` `equalize` 96.30 / 88.59 against 1074.99 / 288.37, `neon` 222.01 / 157.64 against 329.80 / 359.68).
- `avx2-runtime` within 2.5 % of `avx2` (`equalize` 96.86 / 90.97, `equalize_qam64` 101.22 / 99.57).
- The composites per input sample, main → now: `qam_demod_block` `sse2` 111.45 / 101.24 → 107.95 / 99.13, `avx2` 62.73 / 65.74 → 59.31 / 61.34, `avx512` 58.85 / 59.47 → 55.25 / 55.33, `neon` 120.48 / 87.60 → 120.88 / 84.55 (`cortex-a72` follows IO8-2; `qam_demod_qam256_block` 125.59 → 127.90 there).

## Result of the review (D3575)

Cycles per symbol, whole-loop, CI run 49005101192 (head 7f9c7ff0), the entries whose figures changed against step 4. Reference model / counter model; the ratio is SIMD over its `_scalar` entry.

| Entry | Level | Models | SIMD at step 4 | SIMD now | Scalar | Ratio | D321 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `equalize_qam256` | `sse2` | skylake / znver2 | 165.89 / 169.70 | 163.76 / 169.56 | 181.95 / 177.05 | 0.90 / 0.96 | pass |
| `equalize_qam256` | `sse4.2` | skylake / znver2 | 159.79 / 155.62 | 152.74 / 149.56 | 159.18 / 158.86 | 0.96 / 0.94 | pass (waiver removed) |
| `equalize_qam256` | `avx512` | znver4 / sapphirerapids | 98.36 / 102.96 | 96.35 / 97.59 | 125.31 / 132.91 | 0.77 / 0.73 | pass |
| `equalize_qam256` | `neon` | cortex-a72 / cortex-a76 | 275.76 / 178.21 | 246.08 / 169.94 | 252.46 / 186.09 | 0.97 / 0.91 | pass (waiver removed) |
| `equalize_qam1024` | `neon` | cortex-a72 / cortex-a76 | 275.76 / 178.21 | 246.08 / 169.94 | 252.46 / 186.09 | 0.97 / 0.91 | pass (waiver removed) |
| `equalize` | `sse4.2` | skylake / znver2 | 143.02 / 147.12 | 141.89 / 146.98 | 135.40 / 133.75 | 1.05 / 1.10 | waiver, IO8-1 |
| `equalize` | `neon` | cortex-a72 / cortex-a76 | 222.01 / 157.64 | 221.85 / 158.64 | 216.21 / 183.98 | 1.03 / 0.86 | waiver, IO8-2 |
| `equalize_qam16` | `neon` | cortex-a72 / cortex-a76 | 228.52 / 164.15 | 229.03 / 165.91 | 221.29 / 184.09 | 1.03 / 0.90 | waiver, IO8-2 |
| `equalize` | `simd128` | znver3 / alderlake | 125.79 / 116.40 | 125.79 / 116.40 | 125.34 / 112.14 | 1.004 / 1.04 | waiver, IO8-3 |
| `equalize_qam16` | `simd128` | znver3 / alderlake | 128.08 / 117.49 | 128.08 / 117.49 | 128.94 / 112.10 | 0.99 / 1.05 | waiver, IO8-3 |
| `equalize_qam64` | `simd128` | znver3 / alderlake | 130.14 / 123.36 | 130.14 / 123.36 | 125.92 / 128.71 | 1.03 / 0.96 | waiver, IO8-3 |

Remarks:

- The other entries and levels move by less than 2 % against step 4 and keep their status; `equalize_qam64` at `avx2` stays at 100.53 / 97.93 (target (c) met).
- The forms measured in the review and the reasons for the choices are in D3575: the per-level forms of the plan (8 + 4 and 16 lanes, index decisions) were not built; the 1024-QAM select tree was slower at every level; the mask on every quad stays (the unmasked full quads were slower or mixed at every level with the two-part zeroing); the earlier better figures at `sse4.2` and `simd128` came with the one-block zeroing, with which the composites `qam_demod_block`, `qam_demod_qam256_block` and `qam_demod_search_block` took 13.4 to 21.1 times (reference model) and 2.0 to 2.6 times (counter model) the cycles of the two-part zeroing at `avx2`, `avx2-runtime`, `avx512` and `simd128` and the same within 1 % at `sse2`, `sse4.2` and `neon` (CI run 48984065349 against 48988427816).
- No `_scalar` entry changed.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Analyse the scalar loop per level: llvm-mca of the hot loop, which steps the compiler vectorises, where the cycles go (filter, decision, window power, weight update, tracker, history move) | a table per level and step; the plan of the SIMD form |
| 2 | The SIMD path, shared where `fearless_simd` allows and per level where it pays: the filter (the eight partial sums of `dot_complex` inline, not a dispatched call), the weight update, the history move, the decision per constellation (PSK, 16-QAM, 64-QAM; a branch-free form where D1611 says so); bit-exactness tests at every level (natively, aarch64 under QEMU, wasm32 under wasmtime, avx512 under SDE) | `equalize*` + level against `equalize*_scalar`, both models |
| 3 | The switch removed: `Simd` no longer calls the scalar's loop, the facade dispatches `equalize` to `Simd`, `backend_for("equalize", C32)` reports `simd`; `docs/backends.md`, `docs/kernels.md` updated, D841 superseded | no entry at any level runs the scalar's loop |
| 4 | One full CI measurement; records, `benches/limits.json` (a waiver only where a level fails after an honest attempt), docs, the overview page, decisions, open items (IO7-8 closed) | `cargo xtask check` passes; `verify_cycles_page.py --doc` gives 0 differences |
| 5 | Independent review; PR | the review's fixes in D3575; the maintainer merges |

## Not in O8

- the scalar code of `equalize` and its `scalar-a72` gap (IO6d-6);
- `costas` (a recursion; it stays with the scalar by D608);
- contract changes, unless the maintainer decides one;
- the other kernels that are not accelerated (`docs/backends.md`, "Not accelerated");
- the remaining waivers IO7-1 and IO7-6.

## Acceptance

- `equalize`, `equalize_qam16` and `equalize_qam64` each have a real SIMD path at `sse2`, `sse4.2`, `avx2`, `avx512`, `neon` and `simd128`. Each is faster than its scalar on both models, or keeps its best form with a waiver and an open item.
- `equalize_qam64` at `avx2` is at 123.9 / 138.1 or better.
- No call to the scalar's loop from `Simd`, no scalar form changed, no new `asm!`, nothing loosened, the same bits as before.
