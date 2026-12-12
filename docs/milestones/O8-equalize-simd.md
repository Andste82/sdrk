# O8 — SIMD paths of `equalize`

> Plan: [O7](O7-simd-paths.md) (decision D3539: IO7-8 a round of its own) · Open item: IO7-8 ([open-items.md](../open-items.md))

> **Status: specified (2026-12-12)**, waiting for the maintainer's go. Decision numbers D3570 to D3619, open items IO8-1 …. No seeds.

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

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Analyse the scalar loop per level: llvm-mca of the hot loop, which steps the compiler vectorises, where the cycles go (filter, decision, window power, weight update, tracker, history move) | a table per level and step; the plan of the SIMD form |
| 2 | The SIMD path, shared where `fearless_simd` allows and per level where it pays: the filter (the eight partial sums of `dot_complex` inline, not a dispatched call), the weight update, the history move, the decision per constellation (PSK, 16-QAM, 64-QAM; a branch-free form where D1611 says so); bit-exactness tests at every level (natively, aarch64 under QEMU, wasm32 under wasmtime, avx512 under SDE) | `equalize*` + level against `equalize*_scalar`, both models |
| 3 | The switch removed: `Simd` no longer calls the scalar's loop, the facade dispatches `equalize` to `Simd`, `backend_for("equalize", C32)` reports `simd`; `docs/backends.md`, `docs/kernels.md` and D841 amended | no entry at any level runs the scalar's loop |
| 4 | One full CI measurement; records, `benches/limits.json` (a waiver only where a level fails after an honest attempt), docs, the overview page, decisions, open items (IO7-8 closed) | `cargo xtask check` passes; `verify_cycles_page.py --doc` gives 0 differences |
| 5 | Independent review; PR | the maintainer merges |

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
