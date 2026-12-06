# O6b — One portable scalar implementation per kernel

> Plan: the maintainer's line on the scalar code (2026-12-01 and 2026-12-06) · Previous: [O6a](O6a-scalar-rename.md) (the fallback is called `scalar`) · Next: the restructuring of the project (to be specified separately)

> **Status: specified (2026-12-06)**, waiting for the maintainer's go. Decision numbers D3400 to D3449. No seeds.

## Goal

The maintainer's line (2026-12-06): "x86 und aarch64 sowie wasm haben immer einen simd befehlssatz, ein auf diese architektur optimierter skalarer code macht wenig sinn wenn er nie verwendet wird ... wenn ein generischer code, ohne arch weichen, nur so optimiert dass ein compiler gut vektorisieren kann UND dieser somit auch auf embedded system performant ist, wäre das eine coole sache"; and "ich würde dann auch bei simd128 wieder die 16bit varianten mit berücksichtigen".

The scalar code of every kernel serves two purposes:

1. **The gate for the SIMD paths** (D321): a SIMD path must be faster than the scalar code that the compiler vectorises by itself. If it is not, the SIMD path has to be improved (switching to the scalar code is forbidden, the maintainer's rule of 2026-12-05).
2. **The implementation for systems without SIMD** (Cortex-M, ESP32, RISC-V without V): it has to be fast there.

O6b makes the scalar code **one portable implementation per kernel**, written so that a compiler can vectorise it and so that it is fast on microcontrollers, and changes how it is measured and judged.

## Rules for the scalar code

- **No instruction-set intrinsics** (`core::arch`), no `asm!`, no `unsafe` for speed.
- **No switches by instruction set or level** (`target_arch`, `target_feature`, `target_family`, level-specific group or block sizes). x86-64, AArch64 and wasm32 always have a SIMD path; scalar code tuned for them is never used there.
- **Allowed: switches by hardware class** where the cost model changes fundamentally, each with a stated reason and a decision: no FPU / soft float (e.g. the integer path of `convert_out` on bare metal), 32-bit word (e.g. the narrow Q15 biquad of D28), `std` for the square root (D67).
- **Compiler-friendly form:** several independent accumulators instead of one carried sum; fixed block sizes (`chunks_exact`, arrays) and known lengths; no data-dependent branches in hot loops where a select does the same; `f32` instead of `f64` where the contract allows (f64 is emulated on Cortex-M4F and ESP32); separate real and imaginary parts where it helps; no aliasing.
- **Contracts unchanged:** bit-exactness, the exact sums of the Q15 contracts and every accuracy bound stay. Where the exact sum needs 64-bit products, the scalar code keeps them (fast on Cortex-M with `SMLAL`); the gate is then weaker on x86 and wasm, which is accepted.
- Recursive kernels (AGC, Costas, PLLs, IIR filters, symbol sync) cannot be vectorised; they are marked "not vectorisable: recursion" and judged by their speed on the microcontroller proxy only.

## Measurement and judging

| Measure | Where | Use |
| --- | --- | --- |
| **Vectorised?** LLVM's optimisation remarks (`-C remark=loop-vectorize,slp-vectorizer` or `-Cllvm-args=-pass-remarks=…`, `-pass-remarks-missed=…`) per kernel: is the hot loop vectorised, width, interleave count, or the reason it is not | avx2, neon, simd128 | a CI check: a kernel that is expected to vectorise and does not fails; recursive kernels are marked |
| **Gain of the vectorisation:** cycles of the scalar code with the vectorizer off (`-Cllvm-args=-vectorize-loops=false -vectorize-slp=false`) divided by cycles with it on | avx2 (and neon) | a figure on the overview page for every scalar row |
| **Speed on a microcontroller proxy:** AArch64 without NEON (`--cfg sdrk_scalar_only`, the scalar code compiled without vector features) simulated on `cortex-a72`, against the scalar opponent library built the same way | proxy level `scalar-a72` | the judged status of the scalar entries while the embedded targets are paused; later the Cortex-M4 counts (resume steps in BACKLOG "Paused embedded CI") |
| **SIMD against scalar** (D321) | every SIMD level | unchanged: the gate |
| **Scalar against the libraries** on x86-64, AArch64 with NEON and wasm32 | sse2 … neon, simd128 | **information only** (no status) |

- **Q15 / CQ15 at `simd128` are judged again** (reverses D3352): the SIMD paths against their opponent and against the scalar code, and the vectorisation check.
- The opponents of the scalar entries on the proxy level are built as plain scalar C (`-O3 -fno-tree-vectorize`, no vector features), so that scalar is compared with scalar.

## Decisions this round reverses

The PR lists each with what replaces it:

- D3017, D3101, D3102, D3103 — the module `scalar/q15_x86.rs` (x86 intrinsics in the scalar code);
- D3005 / D2952 — the x86 shuffles of `stereo_matrix` in the scalar code (`matrix_x86`);
- the wasm32 intrinsics of the halfband scalar code (`narrow_wasm`);
- D3105, D3106, D3108 and the other instruction-set `cfg` forms of the scalar code (the inventory of 2026-12-01 lists about 40: group and block sizes per ISA, bit-reversal forms, `PRODUCTS_FIRST`, `BYTE_FORM`, `SHORT_*` forms, `OSC_GROUP`, `ENC_GROUP`, `HOIST_ENABLED`, …) — each is either removed (one common form) or, if it is a hardware-class switch, kept with its reason;
- the rule that every scalar entry is judged against its library at every level (D2760 ff., the "fallback reference round" with its avx2-cycle optimisation of the scalar code);
- D3352 (fixed point at `simd128` is information).

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Inventory update on main: every intrinsic and every `cfg` form in the scalar code, classified as instruction-set switch (to remove) or hardware-class switch (to keep, with reason) | the list for the PR body |
| 2 | Measurement first: the vectorisation report, the vectorisation gain and the proxy level `scalar-a72` (with the scalar opponent builds) in `cargo measure` / xtask and CI; a full measurement of today's code as the baseline | the baseline figures |
| 3 | The scalar code made portable kernel by kernel: remove the intrinsics and the instruction-set forms, write the common compiler-friendly form; measure the proxy, the gain and the SIMD gate after each kernel family in CI | per kernel: proxy before / after, gain, gate |
| 4 | Gates: scalar against libraries on x86-64 / AArch64 NEON / wasm32 becomes information; the proxy level is judged; the vectorisation check in CI; Q15 / CQ15 at `simd128` judged again; SIMD paths that the gate now flags get honest waivers naming open items (they are optimised in a later round, not here) | `cargo xtask check` passes |
| 5 | Docs and page: performance.md (the measures, the judging), kernels.md / backends.md, the overview page (the gain column, the proxy level), decisions, open items | `verify_cycles_page.py --doc` 0 differences |
| 6 | Independent review (no instruction-set switch left in the scalar code, no special cases, nothing loosened, numbers explained), PR | the maintainer merges |

## Not in O6b

- optimising SIMD paths that the new gate flags (a later round);
- the restructuring of the project (separate specification);
- resuming the embedded CI (BACKLOG "Paused embedded CI").

## Acceptance

- the scalar code (`crates/core/sdrk-core/src/scalar/**`) has no `core::arch`, no `asm!`, no `unsafe` for speed and no `target_arch` / `target_feature` / `target_family` switch except the listed hardware-class switches;
- every kernel has a vectorisation report at avx2, neon and simd128 and a gain figure; the CI check passes;
- the proxy level `scalar-a72` is measured and judged; the scalar entries on the other levels are information;
- Q15 / CQ15 at `simd128` are judged;
- the PR lists every reversed decision and what replaces it.
