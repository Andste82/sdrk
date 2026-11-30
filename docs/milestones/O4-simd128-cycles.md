# O4 — `simd128` in cycles per sample

> Plan: [M13.1](M13.1-cycles-only.md) (cycles per sample, the like-with-like statuses of D2764 to D2779) · Previous round: [O3c](O3c-cqfft-simd-accuracy.md) · Issue: #219 · Proof of concept: branch `o4-poc` (step 1 below)

> **Status: stopped at step 4 (2026-11-30)**, branch `opt-round-4`: steps 2, 3 and 5 are implemented; two complete CI measurements of `simd128` are bit-equal in 304 of 305 entries, `frame_decode` and `frame_decode_block` differ by up to 5.7e-05 (D3303, IO4-1), so the records are not committed and the maintainer decides how to go on. The maintainer's order of 2026-11-30 ("merge #220 und O4 starten - miss aber zuerst nur die kernels, keine langwierigen optimierungen starten, nur die zahlen erfassen"): steps 2 to 5 and the measurement of step 7 only; no optimisation, no change of statuses or gates. `check cycles`, the cycle tables and the overview page leave the `simd128` cycle records out until steps 6 and 8 (D3301); the fuel gate, `count_wasm32` and `benches/results/wasm32.json` stay until then. Decision numbers D3300 to D3349, open items IO4-1 to IO4-n. No seeds.

## Goal

The maintainer's order of 2026-11-29 ("das machen wir in der O4 runde") and 2026-11-30 ("spec schreiben"): `simd128` is judged like every other level, in simulated cycles per sample on two CPU models with the same gates, and the wasm instruction counts go.

At `simd128` the speed measure today is the number of executed wasm instructions per sample (wasmtime fuel, `benches/results/wasm32.json`). It says little about speed: one wasm operation becomes one to ten machine instructions of very different cost. The proof of concept shows the gap: `fir_cq15_fallback` is 1.14 of CMSIS-DSP's `arm_fir_q15` in wasm instructions and 1.92 / 1.86 in cycles, because its `i64x2.mul` has no AVX2 instruction and Cranelift writes it as `vpmuludq` sequences. The instruction gate also has no `accuracy_trade` and no `contract_trade`.

## Rules

As in [O3b](O3b-cycle-optimisation.md#rules) and [O3c](O3c-cqfft-simd-accuracy.md#rules), with these for `simd128`:

- **Speed** at `simd128` is cycles per sample: the wasm module compiled ahead of time by wasmtime (Cranelift) to x86-64 code, its execution counts taken by callgrind with the differential method of `xtask/src/bench.rs`, simulated by `llvm-mca` 23.1.1 with the corrections of D942 on `znver3` (reference model) and `alderlake` (counter-model), the models of `avx2`. x86-64 only; no AArch64 translation.
- **Browsers are not measured.** Working assumption of the maintainer (2026-11-29): fewer Cranelift cycles also mean better performance in V8 and other engines. V8 is a tiering JIT without fixed code for `llvm-mca`.
- **Opponents unchanged** (the maintainer, 2026-11-29: "lassen wir die gegner erstmal wie sie sind"): the SIMD entry against the stronger of KFR's wasm32 build (D2850) and VOLK's generic C compiled with `clang --target=wasm32 -O3 -msimd128` (D2953), `info` without a wasm SIMD opponent (D2768); a fallback against its scalar library compiled the same way. That is how anyone doing SDR in wasm would use these libraries. No translated intrinsics (SIMDe) or other artificial builds of an opponent.
- **Like with like:** ours and the opponent go through exactly the same chain (wasm, the same pinned Cranelift with the same settings and target features, the same callgrind method, the same `llvm-mca` on the same models) with the same inputs, lengths and parameters (`benches/kernels`). Not compared: `simd128` cycles with another level, and our code with our own code (information only).
- **Gates** at `simd128` are those of every cycle level: `release` at most 1.10 of the library on both models, `dev` up to 1.50 with an open item, above 1.50 with a waiver awaiting the maintainer (D2779), `accuracy_trade`, `contract_trade` and `slower_because` as in D3000 and D3021.
- **No instruction counts at `simd128`** (the maintainer, 2026-11-30): `benches/results/wasm32.json` as an instruction record, the job `count_wasm32` and the fuel gate are removed, as M13.1 removed the instruction records of x86-64 and AArch64 (D2709). The Cortex-M4 counts stay (no core model; the embedded targets are paused).
- No test, limit or bound is loosened, skipped or re-pointed. Committed numbers come from the CI container only; locally only short checks of a few entries.

## Toolchain (pinned)

- **wasmtime 50.0.1** with Cranelift; xtask checks `wasmtime --version` and fails on another version.
- `wasmtime compile --target x86_64-unknown-linux-gnu -C compiler=cranelift -C inlining=n -O opt-level=2 -O regalloc-algorithm=backtracking` with every Cranelift target feature set explicitly: the x86-64-v3 set (`has_sse3`, `has_ssse3`, `has_cmpxchg16b`, `has_sse41`, `has_sse42`, `has_avx`, `has_avx2`, `has_fma`, `has_popcnt`, `has_bmi1`, `has_bmi2`, `has_lzcnt` true; every AVX-512, `has_avx_vnni` and `has_apx` false). With `--target` given, wasmtime detects no host feature. xtask reads the flags back from the `.wasmtime.engine` section of the `.cwasm` and fails on any difference.
- valgrind (callgrind) and `llvm-mca` of the pinned CI image (the corrected build of D942).

## Measurement

The chain of the proof of concept (`xtask/src/cranelift.rs` on `o4-poc`):

1. `wasmtime compile` of the bench module to a `.cwasm` (an ELF file) with the flags above.
2. `valgrind --tool=callgrind --dump-instr=yes --collect-jumps=yes` on `wasmtime run --allow-precompiled --profile=perfmap` of the `.cwasm`, with K calls and with none (the differential method).
3. **What is counted** (the maintainer, 2026-11-30): only the code inside the call into the module (collection toggled on in `catch_traps` and the host-function trampoline). Libcalls that the module makes during the counted calls (`memory.copy`, `memory.fill` and the libc functions behind them) are counted as work of the kernel. Not counted: wasmtime's start-up, the trap handler's per-thread set-up (`tls::raw::replace`) and the WASI host functions of the harness (its arguments, output and exit, the same in both runs).
4. **Address mapping:** the perf map that wasmtime writes (`/tmp/perf-<pid>.map`) against the symbols of the `.cwasm` gives the load address of `.text`; the counts and jumps in that range are rebased onto the `.cwasm`, which `objdump` disassembles like a native binary. In CI with `setarch -R` the load address is constant as well; the perf map stays the method (it does not depend on it).
5. The control flow, loops and `llvm-mca` simulation of `xtask/src/mca.rs` (whole-loop mode), as for native code.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Proof of concept on three entries (done, branch `o4-poc`) | the chain works; two runs bit-equal; `costas` at `neon` 86.13 / 54.10 reproduced; see the table below |
| 2 | Pin the toolchain: wasmtime 50.0.1 in the CI image and the measurement environment, the flag check | a fixed translation |
| 3 | `simd128` as a cycle level of `cargo measure` (models `znver3` / `alderlake`, records in `benches/results/cycles`, `cycle_results`, the wasmtime runner as a profiler; the test that `simd128` has no models changes) | `cargo measure --level simd128` gives cycles per sample of ours and the opponent |
| 4 | Reproducibility on two different CI runners | bit-equal records, else stop |
| 5 | `simd128` as a partition of `measure_nightly` (`measure.yml`) | nightly measurement, drift check |
| 6 | `check cycles` judges `simd128`; the fuel gate, `count_wasm32` and the instruction record of `wasm32.json` go | one rule set for every level |
| 7 | Full CI run, records committed, every `simd128` entry re-judged | new statuses; every entry above 1.10 gets its text (D3021) or goes to the maintainer; entries above 1.50 stop for the maintainer |
| 8 | Docs and the overview page: `docs/performance.md` (method), `docs/wasm.md`, decisions, open items, the page (`simd128` in cycles with its CPU names), issue #203 | `verify_cycles_page.py --doc` 0 differences |
| 9 | An independent review (no special-case switches, no re-pointed references), the pull request | the maintainer merges |

Optimisations that the new numbers call for (such as avoiding `i64x2.mul` in `fir_cq15_fallback`) are not part of O4; they are listed as open items for the maintainer.

## Proof of concept (step 1)

Cycles per sample, ours / opponent (`llvm-mca` whole-loop mode, coverage at least 99.1 %), against the wasm instruction ratio of `benches/results/wasm32.json`:

| Entry | Opponent | `znver3` | ratio | `alderlake` | ratio | wasm instructions |
| --- | --- | --- | --- | --- | --- | --- |
| `fir` | VOLK generic `volk_32fc_32f_dot_prod_32fc_a` (`info`) | 33.62 / 231.38 | 0.15 | 28.44 / 217.38 | 0.13 | 0.11 |
| `mag_sq` | KFR 7.2.0 `cabssqr` | 0.39 / 0.86 | 0.45 | 0.43 / 0.85 | 0.51 | 0.49 |
| `fir_cq15_fallback` | CMSIS-DSP 1.18.0 `arm_fir_q15` | 261.84 / 136.67 | 1.92 | 300.81 / 162.08 | 1.86 | 1.14 |

## Not in O4

- an AArch64 translation (can follow if needed);
- V8, other engines, browser profilers;
- other opponents (FutureSDR, RustFFT, SIMDe builds);
- the Cortex-M4 counts (paused, `docs/milestones/BACKLOG.md`).

## Acceptance

- every `simd128` entry has cycle records of both models in `benches/results/cycles`, from the CI container, reproducible on two runners;
- `cargo xtask check cycles` judges `simd128` with the gates of every level and passes; no wasm instruction gate, record or job is left;
- docs, the overview page and issue #203 describe `simd128` in cycles;
- the independent review finds no test-specific switch and no re-pointed reference.
