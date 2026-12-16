# O16 — the scalar code vectorises at every level

> Plan: the four parts below · Decisions D3900 to D3949 · Open items IO16-n

> **Status: specified (2026-12-16)**, the maintainer's order of 2026-12-16 ("ja, o16 umschreiben", and "ja" to start O16 after pull request #294). Branch `o16-vectorisable-scalar`.

## Goal

Since pull request #294 (rules 8, 12, 27 and 28 of [rules.md](../rules.md)) the scalar code (`<kernel>_scalar`) does not run for users on a machine with SIMD code: there it is the bar of rule 12, and vectorisability is its first priority. Its speed on the microcontroller proxy `scalar-a72` and at the levels with the vectorizers off is reported only (its accuracy stays judged, rule 23); a trade of the scalar code is decided by the vectorised levels (`sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`, `neon`, `simd128`, both models each).

The round has four parts.

1. **The open entries of `benches/vectorize.json`.** 35 scalar kernels are expected to vectorise but carry an `open` entry at one or more of the levels `avx2`, `neon` and `simd128` of `cargo xtask vectorize` (LLVM vectorises none or only part of their loops there): `auto_notch`, `channelize` `C32`, `convert_out` `CQ15`, `convert_out_real` `Q15`, `ddc` `C32`, `deinterleave` `C32`, `dot` `C32`, `dot` `CQ15`, `dot_complex` `C32`, `dot_real` `f32`, `duc` `C32`, `equalize`, `fir` `C32`, `fir_decimate` `C32`, `fir_decimate` `CQ15`, `fir_interpolate` `C32`, `fir_interpolate_real` `Q15`, `gauss_noise` `C32`, `CQ15`, `Q15` and `f32`, `interleave` `C32`, `mul` `C32`, `oscillate` `C32` and `CQ15`, `quad_demod` `C32` and `CQ15`, `rds_shape`, `resample` `C32` and `CQ15`, `resample_real` `Q15` and `f32`, `rotate` `CQ15`, `stereo_encode`, `stereo_encode_rds`. Each one vectorises at every level (`cargo xtask vectorize --check` and the committed report `benches/results/vectorize.json`) and its `open` entry is removed; or a proven reason why it cannot is recorded in a decision, and the `open` entry names an open item of this round that states it (for example: the order of the `f32` sums of a contract forbids the reassociation, IO6-9; the contracts are fixed, rule 24).
2. **`dot_complex` at `neon`.** Its own NEON path loads the samples and the weights with `ld2` (a deinterleaving load) instead of `ldp` + `uzp1` / `uzp2` (the survey of O15: bit-exact, about 3.67 -> 3.0 cycles per sample on `cortex-a72`, the ratio to VOLK about 1.03 -> 0.85). The same load form goes into the NEON filter of the `equalize` family if it gains there.
3. **`equalize*_scalar` (IO14-1).** A form that is good on every vectorised level: at each of `sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512`, `neon` and `simd128`, on both models, at least as fast as the better of the form of O14 (D3850) and the form before O14. The proxy and the levels without the vectorizers are reported only.
4. **The share report of rule 17.** The gap report of `cargo xtask check cycles` ("SIMD entries need more than 0.80 of their scalar") marks the rows that are memory or port bound — the scalar's gain of the vectorisation above 2 (its cycles at `avx2-novec` / `neon-novec` over those at `avx2` / `neon`) and the entry at or below its library — so that they no longer read as weak SIMD code; other classes of the O15 survey where the records give them.

## Method

[rules.md](../rules.md) applies, restated for the round:

- The scalar code stays one portable form per kernel (rule 26): no intrinsics, no switch by target or instruction set, `sdrk-core` stays `forbid(unsafe_code)`, no `asm!` (rule 33), no special case by entry name or input class (rule 34). Forms specific to an instruction set belong in the SIMD path of their level only (rule 31; part 2).
- The contracts of [kernels.md](../kernels.md) are unchanged (rule 24): the order of the `f32` sums where a contract fixes it, bit-exactness where a contract or a test asks for it, the golden cases (golden `f64` first, rule 22). No test, limit, cap or reference is loosened or re-pointed (rule 25).
- Vectorisation is judged by `cargo xtask vectorize --check` and its report; speed by the cycle records. The records come only from CI runs of `nightly.yml` with `measure_only` (`-f kernels=<list|all> -f levels=all`, since a scalar change touches every level), merged with `cargo xtask results merge`; local `llvm-mca` runs are quick probes only.
- A scalar form that vectorises better raises the bar of rule 12. A SIMD path that then fails rule 12 is an honest finding: it gets a `cycle_waiver` that names a new open item IO16-n with its figures. The scalar is never made slower to keep a SIMD path passing, and no SIMD path is switched to the scalar code (rule 29).
- Trades of the scalar code are weighed at the vectorised levels (rule 28): about 1 % loss on one of them is acceptable for clearly larger gains elsewhere; larger losses go to the maintainer with their figures. The proxy `scalar-a72` and the levels `avx2-novec` / `neon-novec` are reported with their figures and decide nothing (the code that runs everywhere keeps its caps at `scalar-a72`, rule 8).
- Every value that moves by more than 1 % and every change of a verdict is reported (long lists in a comment of the pull request). Every form tried is recorded with its figures, also when it is not taken. Experiment branches, where needed, are named `o16-exp-*` and listed in the result.

## Steps

1. The baseline: the per-loop report of `cargo xtask vectorize` for the 35 kernels, the cause per loop (LLVM's remarks), and the decision per kernel: a form to write, or a reason to prove.
2. Part 1: the forms, kernel by kernel, each checked by the tests of its kernel and by `cargo xtask vectorize`; the proofs of the reasons that remain.
3. Part 2: the `ld2` path of `dot_complex` at `neon`, bit-exact with the scalar; the `equalize` NEON filter probed with the same load form.
4. Part 3: the `equalize` scalar form from the records of the forms of O14 and before it per vectorised level.
5. Part 4: the classes in the share report of `cargo xtask check cycles`.
6. The CI runs, the records merged, `benches/limits.json` (statuses, waivers), `benches/vectorize.json` and its record, the cycle tables (`python3 benches/cycle_tables.py`, `--check`), the overview page checked (`benches/cycles_page.py`, `benches/verify_cycles_page.py`, no difference), decisions, open items, the changelog and the result in this file.

## Result

(open)
