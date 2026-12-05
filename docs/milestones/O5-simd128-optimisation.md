# O5 — the `simd128` kernels in Cranelift's code, and native `agc`

> Plan: [O4](O4-simd128-cycles.md) (`simd128` in cycles per sample) · Issue: #228 · Open items: IO4-4, IO4-6, IO4-7 (updated), IO5-1 (closed), IO5-2 (closed), IO5-3 (closed)

> **Status: merged (2026-12-05, pull request #231); follow-up of the maintainer's order of 2026-12-05 ("1 ja, 2 ja, 3 ja, 4 ja") on branch `agc-neon-simd`: the switch of `agc` to the fallback on AArch64 removed and the SIMD loop fixed for `neon` (D3362, IO5-2 closed), the trade of IO5-3 accepted (D3363, IO5-3 closed); its review and merge pending**. The round itself: branch `opt-round-5`. The maintainer's order of 2026-12-05 ("dann mach jetzt o5 -- workflow wie üblich mit review") and his rule of the same day ("das ist verboten! wir brauchen einen echten fix"): D3354 to D3357, D3360, D3361; D3358 and D3359 (a level switched to the fallback) are withdrawn and reverted.

## Goal

The maintainer's line for the round (2026-12-01): the `simd128` variants of our kernels must run fast in wasm; the scalar fallback is the code of the microcontrollers and is not optimised for wasm. Issue #228 lists what the cycles of O4 (with the `llvm-mca` corrections of D942 and D3353) still show red:

- A. `biquad_real` at `simd128` slower than KFR's `iir` (0.88 / 1.33).
- B. SIMD entries at `simd128` slower than their own fallback (D321, each with a `cycle_waiver` naming IO4-6): `biquad_real`, `dot_complex`, `am_mod`, the four 8-bit `convert_out` entries, `add`, `mul`, `stereo_matrix`, `agc`; near 1.00 `power_db` and `scramble_c32_b1`.
- C. `agc` (SIMD) slower than its own fallback at `sse2`, `sse4.2`, `avx2` and `avx512`.

## Rules

- Speed is cycles per sample (`llvm-mca` 23.1.1 with the corrections of D942 and D3353) on both models of the level; `simd128` is the module compiled ahead of time by wasmtime 50.0.1 / Cranelift on `znver3` / `alderlake` ([O4](O4-simd128-cycles.md)). Status only against a foreign library; our own code is information.
- The scalar fallback (`sdrk-core`) is not changed; its red entries at `simd128` (`agc_fallback`, the FFT fallbacks, `scale_fallback`, `quad_demod_fallback`) are outside the round.
- No level, instruction set or target is switched to the scalar fallback to make a SIMD entry pass D321 or its gate (the maintainer, 2026-12-05: "das ist verboten! wir brauchen einen echten fix"); the SIMD path runs and is made faster, or keeps an honest waiver naming an open item. D3358 and D3359 did switch and are reverted by commits of their own.
- No special-case switch, no re-pointed reference, nothing loosened; the numeric contracts stay (every change here is bit-exact with the fallback, or within the tolerance of its contract and no less accurate than before).
- A change is kept only where it wins on both models without making another entry or level worse; the `.wasm` and Cranelift's code of every changed loop are checked.
- Measurements in CI; locally only short checks (a scratch module of the backend compiled with the flags of the measurement, its loops through `llvm-mca`).

## What Cranelift's code asks for

The loops of O4 were written for the wasm instruction counts. In cycles, Cranelift's translation decides:

1. **Addresses.** A wasm load or store folds its constant `offset` into the x86 address; an `i32.add` does not (the 32-bit sum wraps, the 64-bit address does not), so every computed address is a `lea`. LLVM puts the offset of a vector into the `offset` field only where the address is a pointer that the loop advances on its own. A zip of chunk iterators runs on one index that every access adds to its base, and the stream whose end ends the loop is rewritten the same way. `util::groups2` and `util::groups3` count down a counter of their own and advance a pointer per stream (D3354).
2. **Shuffles.** A two-input byte shuffle becomes two `vpshufb` and a `vpor`; a swizzle index of 255 (a zero byte) makes LLVM shuffle with a zero vector (D3354, `scramble_c32_b1`).
3. **Conversions.** `i32x4.trunc_sat_f32x4_s` is seven instructions (the NaN mask and the fix of the overflow); LLVM turns two narrowings into 32-bit clamps and byte shuffles (D3356).
4. **Selects.** `v128.bitselect` is `vpblendvb`, slow on `alderlake`; LLVM makes one of a mask followed by an addition (D3356, D3357).
5. **Calls.** Cranelift keeps a vector that lives across a call (`memory.copy`, `memory.fill`) in memory: a loop-carried sum is stored after every update and reloaded at the back edge (D3355).
6. **Shuffles of shuffles.** Every lane pattern is one `i8x16.shuffle` to LLVM, so it folds a broadcast into a shuffle and merges two shuffles into one, often into a pattern without an x86 instruction of its own (two `vpshufb` with a mask in memory and a `vpor`); a swizzle whose indices LLVM cannot see (`black_box` once per call) stays one `vpshufb` from a register (D3360).
7. **Selects of floats.** Cranelift turns only `if a < b { a } else { b }` into `minss` (four cycles on the Intel models); every other select of two floats is a compare and a branch over a move. On x86-64 LLVM makes a `minss` / `maxss` of every such select. A limit that binds rarely is cheaper as a branch on a recursion, as in the fallback's code (D3361).
8. **Recursions.** The vector work around a recursion belongs in the same loop as the recursion, in the shadow of its chain; passes before and after it add to it (D3361).

## Results

Cycles per sample, `znver3` / `alderlake` (`simd128`) or the reference / counter-model of the level; "before" from main fb8b99b0 (CI run 47286698153), "after" from the full CI measurement 47559491433 on 0613b61a (the code of the pull request; the commits after it are records and docs), every entry at every level.

| Entry | Level | SIMD before | SIMD after | Fallback | SIMD / fallback before | after | Library, ratio after | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `add` | `simd128` | 0.89 / 0.72 | 0.76 / 0.64 | 0.77 / 0.85 | 1.15 / 0.85 | 0.99 / 0.76 | 0.49 / 0.46 | D3354 |
| `mul` | `simd128` | 1.28 / 1.38 | 0.93 / 1.10 | 1.15 / 1.29 | 1.11 / 1.07 | 0.81 / 0.85 | 0.36 / 0.45 | D3354 |
| `stereo_matrix` | `simd128` | 0.86 / 0.96 | 0.64 / 0.89 | 0.82 / 1.04 | 1.05 / 0.92 | 0.78 / 0.86 | 0.02 / 0.05 | D3354 |
| `am_mod` | `simd128` | 1.28 / 1.14 | 0.78 / 0.86 | 1.04 / 1.31 | 1.23 / 0.87 | 0.75 / 0.65 | `info` | D3354 |
| `scramble_c32_b1` | `simd128` | 1.05 / 1.08 | 0.80 / 0.80 | 1.03 / 1.17 | 1.02 / 0.93 | 0.78 / 0.69 | `info` | D3354 |
| `dot_complex` | `simd128` | 1.34 / 1.28 | 0.97 / 1.13 | 1.01 / 1.28 | 1.33 / 1.00 | 0.96 / 0.88 | 0.34 / 0.36 | D3355 |
| `convert_out_cs8` | `simd128` | 2.07 / 2.59 | 1.21 / 1.40 | 1.75 / 2.14 | 1.18 / 1.21 | 0.69 / 0.65 | `info` | D3356 |
| `convert_out_real_rs8` | `simd128` | 1.04 / 1.30 | 0.62 / 0.71 | 0.89 / 1.08 | 1.17 / 1.20 | 0.70 / 0.66 | `info` | D3356 |
| `convert_out_cu8` | `simd128` | 3.38 / 3.84 | 2.19 / 2.52 | 3.59 / 3.56 | 0.94 / 1.08 | 0.61 / 0.71 | `info` | D3356 |
| `convert_out_real_ru8` | `simd128` | 1.70 / 1.93 | 1.11 / 1.27 | 1.81 / 1.79 | 0.94 / 1.08 | 0.61 / 0.71 | `info` | D3356 |
| `power_db` | `simd128` | 6.34 / 4.45 | 5.65 / 3.85 | 6.58 / 4.39 | 0.96 / 1.01 | 0.86 / 0.88 | 0.46 / 0.30 | D3357 |
| `biquad_real` | `simd128` | 14.40 / 16.66 | 9.58 / 10.80 | 10.68 / 11.89 | 1.35 / 1.40 | 0.90 / 0.91 | 0.59 / 0.86 (KFR `iir`) | D3360 |
| `agc` | `simd128` | 10.08 / 21.90 | 10.41 / 18.40 | 16.43 / 19.14 | 0.61 / 1.14 | 0.63 / 0.96 | `info` | D3361 |
| `agc` | `sse2` | 26.60 / 20.38 | 20.15 / 17.14 | 23.17 / 18.42 | 1.15 / 1.11 | 0.87 / 0.93 | `info` | D3361 |
| `agc` | `sse4.2` | 26.69 / 20.44 | 20.16 / 17.10 | 23.17 / 18.42 | 1.15 / 1.11 | 0.87 / 0.93 | `info` | D3361 |
| `agc` | `avx2` | 19.50 / 25.40 | 15.19 / 16.51 | 17.50 / 20.04 | 1.11 / 1.27 | 0.87 / 0.82 | `info` | D3361 |
| `agc` | `avx512` | 18.16 / 23.63 | 15.49 / 17.01 | 18.13 / 20.04 | 1.00 / 1.18 | 0.85 / 0.85 | `info` | D3361 |

Also faster, not in the list: `add_real` and `mul_real` (`simd128`, the loop of D3354), `scramble_c32_b2` on `znver3`, `mul_real_q15` and `power_db_q15` (information), `agc` at `avx2-runtime` (16.86 / 23.65 to 15.43 / 16.46), `dot_complex` at `sse2` and `sse4.2` (about 3 % less, the padded block of D3355). Against the records of the first full measurement of the round (47535616688 on 4d5a0fe5) only the seven records of `agc` and `biquad_real` moved by more than 1 % (the code of D3360 and D3361 and the reverts of D3358 and D3359); against main every record of ours that moved by more than 1 % got faster but `agc` at `simd128` on `znver3` (+3.3 %, 10.08 to 10.41, still 0.63 of its fallback; IO5-3); the comparison of `equalize_qam16` / `equalize_qam64` at `avx2` moved by +1.0 % on `alderlake`. `biquad_real` at the x86 levels is the code of main again (the sixteen steps written out only on wasm32). Every `cycle_waiver` of the entries of issue #228 is removed; `check cycles` passes; the page and the tables: `verify_cycles_page.py --doc` 0 differences.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Re-check every entry of #228 on main fb8b99b0 (after D3353), the hot loops with `SDRK_MCA_DEBUG=2` | the numbers of the table, the causes above |
| 2 | The loop form of `util::groups2` / `groups3` (D3354) | `add`, `mul`, `stereo_matrix`, `am_mod`, `scramble_c32_b1` |
| 3 | `dot_complex` (D3355) | the padded block before the sums, the loop of D3354 |
| 4 | `convert_out` `I8` / `U8` (D3356) | clamp, mask and `1.5 * 2^23`; the exhaustive sweep over every `f32` passes under wasmtime |
| 5 | `power_db` (D3357) | the passes, `pmax` and the masked infinity |
| 6 | `biquad_real` (D3358, withdrawn) | `simd128` ran the fallback; reverted (the maintainer's rule of 2026-12-05) |
| 7 | `agc` (D3359, withdrawn) | x86-64 ran the fallback; reverted |
| 8 | `biquad_real` (D3360) | the input of a step from a swizzle and an `or`, the sixteen steps written out on wasm32 |
| 9 | `agc` (D3361) | one loop of magnitudes, recursion and products; the limits as branches; IO5-1 closed |
| 10 | Final full CI measurement on the PR head, records, limits, docs, issue #228 | CI run 47559491433 on 0613b61a, records merged, tables regenerated |
| 11 | Review (no special-case switches, no switch to the fallback, no re-pointed references), the pull request | pull request #231; the maintainer's review pending |

## Not done

- `agc` on AArch64 ran the fallback (D335, before O5), a switch of the kind the maintainer forbade on 2026-12-05; outside the scope of issue #228, open item IO5-2. Done in the follow-up (D3362): the switch removed, the limits as branches on AArch64 as on x86-64; `neon` 21.99 / 13.11 against 24.63 / 16.45 cycles per sample of the fallback (CI run 47574703931); IO5-2 closed.
- `agc` at `simd128` on `znver3`: 3.3 % slower than on main (10.08 to 10.41) for 16 % less on `alderlake`, where it is now below its fallback; no form that wins on both models was found (IO5-3). Accepted by the maintainer on 2026-12-05 (D3363); IO5-3 closed.
- The real-tap `dot` with four accumulators: 0.59 / 0.59 instead of 0.77 / 0.73 cycles per sample at `simd128`, but 130.2 instead of 132.79 dB; not taken (an accuracy trade, the maintainer's).
- The red fallback entries at `simd128` (outside the round, the rule above).
