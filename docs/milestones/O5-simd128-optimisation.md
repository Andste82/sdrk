# O5 — the `simd128` kernels in Cranelift's code, and native `agc`

> Plan: [O4](O4-simd128-cycles.md) (`simd128` in cycles per sample) · Issue: #228 · Open items: IO4-4, IO4-6, IO4-7 (updated), IO5-1 (closed), IO5-2 (closed), IO5-3 (closed), IO5-4 (closed), IO5-5 (closed) (O5b, closing round)

> **Closing round (2026-12-06):** the maintainer's order of 2026-12-06 (in English: "yes, do it that way"): IO5-5 done (D3371), IO5-4 closed as accepted (D3372), the doc follow-ups of the review of pull request #229; branch `o5-closing`, pull request #237. See [Closing round](#closing-round). Issue #228 is closed after the merge.

> **O5b (2026-12-06):** the maintainer's order of 2026-12-06 ("machen"): the remaining switches of SIMD entries to the scalar replaced by real SIMD paths; branch `opt-round-5b`, pull request #233; D3364 to D3368. See [O5b](#o5b-the-remaining-switches-to-the-scalar).

> **Status: merged (2026-12-05, pull request #231); follow-up of the maintainer's order of 2026-12-05 ("1 ja, 2 ja, 3 ja, 4 ja") on branch `agc-neon-simd`: the switch of `agc` to the scalar on AArch64 removed and the SIMD loop fixed for `neon` (D3362, IO5-2 closed), the trade of IO5-3 accepted (D3363, IO5-3 closed); its review and merge pending**. The round itself: branch `opt-round-5`. The maintainer's order of 2026-12-05 ("dann mach jetzt o5 -- workflow wie üblich mit review") and his rule of the same day ("das ist verboten! wir brauchen einen echten fix"): D3354 to D3357, D3360, D3361; D3358 and D3359 (a level switched to the scalar) are withdrawn and reverted.

## Goal

The maintainer's line for the round (2026-12-01): the `simd128` variants of our kernels must run fast in wasm; the scalar is the code of the microcontrollers and is not optimised for wasm. Issue #228 lists what the cycles of O4 (with the `llvm-mca` corrections of D942 and D3353) still show red:

- A. `biquad_real` at `simd128` slower than KFR's `iir` (0.88 / 1.33).
- B. SIMD entries at `simd128` slower than their own scalar (D321, each with a `cycle_waiver` naming IO4-6): `biquad_real`, `dot_complex`, `am_mod`, the four 8-bit `convert_out` entries, `add`, `mul`, `stereo_matrix`, `agc`; near 1.00 `power_db` and `scramble_c32_b1`.
- C. `agc` (SIMD) slower than its own scalar at `sse2`, `sse4.2`, `avx2` and `avx512`.

## Rules

- Speed is cycles per sample (`llvm-mca` 23.1.1 with the corrections of D942 and D3353) on both models of the level; `simd128` is the module compiled ahead of time by wasmtime 50.0.1 / Cranelift on `znver3` / `alderlake` ([O4](O4-simd128-cycles.md)). Status only against a foreign library; our own code is information.
- The scalar (`sdrk-core`) is not changed; its red entries at `simd128` (`agc_scalar`, the FFT scalars, `scale_scalar`, `quad_demod_scalar`) are outside the round.
- No level, instruction set or target is switched to the scalar to make a SIMD entry pass D321 or its gate (the maintainer, 2026-12-05: "das ist verboten! wir brauchen einen echten fix"); the SIMD path runs and is made faster, or keeps an honest waiver naming an open item. D3358 and D3359 did switch and are reverted by commits of their own.
- No special-case switch, no re-pointed reference, nothing loosened; the numeric contracts stay (every change here is bit-exact with the scalar, or within the tolerance of its contract and no less accurate than before).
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
7. **Selects of floats.** Cranelift turns only `if a < b { a } else { b }` into `minss` (four cycles on the Intel models); every other select of two floats is a compare and a branch over a move. On x86-64 LLVM makes a `minss` / `maxss` of every such select. A limit that binds rarely is cheaper as a branch on a recursion, as in the scalar's code (D3361).
8. **Recursions.** The vector work around a recursion belongs in the same loop as the recursion, in the shadow of its chain; passes before and after it add to it (D3361).

## Results

Cycles per sample, `znver3` / `alderlake` (`simd128`) or the reference / counter-model of the level; "before" from main fb8b99b0 (CI run 47286698153), "after" from the full CI measurement 47559491433 on 0613b61a (the code of the pull request; the commits after it are records and docs), every entry at every level.

| Entry | Level | SIMD before | SIMD after | Scalar | SIMD / scalar before | after | Library, ratio after | Decision |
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

Also faster, not in the list: `add_real` and `mul_real` (`simd128`, the loop of D3354), `scramble_c32_b2` on `znver3`, `mul_real_q15` and `power_db_q15` (information), `agc` at `avx2-runtime` (16.86 / 23.65 to 15.43 / 16.46), `dot_complex` at `sse2` and `sse4.2` (about 3 % less, the padded block of D3355). Against the records of the first full measurement of the round (47535616688 on 4d5a0fe5) only the seven records of `agc` and `biquad_real` moved by more than 1 % (the code of D3360 and D3361 and the reverts of D3358 and D3359); against main every record of ours that moved by more than 1 % got faster but `agc` at `simd128` on `znver3` (+3.3 %, 10.08 to 10.41, still 0.63 of its scalar; IO5-3); the comparison of `equalize_qam16` / `equalize_qam64` at `avx2` moved by +1.0 % on `alderlake`. `biquad_real` at the x86 levels is the code of main again (the sixteen steps written out only on wasm32). Every `cycle_waiver` of the entries of issue #228 is removed; `check cycles` passes; the page and the tables: `verify_cycles_page.py --doc` 0 differences.

## Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Re-check every entry of #228 on main fb8b99b0 (after D3353), the hot loops with `SDRK_MCA_DEBUG=2` | the numbers of the table, the causes above |
| 2 | The loop form of `util::groups2` / `groups3` (D3354) | `add`, `mul`, `stereo_matrix`, `am_mod`, `scramble_c32_b1` |
| 3 | `dot_complex` (D3355) | the padded block before the sums, the loop of D3354 |
| 4 | `convert_out` `I8` / `U8` (D3356) | clamp, mask and `1.5 * 2^23`; the exhaustive sweep over every `f32` passes under wasmtime |
| 5 | `power_db` (D3357) | the passes, `pmax` and the masked infinity |
| 6 | `biquad_real` (D3358, withdrawn) | `simd128` ran the scalar; reverted (the maintainer's rule of 2026-12-05) |
| 7 | `agc` (D3359, withdrawn) | x86-64 ran the scalar; reverted |
| 8 | `biquad_real` (D3360) | the input of a step from a swizzle and an `or`, the sixteen steps written out on wasm32 |
| 9 | `agc` (D3361) | one loop of magnitudes, recursion and products; the limits as branches; IO5-1 closed |
| 10 | Final full CI measurement on the PR head, records, limits, docs, issue #228 | CI run 47559491433 on 0613b61a, records merged, tables regenerated |
| 11 | Review (no special-case switches, no switch to the scalar, no re-pointed references), the pull request | pull request #231; the maintainer's review pending |

## Not done

- `agc` on AArch64 ran the scalar (D335, before O5), a switch of the kind the maintainer forbade on 2026-12-05; outside the scope of issue #228, open item IO5-2. Done in the follow-up (D3362): the switch removed, the limits as branches on AArch64 as on x86-64; `neon` 21.99 / 13.11 against 24.63 / 16.45 cycles per sample of the scalar (CI run 47574703931); IO5-2 closed.
- `agc` at `simd128` on `znver3`: 3.3 % slower than on main (10.08 to 10.41) for 16 % less on `alderlake`, where it is now below its scalar; no form that wins on both models was found (IO5-3). Accepted by the maintainer on 2026-12-05 (D3363); IO5-3 closed.
- The real-tap `dot` with four accumulators: 0.59 / 0.59 instead of 0.77 / 0.73 cycles per sample at `simd128`, but 130.2 instead of 132.79 dB; not taken (an accuracy trade, the maintainer's).
- The red scalar entries at `simd128` (outside the round, the rule above).

## O5b: the remaining switches to the scalar

The maintainer's order of 2026-12-06 ("machen") on the proposal to replace the remaining switches that send a SIMD entry to the scalar by real SIMD paths, as done for `agc` at `neon` (#232), under his rule of 2026-12-05 ("das ist verboten! wir brauchen einen echten fix"). Branch `opt-round-5b`, pull request #233.

**Scope** (an inventory on main 2eb1b207, checked again on 1c04a2a9): `dot` `CQ15` at `neon` (D48, IO2-13); `qam_soft_bits` 1024-QAM at `sse2`, 4-, 256- and 1024-QAM at `neon`, 256- and 1024-QAM at `simd128` (D1504, D1538); `add` `CQ15` and `add_real` `Q15` at `simd128` (D331); the stale comment on `dc_block` at wasm32 (D3351). Outside (decided): `stereo_matrix` and `mul` `CQ15` at `simd128`, `equalize` (D841, D3003), the size thresholds, the forms that run the scalar's code under another name (`am_mod` `C32` on x86, `rfft` bins, `irfft`, `biquad` `sse2_int`), the scalar itself.

### Results

Cycles per sample (per symbol for `qam_soft_bits`), reference / counter-model of the level (`skylake` / `znver2`, `cortex-a72` / `cortex-a76`, `znver3` / `alderlake`). "Before" is main 1c04a2a9, where these entries ran the scalar (SIMD = scalar); "after" from the full CI measurement of `sse2`, `neon` and `simd128` 47620051355 on e2c09be8 (every entry of the three levels) and, for `add`, 47622714539 on c121ee32 (the code of `add` of this pull request).

| Entry | Level | SIMD before | SIMD after | Scalar | SIMD / scalar after | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| `dot_cq15` | `neon` | 0.90 / 0.90 | 0.74 / 0.71 | 0.90 / 0.90 | 0.82 / 0.79 | D3364 |
| `qam_soft_bits_qpsk` | `neon` | 1.78 / 1.53 | 1.28 / 1.03 | 1.78 / 1.53 | 0.72 / 0.67 | D3365 |
| `qam_soft_bits_qam256` | `neon` | 6.05 / 4.29 | 5.04 / 4.03 | 6.04 / 4.28 | 0.83 / 0.94 | D3365 |
| `qam_soft_bits_qam1024` | `neon` | 15.10 / 9.08 | 8.82 / 8.78 | 15.10 / 9.08 | 0.58 / 0.97 | D3365 |
| `qam_soft_bits_qam1024` | `sse2` | 7.89 / 9.05 | 5.90 / 5.40 | 7.88 / 9.05 | 0.75 / 0.60 | D3366 |
| `qam_soft_bits_qam256` | `simd128` | 6.30 / 6.94 | 2.94 / 2.82 | 6.29 / 6.94 | 0.47 / 0.41 | D3367 |
| `qam_soft_bits_qam1024` | `simd128` | 7.81 / 8.78 | 4.05 / 3.81 | 7.80 / 8.77 | 0.52 / 0.43 | D3367 |
| `add_cq15` | `simd128` | 0.38 / 0.29 | 0.39 / 0.28 | 0.38 / 0.29 | 1.02 / 0.98 | D3368, IO5-4 |
| `add_real_q15` | `simd128` | 0.19 / 0.15 | 0.20 / 0.14 | 0.19 / 0.15 | 1.03 / 0.98 | D3368, IO5-4 |

`add_cq15` and `add_real_q15` at `simd128` are information (D3352, fixed point); D321 leaves them out and they carry no `cycle_waiver`. Their "before" is the scalar behind the switch of D331.

Also faster: `symbol_demap_qam256_block` at `neon` 5.04 / 4.03 (before 6.06 / 4.29) and at `simd128` 2.94 / 2.82 (before 6.30 / 6.95), `qam_demod_qam256_block` slightly (0.1 to 0.6 %). Against main every other record of the three levels is within 1 % on both models; the largest change of an entry whose code did not change is `qam_soft_bits_qpsk` at `sse2`, +0.3 % on both models (0.52 / 0.52 in the tables, the dispatch function of the orders got two arms). `check cycles` passes; the tables regenerated; `verify_cycles_page.py --doc` 0 differences.

### Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | Re-check every switch of the inventory on main 1c04a2a9; `costas` at `neon` 86.13 / 54.10 on the development machine and in CI | the scope above |
| 2 | `dot` `CQ15` at `neon`: why the path of M13 lost (`uzp1` / `uzp2` are three micro-ops each on `cortex-a72`), `ld2` instead (D3364) | 0.82 / 0.79 of the scalar |
| 3 | `qam_soft_bits` on NEON (D3365): the scalar's loops through `llvm-mca` (`fabd` on `cortex-a72`, `st4` and the dispatch width of `cortex-a76`, the element insertions of 1024-QAM); a first version kept the recursion in a loop over the stack (23.63 / 24.51 per symbol, development machine), rewritten as straight-line steps | faster on both models for every order |
| 4 | `qam_soft_bits` 1024-QAM at SSE2 (D3366): the fifth stream by overlapping stores instead of lane shuffles | 0.75 / 0.60 |
| 5 | `qam_soft_bits` 256- and 1024-QAM at `simd128` (D3367): transposes with x86 shuffles of their own, the masked absolute value | 0.47 / 0.41 and 0.52 / 0.43 |
| 6 | `add` `CQ15`, `add_real` `Q15` at `simd128` (D3368): the switch removed; the SIMD path as it stood was slower than the scalar, its loop and the call fixed | the switch removed; as it stood 0.39 / 0.32 and 0.20 / 0.17 (slower than the scalar on both models); with the loop of 128 values 0.39 / 0.28 and 0.20 / 0.14, faster on `alderlake`, 2 to 3 % slower on `znver3` (IO5-4); the inlined entries were slower on `znver3` and are reverted |
| 7 | Full CI measurement of `sse2`, `neon`, `simd128` (47620051355) and of the `add` entries (47622714539; the inlined entries 47623602587, reverted), records merged, tables, docs, the pull request | pull request #233 |
| 8 | Independent review of the pull request (no switch to the scalar, no special case by input or entry name, no re-pointed reference; the committed records against the CI artifacts) | one stale sentence in `kernels.md` (`qam_soft_bits`: "otherwise the fallback, D1538") brought in line with D3365 to D3367; IO5-4 stays for the maintainer's decision |

### Not done

- `add` `CQ15` and `add_real` `Q15` at `simd128` (information, D3352): 2 to 3 % slower than the scalar on `znver3` (0.3879 against 0.3809 and 0.1979 against 0.1926 cycles per sample), faster on `alderlake`. The loops take the same 12.02 cycles per 64 values on `znver3`; the difference lies in the path of the call outside the loop, which was not found; inlining the entries made it worse. Open item IO5-4; accepted by the maintainer on 2026-12-06 (D3372), closed.
- `qam_soft_bits` at `sse4.2`, `avx2` and `avx512`: the instances in the form of the compiler's loop (`recursion`, D1504: 1024-QAM at `sse4.2`, 256-QAM and 1024-QAM at `avx2` and `avx512`) are compiled with the features that the scalar has at those levels and tie with it (`sse4.2` 1024-QAM 7.20 / 8.07 against 7.19 / 8.06, `avx2` 256-QAM 2.51 / 4.06 against 2.51 / 4.05, CI run 47559491433); kept by D1538 for the build with run-time detection. Not a switch of the entry to the scalar and not in the order of 2026-12-06; open item IO5-5 for the maintainer. Done in the closing round (D3371, IO5-5 closed).


## Closing round

The maintainer's order of 2026-12-06 (in English: "yes, do it that way") on the proposal for one closing pull request of the round, with review: (1) IO5-5, (2) IO5-4 closed as accepted, (5) the doc follow-ups of the independent review of pull request #229. Branch `o5-closing`, pull request #237.

### Results

Cycles per input symbol, reference / counter-model of the level (`skylake` / `znver2`, `znver3` / `alderlake`, `znver4` / `sapphirerapids`). "Before" is main 990a80fe, where these instances were the compiler's loop of the recursion (D1504) and tied with the scalar; "after" from the CI measurement 47702342143 on 50063906 (every `qam_soft_bits`, `symbol_demap`, `qam_demod`, `qam_frame_decode` and `qam_acquire` entry at `sse2`, `sse4.2`, `avx2`, `avx2-runtime` and `avx512`).

| Entry | Level | SIMD before | SIMD after | Scalar | SIMD / scalar after | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| `qam_soft_bits_qam1024` | `sse4.2` | 7.20 / 8.07 | 5.90 / 5.40 | 7.19 / 8.06 | 0.82 / 0.67 | D3371 |
| `qam_soft_bits_qam256` | `avx2` | 2.51 / 4.06 | 1.75 / 2.28 | 2.51 / 4.05 | 0.70 / 0.56 | D3371 |
| `qam_soft_bits_qam1024` | `avx2` | 5.53 / 4.31 | 3.28 / 2.27 | 5.53 / 4.31 | 0.59 / 0.53 | D3371 |
| `qam_soft_bits_qam256` | `avx512` | 1.21 / 1.01 | 1.15 / 0.96 | 1.21 / 1.01 | 0.95 / 0.95 | D3371 |
| `qam_soft_bits_qam1024` | `avx512` | 2.05 / 2.06 | 2.00 / 1.77 | 2.05 / 2.06 | 0.98 / 0.86 | D3371 |

Also faster: `qam_soft_bits_qam256` and `qam_soft_bits_qam1024` at `avx2-runtime` (2.51 / 4.06 and 4.67 / 4.89 to 1.75 / 2.28 and 3.28 / 2.27, the paths of `avx2`), `symbol_demap_qam256_block` at `avx2`, `avx2-runtime` and `avx512` (the same paths), `qam_demod_qam256_block` at `avx2` on `alderlake` (-1.1 % in the cost). Against main every other record of the selection is within 1 % on both models; the cost of the GNU Radio comparison of `qam_soft_bits_qam64` and `symbol_demap_qam64_block` at `sse4.2` moved by +1.2 % (its branches, information). `check cycles` passes; the tables regenerated; `verify_cycles_page.py --doc` 0 differences.

The paths (D3371): at `sse4.2` 1024-QAM is the transposed form of SSE2 (D3366); at `avx2` the first four streams are transposed per 128-bit lane by `vshufps` alone, its stages kept apart by empty `asm!` blocks (LLVM merged them into `vunpcklps`, `vpermpd` and blends, which run on port 5 of `alderlake` alone), and 256-QAM pairs the components by `vperm2f128` for 8-lane stores, 1024-QAM stores the form of SSE2 on eight components (sixteen 4-lane stores, the fifth stream first); at `avx512` the streams are packed in pairs into 16-lane vectors and put into the output order by `vpermt2ps`, the form the compiler finds for the scalar, with two blocks of eight components per step for 256-QAM and, for 1024-QAM, the lanes of the fifth soft bit taken from `t_3` and turned into `t_4` by a masked step in the first output vector and by a masked `vpermps` in the other two. Bit-exact (`tests/qam.rs` at `sse4.2`, `avx2` and under SDE at `avx512`). The doc follow-ups of the review of #229: the patch header ("Until D3353 ...", the manual cited as Intel 248966-049, 3.5.1.7, also in `assets/README.md`), D3353 in English and "does not hold on these cores", the Cycles paragraph of `performance.md` names D942 and D3353; the patch changes in its header only, and the `reproduction` job of the measurement rebuilt `llvm-mca` and passed its probes and `costas` at `neon` 86.13 / 54.10.

### Steps

| # | Step | Result |
| --- | --- | --- |
| 1 | `costas` at `neon` 86.13 / 54.10 on the development machine (main 990a80fe) | reproduced |
| 2 | The scalar's loops of 256-QAM and 1024-QAM at `avx2` and `avx512` through `llvm-mca`, candidate forms in scratch code | the forms above; at `avx512` the forms of 16 components with `vshuff64x2` or the zmm recursion lost on `sapphirerapids` |
| 3 | The paths (D3371), local `cargo measure qam_soft_bits` at `sse4.2`, `avx2` and `avx512`, `tests/qam.rs` at the three levels | faster than the scalar on both models of each level |
| 4 | IO5-4 closed as accepted (D3372) | |
| 5 | The doc follow-ups of the review of #229 | |
| 6 | CI measurement 47702342143, records merged, tables, docs, the pull request | pull request #237 |
| 7 | Independent review (no switch to the scalar, no special case, no re-pointed reference; the records against the CI artifact) | no switch to the scalar (every new arm of `level_path` calls a SIMD path), no special case by input or entry name, no test, limit, reference or tolerance changed; the 105 merged records equal the artifact of the CI run; three intra-doc links to the removed `recursion` fixed |
