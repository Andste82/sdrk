# O16 — the scalar code vectorises at every level

> Plan: the four parts below · Decisions D3900 to D3949 · Open items IO16-n

> **Status: done, awaiting review (2026-12-17)**, the maintainer's order of 2026-12-16 ("ja, o16 umschreiben", and "ja" to start O16 after pull request #294). Branch `o16-vectorisable-scalar`, pull request #295; D3900 to D3907; IO16-1 to IO16-4. Part 1: of the 35 kernels four vectorise at every level now, twelve are proven (the order of the `f32` sums of their contracts), 19 stay open (IO16-1). Part 2: `dot_complex` at `neon` 3.67 -> 3.17 cycles per sample on `cortex-a72`, 0.90 of VOLK. Part 3: not reached, a trade for the maintainer (IO16-2). Part 4: done. Two SIMD paths fail rule 12 against the faster scalar (IO16-3), and the trade of the faster scalar forms goes to the maintainer (IO16-4).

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

Records: CI run 49930177098 (every entry at every level, head `5cf96709`), and for `mul` and its entries CI run 49940767207 (head `0bbe5f61`, after `mul` `C32` went back to its form, D3901). Experiments: `o16-exp-eq-upd-only` (CI run 49926563503) and `o16-exp-eq-pow-only` (CI run 49926568526), both from `main` `54fc1156`. Cycles per sample, reference / counter model.

### Part 1: the 35 kernels (D3900, D3901, D3904, D3905)

| Outcome | Kernels |
| --- | --- |
| vectorise at `avx2`, `neon` and `simd128`, `open` entry removed | `convert_out` `CQ15` and `convert_out_real` `Q15` (direct loops of the `Q15` values for `CU8`, `CS8`, `CS16`, D3900), `interleave` `C32` and `deinterleave` `C32` (runs of 64 lanes, D3901) |
| proven: the loop left is one `f32` sum in the order of the contract, which LLVM vectorises only as an in-order reduction, on AArch64 alone (D3904; the entries name IO6-9 with the proof) | `auto_notch`, `channelize` `C32`, `ddc` `C32`, `dot` `C32`, `dot_real` `f32`, `duc` `C32`, `equalize`, `fir` `C32`, `fir_decimate` `C32`, `fir_interpolate` `C32`, `resample` `C32`, `resample_real` `f32` (at `avx2`), and `dot_complex` `C32` at `avx2` and `simd128` (the loop over the blocks only: its eight partial sums are independent chains, which SLP vectorises at both levels) |
| open, IO16-1 (D3905; each entry names its cause from LLVM's remarks) | `dot_complex` `C32` at `neon`, `dot` `CQ15`, `fir_decimate` `CQ15`, `fir_interpolate_real` `Q15`, `gauss_noise` `C32`, `CQ15`, `Q15`, `f32`, `mul` `C32`, `oscillate` `C32` and `CQ15`, `quad_demod` `C32` and `CQ15`, `rds_shape`, `resample` `CQ15`, `resample_real` `Q15`, `rotate` `CQ15`, `stereo_encode`, `stereo_encode_rds` |

Forms tried and not kept: `mul` `C32` in the runs of lanes of `interleave` (the four products of a sample before its two sums). It vectorised at every level and was faster at `sse2` (4.54 / 3.05 -> 1.53 / 1.47), `neon` (4.27 / 2.76 -> 3.44 / 2.17), `simd128` (5.27 / 4.59 -> 1.21 / 1.16) and `avx2-runtime` (2.76 / 3.85 -> 1.03 / 1.16), but 2x slower at `avx2` (0.51 / 0.52 -> 1.03 / 1.15) and 41 % slower on `znver4`, and at `avx512` under SDE it gave the NaN of the other term of the imaginary sum (the M30 specials of the tree, CI run 49930177873), so it is not kept (D3901). `dot` `CQ15` in runs of lanes was measured in O6e (slower at `neon`, `simd128` and on the proxy, D3501) and not repeated.

The faster scalar forms raise the bar of rule 12: `interleave` at `avx2` (0.26 / 0.51 against `interleave_scalar` 0.26 / 0.49) and `deinterleave` at `neon` (1.05 / 1.12 against 1.04 / 1.05) fail it now and carry a `cycle_waiver` (IO16-3, D3907). `interleave` at `avx512` sits at parity without a waiver: 0.20 / 0.1334 against `interleave_scalar` 0.26 / 0.1324 (`sapphirerapids` 1.01, before O16 0.51; `znver4` 0.76); it passes only because both round to 0.13 in the hundredths of the gate (IO16-3). The trade of the two forms at the vectorised levels (IO16-4): gains of 31 % to 78 % at `sse2`, `sse4.2`, `avx2`, `avx2-runtime`, `avx512` (`interleave`), `neon` and `simd128`; losses at `avx512` for `deinterleave_scalar` (0.20 / 0.13 -> 0.26 / 0.26) and for `interleave_scalar` at `sse2` and `sse4.2` (+3.9 % / +4.7 %) and `avx2-runtime` (+2.8 % / +1.7 %), larger than the 1 % of rule 28, so for the maintainer.

### Part 2: `dot_complex` at `neon` (D3902)

`ld2` of the samples and of the weights: 3.67 / 1.77 -> 3.17 / 1.78 cycles per sample on `cortex-a72` / `cortex-a76` (the survey's probe: about 3.0 / 1.76), against VOLK 1.03 / 0.87 -> 0.896 / 0.879, bit-exact. The NEON filter of `equalize` keeps its form: its working copy holds the real and imaginary parts apart already and has no `uzp` to replace.

### Part 3: `equalize*_scalar` (D3906, IO16-2)

Not reached. The two parts of the form of O14, measured apart against the forms of `main` (O14) and of before O14 (`main` `8565dfd2`):

| Entry | Level | before O14 | O14 (`main`) | update of O14 only | window powers of O14 only |
| --- | --- | --- | --- | --- | --- |
| `equalize_scalar` | `sse2` | 165.54 / 165.26 | 158.31 / 174.83 | 156.50 / 170.01 | 163.39 / 163.26 |
| `equalize_scalar` | `sse4.2` | 141.45 / 138.81 | 134.90 / 141.06 | 140.62 / 141.74 | 143.10 / 144.24 |
| `equalize_scalar` | `avx2` | 115.98 / 118.67 | 104.71 / 98.17 | 102.57 / 91.71 | 122.80 / 133.15 |
| `equalize_scalar` | `avx2-runtime` | 122.25 / 107.27 | 118.92 / 111.99 | 118.22 / 111.95 | 112.44 / 114.33 |
| `equalize_scalar` | `avx512` | 104.01 / 110.71 | 93.21 / 92.15 | 80.09 / 88.64 | 105.04 / 107.78 |
| `equalize_scalar` | `neon` | 216.21 / 183.98 | 216.91 / 178.68 | 215.07 / 181.94 | 218.00 / 179.66 |
| `equalize_scalar` | `simd128` | 125.74 / 112.14 | 126.82 / 117.76 | 128.72 / 118.45 | 123.53 / 110.55 |
| `equalize_scalar` | `avx2-novec` | 205.50 / 179.48 | 193.35 / 201.77 | 204.25 / 205.57 | 194.57 / 178.85 |
| `equalize_scalar` | `neon-novec` | 375.85 / 458.03 | 339.38 / 400.43 | 348.68 / 430.60 | 361.38 / 426.82 |
| `equalize_scalar` | `scalar-a72` | 375.85 / 458.03 | 339.38 / 400.43 | 348.68 / 430.60 | 361.38 / 426.82 |
| `equalize_qam16_scalar` | `sse2` | 170.45 / 168.17 | 167.31 / 169.77 | 168.48 / 171.26 | 181.49 / 171.37 |
| `equalize_qam16_scalar` | `sse4.2` | 149.09 / 146.32 | 143.17 / 144.40 | 145.68 / 145.26 | 149.80 / 145.84 |
| `equalize_qam16_scalar` | `avx2` | 122.03 / 125.05 | 110.82 / 103.04 | 106.30 / 95.08 | 122.48 / 123.83 |
| `equalize_qam16_scalar` | `avx2-runtime` | 121.95 / 113.09 | 116.90 / 118.93 | 117.66 / 118.83 | 121.49 / 115.88 |
| `equalize_qam16_scalar` | `avx512` | 110.35 / 121.85 | 101.14 / 97.30 | 87.19 / 92.74 | 111.59 / 123.04 |
| `equalize_qam16_scalar` | `neon` | 221.29 / 184.09 | 220.96 / 178.71 | 219.16 / 181.12 | 224.13 / 180.81 |
| `equalize_qam16_scalar` | `simd128` | 128.94 / 113.58 | 133.70 / 125.78 | 131.88 / 127.27 | 128.16 / 111.56 |
| `equalize_qam16_scalar` | `avx2-novec` | 211.53 / 184.51 | 196.39 / 206.32 | 206.30 / 210.68 | 197.58 / 182.86 |
| `equalize_qam16_scalar` | `neon-novec` | 378.85 / 460.02 | 345.35 / 405.39 | 351.89 / 435.73 | 367.41 / 430.84 |
| `equalize_qam16_scalar` | `scalar-a72` | 378.85 / 460.02 | 345.35 / 405.39 | 351.89 / 435.73 | 367.41 / 430.84 |
| `equalize_qam64_scalar` | `sse2` | 190.62 / 180.29 | 182.42 / 178.82 | 182.62 / 178.31 | 196.18 / 187.19 |
| `equalize_qam64_scalar` | `sse4.2` | 167.15 / 157.84 | 169.58 / 160.77 | 164.71 / 158.79 | 173.13 / 165.93 |
| `equalize_qam64_scalar` | `avx2` | 146.07 / 139.12 | 134.95 / 118.15 | 131.43 / 114.46 | 146.82 / 148.27 |
| `equalize_qam64_scalar` | `avx2-runtime` | 140.07 / 123.58 | 135.02 / 136.06 | 135.51 / 131.96 | 141.56 / 133.95 |
| `equalize_qam64_scalar` | `avx512` | 124.34 / 135.92 | 118.21 / 124.54 | 102.22 / 118.82 | 126.65 / 143.16 |
| `equalize_qam64_scalar` | `neon` | 244.37 / 189.01 | 244.03 / 181.68 | 242.24 / 184.01 | 247.18 / 184.73 |
| `equalize_qam64_scalar` | `simd128` | 150.16 / 135.25 | 153.77 / 145.57 | 152.07 / 147.56 | 147.22 / 133.47 |
| `equalize_qam64_scalar` | `avx2-novec` | 237.71 / 201.23 | 225.51 / 234.41 | 233.48 / 237.85 | 226.68 / 199.73 |
| `equalize_qam64_scalar` | `neon-novec` | 402.94 / 463.02 | 368.51 / 408.39 | 376.01 / 437.74 | 390.55 / 432.84 |
| `equalize_qam64_scalar` | `scalar-a72` | 402.94 / 463.02 | 368.51 / 408.39 | 376.01 / 437.74 | 390.55 / 432.84 |
| `equalize_qam256_scalar` | `sse2` | 182.45 / 177.05 | 180.36 / 180.82 | 176.61 / 177.99 | 184.17 / 178.90 |
| `equalize_qam256_scalar` | `sse4.2` | 159.18 / 158.86 | 162.55 / 162.21 | 159.70 / 158.83 | 160.27 / 157.92 |
| `equalize_qam256_scalar` | `avx2` | 141.06 / 135.16 | 132.94 / 117.12 | 129.45 / 116.44 | 144.77 / 139.24 |
| `equalize_qam256_scalar` | `avx2-runtime` | 142.37 / 120.83 | 140.03 / 129.04 | 139.80 / 129.01 | 142.58 / 122.43 |
| `equalize_qam256_scalar` | `avx512` | 125.30 / 132.91 | 114.16 / 113.44 | 102.24 / 114.80 | 128.66 / 138.09 |
| `equalize_qam256_scalar` | `neon` | 252.46 / 186.09 | 251.12 / 179.70 | 249.35 / 184.00 | 254.28 / 182.77 |
| `equalize_qam256_scalar` | `simd128` | 149.03 / 126.62 | 153.77 / 144.83 | 152.94 / 144.44 | 148.24 / 125.05 |
| `equalize_qam256_scalar` | `avx2-novec` | 229.64 / 195.08 | 217.47 / 224.35 | 225.42 / 228.69 | 219.65 / 191.27 |
| `equalize_qam256_scalar` | `neon-novec` | 395.93 / 459.04 | 362.49 / 403.39 | 368.98 / 432.73 | 384.54 / 430.86 |
| `equalize_qam256_scalar` | `scalar-a72` | 395.93 / 459.04 | 362.49 / 403.39 | 368.98 / 432.73 | 384.54 / 430.86 |
| `equalize_qam1024_scalar` | `sse2` | 182.45 / 177.05 | 180.36 / 180.82 | 176.61 / 177.99 | 184.17 / 178.90 |
| `equalize_qam1024_scalar` | `sse4.2` | 159.18 / 158.86 | 162.55 / 162.21 | 159.70 / 158.83 | 160.27 / 157.92 |
| `equalize_qam1024_scalar` | `avx2` | 141.06 / 135.16 | 132.94 / 117.12 | 129.45 / 116.44 | 144.77 / 139.24 |
| `equalize_qam1024_scalar` | `avx2-runtime` | 142.37 / 120.83 | 140.03 / 129.04 | 139.80 / 129.01 | 142.58 / 122.43 |
| `equalize_qam1024_scalar` | `avx512` | 125.30 / 132.91 | 114.16 / 113.44 | 102.24 / 114.80 | 128.66 / 138.09 |
| `equalize_qam1024_scalar` | `neon` | 252.46 / 186.09 | 251.12 / 179.70 | 249.35 / 184.00 | 254.28 / 182.77 |
| `equalize_qam1024_scalar` | `simd128` | 149.03 / 126.62 | 153.77 / 144.83 | 152.94 / 144.44 | 148.24 / 125.05 |
| `equalize_qam1024_scalar` | `avx2-novec` | 229.64 / 195.08 | 217.47 / 224.35 | 225.42 / 228.69 | 219.65 / 191.27 |
| `equalize_qam1024_scalar` | `neon-novec` | 395.93 / 459.04 | 362.49 / 403.39 | 368.98 / 432.73 | 384.54 / 430.86 |
| `equalize_qam1024_scalar` | `scalar-a72` | 395.93 / 459.04 | 362.49 / 403.39 | 368.98 / 432.73 | 384.54 / 430.86 |

The weight update of O14 gives the gains at `avx2` and `avx512` and the losses on `alderlake` at `simd128` and `avx2-runtime`; the window powers side by side cost `avx2` and `avx512`. No combination is at least as fast as the better of O14 and before O14 at every vectorised level; `equalize_scalar` keeps the form of O14, and the trade of the update of O14 with the window powers of before O14 against O14 (gains at `avx2` and `avx512`, losses up to +4.2 % at `sse4.2` and +2.4 % at `neon`) goes to the maintainer.

### Part 4: the share report (D3903)

`cargo xtask check cycles` marks 82 of the 279 levels above 0.80 as `memory or port bound` and 21 as `recursion` (the records of this branch).

### Every value that moved by more than 1 %

Against the records of `main` `54fc1156` (every entry at every level; `ours` and `comparison` per record; the `mul` entries are back within 1 % of `main`):

| Entry | Level | Side | `main` | O16 | Change |
| --- | --- | --- | --- | --- | --- |
| `deinterleave_scalar` | `avx2-novec` | ours | 2.05 / 1.10 | 2.04 / 1.07 | -0.7 % / -3.0 % |
| `deinterleave_scalar` | `avx2-runtime` | ours | 1.30 / 1.54 | 0.51 / 0.35 | -60.9 % / -77.6 % |
| `deinterleave_scalar` | `avx512` | ours | 0.20 / 0.13 | 0.26 / 0.26 | +31.0 % / +93.2 % |
| `deinterleave_scalar` | `neon` | ours | 1.51 / 2.57 | 1.04 / 1.05 | -31.4 % / -59.2 % |
| `deinterleave_scalar` | `neon-novec` | ours | 1.51 / 2.57 | 3.06 / 4.06 | +102.5 % / +57.9 % |
| `deinterleave_scalar` | `neon-novec` | comparison | 1.51 / 2.57 | 1.04 / 1.05 | -31.4 % / -59.2 % |
| `deinterleave_scalar` | `scalar-a72` | ours | 1.51 / 2.57 | 3.06 / 4.06 | +102.5 % / +57.9 % |
| `deinterleave_scalar` | `simd128` | ours | 2.17 / 2.05 | 0.59 / 0.59 | -72.7 % / -71.0 % |
| `deinterleave_scalar` | `sse2` | ours | 1.55 / 1.16 | 0.51 / 0.51 | -67.0 % / -55.7 % |
| `deinterleave_scalar` | `sse4.2` | ours | 1.52 / 0.85 | 0.51 / 0.51 | -66.3 % / -39.5 % |
| `dot_complex` | `neon` | ours | 3.67 / 1.77 | 3.17 / 1.78 | -13.4 % / +0.6 % |
| `equalize` | `avx2` | comparison | 1075.00 / 288.35 | 1076.93 / 285.33 | +0.2 % / -1.0 % |
| `interleave_scalar` | `avx2` | ours | 0.51 / 0.51 | 0.26 / 0.49 | -49.4 % / -3.9 % |
| `interleave_scalar` | `avx2-novec` | ours | 2.02 / 1.06 | 2.04 / 1.07 | +1.0 % / +0.8 % |
| `interleave_scalar` | `avx2-novec` | comparison | 0.51 / 0.51 | 0.26 / 0.49 | -49.4 % / -3.9 % |
| `interleave_scalar` | `avx2-runtime` | ours | 0.76 / 0.52 | 0.78 / 0.53 | +2.8 % / +1.7 % |
| `interleave_scalar` | `avx2-runtime` | comparison | 0.51 / 0.51 | 0.26 / 0.49 | -49.4 % / -3.9 % |
| `interleave_scalar` | `avx512` | ours | 0.51 / 0.26 | 0.26 / 0.13 | -49.2 % / -49.2 % |
| `interleave_scalar` | `neon` | ours | 1.52 / 1.52 | 1.04 / 0.90 | -32.1 % / -40.7 % |
| `interleave_scalar` | `neon-novec` | ours | 1.26 / 2.40 | 3.56 / 3.06 | +181.9 % / +27.6 % |
| `interleave_scalar` | `neon-novec` | comparison | 1.52 / 1.52 | 1.04 / 0.90 | -32.1 % / -40.7 % |
| `interleave_scalar` | `scalar-a72` | ours | 1.26 / 2.40 | 3.56 / 3.06 | +181.9 % / +27.6 % |
| `interleave_scalar` | `simd128` | ours | 2.02 / 1.90 | 0.59 / 0.59 | -70.7 % / -68.6 % |
| `interleave_scalar` | `sse2` | ours | 0.51 / 0.61 | 0.53 / 0.64 | +3.9 % / +4.7 % |
| `interleave_scalar` | `sse4.2` | ours | 0.51 / 0.61 | 0.53 / 0.64 | +3.9 % / +4.7 % |

Verdicts: the two rule-12 failures above (now waived); no status of `benches/limits.json` changed.
