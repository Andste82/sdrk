# O11 — spills and the `CQ15` FFT at `neon`

> Plan: the open items IMEM-1, IMEM-2 (D3706, D3707, the store-to-load dependencies of D3700) and I13.1-12 / IO2-27 ([open-items.md](../open-items.md)) · Decisions D3745 to D3769 (used: D3745 to D3748) · Open items IO11-n (none needed)

> **Status: done, awaiting review (2026-12-15)**, the maintainer's order of 2026-12-15 ("ja, so machen", part (A) of the proposal). IMEM-1 is closed (D3745, D3746): `biquad_real` keeps the states of its `f32` pairs in registers at every x86-64 level and is faster than `biquad_real_scalar` on both models of every level. IMEM-2 stays open (D3747): four other forms of the 64-point FFT at `avx2` were measured, none is faster; `fft_64` at `avx2-runtime` stays `dev` with its waiver. I13.1-12 and IO2-27 stay open (D3748): the one form measured, the tracking maximum as a tree, is 0.2 % faster on `cortex-a72`, far from the 5.5 % the accuracy trade of `fft_cq15_1024` needs; `fft_cq15_1024` and `fft_cq15_1024_full_scale` stay `dev`.

## Goal

Three red points of the rounds before, each with an open item:

1. **IMEM-1:** `biquad_real` at `avx512` was slower than `biquad_real_scalar` on the reference model (9.94 / 11.40 against 9.69 / 11.46 cycles per sample on `znver4` / `sapphirerapids`, `cycle_waiver`) since the simulation follows the store-to-load dependencies through memory (D3700): the SIMD loop kept the states of its sections in stack slots that the next block reloaded. Target: the states in registers at every x86-64 level where the loop keeps them on the stack, not slower than the scalar on both models (rule 12), the waiver removed.
2. **IMEM-2:** `fft_64` at `avx2-runtime` went from `release` to `dev` by the same change of the method (2.12 / 2.21 against rustfft's 1.89 / 1.89 on `znver3` / `alderlake`, 1.13 / 1.17). Target: fewer spills in the loops, at or below the release limit against rustfft on both models.
3. **I13.1-12 / IO2-27:** `fft_cq15_1024` (block floating point) and `fft_cq15_1024_full_scale` at `neon` above the release limit of Ne10's `ne10_fft_c2c_1d_int16_neon` on `cortex-a72` (1.27 and 1.23; `fft_cq15_1024_default` is `release` by its accuracy trade). Target: `release` without losing accuracy.

## Method

[rules.md](../rules.md) applies; restated for the round:

- Speed is cycles per sample from `llvm-mca` 23.1.1 with the three patches, on both models of the level (rules 1 and 2). Every figure of this file comes from a CI run (`gh workflow run nightly.yml -f measure_only=true`), the records from its artifacts (`cargo xtask results merge`); nothing was measured on the development machine.
- No switch to the scalar code, no `asm!`, `core::hint::black_box` only with a comment that names the transformation it prevents (rules 29, 33); contracts and accuracy unchanged (rules 22 to 25); no special cases by entry name (rule 34); nothing loosened or re-pointed.
- Every form that was tried and not taken is recorded with its figures (rule 30), the experiments on branches of their own (`o11-exp-*`), never on the branch of the round.

## Result

### Step 1: IMEM-1, `biquad_real` (done, D3745, D3746)

The cause was the barrier between two blocks of sixteen steps (`opaque`): `core::hint::black_box` of each state vector, which stores the vector and loads it again, a chain through memory on the recursion once per block. At `avx512` the compiler had in addition split the state and the output into lanes across the loop of the blocks (four `vmovss` stores and loads per vector, the output through general registers).

The new form (`sdrk_backend_simd::biquad`, `PairF32`):

- the barrier is an operation whose operand the compiler cannot see: a byte swizzle with the identity indices (`pshufb`) from SSE4.2 on, a 64-bit shift right by a zero count (`psrlq`) at plain SSE2; the indices and the count pass `black_box` once per pass of a pair, outside the loop;
- the four outputs of four steps are stored as one vector (two `unpcklps` and one `unpckhpd`, off the chain), instead of reading lane 1 of every output in place;
- the initial state is built by vector operations (`splat` and `zip_low`) instead of lane by lane.

With all three the state and the output stay whole vectors in registers across the blocks at every x86-64 level (checked in the assembly of `sse2`, `sse4.2`, `avx2` and `avx512`). Cycles per sample of `biquad_real`, reference model / counter model (CI run 49551803013):

| Level | Models | main | O11 | `biquad_real_scalar` | O11 / scalar |
| --- | --- | --- | --- | --- | --- |
| `sse2` | `skylake` / `znver2` | 13.01 / 9.69 | 12.56 / 9.17 | 14.27 / 11.38 | 0.88 / 0.81 |
| `sse4.2` | `skylake` / `znver2` | 12.57 / 9.76 | 12.46 / 9.19 | 14.52 / 11.31 | 0.86 / 0.81 |
| `avx2` | `znver3` / `alderlake` | 9.68 / 10.85 | 9.12 / 10.19 | 10.13 / 11.77 | 0.90 / 0.87 |
| `avx2-runtime` | `znver3` / `alderlake` | 9.69 / 10.85 | 9.12 / 10.19 | 10.88 / 12.70 | 0.84 / 0.80 |
| `avx512` | `znver4` / `sapphirerapids` | 9.94 / 11.40 | 9.62 / 10.57 | 9.69 / 11.46 | 0.99 / 0.92 |
| `simd128` | `znver3` / `alderlake` | 9.58 / 10.80 | 9.58 / 10.80 | 10.68 / 11.89 | 0.90 / 0.91 |

The `cycle_waiver` of `biquad_real` at `avx512` is removed; `cargo xtask check cycles` judges 893 SIMD entries and levels against their scalar with none waived. `neon` has a path of its own (`float32x2_t`) and is unchanged. No other cycles per sample of the run moved by more than 1 % (the four entries `biquad_real*` at six levels); the branch and efficiency fields that moved are listed under Other records.

### Step 2: IMEM-2, `fft_64` at `avx2` and `avx2-runtime` (not reached, D3747)

The 64-point transform at `avx2` (and at `avx512`, which takes the same codelet at 64 points) is one codelet in registers: the 8 x 8 tile in split form is sixteen `ymm` registers, all of them, so the transposition, the twiddles and the second DFT spill (about 40 stores and 40 loads of stack slots per transform, the same in the fixed and in the run-time build). Four other forms were measured (CI runs 49541128656, 49544700808, 49544705947, 49544710869), cycles per sample of `fft_64`, reference model / counter model:

| Form | `avx2` | `avx2-runtime` | `avx512` |
| --- | --- | --- | --- |
| main (the codelet) | 1.85 / 2.06 | 2.12 / 2.21 | 1.65 / 1.70 |
| (a) no codelet: the first pass and one radix-2-4 pass through memory | 1.89 / 2.14 | 2.16 / 2.29 | 1.64 / 1.78 |
| (b) the real parts of the tile transposed first | 1.85 / 2.08 | 2.12 / 2.23 | 1.73 / 1.81 |
| (c) the whole tile loaded before its first DFT | 1.93 / 2.13 | 2.20 / 2.28 | 1.65 / 1.69 |
| (d) the second DFT whole, then every row stored | 1.88 / 2.16 | 2.16 / 2.31 | 1.62 / 1.70 |

rustfft takes 1.89 / 1.89 at `avx2`. No form is faster on both models of `avx2` and `avx2-runtime`; replacing spills by passes through the data (a) costs more than the spills. The gap of `avx2-runtime` to `avx2` (0.27 / 0.15 cycles per sample, 17 / 10 cycles per call) is the code around the codelet: the call of the level's function, its frame and `vzeroupper`, and the registers the caller saves for it; the codelet itself is the same code. The main form stays; `fft_64` at `avx2-runtime` stays `dev` with its waiver, and IMEM-2 stays open with these figures.

### Step 3: I13.1-12 / IO2-27, the `CQ15` FFT at `neon` (D3748)

The transform at `neon` (`sdrk_backend_simd::fft::q15`, module `neon`) has the first and the last stage in the exact form of block floating point (D3250) and three radix-4 stages between them whose output the block floating point tracks (two `sqdmulh` per output vector for the largest `re^2 + im^2`). Cycles per sample, `cortex-a72` / `cortex-a76`, Ne10 8.94 / 10.01:

| Entry | main | the tracking maximum as a tree | needed for `release` on `cortex-a72` |
| --- | --- | --- | --- |
| `fft_cq15_1024` (block floating point, 65.47 dB against 44.79) | 11.35 / 10.12 | 11.33 / 10.10 | 10.73 (1.20, the accuracy trade) |
| `fft_cq15_1024_full_scale` (59.88 dB against 56.90) | 10.96 / 9.06 | 10.99 / 9.05 | 9.83 (1.10; 2.98 dB, no accuracy trade) |
| `fft_cq15_1024_default` (`release` by its accuracy trade) | 10.18 / 8.46 | 10.18 / 8.46 | — |

(CI run 49548348211; the SNR unchanged.) The tree takes the latency of the running maximum off the chain of a stage, and the simulation shows that this chain was not what binds: O3b had judged the same form only with the local `llvm-mca` (D3201). Not taken. What is left on `cortex-a72` is the work itself on its one pipe of vector multiplications (a 128-bit `sqrdmulh` or `sqdmulh` occupies it for two cycles): fixed scaling, which tracks nothing, takes 10.18 against Ne10's 8.94 as well. A form fast enough must change the products or the bound of the tracking, and the earlier rounds measured such forms with a loss of accuracy (the bound without multiplications, 62.88 dB, D3201); the order of this round excludes a loss of accuracy. I13.1-12 and IO2-27 stay open with these figures.

## Other records

Every value of the records of the round's merged CI run that moved by more than 1 % is listed in D3746. In cycles per sample they are all ours of `biquad_real` (the table of step 1), and the ratios and the costs follow them. Of the other fields: the branches per sample of ours of `biquad_real` at `sse2` 0.2050 -> 0.2672 (+30.4 %, one conditional branch more per block of sixteen samples of the new code at plain SSE2, included in the cycles); the efficiency of ours of `biquad_real` at `sse2`, `avx2`, `avx2-runtime` and `avx512` (up to +10.8 %, at `avx512` on `znver4`, -1.9 % at `sse2` on `znver2`); and cachegrind's mispredictions per sample of the four entries at `sse2`, `sse4.2` and `avx2` (from -10.3 % to +20.4 %, also on comparison code that did not change: they move with the code addresses of the shared binary; at most 0.0002 per sample, at most 0.004 cycles per sample in the cost). The experiment runs (D3747, D3748) were not merged. Rule 12b, `cargo xtask check cycles` against `main`: 0 entries more than 1 % slower at `avx2-runtime`.

## Open items

- IMEM-1: closed (D3745).
- IMEM-2: open, updated by D3747 (a codelet with fewer live vectors, or a cheaper call at `avx2-runtime`).
- I13.1-12, IO2-27: open, updated by D3748.
- No new open item (IO11-n) was needed.
