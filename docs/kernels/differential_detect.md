# `differential_detect`

## Contract

- `y[n] = x[n] conj(x[n - D])`, only `C32`: in `f32` the four products first, then `re = xr pr + xi pi` and `im = xi pr - xr pi` (`p = x[n - D]`), no FMA. Bit-exact: the `Reference`, the scalar and every level give the same bits; a NaN result is NaN, its sign and payload are not part of the contract.
- The lag `D` (1 to 65 536) counts steps of `W` samples (`W` 1 to 65 536): `W = 1` on a stream; on lanes `W` is the width and every lane has its own past. The input and the output have the same length, a multiple of `W`; otherwise `LengthMismatch`, and neither the output nor the state is written.
- `DifferentialState` keeps the last `D W` inputs in storage of exactly that length, zero after `new` and `reset`. `load` writes one step into the history without an output, as if it had been an input.
- The ratio is 1, the declared group delay 0.

## Decisions

- **K-differential_detect-1 Unfused on every level.** The product of `mul` fuses at some levels (K-mul-4) and so has other bits; `x conj(x)` has an imaginary part of exactly 0 only without the fusion. The opponent, VOLK's conjugate product as VOLK dispatches it, is fused at `avx2` (and `avx2-runtime`, the same code) and `neon` and rounds less often; the entry carries an `accuracy_waiver` there.
- **K-differential_detect-2 The scalar in four runs of 32 lanes.** LLVM's loop vectorizer takes this form at every level, without gathers. Groups of eight consecutive samples, the form of `mul` (K-mul-2), are faster at `avx2` only: slower at `neon` and far slower at `sse2`, and at `avx512` a gather and a scatter per member of a group. As the sign of a NaN is not part of the contract, nothing asks for the groups here.
- **K-differential_detect-3 AVX2 and AVX-512 in vectors of the full width.** Two vectors per step, split into real and imaginary parts within the 128-bit lanes. At AVX-512 the form in 256-bit vectors is faster on `znver4`, but it fills the front end of `sapphirerapids` and is clearly slower there than the 512-bit vectors, which do well on both models.
- **K-differential_detect-4 NEON loads and stores with `ld4` and `st4`.** The four vectors are the real and the imaginary parts of the even and of the odd samples, and the product needs no other order. With `ld2` and `st2`, as LLVM compiles the scalar, the path is behind the scalar on `cortex-a72`, whose dispatch the micro-operations of the loads and stores fill.
- **K-differential_detect-5 SSE4.2 multiplies interleaved samples.** `movsldup` and `movshdup` give the parts of `p` without a register copy, and an exclusive or turns the sign of one product, which is the subtraction bit for bit; one shuffle fewer to schedule on `znver2` than the split form. SSE2 lacks the two instructions and runs the split form.
- **K-differential_detect-6 The history is a ring of whole steps.** A call reads the oldest samples and overwrites them with its input, so a call of `n` samples writes at most `min(n, D W)` of them, also with a long lag and short calls.
- **K-differential_detect-7 A group delay of 0.** The output belongs to the input it decides on, as the differential detection of `psk_demod`; `quad_demod`, which measures the frequency between two samples, declares half a sample.
- **K-differential_detect-8 One pass over the inputs and the history.** In a call no longer than the history every reference is the sample that the input replaces. On x86-64 and SIMD128 the step that reads it writes the input there: one more store and no more load than the product alone, against a pass of its own with a load and a store. NEON and the scalar copy the inputs after the products.

## Forms tried

- Scalar in groups of 4, 16, 32 and 64 consecutive samples, and in groups of eight inside a counted block: each much slower than the runs at one of the levels at least.
- Scalar with the four components in planar arrays of 8, 16 and 32 samples: slower than the runs, gathers at `avx512`.
- AVX2 on interleaved samples with the exclusive or, on the factor or on the product: slower than the split form.
- The step on slices of the input and the history, with the history written from the slice or from a copy of it: the compiler loads every input a second time for the history, at least in the build with run-time detection. One loaded vector for both the product and the store cannot come out so.
- AVX-512 on interleaved samples in 512-bit vectors: behind the split form on both models.
- NEON with the inputs stored to the history in the step: with `st4` from the split parts or as they were loaded, with `ld2` and `st2`, and with `trn1` and `trn2`, each behind the scalar in the simulation, which counts the copy of the scalar by `memcpy` as next to nothing where QEMU runs it with the copy instructions of Armv8.8.
- NEON on interleaved samples (`trn1`, `trn2`, `rev64`), split with `uzp1` and `uzp2`, and split with `trn1` and `trn2`: slower than `ld4` on both models but for the last on `cortex-a72`, a tie. `ld4` with `st2`: slower than `st4`.
