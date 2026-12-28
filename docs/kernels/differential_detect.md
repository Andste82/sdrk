# `differential_detect`

## Contract

- `y[n] = x[n] conj(x[n - D])`, only `C32`: in `f32` the four products first, then `re = xr pr + xi pi` and `im = xi pr - xr pi` (`p = x[n - D]`), no FMA. Bit-exact: the `Reference`, the scalar and every level give the same bits; a NaN result is NaN, its sign and payload are not part of the contract.
- The lag `D` (1 to 65 536) counts steps of `W` samples (`W` 1 to 65 536): `W = 1` on a stream; on lanes `W` is the width and every lane has its own past. The input and the output have the same length, a multiple of `W`; otherwise `LengthMismatch`, and neither the output nor the state is written.
- `DifferentialState` keeps the last `D W` inputs in storage of exactly that length, zero after `new` and `reset`. `load` writes one step into the history without an output, as if it had been an input.
- The ratio is 1, the declared group delay 0.

## Decisions

- **K-differential_detect-1 Unfused on every level.** The product of `mul` fuses at some levels (K-mul-4) and so has other bits; `x conj(x)` has an imaginary part of exactly 0 only without the fusion.
- **K-differential_detect-2 The scalar in four runs of 32 lanes.** LLVM's loop vectorizer takes this form at every level, without gathers. Groups of eight consecutive samples, the form of `mul` (K-mul-2), are faster at `avx2` only: slower at `neon` and far slower at `sse2`, and at `avx512` a gather and a scatter per member of a group. As the sign of a NaN is not part of the contract, nothing asks for the groups here.
- **K-differential_detect-3 AVX-512 runs the AVX2 path.** Two 256-bit vectors per step, split into real and imaginary parts within the 128-bit lanes. The same form in 512-bit vectors is faster on `sapphirerapids` and slower on `znver4`, where 256 bits are ahead of the scalar on both.
- **K-differential_detect-4 NEON loads and stores with `ld4` and `st4`.** The four vectors are the real and the imaginary parts of the even and of the odd samples, and the product needs no other order. With `ld2` and `st2`, as LLVM compiles the scalar, the path is behind the scalar on `cortex-a72`, whose dispatch the micro-operations of the loads and stores fill.
- **K-differential_detect-5 SSE4.2 multiplies interleaved samples.** `movsldup` and `movshdup` give the parts of `p` without a register copy, and an exclusive or turns the sign of one product, which is the subtraction bit for bit; one shuffle fewer to schedule on `znver2` than the split form. SSE2 lacks the two instructions and runs the split form.
- **K-differential_detect-6 The history is a ring of whole steps.** A call reads the oldest samples and overwrites them with its input, so a call of `n` samples copies at most `min(n, D W)`, also with a long lag and short calls.
- **K-differential_detect-7 A group delay of 0.** The output belongs to the input it decides on, as the differential detection of `psk_demod`; `quad_demod`, which measures the frequency between two samples, declares half a sample.

## Forms tried

- Scalar in groups of 4, 16, 32 and 64 consecutive samples, and in groups of eight inside a counted block: each much slower than the runs at one of the levels at least.
- Scalar with the four components in planar arrays of 8, 16 and 32 samples: slower than the runs, gathers at `avx512`.
- AVX2 on interleaved samples with the exclusive or, on the factor or on the product: slower than the split form.
- NEON on interleaved samples (`trn1`, `trn2`, `rev64`), split with `uzp1` and `uzp2`, and split with `trn1` and `trn2`: slower than `ld4` on both models but for the last on `cortex-a72`, a tie. `ld4` with `st2`: slower than `st4`.
