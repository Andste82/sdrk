# `differential_encode`

## Contract

- Per lane `l` of steps of `W` lanes `y[n][l] = y[n - 1][l] x[n][l]`, only `C32`: in `f32` the four products first, then `re = pr xr - pi xi` and `im = pr xi + pi xr` (`p = y[n - 1][l]`), no FMA. Bit-exact: the `Reference`, the scalar and every level give the same bits; a NaN result is NaN, its sign and payload are not part of the contract.
- The input and the output have the same length, a multiple of `W` (1 to 65 536); the tags are one per step or none. Otherwise `LengthMismatch`, and neither the output nor the state is written.
- `DifferentialEncodeState` keeps the last output step in storage of exactly `W` samples. The start step is `1 + 0j` in every lane (`new`) or a table of `W` samples (`with_start`); it takes the place of the last output step after the construction, after `reset` and before every step whose tag has bit 31. The other bits of a tag mean nothing. `load` takes one step as the last output step.
- The inputs have magnitude 1, or 0 in a lane that sends nothing; a gain belongs behind the kernel. Other inputs are computed by the same formula, but the magnitude of the output is then the product of all magnitudes since the start step.
- The start step itself is no output of the kernel. The ratio is 1, the declared group delay 0.
- A NaN or an infinity stays in its lane until the next start step.

## Decisions

- **K-differential_encode-1 A restart at every frame, no renormalisation.** The magnitude of the output is the product of the magnitudes of the inputs, and every step adds its rounding: without frames it drifts. A renormalisation would cost a division or a square root per value and change the formula, and the receiver, which takes the product of two neighbouring steps, does not see a slow drift. The frames of a transmission begin with a known step, which ends the chain, and with it a NaN.
- **K-differential_encode-2 Unfused on every level.** The product of `mul` fuses at some levels (K-mul-4) and so has other bits. Here every rounding goes into the next step, so the bits of the levels would part further with every step. The opponent, VOLK's product as VOLK dispatches it, fuses at `avx2` (and `avx2-runtime`, the same code) and `neon` and rounds less often; the entry carries an `accuracy_waiver` there.
- **K-differential_encode-3 Whole steps in order.** The dependence runs from step to step only, so the lanes of one step are an element-wise product, in vectors of any width. Within a call the step before is read where it was written, in the output; the state is read by the first step and by the steps that start a frame, and written once at the end.
- **K-differential_encode-4 The scalar in four runs of 32 lanes.** LLVM's loop vectorizer takes this form at every level, as in K-differential_detect-2. Groups of eight consecutive samples (K-mul-2) are faster from `sse4.2` to `avx512` on x86-64, but far slower at `sse2` and `neon`. The order of the terms, which the groups of `mul` keep for the NaN, is not part of the contract.
- **K-differential_encode-5 One pass over the input and the state in a call of one step.** The products go to the output and into the state from the same register: one more store and no load, against a pass of its own with a load and a store. NEON and the scalar copy the output after the products, as in K-differential_detect-8.
- **K-differential_encode-6 SSE4.2 and AVX2 multiply interleaved samples.** `addsubps` subtracts in the real and adds in the imaginary lanes, which is the last operation of the product as it stands, so one vector needs three shuffles and no change of a sign. SSE2 lacks the instructions and runs the split form.
- **K-differential_encode-7 AVX-512 splits two vectors of 512 bits.** There is no `addsubps` of 512 bits. The interleaved form in 256-bit vectors is faster on `znver4` and slower on `sapphirerapids`; the split form does well on both, as in K-differential_detect-3.
- **K-differential_encode-8 NEON loads and stores with `ld4` and `st4`.** As in K-differential_detect-4.
- **K-differential_encode-9 The frame starts are the tags of the steps.** The call takes the tags of a lane stream as they are, so a block hands over all its steps at once and cuts no call at a frame; the kernel looks at one bit per step, not per value. An empty slice stands for steps without a start.
- **K-differential_encode-10 Small values are not flushed, an exception from R077 and R089 that the maintainer approved.** The inputs have magnitude 1, as the points of BPSK, QPSK and 8PSK have, and then the output does not decay, with or without frames. Inputs of another magnitude (QAM, a gain in front of the kernel) make the output decay or grow without a bound, and it is useless long before it reaches the subnormal numbers. A flush would not save it: a lane at 0 stays at 0 until the next start step. It would cost an operation on every value and change the formula.

## Forms tried

- AVX-512 on interleaved samples in 512-bit vectors, the alternating sum as a masked subtraction, as an addition after an exclusive or, or as `vfmaddsub` with a factor of 1: behind the split form on both models.
- x86-64 with a pointer per stream in the pass of K-differential_encode-5, the loop form of SIMD128: a comparison per stream and group, which fills the front end of `znver2` and `alderlake`. The zipped groups run on one index.
