# `spectrum_hold`

## Contract

- Per bin `y = max(y, x)` over the finite input values since the construction, the last `reset` or a gap of the flow; NaN while a bin has seen none, and a NaN, +inf or -inf input leaves its bin as it is. The output frame is the state after the input frame.
- One frame in, one frame out, the `FrameMeta` of the input passed on. Timing: ratio 1 frame per frame, `Variable`, delay 0. Storage: `fft_size` `f32` values.

## Decisions

- **B-spectrum_hold-1 +inf and -inf are no value.** A bin of +inf would hold for ever, and a bin that sees only -inf (`spectrum` gives it for a bin of power zero) would hold -inf instead of showing that it has no value. Both are skipped like NaN, so the state holds only finite values or NaN.

- **B-spectrum_hold-2 A select, and the state stored unconditionally.** Per bin the value taken (`x` where it is finite and the state is NaN or below it, else the state) goes to the output, and the output back into the state, in every bin: the same bits as the definition, with no store that depends on a value. On AArch64 the loop writes the output only and the state is copied from it afterwards, as in `spectrum_smooth` (`step_bins`): a store into the state in the loop that loads it shares the address register with a post-increment, which the simulation of `neon` turns into a chain from one iteration to the next. Elsewhere one loop stores both and saves the second pass.

## Forms tried

- The state stored only where `x` is taken (`if take { *h = v }`): LLVM made it a masked store (`vmaskmovps`) at `avx2`, slow on the AMD models, and a branch per lane at `sse2`, `neon` and `simd128`. CI run 52814196517, simulated cycles per input bin, reference / counter model: `avx2` 1.67 / 0.53 on `znver3` / `alderlake`, `avx2-runtime` 1.69 / 1.77, `avx512` 0.28 / 0.41 on `znver4` / `sapphirerapids`, `sse2` 2.80 / 2.30 and `sse4.2` 2.30 / 2.05 on `skylake` / `znver2`, `neon` 4.06 / 3.31 on `cortex-a72` / `cortex-a76`, `simd128` 1.81 / 2.03 on `znver3` / `alderlake`.
- One loop that stores output and state at `neon` too (CI run 52859942307): 5.56 / 3.81 on `cortex-a72` / `cortex-a76` against 2.46 / 1.71 with the copy (CI run 52862909768), the chain through the post-incremented address of the state.
- The copy of the output into the state at every level (CI run 52862909768): `avx2` 0.43 / 0.49 on `znver3` / `alderlake` against 0.33 / 0.42 with one loop, `avx512` 0.30 / 0.47 against 0.28 / 0.41, `sse2` 1.56 / 1.62 against 1.29 / 1.42, `simd128` 1.21 / 1.21 against 1.11 / 1.20 (run 52859942307): the second pass costs more than it saves off AArch64.
