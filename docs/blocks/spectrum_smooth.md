# `spectrum_smooth`

## Contract

- Per bin `y += alpha (x - y)` on the dB values in `f32` (`(1 - alpha) y + alpha x` where `x - y` overflows, so the state stays finite), a result below `1e-30` in magnitude flushed to zero (R077); a NaN, +inf or -inf input leaves its bin as it is, and a bin that is NaN takes the first finite input as it is. NaN after the construction, a `reset` or a gap of the flow.
- `alpha` changes at run time from the next frame on; frames are not split.
- One frame in, one frame out, the `FrameMeta` of the input passed on. Timing: ratio 1 frame per frame, `Variable`, delay 0. Storage: `fft_size` `f32` values.

## Decisions

- **B-spectrum_smooth-1 The average of dB values, for the eye.** It lies below the average of the power and is not a measurement; the averaging parameter `averaging` of `spectrum` averages the power.
- **B-spectrum_smooth-2 `alpha` from `1e-6` to 1.** 0 would freeze the display; 1 follows every frame up to the rounding of `y + (x - y)`.

- **B-spectrum_smooth-3 One branch-free step, both stores unconditional.** The step is computed for every bin; a NaN state makes it NaN and a finite one never does, so a NaN step is the test for "no value yet, take `x`", and a value of `x` that is not finite selects the state. The result goes to the output and back into the state in every bin: the same bits as the contract. On AArch64 the state is copied from the output after the loop, elsewhere one loop stores both, for the reason of B-spectrum_hold-2.

## Forms tried

- The step with branches (`x` not finite, then the state NaN, then the step) and the state written from it (CI run 52814196517, simulated cycles per input bin, reference / counter model): `avx2` 1.68 / 1.27 on `znver3` / `alderlake`, `avx2-runtime` 2.09 / 2.57, `avx512` 0.54 / 0.76 on `znver4` / `sapphirerapids`, `sse2` 3.23 / 3.31 and `sse4.2` 3.23 / 2.81 on `skylake` / `znver2`, `neon` 10.33 / 7.06 on `cortex-a72` / `cortex-a76`, `simd128` 2.25 / 3.00 on `znver3` / `alderlake`.
- The final select written into the state alone (`s = if fin { r } else { s }`): LLVM made it a masked store (`vmaskmovps`) at `avx2`.
- One loop that stores output and state at `neon` too (CI run 52859942307): 11.34 / 7.07 on `cortex-a72` / `cortex-a76` against 3.62 / 2.35 with the copy (CI run 52862909768), the chain of B-spectrum_hold-2.
- The copy of the output into the state at every level (CI run 52862909768): `avx2` 0.79 / 1.23 on `znver3` / `alderlake` against 0.70 / 1.12 with one loop, `avx512` 0.57 / 0.79 against 0.52 / 0.72, `sse2` 3.38 / 3.66 against 2.89 / 2.89, `simd128` 2.23 / 2.88 against 1.91 / 2.72 (run 52859942307).
