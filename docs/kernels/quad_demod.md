# quad_demod

## Contract

- `QuadDemodState<T>` keeps the previous sample (zero after `new` and `reset`); `output[n] = gain arg(x[n] conj(x[n-1]))` with `arg(0) = 0`, so the first output after a reset is 0. Delay `Delay::new(1, 2)`.
- `C32`: tolerance, the scalar against the reference and the SIMD against the scalar. The product in `f32`, `libm::atan2f(im, re) * gain` (radians times the gain).
- `CQ15`: tolerance, the scalar against the reference and the SIMD against the scalar. The product exact in `i64` (`re = ar br + ai bi`, `im = ai br - ar bi`, `a = x[n]`, `b = x[n-1]`), `phi = libm::atan2(im, re) / pi` in `f64` rounded by the `Q15` rule (a half turn is 32767), then `q15_mul(phi, gain)`.

## Decisions

- **K-quad_demod-1 A zero product gives `gain * 0`**, also for `-0.0` components, instead of `atan2f(+-0, -0)`: `arg(0) = 0` must not depend on the sign of zero. The `CQ15` reference rounds once (`phase / pi * gain` in `f64`), the scalar twice as specified, so they can differ by one LSB.
- **K-quad_demod-2 SIMD: one vectorised `f32` `atan2` on every level.** Octant reduction to `[0, 1]`, a second reduction to `[0, tan(pi/8)]` with one division, the Cephes `atanf` polynomial, the octant offset `m pi/4` added in two parts (Cody and Waite) after the small terms. `CQ15` forms its products exactly in `i32` and takes the `C32` `atan2`, except at AVX-512, which keeps a variant with two divisions (faster there only); SSE2 has no `roundps`, so it rounds the argument by truncation and a step down where that rounded up. SSE4.2 forms `re` and `im` with `haddps`/`hsubps`, AVX2 deinterleaves both operands in-lane with `vshufps`, NEON loads with `ld2`.
- **K-quad_demod-3 `C32` fuses at AVX2, AVX-512 and NEON:** the conjugate product (`re = fma(xr, pr, xi pi)`, `im = fnma(xr, pi, xi pr)`), the three multiply-adds of the polynomial and the term `p z s + k LO` of the offset; the other levels, the scalar and `CQ15` stay unfused. Faster and more accurate on every level with FMA.
- **K-quad_demod-4 The scalar keeps `libm::atan2f` and `libm::atan2`**, decided by the maintainer: a call with branches per sample, so LLVM does not vectorise the loop; a vectorisable inline `atan2` gives other bits.

## Forms tried

- Scalar: an inline branch-free `atan2f`: fewer simulated cycles, but slower on the host for real FM signals and slower at `neon` for `CQ15`.
