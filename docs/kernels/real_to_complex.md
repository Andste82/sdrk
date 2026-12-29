# `real_to_complex`

The halfband filter, its state API and the evaluation of the sums are those of `halfband_decimate` (`halfband_decimate.md`); this file holds what is its own.

## Contract

- `real_to_complex` shifts by fs/4 and decimates by 2 in one kernel. With `n` counted from construction or `reset`, `u[n] = x[n] (-j)^n`: `(x, 0)`, `(0, -x)`, `(-x, 0)`, `(0, x)` for `n mod 4 = 0, 1, 2, 3`; the output is `halfband_decimate(u)` with the same taps. For `Q15` the negation saturates, `-(-32768) = 32767`. `C32` is a tolerance kernel against the `f64` reference, `CQ15` bit-exact.
- Frequency mapping: a real input component at `f` (0 to fs/2) appears in the complex output (rate fs/2) at `f - fs/4`; the mirror at `-f` lands in the stop band and is removed.
- The state keeps `n mod 4` (`n_mod_4()`, `countdown() = n mod 4 & 1`) across calls whatever their sizes and restarts at 0 at `reset`. Every output has an even `n`, so the even-offset taps see only real parts and the centre tap only an imaginary part: the scalar sums the real part over the even taps and the imaginary part over the centre tap alone, equal to the definition on the complex `u` (`C32` bit for bit, the zero components of `u` being exact zeros; `CQ15` exact).

## Decisions

- **K-real_to_complex-1 The pre-add in the SIMD `C32` path.** The symmetric tap pre-add `h[k] (x[m-k] + x[m+k])` is allowed in the tolerance path, as in `halfband_decimate`: it halves the multiplications. The scalar keeps the order of the definition.
- **K-real_to_complex-2 The history holds the shifted samples.** `RealToComplexState` stores `u` (type `T`, `N - 1` of them), not the real inputs: the declared `Hist: AsRef<[T]>` holds complex samples, and the history then equals that of `halfband_decimate` on the shifted stream. One phase counter suffices, as the decimation phase is a function of `n mod 4`.
- **K-real_to_complex-3 The SIMD paths.** The real part is the real halfband core on the shifted even samples, the imaginary part the centre tap alone; the signs of `(-j)^n` are taken on the samples, not folded into the taps, and the history stores `u` as the scalar does.
- **K-real_to_complex-4 `CQ15` keeps the exact sums.** 64-bit sums in the scalar, the rounding of the contract and every tap as designed, so that `CQ15` stays bit-exact; a 32-bit accumulator with a truncating shift would not be.

## Forms tried

- The ring for the narrow `CQ15` sums (CI run 47932780905): slower on the proxy.
