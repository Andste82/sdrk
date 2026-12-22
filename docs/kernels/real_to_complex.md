# `real_to_complex`

The halfband filter, its state API and the evaluation of the sums are those of `halfband_decimate` (`halfband_decimate.md`); this file holds what is its own.

## Contract

- `real_to_complex` shifts by fs/4 and decimates by 2 in one kernel. With `n` counted from construction or `reset`, `u[n] = x[n] (-j)^n`: `(x, 0)`, `(0, -x)`, `(-x, 0)`, `(0, x)` for `n mod 4 = 0, 1, 2, 3`; the output is `halfband_decimate(u)` with the same taps. For `Q15` the negation saturates, `-(-32768) = 32767`. `C32` is a tolerance kernel against the `f64` reference, `CQ15` bit-exact.
- Frequency mapping: a real input component at `f` (0 to fs/2) appears in the complex output (rate fs/2) at `f - fs/4`; the mirror at `-f` lands in the stop band and is removed.
- The state keeps `n mod 4` (`n_mod_4()`, `countdown() = n mod 4 & 1`) across calls whatever their sizes and restarts at 0 at `reset`. Every output has an even `n`, so the even-offset taps see only real parts and the centre tap only an imaginary part: the scalar sums the real part over the even taps and the imaginary part over the centre tap alone, equal to the definition on the complex `u` (`C32` bit for bit, the zero components of `u` being exact zeros; `CQ15` exact).

## Decisions

- **K-real_to_complex-1 The pre-add in the SIMD `C32` path.** The symmetric tap pre-add `h[k] (x[m-k] + x[m+k])` is allowed in the tolerance path of an accelerated backend, as in `halfband_decimate`: it halves the multiplications; the contract floor and the regression guards bound its cost. The scalar keeps the order of the definition.
- **K-real_to_complex-2 The history holds the shifted samples.** `RealToComplexState` stores `u` (type `T`, `N - 1` of them), not the real inputs: the declared `Hist: AsRef<[T]>` holds complex samples, and the history then equals that of `halfband_decimate` on the shifted stream. One phase counter suffices, as the decimation phase is a function of `n mod 4`.
- **K-real_to_complex-3 The golden expected values are exact sums.** The correctly rounded sums of exact products, and the input tones from the scalar cosine of `scalar_math`: `lfilter` and `np.cos` depend on the CPU through BLAS and NumPy's SIMD dispatch.
- **K-real_to_complex-4 The SIMD paths.** The real part is the real halfband core on the shifted even samples, the imaginary part the centre tap alone. The even stream takes the sign of `(-j)^n` on the samples (`-x` where `n mod 4 = 2`, the saturating negation for `Q15`; the signs are not folded into the taps), the centre stream the imaginary parts (`-x` at `n mod 4 = 1`); a history sample is read as its real part at the even stream and its imaginary part at the centre stream, and the history stores `u` as the scalar does. The scalar splits each group window on its own with the sign shifts of its samples (filters of up to 511 taps grouped).
- **K-real_to_complex-5 `CQ15` is information.** No established library does the work of the contract (exact sums with its rounding, every tap as designed), so the `CQ15` entries are compared for information; the maintainer's decision.

## Forms tried

- The ring for the narrow `CQ15` sums (CI run 47932780905): slower on the proxy.
