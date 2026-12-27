# halfband_decimate

`halfband_decimate` (`C32`, `CQ15`) and `halfband_decimate_real` (`f32`, `Q15`).

## Contract

- A halfband filter has `N = 4 k + 3` taps, the centre `h[m]` (`m = (N - 1) / 2`, odd) and every tap at an even offset from the centre exactly zero: `h[m ± 2 i] = 0` for `i >= 1` (a tap of `-0.0` counts as zero). `new` rejects any other filter with `InvalidParameter`.
- The kernel is `fir_decimate` with factor 2 and the same taps. The scalar evaluates only the non-zero taps: the even taps ascending in the tap index, then the centre tap, one accumulator per output, no FMA. The omitted terms are exact zeros: `CQ15` and `Q15` equal `fir_decimate` by 2 bit for bit, `C32` and `f32` have the bits of this sum for finite inputs, not those of `fir_decimate`, whose `C32` scalar adds four interleaved sums (K-fir_decimate-9).

## Decisions

- **K-halfband_decimate-1 The SIMD float paths pre-add symmetric taps.** The `C32` and `f32` SIMD paths compute `h[k] (x[m - k] + x[m + k])`: it halves the multiplications, and the contract and the regression guards bound its accuracy cost; the pre-add overflows to infinity above about `1.7e38` where the scalar's sum does not. The scalar keeps the order of the contract; in integers the pre-add is exact and allowed anyway.
- **K-halfband_decimate-2 Filters the SIMD paths do not take run the scalar.** A filter longer than 1023 taps, `f32` taps that are not exactly symmetric (a NaN tap counts as asymmetric) and a `Q15` or `CQ15` filter whose absolute tap sum exceeds 65535 raw run the scalar, with nothing of the state touched: the scratch on the stack is sized for `m <= 511`, the pre-add needs the symmetry, which `new` does not demand, and `32768 * 65535 + 2^14 < 2^31` is the largest tap sum for which every `i32` partial sum stays in range for any input.
- **K-halfband_decimate-3 The `Q15` SIMD core is a generic `i32` loop.** Groups of 16 outputs in `i32` that the compiler vectorizes at every level, without the pre-add and without level-specific paths: the results are plain `i32` sums (`vpmaddwd` appears at `avx2` by itself), and a pre-added pair needs 17 bits.
- **K-halfband_decimate-4 The centre tap enters the sum last.** In the scalar float sums the centre tap follows the even taps: the large term should not be in the middle of the chain; with the centre between the even indices `m - 1` and `m + 1` the scalar failed the accuracy rule (R026).
- **K-halfband_decimate-5 No hand-written `Q15` path.** The generic loop of K-halfband_decimate-3 is bound by the throughput of the ports at `avx2`, so there is nothing left for a `pmaddwd` or `smlal` path to win there.
- **K-halfband_decimate-6 The float golden values are exact sums.** The expected values are the correctly rounded sums of exact products, not `scipy.signal.lfilter`, whose BLAS summation order depends on the CPU: the products of two `f32` values are exact in `f64`, so the exact sum is the optimum and the same everywhere.
- **K-halfband_decimate-7 The scalar splits the window once per run.** The decimators split the window of a run of up to eight groups of eight outputs once into the samples at the even offsets and the centre samples, so each input sample is copied once per run, not once per group. The buffer of the even samples holds 319 samples, the 255 of the longest grouped filter and eight groups of eight; filters of up to 511 taps are grouped, longer ones computed one output at a time with the same bits.
- **K-halfband_decimate-8 The SIMD paths gather the two parities.** A filter of `N = 2 m + 1` taps has its even-index taps on one parity of the virtual stream `history ++ input` (the even stream) and the centre tap on the other: blocks of 64 outputs gather both streams into planar scratch arrays on the stack (which also covers the history without a second code path) and compute lanes of consecutive outputs in the transposed form, without horizontal sums.

## Forms tried

- The `Q15` scalar with the narrow sums straight from the window, CI run 48087456982: faster on the proxy, but the vector code got slower at `avx2`, `sse4.2` and `simd128`.
- The ring of samples for the narrow `Q15` and `CQ15` sums of `halfband_decimate_real`, CI run 47932780905: the proxy got slower; reverted.
