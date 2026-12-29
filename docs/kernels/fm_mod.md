# fm_mod

## Contract

- `FmModState::new(deviation_hz, rate)` holds the 32-bit phase (units of `2 pi / 2^32`) and `k = deviation_hz / rate 2^32`.
- Per sample `phase += (floor(x k + 0.5) as i64) as u32` in `f64`, the input converted first (`Q15` as `q / 32768`), then `e^{j 2 pi phase / 2^32}` from the cosine tables with the linear interpolation of `rotate`, without a final product: `C32` the table pair `(c, s)`, `CQ15` the interpolated `Q15` table value, amplitude `1 - 2^-15`.
- `C32` and `CQ15`: tolerance against the `f64` golden; the SIMD is bit-exact with the scalar.

## Decisions

- **K-fm_mod-1 A deviation that is NaN, infinite or negative is `InvalidParameter`.** A negative deviation would silently invert the modulation; non-finite values have no meaning.
- **K-fm_mod-2 The `CQ15` output is the table value itself.** A product with the unit vector 32767 would give `(1 - 2^-15)^2`, 32766 at angle 0.
- **K-fm_mod-3 The phase step uses the saturating casts:** NaN gives a step of 0, infinities saturate in the `i64` conversion, so every input is deterministic and panic-free; the reference uses the same integer model.
- **K-fm_mod-4 SIMD keeps the scalar's arithmetic.** The steps in `f64` lanes, converted to the wrapped `u32` by the magic number `1.5 2^52`, a wrapping prefix sum, then the scalar's table lookups and interpolation in its order of `f32` operations without FMA; a `C32` block of 16 vectors whose `|x k|` may exceed 2^50 (or that holds NaN) is redone by the scalar, which runs the next 256 samples before the vector path resumes; a `CQ15` deviation with `k` above 2^50 runs the whole call on the scalar. With the feature `nco-tables`, level paths on every level, whose lookups read entry tables built from the cosine tables: `f32` `[cos, sin, dcos·2^-20, dsin·2^-20]`, `Q15` `[c, s, dc, ds]`; without it only `simd128` keeps a `C32` level path and the other levels run the generic code. The phase accumulation must stay exact.
- **K-fm_mod-5 The scalar works in runs of 64 samples:** first the steps, then the running phases, then the oscillator values, so the phase sum is the only chain from sample to sample; for `|x k + 0.5| < 2^51` the floor comes from the magic number (round to nearest, minus one where that rounded up), the same bits. AVX2 runs a block of 16 vectors in two passes: the phases into a stack buffer, then the lookups with the table offsets read by scalar loads instead of lane extractions.
- **K-fm_mod-6 The steps of a run are branch-free with an in-range flag** (the compiler vectorises them); a run with a value outside the range computes its steps again value by value. The `Q15` interpolation is in `i32`, bit-exact.
- **K-fm_mod-7 `fm_mod` gets no further accuracy work** (`C32`, `CQ15`) below the optimum, an exception to R025 decided by the maintainer ([method.md](../method.md#accuracy)).

## Forms tried

- Table values tuned for the linear interpolation: rejected with K-rotate-6.
