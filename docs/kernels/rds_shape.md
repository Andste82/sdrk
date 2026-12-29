# rds_shape

## Contract

- Bit-exact.
- The pulse of one bit is `p(t) = h(t + Tb/4) - h(t - Tb/4)` with `h(x) = 8 cos(4 pi x) / (pi (1 - 64 x^2))`, `h(+-1/8) = 2`, `x = t / Tb`. `rds_pulse_table` fills 1025 `f32` values: `p` at `x = -2 + i / 256` for `i = 0 .. 1024`, computed in `f64` with the cosine at the exactly reduced argument `2 pi (2 n mod 256) / 256`, divided by the largest magnitude on that grid and rounded once to `f32`.
- `RdsShapeState::new(table, rate)` takes the table as caller storage and a rate of at least 4750 Hz, else `InvalidParameter`.
- `RdsShape::rds_shape(state, bits, output)` per sample `n`: `x = (n 1187.5) / fs` in `f64`, `k0 = floor(x) - 1`; before the sample `bits()` is called for every bit up to `k0 + 3` not fetched yet (bits 0, 1 and 2 before sample 0; bits below 0 are 0); for `j = 0 .. 3`: `u = ((x - (k0 + j)) + 2) 256` in `f64`, `i = min(floor(u), 1023)`, `fr = (u - i) as f32`, `v = t[i] + (t[i + 1] - t[i]) fr`; `out = (((0 + a0 v0) + a1 v1) + a2 v2) + a3 v3` in `f32` without FMA, `a = f32::from(bits())`.

## Decisions

- **K-rds_shape-1 The table comes from the closed form of `h`**, not from an inverse FFT of 8192 points: a heap-free `new` cannot hold that scratch, and the closed form is what the reference modulator uses. 1025 entries, so that the last interval interpolates to the pulse and not to 0; normalised to the peak on the grid, which both sides compute exactly.
- **K-rds_shape-2 The position takes one multiplication and one division in `f64`**, so Python and Rust do the same IEEE operations; `min(floor(u), 1023)` guards a rounding of `x - k0` up to 2.0.
- **K-rds_shape-3 `RdsShape` has no sample-type parameter**; the facade delegates it by hand.
- **K-rds_shape-4 The single pulse keeps peak 1:** overlapping pulses take the baseband a little above 1 at the worst bit pattern; neither the baseband is scaled nor the default RDS level lowered, which would leave the specified normalisation or the usual injection.
- **K-rds_shape-5 256 points per bit with linear interpolation** (4 KiB): a tenfold tighter match of `rds_encode` with the reference modulator would need 1024 points per bit, 16 KiB per encoder, a real cost on the embedded targets (Forms tried).
- **K-rds_shape-6 SIMD path at every level, bit-exact with the scalar:** the positions of a vector in `f64` lanes (`n` from its two 32-bit halves, exact), `floor` (at plain SSE2 by `2^52`); for `4 <= x < 2^52` every step after `floor(x)` is exact, so the four offsets share one fraction and their indices differ by 256; the window is constant over a vector unless its last sample reaches the next bit, else it moves sample by sample with the callback as the scalar calls it. At NEON the quotient is the reciprocal `1 / fs` and two fused corrections, the IEEE quotient by Markstein's theorem for rates up to `2^500` (the vector division is slow on `cortex-a72`).
- **K-rds_shape-7 The scalar has no vectorised form within the interface:** the bits come from a `dyn FnMut` callback inside the sample loop.

## Forms tried

- 1024 points per bit: a tenfold tighter match of `rds_encode` with the reference modulator, but 16 KiB per encoder, a real cost on the embedded targets (K-rds_shape-5).
- SIMD at `neon` with the vector division: slow on `cortex-a72`, where a division of two `f64` takes 64 cycles; replaced by the reciprocal with two fused corrections (K-rds_shape-6).
