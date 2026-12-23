# `oscillate`

## Contract

- `Oscillate<T>::oscillate(nco, harmonic, out)` writes `out[n] = exp(j 2 pi (k phase_n) / 2^32)`, `phase_n` the phase of the oscillator before sample `n` and `k = harmonic`, 1 to 8, else `InvalidParameter("harmonic must be 1 to 8")` before a sample is written or the oscillator advances. The oscillator advances by `out.len()` steps; the phase model and `Nco` are those of `rotate`. `k phase_n` wraps modulo `2^32`, so harmonic `k` is phase-locked to harmonic 1.
- `C32`: tolerance against `f64` `exp`. The scalar takes at the phase `p = k phase_n`, with `i = p >> 20`, `C = COS_F32[i]`, `S = COS_F32[(i + 3072) mod 4096]`, `d = (p & 0xF_FFFF) * PHASE_UNIT_F32` (`2 pi / 2^32` rounded to `f32`) and `h = d * 0.5`, the values `cos = C - d (S + C h)`, `sin = S + d (C - S h)` in `f32` without FMA. Harmonic 1 equals the `rotate` scalar of the constant `(1, 0)` bit for bit.
- `CQ15`: bit-exact against the integer table model, `COS_Q15` with the interpolation of the `CQ15` `rotate` at `k phase`.
- The `Reference` computes `exp` in `f64`, rounded once (`C32`), and the table model with the `i64` formula `sat16(a + round_shift((b - a) f15, 15))`, written apart from the scalar's `i32` form (`CQ15`).

## Decisions

- **K-oscillate-1 The scalar carries the scaled phase.** `k phase` is an accumulator of its own with the step `k inc`, one addition per sample instead of a multiplication. The sine of angle 0 is about -1.8e-16 in the table, so `1 c - 0 s` and `1 s + 0 c` do not change a bit of the table value, and harmonic 1 is `rotate` of `(1, 0)`.
- **K-oscillate-2 The `C32` oscillator takes the second-order Taylor step.** Two table reads per sample instead of the four of the linear interpolation, and closer to the exact value; `rotate`, `stereo_encode` and `stereo_encode_rds` take the same oscillator, while `fm_mod`, `stereo_pll`, `costas` and `equalize` keep the linear interpolation of the table.
- **K-oscillate-3 The scalar `C32` reads the table points of a run first.** A run of 16 lanes reads its `C` and `S` into two arrays, then the Taylor step runs in a loop of its own that vectorises (R030); the maintainer accepted the loss at `avx512` and on the proxy (R031).
- **K-oscillate-4 The SIMD `C32` paths, bit-exact with the scalar.** Whole vectors of the Taylor step on phases advanced by one vector add per vector, the rest of the call and the oscillator state by the scalar. On x86 and SIMD128 the entry table `NCO_F32` (`[C, S, S, -C]` per index) gives the interleaved output from in-lane unpacks; NEON loads the words `(C, S)` of `NCO_PAIRS_F32` at indices taken from the two 64-bit halves of the phase vector, without a lane extraction.
- **K-oscillate-5 The SIMD `CQ15` paths.** The integer table model with the packed entry lookup of `rotate`; SIMD128 interpolates by `a + i16x8.q15mulr_sat_s(b - a, f15)`, exact because `|b - a| <= 51` and `f15 < 2^15`, so that the rounding high product is `round_shift((b - a) f15, 15)` and never saturates.
- **K-oscillate-6 The scalar `CQ15` keeps the table lookups in the loop.** With the lookups of a run apart the arithmetic vectorises at `neon` but no longer at `simd128`, and it loses at most levels: a trade beyond R031, rejected by the maintainer.

## Forms tried

- Scalar `CQ15` with the table lookups of a run of 16 lanes first (CI run 50011932517): vectorises at `neon`, but no longer at `simd128`; rejected by the maintainer.
- SIMD `C32` at NEON: the entries of `NCO_F32` from the phases in general registers, and the pairs with two zips and `stp`: slower in `llvm-mca`.
- Scalar `C32` with the linear interpolation of the table: replaced by the Taylor step.
