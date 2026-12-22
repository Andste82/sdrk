# stereo_encode

`stereo_encode` and `stereo_encode_rds`.

## Contract

- Both kernels: bit-exact.
- `StereoEncodeState::new(pilot_hz, main, pilot, rate)` needs `pilot_hz` in `[18000, 20000]`, `main` in `[0, 1]`, `pilot` in `[0, 0.2]` and a rate of at least 120 kHz, else `InvalidParameter` (NaN included).
- Per sample in `f32` without FMA, with `phi` the pilot phase before the sample: `s1 = sin(phi)` and `s2 = sin(2 phi)` from the `C32` oscillator of `oscillate`, `S + d (C - S h)` from the table point below the phase with `C = COS_F32[p >> 20]`, `S = COS_F32[((p >> 20) + 3072) mod 4096]`; `m = (L + R) 0.5`, `d = (L - R) 0.5`; `mpx = (main m + (main d) s2) + pilot s1`; then `phi += inc` (wrapping). It equals the composition of `oscillate`, `mul_real` and `add_real` bit for bit.
- `stereo_encode_rds` adds `out = mpx + (rds b) s3`, `s3` the sine at `phi.wrapping_mul(3)`, with the RDS level `rds` in `[0, 0.2]`.

## Decisions

- **K-stereo_encode-1 The pilot increment is that of `Nco::new(pilot_hz, rate)`** (round half to even of `frac(f / fs) 2^32`), not the `floor(f / fs 2^32 + 0.5)` of `stereo_pll`: the same `Nco` makes the kernel equal the composition bit for bit; both roundings differ only at an exact tie.
- **K-stereo_encode-2 Products first, then the sums from left to right; no input rule for non-finite samples:** a NaN or infinity reaches the output of its own sample only, because the kernel has no feedback, and replacing it would hide a fault that `fm_mod` handles already.
- **K-stereo_encode-3 `stereo_encode_rds` has its own state and trait:** `StereoEncodeRdsState` (the encoder state plus `rds`, NaN rejected, `set_rds` from the next sample) and `StereoEncodeRds::stereo_encode_rds(state, input, rds, output)` with equal lengths; the product `rds b` first, the sum last; `main + pilot + rds <= 1` is not enforced. The API of `stereo_encode` stays unchanged.
- **K-stereo_encode-4 Both encoders take their sines from the oscillator of `oscillate` `C32`**, the second-order Taylor step from the table point below the phase (two table reads per sine), so the composition stays bit for bit.
- **K-stereo_encode-5 SIMD paths at every level, bit-exact with the scalar:** the phase of lane `k` is the phase of the call plus `k` times the increment, and each lane takes the scalar's steps. At four lanes with the feature `nco-tables` the pair `(C, S)` is one 64-bit read of `NCO_PAIRS_F32` at `q >> 20`, the index computed from the phase of the lane as a scalar, the phases of the double angle as a sequence of their own. The extra 32 KiB table is accepted by the maintainer: `llvm-mca` assumes every load hits the first-level cache, so the measurement does not see its cache pressure; each block reads only the entries of its phase range.
- **K-stereo_encode-6 Eight lanes (`avx2`) read the pair table too:** the reads of single values built every vector with inserts on the shuffle port. AVX-512 and `simd128` read every value on its own.
- **K-stereo_encode-7 The scalar stays with SLP trees at `neon`:** LLVM's cost model rejects the loop (a pair of the sine table per lane); the form with the lookups first was rejected by the maintainer.
- **K-stereo_encode-8 `StereoEncode` and `StereoEncodeRds` have no sample-type parameter**; the facade delegates them by hand.

## Forms tried

- Scalar, the table lookups of a run first, both encoders (CI run 50011932517): vectorises at `neon`, slower at several levels; rejected by the maintainer.
