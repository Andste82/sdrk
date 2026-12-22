# `deinterleave`

The contract, the whole-call form, the ties and the scalar copies are those of `interleave` (`interleave.md`).

## Decisions

- **K-deinterleave-1 The SIMD `deinterleave` paths.** AVX2: `C32` in-lane `shufps` and one `vpermpd` per output; `CQ15` sorts each input with `vpshufb` (real parts first in the first vector, imaginary parts first in the second), merges the two with two `vpblendd` and orders the quarters with one `vpermq` per output, four shuffles per 16 samples. AVX-512: one two-source permutation (`vpermt2ps`, `vpermt2w`) per 512-bit output. SSE2 and SSE4.2: `C32` `shufps` 0x88 / 0xDD; `CQ15` at SSE4.2 `pshufb` and `punpck*qdq`, at SSE2 the real parts by `pmaddwd` against `(1, 0)` per pair (exact) and the imaginary parts by `psrad` by 16, each pair of vectors packed by `packssdw`: `pmaddwd` runs on the multiplier pipes, where the unpacks became shifts on the one shift pipe of `znver2`. NEON: `ld2` / `st2`; `C32` in steps of sixteen samples (four `ld2`, `stp` of two `q`) in groups of eight, the scalar copy for calls below 16 samples. SIMD128: the unzips of the token in the unrolled loop; `CQ15` takes the parts from the 32-bit lanes of two vectors of samples, the real parts masked to 16 bits and narrowed unsigned, the imaginary parts shifted arithmetically and narrowed signed, where Cranelift lowered each unzip to two `pshufb` and a `por`.

## Forms tried

- `CQ15` at `sse4.2` with the blend form (`pblendw`): slower on `skylake`.
- `C32` at `neon`: `ldp` with `uzp1` / `uzp2` (three micro-operations on `cortex-a72`), `ld2` with `st1` of two registers, steps of eight samples.
- Scalar `CQ15` with both outputs as one 32-bit read per sample on x86 below AVX2: removed for one portable form (R029); at AVX2 slower. Scalar `CQ15` in groups of eight samples: LLVM scalarised the groups.
- Scalar `C32` in runs of 32 lanes: faster on the proxy, but no vector loop at `neon`.
