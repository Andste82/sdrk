# `convert`

`convert` (`C32`, `CQ15`) and `convert_real` (`f32`, `Q15`, the formats of `Layout::Real`).

## Contract

- `Convert<T>::convert(&format, input_bytes, output) -> Result<usize>` decodes whole samples and returns their number. The effective integer value `e` of each component follows the format (byte order, alignment, sign extension, packing, I/Q swap, planar halves). A longer output is allowed; only the decoded prefix is written. Bit-exact.
- Errors, in this order: a layout that does not match the trait (`InvalidParameter`), `Bits1` (`Unsupported`), a trailing partial sample or packing group (`InvalidParameter("partial sample")`), an output shorter than `format.samples_in_bytes(input.len())` (`BufferTooSmall`).
- To `f32` and `C32`: `(e - offset) / full_scale` in `f32`, `offset = 127.5` for `U8`, else 0. For at most 24 effective bits and an explicit full scale up to `2^24` every operation is exact or a single correctly rounded division; beyond that the value is computed in `f64` and rounded once. `F32` containers are copied (byte-swapped when big-endian); NaN, infinities and `-0.0` pass unchanged.
- To `Q15` and `CQ15`: `U8` `q = (2u - 255) << (15 - bits)`; signed with a power-of-two full scale and at most 16 bits `q = e << (16 - bits)`, more than 16 bits `sat16(round_shift(e, bits - 16))`; an explicit full scale `n` `sat16(floor((e * 65536 + n) / (2n)))`, round half up of `e * 32768 / n` (`U8`: `2u - 255` for `2e` and 32768 for 65536); `F32` `q15_from_f32` (NaN gives 0, infinities saturate).
- `view_cq15` and `view_c32` return a zero-copy view where the bytes already have the layout of the internal type (little-endian, interleaved, no I/Q swap, power-of-two full scale for `CS16`) and are aligned and whole; it equals what `convert` writes, and empty input gives an empty view.

## Decisions

- **K-convert-1 `U8` to `Q15` for every bit count and full scale.** The round-half-up readings of `(u - 127.5) / full_scale * 32768` of the contract: the specification named only the 8-bit power-of-two case.
- **K-convert-2 Packed containers ignore `align` and `endian`.** They are LSB-first bit streams by definition, as the testkit encoder reads them; `Msb` alignment applies to `U8`, `I8`, `I16` and `I32`.
- **K-convert-3 One shared argument check.** `kernels::convert::plan` checks in the order of the contract for the scalar and the `Reference`, so that their error rules cannot differ.
- **K-convert-4 The general decoder maps an `i32`.** Every component is decoded into an `i32` and mapped by the `f32` path where a division of exact operands is exact or correctly rounded, by the `f64` path with one final rounding otherwise; both give the same bits wherever both are valid.
- **K-convert-5 The direct loops of the scalar.** The formats with one value per byte or 16-bit word (all bits valid, power-of-two full scale, interleaved without I/Q swap or real) run one loop with the bits of the general decoder, `U8` to `f32` as `u * 2^-7 - 255/256`; the loops to `f32` take runs of pairs (`block::map_pairs`), for the signed formats the maintainer's weighing of a small loss on `cortex-a72` against a large gain on `cortex-a76` (R031).
- **K-convert-6 The SIMD paths to `C32` and `f32`.** A path per level over whole vectors, written out so that the run-time-dispatched kernels unroll like the static ones, each with exact operations only, so that it gives the bits of the scalar. On NEON `U8` and `I16` store 16 outputs with one `st1` of four registers, cheaper than pairs of `stp` on both cores.
- **K-convert-7 The SIMD paths to `CQ15` and of `convert_real`.** `convert_real` to `f32` sends the whole call to the values path of `convert` through a dispatched function of its own, so that each of the two has one caller and is inlined; to `Q15` the values go in pairs through `convert` of the complex format. The well-known formats are recognised by one comparison each, the others run the scalar; the `unsafe` is limited to the AVX-512 masked loads and stores and the NEON `st1` of four registers.
- **K-convert-8 `I8` to `C32` at `avx512` mixes the 512-bit and the 256-bit widening.** Each unit of 32 bytes widens the first 16 in one 512-bit vector and the other 16 in two 256-bit ones (`vpmovsxbd` of eight bytes each, the load folded in), so that the sign extensions share the vector pipes of both core models: in 512-bit vectors only the loop is bound by the sign extensions on the floating-point pipes of `znver4`, slower than the scalar there. The same conversion and product of every value, so the same bits.

## Forms tried

- Scalar `U8` to `f32` as `(2u - 255) * 2^-8`: faster on the proxy in the plain loop, slower in blocks and at `avx2`; both forms give the same bits.
- Scalar signed loops to `f32` in runs of single values: slower on `cortex-a76` than the runs of pairs.
- NEON `U8` to `C32`: the zips of the SSE2 unpacks, `shll` and `uaddw` stored by two `stp`, the scalar's own form, `ucvtf #7` with `fsub`, one-register `tbl` with `orr` and `tbx`, the two-register `tbl` (five micro-operations on `cortex-a72`).
- `I8` to `C32` at `avx512` in 512-bit vectors only: slower than the scalar on `znver4` (K-convert-8).
- `convert_real` to `f32` with one dispatched function for both callers, out of line or forced inline into both: slower.
