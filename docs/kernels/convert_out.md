# `convert_out`

`convert_out` (`C32`, `CQ15`) and `convert_out_real` (`f32`, `Q15`, the formats of `Layout::Real`), the inverse of `convert` with rounding and saturation.

## Contract

- `ConvertOut<T>::convert_out(&format, input, output) -> Result<usize>` encodes whole samples into the raw bytes of `format` and returns the number of bytes written; bytes beyond it are not touched. Bit-exact.
- Errors, in this order: a layout of the wrong kind (`InvalidParameter`), `Bits1` (`Unsupported`), a sample count that does not fill whole packing groups (`InvalidParameter`), an output shorter than `format.bytes_for_samples(input.len())` bytes (`BufferTooSmall { needed, got }`).
- Storage of the effective value `e`: `Msb` alignment shifts it left by `container_bits - bits`, `Lsb` alignment stores it sign-extended in the container, packed values are truncated to their bits and packed LSB-first (alignment and byte order do not apply); I/Q swap, planar halves and `Endian::Big` as in the format.
- From `C32` and `f32`: `v = x * full_scale + offset` in `f64` (`offset = 127.5` for `U8`, else 0; NaN counts as amplitude 0), rounded to the nearest integer with ties to even and saturated to the range of the format (`0 ..= 2^bits - 1` for `U8`); infinities saturate. For `U8` every multiple of `1 / full_scale` is a tie: 0.0 and 1/128 both give 128. `F32` containers copy the bits of `x`.
- From `CQ15` and `Q15`, integer only, `div_even(a, d)` the quotient rounded with ties to even: `U8` power-of-two `clamp(div_even(q + 255 * 2^(15 - bits), 2^(16 - bits)), 0, 2^bits - 1)`, explicit `n` `div_even(q * n + 255 * 16384, 32768)`; signed power-of-two up to 16 bits `sat_b(div_even(q, 2^(16 - bits)))`, more than 16 bits `q << (bits - 16)`, explicit `n` `sat_b(div_even(q * n, 32768))`; `F32` the exact `q / 32768`. These equal the `f64` formula on `x = q / 32768` for every format.
- Round trips: decoding then encoding the bytes of a non-lossy format (at most 24 bits for `C32`; at most 16 bits and a power-of-two full scale for `CQ15`) reproduces them; encoding then decoding stays within half an LSB inside the range.

## Decisions

- **K-convert_out-1 `Lsb` values sign-extended.** The decoder ignores the bits above `bits`, so sign extension is the canonical form; it matches the independent testkit encoder, and decoding then encoding reproduces the bytes.
- **K-convert_out-2 The `U8` integer rules for every bit count and full scale.** The specification gave only the 8-bit case; a `U8` container may hold fewer bits or an explicit full scale, and the rules invert the decoder.
- **K-convert_out-3 One `f64` path in the `Reference`.** Every intermediate value is exact in `f64`, so the `Reference` uses the `f64` formula with a bit-by-bit writer for both sample types, a form independent of the scalar's integer formulas.
- **K-convert_out-4 Ties to even, NaN as amplitude 0.** Ties to even is what the conversion instructions of every level do, where round half up costs many more instructions; NaN stays amplitude 0 on every level, as the output of a bit-exact kernel must not depend on the level.
- **K-convert_out-5 The `CU8` contract is kept.** NaN gives 128 and every byte is that of the `f64` formula; the maintainer accepts its cost for good.
- **K-convert_out-6 The integer path of the scalar on bare-metal 32-bit Arm and RISC-V.** Where `f64` is emulated, the general encoder computes `rint(x * 2^k)` from the exponent and mantissa of `x` for the formats without offset whose full scale is a power of two up to `2^21`; both paths agree for every `f32`. A switch by hardware class (R029), as no stable `cfg` names the FPU class.
- **K-convert_out-7 The direct loops of the scalar.** The formats with one value per byte or 16-bit word run one branch-free `f32` loop whose bytes equal the `f64` formula for every `f32`, `U8` and `I8` in runs of 16 lanes (`I8` by the maintainer's weighing, R031); from `CQ15` and `Q15` they take direct integer loops, as the general encoder matched the format per value and kept every loop scalar.
- **K-convert_out-8 The SIMD paths.** A path per level for the formats of the direct loops, the real kernels through the same code; the complex formats are recognised by the field test of `convert` (K-convert-10), the well-known real ones by one comparison each before theirs, the rest goes to the scalar. The `unsafe` is limited to the AVX-512 masked load and store.
- **K-convert_out-9 The SIMD `U8` form.** Each level converts `x * 128 - C` with `C = 0.5 - 2^-25` and bounds the byte by -1 where `x < -2^-54` and by 127 elsewhere, which equals the `f64` formula for every `f32`. AVX-512 puts the four masks of 64 floats side by side in an `asm!` block: written in Rust, LLVM moved the masks through general registers and the stack.

## Forms tried

- `U8` and `I8` bytes of the scalar in a form per target (compare-selects on x86, SSE4.1 bound without NaN test): removed for one portable form (R029).
- The integer path as the one form of the scalar (CI run 47951802204): much slower on every level and on the proxy.
- The SIMD `U8` sum in `f64` lanes, and `floor(v + 0.5)` with a tie repair: replaced by the rounding with ties to even in `f32`.
- SSE2 and SSE4.2 with the NaN mask and cap of the AVX2 form: two register copies more per vector in the two-operand encoding.
- Other forms of `CU8`, `CS8` and `CS16` at `avx2`: every variant slower or equal on `alderlake`.
