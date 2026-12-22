# `convert_out`

## Contract

- `ConvertOutBlock<T>` (`C32`, `CQ15`) calls the kernel `convert_out`, `ConvertOutRealBlock<T>` (`f32`, `Q15`) the kernel `convert_out_real` for a format with `Layout::Real` (for example `rs16` for PCM audio).

## Decisions

- **B-convert_out-1 Interleaved formats only, whole packing groups.** The formats and packing groups of B-convert-1, mirrored: `ConvertOutBlock` accepts only interleaved complex formats.
- **B-convert_out-2 The real raw output is a second block.** `ConvertOutBlock` refuses a real format and `ConvertOutRealBlock` a complex one; the kind and the automatic `convert_out` node of a stream output choose the block by the layout of the format. A real format on a complex stream or a complex format on a real stream is `invalid_value` at `outputs.<name>.format`.
- **B-convert_out-3 One kind for real and complex samples.** The kind `convert_out` serves both and the format picks the block, since blocks abstract the data type away (R119, R121); there is no kind `convert_out_real` (the maintainer's decision).
