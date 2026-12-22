# `convert`

## Contract

- `ConvertBlock<T>` (`C32`, `CQ15`) calls the kernel `convert` for an interleaved complex format, `ConvertRealBlock<T>` (`f32`, `Q15`) the kernel `convert_real` for a format with `Layout::Real`; a packing group of a real format counts real samples.

## Decisions

- **B-convert-1 Interleaved formats only, whole packing groups.** Planar and 1-bit formats are `InvalidParameter` at `format`: the half-blocks of a planar format span the whole call, so a stream cut into arbitrary pieces has no defined meaning. The packing group is the smallest count of 1 to 64 samples that `bytes_for_samples` accepts, since `SampleFormat` has no accessor for it.
- **B-convert-2 The real formats are a second block.** `ConvertRealBlock<T>` has the description and the parameter `format` of `convert`; `ConvertBlock` refuses a real format and `ConvertRealBlock` a complex one (`InvalidParameter` at `format`), and the pipeline kind and the automatic conversion of a raw input choose the block by the layout of the format. A separate block keeps the types of `ConvertBlock` unchanged, and a wrong pairing is an error at construction.
