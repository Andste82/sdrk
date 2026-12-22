# `dc_block`

## Decisions

- **B-dc_block-1 The cutoff strictly inside `(0, fs / 2)`.** At or above the Nyquist frequency the pole `r` has no meaning. The pole is computed in `f64` and rounded once to the sample type (Q15 for `CQ15` and `Q15`).
- **B-dc_block-2 One kind for real and complex samples.** `DcBlockRealBlock` shares the description of `DcBlockBlock`; the pipeline kind chooses the block by the input type, as `biquad` does. Both take the pole from one private function `dc_pole`, so the two variants stay equal; `am_demod` keeps its own copy of the formula.
