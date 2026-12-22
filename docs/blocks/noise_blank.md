# `noise_blank`

## Contract

- The kernel `noise_blank` with `NoiseBlankState::new(threshold_db, tau_s, hold_s, history, fs)`. The history is `D = floor(lookahead_s fs + 0.5)` elements of `T` from the storage, and `D` is the delay of the block.

## Decisions

- **B-noise_blank-1 The lookahead rounded as the hold.** `D` is rounded as the kernel rounds the hold; the range of `lookahead_s` ends at 0.001 s, so `D` never exceeds the kernel's limit. `validate` checks the ranges and builds a kernel state with an empty history for the rate checks; `blanked()` and `lookahead()` are public.
- **B-noise_blank-2 The defaults blank as little as possible.** `lookahead_s` 0.00001 and `hold_s` 0 (the values of the flow `hf_am_receiver`), not the longer ones of the specification, which missed the required gain of the end-to-end test: every blanked sample is a hole in the carrier that the channel filter turns into a dip of the audio. The workload of the count entries keeps the specification's values.
