# `iq_offset`

## Contract

- No kernel: a ring of `samples_per_symbol / 2` `f32` in the storage delays one part; a call takes `min(input, output)` samples, and `process_in_place(data)` does the same on one buffer, which `psk_mod` uses on its own output.

## Decisions

- **B-iq_offset-1 `c32` only, one exchange per sample.** The kind takes `c32` only (`type_mismatch` otherwise) and costs 1 per input sample, one exchange with the ring per sample, as `delay`.
- **B-iq_offset-2 `samples_per_symbol`, not the delay.** The parameter is `samples_per_symbol`, even, from 2 to 1024 (`IQ_OFFSET_MAX_SPS`); an odd value is `InvalidParameter` (`invalid_value` in the pipeline), and `IqOffsetConfig::delay()` is `samples_per_symbol / 2`. `psk_mod` hands its own parameter on unchanged, and the even rule is the definition of OQPSK that `psk_mod` already requires for `offset`.
