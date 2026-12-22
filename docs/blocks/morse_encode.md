# morse_encode

## Contract

- No kernel. The units of `sdrk_proto::morse::Encoder` are expanded to the sample rate: with `samples_per_unit = rate * 1.2 / char_wpm`, unit `k` ends at the sample `round((k + 1) * samples_per_unit)`. An edge between two units of different key state is a raised cosine of `min(round(rise_ms * rate / 1000), floor(samples_per_unit / 2))` samples (one `cosf` per sample of an edge); the output is 1.0 key down and 0.0 key up.
- Timing `Source`: the output rate is the `rate_hz` of the packet input, and a call without packets outputs key up.

## Decisions

- **B-morse_encode-1 The block outputs the key envelope at the sample rate with raised-cosine edges**, not one value per unit for `ook_mod`: `ook_mod` maps a soft bit above 0 to the full level, so the edges would be lost, and a unit of hundreds of samples is beyond what its `samples_per_symbol` is for. One rounding of every unit boundary keeps the speed exact at any rate.
- **B-morse_encode-2 Every packet ends with one word gap of key up** (7 units at the character speed) and is consumed after it; the next packet starts without a gap in front (`Encoder::settle`). A call that ends inside a packet is continued by the next call, which must start with the same packet; an empty call drops it. So the output does not depend on how the pipeline cuts packets into calls, and a decoder gets the gap after the last word.
