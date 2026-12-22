# morse_decode

## Contract

- No kernel: the one-pole smoother, the two level trackers, the noise statistics in blocks, the threshold with hysteresis, the merge of short runs and `sdrk_proto::morse::Decoder`, one sample after the other, in Rust. A non-finite sample counts as 0.
- Derived from the unit at the hint speed (`rate * 1.2 / wpm` samples): the smoother 1/8, the trackers 20 and the noise statistics 8 units, the blocks of four smoothing time constants, the levels updated every 1 to 4 samples; `glitch`, the shortest run, a third of the unit at `wpm_max`, at least 2 samples.
- One packet per word: upper case ASCII, up to 256 characters, without the space; `index` the input index of the first key-down sample of the word since construction or `reset`. Timing `Packets` with the nominal rate `rate / (6 * glitch)`.

## Decisions

- **B-morse_decode-1 The speed is a hint, not a limit:** `wpm` and `wpm_max` and a fixed `threshold` (0: adaptive); no sample rate and no `wpm_min` parameter. A unit of fewer than 8 samples at the character speed (`morse_encode`) or at `wpm_max` (`morse_decode`) is `OutOfRange` of that parameter, `rate_unsupported` in a flow. The block knows its rate from its construction, a lower speed limit has no use as the decoder follows what it sees, and 8 samples are the least for which the smoother, the glitch limit and the run lengths still mean something.
- **B-morse_decode-2 The timing rules of ITU-R M.1677-1, no code of GPL decoders:** the dot and dash lengths from the last 16 key-down runs (their 20th and 80th percentile at least 1.8 apart give two clusters split half way, otherwise the previous estimate is followed within 0.6 to 1.6, or the hint decides); a dash from half way between them; the character after a key-up run of 2 dots, the word after 5, the end of the transmission (the speed forgotten) after 140; a character of more than 6 elements is `?`, more than 8 key-down runs are discarded; the counters `unknown`, `overflow` and `uncertain` (a run within 20 % of the split). The start is decoded with the hint until a character has both lengths, so `E`, `T` or `5` at the start can be wrong (a preamble `VVV` settles it); Farnsworth text with a gap between characters of 5 dots or more comes out as one packet per character. The percentiles keep a glitch or one long run out of the estimate and need no division; a held-back start would delay every character by a word.
- **B-morse_decode-3 The detector:** a one-pole smoother; a peak-hold signal level that rises as fast as the smoother and decays towards the noise level; a minimum-hold noise level that rises while the key is up; the threshold in the middle with ±5 % hysteresis and at least the mean plus four standard deviations of the smoothed envelope, learned in `f64` in blocks in which the key stayed up and away from an edge (a block counts only with the next block quiet too); no key down below a signal level of 1e-12 and none in the first block after the start or a reset; the smoother and the levels are flushed (R077). Noise alone gives no key down (the minimum and peak trackers alone see a spread of noise as a signal), the rising edge in front of an element is not taken for noise, and a short burst hardly moves the signal level. So the stream must start with noise or silence of about a unit.
- **B-morse_decode-4 A change of the key state counts after a third of a unit at `wpm_max`** (at least 2 samples) and is otherwise merged into the run it interrupted: a real element or gap is never shorter than a unit at `wpm_max`.
- **B-morse_decode-5 The word in progress is a buffer of the storage** (`storage_bytes` 256), so the block stays within the size of a primitive block.

## Forms tried

- A peak-hold level that rose at once (commit fa5c7ec3): a burst far above the key-down level blinded the decoder for a second.
- Learning the noise without the edge rule (commit fa5c7ec3): the rising edge in front of an element was taken for noise and the signal was lost.
- A glitch limit of 1/(8 `wpm_max`) seconds (commit fa5c7ec3): let the spikes of Gaussian noise in.
