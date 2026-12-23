# afc

## Contract

- Per piece of `AFC_PIECE` (256) samples, counted from construction or `reset`: `rotate` shifts the piece by `-f_est` (the output, phase continuous); `quad_demod` of the rotated piece with the gain `fs / (2 pi)` gives the residual frequency in Hz, summed in `f64`; at the end of the piece `f_est = clamp(f_est + k r, -max_offset_hz, +max_offset_hz)` with the mean `r` of the piece and `k = 1 - exp(-256 / (fs time_constant_s))` (`AfcConfig::gain`).
- `hold`, its only runtime parameter, keeps `f_est` as it is. The readings 0 and 1 are `offset_hz` (`f_est`) and `offset_ppm` (`f_est / carrier_hz 1e6`, NaN while `carrier_hz` is 0).
- The estimate is the mean instantaneous frequency: it serves FSK with balanced (whitened) data, FM and AM, not SSB (whose mean frequency is the voice) nor long runs of one FSK symbol. The data moves the estimate, so `hold` is set while a packet is received.
- In a flow a `max_offset_hz` at or above half the sample rate is `rate_unsupported`. Storage: one piece of `f32`.

## Decisions

- **B-afc-1 The update points do not depend on the calls.** A call that ends inside a piece runs both kernels on the part it has and keeps the partial `f64` sum (R076); a piece whose mean is NaN or infinite leaves `f_est` unchanged, as `hold` does, so NaN input does not stop the loop and only the NaN samples give NaN output; `reset` sets `f_est` and the oscillator phase to 0.
