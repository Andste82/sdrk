# `fm_stereo_mod`

## Contract

- The kernel `stereo_encode` with `StereoEncodeState::new(pilot_hz, main as f32, pilot as f32, fs)`; `pilot` at run time calls `set_pilot` from the next sample. The input rate is at least 120 kHz (the difference band reaches 53 kHz), else `OutOfRange`.
- Chain: the up-sampling `resample`, `preemph_limit` (stereo), `fm_stereo_mod`, which turns the stereo audio into the real multiplex for `fm_mod` with `deviation_hz` 75000 (the multiplex at full scale is the full deviation).
