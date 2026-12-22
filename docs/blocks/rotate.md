# `rotate`

## Contract

- The kernel `rotate` with `Nco::new(frequency_hz, fs)`; no storage.

## Decisions

- **B-rotate-1 `frequency_hz` required, strictly inside half the rate.** The description has no default and requires the parameter, while `RotateConfig::default()` has 0 Hz so that struct-update syntax stays usable; `|f| >= fs / 2` and NaN are `OutOfRange` at construction and in `set_param` (unlike `ddc`, which allows `fs / 2`).
