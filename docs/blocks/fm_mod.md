# `fm_mod`

## Decisions

- **B-fm_mod-1 A new deviation keeps the phase.** `0 <= deviation_hz <= fs / 2`. A runtime change builds a new `FmModState` and copies the phase into it, so the phase stays continuous when it changes: the state has no setter for its scale.
