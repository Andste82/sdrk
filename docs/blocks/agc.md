# `agc`

## Contract

- The kernel `agc` with `ref = 10^(reference_db / 20)` as the reference amplitude; the time constants (s) and the gain limits (dB) go to `AgcState` unchanged.

## Decisions

- **B-agc-1 Only `initial_gain_db` is a build parameter.** A runtime change is validated only by `AgcState::set_params`, not against the initial gain: a runtime `min_gain_db` above the initial gain is valid, and `reset` clamps the initial gain to the range in force.
