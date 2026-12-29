# `squelch`

## Contract

- `C32` and `CQ15`: bit-exact, `Reference` runs the arithmetic below step by step (R111): the gate decision is discrete, so an `f64` reference could switch the gate one sample earlier or later.

`SquelchState<T>::new(threshold_db, hysteresis_db, tau_s, rate)` creates a power gate for `C32` or `CQ15`. `threshold_db` is the open level in dBFS (`-150` to `0`; a complex sample with `|x|^2 = 1` is 0 dBFS), `hysteresis_db >= 0` lowers the close level to `threshold_db - hysteresis_db`, `tau_s > 0` is the time constant of the power average. `alpha = 1 - exp(-1 / (fs * tau_s))` is computed in f64 and must lie in `(0, 0.5]`; every violation (also NaN and infinity) gives `InvalidParameter`. The state starts closed with `p = 0`; `reset()` returns to that; `set_thresholds(threshold_db, hysteresis_db)` validates like `new`, changes only the two levels (nothing on error) and applies from the next sample, `p` and the gate are kept; `is_open()` and `average_power()` (linear, full scale 1.0) read the state. Timing: ratio `1/1`, group delay 0.

Per sample, in this order: update the average power, update the gate (open when `p >= P_open`, closed when `p < P_close`, otherwise unchanged), then write `x` when the gate is open and zero when it is closed. The gate is evaluated before the sample is written, so the first sample that lifts `p` to `P_open` is already passed.

- `C32`: `alpha` as `f32`; `P_open = 10^(threshold/10)` and `P_close = 10^((threshold - hysteresis)/10)` in f64, cast to `f32`; `q = re*re + im*im`; `p = flush_denormal(p + alpha * (q - p))`, all f32 operations one at a time without FMA. A non-finite `q` (NaN or infinity in the input, or an overflowing product) leaves `p` and the gate unchanged; the sample itself is passed or zeroed by the current gate state, so NaN and infinity reach the output of an open gate unchanged. Closed output is `(+0.0, +0.0)`.
- `CQ15`: `alpha_q31 = floor(alpha * 2^31 + 0.5)` as `i64` (Q31); the levels are `floor(10^(db/10) * 2^61 + 0.5)` as `i64` (Q61); `q = re^2 + im^2` of the raw values (Q30, at most `2^31`); the average `p` is Q61 and `p = p + alpha_q31 * (q - round_shift(p, 31))` in `i64`. The step is not rounded, so the average follows powers down to the input resolution and keeps long time constants exact (the product is at most `2^61`, `p` at most `2^62`). A decaying average stops below `2^-31` (-93.3 dBFS), one step before zero, so the close level must be at least -90 dB (`CQ15_MIN_CLOSE_DB`, the power of one input LSB), and `alpha_q31` must not round to zero (`fs * tau_s` below about `4 * 10^9` samples); otherwise `new` and `set_thresholds` give `InvalidParameter`.

## Decisions

- **K-squelch-1 The `C32` model is a float32 recurrence.** The average is a recursion on its own rounded value, so an f64 model drifts from it; the golden vectors are exact.
- **K-squelch-2 The scalar runs one loop per gate state.** The `C32` chain is `q - p`, the product with `alpha` and the sum, fixed by the contract; the flush and the gate would add a compare and a select to it. The open loop copies the input, the closed loop writes zeros, and each leaves through a predicted branch at the first sample that may change the gate, needs the flush or has a non-finite power; that sample is finished by the rule of the contract. The open loop leaves below a hoisted `max(close level, 1e-30)`, because a large hysteresis below a low threshold may put the close level below `1e-30` or at zero. `CQ15` carries `u = p + 2^30`, so `round_shift(p, 31)` is the plain shift `u >> 31`, and the update `(l + alpha q) + (2^31 - alpha) h` keeps `alpha q` off the chain; every term stays below `2^63`.

## Forms tried

- `CQ15` with the average in Q30, a `Q15` coefficient and every step rounded: a dead band. With 10 ms at 48 kHz the average could not follow powers below about -66 dBFS, so a low close level never closed the gate; the time constant was 18 % short at `fs tau` = 20 000 and frozen above about 65 500, and a threshold below -93 dB opened the gate on silence. The contract keeps the average in Q61.
