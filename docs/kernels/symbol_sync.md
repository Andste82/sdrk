# `symbol_sync`

## Contract

`SymbolSyncState<T>::new(sps, ted, loop_bw, damping, max_deviation, ted_gain)` (`T` is `C32` or `f32`; other sample types give `Unsupported`) recovers the symbol clock of a signal with `sps = fs / symbol_rate` samples per symbol and outputs one interpolated sample per symbol. Parameters: `sps` 2 to 10^6 (not necessarily an integer); `ted` is `Ted::Gardner` or `Ted::MuellerMuller`; `loop_bw` 0.0001 to 0.1 (normalized to the symbol rate); `damping` 0.1 to 4; `max_deviation` 0 to 0.05 (fraction of `sps`); `ted_gain > 0` and finite. Every violation, also NaN, gives `InvalidParameter`.

- The loop constants, in f64 in this order: `theta = loop_bw / (damping + 1 / (4 damping))`, `d = (1 + (2 damping) theta) + theta theta`, `kp = ((((4 damping) theta) / d) / ted_gain) sps`, `ki = (((4 (theta theta)) / d) / ted_gain) sps` (both must be finite, else `InvalidParameter`), the integrator limit `lim = max_deviation sps`; `gains()` returns them (`SymbolSyncGains { kp, ki, max_integ }`), the getters the parameters.
- `reset()` returns to the state after construction; `sps_estimate()` is the current `omega`; `next_strobe()` is the position of the next strobe in input samples, counted from the first sample of the next call's input (`i - 3 + mu`, negative while it lies in the history).
- Timing: `RatioKind::Variable`, the nominal ratio `1 / sps` as the reduced fraction `10^6 / round(sps 10^6)` (4.1 gives 10/41), group delay 1 input sample.

**Positions.** The kernel works on the samples `b` = the 3 history samples followed by the input of the call. A position `t = i + mu` is kept as the integer `i` (an index of `b`) and the f64 fraction `0 <= mu < 1`. After construction and `reset` the history is zero, `i = 4`, `mu = 0` (input sample 1, the first full interpolation window `x[0] .. x[3]`; the zero history is never read), `omega = sps`, `integ = 0`, and the next strobe uses `e = 0`.

**Interpolation** `interp(i, mu)`: cubic Lagrange interpolation in f32 from `x[i-1], x[i], x[i+1], x[i+2]` of `b`, per component without FMA, with `m = mu as f32` and the constants `THIRD = 1/3`, `HALF = 0.5`, `SIXTH = 1/6` as `f32` (each rounded once):

```
c1 = ((-(x[i-1] THIRD) - x[i] HALF) + x[i+1]) - x[i+2] SIXTH
c2 = (x[i-1] HALF - x[i]) + x[i+1] HALF
c3 = ((-(x[i-1] SIXTH) + x[i] HALF) - x[i+1] HALF) + x[i+2] SIXTH
y  = ((c3 m + c2) m + c1) m + x[i]
```

**Per strobe**, while the output has room and `i + 2` is an index of `b`:

1. Gardner, except for the first strobe: the mid sample `m = interp(t - omega/2)`, with the position `v = mu - omega 0.5`, `i_m = i + floor(v)`, `mu_m = v - floor(v)`, computed as soon as `i_m + 2` is an index of `b` (and the output has room), before the strobe itself and possibly in an earlier call than the strobe. Then the on-time sample `y = interp(i, mu)`.
2. The error `e` in f32: Gardner real `(y_prev - y) m`, complex `(y_prev.re - y.re) m.re + (y_prev.im - y.im) m.im`; Mueller–Müller with the decisions `d = sign(y)` per component (`1` above zero, `-1` below, `0` for zero, `-0.0` and NaN), real `d_prev y - d y_prev`, complex `(d_prev.re y.re + d_prev.im y.im) - (d.re y_prev.re + d.im y_prev.im)`. The first strobe after construction or `reset` uses `e = 0`; a non-finite `e` also counts as `e = 0`. Then `y_prev = y`, `d_prev = d`.
3. Output `y`. In f64 with `e` widened: `integ = clamp(flush_denormal_f64(integ + ki e), -lim, lim)`, `omega = sps + integ`, `step = clamp(kp e, -omega 0.25, omega 0.25)`, `v = (mu + omega) + step`, `i = i + floor(v)`, `mu = v - floor(v)`.

**End of a call.** Let `i_p` be the integer part of the next position the loop needs (the mid sample of the next strobe while it is missing, else the strobe). The call consumes `k = min(i_p - 1, input.len())` input samples: the history becomes `b[k .. k+3]` and `k` is subtracted from `i`. When the output has room this is the whole input; when the output is full, the caller passes the unconsumed input again.

## Decisions

- **K-symbol_sync-1 Only `C32` and `f32`.** The digital receivers work on soft values in floating point; a fixed-point timing loop would need its own integer model without a user asking for it.
- **K-symbol_sync-2 A position is an index and a fraction.** With `t` as one f64 that grows during a call and shrinks by the consumed input at its end, `t + omega` rounds differently depending on where the call started, so a chunked run would differ from a whole run in the last bit (R076); an index and a fraction give the same operations on the same values for every chunking.
- **K-symbol_sync-3 `sps` up to 10^6.** The upper bound keeps the integer positions and `omega` far from overflow, and 1 Bd at 1 MHz covers every mode.
- **K-symbol_sync-4 The ratio of the kernel has six decimals.** The kernel knows `sps` only as an f64; the block, which knows both rates, builds the exact ratio from `symbol_rate_hz` in mHz and the sample rate.
- **K-symbol_sync-5 A non-finite error does not move the loop.** Without the rule one NaN would make the integrator, `omega` and every later position NaN, and the loop would never recover; the strobe still outputs its interpolated value.
- **K-symbol_sync-6 The phase step is limited to a quarter symbol.** With a small `ted_gain` or a huge input the unbounded step could move the strobe backwards behind the samples the history holds or skip arbitrarily far; with the limit every mid sample lies at least a quarter symbol after the previous strobe and every strobe after its mid sample. In normal operation the limit is never reached.
- **K-symbol_sync-7 Three history samples and an early mid sample.** The Gardner mid sample can lie up to `omega/2 + 1` samples before the strobe, which for `sps > 4` lies before the history; its position depends only on the state after the previous strobe, so computing it as soon as its window is there gives the exact value without a larger history or caller storage. The consumption rule lets a full output resume without loss, with any output size.
- **K-symbol_sync-8 `sign(0) = sign(NaN) = 0`** in the Mueller–Müller decision, as `numpy.sign` for zero; a NaN decision would only feed a NaN error, which counts as 0 anyway.
- **K-symbol_sync-9 The integrator is flushed** like every feedback state (R077); the flush never acts on a running loop.
- **K-symbol_sync-10 `next_strobe()` is read-only.** The lock test needs the strobe positions against the known symbol positions; a read-only accessor is the only exact way to get them, the state keeps them private.
- **K-symbol_sync-11 The timing error is read in symbols.** The loop constants are scaled by `sps` (the factor last), so `ted_gain` is the detector slope per symbol of timing offset (about 1.08 for Gardner and 1.78 for Mueller–Müller on unit-amplitude BPSK with a raised-cosine response 0.35, so the default 1.0 fits Gardner) and `loop_bw` means the same at every `sps`; the error per sample made the default loop several times too slow.
- **K-symbol_sync-12 The scalar strobe loop.** The scalar shortens the recursion from strobe to strobe without changing a bit: the state lives in locals during a call; the clamps of the integrator and of the step are a branch on `|x| <= c` (the bound of the step tested against `q_min = (sps + (-lim)) * 0.25`, as rounding is monotone and `* 0.25` exact), with the flush in the same test; the two floors are truncations (`v as u64` for the strobe position, `v as i64` minus one when above `v` for the mid sample), the integer part from the same conversion; `floor_f64` is the exact inline form of `libm::floor` for the other cases. The windows are read straight from the input slice; only a window that reaches into the history is put together sample by sample.

## Forms tried

- The Estrin form of the interpolator, and FMA: other bits.
