# pulse_key

## Contract

- Input `Clocked<f32, Packets>`: port `a` the clock (any `f32` stream at the output rate, values ignored; the audio input in a transmitter flow), port `b` the trains; output `f32` at the clock rate, delay 0. No kernel: per clock sample one compare of the cumulative edge and one store; per train the join of its packets and one `u128` rounding per edge.
- The widths are converted from the rate of the train header to the clock rate by the cumulative edges `round_half_up(T clock / rate)`, so the length of a train is exact and nothing drifts; a pulse under half a clock sample collapses to 0 samples.
- A queue of `PULSE_KEY_QUEUE` trains (the one being sent included) of up to `PULSE_KEY_PAIRS` pairs. Packets are taken at the start of every call (`consumed_packets` is the slice length). The readings are `ignored_packets`, `dropped_trains`, `trains_sent`, `queued_trains` and `active`.

## Decisions

- **B-pulse_key-1 A bipolar envelope:** mode `ook` gives +1.0 while the carrier is on and -1.0 while it is off, also before the first and after the last train, because `ook_mod` keys at a value above 0 and the resampler behind it rings at a step from 0. After each train the carrier stays off for `guard_us`, so two trains are never one pulse. A train is played when it is complete, from the first sample of the call that first sees all its packets, so its start depends on the chunking of the clock and its shape does not. A train that finds the queue full, or one cut by the packets of another train, is dropped and counted in `dropped_trains`.
- **B-pulse_key-2 `pulse_key` is a clocked node** behind `sensor_encode` (B-sensor_encode-2): port `b` reads the packets of that node; the clock at port `a` paces the output.
- **B-pulse_key-3 A train of the other modulation is ignored and counted** in `ignored_packets`, not refused at the build: a silent counted drop is the honest result for a train the mode cannot key, and the other devices of the same flow keep working.
- **B-pulse_key-4 A train of more than `PULSE_KEY_PAIRS` pairs is dropped whole** and counted in `dropped_trains`, never sent shortened: a shortened train is a corrupt message on the air, and the trains of `band_pulse_detect` can exceed the slot.
- **B-pulse_key-5 Mode `fsk` keys the FSK trains:** +1.0 on a pulse (the upper frequency), -1.0 on a gap and 0.0 outside a train and in the guard, with the same cumulative edges, so the square of the output is the gate of the burst (1 inside a train, 0 outside). The FSK chain is `pulse_key` -> `fsk_mod`, and the same output through `mul` with itself -> `ook_mod` (the same samples per symbol, level 1) -> `mul` with the FSK signal: without the gate the modulator keeps a carrier between the bursts, a second `pulse_key` as the gate could start its train in another call than the key, and both paths have the same group delay.
