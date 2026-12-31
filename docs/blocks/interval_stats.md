# `interval_stats`

## Contract

- **Input.** The pulse trains of `sdrk_proto::pulses` (`burst_detect` with `output` `pulses`, `band_pulse_detect`), as `packets`; a train longer than 30 pairs is several packets, the first ones with `CONTINUED`. The fragments are joined by `packet::Assembler` into a storage of `16 + 8 max_pairs` bytes; a longer train keeps its first `max_pairs` pairs and is flagged `TRUNCATED`. A packet that does not decode as a pulse train is counted in the reading `ignored` and does not touch a train in progress, a joined train of rate 0 too; a train cut by a lost fragment is counted in `dropped`.
- **Sets.** Per train the widths in µs (samples `1e6 / rate_hz` of the train): the pulses and the gaps without the last gap. Each set is sorted (as `u32` samples) and scanned once: a width joins the current class when it is at most `(1 + tolerance)` times the class mean, else it starts a class. A class of fewer than `min_count` widths is unclassed; of the others the 8 largest stay (equal counts: the smaller mean), the rest are unclassed. The classes are numbered `k` by ascending mean; each has its mean `width_us`, its population standard deviation `spread_us` and its `count`.
- **Unit.** Over the kept classes of both sets, `c0` the smallest mean: for `j = 1 … 8` the candidate `T = c0 / j`, `k_i = max(1, round(c_i / T))`, rejected when a `k_i > 32`; `T = sum n_i k_i c_i / sum n_i k_i^2`, the `k_i` once more (again at most 32) and the fit again; accepted when every `|c_i - k_i T| <= unit_tolerance T`. The first accepted `j` gives `unit_us = T`, `rate_hz = 1e6 / T`, `residual = sqrt(sum n_i ((c_i - k_i T) / T)^2 / sum n_i)` and the `units` `k_i`.
- **Coding** over the classes of at least 10 % of their set, `P` pulse and `G` gap classes, the first that holds: `pwm` (`P = 2` and either `G = 1` or `G = 2` with the sums pulse plus gap of at least 90 % of the pairs with a gap in one class of the same scan), `ppm` (`P = 1`, `G >= 2`), `manchester` (a unit accepted and these classes all 1 or 2 units), `constant` (`P = 1`, `G = 1`), `other`.
- **Validity** (an invalid or non-finite figure is `null`). `unit_us`, `rate_hz`, `residual`: a unit accepted and at least 4 classed widths; `coding`: at least 4 pairs; `units`: a unit accepted; `width_us`, `spread_us`: always. A train of fewer than 2 pairs gives a summary with `null` figures, its widths unclassed, and no classes.
- **Records.** JSON text packets of at most 256 bytes, `index` the index of the train, no spaces: `{"type":"intervals","pairs","pulse_classes","gap_classes","unclassed","unit_us","rate_hz","residual","coding"}`, flagged `TRUNCATED` when the joined train carries it (cut by `max_pairs` or by its producer), then the pulse classes and the gap classes `{"type":"class","of","k","width_us","spread_us","count","units"}`, flags `NONE`. µs to 0.001, `rate_hz` with `max(0, ceil(log10(1e5 / r)))` decimals (`r` the rate of the train), `residual` to 0.0001, by the formatter of `record.rs`. The longest records are 191 (`intervals`) and 133 bytes (`class`).
- **Output room.** The records of a train, made at its last fragment, wait until there is room, written from the figures of the train (`last_train()`); a call writes them first and takes no input while one waits. Timing: ratio and `Packets { max_per_input }` both 17, delay 0.
- **Run time.** `tolerance`, `unit_tolerance` and `min_count` apply to the trains that end from the next call on. `reset` drops a train in progress, the records waiting and `ignored`; the parameters stay.
- **Figures in Rust.** `last_train()` gives the figures of the last train unrounded and its classes; `ignored()` and `dropped()` the counts of the readings.
- **Storage.** `16 + 8 max_pairs` bytes for the train and `4 max_pairs` for each set, each rounded up to the alignment of the arena (19 216 bytes and more at the defaults).

## Decisions

- **B-interval_stats-1 The widths sorted as samples.** The sets hold the widths as `u32` samples and sort them as integers; the µs are a monotonic function of the samples, so the order and the classes are those of the µs, without a float comparison in the sort. The sums of the `pwm` check take the pulse buffer once its classes are known.
- **B-interval_stats-2 No input rate.** The widths carry the rate of their train in its header, so the block takes none (`new(config, storage)`, as `sensor_decode`).
- **B-interval_stats-3 Other packets pass a train.** A packet that does not decode as a pulse train is counted and skipped before the assembler, so a text packet in the same stream does not cut a train; the tail of a train whose head was lost cannot be told from a whole train and is analysed as one.

## Forms tried

None yet.
