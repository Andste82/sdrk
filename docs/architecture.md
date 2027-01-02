# Architecture

## Layers

The `layer` of the manifest of a crate is its layer: every crate, in the workspace and outside it, carries

```toml
[package.metadata.sdrk]
layer = "<layer>"
```

`cargo xtask check layers` reads it with `cargo metadata` (offline, `--no-deps`): the root workspace, and the manifests outside it, `benches/Cargo.toml` (all its members), every `targets/*/Cargo.toml` and `crates/sdrk-pipeline/fuzz/Cargo.toml`, whose crates must have the layer `app`. A crate without the key, or with a value outside the table, fails the check, and so does a normal or build dependency on a layer that the table does not allow (dev-dependencies are free). `heap`, `global-state` and `cargo xtask bare-metal` take the layer from the same key. The folder of a crate decides nothing: every crate has its folder directly under `crates/`, named as the crate.

| Layer | Folder | Crates | May depend on | `no_std`, no heap | Published |
| --- | --- | --- | --- | --- | --- |
| `io` | `crates/sdrk-io` | `sdrk-io` | — | yes | yes |
| `core` | `crates/sdrk-core` | `sdrk-core` | `io` | yes | yes |
| `kernels-scalar` | `crates/sdrk-kernels-scalar` | `sdrk-kernels-scalar` | `io`, `core` | yes | yes |
| `kernels-simd` | `crates/sdrk-kernels-simd` | `sdrk-kernels-simd` | `io`, `core`, `kernels-scalar` | yes | yes |
| `kernels` | `crates/sdrk-kernels` | `sdrk-kernels` | `io`, `core`, `kernels-scalar`, `kernels-simd` | yes | yes |
| `proto` | `crates/sdrk-proto` | `sdrk-proto` | `io` | yes | yes |
| `blocks` | `crates/sdrk-blocks` | `sdrk-blocks` | `io`, `core`, `kernels`, `proto` | yes | yes |
| `pipeline` | `crates/sdrk-pipeline` | `sdrk-pipeline` | `io`, `core`, `kernels`, `proto`, `blocks` | no | yes |
| `io-impl` | `crates/sdrk-io-files`, `crates/sdrk-io-rtlsdr`, `crates/sdrk-io-hackrf`, `crates/sdrk-io-espiq` | `sdrk-io-files`, `sdrk-io-rtlsdr`, `sdrk-io-hackrf`, `sdrk-io-espiq` | `io` | no (`std`; the drivers USB or a serial port) | yes |
| `testkit` | `crates/sdrk-testkit` | `sdrk-testkit` | `io`, `core`, `proto` | `no_std` by default, feature `std` | yes |
| `io-virtual` | `crates/sdrk-io-virtual` | `sdrk-io-virtual` | `io`, `core`, `testkit` | `no_std` by default, feature `std` (the `Loopback`) | yes |
| `audio` | `crates/sdrk-audio` | `sdrk-audio` | `io`, `core`, `kernels`, `blocks` | `no_std` by default; feature `std` adds the buffer of a sound device | yes |
| `audio-impl` | `crates/sdrk-audio-soundcard` | `sdrk-audio-soundcard` | `io`, `audio` | no (`std`; the sound system) | yes |
| `facade` | `crates/sdrk` | `sdrk` | `io`, `core`, `kernels-scalar`, `kernels-simd`, `kernels`, `proto`, `blocks`, `pipeline`, `io-impl`, `testkit`, `io-virtual`, `audio`, `audio-impl` (every library layer but `suite`) | yes with its default features; the features pull in what they name | yes |
| `suite` | `tests/suite` | `sdrk-suite` | `io`, `core`, `kernels-scalar`, `kernels-simd`, `kernels`, `proto`, `blocks`, `testkit`, `io-virtual` | `no_std` by default, feature `std` | no |
| `app` | `crates/sdrk-js`, `examples/*`, `tests/system`, `targets/*`, `benches/*`, `tools/xtask`, the fuzz crate of `sdrk-pipeline` | — | anything | no | no (`sdrk-js` on npm only) |

Only `kernels`, `facade`, `suite` and `app` may use `kernels-simd`: `blocks` and `pipeline` reach every kernel through `sdrk-kernels`, the choice of path, which alone knows the backends (R054). `pipeline` does not use `io-impl`: the plan of the restructure allowed it `sdrk-io-files`, which it does not use, and a rule on layers cannot allow one crate of a layer and not the others, so the stricter rule stands.

The facade `sdrk` re-exports the crates and has no code of its own; only the top layer uses it (the examples, `sdrk-system-tests` and `sdrk-js`). `cargo xtask bare-metal` builds it with its default features for `thumbv7em-none-eabihf`; `cargo xtask features` builds it with every feature alone.

`sdrk-proto` holds the protocol logic without signal processing; nothing below `sdrk-blocks` depends on it, and `sdrk-io-files` has its own packet record type, because the layer `io-impl` uses the layer `io` only.

The hardware drivers are in the layer `io-impl`, with the files crate: each implements the traits of `sdrk-io` for one family of devices over USB (`nusb`, pure Rust, no C libraries) and depends on `sdrk-io` alone, so a driver never pulls in the kernels and never another driver. The layer `io-impl` uses the layer `io` alone; only the top layer (applications, examples, `tests/system`) and hosts outside this repository such as sdrk-remote use the drivers. Keeping them in this workspace means that the traits and their implementations change in one pull request and that a host pins one revision for both. Each driver separates its logic from the transport (`Driver`/`Radio` traits) and has a simulated bus (`fake`) for tests without hardware; tests that need the device are behind the feature `hw-tests` and `#[ignore]`.

Audio is at the edges of a flow, like the devices: `sdrk-audio` has the traits of a source and a sink, and no block and no flow file names one; the application connects them. Its layer is above `blocks`, because the clock of a sound device is compensated with the tunable resampler and the drift controller of the blocks. `sdrk-audio-soundcard` is a crate of its own, because it brings the sound system of the host with it.

`sdrk-kernels-simd` is sorted by architecture inside its `src/`; [its README](../crates/sdrk-kernels-simd/README.md#code) gives the layout and the rules for level-specific code.

## Principles

1. Kernels, not a SIMD abstraction: a reference, a scalar and optional protokernels per backend.
2. Four internal sample types: `C32`, `CQ15`, `f32`, `Q15`; conversion only at the edges.
3. Everything up to and including `blocks` is `no_std` and heap-free; states are generic over their storage.
4. Traits per sample type; `sdrk-kernels` (the type `Sdrk`) composes per kernel which backend runs it.
5. Receive and transmit are equal citizens.
6. The sample index is the time base; the pipeline never reads a clock.
7. Deterministic: same backend, bit-identical output regardless of block size or partitioning.
8. Bindings configure, Rust processes. The public API stays binding-friendly (plain types, errors instead of panics, fixed sample-type variants next to generics); the WebAssembly bindings (`crates/sdrk-js`) keep this tested.

Port types: the input and the output of a block are not sample types but port types (`Ports` in `sdrk-blocks`, see the [README of `sdrk-blocks`](../crates/sdrk-blocks/README.md)). They are resolved at compile time: a stream of one sample type (`StreamElem`: `C32`, `CQ15`, `f32`, `Q15`, `u8`), a pair of streams that advance together (`Two<A, B>`), frames of `f32` values (`Frame`) and packets (`Packets`). One `Block` trait therefore covers stream blocks, blocks with two inputs or outputs, the spectrum and the packet blocks.

Compositions: blocks combine into blocks in Rust, without the pipeline and without a heap. `Chain` (macro `chain!`) puts two blocks in a row and passes a stream or a pair of streams (`Two`) between them; `Fork` sends one stream into two branches and joins their outputs as a pair, with automatic delay alignment; `ParamMap` maps the flat parameter names of a composite block to the paths of its inner blocks. `Chain` and `Fork` take their buffers from the block's `Storage`, are themselves `Block`s and nest; `ParamMap` is a const table that holds no state. None of them is a pipeline kind. A *composite block* is a Rust block that computes exactly what such a composition of primitive blocks computes See the [README of `sdrk-blocks`](../crates/sdrk-blocks/README.md).

See [archive/PLAN.md](archive/PLAN.md) for the original plan and its reasoning.

## Extensibility rules

- The node group is the single extension point (threads, MCU cores, GPU and network splits); kernels, backends and blocks stay untouched.
- No global mutable state.
- Everything is `Send`.
- Edges are interfaces.
- Determinism is independent of partitioning.

## Partitioning

A **node group** is a set of nodes that run together. The model has groups today (`groups`, `nodes.<name>.group`, see the crate documentation of `sdrk-pipeline`); they have no runtime effect yet. `split_by_groups` turns a description into one ordinary description per group. Every edge between nodes of different groups becomes an output of the producer part and an input of the consumer part, with the type and the exact rate. The parts are normal pipelines: they validate, build and run like any other, and the **edges are the interfaces**. What crosses an edge is described by the [wire format](../crates/sdrk-pipeline/src/wire.rs): a hello with the stream description, samples with their start index, and events (gaps, overflows, anchors) in band. Because the index mapping and the anchor arithmetic are exact node by node, and because every block is block-size invariant, a split pipeline gives bit-identical results and the same events as the single pipeline. The integration test `crates/sdrk-pipeline/tests/probe_two_threads.rs` proves this for the FM receiver: group `front` in one thread, group `audio` in another, connected by `std::sync::mpsc` carrying wire-encoded messages cut at random places, ten random chunk plans, anchors and flags included.

The paper check below shows that two more kinds of partitioning need no change of kernels, blocks or the model. Nothing of this is code.

**A GPU group.** One group is mapped to a device queue. The runner of that group is a different implementation of the same contract: it takes the nodes of the group as data (the kind, the parameters and the exact rates are in the description), compiles or selects device kernels for them (the kernel names are those of `BlockFactory::kernels`, and the backend preference `{"require": "gpu"}` already expresses the wish), and keeps the group's state in device memory. Its edges are buffers: the input edge is an upload (the wire samples message is the layout of the buffer: start index, count, element type), the output edge a download. The hello of an edge stream describes the buffer (type, rate), the start indices tell the runner where a gap is, and the events that cross an edge in band are applied on the host side of the edge. The mapping rule needs only `L/M`, the delay and the origin of each node, all of which the group's description provides; `map_index` of a node stays a property of the block. Determinism is a requirement on the device kernels (they must match the scalar within the declared class of the kernel); the pipeline above does not change.

**A network split.** The two parts run on different machines. The edge is a byte stream (TCP) or a message stream (WebSocket): the sender encodes the hello, then the samples and events with `wire::encode`, the receiver appends the received bytes to a buffer and calls `wire::decode_stream`, keeping the bytes of an incomplete message for the next read, exactly as the probe does with its randomly cut pieces. Anchors and events travel in band, so the absolute time of a sample is known on both sides without a clock on the receiving machine; timed parameters cross as `param_set` messages and are acknowledged with `param_ack`. A lost connection is a gap: the receiver sees a jump of the start index and the `Gap` event of its own pipeline. Unknown message types are skipped, so a newer sender can add messages without breaking an older receiver. Compression, encryption and authentication belong to the transport and are not part of the format.

In both cases the changes are on the *outside* of the model: a new runner for a group and a new transport for an edge. The description, the blocks, the kernels and the wire format stay as they are.

## Timing

The time behaviour of kernels and blocks is counted in samples: the sample index is the only time base and no kernel reads a clock.

### The `Timing` trait

Every kernel state and every block implements `sdrk_core::Timing`: `ratio()` is the output rate divided by the input rate as an exact reduced fraction; `ratio_kind()` is `Constant` (default), `Variable` if the ratio can change at run time (the tunable resampler), or for a block with a packet port `Packets { max_per_input }` or `Source`; `group_delay()` is the delay between an input sample and its effect on the output, in input samples, as an exact fraction. `Ratio` and `Rate` come from `sdrk-io` and use `u128` integer arithmetic; `Delay` (`num/den`, `Delay::reduced`, `Delay::add`) is exact as well. Floats are never used for time. A block reports the same as `BlockTiming { ratio, kind, delay }`, derived from its kernel states and tested against an impulse (peak position within 0.5 input samples) and against measured output counts.

The declared group delays, in input samples:

- a FIR of `N` taps, also when it decimates (`fir`, `fir_decimate`, `decimate`, the halfband decimators, `real_to_complex`, `ddc`): `(N - 1) / 2`, built as `Delay::new(N - 1, 2)` (not reduced; call `reduced()` before comparing). It is exact for symmetric taps; for asymmetric taps it is the declaration of the structure, not a measurement;
- an interpolator or rational resampler with `N` taps at `L` times the input rate (`fir_interpolate`, `interpolate`, `duc`, `resample` `L/M`): `(N - 1) / (2 L)`, built as `Delay::new(N - 1, 2 * L)`; the tunable `resample` with `K` taps per phase: `(128 K - 1) / 256` (the prototype filter at 128 times the input rate; a `ppm` correction does not change the declaration);
- the discriminator `quad_demod`: `1/2`; `fm_demod` and `fm_stereo_demod` with an audio filter of `N` taps: `1/2 + (N - 1) / 2` (`fm_demod` without decimation has no filter: `1/2`; in `fm_stereo_demod` the band-pass, the loop, the matrix and the de-emphasis count 0); `am_demod` and `ssb_demod`: the `(N - 1) / 2` of their filter (`am_demod` without decimation: 0);
- `xcorr_fft` and `correlate` with a reference of `L` samples: `L - 1` (a reference that starts at input index `m` peaks at output `m + L - 1`); they work in whole transform blocks of `N - L + 1` samples, and the remainder of a call is not consumed;
- `moving_sum` over `L` samples: `(L - 1) / 2`, also when it decimates (the center of the window);
- `delay` with `samples` = `D`, and `noise_blank` with `D = floor(lookahead_s fs + 0.5)`: exactly `D`, the first `D` outputs are zero;
- 0 for all others: the oscillators (`Nco`, `rotate`, `nco`, `fm_mod`), the element-wise kernels and blocks, the sources (`gauss_noise`, `noise`), `scramble`, `agc` and `squelch` (the gain or the gate acts on the sample it looks at), `auto_notch` (the prediction error of the current sample), and the IIR filters (`deemphasis`, `dc_block`, `biquad`, `preemph_limit`), whose delay depends on the frequency and is not declared.

The ratio is `1/M` for decimation by `M`, `L/1` for interpolation by `L`, `L/M` for the rational resampler, the nominal `rate_out / rate_in` for the tunable one, the samples per byte of a packing group for `convert` (`1/2` for `cu8`, `2/5` for `packed10`) and its inverse for `convert_out`, and `1/1` otherwise. A block with two inputs takes both slices in lockstep: the ratio is 1 per pair, and a length mismatch is an error, not a delay. The delay of a decimating block is in input samples, so an impulse that enters at input index `i` leaves at the output sample nearest to `i + delay`. The spectrum block has no timing: it emits frames, and `FrameMeta.first_sample` names the input index of the first sample of the frame's first window. A block that reads frames (`spectrum_reduce`, `spectrum_hold`, `spectrum_smooth`, `noise_floor`) passes the `FrameMeta` of its input frame on, so the index stays that of the frame node in front; `emission_detect` writes packets whose index is the `first_sample` of their frame. `burst_detect` writes packets whose index is the first sample of the burst or of the noise span they describe, so its packet indices are not ordered. `signal_stats` writes a `level` record before the `power` and `shape` records of an interval that ends at the same sample, each with the index of the first sample it describes, so its packet indices are not ordered either. `histogram` writes its records with the index of the first sample of their window, `interval_stats` with the index of their pulse train, so the indices of `interval_stats` are those of its input. `symbol_rate_estimate`, `carrier_estimate`, `constellation_stats` and `snr_estimate` with `blind` write theirs with the index of the first sample (symbol, lane step) of their estimate or window.

### Block-size invariance

Output samples are a function of the absolute input position only, never of how the input was cut into calls: any split gives bit-identical output. The stateful kernels keep their state between calls (the oscillator, the filter histories, the phase `n mod 4` of `real_to_complex`, the average power and the gate) and are tested with `check_block_invariance` over random chunk plans. The exception are the `f32`/`C32` recursions `deemphasis`, `dc_block` and `dc_block_real` of the SIMD backend, whose state is rounded to `f32` at every call boundary: their bits depend on the split, within the regression guards of their golden cases; their timing does not. `gauss_noise` (and the block `noise`) has no input: sample `n` is a function of the seed, the stream, the sample type and `n` (one PCG32 draw per real value), and every implementation leaves the generator advanced by exactly the draws of the call. The block `scramble` takes `bits` PRBS bits per sample in sample order, so sample `n` depends only on input sample `n`, the key and `n`.

The SIMD `rotate` for `C32` cuts the stream into blocks of `B` samples (a power of two: 512 at SSE, NEON and SIMD128, 1024 at AVX2, 2048 at AVX-512, or the period of the phase sequence if that is shorter) at absolute positions. The position of a sample in its block is not stored: with `inc = 2^t o` (`o` odd) it is `((phase >> t) * o^-1) mod B`. Everything a call computes once is a function of the increment alone, so every output sample is a function of `(phase_n, inc)` and the input sample, for any split. After a retune (`set_frequency`) the sample whose phase was still advanced with the old increment can differ from an unchanged run by rounding (about 1e-7); the test `a_timed_change_is_exact_at_decimation_1` (`time_events.rs`) therefore looks for the first output that changes by more than 1e-6 of the peak, not for the first bit difference.

### Rate-changing kernels

`fir_decimate`, `halfband_decimate`, `halfband_decimate_real`, `real_to_complex`, `moving_sum`, `resample` and `resample_real` return `Progress { consumed, produced }`. They consume input only as far as the output space allows, and the caller resubmits `input[consumed..]`; the sequence of outputs is the same for any block size and any output buffer size. After `n` input samples since a reset the decimator has produced `ceil(n / M)` outputs, `moving_sum` `floor(n / M)` (the sums at the end of each group of `M` inputs) and the rational resampler `floor((n L - 1) / M) + 1`; outputs that did not fit stay pending for the next call (also with an empty input). The tunable resampler puts output `j` at the 32.32 position `j * step` (in input samples, history of zeros in front) and emits it once input sample `floor(pos)` has arrived (`floor(pos) + 1` when the phase is the last one of the bank). `fm_mod` and the oscillators of `ddc` and `duc` advance by exactly the samples processed, never by the samples offered.

### The NCO phase model

`Nco` holds a 32-bit phase accumulator `phase` in units of 2π/2^32 and an increment `inc`:

```text
phase_n     = phase_0 + n * inc   (mod 2^32)
inc         = round(frac(f / fs) * 2^32)   (mod 2^32, round half to even)
frac(x)     = x - floor(x)
output[n]   = input[n] * exp(j * 2 * pi * phase_n / 2^32)
```

- Positive frequencies move a spectrum up. To bring a signal at +f to 0 Hz, rotate by −f.
- Negative frequencies map to `inc > 2^31`; `f = 0.25 fs` gives `inc = 2^30`, `f = -0.25 fs` gives `3 * 2^30`. Frequencies of one sample rate or more alias (`frac` drops whole turns).
- The phase wraps with `u32` arithmetic: no drift and no accumulated floating-point error however long the stream runs. The frequency resolution is `fs / 2^32` (about 0.23 mHz at 1 MS/s).
- `Nco::set_frequency` changes only `inc` and keeps the phase, so the signal stays phase-continuous across a retune. `set_phase` and `reset` are the only ways to jump.
- A call to `rotate` advances the phase by exactly `input.len()` samples, `oscillate` by `out.len()` steps of `inc`; the block `nco` produces one output sample per clock sample.
- Frequencies are given in hertz together with the sample `Rate`; NaN and infinity are `InvalidParameter`.

### Index domains in the pipeline

The pipeline never reads a clock; the sample index is the time base. Every stream (pipeline input, output of a node, pipeline output) has its own `u64` index at its own rate. The index of an input starts at the `start` of the first `BlockMeta` that is pushed (joining a stream in the middle), or at 0 with plain `push`.

**Mapping rule.** A node with the exact rate ratio `r = L/M` (from `timing()`) maps the input index `n` to the first output sample whose computation includes it:

```text
m = n0_out + ceil((n - n0_in) * L / M)
```

`(n0_in, n0_out)` is the origin pair of the node: `n0_in = start`, `n0_out = ceil(start * L / M)` initially, and new values after a reset or a gap. Mapping through a chain applies the rule node by node. A block whose ratio is not exactly constant overrides `Block::map_index(rel_in)` (input samples since the last origin to output samples since the origin); the default is `ceil(rel_in * L / M)`. The tuned resampler counts the outputs `j` whose 32.32 position `j * step` lies before `rel_in * 2^32`, in `u128`, always relative to the origin so that nothing overflows at large indices. A block that leaves out a part of its input counts only what gives an output: `to_lanes` the windows that end within the input, `ofdm_demod` and `differential_demod` with `reset_on_frame` without the reference symbols; `subcarrier_map` the complete steps. `from_lanes` and `ofdm_mod`, which add samples, give the first sample of the symbol, and `differential_mod` counts the reference steps that it writes. The length of the frame that `to_lanes` cuts is part of the type of the lane stream (`PortKind::Lanes`), and `fft` and `subcarrier_demap` pass it on; so `differential_demod` knows its exact rate and the reference symbols among the steps to come. On the transmit side it comes from `frame_len` of `subcarrier_map`; `differential_mod` with a reference counts one step more, and `ifft` passes it on. The rule is what the blocks do: after `N` input samples every node has produced `ceil(N * L / M)` samples (tested for `convert`, `ddc` and `fm_demod`; `crates/sdrk-blocks/tests/map_index.rs` for the blocks). Blocks count in elements (a raw stream has one element per byte), the pipeline converts the counts at the edges of raw streams so that indices are always in samples.

### Nodes with two outputs

A node that writes packets beside its samples (`subcarrier_demap` and `ofdm_demod` with their port `tags`) has one mapping rule, that of its samples: the packets are counted in the samples of the first output, their `index` lies in its index domain, and an event for an output behind the packet port has the index it has behind the samples. The packets have a buffer of their own, sized by the most packets per second that the kind declares (one per time step of `subcarrier_demap`, one per symbol of `ofdm_demod`); a full buffer of either output holds the node back, and an output that nobody reads is discarded.

### Nodes with two inputs

A node with two inputs (`add`, `mul`, `make_complex`, `stereo_pll`) reads two streams in lockstep: its call consumes the same number of samples from each port and produces the same number of samples, so the index domain of its input is the index domain of port `a`, and the mapping rule above applies to it unchanged. Port `b` comes from the same pipeline input at the same exact rate (the validation checks both, `rate_mismatch` and `clock_domain`), so sample `n` of port `b` was taken at the same time as sample `n` of port `a`; the two paths can still differ in group delay. The build adds up the delays of each path from the input as exact fractions of a second, converts the difference to samples of the node's input rate and, if it is a whole number `k`, puts a `delay` node with `samples = k` in front of the faster port (`<node>__align`), so that the signals that meet in the node are the same signal in time. A difference that is not a whole number is `misaligned_inputs`; `"align": "none"` leaves the paths as they are and reports the difference as a warning. For the latency figures and the index mapping of an output the path follows port `a`; with the alignment in place the delay of the output is the larger of the two delays. A parameter change on a node of the branch into port `b` (for example the cutoff of the pilot band-pass) is reported on the outputs behind the join, at the index of the join (the index of port `b` is taken as the index at the join; both are in lockstep and aligned). `end_burst` and gaps reset the nodes of both branches.

### Gaps

`push_with_meta` with a start above the expected index inserts a gap of `missing = start - expected` samples. Everything that depends on the input is reset. The origins move: the new input origin of the first node is `start`, and its new output origin is the end of what it had produced plus the output of `missing` samples, `ceil(missing * L / M)`, or what a mapping of its own (`map_index`) gives for `missing` after the reset; the output gap is the input gap of the next node, and so on. Behind `from_lanes` and `ofdm_mod` that is the first sample of the symbol of the next input sample of the block (for soft bits in front of `symbol_map` see B-ofdm_mod-7), so the jump holds the silence and the reference symbol in front of it, which the frame behind the gap then sends again. The output indices therefore jump by the mapped gap, and the data that follows equals the output of a pipeline that was reset (`reset()`) at that point. A `Gap { missing }` event, with `missing` counted at the input, is reported at the new output index of every output that depends on the input. The same arithmetic places the first block of an input (joining), without the event.

### Anchors

A `TimeAnchor { index, unix_ns }` on an input says that sample `index` was taken at that absolute time. On a downstream stream the anchor must name the time of the *signal* in the sample, not of the arrival of the sample; filters delay the signal. The anchor `(n, t)` on the input of a node becomes `(m, t')` on its output with `m` from the mapping rule and

```text
t' = t + ((m - n0_out) * M / L - (n - n0_in) - D) / rate_in * 1e9 ns
```

where `(m - n0_out) * M / L` is the position `p` of output `m` in the input. Where the outputs are not evenly spaced, or do not begin with the first input sample, the block gives `p` itself (`Block::input_position`): `to_lanes` the start of the symbol, `ofdm_demod` the start of the symbol with its soft bits spread over the length of the symbol, `differential_demod` the step, `symbol_demap` in the order `planar` the symbol of the soft bit, `from_lanes` the step of the symbol, spread over its length, `differential_mod` the step, `ofdm_mod` the soft bits of the symbol, spread over its length, `moving_sum` the last input of the sum. An anchor is therefore exact behind every symbol, and dropped samples and reference symbols do not add up. Three bounded differences stay. Between two anchors `time_of` counts at the nominal rate, which spreads the samples without output over the frame. An anchor on a reference step of a lane stream moves on to the next step by one step at the mean rate of the lane stream, which differs from the length of a symbol by the dropped samples of a frame over its kept symbols. And where `frame_start` is written in the middle of a frame, `differential_demod` learns of the new frame only with its reference step: an anchor before that step is early by one symbol; `ofdm_demod` is exact.

`D` is the group delay of the node in its input samples (an exact `Delay`) and `rate_in` the rate at its input. The arithmetic is exact in `i128` with round half up. Applying this node by node gives the total delay compensation, including the rounding of the index. `Pipeline::time_of(output, index)` uses the latest anchor of the output (`TimeAnchor::time_of` with the rate of the output): for the FM receiver the time of an audio sample differs from the analytic time of the tone by less than half an audio sample (tested with the analytic FM generator of the testkit, de-emphasis off; the de-emphasis filter is a recursive filter whose phase delay is not part of a group delay).

### Timed parameters

`set_param_at` maps the target to the input index of the node, ends the next `process` call there, sets the parameter and continues. The change is visible at the first output sample computed after the set, and the `ParamApplied` event is at the mapped index of that sample. For a decimating node the first changed output sample is within one sample of the mapped index; for decimation 1 the oscillator of the `ddc` advances sample `n` with the old frequency, so the first changed output is `n + 1` (the output is bit-identical to a block that was split by hand at `n`; tested).

### Latency

`latency(output)` returns `Latency { group_delay, max_buffered }`; `Report.outputs` has the same figures per output.

- `group_delay` is the sum of the group delays of the nodes on the path from the input to the output, each converted to samples of the output: a node with delay `d` in its own input samples and the rates `rate_in(node)` and `rate_out(output)` contributes `d * rate_out / rate_in(node)`. It is an exact fraction (`Delay`). For a frames output the unit is the sample at the input of the frame node, and the frame node adds nothing; nor do the nodes that read frames behind it.
- `max_buffered` is the number of samples that the nodes may hold back because they cannot start with fewer than `min_input` samples: `min_input - 1` per node, converted to samples of the output like the delay and rounded up, summed. The buffers of the outputs themselves are not counted: they hold results that were already delivered.

Together they bound how late a sample can appear: the signal that entered at input index `n` appears in the output sample `m = map(n)` and is complete `group_delay` output samples later; up to `max_buffered` samples of the newest input may not have produced output yet.

### Transmit: lead time, bursts, index

The transmit chain is the receive chain reversed: the interpolating filters delay the signal, so a burst that has to start at an exact sample index needs the lead time of the whole chain. The lead time (in output samples of the last stage) is the sum of the group delays of the interpolation filters, each converted to the output rate: a stage with group delay `d` in its own input samples contributes `d * R`, with `R` the total interpolation from that stage's input rate to the output rate. For `fir_interpolate` by 5 with 241 taps, `fm_mod` and `duc` by 10 with 127 taps this is `(240 / 10) * 50 + (126 / 20) * 10 = 1263` output samples. The pipeline computes it as `latency(output).group_delay` (`Pipeline::lead_time`).

A burst of `N` input samples gives `N * R` output samples plus the tail `ceil(lead_time)`: `end_burst` feeds `ceil(D_in)` zero samples (the delay of the path in input samples) to flush the filters and marks the burst end `ceil(lead_time)` samples after the sample that the last real input leads to (what the zero samples produce beyond is discarded). After the burst the nodes of the path are reset, so the next burst starts from silence with the same output as the first one. The output index continues across bursts and never goes back. `begin_burst(output, tx_time_ns)` marks the first sample of the burst, and a transmit driver that needs the burst to start at `tx_time_ns` is handed the block with `BURST_START` and that time.

## Automatic checks

`cargo xtask check` runs `layers`, `heap`, `global-state`, `names` (the block names, R113 to R121 of [rules.md](rules.md)), `cycles` (the gates of [rules.md](rules.md) on the committed cycle results), `own-code` (no status against our own code in the documents), `issues` (the form of the waivers' issues, R107; `--online` also asks GitHub that they are open), `agents` (the project map of `AGENTS.md` names every top-level folder and every crate, and only paths that exist) and `docs` (`cargo doc` with warnings as errors, no decision number in `docs/rules.md`, and the links and the index of the documents, report only; each can be run alone as `cargo xtask check <name>`); `heap` also rejects every use of `std` in the core layer and in `kernels-scalar` but the two square roots of `sdrk_core::num` behind the feature `std` (a new one needs a maintainer decision), and every `unsafe` in both; `cargo xtask bare-metal` builds every heap-free crate without its default features, and the facade `sdrk` with its default features, for `thumbv7em-none-eabihf`; `cargo xtask features` builds the facade for the host with each of its features alone, without features and with its default features. `cargo xtask schema` writes the JSON Schema of the pipeline description from the block descriptions (`schema/sdrk-pipeline-v1.json`); `cargo xtask schema --check` fails if the committed file is out of date. `cargo measure` (alias of `cargo xtask measure`) simulates the cycles per sample of every kernel and level with a core model against the comparison libraries and writes `benches/results/cycles`; `cargo xtask check cycles` judges them with `benches/limits.json` ([rules.md](rules.md)); `cargo xtask count --platform cortex-m4` counts instructions per sample where no core model exists (the Cortex-M4; `simd128` is measured in cycles); `cargo xtask wasm-pkg` and `cargo xtask wasm-test` build and test the WebAssembly package ([sdrk-js](../crates/sdrk-js/README.md)).
