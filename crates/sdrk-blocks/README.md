# sdrk-blocks

The blocks of SDRk: self-describing signal-processing blocks for receive and transmit chains, spectra and packets, filter design and the storage abstraction. A block is built from a config, the input sample rate and a `Storage` (an arena from the caller, no heap) and runs every kernel through `sdrk-kernels`, so the SIMD backend speeds up the blocks. Blocks compose into blocks with `Chain` (`chain!`) and `Fork`. `no_std`, heap-free.

Feature `std`: run-time detection of the SIMD level (`sdrk-kernels/std`); the crate stays `no_std`.

```rust
use sdrk_kernels::{Rate, C32};
use sdrk_blocks::{ArenaStorage, Block, DdcBlock, DdcConfig};

// DDC from 2.4 MHz to 240 kHz around a carrier at +600 kHz.
let cfg = DdcConfig { frequency_hz: 600e3, decimation: 10, ..DdcConfig::default() };
let rate = Rate::hz(2_400_000)?;
let bytes = DdcBlock::<C32, ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
let mut mem = vec![0u8; bytes + 16];
let mut arena = ArenaStorage::new(&mut mem);
let mut ddc = DdcBlock::<C32, _>::new(&cfg, rate, &mut arena)?;
let mut out = vec![C32::default(); 100];
let p = ddc.process(&[C32::new(0.5, 0.0); 1000], &mut out)?;
assert_eq!((p.consumed, p.produced), (1000, 100));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## The block interface

Every block implements `Block`.

- `process(input, output)` follows the contract of the rate-changing kernels: it consumes as much input as it can, produces at most what `output` holds, and the caller resubmits the rest. A call that can neither consume nor produce returns `Progress { 0, 0 }` (no input, no output room, less than one packing group). A block that ran out of output room keeps what it still owes and delivers it in the next call, also with an empty input.
- `set_param` changes a runtime parameter from the first sample of the next `process` call. Its errors are `UnknownParameter`, `ReadOnlyParameter` (a build parameter), `WrongParamType` and `OutOfRange { name, min, max, got }` (also for NaN); a rejected value changes nothing. `check_param` answers the same question and changes nothing. `param` returns the value in use, also of a build parameter and of a default that depends on the rate (`cutoff_hz` of a `ddc` reads `0.4 * fs / decimation`). A `ParamValue` is `F64`, `I64`, `Bool`, `Choice(index)` or `Format(SampleFormat)`.
- `reset()` clears all history and keeps the parameters: the output after a reset equals that of a fresh block.
- `timing()` (ratio, kind, delay) and `map_index` define the rates, delays and index domains of [architecture.md](../../docs/architecture.md#timing).
- `reading(index)` returns the measured values of a block with their names, numbered from 0 (`offset_hz` and `offset_ppm` of `afc`); the pipeline copies them into its node statistics after every call, without allocating.
- A frame block (`Out = Frame`) completes at most one frame per call, writes it into `FrameOut::values` (`frame_len()` values), sets `*meta` and returns `produced: 1`. A block with a frame input takes the frame of a call whole (`consumed: 1`) and passes its meta on; a call without a frame or without room consumes nothing, and a frame of another length is `LengthMismatch`. A block with a frame input and a packet output (`emission_detect`) may write the packets of a frame over several calls: it takes the frame (`consumed: 1`) with the call that writes the last of them, and the caller passes the same frame again until then.

## Port types

The input and the output of a block are port types (`Ports`), fixed at compile time:

- **A stream element** `T` (`StreamElem`, sealed: `C32`, `CQ15`, `f32`, `Q15`, `u8`) is its own port type, with `&[T]` and `&mut [T]`, so a stream block reads `fn process(&mut self, input: &[C32], output: &mut [C32])`.
- **`Two<A, B>`**, two streams in lockstep: both input slices of a call have the same length and the block consumes the same number of samples from each; both output slices have the same length and get the same number of samples. `Progress` counts pairs. The block compares the lengths before it touches anything: unequal lengths are `LengthMismatch` and change nothing. A block never keeps a partial pair.
- **`Frame`**, frames of `f32` values, each with its `FrameMeta`: on an output `FrameOut { values, meta }`, on an input `FrameIn { values, meta }`. A view holds at most one frame and `Progress` counts frames. The kinds that read spectrum frames (`spectrum_reduce`, `spectrum_hold`, `spectrum_smooth`, `noise_floor`, `emission_detect`) name the length of their input frame by the parameter `fft_size`, any integer from 1 to 65 536.

### Packet ports

- **`Packets`**: slices of `Packet` (`sdrk_proto::Packet`, re-exported: up to 256 bytes with a sample `index` and `PacketFlags`); `Progress` counts packets. `PortType::Packets` is written `packets` in the tables.
- **`Clocked<S, Packets>`**: port a is a clock stream `S` (its values may be ignored), port b the queued packets. Lockstep applies to port a only: `Progress::consumed` counts clock samples, and `Block::consumed_packets()` the packets from the front of the queue that the same call consumed. The caller resubmits the rest of both. Port b has no clock domain and no group delay.
- **Timing**: a block with a packet output reports `RatioKind::Packets { max_per_input }`, the largest number of packets per input sample, for sizing packet buffers; a pure encoder (packet input, stream output) reports `RatioKind::Source`, its `ratio` bounding the output samples per packet and its output rate being the `rate_hz` of the pipeline's packet input. Neither is a rate ratio: the pipeline derives no rate from them.
- `Packet` is not a stream element, so `Chain` and `Fork` do not compile with a packet port; the pipeline connects packet blocks.

### Lane ports

- **`Lanes<T>`** carries M streams side by side, time step after time step, M values per step (lane 0 first), through one port: the output of a channelizer. The width M is a run-time value carried by the views (`LanesRef::new(data, tags, width)`, `LanesMut::new(data, tags, width)`, step-major), not a type parameter; width 0 is `InvalidParameter`, a length that is not a multiple of the width or a number of tags other than the number of steps `LengthMismatch`.
- **Tags.** Every step carries a tag, a `u32`: bit 31 (`LANE_TAG_FRAME_START`) marks the first step of a frame, bits 0 to 15 (`LANE_TAG_INDEX_MASK`) hold the index of the step within its frame. A producer that knows no frame (`channelize`) writes 0; a block with a lane input and a lane output passes the tag of its input step unchanged unless its description says otherwise. A tag is neither a parameter nor a packet: it travels with the step through the lane buffers.
- `Progress` of a lane port counts time steps, and the views count and skip whole steps.
- The description writes `PortType::Lanes { elem, width_param }` as `lanes<c32>`: an output names the parameter that sets the width (`channels` of `channelize`), a reading port declares `width_param: ""` and takes the width of its input.
- `Lanes<T>` is neither a stream element nor a `ChainItem`: a Rust user wires a lane producer and a lane reader by hand with a buffer of `steps * width` values and one of `steps` tags; the pipeline connects them as lane edges.

## Construction

Every block `Foo` follows one pattern:

```text
pub struct FooConfig { /* pub fields, units in the names: frequency_hz, cutoff_hz, decimation */ }
impl Default for FooConfig { /* the typical values */ }
impl FooConfig {
    pub fn validate(&self, rate_in: Rate) -> Result<()>;
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()>;   // by description name
    pub fn get(&self, name: &str) -> Result<ParamValue>;
}
impl<T, S: Storage> Foo<T, S> {
    pub fn new(config: &FooConfig, rate_in: Rate, storage: &mut S) -> Result<Self>;
    pub fn storage_bytes(config: &FooConfig, rate_in: Rate) -> Result<usize>;
    pub fn rate_out(config: &FooConfig, rate_in: Rate) -> Result<Rate>;
}
```

- `set` and `get` work on build and runtime parameters and check kind and range with the table the description publishes (`ParamDesc::check`). The ranges are finite and do not depend on the sample rate, so a JSON schema rejects nonsense without knowing the rate (`max_taps` 1 to 65 536, `attenuation_db` 8 to 200, the lower limit of `kaiserord`); `validate` adds the limits that depend on it.
- A parameter whose default depends on the rate (`cutoff_hz` and `transition_hz` of `ddc`, `duc` and `resample`, `interval_samples` of `spectrum`) is an `Option` in the config: `None` selects the default, `FooConfig::get` of it is `InvalidParameter`, and `Block::param` reports the resolved value.
- A required parameter (the column `Required` of the tables below) has no meaningful default; the `Default` of its config still holds the typical value of the description.

## Storage

Blocks never allocate: they ask a `Storage` for zero-initialised buffers while they are built.

- **`ArenaStorage`** carves the buffers out of one caller-provided byte slice by bump allocation, without `unsafe`. A request that does not fit is `Error::Storage { needed, available }` (kind `CapacityExceeded`) and changes nothing. `sdrk-pipeline` implements `Storage` on the heap with `Box<[T]>`.
- **`storage_bytes(config, rate_in)`** is exact for an arena that starts at a 16-byte aligned address (`ARENA_ALIGN`; `AlignedBytes<N>` for stack arenas and statics): the buffers are allocated in a fixed order, each at the next multiple of its alignment. A slice that is not aligned may need up to 15 bytes more. The tests build every block in an arena of exactly `storage_bytes` bytes and check that one byte less fails.
- All big data lives in the storage. A primitive block is at most 512 bytes; a composite block, one that holds other blocks inline (`qam_mod`, `psk_mod`, `qam_demod`, `qam_frame_encode`, `qam_frame_decode`, `fsk_demod`, `ook_demod`, `ofdm_demod`, `ofdm_mod`, `ofdm_sync`, `dab_fic_decode`, `dab_demod`, the list of `tests/construction.rs`), at most 2048 bytes, because splitting it would move the configuration and state of its building blocks into the storage. The limits follow the stack limit of R061: `chain!` holds up to 8 blocks inline.

## Chains

[`Chain`] is two blocks in a row, itself a `Block`, so chains nest; [`chain!`] writes two to eight. It needs no pipeline, no JSON and no heap: its intermediate buffer (two for a pair, [`Two`]) comes from the same `Storage` as the blocks. It is for programs that know their chain at compile time, a microcontroller receiver above all. A chain is a Rust construct, not a pipeline kind: its description [`CHAIN_DESCRIPTION`] is not in `all_descriptions()`. The rustdoc of [`Chain`] gives the port types, the processing loop, the timing and the parameter names.

## Composite blocks

A *composite block* is a block whose result is exactly that of a small graph of primitive blocks; `Chain`, `Fork` and `ParamMap` write such a graph as one Rust expression, without buffers or loops of its own. `qam_mod` and `psk_mod` are a `Chain` of `symbol_map` and `pulse_shape`; `qam_demod` holds its building blocks in fields and drives them from a controller; `ofdm_demod` and `ofdm_mod` do the same symbol by symbol, since their edges are lanes, and `ofdm_sync` and `dab_demod` frame by frame (the result of a composite with a controller is that of its building blocks with the parameters the controller writes); the older composites (`fm_stereo_demod` and others) keep loops of their own. The primitive blocks that wrap one kernel (`quad_demod`, `deemphasis`, `rotate`, `decimate`, `interpolate`, `mag`) equal its direct call bit for bit and have no benchmark of their own; the composites equal the chain of their kernels or primitive blocks: the flow `rotate -> decimate -> quad_demod -> deemphasis -> decimate` equals `fm_receiver` when the last `decimate` gets the audio filter of `fm_demod` explicitly, since its own default cutoff is `0.4 * fs / factor`.

A composite calls its kernels once per piece of input. For `CQ15` the result is bit for bit independent of the piece size; for `C32` the tolerance kernels of the SIMD backend may change the last bits, within the 120 dB of the invariance tests. Its taps come from `DesignSpec` ([Filter design](#filter-design)), quantized per tap to `f32` (`C32`) or rounded to Q15 (`CQ15`).

### Fork

[`Fork`] has one input and two branches: both read the same stream, and the output is the pair `Two<A::Out, B::Out>`, usually read by a joining block in a `Chain` (`make_complex`, `stereo_pll`). Like a chain it is a Rust construct, not a pipeline kind. The rustdoc of [`Fork`] and [`Fork::new`] gives the nesting, the errors, the processing and the timing.

### Delay alignment

A fork aligns its branches itself: when their delays differ by whole output samples, it delays the earlier branch; a fractional difference is an error of [`Fork::new`].

### Parameter paths and `ParamMap`

A chain names its stages, and a fork its branches, `0.` and `1.`; nested compositions add their prefixes from the outside in (`"1.0.frequency_hz"`: `frequency_hz` of branch `a` of a fork that is the second stage of a chain).

A composite with flat public names (`audio_cutoff_hz` of `fm_stereo_demod`) maps them to paths with [`ParamMap`].

The parameters of every composite follow one naming rule:

1. **One name, one meaning:** a parameter that means the same thing has the same name and the same values in every block (`constellation` `qam16` in `qam_mod`, `symbol_map`, `equalize`, `costas` and `symbol_demap`).
2. **Once, to every building block that has it:** a parameter appears once in the composite, which passes its value unchanged to every building block with a parameter of that name and meaning (`constellation` of `qam_demod` to `equalize`, `costas` and `symbol_demap`), runtime parameters through the fan-out of the `ParamMap`, build parameters from the one field of the configuration. Name, meaning and range are the same as in the building block; the default is the composite's own, a preset for its use (`carrier_bw` 0.0025 of `qam_demod` against `loop_bw` 0.02 of `costas`). A parameter may decide which building blocks the composite holds (`equalizer_taps` 0 leaves the equalizer of `qam_demod` out); a composite has no code that maps or converts a value.
3. **Same name, other meaning:** each gets a flat name by its role (`sync_bw` and `carrier_bw` for the `loop_bw` of `symbol_sync` and of `costas`), a rename in the table, never a change of the value.
4. **Derived values** (taps, samples per symbol from a rate) are computed by the building block that uses them.
5. **A building block is a public pipeline kind** only where it is useful on its own, where two composites use it or where a use is planned; otherwise it is a crate-internal struct, tested the same way, without description, schema entry, factory or count entry (`LockWatch`, `FrameWatch`).
6. **Role names:** a composite keeps a name that says the role (`decimation`, `audio_decimation`, `pll_natural_hz`, `deemphasis_us`, `dc_cutoff_hz`) rather than that of the building block (`factor`, `natural_hz`, `tau_us`, `cutoff_hz`), since several building blocks may share a name.
7. **The test** `the_parameters_of_every_composite_follow_the_naming_rule` (`src/blocks/composite_params.rs`) checks every composite with a `ParamMap`: each public parameter appears once and reaches one or more building blocks of the same type and unit whose range holds the composite's; the paths of a name hold one value; `param` reads the first; a `set` reaches all or none; the paths themselves are unknown names; every exposed parameter of a building block is reached by exactly one public parameter.

### Storage of compositions

All buffers of a composition come from the `Storage` given to `new`, after those of the blocks built before; [`Chain::storage_bytes`] and [`Fork::storage_bytes`] count them. [testing.md](../../docs/testing.md#sizing-the-arena-of-a-chain) sizes a whole arena.

## Filter design

`sdrk_blocks::design` computes in `f64`, writes into caller slices and mirrors `SciPy` (`firwin`, `kaiserord`, `kaiser_beta`, `butter`): the golden tests compare the taps with `SciPy` to 1e-12 and the tap counts exactly. Each function's rustdoc gives its formula and limits.

- `DesignSpec { cutoff_hz, transition_hz, attenuation_db }` is the parameter set of the filtering blocks: `kaiserord` and a Kaiser `firwin_lowpass`, designed one tap at a time (no temporary `f64` buffer) with at most `max_taps` taps (default 1023). A design is `OutOfRange` unless `transition_hz > 0` and `cutoff_hz + transition_hz / 2 <= fs / 2` at the design rate; the defaults (`0.4 + 0.05` and `0.45 + 0.05` of the relevant rate) pass, `resample` with a relative slack of 1e-9.
- `to_f32` and `to_q15` quantize the taps; `to_q15` refuses a tap above `1 - 2^-15` by more than 1 %.
- `design::rrc` is the root-raised-cosine pulse truncated to `span` symbols: the matched pair `rrc * rrc` is 1 at the centre and leaves up to about 6e-3 at the other symbol centres at span 10, below 1e-2 from span 10 on for the roll-offs 0.2, 0.35, 0.5, 0.7 and 1 at 2, 4 and 8 samples per symbol.

## Soft bits

A soft bit is an `f32` whose value above 0 means bit 1; 0, negative values and NaN mean bit 0, and the magnitude is the confidence (with `scale = 2 / sigma^2` of `symbol_demap`, the log-likelihood ratio `ln(P(1) / P(0))`). Every demodulator, decoder and encoder of the project follows it; the encoders write hard soft bits of +1.0 and -1.0.

## Clock drift

[`DriftController`] keeps the buffer between two clock domains (an SDR and a sound card, a file player and a transmitter) at a target fill by steering `ppm` of the tunable `resample` that feeds it. The application calls [`DriftController::update`] at roughly regular moments; [`DriftConfig`] holds the loop parameters and their ranges. It is a control loop on single numbers a few times per second, not a signal kernel: no SIMD variant, no golden vectors, no opponent, no cycle benchmark; its tests check it against its formulas, limits and slew.

## Block kinds

Generated from the descriptions (`all_descriptions()`): `cargo test -p sdrk-blocks --test describe -- --ignored print --nocapture` prints the tables, and the test `readme_contains_the_generated_table` fails when they differ from this file.

<!-- blocks-table:begin -->

| Kind | Summary | Inputs | Outputs | Required |
| --- | --- | --- | --- | --- |
| `convert` | Converts raw device bytes in a sample format to complex or real samples. | `in`: raw | `out`: c32, cq15, f32, q15 | `format` |
| `convert_out` | Converts complex or real samples to raw device bytes in a sample format. | `in`: c32, cq15, f32, q15 | `out`: raw | `format` |
| `scale` | Multiplies a complex signal by a gain given in decibels. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `dc_block` | Removes the DC offset of a complex or real signal with a one-pole high-pass. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `fir` | Low-pass FIR filter designed from cutoff, transition width and attenuation. | `in`: c32, cq15 | `out`: c32, cq15 | `cutoff_hz`, `transition_hz` |
| `ddc` | Shifts a signal to 0 Hz, low-pass filters it and decimates it. | `in`: c32, cq15 | `out`: c32, cq15 | `decimation` |
| `duc` | Interpolates a signal, removes the images and shifts it up to a carrier frequency. | `in`: c32, cq15 | `out`: c32, cq15 | `interpolation` |
| `fm_demod` | Demodulates an FM signal to audio with de-emphasis and decimation. | `in`: c32, cq15 | `audio`: f32, q15 | - |
| `preemph_limit` | Pre-emphasis and peak limiter for the audio of an FM transmitter. | `in`: f32, q15, c32 | `out`: f32, q15, c32 | - |
| `fm_mod` | Frequency-modulates a real signal onto a complex baseband carrier. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `fm_stereo_demod` | Demodulates a broadcast FM signal to stereo audio (left in re, right in im). | `in`: c32, cq15 | `audio`: c32, cq15 | - |
| `resample` | Changes the sample rate by a rational factor, optionally tunable in ppm. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `rate_out_hz` |
| `spectrum` | Computes averaged power spectra in dB relative to full scale as frames. | `in`: c32, cq15 | `frame`: frame(fft_size) | - |
| `spectrum_reduce` | Reduces a spectrum frame to fewer bins, each the maximum of the input bins it covers. | `in`: frame(fft_size) | `out`: frame(bins) | `bins` |
| `spectrum_hold` | Holds the maximum per bin of every spectrum frame since the last reset (max hold). | `in`: frame(fft_size) | `out`: frame(fft_size) | - |
| `spectrum_smooth` | Smooths spectrum frames per bin over time with an exponential average, for the eye. | `in`: frame(fft_size) | `out`: frame(fft_size) | - |
| `noise_floor` | Estimates a robust noise floor per bin of spectrum frames (quantile over time, segment medians over frequency). | `in`: frame(fft_size) | `floor`: frame(fft_size) | - |
| `emission_detect` | Finds the emissions of spectrum frames (CFAR against the noise floor) and reports their centre, widths and SNR. | `in`: frame(fft_size) | `out`: packets | - |
| `burst_detect` | Detects bursts in a c32 stream by energy over a noise estimate (CFAR) with start, length, level, SNR and frequency. | `in`: c32 | `out`: packets | - |
| `signal_stats` | Level statistics of a complex stream per interval (power, shape, IQ imbalance, duty, period) and level records. | `in`: c32, cq15 | `out`: packets | - |
| `interval_stats` | Classes of the pulse widths and gaps of pulse trains with their unit (greatest common divisor) and line code. | `in`: packets | `out`: packets | - |
| `histogram` | Histogram of a real stream per window with its modes, their widths, weights and spacing. | `in`: f32, q15 | `out`: packets | - |
| `squelch` | Passes a complex signal only while its average power is above a threshold. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `agc` | Automatic gain control: scales a complex signal to a constant output amplitude. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `am_demod` | Demodulates an AM signal to audio: envelope, DC removal and decimation. | `in`: c32, cq15 | `audio`: f32, q15 | - |
| `ssb_demod` | Demodulates a single-sideband signal (USB or LSB) to audio. | `in`: c32, cq15 | `audio`: f32, q15 | - |
| `biquad` | Filters with a Butterworth low-pass or high-pass, a band-pass or a notch (IIR). | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `cutoff_hz` |
| `halfband_decimate` | Halfband low-pass filter and decimation by 2. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `real_to_iq` | Turns a real signal into a complex one at half the rate (fs/4 shift and halfband). | `in`: f32, q15 | `out`: c32, cq15 | - |
| `quad_demod` | Quadrature (FM) discriminator: the phase step between consecutive samples. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `deemphasis` | Single-pole low-pass that undoes the pre-emphasis of FM broadcast audio. | `in`: f32, q15, c32, cq15 | `out`: f32, q15, c32, cq15 | - |
| `rotate` | Shifts the spectrum of a complex signal by a frequency. | `in`: c32, cq15 | `out`: c32, cq15 | `frequency_hz` |
| `decimate` | Low-pass filter and decimation by an integer factor. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `factor` |
| `interpolate` | Interpolation by an integer factor with an image-rejection low-pass. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `factor` |
| `mag` | Magnitude (envelope) of complex samples. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `delay` | Delays a signal by a whole number of samples. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `samples` |
| `add` | Adds two streams of the same type, sample by sample. | `a`: c32, cq15, f32, q15; `b`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `mul` | Multiplies two streams of the same type, sample by sample. | `a`: c32, cq15, f32, q15; `b`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `make_complex` | Combines a real and an imaginary stream into one complex stream. | `re`: f32, q15; `im`: f32, q15 | `out`: c32, cq15 | - |
| `to_complex` | Turns a real stream into a complex stream with a zero imaginary part. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `real_part` | Outputs the real part of a complex stream as a real stream. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `imag_part` | Outputs the imaginary part of a complex stream as a real stream. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `nco` | Generates a complex tone at frequency_hz, one sample per input sample. | `clock`: c32, cq15, f32, q15 | `out`: c32, cq15 | `frequency_hz` |
| `stereo_pll` | Locks a loop to the 19 kHz stereo pilot and demodulates the 38 kHz difference. | `mpx`: f32, q15; `pilot`: f32, q15 | `out`: c32, cq15 | - |
| `stereo_matrix` | Turns sum and difference (S, D) into left and right: L = S + 2 D, R = S - 2 D. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `noise_blank` | Noise blanker: sets short strong impulses of a complex signal to zero. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `auto_notch` | Automatic notch: removes steady tones (carriers, heterodynes) from real audio. | `in`: f32 | `out`: f32 | - |
| `am_mod` | Amplitude-modulates a real signal onto a complex baseband carrier at 0 Hz. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `ssb_mod` | Modulates real audio to a single-sideband signal (USB or LSB) at 0 Hz. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `fm_stereo_mod` | Stereo encoder: stereo audio to the FM multiplex signal with 19 kHz pilot and 38 kHz subcarrier. | `in`: c32 | `out`: f32 | - |
| `frame_encode` | Frames packets with preamble, sync word, length and CRC and outputs one +1/-1 sample per bit. | `in`: packets | `out`: f32 | - |
| `frame_decode` | Finds frames of the test framing in a stream of soft bits and outputs their packets. | `in`: f32 | `out`: packets | - |
| `symbol_sync` | Recovers the symbol clock and outputs one interpolated sample per symbol. | `in`: c32, f32 | `out`: c32, f32 | `symbol_rate_hz` |
| `symbol_demap` | Turns symbols into soft bits: f32 values whose sign is the bit and whose size is the confidence. | `in`: c32, f32 | `out`: f32 | - |
| `fsk_mod` | Modulates soft bits to 2-FSK or 4-FSK, with an optional Gaussian pulse for GFSK and GMSK. | `in`: f32 | `out`: c32 | `samples_per_symbol`, `deviation_hz` |
| `fsk_demod` | Demodulates 2-FSK or 4-FSK (also GFSK and GMSK) to soft bits without a carrier lock. | `in`: c32 | `out`: f32 | `symbol_rate_hz`, `deviation_hz` |
| `afc` | Automatic frequency control: measures the carrier offset of a signal and shifts it to 0 Hz. | `in`: c32 | `out`: c32 | `max_offset_hz` |
| `costas` | Recovers the carrier of BPSK, QPSK, 8PSK or square QAM symbols (16 to 1024 points): removes phase and frequency offset. | `in`: c32 | `out`: c32 | - |
| `psk_mod` | Turns soft bits into BPSK, QPSK or 8PSK symbols shaped with a root-raised-cosine pulse. | `in`: f32 | `out`: c32 | `samples_per_symbol` |
| `psk_demod` | Demodulates BPSK, QPSK or 8PSK to soft bits: matched filter, symbol timing and carrier recovery. | `in`: c32 | `out`: f32 | `symbol_rate_hz` |
| `qam_mod` | Turns soft bits into square QAM symbols (4-QAM to 1024-QAM) shaped with a root-raised-cosine pulse. | `in`: f32 | `out`: c32 | `samples_per_symbol` |
| `qam_demod` | Demodulates square QAM (4-QAM to 1024-QAM) to soft bits: matched filter, symbol timing, equalizer and carrier recovery. | `in`: c32 | `out`: f32 | `symbol_rate_hz` |
| `rds_demod` | Demodulates the 57 kHz RDS subcarrier of an FM multiplex to soft data bits at 1187.5 bit/s. | `in`: f32 | `out`: f32 | - |
| `rds_decode` | Finds the blocks of RDS groups in a stream of soft data bits and outputs the groups as packets. | `in`: f32 | `out`: packets | - |
| `hdlc_decode` | Finds HDLC frames (AX.25, APRS) in a stream of soft bits and outputs their packets. | `in`: f32 | `out`: packets | - |
| `hdlc_encode` | Frames packets as HDLC (AX.25, APRS) and outputs one +1/-1 sample per bit. | `in`: packets | `out`: f32 | - |
| `ook_mod` | Modulates soft bits to on-off keying: the carrier on for a 1, off for a 0. | `in`: f32 | `out`: c32 | `samples_per_symbol` |
| `ook_demod` | Demodulates on-off keying to soft bits with an adaptive threshold. | `in`: c32 | `out`: f32 | `symbol_rate_hz` |
| `adsb_decode` | Decodes Mode S and ADS-B downlink frames from complex samples at exactly 2 MHz. | `in`: c32 | `out`: packets | - |
| `equalize` | Adaptive equalizer: removes the inter-symbol interference of multipath and filters from PSK and QAM symbols. | `in`: c32 | `out`: c32 | - |
| `rds_encode` | RDS encoder: the group carousel and control packets to the shaped biphase RDS baseband at the clock rate. | `clock`: c32, cq15, f32, q15; `control`: packets | `out`: f32 | `pi` |
| `fm_stereo_rds_mod` | Stereo encoder with RDS: stereo audio and the RDS baseband to the FM multiplex signal. | `audio`: c32; `rds`: f32 | `out`: f32 | - |
| `morse_encode` | Turns text packets into the keying envelope of Morse code (CW). | `in`: packets | `out`: f32 | - |
| `morse_decode` | Decodes Morse code (CW) from the envelope of a keyed carrier or tone to text packets. | `in`: f32 | `out`: packets | - |
| `channelize` | Polyphase channelizer: splits a complex band into channels lanes of a lane stream at twice the channel spacing. | `in`: c32 | `out`: lanes&lt;c32&gt; | - |
| `channel_select` | Copies one channel of a lane stream into an ordinary complex stream. | `in`: lanes&lt;c32&gt; | `out`: c32 | `channel` |
| `to_lanes` | Cuts a stream into symbols without their guard interval, one lane step of fft_size samples per symbol. | `in`: c32 | `out`: lanes&lt;c32&gt; | `fft_size` |
| `fft` | Fast Fourier transform (fft) of every step of a lane stream: N samples in, N carriers out. | `in`: lanes&lt;c32&gt; | `out`: lanes&lt;c32&gt; | - |
| `differential_demod` | Multiplies every sample by the conjugate of the sample lag before it, on a stream or lane by lane. | `in`: c32, lanes&lt;c32&gt; | `out`: c32, lanes&lt;c32&gt; | - |
| `subcarrier_demap` | Reads the active carriers of every fft step in the order of a frequency interleaver. | `in`: lanes&lt;c32&gt; | `out`: c32, lanes&lt;c32&gt;; `tags`: packets | - |
| `ofdm_demod` | OFDM demodulator: synchronised samples to the soft bits of the active carriers. | `in`: c32 | `out`: f32; `tags`: packets | `fft_size` |
| `subcarrier_map` | Puts symbols on the active carriers of an ifft in the order of a frequency interleaver. | `in`: c32 | `out`: lanes&lt;c32&gt; | `fft_size` |
| `differential_mod` | Multiplies every step of a lane stream by the output step before it, lane by lane: the data become phase steps. | `in`: lanes&lt;c32&gt; | `out`: lanes&lt;c32&gt; | - |
| `ifft` | Inverse fast Fourier transform (ifft) of every step of a lane stream: N carriers in, N samples out. | `in`: lanes&lt;c32&gt; | `out`: lanes&lt;c32&gt; | - |
| `from_lanes` | Writes the steps of a lane stream as a stream of symbols with their guard intervals. | `in`: lanes&lt;c32&gt; | `out`: c32 | `fft_size` |
| `ofdm_mod` | OFDM modulator: soft bits on the active carriers to the samples of the transmission. | `in`: f32 | `out`: c32 | `fft_size` |
| `ofdm_sync` | OFDM synchronisation: corrects the frequency and the sample clock of an OFDM stream and finds the timing of its frames. | `in`: c32 | `out`: c32; `frames`: packets | `fft_size`, `guard_len`, `frame`, `reference` |
| `moving_sum` | Sum or mean of the last length samples (a sliding window), with an optional decimation. | `in`: c32, f32 | `out`: c32, f32 | `length` |
| `band_pulse_detect` | Detects short-range transmissions in every lane of a channelizer and emits their pulse trains as packets. | `in`: lanes&lt;c32&gt; | `out`: packets | - |
| `adsb_parse` | Parses the frames of adsb_decode into aircraft messages as JSON text packets. | `in`: packets | `out`: packets | - |
| `sensor_decode` | Decodes the pulse trains of band_pulse_detect into sensor readings as JSON text packets. | `in`: packets | `out`: packets | - |
| `sensor_encode` | Encodes sensor readings (JSON text packets) into the pulse trains of the sensor devices. | `in`: packets | `out`: packets | - |
| `pulse_key` | Keys a transmitter: pulse train packets to an on-off envelope or FSK soft bits at the clock rate. | `clock`: f32; `trains`: packets | `out`: f32 | - |
| `symbol_map` | Turns soft bits into the points of a constellation (BPSK to 1024-QAM), one sample per symbol. | `in`: f32 | `out`: c32 | - |
| `iq_offset` | Delays the imaginary or the real part of a complex signal against the other part by half a symbol (the offset of OQPSK). | `in`: c32 | `out`: c32 | `samples_per_symbol` |
| `field_demux` | Cuts fields out of every frame of a stream of soft bits. | `a`: f32; `b`: packets | `out`: f32 | `period`, `fields` |
| `bitfield_parse` | Parses the bit fields of byte packets by a description table into JSON text packets. | `in`: packets | `out`: packets | - |
| `frame_clock` | Counts the frames of a transmission from their start packets and fills the gaps. | `in`: packets | `out`: packets | `period` |
| `dab_fic_decode` | Decodes the fast information channel of DAB into the groups of its blocks as JSON text packets. | `a`: f32; `b`: packets | `out`: packets | - |
| `dab_demod` | Synchronises to a DAB ensemble and gives its soft bits and the groups of its fast information channel. | `in`: c32 | `bits`: f32; `fic`: packets | - |
| `qam_acquire` | Estimates the carrier offset of square QAM symbols (4-QAM to 1024-QAM) by the fourth power and optionally turns it out. | `in`: c32 | `out`: c32 | - |
| `qam_frame_encode` | Frames packets, scrambles their bits and modulates them as square QAM (4-QAM to 1024-QAM). | `in`: packets | `out`: c32 | `samples_per_symbol` |
| `qam_frame_decode` | Demodulates square QAM (4-QAM to 1024-QAM) and decodes the packets of the test framing, with a watch at frame level. | `in`: c32 | `out`: packets | `symbol_rate_hz` |
| `pulse_shape` | Shapes complex symbols with a root-raised-cosine pulse (interpolation by samples_per_symbol). | `in`: c32 | `out`: c32 | `samples_per_symbol` |
| `pulse_match` | Filters a complex signal with the root-raised-cosine pulse matched to pulse_shape (the receive filter). | `in`: c32 | `out`: c32 | `symbol_rate_hz` |
| `noise` | Generates white Gaussian noise of standard deviation sigma, one sample per input sample. | `clock`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `scramble` | Multiplies a complex stream by unit phasors from a PRBS key, or removes them (inverse). | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `bit_scramble` | Scrambles a soft-bit stream with a self-synchronizing (multiplicative) scrambler so that it looks random on the air. | `in`: f32 | `out`: f32 | - |
| `bit_descramble` | Undoes bit_scramble: the self-synchronizing (multiplicative) descrambler of a soft-bit stream. | `in`: f32 | `out`: f32 | - |
| `snr_estimate` | Estimates Es/N0 of square QAM symbols (they pass unchanged) or, blind, of a constant-modulus signal. | `in`: c32 | `out`: c32, packets | - |
| `correlate` | Sliding correlation of a complex stream with a PRBS code by FFT fast convolution; the peak marks the end of the code. | `in`: c32 | `out`: c32 | - |
| `puncture` | Punctures the bits of a mother code by a profile of bit patterns or by an index rule. | `in`: f32 | `out`: f32 | - |
| `depuncture` | Puts received soft bits back at their mother-code positions, with 0.0 at every punctured one. | `in`: f32 | `out`: f32 | - |
| `bit_interleave` | Interleaves a soft-bit stream by blocks or by delay lines (convolutional, Forney). | `in`: f32 | `out`: f32 | - |
| `bit_deinterleave` | Undoes bit_interleave: block or delay-line deinterleaving of a soft-bit stream. | `in`: f32 | `out`: f32 | - |
| `viterbi` | Soft-decision Viterbi decoder: blocks of soft bits of a convolutional code to packets of bytes. | `in`: f32 | `out`: packets | - |
| `additive_scramble` | Adds the sequence of a shift register (LFSR) to byte packets or soft bits. | `in`: packets, f32 | `out`: packets, f32 | - |
| `additive_descramble` | Undoes additive_scramble on byte packets or soft bits. | `in`: packets, f32 | `out`: packets, f32 | - |
| `symbol_rate_estimate` | Estimates the symbol rate of a c32 stream from the spectral lines of the power or of a delay product. | `in`: c32 | `out`: packets | - |
| `carrier_estimate` | Estimates the carrier offset of a c32 stream from the spectral line of x^p or of a known tone. | `in`: c32 | `out`: packets | - |
| `constellation_stats` | Measures a constellation after a demodulator: MER, EVM, level, drift, phase noise, clusters. | `in`: c32, lanes&lt;c32&gt; | `out`: packets | - |

| Block | Parameter | Unit | When | Type, range, default | Typical |
| --- | --- | --- | --- | --- | --- |
| `convert` | `format` | - | build | sample format name, no default | cu8 for RTL-SDR, cs16 for HackRF-class devices |
| `convert_out` | `format` | - | build | sample format name, no default | cs8 for HackRF-class transmitters, cs16 for others, rs16 for real PCM |
| `scale` | `gain_db` | dB | runtime | f64, -120 to 40, default 0 | 0 for unity gain, -6 to halve the amplitude |
| `dc_block` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 10 | 10 for a 2.4 MHz receiver |
| `fir` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 15e3 for an audio-bandwidth filter at 48 kHz |
| `fir` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 0.1 times the cutoff |
| `fir` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `fir` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `ddc` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, default 0 | 600e3 for a carrier 600 kHz above the tuner centre |
| `ddc` | `decimation` | - | build | integer, 1 to 1024, no default | 10 to go from 2.4 MHz to 240 kHz |
| `ddc` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 100e3 for FM broadcast; default 0.4 times the output rate |
| `ddc` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the output rate |
| `ddc` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `ddc` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `ddc` | `max_chunk` | samples | build | integer, 1 to 1048576, default 4096 | 4096 |
| `duc` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, default 0 | 600e3 to transmit 600 kHz above the centre |
| `duc` | `interpolation` | - | build | integer, 1 to 1024, no default | 10 to go from 240 kHz to 2.4 MHz |
| `duc` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 100e3 for FM broadcast; default 0.4 times the input rate |
| `duc` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `duc` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `duc` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `duc` | `max_chunk` | samples | build | integer, 1 to 1048576, default 4096 | 4096 |
| `fm_demod` | `deviation_hz` | Hz | build | f64, 1 to 1000000000000, default 75000 | 75e3 for broadcast FM, 5e3 for narrow-band voice |
| `fm_demod` | `deemphasis_us` | us | build | f64, 0 to 1000000, default 50 | 50 in Europe, 75 in North America, 0 to switch off |
| `fm_demod` | `audio_cutoff_hz` | Hz | build | f64, 1 to 1000000000000, default 15000 | 15e3 for broadcast FM |
| `fm_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 1 | 5 to go from 240 kHz to 48 kHz |
| `preemph_limit` | `preemphasis_us` | us | build | f64, 0 to 1000, default 50 | 50 (Europe), 75 (North America), 530 for two-way radio, 0 for none |
| `preemph_limit` | `limit` | - | runtime | f64, 0.1 to 1, default 1 | 1.0 before fm_mod, 0.85 when a filter follows |
| `preemph_limit` | `hold_s` | s | build | f64, 0 to 1, default 0.02 | 0.02 (covers 50 Hz) |
| `preemph_limit` | `release_s` | s | build | f64, 0.001 to 10, default 0.2 | 0.2 |
| `fm_mod` | `deviation_hz` | Hz | runtime | f64, 0 to 1000000000000, default 75000 | 75e3 for FM broadcast, 5e3 for narrow-band voice |
| `fm_stereo_demod` | `deviation_hz` | Hz | build | f64, 1 to 1000000000000, default 75000 | 75e3 for broadcast FM |
| `fm_stereo_demod` | `deemphasis_us` | us | build | f64, 0 to 1000000, default 50 | 50 in Europe, 75 in North America, 0 to switch off |
| `fm_stereo_demod` | `audio_cutoff_hz` | Hz | build | f64, 1 to 16000, default 15000 | 15e3 for broadcast FM |
| `fm_stereo_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 10 | 10 to go from 480 kHz to 48 kHz |
| `fm_stereo_demod` | `stereo` | - | runtime | choice auto / mono, default auto | auto; mono for a weak station |
| `fm_stereo_demod` | `pll_natural_hz` | Hz | build | f64, 1 to 190, default 20 | 20 |
| `resample` | `rate_out_hz` | Hz | build | f64, 1 to 1000000000000, no default | 48000 for audio |
| `resample` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.45 times the lower of the input and output rates |
| `resample` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the lower of the input and output rates |
| `resample` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `resample` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023; 8192 for 48000 to 44100 in the rational mode |
| `resample` | `tunable` | - | build | flag, default false | false; true to follow a drifting clock |
| `resample` | `ppm` | ppm | runtime | f64, -1000 to 1000, default 0 | 0; +100 makes the output rate 100 ppm higher |
| `spectrum` | `fft_size` | - | build | integer, 16 to 65536, default 1024 | 1024; 4096 for finer resolution |
| `spectrum` | `window` | - | build | choice hann / blackman_harris / kaiser, default hann | hann |
| `spectrum` | `kaiser_beta` | - | build | f64, 0 to 50, default 8.6 | 8.6 |
| `spectrum` | `averaging` | - | runtime | integer, 1 to 1024, default 1 | 1; 10 for a smoother display |
| `spectrum` | `interval_samples` | samples | runtime | integer, 1 to 1073741824, no default | default fft_size; fft_size / 2 for 50 % overlap |
| `spectrum_reduce` | `fft_size` | - | build | integer, 1 to 65536, default 1024 | the fft_size of the spectrum (or the bins of the spectrum_reduce) in front |
| `spectrum_reduce` | `bins` | - | build | integer, 1 to 65536, no default | 1000 for a display 1000 pixels wide |
| `spectrum_hold` | `fft_size` | - | build | integer, 1 to 65536, default 1024 | the fft_size of the spectrum (or the bins of the spectrum_reduce) in front |
| `spectrum_smooth` | `fft_size` | - | build | integer, 1 to 65536, default 1024 | the fft_size of the spectrum (or the bins of the spectrum_reduce) in front |
| `spectrum_smooth` | `alpha` | ratio | runtime | f64, 0.000001 to 1, default 0.2 | 0.2; 0.05 for a calm display, 1 for no smoothing |
| `noise_floor` | `fft_size` | - | build | integer, 1 to 65536, default 1024 | the fft_size of the spectrum (or the bins of the spectrum_reduce) in front |
| `noise_floor` | `time_quantile` | ratio | runtime | f64, 0.05 to 0.5, default 0.25 | 0.25 |
| `noise_floor` | `time_frames` | - | runtime | integer, 1 to 65536, default 64 | 64 |
| `noise_floor` | `segment_bins` | - | build | integer, 8 to 65536, default 16 | 16 |
| `noise_floor` | `occupied_db` | dB | runtime | f64, 0.5 to 60, default 6 | 6 |
| `noise_floor` | `bias` | - | build | choice gamma / none, default gamma | gamma for frames of spectrum, none for smoothed, held or reduced frames |
| `emission_detect` | `fft_size` | - | build | integer, 1 to 65536, default 1024 | the fft_size of the spectrum (or the bins of the spectrum_reduce) in front |
| `emission_detect` | `time_quantile` | ratio | runtime | f64, 0.05 to 0.5, default 0.25 | 0.25 |
| `emission_detect` | `time_frames` | - | runtime | integer, 1 to 65536, default 64 | 64 |
| `emission_detect` | `segment_bins` | - | build | integer, 8 to 65536, default 16 | 16 |
| `emission_detect` | `occupied_db` | dB | runtime | f64, 0.5 to 60, default 6 | 6 |
| `emission_detect` | `bias` | - | build | choice gamma / none, default gamma | gamma for frames of spectrum, none for smoothed, held or reduced frames |
| `emission_detect` | `threshold_db` | dB | runtime | f64, 0.5 to 100, default 10 | 10 |
| `emission_detect` | `min_bins` | - | runtime | integer, 1 to 65536, default 3 | 3: a noise peak of a Hann spectrum often spans two bins |
| `emission_detect` | `merge_bins` | - | runtime | integer, 0 to 65536, default 2 | 2 |
| `emission_detect` | `max_emissions` | - | build | integer, 1 to 64, default 16 | 16 |
| `emission_detect` | `level_quantile` | ratio | runtime | f64, 0 to 1, default 0.25 | 0.25 |
| `burst_detect` | `threshold_db` | dB | runtime | f64, 1 to 60, default 10 | 10 |
| `burst_detect` | `hysteresis_db` | dB | runtime | f64, 0 to 60, default 3 | 3 |
| `burst_detect` | `window` | samples | build | integer, 1 to 1024, default 16 | 16 |
| `burst_detect` | `noise_window_s` | s | build | f64, 0.001 to 60, default 0.1 | 0.1 |
| `burst_detect` | `min_duration_s` | s | runtime | f64, 0 to 3600, default 0 | 0 |
| `burst_detect` | `min_gap_s` | s | runtime | f64, 0 to 3600, default 0 | 0 |
| `burst_detect` | `max_duration_s` | s | build | f64, 0.000001 to 3600, default 1 | 1 |
| `burst_detect` | `output` | - | build | choice records / pulses, default records | records |
| `burst_detect` | `train_gap_s` | s | build | f64, 0.000001 to 10, default 0.01 | 0.01 |
| `burst_detect` | `max_pulses` | - | build | integer, 1 to 65536, default 1200 | 1200 |
| `burst_detect` | `center_hz` | Hz | build | f64, -1000000000000 to 1000000000000, default 0 | 433920000 |
| `signal_stats` | `interval_s` | s | build | f64, 0 to 86400, default 1 | 1 |
| `signal_stats` | `level_rate_hz` | Hz | build | f64, 0 to 1000, default 25 | 25: a level bar |
| `signal_stats` | `period_points` | - | build | integer, 64 to 4096, default 1024 | 1024 |
| `signal_stats` | `clip_level` | ratio | runtime | f64, 0.5 to 1, default 0.99 | 0.99 for 8-bit inputs (both extremes of cu8, ±0.996; -1.0 and ±0.992 of cs8), 0.9999 for 16-bit |
| `signal_stats` | `duty_db` | dB | runtime | f64, 0.1 to 60, default 10 | 10 |
| `interval_stats` | `tolerance` | ratio | runtime | f64, 0.02 to 0.5, default 0.2 | 0.2 |
| `interval_stats` | `unit_tolerance` | ratio | runtime | f64, 0.02 to 0.4, default 0.15 | 0.15 |
| `interval_stats` | `min_count` | - | runtime | integer, 1 to 1000, default 2 | 2 |
| `interval_stats` | `max_pairs` | - | build | integer, 2 to 65536, default 1200 | 1200 |
| `histogram` | `bins` | - | build | integer, 16 to 4096, default 256 | 256 |
| `histogram` | `min` | - | build | f64, -340282346638528860000000000000000000000 to 340282346638528860000000000000000000000, default -1 | -1 |
| `histogram` | `max` | - | build | f64, -340282346638528860000000000000000000000 to 340282346638528860000000000000000000000, default 1 | 1 |
| `histogram` | `window` | samples | build | integer, 64 to 1099511627776, default 65536 | 65536 |
| `histogram` | `decay` | ratio | runtime | f64, 0 to 0.999, default 0 | 0; 0.5 to follow a slow change |
| `histogram` | `smooth` | - | runtime | integer, 0 to 8, default 1 | 1 |
| `histogram` | `max_modes` | - | runtime | integer, 1 to 16, default 8 | 8 |
| `histogram` | `min_height` | ratio | runtime | f64, 0 to 1, default 0.05 | 0.05 |
| `histogram` | `min_prominence` | ratio | runtime | f64, 0 to 1, default 0.25 | 0.25 |
| `squelch` | `threshold_db` | dB | runtime | f64, -150 to 0, default -40 | -40 for a strong local signal, -55 for weak signals |
| `squelch` | `hysteresis_db` | dB | runtime | f64, 0 to 40, default 3 | 3 |
| `squelch` | `tau_s` | s | build | f64, 0.000001 to 100, default 0.01 | 0.01 at 48 kHz |
| `agc` | `reference_db` | dB | runtime | f64, -30 to 0, default -6 | -6 (output amplitude 0.5) |
| `agc` | `attack_s` | s | runtime | f64, 0.000001 to 100, default 0.005 | 0.005 for SSB, 0.1 for AM |
| `agc` | `release_s` | s | runtime | f64, 0.000001 to 100, default 0.2 | 0.2 for SSB, 0.5 for AM |
| `agc` | `min_gain_db` | dB | runtime | f64, -40 to 90, default -20 | -20 |
| `agc` | `max_gain_db` | dB | runtime | f64, -40 to 90, default 60 | 60 |
| `agc` | `initial_gain_db` | dB | build | f64, -40 to 90, default 0 | 0 |
| `am_demod` | `dc_cutoff_hz` | Hz | build | f64, 0 to 1000000000000, default 30 | 30 for broadcast, 0 to switch off |
| `am_demod` | `audio_cutoff_hz` | Hz | build | f64, 1 to 1000000000000, default 5000 | 5e3 for broadcast, 2.5e3 for airband voice |
| `am_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 1 | 1 at 48 kHz, 6 with audio_cutoff_hz 2500 to go to 8 kHz |
| `ssb_demod` | `sideband` | - | runtime | choice usb / lsb, default usb | usb; lsb for amateur radio below 10 MHz |
| `ssb_demod` | `low_hz` | Hz | build | f64, 0 to 1000000000000, default 300 | 300 for voice |
| `ssb_demod` | `high_hz` | Hz | build | f64, 0 to 1000000000000, default 3000 | 3000 for voice |
| `ssb_demod` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 200 | 200 |
| `ssb_demod` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `ssb_demod` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `ssb_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 1 | 1 at 48 kHz, 6 to go to 8 kHz |
| `biquad` | `response` | - | build | choice lowpass / highpass / bandpass / notch, default lowpass | lowpass for hiss, highpass to remove a sub-tone, notch for a whistle |
| `biquad` | `cutoff_hz` | Hz | runtime | f64, 0.000001 to 1000000000000, no default | 4000 for an AM audio low-pass, 300 to remove CTCSS |
| `biquad` | `order` | - | build | integer, 2 to 8, default 2 | 4 |
| `biquad` | `q` | - | runtime | f64, 0.001 to 1000, default 0.7071 | 2 for a band-pass, 10 for a narrow notch |
| `halfband_decimate` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `halfband_decimate` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `halfband_decimate` | `max_taps` | - | build | integer, 3 to 65536, default 1023 | 1023 |
| `real_to_iq` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `real_to_iq` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `real_to_iq` | `max_taps` | - | build | integer, 3 to 65536, default 1023 | 1023 |
| `quad_demod` | `deviation_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 75000 | 75e3 for broadcast FM, 5e3 for narrow-band voice |
| `deemphasis` | `tau_us` | us | build | f64, 1 to 10000, default 50 | 50 in Europe, 75 in North America |
| `rotate` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, no default | -600e3 to bring a carrier 600 kHz above the tuner centre to 0 Hz |
| `decimate` | `factor` | - | build | integer, 1 to 1024, no default | 10 to go from 2.4 MHz to 240 kHz |
| `decimate` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 100e3 for FM broadcast; default 0.4 times the output rate |
| `decimate` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the output rate |
| `decimate` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `decimate` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `interpolate` | `factor` | - | build | integer, 1 to 1024, no default | 10 to go from 240 kHz to 2.4 MHz |
| `interpolate` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.4 times the input rate |
| `interpolate` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `interpolate` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `interpolate` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `delay` | `samples` | samples | build | integer, 0 to 65536, no default | 63 to match the group delay of a 127-tap linear-phase filter |
| `nco` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, no default | 19e3 for the stereo pilot at 192 kHz |
| `nco` | `harmonic` | - | build | integer, 1 to 8, default 1 | 1; 2 for the 38 kHz subcarrier of a 19 kHz pilot |
| `nco` | `phase_turns` | - | build | f64, 0 to 1, default 0 | 0; 0.25 starts at +j |
| `stereo_pll` | `pilot_hz` | Hz | build | f64, 1 to 1000000000000, default 19000 | 19e3 for broadcast FM |
| `stereo_pll` | `natural_hz` | Hz | build | f64, 1 to 190, default 20 | 20 |
| `stereo_pll` | `pilot_level` | - | build | f64, 0.000001 to 1, default 0.1 | 0.1; for Q15 0.1 times the scale of the discriminator output |
| `stereo_pll` | `stereo` | - | runtime | choice auto / mono, default auto | auto; mono for a weak station |
| `noise_blank` | `threshold_db` | dB | runtime | f64, 6 to 40, default 15 | 15; lower blanks weaker impulses but also signal peaks |
| `noise_blank` | `tau_s` | s | build | f64, 0.001 to 1, default 0.01 | 0.01 |
| `noise_blank` | `hold_s` | s | build | f64, 0 to 0.01, default 0 | 0 |
| `noise_blank` | `lookahead_s` | s | build | f64, 0 to 0.001, default 0.00001 | 0.00001 |
| `auto_notch` | `taps` | - | build | integer, 8 to 256, default 32 | 32 at 8 to 12 kHz |
| `auto_notch` | `delay` | samples | build | integer, 1 to 64, default 8 | 8 |
| `auto_notch` | `mu` | - | runtime | f64, 0.0001 to 0.1, default 0.01 | 0.01; 0.001 for slow, gentle adaptation |
| `am_mod` | `carrier` | - | build | f64, 0 to 1, default 0.5 | 0.5, so that carrier (1 + depth) stays at most 1 |
| `am_mod` | `depth` | - | runtime | f64, 0 to 1, default 0.8 | 0.8; 0 sends the bare carrier, 1 is 100 % modulation |
| `ssb_mod` | `sideband` | - | runtime | choice usb / lsb, default usb | usb; lsb for amateur radio below 10 MHz |
| `ssb_mod` | `low_hz` | Hz | build | f64, 0 to 1000000000000, default 300 | 300 for voice |
| `ssb_mod` | `high_hz` | Hz | build | f64, 0 to 1000000000000, default 3000 | 3000 for voice |
| `ssb_mod` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 200 | 200 |
| `ssb_mod` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `ssb_mod` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `fm_stereo_mod` | `pilot_hz` | Hz | build | f64, 18000 to 20000, default 19000 | 19000 (broadcast) |
| `fm_stereo_mod` | `main` | - | build | f64, 0 to 1, default 0.9 | 0.9 (with pilot 0.09: peak 0.99) |
| `fm_stereo_mod` | `pilot` | - | runtime | f64, 0 to 0.2, default 0.09 | 0.09 (9 % of the deviation), 0 for mono |
| `frame_encode` | `preamble_bytes` | - | build | integer, 0 to 32, default 4 | 4; more for receivers that need time to settle |
| `frame_encode` | `idle` | - | build | choice zero / preamble / pn9, default zero | zero; preamble to keep a receiver's clock recovery busy; pn9 for QAM and PSK receivers |
| `frame_encode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `frame_decode` | `max_sync_errors` | - | build | integer, 0 to 4, default 0 | 0 for clean links, 2 for noisy ones |
| `frame_decode` | `emit_bad` | - | build | flag, default false | false; true to count or inspect damaged frames |
| `frame_decode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `frame_decode` | `rotations` | - | build | choice normal / both / four, default normal | normal; both behind a coherent BPSK psk_demod, four behind QPSK or qam_demod |
| `frame_decode` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qpsk | qpsk; qam16 to qam1024 behind qam_demod |
| `symbol_sync` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 1187.5 for RDS, 9600 for packet radio |
| `symbol_sync` | `ted` | - | build | choice gardner / mm, default gardner | gardner; mm at 2 samples per symbol with a locked carrier |
| `symbol_sync` | `loop_bw` | - | build | f64, 0.0001 to 0.1, default 0.01 | 0.01; 0.005 for weak signals, 0.02 for fast acquisition |
| `symbol_sync` | `damping` | - | build | f64, 0.1 to 4, default 0.7071 | 0.7071 |
| `symbol_sync` | `max_deviation` | - | build | f64, 0 to 0.05, default 0.005 | 0.005 (5000 ppm) |
| `symbol_sync` | `ted_gain` | - | build | f64, 0.000001 to 1000000, default 1 | 1.0 (the detector slope per symbol: about 1.08 for gardner and 1.78 for mm on a raised-cosine 0.35 input of amplitude 1) |
| `symbol_demap` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024 / real / fsk4, default bpsk | bpsk; real after an FSK discriminator, qpsk for QPSK, fsk4 for 4-FSK, 8psk for 8PSK, qam16 to qam1024 for QAM |
| `symbol_demap` | `scale` | - | runtime | f64, 0.000000001 to 1000000000, default 1 | 1.0; 2 / sigma^2 for log-likelihood ratios |
| `symbol_demap` | `bit_order` | - | build | choice interleaved / planar, default interleaved | interleaved; planar for DAB |
| `symbol_demap` | `planar_block` | - | build | integer, 0 to 65536, default 0 | 0; the active carriers of an OFDM symbol with planar |
| `symbol_demap` | `invert` | - | build | flag, default false | false; true where the bit 0 is the positive level |
| `fsk_mod` | `levels` | - | build | integer, 2 to 4, default 2 | 2; 4 for M17 and DMR |
| `fsk_mod` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8; 4 before a duc |
| `fsk_mod` | `deviation_hz` | Hz | runtime | f64, 0 to 1000000000000, no default | symbol rate / 2 for 2-FSK with h = 1, symbol rate / 4 for GMSK |
| `fsk_mod` | `bt` | - | build | f64, 0 to 1, default 0 | 0 for FSK, 0.5 for GFSK and GMSK, 0.3 for GSM |
| `fsk_mod` | `span` | - | build | integer, 2 to 8, default 4 | 4 |
| `fsk_demod` | `levels` | - | build | integer, 2 to 4, default 2 | 2; 4 for M17 and DMR |
| `fsk_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 50000 for a GFSK packet link, 4800 for M17 |
| `fsk_demod` | `deviation_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | the deviation of the transmitter (its outer frequencies) |
| `fsk_demod` | `loop_bw` | - | build | f64, 0.0001 to 0.1, default 0.01 | 0.01; 0.005 for weak signals, 0.02 for fast acquisition |
| `afc` | `time_constant_s` | s | build | f64, 0.000001 to 1000000, default 0.5 | 0.5; 0.05 for fast acquisition |
| `afc` | `max_offset_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 20000 for 20 ppm at 868 MHz |
| `afc` | `hold` | - | runtime | flag, default false | false; true while a packet is received |
| `afc` | `carrier_hz` | Hz | build | f64, 0 to 1000000000000, default 0 | 868e6; 0 when the RF frequency is not known |
| `costas` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk; the constellation of the transmitter |
| `costas` | `loop_bw` | - | build | f64, 0.0001 to 0.2, default 0.02 | 0.02; 0.005 for weak signals, 0.05 for fast acquisition |
| `costas` | `damping` | - | build | f64, 0.1 to 4, default 0.7071 | 0.7071 |
| `costas` | `max_offset` | - | build | f64, 0 to 0.25, default 0.05 | 0.05 (5 % of the symbol rate) |
| `psk_mod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk, qpsk or 8psk (qam16 and qam64 are refused: qam_mod) |
| `psk_mod` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `psk_mod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `psk_mod` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `psk_mod` | `differential` | - | build | flag, default false | false; true for a receiver without carrier recovery |
| `psk_mod` | `variant` | - | build | choice plain / pi4 / offset, default plain | plain; pi4 for pi/4-DQPSK (TETRA), offset for OQPSK (IEEE 802.15.4) |
| `psk_demod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk, qpsk or 8psk (qam16 and qam64 are refused: qam_mod) |
| `psk_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 for 50 kbit/s QPSK |
| `psk_demod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `psk_demod` | `span` | - | build | integer, 4 to 32, default 10 | 10 |
| `psk_demod` | `differential` | - | build | flag, default false | false; true for differentially coded signals (no carrier loop) |
| `psk_demod` | `sync_bw` | - | build | f64, 0.0001 to 0.1, default 0.005 | 0.005; up to 0.01 for a faster acquisition |
| `psk_demod` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.02 | 0.02; wider for large frequency offsets |
| `psk_demod` | `max_offset` | - | build | f64, 0 to 0.25, default 0.05 | 0.05; above the largest carrier offset in cycles per symbol |
| `psk_demod` | `variant` | - | build | choice plain / pi4 / offset, default plain | plain; pi4 for pi/4-DQPSK (TETRA), offset for OQPSK (IEEE 802.15.4) |
| `psk_demod` | `equalizer_taps` | - | build | integer, 0 to 63, default 0 | 0 (off); 11 to 15 against multipath |
| `psk_demod` | `equalizer_feedback_taps` | - | build | integer, 0 to 63, default 0 | 0 (linear); 5 for channels with deep spectral nulls |
| `qam_mod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_mod` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `qam_mod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `qam_mod` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `qam_demod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 |
| `qam_demod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `qam_demod` | `span` | - | build | integer, 4 to 32, default 10 | 10 (the span of the transmitter) |
| `qam_demod` | `equalizer_taps` | - | build | integer, 0 to 63, default 11 | 11; 15 against stronger multipath |
| `qam_demod` | `sync_bw` | - | build | f64, 0.0001 to 0.1, no default | the default of the constellation; up to 0.01 for a faster acquisition |
| `qam_demod` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.0025 | 0.0025; wider for phase noise |
| `rds_demod` | `sync_bw` | - | build | f64, 0.0001 to 0.1, default 0.01 | 0.01 |
| `rds_demod` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.01 | 0.01 |
| `rds_decode` | `emit_bad` | - | build | flag, default false | false; true to see damaged groups |
| `rds_decode` | `max_bad` | - | build | integer, 0 to 50, default 10 | 10 |
| `hdlc_decode` | `nrzi` | - | build | flag, default true | true for AX.25 and APRS |
| `hdlc_decode` | `emit_bad` | - | build | flag, default false | false; true to count or inspect damaged frames |
| `hdlc_encode` | `nrzi` | - | build | flag, default true | true for AX.25 and APRS |
| `hdlc_encode` | `preamble_flags` | - | build | integer, 1 to 1024, default 32 | 32 (about 210 ms at 1200 Bd); more for slow receivers |
| `hdlc_encode` | `tail_flags` | - | build | integer, 1 to 64, default 4 | 4 |
| `ook_mod` | `samples_per_symbol` | - | build | integer, 1 to 4096, no default | 500 for 2000 bit/s at 1 MHz |
| `ook_mod` | `level` | - | build | f64, 0 to 1, default 0.9 | 0.9 |
| `ook_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 2000 for a 433 MHz sensor |
| `ook_demod` | `track_symbols` | - | build | integer, 1 to 100000, default 32 | 32; 8 for short bursts |
| `adsb_decode` | `min_snr_db` | dB | build | f64, 0 to 60, default 6 | 6; 10 to suppress weak and false preambles |
| `equalize` | `taps` | - | build | integer, 3 to 63, default 11 | 11; 15 to 21 for long echoes |
| `equalize` | `feedback_taps` | - | build | integer, 0 to 63, default 0 | 0; 3 to 5 for channels with deep spectral nulls |
| `equalize` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qpsk | qpsk; the constellation of the transmitter |
| `equalize` | `mu_cma` | - | runtime | f64, 0.00001 to 1, no default | the default of the constellation |
| `equalize` | `mu_dd` | - | runtime | f64, 0.00001 to 1, default 0.02 | 0.02 |
| `equalize` | `cma_symbols` | - | build | integer, 0 to 4294967295, no default | the default of the constellation; 0 for decision mode only, 4294967295 for the blind mode only |
| `equalize` | `phase_bw` | - | build | f64, 0 to 0.2, default 0.02 | 0.02; 0 without a carrier loop after it or for differential detection |
| `rds_encode` | `pi` | - | build | integer, 0 to 65535, no default | 53539 (0xD123) |
| `rds_encode` | `pty` | - | build | integer, 0 to 31, default 0 | 0 (none), 10 (pop music) |
| `rds_encode` | `tp` | - | build | flag, default false | false |
| `fm_stereo_rds_mod` | `pilot_hz` | Hz | build | f64, 18000 to 20000, default 19000 | 19000 (broadcast) |
| `fm_stereo_rds_mod` | `main` | - | build | f64, 0 to 1, default 0.87 | 0.87 (with pilot 0.09 and rds 0.04: sum 1.0, peak about 1.002) |
| `fm_stereo_rds_mod` | `pilot` | - | runtime | f64, 0 to 0.2, default 0.09 | 0.09 (9 % of the deviation), 0 for mono |
| `fm_stereo_rds_mod` | `rds` | - | runtime | f64, 0 to 0.2, default 0.04 | 0.04 (4 % of the deviation, about 3 kHz) |
| `morse_encode` | `wpm` | - | build | f64, 5 to 60, default 20 | 20 |
| `morse_encode` | `char_wpm` | - | build | f64, 0 to 100, default 0 | 0 (same as wpm); 18 with wpm 10 for Farnsworth timing |
| `morse_encode` | `rise_ms` | - | build | f64, 0 to 50, default 5 | 5 |
| `morse_decode` | `wpm` | - | build | f64, 5 to 60, default 20 | 20; near the speed of the sender |
| `morse_decode` | `wpm_max` | - | build | f64, 5 to 100, default 40 | 40 |
| `morse_decode` | `threshold` | - | build | f64, 0 to 1000000, default 0 | 0 (adaptive); a fixed level for a known signal |
| `channelize` | `channels` | - | build | integer, 4 to 256, default 16 | 16 |
| `channelize` | `taps_per_branch` | - | build | integer, 4 to 32, default 8 | 8 for 0.5 / 1.0, 24 for 0.4 / 0.6 |
| `channelize` | `passband` | ratio | build | f64, 0.000001 to 1.5, default 0.5 | 0.5 (search grid), 0.4 (channel plan) |
| `channelize` | `stopband` | ratio | build | f64, 0.000001 to 1.5, default 1 | 1.0 (search grid), 0.6 (channel plan) |
| `channelize` | `attenuation_db` | dB | build | f64, 20 to 120, default 60 | 60 |
| `channel_select` | `channel` | - | build | integer, any value, no default | 0 (the centre channel), -1 the channel below |
| `to_lanes` | `fft_size` | samples | build | integer, 16 to 65536, no default | 2048 |
| `to_lanes` | `guard` | - | build | choice cp / zp / none, default cp | cp |
| `to_lanes` | `guard_len` | samples | build | integer, 0 to 65536, default 0 | fft_size / 4 |
| `to_lanes` | `frame` | - | build | list of `{len, keep}`, default empty | empty by default; a dropped null symbol, then the kept symbols |
| `to_lanes` | `window_offset` | samples | runtime | integer, -65536 to 0, default 0 | 0; -guard_len / 2 with a cyclic prefix and echoes |
| `to_lanes` | `frame_start` | samples | runtime | integer, 0 to 9223372036854775807, default 0 | 0; written by a synchroniser |
| `fft` | `shift` | - | build | flag, default false | false; true for a display from the lowest to the highest frequency |
| `fft` | `scale` | - | build | choice none / unitary / inverse, default none | none |
| `differential_demod` | `lag` | samples | build | integer, 1 to 65536, default 1 | 1; fft_size to compare a cyclic prefix with the end of its symbol |
| `differential_demod` | `reset_on_frame` | - | build | flag, default false | false; true when every frame begins with a reference symbol |
| `subcarrier_demap` | `output` | - | build | choice stream / lanes, default stream | stream |
| `subcarrier_demap` | `active` | - | build | list of `[first, last]`, default empty | empty by default, all carriers; [[-26, 26]] |
| `subcarrier_demap` | `skip_dc` | - | build | flag, default true | true |
| `subcarrier_demap` | `permutation` | - | build | none / bit_reverse / `{table: [...]}` / `{lcg: {a, c, modulus, keep_min, keep_max, skip}}`, default none | none by default; the frequency interleaver of the transmission |
| `ofdm_demod` | `fft_size` | samples | build | integer, 16 to 65536, no default | 2048 |
| `ofdm_demod` | `guard` | - | build | choice cp / zp / none, default cp | cp |
| `ofdm_demod` | `guard_len` | samples | build | integer, 0 to 65536, default 0 | fft_size / 4 |
| `ofdm_demod` | `frame` | - | build | list of `{len, keep}`, default empty | empty by default; a dropped null symbol, then the kept symbols |
| `ofdm_demod` | `window_offset` | samples | runtime | integer, -65536 to 0, default 0 | 0; -guard_len / 2 with a cyclic prefix and echoes |
| `ofdm_demod` | `frame_start` | samples | runtime | integer, 0 to 9223372036854775807, default 0 | 0; written by a synchroniser |
| `ofdm_demod` | `fft_scale` | - | build | choice none / unitary / inverse, default none | none |
| `ofdm_demod` | `equalize` | - | build | choice differential / none, default differential | differential |
| `ofdm_demod` | `active` | - | build | list of `[first, last]`, default empty | empty by default, all carriers; [[-26, 26]] |
| `ofdm_demod` | `skip_dc` | - | build | flag, default true | true |
| `ofdm_demod` | `permutation` | - | build | none / bit_reverse / `{table: [...]}` / `{lcg: {a, c, modulus, keep_min, keep_max, skip}}`, default none | none by default; the frequency interleaver of the transmission |
| `ofdm_demod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | qpsk with equalize differential |
| `ofdm_demod` | `soft_scale` | - | runtime | f64, 0.000000001 to 1000000000, default 1 | 1.0; 2 / sigma^2 for log-likelihood ratios |
| `ofdm_demod` | `bit_order` | - | build | choice interleaved / planar, default interleaved | interleaved; planar for DAB |
| `ofdm_demod` | `planar_block` | - | build | integer, 0 to 65536, default 0 | 0; the active carriers of an OFDM symbol with planar |
| `ofdm_demod` | `invert` | - | build | flag, default false | false; true where the bit 0 is the positive level |
| `subcarrier_map` | `fft_size` | samples | build | integer, 16 to 65536, no default | 2048 |
| `subcarrier_map` | `active` | - | build | list of `[first, last]`, default empty | empty by default, all carriers; [[-26, 26]] |
| `subcarrier_map` | `skip_dc` | - | build | flag, default true | true |
| `subcarrier_map` | `permutation` | - | build | none / bit_reverse / `{table: [...]}` / `{lcg: {a, c, modulus, keep_min, keep_max, skip}}`, default none | none by default; the frequency interleaver of the transmission |
| `subcarrier_map` | `frame_len` | - | build | integer, 0 to 65536, default 0 | 0; the symbols with data of a transmission frame |
| `differential_mod` | `start` | - | build | choice ones / reference, default ones | ones; reference for a transmission whose frames begin with a reference symbol |
| `differential_mod` | `reference` | - | build | list of `[re, im]`, default empty | empty by default; the reference symbol of the transmission, one value per lane |
| `ifft` | `shift` | - | build | flag, default false | false; true for carriers from the lowest to the highest frequency |
| `ifft` | `scale` | - | build | choice none / unitary / inverse, default inverse | inverse |
| `from_lanes` | `fft_size` | samples | build | integer, 16 to 65536, no default | 2048 |
| `from_lanes` | `guard` | - | build | choice cp / zp / none, default cp | cp |
| `from_lanes` | `guard_len` | samples | build | integer, 0 to 65536, default 0 | fft_size / 4 |
| `from_lanes` | `frame` | - | build | list of `{len, keep}`, default empty | empty by default; a dropped null symbol, then the kept symbols |
| `from_lanes` | `window_len` | samples | build | integer, 0 to 65536, default 0 | 0; guard_len / 16 for less power beside the channel |
| `ofdm_mod` | `fft_size` | samples | build | integer, 16 to 65536, no default | 2048 |
| `ofdm_mod` | `guard` | - | build | choice cp / zp / none, default cp | cp |
| `ofdm_mod` | `guard_len` | samples | build | integer, 0 to 65536, default 0 | fft_size / 4 |
| `ofdm_mod` | `frame` | - | build | list of `{len, keep}`, default empty | empty by default; a dropped null symbol, then the kept symbols |
| `ofdm_mod` | `window_len` | samples | build | integer, 0 to 65536, default 0 | 0; guard_len / 16 for less power beside the channel |
| `ofdm_mod` | `scale` | - | build | choice none / unitary / inverse, default inverse | inverse |
| `ofdm_mod` | `modulation` | - | build | choice differential / coherent, default differential | differential |
| `ofdm_mod` | `start` | - | build | choice ones / reference, default ones | ones; reference for a transmission whose frames begin with a reference symbol |
| `ofdm_mod` | `reference` | - | build | list of `[re, im]`, default empty | empty by default; the reference symbol of the transmission, one value per lane |
| `ofdm_mod` | `active` | - | build | list of `[first, last]`, default empty | empty by default, all carriers; [[-26, 26]] |
| `ofdm_mod` | `skip_dc` | - | build | flag, default true | true |
| `ofdm_mod` | `permutation` | - | build | none / bit_reverse / `{table: [...]}` / `{lcg: {a, c, modulus, keep_min, keep_max, skip}}`, default none | none by default; the frequency interleaver of the transmission |
| `ofdm_mod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | qpsk with modulation differential |
| `ofdm_mod` | `bit_order` | - | build | choice interleaved / planar, default interleaved | interleaved; planar for DAB |
| `ofdm_mod` | `planar_block` | - | build | integer, 0 to 65536, default 0 | 0; the active carriers of an OFDM symbol with planar |
| `ofdm_mod` | `invert` | - | build | flag, default false | false; true for a mapping whose bit 0 is the positive level |
| `ofdm_sync` | `fft_size` | samples | build | integer, 16 to 65536, no default | 2048 |
| `ofdm_sync` | `guard_len` | samples | build | integer, 1 to 65536, no default | fft_size / 4 |
| `ofdm_sync` | `frame` | - | build | list of `{len, keep}`, default empty | a dropped null symbol, then the kept symbols; the first kept one is the reference |
| `ofdm_sync` | `reference` | - | build | list of `[re, im]`, default empty | the phase reference symbol of the transmission, one value per lane |
| `ofdm_sync` | `null_ratio_db` | dB | runtime | f64, -40 to -0.5, default -3 | -3 |
| `ofdm_sync` | `guard_threshold` | ratio | runtime | f64, 0.05 to 1, default 0.5 | 0.5 |
| `ofdm_sync` | `max_integer_offset` | - | runtime | integer, 1 to 32767, default 32 | 32 carriers |
| `ofdm_sync` | `path_threshold_db` | dB | runtime | f64, -40 to 0, default -10 | -10 |
| `ofdm_sync` | `guard_margin` | samples | runtime | integer, 0 to 32768, default 32 | 32 |
| `ofdm_sync` | `freq_loop_gain` | ratio | runtime | f64, 0.01 to 1, default 0.5 | 0.5 |
| `ofdm_sync` | `clock_loop_gain` | ratio | runtime | f64, 0.01 to 1, default 0.5 | 0.5 |
| `ofdm_sync` | `lock_ratio_db` | dB | runtime | f64, 0 to 40, default 12 | 12 |
| `ofdm_sync` | `max_misses` | - | runtime | integer, 1 to 255, default 3 | 3 |
| `moving_sum` | `length` | samples | build | integer, 1 to 65536, no default | the length of the pattern to integrate, for example a guard interval |
| `moving_sum` | `output` | - | build | choice sum / mean, default sum | sum |
| `moving_sum` | `decimation` | ratio | build | integer, 1 to 65536, default 1 | 1 |
| `band_pulse_detect` | `modulation` | - | build | choice ook / fsk / auto, default auto | auto |
| `band_pulse_detect` | `min_snr_db` | dB | runtime | f64, 0 to 60, default 9 | 9 |
| `band_pulse_detect` | `min_pulse_us` | us | build | f64, 0.1 to 100000, default 40 | 40 |
| `band_pulse_detect` | `max_gap_ms` | - | build | f64, 0.01 to 10000, default 10 | 10 |
| `band_pulse_detect` | `gap_ratio` | - | build | f64, 1 to 1000, default 10 | 10 |
| `band_pulse_detect` | `max_pulses` | - | build | integer, 1 to 65536, default 1200 | 1200 |
| `band_pulse_detect` | `center_hz` | Hz | build | f64, -1000000000000 to 1000000000000, default 0 | 433920000 |
| `adsb_parse` | `ref_lat` | - | build | f64, -90 to 90, default 0 | 0 (off); the receiver latitude in degrees, north positive |
| `adsb_parse` | `ref_lon` | - | build | f64, -180 to 180, default 0 | 0 (off); the receiver longitude in degrees, east positive |
| `adsb_parse` | `max_age_s` | s | build | f64, 0.001 to 3600, default 10 | 10; an aircraft moves little in that time |
| `sensor_decode` | `decoders` | - | build | integer, 1 to 65535, default 65535 | 65535 (all); bit 0 wh2, 1 nexus, 2 oregon_v21, 3 wh1080, 4 lacrosse_tx29, 5 bresser_3ch, 6 lacrosse_tx35, 7 ecowitt, 8 wh55, 9 wh51, 10 wn34, 11 wh31e, 12 wh45, 13 ws80, 14 ws90, 15 ws85 |
| `sensor_decode` | `merge_s` | s | build | f64, 0 to 3600, default 2 | 2; the time a sender needs for its repeats |
| `sensor_decode` | `emit_unknown` | - | build | flag, default false | false; true to analyse a new device |
| `sensor_decode` | `center_hz` | Hz | build | integer, 0 to 4000000000, default 0 | 433920000; 0 writes the offset from the band centre |
| `sensor_encode` | `repeats` | - | build | integer, 0 to 64, default 0 | 0 (the figure of the device); 22 for bresser_3ch, 3 for wh2 |
| `pulse_key` | `guard_us` | us | build | integer, 0 to 1000000, default 20000 | 20000; longer than the repeat gap of the devices (8000) |
| `pulse_key` | `mode` | - | build | choice ook / fsk, default ook | ook; fsk for the 868 MHz sensors (lacrosse_tx29, lacrosse_tx35) |
| `symbol_map` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk; qpsk, 8psk or qam16 to qam1024 for more bits per symbol |
| `symbol_map` | `differential` | - | build | flag, default false | false; true for a receiver without carrier recovery |
| `symbol_map` | `variant` | - | build | choice plain / pi4, default plain | plain; pi4 for pi/4-DQPSK (TETRA) |
| `symbol_map` | `invert` | - | build | flag, default false | false; true for a mapping whose bit 0 is the positive level |
| `symbol_map` | `bit_order` | - | build | choice interleaved / planar, default interleaved | interleaved; planar for DAB |
| `symbol_map` | `planar_block` | - | build | integer, 0 to 65536, default 0 | 0; the active carriers of an OFDM symbol with planar |
| `iq_offset` | `samples_per_symbol` | - | build | integer, 2 to 1024, no default | 8 (the samples per symbol of the modulator) |
| `iq_offset` | `part` | - | build | choice imag / real, default imag | imag in a transmitter, real in a receiver |
| `field_demux` | `period` | samples | build | integer, 1 to 1073741824, no default | the soft bits of a transmission frame |
| `field_demux` | `fields` | - | build | list of `{name, offset, length, every}`, default empty | one field or one per part of the frame |
| `field_demux` | `offset` | samples | runtime | integer, 0 to 1073741824, default 0 | 0; the start of a sub-channel in its part of the frame |
| `field_demux` | `length` | samples | runtime | integer, 0 to 1073741824, default 0 | 0 (off); the size of a sub-channel |
| `bitfield_parse` | `table` | - | build | choice dab_fib, default dab_fib | the table of the transmission |
| `frame_clock` | `period` | - | build | f64, 1 to 1000000000000, no default | the length of a transmission frame |
| `frame_clock` | `counters` | - | build | list of `{name, modulo}`, default empty | empty by default; the counters of the transmission, the slowest first |
| `frame_clock` | `step` | - | build | integer, 1 to 65536, default 1 | 1; the units that a frame counts |
| `frame_clock` | `max_misses` | - | runtime | integer, 0 to 1000, default 10 | 10 |
| `frame_clock` | `count` | - | runtime | integer, 0 to 9223372036854775807, default 0 | the count that the last frame carried |
| `dab_demod` | `fic` | - | build | flag, default true | true |
| `dab_demod` | `null_ratio_db` | dB | runtime | f64, -40 to -0.5, default -3 | -3 |
| `dab_demod` | `max_integer_offset` | - | runtime | integer, 1 to 32767, default 32 | 32 carriers |
| `dab_demod` | `path_threshold_db` | dB | runtime | f64, -40 to 0, default -10 | -10 |
| `dab_demod` | `guard_margin` | samples | runtime | integer, 0 to 32768, default 32 | 32 |
| `dab_demod` | `freq_loop_gain` | ratio | runtime | f64, 0.01 to 1, default 0.5 | 0.5 |
| `dab_demod` | `clock_loop_gain` | ratio | runtime | f64, 0.01 to 1, default 0.5 | 0.5 |
| `dab_demod` | `lock_ratio_db` | dB | runtime | f64, 0 to 40, default 12 | 12 |
| `dab_demod` | `max_misses` | - | runtime | integer, 1 to 255, default 3 | 3 |
| `qam_acquire` | `correct` | - | build | flag, default false | false behind a receiver that takes the estimate; true in front of a costas |
| `qam_frame_encode` | `preamble_bytes` | - | build | integer, 0 to 32, default 4 | 4; more for receivers that need time to settle |
| `qam_frame_encode` | `idle` | - | build | choice zero / preamble / pn9, default zero | zero; preamble to keep a receiver's clock recovery busy; pn9 for QAM and PSK receivers |
| `qam_frame_encode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `qam_frame_encode` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_frame_encode` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `qam_frame_encode` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `qam_frame_encode` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `qam_frame_encode` | `scrambler` | - | build | choice multiplicative / none, default multiplicative | multiplicative; none for a link to a receiver without the descrambler |
| `qam_frame_encode` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `qam_frame_decode` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_frame_decode` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 |
| `qam_frame_decode` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `qam_frame_decode` | `span` | - | build | integer, 4 to 32, default 10 | 10 (the span of the transmitter) |
| `qam_frame_decode` | `equalizer_taps` | - | build | integer, 0 to 63, default 11 | 11; 15 against stronger multipath |
| `qam_frame_decode` | `sync_bw` | - | build | f64, 0.0001 to 0.1, no default | the default of the constellation; up to 0.01 for a faster acquisition |
| `qam_frame_decode` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.0025 | 0.0025; wider for phase noise |
| `qam_frame_decode` | `max_sync_errors` | - | build | integer, 0 to 4, default 0 | 0 for clean links, 2 for noisy ones |
| `qam_frame_decode` | `emit_bad` | - | build | flag, default false | false; true to count or inspect damaged frames |
| `qam_frame_decode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `qam_frame_decode` | `frame_timeout` | - | build | integer, 0 to 1048576, no default | the default of the constellation (four checks of the demodulator); above the longest pause of the sender between frames; 0 for off |
| `qam_frame_decode` | `scrambler` | - | build | choice multiplicative / none, default multiplicative | multiplicative; none for a link to a receiver without the descrambler |
| `qam_frame_decode` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `pulse_shape` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `pulse_shape` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `pulse_shape` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `pulse_match` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 |
| `pulse_match` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `pulse_match` | `span` | - | build | integer, 4 to 32, default 10 | 10 (the span of the transmitter) |
| `noise` | `sigma` | - | runtime | f64, 0 to 16, default 0.1 | 0.1; 0.01 for a noise floor 40 dB below full scale |
| `noise` | `seed` | - | build | integer, 0 to 9007199254740991, default 0 | 0; any other value gives another sequence |
| `noise` | `stream` | - | build | integer, 0 to 9007199254740991, default 1 | 1; two nodes with the same seed and different streams are independent |
| `scramble` | `bits` | - | build | integer, 1 to 8, default 1 | 1 for sign scrambling; 2 for the four quadrants as DVB-S2 |
| `scramble` | `inverse` | - | build | flag, default false | false at the transmitter; true at the receiver |
| `scramble` | `key` | - | build | choice prbs5 / prbs7 / prbs9 / prbs10 / prbs11 / prbs15, default prbs15 | prbs15; a shorter key repeats after 2^n - 1 bits |
| `scramble` | `seed` | - | build | integer, 1 to 32767, default 1 | 1; any other value starts the key elsewhere |
| `bit_scramble` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `bit_scramble` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk for a plain bit stream; the constellation of the modulator after it |
| `bit_descramble` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `bit_descramble` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk for a plain bit stream; the constellation of the modulator after it |
| `snr_estimate` | `constellation` | - | build | choice qpsk / qam16 / qam64 / qam256 / qam1024 / blind, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one; blind for BPSK, QPSK, 8PSK symbols and constant-envelope signals |
| `snr_estimate` | `window` | - | build | integer, 64 to 1048576, default 4096 | 4096; more for a steadier estimate, fewer to follow a fading signal |
| `correlate` | `code` | - | build | choice prbs5 / prbs7 / prbs9 / prbs10 / prbs11 / prbs15, default prbs7 | prbs7 (127 chips); prbs10 (1023 chips) for more processing gain |
| `correlate` | `seed` | - | build | integer, 1 to 32767, default 1 | 1; the seed of the transmitter |
| `correlate` | `samples_per_chip` | - | build | integer, 1 to 16, default 1 | 1 at the chip rate; 2 or 4 with oversampling |
| `correlate` | `fft_size` | - | build | integer, 0 to 65536, default 0 | 0 (automatic, 4 L); the smallest power of two of at least 2 L to save memory |
| `puncture` | `outputs` | - | build | integer, 2 to 4, default 4 | 2 or 4 |
| `puncture` | `rule` | - | build | choice index / pattern, default pattern | pattern |
| `puncture` | `mode` | - | build | choice block / stream, default block | block for a profile per block, stream for one periodic pattern |
| `puncture` | `pattern` | - | runtime | integer, 0 to 4294967295, default 15 | 0b110110 (rate 3/4 of a code of rate 1/2) |
| `puncture` | `pattern_bits` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat` | - | runtime | integer, 1 to 16777216, default 1 | 1 |
| `puncture` | `pattern_2` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `puncture` | `pattern_bits_2` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat_2` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `puncture` | `pattern_3` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `puncture` | `pattern_bits_3` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat_3` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `puncture` | `pattern_4` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `puncture` | `pattern_bits_4` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat_4` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `puncture` | `pattern_5` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `puncture` | `pattern_bits_5` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat_5` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `puncture` | `pattern_6` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `puncture` | `pattern_bits_6` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat_6` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `puncture` | `pattern_7` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `puncture` | `pattern_bits_7` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat_7` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `puncture` | `pattern_8` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `puncture` | `pattern_bits_8` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `puncture` | `repeat_8` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `puncture` | `pad` | - | runtime | integer, 0 to 16777216, default 0 | 0 |
| `puncture` | `index_mask` | - | build | integer, 1 to 9223372036854775807, default 19 | 0b10011 (P = 1, 2, 5: rate 2/3 of a code of rate 1/4 over groups of 8) |
| `puncture` | `index_group` | - | build | integer, 1 to 63, default 8 | 8 |
| `puncture` | `index_extra_every` | - | build | integer, 0 to 1073741824, default 0 | 0 |
| `puncture` | `index_block` | - | build | integer, 0 to 1073741824, default 0 | the mother bits of a block; 0 for one rule over the whole stream |
| `depuncture` | `outputs` | - | build | integer, 2 to 4, default 4 | 2 or 4 |
| `depuncture` | `rule` | - | build | choice index / pattern, default pattern | pattern |
| `depuncture` | `mode` | - | build | choice block / stream, default block | block for a profile per block, stream for one periodic pattern |
| `depuncture` | `pattern` | - | runtime | integer, 0 to 4294967295, default 15 | 0b110110 (rate 3/4 of a code of rate 1/2) |
| `depuncture` | `pattern_bits` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat` | - | runtime | integer, 1 to 16777216, default 1 | 1 |
| `depuncture` | `pattern_2` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `depuncture` | `pattern_bits_2` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat_2` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `depuncture` | `pattern_3` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `depuncture` | `pattern_bits_3` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat_3` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `depuncture` | `pattern_4` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `depuncture` | `pattern_bits_4` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat_4` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `depuncture` | `pattern_5` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `depuncture` | `pattern_bits_5` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat_5` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `depuncture` | `pattern_6` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `depuncture` | `pattern_bits_6` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat_6` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `depuncture` | `pattern_7` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `depuncture` | `pattern_bits_7` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat_7` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `depuncture` | `pattern_8` | - | runtime | integer, 0 to 4294967295, default 15 | a pattern of the profile |
| `depuncture` | `pattern_bits_8` | - | runtime | integer, 1 to 32, default 4 | a multiple of outputs |
| `depuncture` | `repeat_8` | - | runtime | integer, 0 to 16777216, default 0 | 0 (no segment) |
| `depuncture` | `pad` | - | runtime | integer, 0 to 16777216, default 0 | 0 |
| `depuncture` | `index_mask` | - | build | integer, 1 to 9223372036854775807, default 19 | 0b10011 (P = 1, 2, 5: rate 2/3 of a code of rate 1/4 over groups of 8) |
| `depuncture` | `index_group` | - | build | integer, 1 to 63, default 8 | 8 |
| `depuncture` | `index_extra_every` | - | build | integer, 0 to 1073741824, default 0 | 0 |
| `depuncture` | `index_block` | - | build | integer, 0 to 1073741824, default 0 | the mother bits of a block; 0 for one rule over the whole stream |
| `bit_interleave` | `rule` | - | build | choice multiplicative / row_column / delay_lines, default delay_lines | delay_lines for a convolutional interleaver |
| `bit_interleave` | `k` | - | build | integer, 1 to 16777216, default 120 | the bits of a block |
| `bit_interleave` | `a` | - | build | integer, 1 to 16777216, default 11 | 11 for K = 120, 101 for K = 216, 103 for K = 432 |
| `bit_interleave` | `rows` | - | build | integer, 1 to 16777216, default 8 | 8 |
| `bit_interleave` | `cols` | - | build | integer, 1 to 16777216, default 8 | 8 |
| `bit_interleave` | `branches` | - | build | integer, 1 to 64, default 16 | 16 or 12 |
| `bit_interleave` | `delays` | - | build | choice linear / bit_reverse, default bit_reverse | bit_reverse; linear with m 17 for a Forney interleaver of 12 branches |
| `bit_interleave` | `m` | - | build | integer, 0 to 16777216, default 1 | 17 |
| `bit_interleave` | `unit` | - | runtime | integer, 1 to 16777216, default 1 | the bits of a frame / branches; 1 |
| `bit_interleave` | `max_unit` | - | build | integer, 0 to 16777216, default 0 | the largest unit of the stream; 0 for unit |
| `bit_interleave` | `group` | - | build | integer, 1 to 1024, default 1 | 1 for soft bits, 8 for bytes as 8 soft bits |
| `bit_interleave` | `store` | - | build | choice i8 / f32, default i8 | i8 (the quantisation viterbi does anyway) |
| `bit_interleave` | `scale` | - | build | f64, 1 to 2147483647, default 32 | 32 for soft bits of magnitude up to 4; the scale of viterbi |
| `bit_deinterleave` | `rule` | - | build | choice multiplicative / row_column / delay_lines, default delay_lines | delay_lines for a convolutional interleaver |
| `bit_deinterleave` | `k` | - | build | integer, 1 to 16777216, default 120 | the bits of a block |
| `bit_deinterleave` | `a` | - | build | integer, 1 to 16777216, default 11 | 11 for K = 120, 101 for K = 216, 103 for K = 432 |
| `bit_deinterleave` | `rows` | - | build | integer, 1 to 16777216, default 8 | 8 |
| `bit_deinterleave` | `cols` | - | build | integer, 1 to 16777216, default 8 | 8 |
| `bit_deinterleave` | `branches` | - | build | integer, 1 to 64, default 16 | 16 or 12 |
| `bit_deinterleave` | `delays` | - | build | choice linear / bit_reverse, default bit_reverse | bit_reverse; linear with m 17 for a Forney interleaver of 12 branches |
| `bit_deinterleave` | `m` | - | build | integer, 0 to 16777216, default 1 | 17 |
| `bit_deinterleave` | `unit` | - | runtime | integer, 1 to 16777216, default 1 | the bits of a frame / branches; 1 |
| `bit_deinterleave` | `max_unit` | - | build | integer, 0 to 16777216, default 0 | the largest unit of the stream; 0 for unit |
| `bit_deinterleave` | `group` | - | build | integer, 1 to 1024, default 1 | 1 for soft bits, 8 for bytes as 8 soft bits |
| `bit_deinterleave` | `store` | - | build | choice i8 / f32, default i8 | i8 (the quantisation viterbi does anyway) |
| `bit_deinterleave` | `scale` | - | build | f64, 1 to 2147483647, default 32 | 32 for soft bits of magnitude up to 4; the scale of viterbi |
| `viterbi` | `code` | - | build | choice k5_r4 / k7_r2 / k7_r4, default k7_r2 | k7_r2 or k7_r4 |
| `viterbi` | `termination` | - | build | choice zero_tail, default zero_tail | zero_tail |
| `viterbi` | `block_bits` | - | runtime | integer, 1 to 1048576, default 2060 | the mother bits of a punctured block with its tail, 4 (2304 + 6) = 9240 |
| `viterbi` | `max_block_bits` | - | build | integer, 0 to 1048576, default 0 | 0 for block_bits; the largest block of a run |
| `viterbi` | `scale` | - | runtime | f64, 1 to 2147483647, default 32 | 32 for soft bits of magnitude up to 4 |
| `additive_scramble` | `degree` | - | build | integer, 1 to 32, default 9 | 9 (x^9 + x^5 + 1) |
| `additive_scramble` | `taps` | - | build | integer, 2 to 8589934592, default 544 | bit i for the coefficient of x^i, bit degree set |
| `additive_scramble` | `seed` | - | build | integer, 0 to 4294967295, default 511 | 0x1FF (all ones at degree 9) |
| `additive_scramble` | `restart` | - | build | choice block / never, default block | block |
| `additive_scramble` | `block_bytes` | - | build | integer, 0 to 1073741824, default 0 | 0 (every payload); 1504 for a restart every 8 packets of 188 bytes |
| `additive_scramble` | `block_bits` | - | build | integer, 0 to 1073741824, default 0 | the bits of a frame of the stream |
| `additive_scramble` | `skip_bytes` | - | build | integer, 0 to 1073741824, default 0 | 0; 1 for a sync byte per packet |
| `additive_scramble` | `skip_period` | - | build | integer, 1 to 1073741824, default 188 | the bytes of a packet, 188 |
| `additive_descramble` | `degree` | - | build | integer, 1 to 32, default 9 | 9 (x^9 + x^5 + 1) |
| `additive_descramble` | `taps` | - | build | integer, 2 to 8589934592, default 544 | bit i for the coefficient of x^i, bit degree set |
| `additive_descramble` | `seed` | - | build | integer, 0 to 4294967295, default 511 | 0x1FF (all ones at degree 9) |
| `additive_descramble` | `restart` | - | build | choice block / never, default block | block |
| `additive_descramble` | `block_bytes` | - | build | integer, 0 to 1073741824, default 0 | 0 (every payload); 1504 for a restart every 8 packets of 188 bytes |
| `additive_descramble` | `block_bits` | - | build | integer, 0 to 1073741824, default 0 | the bits of a frame of the stream |
| `additive_descramble` | `skip_bytes` | - | build | integer, 0 to 1073741824, default 0 | 0; 1 for a sync byte per packet |
| `additive_descramble` | `skip_period` | - | build | integer, 1 to 1073741824, default 188 | the bytes of a packet, 188 |
| `symbol_rate_estimate` | `fft_size` | samples | build | integer, 64 to 65536, default 4096 | 4096; more for a finer bin |
| `symbol_rate_estimate` | `averages` | - | build | integer, 1 to 4096, default 16 | 16 |
| `symbol_rate_estimate` | `nonlinearity` | - | build | choice power / delay_product, default power | power; delay_product for small roll-offs and constant-envelope signals |
| `symbol_rate_estimate` | `lag` | samples | build | integer, 1 to 4096, default 1 | near half a symbol for the strongest line |
| `symbol_rate_estimate` | `min_rate_hz` | Hz | runtime | f64, 0 to 2147483648, default 0 | 0 |
| `symbol_rate_estimate` | `max_rate_hz` | Hz | runtime | f64, 0 to 2147483648, default 0 | 0: fs / 2 |
| `symbol_rate_estimate` | `min_strength_db` | dB | runtime | f64, 1 to 60, default 6 | 6 |
| `symbol_rate_estimate` | `max_lines` | - | runtime | integer, 1 to 16, default 4 | 4 |
| `carrier_estimate` | `fft_size` | samples | build | integer, 64 to 65536, default 4096 | 4096; more for a finer bin |
| `carrier_estimate` | `averages` | - | build | integer, 1 to 4096, default 16 | 16 |
| `carrier_estimate` | `power` | - | build | integer, 1 to 8, default 4 | 1 a residual carrier or a tone (CW, AM, a pilot), 2 BPSK, 4 QPSK and square QAM, 8 8PSK and pi/4-QPSK |
| `carrier_estimate` | `tone_hz` | Hz | build | f64, -2147483648 to 2147483648, default 0 | 0; the offset of a pilot from the carrier |
| `carrier_estimate` | `max_offset_hz` | Hz | runtime | f64, 0 to 2147483648, default 0 | 0: any offset |
| `carrier_estimate` | `min_strength_db` | dB | runtime | f64, 1 to 60, default 6 | 6 |
| `constellation_stats` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qpsk | qpsk; the grid of the modulation |
| `constellation_stats` | `window` | - | build | integer, 64 to 1048576, default 1024 | 1024; 4096 for the phase noise |
| `constellation_stats` | `blind_phase` | - | build | flag, default false | true behind fft without equalisation, false behind a carrier loop |
| `constellation_stats` | `max_clusters` | - | runtime | integer, 0 to 64, default 16 | 16 |
| `constellation_stats` | `group_lanes` | - | build | integer, 0 to 65536, default 0 | 0; the carriers of a group |
| `constellation_stats` | `lane_records` | - | build | flag, default false | false |
| `constellation_stats` | `min_lane_db` | dB | runtime | f64, 0 to 60, default 20 | 20 |

<!-- blocks-table:end -->
