# M46 — Sensor decoders for the 433 MHz and 868 MHz bands, sensor flows

> Plan: [PLAN.md › Phase 10](../PLAN.md#phase-10--digital-modes) · Depends on: [M45.1](M45.1-ism-band-receiver.md) · Next: [ideas](../archive/ideas.md)

## Goal

Turn the pulse trains of M45.1 into readings: generic slicers (pulse-width, pulse-position, Manchester and NRZ for FSK, with timing tolerance), a set of device decoders for common weather stations and thermometers in the 433 MHz band (on-off keying) and the 868 MHz band (FSK), merging of the repeated copies that sensors send, and readings as JSON Lines (`{"time":…,"model":…,"id":…,"temperature_C":…,…}`); flows `ism433_sensors` and `ism868_sensors` that decode every supported sensor anywhere in the band.

## Why

M45.1 finds every transmission in the band; users want the temperature, humidity, wind and rain values, not pulse widths. A small, well-tested set of decoders on a clean slicer interface shows the whole chain end to end and makes adding further devices a matter of one decoder each.

## Order

M46 depends on M45.1 (pulse trains, the `ism` generator) and through it on M45, M39.1 and M37. It can run in parallel with M42 to M44.
## Ground rules (identical in every milestone — read them completely before you start)

These rules apply to every line of code in this repository. They are repeated in every milestone file so that each milestone is self-contained. If a rule and a milestone-specific instruction ever conflict, stop and ask; do not guess.

### R1 — Work order and scope

1. A milestone starts when every milestone named in its *Depends on* line is delivered (merged on `main`); up to M25.1 the order is strictly numeric. Milestones that do not depend on each other may be implemented in parallel, each on its own branch; the second one to merge rebases onto the first. A milestone may only use what its dependencies (and their dependencies) delivered. Never implement items of a later milestone "while you are at it".
2. Every milestone must leave the repository in a state where **all** of these commands succeed from a clean checkout:
   - `cargo fmt --all -- --check`
   - `cargo clippy --workspace --all-targets --all-features -- -D warnings`
   - `cargo test --workspace --all-features`
   - `cargo xtask check` (exists from M00 on; runs the architecture checks in R2–R6)
   - `cargo xtask bare-metal` (exists from M00 on; builds every heap-free crate for `thumbv7em-none-eabihf`)
   - plus every additional command listed in the milestone's *Acceptance* section.
3. **Host platforms:** everything (build, tests, `xtask`, golden generator) must work on Linux x86_64, Linux arm64 (Raspberry Pi, 64-bit OS) and Windows x86_64. No shell scripts or Makefiles; tools are Rust (`xtask`) or the Python golden generator; paths are built with `Path::join`; line endings are fixed by `.gitattributes`. CI builds the workspace and runs the whole test suite, `xtask` and the golden generator on all three hosts; the variants that depend only on the CPU architecture (SIMD levels fixed at compile time, builds without the static tables, the scalar-only build) run on one host per architecture (x86-64 on Linux, AArch64 on Linux arm64).
4. When something is ambiguous, choose the simplest solution that satisfies the written tests, and record the decision in `docs/decisions-log.md` (one line: date, milestone, decision, reason). Never silently change a public API defined by an earlier milestone; if a change is unavoidable, update every caller and the affected docs in the same milestone and log it.
5. Naming: write **SDRk** only in prose, code comments (incl. rustdoc) and documentation; everything else in code is lowercase `sdrk` (identifiers, crate/package/module/file names, string literals such as error messages). Exception: fixed upper-case machine tokens — the `SDRK_` environment-variable prefix, the emulator protocol markers `SDRK-SUITE`/`SDRK-CASE`/`SDRK-PANIC` and the wire magic `b"SDRK"`.
6. Plan (living document): https://claude.ai/code/artifact/694f271a-ba38-4b7c-b2fa-fb2e919d35c1 — snapshot in [`docs/PLAN.md`](../PLAN.md). The plan explains *why*; the milestones say *what exactly* to build.

### R2 — Layers and dependencies

The `layer` of the manifest of a crate is its layer (`[package.metadata.sdrk] layer`). A crate may depend only on crates in **lower** layers (or, for the suite, on any library layer but the pipeline and the files crate). `cargo xtask check` enforces this by reading `cargo metadata`.

| Layer, folder | Crates | May depend on (workspace crates) | `no_std`, no heap |
| --- | --- | --- | --- |
| `io`, `crates/sdrk-io` (lowest) | `sdrk-io` | — | yes |
| `core`, `crates/sdrk-core` | `sdrk-core` | `sdrk-io` | yes |
| `kernels-simd`, `crates/sdrk-kernels-simd`, `crates/sdrk-backend-*` | `sdrk-kernels-simd`, `sdrk-backend-*` | `sdrk-core`, `sdrk-io` | yes |
| `kernels`, `crates/sdrk-kernels` | `sdrk-kernels` | core, kernels-simd | yes |
| `proto`, `crates/sdrk-proto` | `sdrk-proto` | `sdrk-io` | yes |
| `blocks`, `crates/sdrk-blocks` | `sdrk-blocks` | kernels, core, proto | yes |
| `pipeline`, `crates/sdrk-pipeline` | `sdrk-pipeline` | blocks, proto, kernels, core | no (std/alloc allowed) |
| `io-impl`, `crates/sdrk-io-files` | `sdrk-io-files` | `sdrk-io` | no |
| `testkit`, `crates/sdrk-testkit` | `sdrk-testkit` | `sdrk-io`, `sdrk-core`, `sdrk-proto` | `no_std` by default; feature `std` adds file I/O |
| `io-virtual`, `crates/sdrk-io-virtual` | `sdrk-io-virtual` | `sdrk-testkit`, `sdrk-core`, `sdrk-io` | `no_std` by default; feature `std` adds the `Loopback` |
| `suite`, `tests/suite` | `sdrk-suite` | any library crate above but `sdrk-pipeline` and `sdrk-io-files` | `no_std` by default; feature `std` adds file I/O |
| `app`: `crates/sdrk-js`, `examples/*`, `targets/*`, `benches/*`, `tools/xtask` | — | anything | no |

Additional rules:
- The layer `io` is below the layer `core`: `sdrk-core → sdrk-io` is allowed, the reverse is not. Every other layer is one rank of the table.
- Backends never depend on each other. Only `sdrk-kernels` knows the backends.
- `sdrk-proto` (from M37 on) holds protocol logic without signal processing (bit and byte framing, checksums, packet types); it depends on `sdrk-io` only, and nothing below `sdrk-blocks` depends on it.
- Only `sdrk-suite` and test code use the `reference` feature of `sdrk-core`.
- External crates allowed in heap-free crates: `num-complex` (default-features = false, features = ["bytemuck"]), `libm`, `bytemuck`, `heapless`, `fearless_simd` (backends only). Anything else needs a line in `docs/decisions-log.md` and must pass `cargo deny`.

### R3 — `no_std` and no heap (applies to every crate marked "yes" above)

1. The crate root starts with `#![no_std]`. The crate never writes `extern crate alloc;` and never uses `Vec`, `Box`, `String`, `Rc`, `Arc`, `BTreeMap` or anything else that allocates. `cargo xtask bare-metal` builds these crates for `thumbv7em-none-eabihf`, which has no global allocator, so any accidental allocation fails the build.
2. Memory is provided by the caller. State types are generic over their storage: a field that holds samples has a type parameter `S: AsRef<[T]> + AsMut<[T]>` (read-only data: `S: AsRef<[T]>`). On a microcontroller the caller passes `[T; N]` or `&mut [T]`; in upper layers the caller may pass `Vec<T>`. Constructors validate lengths and return `Err`, never panic.
3. Fixed-capacity containers come from `heapless` when needed.
4. No function may keep more than 4 KiB on its stack (WASM and MCU stacks are small). Large buffers belong in caller-provided storage. `clippy.toml` sets `stack-size-threshold = 4096` and the workspace enables `clippy::large_stack_frames` and `clippy::large_stack_arrays` as errors.
5. Math functions come from `libm` (e.g. `libm::sinf`, `libm::atan2f`, `libm::log10f`), never from `f32::sin()` & co. This keeps code `no_std` **and** makes results identical on every platform because `libm` is pure Rust.
6. Upper layers (`pipeline`, `io`, `bindings`, `examples`, `xtask`, testkit feature `std`) may use `std` and allocate. The only `std` use allowed below the heap boundary besides the testkit's `std` feature is runtime CPU-feature detection in backend crates behind their `std` feature (M13); it never allocates. The pipeline allocates only while *building*; after `build()` returns, processing must not allocate (tested with a counting global allocator in M10).

### R4 — Clean interfaces

1. Each crate exposes a small, documented public API through `lib.rs` re-exports; everything else is `pub(crate)`. Module layout inside a crate is an implementation detail.
2. Public enums that may grow are `#[non_exhaustive]`. Public structs with invariants have private fields, a validating constructor (`new(...) -> Result<Self>`) and getters.
3. Kernels follow the **one trait per kernel** pattern defined in M02: the trait is generic over the sample type, `Scalar` (in `sdrk-core`) implements it for every supported sample type, `Reference` (feature `reference`) implements it as the f64/integer specification, backends implement only the variants they accelerate, and the facade type `sdrk_kernels::Sdrk` implements all of them by delegating to the chosen implementation.
4. Kernel calls never allocate, never block, never read a clock, never use randomness, and never print.
5. Every public item has a rustdoc comment; every public function with non-trivial behaviour has a doc example that compiles (`#![deny(missing_docs)]` in every library crate; `cargo test --doc` runs the examples).
6. All public types are `Send`; state types and blocks are also `Sync` unless they need interior mutability (they should not). Add compile-time assertions in each crate's tests: `fn _assert_send<T: Send>() {}` called for every public type.

### R5 — One error-handling scheme for the whole workspace

1. The lowest crate `sdrk-io` defines the shared classification:
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
   #[non_exhaustive]
   pub enum ErrorKind {
       InvalidArgument, LengthMismatch, BufferTooSmall, OutOfRange, Unsupported,
       CapacityExceeded, InvalidState, ResourceLimit, Parse, Validation,
       Io, Device, Timeout, Disconnected, Internal,
   }
   pub trait SdrkError: core::error::Error {
       fn kind(&self) -> ErrorKind;
   }
   ```
2. Every library crate defines **its own** `pub enum Error` (`#[non_exhaustive]`, `Debug`, `Clone`, `PartialEq`) and `pub type Result<T, E = Error> = core::result::Result<T, E>;`. The enum implements `core::fmt::Display` (lowercase message, no trailing period), `core::error::Error` and `SdrkError`. Heap-free crates keep their error variants allocation-free (`&'static str` and integers only). Upper crates may carry `String` paths (e.g. `nodes.ddc.params.frequency_hz`).
3. Wrapping: an upper crate's error has a variant like `Core(sdrk_core::Error)` with `From` impls; `kind()` forwards to the inner error. `source()` returns the wrapped error.
4. **No panics in library code for any input that can reach a public API.** Every library crate root contains:
   `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::todo, clippy::unimplemented, clippy::indexing_slicing)]`
   Tests may opt out with `#[cfg_attr(test, allow(...))]` on the test module only. Validate lengths and parameters once at the public entry point; inner loops then iterate with `zip`, `chunks_exact`, `iter_mut` instead of indexing. Where indexing is unavoidable, use `.get()` and return `Error::Internal` if it ever fails.
5. Integer arithmetic that may overflow is written explicitly as `wrapping_*`, `saturating_*` or `checked_*`. The test profile keeps `overflow-checks = true`.

### R6 — Determinism and global state

1. No global mutable state: no `static mut`, no `static` with interior mutability (`Cell`, `RefCell`, `Mutex`, atomics, `OnceCell`, `LazyLock`), no `lazy_static`. Lookup tables are `const`/`static` immutable data, generated by `build.rs` where needed. `cargo xtask check` greps the source of library crates for these patterns and fails.
2. Same backend + same input = bit-identical output, independent of how the input is split into blocks. Every stateful kernel and block gets a block-size-invariance test (testkit helper from M03).
3. No reliance on CPU floating-point modes (flush-to-zero, rounding modes). Feedback states are flushed explicitly: `sdrk_core::num::flush_denormal(x)` returns 0.0 when `|x| < 1e-30`.
4. No hash-map iteration order in any output; use `BTreeMap` or ordered `Vec`s in upper layers.
5. Fused multiply-add is used only where the numeric contract allows it; the reference and the scalar never use FMA.
6. Little-endian only: `sdrk-io` contains `#[cfg(target_endian = "big")] compile_error!("sdrk supports little-endian targets only");`.

### R7 — Numeric conventions (from the plan's Decisions table)

| Topic | Rule |
| --- | --- |
| Q15 format | `Q15(i16)`, value = raw / 32768, range −1 … 1 − 2⁻¹⁵ |
| Rounding | round half up: add ½ LSB, then arithmetic right shift (`(x + (1 << (s - 1))) >> s` on a signed integer) |
| Overflow | always saturate to `[-32768, 32767]`, never wrap |
| Multiply | `sat16((a as i32 * b as i32 + (1 << 14)) >> 15)`; therefore `-1 × -1 = 32767` |
| Accumulation | reference and scalar accumulate Q30 products in `i64`, round and saturate once at the end; accelerated variants may use narrower accumulators if their headroom is documented |
| f32 → Q15 | computed in **f64**: `v = (x as f64) * 32768.0`; NaN → 0; otherwise `floor(v + 0.5)` clamped to `[-32768, 32767]` (so +1.0 → 32767, ±∞ → ±limit). Doing this in f32 would round twice and differ from the Python model |
| Q15 → f32 | `raw as f32 / 32768.0` (exact) |
| Complex Q15 | `CQ15 { re: Q15, im: Q15 }`, `#[repr(C)]`, I before Q — byte-identical to interleaved little-endian `cs16` |
| Denormals | flush feedback state to 0.0 below 1e-30 (R6.3) |
| Kernel classes | *bit-exact* kernels: scalar output equals the reference output bit for bit (Q15 and f32). *tolerance* kernels: output must reach the minimum SNR stated in the kernel's numeric contract (`docs/kernels.md`) against the f64 reference |

### R8 — Test vectors and golden samples (full specification in M04)

1. Golden samples live in `tests/golden/vectors/<kernel>/<case>.json` plus binary arrays `<case>.<array>.bin`. They are produced **only** by `tests/golden/generate.py` (Python 3.12, NumPy and SciPy with versions pinned exactly in `tests/golden/requirements.txt`). Never edit them by hand; never generate them with code from this repository.
2. Every case is deterministic: fixed seed via `numpy.random.default_rng(seed)`, fixed sizes, parameters stored in the JSON. Regenerating must produce byte-identical files (`python tests/golden/generate.py --check`).
3. Expected values are computed in float64 (`cf64`/`f64`). For bit-exact Q15 cases the generator computes the expected result with the integer model in `tests/golden/sdrk_golden/q15.py`, which implements R7 in NumPy `int64`.
4. Rust tests load cases with `sdrk_testkit::golden::load("<kernel>", "<case>")` (feature `std`). Tolerances live in the case JSON, not in Rust code.
5. Signal metric used everywhere: `SNR_dB = 10·log10( Σ|ref|² / Σ|ref − out|² )` over samples `skip..len` (`skip` stored per case; `+∞` when the error is zero). Bit-exact comparisons use `==` on raw bits. Tolerance classes (M04): `bit_exact`, `tolerance` (minimum SNR), `max_abs_err` (largest absolute error, optionally only where the reference is above a level).
6. Each case (JSON + all its `.bin` arrays) stays at or below 512 KiB; all vectors together at or below 32 MiB. Prefer N ≤ 4096 samples; use longer inputs only when the kernel needs them (long filters, decimation).
7. Tests that use `sdrk-testkit` live in integration tests (`<crate>/tests/*.rs`) or in `tests/suite/tests/`, never in `#[cfg(test)]` unit modules of a crate the testkit itself depends on (a dev-dependency cycle would compile two copies of that crate and produce confusing trait errors).

### R9 — Definition of done (every milestone)

- All commands in R1.2 and the milestone's *Acceptance* section pass locally.
- Every new public item is documented with an example; `docs/` files named in the milestone are updated.
- New kernels have: a reference, a scalar, a facade delegation, golden cases, a block-size-invariance test (if stateful), extreme-input tests (silence, full scale, NaN/∞ for f32 inputs) and an entry in the suite (`sdrk-suite`).
- `CHANGELOG.md` has an entry under "Unreleased" for every user-visible change.
- `docs/decisions-log.md` lists every judgement call made during the milestone.



## Scope

**In:** `sdrk_proto::slicers` (PWM, PPM, Manchester, NRZ) with tolerances; `sdrk_proto::sensors` with the `SensorDecoder` trait, the `Reading` type and its JSON form, and the device decoders chosen in §3; block `SensorDecodeBlock` and kind `sensor_decode` (pulse packets → reading packets) with repeat merging; flows `ism433_sensors` and `ism868_sensors` with YAML twins; Python encoders of the chosen protocols in the golden generator; tests; `docs/blocks.md`, `docs/pipeline.md`, `docs/testing.md`, `examples/README.md` (how to run the flows with an RTL-SDR or a HackRF and read the JSON), `CHANGELOG.md`.

**Out:** devices beyond the set of §3 (backlog: one decoder each, on the same interface), transmitting sensor messages, MQTT or database output (a follow-up project reads the JSON Lines), decoders that need a key or a pairing, frequency hopping devices. ("Transmitting sensor messages" was Out; the maintainer moved it to In on 2026-11-09, D1124: the encoder side, see the extension below.)

## Specification

### 0. Licence and sources (mandatory)

SDRk is MIT/Apache-2.0. **No code, table or text of GPL projects (rtl_433 and its device files in particular) is copied, translated or used as a template.** Each protocol is implemented from a public description (manufacturer documents, published protocol write-ups, own analysis of recordings); the decision log names the source of every decoder. rtl_433 may be run outside the repository on recordings or on files of the generator to cross-check readings (the result is recorded as a comparison, not as test data derived from its code).

### 1. Slicers (`sdrk_proto::slicers`)

Input: a pulse train of M45.1 (`sdrk_proto::pulses`). Each slicer has a configuration in µs with a tolerance (default ±20 %, minimum ±2 samples) and returns rows of bits (a gap longer than `reset_us` starts a new row; rows are how repeats appear):

- `pwm { short_us, long_us, gap_us, reset_us }`: a pulse near `short` is 1 or 0 as configured (`short_is_one`), near `long` the other; a pulse outside both is an error that ends the row.
- `ppm { short_gap_us, long_gap_us, reset_us }`: the gap after a pulse carries the bit.
- `manchester { half_bit_us, reset_us }`: pulses and gaps are cut into half-bit periods (1 or 2), the half bits decoded as IEEE 802.3 (falling edge 1) or G.E. Thomas, configurable; a violation ends the row.
- `nrz { bit_us, reset_us }` for FSK: each pulse and gap is `round(width / bit)` bits of 1 and 0.

Every slicer reports per row the number of bits, the measured average of its unit and the worst relative timing error, so a decoder can reject bad rows.

### 2. Readings and decoders (`sdrk_proto::sensors`)

```rust
pub trait SensorDecoder { fn name(&self) -> &'static str; fn modulation(&self) -> Modulation; fn decode(&self, train: &PulseTrain, out: &mut ReadingSink) -> DecodeResult; }
```

A decoder configures its slicer, finds its sync pattern and length, checks the integrity field (checksum or CRC; a decoder of a device without one requires equal repeats (three, D1138) and records `"mic":"repeat"`), and fills a `Reading`: `model`, `id`, optional `channel`, `battery_ok`, and the measured values with fixed field names and units (`temperature_C`, `humidity`, `wind_avg_km_h`, `wind_max_km_h`, `wind_dir_deg`, `rain_mm`, `pressure_hPa`; others only when a device has them, named in the same style), plus `mic`, `freq_MHz`, `rssi_dB` from the pulse train. `Reading::to_json` writes one JSON object with the fields in a fixed order; units are SI/metric, temperatures in °C with the device's resolution. Out-of-range values (for example a temperature beyond the device's range) reject the message.

### 3. The set of devices

At least **four decoders for the 433 MHz band** and **two for the 868 MHz band**, chosen by the implementer from common devices with a public protocol description and logged with the source (§0). The set must cover the four slicers: at least one PWM, one PPM and one Manchester device at 433 MHz, and FSK NRZ at 868 MHz; at least one device with a CRC and one with a simple checksum. Candidates to check (not a commitment; the decision log records what was chosen and why): LaCrosse TX141 family, Nexus/Prologue-style thermometers, Oregon Scientific v2.1/v3 sensors, Fine Offset/Ecowitt WH2 and WH1080 (433 MHz, OOK), LaCrosse "IT+" TX29/TX35 and Fine Offset/Ecowitt WH24/WH65 or WH31 (868 MHz, FSK). For each chosen device, the decision row states the modulation, coding, timing, message layout, integrity check and the public source.

### 4. Block and kind `sensor_decode`

`SensorDecodeBlock`: `Packets` (pulse trains) → `Packets` (readings, payload = the JSON text, `index` from the pulse train). Parameters: `decoders` (a list of decoder names, build, all), `merge_s` (s, build, 2: copies of the same reading — same model, id and values — within this time are merged into one, with `"repeats": n`), `emit_unknown` (Bool, build, false: with it, pulse trains no decoder accepts are emitted as `{"model":"unknown",…}` with their widths, for analysing new devices). Cost: 50 per pulse train (record it). No heap in the decoders (fixed row buffers; the JSON is written into a fixed buffer of the packet payload).

### 5. Flows

- `ism433_sensors` (+ YAML): the chain of `ism433_pulses` (M45.1) followed by `dec` = `sensor_decode` → `readings` (JSON Lines).
- `ism868_sensors` (+ YAML): the chain of `ism868_pulses` followed by `sensor_decode` → `readings`.
- `examples/README.md`: running both with an RTL-SDR (`cu8`) or a HackRF (`cs8`), two receivers for both bands at once, and the JSON output.

## Tests

1. Slicers: every slicer on generated trains with ±15 % timing error and random glitches (seed 636): exact bits; ±25 % gives an error row, not wrong bits.
2. **rtl_433 as the reference (D1149, replaces the Python golden cases):** for every device a generated `cu8` file of random readings (the encoders and the transmit chain; `sensor_iq generate`) is decoded by `rtl_433`, run as an external program, and by our receiver chain. `rtl_433` must give the transmitted values (encoder and chain are right) and our decoder must give the values of `rtl_433`. `tools/crosscheck_rtl433.py` does the comparison; the real recordings of the maintainer are compared the same way. The tool is optional and not part of the CI; the result is recorded in the decision log.
3. **The whole chain, every frequency:** for each band a generated scene (M45.1 `ism::Scene` with the Python-encoded bursts; 433 MHz: seed 640, 868 MHz: seed 641) with 200 transmissions of the chosen devices (each with its usual repeats) at uniform frequencies across the band, including channel boundaries and band edges, levels 12 … 40 dB, timing errors up to ±10 %, overlapping transmissions on different frequencies: every transmission is reported once (repeats merged) with the encoded values; no reading that was not sent.
4. Integrity: a flipped bit in a CRC or checksum device gives no reading; a device without integrity check gives a reading only with equal repeats (three frames for `nexus`, D1138).
5. Out-of-range values and truncated rows give no reading; `emit_unknown` emits unknown trains (seed 642).
6. Chunk invariance of `sensor_decode` (it is per packet) and of the two flows with 20 plans (seed 643).
7. Optional, when the maintainer supplies recordings of real devices (with permission to commit them, each within the vector limits): the flows decode them, and the decision log compares the readings with the display of the device or with rtl_433 run outside the repository.

## Acceptance

R1.2 commands; `python tests/golden/generate.py --check`; `cargo test -p sdrk-proto`; `cargo test -p sdrk-blocks --all-features`; `cargo test -p sdrk-pipeline --all-features`; `cargo xtask schema --check`.

## Deliverables checklist

- [x] `sdrk_proto::slicers` (PWM, PPM, Manchester, NRZ)
- [x] `sdrk_proto::sensors` with `SensorDecoder`, `Reading` and JSON; five 433 MHz decoders and two 868 MHz decoders (`lacrosse_tx29`, and `lacrosse_tx35` from the fact document, D1144; open item I46-1 closed), sources in the decisions log
- [x] Block and kind `sensor_decode` with repeat merging (D1114: reported once, I46-2); schema
- [x] rtl_433 cross-check (`sensor_iq`, `tools/crosscheck_rtl433.py`, D1149); no Python golden cases for the sensors
- [x] Flows `ism433_sensors`, `ism868_sensors` with YAML twins (D1145); `examples/README.md`
- [x] Tests 1, 4, 5, 6 (block and kind; seeds 636–649) and test 2 as the rtl_433 cross-check (D1149); not done: test 3 (whole chain), the flow half of test 6, test 7
- [x] `docs/blocks.md`, `docs/pipeline.md`, `docs/testing.md`, CHANGELOG, decisions log (`examples/README.md` waits for the flows)

## Status

Partly done (2026-11-09, decisions D1103 to D1118, extension D1123 to D1132, corrections D1136 to D1143, second extension D1144 to D1147; the block D1103 to D1199 is M46's own). Everything of this run is delivered and the final gate passed (fmt, clippy, sdrk-proto, the complete sdrk-testkit suite, sdrk-blocks, sdrk-pipeline, xtask, doc tests, `cargo xtask check`, `schema --check`, golden `--check`). The second extension (D1144 to D1147) adds `lacrosse_tx35`, the flows and the FSK transmit path; the milestone stays open for test 3.

**Done:**
- §1 `sdrk_proto::slicers`: `Pwm`, `Ppm`, `Manchester` (IEEE 802.3 and Thomas) and `Nrz`, each with a configuration in µs and a `Tolerance` (default 20 %, at least 2 samples), rows of bits (`Row`: bits, `unit_avg_us`, `worst_err`, how it ended) in fixed storage (`Rows`, 8 rows of 256 bits), conventions in D1103.
- §2 framework `sdrk_proto::sensors`: the trait `SensorDecoder`, `Reading` with `to_json` (fixed order, no heap, `JsonBuf`), `ReadingSink`, `DecodeResult`, the registry `DECODERS` / `by_name` (D1104). 
- Test 1 (seed 636, `sdrk-proto/tests/slicers.rs`, D1105) and the framework tests in `sdrk-proto/tests/sensors.rs`.
- Extension of 2026-11-09 (maintainer decisions D1123 and D1124): the temperature of `bresser_3ch` has two decimals (the sensor's step is 0.0556 C; `Reading::temp_decimals`, D1123); the encoder side of the sensors in `sdrk_proto::sensors` (`SensorEncoder`, `ENCODERS`, `TrainSink`, `EncodeError`, the six encoders with their repeats and repeat gaps, `Reading::from_json`, D1124 to D1126; the `lacrosse_tx29` encoder writes an FSK train that the OOK transmit chain cannot send; the FSK chain of D1146 sends it). Tests: `sdrk-proto/tests/sensors_encoders.rs` (seeds 770, 771, 773) and `golden_m46.rs` (seed 772); seeds 770 to 774 (D1127). The blocks `sensor_encode` and `pulse_key` and their kinds (D1128 to D1130): tests `sdrk-blocks/tests/sensor_encode.rs`, `sdrk-blocks/tests/pulse_key.rs` and `sdrk-pipeline/tests/sensor_encode_kinds.rs` (20 chunk plans each, seed 774); the transmit chain needed no scheduler change. The transmitter side (the app `sdrk-tx` with the flow and the tests) lives in the sdrk-hardware repository.
- Extension, transmit path (D1128 to D1132): the blocks and kinds `sensor_encode` and `pulse_key` (71 kinds) and the transmitter in the hardware repository (`sdrk-tx --flow bresser_3ch_tx.json --clock --in:reading=...`, `--repeat`, the flow for the five 433 MHz devices, tests through a virtual HackRF into `sensors433`). The chain keys on-off only (D1132); the FSK devices are sent by the second extension (D1146, D1147). Open item I46-4: the copies per transmission of the encoders.

- §3 the device decoders (`wh2`, `nexus`, `oregon_v21`, `wh1080`, `bresser_3ch` at 433 MHz, `lacrosse_tx29` and `lacrosse_tx35` at 868 MHz: seven decoders) with their sources, assumptions and corrections in D1106 to D1112; the sixth, `bresser_3ch` (D1119 to D1122), is the Bresser 3CH protocol of the maintainer's sensor labelled "AS2-WS-6B, type 60109": own analysis of four recordings (2026-11-09), then a reader pass over the rtl_433 device description (facts only, nothing copied) that identified the family and confirmed the scale, the flag bits and the limits; the temperature scale holds on three displayed values (22.1, 22.5 and 15.5 C), the open points are the number of frames in normal operation and the product name (I46-3); the train capacity of `sensor_decode` is 1200 pairs now (D1121); `sdrk_proto::pulses::encode_joined` for joined trains of more than 30 pairs.
- Third extension (2026-11-14, D1150 to D1160): the model strings are the ones `rtl_433` prints (D1150); the Ecowitt WH53 (`ecowitt`, 433 MHz OOK) and the Fine Offset / Ecowitt FSK devices `wh55`, `wh51`, `wn34`, `wh31e` (WH31E, WH31B, WH40), `wh45` and `ws80` with encoders (fourteen decoders; `ws90` and `ws85` follow, D1161 and D1162, sixteen in all); `Reading::extras` carries their values; the WH43, WH46, WH52, WN20, WS68 and WH31L are not implemented (D1159); the result of the `rtl_433` cross-check is D1160. Seeds 780 to 789.
- Corrections (2026-11-09, maintainer decision D1136): the decoders and encoders follow the protocol fact document (a third-party text about the rtl_433 decoders, facts only, nothing copied): D1137 `wh2` (MSB-first CRC, type nibble 4, 8 bit id, humidity 0xFF is none), D1138 `nexus` (test button, channel 3 invalid, humidity 0 is none, the Rubicson check, three equal frames), D1139 `oregon_v21` (lengths, sign bit, THN132N limit), D1140 `wh1080` (544/1524 us, 88 to 99 bits, type nibble, 8 bit id, 10 bit temperature, battery, table of directions), D1141 `lacrosse_tx29` (6 bit id, 24 bit pattern, 58 and 55 us), D1142 `bresser_3ch` (checked, unchanged); seeds 775 to 779 (D1143), tests `golden_m46.rs` (776, 777) and `sensors_encoders.rs`.
- Second extension (2026-11-09, D1144 to D1147): `lacrosse_tx35` (the TX35DTH-IT, FSK NRZ at 105 us per bit, the frame of the TX29; decoder and encoder, registry index 6, `decoders` mask of 7 bits, default 127; golden case `sensors/lacrosse_tx35`, seed 775; closes D1111 and I46-1); the flows `ism433_sensors` and `ism868_sensors` with YAML twins (the chain of `ism433_pulses` / `ism868_pulses` plus `dec` = `sensor_decode` and the packets output `readings`); a light end-to-end test per flow, `sdrk-pipeline/tests/ism_sensors_flows.rs` (seed 779): a generated scene with the trains of the Rust encoders, every reading reported once with its frequency. `examples/README.md` explains how to run both flows. The transmit path for the 868 MHz devices (D1146, D1147): `pulse_key` in mode `fsk` (+1 pulse, -1 gap, 0 outside a train; the square is the gate of the burst), the flow `lacrosse_868_tx.json` in the hardware repository (`fsk_mod`, gate with `mul` and `ook_mod`, 2 MS/s), `sdrk-live --mode sensors868`; tests `pulse_key.rs` (seed 778), `sensor_encode_kinds.rs` and, in the hardware copy, `sensors_tx.rs` (a virtual HackRF into the `sensors868` receiver).
- Test 2 (D1149): the rtl_433 cross-check instead of Python golden cases: `sdrk-pipeline/examples/sensor_iq.rs` and `tools/crosscheck_rtl433.py`; the CI tests build their trains with the Rust encoders (seed 637); test 4 (a flipped bit gives no reading, Nexus needs three equal frames, seed 646) and test 5 (out-of-range values and truncated rows, seed 647) and the decoders on random trains (seed 648, `sdrk-proto/tests/sensors_decoders.rs`).
- §4 block `SensorDecodeBlock` and kind `sensor_decode` (D1113 to D1116): joins the packets of a train, offers it to the enabled decoders, drops copies (same radio channel within `merge_s`, another within 0.5 s), `emit_unknown`, `center_hz`; the pipeline support (`NodePort for Packets`, `NodeRt::packets_in`, the validation exceptions, registration, 67 kinds, `schema/sdrk-pipeline-v1.json`); cost 50 per pulse train recorded in `docs/pipeline.md`. Tests: `sdrk-blocks/tests/sensor_decode.rs` (the block equals the decoders on the golden trains, test 6 with 20 chunk plans, seed 643, test 5 `emit_unknown`, seed 642, merging, joining, room, parameters, arena size) and `sdrk-pipeline/tests/sensor_kinds.rs` (validation, rates, `type_mismatch`, the encoder still cannot read a decoder, the flow against the block over 20 plans, the chain `channelize`, `band_pulse_detect`, `sensor_decode` on a scene of `sdrk_testkit::ism`, the indices after a late start, no allocation after build).
**Not met:** test 3, the whole chain with 200 transmissions per band (seeds 640 and 641), and test 7; the flows have a light end-to-end test per band instead (D1145, seed 779); the band and the pulse gap of the WH1080 are unconfirmed (D1109, D1140); the WH2 CRC variant is settled by the fact document (D1137).
**Not done yet:** a reading is written at its first copy, so `"repeats"` is the number of equal frames of one train, not of all copies (D1114, open item I46-2); no benchmark entry for the cycle tables (D1117).
**Not part of the current run:** the heavy end-to-end test 3 (200 transmissions per band; the M45.1 fixes are merged and decided that the ISM flows have no `noise_blank`, D1028, so nothing waits for it any more) and test 7 (real recordings).
