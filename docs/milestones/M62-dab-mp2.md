# M62 — DAB audio (MP2): `dab_decode`, `mpeg_audio_parse`, `audio_decode`

> Plan: [PLAN.md › Phase 10](../PLAN.md#phase-10--digital-modes) · Depends on: [M22](M22-audio-filters.md), [M61](M61-dab-fic.md) · Next: [M63](M63-dab-plus.md)

> **Status: planned** (written 2026-11-30 from the DAB gap analysis, §9 and §10). Fifth milestone of the DAB series and the first with **sound**: the main service channel of one service and the MPEG-1/2 Audio Layer II (MP2) audio of classic DAB, decoded inside sdrk. The audio decoder is split into a bitstream part (`sdrk-proto`) and a synthesis kernel (`sdrk-core`), so it stays `no_std` and heap-free and needs no new crate layer. Decisions in §7.

## Goal

From IQ samples of one ensemble and a selected service to a 48 kHz (or 24 kHz) stereo audio stream: the subchannel of the service through time deinterleaving, depuncturing, Viterbi and energy dispersal (`dab_decode`), the MP2 frames with their programme-associated data (`mpeg_audio_parse`), the audio decoder (`audio_decode`, codec `mp2`) and the dynamic label (radio text) of the PAD (`pad_decode`). A flow `dab_receiver` ties it to `dab_demod` and the controller of M61.

## Why

MP2 is the audio of classic DAB. In Germany almost every programme is DAB+ (M63), but MP2 still runs in other countries, and it tests the whole main-service-channel chain (M60 at full size, the time interleaver, the subchannel change) with a codec that is small, patent-free and easy to model bit for bit. Layer II needs about one to two thousand lines and fits the rules of the lower layers (no heap, `no_std`, golden vectors), unlike AAC.

## Order

After M61. M22 is named for the audio conventions (rates, the stereo stream as `C32` with left in `re` and right in `im`, as `fm_stereo_demod`).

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

**In:**
- the composite `dab_decode` (§1), driven by `DabService` (M61);
- the kind `mpeg_audio_parse` (§2): MPEG audio frames with header check and the PAD split off;
- `sdrk_proto::mpa`: the Layer II bitstream (header, bit allocation, scale factor selection, scale factors, samples) of ISO/IEC 11172-3 and the lower sampling frequencies of ISO/IEC 13818-3, the allocation tables, the CRC;
- the kernel `mpa_synthesis` (`f32`): requantisation and the 32-band polyphase synthesis filter bank, with SIMD paths (§3);
- the kind `audio_decode` (§4) with the codec `mp2`; the codec parameter reserves `aac` for M63;
- the kind `pad_decode` (§5) with the dynamic label;
- long frames as packet fragments (§6);
- the flow `dab_receiver` (MP2 services);
- golden cases, tests, docs, schema, WASM kind list, CHANGELOG, decisions log.

**Out:** DAB+ (M63); the MOT slideshow and other X-PAD applications (backlog; the data group framing is prepared in §5); MP3 (Layer III) and Layer I; several services at once; playback in a browser (an application outside sdrk).

## Specification

### 1. Composite `dab_decode`

Soft bits of `dab_demod` (with frame tags) → `field_demux` (subchannel, runtime) → `bit_deinterleave` (DAB time interleaving, unit = bits of one logical frame, runtime) → `depuncture` (EEP or UEP profile, runtime) → `viterbi` (`k7_r4`, zero tail, one block per logical frame of 24 ms) → `additive_descramble` (DAB, restart per logical frame) → packets: the bytes of one logical frame (bit rate × 3 bytes), flagged with the CIF count, as fragments (§6).

- The runtime parameters come from `DabService::select` and change together at a CIF boundary; the composite reports `filled` (time interleaver full, about 360 ms after a change) and the Viterbi `margin` per frame.
- The same composite serves DAB+ (M63) and data services: it outputs bytes and knows no codec.

### 2. Kind `mpeg_audio_parse`

- Input: the byte packets of `dab_decode` (or any MPEG audio byte stream). Output: one packet per audio frame (fragmented, §6) with flags `CRC_OK`/`CRC_FAIL` (the optional CRC of the frame header), and the PAD bytes as a second output `pad`.
- Synchronisation on the sync word (12 ones) with a header check (layer, bit rate index, sampling frequency) and the frame length from the header; in DAB one frame per logical frame (1152 samples at 48 kHz = 24 ms; at 24 kHz the frame lasts 48 ms and spans two logical frames).
- DAB specifics as a parameter `trailer` (`dab_pad`): the last bytes of a DAB MP2 frame carry the F-PAD (2 bytes) and, before it, the X-PAD (variable, read backwards) and the scale factor CRC (EN 300 401, audio clause); they are split off and sent to `pad`.

### 3. Kernel `mpa_synthesis`

- `sdrk_proto::mpa` decodes the bitstream into, per granule, 32 sub-band samples per channel as integers with their scale factor index and quantisation class (no floating point in `sdrk-proto`).
- The kernel `mpa_synthesis` (`f32`, `sdrk_core::kernels::mpa`) requantises (the formula of ISO/IEC 11172-3, the scale factor table as `f32` constants) and runs the polyphase synthesis: the matrixing (a 64 × 32 cosine table or a fast DCT form, to be fixed before the golden cases) and the 512-tap window `D[i]` of the standard, 32 output samples per sub-band step. The contract fixes the summation order (bit-exact against the float32 model, shared conventions §D.2); the f64 model is the conformance guard (ISO/IEC 11172-4 sets the accuracy limits: the full-accuracy decoder RMS error below 2^-15 / √12 of full scale).
- State: the 1024-sample FIFO per channel. SIMD on every level (the window dot products are lane-parallel).

### 4. Kind `audio_decode`

- Input: frame packets (from `mpeg_audio_parse`, later from M63). Output: `C32` stereo stream (left in `re`, right in `im`; mono duplicated) at the codec rate; `resample` behind it for a fixed output rate.
- Parameters: `codec` (enum, build: `mp2`; `aac` reserved for M63), `conceal` (enum, runtime, `mute`: `mute`, `repeat`): what replaces a frame with `CRC_FAIL` or a missing frame (a gap in the CIF count).
- Timing: `Variable` (one frame of packets gives 1152 samples); the stream rate is the codec rate (48 000 or 24 000), fixed per service, a change of rate between services is an event and a rate change of the output (documented; the application restarts its sink).

### 5. Kind `pad_decode`

- Input: the PAD bytes (F-PAD and X-PAD) of `mpeg_audio_parse` (M62) or of the DAB+ access units (M63). Output: JSON text packets.
- This milestone: the X-PAD content indicators and the data group framing (with the CRC), the **dynamic label** (segments, toggle, the clear command, the character set of M61) → `{ "dl": "<text>" }`; DL Plus tags as raw values. MOT (slideshow) is backlog; its data groups are reported as `{ "app": 12, "raw": ... }`.

### 6. Long frames as packet fragments

`MAX_PACKET_BYTES` of M37 is 256; an MP2 frame at 384 kbit/s has 1152 bytes, a DAB logical frame up to 1152 bytes. Long frames go as several packets, every one but the last flagged `CONTINUED` (the convention of `sdrk_proto::pulses`, flag bit 16, moved to `PacketFlags` as a named flag), with a small `Assembler` in `sdrk-proto`. Decision 1.

### 7. Decisions to confirm before the work starts

1. **Fragments** (§6) instead of raising `MAX_PACKET_BYTES` (which grows every packet queue of the pipeline and the WASM buffers).
2. **Own MP2 decoder** (recommendation: small, `no_std`, golden vectors, embedded targets possible) instead of a dependency (Symphonia, MPL-2.0, `std`); Symphonia is used in a test as a black-box comparison only if `cargo deny` allows it as a dev-dependency.
3. **Sources:** ISO/IEC 11172-3 and 13818-3 (purchasable, not free) or the free description in EN 300 401 annexes plus published tables. The tables (allocation, window `D[i]`, scale factors) must come from a source whose use is allowed; to be checked before the work starts.
4. **Conformance**: the ISO/IEC 11172-4 test bitstreams (if their licence allows use in tests) or our own encoder model in Python.

## Tests

Seeds 970 … 979.

1. **Golden cases** (seeds 970 to 972): `mpa_synthesis` on random sub-band samples (float32 model), `==` through facade, `Scalar`, `Reference`; Layer II frames of the Python encoder model (mono, stereo, joint stereo, 48 and 24 kHz, 32 to 384 kbit/s) with the expected PCM.
2. **SIMD** (seed 973): every level equals the scalar bit for bit.
3. **Decoder accuracy** (seed 974): against the f64 model, RMS error below the full-accuracy limit of ISO/IEC 11172-4; a sine sweep keeps its amplitude within 0.1 dB.
4. **End to end** (seed 975): `FrameSource` (M59) with an MP2 service (generated frames with a dynamic label) → `dab_receiver`: the PCM equals the direct decoding of the frames after the interleaver fill; the dynamic label equals the sent text; a service change at runtime switches after the fill time without a crash or a stale frame.
5. **Noise** (seed 976): Es/N0 6 to 12 dB: frames with `CRC_FAIL` recorded; concealment applied; at 10 dB at most 1 % bad frames.
6. **Fragments** (seed 977): frames of every size reassemble; a lost fragment drops the frame.
7. **Chunk invariance** (seed 978) and **kinds and flow** (seed 979).

## Acceptance

R1.2 commands; `python tests/golden/generate.py --check`; `cargo test -p sdrk-core --all-features`; `cargo test -p sdrk-kernels-simd --all-features`; `cargo test -p sdrk-proto --all-features`; `cargo test -p sdrk-blocks --all-features`; `cargo test -p sdrk-pipeline --all-features`; `cargo xtask schema --check`; `cargo xtask check`; `cargo measure` for `mpa_synthesis` (with `_scalar`) and the block entry `dab_decode` at 128 kbit/s. By hand: a real MP2 service (where one is receivable) is audible and its dynamic label shown.

## Deliverables checklist

- [ ] Composite `dab_decode`; kinds `mpeg_audio_parse`, `audio_decode` (`mp2`), `pad_decode` (dynamic label)
- [ ] `sdrk_proto::mpa` (Layer II bitstream, tables, CRC); kernel `mpa_synthesis` (Scalar, Reference, facade, SIMD on every level, contract row)
- [ ] `CONTINUED` as a named `PacketFlags` flag and `Assembler` (§6)
- [ ] Flow `dab_receiver` (JSON and YAML)
- [ ] Golden cases (seeds 970 to 972), Python models `mpa.py`, tests 1 to 7
- [ ] `cargo measure` entries, `docs/performance.md`; `docs/kernels.md`, `docs/blocks.md`, `docs/pipeline.md`, schema, WASM kind list; README row; CHANGELOG; decisions log

## Status

Planned (written 2026-11-30). Nothing is implemented.
