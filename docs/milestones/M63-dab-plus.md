# M63 — DAB+: Reed-Solomon, superframe, `packet_split`, AAC through FDK

> Plan: [PLAN.md › Phase 10](../PLAN.md#phase-10--digital-modes) · Depends on: [M62](M62-dab-mp2.md) · Next: [BACKLOG](BACKLOG.md) (MOT slideshow, several services, DVB-T)

> **Status: planned** (written 2026-11-30 from the DAB gap analysis, §5, §9 and §10). Last milestone of the DAB series. DAB+ (ETSI TS 102 563) puts HE-AAC v2 audio into the subchannel that M62 decodes, with an outer Reed-Solomon code and a superframe of five logical frames. sdrk decodes everything up to the AAC access units; the AAC decoding itself is done by the Fraunhofer FDK AAC library through an optional binding outside the `no_std` layers, because no Rust decoder handles HE-AAC v2 with 960-sample frames. Decisions in §7.

## Goal

From the byte packets of `dab_decode` (M62) of a DAB+ service to a 48 kHz (or 32 kHz) stereo audio stream and the radio text: superframe synchronisation by the fire code, byte deinterleaving and Reed-Solomon correction, the access units with their CRC, the AudioSpecificConfig, AAC decoding and the PAD of the access units. With it the DAB+ programmes of a German multiplex become audible.

## Why

Almost every DAB programme in Germany is DAB+. The building blocks are generic: `rs_decode`/`rs_encode` serve DVB-T/C, ATSC and CCSDS; `sync_detect` with a CRC domain serves MPEG-TS and the DRM audio superframe; `packet_split` serves DRM and MPEG-PES.

## What "DAB+ variants" means here

DAB+ is one format (TS 102 563); a service differs only by parameters that the superframe header carries and the decoder reads every 120 ms:
- the **sampling rate** of the output (32 or 48 kHz, `dac_rate`),
- **SBR** on or off (`sbr_flag`; with SBR the AAC core runs at half the rate: HE-AAC),
- **stereo or mono** (`aac_channel_mode`) and **parametric stereo** (`ps_flag`; HE-AAC v2, mono core with stereo side information),
- MPEG Surround (`mpeg_surround_config`, rare; decoded as stereo),
- the **bit rate** of the subchannel (8 to 192 kbit/s, in steps of 8), which sets the superframe size and the Reed-Solomon interleaving depth.

From `dac_rate` and `sbr_flag` follow the number of access units per superframe (2, 3, 4 or 6) and the AAC core rate (16, 24, 32 or 48 kHz). The decoder is configured from these fields; there is no per-station code path. What sdrk does not handle is only the codec itself (§4).

## Order

After M62.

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
- `sdrk_proto::fec::ReedSolomon` (§1) and the kinds `rs_decode`/`rs_encode`;
- byte deinterleaving of the superframe as the `row_column` rule of `bit_deinterleave` with `group` 8 (M60);
- the public kind `sync_detect` with the domains `crc` and `sync_word` over bytes (§2); the domains `samples`, `soft_bits` and `phase_steps` of the backlog stay there;
- the kind `packet_split` (§3);
- the composite `dab_plus_decode` (§3) and the AudioSpecificConfig (§4);
- the codec `aac` of `audio_decode` as a **codec hook** in `sdrk-pipeline` (a trait an application registers) and the binding crate `crates/sdrk-fdk-aac` that implements it with FDK AAC (§5);
- PAD from the data stream element of the access units into `pad_decode` (M62);
- the flow `dab_receiver` extended to DAB+ services;
- golden cases, tests, docs, schema, WASM kind list, CHANGELOG, decisions log.

**Out:** the MOT slideshow (backlog); xHE-AAC (not used in DAB+); playback in a browser (an application outside sdrk); a Rust AAC decoder (none exists for HE-AAC v2 with 960 samples; revisit when one does).

## Specification

### 1. `ReedSolomon` and the kinds `rs_decode`/`rs_encode`

- Generic over GF(2^m), m = 3 … 8: field polynomial, first consecutive root, root spacing, `n`, `k`, shortening; errors and erasures (Berlekamp-Massey, Chien search, Forney); on failure the word stays unchanged and the flag is `CRC_FAIL`-like (`RS_FAIL`); corrected symbols counted (`CORRECTED`).
- `sdrk-proto` (no signal processing, heap-free tables as `const`); the kind wraps it for byte packets. SIMD is not planned (a few codewords per superframe); `cargo measure` records cycles per codeword.
- Presets: DAB+ RS(120,110) shortened from (255,245), field polynomial x^8 + x^4 + x^3 + x^2 + 1 (TS 102 563); DVB RS(204,188) shortened from (255,239) (EN 300 744); checked by golden cases.

### 2. Public kind `sync_detect` (domains `crc` and `sync_word`)

- `domain: crc { preset, offset, span }`: a frame starts where the CRC over `span` bytes at `offset` checks; `domain: sync_word { bits, mask, max_errors }`: a byte pattern.
- `period` (bytes, runtime), `confirm` (checks needed before lock), `max_misses`; output: the frames as packets (fragmented, M62 §6) and lock events. A flywheel as `frame_clock` (M61).
- DAB+ preset: the **fire code** of TS 102 563 (a CRC-16 over the 9 header bytes that follow it), period = superframe (5 logical frames). Because the RS decoding comes after the byte deinterleaving and the fire code is checked before it, the search runs on the five candidate alignments of logical frames (the CIF count gives the phase once found).

### 3. Kind `packet_split` and composite `dab_plus_decode`

- `packet_split`: one packet (a superframe) → several packets (access units) by a layout read from the packet: `start_addresses { count_from, address_bits }` or `length_list`; `crc_per_unit` (preset: CRC-16 CCITT inverted at the end of every AU); the header fields through a small `bitfield_parse` table (M61).
- `dab_plus_decode`: the byte packets of `dab_decode` → `sync_detect` (fire code) → `bit_deinterleave` (`row_column`, 120 rows × s columns, `group` 8, s = bit rate / 8 kbit/s) → `rs_decode` (RS(120,110), s codewords) → `packet_split` (AUs) → outputs `au` (access units, fragmented) with the AudioSpecificConfig as the first packet after a change, and `pad` (the data stream element of each AU).

### 4. AudioSpecificConfig

Built from the superframe header (ISO/IEC 14496-3 §1.6.2.1, TS 102 563): audio object type 2 (AAC LC) with explicit hierarchical signalling of SBR (type 5) and PS (type 29) when the flags are set, the core sampling frequency index, the channel configuration, **`frameLengthFlag` = 1 (960 samples)**. Emitted as a packet with a tag `asc` whenever a header field changes; `audio_decode` reconfigures on it.

### 5. Codec `aac`: hook and FDK binding

- `sdrk-pipeline` gets a trait `AudioCodec` (std): `configure(asc: &[u8])`, `decode(au: &[u8], out: &mut [C32]) -> Result<usize>`, `conceal(out)`; `audio_decode` with `codec: aac` calls the codec registered for the name `aac` on the pipeline builder; without one the flow is rejected (`codec_missing`).
- `crates/sdrk-fdk-aac` (layer `app`: may depend on anything, R2) implements it with FDK AAC (raw transport with the ASC, 960-sample frames, SBR and PS on). The crate is optional and not a default member of the workspace build; `cargo deny` gets an exception for the FDK licence (decision 1).
- No SIMD or golden vectors for the codec (foreign code); the tests check the integration (§Tests 4, 5).

### 6. Error handling and concealment

A superframe with a failed fire code or an uncorrectable RS word gives its AUs `CRC_FAIL`; an AU with a failed CRC is concealed by the codec (FDK has its own concealment) or muted, per `conceal` of `audio_decode`.

### 7. Decisions to confirm before the work starts

1. **FDK AAC**: its licence is free but grants no patent rights (Debian puts it in non-free). Allowed as an optional binding outside the default build (recommendation), or not at all (then DAB+ stops at the access units and an application decodes them).
2. **Alternative libxaac** (Android, Apache-2.0): only if a prototype shows that it decodes 960-sample HE-AAC v2 correctly.
3. **Codec hook in `sdrk-pipeline`** (recommendation) instead of a new crate layer for codecs (which would change R2 in every milestone file).
4. **`sync_detect` public here** with two domains, or first as its own milestone with all four domains (TETRA needs the phase steps).
5. **faad2** (GPL) is not used, not even optionally (licence of the repository).

## Tests

Seeds 980 … 989.

1. **Golden cases** (seeds 980, 981): RS(120,110) and RS(204,188) codewords with 0 … t errors and erasures; superframes of the Python model (every combination of `dac_rate`, `sbr_flag`, `aac_channel_mode`, `ps_flag`; bit rates 32, 64, 96, 192 kbit/s) with their AUs and ASC.
2. **Reed-Solomon** (seed 982): every pattern of up to t errors (and 2t erasures) corrected on 10^4 random words per preset; t + 1 errors detected or miscorrected at the rate theory allows (recorded); the word unchanged on failure.
3. **Superframe** (seed 983): `sync_detect` locks within 2 superframes on every alignment; `packet_split` gives the AUs of the model; a corrupted AU is flagged, its neighbours pass.
4. **End to end with a codec stub** (seed 984): `FrameSource` with a DAB+ service whose AUs are known bytes → `dab_receiver` with a test codec that records the AUs and the ASC: they equal the sent ones after the interleaver fill; a header change gives a new ASC at the right superframe.
5. **FDK integration** (`crates/sdrk-fdk-aac/tests`, seed 985, not in the default CI run): AUs of a reference HE-AAC v2 960 stream (encoded with FDK in the test from a generated signal) decode to PCM whose spectrum matches the source (SNR above a recorded limit); mono, stereo and PS cases.
6. **Noise** (seed 986): Es/N0 6 to 12 dB: RS corrections and AU CRC failures recorded; at 10 dB at most 1 % failed AUs.
7. **Chunk invariance** (seed 987), **kinds and flow** (seeds 988, 989).
8. **A real DAB+ service** (by hand, `#[ignore]`): a German multiplex is audible; AU CRC OK rate and RS corrections recorded in the decisions log.

## Acceptance

R1.2 commands; `python tests/golden/generate.py --check`; `cargo test -p sdrk-proto --all-features`; `cargo test -p sdrk-blocks --all-features`; `cargo test -p sdrk-pipeline --all-features`; `cargo xtask schema --check`; `cargo xtask check`; `cargo deny check`; `cargo measure` for `rs_decode_120_110` (per codeword) and the block entry `dab_plus_decode` at 96 kbit/s. Test 5 runs in a separate CI job that builds `crates/sdrk-fdk-aac`; test 8 by hand.

## Deliverables checklist

- [ ] `sdrk_proto::fec::ReedSolomon` with presets; kinds `rs_decode`, `rs_encode`
- [ ] Public kind `sync_detect` (domains `crc`, `sync_word`); `docs/blocks.md` (the reserved name becomes an entry; the other domains stay in the backlog)
- [ ] Kind `packet_split`; composite `dab_plus_decode`; the ASC builder
- [ ] `AudioCodec` hook and `codec: aac` of `audio_decode`; crate `crates/sdrk-fdk-aac`; `deny.toml` exception with its reason
- [ ] `pad_decode` fed from the AU data stream element
- [ ] Flow `dab_receiver` for DAB+ services
- [ ] Golden cases (seeds 980, 981), tests 1 to 7; tests 5 and 8 as described
- [ ] `cargo measure` entries, `docs/performance.md`; README row; BACKLOG (Reed-Solomon, `sync_detect`, DAB roadmap step 5 point to M60 to M63); CHANGELOG; decisions log

## Status

Planned (written 2026-11-30). Nothing is implemented.
