# M61 — DAB FIC and ensemble: `bitfield_parse`, `frame_clock`, `dab_demod`

> Plan: [PLAN.md › Phase 10](../PLAN.md#phase-10--digital-modes) · Depends on: [M39.1](M39.1-afsk-ook-adsb.md) (JSON text packets as in `adsb_parse`), [M58](M58-ofdm-lanes.md), [M59](M59-ofdm-sync.md), [M60](M60-channel-coding-2.md) · Next: [M62](M62-dab-mp2.md)

> **Status: planned** (written 2026-11-30 from the DAB gap analysis, §9 and §10). Fourth milestone of the DAB series and the first with a visible result: the **ensemble and service list** of a real DAB multiplex. It builds the generic table-driven parser `bitfield_parse` and the frame flywheel `frame_clock` of the backlog, with the FIGs of DAB as their first tables. Decisions in §6.

## Goal

From IQ samples of one DAB ensemble to JSON text packets with the ensemble (identifier, label, date and time), its services (identifier, label, programme type, language), their components and subchannels (start address, size, protection), checked by the CRC of every FIB, together with a composite `dab_demod` that bundles M58 and M59, and a controller `dab_service` that keeps the ensemble table and computes the parameters of a selected service for M62 and M63.

## Why

The fast information channel (FIC) is the table of contents of a DAB multiplex; nothing in the main service channel can be found without it. It is also the best end-to-end test of M58 to M60: the FIB CRC proves the whole chain with one number, as the SYNC PDU did for TETRA in M57. The parser engine is generic: the backlog plans the same `bitfield_parse` for the PDUs of TETRA, the CSBKs of DMR, the FAC/SDC of DRM and DVB SI tables.

## Order

After M58, M59 and M60.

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
- the kind `bitfield_parse` (§1): a description table → JSON text packets, generic, with the FIG tables of DAB as its first data;
- the kind `frame_clock` (§2): a frame and CIF counter locked to frame starts;
- the FIC chain as the composite `dab_fic_decode` (§3) and the composite `dab_demod` (§4);
- the controller `dab_service` (§5) and its output;
- the flow `dab_ensemble` (JSON and YAML);
- `sdrk_proto::dab`: the FIG tables, the DAB character sets (EBU Latin based, UCS-2, UTF-8) to UTF-8, the FIB CRC preset;
- golden cases, tests, docs, schema, WASM kind list, CHANGELOG, decisions log.

**Out:** the MSC (M62, M63); FIG types and extensions not listed in §1 (later, as table data only); service information (SPI), announcements switching, TII; programme-associated data (M62).

## Specification

### 1. Kind `bitfield_parse`

- Input: packets (decoded bytes, MSB first). Output: JSON text packets (the format of `adsb_parse`), one per parsed element, and an event per table change.
- A **description table** is data, not code: a list of elements `{ name, bits, kind }` with `kind` = `uint`, `int`, `bool`, `enum { values }`, `bytes`, `text { charset }`, `optional { presence }` (an element present when a flag before it is set), `repeat { count | until_end }` (lists), `switch { on, cases }` (a type field selects the layout), `nested { table }`. Tables live in `sdrk_proto` modules as `const` data.
- Unknown types and extensions are passed as `{ "type": ..., "raw": "<hex>" }`, never dropped silently.
- The first tables (EN 300 401, FIG clauses; TS 101 756 for character sets and programme types): the FIB walk (FIG header: type 3 bits, length 5 bits; end marker 0xFF; padding), FIG 0/0 (ensemble identifier, change flags, CIF count), 0/1 (subchannel organisation: short form = UEP table index, long form = EEP option and level and size), 0/2 (services and their components), 0/3 (packet mode components), 0/10 (date and time), 0/13 (user applications), 0/17 (programme type), 0/18 and 0/19 (announcements), FIG 1 (labels: ensemble, service, component; 16 characters and the short-label mask), FIG 2 (extended labels, segments).

### 2. Kind `frame_clock`

- Input: frame-start events (packets of `ofdm_sync` M59 or `sync_detect` later). Parameters: `period` (samples or symbols), a list of nested counters `{ name, modulo }`, `max_misses`.
- Output: a packet per period with the counter values and a flag `predicted` (no event seen, flywheel), and an event `lost` after `max_misses`.
- A counter can be **set** from a decoded field (a runtime parameter written by a controller): DAB sets the CIF counter from FIG 0/0 (modulo 5000 in two parts: 0 … 19 and 0 … 249).
- DAB preset: period one transmission frame (96 ms), 4 CIFs per frame (mode I), CIF counter.

### 3. Composite `dab_fic_decode`

`field_demux` (preset `fic`) → `depuncture` (FIC profile) → `viterbi` (`k7_r4`, zero tail) → `additive_descramble` (DAB, restart per block) → split into FIBs (3 × 32 bytes per block) → CRC (`crc_bits` preset `dab_fib`; flag `CRC_OK`/`CRC_FAIL`) → `bitfield_parse` (FIG tables). Output: JSON packets of the FIGs of every FIB with `CRC_OK`; a reading `fib_crc_ok_rate`.

### 4. Composite `dab_demod`

`ofdm_sync` (DAB preset, M59) → `ofdm_demod` (`dab_mode1`, M58: `to_lanes` → `fft` → `differential_demod` → `subcarrier_demap` → `symbol_demap`) → soft bits of every symbol with frame tags. Outputs: `bits` (soft bits, f32), `frames` (packets of `ofdm_sync`), `fic` (the JSON packets of §3 when `fic: true`, default). Parameters: those of `ofdm_sync` that a user sets (thresholds, loop gains), the rest fixed by the preset.

### 5. Controller `dab_service`

Not a kind (as `LockWatch`): a controller type used by the composites of M62 and M63 and by applications.
- Keeps the ensemble table from the JSON of `dab_fic_decode` (ensemble, services, components, subchannels, labels), with a **reconfiguration** rule: a changed FIG 0/1 or 0/2 announced through the change flags of FIG 0/0 takes effect at the announced CIF count (`frame_clock`).
- `select(service_id or label)`: computes the subchannel parameters (start CU, size CU, the puncturing profile from the UEP index or the EEP option, the time-interleaving unit) and the audio type (MP2 or DAB+ from the ASCTy of FIG 0/2) and writes them as runtime parameters of `field_demux`, `bit_deinterleave` and `depuncture` at the next CIF boundary.
- Emits an event per state change (ensemble complete, service selected, reconfiguration).

### 6. Decisions to confirm before the work starts

1. **Table format of `bitfield_parse`**: `const` Rust data (recommendation; no parser at run time, `no_std`) or a JSON description loaded at build time.
2. **Character sets**: the complete EBU Latin table of TS 101 756 in `sdrk_proto` (about 256 entries).
3. **Name of the controller**: `dab_service` is not a kind (rule 10 of the names applies to kinds only); a Rust type `DabService`.
4. **Recording**: as M59 decision 3; the ensemble list of the recording is compared with a reference receiver as a black box and recorded.

## Tests

Seeds 960 … 969.

1. **Golden cases** (seeds 960, 961): FIBs built by the Python model for every FIG of §1 (minimum, maximum and reserved values), with their JSON; the FIC chain of one frame from soft bits to FIBs.
2. **Parser** (seed 962): every table of §1 on random valid FIGs round-trips (an encoder in the test builds the bytes from JSON); unknown types and lengths beyond the FIB are reported, not dropped; a FIB with a wrong CRC gives no FIG.
3. **End to end without noise** (seed 963): `FrameSource` of M59 with a generated ensemble (3 services, labels with non-ASCII characters, one reconfiguration) → `dab_demod` → `dab_fic_decode`: every FIB `CRC_OK`; the ensemble table equals the generated one; the reconfiguration takes effect at the announced CIF.
4. **Noise and multipath** (seed 964): the M59 channel at Es/N0 6 to 12 dB: the FIB CRC OK rate recorded; at 10 dB at least 99 %.
5. **`frame_clock`** (seed 965): events with gaps and jitter: the flywheel predicts within one sample; `lost` after `max_misses`; the counter set from a field.
6. **Chunk invariance** (seed 966), **kinds and flow** (seeds 967, 968): `dab_ensemble` validates and decodes a `cu8` rendering of test 3.
7. **The recording** (`#[ignore]`): ensemble, service list and FIB CRC OK rate recorded; compared with a reference receiver as a black box.

## Acceptance

R1.2 commands; `python tests/golden/generate.py --check`; `cargo test -p sdrk-proto --all-features`; `cargo test -p sdrk-blocks --all-features`; `cargo test -p sdrk-pipeline --all-features`; `cargo xtask schema --check`; `cargo xtask check`; `cargo measure` for the block entry `dab_demod` (cycles per input sample) and `dab_fic_decode` (per FIB). Test 7 by hand.

## Deliverables checklist

- [ ] Kinds `bitfield_parse` and `frame_clock` (generic), composites `dab_fic_decode` and `dab_demod`
- [ ] Controller `DabService` (§5)
- [ ] `sdrk_proto::dab`: FIG tables, character sets, FIB CRC preset (with clauses)
- [ ] Flow `dab_ensemble` (JSON and YAML)
- [ ] Golden cases (seeds 960, 961), tests 1 to 6; test 7 by hand
- [ ] `cargo measure` entries, `docs/performance.md`
- [ ] BACKLOG: `bitfield_parse` and `frame_clock` point to M61; README row; `docs/blocks.md`, `docs/pipeline.md`, schema, WASM kind list; CHANGELOG; decisions log

## Status

Planned (written 2026-11-30). Nothing is implemented.
