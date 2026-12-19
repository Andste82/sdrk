# M60 — Channel coding, part 2: pattern puncturing, delay-line interleaving, `field_demux`

> Plan: [PLAN.md › Phase 10](../PLAN.md#phase-10--digital-modes) · Depends on: [M37](M37-packet-ports.md), [M57](M57-tetra-bsch.md) (`viterbi`, `convolutional_encode`, `sdrk_proto::fec`, `lfsr`, `crc_bits`) · Next: [M61](M61-dab-fic.md)

> **Status: planned** (written 2026-11-30 from the DAB gap analysis, §9 and §10). Third milestone of the DAB series. It completes the generic channel-coding building blocks of the backlog that M57 left out: the **periodic pattern** form of `puncture`/`depuncture`, the **delay-line** form of `bit_interleave`/`bit_deinterleave`, the runtime form of `field_demux`, and packet tags. DAB gives the presets; DVB-T/S gives a second preset set that proves the generality. Decisions in §6.

## Goal

The blocks that take the soft bits of a frame apart and undo the channel coding of any convolutionally coded system with periodic puncturing and convolutional interleaving: cut fields out of a frame at offsets that can change at runtime (`field_demux`), undo a delay-line interleaver (`bit_deinterleave`), insert erasures by a puncturing profile (`depuncture`), and the existing `viterbi` and additive descrambler of M57 behind them, all as kinds with DAB and DVB presets.

## Why

M57 builds `viterbi` with the TETRA index rule of puncturing and the multiplicative block interleaver. DAB and DVB need the other forms that the backlog entry *Generic building blocks for framed digital modes* lists: puncturing by **32-bit patterns** with an unequal-protection profile per block (DAB) or one periodic pattern on a stream (DVB, 802.11), and the **convolutional (delay-line) interleaver** (DAB time interleaving over 16 logical frames, the Forney interleaver of DVB). DAB also changes the subchannel, and with it the profile and the field offsets, while running (a listener selects another service), so these must be runtime parameters, not a rebuilt pipeline.

## Order

After M57. Independent of M58 and M59.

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
- `sdrk_proto::fec::PatternPuncture` (§1) beside `IndexPuncture` of M57, and the kinds `puncture`/`depuncture` with both forms;
- `sdrk_proto::fec::DelayLineInterleaver` (§2) beside `MultiplicativeInterleaver`, and the kinds `bit_interleave`/`bit_deinterleave` with the rules `multiplicative` (M57), `row_column`, `table` and `delay_lines`;
- the kinds `viterbi` (block around the M57 kernel, zero tail, block length from the profile) and `additive_scramble`/`additive_descramble` (block around `sdrk_proto::lfsr`), if M57 delivers them only as crate-internal parts;
- `field_demux` (§3) with runtime fields and **packet tags** (§4);
- presets in `sdrk_proto::dab` and `sdrk_proto::dvb` (§5);
- golden cases, tests, docs, schema, WASM kind list, CHANGELOG, decisions log.

**Out:** Reed-Solomon (M63); `bitfield_parse` (M61); tail-biting and streaming termination of `viterbi` (backlog; DAB and the DVB inner code per block are zero-tail or long blocks); the SIMD path of `convolutional_encode` (backlog); LDPC.

## Specification

### 1. `PatternPuncture` and the kinds `puncture`/`depuncture`

- **Profile:** a list of segments `{ pattern, repeat }`; `pattern` is a bit string over the output bits of the mother code (length a multiple of `outputs` n; 1 = sent), applied `repeat` times. A profile is applied per **block** (`mode: block`, restarted at every block, the length of a block = the sum of the segments in mother-code bits) or periodically on a **stream** (`mode: stream`, one segment).
- `depuncture`: soft bits in, mother-code soft bits out, an erased position gets exactly `0.0` (the erasure convention of M57 §3). `puncture`: the inverse.
- The profile is a **runtime** parameter (a preset name with arguments, or an explicit list); a change takes effect at the next block start (the block boundary comes from the step tags or from a packet, §3).
- Kind parameters: `outputs` (2 … 4), `mode`, `profile`; `rule: index` keeps the M57 form.
- Presets (`sdrk_proto::dab`): the puncturing vectors PI_1 … PI_24 (32 bits each, 8 + i ones) and PI_X for the tail (EN 300 401, convolutional coding clause), the **FIC** profile (mode I: 21 × 128 bits with PI_16, 3 × 128 with PI_15, tail with PI_X, giving 2304 bits per block of 3 FIBs), the **EEP** profiles 1-A … 4-A and 1-B … 4-B as functions of the subchannel bit rate, the **UEP** table (64 entries: bit rate, protection level, L1 … L4 and PI1 … PI4). `sdrk_proto::dvb`: rates 1/2, 2/3, 3/4, 5/6, 7/8 of EN 300 744 on the K = 7 code. All values from the standards with their clause; the golden generator checks the code rate of every profile against the bit rate table.

### 2. `DelayLineInterleaver` and the rule `delay_lines`

- Parameters: `branches` B, `delays` (a list of B values or a rule: `linear { m }` → D[b] = b·m, `bit_reverse` → D[b] = bit-reversed b over log2 B bits), `unit` U (elements per delay step), `group` G (bits moved together: 1 for soft bits, 8 for bytes).
- Element `k` (of groups of G bits) goes to branch `k mod B` and leaves `D[b] · U` elements later. Interleaver and deinterleaver use complementary delays (`max D − D[b]`), so that the total delay is `max D · U` for every element.
- The storage is `max D · U · G` soft bits per instance, from the arena (R3). Element type of the store: `i8` (soft bits quantised by `viterbi_quantize` of M57) or `f32` (`store`, build, default `i8`). DAB one subchannel: up to 15 × 9216 = 138 240 values ≈ 135 kB in `i8`.
- Until the delay line is filled the output is erasures (0) and a flag `filled` (a reading) is false; after a **reset** (a service change) the same applies. The deinterleaver resets when its profile or `unit` changes.
- Presets: DAB time interleaving (`branches` 16, `bit_reverse`, `unit` = the bits of one logical frame of the subchannel, a runtime value); DVB outer interleaver (Forney, `branches` 12, `linear { 17 }`, `group` 8).

### 3. `field_demux` with runtime fields

- Input: a soft-bit stream (`f32`) with frame starts (the `tags` output of `subcarrier_demap`, M58 §6, on port `b`), or packets.
- `period` (elements per frame, build), a list of **fields** `{ name, offset, length, every }`; `offset` and `length` may be **runtime** (`every` selects every n-th frame, e.g. one CIF of four).
- Output: per field and frame one packet with the tag of the field (§4), or a stream for exactly one field (`output: stream`, for the soft bits of one subchannel into the decoder chain).
- DAB presets: `fic` (the 3 FIC symbols, 9216 bits, as 4 blocks of 2304), `cif` (the 72 MSC symbols as 4 CIFs of 55 296 bits), `subchannel { start_cu, size_cu }` (runtime: 64 bits per capacity unit).

### 4. Packet tags

`Packet` (M37) has no tag. Proposal (decision 1): bits 24 … 31 of `PacketFlags` hold a **tag** (0 = none), so that one packets output can carry several fields or subchannels and a small demux selects by tag. The flag bits in use (`CRC_OK` … `TRUNCATED`, `CONTINUED` of `sdrk_proto::pulses` at bit 16) stay where they are.

### 5. Kinds `viterbi` and `additive_descramble`

If M57 keeps `viterbi` and the scrambler crate-internal, this milestone adds the kinds:
- `viterbi`: soft bits (`f32`) in blocks (from a packet or a block length) → hard bits as packets (bytes, MSB first) and the quality reading `margin`; parameters `code` (preset: `tetra`, `k7_r2`, `k7_r4`), `termination` (`zero_tail`), `block_bits` (runtime) or `block_from: packets`.
- `additive_scramble`/`additive_descramble`: `lfsr` preset and restart per block (`restart: block | frame | never`); soft input (sign flip) or bytes. Presets DAB energy dispersal (x^9 + x^5 + 1, all ones, restart per logical frame and per FIC block), DVB (1 + x^14 + x^15).

### 6. Decisions to confirm before the work starts

1. **Packet tag** in the upper flag bits (recommendation) or a new field of `Packet` (changes the wire format of M37 and the WASM bindings).
2. **`i8` store** of the delay line by default (memory ÷ 4; the quantisation is the one `viterbi` does anyway).
3. **Kinds of M57 parts** (§5): here, or in M57 itself.
4. **DVB presets** in this milestone (recommendation, they test the generality at no extra code) or with the DVB-T milestone.

## Tests

Seeds 950 … 959.

1. **Golden cases** (seeds 950 to 952): PI_1 … PI_24 and PI_X, the FIC profile, every EEP profile at three bit rates, ten UEP entries; the DAB time interleaver over 20 logical frames; the Forney interleaver over 10 packets.
2. **Profiles** (seed 953): for every DAB and DVB profile, `depuncture(puncture(v))` restores every kept value and erases the others; the code rate equals the table value; the encoded length of a DAB subchannel per logical frame equals the subchannel size in capacity units × 64.
3. **Interleaver** (seed 954): `bit_deinterleave(bit_interleave(x))` equals `x` delayed by `max D · U`; the first `max D · U` outputs are erasures with `filled` false; a reset in the middle restarts the fill.
4. **Coding chain** (seed 955): random bits → `additive_scramble` → `convolutional_encode` (K7_R4) → `puncture` (EEP-3A, 96 kbit/s) → `bit_interleave` (DAB) → AWGN at Eb/N0 2 to 6 dB → `bit_deinterleave` → `depuncture` → `viterbi` → `additive_descramble`: BER recorded against a published curve of the code rate (no limit below 4 dB, zero errors over 10^6 bits at 6 dB).
5. **Runtime change** (seed 956): change `field_demux` offsets and the profile at a frame boundary: the output of the new subchannel is correct after the fill time, nothing of the old one leaks after the change.
6. **Chunk invariance** (seed 957) and **kinds** (seeds 958, 959).

## Acceptance

R1.2 commands; `python tests/golden/generate.py --check`; `cargo test -p sdrk-proto --all-features`; `cargo test -p sdrk-blocks --all-features`; `cargo test -p sdrk-pipeline --all-features`; `cargo xtask schema --check`; `cargo xtask check`; `cargo measure` for `depuncture_dab_eep3a`, `bit_deinterleave_dab` and `viterbi_k7_r4_block` (the M57 kernel on a DAB block of 2304 steps).

## Deliverables checklist

- [ ] `sdrk_proto::fec::PatternPuncture`, `DelayLineInterleaver` (with `row_column` and `table` rules)
- [ ] Kinds `puncture`, `depuncture`, `bit_interleave`, `bit_deinterleave`, `field_demux` (and `viterbi`, `additive_scramble`, `additive_descramble` per §5)
- [ ] Packet tags (§4), `docs/blocks.md` (packet ports), WASM `PacketFlags`
- [ ] Presets in `sdrk_proto::dab` and `sdrk_proto::dvb` with their clauses
- [ ] Golden cases (seeds 950 to 952), tests 1 to 6, `cargo measure` entries, `docs/performance.md`
- [ ] BACKLOG: the generic building blocks entry names M60 for the pattern form, the delay-line form and `field_demux`; README row; CHANGELOG; decisions log

## Status

Planned (written 2026-11-30). Nothing is implemented.
