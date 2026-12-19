# M59 — OFDM synchronisation: `ofdm_sync`

> Plan: [PLAN.md › Phase 10](../PLAN.md#phase-10--digital-modes) · Depends on: [M28](M28-clock-drift.md), [M44.1](M44.1-qam-building-blocks.md) (`LockWatch`, composite with a controller), [M48](M48-gauss-noise.md), [M50](M50-xcorr-fft.md) (`correlate`), [M58](M58-ofdm-lanes.md), [M58.1](M58.1-ofdm-mod.md) (`ofdm_mod` as the test source) · Next: [M61](M61-dab-fic.md)

> **Status: planned** (written 2026-11-30 from the DAB gap analysis, §9 and §10). Second milestone of the DAB series. A generic OFDM synchroniser with a state machine; DAB mode I is the first preset (null symbol and phase reference symbol), DVB-T (guard correlation and continual pilots) the planned second. Decisions in §6.

## Goal

A composite `ofdm_sync` that takes the complex stream of a receiver at the nominal sample rate and delivers it corrected in frequency and sample clock, together with the start of every frame, so that `to_lanes` (M58) cuts the symbols at the right place: coarse frame timing, the fractional and the integer frequency offset, fine timing from the channel impulse response, sample clock tracking, and lock supervision. `ofdm_mod` of M58.1 as the transmitter and an OFDM channel in the testkit prove it.

## Why

OFDM falls apart with a frequency offset of a few per cent of the carrier spacing (1 kHz in DAB mode I) or a window that slides out of the guard. A cheap RTL-SDR is off by 10 to 50 ppm: 2 to 10 kHz at 200 MHz (2 to 10 carriers) and up to 100 samples per second of drift at 2.048 MS/s. Without this milestone nothing after `fft` works on a real signal. The backlog names it as step 4 of the DAB/DVB roadmap.

## Order

After M58 and M58.1. Independent of M57 and M60; M60 can run in parallel.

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

**In:** the composite `ofdm_sync` (`C32` → `C32` plus a packets output `frames`), its controller (state machine with `LockWatch`), the building blocks it needs that are not yet kinds (§2), the DAB preset (null symbol, phase reference symbol from EN 300 401 as a table in `sdrk_proto::dab`), the steering of `resample` from inside a composite (§4), the OFDM channel of the testkit (§5), golden cases, tests, `docs/blocks.md`, `docs/pipeline.md`, `docs/timing.md`, schema, WASM kind list, CHANGELOG, decisions log.

**Out:** the DVB-T preset (continual pilots, TPS; with the DVB-T milestone); channel coding (M60 on); transmitter identification (TII) in the null symbol (backlog); single-frequency-network echo handling beyond the guard (the guard length is the limit); `CQ15`.

## Specification

### 1. Structure

```text
in ─► rotate(nco, runtime freq) ─► resample(runtime ratio) ─► out (to to_lanes)
          ▲                              ▲
          └──────── controller ──────────┘   (null detection, guard correlation, reference correlation, impulse response)
                                             frames: packets with the sample index of each frame start, CFO, clock error, lock state
```

Feedback stays inside the composite (PLAN: no loops in the graph). The controller works on a copy of the corrected stream and sets the runtime parameters of `rotate` and `resample` at sample indices (the timed parameters of the pipeline).

### 2. States

1. **Search (coarse timing).** `mag` → `moving_sum` (M58, length = null symbol, `null_dip`) and its ratio to a longer moving sum; the frame start is the minimum below a threshold (`null_ratio_db`, runtime). For presets without a null symbol: `cp_corr` = `differential_demod` with lag `fft_size` (M58 kernel) → `moving_sum` over `guard_len`, maximum of the magnitude normalised by the energy (Van de Beek et al., 1997).
2. **Fractional frequency offset.** The angle of the guard correlation of step 1 over the symbols of one frame, divided by 2π × symbol length: ±½ carrier spacing.
3. **Integer frequency offset.** FFT of the first kept symbol (`fft` of M58) against the known reference (`reference` = table; DAB: the phase reference symbol), correlated over carrier shifts ±`max_integer_offset` (runtime, default 32 carriers): the shift with the largest magnitude. Works on differential products of neighbouring carriers when the timing is not yet exact (insensitive to a timing offset inside the guard).
4. **Fine timing.** `received · conj(reference)` per carrier → `ifft` → magnitude: the impulse response; the window is placed so that the first path above `path_threshold_db` lies `guard_margin` samples inside the guard. Sets `window_offset` of `to_lanes` through the `frames` packet.
5. **Tracking.** Per frame: fractional offset (step 2) and integer check (step 3) as a loop with gain `freq_loop_gain`; the **sample clock error** from the slope of the phase difference of the reference symbol over the carriers between consecutive frames (ppm), steering `resample` with gain `clock_loop_gain`; `LockWatch` on the reference correlation peak relative to its mean (loss after `max_misses` frames → back to state 1).

All thresholds and loop gains are runtime parameters with defaults fixed from tests 4 and 5 (decisions log).

### 3. Output

- `out`: the corrected `C32` stream, rate as the input.
- `frames`: one packet per frame start: sample index of the first kept symbol in `out` (after the dropped null), payload (little endian) CFO in Hz (`f32`), clock error in ppm (`f32`), reference correlation quality (`f32`, 0 … 1), state (`u8`), frame counter (`u32`). `to_lanes` takes it on its `start` port (M58 §3).

### 4. Steering `resample` from a composite

M28 gives a variable `resample` with a runtime ratio. This milestone checks that a composite can set it at a sample index with a resolution of 1e-9 (ppm steps of 0.001) and documents the group delay that the controller has to take into account. If the existing interface does not allow it, the smallest extension is specified here and logged.

### 5. Test kit and suite

`sdrk_testkit::ofdm::Channel`: multipath with up to 8 taps (delays up to the guard length, a DAB single-frequency-network profile), carrier offset (Hz, with a slow drift), sample clock offset (ppm), AWGN by Es/N0; deterministic by seed. `sdrk_suite::dab::FrameSource` (in the suite: it runs a kernel): random bits through `ofdm_mod` (`dab_mode1`, M58.1), with frame counter.

### 6. Decisions to confirm before the work starts

1. **Reference correlation in the frequency domain** (step 3) rather than `correlate` (M50) in the time domain: cheaper for 2048 carriers and robust to the timing offset; `correlate` stays as a cross-check in the tests.
2. **Loop structure:** one controller per frame (96 ms in DAB) instead of per symbol; enough for 50 ppm drift (about 10 samples per frame). Per-symbol phase tracking is not needed in DAB (differential), but would be for DVB-T (common phase error of M55).
3. **Recording:** a few seconds of a real ensemble (Band III) as a regression case is foreign data: not committed, test 7 `#[ignore]` with `SDRK_DAB_RECORDING`.

## Tests

Seeds 940 … 949.

1. **Golden cases** (seeds 940, 941): the phase reference symbol table and the integer-offset search on synthetic frames; the impulse-response timing on a two-path channel.
2. **Acquisition without noise** (seed 942): `FrameSource` → `Channel` (offset −20 … +20 kHz in steps of 2.5 kHz, clock ±50 ppm, no multipath) → `ofdm_sync` → `to_lanes` → … → `symbol_demap`: lock within 3 frames, bit errors 0 after lock, the reported CFO within 5 Hz and the clock error within 0.5 ppm.
3. **Noise and multipath** (seeds 943 to 945): Es/N0 6 to 15 dB, the SFN profile with echoes up to 200 µs: soft-bit BER within 1.5 times the result with ideal synchronisation (the M58 chain with known timing); lock kept over 1000 frames at 8 dB.
4. **False lock** (seed 946): 60 s of noise and 60 s of a wideband non-DAB OFDM signal (other `fft_size`): no `frames` packet in state *tracking*.
5. **Loss and re-acquisition** (seed 947): a 2 s gap of noise in a running signal: loss reported within `max_misses` frames, re-lock within 3 frames after the gap.
6. **Chunk invariance** (seed 948) and **kinds** (seed 949): the outputs in 20 chunk plans equal the whole run; the kind validates and lists its parameters; schema in sync.
7. **The recording** (`#[ignore]`): lock on a real ensemble; CFO, clock error and frame rate recorded in the decisions log; the soft bits reach M61 unchanged.

## Acceptance

R1.2 commands; `python tests/golden/generate.py --check`; `cargo test -p sdrk-blocks --all-features`; `cargo test -p sdrk-pipeline --all-features`; `cargo test -p sdrk-suite --features std`; `cargo xtask schema --check`; `cargo xtask check`; `cargo measure` for the block entry `ofdm_sync_dab` (cycles per input sample in state *tracking*). Test 7 by hand.

## Deliverables checklist

- [ ] Composite `OfdmSyncBlock` and kind `ofdm_sync` with its controller (states of §2), the `frames` output (§3)
- [ ] `resample` steering from a composite (§4), documented in `docs/timing.md`
- [ ] `sdrk_proto::dab`: phase reference symbol table and null symbol length used by the sync (the table itself comes with M58.1)
- [ ] `sdrk_testkit::ofdm::Channel`, `sdrk_suite::dab::FrameSource`
- [ ] Golden cases (seeds 940, 941), tests 1 to 6; test 7 run by hand
- [ ] `cargo measure` entry, `docs/performance.md`
- [ ] `docs/blocks.md`, `docs/pipeline.md`, schema, WASM kind list; README row; CHANGELOG; decisions log (thresholds, loop gains, numbers of tests 3 and 7)

## Status

Planned (written 2026-11-30). Nothing is implemented.
