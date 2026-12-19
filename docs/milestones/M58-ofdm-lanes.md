# M58 — OFDM demodulator on lanes: `to_lanes`, `fft`, `differential_demod`, `subcarrier_demap`, `ofdm_demod`

> Plan: [PLAN.md › Phase 10](../PLAN.md#phase-10--digital-modes) · Depends on: [M07](M07-fft.md), [M30](M30-two-port-blocks.md), [M44.1](M44.1-qam-building-blocks.md) (`symbol_demap`), [M45](M45-channelizer.md) (lane ports) · Next: [M58.1](M58.1-ofdm-mod.md) (the transmit side)

> **Status: planned** (written 2026-11-30 from the DAB gap analysis of the project, `analysen/dab-gap-analyse.md` §9 and §10). First milestone of the DAB series (M58 to M63). It holds the **receive** side; the transmit side, with the mirror names `from_lanes`, `ifft`, `differential_mod`, `subcarrier_map`, `symbol_map` and the composite `ofdm_mod`, is [M58.1](M58.1-ofdm-mod.md). Every block here is generic (OFDM on lanes); DAB transmission mode I is the first **preset**, DVB-T and the OFDM experiments of the LPD series are the next users. The numeric formulas of the kernels are fixed here; the DAB constants (frequency interleaving, QPSK bit order) are taken from ETSI EN 300 401 when the Python model is written and checked by the golden cases. The decisions to confirm before the work starts are in §9.

## Goal

The lane blocks that turn a synchronised complex stream into soft bits of an OFDM signal, without the synchronisation itself (M59) and without the transmit side (M58.1): serial to parallel with a guard interval and a **frame pattern** (`to_lanes`), the FFT of one lane step (`fft`), **differential detection** between steps or samples (`differential_demod`), a sliding sum (`moving_sum`), the selection and **permutation** of subcarriers (`subcarrier_demap`), the planar bit order of `symbol_demap`, and the composite `ofdm_demod` that chains them. With these, a DAB mode I signal with known timing and frequency (frames of the Python model) decodes to the soft bits of every OFDM symbol, bit for bit as the model.

## Why

The DAB analysis showed that sdrk has the parts below a lane step (the `fft` kernel, `Lanes<C32>` of M45, `symbol_demap`) but no block that works on all lanes of a step at once, no way to cut a stream into OFDM symbols with a guard interval, and no differential detection across symbols. The names `fft`, `ifft`, `to_lanes`, `from_lanes`, `subcarrier_map` and `subcarrier_demap` are reserved since M24.1 for exactly this. The same blocks serve DVB-T, DRM, ISDB-T, WLAN and the noise-like OFDM of the LPD analysis; only the presets differ.

## Order

M58 needs the FFT (M07), `mul` and `delay` (M30), `symbol_demap` (M44.1) and lane ports (M45). It does not depend on M51 to M57 and can run in parallel with M57.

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
- the kernels `differential_detect` (`C32`) and `moving_sum` (`f32`, `C32`) in `sdrk_core::kernels::ofdm`, Scalar, Reference, facade delegation, SIMD paths on every level (shared conventions §D), contract rows;
- the parameter `conjugate_b` of `mul` (all types of `mul`);
- the kinds `to_lanes`, `fft`, `differential_demod`, `moving_sum`, `subcarrier_demap` with their blocks, and the composite `ofdm_demod` (§8);
- the parameter `bit_order` of `symbol_demap` (the same parameter of `symbol_map` is M58.1);
- **lane step metadata** (§2) and `Lanes<T>` as a `ChainItem`;
- the preset `dab_mode1` of `to_lanes`, `subcarrier_demap` and `symbol_demap` (`bit_order`) in `sdrk_proto::dab`, shared with M58.1;
- golden cases, tests, `cargo measure` entries, `docs/blocks.md`, `docs/pipeline.md`, `docs/timing.md`, `docs/kernels.md`, schema, WASM kind list, CHANGELOG, decisions log.

**Out:** the transmit side (`from_lanes`, `ifft`, `differential_mod` with the kernel `differential_encode`, `subcarrier_map`, `bit_order` of `symbol_map`, `ofdm_mod`: M58.1); the pilot-based equalisation inside `ofdm_demod` (`equalize: pilots`, after M55); synchronisation (null symbol, frequency and timing, clock tracking: M59); channel coding (M60); `pilot_equalize` (M55, not needed by DAB); `CQ15` variants of the new kernels (backlog with the other digital `CQ15` variants, D529); FBMC.

## Specification

General rules of M19 and M29 apply. New kernels follow the shared conventions §D (SIMD rule, reduction order) of [CONVENTIONS-M49-M56.md](CONVENTIONS-M49-M56.md).

### 1. Kernel `differential_detect` and kind `differential_demod`

`y[n] = x[n] · conj(x[n − D])`, the product of the `mul` scalar (both products before the sum, no FMA, R6.5), for a lag `D ≥ 1`. The kernel keeps the last `D` inputs as state (block-size invariant, R6.2). On a stream the lag is in samples; on lanes it is in **steps** and applies per lane (`D` steps of `W` lanes kept).

- **Normalisation** (`normalize`): `none` (the product), `unit` (`y / |y|`, a zero product stays 0; one `sqrt_f32` and one division) or `power` (`y / (|x[n−D]|^2)`, the zero threshold of M55 §2.1). Soft bits of DQPSK use `none` (the amplitude is the reliability); `unit` is for displays and phase statistics.
- **Phase offset** (`phase_offset_deg`, build): a fixed rotation of the output by a constant factor (π/4-DQPSK puts the decision points on the axes with −45°). Exact for multiples of 90° (shared conventions §A), otherwise one complex product with a factor rounded once.
- **Frame reset** (`reset_on_frame`, lanes only): at a step with the frame-start mark (§2) the output is not written for that step (the step is the reference only) and the stored step is replaced. DAB: the phase reference symbol is step 0 of every frame.
- `differential_demod`: `C32` or `Lanes<C32>` in, the same type out, ratio 1 (minus one step per frame with `reset_on_frame`, timing `Variable` then). The transmit inverse `differential_mod` is M58.1.
- The same kernel is the **guard-interval correlation** of every OFDM synchroniser (`D` = FFT size, followed by `moving_sum` over the guard length) and the delay-and-multiply detector of the LPD analysis; M59 uses it so.

### 2. Lane step metadata and `Lanes` as a chain item

- Every lane step carries a `u32` **step tag**: bit 31 = frame start, bits 0 to 15 = the symbol index within the frame (0 = first kept symbol). Producers that know no frame (`channelize`) write 0. Lane blocks pass the tag of their input step unchanged (ratio 1) or as documented. The tag travels beside the lane values in the lane buffer (one `u32` per step); it is not a parameter and not a packet.
- `Lanes<T>` becomes a `ChainItem`, so that a `Chain` (M27) can carry lane blocks (today they are wired by hand, see `channel_select`). Frames and packets stay non-chain items.
- The pipeline shows the tag in `readStream` of a lane output only through a second accessor (`readLaneTags`), so that existing lane outputs do not change.

### 3. Kind `to_lanes`

`to_lanes`: `C32` stream → `Lanes<C32>` of width `fft_size`.

| Parameter | Unit, mutability, default; range | Meaning |
| --- | --- | --- |
| `fft_size` | I64, build, required; power of two 16 … 65536 | lane width |
| `guard` | enum, build, `cp`; `cp`, `zp`, `none` | guard form |
| `guard_len` | I64, build, 0; 0 … `fft_size` | samples of the guard per symbol |
| `frame` | list of segments, build, empty | the **frame pattern**: segments `{ len, keep }` in samples; a kept segment is one symbol (`len = guard_len + fft_size`), a dropped segment (null symbol, preamble) is skipped; the pattern repeats; empty = every symbol kept, no frame |
| `window_offset` | I64, **runtime**, 0; −`guard_len` … 0 | the FFT window starts this many samples before the end of the guard (fine timing inside the guard; a negative value takes part of the guard) |
| `start` | packets port `b` (optional) | a packet with a sample index (from M59) sets the start of the next frame; without it the frame starts at sample 0 |

- Output: one lane step per kept symbol, with the step tag (§2). Timing `Variable` when `frame` drops segments, else ratio `1 / (guard_len + fft_size)`.
- The transmit inverse `from_lanes` is M58.1.
- Preset `dab_mode1`: `fft_size` 2048, `guard` `cp`, `guard_len` 504, `frame` = `[{2656, drop}, 76 × {2552, keep}]` (196 608 samples = 96 ms at 2.048 MS/s). Values from EN 300 401 (transmission mode I), checked in the golden generator.

### 4. Kind `fft` on lanes

`Lanes<C32>` (width `N`) → `Lanes<C32>` (width `N`), one transform per step through the `fft` kernel of M07 (`C32`). The kind `ifft` (same parameters) is M58.1.

- `shift` (Bool, build, false): `fftshift` (DC in the middle, lane `k` = carrier `k − N/2`), so that the negative carriers come first.
- `scale` (enum, build, `none`; `none`, `unitary`, `inverse`): `none` as the kernel, `unitary` 1/√N, `inverse` 1/N (rounded once to f32).
- Step tags pass unchanged. Storage: the FFT plan and one step. Cost from the `fft` entry of M07.

### 5. Kernel `moving_sum` and kind `moving_sum`

`s[n] = Σ_{i=0}^{L−1} x[n−i]` for `f32` and `C32`.

- The running form `s[n] = s[n−1] + x[n] − x[n−L]` drifts in f32. The contract fixes a **block recomputation**: every `L` samples the sum is recomputed from the stored window in the reduction order of shared conventions §D.2, and between those points the running update is used. This bounds the drift and keeps SIMD bit-identical (the recomputation is a fixed tree, the update a fixed sequence). The exact schedule is fixed in the contract before the golden cases are generated.
- `output` (enum, build, `sum`; `sum`, `mean`), `length` L (I64, build, required; 1 … 65536), `decimation` (I64, build, 1; output every `decimation` samples).
- Users: the null symbol detector (power over the null length), the guard correlation sum (M59), `energy_detect` of the LPD analysis, burst detection.

### 6. Kind `subcarrier_demap`

`subcarrier_demap`: `Lanes<C32>` (width `N`) → `C32` stream (the selected carriers of every step, in output order) or `Lanes<C32>` (width `K`, `output: lanes`).

| Parameter | Meaning |
| --- | --- |
| `active` | list of carrier ranges in signed carrier numbers (−N/2 … N/2 − 1), build |
| `skip_dc` | Bool, build, true |
| `permutation` | `none`, `table` (a list of `K` indices), `lcg { a, c, modulus, keep_min, keep_max, skip }`, `bit_reverse`, `lfsr { taps, init, len }`; build |
| `output` | `stream` (default) or `lanes` |

- The permutation is computed once at construction into an index table (`K` `u16`), so the per-step work is a gather. No kernel: a gather has no arithmetic (the SIMD gather of M55 §6 may be used, it gives the same bits).
- The transmit inverse `subcarrier_map` (with pilots and reference symbols) is M58.1.
- Preset `dab_mode1`: `K` = 1536, the frequency interleaving of EN 300 401 (the sequence Π(i) = (13 Π(i−1) + 511) mod 2048, Π(0) = 0, keeping 256 ≤ Π ≤ 1792 without 1024, carrier k = Π − 1024, as `lcg { 13, 511, 2048, 256, 1792, 1024 }`), output order = the order of the interleaved data. To be checked against the standard in the golden generator.
- Step tags: in `stream` output the tag of a step is attached to its first carrier as a packet on an optional second output `tags` (so that `M60` can find frame starts in a soft-bit stream); in `lanes` output it passes.

### 7. `bit_order` of `symbol_demap`

`bit_order` (enum, build, `interleaved`; `interleaved`, `planar`) and `planar_block` (I64, build, 0): with `planar`, a block of `B` symbols gives first the `B` bits of the real parts (first bit of every symbol), then the `B` bits of the imaginary parts (QPSK), instead of two bits per symbol in turn. Defined for `bpsk` (no change) and `qpsk` only in this milestone; other constellations reject `planar` (`invalid_value`). DAB: `planar_block` 1536 (EN 300 401 QPSK symbol mapping: bit n and bit n + K of the symbol). The default keeps every existing flow unchanged.

### 8. Composite `ofdm_demod`

`C32` (synchronised) → `f32` soft bits, with the step tags on a packets output `tags`. Plan: `to_lanes` → `fft` → equalisation → `subcarrier_demap` → `symbol_demap`.

- `equalize` (enum, build, `differential`): `differential` = `differential_demod` on lanes (lag 1, `reset_on_frame`); `none` (coherent constellations with an external correction, tests); `pilots` is reserved for the milestone after M55 (`pilot_equalize`).
- Parameters: those of the four blocks a user sets, or `preset` (`dab_mode1`). The mirror of `ofdm_mod` of M58.1: the same preset gives the same layout on both sides.
- Synchronisation sits in front (`ofdm_sync`, M59), as `ddc` sits in front of `psk_demod`.

### 9. Cost, SIMD plan and reference rows

- `differential_detect`: lane-parallel over samples or lanes; SIMD on every level, the product order of `mul`. Reference row: VOLK `volk_32fc_x2_multiply_conjugate_32fc` (same work).
- `moving_sum`: SIMD on the recomputation tree and the update; reference row: none fair (VOLK has no sliding sum); information row: a C loop.
- `cargo measure` entries `differential_detect_2048`, `moving_sum_504`, each with `_scalar`; block entries for `to_lanes`, `fft` (lanes), `subcarrier_demap` with the DAB preset. Cycles per sample as in M13.1; `cargo xtask count --platform wasm32` for `simd128`.

### 10. Decisions to confirm before the work starts

1. **Step tag** as a `u32` beside the lane values (§2) instead of a packet stream: it changes the lane buffer of M45 (a new field, existing producers write 0).
2. **`moving_sum` schedule** (§5): block recomputation every `L` samples, or an exact integer accumulator (`i64` of the f32 bits is not exact) or Kahan summation; the recommendation is the block recomputation.
3. **Sources:** EN 300 401 only; open DAB implementations (welle.io, dablin, gr-dab, OnAir; GPL) are not read, at most compared as black boxes (rule of the DAB/DVB roadmap).

## Tests

Seeds 930 … 939.

1. **Golden cases** (`tests/golden/sdrk_golden/cases/ofdm.py`, seeds 930 to 933): `differential_detect` (stream, lag 1 and 2048; lanes, lag 1 with frame reset), `moving_sum` (`f32` and `C32`, L 504 and 2656, 10^5 samples, the drift bound of the schedule), `subcarrier_demap/dab_mode1` (the index table), `ofdm_demod/dab_mode1` (model frames to soft bits), `symbol_demap` `planar`; through the facade, `Scalar` and `Reference`, `==`, in 20 block orders.
2. **SIMD** (`sdrk-kernels-simd/tests/ofdm.rs`, seed 934): every level equals the scalar bit for bit, including NaN, ±∞ and subnormal inputs.
3. **Receive chain on model frames** (seed 935): the Python model writes 10 DAB mode I frames from random bits (time-domain samples, stored as a golden case); `to_lanes` → `fft` → `differential_demod` → `subcarrier_demap` → `symbol_demap`: the hard decisions equal the bits; the step tags count 0 … 75 per frame with the frame-start bit on step 0. (The loop with the sdrk transmitter is a test of M58.1.)
4. **DQPSK in noise** (seed 936): the frames of test 3 with AWGN of the testkit at Es/N0 4 to 12 dB: the bit error rate within 1.1 times the theory of differentially detected QPSK; `window_offset` of −guard/2 changes nothing without a channel.
5. **Chunk invariance** (seed 937): tests 3 and 4 in 20 chunk plans equal the whole run (R6.2).
6. **Kinds** (`sdrk-pipeline/tests/ofdm_kinds.rs`, seeds 938, 939): every kind validates, rejects wrong widths (`type_mismatch`), lists its parameters; `Lanes` in a `Chain`; `readLaneTags`; schema and descriptions in sync; the existing flows are unchanged by the `bit_order` and `conjugate_b` defaults.

## Acceptance

R1.2 commands; `python tests/golden/generate.py --check`; `cargo test -p sdrk-core --all-features`; `cargo test -p sdrk-kernels-simd --all-features`; `cargo test -p sdrk-blocks --all-features`; `cargo test -p sdrk-pipeline --all-features`; `cargo test -p sdrk-proto --all-features`; `cargo xtask schema --check`; `cargo xtask check` (names, cycles); `cargo measure` for the entries of §9.

## Deliverables checklist

- [ ] Kernels `differential_detect` and `moving_sum` (Scalar, Reference, facade, SIMD on every level, `docs/kernels.md` contract rows, `docs/backends.md`)
- [ ] `mul` parameter `conjugate_b`
- [ ] Lane step tags, `readLaneTags`, `Lanes` as `ChainItem` (`docs/blocks.md`, `docs/pipeline.md`)
- [ ] Kinds `to_lanes`, `fft`, `differential_demod`, `moving_sum`, `subcarrier_demap`; composite `ofdm_demod`; `bit_order` of `symbol_demap`
- [ ] `sdrk_proto::dab` with the mode I constants and presets (each with its clause of EN 300 401)
- [ ] Golden cases (seeds 930 to 933), Python model `ofdm.py`, tests 1 to 6
- [ ] `cargo measure` entries with `_scalar` entries, `docs/performance.md`
- [ ] `docs/milestones/README.md` row; `docs/blocks.md` reserved names (the reserved rows become entries); CHANGELOG; decisions log

## Status

Planned (written 2026-11-30). Nothing is implemented.
