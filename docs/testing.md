# Testing with virtual devices and the loopback channel

The test code is split into three crates:

- `sdrk-testkit` (published): the tools to test code that uses SDRk: signal generators, meters, the channel impairments (`impair`), the golden vector reader (`golden`, feature `std`), the conformance checks of the device interface and `Failure`. It depends on `sdrk-io`, `sdrk-core` and `sdrk-proto` only, so the tests of every crate above the core may use it.
- `sdrk-io-virtual` (published): the virtual devices for the stream traits and the loopback channel simulator, above `sdrk-testkit`.
- `sdrk-suite` (`tests/suite`, not published): our own test cases, the end-to-end chains, the baseline loader and the runner of the on-target suite, with the integration tests in `tests/suite/tests`.

What a kernel needs is R100; the block-size invariance is described in [architecture.md](architecture.md#block-size-invariance). Every test states its own set-up, seeds and criteria in its code; this file names the tools and where the tests live.

## Virtual devices

- `VirtualRx`: a deterministic signal source delivered in chunks, with gaps and an anchor.
- `VirtualTx` (`no_std`): a `TxStream` that stores what is written in caller storage, records every call and injects `UNDERRUN` and `LATE` statuses for `poll_status` at configured sample indices.

## Loopback channel

`loopback::Loopback` (`sdrk-io-virtual`, feature `std`) connects a `TxStream` to an `RxStream` through a channel with delay, attenuation, frequency offset and noise on one shared timeline; its crate documentation gives the model. Every sample depends only on its absolute index, so any chunking gives the same samples.

## Channel impairments, PSK test signal and BER meter

The digital-mode tests build their channel from the impairments of `sdrk_testkit::impair` (feature `std`): `Awgn` (also from Eb/N0), `FrequencyOffset`, `PhaseNoise`, `ClockDrift`, `Multipath` (with the presets `mild` and `severe`) and `ChannelChain`. Each implements `Impairment`, keeps its state, so chunked processing equals processing at once, and works on `Complex64`; the rustdoc gives the models. `r#gen::PskTest` makes the BPSK/QPSK test signal from the absolute sample index, `sdrk_proto::prbs` the test bits, and `ber::BerMeter` (`no_std`) measures the bit error rate of a PRBS from hard bits: self-synchronizing, with slips counted and a 95 % interval.

The channel tests are in `tests/suite/tests/channel_ber.rs` and `channel_multipath.rs`; the BER tests of the demodulators in `tests/suite/tests` (`e2e_symbol_sync.rs`, `e2e_fsk.rs`, `psk_ber_*.rs`, `qam_ber.rs`), the loops of whole flows in `crates/sdrk-pipeline/tests` (`qpsk_loop.rs`, `qam_loop.rs`, `gfsk_flows.rs`, `aprs_flows.rs`, `ook_flows.rs`, `adsb_flows.rs`, `morse_flows.rs`). The BER and loop tests are among the slowest of the workspace in the unoptimized test profile; `--nocapture` prints their measured values.

## Carrier recovery tests

`tests/suite/tests/costas_lock.rs` holds the lock tests of the carrier loop (lock, no lock on noise, unlock when the signal goes), `psk_ber.rs` and `psk_variants_ber.rs` the BER tests of every PSK variant through `psk_mod` and `psk_demod`, each against its theory.

## RDS reference signal

The reference signal comes from the independent NumPy modulator `tests/golden/sdrk_golden/cases/rds.py`; the committed case `rds/reference_short` holds one carousel period. The end-to-end tests need longer signals, which are not committed: `sdrk_testkit::rds::RdsReference` (`no_std`, caller storage) re-synthesizes the signal operation for operation, checked against the case by `tests/suite/tests/golden_rds_reference.rs`. `generate.py --emit rds_reference` writes a long Python signal that the ignored tests read from `SDRK_RDS_REFERENCE`. The block tests are in `sdrk-blocks/tests/rds_blocks.rs`, the flow tests of `fm_rds_receiver` in `sdrk-pipeline/tests/fm_rds.rs` (the suite cannot depend on the pipeline).

## Equalizer tests

`tests/suite/tests/golden_dot_complex_equalize.rs` runs the golden cases of `equalize` and `dot_complex` on every implementation, whole and in chunk plans; `psk_ber_multipath.rs` holds the BER tests of `psk_demod` with the equalizer through `Multipath`, `qam_ber.rs` those of `qam_demod`.

## Channelizer tests

The kernel `channelize` is tested in `sdrk-kernels-scalar/tests/kernels_channelize.rs`, `sdrk-kernels-simd/tests/channelize.rs` and `tests/suite/tests/golden_channelize.rs`; the lane streams in `sdrk-blocks/tests/lanes.rs` and `sdrk-pipeline/src/lanes_test.rs`; the kinds `channelize` and `channel_select` in `sdrk-blocks/tests/channelize_blocks.rs` and `sdrk-pipeline/tests/channelize_kinds.rs`. The flow `pmr446_monitor` runs on the NFM channel scenes of `sdrk_testkit::nfm::ChannelScene` (`sdrk-pipeline/tests/pmr446.rs`): a scene renders transmitters with tone, noise or silence audio from seeded streams, so it gives the same samples in any chunking.

## OFDM tests

- The kernels `differential_detect`, `differential_encode` and `moving_sum`: `sdrk-kernels-scalar/tests/kernels_differential.rs`, `kernels_differential_encode.rs` and `kernels_moving_sum.rs` (state, lengths, formula, `Reference`), `sdrk-kernels-simd/tests/differential.rs`, `differential_encode.rs` and `moving_sum.rs` (every level against the scalar).
- The blocks and kinds `to_lanes`, `fft`, `subcarrier_demap` and the planar order of `symbol_demap`: `sdrk-blocks/tests/ofdm_blocks.rs` and `sdrk-pipeline/tests/ofdm_kinds.rs`; `differential_demod`, `moving_sum` and the composite `ofdm_demod`: `sdrk-blocks/tests/ofdm_demod_blocks.rs` and `sdrk-pipeline/tests/ofdm_demod_kinds.rs`, there also the anchors, the rates and the gaps behind symbols without output.
- The transmit blocks `subcarrier_map`, `ifft`, `from_lanes` and the planar order of `symbol_map`: `sdrk-blocks/tests/ofdm_transmit_blocks.rs` (golden cases, chunk plans, index mapping, extremes) and `ofdm_mirror_blocks.rs` (each in front of its receive block gives the input back); `differential_mod` and the composite `ofdm_mod`: `sdrk-blocks/tests/ofdm_mod_blocks.rs` (also the composite against the chain of its building blocks) and the same mirror tests; their kinds: `sdrk-pipeline/tests/ofdm_mod_kinds.rs` (the flow against the blocks, pushed and pulled, the receiver behind the transmitter, widths, anchors, rates and gaps).
- `tests/suite/tests/golden_ofdm.rs` holds the golden cases of the OFDM receiver and transmitter, through the blocks and through the kernels of `Sdrk`, `Scalar` and `Reference`; `tests/suite/tests/ofdm_receive.rs` receives model frames of DAB transmission mode I, also in noise against the theory of differentially detected QPSK.
- `tests/suite/tests/ofdm_loop.rs` runs `ofdm_mod` into `ofdm_demod` in DAB transmission mode I, without a channel and in noise against the same theory, with and without an edge window; it also measures the power outside the carriers against the theory of the pulse and beside the masks of EN 302 077, and the drift of `differential_mod` without frames. `--nocapture` prints the values.
- The synchronisation `ofdm_sync`: `sdrk-blocks/tests/ofdm_sync_blocks.rs` on a small frame of its own (the golden cases `ofdm_sync/integer_offset` and `ofdm_sync/two_path`, 20 chunk plans with and without a null symbol, also on a frame of 64 points, parameters, construction, extremes) and `sdrk-pipeline/tests/ofdm_sync_kinds.rs`; `tests/suite/tests/ofdm_sync.rs` in DAB transmission mode I behind `sdrk_suite::dab::FrameSource` and the channels of `sdrk-testkit` (`Multipath::single_frequency_network`, `FrequencyOffset::with_drift`): acquisition over offsets and clocks, noise and echoes against ideal synchronisation, false lock, loss and re-lock, the cross-check with `correlate` in the time domain. The runs of 1000 frames and of two minutes are ignored and run in the `soak` job of the nightly CI (`--profile emulated -- --ignored`); the one on a recording (`SDRK_DAB_RECORDING`) runs by hand.
- The fast information channel of DAB: the tables of its groups and the character sets in `sdrk-proto/tests/dab_fig.rs` (the golden cases `dab/fig` and `dab/fic`); `field_demux`, `bitfield_parse`, `frame_clock`, `dab_fic_decode`, `dab_demod` and `DabService` in `sdrk-blocks/tests/frame_blocks.rs` and `dab_service.rs`, the kinds and the flow `dab_ensemble` in `sdrk-pipeline/tests/dab_kinds.rs`; `tests/suite/tests/dab_fic.rs` behind `sdrk_suite::dab::EnsembleSource`, whose encoder of the groups (`sdrk_suite::dab_fig`) is the inverse of the tables: random groups of every table, an ensemble with a reconfiguration from samples to the service table, noise and echoes. The run on a recording (`SDRK_DAB_RECORDING`) runs by hand.
- The suite cases `differential_encode_c32`, `extremes_differential_encode` and `backend_vs_scalar_differential_encode` run alone in `tests/suite/tests/suite_differential_encode.rs`, those of `differential_detect` and `moving_sum` in `suite_differential_detect.rs` and `suite_moving_sum.rs`.

## ISM band transmissions

`sdrk_testkit::ism` generates the bursts of short-range devices: a `Transmission` in one of the codings `Pwm`, `Ppm`, `Manchester` and `Fsk`, with repeats and a timing error, `Transmission::runs` as the description a detector has to recover, and a `Scene` of up to 64 transmissions with band noise, interferers and the receiver's clock error, evaluated per sample index. The block `band_pulse_detect` is tested in `sdrk-blocks/tests/band_pulse_detect.rs` and `band_pulse_golden.rs`, its kind and flows in `sdrk-pipeline/tests/ism_kinds.rs` and `ism_flows.rs`.

The sensors have no Python golden cases. Their reference is `rtl_433`, run as an external program on IQ files (its code is never read or copied; it is not part of the CI): `crates/sdrk-pipeline/examples/sensor_iq.rs generate DIR` writes a `cu8` file and a JSON file of what was sent per encoder, `sensor_iq decode FILE --band 433|868` decodes a file with our receiver chain, and `tools/crosscheck_rtl433.py --iq-dir DIR [--recording FILE[:TEMP:HUM]]` compares what was sent, what `rtl_433` decodes and what our decoder decodes (exit status 77 without `rtl_433`). The tests of the CI need no `rtl_433`: the round trips of every device in `sdrk-proto/tests/sensors_*.rs` and `slicers.rs`, the blocks in `sdrk-blocks/tests/sensor_decode.rs`, `sensor_encode.rs` and `pulse_key.rs`, the kinds in `sdrk-pipeline/tests/sensor_kinds.rs` and `sensor_encode_kinds.rs`, and the flows in `ism_sensors_flows.rs`.

## RDS transmit

The kernel goldens of `rds_shape` and `stereo_encode_rds` run in `tests/suite/tests/golden_rds_tx.rs`, the blocks in `sdrk-blocks/tests/rds_tx_blocks.rs` (with the cross-check against the Python modulator, `rds_encode/cross_check_585`), and the loop of `fm_stereo_rds_transmitter` into the receiver chain of `fm_rds_receiver` in `sdrk-pipeline/tests/rds_tx.rs`.

## System tests

The workspace member `sdrk-system-tests` (`tests/system`) runs the example flows over the loopback channel and against each other:

| Test | What it shows |
| --- | --- |
| `fm_over_loopback_f32`, `fm_over_loopback_q15` | `fm_transmitter.json` through a channel with delay, attenuation, offset and noise into `fm_receiver.json`: the SINAD of the audio |
| `loop_fm_flat_*`, `loop_fm_peak_*`, `loop_nfm_*` (`tests/loop_fm.rs`) | the transmitter flows into the receiver flows without a channel: a flat audio response, the peak deviation with and without the `shape` node, the NFM SINAD |
| `burst_timing_loopback` | the delay-compensated anchor puts a burst within one output sample period of `tx_time + delay` |
| `two_stations_no_crosstalk` | two stations in one flow with two branches: no crosstalk |
| `long_run_no_drift` | from start index `2^50`, the output counts and the anchor times follow the exact formulas; the ten-minute variant is `#[ignore]` and runs nightly |
| `event_propagation_exact` | random events appear at exactly the index of the [mapping rule](architecture.md#index-domains-in-the-pipeline) |
| `sigmf_roundtrip_pipeline` | a recording through `SigmfWriter` and `SigmfReader` gives the same audio and events as pushing the blocks directly |

The loops of the AM and SSB blocks are in `tests/suite/tests/e2e_am_ssb_loop.rs`, the stereo receiver chain in `sdrk_suite::e2e_stereo` (`tests/suite/tests/e2e_stereo.rs`); they need `std` and are not suite cases.

## The SIMD backend in the suite and in CI

The suite runs through `Sdrk`, so every case exercises the SIMD backend where the platform has one; the cases `backend_vs_scalar_*` compare every accelerated kernel and type with the scalar (bit-exact kernels bit for bit, tolerance kernels by the SNR of their contract against the reference and their states bit for bit) at the lengths that fit the arena of the tier, with extreme inputs and random chunk plans. The end-to-end chains of `sdrk_suite::e2e` keep their thresholds well below what the kernels reach: a threshold is never tied to the exact kernels, and the `*_vs_reference` and golden tests catch smaller regressions.

The tests of `sdrk-kernels-simd` compare the kernels with the scalar for every length of the vector tails, with chunk plans, extreme inputs and invalid calls. They run at the level the build selects: the default build at SSE2, `--features std` at the best level of the CPU, `-C target-cpu=...` at the level of the flag. A workspace run enables `std` of the backend, so the static levels are tested with the backend and `sdrk-kernels` alone (`cargo test -p sdrk-kernels-simd -p sdrk-kernels`). `SDRK_EXPECT_LEVEL=<name>` makes `tests/api.rs` check that `level_name()` is that level, so a build or an emulator that selects another level fails. The exhaustive tests (`convert_out` for every `f32`, `mag` `CQ15` for every raw pair) are `#[ignore]` and run nightly in the jobs `sweep_*`; `SDRK_SWEEP_PART=k/n` runs the `k`-th of `n` interleaved parts. `crates/sdrk-kernels/tests/facade.rs` tests `backend_for`.

### CI

CI is three workflow files. `ci.yml` runs on pull requests and on pushes to `main`, `nightly.yml` every night and on demand, and both call `tree.yml`, the tree of jobs. A job starts when the jobs it needs have passed; when one fails or is skipped, everything below it is skipped too.

| Trigger | File | What runs |
| --- | --- | --- |
| pull request | `ci.yml` | `scope` (what changed), then the tree with scope `pr`. A pull request that only changes Markdown files no test reads runs `check` only |
| `gh workflow run nightly.yml --ref <branch>` | `nightly.yml` | the tree with scope `full` on any branch |
| push to `main` | `ci.yml` | `smoke` (build, `xtask check`, `bare-metal`, the unit tests); the pull request has tested the same tree, because a branch must be up to date with `main` before it is merged |
| every night | `nightly.yml` | the tree with scope `full`; when `main` is unchanged since the last green nightly run, only the `full` jobs run, except on Sunday |
| manual (`workflow_dispatch`) | `nightly.yml` | as at night; the input chooses whether the `pr` tests are skipped |

The branch protection of `main` requires one check, `result` of `ci.yml`: green only when `scope` and every job of the tree that ran passed. A failed nightly run opens an issue with the label `nightly-failure`, or comments on the open one. The cargo caches are saved by runs on `main` only, with the dependencies only; `prune-caches.yml` deletes the outdated ones.

The tree, with `[pr]` for every run and `[full]` for nightly and manual runs. The SIMD variants that depend only on the CPU architecture run on one host per architecture; build, the whole test suite, `xtask` and the golden generator run on all three hosts (R049).

```text
check                              gate: fmt · deny · clippy (x86-64, wasm32-wasip1 with SIMD128, sdrk-js on
│                                  wasm32-unknown-unknown, thumbv7em) · xtask check (with cargo doc -D warnings) ·
│                                  xtask check issues --online (every waiver names an open issue) ·
│                                  schema · golden (pr: when tests/golden/ changed) · the benches workspace
│                                  builds (pr: when kernels, benches, xtask or the toolchain changed)
├── test_benches                   cargo test of the benches workspace with the C references of x86-64, in the
│                                  container of measure.yml (pr: when kernels, benches, xtask or the toolchain changed) [pr]
├── check_msrv                     cargo +<rust-version> check --workspace                                    [pr]
├── golden_x64_win, golden_arm64_linux   the golden generator runs on the other hosts; the byte comparison
│                                  is information, the vectors are generated on Linux x86-64          [full]
├── build_x64_linux                bare-metal · the facade features · nextest archive · unit tests · doc tests · pipeline without YAML
│   ├── test_x64_linux             the whole suite from the archive                                           [pr]
│   ├── test_x64_linux_scalar      --cfg sdrk_scalar_only                                                     [pr]
│   ├── test_x64_linux_fixed_arch  sse2 | sse4.2 | avx2 fixed at compile time; without the tables at sse2, avx2 [pr]
│   ├── test_x64_linux_sde_runtime sse2 | sse4.2 CPUIDs under SDE: the arms of the run-time dispatch          [pr]
│   ├── small_stack                every kernel case and block kind on a 64 KiB stack (R061), emulated | release [pr]
│   ├── stack_frames               cargo xtask check stack: no frame above 4 KiB in release builds (R061)     [pr]
│   ├── fuzz                       pipeline_json, five minutes                                                [full]
│   └── soak                       the ten-minute long_run_no_drift                                           [full]
├── build_x64_linux_sde_avx512     target-cpu=sapphirerapids, profile emulated, nextest archive
│   ├── test_x64_linux_sde_avx512  the suite under SDE, three partitions                                      [pr]
│   └── test_x64_linux_sde_avx512_fixed_arch   the backend with AVX-512 fixed at compile time                 [pr]
├── build_x64_win                  clippy · xtask check · bare-metal · nextest archive · unit tests
│   └── test_x64_win               the whole suite from the archive                                           [pr]
├── build_arm64_linux              clippy · bare-metal · nextest archive · unit tests
│   ├── test_arm64_linux           the suite from the archive, two partitions, SDRK_EXPECT_LEVEL=neon         [pr]
│   ├── test_arm64_linux_scalar    --cfg sdrk_scalar_only                                                     [pr]
│   └── test_arm64_linux_fixed_arch  neon without std, with and without the tables                            [pr]
├── test_wasm32                    WASI under wasmtime, one job each: scalar, simd128, relaxed SIMD, the backend without its tables
├── test_wasm_web                  the package (optimised by the pinned wasm-opt) in Node, Chrome and Firefox,
│                                  JavaScript tests on the tarball
├── build_wasm_pkg                 the package (optimised by the pinned wasm-opt) on arm64_linux and x64_win
├── build_m4_qemu                  the suite on the Cortex-M4F, quick profile (paused: input `embedded`)
│   └── test_m4_qemu_selfcheck     a failing case must fail the run (pr: when tools/xtask/ or targets/ changed) [pr]
├── build_m55_qemu, build_rv32_qemu (emulator image; paused: input `embedded`; the ESP32 targets are paused in CI)
├── test_emu                       Cortex-M4 full; Cortex-M55, rv32 quick and full (paused: input `embedded`) [full]
├── count_m4_qemu                  instruction counts where no core model exists (Cortex-M4; paused: input `embedded`) [full]
└── sweep_x64_linux (sse2 | sse4.2 | avx2), sweep_x64_linux_sde_avx512 (4 parts), sweep_arm64_linux (native),
    sweep_wasm32, sweep_scalar_int: convert_out for every f32, mag CQ15 for every raw pair                  [full]
```

`nightly.yml` also runs `measure_nightly` (`measure.yml`): the cycles per sample of every entry and level with a core model, the gates in cycles and the drift against `benches/results/cycles`; `measure_only` runs it alone for a selection (`kernels`, `levels`).

The jobs `test_wasm_web` and `build_wasm_pkg` take `wasm-opt` from the binaryen release pinned in `tree.yml` (`BINARYEN_VERSION`, a SHA-256 per host; `.github/actions/binaryen`) and build the package with `cargo xtask wasm-pkg --relaxed --require-opt`, so a missing or failing `wasm-opt` fails the job; the binaryen of the runner's apt cannot parse the modules.

The test programs are built once per platform: the build job packs them with `cargo nextest archive`, the test job of the same platform extracts the archive into its checkout (the same path) and runs it without building. nextest does not run doc tests, so `build_x64_linux` runs them with `cargo test --doc`. The jobs that need other flags (fixed levels, the scalar, the sweeps in release) build themselves. The jobs under SDE use the profile `emulated` (optimised like release but without LTO and with overflow checks) and leave out the command-line examples, whose smoke tests start the program as a child process.

Run the same commands locally:

```sh
cargo nextest run --workspace --all-features && cargo test --workspace --all-features --doc
RUSTFLAGS="--cfg sdrk_scalar_only" cargo test --workspace --all-features --target-dir target/scalar-only
SDRK_EXPECT_LEVEL=sse4.2 RUSTFLAGS="-C target-cpu=x86-64-v2" cargo test -p sdrk-kernels-simd -p sdrk-kernels \
    --target-dir target/static-x86-64-v2
SDRK_EXPECT_LEVEL=avx2 RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test -p sdrk-kernels-simd \
    --target-dir target/backend-no-tables-x86-64-v3
cargo xtask sde-cpuid sse2 "$PWD/target/cpuid-sse2.def"
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="sde64 -cpuid_in $PWD/target/cpuid-sse2.def -chip_check_cpuid 1 --" \
    cargo test -p sdrk-kernels-simd --features std,fft-tables,nco-tables --profile emulated \
    --target x86_64-unknown-linux-gnu --target-dir target/sde-runtime
cargo test --release -p sdrk-kernels-simd --features fft-tables,nco-tables --test convert_out_sweep -- --ignored
cargo test --release -p sdrk-kernels-simd --features fft-tables,nco-tables --test spectrum_mag -- --ignored
RUSTFLAGS="-C target-cpu=sapphirerapids" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="sde64 -spr --" \
    cargo test --workspace --all-targets --profile emulated --exclude fm-receiver --exclude fm-transmitter \
    --target x86_64-unknown-linux-gnu --target-dir target/avx512
RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run --dir=$PWD --" \
    cargo test --target wasm32-wasip1 -p sdrk-core -p sdrk-kernels-scalar -p sdrk-kernels-simd -p sdrk-kernels -p sdrk-blocks
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run --dir=$PWD --" \
    cargo test --target wasm32-wasip1 -p sdrk-core -p sdrk-kernels-scalar -p sdrk-kernels-simd -p sdrk-kernels -p sdrk-blocks --features sdrk-kernels/relaxed-simd
RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime run --dir=$PWD --" \
    cargo test --target wasm32-wasip1 -p sdrk-kernels-simd --target-dir target/wasm-no-tables
cargo xtask wasm-pkg --relaxed --require-opt && cargo xtask wasm-test --env node --variant all
node --test "crates/sdrk-js/js-tests/*.test.mjs"
```

## The suite on microcontrollers

The `no_std` suite (`sdrk-suite`: `all_cases()`, `run_suite`, the line protocol) works on a caller-provided arena, so the cases that run on the host with `cargo test` run bare-metal in emulators, with the quick and the full profile (cargo feature `full`). `cargo xtask emu` builds, runs and judges them; `cargo xtask test-all` includes the tier 1 target.

| Directory (`targets/`) | Tier | Rust target | Emulator and machine | Output | End of run |
| --- | --- | --- | --- | --- | --- |
| `qemu-cortex-m4` | 1 | `thumbv7em-none-eabihf` | `qemu-system-arm -machine mps2-an386 -cpu cortex-m4` | semihosting | semihosting exit |
| `qemu-cortex-m55` | 2 | `thumbv8m.main-none-eabihf` | `qemu-system-arm -machine mps3-an547` | semihosting | semihosting exit |
| `qemu-riscv32` | 2 | `riscv32imac-unknown-none-elf` (soft float) | `qemu-system-riscv32 -machine virt -bios none` | semihosting | semihosting exit |
| `esp32p4` | 2 | `riscv32imafc-unknown-none-elf` | `esp-emu --chip esp32p4` | UART0 | the host stops the emulator after `SDRK-SUITE END` |
| `esp32s3` | 2 | `xtensa-esp32s3-none-elf` | Espressif QEMU fork, `qemu-system-xtensa -machine esp32s3` | UART0 | the host stops the emulator after `SDRK-SUITE END` |

**In CI** the emulator jobs (`build_m4_qemu`, `test_m4_qemu_selfcheck`, `build_emu`, `test_emu`, `count_m4_qemu`) are paused while the embedded targets are on hold: they run only with the input `embedded` of `tree.yml` (default `false`; a manual nightly with `-f embedded=true`; to resume, set its default to `true`). The ESP32 targets do not run in CI at all. The `no_std` checks without an emulator always run: clippy for `thumbv7em-none-eabihf` and `cargo xtask bare-metal`. No target has run on a real board.

### The target crates

`targets/` is excluded from the workspace. Every target is a Cargo project of its own with `.cargo/config.toml` (target triple, linker arguments), its own `Cargo.lock` and the profile `emu` (`inherits = "release"`, `overflow-checks`, `debug-assertions`, `lto`, `codegen-units = 1`, `panic = "abort"`).

- `targets/common` (`sdrk-target-common`): the arena size (`ARENA_SIZE`), the tier switch (feature `full`), `run()` (the suite's `run_suite` with a `WriteReporter` over any `core::fmt::Write`) and `report_panic()`.
- Each target's `main` sets up the platform minimally (no heap, no allocator), places the `static` arena in the target crate (an application, so the rule against global state of the library crates does not apply), runs `run_suite(all_cases(), tier, ...)` and signals the exit status. The panic handler prints `SDRK-PANIC <message>` and exits with failure.
- `qemu-cortex-m4` has the feature `inject-failure` (one more case that always fails) and a second binary, `count` (instruction counts, below).
- `memory.x` is copied by `build.rs` into `OUT_DIR` for `cortex-m-rt` and `riscv-rt`:

| Target | Code | Data and stack | Source |
| --- | --- | --- | --- |
| `qemu-cortex-m4` | 4 MiB SRAM at `0x00000000` | 4 MiB SRAM at `0x20000000` | QEMU "Arm MPS2 and MPS3 boards"; `hw/arm/mps2.c` (AN386) |
| `qemu-cortex-m55` | 512 KiB ITCM at `0x00000000` (vector table, library code, constants) and 2 MiB code SRAM at `0x01000000` (section `.text.testkit`: the test cases and the testkit) | 4 MiB SRAM at `0x21000000` | QEMU `info mtree` of `mps3-an547` (secure alias); `hw/arm/mps2-tz.c` |
| `qemu-riscv32` | RAM at `0x80000000` (16 MiB used) | the same RAM, stack at the top | QEMU "RISC-V Generic Virtual Platform"; `hw/riscv/virt.c` |
| `esp32p4`, `esp32s3` | the linker scripts of `esp-hal` (`linkall.x`) | | `esp-hal` |

The Cortex-M55 target is built with the optimisation level `z` so that its ITCM part fits.

**ESP32.** `esp-hal` (pinned with `=`) supports both chips; output goes through `esp-println` (UART0), and `espflash save-image --chip <chip> --merge --flash-size 16mb` makes the image with the second-stage bootloader and the partition table.

- ESP32-P4 (`esp-emu`): the target calls `esp_hal::init`. The emulator interprets the code, so its timeouts are the longest.
- ESP32-S3 (Espressif QEMU fork): the default build does not call `esp_hal::init`, which hangs on the PLL lock that the emulator does not model; it switches off the watchdogs the bootloader leaves running and enables the floating-point coprocessor (`CPENABLE` bit 0) by hand. The cargo feature `hardware` is the board variant (`esp_hal::init(Config::default())`, no manual set-up); it is only compiled (`cargo xtask emu --target esp32s3 --build-only --features hardware`). LTO is off: `lto = "fat"` breaks the literal-pool placement of the Xtensa linker (`dangerous relocation: l32r`).
- The Xtensa toolchain is the `esp` toolchain of `espup`, pinned in the target's own `rust-toolchain.toml` (a later one does not link `esp-hal`: `l32r: literal placed after use`).

### The protocol

```text
SDRK-SUITE START <n>
SDRK-CASE PASS <name>
SDRK-CASE FAIL <name> <message> <detail>
SDRK-SUITE END passed=<p> failed=<f>
SDRK-PANIC <message>
```

The host judges from these lines only (`xtask::emu::judge`), never from the exit code of the emulator. A run passes when exactly one `START` and one `END` are present, `failed=0`, there is no `FAIL` and no `PANIC` line, `START` announced `passed + failed` cases and the `PASS` lines number `passed`. A console prefix or ANSI colour codes before a marker are ignored. `tools/xtask/tests/emu.rs` tests the judge and the process handling on the host; `qemu-cortex-m4` with `--features inject-failure` must end with exit code 1 (job `test_m4_qemu_selfcheck`).

### Memory

Every case works in a 256 KiB arena (`ARENA_SIZE`), a quick case in 80 KiB (`QUICK_ARENA_SIZE`); a case that needs more fails with `CapacityExceeded`. The host tests of `tests/suite/tests/suite.rs` catch oversizing before the emulator. The `C32` cases use the hardware FPU on the Cortex-M4F, Cortex-M55, ESP32-P4 and ESP32-S3 and soft float on RISC-V `imac`; the `f64` of the references is soft float on every target but the Cortex-M55 and dominates the run times.

<a name="sizing-the-arena-of-a-chain"></a>The arena of a chain of blocks is the sum of what its parts take (the storage of compositions in the [README of `sdrk-blocks`](../crates/sdrk-blocks/README.md)), plus `ARENA_ALIGN - 1` bytes when it does not start at an aligned address:

```text
arena bytes >= sum of storage_bytes(config, rate) of every block
             + sum of Chain::storage_bytes(chunk) of every joint
             + sum of Fork::storage_bytes(&a, &b, chunk) of every fork
```

### `cargo xtask emu`

```text
cargo xtask emu [--target <name>]... [--tier 1|2] [--all] [--full]
                [--features a,b] [--build-only] [--timeout <s>] [--skip-missing] [--install] [--list] [--judge <log>]
```

- Without a selector the tier 1 target runs; `--list` shows the targets.
- Per target: `cargo build --profile emu` in the target directory (with `RUSTUP_TOOLCHAIN` removed, so that the target's own toolchain file applies), the image (ESP), the emulator with a timeout, the output to the console and to `target/emu/<name>.log`, the judge. The emulator is stopped once `SDRK-SUITE END` is seen. `--build-only` stops after the build; `--judge <log>` judges a saved log.
- The timeouts per target and profile are in `tools/xtask/src/emu.rs`; `--timeout <s>` overrides them. `--features` goes to the target crate.
- The exit code is 1 on any failure (also a timeout, a missing `END` or a failed build) and 2 on bad arguments. A missing tool fails with an install hint; `--skip-missing` turns it into `SKIP`.
- `--install` puts the pinned tools (`pins` in `emu.rs`) into `target/tools/`: `esp-emu` and the Espressif QEMU fork (release archives, SHA-256 verified before unpacking), `espflash` and `espup` (`cargo install --locked`) and through `espup` the Xtensa toolchain. Arm and RISC-V QEMU come from the distribution (`qemu-system-arm`, `qemu-system-misc` or `qemu-system-riscv`). `SDRK_QEMU_ARM`, `SDRK_QEMU_RISCV32`, `SDRK_ESP_EMU`, `SDRK_ESP_QEMU_XTENSA`, `SDRK_ESPFLASH` and `SDRK_XTENSA_GCC` override the locations.

### Instruction counts on the Cortex-M4

```text
cargo xtask count --platform cortex-m4 [--kernel NAME]... [--no-write]
```

The binary `count` of `qemu-cortex-m4` takes `<kernel> <k>` from the semihosting command line and runs the kernel once as a warm-up and then `k` times, each kernel in a function of its own that is never inlined; under the `insn` plugin of `qemu-system-arm` the count of `k = 16` minus that of `k = 0`, divided by the samples of the 16 calls, gives the instructions per sample of `benches/results/cortex-m4.json`, with the inputs and parameters of `benches/kernels`. The plugin `libinsn.so` is built from the QEMU sources (`SDRK_QEMU_TAG`, `SDRK_QEMU_SRC`); `SDRK_QEMU_ARM` must have plugin support. The cargo feature `cmsis-dsp` links CMSIS-DSP (`benches/refs/build.sh cortex-m4`, found through `SDRK_REFS_DIR`), which runs as `<kernel>@cmsis`; with `snr` in place of `k` one call from a fresh state prints the energies of the f64 model and of the error, from which xtask computes the SNR of both sides.
