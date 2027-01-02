# Working on SDRk

## The rules bind

Every change follows [docs/rules.md](docs/rules.md); reading it once is not enough.

- Read the rules that apply again before you edit a kind of file for the first time, and whenever the context was summarised. For the documents these are R103 to R109.
- Before every commit, check the diff against them, texts as well as code.
- If a rule and the task conflict, stop and ask.

## Reading order

1. [docs/rules.md](docs/rules.md): every rule.
2. [CONTRIBUTING.md](CONTRIBUTING.md): how a change reaches `main`.
3. The GitHub issue of the task: its specification binds the work (R039).

As needed: [docs/README.md](docs/README.md) (the index of the documents), [docs/method.md](docs/method.md) (how speed and accuracy are measured and judged), `docs/kernels/<kernel>.md` and `docs/blocks/<block>.md` (what is specific to one kernel or block), the `README.md` of each crate (what it is, its features).

## Project map

Every top-level folder and every crate is named here (`cargo xtask check agents`). Layers and dependencies: [docs/architecture.md](docs/architecture.md). Of the library crates, the targets and the suite, only those marked `std` use `std`; the others are `no_std` (R063).

- `.cargo`: the cargo aliases of the repository.
- `.devcontainer`: the development container, with the patched `llvm-mca`.
- `.github`: the CI workflows and their actions.
- `assets`: the logo and the `llvm-mca` patches.
- `benches`: the measurement workspace (outside the main one): opponents, results, limits, the cycles page.
- `benches/cref-sys`, `benches/volk-sys`: declarations of the C opponents and of VOLK.
- `benches/kernels`: the measurement binary, our kernels against the opponents.
- `benches/vecprobe`: the scalar kernels instantiated for the vectorisation report.
- `crates`: the library crates.
- `crates/sdrk`: the facade, the one dependency for users.
- `crates/sdrk-io`: the device interface: sample formats, time types, stream traits.
- `crates/sdrk-core`: sample types, kernel traits and states, the reference kernels.
- `crates/sdrk-kernels-scalar`: the portable scalar of every kernel.
- `crates/sdrk-kernels-simd`: the SIMD paths per architecture and level.
- `crates/sdrk-kernels`: picks the path per kernel and platform (`Sdrk`).
- `crates/sdrk-proto`: protocol logic without signal processing.
- `crates/sdrk-blocks`: filter design and the blocks.
- `crates/sdrk-pipeline`: JSON flows, validation, build, runner, the block registry; `std`.
- `crates/sdrk-pipeline/fuzz`: the fuzz target of the flow parser.
- `crates/sdrk-io-files`: raw, SigMF and WAV streams, packet files; `std`.
- `crates/sdrk-io-rtlsdr`, `crates/sdrk-io-hackrf`: the RTL-SDR and HackRF drivers over USB; `std`.
- `crates/sdrk-io-espiq`: the driver of ESP32 boards with the ESPIQ firmware, over USB or a serial port; `std`.
- `crates/sdrk-audio`: audio sources and sinks at the edges of a flow; the buffer of a sound device with the feature `std`.
- `crates/sdrk-audio-soundcard`: the speakers and microphones of Linux and Windows; `std`.
- `crates/sdrk-js`: the WebAssembly bindings for JavaScript; `std`.
- `crates/sdrk-testkit`: generators, meters, impairments, conformance checks.
- `crates/sdrk-io-virtual`: the virtual devices and the loopback.
- `docs`: the documents, indexed by `docs/README.md`.
- `examples`: example programs and flows.
- `examples/fm-receiver`, `examples/fm-transmitter`: the command-line FM receiver and transmitter.
- `schema`: the generated JSON schema of the flows (`cargo xtask schema`).
- `targets`: the embedded targets, each a project of its own that runs the suite in an emulator.
- `targets/common`, `targets/esp32p4`, `targets/esp32s3`, `targets/qemu-cortex-m4`, `targets/qemu-cortex-m55`, `targets/qemu-riscv32`: the shared driver and one crate per target.
- `tests`: golden vectors (`tests/golden`), baselines (`tests/baseline`), the suite and the system tests.
- `tests/suite`: the test cases, end-to-end chains and the on-target runner (`sdrk-suite`).
- `tests/system`: flows over the loopback channel, burst timing, long runs.
- `tools`: repository tools.
- `tools/xtask`: the checks and automation (`cargo xtask`).

## Where things go

- **A kernel**: reference in `sdrk-core`, scalar in `sdrk-kernels-scalar`, SIMD paths in `sdrk-kernels-simd`, the choice of path in `sdrk-kernels`, golden cases from `tests/golden`, its case in `tests/suite`, its entries in `benches/kernels` and `benches/limits.json`, its instantiation in `benches/vecprobe` and its entry in `benches/vectorize.json` (R019); what R100 lists. `docs/kernels/<kernel>.md` only for what is specific to it (R105).
- **A block**: the block in `sdrk-blocks`, its kind in the registry of `sdrk-pipeline`, named by R113 to R119; `docs/blocks/<block>.md` only for what is specific to it.
- **An opponent**: its source in `benches/refs` with its row in `benches/refs/build.sh`, its declarations in `benches/cref-sys` or `benches/volk-sys`, its comparison in `benches/kernels` (R006, R007).
- **A round**: a GitHub issue that holds its specification and status, named by its topic (R039, R043). Open work is an issue too (R107).
- **A document**: a rule in `docs/rules.md`; a crate in its `README.md`; a kernel or block in its file; anything generic in one file under `docs/`, named in `docs/README.md` (R103). Measurements are JSON (R109).

Nothing new goes outside this map (no top-level folder, no crate, no kind of document) without the maintainer's approval.
