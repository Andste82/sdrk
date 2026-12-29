# Method

How SDRk measures speed and accuracy and how the tools judge them. The rules are in [rules.md](rules.md); this file gives the mechanics and states no result: the records are `benches/results/cycles/<platform>.json`, the statuses `benches/limits.json`, and the overview page is generated from both.

## The measures

| Question | Measure | Source |
| --- | --- | --- |
| How fast is it in the core? | simulated cycles per sample, and the efficiency | `llvm-mca` on the execution counts of the counter of the level |
| How much work does it do? | instructions per sample, only where no core model exists (the Cortex-M4) | `cargo xtask count --platform cortex-m4` |
| How accurate is it? | the SNR against the f64 golden | the golden cases and `cargo measure` |

Speed and accuracy are judged independently.

**Cycles, not instructions.** `cycles per sample = instructions per sample / IPC`, and the IPC ranges from about 0.3 to 5. The usual optimisations for out-of-order cores add instructions and make the code faster (several accumulators, unrolling, a wavefront through a recursion); a gate on instructions would penalise them. On in-order cores instructions are close to cycles, so there the instruction count is the measure; on every other level it is not measured, not gated and not reported.

**Per instruction-set level, not per CPU.** The code of a level must use its instruction set well. CPU generations run it at different speeds, and that is accepted; there are no vendor- or model-specific paths.

**Only ratios.** `llvm-mca` is typically 10 to 30 % off, with outliers above 2×, and every counter has weaknesses of its own. Only the ratio ours / opponent with the same tool, the same core model and the same counter is used: both sides run in the same emulator on the same emulated CPU, with the same variant and the same optimisation, so the systematic errors largely cancel. Absolute cycles and MS/s are no hardware figures and are not published as such. `MS/s per GHz = 1000 / cycles per sample` is at most an orientation: the in-core throughput with the data in L1, an upper bound that memory bandwidth caps for large blocks.

**Two core models per level.** A level is judged on a reference model and on a counter-model of another vendor or core generation (the pairs of R002), so that no code is tuned to the quirks of one model. With LLVM 23.1.1 `cortex-a72` is simulated with the scheduling model of `cortex-a57` (its predecessor) and `cortex-a76` with that of `neoverse-n1` (the same core design). This is one reason why the LLVM version is pinned; the `llvm-mca` of a distribution is another version and is never mixed into the ratios.

**The whole kernel.** The counter gives the execution count of every basic block of the measured process; the hot blocks are found from these counts and their simulated cycles weighted by them. This covers FFT stages, prologue, tail and dispatch, and needs no markers in the opponents' code.

**Known blind spots:** cache and memory bandwidth (every workload fits in L1); memory dependencies through different address expressions (see [memory dependencies](#memory-dependencies)); a function that a caller's loop enters at least twice per call, paired across its calls even where each call works on new data (the counts cannot tell a state from new data, [below](#memory-dependencies)); branch mispredictions in prologue and tail; gathers, divisions, square roots and microcode (low confidence).

## Which code steers which form

| Code | Steered and checked by |
| --- | --- |
| Code shared by all levels: the portable scalar, generic `fearless_simd` code | the simulated cycles of every level with vector code (R031); a gain at one level is a guide for shared code, not a proof for the others |
| Code of one level: a hand-written SIMD path | the cycles of that level only |
| In-order cores (Cortex-M, ESP32) | the instruction counts |

## The differential measurement

`cargo measure <kernel>` (alias of `cargo xtask measure`) builds the measurement binary of `benches/kernels` for every level of the platform and profiles it under the counter of the level.

- **Only the measured families.** The kernels are generic, so their code is generated in the measurement binary, which makes it the longest part of a build. Its workloads stand in one module per family (`<family>_family.rs`), each a cargo feature of the same name; `all`, the default, is every family. `cargo measure <kernel>` builds the families of the entries it selects (`tools/xtask/src/families.rs` holds the family of every entry) and says so in its output and in the JSON (`binary`); `--all-kernels` builds `all`. The compiler decides by the whole binary what it inlines, so the cycles of an entry can differ between the two. The records therefore always come from `all`: `--merge` and `--all` build it, as CI does, and results from a smaller binary are refused. Each build has its binary in a directory of its own, `benches/target/<level>/bin/<build>` (below the target triple, where the level has one). An entry that is not built in is an error that names its feature.
- **Differential.** `run <kernel> <impl> <k>` does one warm-up call and then `k` calls on the same buffers. It is started with `k = 0` and with `k = K`; the counts per sample are `(count(K) - count(0)) / (K * samples)`, so process start, allocation, set-up (plans, dispatchers) and the warm-up call cancel. `K = 16` calls of 4096 samples; a kernel with fewer samples per call gets proportionally more calls, so every measurement covers 65 536 samples.
- **Inputs.** PCG32 noise with the seed `1000 + index of the kernel`, 4096 samples, buffers aligned to 64 bytes for both sides. An in-place FFT restores its input before every call; the restore alone is subtracted from both sides.
- **Accuracy in the same run.** `accuracy <kernel> <impl>` of the measurement binary prints the SNR of one run against its f64 reference (999 for an exact result); `cargo measure` runs it for ours and the opponent of every entry and level, in the environment of the level and on the workload of the cycles, and writes `snr_db` into the record.
- **Reproducibility.** The binary is built with `--remap-path-prefix` for the checkout and the Cargo home, so the paths do not move its data; the two runs get arguments of the same length (`0000` and `1024`), so their start-ups are identical and cancel exactly.

| Level | Build | Counter |
| --- | --- | --- |
| `sse2` | default x86-64 build | Intel SDE with the CPUID of a strict SSE2 x86-64 CPU (`-cpuid_in`, `-chip_check_cpuid 1`): the libraries choose the code of the level themselves, and any instruction above it stops the run |
| `sse4.2` | `-C target-cpu=x86-64-v2` | Intel SDE with the CPUID of an x86-64-v2 CPU, as `sse2` |
| `avx2` | `-C target-cpu=x86-64-v3` | Valgrind `callgrind` |
| `avx2-runtime` | default build with the feature `std` (run-time detection) | `callgrind`; the accuracy and the other plain runs under Intel SDE `-hsw`, so that a runner with AVX-512 takes the paths the cycles profile; the ratio to our fixed `avx2` build is information. Its dispatch per call (`dispatch_fn!` of `sdrk-kernels-simd`) tests the level that the detection cached once (the one exception of R075) and jumps into the AVX2 kernel, with no stack frame of its own |
| `avx512` | `-C target-cpu=sapphirerapids` | Intel SDE `-spr` |
| `neon` | `aarch64-unknown-linux-gnu` | `qemu-aarch64` in user mode with the plugin `tools/xtask/plugins/bbcount.c` and a reserved guest address space (`-R 0x200000000`) |
| `simd128` | `wasm32-wasip1`, `+simd128` | the module compiled ahead of time by the pinned Cranelift of wasmtime to x86-64-v3 code, `callgrind` on `wasmtime run`, counted inside the calls into the module; the models of `avx2` |
| `scalar-a72` | `aarch64` with `--cfg sdrk_scalar_only` and LLVM's loop and SLP vectorizers off; the feature `neon` stays, since it carries the FPU (without it rustc builds soft float) | as `neon`; the opponents built by `benches/refs/build.sh aarch64-scalar` as plain scalar C |
| `avx2-novec`, `neon-novec` | the build of `avx2` / `neon` with `-C llvm-args=-vectorize-loops=false -C llvm-args=-vectorize-slp=false`, the scalar entries only | as `avx2` / `neon`, against the same entry with the vectorizers on: the ratio is the gain of the vectorisation |

Under SDE only the region between the SSC markers of the binary is profiled. The CPUID definitions keep the XSAVE state to x87 and SSE: on a CPU without OSXSAVE the `cpu_features` library inside VOLK would read the host's flags from `/proc/cpuinfo`. SDE's own `-p4` runs no 64-bit code.

## How the cycles are simulated

`tools/xtask/src/mca.rs` and `tools/xtask/src/blockcount.rs`, run by `cargo measure`:

1. The counter records how often every instruction and every taken jump ran, in the run with the counted calls and in the run without them; the difference belongs to the counted calls (for an FFT the restore is subtracted too; executions that a subtraction leaves negative are deducted from the total). `objdump` disassembles the executed code from the objects of the process (our binary, the static opponents, VOLK's shared library, libc).

   | Level | Counter | Execution counts |
   | --- | --- | --- |
   | `avx2`, `avx2-runtime`, `simd128` | `callgrind --dump-instr=yes --collect-jumps=yes` | per instruction and per taken jump |
   | `sse2`, `sse4.2`, `avx512` | Intel SDE `-dcfg` between the SSC markers | per basic block and per edge |
   | `neon`, `scalar-a72` | `qemu-aarch64` with `bbcount.c` | per translation block and per control transfer |

   callgrind writes the cost of a call through a PLT stub as a second self-cost line of the call instruction; that line stays in the total but not on the call, whose block would otherwise count twice. Of SDE's edges the taken branches are the `*BRANCH` types; a block whose disassembly does not have the number of instructions SDE counted is an error. The QEMU plugin writes the file mappings of the process, so every block has its object and offset. `--cycle-counter sde` takes the counts of `avx2` from SDE (`-hsw`), to validate that path.
2. The code is cut into units for `llvm-mca` in one of two modes (`--cycle-mode`; default `whole-loop`).
3. From the most executed instructions on, units are simulated until 99 % of the executed instructions are covered (at most 64 units). `llvm-mca` simulates each unit as a loop of 200 iterations and gives its cycles per iteration and its port bound (`Block RThroughput`).
4. Weighted by how often each unit runs, they give the cycles and the port bound per sample. Instructions outside the simulated units get the cycles per instruction of the simulated ones. A unit that `llvm-mca` rejects is extrapolated so; the record names it under `extrapolated` with its share and the reason.

**`whole-loop`.** The control-flow graph is rebuilt from the counts; the loops are its strongly connected components, the header the block entered most often from outside, inner loops simulated on their own. Each loop body is simulated as one region per frequent path of one iteration, most frequent first, a path's share the product of its branch frequencies, until 99 % of the iterations are covered (at most 64 paths; paths below 0.5 % left out). A body whose paths cover less than half of its iterations, and the code outside every loop, is simulated as in `per-block`. A path is simulated as if every iteration took it; correlated branches, a call inside a loop (the callee is simulated apart) and edges between objects or more than 4 KiB apart are not followed.

**`per-block`**, kept for comparison: runs of instructions with the same count, ended by every jump, call and return, each simulated as a loop of its own (blocks separated only by at most 256 bytes of code that never ran are joined). It cuts a chain that runs through several blocks, so a judgement of a loop with branches takes the `whole-loop` figures.

`SDRK_MCA_DEBUG=1` prints every simulated unit, `SDRK_MCA_DEBUG=2` also its instructions.

**Eliminated moves.** On `znver3` and `znver4`, the only simulated models that eliminate register moves, a loop path with moves between general registers or between whole vector registers is simulated twice: as compiled, and with every such move written as a copy the renamer does not eliminate (`mov` as `lea`, vector moves as `pshufd $0xe4` / `vpshufd $0xe4`). That form keeps every dependency and costs at most one cycle per move more, so the true cycles lie in `[lea - moves, lea]`; the compiled form is taken when it lies in that range, the rewritten one otherwise (`moves_as_lea` counts these paths). With the move-elimination patch the compiled form lies in its range; the double simulation stays as a guard.

**Disassembly.** x86-64: a `rex` prefix that changes nothing is dropped (Cranelift emits them), and one on a line of its own joins the next instruction. AArch64: only `//` starts a comment, and an address operand is written as a local label that every unit defines.

**CET markers.** `endbr64` and `endbr32` are simulated as `nop` on every model: `llvm-mca` 23.1.1 gives them the generic class `WriteSystem` (100 cycles of latency, and 100 micro-operations on `znver3` and `znver4`), which would make every C opponent built with `-fcf-protection` look slow. The `notrack` prefix is simulated as the plain jump.

### Memory dependencies

`llvm-mca` has no addresses; by default a load never waits for a store, and `-noalias=false` makes every load wait for every older store, which serialises every streaming loop. So every simulated unit is searched for the pairs that R001 names (`tools/xtask/src/memdep.rs`); the search for a load's store stops at an instruction that writes one of its address registers and at a call. The pairs go to `llvm-mca` as `-store-to-load`, the option of the memory-dependency patch. An instruction that reads and writes its memory operand depends on its own store of the iteration before. A pair whose store or load is none for `llvm-mca` (`MayLoad`, `MayStore`) fails the measurement with the unit named.

Code outside every loop of the graph of its object is paired by the counts of the profile (`straight_shape` in `mca.rs`, `ENTERED_FROM_LOOP`): run at least twice per counted call, a caller's loop enters it, and it is paired as a loop; otherwise only within one repetition.

Still blind: the same address written as two expressions, addresses relative to `%rip`, accesses with writeback on AArch64, gathers and scatters, string instructions, atomics, and the AVX-512 extractions to memory without a mask that `llvm-mca` 23.1.1 simulates without a store.

### `llvm-mca` and its patches

`llvm-mca` of LLVM 23.1.1 is built from the release source with three patches of `assets/`, in this order; the build without them stays as `SDRK_LLVM_MCA_UPSTREAM` for comparisons. Why the cycle simulation needs them:

- `llvm-mca-23.1.1-sched.patch`: a one-time comparison of every instruction form in the simulated loops of every entry and opponent with uops.info and Arm's optimisation guides found numbers of the models wrong (stores on the Zen models, `lea`, extensions, divide and square root, the FP latencies of `cortex-a72`), and the `alderlake` and `sapphirerapids` models lacked the zero and ones idioms that `skylake` has, so a cleared register carried a false chain on the counter-models of `avx2` and `avx512`.
- `llvm-mca-23.1.1-move-elim.patch`: on `znver3` and `znver4` the release lost or lengthened a chain through an eliminated move, so a scalar loop that carries its sum through a register copy simulated several times too fast on the reference model of `avx2`.
- `llvm-mca-23.1.1-memdep.patch`: without it a state that a loop carries through memory (an opponent compiled for `simd128` keeps it in linear memory, a spill keeps it on the stack) had no recursion in the simulation, while `-noalias=false` made every streaming loop wait for its stores.

The patches stay in the repository; nothing is reported upstream unless the maintainer says so. `cargo measure` refuses an `llvm-mca` that fails a probe of the patches or of the method (`tools/xtask/src/cycle_results.rs`) and names the missing patch; `cargo xtask results repro` prints the probes. Second opinions where a decision depends on one result: OSACA and uiCA (development tools, never linked).

## Data-dependent branches

`llvm-mca` takes every branch as predicted. A branch is data-dependent when its direction depends on the signal values: the decision of a grid point, the sign of an error or of a phase, a slicer threshold, a clamp of a sample, a select between two formulas by a sample's value. Loop control, chunk and block boundaries, a path chosen by a parameter or a constant and rare paths are predictable and need no measurement. For a data-dependent branch on the hot path the cost of R004 decides between forms; a tie within 2 % goes to the branch-free form. The judged ratio of the gates stays the simulated cycles; the cost is recorded beside them.

`cargo measure <kernel> --branches` runs the workload of every selected entry under `valgrind --tool=cachegrind --cache-sim=no --branch-sim=yes` on the x86-64 builds of `sse2`, `sse4.2` and `avx2`, differentially as the cycles, for ours and the judged opponent, and records the mispredictions (`Bcm` + `Bim`) per sample and the cost per model. A difference that would be negative saturates at zero (the shared harness can mispredict a few times more in the shorter run); a decrease of the executed branches stays an error. Cachegrind's predictor is no core's, but a branch that follows random data is mispredicted by every predictor at about the same rate, which is what the rule needs. `neon` is not branch-simulated: a form whose assembly is branch-free on the data path takes no penalty, otherwise the rate measured at `sse2`. `avx512` (Valgrind runs no AVX-512, SDE has no predictor) is treated so with the rate of `avx2`. `simd128` prefers the branch-free form within 10 % of instructions.

The penalties (`penalty` in `tools/xtask/src/branches.rs`) are the value the vendor's guide calls typical:

| Core model | Penalty (cycles) | Source |
| --- | ---: | --- |
| `skylake`, `alderlake`, `sapphirerapids` | 20 | Intel 64 and IA-32 Architectures Optimization Reference Manual, 248966-050, 22.5.6.1 "Branch Mispredicts": "about 20 cycles" |
| `znver2` | 16 | AMD Software Optimization Guide for Family 17h Models 30h and Greater, 56305 Rev. 3.00, 2.8: "the common case penalty is 16 cycles" |
| `znver3` | 13 | AMD Software Optimization Guide for Family 19h, 56665 Rev. 3.00, 2.8: common case 13 |
| `znver4` | 13 | AMD Software Optimization Guide for the Zen4 Microarchitecture, 57647 Rev. 1.00, 2.8: common case 13 |
| `cortex-a72` | 20 | measured on a Raspberry Pi 4 (Cortex-A72 r0p3, PMU events `cpu_cycles` and `br_mis_pred`): a data-dependent `tbz` with paths of equal length, random against constant; Arm's guide gives no figure |
| `cortex-a76` | 11 | provisional: Arm's disclosure of the core (13 stages, a latency of 11); the Cortex-A76 guide is withdrawn |

## Efficiency

`efficiency = port bound / simulated cycles`, both sums over the hot blocks weighted by their counts. Near 1 the execution units are busy and only less work can help; low means a dependency chain limits the code, and only another algorithm can help. The bottleneck class is `throughput` from 0.8 up and `latency` below. An entry without a foreign opponent is reported with its efficiency.

## Accuracy

The tests prove that a kernel is correct: it meets the contract floor, and the backends agree with the scalar. They do not prove that it is as accurate as it can be; the floors are loose, and an optimisation (summation order, FMA, blocking) can lose tens of dB while every test stays green. So accuracy goes in a fixed order (R025):

| Step | Comparison | When |
| --- | --- | --- |
| 1 | The SNR against the f64 golden, measured against the **achievable optimum**: the SNR the f64 result reaches when it is rounded once to the output type (about 150 dB for an `f32` output; for `Q15` it depends on the level, about 98 dB for a full-scale sine; for a block-floating-point `CQ15` output the rounding to a Q15 mantissa with the smallest block exponent at which no mantissa saturates). A target, recorded, not a gate. | always, float and `Q15` |
| 2 | Our distance from the optimum against that of an established implementation of the same algorithm, both against the same f64 reference (`snr_db` of the records, judged by R026). | where the algorithm loses precision beyond one rounding: a recursion, a sum in the working type, rounding between stages |
| 3 | A regression guard: the recorded `snr_db` of ours. A record more than 1 dB below the committed one, or without the `snr_db` the committed one holds, fails in two places. Nightly, `cargo xtask results compare` fails it against the committed records, with no exception, as it fails a drift in cycles. On a change of the records, `cargo xtask check cycles` fails it against the records of `origin/main` (and fails when they cannot be read); there, and only there, an `accuracy_waiver` of the entry and level that names its open issue (R021) admits a drop. A raise becomes the new bar with the records. Some golden cases also store a guard for inputs the records do not measure (`snr_db_guard`), checked by the tests. The relaxed WASM build is not measured and is bound to the contract floor only. | every entry and level with a finite `snr_db` of ours, except where both sides are the exact 999; a committed 999 against a finite fresh value is a drop from 999, a fresh 999 a raise |

The library is a yardstick, never the target: a less accurate library does not lower our goal. A bit-exact `Q15` golden compares with our own integer model, which proves that Rust and the model agree, not how close the rounding is to the optimum; so `Q15` kernels also get their SNR against an f64 golden. `cargo measure <kernel>` shows per golden case the contract floor, the measured SNR, the optimum and the distance (`SDRK_GOLDEN_REPORT`, [tests/golden/README.md](../tests/golden/README.md)). Accuracy work ends where more resolves nothing: a kernel well below its opponents' cycles whose SNR lies above what any following stage can resolve (a 16-bit DAC about 98 dB, real 24-bit converters 120 to 130 dB), while every following `f32` stage adds an error of the same order, gets no further accuracy work below the optimum; its kernel file says so.

For `f32` values the tests compare NaN lanes by class and every other lane by bits (`f32_extremes_propagate_like_ieee`): the sign and payload of a generated NaN depend on constant folding.

The golden vectors are generated on Linux x86-64 only: the generator runs on every host, but NumPy and SciPy evaluate `cos`, `exp`, the FFT and the filter design with the math library and the build of the platform, so a regeneration on Windows or Linux arm64 changes the last bit (an ulp, or an LSB after quantisation) of about 30 to 40 cases. The tests compare with the committed files on every platform and are not affected.

## The opponents

What judges an entry is R006 to R009; the measurement plan in `tools/xtask/src/bench.rs` names the opponent and workload of every entry.

- **Same work.** "The same work" is meant literally. Where the opponent does more or less, the difference is named next to the entry, and the entry is only `release` if the comparison stays fair; an opponent that does other work leaves the entry `info` with its `info_reason`; an `info` entry is reported with its numbers and never judged. With several opponents the faster one judges, however much less work it does, and the others are information (a slower one that does the same work included); the difference in work is always stated, or carried by a `contract_trade` (R024). A faster opponent below the level of the measured code does not judge where one of the level exists: VOLK's AVX2 protokernel at `avx512` leaves KFR's expression of the level judged.
- **Built by us, per level.** The C opponents are built by `benches/refs/build.sh <platform> <prefix>` from pinned release tarballs (each checked against its SHA-256), never from a library of the system (a distribution builds them with other flags, and the counts differ). They are linked only into the measurement binary of `benches/kernels`, a workspace of its own outside the repository workspace, never into a library crate. Every opponent is compiled once per level with the instruction set of the level (`-march=x86-64`, `x86-64-v2`, `x86-64-v3`, `sapphirerapids`; `armv8-a`; `-msimd128`) and `-O3 -ffp-contract=off` (no FMA on either side; FFTW's AVX2 codelets fuse multiply and add, as FFTW ships them, and VOLK's library is built with the flags of its own release build, so its dispatched kernels fuse at the levels with FMA), and `benches/cref-sys/build.rs` links the libraries of the level of the measurement build. FFTW is built per x86-64 level with the codelets it has up to the level.
- **The level of an opponent.** Every build records the SIMD level it runs at (`simd_level` in the manifest of `build.sh`, the same table as `xtask::bench::reference_level`): a level where it runs the library's SIMD code of that level, `scalar` where it runs portable C whatever its flags. VOLK's protokernels count by their own tier: `generic` is scalar, `sse` to `sse4_2` the level `sse4.2`, `avx`, `avx2` and `fma` the level `avx2`, `avx512` the level `avx512`. An opponent below the level of the measured code needs the entry's `unequal` text (R007).
- **VOLK** is pinned per level by a `volk_config` that xtask writes, every function a reference calls through the dispatcher included: `sse2` and `sse4.2` the defaults of the machines the emulated CPUs select; `avx2` and `avx2-runtime` the implementations that need at most AVX2 and FMA, so a runner with AVX-512 changes nothing; `avx512` VOLK's own choice (`VOLK_AVX512_DISPATCH`); `neon` the default dispatch of the `neonv8` machine, pinned so that a change of VOLK's ranking shows as a missing implementation; `simd128` its `generic` protokernels compiled for wasm32 (VOLK has no wasm32 machine). The measured processes run without `VOLK_GENERIC` and the variables that override single kernels.
- **liquid-dsp** selects its dot product at run time; the wrapper fixes it per level.
- **At `simd128`** the judged opponent is the stronger of KFR's wasm32 build (its Emscripten configuration, `sse41` over Emscripten's SSE headers written with SIMD128) and VOLK's `generic` C compiled with `-O3 -msimd128`; the other is information.
- **Composed opponents.** No library has some functions as one call: the opponent is then the composition of library calls a user of that library writes (several passes over memory where ours makes one are a property of the opponent and are not corrected). The opponent of a fused entry (`ddc`, `duc`, `fm_demod`) is the composition of the judged opponents of its parts at that level, chained with the hand-over of the chain.
- **Own-kernel comparisons** (`ours:<kernel>`, `Reference::OwnKernel`) run another entry of ours on its own workload (for example our `fir_decimate` with the expanded taps of a halfband filter): information that shows the work a specialised kernel saves, never a status (R008).
- **Never wall-clock.** No timing in seconds is a result.

## The gates

`cargo xtask check cycles` reads the committed records (`--results DIR` other ones, `--partial` a selection) and judges them in two parts: R013 (SIMD against its own scalar), which decides no status, and the release gate (every entry and level against its opponent; the status comes from this gate alone).

| Rule | Mechanics |
| --- | --- |
| R010 to R012 | the caps are `_limits` of `benches/limits.json`; the judged number is the `ratio` of the record on both models; `goal` and `warn` are remarks |
| R008 | every record carries `comparison_kind` (`library`, `own_scalar`, `own_build`, `own_kernel`), derived from the plan (`bench::comparisons`) and checked against it; a `release` or `dev` entry judged against anything but `library` fails, statically too (`check_comparisons`); `cargo xtask check own-code` keeps the documents from stating such a status |
| R007 | `unequal` is required exactly where the judged opponent is below the level and refused elsewhere and on an `info` entry (`check_reference_levels`, `check_volk_protokernels`, `Limits::parse`). A SIMD record whose comparison is our own scalar, while its `<kernel>_scalar` record compares with a foreign library, is judged with our figures against that opponent's figures of the `_scalar` record (`cycle_gate::scalar_opponent`; from the plan alone `bench::judged_comparison`); one measurement binary per level runs the same opponent code on the same workload for both entries, with the seed of the base entry |
| R013, R014 | every `<k>` with a `<k>_scalar` record at every level, unrounded on both models, `cycles(<k>) ≤ 1.005 · cycles(<k>_scalar)` (`cycle_gate::SCALAR_MARGIN`); a kernel entry without one against its comparison `sdrk scalar`. A level that runs the scalar (comparison `sdrk scalar`, both ratios 1 within 0.5 % either way; at `avx2-runtime` both models within 0.5 % of the `_scalar` entry of that build) fails as a switch unless its kernel is in `NOT_ACCELERATED` (`tools/xtask/src/not_accelerated.rs`), and a listed entry that does not run the scalar at every SIMD level is a finding. At `avx2-runtime` the `_scalar` entries are measured as the run-time build compiles them. Not seen by this signal: a path that calls the scalar for part of the work, and a switch inside a block entry. A `cycle_waiver` naming its open issue `#<n>` postpones a finding; a `cycle_waiver` where R013 holds, or on an entry and level without a simulated pair, fails (`cycle_gate::judge_scalars`) |
| R015 | the `slower than main:` lines: entries of `avx2-runtime` more than 1 % (`runtime_report::REGRESSION_SHARE`) slower than the records of `origin/main` |
| R016 | the record of `avx2-runtime` holds our cycles of the run-time build; the opponent's cycles and SNR come from the entry's `avx2` record |
| R017, R012 | a `release` or `dev` entry above `_limits.release` on a model without `slower_because`, a trade or a waiver fails; a `slower_because` is `<kind>: <text>` with one of the three kinds, and fails on an `info` entry and beside a waiver or a trade (`check_slower_because`) |
| R021, R022 | a waiver names what it waits for (`cargo xtask release-check` checks the reference); a `waiver` of a `dev` entry above `_limits.dev` says "awaiting the maintainer's decision"; a `waiver` or `accuracy_waiver` that covers nothing is a remark (a `cycle_waiver` that covers nothing fails, R013); an `info` entry has an `info_reason` and no waiver (`Limits::parse`) |
| R023, R024 | `accuracy_trade` and `contract_trade` (its parts `less work:`, `gain:` with a figure, `attempts:`) are re-judged on every measurement; neither on a `dev` or `info` entry or beside a waiver |
| R026 | `snr_db` `{ours, comparison}` of every judged record (a judged record without it fails); the scalar entries on `scalar-a72` against a foreign opponent state `"accuracy": "judged"` or `"reported"` (`cycle_gate::judge_accuracy_only`, `check_scalar_information`); an `accuracy_unfused` names a decision `K-<kernel>-<n>` of its own kernel (`Limits::parse`; that the opponent fuses is not checked) and holds only within the 2 dB and from 140 dB (`cycle_gate::valid_unfused`), and is reported as a remark |
| R009 | the scalar entries are `info` at every SIMD level and at `scalar-a72`, except the code that runs everywhere (`SCALAR_ENTRIES`, the scalar entries of the kernels of `NOT_ACCELERATED`); the levels with the vectorizers off have no entries (`bench::information_level`) |
| R019 | `cargo xtask vectorize --check` and the CI job `vectorize`: LLVM's loop and SLP remarks per scalar kernel, every loop apart (the block loop and its remainder told apart by the frames of the IR), against `benches/vectorize.json` |
| R020 | the `above 0.80:` and `no foreign reference:` lines (`xtask::gap_report`); the explicit forms of R035 are marked `accepted`, and the rows that the records class as memory or port bound (a vectorisation gain above 2 and at or below the opponent) or as a recursion |

A simulated level also fails on an entry missing from `limits.json`, on a judged entry whose record failed, and on a listed entry without a record. A violation without a waiver fails; a waived one is printed with its numbers.

## Determinism and the reference environment

- **No address-space randomisation.** Every profiled run is started by `setarch -R` where the system permits it (the CI container runs with `seccomp=unconfined`); the record states it under `method.address_space`. What remains is a run-to-run spread of at most about 1.7e-5 relative, accepted; a `repeat` run is information.
- **A fixed environment.** The environment of a process lies at the top of its stack, so its size moves every local, and the variables of a CI job differ from job to job. The measured processes start with a cleared environment (`fixed_environment` in `tools/xtask/src/bench.rs`: `PATH`, `HOME`, `VOLK_CONFIGPATH` and the library path of the opponents). Every x86-64 process, ours and the opponents', starts with `GLIBC_TUNABLES` setting the `rep movsb` and `rep stosb` thresholds of glibc to their maximum (`GLIBC_X86_COPIES`), so that `memcpy`, `memmove` and `memset` copy with the vector loops of the level: SDE and Valgrind count a `rep` instruction once per byte and the whole-loop model costs every count as a whole `rep movsb` (about 100 cycles on `znver3` and `znver4`), which made a copy of 2 KiB or more under SDE `-spr`, and of 8 KiB or more under Valgrind on the AMD host of CI, cost many times its cost on the core. An opponent whose dispatch could follow the address of a local is fixed in the opponent: a VOLK result that GNU Radio keeps in a local goes into a thread-local slot aligned to 64 bytes (`fv_result` of `benches/refs/gr-fir-volk.h`), not an over-aligned local, whose realignment of the frame costs the opponent cycles.
- **The opponent code of the harness does not depend on other entries.** A loop of a composed opponent that the harness writes in Rust is part of the opponent, so the compiler's choice to inline it is part of its figure: such a helper has one copy per measured caller (a const generic `SITE`), so that a new entry calling it cannot change an existing one. `#[inline(always)]` is no cure: it gives other code than the compiler's own inlining.
- **The CI job is the reference environment.** The committed records are the artifact `cycle-results` of the CI measurement (pinned container image and apt snapshot, the patched `llvm-mca` built and cached, its probes checked first). A local run is for a handful of entries when a step cannot be decided otherwise and is never committed as a record. A record that drifts from the artifact by more than 1 % on either model, and a committed record that a complete run lacks, fail the nightly job; a failed partition fails the run and leaves no artifact. Since a measurement that is not reproducible cannot carry a drift gate, a cause of drift is fixed where it lies, never by a threshold or a special case.

## Running the measurements

```sh
cargo measure biquad_real                           # the platform of the host, every level: golden cases and cycles
cargo measure biquad_real --level avx2              # one level (repeatable)
cargo measure fir --platform x86_64-avx512          # another platform (repeatable)
cargo measure fft --no-cycles                       # only the golden cases (--no-golden: only the cycles)
cargo measure fft --no-golden --merge --platform x86_64
                                                    # the records of the entry into benches/results/cycles
cargo measure --all --no-golden --platform x86_64   # every entry: benches/results/cycles/x86_64.json anew
cargo measure fir --all-kernels                     # in the binary with every kernel, as the records
cargo measure fir --branches                        # also the mispredictions and the cost of the branches
cargo measure fir --platform wasm32 --level simd128 # simd128; needs the pinned wasmtime, Valgrind and clang with the wasi-libc headers
cargo xtask wasm-cycles --repeat fir                # simd128 entries measured twice, bit-equal required
cargo xtask bench-families                          # every family of the measurement binary compiles alone
cargo xtask check cycles                            # the gates and the reports
cargo xtask count --platform cortex-m4              # the Cortex-M4 report
python3 -I benches/cycles_page.py OUT.html          # the overview page
```

The name selects every entry and golden directory that is the name or starts with it and `_`. `--platform` takes `x86_64`, `x86_64-avx512`, `aarch64` or `wasm32`. `target/measure/<kernel>.json` gets the results as JSON (`--json` prints it); every simulation names its `cycle_mode`, both modes are in the JSON, the selected one at the top. `--merge` updates the given entries of `benches/results/cycles/<platform>.json`, `--all` measures every entry (`--results DIR`, `--shard I/N`); `cargo xtask results merge|compare|repro` merge partitions, compare two result sets (1 % on either model) and check the probes. The command fails when a golden case fails or a platform cannot be profiled, and writes no results file when one entry fails.

Tools (installed in `.devcontainer/Dockerfile`, pinned there and in CI):

- **The C opponents** need `curl`, `sha256sum`, `tar`, `make`, `cmake`, `ninja`, `python3` with `mako`, and the cross compilers of `aarch64`, `wasm32` and `cortex-m4`. `build.sh` returns at once when the prefix holds a build of the same script with the same compilers (`SDRK_REFS_DOWNLOADS`, `SDRK_REFS_JOBS`).
- **Intel SDE** (proprietary freeware, not part of the repository; `SDRK_SDE`).
- **QEMU** configured with `--enable-plugins` (`SDRK_QEMU_AARCH64`); xtask builds `bbcount.c` into `target/tools/libbbcount.so` against the `qemu-plugin.h` of the pinned QEMU and rebuilds it when its source changes, and the `insn` plugin for the Cortex-M4 (`SDRK_QEMU_SRC`, `SDRK_QEMU_TAG`). xtask removes every `QEMU_*` variable from the environment of `qemu-aarch64`, which reads them as options. `SDRK_AARCH64_SYSROOT`, `SDRK_AARCH64_OBJDUMP`.
- **wasmtime**, pinned by version and SHA-256: xtask checks the whole line of `wasmtime --version` and the engine section of every `.cwasm`.
- **`llvm-mca`** (`SDRK_LLVM_MCA`, `SDRK_LLVM_MCA_UPSTREAM`), OSACA (`SDRK_OSACA`) and uiCA (`SDRK_UICA`).

## CI

The measurement jobs run in a pinned container image with the packages of a pinned apt snapshot, so that the compilers of the opponents do not change under the measurements.

- **Cycles** (`.github/workflows/measure.yml`, called by `nightly.yml` as `measure_nightly`): every entry and level nightly; a branch measures a selection with `gh workflow run nightly.yml --ref <branch> -f measure_only=true -f kernels="<names>" -f levels="<levels>"` (`-f repeat=true` measures every partition twice and requires identical files; `-f shards=N` splits a full run). `llvm_mca` builds and caches the patched tool, `reproduction` checks its probes first, `measure` runs `cargo measure --merge --results` per partition, `results` requires exactly the partitions of its plan, merges them outside `target`, compares them with the committed records, runs `cargo xtask check cycles --results` and keeps the artifact `cycle-results`.
- **Instruction counts** (`count_m4_qemu`): paused with the embedded jobs, run only with the input `embedded` of `tree.yml`; they fail only when `cargo xtask count` fails, and the fresh file is kept as an artifact.
- A pull request that touches kernels, backends, `benches`, `xtask` or the toolchain checks that the measurement harness builds (`cargo check --manifest-path benches/Cargo.toml --workspace --all-targets`, without the C opponents), that its tests pass with the C opponents of x86-64 (`test_benches`, a debug build with the default stack) and that each of its families compiles alone (`cargo xtask bench-families`); `cargo xtask check` judges the committed records, and `benches/test_cycles_page.py` checks the page on a fixture and on the committed records.

## The overview page

`python3 -I benches/cycles_page.py [--repo DIR] OUT.html` writes one self-contained HTML page (no external resource, no network) from the committed records, `benches/limits.json` and the VOLK dispatch tables of `tools/xtask/src/bench.rs`; its header names the commit and the tools of the records. `python3 -I benches/verify_cycles_page.py [--repo DIR] OUT.html` checks every number, status, colour, tooltip, opponent and justification of the page and its block structure against the same files, independently of the generator, and exits with 1 on any difference.

One block per kernel, the levels in a fixed order (the proxy `scalar-a72` first), each SIMD row followed by the `_scalar` row of its level; an entry `<entry>_<suffix>` whose ours equals that of `<entry>` on every level is the same code against a second opponent and a further row of its level. The columns: the level, the status (marked `accuracy trade`, `contract trade`, `unequal`), the cycles of ours and of the opponent on the two CPUs of the level, the ratio (its tooltip the SIMD entry against its own scalar), the SNR Δ (`+∞` when only ours is bit-exact, `−∞` when only the opponent is), the vectorisation gain of a row of scalar code, the opponent with the VOLK protokernel or build level, and the justification. The colours are those of R010 to R012, on judged rows only; the SNR Δ is coloured also on an `info` row whose accuracy is judged; a cell has the colour of its worse number.

## Cortex-M4

`cargo xtask count --platform cortex-m4` counts the kernels of the portable scalar on a Cortex-M4F in `qemu-system-arm` (the `insn` plugin), differentially with the workload binary `count` of `targets/qemu-cortex-m4`, and writes `benches/results/cortex-m4.json`: a report without limits or verdicts (R003). Instruction counts, not cycles: QEMU reads the flash without wait states. Both sides are compiled for the same core (the workload with `-C target-cpu=cortex-m4`, CMSIS-DSP with `-mcpu=cortex-m4`): without the flag LLVM tunes for a generic Armv7E-M and selects `vmla.f32` (3 cycles on the Cortex-M4) where GCC's tuning selects `vmul.f32` and `vadd.f32`, so the counts would compare instruction selections, not work. The opponents get the input of the host counts and our side is called through a function that is never inlined, with the coefficients behind `black_box`, as on the host. Details in [testing.md](testing.md#instruction-counts-on-the-cortex-m4).
