# Assets

## `llvm-mca-23.1.1-sdrk-sched.patch`

Corrections of the scheduling models of LLVM 23.1.1 that SDRk's cycle simulation uses
(`cargo measure`, [docs/performance.md](../docs/performance.md#speed-simulated-cycles-per-sample-level-2),
decision D942 in [docs/decisions-log.md](../docs/decisions-log.md)). The development container
applies it when it builds `llvm-mca` (`.devcontainer/Dockerfile`): it builds the release source
once, installs that tool as `/opt/llvm-mca-23.1.1-upstream/bin/llvm-mca`, applies the patch,
rebuilds and installs the corrected tool as `/opt/llvm-mca-23.1.1/bin/llvm-mca` (`SDRK_LLVM_MCA`).

To apply it by hand: `patch -p1 < assets/llvm-mca-23.1.1-sdrk-sched.patch` in the root of
`llvm-project-23.1.1.src`.

What it changes, and only in the models SDRk simulates (`skylake`, `znver2`, `znver3`,
`alderlake`, `znver4`, `sapphirerapids`, `cortex-a72`, `cortex-a76`):

- numbers of existing scheduling definitions, and per-opcode definitions (`InstRW`) for the
  instruction forms of the simulated loops whose throughput or latency differed clearly from
  the measurement;
- two resources the models lacked to express a measured limit: one store port in the Znver2
  model (Znver3 and Znver4 have it) and one FP divider in the Alder Lake P and Sapphire Rapids
  models (the Skylake model has it).
- the zero idioms of the Alder Lake P and Sapphire Rapids models (D3353), as the Skylake and
  Ice Lake models have them: `xor`, `sub`, `xorps`, `xorpd`, `pxor`, `psub*` and `pcmpgt*` of a
  register with itself take no port, have latency 0 and do not wait for the register's old
  value (on `sapphirerapids` also the EVEX forms of `vxorps`, `vxorpd`, `vpxord`, `vpxorq` and
  `vpsub*`). In these two models and in the Skylake model also the ones idioms `pcmpeq*` of a
  register with itself, which do not wait for it but keep their uop (Agner Fog's
  microarchitecture guide, chapters 11 to 13). `subps` / `subpd` of a register with itself are
  no zero idioms (uops.info measures no same-register difference; `x - x` is NaN for a NaN or
  an infinity). The release models give them a port, their
  latency and the dependency; LLVM's main branch has no such change (checked 2026-12-02).

Sources, named in an `SDRk:` comment at every change:

| Models | Source |
| --- | --- |
| x86 | uops.info `instructions.xml` of 2026-03-29, SHA-256 `e5e702caaf04c4fc1f75192a9bbe4d8554b3e174f7933a14d124cc33ca677ab3` (for `sapphirerapids` the values of EMR); for the idioms also the Intel 64 and IA-32 Architectures Optimization Reference Manual (Intel 248966-049, 3.5.1.7, "Clearing Registers and Dependency Breaking Idioms"), and Agner Fog's microarchitecture guide, chapters 11 to 13 (the ones idioms) |
| `cortex-a72` (LLVM's A57 model) | Arm Cortex-A72 Software Optimization Guide, ARM UAN 0016A |
| `cortex-a76` (LLVM's Neoverse N1 model) | Arm Neoverse N1 Software Optimization Guide, PJDOC-466751330-9707, issue 4.0 |

Memory forms keep the latency of the model (uops.info gives only upper bounds for memory
operands); register forms take the measured latency. Data-dependent latencies and throughputs
(divide, square root) take the slowest value of the source.

## `llvm-mca-23.1.1-sdrk-move-elim.patch`

SDRk's fix of the register-move elimination of LLVM 23.1.1 (decisions D3680 and D3682 in
[docs/decisions-log.md](../docs/decisions-log.md)). It is engine code of the MCA library
(`llvm/lib/MCA/HardwareUnits/RegisterFile.cpp`, its header and one accessor in
`llvm/include/llvm/MCA/Instruction.h`), not numbers of a model, and is
kept apart from `llvm-mca-23.1.1-sdrk-sched.patch` so that each can go upstream on its own. It is
applied after that patch, in the same way: `patch -p1 < assets/llvm-mca-23.1.1-sdrk-move-elim.patch`
in the root of `llvm-project-23.1.1.src` (`.devcontainer/Dockerfile` and
`.github/workflows/measure.yml` apply both, in this order).

The release resolves the destination of an eliminated move to the current write of the source
register, so a later write of the source breaks or lengthens the chain through the moved value.
Of the models SDRk simulates only `znver3` and `znver4` eliminate moves, and only they change
(for example `movaps %xmm1,%xmm0; movups (%rdi),%xmm1; addps %xmm0,%xmm1`: 113 cycles for 200
iterations with the release, 611 with the fix, the latency of the add). The header of the patch
has the evidence; LLVM's main branch has no such change (checked 2026-12-14).

## `llvm-mca-23.1.1-sdrk-memdep.patch`

SDRk's option for store-to-load dependencies through memory (decision D3700 in
[docs/decisions-log.md](../docs/decisions-log.md)). It is engine and tool code
(`InstructionBase` in `llvm/include/llvm/MCA/Instruction.h`, the load/store unit
`llvm/lib/MCA/HardwareUnits/LSUnit.cpp` and its header, `llvm/tools/llvm-mca/llvm-mca.cpp`),
not numbers of a model, and is kept apart from the other two patches so that each can go
upstream on its own. It is applied after them: `patch -p1 <
assets/llvm-mca-23.1.1-sdrk-memdep.patch` in the root of `llvm-project-23.1.1.src`
(`.devcontainer/Dockerfile` and `.github/workflows/measure.yml` apply the three in this
order); it also applies to the release alone.

`llvm-mca` has no addresses: by default a load never waits for a store, and with
`-noalias=false` every load waits for every older store. The option
`-store-to-load=<store>:<load>,...` names the pairs of input lines (from 1; a line can hold
more than one instruction, such as `data16 cs nopw`) of a load that reads what a store of the
region wrote, in the same iteration or the one before; such a
load issues only after that store has issued and delivers the value after its own latency
(store-to-load forwarding), and no other load waits with it; such a store issues once its data and its address are ready, not in order behind the older loads and stores. SDRk finds the pairs in the text
of every simulated unit (`tools/xtask/src/memdep.rs`). Without the option the simulation is that of
the build without the patch. The header of the patch has the evidence.
