//! The committed cycle results `benches/results/cycles/<platform>.json` (R005).
//!
//! `cargo measure` writes them with `--merge` (the records of the measured entries replace or
//! add those of the file, everything else stays as it is) or `--all` (every entry on every
//! level of the platform: the file is written anew). One record per entry and level with a core
//! model: the comparison, the samples of the counted calls and, on the reference model and the
//! counter-model of the level, the cycles per sample of ours and of the comparison with the ratio,
//! the efficiency and the coverage, in the judged cycle mode (`whole-loop`), and the SNR in dB of
//! both sides against the f64 reference (`snr_db`, R025, R026). The comparison is the library
//! opponent of R006; where there is none it is our own scalar (`sdrk scalar`), information
//! only. `comparison_kind` says which (`library`, `own_scalar`, `own_build`, R008): a record
//! whose comparison is our own code never decides a status. The records of `avx2-runtime` compare
//! with our own fixed `avx2` build (`own_build`, information) and name in `judged_against` the
//! library of the `avx2` record that the gate judges them against (R016). On
//! the levels with a branch simulation (R004) the branches and mispredictions per sample of
//! both sides and the cost `cycles + mispredictions × penalty` on both models. An entry
//! that was not simulated keeps its note. The file names the tools that made the records (the
//! `llvm-mca` build, checked for the corrections of its three patches, the profiler of each level,
//! Valgrind, the Rust compiler); a merge with other tools is refused, because the records of one file
//! must be comparable.
//!
//! `benches/cycles_page.py` writes the overview page of the cycles from these files.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, anyhow, bail};
use serde_json::{Map, Value, json};

use crate::cycle_gate::{SNR_DROP_DB, snr_drop};
use crate::memdep::Shape;

/// The directory of the committed cycle results.
#[must_use]
pub fn dir(root: &Path) -> PathBuf {
    root.join("benches").join("results").join("cycles")
}

/// The judged cycle mode of the committed records (R001).
pub const MODE: crate::mca::CycleMode = crate::mca::CycleMode::WholeLoop;

/// The method of the records, as written into every file.
fn method() -> Value {
    json!({
        "command": "cargo measure <kernel> --merge, or cargo measure --all (the cycles and, where they are simulated, the branches)",
        "cycles": "llvm-mca on the reference model and the counter-model of the level, the execution counts of the counted calls from the profiler of the level (block_counts), per sample of the counted calls (R001, R002)",
        "cycle_mode": MODE.name(),
        "branches": "valgrind cachegrind --branch-sim=yes, conditional and indirect mispredictions (Bcm + Bim) of the counted calls, per sample (R004)",
        "cost": "cycles + mispredictions x penalty of the core model (R004)",
        "address_space": if crate::bench::fixed_layout() {
            "fixed: the profiled processes run under setarch -R"
        } else {
            "randomized: setarch -R is not permitted here"
        },
        "note": "only the ratio of ours to the comparison on one model means something; the cycles are no hardware figures",
    })
}

/// The member `key` of a JSON object, `null` if it is missing.
fn field<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or(&Value::Null)
}

/// One side of a model in the record: the cycles per sample, the efficiency and the coverage,
/// and where `llvm-mca` rejected units of the side, `extrapolated`: their number, their share of
/// the executed instructions (extrapolated at the cycles per instruction of the simulated units)
/// and the distinct reasons of `llvm-mca`.
fn side(simulation: &Value) -> Value {
    let mut s = Map::new();
    for key in ["cycles_per_sample", "efficiency", "coverage"] {
        s.insert(key.into(), field(simulation, key).clone());
    }
    let rejected: Vec<&str> = field(simulation, "rejected_blocks")
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if !rejected.is_empty() {
        let mut reasons: Vec<&str> = rejected.iter().map(|r| rejection_reason(r)).collect();
        reasons.sort_unstable();
        reasons.dedup();
        s.insert(
            "extrapolated".into(),
            json!({
                "units": rejected.len(),
                "share": field(simulation, "rejected_share"),
                "reasons": reasons,
            }),
        );
    }
    Value::Object(s)
}

/// The reason of a rejected unit (`0xa9400: llvm-mca rejected the block: <stdin>:4:1: error:
/// instruction requires: mops (`cpyfp ...`)`) without the address and the line number, so that
/// the same rejection reads the same in every build: the text after the last `error: `, and for a
/// rejection without one (`0xb0000: no summary in the output of llvm-mca`) the text after the
/// address.
fn rejection_reason(rejected: &str) -> &str {
    if let Some((_, reason)) = rejected.rsplit_once("error: ") {
        return reason.trim();
    }
    rejected
        .split_once(": ")
        .filter(|(address, _)| {
            address
                .strip_prefix("0x")
                .is_some_and(|hex| !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit()))
        })
        .map_or(rejected, |(_, reason)| reason)
        .trim()
}

/// One model of the record from the model of a `cargo measure` entry.
fn model(m: &Value) -> Value {
    json!({
        "cpu": field(field(m, "ours"), "cpu"),
        "ours": side(field(m, "ours")),
        "comparison": side(field(m, "other")),
        "ratio": field(m, "ratio"),
    })
}

/// The record of one entry from its cycles (the entry of the `cycles` section of a
/// `cargo measure` document) and its branches (the entry of the `branches` section, if the
/// level has a branch simulation).
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the serde_json values are built in place; xtask is a host tool"
)]
pub fn record(cycles: &Value, branches: Option<&Value>) -> Value {
    if cycles.get("reference_model").is_none() {
        return json!({ "note": field(cycles, "note") });
    }
    let mut r = Map::new();
    r.insert(
        "compared_with".into(),
        field(cycles, "compared_with").clone(),
    );
    r.insert(
        "comparison_kind".into(),
        field(cycles, "comparison_kind").clone(),
    );
    if let Some(j) = cycles.get("judged_against") {
        r.insert("judged_against".into(), j.clone());
    }
    r.insert("samples".into(), field(cycles, "samples").clone());
    r.insert("cycle_mode".into(), field(cycles, "cycle_mode").clone());
    r.insert("snr_db".into(), field(cycles, "snr_db").clone());
    for key in ["reference_model", "counter_model"] {
        r.insert(key.into(), model(field(cycles, key)));
    }
    if let Some(b) = branches {
        if b.get("ours").is_some() {
            let per = |s: &Value| {
                json!({
                    "branches_per_sample": field(s, "branches_per_sample"),
                    "mispredictions_per_sample": field(s, "mispredictions_per_sample"),
                })
            };
            r.insert(
                "branches".into(),
                json!({ "ours": per(field(b, "ours")), "comparison": per(field(b, "other")) }),
            );
            let mut cost = Map::new();
            if let Some(models) = b.get("cost").and_then(Value::as_object) {
                for (key, c) in models {
                    cost.insert(
                        key.clone(),
                        json!({
                            "cpu": field(c, "cpu"),
                            "penalty": field(c, "penalty"),
                            "ours": field(field(c, "ours"), "cost_per_sample"),
                            "comparison": field(field(c, "other"), "cost_per_sample"),
                        }),
                    );
                }
            }
            r.insert("cost".into(), Value::Object(cost));
        } else {
            r.insert(
                "branches".into(),
                json!({ "note": field(b, "note").clone() }),
            );
        }
    }
    Value::Object(r)
}

/// The header of a level: the models, the judged mode, the profiler and the branch method.
fn level_header(level: &str, block_counts: &Value) -> anyhow::Result<Map<String, Value>> {
    let models =
        crate::mca::models(level).ok_or_else(|| anyhow!("the level {level} has no core model"))?;
    let mut h = Map::new();
    h.insert("reference_model".into(), json!(models.reference));
    h.insert("counter_model".into(), json!(models.counter));
    h.insert("cycle_mode".into(), json!(MODE.name()));
    h.insert("block_counts".into(), block_counts.clone());
    h.insert(
        "branches".into(),
        json!(if crate::branches::simulated_level(level) {
            "valgrind cachegrind --branch-sim=yes on the x86-64 build of the level"
        } else if level == "avx2-runtime" {
            "not simulated: the run-time-detection build of avx2 (R016)"
        } else if level == "avx512" {
            "not simulated: Valgrind runs no AVX-512"
        } else {
            "not simulated (R004)"
        }),
    );
    Ok(h)
}

/// The levels of one platform of a `cargo measure` document as records: per simulated level
/// (levels that failed as a whole are left out, so that a merge keeps their records) the header
/// and the record of every entry.
///
/// # Errors
/// A level without a core model, or an entry that does not state that it was measured in the
/// binary with every kernel ([`crate::families::Build::All`]): the inliner decides by the whole
/// binary, so the records come from one build.
pub fn levels_of(cycles: &Value, branches: Option<&Value>) -> anyhow::Result<Map<String, Value>> {
    let mut out = Map::new();
    let Some(levels) = cycles.as_object() else {
        return Ok(out);
    };
    for (level, entries) in levels {
        let Some(entries) = entries.as_object() else {
            continue;
        };
        if entries.contains_key("error") && !entries.values().any(Value::is_object) {
            continue;
        }
        for (name, e) in entries {
            let binary = e.get("binary").and_then(Value::as_str).unwrap_or("?");
            if binary != crate::families::Build::All.name() {
                bail!(
                    "{level} {name} was measured in a binary with the families {binary}; the results take the binary with every kernel (`--all-kernels`)"
                );
            }
        }
        let block_counts = entries
            .values()
            .find_map(|e| e.get("block_counts"))
            .cloned()
            .unwrap_or(Value::Null);
        let mut level_doc = level_header(level, &block_counts)?;
        let level_branches = branches.and_then(|b| b.get(level.as_str()));
        let mut records = Map::new();
        for (name, e) in entries {
            records.insert(
                name.clone(),
                record(e, level_branches.and_then(|b| b.get(name.as_str()))),
            );
        }
        level_doc.insert("entries".into(), Value::Object(records));
        out.insert(level.clone(), Value::Object(level_doc));
    }
    Ok(out)
}

/// Merges `measured` (from [`levels_of`]) into the results document `doc` of `platform`
/// (`None`: no file yet) made with `tools`. With `replace` the document is written anew from
/// `measured` alone (`cargo measure --all`); otherwise the records of the measured entries
/// replace or add those of the document and every other record stays as it is. Returns the new
/// document and the number of records replaced and added.
///
/// `method` is that of the measured records (see `method()`).
///
/// # Errors
/// The document was made with other tools or another method (for example the other address
/// space), or a measured level has another header (models, mode, profiler) than the
/// document: its records would not be comparable, so the whole platform is to be measured
/// again with `--all`.
pub fn merge(
    doc: Option<Value>,
    platform: &str,
    tools: &Value,
    method: &Value,
    measured: &Map<String, Value>,
    replace: bool,
) -> anyhow::Result<(Value, usize, usize)> {
    let fresh = || {
        json!({
            "platform": platform,
            "method": method,
            "tools": tools,
            "levels": {},
        })
    };
    let mut doc = match doc {
        Some(d) if !replace => d,
        _ => fresh(),
    };
    if field(&doc, "tools") != tools {
        bail!(
            "the records of {platform} were made with other tools ({}), this run has {}; measure every entry again with `cargo measure --all --platform {platform}`",
            field(&doc, "tools"),
            tools
        );
    }
    if field(&doc, "method") != method {
        bail!(
            "the records of {platform} were made with another method ({}), this run has {}; measure every entry again with `cargo measure --all --platform {platform}`",
            field(&doc, "method"),
            method
        );
    }
    let levels = doc
        .get_mut("levels")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| anyhow!("the results of {platform} have no `levels`"))?;
    let (mut replaced, mut added) = (0, 0);
    for (level, new) in measured {
        let slot = levels.entry(level.clone()).or_insert_with(|| {
            let mut empty = new.clone();
            if let Some(o) = empty.as_object_mut() {
                o.insert("entries".into(), json!({}));
            }
            empty
        });
        for key in [
            "reference_model",
            "counter_model",
            "cycle_mode",
            "block_counts",
        ] {
            if field(slot, key) != field(new, key) {
                bail!(
                    "{platform} {level}: `{key}` is {} in the results and {} in this run; measure every entry again with `cargo measure --all --platform {platform}`",
                    field(slot, key),
                    field(new, key)
                );
            }
        }
        if let Some(o) = slot.as_object_mut() {
            o.insert("branches".into(), field(new, "branches").clone());
        }
        let entries = slot
            .get_mut("entries")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| anyhow!("{platform} {level} has no `entries`"))?;
        if let Some(new_entries) = new.get("entries").and_then(Value::as_object) {
            for (name, r) in new_entries {
                if entries.insert(name.clone(), r.clone()).is_some() {
                    replaced += 1;
                } else {
                    added += 1;
                }
            }
        }
    }
    Ok((doc, replaced, added))
}

/// The first line of the output of `program args` that contains `needle`, trimmed; `None` if it
/// cannot run.
fn version_line(program: &Path, args: &[&str], needle: &str, root: &Path) -> Option<String> {
    let out = Command::new(program)
        .args(args)
        .current_dir(root)
        .output()
        .ok()?;
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.lines()
        .find(|l| l.contains(needle))
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// The patch of the corrections of the scheduling models.
const SCHED_PATCH: &str = "assets/llvm-mca-23.1.1-sched.patch";

/// The patch of the register-move elimination, applied after [`SCHED_PATCH`].
const MOVE_ELIM_PATCH: &str = "assets/llvm-mca-23.1.1-move-elim.patch";

/// The patch of the store-to-load dependencies through memory (R001, the option `-store-to-load`), applied after [`MOVE_ELIM_PATCH`].
const MEMDEP_PATCH: &str = "assets/llvm-mca-23.1.1-memdep.patch";

/// One check of the corrections of `llvm-mca` in [`SCHED_PATCH`], [`MOVE_ELIM_PATCH`] and
/// [`MEMDEP_PATCH`]: a loop of `ITERATIONS` iterations whose simulated cycles per iteration tell
/// the corrected build from one without the patch. The loop is simulated as `cargo measure`
/// simulates a unit of its shape: with the store-to-load pairs of
/// [`crate::memdep::store_to_load`], so the memory probes check the method as well
/// as the build.
struct Probe {
    /// The name of the check.
    check: &'static str,
    /// The patch that makes the correction.
    patch: &'static str,
    /// The core model (`cortex-*`: AArch64, else x86-64).
    cpu: &'static str,
    /// The loop body, AT&T syntax on x86-64.
    asm: &'static str,
    /// What the body is in a program: a loop body, or code outside every loop, whose loads are
    /// paired with the stores of the repetition before only where a caller's loop enters it
    /// ([`crate::mca::straight_shape`] of the counts of a profile).
    shape: Shape,
    /// The least and the most cycles per iteration of the corrected build.
    range: (f64, f64),
    /// What the corrected build and the release give.
    expect: &'static str,
}

/// The iterations of every probe.
const ITERATIONS: u32 = 1000;

/// Four independent stores per iteration.
const STORE_PROBE: &str =
    "movq %rax, (%rdi)\nmovq %rax, 8(%rdi)\nmovq %rax, 16(%rdi)\nmovq %rax, 24(%rdi)\n";

/// An add on `xmm0` and a zero idiom of `xmm0`: the zero idiom breaks the chain of the
/// add, so the loop is bound by its two uops, not by the latency of the add.
const ZERO_IDIOM_PROBE: &str = "vaddpd %xmm0, %xmm0, %xmm0\nvxorps %xmm0, %xmm0, %xmm0\n";

/// An add on `xmm0` and a ones idiom of `xmm0`: the ones idiom does not wait for the add,
/// so the loop is bound by the two uops on the two vector ports of `skylake`, not by the latency
/// of the add.
const ONES_IDIOM_PROBE: &str = "vaddpd %xmm0, %xmm0, %xmm0\nvpcmpeqd %xmm0, %xmm0, %xmm0\n";

/// A chain of adds through an eliminated move between vector registers: the add reads the
/// moved value, the sum of the iteration before, so the loop is bound by the latency of the add
/// (3 cycles on `znver3`). Without the fix of the move elimination the move's destination
/// follows its source to the load that overwrites it, and the chain is lost (0.51).
const VECTOR_MOVE_PROBE: &str = "movaps %xmm1, %xmm0\nmovups (%rdi), %xmm1\naddps %xmm0, %xmm1\n";

/// The same chain through an eliminated move between general registers: bound by the
/// latency of the multiply (3 cycles on `znver3`); without the fix 1.01.
const GPR_MOVE_PROBE: &str = "movq %rax, %rcx\nmovq (%rdi), %rax\nimulq %rcx, %rax\n";

/// A loop whose definition of `rdx` is also held by `rbx` after the swap, and whose two
/// partial writes of `dl` and `bl` both merge with it: the simulation must end (a fix of the move elimination that keeps one
/// partial write per definition never ends it in a build without assertions).
const PARTIAL_SWAP_PROBE: &str = "movb %al, %dl\nmovb %al, %bl\nxchgl %ebx, %edx\n";

/// The same with an eliminated 64-bit move between two partial writes.
const PARTIAL_MOVE_PROBE: &str = "movw %dx, %dx\nmovq %rax, %rdx\nmovb %dl, %al\n";

/// A value carried through memory from one iteration to the next (R001): the load reads what
/// the store of the iteration before wrote, so the loop is bound by the chain load -> multiply
/// -> store, the latency of the load and of the multiply (11.0 cycles on `znver3` and
/// `alderlake`). Without the option of the third patch (or without the pairs of the method)
/// the load does not wait and the loop takes about one cycle; with `-noalias=false` it takes
/// 12.0 on `znver3` and 23.0 on `alderlake`, whose model puts the latency 12 of the store on the
/// chain.
const MEMORY_CHAIN_PROBE: &str =
    "vmovss (%rdi), %xmm0\nvmulss %xmm1, %xmm0, %xmm0\nvmovss %xmm0, (%rdi)\n";

/// The same chain on AArch64: the latencies of `ldr` and `fmul` on `cortex-a72`, 9
/// cycles; about one cycle without the option.
const MEMORY_CHAIN_PROBE_AARCH64: &str = "ldr s0, [x0]\nfmul s0, s0, s1\nstr s0, [x0]\n";

/// The shape of code outside every loop that runs once per call of the measured entry: 1024
/// runs in the 1024 counted calls of `fft_64`.
const ONCE_PER_CALL: Shape = crate::mca::straight_shape(1024.0, 1024);

/// The shape of code outside every loop that a caller's loop enters once per sample: 65 536
/// runs in the 16 counted calls of 4096 samples of `squelch`, GNU Radio's `pwr_update_state`.
const ONCE_PER_SAMPLE: Shape = crate::mca::straight_shape(65_536.0, 16);

/// An in-place streaming loop (R001): the load of the next iteration reads the next block,
/// because the pointer moves after the store, so no load waits for a store and the loop takes
/// about one cycle. A method that ordered every load after the stores (`-noalias=false`) takes
/// 12.0 cycles on `znver3` and 24.0 on `alderlake`.
const IN_PLACE_PROBE: &str =
    "vmovups (%rdi), %ymm0\nvmulps %ymm1, %ymm0, %ymm0\nvmovups %ymm0, (%rdi)\naddq $32, %rdi\n";

/// A spill that the iteration reloads at once (R001; the loop of `rotate_cq15` at `avx2`):
/// the load reads the store before it, and the rest of the iteration (three multiplies, a
/// store through a moving pointer) does not feed the next spill, so the iterations overlap
/// and the loop takes 2.012 cycles on `znver3`, 1.532 on `alderlake`: its port bound (`Block
/// RThroughput`), 2.0 on `znver3`, whose one pipe for the data of vector stores (`Zn3FPSt`)
/// takes both stores, and 1.5 on `alderlake`. A build whose paired store waits in order behind
/// the older stores waits for the last store of the iteration before, that is for the whole
/// chain: about 18 cycles. The probe has no lower bound: without the pairs the loop takes the
/// same; a missing pairing is what the three chain probes detect.
const SPILL_PROBE: &str = "vmovss %xmm1, (%rsp)\nvmovss (%rsp), %xmm0\nvmulss %xmm2, %xmm0, %xmm0\nvmulss %xmm2, %xmm0, %xmm0\nvmulss %xmm2, %xmm0, %xmm0\nvmovss %xmm0, (%rdi)\naddq $4, %rdi\n";

/// The checks of the corrected `llvm-mca`.
const PROBES: [Probe; 21] = [
    Probe {
        check: "stores",
        patch: SCHED_PATCH,
        cpu: "znver2",
        asm: STORE_PROBE,
        shape: Shape::Loop,
        range: (3.0, f64::INFINITY),
        expect: "one store per cycle, 4.0 cycles per iteration (the release: three per cycle, 1.4)",
    },
    Probe {
        check: "idioms",
        patch: SCHED_PATCH,
        cpu: "alderlake",
        asm: ZERO_IDIOM_PROBE,
        shape: Shape::Loop,
        range: (0.0, 0.55),
        expect: "the zero idiom breaks the chain, 0.5 cycles per iteration (the release: 4.0, the latency of the add)",
    },
    Probe {
        check: "idioms",
        patch: SCHED_PATCH,
        cpu: "sapphirerapids",
        asm: ZERO_IDIOM_PROBE,
        shape: Shape::Loop,
        range: (0.0, 0.55),
        expect: "the zero idiom breaks the chain, 0.5 cycles per iteration (the release: 4.0, the latency of the add)",
    },
    Probe {
        check: "idioms",
        patch: SCHED_PATCH,
        cpu: "skylake",
        asm: ONES_IDIOM_PROBE,
        shape: Shape::Loop,
        range: (0.0, 1.1),
        expect: "the ones idiom breaks the chain, 1.0 cycles per iteration (the release: 5.0, the latencies of the add and the compare)",
    },
    Probe {
        check: "move-elim",
        patch: MOVE_ELIM_PATCH,
        cpu: "znver3",
        asm: VECTOR_MOVE_PROBE,
        shape: Shape::Loop,
        range: (2.9, 3.1),
        expect: "the eliminated `movaps` keeps the chain of the add, 3.0 cycles per iteration (without the patch: 0.51)",
    },
    Probe {
        check: "move-elim",
        patch: MOVE_ELIM_PATCH,
        cpu: "znver3",
        asm: GPR_MOVE_PROBE,
        shape: Shape::Loop,
        range: (2.9, 3.1),
        expect: "the eliminated `movq` keeps the chain of the multiply, 3.0 cycles per iteration (without the patch: 1.01)",
    },
    Probe {
        check: "partial-writes",
        patch: MOVE_ELIM_PATCH,
        cpu: "znver3",
        asm: PARTIAL_SWAP_PROBE,
        shape: Shape::Loop,
        range: (0.0, f64::MAX),
        expect: "an end of the simulation (the first version of the patch: none)",
    },
    Probe {
        check: "partial-writes",
        patch: MOVE_ELIM_PATCH,
        cpu: "znver3",
        asm: PARTIAL_MOVE_PROBE,
        shape: Shape::Loop,
        range: (0.0, f64::MAX),
        expect: "an end of the simulation (the first version of the patch: none)",
    },
    Probe {
        check: "memory-chain",
        patch: MEMDEP_PATCH,
        cpu: "znver3",
        asm: MEMORY_CHAIN_PROBE,
        shape: Shape::Loop,
        range: (10.9, 11.1),
        expect: "the load waits for the store of the iteration before, 11.0 cycles per iteration (without the patch: llvm-mca rejects -store-to-load; without the pairs: 1.01)",
    },
    Probe {
        check: "memory-chain",
        patch: MEMDEP_PATCH,
        cpu: "alderlake",
        asm: MEMORY_CHAIN_PROBE,
        shape: Shape::Loop,
        range: (10.9, 11.1),
        expect: "the load waits for the store of the iteration before, 11.0 cycles per iteration (without the patch: llvm-mca rejects -store-to-load; without the pairs: 0.69; with -noalias=false: 23.0)",
    },
    Probe {
        check: "memory-chain",
        patch: MEMDEP_PATCH,
        cpu: "cortex-a72",
        asm: MEMORY_CHAIN_PROBE_AARCH64,
        shape: Shape::Loop,
        range: (8.9, 9.1),
        expect: "the load waits for the store of the iteration before, 9.0 cycles per iteration (without the patch: llvm-mca rejects -store-to-load; without the pairs: 1.01)",
    },
    Probe {
        check: "memory-chain",
        patch: MEMDEP_PATCH,
        cpu: "znver3",
        asm: IN_PLACE_PROBE,
        shape: Shape::Loop,
        range: (0.0, 1.1),
        expect: "no load waits for a store, 1.01 cycles per iteration (every load after the stores, -noalias=false: 12.0)",
    },
    Probe {
        check: "memory-chain",
        patch: MEMDEP_PATCH,
        cpu: "alderlake",
        asm: IN_PLACE_PROBE,
        shape: Shape::Loop,
        range: (0.0, 1.1),
        expect: "no load waits for a store, 1.03 cycles per iteration (every load after the stores, -noalias=false: 24.0)",
    },
    Probe {
        patch: MEMDEP_PATCH,
        check: "memory-chain",
        cpu: "znver3",
        asm: SPILL_PROBE,
        shape: Shape::Loop,
        range: (0.0, 2.1),
        expect: "the paired store does not wait for the older stores, at most 2.1 cycles per iteration (in order behind them: about 18)",
    },
    Probe {
        patch: MEMDEP_PATCH,
        check: "memory-chain",
        cpu: "alderlake",
        asm: SPILL_PROBE,
        shape: Shape::Loop,
        range: (0.0, 2.1),
        expect: "the paired store does not wait for the older stores, at most 2.1 cycles per iteration (in order behind them: about 18)",
    },
    Probe {
        check: "straight-once",
        patch: MEMDEP_PATCH,
        cpu: "znver3",
        asm: MEMORY_CHAIN_PROBE,
        shape: ONCE_PER_CALL,
        range: (0.0, 1.1),
        expect: "outside every loop the load does not wait for the store of the repetition before, 1.014 cycles per iteration (paired as a loop: 11.0)",
    },
    Probe {
        check: "straight-once",
        patch: MEMDEP_PATCH,
        cpu: "alderlake",
        asm: MEMORY_CHAIN_PROBE,
        shape: ONCE_PER_CALL,
        range: (0.0, 1.1),
        expect: "outside every loop the load does not wait for the store of the repetition before, 0.692 cycles per iteration (paired as a loop: 11.0)",
    },
    Probe {
        check: "straight-once",
        patch: MEMDEP_PATCH,
        cpu: "cortex-a72",
        asm: MEMORY_CHAIN_PROBE_AARCH64,
        shape: ONCE_PER_CALL,
        range: (0.0, 1.1),
        expect: "outside every loop the load does not wait for the store of the repetition before, 1.012 cycles per iteration (paired as a loop: 9.0)",
    },
    Probe {
        check: "straight-entered",
        patch: MEMDEP_PATCH,
        cpu: "znver3",
        asm: MEMORY_CHAIN_PROBE,
        shape: ONCE_PER_SAMPLE,
        range: (10.9, 11.1),
        expect: "outside every loop, entered once per sample, the load waits for the store of the call before, 11.0 cycles per iteration (as once per call: 1.01)",
    },
    Probe {
        check: "straight-entered",
        patch: MEMDEP_PATCH,
        cpu: "alderlake",
        asm: MEMORY_CHAIN_PROBE,
        shape: ONCE_PER_SAMPLE,
        range: (10.9, 11.1),
        expect: "outside every loop, entered once per sample, the load waits for the store of the call before, 11.0 cycles per iteration (as once per call: 0.69)",
    },
    Probe {
        check: "straight-entered",
        patch: MEMDEP_PATCH,
        cpu: "cortex-a72",
        asm: MEMORY_CHAIN_PROBE_AARCH64,
        shape: ONCE_PER_SAMPLE,
        range: (8.9, 9.1),
        expect: "outside every loop, entered once per sample, the load waits for the store of the call before, 9.0 cycles per iteration (as once per call: 1.01)",
    },
];

/// How long a probe may run: each takes well under a second; a build that never ends a
/// simulation fails the probe instead of stopping the check.
const PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// The simulated cycles per iteration of `asm` on `cpu`; `None` if `llvm-mca` does not end
/// within [`PROBE_TIMEOUT`] (it is stopped then) or fails (an assertion of a build with
/// assertions).
fn probe_cycles(cpu: &str, asm: &str, shape: Shape) -> anyhow::Result<Option<f64>> {
    let mca = crate::mca::llvm_mca();
    let aarch64 = cpu.starts_with("cortex-");
    let lines: Vec<String> = asm.lines().map(ToString::to_string).collect();
    let pairs = crate::memdep::store_to_load(&lines, aarch64, shape);
    let mut child = Command::new(&mca)
        .args([
            if aarch64 {
                "-mtriple=aarch64-linux-gnu"
            } else {
                "-mtriple=x86_64-unknown-linux-gnu"
            },
            &format!("-mcpu={cpu}"),
            &format!("-iterations={ITERATIONS}"),
        ])
        .args(crate::memdep::store_to_load_arg(&pairs, 1))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .with_context(|| format!("cannot run {} (set SDRK_LLVM_MCA)", mca.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write as _;
        stdin.write_all(asm.as_bytes())?;
    }
    // The output is read beside the wait, so that a full pipe cannot stop `llvm-mca`.
    let mut stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
    let reader = std::thread::spawn(move || {
        use std::io::Read as _;
        let mut text = String::new();
        stdout.read_to_string(&mut text).map(|_| text)
    });
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() > PROBE_TIMEOUT {
            child.kill()?;
            child.wait()?;
            return Ok(None);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    if !status.success() {
        return Ok(None);
    }
    let text = reader
        .join()
        .map_err(|_| anyhow!("the reader of the output of llvm-mca panicked"))??;
    let total: u32 = text
        .lines()
        .find_map(|l| l.strip_prefix("Total Cycles:"))
        .and_then(|v| v.trim().parse().ok())
        .ok_or_else(|| anyhow!("{} printed no total for the probe on {cpu}", mca.display()))?;
    Ok(Some(f64::from(total) / f64::from(ITERATIONS)))
}

/// Whether `got` cycles per iteration pass the probe `p`; a simulation that did not end
/// (`None`) never passes.
fn probe_passes(p: &Probe, got: Option<f64>) -> bool {
    got.is_some_and(|g| (p.range.0..=p.range.1).contains(&g))
}

/// The result of a probe as printed: the cycles per iteration, or that the simulation did not
/// end.
fn probe_result(got: Option<f64>) -> String {
    got.map_or_else(
        || {
            format!(
                "no result (no end within {} s, or llvm-mca failed)",
                PROBE_TIMEOUT.as_secs()
            )
        },
        |g| format!("{g:.3} cycles per iteration"),
    )
}

/// What a failed probe tells: the check, the patch that is missing, the core model, the cycles
/// per iteration and what the corrected build gives.
fn missing_correction(p: &Probe, got: Option<f64>) -> String {
    format!(
        "{} ({}) on `{}`: {}, the corrected build gives {}",
        p.check,
        p.patch,
        p.cpu,
        probe_result(got),
        p.expect
    )
}

/// The patches of the failed probes, each once, in the order of [`PROBES`].
fn missing_patches<'a>(failed: impl IntoIterator<Item = &'a Probe>) -> Vec<&'static str> {
    let mut patches: Vec<&'static str> = Vec::new();
    for p in failed {
        if !patches.contains(&p.patch) {
            patches.push(p.patch);
        }
    }
    patches
}

/// The checks of the corrections that the `llvm-mca` in use fails (what each failed probe
/// tells) and the patches they belong to. Both empty for the corrected build. With `print`
/// every check is printed.
///
/// # Errors
/// `llvm-mca` cannot run or prints no total.
pub fn llvm_mca_missing_corrections(
    print: bool,
) -> anyhow::Result<(Vec<String>, Vec<&'static str>)> {
    let mut missing = Vec::new();
    let mut failed = Vec::new();
    for p in &PROBES {
        let got = probe_cycles(p.cpu, p.asm, p.shape)?;
        let pass = probe_passes(p, got);
        if print {
            println!(
                "llvm-mca correction {} on `{}`: {} ({})",
                p.check,
                p.cpu,
                probe_result(got),
                if pass { "ok" } else { "MISSING" }
            );
        }
        if !pass {
            missing.push(missing_correction(p, got));
            failed.push(p);
        }
    }
    Ok((missing, missing_patches(failed)))
}

/// Fails unless the `llvm-mca` in use has the corrections of its three patches: the committed
/// results are made with the corrected build only.
///
/// # Errors
/// `llvm-mca` cannot run or lacks a correction.
pub fn require_corrected_llvm_mca() -> anyhow::Result<()> {
    require_corrected_llvm_mca_printed(false)
}

/// [`require_corrected_llvm_mca`], printing every check with `print`.
///
/// # Errors
/// `llvm-mca` cannot run or lacks a correction.
pub fn require_corrected_llvm_mca_printed(print: bool) -> anyhow::Result<()> {
    let (missing, patches) = llvm_mca_missing_corrections(print)?;
    if !missing.is_empty() {
        bail!(
            "{}",
            lacks_corrections(&crate::mca::llvm_mca(), &missing, &patches)
        );
    }
    Ok(())
}

/// The error of a build that fails probes: it names the patches that are missing.
fn lacks_corrections(mca: &Path, missing: &[String], patches: &[&str]) -> String {
    format!(
        "{} lacks corrections of llvm-mca ({}): build it with {} applied in that order (.devcontainer/Dockerfile); the committed results are made with the corrected build (SDRK_LLVM_MCA): {}",
        mca.display(),
        patches.join(", "),
        [SCHED_PATCH, MOVE_ELIM_PATCH, MEMDEP_PATCH].join(", "),
        missing.join("; ")
    )
}

/// The tools of the records of `platform`: the `llvm-mca` build (it must have the corrections of
/// its three patches), the Rust compiler of the work tree, the compilers of the C references (from their
/// manifest, `benches/target/refs/<platform>/refs.json`) and the profilers of the levels of the
/// platform (Intel SDE, Valgrind, QEMU, wasmtime).
///
/// # Errors
/// `llvm-mca` cannot run or lacks the corrections of its three patches.
#[allow(
    clippy::large_stack_frames,
    reason = "std::process::Command and the plan table are large; xtask is a host tool"
)]
pub fn tools(root: &Path, platform: &str) -> anyhow::Result<Value> {
    require_corrected_llvm_mca()?;
    let mca = crate::mca::llvm_mca();
    let missing = || "not found".to_string();
    let mut t = Map::new();
    t.insert(
        "llvm-mca".into(),
        json!(format!(
            "{}, with the corrections of its three patches",
            version_line(&mca, &["--version"], "LLVM version", root).unwrap_or_else(missing)
        )),
    );
    t.insert(
        "rustc".into(),
        json!(version_line(Path::new("rustc"), &["-V"], "rustc", root).unwrap_or_else(missing)),
    );
    let sde = std::env::var_os("SDRK_SDE").map_or_else(|| PathBuf::from("sde64"), PathBuf::from);
    let valgrind = Path::new("valgrind");
    let qemu = std::env::var_os("SDRK_QEMU_AARCH64")
        .map_or_else(|| PathBuf::from("qemu-aarch64"), PathBuf::from);
    match platform {
        "x86_64" => {
            t.insert(
                "sde".into(),
                json!(version_line(&sde, &["-version"], "Version", root).unwrap_or_else(missing)),
            );
            t.insert(
                "valgrind".into(),
                json!(
                    version_line(valgrind, &["--version"], "valgrind", root)
                        .unwrap_or_else(missing)
                ),
            );
        }
        "x86_64-avx512" => {
            t.insert(
                "sde".into(),
                json!(version_line(&sde, &["-version"], "Version", root).unwrap_or_else(missing)),
            );
        }
        "wasm32" => {
            t.insert(
                "valgrind".into(),
                json!(
                    version_line(valgrind, &["--version"], "valgrind", root)
                        .unwrap_or_else(missing)
                ),
            );
            t.insert(
                "wasmtime".into(),
                json!(
                    version_line(Path::new("wasmtime"), &["--version"], "wasmtime", root)
                        .unwrap_or_else(missing)
                ),
            );
        }
        "aarch64" => {
            t.insert(
                "qemu".into(),
                json!(version_line(&qemu, &["--version"], "version", root).unwrap_or_else(missing)),
            );
        }
        _ => {}
    }
    // The compilers of the references of the platform: the manifest of the first of its levels'
    // references that were built (a job that measures the proxy `scalar-a72` alone has only those
    // of `aarch64-scalar`, which names the same compilers).
    let mut refs: Vec<&str> = crate::bench::PLANS
        .iter()
        .filter(|p| p.platform == platform)
        .map(|p| p.refs)
        .collect();
    refs.dedup();
    if refs.is_empty() {
        refs.push(platform);
    }
    let manifest: Value = refs
        .iter()
        .find_map(|refs| {
            std::fs::read_to_string(
                root.join("benches")
                    .join("target")
                    .join("refs")
                    .join(refs)
                    .join("refs.json"),
            )
            .ok()
        })
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or(Value::Null);
    for key in ["cc", "cxx", "kfr_cxx"] {
        if let Some(v) = manifest
            .get(key)
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
        {
            t.insert(format!("references_{key}"), json!(v));
        }
    }
    Ok(Value::Object(t))
}

/// Writes the records of `measured` for `platform` into its results file (see [`merge`]).
///
/// # Errors
/// The file cannot be read or written, or [`merge`] refuses.
pub fn write(
    dir: &Path,
    platform: &str,
    tools: &Value,
    measured: &Map<String, Value>,
    replace: bool,
) -> anyhow::Result<PathBuf> {
    let path = dir.join(format!("{platform}.json"));
    let old = match std::fs::read_to_string(&path) {
        Ok(text) => Some(
            serde_json::from_str(&text)
                .with_context(|| format!("cannot parse {}", path.display()))?,
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("cannot read {}", path.display())),
    };
    let (doc, replaced, added) = merge(old, platform, tools, &method(), measured, replace)?;
    std::fs::create_dir_all(dir)?;
    let mut text = serde_json::to_string_pretty(&doc)?;
    text.push('\n');
    std::fs::write(&path, text).with_context(|| format!("cannot write {}", path.display()))?;
    println!(
        "{} {}: {replaced} records replaced, {added} added",
        if replace { "wrote" } else { "merged into" },
        path.display()
    );
    Ok(path)
}

/// The results documents of the `*.json` files of `dir`, sorted by file name.
///
/// # Errors
/// The directory or a file cannot be read or parsed.
#[allow(
    clippy::large_stack_frames,
    reason = "the Windows file system calls are large; xtask is a host tool"
)]
fn documents(dir: &Path) -> anyhow::Result<Vec<(PathBuf, Value)>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    files.sort();
    files
        .into_iter()
        .map(|f| {
            let text = std::fs::read_to_string(&f)
                .with_context(|| format!("cannot read {}", f.display()))?;
            let doc = serde_json::from_str(&text)
                .with_context(|| format!("cannot parse {}", f.display()))?;
            Ok((f, doc))
        })
        .collect()
}

/// `cargo xtask results merge --into DIR SRC...`: merges the results files of the partitions
/// of a measurement (each `SRC` holds `<platform>.json` files written by `cargo measure
/// --merge --results SRC`) into `DIR`, as `--merge` does: the records of a partition replace
/// or add those of `DIR`. The partitions must have the same tools and method (one
/// environment).
///
/// # Errors
/// A source cannot be read, no source holds a results file, a file cannot be parsed or
/// written, or [`merge`] refuses.
pub fn merge_dirs(into: &Path, sources: &[PathBuf]) -> anyhow::Result<()> {
    let sources = sources
        .iter()
        .map(|src| documents(src))
        .collect::<anyhow::Result<Vec<_>>>()?;
    if sources.iter().all(Vec::is_empty) {
        bail!("no source holds a results file (`<platform>.json`): nothing was measured");
    }
    std::fs::create_dir_all(into)?;
    for src in sources {
        for (file, doc) in src {
            let platform = doc
                .get("platform")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("{} has no `platform`", file.display()))?;
            let levels = doc
                .get("levels")
                .and_then(Value::as_object)
                .ok_or_else(|| anyhow!("{} has no `levels`", file.display()))?;
            let path = into.join(format!("{platform}.json"));
            let old: Option<Value> = match std::fs::read_to_string(&path) {
                Ok(text) => Some(serde_json::from_str(&text)?),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(e).with_context(|| format!("cannot read {}", path.display())),
            };
            let merged = merge(
                old,
                platform,
                field(&doc, "tools"),
                field(&doc, "method"),
                levels,
                false,
            );
            let (merged, replaced, added) =
                merged.with_context(|| format!("cannot merge {}", file.display()))?;
            let mut text = serde_json::to_string_pretty(&merged)?;
            text.push('\n');
            std::fs::write(&path, text)
                .with_context(|| format!("cannot write {}", path.display()))?;
            println!(
                "merged {} into {}: {replaced} records replaced, {added} added",
                file.display(),
                path.display()
            );
        }
    }
    Ok(())
}

/// The cycles per sample of a record that a comparison of two results looks at: ours and the
/// comparison on both models.
const COMPARED: [(&str, &str); 4] = [
    ("reference_model", "ours"),
    ("reference_model", "comparison"),
    ("counter_model", "ours"),
    ("counter_model", "comparison"),
];

/// The relative difference of `y` from `x`.
fn relative(x: f64, y: f64) -> f64 {
    if x == 0.0 {
        if y == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        (y / x - 1.0).abs()
    }
}

/// The differences of the records of `fresh` from those of `base` (the committed results).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Differences {
    /// One line each: a simulated record whose cycles per sample of ours or of the comparison
    /// differ by more than the tolerance (relative) on either model or whose SNR of ours lies
    /// more than [`SNR_DROP_DB`] below that of `base` or that `base` holds and the record does not
    /// (R025, [`snr_drop`]), a record that `base` does
    /// not have, a record that was simulated in `base` and not in `fresh`, and, for a complete
    /// run, a record of `base` that `fresh` does not have.
    pub drift: Vec<String>,
    /// For information (the gate judges the cycles, R001): a record whose cost (cycles +
    /// mispredictions x penalty, R004) differs by more than the tolerance on a model.
    pub cost: Vec<String>,
}

/// The SNR of ours of the record `fresh` against that of `base` (R025): a drop of more than
/// [`SNR_DROP_DB`] ([`snr_drop`]), or an SNR that `base` holds and `fresh` does not.
fn snr_difference(base: &Value, fresh: &Value) -> Option<String> {
    let ours = |v: &Value| v.get("snr_db")?.get("ours")?.as_f64();
    match (ours(base), ours(fresh)) {
        (Some(x), Some(y)) => {
            snr_drop(x, y).map(|drop| format!("snr_db ours {x:.2} -> {y:.2} dB (-{drop:.2} dB)"))
        }
        (Some(_), None) => Some("snr_db ours: missing".to_owned()),
        (None, _) => None,
    }
}

/// The differences of the records of `fresh` from those of `base`. Records of `base` that
/// `fresh` does not have are compared only when `complete` (every entry at every level was
/// measured): then each of them is a difference, as a lost partition would otherwise pass.
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the serde_json values are built in place; xtask is a host tool"
)]
pub fn differences(base: &[Value], fresh: &[Value], tolerance: f64, complete: bool) -> Differences {
    let record = |docs: &[Value], platform: &str, level: &str, entry: &str| -> Option<Value> {
        docs.iter()
            .find(|d| field(d, "platform").as_str() == Some(platform))
            .and_then(|d| d.get("levels")?.get(level)?.get("entries")?.get(entry))
            .cloned()
    };
    let mut d = Differences::default();
    if complete {
        for doc in base {
            let platform = field(doc, "platform").as_str().unwrap_or_default();
            for (level, l) in field(doc, "levels").as_object().into_iter().flatten() {
                for entry in field(l, "entries")
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|e| e.0)
                {
                    if record(fresh, platform, level, entry).is_none() {
                        d.drift.push(format!(
                            "{platform} {level} {entry}: in the committed results, missing in this complete run"
                        ));
                    }
                }
            }
        }
    }
    let out = &mut d.drift;
    for doc in fresh {
        let platform = field(doc, "platform").as_str().unwrap_or_default();
        for (level, l) in field(doc, "levels").as_object().into_iter().flatten() {
            for (entry, r) in field(l, "entries").as_object().into_iter().flatten() {
                let name = format!("{platform} {level} {entry}");
                let Some(b) = record(base, platform, level, entry) else {
                    out.push(format!("{name}: not in the committed results"));
                    continue;
                };
                match (b.get("reference_model"), r.get("reference_model")) {
                    (None, None) => continue,
                    (Some(_), None) => {
                        out.push(format!(
                            "{name}: simulated in the committed results, now {}",
                            field(r, "note")
                        ));
                        continue;
                    }
                    (None, Some(_)) => {
                        out.push(format!(
                            "{name}: not simulated in the committed results ({}), now simulated",
                            field(&b, "note")
                        ));
                        continue;
                    }
                    (Some(_), Some(_)) => {}
                }
                let mut drift = Vec::new();
                for (m, side) in COMPARED {
                    let get = |v: &Value| v.get(m)?.get(side)?.get("cycles_per_sample")?.as_f64();
                    let (Some(x), Some(y)) = (get(&b), get(r)) else {
                        drift.push(format!("{m} {side}: missing"));
                        continue;
                    };
                    if relative(x, y) > tolerance {
                        drift.push(format!(
                            "{} {side} {x:.4} -> {y:.4} ({:+.2} %)",
                            field(&b, m).get("cpu").and_then(Value::as_str).unwrap_or(m),
                            (y / x - 1.0) * 100.0
                        ));
                    }
                }
                drift.extend(snr_difference(&b, r));
                if !drift.is_empty() {
                    out.push(format!("{name}: {}", drift.join(", ")));
                }
                let mut cost = Vec::new();
                for (m, c) in field(r, "cost").as_object().into_iter().flatten() {
                    for side in ["ours", "comparison"] {
                        let get = |v: &Value| v.get(side)?.as_f64();
                        if let (Some(x), Some(y)) = (get(field(field(&b, "cost"), m)), get(c))
                            && relative(x, y) > tolerance
                        {
                            cost.push(format!(
                                "{} {side} {x:.4} -> {y:.4} ({:+.2} %)",
                                c.get("cpu").and_then(Value::as_str).unwrap_or(m),
                                (y / x - 1.0) * 100.0
                            ));
                        }
                    }
                }
                if !cost.is_empty() {
                    d.cost.push(format!("{name}: cost {}", cost.join(", ")));
                }
            }
        }
    }
    d
}

/// The reproduction check of the corrected `llvm-mca`: `costas` at `neon`, ours, on the
/// reference and the counter-model, in two decimals.
pub const REPRODUCTION: (&str, &str, &str, [f64; 2]) =
    ("aarch64", "neon", "costas", [86.13, 54.10]);

/// Checks the reproduction record in the results of `dir`.
///
/// # Errors
/// The record is missing or its cycles differ from [`REPRODUCTION`].
pub fn check_reproduction(dir: &Path) -> anyhow::Result<()> {
    let (platform, level, entry, want) = REPRODUCTION;
    let docs: Vec<Value> = documents(dir)?.into_iter().map(|(_, d)| d).collect();
    let r = docs
        .iter()
        .find(|d| field(d, "platform").as_str() == Some(platform))
        .and_then(|d| d.get("levels")?.get(level)?.get("entries")?.get(entry))
        .ok_or_else(|| anyhow!("{} has no record `{entry}` at `{level}`", dir.display()))?;
    let got: Vec<String> = ["reference_model", "counter_model"]
        .iter()
        .map(|m| {
            r.get(*m)
                .and_then(|v| v.get("ours")?.get("cycles_per_sample")?.as_f64())
                .map_or_else(|| "-".to_string(), |x| format!("{x:.2}"))
        })
        .collect();
    let want: Vec<String> = want.iter().map(|x| format!("{x:.2}")).collect();
    if got != want {
        bail!(
            "the reproduction check failed: `{entry}` at `{level}` gives {} cycles per sample, the corrected llvm-mca gives {}",
            got.join(" / "),
            want.join(" / ")
        );
    }
    println!(
        "reproduction check: `{entry}` at `{level}` {}",
        got.join(" / ")
    );
    Ok(())
}

/// `cargo xtask results <merge --into DIR SRC... | compare BASE FRESH [--tolerance T]
/// [--complete] | repro DIR>`.
///
/// # Errors
/// Wrong arguments, or a file that cannot be read, parsed or written.
pub fn run(args: &[&str]) -> anyhow::Result<bool> {
    const USAGE: &str = "usage: cargo xtask results <merge --into DIR SRC... | compare BASE FRESH [--tolerance T] [--complete] | repro DIR>";
    match args {
        ["merge", "--into", into, sources @ ..] if !sources.is_empty() => {
            let sources: Vec<PathBuf> = sources.iter().map(PathBuf::from).collect();
            merge_dirs(Path::new(into), &sources)?;
            Ok(true)
        }
        ["compare", base, fresh, rest @ ..] => {
            let (mut tolerance, mut complete, mut rest) = (0.01, false, rest);
            loop {
                rest = match rest {
                    [] => break,
                    ["--complete", r @ ..] => {
                        complete = true;
                        r
                    }
                    ["--tolerance", t, r @ ..] => {
                        tolerance = t
                            .parse::<f64>()
                            .ok()
                            .filter(|t| *t >= 0.0)
                            .ok_or_else(|| anyhow!("`--tolerance` takes a number >= 0"))?;
                        r
                    }
                    _ => bail!("{USAGE}"),
                };
            }
            let load = |d: &str| -> anyhow::Result<Vec<Value>> {
                Ok(documents(Path::new(d))?
                    .into_iter()
                    .map(|(_, v)| v)
                    .collect())
            };
            let d = differences(&load(base)?, &load(fresh)?, tolerance, complete);
            for line in &d.cost {
                println!("info: {line}");
            }
            for line in &d.drift {
                println!("{line}");
            }
            println!(
                "results compare: {} records of {fresh} differ from {base} by more than {:.2} % on a model, lose more than {SNR_DROP_DB:.0} dB of the SNR of ours or its record, or are new or missing{}; {} differ in the cost (for information)",
                d.drift.len(),
                tolerance * 100.0,
                if complete { " (a complete run)" } else { "" },
                d.cost.len()
            );
            Ok(d.drift.is_empty())
        }
        ["repro", dir] => {
            require_corrected_llvm_mca_printed(true)?;
            check_reproduction(Path::new(dir))?;
            Ok(true)
        }
        _ => bail!("{USAGE}"),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::float_cmp)]
mod tests {
    use super::*;

    /// The probes of the move elimination on `znver3`, 1000 iterations: the build with
    /// both patches gives 3.011 (`movaps`) and 3.008 (`movq`), the build with the first patch
    /// only and the release 0.513 and 1.010.
    #[test]
    fn the_move_probes_tell_the_build_with_the_second_patch() {
        let moves: Vec<&Probe> = PROBES.iter().filter(|p| p.check == "move-elim").collect();
        assert_eq!(moves.len(), 2);
        for (p, fixed, without) in [(moves[0], 3.011, 0.513), (moves[1], 3.008, 1.010)] {
            assert_eq!((p.cpu, p.patch), ("znver3", MOVE_ELIM_PATCH));
            assert!(probe_passes(p, Some(fixed)), "{}", p.asm);
            assert!(!probe_passes(p, Some(without)), "{}", p.asm);
            assert!(!probe_passes(p, None), "{}", p.asm);
        }
        assert_eq!(moves[0].asm, VECTOR_MOVE_PROBE);
        assert_eq!(moves[1].asm, GPR_MOVE_PROBE);
        // The corrections of the scheduling models stay with the first patch.
        assert!(
            PROBES
                .iter()
                .filter(|p| !matches!(
                    p.check,
                    "move-elim"
                        | "partial-writes"
                        | "memory-chain"
                        | "straight-once"
                        | "straight-entered"
                ))
                .all(|p| p.patch == SCHED_PATCH)
        );
    }

    #[test]
    fn a_build_without_the_second_patch_is_refused_by_name() {
        let moves: Vec<&Probe> = PROBES.iter().filter(|p| p.check == "move-elim").collect();
        let missing: Vec<String> = moves
            .iter()
            .zip([0.513, 1.010])
            .map(|(p, got)| missing_correction(p, Some(got)))
            .collect();
        assert!(missing[0].starts_with(
            "move-elim (assets/llvm-mca-23.1.1-move-elim.patch) on `znver3`: 0.513 cycles per iteration"
        ));
        let patches = missing_patches(moves.iter().copied());
        assert_eq!(patches, [MOVE_ELIM_PATCH]);
        let e = lacks_corrections(Path::new("/opt/llvm-mca"), &missing, &patches);
        assert!(
            e.starts_with(
                "/opt/llvm-mca lacks corrections of llvm-mca (assets/llvm-mca-23.1.1-move-elim.patch):"
            ),
            "{e}"
        );
        assert!(e.contains("1.010 cycles per iteration"), "{e}");
        // A simulation that does not end fails its probe and says so.
        let partial: Vec<&Probe> = PROBES
            .iter()
            .filter(|p| p.check == "partial-writes")
            .collect();
        assert_eq!(partial.len(), 2);
        for p in &partial {
            assert_eq!((p.cpu, p.patch), ("znver3", MOVE_ELIM_PATCH));
            assert!(probe_passes(p, Some(1.0)));
            assert!(!probe_passes(p, None));
        }
        assert!(
            missing_correction(partial[0], None).starts_with(
                "partial-writes (assets/llvm-mca-23.1.1-move-elim.patch) on `znver3`: no result (no end within 120 s, or llvm-mca failed),"
            ),
            "{}",
            missing_correction(partial[0], None)
        );
        // A release build fails the probes of every patch; each patch is named once.
        assert_eq!(
            missing_patches(PROBES.iter()),
            [SCHED_PATCH, MOVE_ELIM_PATCH, MEMDEP_PATCH]
        );
    }

    /// The probes of the store-to-load dependencies (R001), 1000 iterations: the build with the
    /// three patches gives 11.004 (`znver3`), 11.015 (`alderlake`) and 9.004 (`cortex-a72`) for
    /// the chains and 1.014 / 1.026 for the in-place loop (CI run 49408879806). The chains pass
    /// only with their latency, not with the cycles of a loop whose load does not wait (a build
    /// without the third patch rejects the option: no result), nor with the latency of the store
    /// on the chain (`-noalias=false` on `alderlake`); the in-place loop fails if its loads wait
    /// for its stores.
    #[test]
    fn the_memory_probes_tell_the_build_and_the_method() {
        let memory: Vec<&Probe> = PROBES
            .iter()
            .filter(|p| p.check == "memory-chain")
            .collect();
        assert_eq!(memory.len(), 7);
        assert!(memory.iter().all(|p| p.patch == MEMDEP_PATCH));
        assert!(memory.iter().all(|p| p.shape == Shape::Loop));
        for (p, fixed) in memory.iter().zip([11.004, 11.015, 9.004]) {
            assert!(probe_passes(p, Some(fixed)), "{}", p.asm);
            assert!(!probe_passes(p, Some(1.01)), "{}", p.asm);
            assert!(!probe_passes(p, None), "{}", p.asm);
            // The method finds the pair of each chain.
            let lines: Vec<String> = p.asm.lines().map(ToString::to_string).collect();
            assert_eq!(
                crate::memdep::store_to_load(&lines, p.cpu.starts_with("cortex-"), p.shape),
                [(2, 0)]
            );
        }
        // With `-noalias=false` the chain on `alderlake` takes the latency of the store too.
        assert!(!probe_passes(memory[1], Some(23.003)));
        for p in memory.iter().filter(|p| p.asm == SPILL_PROBE) {
            // CI run 49432473606: 2.012 on `znver3`, 1.532 on `alderlake`.
            assert!(probe_passes(p, Some(2.012)) && probe_passes(p, Some(1.532)));
            assert!(!probe_passes(p, Some(18.0)));
            let lines: Vec<String> = p.asm.lines().map(ToString::to_string).collect();
            assert_eq!(
                crate::memdep::store_to_load(&lines, false, p.shape),
                [(0, 1)]
            );
        }
        for p in memory.iter().filter(|p| p.asm == IN_PLACE_PROBE) {
            assert!(probe_passes(p, Some(1.026)));
            assert!(!probe_passes(p, Some(2.0)));
            assert!(!probe_passes(p, Some(12.003)));
            let lines: Vec<String> = p.asm.lines().map(ToString::to_string).collect();
            assert_eq!(crate::memdep::store_to_load(&lines, false, p.shape), []);
        }
        let e = lacks_corrections(
            Path::new("/opt/llvm-mca"),
            &[missing_correction(memory[0], None)],
            &missing_patches([memory[0]]),
        );
        assert!(
            e.starts_with(
                "/opt/llvm-mca lacks corrections of llvm-mca (assets/llvm-mca-23.1.1-memdep.patch):"
            ),
            "{e}"
        );
    }

    /// The probes of the code outside every loop: the memory chains simulated as a straight block keep no pair across their repetitions and take about
    /// one cycle (1.014 / 0.692 / 1.012 on `znver3` / `alderlake` / `cortex-a72`, CI run
    /// 49634210426); paired as a loop they take the latency of the chain and fail. The same
    /// text as a loop keeps its pair (the memory-chain probes).
    #[test]
    fn the_straight_probes_have_no_pair_across_the_repetitions() {
        let straight: Vec<&Probe> = PROBES
            .iter()
            .filter(|p| p.check == "straight-once")
            .collect();
        assert_eq!(straight.len(), 3);
        for (p, cycles) in straight.iter().zip([1.014, 0.692, 1.012]) {
            assert_eq!(p.shape, Shape::Straight);
            assert_eq!(ONCE_PER_CALL, Shape::Straight);
            assert!(probe_passes(p, Some(cycles)), "{}", p.asm);
            assert!(!probe_passes(p, Some(9.004)), "{}", p.asm);
            assert!(!probe_passes(p, Some(11.004)), "{}", p.asm);
            assert!(!probe_passes(p, None), "{}", p.asm);
            let aarch64 = p.cpu.starts_with("cortex-");
            let lines: Vec<String> = p.asm.lines().map(ToString::to_string).collect();
            assert_eq!(crate::memdep::store_to_load(&lines, aarch64, p.shape), []);
            assert_eq!(
                crate::memdep::store_to_load(&lines, aarch64, Shape::Loop),
                [(2, 0)]
            );
            // The loop probe of the same chain on the same model is there and kept.
            assert!(PROBES.iter().any(|q| q.check == "memory-chain"
                && q.cpu == p.cpu
                && q.asm == p.asm
                && q.shape == Shape::Loop));
        }
    }

    /// The probes of code outside every loop that a caller's loop enters once per sample
    /// the counts of `pwr_update_state` give the shape of a loop,
    /// and the memory chain keeps its latency, as the loop probes of the same text; simulated
    /// as once per call it takes about one cycle and fails them.
    #[test]
    fn the_probes_entered_per_sample_keep_the_pair_across_the_calls() {
        let entered: Vec<&Probe> = PROBES
            .iter()
            .filter(|p| p.check == "straight-entered")
            .collect();
        assert_eq!(entered.len(), 3);
        assert_eq!(ONCE_PER_SAMPLE, Shape::Loop);
        for p in entered {
            let aarch64 = p.cpu.starts_with("cortex-");
            let chain = if aarch64 { 9.004 } else { 11.004 };
            assert!(probe_passes(p, Some(chain)), "{}", p.asm);
            assert!(!probe_passes(p, Some(1.014)), "{}", p.asm);
            assert!(!probe_passes(p, Some(0.692)), "{}", p.asm);
            assert!(!probe_passes(p, None), "{}", p.asm);
            let lines: Vec<String> = p.asm.lines().map(ToString::to_string).collect();
            assert_eq!(
                crate::memdep::store_to_load(&lines, aarch64, p.shape),
                [(2, 0)]
            );
            // The probe of the same text once per call is there and kept.
            assert!(PROBES.iter().any(|q| q.check == "straight-once"
                && q.cpu == p.cpu
                && q.asm == p.asm
                && q.shape == Shape::Straight));
        }
    }

    fn simulated(ours: f64, other: f64) -> Value {
        let m = |cpu: &str| {
            json!({
                "ours": { "cpu": cpu, "cycles_per_sample": ours, "efficiency": 0.5, "coverage": 1.0, "blocks": 3 },
                "other": { "cpu": cpu, "cycles_per_sample": other, "efficiency": 0.4, "coverage": 0.99 },
                "ratio": ours / other,
            })
        };
        json!({
            "compared_with": "a library",
            "comparison_kind": "library",
            "samples": 4096,
            "cycle_mode": "whole-loop",
            "snr_db": { "ours": 999.0, "comparison": 82.64 },
            "reference_model": m("skylake"),
            "counter_model": m("znver2"),
            "counter_vs_reference": 1.0,
            "other_cycle_mode": {},
            "block_counts": "Intel SDE -dcfg",
            "binary": "all",
        })
    }

    fn branches() -> Value {
        json!({
            "ours": { "branches_per_sample": 0.5, "mispredictions_per_sample": 0.25 },
            "other": { "branches_per_sample": 0.75, "mispredictions_per_sample": 0.0 },
            "cost": {
                "reference_model": { "cpu": "skylake", "penalty": 20.0,
                    "ours": { "cycles_per_sample": 1.0, "cost_per_sample": 6.0 },
                    "other": { "cycles_per_sample": 2.0, "cost_per_sample": 2.0 } },
            },
        })
    }

    fn measured(entries: &[(&str, f64)]) -> Map<String, Value> {
        let mut cycles = Map::new();
        let mut b = Map::new();
        for (name, ours) in entries {
            cycles.insert((*name).to_string(), simulated(*ours, 2.0));
            b.insert((*name).to_string(), branches());
        }
        cycles.insert(
            "not_here".into(),
            json!({ "note": "not simulated: not measured at the level sse2", "block_counts": "Intel SDE -dcfg", "binary": "all" }),
        );
        levels_of(&json!({ "sse2": cycles }), Some(&json!({ "sse2": b }))).unwrap()
    }

    /// The reason of a rejected unit reads without the address and the line number, with or
    /// without an `error: ` of the assembler; a text without an address stays whole.
    #[test]
    fn a_rejection_reads_without_its_address() {
        assert_eq!(
            rejection_reason(
                "0xa9400: llvm-mca rejected the block: <stdin>:4:1: error: invalid instruction mnemonic 'rex'"
            ),
            "invalid instruction mnemonic 'rex'"
        );
        assert_eq!(
            rejection_reason("0x1f: no summary in the output of llvm-mca"),
            "no summary in the output of llvm-mca"
        );
        assert_eq!(rejection_reason("0x: odd"), "0x: odd");
        assert_eq!(rejection_reason("0xzz: odd"), "0xzz: odd");
        assert_eq!(rejection_reason("note: odd"), "note: odd");
    }

    /// The units that `llvm-mca` rejected are named in the record of the side;
    /// a side without one keeps the three figures alone.
    #[test]
    fn a_record_names_the_extrapolated_units() {
        let mut c = simulated(1.0, 2.0);
        c["reference_model"]["other"]["rejected_blocks"] = json!([
            "0xa9400: llvm-mca rejected the block: <stdin>:4:1: error: instruction requires: mops (`cpyfp [x0]!, [x1]!, x2!`)",
            "0xa9500: llvm-mca rejected the block: <stdin>:2:1: error: instruction requires: mops (`cpyfp [x0]!, [x1]!, x2!`)",
            "0xb0000: no summary in the output of llvm-mca",
            "0xc0000: no summary in the output of llvm-mca",
        ]);
        c["reference_model"]["other"]["rejected_share"] = json!(0.0125);
        c["reference_model"]["ours"]["rejected_blocks"] = json!([]);
        let r = record(&c, None);
        assert_eq!(
            r["reference_model"]["comparison"]["extrapolated"],
            json!({
                "units": 4,
                "share": 0.0125,
                "reasons": ["instruction requires: mops (`cpyfp [x0]!, [x1]!, x2!`)", "no summary in the output of llvm-mca"],
            })
        );
        assert!(r["reference_model"]["ours"].get("extrapolated").is_none());
        assert!(
            r["counter_model"]["comparison"]
                .get("extrapolated")
                .is_none()
        );
    }

    #[test]
    fn a_record_has_both_models_the_branches_and_the_cost() {
        let r = record(&simulated(1.0, 2.0), Some(&branches()));
        assert_eq!(r["reference_model"]["cpu"], "skylake");
        assert_eq!(r["reference_model"]["ours"]["cycles_per_sample"], 1.0);
        assert_eq!(r["counter_model"]["comparison"]["cycles_per_sample"], 2.0);
        assert_eq!(r["counter_model"]["ratio"], 0.5);
        assert_eq!(r["branches"]["ours"]["mispredictions_per_sample"], 0.25);
        assert_eq!(r["cost"]["reference_model"]["penalty"], 20.0);
        assert_eq!(r["cost"]["reference_model"]["ours"], 6.0);
        assert!(r["reference_model"]["ours"].get("blocks").is_none());
        assert_eq!(r["snr_db"], json!({ "ours": 999.0, "comparison": 82.64 }));
        assert_eq!(r["comparison_kind"], "library");
        assert!(r.get("judged_against").is_none());
        let mut rt = simulated(1.0, 2.0);
        rt["compared_with"] = json!("ours at avx2");
        rt["comparison_kind"] = json!("own_build");
        rt["judged_against"] =
            json!({ "compared_with": "a library", "comparison_kind": "library" });
        let r = record(&rt, None);
        assert_eq!(r["comparison_kind"], "own_build");
        assert_eq!(r["judged_against"]["comparison_kind"], "library");
        assert_eq!(
            record(&json!({ "note": "not simulated: x" }), None),
            json!({ "note": "not simulated: x" })
        );
        let r = record(
            &simulated(1.0, 2.0),
            Some(&json!({ "note": "not counted: y" })),
        );
        assert_eq!(r["branches"]["note"], "not counted: y");
        assert!(r.get("cost").is_none());
    }

    #[test]
    fn merge_changes_only_the_given_entries() {
        let tools =
            json!({ "llvm-mca": "LLVM version 23.1.1, with the corrections of its three patches" });
        let (doc, r, a) = merge(
            None,
            "x86_64",
            &tools,
            &method(),
            &measured(&[("a", 1.0), ("b", 1.5)]),
            false,
        )
        .unwrap();
        assert_eq!((r, a), (0, 3));
        let before = doc.clone();
        let (doc, r, a) = merge(
            Some(doc),
            "x86_64",
            &tools,
            &method(),
            &measured(&[("b", 1.25), ("c", 0.5)]),
            false,
        )
        .unwrap();
        assert_eq!((r, a), (2, 1));
        let e = &doc["levels"]["sse2"]["entries"];
        assert_eq!(e["a"], before["levels"]["sse2"]["entries"]["a"]);
        assert_eq!(e["b"]["reference_model"]["ours"]["cycles_per_sample"], 1.25);
        assert_eq!(e["c"]["counter_model"]["ours"]["cycles_per_sample"], 0.5);
        assert_eq!(
            e["not_here"]["note"],
            "not simulated: not measured at the level sse2"
        );
        assert_eq!(doc["levels"]["sse2"]["reference_model"], "skylake");
        assert_eq!(doc["levels"]["sse2"]["counter_model"], "znver2");
        // Idempotent.
        let (again, _, _) = merge(
            Some(doc.clone()),
            "x86_64",
            &tools,
            &method(),
            &measured(&[("b", 1.25), ("c", 0.5)]),
            false,
        )
        .unwrap();
        assert_eq!(again, doc);
        // A full run drops what it did not measure.
        let (full, _, _) = merge(
            Some(doc),
            "x86_64",
            &tools,
            &method(),
            &measured(&[("c", 0.5)]),
            true,
        )
        .unwrap();
        assert!(full["levels"]["sse2"]["entries"].get("a").is_none());
    }

    #[test]
    fn merge_refuses_other_tools_and_another_header() {
        let tools = json!({ "llvm-mca": "23.1.1" });
        let (doc, _, _) = merge(
            None,
            "x86_64",
            &tools,
            &method(),
            &measured(&[("a", 1.0)]),
            false,
        )
        .unwrap();
        let other = json!({ "llvm-mca": "24.0.0" });
        let err = merge(
            Some(doc.clone()),
            "x86_64",
            &other,
            &method(),
            &measured(&[("a", 1.0)]),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("other tools"), "{err}");
        assert!(
            merge(
                Some(doc.clone()),
                "x86_64",
                &other,
                &method(),
                &measured(&[("a", 1.0)]),
                true
            )
            .is_ok()
        );
        let mut changed = measured(&[("a", 1.0)]);
        changed["sse2"]["block_counts"] = json!("callgrind");
        let err = merge(
            Some(doc.clone()),
            "x86_64",
            &tools,
            &method(),
            &changed,
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("block_counts"), "{err}");
        // Records of another method (another address space) are not mixed into one file.
        let mut randomized = method();
        randomized["address_space"] = json!("randomized");
        let err = merge(
            Some(doc),
            "x86_64",
            &tools,
            &randomized,
            &measured(&[("a", 1.0)]),
            false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("another method"), "{err}");
    }

    #[test]
    fn a_merge_through_the_file_keeps_the_other_records_bit_for_bit() {
        // Without serde_json's `float_roundtrip` this value comes back one ULP off.
        let x = 0.992_041_588_177_742_7_f64;
        let root = tempfile::tempdir().unwrap();
        let tools = json!({ "llvm-mca": "23.1.1" });
        let out = dir(root.path());
        write(&out, "x86_64", &tools, &measured(&[("a", x)]), false).unwrap();
        let before = std::fs::read_to_string(out.join("x86_64.json")).unwrap();
        write(&out, "x86_64", &tools, &measured(&[("b", 1.0)]), false).unwrap();
        let doc: Value = serde_json::from_str(
            &std::fs::read_to_string(dir(root.path()).join("x86_64.json")).unwrap(),
        )
        .unwrap();
        let a = &doc["levels"]["sse2"]["entries"]["a"]["reference_model"]["ours"];
        assert_eq!(
            a["cycles_per_sample"].as_f64().unwrap().to_bits(),
            x.to_bits()
        );
        let old: Value = serde_json::from_str(&before).unwrap();
        assert_eq!(
            old["levels"]["sse2"]["entries"]["a"],
            doc["levels"]["sse2"]["entries"]["a"]
        );
    }

    #[test]
    fn records_from_a_small_binary_are_refused() {
        let doc = |binary: &str| {
            let mut e = simulated(1.0, 2.0);
            e["binary"] = json!(binary);
            json!({ "avx2": { "fir": e } })
        };
        assert!(levels_of(&doc("all"), None).is_ok());
        let mut unstated = doc("all");
        unstated["avx2"]["fir"]["binary"].take();
        for refused in [doc("fir"), unstated] {
            let e = levels_of(&refused, None).unwrap_err().to_string();
            assert!(e.contains("avx2 fir") && e.contains("--all-kernels"), "{e}");
        }
    }

    #[test]
    fn a_level_that_failed_as_a_whole_is_left_out() {
        let l = levels_of(
            &json!({ "sse2": { "error": "no SDE" }, "avx2": { "k": simulated(1.0, 1.0) } }),
            None,
        )
        .unwrap();
        assert!(l.get("sse2").is_none());
        assert_eq!(
            l["avx2"]["branches"],
            "valgrind cachegrind --branch-sim=yes on the x86-64 build of the level"
        );
        assert!(l["avx2"]["entries"]["k"].get("branches").is_none());
    }

    /// A results document of `x86_64` with the given records of `sse2`.
    fn doc_of(entries: &[(&str, f64)]) -> Value {
        let (doc, _, _) = merge(
            None,
            "x86_64",
            &json!({ "llvm-mca": "23.1.1" }),
            &method(),
            &measured(entries),
            true,
        )
        .unwrap();
        doc
    }

    #[test]
    fn differences_name_the_drift_above_the_tolerance_and_new_or_lost_records() {
        let base = doc_of(&[("a", 1.0), ("b", 1.0), ("c", 1.0)]);
        // Within 1 %, 2 % slower on both models, a new record.
        let fresh = doc_of(&[("a", 1.009), ("b", 1.02), ("n", 1.0)]);
        let d = differences(
            std::slice::from_ref(&base),
            std::slice::from_ref(&fresh),
            0.01,
            false,
        )
        .drift;
        assert_eq!(d.len(), 2, "{d:?}");
        assert!(
            d[0].starts_with("x86_64 sse2 b: skylake ours 1.0000 -> 1.0200 (+2.00 %)"),
            "{d:?}"
        );
        assert!(d[1].contains("x86_64 sse2 n: not in the committed results"));
        // A record that is no longer simulated; `c` is not in the selection and not compared.
        let mut lost = doc_of(&[("a", 1.0)]);
        lost["levels"]["sse2"]["entries"]["a"] = json!({ "note": "not simulated: the run failed" });
        let d = differences(std::slice::from_ref(&base), &[lost], 0.01, false).drift;
        assert_eq!(d.len(), 1);
        assert!(
            d[0].contains("now \"not simulated: the run failed\""),
            "{d:?}"
        );
        assert_eq!(
            differences(
                std::slice::from_ref(&base),
                std::slice::from_ref(&base),
                0.0,
                true
            ),
            Differences::default()
        );
        // A complete run names the committed records it lacks (`c`, a lost partition).
        let d = differences(std::slice::from_ref(&base), &[fresh], 0.01, true).drift;
        assert_eq!(d.len(), 3, "{d:?}");
        assert!(
            d[0].contains("x86_64 sse2 c: in the committed results, missing"),
            "{d:?}"
        );
        // So does it for a platform that is missing as a whole.
        let d = differences(std::slice::from_ref(&base), &[], 0.01, true).drift;
        assert_eq!(d.len(), 4, "{d:?}");
    }

    #[test]
    fn differences_name_a_drop_of_the_snr_of_ours_by_more_than_one_db() {
        // `doc_of` with the SNR of ours of each record.
        let with_snr = |snr: &[(&str, f64)]| {
            let mut doc = doc_of(&snr.iter().map(|(e, _)| (*e, 1.0)).collect::<Vec<_>>());
            for (e, db) in snr {
                doc["levels"]["sse2"]["entries"][*e]["snr_db"]["ours"] = json!(db);
            }
            doc
        };
        let base = with_snr(&[
            ("a", 120.0),
            ("b", 120.0),
            ("c", 120.0),
            ("d", 999.0),
            ("e", 120.0),
        ]);
        // `a` 1.01 dB lower, `b` exactly 1 dB lower, `c` raised, `d` exact before and 60 dB now
        // (a drop from 999), `e` exact now (a raise).
        let mut fresh = with_snr(&[
            ("a", 118.99),
            ("b", 119.0),
            ("c", 130.0),
            ("d", 60.0),
            ("e", 999.0),
        ]);
        let d = differences(
            std::slice::from_ref(&base),
            std::slice::from_ref(&fresh),
            0.01,
            true,
        );
        assert_eq!(
            d.drift,
            [
                "x86_64 sse2 a: snr_db ours 120.00 -> 118.99 dB (-1.01 dB)",
                "x86_64 sse2 d: snr_db ours 999.00 -> 60.00 dB (-939.00 dB)"
            ],
            "{d:?}"
        );
        // A record that lost the SNR the committed one holds is named, the exact one too.
        for e in ["b", "e"] {
            fresh["levels"]["sse2"]["entries"][e]
                .as_object_mut()
                .unwrap()
                .remove("snr_db");
        }
        let d = differences(
            std::slice::from_ref(&base),
            std::slice::from_ref(&fresh),
            0.01,
            true,
        );
        assert_eq!(
            d.drift,
            [
                "x86_64 sse2 a: snr_db ours 120.00 -> 118.99 dB (-1.01 dB)",
                "x86_64 sse2 b: snr_db ours: missing",
                "x86_64 sse2 d: snr_db ours 999.00 -> 60.00 dB (-939.00 dB)",
                "x86_64 sse2 e: snr_db ours: missing"
            ],
            "{d:?}"
        );
        // A drop is listed with the drift in cycles of the same record.
        let mut slower = with_snr(&[("a", 100.0)]);
        slower["levels"]["sse2"]["entries"]["a"]["reference_model"]["ours"]["cycles_per_sample"] =
            json!(1.02);
        let d = differences(std::slice::from_ref(&base), &[slower], 0.01, false).drift;
        assert_eq!(d.len(), 1, "{d:?}");
        assert!(d[0].starts_with("x86_64 sse2 a: skylake ours"), "{d:?}");
        assert!(
            d[0].ends_with("snr_db ours 120.00 -> 100.00 dB (-20.00 dB)"),
            "{d:?}"
        );
    }

    #[test]
    fn partitions_merge_into_one_file_per_platform() {
        let root = tempfile::tempdir().unwrap();
        let (p1, p2, into) = (
            root.path().join("p1"),
            root.path().join("p2"),
            root.path().join("all"),
        );
        let tools = json!({ "llvm-mca": "23.1.1" });
        write(&p1, "x86_64", &tools, &measured(&[("a", 1.0)]), false).unwrap();
        write(&p2, "x86_64", &tools, &measured(&[("b", 2.0)]), false).unwrap();
        merge_dirs(&into, &[p1.clone(), p2]).unwrap();
        let doc: Value =
            serde_json::from_str(&std::fs::read_to_string(into.join("x86_64.json")).unwrap())
                .unwrap();
        let e = &doc["levels"]["sse2"]["entries"];
        assert!(e.get("a").is_some() && e.get("b").is_some());
        // A partition with other tools is refused.
        let p3 = root.path().join("p3");
        write(
            &p3,
            "x86_64",
            &json!({ "llvm-mca": "22" }),
            &measured(&[("c", 1.0)]),
            false,
        )
        .unwrap();
        assert!(merge_dirs(&into, &[p3]).is_err());
        assert!(run(&["merge", "--into", "x"]).is_err());
        // Nothing to merge (every partition failed): an error, not an empty result.
        let empty = root.path().join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let err = merge_dirs(&root.path().join("none"), &[empty]).unwrap_err();
        assert!(err.to_string().contains("no source"), "{err}");
        assert!(merge_dirs(&into, &[root.path().join("missing")]).is_err());
    }

    #[test]
    fn the_reproduction_check_reads_costas_at_neon() {
        let root = tempfile::tempdir().unwrap();
        let write_costas = |ours_ref: f64, ours_counter: f64| {
            let m = |o: f64| json!({ "cpu": "x", "ours": { "cycles_per_sample": o }, "comparison": { "cycles_per_sample": 1.0 }, "ratio": o });
            let doc = json!({ "platform": "aarch64", "levels": { "neon": { "entries": {
                "costas": { "reference_model": m(ours_ref), "counter_model": m(ours_counter) } } } } });
            std::fs::write(root.path().join("aarch64.json"), doc.to_string()).unwrap();
        };
        write_costas(86.130_259, 54.104_008);
        check_reproduction(root.path()).unwrap();
        // An older value no longer reproduces.
        write_costas(86.131_242, 54.094_621);
        let err = check_reproduction(root.path()).unwrap_err();
        assert!(err.to_string().contains("86.13 / 54.09"), "{err}");
    }
}
