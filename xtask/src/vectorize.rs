//! `cargo xtask vectorize`: the vectorisation report of the scalar kernels (O6b, D3402).
//!
//! The scalar code of every kernel is one portable implementation that a compiler should
//! vectorise where the kernel is not a recursion (docs/milestones/O6b-portable-scalar.md). This
//! command asks LLVM: it compiles `sdrk-core` and the instantiations of its generic scalar
//! kernels (`benches/vecprobe`) for the levels `avx2`, `neon` and `simd128` (the target and the
//! flags of the level's measurement build, [`crate::bench::PLANS`]) with the optimisation remarks
//! of the loop vectorizer and the SLP vectorizer, written as YAML (`-Z remark-dir`, which needs
//! `RUSTC_BOOTSTRAP=1`; the flags change no code), and with the LLVM IR of both crates
//! (`--emit=llvm-ir`), whose calls give the functions a kernel reaches.
//!
//! A kernel is a scalar implementation: a method of `Scalar` for one sample type (`fir C32`),
//! keyed by the method and the type. Its loops are the loops of every function of `sdrk-core`
//! (or of the probe) that its method reaches through calls in the IR; functions of `core`,
//! `alloc` and `std` are not its code. Per loop the report gives whether it was vectorised, the
//! vectorization factor and the interleave count, or the reasons LLVM gives why not; per kernel
//! also the number of SLP-vectorised trees. The status of a kernel: `vectorised` (at least one
//! loop that carries work, that is outside the copy of the filter history,
//! [`HOUSEKEEPING`]), `slp` (no such loop, but SLP trees), `scalar` (neither). Which loop is the
//! hot one the report cannot tell in general; two rules keep a scalar hot loop from passing
//! silently (D3413): an `slp` status passes only with an `slp` entry that states why the SLP
//! trees carry the work at the level (the gain of the vectorisation, cycles with the vectorizers
//! off / on of the levels `avx2-novec` and `neon-novec`, at least 1.05 on the reference model),
//! and a loop left scalar because LLVM may not reorder its floating-point operations (an `f32`
//! sum in order, [`ORDERED_SUM`]) needs an `open` entry naming its open item even when another
//! loop of the kernel vectorises.
//!
//! `benches/vectorize.json` states per kernel what is expected: `vectorise`, or `recursion` (the
//! kernel is a recursion over its samples, "not vectorisable: recursion"; judged by its speed on
//! the microcontroller proxy `scalar-a72` only). `--check` fails when a kernel that is expected to
//! vectorise is `scalar`, is `slp` without an `slp` entry, or has a loop of an ordered `f32` sum at
//! a level without an `open` entry naming its open item, when an `open` or `slp` entry is stale,
//! when a kernel of the build has no expectation, or when an expectation names no kernel of the
//! build. The report is written to `target/vectorize/report.json`; `--write` also writes it to
//! `benches/results/vectorize.json` (the committed record).
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, anyhow, bail};
use serde_json::{Value, json};

use crate::bench::PLANS;

const USAGE: &str =
    "usage: cargo xtask vectorize [--level avx2|neon|simd128]... [--check] [--write] [--json]";

/// The levels of the report.
pub const LEVELS: [&str; 3] = ["avx2", "neon", "simd128"];

/// The file of the expectations.
pub const EXPECTATIONS: &str = "benches/vectorize.json";

/// The committed report (`--write`).
pub const RECORD: &str = "benches/results/vectorize.json";

/// The command line.
#[allow(
    clippy::struct_excessive_bools,
    reason = "one field per command-line flag"
)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// `--level` (repeatable); empty: every level of [`LEVELS`].
    pub levels: Vec<String>,
    /// `--check`: judge the report against [`EXPECTATIONS`].
    pub check: bool,
    /// `--write`: write the report to [`RECORD`].
    pub write: bool,
    /// `--json`: print the report as JSON instead of the tables.
    pub json: bool,
}

impl Options {
    /// Parses the arguments after `vectorize`.
    ///
    /// # Errors
    /// An unknown option or level.
    pub fn parse(args: &[&str]) -> anyhow::Result<Options> {
        let mut o = Options::default();
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            match *arg {
                "--level" => {
                    let level = it
                        .next()
                        .ok_or_else(|| anyhow!("`--level` needs a value; {USAGE}"))?;
                    if !LEVELS.contains(level) {
                        bail!("unknown level `{level}`; {USAGE}");
                    }
                    o.levels.push((*level).to_string());
                }
                "--check" => o.check = true,
                "--write" => o.write = true,
                "--json" => o.json = true,
                _ => bail!("unknown argument `{arg}`; {USAGE}"),
            }
        }
        if o.write && !o.levels.is_empty() {
            bail!("`--write` writes the report of every level; leave out `--level`");
        }
        Ok(o)
    }

    fn levels(&self) -> Vec<&str> {
        if self.levels.is_empty() {
            LEVELS.to_vec()
        } else {
            self.levels.iter().map(String::as_str).collect()
        }
    }
}

/// One optimisation remark of the YAML output.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Remark {
    /// `Passed`, `Missed`, `Analysis`, `AnalysisFPCommute`, ...
    pub kind: String,
    /// `loop-vectorize` or `slp-vectorizer`.
    pub pass: String,
    /// The remark's name (`Vectorized`, `CantReorderFPOps`, ...).
    pub name: String,
    /// The mangled name of the function.
    pub function: String,
    /// File, line and column, if the remark has a location.
    pub location: Option<(String, u32, u32)>,
    /// The text of the arguments.
    pub message: String,
    /// `VectorizationFactor` (`8`, `vscale x 4`).
    pub width: Option<String>,
    /// `InterleaveCount`.
    pub interleave: Option<u32>,
}

/// Unquotes a YAML scalar (`'a b'`, `"a"` or plain).
fn unquote(s: &str) -> String {
    let s = s.trim();
    if let Some(inner) = s.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        inner.replace("''", "'")
    } else if let Some(inner) = s.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        inner.to_string()
    } else {
        s.to_string()
    }
}

/// Parses the remarks of LLVM's YAML output (the documents `--- !Kind` with `Pass`, `Name`,
/// `DebugLoc`, `Function` and `Args`).
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "the remark is built in place; xtask is a host tool"
)]
pub fn parse_remarks(text: &str) -> Vec<Remark> {
    let mut out = Vec::new();
    for doc in text.split("\n--- ").map(|d| d.trim_start_matches("--- ")) {
        let mut lines = doc.lines();
        let Some(head) = lines.next() else { continue };
        let Some(kind) = head.trim().strip_prefix('!') else {
            continue;
        };
        let mut r = Remark {
            kind: kind.to_string(),
            ..Remark::default()
        };
        // `DebugLoc` may wrap onto the next line: join the document's lines of each field.
        let mut fields: Vec<String> = Vec::new();
        for line in lines {
            if line == "..." {
                break;
            }
            if line.starts_with(' ')
                && !line.trim_start().starts_with("- ")
                && let Some(last) = fields.last_mut()
            {
                last.push(' ');
                last.push_str(line.trim());
                continue;
            }
            fields.push(line.to_string());
        }
        let mut message = String::new();
        for f in &fields {
            let t = f.trim();
            if let Some(v) = t.strip_prefix("Pass:") {
                r.pass = unquote(v);
            } else if let Some(v) = t.strip_prefix("Name:") {
                r.name = unquote(v);
            } else if let Some(v) = t.strip_prefix("Function:") {
                r.function = unquote(v);
            } else if let Some(v) = t.strip_prefix("DebugLoc:") {
                let v = v.trim().trim_start_matches('{').trim_end_matches('}');
                let mut file = None;
                let mut line = None;
                let mut column = None;
                for part in split_top(v) {
                    if let Some((k, val)) = part.split_once(':') {
                        match k.trim() {
                            "File" => file = Some(unquote(val)),
                            "Line" => line = val.trim().parse().ok(),
                            "Column" => column = val.trim().parse().ok(),
                            _ => {}
                        }
                    }
                }
                if let (Some(f), Some(l), Some(c)) = (file, line, column) {
                    r.location = Some((f, l, c));
                }
            } else if let Some((k, v)) = t.strip_prefix("- ").and_then(|a| a.split_once(':')) {
                let v = unquote(v);
                match k.trim() {
                    "VectorizationFactor" => r.width = Some(v.clone()),
                    "InterleaveCount" => r.interleave = v.parse().ok(),
                    _ => {}
                }
                if k.trim() != "DebugLoc" {
                    message.push_str(&v);
                }
            }
        }
        r.message = message.trim().to_string();
        out.push(r);
    }
    out
}

/// Splits `a: 'x, y', b: 1` at the commas outside quotes.
fn split_top(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for c in s.chars() {
        match (quote, c) {
            (None, '\'' | '"') => {
                quote = Some(c);
                cur.push(c);
            }
            (Some(q), _) if c == q => {
                quote = None;
                cur.push(c);
            }
            (None, ',') => parts.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
}

/// The functions defined in an LLVM IR module and the functions each one references (calls,
/// invokes and function pointers).
#[must_use]
pub fn call_graph(ir: &str) -> BTreeMap<String, BTreeSet<String>> {
    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut current: Option<String> = None;
    for line in ir.lines() {
        if line.starts_with("define ") {
            current = symbols(line).into_iter().next();
            if let Some(f) = &current {
                graph.entry(f.clone()).or_default();
            }
        } else if line.starts_with('}') {
            current = None;
        } else if let Some(f) = &current {
            for s in symbols(line) {
                graph.entry(f.clone()).or_default().insert(s);
            }
        }
    }
    graph
}

/// The global symbols (`@name`, `@"name"`) of a line of LLVM IR.
fn symbols(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (k, part) in line.split('@').enumerate() {
        if k == 0 {
            continue;
        }
        if let Some(quoted) = part.strip_prefix('"') {
            if let Some((name, _)) = quoted.split_once('"') {
                out.push(name.to_string());
            }
        } else {
            let name: String = part
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || "_.$-".contains(*c))
                .collect();
            if !name.is_empty() {
                out.push(name);
            }
        }
    }
    out
}

/// The demangled name without the hash.
#[must_use]
pub fn demangle(mangled: &str) -> String {
    format!("{:#}", rustc_demangle::demangle(mangled))
}

/// The short name of a sample type in a demangled path.
fn sample_type(t: &str) -> Option<&'static str> {
    Some(match t.trim() {
        "num_complex::Complex<f32>" => "C32",
        "sdrk_core::types::CQ15" => "CQ15",
        "sdrk_core::types::Q15" => "Q15",
        "f32" => "f32",
        "u8" => "u8",
        _ => return None,
    })
}

/// The kernel key of a demangled function: `vecprobe::fir__C32` is `fir C32`, and
/// `<sdrk_core::scalar::Scalar as sdrk_core::kernels::filter::Fir<num_complex::Complex<f32>>>::fir`
/// (with or without generic arguments of the method) is `fir C32` too; `None` for every other
/// function.
#[must_use]
pub fn kernel_key(demangled: &str) -> Option<String> {
    if let Some(name) = demangled.strip_prefix("vecprobe::") {
        return Some(name.replace("__", " "));
    }
    let rest = demangled.strip_prefix("<sdrk_core::scalar::Scalar as ")?;
    // The trait path ends at the `>::` that closes the qualified path.
    let close = matching_close(rest)?;
    let trait_path = &rest[..close];
    let method = rest[close..].strip_prefix(">::")?;
    let method = method.split("::<").next()?.to_string();
    let ty = match trait_path.find('<') {
        Some(open) => {
            let inner = trait_path[open + 1..].strip_suffix('>')?;
            Some(sample_type(inner)?)
        }
        None => None,
    };
    Some(match ty {
        Some(t) => format!("{method} {t}"),
        None => method,
    })
}

/// The index of the `>` that closes the `<` opened before `s` (depth 1).
fn matching_close(s: &str) -> Option<usize> {
    let mut depth = 1usize;
    for (i, c) in s.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Whether a demangled function is code of `sdrk-core` or of the probe (not of `core`, `alloc`
/// or `std`).
fn own_code(demangled: &str) -> bool {
    let head = demangled.trim_start_matches('<');
    head.starts_with("sdrk_core::") || head.starts_with("vecprobe::")
}

/// The functions whose loops do no work per sample: the copy of the last inputs into the history
/// of a filter (once per call, of the length of the filter). A vectorised loop there does not
/// make a kernel `vectorised` (D3413).
pub const HOUSEKEEPING: [&str; 1] = ["sdrk_core::kernels::filter::update_history"];

/// LLVM's reason for a loop of floating-point operations whose order it may not change: an `f32`
/// sum kept in order, left scalar (D3413).
pub const ORDERED_SUM: &str = "cannot prove it is safe to reorder floating-point operations";

/// Whether `function` (demangled) is one of [`HOUSEKEEPING`].
fn housekeeping(function: &str) -> bool {
    let head = function.trim_start_matches('<');
    HOUSEKEEPING.iter().any(|h| head.starts_with(h))
}

/// One loop of a kernel at a level.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Loop {
    /// The demangled function the loop is in.
    pub function: String,
    /// The location of the loop (file, line, column).
    pub location: (String, u32, u32),
    /// `Some((width, interleave))` when it was vectorised.
    pub vectorised: Option<(String, u32)>,
    /// The reasons LLVM gives why it was not (the analysis remarks).
    pub reasons: BTreeSet<String>,
}

/// The report of one kernel at one level.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelReport {
    /// Its loops.
    pub loops: Vec<Loop>,
    /// The SLP-vectorised trees in its functions.
    pub slp: usize,
}

impl KernelReport {
    /// `vectorised`, `slp` or `scalar`.
    #[must_use]
    pub fn status(&self) -> &'static str {
        if self
            .loops
            .iter()
            .any(|l| l.vectorised.is_some() && !housekeeping(&l.function))
        {
            "vectorised"
        } else if self.slp > 0 {
            "slp"
        } else {
            "scalar"
        }
    }

    /// Whether a loop of the kernel is an `f32` sum that LLVM keeps in order ([`ORDERED_SUM`]).
    #[must_use]
    pub fn ordered_sum(&self) -> bool {
        self.loops.iter().any(|l| {
            l.vectorised.is_none()
                && !housekeeping(&l.function)
                && l.reasons.iter().any(|r| r.contains(ORDERED_SUM))
        })
    }

    fn json(&self) -> Value {
        let loops: Vec<Value> = self
            .loops
            .iter()
            .map(|l| {
                let mut v = serde_json::Map::new();
                v.insert("function".into(), json!(l.function));
                v.insert(
                    "location".into(),
                    json!(format!(
                        "{}:{}:{}",
                        l.location.0, l.location.1, l.location.2
                    )),
                );
                if let Some((w, ic)) = &l.vectorised {
                    v.insert("vectorised".into(), json!(true));
                    v.insert("width".into(), json!(w));
                    v.insert("interleave".into(), json!(ic));
                } else {
                    v.insert("vectorised".into(), json!(false));
                    v.insert("reasons".into(), json!(l.reasons));
                }
                Value::Object(v)
            })
            .collect();
        json!({ "status": self.status(), "slp_trees": self.slp, "loops": loops })
    }
}

/// The path of a source file relative to the work tree or the toolchain.
fn short_path(file: &str) -> String {
    for marker in ["/library/", "crates/core/sdrk-core/", "benches/vecprobe/"] {
        if let Some(i) = file.find(marker) {
            let tail = &file[i + marker.len()..];
            return if marker == "/library/" {
                format!("library/{tail}")
            } else {
                format!("{marker}{tail}")
            };
        }
    }
    file.to_string()
}

/// The reports of the kernels from the remarks and the call graph of one level.
#[must_use]
#[allow(
    clippy::large_stack_frames,
    clippy::too_many_lines,
    reason = "one pass over the build, the remarks and the IR; xtask is a host tool"
)]
pub fn kernels(
    remarks: &[Remark],
    graph: &BTreeMap<String, BTreeSet<String>>,
) -> BTreeMap<String, KernelReport> {
    let names: BTreeMap<&str, String> = graph.keys().map(|f| (f.as_str(), demangle(f))).collect();
    // The roots of each kernel: its methods (every instantiation) and its probe.
    let mut roots: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for (mangled, d) in &names {
        if let Some(key) = kernel_key(d) {
            roots.entry(key).or_default().push(mangled);
        }
    }
    // Remarks by function.
    let mut by_function: BTreeMap<&str, Vec<&Remark>> = BTreeMap::new();
    for r in remarks {
        by_function.entry(r.function.as_str()).or_default().push(r);
    }
    let mut out = BTreeMap::new();
    for (key, starts) in roots {
        // Every own function the kernel reaches.
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut stack: Vec<&str> = starts;
        while let Some(f) = stack.pop() {
            if !seen.insert(f) {
                continue;
            }
            if let Some(callees) = graph.get(f) {
                for c in callees {
                    if let Some((name, d)) = names.get_key_value(c.as_str())
                        && own_code(d)
                        && !seen.contains(name)
                    {
                        stack.push(name);
                    }
                }
            }
        }
        let mut report = KernelReport::default();
        let mut loops: BTreeMap<(String, (String, u32, u32)), Loop> = BTreeMap::new();
        for f in &seen {
            for r in by_function.get(f).into_iter().flatten() {
                if r.pass == "slp-vectorizer" {
                    if r.kind == "Passed" {
                        report.slp += 1;
                    }
                    continue;
                }
                if r.pass != "loop-vectorize" {
                    continue;
                }
                let Some((file, line, column)) = &r.location else {
                    continue;
                };
                let function = names.get(f).cloned().unwrap_or_default();
                let location = (short_path(file), *line, *column);
                let l = loops
                    .entry((function.clone(), location.clone()))
                    .or_insert_with(|| Loop {
                        function,
                        location,
                        vectorised: None,
                        reasons: BTreeSet::new(),
                    });
                if r.kind == "Passed" && r.name == "Vectorized" {
                    l.vectorised = Some((
                        r.width.clone().unwrap_or_default(),
                        r.interleave.unwrap_or(1),
                    ));
                } else if r.kind.starts_with("Analysis") || r.name != "MissedDetails" {
                    l.reasons.insert(r.message.clone());
                }
            }
        }
        report.loops = loops.into_values().collect();
        for l in &mut report.loops {
            if l.vectorised.is_some() {
                l.reasons.clear();
            }
        }
        out.insert(key, report);
    }
    out
}

/// Builds `sdrk-core` and the probe for `level` with the remarks and the IR, and returns the
/// kernels' reports.
#[allow(
    clippy::large_stack_frames,
    clippy::too_many_lines,
    reason = "one pass over the build, the remarks and the IR; xtask is a host tool"
)]
fn build_level(root: &Path, level: &str) -> anyhow::Result<BTreeMap<String, KernelReport>> {
    let plan = PLANS
        .iter()
        .find(|p| p.level == level)
        .ok_or_else(|| anyhow!("no level `{level}`"))?;
    let target_dir = root
        .join("benches")
        .join("target")
        .join(format!("vectorize-{level}"));
    // Outside the target directory, which cargo creates (and marks with its `CACHEDIR.TAG`).
    let remarks_dir = root
        .join("target")
        .join("vectorize")
        .join(format!("remarks-{level}"));
    if remarks_dir.exists() {
        std::fs::remove_dir_all(&remarks_dir)?;
    }
    std::fs::create_dir_all(&remarks_dir)?;
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let manifest = root.join("benches").join("Cargo.toml");
    let with_target = |cmd: &mut Command| {
        if let Some(t) = plan.target {
            cmd.args(["--target", t]);
        }
    };
    // The remarks are written only when a crate compiles: both crates are compiled anew.
    let mut clean = Command::new(&cargo);
    clean
        .args([
            "clean",
            "--release",
            "-p",
            "sdrk-core",
            "-p",
            "vecprobe",
            "--manifest-path",
        ])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir);
    with_target(&mut clean);
    // The profile directory of the build: the IR is in its `deps` (cargo up to 1.99) or in
    // `build/<package>/<hash>/` (the layout of the build directory of later cargo).
    let mut profile_dir = target_dir.clone();
    if let Some(t) = plan.target {
        profile_dir.push(t);
    }
    profile_dir.push("release");
    if target_dir.join("CACHEDIR.TAG").exists() {
        let status = clean.status().context("cannot run cargo clean")?;
        if !status.success() {
            bail!("cargo clean of the vectorisation build failed");
        }
    }
    let mut flags: Vec<String> = plan
        .rustflags
        .split_whitespace()
        .map(String::from)
        .collect();
    flags.extend(
        [
            "-C",
            "debuginfo=1",
            "-C",
            "remark=loop-vectorize",
            "-C",
            "remark=slp-vectorizer",
            "--emit=llvm-ir",
        ]
        .map(String::from),
    );
    flags.push(format!("-Zremark-dir={}", remarks_dir.display()));
    let mut cmd = Command::new(&cargo);
    cmd.args(["build", "--release", "-p", "vecprobe", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir);
    with_target(&mut cmd);
    let log = root
        .join("target")
        .join("vectorize")
        .join(format!("build-{level}.log"));
    let log_file = std::fs::File::create(&log)?;
    cmd.env_remove("RUSTFLAGS")
        .env("CARGO_ENCODED_RUSTFLAGS", flags.join("\u{1f}"))
        // The remarks of the optimisation pipeline before the link: one module per crate, no
        // link-time optimisation (the release profile's thin LTO would defer the pipeline).
        .env("CARGO_PROFILE_RELEASE_LTO", "false")
        .env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "1")
        // `-Z remark-dir` is unstable; it changes no code.
        .env("RUSTC_BOOTSTRAP", "1")
        .stdout(log_file.try_clone()?)
        .stderr(log_file);
    println!(
        "==> {level}: building sdrk-core and benches/vecprobe with the remarks (log {})",
        log.display()
    );
    let status = cmd.status().context("cannot run cargo build")?;
    if !status.success() {
        bail!(
            "the vectorisation build of {level} failed, see {}",
            log.display()
        );
    }
    let mut remarks = Vec::new();
    for e in std::fs::read_dir(&remarks_dir)? {
        let path = e?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if (name.starts_with("sdrk_core.") || name.starts_with("vecprobe."))
            && name.ends_with(".opt.yaml")
        {
            remarks.extend(parse_remarks(&std::fs::read_to_string(&path)?));
        }
    }
    let mut graph = BTreeMap::new();
    for krate in ["sdrk_core", "vecprobe"] {
        let ir = newest(&profile_dir, &format!("{krate}-"), ".ll").with_context(|| {
            // The end of the build log, so that a CI run shows why the build left no IR.
            let text = std::fs::read_to_string(&log).unwrap_or_default();
            let lines: Vec<&str> = text.lines().collect();
            let tail = lines
                .get(lines.len().saturating_sub(40)..)
                .unwrap_or_default();
            format!(
                "the LLVM IR of {krate}; the end of {}:\n{}",
                log.display(),
                tail.join("\n")
            )
        })?;
        for (f, callees) in call_graph(&std::fs::read_to_string(&ir)?) {
            graph.insert(f, callees);
        }
    }
    if remarks.is_empty() {
        bail!("the vectorisation build of {level} wrote no remarks");
    }
    Ok(kernels(&remarks, &graph))
}

/// The newest file anywhere under `dir` named `<prefix>...<suffix>`.
fn newest(dir: &Path, prefix: &str, suffix: &str) -> anyhow::Result<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for e in walkdir::WalkDir::new(dir) {
        let e = e.with_context(|| format!("cannot read {}", dir.display()))?;
        let name = e.file_name().to_string_lossy();
        if e.file_type().is_file() && name.starts_with(prefix) && name.ends_with(suffix) {
            let t = e.metadata()?.modified()?;
            if best.as_ref().is_none_or(|(b, _)| t > *b) {
                best = Some((t, e.path().to_path_buf()));
            }
        }
    }
    best.map(|(_, p)| p)
        .ok_or_else(|| anyhow!("no {prefix}*{suffix} under {}", dir.display()))
}

/// The expectation of one kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Expectation {
    /// `vectorise` or `recursion`.
    pub expect: String,
    /// Per level, the open item of a kernel that is expected to vectorise and does not yet
    /// (status `scalar`, `slp` without an [`Expectation::slp`] entry, or an ordered `f32` sum).
    pub open: BTreeMap<String, String>,
    /// Per level, why the SLP trees of a kernel whose status is `slp` carry its work (its gain of
    /// the vectorisation).
    pub slp: BTreeMap<String, String>,
}

/// Parses [`EXPECTATIONS`].
///
/// # Errors
/// Invalid JSON or an entry without a valid `expect`.
pub fn parse_expectations(text: &str) -> anyhow::Result<BTreeMap<String, Expectation>> {
    let v: Value = serde_json::from_str(text).context(EXPECTATIONS)?;
    let obj = v
        .as_object()
        .ok_or_else(|| anyhow!("{EXPECTATIONS} is no object"))?;
    let mut out = BTreeMap::new();
    for (k, e) in obj.iter().filter(|(k, _)| !k.starts_with('_')) {
        let expect = e
            .get("expect")
            .and_then(Value::as_str)
            .filter(|s| matches!(*s, "vectorise" | "recursion"))
            .ok_or_else(|| {
                anyhow!("{EXPECTATIONS}: `{k}` needs `expect`: `vectorise` or `recursion`")
            })?;
        let per_level = |field: &str| -> anyhow::Result<BTreeMap<String, String>> {
            let mut m = BTreeMap::new();
            if let Some(o) = e.get(field).and_then(Value::as_object) {
                for (level, text) in o {
                    let text = text.as_str().ok_or_else(|| {
                        anyhow!("{EXPECTATIONS}: `{k}.{field}.{level}` must be a string")
                    })?;
                    m.insert(level.clone(), text.to_string());
                }
            }
            Ok(m)
        };
        out.insert(
            k.clone(),
            Expectation {
                expect: expect.to_string(),
                open: per_level("open")?,
                slp: per_level("slp")?,
            },
        );
    }
    Ok(out)
}

/// The findings of the check: the report of every level in `report` against `expectations`,
/// with the open items of `open_items` (`docs/open-items.md`).
#[must_use]
#[allow(
    clippy::large_stack_frames,
    reason = "one pass over the report and the expectations; xtask is a host tool"
)]
pub fn check(
    report: &BTreeMap<String, BTreeMap<String, KernelReport>>,
    expectations: &BTreeMap<String, Expectation>,
    open_items: &str,
) -> Vec<String> {
    let mut findings = Vec::new();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for (level, kernels) in report {
        for (kernel, r) in kernels {
            seen.insert(kernel);
            let Some(e) = expectations.get(kernel) else {
                findings.push(format!(
                    "`{kernel}` has no expectation in {EXPECTATIONS} (`vectorise` or `recursion`)"
                ));
                continue;
            };
            let status = r.status();
            let open = e.open.get(level);
            let slp = e.slp.get(level);
            if e.expect == "recursion" {
                if open.is_some() || slp.is_some() {
                    findings.push(format!(
                        "`{kernel}` is a recursion: an `open` or `slp` entry at `{level}` means nothing"
                    ));
                }
                continue;
            }
            // Why the kernel needs an `open` entry at the level (D3402, D3413), if it does.
            let cause = if status == "scalar" {
                Some(format!(
                    "LLVM vectorised none of its {} loops (but the copy of the history) and no SLP tree",
                    r.loops.len()
                ))
            } else if status == "slp" && slp.is_none() {
                Some(format!(
                    "LLVM vectorised none of its {} loops (but the copy of the history), only SLP trees, and no `slp` entry states that they carry the work",
                    r.loops.len()
                ))
            } else if r.ordered_sum() {
                Some(
                    "a loop of an `f32` sum stays scalar: LLVM may not reorder its additions"
                        .to_string(),
                )
            } else {
                None
            };
            match (cause, open) {
                (Some(cause), None) => findings.push(format!(
                    "`{kernel}` at `{level}`: expected to vectorise, but {cause} (D3402, D3413)"
                )),
                (None, Some(_)) => findings.push(format!(
                    "`{kernel}` at `{level}` vectorises now: remove its `open` entry in {EXPECTATIONS} and close the open item"
                )),
                _ => {}
            }
            if slp.is_some() && status != "slp" {
                findings.push(format!(
                    "`{kernel}` at `{level}` is `{status}`, not `slp`: remove its `slp` entry in {EXPECTATIONS}"
                ));
            }
            if let Some(text) = open {
                let ids: Vec<&str> = text
                    .split("open item ")
                    .skip(1)
                    .filter_map(|t| {
                        t.split(|c: char| c.is_whitespace() || c == ',' || c == ')' || c == ';')
                            .next()
                    })
                    .collect();
                if ids.is_empty() {
                    findings.push(format!(
                        "`{kernel}` at `{level}`: the `open` entry names no open item (`open item IO6-<n>`)"
                    ));
                }
                for id in ids {
                    if !open_items.contains(&format!("{id}:")) {
                        findings.push(format!(
                            "`{kernel}` at `{level}`: the open item {id} is not in docs/open-items.md"
                        ));
                    }
                }
            }
        }
    }
    for k in expectations.keys() {
        if !seen.contains(k.as_str()) {
            findings.push(format!(
                "{EXPECTATIONS} names `{k}`, which is no scalar kernel of the build"
            ));
        }
    }
    findings
}

/// The table of one level.
fn table(
    level: &str,
    kernels: &BTreeMap<String, KernelReport>,
    expectations: &BTreeMap<String, Expectation>,
) -> String {
    let mut t = String::new();
    let count = |s: &str| kernels.values().filter(|r| r.status() == s).count();
    let _ = writeln!(
        t,
        "\nvectorisation, {level}: {} kernels, {} with a vectorised loop, {} with SLP trees only, {} scalar",
        kernels.len(),
        count("vectorised"),
        count("slp"),
        count("scalar")
    );
    let _ = writeln!(
        t,
        "{:<30} {:<11} {:>6} {:>4}  {:<26} not vectorised: reasons",
        "kernel", "status", "loops", "slp", "vectorised (width x IC)"
    );
    for (k, r) in kernels {
        let vec: Vec<String> = r
            .loops
            .iter()
            .filter_map(|l| l.vectorised.as_ref().map(|(w, ic)| format!("{w}x{ic}")))
            .collect();
        let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
        for l in r.loops.iter().filter(|l| l.vectorised.is_none()) {
            let first = l
                .reasons
                .iter()
                .next()
                .map_or("no reason given", String::as_str);
            *reasons.entry(first).or_default() += 1;
        }
        let status = match expectations.get(k).map(|e| e.expect.as_str()) {
            Some("recursion") if r.status() == "scalar" => "recursion",
            _ => r.status(),
        };
        let n_vec = vec.len();
        let reasons: Vec<String> = reasons
            .into_iter()
            .map(|(r, n)| format!("{n}: {}", r.trim_start_matches("loop not vectorized: ")))
            .collect();
        let _ = writeln!(
            t,
            "{:<30} {:<11} {:>2}/{:<3} {:>4}  {:<26} {}",
            k,
            status,
            n_vec,
            r.loops.len(),
            r.slp,
            vec.join(" "),
            reasons.join("; ")
        );
    }
    t
}

/// The JSON document of the report.
#[must_use]
pub fn report_json(report: &BTreeMap<String, BTreeMap<String, KernelReport>>) -> Value {
    let mut levels = serde_json::Map::new();
    for (level, kernels) in report {
        let mut m = serde_json::Map::new();
        for (k, r) in kernels {
            m.insert(k.clone(), r.json());
        }
        levels.insert(level.clone(), Value::Object(m));
    }
    json!({
        "description": "The vectorisation report of the scalar kernels (cargo xtask vectorize, O6b, D3402): per level and kernel the loops of its functions in sdrk-core, vectorised (width, interleave count) or not (LLVM's reasons), and the SLP-vectorised trees.",
        "levels": Value::Object(levels),
    })
}

/// `cargo xtask vectorize`.
///
/// # Errors
/// A build that fails, or unreadable files.
pub fn run(root: &Path, args: &[&str]) -> anyhow::Result<bool> {
    let o = Options::parse(args)?;
    let expectations = match std::fs::read_to_string(root.join(EXPECTATIONS)) {
        Ok(t) => parse_expectations(&t)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !o.check => BTreeMap::new(),
        Err(e) => return Err(e).context(EXPECTATIONS),
    };
    let mut report = BTreeMap::new();
    for level in o.levels() {
        report.insert(level.to_string(), build_level(root, level)?);
    }
    let doc = report_json(&report);
    let out = root.join("target").join("vectorize");
    std::fs::create_dir_all(&out)?;
    std::fs::write(
        out.join("report.json"),
        serde_json::to_string_pretty(&doc)? + "\n",
    )?;
    if o.write {
        std::fs::write(
            root.join(RECORD),
            serde_json::to_string_pretty(&doc)? + "\n",
        )?;
    }
    if o.json {
        println!("{}", serde_json::to_string_pretty(&doc)?);
    } else {
        for (level, kernels) in &report {
            print!("{}", table(level, kernels, &expectations));
        }
    }
    if !o.check {
        return Ok(true);
    }
    let open_items = std::fs::read_to_string(root.join("docs").join("open-items.md"))
        .context("docs/open-items.md")?;
    let findings = check(&report, &expectations, &open_items);
    for f in &findings {
        eprintln!("{f}");
    }
    if findings.is_empty() {
        println!("check vectorize: ok");
    } else {
        eprintln!("check vectorize: {} finding(s)", findings.len());
    }
    Ok(findings.is_empty())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    const YAML: &str = "--- !Passed
Pass:            loop-vectorize
Name:            Vectorized
DebugLoc:        { File: '/x/library/core/src/iter/adapters/zip.rs',
                   Line: 300, Column: 12 }
Function:        _RNvCs1_8vecprobe8fir__C32
Args:
  - String:          'vectorized loop (vectorization width: '
  - VectorizationFactor: '8'
  - String:          ', interleaved count: '
  - InterleaveCount: '4'
  - String:          ')'
...
--- !AnalysisFPCommute
Pass:            loop-vectorize
Name:            CantReorderFPOps
DebugLoc:        { File: t.rs, Line: 2, Column: 67 }
Function:        _RNvCs1_9sdrk_core6helper
Args:
  - String:          'loop not vectorized: cannot prove it is safe to reorder floating-point operations'
...
--- !Missed
Pass:            loop-vectorize
Name:            MissedDetails
DebugLoc:        { File: t.rs, Line: 2, Column: 67 }
Function:        _RNvCs1_9sdrk_core6helper
Args:
  - String:          loop not vectorized
...
--- !Passed
Pass:            slp-vectorizer
Name:            StoresVectorized
DebugLoc:        { File: t.rs, Line: 9, Column: 1 }
Function:        _RNvCs1_9sdrk_core6helper
Args:
  - String:          'Stores SLP vectorized with cost '
  - Cost:            '-3'
...
";

    #[test]
    fn remarks_are_parsed_with_wrapped_locations_and_their_arguments() {
        let r = parse_remarks(YAML);
        assert_eq!(r.len(), 4);
        assert_eq!(r[0].kind, "Passed");
        assert_eq!(r[0].name, "Vectorized");
        assert_eq!(
            r[0].location,
            Some(("/x/library/core/src/iter/adapters/zip.rs".into(), 300, 12))
        );
        assert_eq!(r[0].width.as_deref(), Some("8"));
        assert_eq!(r[0].interleave, Some(4));
        assert_eq!(r[1].kind, "AnalysisFPCommute");
        assert!(r[1].message.contains("reorder floating-point"));
        assert_eq!(r[3].pass, "slp-vectorizer");
    }

    #[test]
    fn the_call_graph_takes_calls_invokes_and_quoted_names() {
        let ir = "define void @a() {\n  call void @\"b x\"(i32 1)\n  invoke void @c()\n}\ndefine void @\"b x\"(i32 %0) {\n  ret void\n}\n";
        let g = call_graph(ir);
        assert_eq!(
            g["a"].iter().cloned().collect::<Vec<_>>(),
            vec!["b x".to_string(), "c".to_string()]
        );
        assert!(g["b x"].is_empty());
    }

    #[test]
    fn kernel_keys_come_from_the_probe_and_the_methods_of_the_scalar() {
        assert_eq!(kernel_key("vecprobe::fir__C32").as_deref(), Some("fir C32"));
        assert_eq!(
            kernel_key("vecprobe::equalize").as_deref(),
            Some("equalize")
        );
        assert_eq!(
            kernel_key("<sdrk_core::scalar::Scalar as sdrk_core::kernels::filter::Fir<num_complex::Complex<f32>>>::fir::<alloc::vec::Vec<f32>, alloc::vec::Vec<num_complex::Complex<f32>>>").as_deref(),
            Some("fir C32")
        );
        assert_eq!(
            kernel_key("<sdrk_core::scalar::Scalar as sdrk_core::kernels::costas::Costas>::costas")
                .as_deref(),
            Some("costas")
        );
        assert_eq!(
            kernel_key("<sdrk_core::scalar::Scalar as sdrk_core::kernels::spectrum::PowerDb<sdrk_core::types::Q15>>::power_db").as_deref(),
            Some("power_db Q15")
        );
        assert_eq!(kernel_key("sdrk_core::scalar::fft::bfp_shift"), None);
        assert_eq!(kernel_key("core::ptr::drop_in_place::<x>"), None);
    }

    fn report(status: &str) -> BTreeMap<String, BTreeMap<String, KernelReport>> {
        let vectorised = |function: &str| Loop {
            function: function.into(),
            location: ("x".into(), 1, 1),
            vectorised: Some(("4".into(), 2)),
            reasons: BTreeSet::new(),
        };
        let ordered = Loop {
            function: "sum".into(),
            location: ("x".into(), 2, 1),
            vectorised: None,
            reasons: BTreeSet::from([format!("loop not vectorized: {ORDERED_SUM}")]),
        };
        let r = match status {
            "vectorised" => KernelReport {
                loops: vec![vectorised("f")],
                slp: 0,
            },
            // Only the copy of the history vectorises: not `vectorised`.
            "history" => KernelReport {
                loops: vec![vectorised(
                    "sdrk_core::kernels::filter::update_history::<sdrk_core::types::Q15>",
                )],
                slp: 0,
            },
            "slp" => KernelReport {
                loops: Vec::new(),
                slp: 3,
            },
            // A loop vectorises, the `f32` sum does not.
            "ordered" => KernelReport {
                loops: vec![vectorised("f"), ordered],
                slp: 0,
            },
            _ => KernelReport::default(),
        };
        BTreeMap::from([(
            "neon".to_string(),
            BTreeMap::from([("k C32".to_string(), r)]),
        )])
    }

    #[test]
    fn a_kernel_expected_to_vectorise_fails_unless_it_vectorises_or_names_its_open_item() {
        let e = |json: &str| parse_expectations(json).unwrap();
        let ok = e(r#"{"k C32": {"expect": "vectorise"}}"#);
        assert_eq!(check(&report("vectorised"), &ok, ""), Vec::<String>::new());
        assert_eq!(check(&report("scalar"), &ok, "").len(), 1);
        let open = e(r#"{"k C32": {"expect": "vectorise", "open": {"neon": "open item IO6-1"}}}"#);
        assert_eq!(
            check(&report("scalar"), &open, "| O6b | IO6-1: x |"),
            Vec::<String>::new()
        );
        // The open item must exist, and a stale one is a finding.
        assert_eq!(check(&report("scalar"), &open, "").len(), 1);
        assert_eq!(check(&report("vectorised"), &open, "| IO6-1: x").len(), 1);
        // A recursion is not judged; unknown kernels and stale expectations are findings.
        let rec = e(r#"{"k C32": {"expect": "recursion"}}"#);
        assert_eq!(check(&report("scalar"), &rec, ""), Vec::<String>::new());
        assert_eq!(check(&report("scalar"), &BTreeMap::new(), "").len(), 1);
        let stale = e(r#"{"k C32": {"expect": "recursion"}, "gone": {"expect": "recursion"}}"#);
        assert_eq!(check(&report("scalar"), &stale, "").len(), 1);
        assert!(parse_expectations(r#"{"k": {"expect": "maybe"}}"#).is_err());
    }

    #[test]
    fn a_scalar_hot_loop_does_not_pass_behind_the_history_copy_slp_trees_or_another_loop() {
        let e = |json: &str| parse_expectations(json).unwrap();
        let items = "| O6b | IO6-9: x |";
        let plain = e(r#"{"k C32": {"expect": "vectorise"}}"#);
        // The copy of the history alone is no vectorisation.
        assert_eq!(report("history")["neon"]["k C32"].status(), "scalar");
        assert_eq!(check(&report("history"), &plain, items).len(), 1);
        // SLP trees pass only with an `slp` entry, or an `open` entry.
        assert_eq!(check(&report("slp"), &plain, items).len(), 1);
        let slp = e(r#"{"k C32": {"expect": "vectorise", "slp": {"neon": "gain 1.5"}}}"#);
        assert_eq!(check(&report("slp"), &slp, items), Vec::<String>::new());
        let open = e(r#"{"k C32": {"expect": "vectorise", "open": {"neon": "open item IO6-9"}}}"#);
        assert_eq!(check(&report("slp"), &open, items), Vec::<String>::new());
        // A stale `slp` entry is a finding.
        assert_eq!(check(&report("vectorised"), &slp, items).len(), 1);
        // An ordered `f32` sum needs an `open` entry even when another loop vectorises.
        assert_eq!(report("ordered")["neon"]["k C32"].status(), "vectorised");
        assert_eq!(check(&report("ordered"), &plain, items).len(), 1);
        assert_eq!(
            check(&report("ordered"), &open, items),
            Vec::<String>::new()
        );
        // A recursion takes neither entry.
        let rec = e(r#"{"k C32": {"expect": "recursion", "slp": {"neon": "x"}}}"#);
        assert_eq!(check(&report("scalar"), &rec, items).len(), 1);
    }

    #[test]
    fn the_kernels_collect_the_loops_of_the_functions_they_reach() {
        let remarks = parse_remarks(YAML);
        let graph = BTreeMap::from([
            (
                "_RNvCs1_8vecprobe8fir__C32".to_string(),
                BTreeSet::from(["_RNvCs1_9sdrk_core6helper".to_string()]),
            ),
            ("_RNvCs1_9sdrk_core6helper".to_string(), BTreeSet::new()),
        ]);
        let k = kernels(&remarks, &graph);
        let r = &k["fir C32"];
        assert_eq!(r.loops.len(), 2);
        assert_eq!(r.slp, 1);
        assert_eq!(r.status(), "vectorised");
        let scalar = r.loops.iter().find(|l| l.vectorised.is_none()).unwrap();
        assert_eq!(scalar.reasons.len(), 1);
    }
}
