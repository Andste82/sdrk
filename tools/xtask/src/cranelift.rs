//! Simulated cycles per sample of `simd128`: the translation and the profile behind `cargo measure
//! --platform wasm32 --level simd128` ([`crate::bench`]), and `cargo xtask wasm-cycles`, which
//! measures entries directly (with `--repeat` twice, bit-equal required).
//!
//! The wasm32 measurement binary (`benches/kernels`, `+simd128`; the opponents linked into it as
//! today, `clang --target=wasm32 -O3 -msimd128`) is compiled ahead of time by Cranelift
//! (`wasmtime compile`) to native x86-64 code: a `.cwasm`, an ELF file whose `.text` starts at
//! address 0. The translation is pinned: the wasmtime version ([`WASMTIME_VERSION`]), the
//! compiler, the optimisation level, the register allocator and every ISA flag of Cranelift
//! ([`ISA_FLAGS`]: the features of `x86-64-v3`, the `avx2` level), set explicitly with
//! `--target`, so that nothing is detected from the host; [`compile`] checks the flags in the
//! engine section of the output.
//!
//! The execution counts are taken by callgrind on `wasmtime run` of the `.cwasm` with the
//! differential method of [`crate::bench`] (`K` calls minus none). Valgrind sees the code of
//! the module as anonymous code (`ob=???`) at the address wasmtime mapped it to; the perf map
//! that `wasmtime run --profile=perfmap` writes (`/tmp/perf-<pid>.map`) gives the address of
//! every function, and with the symbols of the `.cwasm` the load address of its `.text`
//! ([`load_address`]). [`rebase`] turns the counts of that range into counts of the `.cwasm`
//! itself, which `objdump` and `llvm-mca` then read as they read a native binary
//! ([`crate::mca`]), on the models of `avx2` (`znver3`, `alderlake`). Callgrind collects only
//! inside the calls into the module ([`COLLECT_IN`]), without the host functions of WASI and
//! the per-thread set-up of the trap handler ([`NOT_COLLECTED`]).
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, anyhow, bail};

use crate::mca::Counts;

/// The pinned wasmtime (and with it Cranelift) version.
pub const WASMTIME_VERSION: &str = "50.0.1";

/// The whole line that the pinned release binary prints for `wasmtime --version` (its commit and
/// date): another build of the same version has other libcalls and does not pass.
pub const WASMTIME_VERSION_LINE: &str = "wasmtime 50.0.1 (c307ec81d 2026-10-29)";

/// The shared Cranelift settings of the pinned translation that the engine section of a
/// `.cwasm` must hold (`-O opt-level=2` is Cranelift's `speed`).
pub const SHARED_SETTINGS: [(&str, &str); 2] = [
    ("opt_level", "speed"),
    ("regalloc_algorithm", "backtracking"),
];

/// The serialized tunables of wasmtime 50.0.1 that follow the ISA flags in the engine section,
/// with `-C inlining=n` (the byte at offset 32 is 4; `-C inlining=y` writes 0 there) and the
/// defaults of every other tunable. A change of any of them changes the translation.
pub const TUNABLES: &str = "01028080808010808080108080808008000001000001000101010100000001010432d00f0100000080808080108080801080808080080001000100fffbafe8c001";

/// The target triple of the translation (never the host's).
pub const TARGET: &str = "x86_64-unknown-linux-gnu";

/// The Cranelift ISA flags: those of `x86-64-v3` (the `avx2` level of the native builds,
/// `-C target-cpu=x86-64-v3`) on, every feature above it off.
pub const ISA_FLAGS: [(&str, bool); 20] = [
    ("has_sse3", true),
    ("has_ssse3", true),
    ("has_cmpxchg16b", true),
    ("has_sse41", true),
    ("has_sse42", true),
    ("has_avx", true),
    ("has_avx2", true),
    ("has_fma", true),
    ("has_popcnt", true),
    ("has_bmi1", true),
    ("has_bmi2", true),
    ("has_lzcnt", true),
    ("has_avx_vnni", false),
    ("has_avx512bitalg", false),
    ("has_avx512dq", false),
    ("has_avx512vl", false),
    ("has_avx512vbmi", false),
    ("has_avx512f", false),
    ("has_avx512vnni", false),
    ("has_apx", false),
];

/// The pinned translation in words, for the records (`block_counts` of the level header: a
/// record of another translation is not merged into the results of this one).
#[must_use]
pub fn translation() -> String {
    let off: Vec<&str> = ISA_FLAGS
        .iter()
        .filter(|(_, on)| !on)
        .map(|(name, _)| *name)
        .collect();
    format!(
        "--target {TARGET}, opt-level 2, regalloc backtracking, no inlining, the ISA flags of x86-64-v3 on and {} off",
        off.join(" ")
    )
}

/// The arguments of `wasmtime compile` (before the module).
#[must_use]
pub fn compile_args() -> Vec<String> {
    let isa = ISA_FLAGS
        .iter()
        .map(|(name, on)| format!("cranelift-{name}={on}"))
        .collect::<Vec<_>>()
        .join(",");
    [
        "compile",
        "--target",
        TARGET,
        "-C",
        "compiler=cranelift",
        "-C",
        "inlining=n",
        "-O",
        "opt-level=2",
        "-O",
        "regalloc-algorithm=backtracking",
        "-C",
        &isa,
    ]
    .iter()
    .map(ToString::to_string)
    .collect()
}

/// A Cranelift setting of the engine section: an enumeration, a number or a flag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Setting {
    /// An enumeration setting (`opt_level` = `speed`).
    Enum(String),
    /// A numeric setting.
    Num(u8),
    /// A boolean setting.
    Bool(bool),
}

/// The engine section (`.wasmtime.engine`) of a `.cwasm`: the target, the shared and the ISA
/// settings of Cranelift by name, and the serialized tunables that follow them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Engine {
    /// The compiler version field (`50`).
    pub version: String,
    /// The target triple.
    pub target: String,
    /// The shared settings.
    pub shared: BTreeMap<String, Setting>,
    /// The ISA settings.
    pub isa: BTreeMap<String, Setting>,
    /// The bytes after the ISA settings.
    pub tunables: Vec<u8>,
}

/// Parses the engine section of wasmtime 50 (postcard: a tag byte, the version and the target
/// as strings, then the shared and the ISA settings, each a count and `<name> <kind> <value>`
/// with the kinds 0 enumeration (a string), 1 number (a byte) and 2 flag (a byte), then the
/// tunables). `None` if the bytes do not have that form.
#[must_use]
pub fn parse_engine(bytes: &[u8]) -> Option<Engine> {
    struct Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }
    impl Reader<'_> {
        fn byte(&mut self) -> Option<u8> {
            let b = *self.bytes.get(self.at)?;
            self.at += 1;
            Some(b)
        }
        fn varint(&mut self) -> Option<usize> {
            let mut v = 0usize;
            for shift in (0..35).step_by(7) {
                let b = self.byte()?;
                v |= usize::from(b & 0x7f) << shift;
                if b < 0x80 {
                    return Some(v);
                }
            }
            None
        }
        fn string(&mut self) -> Option<String> {
            let n = self.varint()?;
            let s = self.bytes.get(self.at..self.at.checked_add(n)?)?;
            self.at += n;
            String::from_utf8(s.to_vec()).ok()
        }
        fn settings(&mut self) -> Option<BTreeMap<String, Setting>> {
            let n = self.varint()?;
            let mut out = BTreeMap::new();
            for _ in 0..n {
                let name = self.string()?;
                let value = match self.byte()? {
                    0 => Setting::Enum(self.string()?),
                    1 => Setting::Num(self.byte()?),
                    2 => Setting::Bool(match self.byte()? {
                        0 => false,
                        1 => true,
                        _ => return None,
                    }),
                    _ => return None,
                };
                out.insert(name, value);
            }
            Some(out)
        }
    }
    let mut r = Reader { bytes, at: 0 };
    r.byte()?;
    let version = r.string()?;
    let target = r.string()?;
    let shared = r.settings()?;
    let isa = r.settings()?;
    Some(Engine {
        version,
        target,
        shared,
        isa,
        tunables: bytes.get(r.at..)?.to_vec(),
    })
}

/// The bytes of the section `.wasmtime.engine` of `cwasm` (`objcopy`).
///
/// # Errors
/// `objcopy` cannot run or the file has no such section.
#[allow(
    clippy::large_stack_frames,
    reason = "std::process::Command is large; xtask is a host tool"
)]
pub fn engine_section(cwasm: &Path) -> anyhow::Result<Vec<u8>> {
    let out = cwasm.with_extension("engine");
    let status = Command::new("objcopy")
        .args(["-O", "binary", "--only-section=.wasmtime.engine"])
        .arg(cwasm)
        .arg(&out)
        .status()
        .context("cannot run objcopy")?;
    if !status.success() {
        bail!("objcopy cannot read {}", cwasm.display());
    }
    let bytes = std::fs::read(&out)?;
    let _ = std::fs::remove_file(&out);
    if bytes.is_empty() {
        bail!("{} has no section .wasmtime.engine", cwasm.display());
    }
    Ok(bytes)
}

/// Every difference of an engine section from the pinned translation: the target, the shared
/// settings of [`SHARED_SETTINGS`], every flag of [`ISA_FLAGS`] and the tunables ([`TUNABLES`],
/// which hold `-C inlining=n`).
#[must_use]
pub fn engine_differences(e: &Engine) -> Vec<String> {
    let mut out = Vec::new();
    if e.target != TARGET {
        out.push(format!("the target is {}, {TARGET} is pinned", e.target));
    }
    for (name, want) in SHARED_SETTINGS {
        let got = e.shared.get(name);
        if got != Some(&Setting::Enum(want.to_string())) {
            out.push(format!("the setting {name} is {got:?}, {want} is pinned"));
        }
    }
    for (name, on) in ISA_FLAGS {
        let got = e.isa.get(name);
        if got != Some(&Setting::Bool(on)) {
            out.push(format!(
                "the Cranelift flag {name} is {got:?}, {on} is pinned"
            ));
        }
    }
    let hex = e.tunables.iter().fold(String::new(), |mut h, b| {
        let _ = write!(h, "{b:02x}");
        h
    });
    if hex != TUNABLES {
        out.push(format!(
            "the tunables are {hex}, the pinned translation (inlining off) has {TUNABLES}"
        ));
    }
    out
}

/// Compiles `wasm` to `cwasm` with the pinned translation and checks the ISA flags and the
/// target in the output.
///
/// # Errors
/// wasmtime is missing, has another version, fails, or the output has other flags.
#[allow(
    clippy::large_stack_frames,
    reason = "std::process::Command is large; xtask is a host tool"
)]
pub fn compile(wasm: &Path, cwasm: &Path) -> anyhow::Result<()> {
    let out = Command::new("wasmtime")
        .arg("--version")
        .output()
        .context("cannot run wasmtime")?;
    let text = String::from_utf8_lossy(&out.stdout);
    if text.trim() != WASMTIME_VERSION_LINE {
        bail!(
            "the release binary `{WASMTIME_VERSION_LINE}` is pinned, found `{}`",
            text.trim()
        );
    }
    println!(
        "==> wasmtime {}  {}",
        compile_args().join(" "),
        wasm.display()
    );
    let status = Command::new("wasmtime")
        .args(compile_args())
        .arg("-o")
        .arg(cwasm)
        .arg(wasm)
        .status()
        .context("cannot run wasmtime compile")?;
    if !status.success() {
        bail!("wasmtime compile failed for {}", wasm.display());
    }
    let engine = parse_engine(&engine_section(cwasm)?)
        .ok_or_else(|| anyhow!("{}: the engine section cannot be read", cwasm.display()))?;
    let differences = engine_differences(&engine);
    if !differences.is_empty() {
        bail!("{}: {}", cwasm.display(), differences.join("; "));
    }
    Ok(())
}

/// The functions of a perf map (`<address> <size> <name>` per line, hexadecimal).
#[must_use]
pub fn parse_perf_map(text: &str) -> Vec<(u64, u64, String)> {
    text.lines()
        .filter_map(|l| {
            let mut parts = l.splitn(3, ' ');
            let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok();
            let address = hex(parts.next()?)?;
            let size = hex(parts.next()?)?;
            Some((address, size, parts.next()?.trim().to_string()))
        })
        .collect()
}

/// The text symbols of an object (`nm`): name -> address.
///
/// # Errors
/// `nm` cannot run.
pub fn symbols(object: &Path) -> anyhow::Result<BTreeMap<String, u64>> {
    let out = Command::new("nm")
        .arg("--defined-only")
        .arg(object)
        .output()
        .context("cannot run nm")?;
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let mut parts = l.splitn(3, ' ');
            let address = u64::from_str_radix(parts.next()?, 16).ok()?;
            let kind = parts.next()?;
            (kind == "t" || kind == "T").then_some(())?;
            Some((parts.next()?.to_string(), address))
        })
        .collect())
}

/// The address the `.text` of the `.cwasm` was loaded at: `perf map address - symbol address`,
/// the same for every function whose name is in both.
///
/// # Errors
/// No function matches, or two give different load addresses.
pub fn load_address(
    map: &[(u64, u64, String)],
    symbols: &BTreeMap<String, u64>,
) -> anyhow::Result<u64> {
    let mut base: Option<u64> = None;
    let mut matched = 0usize;
    for (address, _, name) in map {
        let Some(&offset) = symbols.get(name) else {
            continue;
        };
        let b = address
            .checked_sub(offset)
            .ok_or_else(|| anyhow!("{name} is mapped below its offset"))?;
        if base.is_some_and(|x| x != b) {
            bail!(
                "{name} gives the load address {b:#x}, another function {:#x}",
                base.unwrap_or(0)
            );
        }
        base = Some(b);
        matched += 1;
    }
    if matched == 0 {
        bail!("no function of the perf map is a symbol of the .cwasm");
    }
    base.ok_or_else(|| anyhow!("no load address"))
}

/// The counts of the anonymous code in `[base, base + size)` (callgrind's `???`) as counts of
/// `object` at `address - base`; every other count (the libcalls of wasmtime and the libc
/// functions they call, the host functions of WASI) is kept as it is.
#[must_use]
pub fn rebase(counts: Counts, base: u64, size: u64, object: &str) -> Counts {
    let inside = |a: u64| a >= base && a < base + size;
    let mut out = Counts {
        deducted: counts.deducted,
        plt: counts.plt,
        ..Counts::default()
    };
    for ((ob, address), n) in counts.instructions {
        let key = if ob == "???" && inside(address) {
            (object.to_string(), address - base)
        } else {
            (ob, address)
        };
        *out.instructions.entry(key).or_default() += n;
    }
    for ((ob, from, to), n) in counts.jumps {
        let key = if ob == "???" && inside(from) {
            let to = if inside(to) { to - base } else { to };
            (object.to_string(), from - base, to)
        } else {
            (ob, from, to)
        };
        *out.jumps.entry(key).or_default() += n;
    }
    out
}

/// The function of wasmtime that every call into the module runs inside: callgrind collects
/// only there (`--toggle-collect`), so the counts hold the code of the module, the libcalls of
/// wasmtime it calls (`memory.copy`, `memory.fill`, ...) with the libc functions behind them, and
/// the host functions of WASI, but not the start-up of `wasmtime run`, whose instructions differ
/// from run to run by a few thousand (hash seeds, the randomized address space) and would stay
/// in the difference as noise.
pub const COLLECT_IN: &str = "wasmtime::runtime::vm::traphandlers::catch_traps*";

/// The functions inside [`COLLECT_IN`] that are not collected (a second `--toggle-collect`
/// turns collection off for their extent): the host functions of WASI (the harness's
/// arguments, output and exit, the same in both runs), and the per-thread set-up of the trap
/// handler (`tls::raw::replace`: its first use registers a thread-local destructor, whose
/// `calloc` takes another path from run to run with the state of the heap). The libcalls of
/// wasmtime that the module calls stay collected.
pub const NOT_COLLECTED: [&str; 2] = [
    "<wasmtime::runtime::func::HostFunc>::array_call_trampoline*",
    "wasmtime::runtime::vm::traphandlers::tls::raw::replace*",
];

/// The size of the `.text` section of `object` (`objdump -h`).
///
/// # Errors
/// `objdump` cannot run or the object has no `.text`.
pub fn text_size(object: &Path) -> anyhow::Result<u64> {
    let out = Command::new("objdump")
        .arg("-h")
        .arg(object)
        .output()
        .context("cannot run objdump")?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| {
            let mut parts = l.split_whitespace();
            parts.next()?;
            (parts.next()? == ".text").then_some(())?;
            u64::from_str_radix(parts.next()?, 16).ok()
        })
        .ok_or_else(|| anyhow!("{} has no .text", object.display()))
}

const USAGE: &str = "usage: cargo xtask wasm-cycles [--repeat] [--platform P --level L] <entry>...";

/// `cargo xtask wasm-cycles [--repeat] <entry>...`: the simulated cycles per sample of the
/// `simd128` entries, ours and the judged comparison, on `znver3` and `alderlake`; with
/// `--repeat` every entry is measured twice and the run fails unless both are bit-equal.
/// `--platform P --level L` measures exact entries of a native level the same way (the
/// reproduction check of the `llvm-mca` build, `costas` at `neon`).
///
/// # Errors
/// No entry, or a tool that fails.
#[allow(
    clippy::large_stack_frames,
    clippy::too_many_lines,
    reason = "std::process::Command and the plan table are large; one table of both rounds; xtask is a host tool"
)]
pub fn run(root: &Path, args: &[&str]) -> anyhow::Result<bool> {
    let mut repeat = false;
    let (mut platform, mut level) = ("wasm32".to_string(), "simd128".to_string());
    let mut entries: Vec<String> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match *a {
            "--repeat" => repeat = true,
            "--platform" => platform = it.next().ok_or_else(|| anyhow!("{USAGE}"))?.to_string(),
            "--level" => level = it.next().ok_or_else(|| anyhow!("{USAGE}"))?.to_string(),
            other if other.starts_with("--") => bail!("{USAGE}"),
            other => entries.push(other.to_string()),
        }
    }
    if entries.is_empty() {
        bail!("{USAGE}");
    }
    let models = crate::mca::models(&level).ok_or_else(|| anyhow!("no models of {level}"))?;
    let plan = crate::bench::PLANS
        .iter()
        .find(|p| p.platform == platform && p.level == level)
        .ok_or_else(|| anyhow!("no level {platform} {level}"))?;
    let profiler = crate::bench::Profiler::of(plan).ok_or_else(|| anyhow!("no profiler"))?;
    let rounds = if repeat { 2 } else { 1 };
    let mut results: Vec<Vec<(String, String)>> = Vec::new();
    let mut table = String::new();
    let _ = writeln!(
        table,
        "{:<20} {:<10} {:>9} {:>9} {:>6} {:>8} {:>8} {:>8} {:>8}  comparison",
        "entry", "model", "ours", "other", "ratio", "ours ins", "oth ins", "cov.", "lea"
    );
    for round in 0..rounds {
        let mut lines = Vec::new();
        for (kernel, e) in crate::bench::profiles(
            root,
            &platform,
            &level,
            &entries,
            profiler,
            &crate::families::Build::All,
        )? {
            let e = e.with_context(|| kernel.clone())?;
            let ours = crate::mca::profile(&e.ours, crate::mca::CycleMode::WholeLoop, e.calls)?;
            let other = crate::mca::profile(&e.other, crate::mca::CycleMode::WholeLoop, e.calls)?;
            for cpu in [models.reference, models.counter] {
                let o = crate::mca::simulate(&ours, e.samples, models.triple, cpu)?;
                let t = crate::mca::simulate(&other, e.samples, models.triple, cpu)?;
                let row = format!(
                    "{:<20} {:<10} {:>9.2} {:>9.2} {:>6.2} {:>8.2} {:>8.2} {:>7.1}% {:>4}/{:<3}  {}",
                    kernel,
                    cpu,
                    o.cycles_per_sample,
                    t.cycles_per_sample,
                    o.cycles_per_sample / t.cycles_per_sample,
                    o.instructions_per_sample,
                    t.instructions_per_sample,
                    100.0 * o.coverage.min(t.coverage),
                    o.moves_as_lea,
                    t.moves_as_lea,
                    e.compared_with
                );
                if !o.rejected.is_empty() || !t.rejected.is_empty() {
                    eprintln!("{kernel} {cpu}: rejected {:?} {:?}", o.rejected, t.rejected);
                }
                if round == 0 {
                    table.push_str(&row);
                    table.push('\n');
                }
                // The full-precision values of the comparison of the two rounds.
                lines.push((
                    format!("{kernel} {cpu}"),
                    format!(
                        "{:?} {:?} {:?} {:?} counts {} {}",
                        o.cycles_per_sample,
                        t.cycles_per_sample,
                        o.instructions_per_sample,
                        t.instructions_per_sample,
                        e.ours.instructions.len(),
                        e.other.instructions.len()
                    ),
                ));
            }
        }
        results.push(lines);
    }
    println!(
        "\ncycles, {platform} {level} (llvm-mca whole-loop; reference model {}, counter-model {}{}):",
        models.reference,
        models.counter,
        if level == "simd128" {
            format!(
                "; Cranelift {WASMTIME_VERSION} ahead of time to x86-64-v3, callgrind on wasmtime run"
            )
        } else {
            String::new()
        }
    );
    print!("{table}");
    if repeat {
        let equal = results.first() == results.get(1);
        println!(
            "\nrepeat: {}",
            if equal {
                "both runs bit-equal".to_string()
            } else {
                format!("DIFFERENT\n{:#?}\n{:#?}", results.first(), results.get(1))
            }
        );
        return Ok(equal);
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_load_address_comes_from_the_perf_map_and_the_symbols() {
        let map = parse_perf_map("0x893f000 31 loop\n0x893f040 2d wasm[0]::function[1]\n");
        let symbols: BTreeMap<String, u64> = [("wasm[0]::function[1]".to_string(), 0x40)]
            .into_iter()
            .collect();
        assert_eq!(load_address(&map, &symbols).unwrap(), 0x0893_f000);
    }

    #[test]
    fn the_anonymous_code_becomes_code_of_the_cwasm() {
        let mut c = Counts::default();
        c.instructions.insert(("???".into(), 0x1010), 5);
        c.instructions.insert(("???".into(), 0x9000), 1);
        c.jumps.insert(("???".into(), 0x1020, 0x1010), 4);
        let r = rebase(c, 0x1000, 0x100, "m.cwasm");
        assert_eq!(r.instructions.get(&("m.cwasm".into(), 0x10)), Some(&5));
        assert_eq!(r.instructions.get(&("???".into(), 0x9000)), Some(&1));
        assert_eq!(r.jumps.get(&("m.cwasm".into(), 0x20, 0x10)), Some(&4));
    }

    /// `<len><bytes>` of a short string.
    fn string(out: &mut Vec<u8>, s: &str) {
        out.push(u8::try_from(s.len()).unwrap());
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn the_engine_section_is_read_by_name_and_checked() {
        // A section of the pinned translation: tag, version, target, three shared settings,
        // the ISA flags, the tunables.
        let mut b = vec![0u8];
        string(&mut b, "50");
        string(&mut b, TARGET);
        b.push(3);
        for (name, value) in [
            ("regalloc_algorithm", "backtracking"),
            ("opt_level", "speed"),
        ] {
            string(&mut b, name);
            b.push(0);
            string(&mut b, value);
        }
        string(&mut b, "probestack_size_log2");
        b.extend_from_slice(&[1, 12]);
        b.push(u8::try_from(ISA_FLAGS.len()).unwrap());
        for (name, on) in ISA_FLAGS {
            string(&mut b, name);
            b.extend_from_slice(&[2, u8::from(on)]);
        }
        for k in (0..TUNABLES.len()).step_by(2) {
            b.push(u8::from_str_radix(&TUNABLES[k..k + 2], 16).unwrap());
        }
        let e = parse_engine(&b).unwrap();
        assert_eq!((e.version.as_str(), e.target.as_str()), ("50", TARGET));
        assert_eq!(
            e.shared.get("probestack_size_log2"),
            Some(&Setting::Num(12))
        );
        assert_eq!(engine_differences(&e), Vec::<String>::new());
        // Another opt level, an AVX-512 flag and inlining (the tunable byte 32) are found.
        let mut other = e.clone();
        other
            .shared
            .insert("opt_level".into(), Setting::Enum("none".into()));
        other.isa.insert("has_avx512f".into(), Setting::Bool(true));
        if let Some(t) = other.tunables.get_mut(32) {
            *t = 0;
        }
        assert_eq!(engine_differences(&other).len(), 3);
        assert!(parse_engine(&b[..20]).is_none());
    }
}
