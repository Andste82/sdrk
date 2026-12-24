//! Command dispatch and the commands that spawn `cargo`.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::path::Path;
use std::process::Command;

use anyhow::{Context, bail};

use crate::layers;
use crate::scan::Finding;

const USAGE: &str = "usage: cargo xtask <check [layers|heap|global-state|names|cycles [--results DIR] [--partial]|own-code|docs|agents|issues [--online]] | bare-metal | features | schema [--check] | release-check <version> | test-all | emu [options] | count --platform cortex-m4 | measure <kernel> [options] | vectorize [--level L]... [--check] [--write] [--reuse] | results <merge|compare|repro> ... | sde-cpuid <sse2|sse4.2> <file> | wasm-pkg [--relaxed] | wasm-test [--env e] [--variant v] | harvest <list|check|refs|size> ...>";

/// The bare-metal target used to prove that heap-free crates need no allocator.
pub const BARE_METAL_TARGET: &str = "thumbv7em-none-eabihf";

/// `cargo xtask check issues [--online]`: the waivers name their issues (offline the form,
/// online also that each issue is open).
///
/// # Errors
/// Fails on an unknown option, a file that cannot be read, or `gh` failing.
#[inline(never)]
fn check_issues(root: &Path, rest: &[&str]) -> anyhow::Result<bool> {
    let online = match rest {
        [] => false,
        ["--online"] => true,
        _ => bail!("usage: cargo xtask check issues [--online]"),
    };
    Ok(print_findings(
        "issues",
        &crate::issues::check(root, online)?,
    ))
}

/// Runs a command line. Returns `Ok(true)` on success and `Ok(false)` if a check found violations.
///
/// # Errors
/// Fails on unknown commands or if a tool cannot be run.
pub fn run(root: &Path, args: &[String]) -> anyhow::Result<bool> {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["check"] => check_all(root),
        ["check", "layers"] => Ok(print_findings("layers", &layers::check_layers(root)?)),
        ["check", "heap"] => Ok(print_findings("heap", &layers::check_heap(root)?)),
        ["check", "global-state"] => Ok(print_findings(
            "global-state",
            &layers::check_global_state(root)?,
        )),
        ["check", "names"] => Ok(print_findings("names", &crate::names::check_names(root)?)),
        ["check", "cycles", rest @ ..] => Ok(print_findings(
            "cycles",
            &crate::cycle_gate::check(root, &crate::cycle_gate::Options::parse(rest)?)?,
        )),
        ["check", "docs"] => check_docs(root),
        ["check", "agents"] => Ok(print_findings("agents", &crate::agents::check(root)?)),
        ["check", "own-code"] => Ok(print_findings("own-code", &crate::own_code::check(root)?)),
        ["check", "issues", rest @ ..] => check_issues(root, rest),
        ["bare-metal"] => bare_metal(root),
        ["features"] => facade_features(root),
        ["schema"] => schema(root, false),
        ["schema", "--check"] => schema(root, true),
        ["release-check", rest @ ..] => crate::release::run(root, rest),
        ["test-all"] => test_all(root),
        ["emu", rest @ ..] => crate::emu::run(root, rest),
        ["count", rest @ ..] => crate::count::run(root, rest),
        ["measure", rest @ ..] => crate::measure::run(root, rest),
        ["wasm-cycles", rest @ ..] => crate::cranelift::run(root, rest),
        ["vectorize", rest @ ..] => crate::vectorize::run(root, rest),
        ["results", rest @ ..] => crate::cycle_results::run(rest),
        ["sde-cpuid", level, path] => crate::bench::write_cpuid(level, Path::new(path)),
        ["wasm-pkg", rest @ ..] => crate::wasm::wasm_pkg(root, rest),
        ["wasm-test", rest @ ..] => crate::wasm::wasm_test(root, rest),
        ["harvest", rest @ ..] => crate::harvest::run(root, rest),
        _ => bail!("{USAGE}"),
    }
}

/// Prints findings to stderr, one line each; `true` if there are none.
#[must_use]
pub fn print_findings(name: &str, findings: &[Finding]) -> bool {
    for finding in findings {
        eprintln!("{finding}");
    }
    if findings.is_empty() {
        println!("check {name}: ok");
    } else {
        eprintln!("check {name}: {} violation(s)", findings.len());
    }
    findings.is_empty()
}

/// Prints the findings of a part that reports only: links and the index in full, the
/// references (thousands until the restructure has rewritten them) by kind; `cargo xtask
/// harvest refs` lists them.
fn report_only(part: &str, findings: &[Finding]) {
    if part == "references" {
        let mut by_kind: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for f in findings {
            let kind = f.message.rsplit_once(" (").map_or("", |(_, k)| k);
            let kind = kind.split(')').next().unwrap_or("");
            *by_kind.entry(kind.to_string()).or_default() += 1;
        }
        for (kind, n) in by_kind {
            println!("docs ({part}, report only): {n} x {kind}");
        }
    } else {
        for finding in findings {
            println!("{finding}");
        }
    }
    println!(
        "check docs ({part}, report only): {} finding(s)",
        findings.len()
    );
}

fn check_all(root: &Path) -> anyhow::Result<bool> {
    let mut ok = print_findings("layers", &layers::check_layers(root)?);
    ok &= print_findings("heap", &layers::check_heap(root)?);
    ok &= print_findings("global-state", &layers::check_global_state(root)?);
    ok &= print_findings("names", &crate::names::check_names(root)?);
    ok &= print_findings(
        "cycles",
        &crate::cycle_gate::check(root, &crate::cycle_gate::Options::default())?,
    );
    ok &= print_findings("own-code", &crate::own_code::check(root)?);
    // The form of the waivers; that their issues are open is `check issues --online` (CI).
    ok &= print_findings("issues", &crate::issues::check(root, false)?);
    ok &= print_findings("agents", &crate::agents::check(root)?);
    ok &= check_docs(root)?;
    Ok(ok)
}

fn cargo() -> Command {
    Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

fn run_step(label: &str, mut cmd: Command, root: &Path) -> anyhow::Result<bool> {
    println!("==> {label}");
    let status = cmd
        .current_dir(root)
        .status()
        .with_context(|| format!("cannot run `{label}`"))?;
    if !status.success() {
        eprintln!("xtask: `{label}` failed");
    }
    Ok(status.success())
}

/// Path of the committed pipeline schema.
fn schema_path(root: &Path) -> std::path::PathBuf {
    root.join("schema").join("sdrk-pipeline-v1.json")
}

/// `schema`: writes `schema/sdrk-pipeline-v1.json` from the block descriptions; with
/// `--check` only compares it with the committed file.
fn schema(root: &Path, check: bool) -> anyhow::Result<bool> {
    let text = sdrk_pipeline::Registry::standard().json_schema_text();
    let path = schema_path(root);
    if check {
        let committed = std::fs::read_to_string(&path).unwrap_or_default();
        // The file may have CRLF endings on a checkout without `.gitattributes`.
        let same = committed.replace("\r\n", "\n") == text;
        if same {
            println!("schema: ok");
        } else {
            eprintln!(
                "schema: {} is out of date; run `cargo xtask schema`",
                path.display()
            );
        }
        return Ok(same);
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    std::fs::write(&path, &text).with_context(|| format!("cannot write {}", path.display()))?;
    println!("schema: wrote {}", path.display());
    Ok(true)
}

fn check_docs(root: &Path) -> anyhow::Result<bool> {
    // docs/rules.md names no decision: each rule states its whole content.
    let rules = print_findings("docs (rules)", &crate::rules_doc::check(root)?);
    // The parts of the restructure of the documents, report only until its last step: their
    // findings do not fail.
    for (part, findings) in crate::docs_check::check(root)? {
        report_only(part, &findings);
    }
    let mut cmd = cargo();
    cmd.args(["doc", "--workspace", "--no-deps"])
        .env("RUSTDOCFLAGS", "-D warnings");
    let doc = run_step(
        "cargo doc --workspace --no-deps (RUSTDOCFLAGS=-D warnings)",
        cmd,
        root,
    )?;
    Ok(rules && doc)
}

/// `bare-metal`: every heap-free crate without its default features, and the facade with its
/// default features, for [`BARE_METAL_TARGET`].
fn bare_metal(root: &Path) -> anyhow::Result<bool> {
    let crates = layers::heap_free_crates(root)?;
    let mut ok = true;
    for name in crates {
        ok &= bare_metal_build(root, &name, &["--no-default-features"])?;
    }
    for name in layers::facade_crates(root)? {
        ok &= bare_metal_build(root, &name, &[])?;
    }
    Ok(ok)
}

fn bare_metal_build(root: &Path, name: &str, flags: &[&str]) -> anyhow::Result<bool> {
    let mut cmd = cargo();
    cmd.args(["build", "--target", BARE_METAL_TARGET, "-p", name])
        .args(flags);
    let label = format!(
        "cargo build --target {BARE_METAL_TARGET} -p {name} {}",
        flags.join(" ")
    );
    let passed = run_step(label.trim_end(), cmd, root)?;
    if !passed {
        eprintln!("xtask: if the target is missing, run `rustup target add {BARE_METAL_TARGET}`");
    }
    Ok(passed)
}

/// `features`: the facade builds with every one of its features alone (without the default
/// features), without any feature and with its default features, for the host.
fn facade_features(root: &Path) -> anyhow::Result<bool> {
    let mut ok = true;
    for (name, features) in layers::facade_features(root)? {
        let mut sets: Vec<Vec<&str>> = vec![vec!["--no-default-features"], vec![]];
        for feature in &features {
            sets.push(vec!["--no-default-features", "--features", feature]);
        }
        for flags in sets {
            let mut cmd = cargo();
            cmd.args(["build", "-p", &name]).args(&flags);
            let label = format!("cargo build -p {name} {}", flags.join(" "));
            ok &= run_step(label.trim_end(), cmd, root)?;
        }
    }
    Ok(ok)
}

/// `test-all`: the commands of R048, the tests of the WebAssembly package when Node.js is
/// present, and the tier 1 emulator run (`emu --tier 1`).
fn test_all(root: &Path) -> anyhow::Result<bool> {
    let steps: [(&str, &[&str]); 3] = [
        (
            "cargo fmt --all -- --check",
            &["fmt", "--all", "--", "--check"],
        ),
        (
            "cargo clippy --workspace --all-targets --all-features -- -D warnings",
            &[
                "clippy",
                "--workspace",
                "--all-targets",
                "--all-features",
                "--",
                "-D",
                "warnings",
            ],
        ),
        (
            "cargo test --workspace --all-features",
            &["test", "--workspace", "--all-features"],
        ),
    ];
    let mut ok = true;
    for (label, args) in steps {
        let mut cmd = cargo();
        cmd.args(args);
        ok &= run_step(label, cmd, root)?;
    }
    ok &= check_all(root)?;
    ok &= bare_metal(root)?;
    ok &= facade_features(root)?;
    ok &= wasm_package_tests(root)?;
    println!("==> cargo xtask emu --tier 1");
    ok &= crate::emu::run(root, &["--tier", "1"])?;
    Ok(ok)
}

/// The WebAssembly package and its JavaScript tests, if Node.js is installed.
fn wasm_package_tests(root: &Path) -> anyhow::Result<bool> {
    let Some(path) = std::env::var_os("PATH") else {
        return Ok(true);
    };
    let Some(node) = crate::wasm::find_program("node", &path) else {
        println!("==> wasm-pkg tests skipped: node is not in PATH");
        return Ok(true);
    };
    println!("==> cargo xtask wasm-pkg");
    if !crate::wasm::wasm_pkg(root, &[])? {
        return Ok(false);
    }
    let mut cmd = Command::new(node);
    cmd.args(["--test", "crates/sdrk-js/js-tests/*.test.mjs"]);
    run_step("node --test crates/sdrk-js/js-tests", cmd, root)
}
