//! Negative tests: every check must fail on a small fake workspace that breaks its rule,
//! and pass on the same workspace without the violation.

#![allow(clippy::expect_used)]
use std::fs;
use std::path::Path;

use tempfile::TempDir;
use xtask::layers::{check_global_state, check_heap, check_layers};

/// One crate of a fake workspace: (directory, name, layer of its manifest, dependencies as
/// `name = { path = ... }` lines, lib.rs).
struct Krate<'a> {
    dir: &'a str,
    name: &'a str,
    layer: &'a str,
    deps: &'a str,
    lib: &'a str,
}

/// A fake workspace of `crates`, with the manifests outside the workspace that `check layers`
/// reads (an empty `benches` workspace, the fuzz crate, an empty `targets/`).
fn workspace(crates: &[Krate<'_>]) -> TempDir {
    let tmp = bare_workspace(crates);
    write(
        tmp.path(),
        "benches/Cargo.toml",
        "[workspace]\nresolver = \"3\"\nmembers = []\n",
    );
    write(
        tmp.path(),
        FUZZ,
        "[package]\nname = \"fuzz\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[package.metadata.sdrk]\nlayer = \"app\"\n\n[workspace]\n",
    );
    write(tmp.path(), "crates/sdrk-pipeline/fuzz/src/lib.rs", "");
    fs::create_dir_all(tmp.path().join("targets")).expect("mkdir");
    tmp
}

const FUZZ: &str = "crates/sdrk-pipeline/fuzz/Cargo.toml";

/// The workspace of `crates` alone.
fn bare_workspace(crates: &[Krate<'_>]) -> TempDir {
    let tmp = TempDir::new().expect("tempdir");
    let members: Vec<String> = crates.iter().map(|c| format!("\"{}\"", c.dir)).collect();
    write(
        tmp.path(),
        "Cargo.toml",
        &format!(
            "[workspace]\nresolver = \"3\"\nmembers = [{}]\n",
            members.join(", ")
        ),
    );
    for c in crates {
        let manifest = format!(
            "[package]\nname = \"{}\"\nversion = \"0.0.1\"\nedition = \"2024\"\n\n[package.metadata.sdrk]\nlayer = \"{}\"\n\n[dependencies]\n{}\n",
            c.name, c.layer, c.deps
        );
        write(tmp.path(), &format!("{}/Cargo.toml", c.dir), &manifest);
        write(tmp.path(), &format!("{}/src/lib.rs", c.dir), c.lib);
    }
    tmp
}

fn write(root: &Path, rel: &str, content: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    fs::write(path, content).expect("write");
}

const DEVICE: &str = "crates/sdrk-io";
const CORE: &str = "crates/sdrk-core";

fn device(deps: &str) -> Krate<'_> {
    Krate {
        dir: DEVICE,
        name: "sdrk-io",
        layer: "io",
        deps,
        lib: "#![no_std]\n",
    }
}

fn core<'a>(deps: &'a str, lib: &'a str) -> Krate<'a> {
    Krate {
        dir: CORE,
        name: "sdrk-core",
        layer: "core",
        deps,
        lib,
    }
}

#[test]
fn layers_accepts_correct_direction() {
    let ws = workspace(&[
        device(""),
        core("sdrk-io = { path = \"../sdrk-io\" }", "#![no_std]\n"),
    ]);
    assert_eq!(check_layers(ws.path()).expect("run"), []);
}

#[test]
fn layers_rejects_device_depending_on_core() {
    let ws = workspace(&[
        device("sdrk-core = { path = \"../sdrk-core\" }"),
        core("", "#![no_std]\n"),
    ]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("sdrk-io"));
}

fn proto(deps: &str) -> Krate<'_> {
    Krate {
        dir: "crates/sdrk-proto",
        name: "sdrk-proto",
        layer: "proto",
        deps,
        lib: "#![no_std]\n",
    }
}

#[test]
fn layers_accepts_proto_on_device() {
    let ws = workspace(&[device(""), proto("sdrk-io = { path = \"../sdrk-io\" }")]);
    assert_eq!(check_layers(ws.path()).expect("run"), []);
}

#[test]
fn layers_rejects_core_depending_on_proto() {
    let ws = workspace(&[
        device(""),
        core(
            "sdrk-io = { path = \"../sdrk-io\" }\nsdrk-proto = { path = \"../sdrk-proto\" }",
            "#![no_std]\n",
        ),
        proto("sdrk-io = { path = \"../sdrk-io\" }"),
    ]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("sdrk-core"));
    assert!(findings[0].message.contains("sdrk-proto"));
}

#[test]
fn layers_rejects_io_depending_on_proto() {
    let io = Krate {
        dir: "crates/sdrk-io-files",
        name: "sdrk-io-files",
        layer: "io-impl",
        deps: "sdrk-io = { path = \"../sdrk-io\" }\nsdrk-proto = { path = \"../sdrk-proto\" }",
        lib: "",
    };
    let ws = workspace(&[device(""), proto("sdrk-io = { path = \"../sdrk-io\" }"), io]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("sdrk-io-files"));
    assert!(findings[0].message.contains("sdrk-proto"));
}

#[test]
fn layers_rejects_proto_depending_on_core() {
    let ws = workspace(&[
        device(""),
        core("sdrk-io = { path = \"../sdrk-io\" }", "#![no_std]\n"),
        proto("sdrk-core = { path = \"../sdrk-core\" }"),
    ]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("crate `sdrk-proto`"));
}

/// A crate of `layer` in `crates/<name>` with the dependencies `deps`.
fn krate<'a>(name: &'a str, layer: &'a str, deps: &'a str) -> Krate<'a> {
    Krate {
        dir: match name {
            "sdrk-kernels" => "crates/sdrk-kernels",
            "sdrk-kernels-simd" => "crates/sdrk-kernels-simd",
            "sdrk-blocks" => "crates/sdrk-blocks",
            "sdrk-pipeline" => "crates/sdrk-pipeline",
            _ => unreachable!("{name}"),
        },
        name,
        layer,
        deps,
        lib: "#![no_std]\n",
    }
}

#[test]
fn layers_rejects_blocks_and_pipeline_depending_on_the_simd_crate() {
    const SIMD: &str = "sdrk-kernels-simd = { path = \"../sdrk-kernels-simd\" }";
    const KERNELS: &str = "sdrk-kernels = { path = \"../sdrk-kernels\" }";
    let through_kernels = workspace(&[
        krate("sdrk-kernels-simd", "kernels-simd", ""),
        krate("sdrk-kernels", "kernels", SIMD),
        krate("sdrk-blocks", "blocks", KERNELS),
        krate("sdrk-pipeline", "pipeline", KERNELS),
    ]);
    assert_eq!(check_layers(through_kernels.path()).expect("run"), []);
    for (name, layer) in [("sdrk-blocks", "blocks"), ("sdrk-pipeline", "pipeline")] {
        let mut crates = vec![
            krate("sdrk-kernels-simd", "kernels-simd", ""),
            krate("sdrk-kernels", "kernels", SIMD),
        ];
        crates.push(krate(name, layer, SIMD));
        let ws = workspace(&crates);
        let findings = check_layers(ws.path()).expect("run");
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert!(
            findings[0].message.contains(&format!("crate `{name}`")),
            "{findings:?}"
        );
        assert!(
            findings[0].message.contains("sdrk-kernels-simd"),
            "{findings:?}"
        );
    }
}

#[test]
fn layers_rejects_reference_feature_in_library_crates() {
    let facade = Krate {
        dir: "crates/sdrk-kernels",
        name: "sdrk-kernels",
        layer: "kernels",
        deps: "sdrk-core = { path = \"../sdrk-core\", features = [\"reference\"] }",
        lib: "#![no_std]\n",
    };
    let core_with_feature = Krate {
        dir: CORE,
        name: "sdrk-core",
        layer: "core",
        deps: "",
        lib: "#![no_std]\n",
    };
    let ws = workspace(&[core_with_feature, facade]);
    // the fake core has no `reference` feature, so cargo metadata would not enforce it; the check must still fail
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("reference"));
}

#[test]
fn layers_reads_the_manifest_not_the_folder() {
    // A device crate in a folder of its own below another one, and a crate of the layer `core`
    // that depends on it: the manifest decides, the edge is allowed.
    let moved = Krate {
        dir: "crates/elsewhere/sdrk-io",
        name: "sdrk-io",
        layer: "io",
        deps: "",
        lib: "#![no_std]\n",
    };
    let ws = workspace(&[
        moved,
        core(
            "sdrk-io = { path = \"../elsewhere/sdrk-io\" }",
            "#![no_std]\n",
        ),
    ]);
    assert_eq!(check_layers(ws.path()).expect("run"), []);
}

#[test]
fn layers_rejects_a_crate_without_a_layer() {
    let ws = workspace(&[device("")]);
    write(
        ws.path(),
        &format!("{DEVICE}/Cargo.toml"),
        "[package]\nname = \"sdrk-io\"\nversion = \"0.0.1\"\nedition = \"2024\"\n",
    );
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0]
            .message
            .contains("has no `[package.metadata.sdrk] layer`")
    );
    // The other checks cannot take a layer from it either.
    assert!(check_heap(ws.path()).is_err());
    assert!(check_global_state(ws.path()).is_err());
}

#[test]
fn layers_rejects_an_unknown_layer() {
    let mut krate = device("");
    krate.layer = "backend";
    let ws = workspace(&[krate]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("layer = \"backend\""));
}

#[test]
fn layers_reads_the_manifests_outside_the_workspace() {
    // The fuzz crate outside the workspace must be `app`.
    let ws = workspace(&[device("")]);
    write(
        ws.path(),
        FUZZ,
        "[package]\nname = \"fuzz\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[package.metadata.sdrk]\nlayer = \"core\"\n\n[workspace]\n",
    );
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("only `app` is allowed there"));
    // A target crate without the key.
    let ws = workspace(&[device("")]);
    write(
        ws.path(),
        "targets/board/Cargo.toml",
        "[package]\nname = \"board\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[workspace]\n",
    );
    write(ws.path(), "targets/board/src/lib.rs", "");
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("crate `board` has no"));
    // A listed manifest that is missing.
    let ws = bare_workspace(&[device("")]);
    fs::create_dir_all(ws.path().join("targets")).expect("mkdir");
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 2, "{findings:?}");
}

#[test]
fn heap_rejects_vec_in_heap_free_crate() {
    let clean = workspace(&[core("", "#![no_std]\npub fn f() {}\n")]);
    assert_eq!(check_heap(clean.path()).expect("run"), []);
    let dirty = workspace(&[core(
        "",
        "#![no_std]\npub fn f() { let v: Vec<u8> = Vec::new(); drop(v); }\n",
    )]);
    assert_ne!(check_heap(dirty.path()).expect("run"), []);
}

#[test]
fn heap_rejects_unsafe_in_the_core_crate_outside_the_stereo_module() {
    let clean = workspace(&[core(
        "",
        "#![no_std]\n#![deny(unsafe_code)]\npub fn f() {}\n",
    )]);
    assert_eq!(check_heap(clean.path()).expect("run"), []);
    let dirty = workspace(&[core(
        "",
        "#![no_std]\n#![deny(unsafe_code)]\n#[allow(unsafe_code)]\npub fn f() -> u8 {\n    unsafe { 1 }\n}\n",
    )]);
    assert_eq!(check_heap(dirty.path()).expect("run").len(), 2);
}

#[test]
fn heap_allows_vec_in_pipeline_crate() {
    let pipeline = Krate {
        dir: "crates/sdrk-pipeline",
        name: "sdrk-pipeline",
        layer: "pipeline",
        deps: "",
        lib: "pub fn f() { let v: Vec<u8> = Vec::new(); drop(v); }\n",
    };
    let ws = workspace(&[pipeline]);
    assert_eq!(check_heap(ws.path()).expect("run"), []);
}

#[test]
fn heap_exempts_out_of_line_test_module_but_not_plain_module() {
    let lib = "#![no_std]\n#[cfg(test)]\nmod tests;\n";
    let ws = workspace(&[core("", lib)]);
    write(
        ws.path(),
        "crates/sdrk-core/src/tests.rs",
        "fn t() { let _v: Vec<u8> = Vec::new(); }\n",
    );
    assert_eq!(check_heap(ws.path()).expect("run"), []);

    let lib = "#![no_std]\nmod plain;\n";
    let ws = workspace(&[core("", lib)]);
    write(
        ws.path(),
        "crates/sdrk-core/src/plain.rs",
        "fn t() { let _v: Vec<u8> = Vec::new(); }\n",
    );
    assert_ne!(check_heap(ws.path()).expect("run"), []);
}

#[test]
fn global_state_rejects_atomic_static() {
    let clean = workspace(&[core(
        "",
        "#![no_std]\npub static TABLE: [u8; 2] = [1, 2];\n",
    )]);
    assert_eq!(check_global_state(clean.path()).expect("run"), []);
    let dirty = workspace(&[core(
        "",
        "#![no_std]\nuse core::sync::atomic::AtomicU32;\nstatic COUNTER: AtomicU32 = AtomicU32::new(0);\n",
    )]);
    assert_ne!(check_global_state(dirty.path()).expect("run"), []);
}

#[test]
fn global_state_ignores_test_code() {
    let lib = "#![no_std]\n#[cfg(test)]\nmod tests {\n    use core::sync::atomic::AtomicU32;\n    static C: AtomicU32 = AtomicU32::new(0);\n}\n";
    let ws = workspace(&[core("", lib)]);
    assert_eq!(check_global_state(ws.path()).expect("run"), []);
}
