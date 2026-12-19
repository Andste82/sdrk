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
    write(
        tmp.path(),
        "crates/pipeline/sdrk-pipeline/fuzz/src/lib.rs",
        "",
    );
    fs::create_dir_all(tmp.path().join("targets")).expect("mkdir");
    tmp
}

const FUZZ: &str = "crates/pipeline/sdrk-pipeline/fuzz/Cargo.toml";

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

const DEVICE: &str = "crates/core/sdrk-device";
const CORE: &str = "crates/core/sdrk-core";

fn device(deps: &str) -> Krate<'_> {
    Krate {
        dir: DEVICE,
        name: "sdrk-device",
        layer: "device",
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
        core(
            "sdrk-device = { path = \"../sdrk-device\" }",
            "#![no_std]\n",
        ),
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
    assert!(findings[0].message.contains("sdrk-device"));
}

fn proto(deps: &str) -> Krate<'_> {
    Krate {
        dir: "crates/proto/sdrk-proto",
        name: "sdrk-proto",
        layer: "proto",
        deps,
        lib: "#![no_std]\n",
    }
}

#[test]
fn layers_accepts_proto_on_device() {
    let ws = workspace(&[
        device(""),
        proto("sdrk-device = { path = \"../../core/sdrk-device\" }"),
    ]);
    assert_eq!(check_layers(ws.path()).expect("run"), []);
}

#[test]
fn layers_rejects_core_depending_on_proto() {
    let ws = workspace(&[
        device(""),
        core(
            "sdrk-device = { path = \"../sdrk-device\" }\nsdrk-proto = { path = \"../../proto/sdrk-proto\" }",
            "#![no_std]\n",
        ),
        proto("sdrk-device = { path = \"../../core/sdrk-device\" }"),
    ]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("sdrk-core"));
    assert!(findings[0].message.contains("sdrk-proto"));
}

#[test]
fn layers_rejects_io_depending_on_proto() {
    let io = Krate {
        dir: "crates/io/sdrk-io",
        name: "sdrk-io",
        layer: "io",
        deps: "sdrk-device = { path = \"../../core/sdrk-device\" }\nsdrk-proto = { path = \"../../proto/sdrk-proto\" }",
        lib: "",
    };
    let ws = workspace(&[
        device(""),
        proto("sdrk-device = { path = \"../../core/sdrk-device\" }"),
        io,
    ]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("sdrk-io"));
    assert!(findings[0].message.contains("sdrk-proto"));
}

#[test]
fn layers_rejects_proto_depending_on_core() {
    let ws = workspace(&[
        device(""),
        core(
            "sdrk-device = { path = \"../sdrk-device\" }",
            "#![no_std]\n",
        ),
        proto("sdrk-core = { path = \"../../core/sdrk-core\" }"),
    ]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("crate `sdrk-proto`"));
}

#[test]
fn layers_rejects_reference_feature_in_library_crates() {
    let facade = Krate {
        dir: "crates/facade/sdrk",
        name: "sdrk",
        layer: "facade",
        deps: "sdrk-core = { path = \"../../core/sdrk-core\", features = [\"reference\"] }",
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
    // A device crate in the folder of the proto layer, and a crate of the layer `core` in the
    // folder `crates/core` that depends on it: the manifest decides, the edge is allowed.
    let moved = Krate {
        dir: "crates/proto/sdrk-device",
        name: "sdrk-device",
        layer: "device",
        deps: "",
        lib: "#![no_std]\n",
    };
    let ws = workspace(&[
        moved,
        core(
            "sdrk-device = { path = \"../../proto/sdrk-device\" }",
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
        "[package]\nname = \"sdrk-device\"\nversion = \"0.0.1\"\nedition = \"2024\"\n",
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
    krate.layer = "kernels";
    let ws = workspace(&[krate]);
    let findings = check_layers(ws.path()).expect("run");
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].message.contains("layer = \"kernels\""));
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
        dir: "crates/pipeline/sdrk-pipeline",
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
        "crates/core/sdrk-core/src/tests.rs",
        "fn t() { let _v: Vec<u8> = Vec::new(); }\n",
    );
    assert_eq!(check_heap(ws.path()).expect("run"), []);

    let lib = "#![no_std]\nmod plain;\n";
    let ws = workspace(&[core("", lib)]);
    write(
        ws.path(),
        "crates/core/sdrk-core/src/plain.rs",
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
