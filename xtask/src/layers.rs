//! Layer model of the workspace and the architecture checks built on it.
//!
//! The layer of a crate is the `layer` key of `[package.metadata.sdrk]` in its manifest (R2);
//! the folder of the crate decides nothing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use cargo_metadata::{DependencyKind, MetadataCommand, Package};

use crate::scan::{Finding, Scan, StdPolicy, scan_core_std_crate, scan_crate};

/// Layer of a crate, read from `[package.metadata.sdrk] layer` of its manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Layer {
    /// `device`: `sdrk-device`, the stable device interface.
    Device,
    /// `core`: `sdrk-core`.
    Core,
    /// `backend`: `sdrk-backend-simd`.
    Backend,
    /// `facade`: `sdrk`.
    Facade,
    /// `proto`: protocol logic without signal processing; depends on the device crate only
    /// (M37).
    Proto,
    /// `blocks`: `sdrk-blocks`.
    Blocks,
    /// `pipeline`: `sdrk-pipeline` (heap allowed).
    Pipeline,
    /// `io`: `sdrk-io` (heap allowed).
    Io,
    /// `driver`: hardware drivers that implement the device traits over USB (heap and `std`
    /// allowed); depend on the device crate only.
    Driver,
    /// `testing`: `sdrk-testkit`; may depend on any library layer.
    Testing,
    /// `app`: everything else (bindings, examples, targets, benches, xtask, the system tests,
    /// the fuzz crate).
    App,
}

impl Layer {
    /// Every layer, in the order of the table.
    pub const ALL: [Layer; 11] = [
        Layer::Device,
        Layer::Core,
        Layer::Backend,
        Layer::Facade,
        Layer::Proto,
        Layer::Blocks,
        Layer::Pipeline,
        Layer::Io,
        Layer::Driver,
        Layer::Testing,
        Layer::App,
    ];

    /// The value of the `layer` key that names this layer.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Layer::Device => "device",
            Layer::Core => "core",
            Layer::Backend => "backend",
            Layer::Facade => "facade",
            Layer::Proto => "proto",
            Layer::Blocks => "blocks",
            Layer::Pipeline => "pipeline",
            Layer::Io => "io",
            Layer::Driver => "driver",
            Layer::Testing => "testing",
            Layer::App => "app",
        }
    }

    /// The layer named by a value of the `layer` key; `None` for a value outside the table.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Layer> {
        Layer::ALL.into_iter().find(|l| l.name() == name)
    }

    /// The layers a crate of this layer may use through a normal or build dependency
    /// (dev-dependencies are free). `App` may use anything.
    #[must_use]
    pub fn allowed(self) -> &'static [Layer] {
        use Layer::{Backend, Blocks, Core, Device, Driver, Facade, Io, Pipeline, Proto};
        match self {
            Layer::Device => &[],
            Layer::Core | Layer::Proto | Layer::Driver => &[Device],
            Layer::Backend | Layer::Io => &[Device, Core],
            Layer::Facade => &[Device, Core, Backend],
            Layer::Blocks => &[Device, Core, Backend, Facade, Proto],
            Layer::Pipeline => &[Device, Core, Backend, Facade, Proto, Blocks],
            Layer::Testing => &[
                Device, Core, Backend, Facade, Proto, Blocks, Pipeline, Io, Driver,
            ],
            Layer::App => &Layer::ALL,
        }
    }

    /// Whether crates of this layer must be `no_std` without heap.
    #[must_use]
    pub fn heap_free(self) -> bool {
        matches!(
            self,
            Layer::Device
                | Layer::Core
                | Layer::Backend
                | Layer::Facade
                | Layer::Proto
                | Layer::Blocks
                | Layer::Testing
        )
    }

    /// Policy for `std` inside `#[cfg(feature = "std")]` items of this layer. The core may link
    /// `std` like a backend: the `std` feature of `sdrk-core` takes the square roots from
    /// `f32::sqrt` / `f64::sqrt`, which need no `std::` path. That is the only use (D67): the
    /// stricter `scan_core_std` rejects every other one in the core layer.
    #[must_use]
    pub fn std_policy(self) -> StdPolicy {
        match self {
            Layer::Testing => StdPolicy::Full,
            Layer::Core | Layer::Backend => StdPolicy::ArchOnly,
            _ => StdPolicy::Forbidden,
        }
    }

    /// Whether a crate of this layer may use a normal or build dependency on `to` (the table
    /// of [`Layer::allowed`]).
    ///
    /// `proto` uses the device crate only, and only `blocks`, `pipeline`, `testing` and `app`
    /// use it; `io` uses the types of `device` and `core` only (R2); `driver` uses the device
    /// crate only.
    #[must_use]
    pub fn may_depend_on(self, to: Layer) -> bool {
        self.allowed().contains(&to)
    }
}

/// The layer of a package from `[package.metadata.sdrk] layer`.
///
/// # Errors
/// The message names the crate when the key is missing or its value is outside the table.
pub fn layer_of(package: &Package) -> Result<Layer, String> {
    let name = &package.name;
    let value = package
        .metadata
        .get("sdrk")
        .and_then(|t| t.get("layer"))
        .ok_or_else(|| format!("crate `{name}` has no `[package.metadata.sdrk] layer`"))?;
    value.as_str().and_then(Layer::from_name).ok_or_else(|| {
        let names: Vec<&str> = Layer::ALL.iter().map(|l| l.name()).collect();
        format!(
            "crate `{name}` has `layer = {value}`, not one of {}",
            names.join(", ")
        )
    })
}

/// A workspace crate with its layer.
#[derive(Debug, Clone)]
pub struct Member {
    /// Cargo package.
    pub package: Box<Package>,
    /// Layer from the manifest.
    pub layer: Layer,
}

/// The packages of the workspace (or the single crate) of `manifest`, without resolving
/// dependencies, so it works offline.
#[allow(
    clippy::large_stack_frames,
    reason = "cargo_metadata::Metadata is large; xtask is a host tool"
)]
fn packages(manifest: &Path) -> anyhow::Result<(PathBuf, Vec<Package>)> {
    let metadata = MetadataCommand::new()
        .manifest_path(manifest)
        .no_deps()
        .exec()
        .with_context(|| format!("cargo metadata failed for {}", manifest.display()))?;
    let ws_root = metadata.workspace_root.as_std_path().to_path_buf();
    let mut packages = metadata.packages;
    packages.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((ws_root, packages))
}

/// Reads the workspace members with their layers.
///
/// # Errors
/// Fails if `cargo metadata` fails or a member has no valid `layer` key (`check layers` names
/// each such crate).
pub fn members(root: &Path) -> anyhow::Result<(PathBuf, Vec<Member>)> {
    let (ws_root, packages) = packages(&root.join("Cargo.toml"))?;
    let mut out = Vec::new();
    let mut errors = Vec::new();
    for package in packages {
        match layer_of(&package) {
            Ok(layer) => out.push(Member {
                package: Box::new(package),
                layer,
            }),
            Err(e) => errors.push(e),
        }
    }
    if !errors.is_empty() {
        anyhow::bail!("{}", errors.join("; "));
    }
    Ok((ws_root, out))
}

/// The manifests outside the root workspace that `check layers` reads: the workspace of
/// `benches/`, the fuzz crate of `sdrk-pipeline` and every `targets/*` crate. Their crates must
/// carry `layer = "app"`; their edges are free.
const OUTSIDE_MANIFESTS: [&str; 2] = [
    "benches/Cargo.toml",
    "crates/pipeline/sdrk-pipeline/fuzz/Cargo.toml",
];

#[allow(
    clippy::large_stack_frames,
    reason = "std::fs::ReadDir is large on Windows; xtask is a host tool"
)]
fn outside_manifests(root: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut out: Vec<PathBuf> = OUTSIDE_MANIFESTS.iter().map(|m| root.join(m)).collect();
    let targets = root.join("targets");
    let mut found = Vec::new();
    for entry in
        std::fs::read_dir(&targets).with_context(|| format!("cannot read {}", targets.display()))?
    {
        let manifest = entry?.path().join("Cargo.toml");
        if manifest.is_file() {
            found.push(manifest);
        }
    }
    found.sort();
    out.extend(found);
    Ok(out)
}

/// `check layers`: every crate of the root workspace and outside it carries a valid layer, the
/// dependency direction between layers holds, and only the testkit and the top layer enable
/// `sdrk-core/reference`.
///
/// # Errors
/// Fails if `cargo metadata` fails or `targets/` cannot be read.
pub fn check_layers(root: &Path) -> anyhow::Result<Vec<Finding>> {
    let mut findings = check_workspace(&root.join("Cargo.toml"))?;
    for manifest in outside_manifests(root)? {
        findings.extend(check_outside(&manifest)?);
    }
    Ok(findings)
}

/// The crates of an outside manifest: each carries `layer = "app"`.
fn check_outside(manifest: &Path) -> anyhow::Result<Vec<Finding>> {
    let mut findings = Vec::new();
    if !manifest.is_file() {
        findings.push(Finding {
            path: manifest.to_path_buf(),
            line: 0,
            message:
                "manifest outside the workspace is missing (update the list of `check layers`)"
                    .to_string(),
        });
        return Ok(findings);
    }
    for package in packages(manifest)?.1 {
        let message = match layer_of(&package) {
            Ok(Layer::App) => continue,
            Ok(layer) => format!(
                "crate `{}` outside the workspace has layer `{}`; only `app` is allowed there",
                package.name,
                layer.name()
            ),
            Err(e) => e,
        };
        findings.push(Finding {
            path: package.manifest_path.as_std_path().to_path_buf(),
            line: 0,
            message,
        });
    }
    Ok(findings)
}

/// The crates of a workspace: a valid layer each, the allowed edges and the `reference`
/// feature.
#[allow(
    clippy::large_stack_frames,
    reason = "cargo_metadata::Package is large; xtask is a host tool"
)]
fn check_workspace(manifest: &Path) -> anyhow::Result<Vec<Finding>> {
    let (_, packages) = packages(manifest)?;
    let mut findings = Vec::new();
    let mut members = Vec::new();
    for package in packages {
        match layer_of(&package) {
            Ok(layer) => members.push((package, layer)),
            Err(message) => findings.push(Finding {
                path: package.manifest_path.as_std_path().to_path_buf(),
                line: 0,
                message,
            }),
        }
    }
    let by_name: BTreeMap<String, Layer> = members
        .iter()
        .map(|(p, l)| (p.name.to_string(), *l))
        .collect();
    for (package, layer) in &members {
        let layer = *layer;
        let manifest = package.manifest_path.as_std_path().to_path_buf();
        let name = &package.name;
        for dep in &package.dependencies {
            if dep.kind == DependencyKind::Development {
                continue;
            }
            let Some(&to) = by_name.get(&dep.name) else {
                continue;
            };
            if !layer.may_depend_on(to) {
                findings.push(Finding {
                    path: manifest.clone(),
                    line: 0,
                    message: format!(
                        "crate `{name}` (layer `{}`) must not depend on `{}` (layer `{}`)",
                        layer.name(),
                        dep.name,
                        to.name()
                    ),
                });
            }
            let reference_user_ok = matches!(layer, Layer::Testing | Layer::App);
            if dep.name == "sdrk-core"
                && dep.features.iter().any(|f| f == "reference")
                && !reference_user_ok
            {
                findings.push(Finding {
                    path: manifest.clone(),
                    line: 0,
                    message: format!("crate `{name}` enables `sdrk-core/reference`; only the testkit and test code may"),
                });
            }
        }
        if !matches!(layer, Layer::Testing | Layer::App) {
            for (feature, values) in &package.features {
                if values
                    .iter()
                    .any(|v| v == "sdrk-core/reference" || v == "sdrk-core?/reference")
                {
                    findings.push(Finding {
                        path: manifest.clone(),
                        line: 0,
                        message: format!(
                            "feature `{feature}` of `{name}` enables `sdrk-core/reference`"
                        ),
                    });
                }
            }
        }
    }
    Ok(findings)
}

/// Names of all heap-free crates (derived from the layer table).
///
/// # Errors
/// Fails if `cargo metadata` fails.
pub fn heap_free_crates(root: &Path) -> anyhow::Result<Vec<String>> {
    Ok(members(root)?
        .1
        .into_iter()
        .filter(|m| m.layer.heap_free())
        .map(|m| m.package.name.to_string())
        .collect())
}

/// `check heap`: forbidden allocation and `std` use in heap-free crates.
///
/// # Errors
/// Fails if a source file cannot be read.
pub fn check_heap(root: &Path) -> anyhow::Result<Vec<Finding>> {
    let (_, members) = members(root)?;
    let mut findings = Vec::new();
    for m in members.iter().filter(|m| m.layer.heap_free()) {
        let src = m
            .package
            .manifest_path
            .as_std_path()
            .parent()
            .unwrap_or(Path::new(""))
            .join("src");
        if src.is_dir() {
            findings.extend(scan_crate(&src, Scan::Heap(m.layer.std_policy()))?);
            if m.layer == Layer::Core {
                findings.extend(scan_core_std_crate(
                    &src,
                    m.package.name.as_str() == "sdrk-core",
                )?);
            }
        }
    }
    Ok(findings)
}

/// `check global-state`: no global mutable state in library crates.
///
/// # Errors
/// Fails if a source file cannot be read.
pub fn check_global_state(root: &Path) -> anyhow::Result<Vec<Finding>> {
    let (_, members) = members(root)?;
    let mut findings = Vec::new();
    for m in members.iter().filter(|m| m.layer != Layer::App) {
        let is_lib = m.package.targets.iter().any(cargo_metadata::Target::is_lib);
        let src = m
            .package
            .manifest_path
            .as_std_path()
            .parent()
            .unwrap_or(Path::new(""))
            .join("src");
        if is_lib && src.is_dir() {
            findings.extend(scan_crate(&src, Scan::GlobalState)?);
        }
    }
    Ok(findings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    /// The folder rule that decided the layer before the manifests carried it: the folder of a
    /// crate and a rank per layer, with the three exceptions of `proto`, `io` and `driver`.
    /// Kept only to show that the metadata gives the same verdict on every edge of today's tree;
    /// removed with step 4 of R1 (the flat folders).
    mod folder_rule {
        use super::super::Layer;
        use std::path::{Component, Path};

        pub fn layer_of(rel_dir: &Path, name: &str) -> Layer {
            let parts: Vec<String> = rel_dir
                .components()
                .filter_map(|c| match c {
                    Component::Normal(s) => s.to_str().map(str::to_string),
                    _ => None,
                })
                .collect();
            let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
            match parts.as_slice() {
                ["crates", "core", ..] if name == "sdrk-device" => Layer::Device,
                ["crates", "core", ..] => Layer::Core,
                ["crates", "backends", ..] => Layer::Backend,
                ["crates", "facade", ..] => Layer::Facade,
                ["crates", "proto", ..] => Layer::Proto,
                ["crates", "blocks", ..] => Layer::Blocks,
                ["crates", "pipeline", ..] => Layer::Pipeline,
                ["crates", "io", ..] => Layer::Io,
                ["crates", "drivers", ..] => Layer::Driver,
                ["crates", "testing", ..] => Layer::Testing,
                _ => Layer::App,
            }
        }

        fn rank(l: Layer) -> u8 {
            match l {
                Layer::Device => 0,
                Layer::Core => 1,
                Layer::Backend => 2,
                Layer::Facade => 3,
                Layer::Proto => 4,
                Layer::Blocks => 5,
                Layer::Pipeline | Layer::Io | Layer::Driver => 6,
                Layer::Testing => 7,
                Layer::App => 8,
            }
        }

        pub fn may_depend_on(from: Layer, to: Layer) -> bool {
            match from {
                Layer::App => true,
                Layer::Proto | Layer::Driver => to == Layer::Device,
                Layer::Io => matches!(to, Layer::Device | Layer::Core),
                Layer::Testing => !matches!(to, Layer::App | Layer::Testing),
                _ => !matches!(to, Layer::Testing | Layer::App) && rank(to) < rank(from),
            }
        }
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn table_matches_the_folder_rule_on_every_pair() {
        for from in Layer::ALL {
            for to in Layer::ALL {
                assert_eq!(
                    from.may_depend_on(to),
                    folder_rule::may_depend_on(from, to),
                    "{from:?} -> {to:?}"
                );
            }
        }
    }

    #[test]
    fn metadata_matches_the_folder_rule_on_todays_tree() {
        let (ws_root, members) = members(&repo_root()).unwrap();
        assert_eq!(members.len(), 16, "every workspace crate");
        let folder: BTreeMap<String, Layer> = members
            .iter()
            .map(|m| {
                let dir = m.package.manifest_path.as_std_path().parent().unwrap();
                let rel = dir.strip_prefix(&ws_root).unwrap();
                (
                    m.package.name.to_string(),
                    folder_rule::layer_of(rel, &m.package.name),
                )
            })
            .collect();
        let mut edges = 0;
        for m in &members {
            assert_eq!(
                m.layer,
                folder[m.package.name.as_str()],
                "{}",
                m.package.name
            );
            for dep in &m.package.dependencies {
                let Some(&to_folder) = folder.get(dep.name.as_str()) else {
                    continue;
                };
                let to = members
                    .iter()
                    .find(|t| t.package.name.as_str() == dep.name)
                    .unwrap()
                    .layer;
                let from_folder = folder[m.package.name.as_str()];
                assert_eq!(
                    m.layer.may_depend_on(to),
                    folder_rule::may_depend_on(from_folder, to_folder),
                    "{} -> {}",
                    m.package.name,
                    dep.name
                );
                edges += 1;
            }
        }
        assert!(edges > 0);
    }

    #[test]
    fn todays_tree_passes() {
        let findings = check_layers(&repo_root()).unwrap();
        assert!(findings.is_empty(), "{findings:?}");
    }

    #[test]
    fn every_crate_outside_the_workspace_is_read() {
        let manifests = outside_manifests(&repo_root()).unwrap();
        let mut crates = 0;
        for manifest in &manifests {
            crates += packages(manifest).unwrap().1.len();
        }
        // benches: cref-sys, kernels, vecprobe, volk-sys; the fuzz crate; six targets.
        assert_eq!(crates, 11);
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    /// A crate `name` at `dir/name` with an optional layer and normal dependencies.
    fn crate_at(dir: &Path, name: &str, layer: Option<&str>, deps: &[&str]) {
        let mut text =
            format!("[package]\nname = \"{name}\"\nversion = \"0.0.0\"\nedition = \"2024\"\n");
        if let Some(layer) = layer {
            writeln!(text, "\n[package.metadata.sdrk]\nlayer = \"{layer}\"").unwrap();
        }
        text.push_str("\n[dependencies]\n");
        for dep in deps {
            writeln!(text, "{dep} = {{ path = \"../{dep}\" }}").unwrap();
        }
        write(&dir.join(name).join("Cargo.toml"), &text);
        write(&dir.join(name).join("src/lib.rs"), "");
    }

    fn messages(findings: &[Finding]) -> Vec<&str> {
        findings.iter().map(|f| f.message.as_str()).collect()
    }

    #[test]
    fn a_crate_without_the_key_fails() {
        let dir = tempfile::tempdir().unwrap();
        write(
            &dir.path().join("Cargo.toml"),
            "[workspace]\nresolver = \"3\"\nmembers = [\"a\", \"b\"]\n",
        );
        crate_at(dir.path(), "a", Some("device"), &[]);
        crate_at(dir.path(), "b", None, &["a"]);
        let findings = check_workspace(&dir.path().join("Cargo.toml")).unwrap();
        assert_eq!(
            messages(&findings),
            ["crate `b` has no `[package.metadata.sdrk] layer`"]
        );
        assert!(members(dir.path()).is_err());
    }

    #[test]
    fn an_unknown_layer_fails() {
        let dir = tempfile::tempdir().unwrap();
        write(
            &dir.path().join("Cargo.toml"),
            "[workspace]\nresolver = \"3\"\nmembers = [\"a\"]\n",
        );
        crate_at(dir.path(), "a", Some("kernels"), &[]);
        let findings = check_workspace(&dir.path().join("Cargo.toml")).unwrap();
        assert_eq!(findings.len(), 1);
        assert!(
            findings[0]
                .message
                .starts_with("crate `a` has `layer = \"kernels\"`, not one of"),
            "{findings:?}"
        );
    }

    #[test]
    fn a_forbidden_edge_fails() {
        let dir = tempfile::tempdir().unwrap();
        write(
            &dir.path().join("Cargo.toml"),
            "[workspace]\nresolver = \"3\"\nmembers = [\"dev\", \"cor\", \"drv\"]\n",
        );
        crate_at(dir.path(), "dev", Some("device"), &[]);
        crate_at(dir.path(), "cor", Some("core"), &["dev"]);
        // The driver layer uses the device crate only; the device crate uses nothing.
        crate_at(dir.path(), "drv", Some("driver"), &["cor"]);
        let findings = check_workspace(&dir.path().join("Cargo.toml")).unwrap();
        assert_eq!(
            messages(&findings),
            ["crate `drv` (layer `driver`) must not depend on `cor` (layer `core`)"]
        );
    }

    #[test]
    fn a_crate_outside_the_workspace_must_be_app() {
        let dir = tempfile::tempdir().unwrap();
        crate_at(dir.path(), "x", Some("app"), &[]);
        crate_at(dir.path(), "y", Some("core"), &[]);
        crate_at(dir.path(), "z", None, &[]);
        let check = |n: &str| check_outside(&dir.path().join(n).join("Cargo.toml")).unwrap();
        assert_eq!(check("x"), []);
        assert_eq!(
            messages(&check("y")),
            ["crate `y` outside the workspace has layer `core`; only `app` is allowed there"]
        );
        assert_eq!(
            messages(&check("z")),
            ["crate `z` has no `[package.metadata.sdrk] layer`"]
        );
        assert_eq!(check("missing").len(), 1);
    }

    #[test]
    fn names_round_trip() {
        for l in Layer::ALL {
            assert_eq!(Layer::from_name(l.name()), Some(l));
        }
        assert_eq!(Layer::from_name("kernels"), None);
        assert_eq!(Layer::from_name("Core"), None);
    }

    #[test]
    fn std_policies() {
        assert_eq!(Layer::Testing.std_policy(), StdPolicy::Full);
        assert_eq!(Layer::Core.std_policy(), StdPolicy::ArchOnly);
        assert_eq!(Layer::Backend.std_policy(), StdPolicy::ArchOnly);
        assert_eq!(Layer::Device.std_policy(), StdPolicy::Forbidden);
        assert_eq!(Layer::Facade.std_policy(), StdPolicy::Forbidden);
        assert_eq!(Layer::Blocks.std_policy(), StdPolicy::Forbidden);
        assert_eq!(Layer::Proto.std_policy(), StdPolicy::Forbidden);
    }
    #[test]
    fn dependency_rules() {
        assert!(Layer::Core.may_depend_on(Layer::Device));
        assert!(!Layer::Device.may_depend_on(Layer::Core));
        assert!(!Layer::Core.may_depend_on(Layer::Core));
        assert!(!Layer::Backend.may_depend_on(Layer::Backend));
        assert!(Layer::Facade.may_depend_on(Layer::Backend));
        assert!(!Layer::Backend.may_depend_on(Layer::Facade));
        assert!(Layer::Pipeline.may_depend_on(Layer::Blocks));
        assert!(!Layer::Pipeline.may_depend_on(Layer::Io));
        assert!(Layer::Io.may_depend_on(Layer::Device));
        assert!(Layer::Io.may_depend_on(Layer::Core));
        assert!(!Layer::Io.may_depend_on(Layer::Proto));
        assert!(!Layer::Io.may_depend_on(Layer::Blocks));
        assert!(!Layer::Io.may_depend_on(Layer::Facade));
        assert!(!Layer::Io.may_depend_on(Layer::Pipeline));
        // `crates/drivers`: the device crate only; the top layer may use them.
        assert!(Layer::Driver.may_depend_on(Layer::Device));
        assert!(!Layer::Driver.may_depend_on(Layer::Core));
        assert!(!Layer::Driver.may_depend_on(Layer::Driver));
        assert!(!Layer::Driver.heap_free());
        assert!(Layer::App.may_depend_on(Layer::Driver));
        assert!(!Layer::Blocks.may_depend_on(Layer::Driver));
        assert!(Layer::Testing.may_depend_on(Layer::Pipeline));
        assert!(!Layer::Pipeline.may_depend_on(Layer::Testing));
        assert!(Layer::App.may_depend_on(Layer::Testing));
        // `crates/proto` (M37): depends on the device crate only; blocks, pipeline, testkit and
        // the top layer may use it, nothing below the blocks and not `crates/io` (R2).
        assert!(Layer::Proto.may_depend_on(Layer::Device));
        for lower in [Layer::Core, Layer::Backend, Layer::Facade, Layer::Proto] {
            assert!(!Layer::Proto.may_depend_on(lower), "{lower:?}");
        }
        for upper in [Layer::Blocks, Layer::Pipeline, Layer::Testing, Layer::App] {
            assert!(upper.may_depend_on(Layer::Proto), "{upper:?}");
        }
        for below in [Layer::Device, Layer::Core, Layer::Backend, Layer::Facade] {
            assert!(!below.may_depend_on(Layer::Proto), "{below:?}");
        }
    }

    #[test]
    fn heap_free_layers() {
        assert!(Layer::Blocks.heap_free());
        assert!(Layer::Proto.heap_free());
        assert!(Layer::Testing.heap_free());
        assert!(!Layer::Pipeline.heap_free());
        assert!(!Layer::Io.heap_free());
        assert!(!Layer::App.heap_free());
    }
}
