//! Layer model of the workspace and the architecture checks built on it.
//!
//! The layer of a crate is the `layer` key of `[package.metadata.sdrk]` in its manifest (R052);
//! the folder of the crate decides nothing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use cargo_metadata::{DependencyKind, MetadataCommand, Package};

use crate::scan::{Finding, Scan, StdPolicy, scan_core_std_crate, scan_crate};

/// Layer of a crate, read from `[package.metadata.sdrk] layer` of its manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Layer {
    /// `io`: `sdrk-io`, the stable device interface.
    Io,
    /// `core`: `sdrk-core`.
    Core,
    /// `kernels-scalar`: `sdrk-kernels-scalar`, the scalar code, the base below the SIMD paths.
    KernelsScalar,
    /// `kernels-simd`: `sdrk-kernels-simd`, the SIMD paths.
    KernelsSimd,
    /// `kernels`: `sdrk-kernels`, the choice of path per kernel.
    Kernels,
    /// `proto`: protocol logic without signal processing; depends on the device crate only.
    Proto,
    /// `blocks`: `sdrk-blocks`.
    Blocks,
    /// `pipeline`: `sdrk-pipeline` (heap allowed).
    Pipeline,
    /// `io-impl`: the implementations of the device traits, `sdrk-io-files` (files), the
    /// hardware drivers over USB `sdrk-io-rtlsdr` and `sdrk-io-hackrf` and the driver of ESPIQ
    /// devices over USB or a serial port `sdrk-io-espiq` (heap and `std` allowed); they depend on the
    /// device crate only.
    IoImpl,
    /// `testkit`: `sdrk-testkit`, the published test tools; depends on the device crate, the
    /// core and the protocol crate only.
    Testkit,
    /// `io-virtual`: `sdrk-io-virtual`, the virtual devices; above the test kit.
    IoVirtual,
    /// `audio`: `sdrk-audio`, audio sources and sinks, and with `std` the buffer of a sound device.
    Audio,
    /// `audio-impl`: `sdrk-audio-soundcard`, the sound devices of the system (heap and `std`
    /// allowed).
    AudioImpl,
    /// `facade`: `sdrk`, the one dependency of users: re-exports only, by feature; may depend
    /// on every library layer but `suite`.
    Facade,
    /// `suite`: `sdrk-suite`, our own test cases and their runner (not published); may depend
    /// on every library layer but `pipeline`, `io-impl`, `audio` and `audio-impl`.
    Suite,
    /// `app`: everything else (bindings, examples, targets, benches, xtask, the system tests,
    /// the fuzz crate).
    App,
}

impl Layer {
    /// Every layer, in the order of the table.
    pub const ALL: [Layer; 16] = [
        Layer::Io,
        Layer::Core,
        Layer::KernelsScalar,
        Layer::KernelsSimd,
        Layer::Kernels,
        Layer::Proto,
        Layer::Blocks,
        Layer::Pipeline,
        Layer::IoImpl,
        Layer::Testkit,
        Layer::IoVirtual,
        Layer::Audio,
        Layer::AudioImpl,
        Layer::Facade,
        Layer::Suite,
        Layer::App,
    ];

    /// The value of the `layer` key that names this layer.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Layer::Io => "io",
            Layer::Core => "core",
            Layer::KernelsScalar => "kernels-scalar",
            Layer::KernelsSimd => "kernels-simd",
            Layer::Kernels => "kernels",
            Layer::Proto => "proto",
            Layer::Blocks => "blocks",
            Layer::Pipeline => "pipeline",
            Layer::IoImpl => "io-impl",
            Layer::Testkit => "testkit",
            Layer::IoVirtual => "io-virtual",
            Layer::Audio => "audio",
            Layer::AudioImpl => "audio-impl",
            Layer::Facade => "facade",
            Layer::Suite => "suite",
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
        use Layer::{
            Audio, AudioImpl, Blocks, Core, Io, IoImpl, IoVirtual, Kernels, KernelsScalar,
            KernelsSimd, Pipeline, Proto, Testkit,
        };
        match self {
            Layer::Io => &[],
            Layer::Core | Layer::Proto | Layer::IoImpl => &[Io],
            Layer::KernelsScalar => &[Io, Core],
            Layer::KernelsSimd => &[Io, Core, KernelsScalar],
            Layer::Kernels => &[Io, Core, KernelsScalar, KernelsSimd],
            Layer::Blocks => &[Io, Core, Kernels, Proto],
            Layer::Pipeline => &[Io, Core, Kernels, Proto, Blocks],
            Layer::Testkit => &[Io, Core, Proto],
            Layer::IoVirtual => &[Io, Core, Testkit],
            Layer::Audio => &[Io, Core, Kernels, Blocks],
            Layer::AudioImpl => &[Io, Audio],
            Layer::Facade => &[
                Io,
                Core,
                KernelsScalar,
                KernelsSimd,
                Kernels,
                Proto,
                Blocks,
                Pipeline,
                IoImpl,
                Testkit,
                IoVirtual,
                Audio,
                AudioImpl,
            ],
            Layer::Suite => &[
                Io,
                Core,
                KernelsScalar,
                KernelsSimd,
                Kernels,
                Proto,
                Blocks,
                Testkit,
                IoVirtual,
            ],
            Layer::App => &Layer::ALL,
        }
    }

    /// Whether crates of this layer must be `no_std` without heap (the facade with its default
    /// features; its other features pull in what they name).
    #[must_use]
    pub fn heap_free(self) -> bool {
        matches!(
            self,
            Layer::Io
                | Layer::Core
                | Layer::KernelsScalar
                | Layer::KernelsSimd
                | Layer::Kernels
                | Layer::Proto
                | Layer::Blocks
                | Layer::Testkit
                | Layer::IoVirtual
                | Layer::Audio
                | Layer::Facade
                | Layer::Suite
        )
    }

    /// Policy for `std` inside `#[cfg(feature = "std")]` items of this layer. The core may link
    /// `std` like a backend: the `std` feature of `sdrk-core` takes the square roots from
    /// `f32::sqrt` / `f64::sqrt`, which need no `std::` path. That is the only use (R029):
    /// the stricter `scan_core_std` rejects every other one in the core layer and in
    /// `kernels-scalar`, whose feature `std` only forwards to `sdrk-core/std`.
    #[must_use]
    pub fn std_policy(self) -> StdPolicy {
        match self {
            Layer::Testkit | Layer::IoVirtual | Layer::Audio | Layer::Suite => StdPolicy::Full,
            Layer::Core | Layer::KernelsScalar | Layer::KernelsSimd => StdPolicy::ArchOnly,
            _ => StdPolicy::Forbidden,
        }
    }

    /// Whether a crate of this layer may use a normal or build dependency on `to` (the table
    /// of [`Layer::allowed`]).
    ///
    /// `proto` uses the device crate only, and only `blocks`, `pipeline`, `testkit`, `facade`,
    /// `suite` and `app` use it; `io-impl` uses the device crate only (R052). Only `kernels`,
    /// `facade`, `suite` and `app` use `kernels-simd`: `blocks` and `pipeline` reach every
    /// kernel through `sdrk-kernels` (R054).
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
const OUTSIDE_MANIFESTS: [&str; 2] = ["benches/Cargo.toml", "crates/sdrk-pipeline/fuzz/Cargo.toml"];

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
/// dependency direction between layers holds, and only the suite and the top layer enable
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
            let reference_user_ok = matches!(layer, Layer::Suite | Layer::App);
            if dep.name == "sdrk-core"
                && dep.features.iter().any(|f| f == "reference")
                && !reference_user_ok
            {
                findings.push(Finding {
                    path: manifest.clone(),
                    line: 0,
                    message: format!("crate `{name}` enables `sdrk-core/reference`; only the suite and test code may"),
                });
            }
        }
        if !matches!(layer, Layer::Suite | Layer::App) {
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

/// Names of the crates of the layer `facade`.
///
/// # Errors
/// Fails if `cargo metadata` fails.
pub fn facade_crates(root: &Path) -> anyhow::Result<Vec<String>> {
    Ok(facade_features(root)?.into_iter().map(|(n, _)| n).collect())
}

/// The crates of the layer `facade` with their features, `default` left out, in the order of
/// the manifest's table (sorted by name).
///
/// # Errors
/// Fails if `cargo metadata` fails.
pub fn facade_features(root: &Path) -> anyhow::Result<Vec<(String, Vec<String>)>> {
    Ok(members(root)?
        .1
        .into_iter()
        .filter(|m| m.layer == Layer::Facade)
        .map(|m| {
            let features = m
                .package
                .features
                .keys()
                .filter(|f| f.as_str() != "default")
                .cloned()
                .collect();
            (m.package.name.to_string(), features)
        })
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
            if matches!(m.layer, Layer::Core | Layer::KernelsScalar) {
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

    #[test]
    fn todays_tree_passes() {
        let findings = check_layers(&crate::repo_root()).unwrap();
        assert!(findings.is_empty(), "{findings:?}");
    }

    #[test]
    fn the_facade_and_its_features_are_found() {
        let found = facade_features(&crate::repo_root()).unwrap();
        assert_eq!(found.len(), 1);
        let (name, features) = &found[0];
        assert_eq!(name, "sdrk");
        assert_eq!(
            features,
            &[
                "audio",
                "blocks",
                "espiq",
                "files",
                "hackrf",
                "pipeline",
                "relaxed-simd",
                "rtlsdr",
                "simd",
                "soundcard",
                "std",
                "testkit",
                "virtual"
            ]
        );
    }

    #[test]
    fn every_crate_outside_the_workspace_is_read() {
        let manifests = outside_manifests(&crate::repo_root()).unwrap();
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
        crate_at(dir.path(), "a", Some("io"), &[]);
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
        crate_at(dir.path(), "a", Some("backend"), &[]);
        let findings = check_workspace(&dir.path().join("Cargo.toml")).unwrap();
        assert_eq!(findings.len(), 1);
        assert!(
            findings[0]
                .message
                .starts_with("crate `a` has `layer = \"backend\"`, not one of"),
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
        crate_at(dir.path(), "dev", Some("io"), &[]);
        crate_at(dir.path(), "cor", Some("core"), &["dev"]);
        // The layer `io-impl` uses the device crate only; the device crate uses nothing.
        crate_at(dir.path(), "drv", Some("io-impl"), &["cor"]);
        let findings = check_workspace(&dir.path().join("Cargo.toml")).unwrap();
        assert_eq!(
            messages(&findings),
            ["crate `drv` (layer `io-impl`) must not depend on `cor` (layer `core`)"]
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
        assert_eq!(Layer::from_name("backend"), None);
        assert_eq!(Layer::from_name("Core"), None);
    }

    #[test]
    fn std_policies() {
        assert_eq!(Layer::Testkit.std_policy(), StdPolicy::Full);
        assert_eq!(Layer::IoVirtual.std_policy(), StdPolicy::Full);
        assert_eq!(Layer::Suite.std_policy(), StdPolicy::Full);
        assert_eq!(Layer::Audio.std_policy(), StdPolicy::Full);
        assert_eq!(Layer::Core.std_policy(), StdPolicy::ArchOnly);
        assert_eq!(Layer::KernelsScalar.std_policy(), StdPolicy::ArchOnly);
        assert_eq!(Layer::KernelsSimd.std_policy(), StdPolicy::ArchOnly);
        assert_eq!(Layer::Io.std_policy(), StdPolicy::Forbidden);
        assert_eq!(Layer::Kernels.std_policy(), StdPolicy::Forbidden);
        assert_eq!(Layer::Blocks.std_policy(), StdPolicy::Forbidden);
        assert_eq!(Layer::Proto.std_policy(), StdPolicy::Forbidden);
    }
    #[test]
    fn audio_rules() {
        // Audio is above the blocks; its devices reach them through it, and no block, no flow and
        // no driver knows it.
        assert!(Layer::Audio.may_depend_on(Layer::Blocks));
        assert!(!Layer::Audio.may_depend_on(Layer::IoImpl));
        assert!(!Layer::Audio.may_depend_on(Layer::AudioImpl));
        assert!(Layer::AudioImpl.may_depend_on(Layer::Audio));
        assert!(!Layer::AudioImpl.may_depend_on(Layer::Blocks));
        for other in [Layer::Blocks, Layer::Pipeline, Layer::IoImpl, Layer::Suite] {
            assert!(!other.may_depend_on(Layer::Audio), "{other:?}");
            assert!(!other.may_depend_on(Layer::AudioImpl), "{other:?}");
        }
        assert!(Layer::Audio.heap_free());
        assert!(!Layer::AudioImpl.heap_free());
    }

    #[test]
    fn dependency_rules() {
        assert!(Layer::Core.may_depend_on(Layer::Io));
        assert!(!Layer::Io.may_depend_on(Layer::Core));
        assert!(!Layer::Core.may_depend_on(Layer::Core));
        assert!(!Layer::KernelsSimd.may_depend_on(Layer::KernelsSimd));
        assert!(Layer::Kernels.may_depend_on(Layer::KernelsSimd));
        assert!(!Layer::KernelsSimd.may_depend_on(Layer::Kernels));
        // `kernels-scalar`: the base below the SIMD paths, on the core only.
        assert!(Layer::KernelsScalar.may_depend_on(Layer::Core));
        assert!(Layer::KernelsScalar.may_depend_on(Layer::Io));
        assert!(Layer::KernelsSimd.may_depend_on(Layer::KernelsScalar));
        assert!(Layer::Kernels.may_depend_on(Layer::KernelsScalar));
        assert!(!Layer::Core.may_depend_on(Layer::KernelsScalar));
        assert!(!Layer::KernelsScalar.may_depend_on(Layer::KernelsScalar));
        assert!(!Layer::KernelsScalar.may_depend_on(Layer::KernelsSimd));
        assert!(!Layer::KernelsScalar.may_depend_on(Layer::Kernels));
        assert!(Layer::Pipeline.may_depend_on(Layer::Blocks));
        assert!(!Layer::Pipeline.may_depend_on(Layer::IoImpl));
        // `blocks` and `pipeline` reach the kernels through `kernels` only, never a backend.
        for upper in [Layer::Blocks, Layer::Pipeline] {
            assert!(upper.may_depend_on(Layer::Kernels), "{upper:?}");
            assert!(!upper.may_depend_on(Layer::KernelsSimd), "{upper:?}");
            assert!(!upper.may_depend_on(Layer::KernelsScalar), "{upper:?}");
        }
        assert!(Layer::IoImpl.may_depend_on(Layer::Io));
        assert!(!Layer::IoImpl.may_depend_on(Layer::Core));
        assert!(!Layer::IoImpl.may_depend_on(Layer::Proto));
        assert!(!Layer::IoImpl.may_depend_on(Layer::Blocks));
        assert!(!Layer::IoImpl.may_depend_on(Layer::Kernels));
        assert!(!Layer::IoImpl.may_depend_on(Layer::Pipeline));
        // `io-impl`: the device crate only; the top layer may use them.
        assert!(!Layer::IoImpl.may_depend_on(Layer::IoImpl));
        assert!(!Layer::IoImpl.heap_free());
        assert!(Layer::App.may_depend_on(Layer::IoImpl));
        assert!(!Layer::Blocks.may_depend_on(Layer::IoImpl));
        // The test kit below the kernels and the blocks, the virtual devices above it, the suite
        // above both, below the pipeline and the files crate.
        for lower in [Layer::Io, Layer::Core, Layer::Proto] {
            assert!(Layer::Testkit.may_depend_on(lower), "{lower:?}");
        }
        for upper in [
            Layer::KernelsScalar,
            Layer::KernelsSimd,
            Layer::Kernels,
            Layer::Blocks,
            Layer::Pipeline,
            Layer::IoImpl,
            Layer::IoVirtual,
            Layer::Suite,
        ] {
            assert!(!Layer::Testkit.may_depend_on(upper), "{upper:?}");
        }
        assert!(Layer::IoVirtual.may_depend_on(Layer::Testkit));
        assert!(!Layer::IoVirtual.may_depend_on(Layer::Kernels));
        assert!(!Layer::IoVirtual.may_depend_on(Layer::Blocks));
        assert!(!Layer::IoVirtual.may_depend_on(Layer::Suite));
        assert!(Layer::Suite.may_depend_on(Layer::Blocks));
        assert!(Layer::Suite.may_depend_on(Layer::KernelsSimd));
        assert!(Layer::Suite.may_depend_on(Layer::IoVirtual));
        assert!(!Layer::Suite.may_depend_on(Layer::Pipeline));
        assert!(!Layer::Suite.may_depend_on(Layer::IoImpl));
        for below in [
            Layer::Io,
            Layer::Core,
            Layer::KernelsScalar,
            Layer::KernelsSimd,
            Layer::Kernels,
            Layer::Proto,
            Layer::Blocks,
            Layer::Pipeline,
            Layer::IoImpl,
        ] {
            for test_layer in [Layer::Testkit, Layer::IoVirtual, Layer::Suite] {
                assert!(!below.may_depend_on(test_layer), "{below:?} {test_layer:?}");
            }
        }
        assert!(Layer::App.may_depend_on(Layer::Suite));
        // `proto`: depends on the device crate only; blocks, pipeline, testkit and the
        // top layer may use it, nothing below the blocks and not `sdrk-io-files` (R055).
        assert!(Layer::Proto.may_depend_on(Layer::Io));
        for lower in [
            Layer::Core,
            Layer::KernelsScalar,
            Layer::KernelsSimd,
            Layer::Kernels,
            Layer::Proto,
        ] {
            assert!(!Layer::Proto.may_depend_on(lower), "{lower:?}");
        }
        for upper in [
            Layer::Blocks,
            Layer::Pipeline,
            Layer::Testkit,
            Layer::Suite,
            Layer::App,
        ] {
            assert!(upper.may_depend_on(Layer::Proto), "{upper:?}");
        }
        for below in [
            Layer::Io,
            Layer::Core,
            Layer::KernelsScalar,
            Layer::KernelsSimd,
            Layer::Kernels,
        ] {
            assert!(!below.may_depend_on(Layer::Proto), "{below:?}");
        }
    }

    #[test]
    fn the_facade_uses_every_library_layer_but_the_suite() {
        for layer in Layer::ALL {
            let library = !matches!(layer, Layer::Facade | Layer::Suite | Layer::App);
            assert_eq!(Layer::Facade.may_depend_on(layer), library, "{layer:?}");
        }
        // Only the top layer uses the facade.
        for layer in Layer::ALL {
            assert_eq!(
                layer.may_depend_on(Layer::Facade),
                layer == Layer::App,
                "{layer:?}"
            );
        }
        assert_eq!(Layer::Facade.std_policy(), StdPolicy::Forbidden);
        assert_eq!(Layer::from_name("facade"), Some(Layer::Facade));
    }

    #[test]
    fn heap_free_layers() {
        assert!(Layer::Blocks.heap_free());
        assert!(Layer::Proto.heap_free());
        assert!(Layer::Testkit.heap_free());
        assert!(Layer::IoVirtual.heap_free());
        assert!(Layer::Suite.heap_free());
        assert!(Layer::Facade.heap_free());
        assert!(!Layer::Pipeline.heap_free());
        assert!(!Layer::IoImpl.heap_free());
        assert!(!Layer::App.heap_free());
    }
}
