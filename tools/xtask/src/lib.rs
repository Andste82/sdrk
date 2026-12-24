//! Repository automation for SDRk: architecture checks, bare-metal build and
//! the combined test run.
//!
//! The binary (`cargo xtask ...`) is a thin wrapper around this library so that
//! the checks can be tested against small fake workspaces.

pub mod agents;
pub mod bench;
pub mod blockcount;
pub mod branches;
pub mod commands;
pub mod count;
pub mod count_embedded;
pub mod cranelift;
pub mod cycle_gate;
pub mod cycle_results;
pub mod docs_check;
pub mod emu;
pub mod gap_report;
pub mod harvest;
pub mod harvest_verify;
pub mod issues;
pub mod layers;
pub mod mca;
pub mod measure;
pub mod memdep;
pub mod names;
pub mod not_accelerated;
pub mod own_code;
pub mod refs;
pub mod release;
pub mod rules_doc;
pub mod runtime_report;
pub mod scan;
pub mod vectorize;
pub mod wasm;

use std::path::{Path, PathBuf};

/// The root of the repository: the folder of the root `Cargo.toml`, two levels above the
/// manifest of `xtask` (`tools/xtask`). Every command and test of `xtask` takes its paths from
/// here.
#[must_use]
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .map(Path::to_path_buf)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_repository_root_holds_the_root_workspace_manifest() {
        let root = super::repo_root();
        let manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
        assert!(
            manifest.lines().any(|l| l.trim() == "[workspace]"),
            "{manifest}"
        );
        assert!(manifest.contains("\"tools/xtask\""), "{manifest}");
    }
}
