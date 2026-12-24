//! `cargo xtask check agents`: the project map of `AGENTS.md` names every top-level folder and
//! every crate, and nothing that does not exist.
//!
//! The map is the section `## Project map`. Each of its list items starts with the paths it
//! names, in code spans separated by `,` (`` - `a`, `b`: what they are ``). A top-level folder is
//! the first component of a tracked path in a folder; a crate is the folder of a tracked
//! `Cargo.toml` with a `[package]` section. Every named path must be a tracked folder, named
//! once.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::scan::Finding;

/// The file with the project map.
pub const AGENTS: &str = "AGENTS.md";

/// The heading of the map.
const MAP_HEADING: &str = "## Project map";

fn finding(path: &str, line: usize, message: String) -> Finding {
    Finding {
        path: PathBuf::from(path),
        line,
        message,
    }
}

/// The paths the map names, with their 1-based line.
#[must_use]
pub fn map_entries(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut inside = false;
    for (i, line) in text.lines().enumerate() {
        if line.starts_with("## ") || line.starts_with("# ") {
            inside = line.trim_end() == MAP_HEADING;
            continue;
        }
        let Some(mut rest) = inside.then(|| line.strip_prefix("- ")).flatten() else {
            continue;
        };
        while let Some(after) = rest.strip_prefix('`') {
            let Some((path, tail)) = after.split_once('`') else {
                break;
            };
            out.push((i + 1, path.trim_end_matches('/').to_string()));
            match tail.strip_prefix(", ") {
                Some(next) => rest = next,
                None => break,
            }
        }
    }
    out
}

/// The folders of the crates: of every tracked `Cargo.toml` (in a folder) whose text, given by
/// `manifest`, has a `[package]` section.
fn crate_folders(
    tracked: &BTreeSet<String>,
    manifest: impl Fn(&str) -> Option<String>,
) -> BTreeSet<&str> {
    tracked
        .iter()
        .filter_map(|p| p.strip_suffix("/Cargo.toml"))
        .filter(|dir| {
            manifest(&format!("{dir}/Cargo.toml"))
                .is_some_and(|t| t.lines().any(|l| l.trim() == "[package]"))
        })
        .collect()
}

/// The findings: an unnamed top-level folder or crate, a named path that is no tracked folder,
/// a path named twice, a missing map.
#[must_use]
pub fn check_map(
    tracked: &BTreeSet<String>,
    agents: Option<&str>,
    manifest: impl Fn(&str) -> Option<String>,
) -> Vec<Finding> {
    let Some(text) = agents else {
        return vec![finding(AGENTS, 0, "the project map is missing".into())];
    };
    let entries = map_entries(text);
    if entries.is_empty() {
        return vec![finding(
            AGENTS,
            0,
            format!("no section `{MAP_HEADING}` with named paths"),
        )];
    }
    let mut named: BTreeSet<&str> = BTreeSet::new();
    let mut out = Vec::new();
    for (line, path) in &entries {
        if !named.insert(path.as_str()) {
            out.push(finding(
                AGENTS,
                *line,
                format!("the map names `{path}` twice"),
            ));
        }
        let prefix = format!("{path}/");
        if path.is_empty() || !tracked.iter().any(|t| t.starts_with(&prefix)) {
            out.push(finding(
                AGENTS,
                *line,
                format!("the map names `{path}`, which is no tracked folder"),
            ));
        }
    }
    let folders: BTreeSet<&str> = tracked
        .iter()
        .filter_map(|p| p.split_once('/').map(|(top, _)| top))
        .collect();
    for folder in folders {
        if !named.contains(folder) {
            out.push(finding(
                AGENTS,
                0,
                format!("the map does not name the top-level folder `{folder}`"),
            ));
        }
    }
    for dir in crate_folders(tracked, manifest) {
        if !named.contains(dir) {
            out.push(finding(
                &format!("{dir}/Cargo.toml"),
                0,
                format!("the map of {AGENTS} does not name the crate `{dir}`"),
            ));
        }
    }
    out
}

/// The check under `root`.
///
/// # Errors
/// If the tracked files cannot be listed.
pub fn check(root: &Path) -> anyhow::Result<Vec<Finding>> {
    let tracked: BTreeSet<String> = crate::refs::tracked_files(root)?.into_iter().collect();
    let agents = std::fs::read_to_string(root.join(AGENTS)).ok();
    Ok(check_map(&tracked, agents.as_deref(), |p| {
        std::fs::read_to_string(root.join(p)).ok()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAP: &str = "# Title\n\n## Project map\n\n- `crates`: crates.\n\
         - `crates/a`, `crates/b`: two crates.\n- `docs/`: documents.\n- `top`: one.\n\
         \n## Where things go\n\n- `elsewhere`: not part of the map.\n";

    fn tracked(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|s| (*s).to_string()).collect()
    }

    fn manifests(path: &str) -> Option<String> {
        match path {
            "Cargo.toml" => Some("[workspace]\n".into()),
            "crates/ws/Cargo.toml" => Some("[workspace]\nmembers = []\n".into()),
            // A manifest that cannot be read names no crate.
            "crates/unread/Cargo.toml" => None,
            _ => Some("[package]\nname = \"x\"\n".into()),
        }
    }

    fn messages(f: &[Finding]) -> Vec<String> {
        f.iter().map(ToString::to_string).collect()
    }

    const GOOD: [&str; 8] = [
        "AGENTS.md",
        "Cargo.toml",
        "crates/a/Cargo.toml",
        "crates/b/Cargo.toml",
        "crates/unread/Cargo.toml",
        "crates/ws/Cargo.toml",
        "docs/README.md",
        "top/x.txt",
    ];

    #[test]
    fn the_entries_are_the_leading_code_spans_of_the_map_only() {
        let e = map_entries(MAP);
        let paths: Vec<&str> = e.iter().map(|(_, p)| p.as_str()).collect();
        assert_eq!(paths, ["crates", "crates/a", "crates/b", "docs", "top"]);
        assert_eq!(e[1].0, 6);
    }

    #[test]
    fn a_complete_map_passes() {
        let f = check_map(&tracked(&GOOD), Some(MAP), manifests);
        assert!(f.is_empty(), "{:?}", messages(&f));
    }

    #[test]
    fn an_unnamed_top_level_folder_fails() {
        let mut t = GOOD.to_vec();
        t.push("new/file.rs");
        let f = check_map(&tracked(&t), Some(MAP), manifests);
        assert_eq!(
            messages(&f),
            ["AGENTS.md: the map does not name the top-level folder `new`"]
        );
    }

    #[test]
    fn an_unnamed_crate_fails() {
        let mut t = GOOD.to_vec();
        t.push("crates/c/Cargo.toml");
        let f = check_map(&tracked(&t), Some(MAP), manifests);
        assert_eq!(
            messages(&f),
            ["crates/c/Cargo.toml: the map of AGENTS.md does not name the crate `crates/c`"]
        );
    }

    #[test]
    fn a_named_path_that_no_longer_exists_fails() {
        let t: Vec<&str> = GOOD
            .iter()
            .copied()
            .filter(|p| !p.starts_with("top/") && *p != "crates/b/Cargo.toml")
            .collect();
        let f = check_map(&tracked(&t), Some(MAP), manifests);
        assert_eq!(
            messages(&f),
            [
                "AGENTS.md:6: the map names `crates/b`, which is no tracked folder",
                "AGENTS.md:8: the map names `top`, which is no tracked folder",
            ]
        );
    }

    #[test]
    fn a_path_named_twice_fails() {
        let map = MAP.replace("- `top`: one.", "- `top`, `crates/a`: one.");
        let f = check_map(&tracked(&GOOD), Some(&map), manifests);
        assert_eq!(
            messages(&f),
            ["AGENTS.md:8: the map names `crates/a` twice"]
        );
    }

    #[test]
    fn a_missing_file_or_map_fails() {
        let t = tracked(&GOOD);
        assert_eq!(
            messages(&check_map(&t, None, manifests)),
            ["AGENTS.md: the project map is missing"]
        );
        assert_eq!(
            messages(&check_map(
                &t,
                Some("# Title\n\n- `crates`: x\n"),
                manifests
            )),
            ["AGENTS.md: no section `## Project map` with named paths"]
        );
    }

    #[test]
    fn the_map_of_the_repository_is_complete() {
        let f = check(&crate::repo_root()).unwrap();
        assert!(f.is_empty(), "{:?}", messages(&f));
    }
}
