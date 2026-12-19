//! `cargo xtask`: see the library documentation.
#![forbid(unsafe_code)]
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::process::ExitCode;

use xtask::commands;

fn main() -> ExitCode {
    let root = xtask::repo_root();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match commands::run(&root, &args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("xtask: {error:#}");
            ExitCode::from(2)
        }
    }
}
