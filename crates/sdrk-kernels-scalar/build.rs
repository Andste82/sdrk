//! Sets `cfg(sdrk_word32)` for the scalar forms that depend on the word size of the target.

// A build script talks to cargo through stdout.
#![allow(clippy::print_stdout)]

/// `cfg(sdrk_word32)`: the integer word of the target is 32 bits, the one hardware-class
/// predicate of the scalar code for the forms that depend on the word size (O6b, D3405): the
/// `i64` sums and products take two registers each there. 32-bit targets except wasm32, whose
/// virtual machine has 64-bit integer operations (and runs on 64-bit hosts).
fn word32() {
    println!("cargo::rustc-check-cfg=cfg(sdrk_word32)");
    let width = std::env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap_or_default();
    let family = std::env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    if width == "32" && !family.split(',').any(|f| f == "wasm") {
        println!("cargo::rustc-cfg=sdrk_word32");
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    word32();
}
