//! Golden tests: the `symbol_demap` constellation `8psk` (`blocks/symbol_demap_8psk_c32`,
//! the max-log soft bits at the 8 points and the 8 decision boundaries) through `SymbolDemapBlock`,
//! bit for bit, in one call and one symbol per call. The order-8 Costas case
//! `costas/8psk_lock_c32_8192` is run by `golden_rrc_costas.rs` with the cases.
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation
)]

use sdrk_blocks::{Block, SymbolDemapBlock, SymbolDemapConfig, SymbolDemapConstellation};
use sdrk_kernels::{C32, Rate};
use sdrk_suite::VecStorage;
use sdrk_testkit::bit_exact;
use sdrk_testkit::golden::{self, Array, Tolerance};

#[test]
fn symbol_demap_8psk_matches_the_float32_model() {
    let case = golden::load("blocks", "symbol_demap_8psk_c32").unwrap();
    assert_eq!(case.param_str("constellation").unwrap(), "8psk");
    assert_eq!(case.tolerance, Tolerance::BitExact);
    let Array::CF32(input) = case.array("input").unwrap() else {
        panic!("input must be cf32");
    };
    let Array::F32(want) = case.array("expected").unwrap() else {
        panic!("expected must be f32");
    };
    assert_eq!(want.len(), 3 * input.len());
    assert_eq!(case.param_u64("symbols").unwrap() as usize, input.len());
    let cfg = SymbolDemapConfig {
        constellation: SymbolDemapConstellation::Psk8,
        scale: case.param_f64("scale").unwrap(),
        ..SymbolDemapConfig::default()
    };
    let rate = Rate::hz(1000).unwrap();
    let mut slice = SymbolDemapBlock::<C32, _>::new(&cfg, rate, &mut VecStorage).unwrap();
    let mut out = vec![0.0f32; want.len()];
    let p = slice.process(input, &mut out).unwrap();
    assert_eq!((p.consumed, p.produced), (input.len(), want.len()));
    assert_eq!(bit_exact(&out, want), None, "whole");
    let mut one = vec![0.0f32; want.len()];
    for (x, o) in input.iter().zip(one.chunks_exact_mut(3)) {
        let p = slice.process(core::slice::from_ref(x), o).unwrap();
        assert_eq!((p.consumed, p.produced), (1, 3));
    }
    assert_eq!(bit_exact(&one, want), None, "one symbol per call");
}
