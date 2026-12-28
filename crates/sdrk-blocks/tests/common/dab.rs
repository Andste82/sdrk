//! The configurations of the OFDM blocks for DAB transmission mode I at 2.048 MS/s, from the
//! numbers of `sdrk_proto::dab`. Several test crates and the measurement take this file.
#![allow(dead_code, reason = "not every user takes every configuration")]

use sdrk_blocks::{
    BitOrder, CarrierRange, FftConfig, FrameSegment, Guard, Lcg, OfdmDemodConfig, OfdmEqualize,
    Permutation, SubcarrierDemapConfig, SymbolDemapConfig, SymbolDemapConstellation, ToLanesConfig,
};
use sdrk_proto::dab::MODE_I;

/// The null symbol and the symbols behind it.
static FRAME: [FrameSegment; MODE_I.symbols_per_frame + 1] = {
    let mut frame = [FrameSegment {
        len: MODE_I.symbol_len() as u32,
        keep: true,
    }; MODE_I.symbols_per_frame + 1];
    frame[0] = FrameSegment {
        len: MODE_I.null_len as u32,
        keep: false,
    };
    frame
};

/// The carriers -768 to 768.
static ACTIVE: [CarrierRange; 1] = [CarrierRange {
    first: -(MODE_I.carriers as i32 / 2),
    last: MODE_I.carriers as i32 / 2,
}];

/// The symbols of the transmission frame.
pub fn to_lanes() -> ToLanesConfig<'static> {
    ToLanesConfig {
        fft_size: MODE_I.fft_size,
        guard: Guard::Cp,
        guard_len: MODE_I.guard_len,
        frame: &FRAME,
        ..ToLanesConfig::default()
    }
}

/// The carriers in the order of the frequency interleaving.
pub fn subcarrier_demap() -> SubcarrierDemapConfig<'static> {
    let i = MODE_I.interleaving;
    SubcarrierDemapConfig {
        active: &ACTIVE,
        skip_dc: true,
        permutation: Permutation::Lcg(Lcg {
            a: i.a,
            c: i.c,
            modulus: i.modulus,
            keep_min: i.keep_min,
            keep_max: i.keep_max,
            skip: i.skip,
        }),
        ..SubcarrierDemapConfig::default()
    }
}

/// QPSK whose bit 0 is the positive level (EN 300 401, clause 14.5), the bits of the real parts
/// of a symbol before those of the imaginary parts.
pub fn symbol_demap() -> SymbolDemapConfig {
    SymbolDemapConfig {
        constellation: SymbolDemapConstellation::Qpsk,
        bit_order: BitOrder::Planar,
        planar_block: MODE_I.carriers,
        invert: true,
        ..SymbolDemapConfig::default()
    }
}

/// The receiver of synchronised samples.
pub fn ofdm_demod() -> OfdmDemodConfig<'static> {
    OfdmDemodConfig {
        to_lanes: to_lanes(),
        fft: FftConfig::default(),
        equalize: OfdmEqualize::Differential,
        subcarrier_demap: subcarrier_demap(),
        symbol_demap: symbol_demap(),
    }
}
