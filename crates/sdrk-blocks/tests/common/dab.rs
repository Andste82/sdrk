//! The configurations of the OFDM blocks for DAB transmission mode I at 2.048 MS/s, from the
//! numbers of `sdrk_proto::dab`. Several test crates and the measurement take this file.
#![allow(dead_code, reason = "not every user takes every configuration")]

use sdrk_blocks::{
    BitOrder, CarrierRange, DifferentialModConfig, DifferentialStart, FftConfig, FrameSegment,
    FromLanesConfig, Guard, IfftConfig, Lcg, OfdmDemodConfig, OfdmEqualize, OfdmModConfig,
    OfdmModulation, OfdmSyncConfig, Permutation, SubcarrierDemapConfig, SubcarrierMapConfig,
    SymbolDemapConfig, SymbolDemapConstellation, SymbolMapConfig, SymbolMapConstellation,
    ToLanesConfig,
};
use sdrk_kernels::C32;
use sdrk_proto::dab::{MODE_I, PRS};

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

/// The phase reference symbol on the lanes of a step.
static REFERENCE: [C32; MODE_I.fft_size] = {
    let mut step = [C32 { re: 0.0, im: 0.0 }; MODE_I.fft_size];
    let mut lane = 0;
    while lane < step.len() {
        let [re, im] = PRS.lane(lane);
        step[lane] = C32 { re, im };
        lane += 1;
    }
    step
};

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

/// The transmit side of [`symbol_demap`]: hard bits, 1.0 for bit 1.
pub fn symbol_map() -> SymbolMapConfig {
    SymbolMapConfig {
        constellation: SymbolMapConstellation::Qpsk,
        bit_order: BitOrder::Planar,
        planar_block: MODE_I.carriers,
        invert: true,
        ..SymbolMapConfig::default()
    }
}

/// The transmit side of [`subcarrier_demap`]; the frame counts the symbols with data.
pub fn subcarrier_map() -> SubcarrierMapConfig<'static> {
    let demap = subcarrier_demap();
    SubcarrierMapConfig {
        fft_size: MODE_I.fft_size,
        active: demap.active,
        skip_dc: demap.skip_dc,
        permutation: demap.permutation,
        frame_len: MODE_I.symbols_per_frame - 1,
    }
}

/// The transmit side of [`to_lanes`], without a window on the edges.
pub fn from_lanes() -> FromLanesConfig<'static> {
    FromLanesConfig {
        fft_size: MODE_I.fft_size,
        guard: Guard::Cp,
        guard_len: MODE_I.guard_len,
        frame: &FRAME,
        window_len: 0,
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

/// The transmit side of `differential_demod`: every frame begins with the phase reference symbol.
pub fn differential_mod() -> DifferentialModConfig<'static> {
    DifferentialModConfig {
        start: DifferentialStart::Reference,
        reference: &REFERENCE,
    }
}

/// The transmitter of [`ofdm_demod`], without a window on the edges.
pub fn ofdm_mod() -> OfdmModConfig<'static> {
    OfdmModConfig {
        symbol_map: symbol_map(),
        subcarrier_map: subcarrier_map(),
        modulation: OfdmModulation::Differential,
        differential_mod: differential_mod(),
        ifft: IfftConfig::default(),
        from_lanes: from_lanes(),
    }
}

/// The synchronisation of the transmission frame with the default thresholds and gains.
pub fn ofdm_sync() -> OfdmSyncConfig<'static> {
    OfdmSyncConfig {
        fft_size: MODE_I.fft_size,
        guard_len: MODE_I.guard_len,
        frame: &FRAME,
        reference: &REFERENCE,
        ..OfdmSyncConfig::default()
    }
}
