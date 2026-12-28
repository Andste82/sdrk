//! `symbol_demap`: symbols to soft bits (`f32`, a value above 0 means bit 1) for real levels, BPSK,
//! QPSK, 4-FSK levels, 8PSK (max-log soft bits) and the square QAM of 16 to 1024 points
//! (piecewise-linear max-log soft bits, the kernel `qam_soft_bits`). A per-symbol map; the bit
//! order `planar` groups the bits of QPSK blocks.

use core::marker::PhantomData;

use sdrk_core::C32;
use sdrk_core::kernels::constellation::{Qam, QamSoftBits};
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};

use sdrk_proto::dab::MODE_I;

use super::{PRESET_DAB_MODE1, PRESET_OPTIONS, check_count, multiply_rate, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::StreamElem;
use crate::storage::{Plan, Storage};

/// The names of the `constellation` choice, in index order: the constellations of `symbol_map`,
/// `costas` and `equalize` at their indices (the names and values of the `constellation` of every
/// block), then the real alphabets `real` and `fsk4` that only `symbol_demap` has.
const CONSTELLATION_OPTIONS: &[&str] = &[
    "bpsk", "qpsk", "8psk", "qam16", "qam64", "qam256", "qam1024", "real", "fsk4",
];

/// The Gray mapping of 8PSK: entry `g = b0 4 + b1 2 + b2` (bit 0 first, the most
/// significant) is the symbol index `k` of the point `exp(j (2 pi k / 8 + pi / 8))`: `000 -> 0, 001
/// -> 1, 011 -> 2, 010 -> 3, 110 -> 4, 111 -> 5, 101 -> 6, 100 -> 7`, so neighbouring points differ
/// in one bit. Shared by `symbol_demap` (`8psk`), `psk_mod` and the tests.
///
/// ```
/// use sdrk_blocks::PSK8_GRAY;
/// assert_eq!(PSK8_GRAY, [0, 1, 3, 2, 7, 6, 4, 5]);
/// // Neighbouring symbols differ in exactly one bit.
/// let mut g_of_k = [0u8; 8];
/// for (g, &k) in PSK8_GRAY.iter().enumerate() {
///     g_of_k[k as usize] = g as u8;
/// }
/// for k in 0..8 {
///     assert_eq!((g_of_k[k] ^ g_of_k[(k + 1) % 8]).count_ones(), 1);
/// }
/// ```
pub const PSK8_GRAY: [u8; 8] = [0, 1, 3, 2, 7, 6, 4, 5];

/// The inverse of [`PSK8_GRAY`]: entry `k` is the Gray code `g` of the symbol index `k`.
pub(crate) const PSK8_CODE: [u8; 8] = [0, 1, 3, 2, 6, 7, 5, 4];

/// `cos(pi / 8)` rounded once to `f32`.
#[allow(
    clippy::excessive_precision,
    reason = "the literal is the shortest decimal that reads back as the f32 of cos(pi / 8)"
)]
pub(crate) const C8: f32 = 0.923_879_5;
/// `sin(pi / 8)` rounded once to `f32`.
#[allow(
    clippy::excessive_precision,
    reason = "the literal is the shortest decimal that reads back as the f32 of sin(pi / 8)"
)]
pub(crate) const S8: f32 = 0.382_683_43;

/// The 8PSK points `exp(j (2k + 1) pi / 8)` in index order `k = 0 .. 7`, each part the `f32`
/// of the exact value.
pub(crate) const PSK8_POINTS: [(f32, f32); 8] = [
    (C8, S8),
    (S8, C8),
    (-S8, C8),
    (-C8, S8),
    (-C8, -S8),
    (-S8, -C8),
    (S8, -C8),
    (C8, -S8),
];

/// The `f32` nearest to 2/3: the threshold between the inner (±1/3) and the outer (±1) levels
/// of 4-FSK.
const TWO_THIRDS: f32 = 2.0 / 3.0;

const BIT_ORDER_OPTIONS: &[&str] = &["interleaved", "planar"];

/// The largest `planar_block`.
const MAX_PLANAR_BLOCK: usize = 65_536;

/// Smallest `scale` (B-symbol_demap-2).
const MIN_SCALE: f64 = 1e-9;
/// Largest `scale` (B-symbol_demap-2).
const MAX_SCALE: f64 = 1e9;

/// The `scale` parameter.
pub(crate) const SCALE_PARAM: ParamDesc = ParamDesc {
    name: "scale",
    unit: Unit::None,
    kind: ParamKind::F64 {
        min: MIN_SCALE,
        max: MAX_SCALE,
        default: Some(1.0),
    },
    typical: "1.0; 2 / sigma^2 for log-likelihood ratios",
    mutability: Mutability::Runtime,
    description: "Factor of every soft bit.",
};

/// The `bit_order` parameter.
pub(crate) const BIT_ORDER_PARAM: ParamDesc = ParamDesc {
    name: "bit_order",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: BIT_ORDER_OPTIONS,
        default: 0,
    },
    typical: "interleaved; planar for DAB",
    mutability: Mutability::Build,
    description: "interleaved (the bits of a symbol follow each other) or planar (per \
        block of planar_block symbols first the bits of the real parts, then those of \
        the imaginary parts; qpsk, and bpsk without effect).",
};

/// The `planar_block` parameter.
pub(crate) const PLANAR_BLOCK_PARAM: ParamDesc = ParamDesc {
    name: "planar_block",
    unit: Unit::None,
    kind: ParamKind::I64 {
        min: 0,
        max: MAX_PLANAR_BLOCK as i64,
        default: Some(0),
    },
    typical: "0; the active carriers of an OFDM symbol with planar",
    mutability: Mutability::Build,
    description: "Symbols of a planar block; planar with qpsk needs at least 1.",
};

/// The `invert` parameter.
pub(crate) const INVERT_PARAM: ParamDesc = ParamDesc {
    name: "invert",
    unit: Unit::None,
    kind: ParamKind::Bool { default: false },
    typical: "false; true for DAB",
    mutability: Mutability::Build,
    description: "Negates every soft bit: swaps the bits 0 and 1 of the constellation.",
};

/// Description of the `symbol_demap` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "symbol_demap",
    summary: "Turns symbols into soft bits: f32 values whose sign is the bit and whose size is \
        the confidence.",
    details: "Maps every input symbol to bits-per-symbol soft bits in the order of the \
        constellation: real (f32 input, 1 bit: scale x), bpsk (C32 input, 1 bit: scale re), \
        qpsk (C32 input, 2 bits, Gray, the 4-QAM grid of one bit per axis in the units of \
        the QAM below: scale re sqrt(2) for bit 0, then scale im sqrt(2) for bit 1), fsk4 (f32 \
        input, the 4-FSK levels +1, +1/3, -1/3, -1 of fsk_mod, 2 bits: scale (-v) for bit 0, \
        which is 1 for the negative levels, then scale (|v| - 2/3) for bit 1, which is 1 for \
        the outer levels), 8psk (C32 input, the points exp(j (2 pi k / 8 + pi / 8)) of psk_mod \
        with the Gray code b0 b1 b2, 3 bits, max-log: scale (min |y - p|^2 over the points \
        whose bit is 0 - the same minimum over the points whose bit is 1) / 4 for each bit), \
        qam16, qam64, qam256 and qam1024 (C32 input, the unit-power Gray square QAM of \
        symbol_map: the first half of the bits from the in-phase level, the second half from \
        the quadrature level, 4, 6, 8 or 10 bits, the piecewise-linear max-log form per axis \
        with b bits per axis and v = component sqrt(E), E = 10, 42, 170 or 682: t0 = v, ti = \
        2^(b - i) - |t(i - 1)|, the soft bits scale ti; qam16 scale v, scale (2 - |v|); qam64 \
        scale v, scale (4 - |v|), scale (2 - ||v| - 4|)). A soft bit above 0 means bit 1, at or below 0 bit 0, and its magnitude is the confidence; \
        this convention holds for the whole project (frame_decode reads it). Place it after \
        symbol_sync (and carrier recovery for PSK). A receiver that wants log-likelihood \
        ratios sets scale to 2 / sigma^2 of the noise per component. NaN and infinite \
        symbols pass through as NaN and infinite soft bits, except for 8psk: there an \
        infinite symbol, or one so large that its squared distances overflow (a part above \
        about 1.8e19), gives NaN soft bits (inf - inf). invert negates every soft bit, for a \
        mapping in which the bit 0 is the positive level (DAB). bit_order planar, for qpsk, \
        groups the bits of each block of planar_block symbols: first the bits of all real parts, \
        then those of all imaginary parts; bpsk has one bit per symbol and is not affected. The \
        preset dab_mode1 sets the mapping of DAB transmission mode I. Delay 0; the output rate is \
        the symbol rate times the bits per symbol.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32, PortType::F32],
        description: "Symbols, one sample per symbol: f32 for real and fsk4, C32 for bpsk, qpsk, \
            8psk and the QAM.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::F32],
        description: "Soft bits, bits-per-symbol samples per input symbol; above 0 is a 1.",
    }],
    params: &[
        ParamDesc {
            name: "preset",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: PRESET_OPTIONS,
                default: 0,
            },
            typical: "dab_mode1 for DAB",
            mutability: Mutability::Build,
            description: "Sets constellation, bit_order, planar_block and invert: none, or \
                dab_mode1 (qpsk, planar, 1536, true). A parameter given beside it wins.",
        },
        ParamDesc {
            name: "constellation",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: CONSTELLATION_OPTIONS,
                default: 0,
            },
            typical: "bpsk; real after an FSK discriminator, qpsk for QPSK, fsk4 for 4-FSK, \
                8psk for 8PSK, qam16 to qam1024 for QAM",
            mutability: Mutability::Build,
            description: "The symbol alphabet: real (f32, 1 bit), bpsk (C32, 1 bit), qpsk \
                (C32, 2 bits, re sqrt(2) then im sqrt(2)), fsk4 (f32, 2 bits, -v then |v| - 2/3), 8psk (C32, \
                3 bits, max-log, Gray), qam16 (C32, 4 bits), qam64 (C32, 6 bits), qam256 (C32, \
                8 bits) or qam1024 (C32, 10 bits; the QAM Gray, in-phase bits first, \
                piecewise-linear max-log).",
        },
        SCALE_PARAM,
        BIT_ORDER_PARAM,
        PLANAR_BLOCK_PARAM,
        INVERT_PARAM,
    ],
    required: &[],
};

/// The symbol alphabet of [`SymbolDemapBlock`].
///
/// ```
/// use sdrk_blocks::SymbolDemapConstellation;
/// assert_eq!(SymbolDemapConstellation::Qpsk.bits_per_symbol(), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SymbolDemapConstellation {
    /// Real levels (`f32` input), one bit: `scale x`.
    Real,
    /// BPSK (`C32` input), one bit: `scale re`.
    Bpsk,
    /// QPSK (`C32` input), two bits (Gray), the 4-QAM grid
    /// [`sdrk_core::kernels::constellation::Qam::Qpsk`] in the grid units of every square QAM
    /// (`v = component √2`): `scale v` of the in-phase part (bit 0), then of the quadrature part
    /// (bit 1), so a point `(±1/√2, ±1/√2)` gives `±scale` (K-qam_soft_bits-6).
    Qpsk,
    /// 4-FSK levels `+1, +1/3, -1/3, -1` (`f32` input), two bits: `scale (-v)` (bit 0, 1 for
    /// the negative levels), `scale (|v| - 2/3)` (bit 1, 1 for the outer levels).
    Fsk4,
    /// 8PSK (`C32` input), three bits `b0 b1 b2` of the Gray code [`PSK8_GRAY`], max-log:
    /// `scale ((m0 - m1) / 4)` with `m0`, `m1` the smallest squared distance to the points
    /// whose bit is 0 and 1.
    Psk8,
    /// 16-QAM (`C32` input), four bits: the Gray code of the in-phase level (`b0 b1`), then of
    /// the quadrature level (`b2 b3`) of [`sdrk_core::kernels::constellation::Qam::Qam16`]; per
    /// axis with `v = component √10`: `scale v`, `scale (2 - |v|)`.
    Qam16,
    /// 64-QAM (`C32` input), six bits: the Gray code of the in-phase level (`b0 b1 b2`), then
    /// of the quadrature level (`b3 b4 b5`) of
    /// [`sdrk_core::kernels::constellation::Qam::Qam64`]; per axis with `v = component √42`:
    /// `scale v`, `scale (4 - |v|)`, `scale (2 - ||v| - 4|)`.
    Qam64,
    /// 256-QAM (`C32` input), eight bits: the Gray code of the in-phase level (`b0 .. b3`),
    /// then of the quadrature level (`b4 .. b7`) of
    /// [`sdrk_core::kernels::constellation::Qam::Qam256`]; per axis with `v = component √170`:
    /// `t0 = v`, `ti = 2^(4 - i) - |t(i - 1)|`, the soft bits `scale ti`.
    Qam256,
    /// 1024-QAM (`C32` input), ten bits: the Gray code of the in-phase level (`b0 .. b4`), then
    /// of the quadrature level (`b5 .. b9`) of
    /// [`sdrk_core::kernels::constellation::Qam::Qam1024`]; per axis with `v = component √682`:
    /// `t0 = v`, `ti = 2^(5 - i) - |t(i - 1)|`, the soft bits `scale ti`.
    Qam1024,
}

impl SymbolDemapConstellation {
    /// Soft bits per input symbol.
    pub const fn bits_per_symbol(self) -> usize {
        match self {
            Self::Real | Self::Bpsk => 1,
            Self::Qpsk | Self::Fsk4 => 2,
            Self::Psk8 => 3,
            Self::Qam16 => 4,
            Self::Qam64 => 6,
            Self::Qam256 => 8,
            Self::Qam1024 => 10,
        }
    }

    /// The input type the constellation takes.
    ///
    /// ```
    /// use sdrk_blocks::{PortType, SymbolDemapConstellation};
    /// assert_eq!(SymbolDemapConstellation::Real.input_type(), PortType::F32);
    /// assert_eq!(SymbolDemapConstellation::Bpsk.input_type(), PortType::C32);
    /// assert_eq!(SymbolDemapConstellation::Fsk4.input_type(), PortType::F32);
    /// ```
    pub const fn input_type(self) -> PortType {
        match self {
            Self::Real | Self::Fsk4 => PortType::F32,
            Self::Bpsk
            | Self::Qpsk
            | Self::Psk8
            | Self::Qam16
            | Self::Qam64
            | Self::Qam256
            | Self::Qam1024 => PortType::C32,
        }
    }

    const fn index(self) -> u16 {
        match self {
            Self::Bpsk => 0,
            Self::Qpsk => 1,
            Self::Psk8 => 2,
            Self::Qam16 => 3,
            Self::Qam64 => 4,
            Self::Qam256 => 5,
            Self::Qam1024 => 6,
            Self::Real => 7,
            Self::Fsk4 => 8,
        }
    }

    const fn from_index(i: u16) -> Self {
        match i {
            1 => Self::Qpsk,
            2 => Self::Psk8,
            3 => Self::Qam16,
            4 => Self::Qam64,
            5 => Self::Qam256,
            6 => Self::Qam1024,
            7 => Self::Real,
            8 => Self::Fsk4,
            _ => Self::Bpsk,
        }
    }
}

/// The order of the soft bits of [`SymbolDemapBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum BitOrder {
    /// The bits of a symbol follow each other.
    #[default]
    Interleaved,
    /// Per block of `planar_block` QPSK symbols first the bits of the real parts, then those of
    /// the imaginary parts.
    Planar,
}

/// Configuration of [`SymbolDemapBlock`].
///
/// ```
/// use sdrk_blocks::{SymbolDemapConfig, SymbolDemapConstellation};
/// let cfg = SymbolDemapConfig::default();
/// assert_eq!((cfg.constellation, cfg.scale), (SymbolDemapConstellation::Bpsk, 1.0));
/// assert!(cfg.validate().is_ok());
/// assert!(SymbolDemapConfig { scale: 0.0, ..cfg }.validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymbolDemapConfig {
    /// The symbol alphabet.
    pub constellation: SymbolDemapConstellation,
    /// Factor of every soft bit (1e-9 to 1e9; changeable at run time).
    pub scale: f64,
    /// The order of the soft bits.
    pub bit_order: BitOrder,
    /// Symbols of a planar block (0 to 65 536; at least 1 for `planar` with `qpsk`).
    pub planar_block: usize,
    /// Negates every soft bit.
    pub invert: bool,
}

impl Default for SymbolDemapConfig {
    fn default() -> Self {
        Self {
            constellation: SymbolDemapConstellation::Bpsk,
            scale: 1.0,
            bit_order: BitOrder::Interleaved,
            planar_block: 0,
            invert: false,
        }
    }
}

fn check_scale(v: f64) -> Result<()> {
    if (MIN_SCALE..=MAX_SCALE).contains(&v) {
        Ok(())
    } else {
        Err(Error::OutOfRange {
            name: "scale",
            min: MIN_SCALE,
            max: MAX_SCALE,
            got: v,
        })
    }
}

impl SymbolDemapConfig {
    /// The mapping of DAB transmission mode I (the preset `dab_mode1`): QPSK whose bit 0 is the
    /// positive level (EN 300 401, clause 14.5), planar per OFDM symbol.
    pub fn dab_mode1() -> Self {
        let mut cfg = Self::default();
        cfg.apply_dab_mode1();
        cfg
    }

    fn apply_dab_mode1(&mut self) {
        self.constellation = SymbolDemapConstellation::Qpsk;
        self.bit_order = BitOrder::Planar;
        self.planar_block = MODE_I.carriers;
        self.invert = true;
    }

    /// Checks the ranges and the bit order.
    ///
    /// # Errors
    /// `OutOfRange` for `scale` outside 1e-9 to 1e9 (NaN included) and for `planar_block` above
    /// 65 536; `InvalidParameter` for `planar` with a constellation other than `qpsk` and `bpsk`
    /// (`bit_order`) or, with `qpsk`, without a `planar_block`.
    pub fn validate(&self) -> Result<()> {
        check_scale(self.scale)?;
        check_count("planar_block", self.planar_block, 0, MAX_PLANAR_BLOCK)?;
        if self.bit_order == BitOrder::Planar {
            match self.constellation {
                SymbolDemapConstellation::Bpsk => {}
                SymbolDemapConstellation::Qpsk if self.planar_block > 0 => {}
                SymbolDemapConstellation::Qpsk => {
                    return Err(Error::InvalidParameter {
                        name: "planar_block",
                        reason: "planar needs the number of symbols of a block",
                    });
                }
                _ => {
                    return Err(Error::InvalidParameter {
                        name: "bit_order",
                        reason: "planar is defined for qpsk and bpsk",
                    });
                }
            }
        }
        Ok(())
    }

    /// The symbols of a planar block, if the block reorders its bits.
    fn planar(&self) -> Option<usize> {
        (self.bit_order == BitOrder::Planar && self.constellation == SymbolDemapConstellation::Qpsk)
            .then_some(self.planar_block)
    }

    /// Sets a parameter by its description name; checks kind and range. `preset` `dab_mode1` sets
    /// the parameters it names, `none` changes nothing.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "preset" => {
                if value.as_choice()? == PRESET_DAB_MODE1 {
                    self.apply_dab_mode1();
                }
            }
            "constellation" => {
                self.constellation = SymbolDemapConstellation::from_index(value.as_choice()?);
            }
            "scale" => self.scale = value.as_f64()?,
            "bit_order" => {
                self.bit_order = if value.as_choice()? == 1 {
                    BitOrder::Planar
                } else {
                    BitOrder::Interleaved
                };
            }
            "planar_block" => self.planar_block = value.as_usize()?,
            "invert" => self.invert = value.as_bool()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter; `preset` is the preset whose values the configuration holds.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "preset" => {
                let mut preset = *self;
                preset.apply_dab_mode1();
                Ok(ParamValue::Choice(if preset == *self {
                    PRESET_DAB_MODE1
                } else {
                    0
                }))
            }
            "constellation" => Ok(ParamValue::Choice(self.constellation.index())),
            "scale" => Ok(ParamValue::F64(self.scale)),
            "bit_order" => Ok(ParamValue::Choice(match self.bit_order {
                BitOrder::Interleaved => 0,
                BitOrder::Planar => 1,
            })),
            "planar_block" => Ok(ParamValue::I64(
                i64::try_from(self.planar_block).unwrap_or(i64::MAX),
            )),
            "invert" => Ok(ParamValue::Bool(self.invert)),
            _ => unknown(),
        }
    }
}

/// An input sample type of [`SymbolDemapBlock`]: `f32` (constellations `real` and `fsk4`) or `C32`
/// (`bpsk`, `qpsk`, `8psk`, `qam16`, `qam64`, `qam256`, `qam1024`).
///
/// ```
/// use sdrk_blocks::SymbolDemapElem;
/// use sdrk_kernels::C32;
/// assert_eq!(C32::new(0.5, -2.0).parts(), (0.5, -2.0));
/// assert_eq!(0.25f32.parts(), (0.25, 0.0));
/// ```
pub trait SymbolDemapElem: StreamElem {
    /// Real and imaginary part (`f32`: the value and 0).
    fn parts(self) -> (f32, f32);
}

impl SymbolDemapElem for f32 {
    #[inline]
    fn parts(self) -> (f32, f32) {
        (self, 0.0)
    }
}

impl SymbolDemapElem for C32 {
    #[inline]
    fn parts(self) -> (f32, f32) {
        (self.re, self.im)
    }
}

/// The soft bits of the symbols in `input`, `scale * component` (the real part) each, one per
/// symbol. Takes `min(input.len(), output.len())` symbols and returns that count (shared by
/// `symbol_demap` and `psk_demod`; QPSK goes through [`qam_soft_bits`], the grid units of every
/// square QAM, K-qam_soft_bits-6).
pub(crate) fn soft_bits<T: SymbolDemapElem>(scale: f32, input: &[T], output: &mut [f32]) -> usize {
    for (o, &x) in output.iter_mut().zip(input) {
        *o = scale * x.parts().0;
    }
    input.len().min(output.len())
}

/// Symbol slicer: `T` symbols in (`f32` for `real` and `fsk4`, `C32` for `bpsk`, `qpsk`,
/// `8psk` and `qam16` to `qam1024`), `f32` soft bits out, `bits_per_symbol` per symbol; a soft bit `> 0` means bit 1 and
/// its magnitude is the confidence.
///
/// Each soft bit is one `f32` product `scale * component` (`scale` rounded once to `f32`); for
/// `fsk4` the components are `-v` and `|v| - 2/3` (the `f32` nearest to 2/3); for `8psk` they
/// are `(m0 - m1) * 0.25` from the squared distances to the points; for `qpsk` and `qam16`
/// to `qam1024` `t0 = v`, `ti = 2^(b - i) - |t(i - 1)|` per axis of `b` bits
/// with `v = component * √E` (one `f32` product, `√E` rounded once to `f32`; `qpsk` `v` with
/// `E = 2`, 16-QAM `v`, `2 - |v|`; see
/// [`SymbolDemapConstellation`]).
/// A call takes `min(input.len(), output.len() / bits_per_symbol)` symbols. Timing: constant
/// ratio `bits_per_symbol / 1`, delay 0. With `invert` every soft bit is negated.
///
/// `planar` with `qpsk` writes per block of `planar_block` symbols the bits of the real parts,
/// then those of the imaginary parts, which it holds in a storage of `planar_block` values. The
/// last symbol of a block stays in the input until its last bit is written. Every other
/// configuration has no state and needs no storage.
///
/// ```
/// use sdrk_kernels::{Rate, C32};
/// use sdrk_blocks::{
///     ArenaStorage, Block, ParamValue, SymbolDemapBlock, SymbolDemapConfig, SymbolDemapConstellation,
/// };
/// let mut arena = ArenaStorage::new(&mut []);
/// let cfg = SymbolDemapConfig {
///     constellation: SymbolDemapConstellation::Qpsk,
///     scale: 2.0,
///     ..SymbolDemapConfig::default()
/// };
/// let mut demap = SymbolDemapBlock::<C32, _>::new(&cfg, Rate::hz(1200)?, &mut arena)?;
/// let mut bits = [0.0f32; 4];
/// let p = demap.process(&[C32::new(0.5, -1.0), C32::new(-0.25, 0.75)], &mut bits)?;
/// assert_eq!((p.consumed, p.produced), (2, 4));
/// // re √2 (bit 0), then im √2 (bit 1): the grid units of every square QAM
/// let r2 = core::f32::consts::SQRT_2;
/// assert_eq!(bits, [2.0 * (0.5 * r2), 2.0 * (-1.0 * r2), 2.0 * (-0.25 * r2), 2.0 * (0.75 * r2)]);
/// demap.set_param("scale", ParamValue::F64(1.0))?;
/// // `real` needs f32 symbols
/// let real = SymbolDemapConfig { constellation: SymbolDemapConstellation::Real, ..cfg };
/// assert!(SymbolDemapBlock::<C32, _>::new(&real, Rate::hz(1200)?, &mut arena).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SymbolDemapBlock<T: SymbolDemapElem, S: Storage> {
    config: SymbolDemapConfig,
    planar: Option<Planar<S>>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: SymbolDemapElem, S: Storage> core::fmt::Debug for SymbolDemapBlock<T, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SymbolDemapBlock")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// The bit order `planar`: the soft bits of the imaginary parts of the block in progress.
struct Planar<S: Storage> {
    held: S::Buf<f32>,
    /// Soft bits of the block written so far, below two per symbol.
    at: usize,
}

impl<S: Storage> Planar<S> {
    /// QPSK symbols to soft bits with the factor `s`, the values of `qam_soft_bits` in the
    /// planar order.
    fn process<T: SymbolDemapElem>(&mut self, s: f32, input: &[T], output: &mut [f32]) -> Progress {
        let held = self.held.as_mut();
        let block = held.len();
        let (mut consumed, mut produced) = (0, 0);
        loop {
            let x = input.get(consumed..).unwrap_or_default();
            let out = output.get_mut(produced..).unwrap_or_default();
            // The last symbol of the block, still in the input, stands for the bits that wait.
            if x.is_empty() || out.is_empty() {
                break;
            }
            let n = if self.at < block {
                let held = held.get_mut(self.at..).unwrap_or_default();
                let n = x.len().min(out.len()).min(held.len());
                for ((o, h), v) in out.iter_mut().zip(held).zip(x) {
                    let (re, im) = v.parts();
                    *o = s * (re * core::f32::consts::SQRT_2);
                    *h = s * (im * core::f32::consts::SQRT_2);
                }
                consumed += n;
                if self.at + n == block {
                    consumed -= 1;
                }
                n
            } else {
                let held = held.get(self.at - block..).unwrap_or_default();
                let n = out.len().min(held.len());
                for (o, h) in out.iter_mut().zip(held) {
                    *o = *h;
                }
                if n == held.len() {
                    consumed += 1;
                }
                n
            };
            produced += n;
            self.at += n;
            if self.at == 2 * block {
                self.at = 0;
            }
        }
        Progress { consumed, produced }
    }
}

impl<T: SymbolDemapElem, S: Storage> SymbolDemapBlock<T, S> {
    /// Checks the range and that the constellation takes `T`.
    fn check(config: &SymbolDemapConfig) -> Result<()> {
        config.validate()?;
        if config.constellation.input_type() == T::PORT_TYPE {
            Ok(())
        } else {
            Err(Error::InvalidParameter {
                name: "constellation",
                reason: "real and fsk4 need f32 input; bpsk, qpsk, 8psk and the qam constellations \
                    need c32 input",
            })
        }
    }

    /// Creates the block.
    ///
    /// # Errors
    /// See [`SymbolDemapConfig::validate`]; `InvalidParameter` for a constellation that does not
    /// take `T` (`real` and `fsk4` need `f32`, `bpsk`, `qpsk`, `8psk` and `qam16` to `qam1024`
    /// need `C32`); `Storage` if the storage is too small.
    pub fn new(config: &SymbolDemapConfig, _rate_in: Rate, storage: &mut S) -> Result<Self> {
        Self::check(config)?;
        let planar = match config.planar() {
            Some(block) => Some(Planar {
                held: storage.alloc::<f32>(block)?,
                at: 0,
            }),
            None => None,
        };
        Ok(Self {
            config: *config,
            planar,
            _marker: PhantomData,
        })
    }

    /// Exact bytes of storage the block needs: 4 per symbol of a planar block, otherwise 0.
    ///
    /// # Errors
    /// As [`SymbolDemapBlock::new`].
    pub fn storage_bytes(config: &SymbolDemapConfig, _rate_in: Rate) -> Result<usize> {
        Self::check(config)?;
        let mut plan = Plan::default();
        plan.add::<f32>(config.planar().unwrap_or(0))?;
        Ok(plan.bytes())
    }

    /// Output rate: the input rate times the bits per symbol.
    ///
    /// # Errors
    /// As [`SymbolDemapBlock::new`].
    pub fn rate_out(config: &SymbolDemapConfig, rate_in: Rate) -> Result<Rate> {
        Self::check(config)?;
        multiply_rate(rate_in, config.constellation.bits_per_symbol())
    }

    /// The configuration of the block.
    pub fn config(&self) -> SymbolDemapConfig {
        self.config
    }
}

impl<T: SymbolDemapElem, S: Storage> Block for SymbolDemapBlock<T, S> {
    type In = T;
    type Out = f32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[T], output: &mut [f32]) -> Result<Progress> {
        let s = self.config.scale as f32;
        let s = if self.config.invert { -s } else { s };
        if let Some(planar) = &mut self.planar {
            return Ok(planar.process(s, input, output));
        }
        let n = match self.config.constellation {
            SymbolDemapConstellation::Qpsk => qam_soft_bits(Qam::Qpsk, s, input, output)?,
            SymbolDemapConstellation::Fsk4 => {
                for (o, &x) in output.chunks_exact_mut(2).zip(input) {
                    let v = x.parts().0;
                    if let [b0, b1] = o {
                        (*b0, *b1) = fsk4_bits(s, v);
                    }
                }
                input.len().min(output.len() / 2)
            }
            SymbolDemapConstellation::Psk8 => {
                for (o, &x) in output.chunks_exact_mut(3).zip(input) {
                    let (re, im) = x.parts();
                    o.copy_from_slice(&psk8_bits(s, re, im));
                }
                input.len().min(output.len() / 3)
            }
            SymbolDemapConstellation::Qam16 => qam_soft_bits(Qam::Qam16, s, input, output)?,
            SymbolDemapConstellation::Qam64 => qam_soft_bits(Qam::Qam64, s, input, output)?,
            SymbolDemapConstellation::Qam256 => qam_soft_bits(Qam::Qam256, s, input, output)?,
            SymbolDemapConstellation::Qam1024 => qam_soft_bits(Qam::Qam1024, s, input, output)?,
            _ => soft_bits(s, input, output),
        };
        Ok(Progress {
            consumed: n,
            produced: n * self.config.constellation.bits_per_symbol(),
        })
    }

    fn timing(&self) -> BlockTiming {
        let bits = self.config.constellation.bits_per_symbol() as u64;
        BlockTiming {
            ratio: Ratio::new(bits, 1).unwrap_or(Ratio::ONE),
            kind: RatioKind::Constant,
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        if let Some(planar) = &mut self.planar {
            planar.at = 0;
        }
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match runtime_param(&DESCRIPTION, name, &value)? {
            "scale" => {
                let v = value.as_f64()?;
                self.config.scale = v;
                Ok(())
            }
            _ => unknown(),
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}

/// The two soft bits of a 4-FSK level `v` with the factor `s`: `s (-v)` (bit 0, 1 for the
/// negative levels) and `s (|v| - 2/3)` (bit 1, 1 for the outer levels). Shared by `symbol_demap`
/// (`fsk4`) and `fsk_demod`.
#[inline]
pub(crate) fn fsk4_bits(s: f32, v: f32) -> (f32, f32) {
    (s * -v, s * (libm::fabsf(v) - TWO_THIRDS))
}

/// The three max-log soft bits `b0, b1, b2` of the 8PSK symbol `(re, im)` with the factor `s` : for
/// bit `i`, `s ((m0 - m1) * 0.25)` with `m0` (`m1`) the smallest squared distance `dr dr + di di`
/// (`dr = re - p.re`, `di = im - p.im`) to the points whose Gray bit `i` is 0 (1). Each minimum
/// starts at the first point of its set in index order and takes a later point only when it is
/// strictly nearer (`d < m`), so a tie keeps the lower index and a NaN distance propagates; an
/// infinite input gives `inf - inf`, a NaN soft bit (B-symbol_demap-3). Shared by `symbol_demap`
/// (`8psk`) and `psk_demod`.
#[inline]
pub(crate) fn psk8_bits(s: f32, re: f32, im: f32) -> [f32; 3] {
    let mut dist = [0.0f32; 8];
    for (d, &(pr, pi)) in dist.iter_mut().zip(&PSK8_POINTS) {
        let dr = re - pr;
        let di = im - pi;
        *d = dr * dr + di * di;
    }
    let mut out = [0.0f32; 3];
    for (bit, o) in out.iter_mut().enumerate() {
        let shift = 2 - bit;
        let (mut m0, mut m1) = (None::<f32>, None::<f32>);
        for (&d, &g) in dist.iter().zip(&PSK8_CODE) {
            let m = if (g >> shift) & 1 == 0 {
                &mut m0
            } else {
                &mut m1
            };
            *m = match *m {
                Some(v) if d < v => Some(d),
                Some(v) => Some(v),
                None => Some(d),
            };
        }
        let (m0, m1) = (m0.unwrap_or(0.0), m1.unwrap_or(0.0));
        *o = s * ((m0 - m1) * 0.25);
    }
    out
}

/// The QAM soft bits of the symbols in `input` with the factor `s`, by the kernel
/// `qam_soft_bits` of the facade (the SIMD backend where the build has it): takes `min(input.len(),
/// output.len() / bits)` symbols and returns that count (shared by `symbol_demap` and `qam_demod`).
///
/// # Errors
/// `Core(Internal)` if `T` is not `C32` (the constructors allow the QAM constellations only for `C32`).
#[inline]
pub(crate) fn qam_soft_bits<T: SymbolDemapElem>(
    qam: Qam,
    s: f32,
    input: &[T],
    output: &mut [f32],
) -> Result<usize> {
    let bits = qam.bits_per_symbol();
    let n = input.len().min(output.len() / bits);
    let symbols = bytemuck::try_cast_slice::<T, C32>(input)
        .ok()
        .filter(|_| T::PORT_TYPE == PortType::C32)
        .and_then(|x| x.get(..n));
    match (symbols, output.get_mut(..n * bits)) {
        (Some(x), Some(o)) => Sdrk.qam_soft_bits(qam, x, o, s)?,
        _ => {
            return Err(
                sdrk_core::Error::Internal("symbol_demap: QAM soft bits need C32 symbols").into(),
            );
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::{C8, PSK8_CODE, PSK8_GRAY, PSK8_POINTS, S8, psk8_bits};

    #[test]
    fn the_8psk_tables_agree() {
        let a = core::f64::consts::PI / 8.0;
        assert_eq!(C8.to_bits(), (libm::cos(a) as f32).to_bits());
        assert_eq!(S8.to_bits(), (libm::sin(a) as f32).to_bits());
        for (k, &(re, im)) in PSK8_POINTS.iter().enumerate() {
            let a = f64::from(2 * k as u32 + 1) * core::f64::consts::PI / 8.0;
            assert_eq!(re.to_bits(), (libm::cos(a) as f32).to_bits(), "{k}");
            assert_eq!(im.to_bits(), (libm::sin(a) as f32).to_bits(), "{k}");
        }
        for (g, &k) in PSK8_GRAY.iter().enumerate() {
            assert_eq!(PSK8_CODE.get(usize::from(k)).copied(), Some(g as u8));
        }
    }

    #[test]
    fn every_point_slices_to_its_own_code() {
        for (k, &(re, im)) in PSK8_POINTS.iter().enumerate() {
            let g = PSK8_CODE.get(k).copied().unwrap_or(0);
            let bits = psk8_bits(1.0, re, im);
            for (i, b) in bits.iter().enumerate() {
                assert_eq!(*b > 0.0, (g >> (2 - i)) & 1 == 1, "point {k}, bit {i}: {b}");
            }
        }
        // NaN propagates; an infinite input gives NaN (inf - inf).
        assert!(psk8_bits(1.0, f32::NAN, 0.5).iter().all(|b| b.is_nan()));
        assert!(
            psk8_bits(1.0, f32::INFINITY, 0.5)
                .iter()
                .all(|b| b.is_nan())
        );
    }
}
