//! Machine-readable block descriptions.
//!
//! Every block has a [`BlockDescription`]: what it does, its ports and its parameters with
//! units, ranges, defaults and mutability. The descriptions are `static` data; the pipeline
//! builds its JSON schema and its documentation from them, and the config types of the blocks
//! use the same tables to check names, kinds and ranges.

use crate::block::ParamValue;
use crate::error::{Error, Result};

/// Everything a user (or an AI agent) needs to know about a block kind.
///
/// ```
/// use sdrk_blocks::all_descriptions;
/// let ddc = all_descriptions().iter().find(|d| d.kind == "ddc").unwrap();
/// assert!(ddc.summary.ends_with('.'));
/// assert!(ddc.required.contains(&"decimation"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockDescription {
    /// Unique `snake_case` name of the kind, e.g. `"ddc"`.
    pub kind: &'static str,
    /// One sentence (at most 120 characters, ends with a period).
    pub summary: &'static str,
    /// A paragraph: what the block does, typical use, pitfalls.
    pub details: &'static str,
    /// Input ports.
    pub inputs: &'static [PortDesc],
    /// Output ports.
    pub outputs: &'static [PortDesc],
    /// Parameters (build-time and run-time).
    pub params: &'static [ParamDesc],
    /// Names of the parameters that must be given (they have no default at all).
    pub required: &'static [&'static str],
}

impl BlockDescription {
    /// The description of the parameter `name`.
    ///
    /// ```
    /// use sdrk_blocks::all_descriptions;
    /// let fir = all_descriptions().iter().find(|d| d.kind == "fir").unwrap();
    /// assert!(fir.param("cutoff_hz").is_some());
    /// assert!(fir.param("nope").is_none());
    /// ```
    pub fn param(&self, name: &str) -> Option<&'static ParamDesc> {
        self.params.iter().find(|p| p.name == name)
    }
}

/// A port of a block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PortDesc {
    /// Port name.
    pub name: &'static str,
    /// The sample types the port accepts or produces.
    pub types: &'static [PortType],
    /// What flows through the port.
    pub description: &'static str,
}

/// The type of the data on a port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PortType {
    /// Complex `f32`.
    C32,
    /// Complex Q15.
    CQ15,
    /// Real `f32`.
    F32,
    /// Real Q15.
    Q15,
    /// Bytes in a [`SampleFormat`](sdrk_io::SampleFormat).
    Raw,
    /// A frame of `f32` values whose length is the value of the named parameter.
    Frame {
        /// Name of the parameter that holds the frame length.
        len_param: &'static str,
    },
    /// Packets ([`Packet`](sdrk_proto::Packet): bytes with a sample index and flags), named
    /// `"packets"` in schemas and documentation.
    Packets,
    /// A lane stream ([`Lanes`](crate::Lanes)): time steps of M values of `elem` side by side,
    /// written `lanes<c32>` in the documentation. On an output, `width_param` names the
    /// parameter that sets M (`"channels"` for `channelize`); `""` stands on a reading port,
    /// which takes the width of its input, and on an output whose width follows from the input
    /// or from more than one parameter.
    ///
    /// ```
    /// use sdrk_blocks::{LaneElem, PortType};
    /// let out = PortType::Lanes { elem: LaneElem::C32, width_param: "channels" };
    /// assert!(out.is_lanes());
    /// assert!(!PortType::C32.is_lanes());
    /// ```
    Lanes {
        /// The element type of every lane.
        elem: LaneElem,
        /// Name of the parameter that holds the width; `""` where no single parameter does.
        width_param: &'static str,
    },
}

impl PortType {
    /// True for [`PortType::Lanes`].
    pub const fn is_lanes(&self) -> bool {
        matches!(self, Self::Lanes { .. })
    }
}

/// The element type of a lane stream ([`PortType::Lanes`]). `C32` only in this version.
///
/// ```
/// use sdrk_blocks::{LaneElem, PortType};
/// assert_eq!(LaneElem::C32.port_type(), PortType::C32);
/// assert_eq!(LaneElem::C32.name(), "c32");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LaneElem {
    /// Complex `f32`.
    C32,
}

impl LaneElem {
    /// The stream port type of one lane.
    pub const fn port_type(self) -> PortType {
        match self {
            Self::C32 => PortType::C32,
        }
    }

    /// The lane element of a stream port type, if lanes of it exist (`C32` only).
    ///
    /// ```
    /// use sdrk_blocks::{LaneElem, PortType};
    /// assert_eq!(LaneElem::of(PortType::C32), Some(LaneElem::C32));
    /// assert_eq!(LaneElem::of(PortType::F32), None);
    /// ```
    pub const fn of(t: PortType) -> Option<Self> {
        match t {
            PortType::C32 => Some(Self::C32),
            _ => None,
        }
    }

    /// Lowercase name, as in the documentation (`"c32"`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::C32 => "c32",
        }
    }
}

/// A parameter of a block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParamDesc {
    /// `snake_case` name; a unit suffix is part of it (`frequency_hz`).
    pub name: &'static str,
    /// Unit of the value.
    pub unit: Unit,
    /// Type, range and default.
    pub kind: ParamKind,
    /// Human text, e.g. `"100e3 for FM broadcast"`.
    pub typical: &'static str,
    /// Whether the parameter can change while the block runs.
    pub mutability: Mutability,
    /// What the parameter does.
    pub description: &'static str,
}

impl ParamDesc {
    /// Checks the type and range of `value`.
    ///
    /// # Errors
    /// `WrongParamType` if the value has the wrong type, `OutOfRange` if a number is outside
    /// the absolute limits of the parameter (NaN is out of range).
    ///
    /// ```
    /// use sdrk_blocks::{all_descriptions, Error, ParamValue};
    /// let ddc = all_descriptions().iter().find(|d| d.kind == "ddc").unwrap();
    /// let decimation = ddc.param("decimation").unwrap();
    /// assert!(decimation.check(&ParamValue::I64(10)).is_ok());
    /// assert!(matches!(decimation.check(&ParamValue::I64(0)), Err(Error::OutOfRange { .. })));
    /// assert_eq!(decimation.check(&ParamValue::Bool(true)), Err(Error::WrongParamType));
    /// ```
    pub fn check(&self, value: &ParamValue) -> Result<()> {
        match (&self.kind, value) {
            (ParamKind::F64 { min, max, .. }, ParamValue::F64(v)) => {
                if *v >= *min && *v <= *max {
                    Ok(())
                } else {
                    Err(Error::OutOfRange {
                        name: self.name,
                        min: *min,
                        max: *max,
                        got: *v,
                    })
                }
            }
            (ParamKind::I64 { min, max, .. }, ParamValue::I64(v)) => {
                if v >= min && v <= max {
                    Ok(())
                } else {
                    Err(Error::OutOfRange {
                        name: self.name,
                        min: *min as f64,
                        max: *max as f64,
                        got: *v as f64,
                    })
                }
            }
            (ParamKind::Bool { .. }, ParamValue::Bool(_))
            | (ParamKind::Format, ParamValue::Format(_)) => Ok(()),
            (ParamKind::Choice { options, .. }, ParamValue::Choice(i)) => {
                if usize::from(*i) < options.len() {
                    Ok(())
                } else {
                    Err(Error::OutOfRange {
                        name: self.name,
                        min: 0.0,
                        max: options.len().saturating_sub(1) as f64,
                        got: f64::from(*i),
                    })
                }
            }
            _ => Err(Error::WrongParamType),
        }
    }

    /// The fixed default of the parameter, if it has one.
    ///
    /// ```
    /// use sdrk_blocks::{all_descriptions, ParamValue};
    /// let ddc = all_descriptions().iter().find(|d| d.kind == "ddc").unwrap();
    /// assert_eq!(ddc.param("frequency_hz").unwrap().default_value(), Some(ParamValue::F64(0.0)));
    /// assert_eq!(ddc.param("cutoff_hz").unwrap().default_value(), None); // depends on the rate
    /// ```
    pub fn default_value(&self) -> Option<ParamValue> {
        match self.kind {
            ParamKind::F64 { default, .. } => default.map(ParamValue::F64),
            ParamKind::I64 { default, .. } => default.map(ParamValue::I64),
            ParamKind::Bool { default } => Some(ParamValue::Bool(default)),
            ParamKind::Choice { default, .. } => Some(ParamValue::Choice(default)),
            ParamKind::Format | ParamKind::Structured(_) => None,
        }
    }
}

/// Unit of a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Unit {
    /// Dimensionless (counts, flags, choices).
    None,
    /// Hertz.
    Hz,
    /// Seconds.
    Seconds,
    /// Microseconds.
    Microseconds,
    /// Decibels.
    Decibel,
    /// Parts per million.
    Ppm,
    /// Samples.
    Samples,
    /// A plain ratio.
    Ratio,
}

impl Unit {
    /// Short text for tables: `"Hz"`, `"dB"`, …; empty for [`Unit::None`].
    ///
    /// ```
    /// assert_eq!(sdrk_blocks::Unit::Decibel.symbol(), "dB");
    /// ```
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Hz => "Hz",
            Self::Seconds => "s",
            Self::Microseconds => "us",
            Self::Decibel => "dB",
            Self::Ppm => "ppm",
            Self::Samples => "samples",
            Self::Ratio => "ratio",
        }
    }
}

/// When a parameter can be changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Mutability {
    /// Only at construction.
    Build,
    /// Also while the block runs (applies from the next `process` call).
    Runtime,
}

/// Type, range and default of a parameter.
///
/// `min` and `max` are the absolute limits that a schema can check. Limits and defaults that
/// depend on the input rate (`frequency_hz` within ±fs/2, `cutoff_hz` default `0.4 fs / decimation`)
/// are applied by `validate` and `new` of the block's config; their `default` is `None` and the
/// rule is written in `typical` and `description`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ParamKind {
    /// A floating-point number.
    F64 {
        /// Smallest value.
        min: f64,
        /// Largest value.
        max: f64,
        /// Default; `None` for a required parameter or a rate-dependent default.
        default: Option<f64>,
    },
    /// An integer.
    I64 {
        /// Smallest value.
        min: i64,
        /// Largest value.
        max: i64,
        /// Default; `None` for a required parameter.
        default: Option<i64>,
    },
    /// A flag.
    Bool {
        /// Default.
        default: bool,
    },
    /// One of a fixed list of names.
    Choice {
        /// The names; a value is the index into this list.
        options: &'static [&'static str],
        /// Index of the default.
        default: u16,
    },
    /// A [`SampleFormat`](sdrk_io::SampleFormat) given by name (e.g. `"cu8"`); there is no default.
    Format,
    /// A structured value, a list or an object. It is a field of the block's config in Rust and
    /// a JSON value in a flow; it has no [`ParamValue`], so `set`, `set_param` and `param` answer
    /// `WrongParamType` for its name (`set_param` first `ReadOnlyParameter`: it is always a build
    /// parameter). Its default is the empty list or the simplest form.
    Structured(ParamShape),
}

/// The shape of a [`ParamKind::Structured`] parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParamShape {
    /// A list of frame segments ([`FrameSegment`](crate::FrameSegment)), in JSON
    /// `[{"len": 2656, "keep": false}, {"len": 2552, "keep": true}]`; default empty.
    FrameSegments,
    /// A list of ranges of carriers ([`CarrierRange`](crate::CarrierRange)), in JSON
    /// `[[-768, -1], [1, 768]]` (both ends included); default empty.
    CarrierRanges,
    /// A permutation ([`Permutation`](crate::Permutation)), in JSON `"none"`, `"bit_reverse"`,
    /// `{"table": [2, 0, 1]}` or `{"lcg": {"a": 13, "c": 511, "modulus": 2048, "keep_min": 256,
    /// "keep_max": 1792, "skip": 1024}}`; default `"none"`.
    Permutation,
    /// A list of complex values, in JSON `[[1.0, 0.0], [0.0, -1.0]]` (the real part first);
    /// default empty.
    ComplexValues,
    /// A list of fields of a frame ([`FrameField`](crate::FrameField)), in JSON
    /// `[{"name": "head", "offset": 0, "length": 96, "every": 1}]` (`every` may be left out: 1);
    /// default empty.
    FrameFields,
    /// A list of counters ([`Counter`](crate::Counter)), in JSON
    /// `[{"name": "high", "modulo": 20}, {"name": "low", "modulo": 250}]`; default empty.
    Counters,
}

/// Every block kind of this crate, in a fixed order.
///
/// ```
/// let kinds: Vec<_> = sdrk_blocks::all_descriptions().iter().map(|d| d.kind).collect();
/// assert_eq!(kinds.len(), 121);
/// assert!(kinds.contains(&"resample"));
/// ```
#[allow(clippy::too_many_lines, reason = "one line per kind")]
pub fn all_descriptions() -> &'static [&'static BlockDescription] {
    static ALL: [&BlockDescription; 121] = [
        &crate::blocks::convert::DESCRIPTION,
        &crate::blocks::convert_out::DESCRIPTION,
        &crate::blocks::scale::DESCRIPTION,
        &crate::blocks::dc_block::DESCRIPTION,
        &crate::blocks::fir::DESCRIPTION,
        &crate::blocks::ddc::DESCRIPTION,
        &crate::blocks::duc::DESCRIPTION,
        &crate::blocks::fm_demod::DESCRIPTION,
        &crate::blocks::preemph_limit::DESCRIPTION,
        &crate::blocks::fm_mod::DESCRIPTION,
        &crate::blocks::fm_stereo_demod::DESCRIPTION,
        &crate::blocks::resample::DESCRIPTION,
        &crate::blocks::spectrum::DESCRIPTION,
        &crate::blocks::spectrum_reduce::DESCRIPTION,
        &crate::blocks::spectrum_hold::DESCRIPTION,
        &crate::blocks::spectrum_smooth::DESCRIPTION,
        &crate::blocks::noise_floor::DESCRIPTION,
        &crate::blocks::emission_detect::DESCRIPTION,
        &crate::blocks::burst_detect::DESCRIPTION,
        &crate::blocks::signal_stats::DESCRIPTION,
        &crate::blocks::interval_stats::DESCRIPTION,
        &crate::blocks::histogram::DESCRIPTION,
        &crate::blocks::squelch::DESCRIPTION,
        &crate::blocks::agc::DESCRIPTION,
        &crate::blocks::am_demod::DESCRIPTION,
        &crate::blocks::ssb_demod::DESCRIPTION,
        &crate::blocks::biquad::DESCRIPTION,
        &crate::blocks::halfband_decimate::DESCRIPTION,
        &crate::blocks::real_to_iq::DESCRIPTION,
        &crate::blocks::quad_demod::DESCRIPTION,
        &crate::blocks::deemphasis::DESCRIPTION,
        &crate::blocks::rotate::DESCRIPTION,
        &crate::blocks::decimate::DESCRIPTION,
        &crate::blocks::interpolate::DESCRIPTION,
        &crate::blocks::mag::DESCRIPTION,
        &crate::blocks::delay::DESCRIPTION,
        &crate::blocks::add::DESCRIPTION,
        &crate::blocks::mul::DESCRIPTION,
        &crate::blocks::make_complex::DESCRIPTION,
        &crate::blocks::to_complex::DESCRIPTION,
        &crate::blocks::real_part::DESCRIPTION,
        &crate::blocks::imag_part::DESCRIPTION,
        &crate::blocks::nco::DESCRIPTION,
        &crate::blocks::stereo_pll::DESCRIPTION,
        &crate::blocks::stereo_matrix::DESCRIPTION,
        &crate::blocks::noise_blank::DESCRIPTION,
        &crate::blocks::auto_notch::DESCRIPTION,
        &crate::blocks::am_mod::DESCRIPTION,
        &crate::blocks::ssb_mod::DESCRIPTION,
        &crate::blocks::fm_stereo_mod::DESCRIPTION,
        &crate::blocks::frame_encode::DESCRIPTION,
        &crate::blocks::frame_decode::DESCRIPTION,
        &crate::blocks::symbol_sync::DESCRIPTION,
        &crate::blocks::symbol_demap::DESCRIPTION,
        &crate::blocks::fsk_mod::DESCRIPTION,
        &crate::blocks::fsk_demod::DESCRIPTION,
        &crate::blocks::afc::DESCRIPTION,
        &crate::blocks::costas::DESCRIPTION,
        &crate::blocks::psk_mod::DESCRIPTION,
        &crate::blocks::psk_demod::DESCRIPTION,
        &crate::blocks::qam_mod::DESCRIPTION,
        &crate::blocks::qam_demod::DESCRIPTION,
        &crate::blocks::rds_demod::DESCRIPTION,
        &crate::blocks::rds_decode::DESCRIPTION,
        &crate::blocks::hdlc_decode::DESCRIPTION,
        &crate::blocks::hdlc_encode::DESCRIPTION,
        &crate::blocks::ook_mod::DESCRIPTION,
        &crate::blocks::ook_demod::DESCRIPTION,
        &crate::blocks::adsb_decode::DESCRIPTION,
        &crate::blocks::equalize::DESCRIPTION,
        &crate::blocks::rds_encode::DESCRIPTION,
        &crate::blocks::fm_stereo_rds_mod::DESCRIPTION,
        &crate::blocks::morse_encode::DESCRIPTION,
        &crate::blocks::morse_decode::DESCRIPTION,
        &crate::blocks::channelize::DESCRIPTION,
        &crate::blocks::channel_select::DESCRIPTION,
        &crate::blocks::to_lanes::DESCRIPTION,
        &crate::blocks::fft::DESCRIPTION,
        &crate::blocks::differential_demod::DESCRIPTION,
        &crate::blocks::subcarrier_demap::DESCRIPTION,
        &crate::blocks::ofdm_demod::DESCRIPTION,
        &crate::blocks::subcarrier_map::DESCRIPTION,
        &crate::blocks::differential_mod::DESCRIPTION,
        &crate::blocks::ifft::DESCRIPTION,
        &crate::blocks::from_lanes::DESCRIPTION,
        &crate::blocks::ofdm_mod::DESCRIPTION,
        &crate::blocks::ofdm_sync::DESCRIPTION,
        &crate::blocks::moving_sum::DESCRIPTION,
        &crate::blocks::band_pulse_detect::DESCRIPTION,
        &crate::blocks::adsb_parse::DESCRIPTION,
        &crate::blocks::sensor_decode::DESCRIPTION,
        &crate::blocks::sensor_encode::DESCRIPTION,
        &crate::blocks::pulse_key::DESCRIPTION,
        &crate::blocks::symbol_map::DESCRIPTION,
        &crate::blocks::iq_offset::DESCRIPTION,
        &crate::blocks::field_demux::DESCRIPTION,
        &crate::blocks::bitfield_parse::DESCRIPTION,
        &crate::blocks::frame_clock::DESCRIPTION,
        &crate::blocks::dab_fic_decode::DESCRIPTION,
        &crate::blocks::dab_demod::DESCRIPTION,
        &crate::blocks::qam_acquire::DESCRIPTION,
        &crate::blocks::qam_frame_encode::DESCRIPTION,
        &crate::blocks::qam_frame_decode::DESCRIPTION,
        &crate::blocks::pulse_shape::DESCRIPTION,
        &crate::blocks::pulse_match::DESCRIPTION,
        &crate::blocks::noise::DESCRIPTION,
        &crate::blocks::scramble::DESCRIPTION,
        &crate::blocks::bit_scramble::DESCRIPTION,
        &crate::blocks::bit_descramble::DESCRIPTION,
        &crate::blocks::snr_estimate::DESCRIPTION,
        &crate::blocks::correlate::DESCRIPTION,
        &crate::blocks::puncture::DESCRIPTION,
        &crate::blocks::depuncture::DESCRIPTION,
        &crate::blocks::bit_interleave::DESCRIPTION,
        &crate::blocks::bit_deinterleave::DESCRIPTION,
        &crate::blocks::viterbi::DESCRIPTION,
        &crate::blocks::additive_scramble::DESCRIPTION,
        &crate::blocks::additive_descramble::DESCRIPTION,
        &crate::blocks::symbol_rate_estimate::DESCRIPTION,
        &crate::blocks::carrier_estimate::DESCRIPTION,
        &crate::blocks::constellation_stats::DESCRIPTION,
    ];
    &ALL
}
