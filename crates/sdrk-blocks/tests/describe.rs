//! The machine-readable descriptions: rules, consistency with the configs and the blocks, and
//! the generated table of the crate's `README.md`.
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::panic,
    clippy::cast_lossless,
    clippy::items_after_statements,
    clippy::useless_vec,
    clippy::assert_is_empty,
    clippy::range_plus_one,
    clippy::large_stack_arrays,
    clippy::doc_markdown,
    clippy::multiple_bound_locations,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_pass_by_value,
    clippy::type_complexity,
    clippy::float_cmp,
    clippy::unreadable_literal,
    clippy::cast_possible_truncation
)]

mod common;
#[path = "common/dab.rs"]
mod dab;

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::PathBuf;

use common::VecStorage;
use common::rate;
use sdrk_blocks::SymbolMapConstellation;
use sdrk_blocks::{
    AddBlock, AddRealBlock, AdsbDecodeBlock, AdsbDecodeConfig, AdsbParseBlock, AdsbParseConfig,
    AfcBlock, AfcConfig, AgcBlock, AgcConfig, AmDemodBlock, AmDemodConfig, AmModBlock, AmModConfig,
    AutoNotchConfig, AutoNotchRealBlock, BandPulseDetectBlock, BandPulseDetectConfig, BiquadBlock,
    BiquadConfig, BiquadRealBlock, Block, BlockDescription, ChannelSelectBlock,
    ChannelSelectConfig, ChannelizeBlock, ChannelizeConfig, ConvertBlock, ConvertConfig,
    ConvertOutBlock, ConvertOutConfig, CostasBlock, CostasConfig, DcBlockBlock, DcBlockConfig,
    DcBlockRealBlock, DdcBlock, DdcConfig, DecimateConfig, DeemphasisConfig, DelayConfig,
    DemapOutput, DucBlock, DucConfig, EqConstellation, EqualizeBlock, EqualizeConfig, Error,
    FftBlock, FftConfig, FirBlock, FirConfig, FmDemodBlock, FmDemodConfig, FmModBlock, FmModConfig,
    FmStereoDemodBlock, FmStereoDemodConfig, FmStereoModBlock, FmStereoModConfig,
    FmStereoRdsModBlock, FmStereoRdsModConfig, FrameDecodeBlock, FrameDecodeConfig,
    FrameEncodeBlock, FrameEncodeConfig, FrameRotations, FromLanesBlock, FromLanesConfig,
    FskDemodBlock, FskDemodConfig, FskModBlock, FskModConfig, HdlcDecodeBlock, HdlcDecodeConfig,
    HdlcEncodeBlock, HdlcEncodeConfig, IfftBlock, IfftConfig, ImagPartBlock, InterpolateConfig,
    IqOffsetBlock, IqOffsetConfig, MakeComplexBlock, MorseDecodeBlock, MorseDecodeConfig,
    MorseEncodeBlock, MorseEncodeConfig, MulBlock, MulRealBlock, Mutability, NcoBlock, NcoConfig,
    NcoRealBlock, NoiseBlankBlock, NoiseBlankConfig, NoiseBlock, NoiseConfig, NoiseRealBlock,
    OokDemodBlock, OokDemodConfig, OokModBlock, OokModConfig, ParamKind, ParamShape, ParamValue,
    PortType, PreemphLimitBlock, PreemphLimitConfig, PskDemodBlock, PskDemodConfig, PskModBlock,
    PskModConfig, PulseKeyBlock, PulseKeyConfig, QamAcquireBlock, QamAcquireConfig, QamDemodConfig,
    QamFrameDecodeBlock, QamFrameDecodeConfig, QamFrameEncodeBlock, QamFrameEncodeConfig,
    QamModConfig, QuadDemodConfig, RdsDecodeBlock, RdsDecodeConfig, RdsDemodBlock, RdsDemodConfig,
    RdsEncodeBlock, RdsEncodeConfig, RealPartBlock, ResampleBlock, ResampleConfig,
    ResampleRealBlock, RotateConfig, ScaleBlock, ScaleConfig, SensorDecodeBlock,
    SensorDecodeConfig, SensorEncodeBlock, SensorEncodeConfig, SnrEstimateBlock, SnrEstimateConfig,
    SpectrumBlock, SpectrumConfig, SpectrumHoldBlock, SpectrumHoldConfig, SpectrumReduceBlock,
    SpectrumReduceConfig, SpectrumSmoothBlock, SpectrumSmoothConfig, SquelchBlock, SquelchConfig,
    SsbDemodBlock, SsbDemodConfig, SsbModBlock, SsbModConfig, StereoMatrixBlock, StereoPllBlock,
    StereoPllConfig, SubcarrierDemapBlock, SubcarrierDemapConfig, SubcarrierDemapLanesBlock,
    SubcarrierMapBlock, SubcarrierMapConfig, SymbolDemapBlock, SymbolDemapConfig,
    SymbolDemapConstellation, SymbolMapBlock, SymbolMapConfig, SymbolSyncBlock, SymbolSyncConfig,
    Ted, ToComplexBlock, ToLanesBlock, ToLanesConfig, all_descriptions,
};
use sdrk_blocks::{
    BitfieldParseBlock, BitfieldParseConfig, Counter, DabDemodBlock, DabDemodConfig,
    DabFicDecodeBlock, DabFicDecodeConfig, FieldDemuxBlock, FieldDemuxConfig, FrameClockBlock,
    FrameClockConfig, FrameField,
};
use sdrk_blocks::{
    BurstDetectBlock, BurstDetectConfig, HistogramConfig, HistogramRealBlock, IntervalStatsBlock,
    IntervalStatsConfig, SignalStatsBlock, SignalStatsConfig,
};
use sdrk_blocks::{
    CarrierEstimateBlock, CarrierEstimateConfig, ConstellationStatsBlock, ConstellationStatsConfig,
    ConstellationStatsLanesBlock, SnrEstimateBlindBlock, SnrEstimateConstellation,
    SymbolRateEstimateBlock, SymbolRateEstimateConfig,
};
use sdrk_blocks::{CorrelateBlock, CorrelateConfig, ScrambleBlock, ScrambleConfig};
use sdrk_blocks::{
    DifferentialDemodBlock, DifferentialDemodConfig, DifferentialDemodLanesBlock,
    DifferentialModBlock, DifferentialModConfig, MovingSumBlock, MovingSumConfig, OfdmDemodBlock,
    OfdmDemodConfig, OfdmModBlock, OfdmModConfig, OfdmSyncBlock, OfdmSyncConfig,
};
use sdrk_blocks::{EmissionDetectBlock, EmissionDetectConfig, NoiseFloorBlock, NoiseFloorConfig};
use sdrk_blocks::{PulseMatchBlock, PulseMatchConfig, PulseShapeBlock, PulseShapeConfig};
use sdrk_kernels::{C32, CQ15};

fn is_snake_case(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && !s.starts_with('_')
        && !s.ends_with('_')
        && !s.starts_with(|c: char| c.is_ascii_digit())
}

fn text_ok(what: &str, s: &str) {
    assert!(!s.is_empty(), "{what} is empty");
    assert_eq!(s, s.trim(), "{what} has leading or trailing whitespace");
    assert!(!s.contains('\n'), "{what} contains a line break");
}

#[test]
fn every_kind_is_described_once() {
    let kinds: BTreeSet<_> = all_descriptions().iter().map(|d| d.kind).collect();
    assert_eq!(kinds.len(), 121);
    assert_eq!(all_descriptions().len(), 121);
    for kind in [
        "convert",
        "convert_out",
        "scale",
        "dc_block",
        "fir",
        "ddc",
        "duc",
        "fm_demod",
        "preemph_limit",
        "fm_mod",
        "fm_stereo_demod",
        "resample",
        "spectrum",
        "spectrum_reduce",
        "spectrum_hold",
        "spectrum_smooth",
        "noise_floor",
        "emission_detect",
        "burst_detect",
        "signal_stats",
        "interval_stats",
        "histogram",
        "squelch",
        "agc",
        "am_demod",
        "ssb_demod",
        "biquad",
        "halfband_decimate",
        "real_to_iq",
        "quad_demod",
        "deemphasis",
        "rotate",
        "decimate",
        "interpolate",
        "mag",
        "delay",
        "add",
        "mul",
        "make_complex",
        "to_complex",
        "real_part",
        "imag_part",
        "nco",
        "stereo_pll",
        "stereo_matrix",
        "noise_blank",
        "auto_notch",
        "am_mod",
        "ssb_mod",
        "fm_stereo_mod",
        "frame_encode",
        "frame_decode",
        "symbol_sync",
        "symbol_demap",
        "fsk_mod",
        "fsk_demod",
        "afc",
        "costas",
        "psk_mod",
        "psk_demod",
        "rds_demod",
        "rds_decode",
        "hdlc_decode",
        "hdlc_encode",
        "ook_mod",
        "ook_demod",
        "adsb_decode",
        "equalize",
        "rds_encode",
        "fm_stereo_rds_mod",
        "morse_encode",
        "morse_decode",
        "channelize",
        "channel_select",
        "to_lanes",
        "fft",
        "differential_demod",
        "subcarrier_demap",
        "ofdm_demod",
        "subcarrier_map",
        "differential_mod",
        "ifft",
        "from_lanes",
        "ofdm_mod",
        "ofdm_sync",
        "moving_sum",
        "band_pulse_detect",
        "adsb_parse",
        "sensor_decode",
        "sensor_encode",
        "pulse_key",
        "symbol_map",
        "iq_offset",
        "qam_acquire",
        "qam_frame_encode",
        "qam_frame_decode",
        "pulse_shape",
        "pulse_match",
        "noise",
        "scramble",
        "snr_estimate",
        "correlate",
        "symbol_rate_estimate",
        "carrier_estimate",
        "constellation_stats",
    ] {
        assert!(kinds.contains(kind), "missing kind {kind}");
    }
}

#[test]
fn texts_are_well_formed() {
    for d in all_descriptions() {
        text_ok(&format!("{} kind", d.kind), d.kind);
        assert!(is_snake_case(d.kind), "{} is not snake_case", d.kind);
        text_ok(&format!("{} summary", d.kind), d.summary);
        assert!(
            d.summary.chars().count() <= 120,
            "{} summary too long",
            d.kind
        );
        assert!(
            d.summary.ends_with('.'),
            "{} summary needs a period",
            d.kind
        );
        text_ok(&format!("{} details", d.kind), d.details);
        assert!(
            d.details.len() > d.summary.len(),
            "{} details too short",
            d.kind
        );
        for ports in [d.inputs, d.outputs] {
            assert!(!ports.is_empty(), "{} has no ports", d.kind);
            let mut names = BTreeSet::new();
            for p in ports {
                assert!(is_snake_case(p.name));
                assert!(names.insert(p.name), "duplicate port {}", p.name);
                text_ok(&format!("{}.{} description", d.kind, p.name), p.description);
                assert!(!p.types.is_empty());
                if let PortType::Frame { len_param } = p.types[0] {
                    assert!(
                        d.param(len_param).is_some(),
                        "{} frame length parameter {len_param} is missing",
                        d.kind
                    );
                }
            }
        }
    }
}

#[test]
fn parameters_are_well_formed() {
    for d in all_descriptions() {
        let mut names = BTreeSet::new();
        for p in d.params {
            let what = format!("{}.{}", d.kind, p.name);
            assert!(is_snake_case(p.name), "{what} is not snake_case");
            assert!(names.insert(p.name), "duplicate parameter {what}");
            text_ok(&format!("{what} typical"), p.typical);
            text_ok(&format!("{what} description"), p.description);
            // The unit and the name suffix agree.
            use sdrk_blocks::Unit;
            for (suffix, unit) in [
                ("_hz", Unit::Hz),
                ("_db", Unit::Decibel),
                ("_us", Unit::Microseconds),
            ] {
                assert_eq!(
                    p.name.ends_with(suffix),
                    p.unit == unit,
                    "{what}: unit {:?} does not match the name",
                    p.unit
                );
            }
            match p.kind {
                ParamKind::F64 { min, max, default } => {
                    assert!(min < max, "{what}: empty range");
                    if let Some(v) = default {
                        assert!(
                            (min..=max).contains(&v),
                            "{what}: default outside the range"
                        );
                    }
                    assert_ne!(p.unit, Unit::Samples, "{what}: samples are integers");
                }
                ParamKind::I64 { min, max, default } => {
                    assert!(min < max, "{what}: empty range");
                    if let Some(v) = default {
                        assert!(
                            (min..=max).contains(&v),
                            "{what}: default outside the range"
                        );
                    }
                }
                ParamKind::Choice { options, default } => {
                    assert!(!options.is_empty());
                    assert!(usize::from(default) < options.len());
                    let unique: BTreeSet<_> = options.iter().collect();
                    assert_eq!(unique.len(), options.len());
                    // Choice options are values, not identifiers: a leading digit is allowed
                    // (the constellation `8psk`).
                    assert!(options.iter().all(|o| is_snake_case(o)
                        || (o.starts_with(|c: char| c.is_ascii_digit())
                            && is_snake_case(&format!("x{o}")))));
                }
                ParamKind::Bool { .. } | ParamKind::Format | ParamKind::Structured(_) => {}
                _ => panic!("{what}: new kind without a test"),
            }
        }
        for r in d.required {
            let p = d
                .param(r)
                .unwrap_or_else(|| panic!("{} requires unknown {r}", d.kind));
            assert_eq!(
                p.default_value(),
                None,
                "{}.{r} is required but has a default",
                d.kind
            );
        }
    }
}

#[test]
fn parameters_without_default_are_required_or_rate_dependent() {
    // A parameter without a default must be listed as required, or its default depends on the
    // sample rate (the description says so).
    for d in all_descriptions() {
        for p in d.params {
            if p.default_value().is_none() && !d.required.contains(&p.name) {
                let text = format!("{} {}", p.typical, p.description).to_lowercase();
                assert!(
                    text.contains("default"),
                    "{}.{} has no default, is not required and does not explain its default",
                    d.kind,
                    p.name
                );
            }
        }
    }
}

fn find(kind: &str) -> &'static BlockDescription {
    all_descriptions()
        .iter()
        .copied()
        .find(|d| d.kind == kind)
        .unwrap()
}

/// Every description default equals what the default config reports.
fn defaults_match(kind: &str, get: impl Fn(&str) -> Result<ParamValue, Error>, skip: &[&str]) {
    let d = find(kind);
    for p in d.params {
        if skip.contains(&p.name) {
            continue;
        }
        if let Some(v) = p.default_value() {
            assert_eq!(get(p.name), Ok(v), "{kind}.{}: default differs", p.name);
        }
    }
}

#[test]
fn config_defaults_match_the_descriptions() {
    defaults_match("scale", |n| ScaleConfig::default().get(n), &[]);
    defaults_match("dc_block", |n| DcBlockConfig::default().get(n), &[]);
    defaults_match("fir", |n| FirConfig::default().get(n), &[]);
    defaults_match("ddc", |n| DdcConfig::default().get(n), &[]);
    defaults_match("duc", |n| DucConfig::default().get(n), &[]);
    defaults_match("fm_demod", |n| FmDemodConfig::default().get(n), &[]);
    defaults_match("fm_mod", |n| FmModConfig::default().get(n), &[]);
    defaults_match(
        "preemph_limit",
        |n| PreemphLimitConfig::default().get(n),
        &[],
    );
    defaults_match(
        "fm_stereo_demod",
        |n| FmStereoDemodConfig::default().get(n),
        &[],
    );
    defaults_match("resample", |n| ResampleConfig::default().get(n), &[]);
    defaults_match(
        "spectrum",
        |n| SpectrumConfig::default().get(n),
        &["interval_samples"],
    );
    defaults_match(
        "spectrum_reduce",
        |n| SpectrumReduceConfig::default().get(n),
        &[],
    );
    defaults_match(
        "spectrum_hold",
        |n| SpectrumHoldConfig::default().get(n),
        &[],
    );
    defaults_match(
        "spectrum_smooth",
        |n| SpectrumSmoothConfig::default().get(n),
        &[],
    );
    defaults_match("noise_floor", |n| NoiseFloorConfig::default().get(n), &[]);
    defaults_match(
        "emission_detect",
        |n| EmissionDetectConfig::default().get(n),
        &[],
    );
    defaults_match("burst_detect", |n| BurstDetectConfig::default().get(n), &[]);
    defaults_match("signal_stats", |n| SignalStatsConfig::default().get(n), &[]);
    defaults_match(
        "interval_stats",
        |n| IntervalStatsConfig::default().get(n),
        &[],
    );
    defaults_match("histogram", |n| HistogramConfig::default().get(n), &[]);
    defaults_match("convert", |n| ConvertConfig::default().get(n), &[]);
    defaults_match("squelch", |n| SquelchConfig::default().get(n), &[]);
    defaults_match("agc", |n| AgcConfig::default().get(n), &[]);
    defaults_match("am_demod", |n| AmDemodConfig::default().get(n), &[]);
    defaults_match("ssb_demod", |n| SsbDemodConfig::default().get(n), &[]);
    defaults_match("biquad", |n| BiquadConfig::default().get(n), &[]);
    defaults_match("convert_out", |n| ConvertOutConfig::default().get(n), &[]);
    defaults_match("quad_demod", |n| QuadDemodConfig::default().get(n), &[]);
    defaults_match("deemphasis", |n| DeemphasisConfig::default().get(n), &[]);
    defaults_match("rotate", |n| RotateConfig::default().get(n), &[]);
    defaults_match("decimate", |n| DecimateConfig::default().get(n), &[]);
    defaults_match("interpolate", |n| InterpolateConfig::default().get(n), &[]);
    defaults_match("delay", |n| DelayConfig::default().get(n), &[]);
    defaults_match("nco", |n| NcoConfig::default().get(n), &[]);
    defaults_match("noise", |n| NoiseConfig::default().get(n), &[]);
    defaults_match("scramble", |n| ScrambleConfig::default().get(n), &[]);
    defaults_match("correlate", |n| CorrelateConfig::default().get(n), &[]);
    defaults_match("stereo_pll", |n| StereoPllConfig::default().get(n), &[]);
    defaults_match("noise_blank", |n| NoiseBlankConfig::default().get(n), &[]);
    defaults_match("auto_notch", |n| AutoNotchConfig::default().get(n), &[]);
    defaults_match("am_mod", |n| AmModConfig::default().get(n), &[]);
    defaults_match("ssb_mod", |n| SsbModConfig::default().get(n), &[]);
    defaults_match(
        "fm_stereo_mod",
        |n| FmStereoModConfig::default().get(n),
        &[],
    );
    defaults_match("frame_encode", |n| FrameEncodeConfig::default().get(n), &[]);
    defaults_match("frame_decode", |n| FrameDecodeConfig::default().get(n), &[]);
    defaults_match("symbol_sync", |n| SymbolSyncConfig::default().get(n), &[]);
    defaults_match("symbol_demap", |n| SymbolDemapConfig::default().get(n), &[]);
    defaults_match("fsk_mod", |n| FskModConfig::default().get(n), &[]);
    defaults_match("fsk_demod", |n| FskDemodConfig::default().get(n), &[]);
    defaults_match("afc", |n| AfcConfig::default().get(n), &[]);
    defaults_match("costas", |n| CostasConfig::default().get(n), &[]);
    defaults_match("psk_mod", |n| PskModConfig::default().get(n), &[]);
    defaults_match("psk_demod", |n| PskDemodConfig::default().get(n), &[]);
    defaults_match("qam_mod", |n| QamModConfig::default().get(n), &[]);
    defaults_match("qam_demod", |n| QamDemodConfig::default().get(n), &[]);
    defaults_match("rds_demod", |n| RdsDemodConfig::default().get(n), &[]);
    defaults_match("rds_decode", |n| RdsDecodeConfig::default().get(n), &[]);
    defaults_match("hdlc_decode", |n| HdlcDecodeConfig::default().get(n), &[]);
    defaults_match("hdlc_encode", |n| HdlcEncodeConfig::default().get(n), &[]);
    defaults_match("ook_mod", |n| OokModConfig::default().get(n), &[]);
    defaults_match("ook_demod", |n| OokDemodConfig::default().get(n), &[]);
    defaults_match("adsb_decode", |n| AdsbDecodeConfig::default().get(n), &[]);
    defaults_match("adsb_parse", |n| AdsbParseConfig::default().get(n), &[]);
    defaults_match("equalize", |n| EqualizeConfig::default().get(n), &[]);
    defaults_match("rds_encode", |n| RdsEncodeConfig::default().get(n), &[]);
    defaults_match(
        "fm_stereo_rds_mod",
        |n| FmStereoRdsModConfig::default().get(n),
        &[],
    );
    defaults_match("morse_encode", |n| MorseEncodeConfig::default().get(n), &[]);
    defaults_match("morse_decode", |n| MorseDecodeConfig::default().get(n), &[]);
    defaults_match("channelize", |n| ChannelizeConfig::default().get(n), &[]);
    defaults_match(
        "channel_select",
        |n| ChannelSelectConfig::default().get(n),
        &[],
    );
    defaults_match("to_lanes", |n| ToLanesConfig::default().get(n), &[]);
    defaults_match("fft", |n| FftConfig::default().get(n), &[]);
    defaults_match(
        "differential_demod",
        |n| DifferentialDemodConfig::default().get(n),
        &[],
    );
    defaults_match("ofdm_demod", |n| OfdmDemodConfig::default().get(n), &[]);
    defaults_match(
        "subcarrier_map",
        |n| SubcarrierMapConfig::default().get(n),
        &[],
    );
    defaults_match(
        "differential_mod",
        |n| DifferentialModConfig::default().get(n),
        &[],
    );
    defaults_match("ofdm_mod", |n| OfdmModConfig::default().get(n), &[]);
    defaults_match("ofdm_sync", |n| OfdmSyncConfig::default().get(n), &[]);
    defaults_match("field_demux", |n| FieldDemuxConfig::default().get(n), &[]);
    defaults_match(
        "bitfield_parse",
        |n| BitfieldParseConfig::default().get(n),
        &[],
    );
    defaults_match("frame_clock", |n| FrameClockConfig::default().get(n), &[]);
    defaults_match(
        "dab_fic_decode",
        |n| DabFicDecodeConfig::default().get(n),
        &[],
    );
    defaults_match("dab_demod", |n| DabDemodConfig::default().get(n), &[]);
    defaults_match("ifft", |n| IfftConfig::default().get(n), &[]);
    defaults_match("from_lanes", |n| FromLanesConfig::default().get(n), &[]);
    defaults_match("moving_sum", |n| MovingSumConfig::default().get(n), &[]);
    defaults_match(
        "subcarrier_demap",
        |n| SubcarrierDemapConfig::default().get(n),
        &[],
    );
    defaults_match(
        "band_pulse_detect",
        |n| BandPulseDetectConfig::default().get(n),
        &[],
    );
    defaults_match(
        "sensor_decode",
        |n| SensorDecodeConfig::default().get(n),
        &[],
    );
    defaults_match(
        "sensor_encode",
        |n| SensorEncodeConfig::default().get(n),
        &[],
    );
    defaults_match("pulse_key", |n| PulseKeyConfig::default().get(n), &[]);
    defaults_match("symbol_map", |n| SymbolMapConfig::default().get(n), &[]);
    defaults_match("iq_offset", |n| IqOffsetConfig::default().get(n), &[]);
    defaults_match("qam_acquire", |n| QamAcquireConfig::default().get(n), &[]);
    defaults_match("snr_estimate", |n| SnrEstimateConfig::default().get(n), &[]);
    defaults_match(
        "symbol_rate_estimate",
        |n| SymbolRateEstimateConfig::default().get(n),
        &[],
    );
    defaults_match(
        "carrier_estimate",
        |n| CarrierEstimateConfig::default().get(n),
        &[],
    );
    defaults_match(
        "constellation_stats",
        |n| ConstellationStatsConfig::default().get(n),
        &[],
    );
    defaults_match("pulse_shape", |n| PulseShapeConfig::default().get(n), &[]);
    defaults_match("pulse_match", |n| PulseMatchConfig::default().get(n), &[]);
    defaults_match(
        "qam_frame_encode",
        |n| QamFrameEncodeConfig::default().get(n),
        &[],
    );
    defaults_match(
        "qam_frame_decode",
        |n| QamFrameDecodeConfig::default().get(n),
        &[],
    );
}

/// Every parameter of the description is known to the config: `get` finds it and `set` accepts
/// its default or a value inside the range. `samples` names the value to take for a parameter
/// whose range holds values the block refuses (the `constellation` of `psk_mod` and `psk_demod`
/// is the choice of `symbol_map`, of which they take `bpsk`, `qpsk` and `8psk`).
fn config_round_trip(
    kind: &str,
    get: impl Fn(&str) -> Result<ParamValue, Error>,
    set: impl Fn(&str, ParamValue) -> Result<(), Error>,
    samples: &[(&str, ParamValue)],
) {
    let d = find(kind);
    for p in d.params {
        // A structured parameter is a field of the config and has no `ParamValue`.
        if matches!(p.kind, ParamKind::Structured(_)) {
            assert_eq!(get(p.name), Err(Error::WrongParamType));
            assert_eq!(
                set(p.name, ParamValue::Bool(true)),
                Err(Error::WrongParamType)
            );
            continue;
        }
        let given = samples.iter().find(|(n, _)| *n == p.name).map(|(_, v)| *v);
        let sample = given.unwrap_or_else(|| match p.kind {
            ParamKind::F64 { min, max, .. } => ParamValue::F64(min + (max - min) / 3.0),
            // In i128: an unbounded parameter spans the whole i64 range.
            ParamKind::I64 { min, max, .. } => ParamValue::I64(
                i64::try_from(i128::from(min) + (i128::from(max) - i128::from(min)) / 3).unwrap(),
            ),
            ParamKind::Bool { default } => ParamValue::Bool(!default),
            ParamKind::Choice { options, .. } => ParamValue::Choice(options.len() as u16 - 1),
            ParamKind::Format => ParamValue::Format(sdrk_io::formats::CS16),
            _ => unreachable!(),
        });
        set(p.name, sample).unwrap_or_else(|e| panic!("{kind}.{}: {e}", p.name));
        assert_eq!(get(p.name), Ok(sample), "{kind}.{}", p.name);
        // The wrong type and a value outside the range are rejected.
        assert_eq!(
            set(p.name, ParamValue::Choice(60_000))
                .err()
                .map(|e| matches!(e, Error::WrongParamType | Error::OutOfRange { .. })),
            Some(true)
        );
        match p.kind {
            ParamKind::F64 { max, .. } => {
                assert!(matches!(
                    set(p.name, ParamValue::F64(max * 2.0 + 1.0)),
                    Err(Error::OutOfRange { .. })
                ));
                assert!(matches!(
                    set(p.name, ParamValue::F64(f64::NAN)),
                    Err(Error::OutOfRange { .. })
                ));
            }
            // An unbounded parameter (`max` is `i64::MAX`) has no value above its range.
            ParamKind::I64 { max, .. } if max < i64::MAX => {
                assert!(matches!(
                    set(p.name, ParamValue::I64(max + 1)),
                    Err(Error::OutOfRange { .. })
                ));
            }
            _ => {}
        }
    }
    assert_eq!(
        set("no_such_parameter", ParamValue::F64(1.0)),
        Err(Error::UnknownParameter)
    );
    assert_eq!(get("no_such_parameter"), Err(Error::UnknownParameter));
}

macro_rules! round_trip {
    ($kind:literal, $cfg:ty) => {
        round_trip!($kind, $cfg, &[])
    };
    ($kind:literal, $cfg:ty, $samples:expr) => {{
        let cell = std::cell::RefCell::new(<$cfg>::default());
        config_round_trip(
            $kind,
            |n| cell.borrow().get(n),
            |n, v| cell.borrow_mut().set(n, v),
            $samples,
        );
    }};
}

#[test]
fn configs_accept_every_described_parameter() {
    round_trip!("scale", ScaleConfig);
    round_trip!("dc_block", DcBlockConfig);
    round_trip!("fir", FirConfig);
    round_trip!("ddc", DdcConfig);
    round_trip!("duc", DucConfig);
    round_trip!("fm_demod", FmDemodConfig);
    round_trip!("fm_mod", FmModConfig);
    round_trip!("preemph_limit", PreemphLimitConfig);
    round_trip!("fm_stereo_demod", FmStereoDemodConfig);
    round_trip!("resample", ResampleConfig);
    round_trip!("spectrum", SpectrumConfig);
    round_trip!("spectrum_reduce", SpectrumReduceConfig);
    round_trip!("spectrum_hold", SpectrumHoldConfig);
    round_trip!("spectrum_smooth", SpectrumSmoothConfig);
    round_trip!("noise_floor", NoiseFloorConfig);
    round_trip!("emission_detect", EmissionDetectConfig);
    round_trip!("burst_detect", BurstDetectConfig);
    round_trip!("signal_stats", SignalStatsConfig);
    round_trip!("interval_stats", IntervalStatsConfig);
    round_trip!("histogram", HistogramConfig);
    round_trip!("convert", ConvertConfig);
    round_trip!("convert_out", ConvertOutConfig);
    round_trip!("squelch", SquelchConfig);
    round_trip!("agc", AgcConfig);
    round_trip!("am_demod", AmDemodConfig);
    round_trip!("ssb_demod", SsbDemodConfig);
    round_trip!("biquad", BiquadConfig);
    round_trip!("nco", NcoConfig);
    round_trip!("noise", NoiseConfig);
    round_trip!("scramble", ScrambleConfig);
    round_trip!("correlate", CorrelateConfig);
    round_trip!("stereo_pll", StereoPllConfig);
    round_trip!("noise_blank", NoiseBlankConfig);
    round_trip!("auto_notch", AutoNotchConfig);
    round_trip!("am_mod", AmModConfig);
    round_trip!("ssb_mod", SsbModConfig);
    round_trip!("fm_stereo_mod", FmStereoModConfig);
    round_trip!("frame_encode", FrameEncodeConfig);
    round_trip!("frame_decode", FrameDecodeConfig);
    round_trip!("symbol_sync", SymbolSyncConfig);
    round_trip!("symbol_demap", SymbolDemapConfig);
    round_trip!("fsk_mod", FskModConfig);
    round_trip!("fsk_demod", FskDemodConfig);
    round_trip!("afc", AfcConfig);
    round_trip!("costas", CostasConfig);
    // 8psk, the last constellation of the PSK blocks
    let psk8 = &[("constellation", ParamValue::Choice(2))];
    round_trip!("psk_mod", PskModConfig, psk8);
    round_trip!("psk_demod", PskDemodConfig, psk8);
    round_trip!("rds_demod", RdsDemodConfig);
    round_trip!("rds_decode", RdsDecodeConfig);
    round_trip!("hdlc_decode", HdlcDecodeConfig);
    round_trip!("hdlc_encode", HdlcEncodeConfig);
    round_trip!("ook_mod", OokModConfig);
    round_trip!("ook_demod", OokDemodConfig);
    round_trip!("adsb_decode", AdsbDecodeConfig);
    round_trip!("equalize", EqualizeConfig);
    round_trip!("rds_encode", RdsEncodeConfig);
    round_trip!("fm_stereo_rds_mod", FmStereoRdsModConfig);
    round_trip!("morse_encode", MorseEncodeConfig);
    round_trip!("morse_decode", MorseDecodeConfig);
    round_trip!("channelize", ChannelizeConfig);
    round_trip!("channel_select", ChannelSelectConfig);
    round_trip!("to_lanes", ToLanesConfig<'_>);
    round_trip!("fft", FftConfig);
    round_trip!("differential_demod", DifferentialDemodConfig);
    round_trip!("subcarrier_demap", SubcarrierDemapConfig<'_>);
    round_trip!("ofdm_demod", OfdmDemodConfig<'_>);
    round_trip!("subcarrier_map", SubcarrierMapConfig<'_>);
    round_trip!("differential_mod", DifferentialModConfig<'_>);
    round_trip!("ifft", IfftConfig);
    round_trip!("from_lanes", FromLanesConfig<'_>);
    round_trip!("ofdm_mod", OfdmModConfig<'_>);
    round_trip!("ofdm_sync", OfdmSyncConfig<'_>);
    round_trip!("field_demux", FieldDemuxConfig<'_>);
    round_trip!("bitfield_parse", BitfieldParseConfig);
    round_trip!("frame_clock", FrameClockConfig<'_>);
    round_trip!("dab_fic_decode", DabFicDecodeConfig);
    round_trip!("dab_demod", DabDemodConfig);
    round_trip!("moving_sum", MovingSumConfig);
    round_trip!("band_pulse_detect", BandPulseDetectConfig);
    round_trip!("adsb_parse", AdsbParseConfig);
    round_trip!("sensor_decode", SensorDecodeConfig);
    round_trip!("sensor_encode", SensorEncodeConfig);
    round_trip!("pulse_key", PulseKeyConfig);
    round_trip!("symbol_map", SymbolMapConfig);
    round_trip!("iq_offset", IqOffsetConfig);
    round_trip!("qam_acquire", QamAcquireConfig);
    round_trip!("snr_estimate", SnrEstimateConfig);
    round_trip!("symbol_rate_estimate", SymbolRateEstimateConfig);
    round_trip!("carrier_estimate", CarrierEstimateConfig);
    round_trip!("constellation_stats", ConstellationStatsConfig);
    round_trip!("pulse_shape", PulseShapeConfig);
    round_trip!("pulse_match", PulseMatchConfig);
}

/// Every runtime parameter is accepted by `set_param` and readable by `param`; build parameters
/// are readable and read-only.
fn check_block_params<B: Block>(kind: &str, block: &mut B) {
    let d = find(kind);
    assert_eq!(block.description().kind, kind);
    for p in d.params {
        if matches!(p.kind, ParamKind::Structured(_)) {
            assert_eq!(block.param(p.name), Err(Error::WrongParamType));
            continue;
        }
        let value = block
            .param(p.name)
            .unwrap_or_else(|e| panic!("{kind}.{}: {e}", p.name));
        p.check(&value)
            .unwrap_or_else(|e| panic!("{kind}.{}: {value:?} is invalid: {e}", p.name));
        match p.mutability {
            Mutability::Runtime => block
                .set_param(p.name, value)
                .unwrap_or_else(|e| panic!("{kind}.{}: {e}", p.name)),
            Mutability::Build => assert_eq!(
                block.set_param(p.name, value),
                Err(Error::ReadOnlyParameter),
                "{kind}.{}",
                p.name
            ),
            _ => panic!("new mutability"),
        }
        assert_eq!(block.param(p.name), Ok(value), "{kind}.{}", p.name);
    }
    assert_eq!(block.param("nope"), Err(Error::UnknownParameter));
    assert_eq!(
        block.set_param("nope", ParamValue::Bool(true)),
        Err(Error::UnknownParameter)
    );
}

#[test]
fn blocks_accept_and_report_every_described_parameter() {
    let mut s = VecStorage;
    let r = rate(240_000);
    check_block_params(
        "convert",
        &mut ConvertBlock::<C32, _>::new(&ConvertConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "convert_out",
        &mut ConvertOutBlock::<CQ15, _>::new(&ConvertOutConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "scale",
        &mut ScaleBlock::<C32, _>::new(&ScaleConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "preemph_limit",
        &mut PreemphLimitBlock::<sdrk_kernels::Q15, _>::new(
            &PreemphLimitConfig::default(),
            r,
            &mut s,
        )
        .unwrap(),
    );
    check_block_params(
        "preemph_limit",
        &mut PreemphLimitBlock::<C32, _>::new(&PreemphLimitConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "fm_stereo_mod",
        &mut FmStereoModBlock::new(&FmStereoModConfig::default(), rate(192_000), &mut s).unwrap(),
    );
    check_block_params(
        "squelch",
        &mut SquelchBlock::<CQ15, _>::new(&SquelchConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "agc",
        &mut AgcBlock::<C32, _>::new(&AgcConfig::default(), r, &mut s).unwrap(),
    );
    let am = AmDemodConfig {
        audio_decimation: 5,
        ..AmDemodConfig::default()
    };
    check_block_params(
        "am_demod",
        &mut AmDemodBlock::<CQ15, _>::new(&am, r, &mut s).unwrap(),
    );
    let ssb = SsbDemodConfig {
        audio_decimation: 5,
        transition_hz: 2_000.0,
        ..SsbDemodConfig::default()
    };
    check_block_params(
        "ssb_demod",
        &mut SsbDemodBlock::<CQ15, _>::new(&ssb, r, &mut s).unwrap(),
    );
    let biquad = BiquadConfig {
        cutoff_hz: 2_000.0,
        order: 4,
        ..BiquadConfig::default()
    };
    check_block_params(
        "biquad",
        &mut BiquadBlock::<CQ15, _>::new(&biquad, r, &mut s).unwrap(),
    );
    check_block_params(
        "biquad",
        &mut BiquadRealBlock::<f32, _>::new(&biquad, r, &mut s).unwrap(),
    );
    let nco = NcoConfig {
        frequency_hz: 1_000.0,
        ..NcoConfig::default()
    };
    check_block_params(
        "nco",
        &mut NcoBlock::<C32, _>::new(&nco, r, &mut s).unwrap(),
    );
    check_block_params(
        "nco",
        &mut NcoRealBlock::<CQ15, _>::new(&nco, r, &mut s).unwrap(),
    );
    check_block_params(
        "noise",
        &mut NoiseBlock::<C32, _>::new(&NoiseConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "noise",
        &mut NoiseRealBlock::<sdrk_kernels::Q15, _>::new(&NoiseConfig::default(), r, &mut s)
            .unwrap(),
    );
    check_block_params(
        "scramble",
        &mut ScrambleBlock::<C32, _>::new(&ScrambleConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "scramble",
        &mut ScrambleBlock::<CQ15, _>::new(&ScrambleConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "correlate",
        &mut CorrelateBlock::new(&CorrelateConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "stereo_pll",
        &mut StereoPllBlock::<C32, _>::new(&StereoPllConfig::default(), rate(192_000), &mut s)
            .unwrap(),
    );
    check_block_params("add", &mut AddBlock::<C32, _>::new(r, &mut s).unwrap());
    check_block_params("add", &mut AddRealBlock::<f32, _>::new(r, &mut s).unwrap());
    check_block_params("mul", &mut MulBlock::<CQ15, _>::new(r, &mut s).unwrap());
    check_block_params(
        "mul",
        &mut MulRealBlock::<sdrk_kernels::Q15, _>::new(r, &mut s).unwrap(),
    );
    check_block_params(
        "make_complex",
        &mut MakeComplexBlock::<C32, _>::new(r, &mut s).unwrap(),
    );
    check_block_params(
        "to_complex",
        &mut ToComplexBlock::<CQ15, _>::new(r, &mut s).unwrap(),
    );
    check_block_params(
        "real_part",
        &mut RealPartBlock::<C32, _>::new(r, &mut s).unwrap(),
    );
    check_block_params(
        "imag_part",
        &mut ImagPartBlock::<CQ15, _>::new(r, &mut s).unwrap(),
    );
    check_block_params(
        "stereo_matrix",
        &mut StereoMatrixBlock::<C32, _>::new(r, &mut s).unwrap(),
    );
    check_block_params(
        "noise_blank",
        &mut NoiseBlankBlock::<C32, _>::new(&NoiseBlankConfig::default(), rate(192_000), &mut s)
            .unwrap(),
    );
    check_block_params(
        "noise_blank",
        &mut NoiseBlankBlock::<CQ15, _>::new(&NoiseBlankConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "auto_notch",
        &mut AutoNotchRealBlock::new(&AutoNotchConfig::default(), rate(8_000), &mut s).unwrap(),
    );
    check_block_params(
        "dc_block",
        &mut DcBlockBlock::<CQ15, _>::new(&DcBlockConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "dc_block",
        &mut DcBlockRealBlock::<f32, _>::new(&DcBlockConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "dc_block",
        &mut DcBlockRealBlock::<sdrk_kernels::Q15, _>::new(&DcBlockConfig::default(), r, &mut s)
            .unwrap(),
    );
    let fir = FirConfig {
        cutoff_hz: 10e3,
        transition_hz: 5e3,
        ..FirConfig::default()
    };
    check_block_params(
        "fir",
        &mut FirBlock::<C32, _>::new(&fir, r, &mut s).unwrap(),
    );
    check_block_params(
        "ddc",
        &mut DdcBlock::<CQ15, _>::new(&DdcConfig::default(), r, &mut s).unwrap(),
    );
    let duc = DucConfig {
        interpolation: 4,
        ..DucConfig::default()
    };
    check_block_params(
        "duc",
        &mut DucBlock::<C32, _>::new(&duc, rate(48_000), &mut s).unwrap(),
    );
    let demod = FmDemodConfig {
        audio_decimation: 5,
        ..FmDemodConfig::default()
    };
    check_block_params(
        "fm_demod",
        &mut FmDemodBlock::<CQ15, _>::new(&demod, r, &mut s).unwrap(),
    );
    check_block_params(
        "fm_stereo_demod",
        &mut FmStereoDemodBlock::<C32, _>::new(
            &FmStereoDemodConfig::default(),
            rate(480_000),
            &mut s,
        )
        .unwrap(),
    );
    check_block_params(
        "fm_mod",
        &mut FmModBlock::<C32, _>::new(&FmModConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "am_mod",
        &mut AmModBlock::<C32, _>::new(&AmModConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "am_mod",
        &mut AmModBlock::<CQ15, _>::new(&AmModConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "ssb_mod",
        &mut SsbModBlock::<C32, _>::new(&SsbModConfig::default(), rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "ssb_mod",
        &mut SsbModBlock::<CQ15, _>::new(&SsbModConfig::default(), rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "frame_encode",
        &mut FrameEncodeBlock::new(&FrameEncodeConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "frame_decode",
        &mut FrameDecodeBlock::new(&FrameDecodeConfig::default(), r, &mut s).unwrap(),
    );
    let sync = SymbolSyncConfig {
        symbol_rate_hz: 2375.0,
        ..SymbolSyncConfig::default()
    };
    check_block_params(
        "symbol_sync",
        &mut SymbolSyncBlock::<C32, _>::new(&sync, rate(19_000), &mut s).unwrap(),
    );
    check_block_params(
        "symbol_sync",
        &mut SymbolSyncBlock::<f32, _>::new(&sync, rate(19_000), &mut s).unwrap(),
    );
    check_block_params(
        "symbol_demap",
        &mut SymbolDemapBlock::<C32, _>::new(&SymbolDemapConfig::default(), r, &mut s).unwrap(),
    );
    let real = SymbolDemapConfig {
        constellation: SymbolDemapConstellation::Real,
        ..SymbolDemapConfig::default()
    };
    check_block_params(
        "symbol_demap",
        &mut SymbolDemapBlock::<f32, _>::new(&real, r, &mut s).unwrap(),
    );
    let fsk = FskModConfig {
        samples_per_symbol: 4,
        deviation_hz: 25_000.0,
        bt: 0.5,
        ..FskModConfig::default()
    };
    check_block_params(
        "fsk_mod",
        &mut FskModBlock::new(&fsk, rate(50_000), &mut s).unwrap(),
    );
    let fsk = FskDemodConfig {
        levels: 4,
        symbol_rate_hz: 50_000.0,
        deviation_hz: 25_000.0,
        ..FskDemodConfig::default()
    };
    check_block_params(
        "fsk_demod",
        &mut FskDemodBlock::new(&fsk, rate(200_000), &mut s).unwrap(),
    );
    let afc = AfcConfig {
        max_offset_hz: 20_000.0,
        ..AfcConfig::default()
    };
    check_block_params(
        "afc",
        &mut AfcBlock::new(&afc, rate(200_000), &mut s).unwrap(),
    );
    check_block_params(
        "costas",
        &mut CostasBlock::new(&CostasConfig::default(), r, &mut s).unwrap(),
    );
    let pm = PskModConfig {
        constellation: SymbolMapConstellation::Qpsk,
        ..PskModConfig::default()
    };
    check_block_params("psk_mod", &mut PskModBlock::new(&pm, r, &mut s).unwrap());
    let pd = PskDemodConfig {
        constellation: SymbolMapConstellation::Qpsk,
        symbol_rate_hz: 25_000.0,
        ..PskDemodConfig::default()
    };
    check_block_params(
        "psk_demod",
        &mut PskDemodBlock::new(&pd, rate(200_000), &mut s).unwrap(),
    );
    check_block_params(
        "rds_demod",
        &mut RdsDemodBlock::new(&RdsDemodConfig::default(), r, &mut s).unwrap(),
    );
    check_block_params(
        "rds_decode",
        &mut RdsDecodeBlock::new(&RdsDecodeConfig::default(), rate(1187), &mut s).unwrap(),
    );
    check_block_params(
        "hdlc_decode",
        &mut HdlcDecodeBlock::new(&HdlcDecodeConfig::default(), rate(1200), &mut s).unwrap(),
    );
    check_block_params(
        "hdlc_encode",
        &mut HdlcEncodeBlock::new(&HdlcEncodeConfig::default(), rate(1200), &mut s).unwrap(),
    );
    let ook = OokModConfig {
        samples_per_symbol: 500,
        ..OokModConfig::default()
    };
    check_block_params(
        "ook_mod",
        &mut OokModBlock::new(&ook, rate(2_000), &mut s).unwrap(),
    );
    check_block_params(
        "ook_demod",
        &mut OokDemodBlock::new(&OokDemodConfig::default(), rate(250_000), &mut s).unwrap(),
    );
    check_block_params(
        "adsb_decode",
        &mut AdsbDecodeBlock::new(&AdsbDecodeConfig::default(), rate(2_000_000), &mut s).unwrap(),
    );
    check_block_params(
        "equalize",
        &mut EqualizeBlock::new(&EqualizeConfig::default(), rate(25_000), &mut s).unwrap(),
    );
    check_block_params(
        "morse_encode",
        &mut MorseEncodeBlock::new(&MorseEncodeConfig::default(), rate(8_000), &mut s).unwrap(),
    );
    check_block_params(
        "morse_decode",
        &mut MorseDecodeBlock::new(&MorseDecodeConfig::default(), rate(8_000), &mut s).unwrap(),
    );
    check_block_params(
        "channelize",
        &mut ChannelizeBlock::new(&ChannelizeConfig::default(), &mut s).unwrap(),
    );
    check_block_params(
        "channel_select",
        &mut ChannelSelectBlock::new(&ChannelSelectConfig { channel: -3 }, 16).unwrap(),
    );
    check_block_params(
        "to_lanes",
        &mut ToLanesBlock::new(&dab::to_lanes(), &mut s).unwrap(),
    );
    check_block_params(
        "fft",
        &mut FftBlock::new(&FftConfig::default(), 16, &mut s).unwrap(),
    );
    let differential = DifferentialDemodConfig::default();
    check_block_params(
        "differential_demod",
        &mut DifferentialDemodBlock::new(&differential, &mut s).unwrap(),
    );
    check_block_params(
        "differential_demod",
        &mut DifferentialDemodLanesBlock::new(
            &DifferentialDemodConfig {
                reset_on_frame: true,
                ..differential
            },
            16,
            &mut s,
        )
        .unwrap(),
    );
    check_block_params(
        "ofdm_demod",
        &mut OfdmDemodBlock::new(&dab::ofdm_demod(), rate(2_048_000), &mut s).unwrap(),
    );
    check_block_params(
        "subcarrier_map",
        &mut SubcarrierMapBlock::new(&dab::subcarrier_map(), &mut s).unwrap(),
    );
    check_block_params(
        "differential_mod",
        &mut DifferentialModBlock::new(&dab::differential_mod(), 2048, &mut s).unwrap(),
    );
    check_block_params(
        "ofdm_mod",
        &mut OfdmModBlock::new(&dab::ofdm_mod(), rate(2_400_000), &mut s).unwrap(),
    );
    check_block_params(
        "ofdm_sync",
        &mut OfdmSyncBlock::new(&dab::ofdm_sync(), rate(2_048_000), &mut s).unwrap(),
    );
    let fields = [FrameField {
        name: "a",
        offset: 0,
        length: 4,
        every: 1,
    }];
    let demux = FieldDemuxConfig {
        period: 1 << 30,
        fields: &fields,
        ..FieldDemuxConfig::default()
    };
    check_block_params(
        "field_demux",
        &mut FieldDemuxBlock::new(&demux, &mut s).unwrap(),
    );
    check_block_params(
        "bitfield_parse",
        &mut BitfieldParseBlock::new(&BitfieldParseConfig::default(), &mut s).unwrap(),
    );
    let counters = [Counter {
        name: "a",
        modulo: u32::MAX,
    }];
    let clock = FrameClockConfig {
        period: 100.0,
        counters: &counters,
        ..FrameClockConfig::default()
    };
    check_block_params(
        "frame_clock",
        &mut FrameClockBlock::new(&clock, &mut s).unwrap(),
    );
    check_block_params(
        "dab_fic_decode",
        &mut DabFicDecodeBlock::new(&DabFicDecodeConfig::default(), rate(2_400_000), &mut s)
            .unwrap(),
    );
    check_block_params(
        "dab_demod",
        &mut DabDemodBlock::new(&DabDemodConfig::default(), rate(2_048_000), &mut s).unwrap(),
    );
    check_block_params(
        "ifft",
        &mut IfftBlock::new(&IfftConfig::default(), 16, &mut s).unwrap(),
    );
    check_block_params(
        "from_lanes",
        &mut FromLanesBlock::new(&dab::from_lanes(), &mut s).unwrap(),
    );
    let sum = MovingSumConfig {
        length: 504,
        ..MovingSumConfig::default()
    };
    check_block_params(
        "moving_sum",
        &mut MovingSumBlock::<C32, _>::new(&sum, &mut s).unwrap(),
    );
    check_block_params(
        "moving_sum",
        &mut MovingSumBlock::<f32, _>::new(&sum, &mut s).unwrap(),
    );
    let demap = dab::subcarrier_demap();
    check_block_params(
        "subcarrier_demap",
        &mut SubcarrierDemapBlock::new(&demap, 2048, &mut s).unwrap(),
    );
    check_block_params(
        "subcarrier_demap",
        &mut SubcarrierDemapLanesBlock::new(
            &SubcarrierDemapConfig {
                output: DemapOutput::Lanes,
                ..demap
            },
            2048,
            &mut s,
        )
        .unwrap(),
    );
    check_block_params(
        "band_pulse_detect",
        &mut BandPulseDetectBlock::new(
            &BandPulseDetectConfig::default(),
            rate(250_000),
            16,
            &mut s,
        )
        .unwrap(),
    );
    check_block_params(
        "adsb_parse",
        &mut AdsbParseBlock::new(&AdsbParseConfig::default(), &mut s).unwrap(),
    );
    check_block_params(
        "sensor_decode",
        &mut SensorDecodeBlock::new(&SensorDecodeConfig::default(), &mut s).unwrap(),
    );
    check_block_params(
        "sensor_encode",
        &mut SensorEncodeBlock::new(&SensorEncodeConfig::default(), &mut s).unwrap(),
    );
    check_block_params(
        "pulse_key",
        &mut PulseKeyBlock::new(&PulseKeyConfig::default(), rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "symbol_map",
        &mut SymbolMapBlock::new(&SymbolMapConfig::default(), rate(9600), &mut s).unwrap(),
    );
    check_block_params(
        "iq_offset",
        &mut IqOffsetBlock::new(&IqOffsetConfig::default(), rate(9600), &mut s).unwrap(),
    );
    check_block_params(
        "qam_acquire",
        &mut QamAcquireBlock::new(&QamAcquireConfig::default(), rate(9600), &mut s).unwrap(),
    );
    check_block_params(
        "snr_estimate",
        &mut SnrEstimateBlock::new(&SnrEstimateConfig::default(), rate(9600), &mut s).unwrap(),
    );
    let blind = SnrEstimateConfig {
        constellation: SnrEstimateConstellation::Blind,
        ..SnrEstimateConfig::default()
    };
    check_block_params(
        "snr_estimate",
        &mut SnrEstimateBlindBlock::new(&blind, rate(9600), &mut s).unwrap(),
    );
    check_block_params(
        "symbol_rate_estimate",
        &mut SymbolRateEstimateBlock::new(
            &SymbolRateEstimateConfig::default(),
            rate(1_000_000),
            &mut s,
        )
        .unwrap(),
    );
    check_block_params(
        "carrier_estimate",
        &mut CarrierEstimateBlock::new(&CarrierEstimateConfig::default(), rate(1_000_000), &mut s)
            .unwrap(),
    );
    check_block_params(
        "constellation_stats",
        &mut ConstellationStatsBlock::new(&ConstellationStatsConfig::default(), rate(9600), &mut s)
            .unwrap(),
    );
    check_block_params(
        "constellation_stats",
        &mut ConstellationStatsLanesBlock::new(&ConstellationStatsConfig::default(), 64, &mut s)
            .unwrap(),
    );
    check_block_params(
        "pulse_shape",
        &mut PulseShapeBlock::new(&PulseShapeConfig::default(), rate(9600), &mut s).unwrap(),
    );
    check_block_params(
        "pulse_match",
        &mut PulseMatchBlock::new(&PulseMatchConfig::default(), rate(9600), &mut s).unwrap(),
    );
    check_block_params(
        "qam_frame_encode",
        &mut QamFrameEncodeBlock::new(&QamFrameEncodeConfig::default(), rate(9600), &mut s)
            .unwrap(),
    );
    check_block_params(
        "qam_frame_decode",
        &mut QamFrameDecodeBlock::new(&QamFrameDecodeConfig::default(), rate(9600), &mut s)
            .unwrap(),
    );
    let pd = PskDemodConfig {
        constellation: SymbolMapConstellation::Psk8,
        symbol_rate_hz: 25_000.0,
        equalizer_taps: 15,
        equalizer_feedback_taps: 5,
        ..PskDemodConfig::default()
    };
    check_block_params(
        "psk_demod",
        &mut PskDemodBlock::new(&pd, rate(200_000), &mut s).unwrap(),
    );
    let enc = RdsEncodeConfig {
        pi: 0xD123,
        ..RdsEncodeConfig::default()
    };
    check_block_params(
        "rds_encode",
        &mut RdsEncodeBlock::<C32, _>::new(&enc, rate(192_000), &mut s).unwrap(),
    );
    check_block_params(
        "fm_stereo_rds_mod",
        &mut FmStereoRdsModBlock::new(&FmStereoRdsModConfig::default(), rate(192_000), &mut s)
            .unwrap(),
    );
    let tuned = ResampleConfig {
        tunable: true,
        ..ResampleConfig::default()
    };
    check_block_params(
        "resample",
        &mut ResampleBlock::<C32, _>::new(&tuned, rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "resample",
        &mut ResampleRealBlock::<f32, _>::new(&tuned, rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "spectrum_reduce",
        &mut SpectrumReduceBlock::new(&SpectrumReduceConfig::default(), rate(48_000), &mut s)
            .unwrap(),
    );
    check_block_params(
        "spectrum_hold",
        &mut SpectrumHoldBlock::new(&SpectrumHoldConfig::default(), rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "spectrum_smooth",
        &mut SpectrumSmoothBlock::new(&SpectrumSmoothConfig::default(), rate(48_000), &mut s)
            .unwrap(),
    );
    check_block_params(
        "noise_floor",
        &mut NoiseFloorBlock::new(&NoiseFloorConfig::default(), rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "emission_detect",
        &mut EmissionDetectBlock::new(&EmissionDetectConfig::default(), rate(48_000), &mut s)
            .unwrap(),
    );
    check_block_params(
        "burst_detect",
        &mut BurstDetectBlock::new(&BurstDetectConfig::default(), rate(48_000), &mut s).unwrap(),
    );
    check_block_params(
        "signal_stats",
        &mut SignalStatsBlock::<C32, _>::new(&SignalStatsConfig::default(), rate(48_000), &mut s)
            .unwrap(),
    );
    check_block_params(
        "interval_stats",
        &mut IntervalStatsBlock::new(&IntervalStatsConfig::default(), &mut s).unwrap(),
    );
    check_block_params(
        "histogram",
        &mut HistogramRealBlock::<f32, _>::new(&HistogramConfig::default(), rate(48_000), &mut s)
            .unwrap(),
    );
    let sp = SpectrumConfig {
        fft_size: 64,
        ..SpectrumConfig::default()
    };
    let mut block = SpectrumBlock::<C32, _>::new(&sp, r, &mut s).unwrap();
    let d = find("spectrum");
    for p in d.params {
        let value = Block::param(&block, p.name).unwrap();
        p.check(&value).unwrap();
        match p.mutability {
            Mutability::Runtime => Block::set_param(&mut block, p.name, value).unwrap(),
            Mutability::Build => assert_eq!(
                Block::set_param(&mut block, p.name, value),
                Err(Error::ReadOnlyParameter)
            ),
            _ => panic!(),
        }
    }
    assert_eq!(Block::description(&block).kind, "spectrum");
}

/// The kind `dc_block` takes complex and real samples: the complex block and the real
/// block share one description, whose ports list all four types in the order of `biquad`.
#[test]
fn dc_block_describes_the_complex_and_the_real_variant() {
    let d = find("dc_block");
    let four = [PortType::C32, PortType::CQ15, PortType::F32, PortType::Q15];
    assert_eq!(d.inputs.len(), 1);
    assert_eq!(d.outputs.len(), 1);
    assert_eq!(d.inputs[0].types, four);
    assert_eq!(d.outputs[0].types, four);
    assert_eq!(d.inputs[0].types, find("biquad").inputs[0].types);
    let r = rate(48_000);
    let cfg = DcBlockConfig::default();
    let complex = DcBlockBlock::<C32, _>::new(&cfg, r, &mut VecStorage).unwrap();
    let real = DcBlockRealBlock::<f32, _>::new(&cfg, r, &mut VecStorage).unwrap();
    assert!(std::ptr::eq(complex.description(), d));
    assert!(std::ptr::eq(real.description(), d));
    assert!(d.details.contains("dc_block_real"));
}

/// `noise_blank` takes the complex types, `auto_notch` only `f32`; the runtime parameters are exactly `threshold_db` and `mu`.
#[test]
fn noise_blank_and_auto_notch_describe_their_ports_and_parameters() {
    let nb = find("noise_blank");
    assert_eq!(nb.inputs[0].types, [PortType::C32, PortType::CQ15]);
    assert_eq!(nb.outputs[0].types, [PortType::C32, PortType::CQ15]);
    let an = find("auto_notch");
    assert_eq!(an.inputs[0].types, [PortType::F32]);
    assert_eq!(an.outputs[0].types, [PortType::F32]);
    let runtime = |d: &BlockDescription| -> Vec<&str> {
        d.params
            .iter()
            .filter(|p| p.mutability == Mutability::Runtime)
            .map(|p| p.name)
            .collect()
    };
    assert_eq!(runtime(nb), ["threshold_db"]);
    assert_eq!(runtime(an), ["mu"]);
    let names = |d: &BlockDescription| -> Vec<&str> { d.params.iter().map(|p| p.name).collect() };
    assert_eq!(
        names(nb),
        ["threshold_db", "tau_s", "hold_s", "lookahead_s"]
    );
    assert_eq!(names(an), ["taps", "delay", "mu"]);
    assert!(nb.required.is_empty() && an.required.is_empty());
}

/// `am_mod` and `ssb_mod`: real audio in, complex baseband out; the runtime parameters are exactly
/// `depth` (`am_mod`) and `sideband` (`ssb_mod`), whose options are those of `ssb_demod`.
#[test]
fn am_mod_and_ssb_mod_describe_their_ports_and_parameters() {
    let am = find("am_mod");
    let ssb = find("ssb_mod");
    for d in [am, ssb] {
        assert_eq!(d.inputs.len(), 1);
        assert_eq!(d.outputs.len(), 1);
        assert_eq!(d.inputs[0].types, [PortType::F32, PortType::Q15]);
        assert_eq!(d.outputs[0].types, [PortType::C32, PortType::CQ15]);
        assert!(d.required.is_empty());
    }
    let runtime = |d: &BlockDescription| -> Vec<&str> {
        d.params
            .iter()
            .filter(|p| p.mutability == Mutability::Runtime)
            .map(|p| p.name)
            .collect()
    };
    assert_eq!(runtime(am), ["depth"]);
    assert_eq!(runtime(ssb), ["sideband"]);
    let names = |d: &BlockDescription| -> Vec<&str> { d.params.iter().map(|p| p.name).collect() };
    assert_eq!(names(am), ["carrier", "depth"]);
    assert_eq!(
        names(ssb),
        [
            "sideband",
            "low_hz",
            "high_hz",
            "transition_hz",
            "attenuation_db",
            "max_taps"
        ]
    );
    let demod = find("ssb_demod");
    assert_eq!(ssb.params[0].kind, demod.params[0].kind);
}

/// `preemph_limit` takes `c32` (stereo) besides the real types and never
/// `cq15`; `fm_stereo_mod` turns `c32` into `f32`, its only runtime parameter is `pilot`; both
/// blocks of `preemph_limit` share the description.
/// The kinds `symbol_sync` and `symbol_demap`: `symbol_sync` keeps the type (`c32` or `f32`)
/// and requires the symbol rate, all its parameters are build parameters; `symbol_demap` takes
/// `c32` or `f32` and outputs `f32` soft bits, its only runtime parameter is `scale`; the details
/// state the soft-bit convention and the chain position.
#[test]
fn the_symbol_kinds_describe_their_ports_and_parameters() {
    let sync = find("symbol_sync");
    assert_eq!(sync.inputs[0].types, [PortType::C32, PortType::F32]);
    assert_eq!(sync.outputs[0].types, [PortType::C32, PortType::F32]);
    assert_eq!(sync.required, ["symbol_rate_hz"]);
    let names: Vec<_> = sync.params.iter().map(|p| (p.name, p.mutability)).collect();
    assert_eq!(
        names,
        [
            ("symbol_rate_hz", Mutability::Build),
            ("ted", Mutability::Build),
            ("loop_bw", Mutability::Build),
            ("damping", Mutability::Build),
            ("max_deviation", Mutability::Build),
            ("ted_gain", Mutability::Build),
        ]
    );
    assert_eq!(
        sync.param("ted").unwrap().kind,
        ParamKind::Choice {
            options: &["gardner", "mm"],
            default: 0
        }
    );
    for word in ["matched filter", "agc", "variable", "ted_gain", "1/1000 Hz"] {
        assert!(sync.details.contains(word), "symbol_sync details: {word}");
    }
    let slice = find("symbol_demap");
    assert_eq!(slice.inputs[0].types, [PortType::C32, PortType::F32]);
    assert_eq!(slice.outputs[0].types, [PortType::F32]);
    assert!(slice.required.is_empty());
    let names: Vec<_> = slice
        .params
        .iter()
        .map(|p| (p.name, p.mutability))
        .collect();
    assert_eq!(
        names,
        [
            ("constellation", Mutability::Build),
            ("scale", Mutability::Runtime),
            ("bit_order", Mutability::Build),
            ("planar_block", Mutability::Build),
            ("invert", Mutability::Build),
        ]
    );
    assert_eq!(
        slice.param("constellation").unwrap().kind,
        ParamKind::Choice {
            options: &[
                "bpsk", "qpsk", "8psk", "qam16", "qam64", "qam256", "qam1024", "real", "fsk4"
            ],
            default: 0
        }
    );
    for word in [
        "above 0 means bit 1",
        "frame_decode",
        "2 / sigma^2",
        "symbol_sync",
    ] {
        assert!(slice.details.contains(word), "symbol_demap details: {word}");
    }
    let cfg = SymbolSyncConfig {
        symbol_rate_hz: 1187.5,
        ted: Ted::MuellerMuller,
        ..SymbolSyncConfig::default()
    };
    let b = SymbolSyncBlock::<f32, _>::new(&cfg, rate(19_000), &mut VecStorage).unwrap();
    assert!(std::ptr::eq(b.description(), sync));
    assert_eq!(b.param("ted"), Ok(ParamValue::Choice(1)));
    let b =
        SymbolDemapBlock::<C32, _>::new(&SymbolDemapConfig::default(), rate(1000), &mut VecStorage)
            .unwrap();
    assert!(std::ptr::eq(b.description(), slice));
}

/// The FSK kinds: `fsk_mod` turns `f32` soft bits into `c32` and changes only
/// `deviation_hz` at run time; `fsk_demod` turns `c32` into `f32` soft bits, all its parameters
/// are build parameters; `afc` keeps `c32`, its only runtime parameter is `hold`; the details
/// name the level map, the chain and the SSB limitation.
#[test]
fn the_fsk_kinds_describe_their_ports_and_parameters() {
    let names = |d: &BlockDescription| -> Vec<(&str, Mutability)> {
        d.params.iter().map(|p| (p.name, p.mutability)).collect()
    };
    let m = find("fsk_mod");
    assert_eq!(m.inputs[0].types, [PortType::F32]);
    assert_eq!(m.outputs[0].types, [PortType::C32]);
    assert_eq!(m.required, ["samples_per_symbol", "deviation_hz"]);
    assert_eq!(
        names(m),
        [
            ("levels", Mutability::Build),
            ("samples_per_symbol", Mutability::Build),
            ("deviation_hz", Mutability::Runtime),
            ("bt", Mutability::Build),
            ("span", Mutability::Build),
        ]
    );
    for word in [
        "01 -> +1",
        "11 -> -1",
        "fir_interpolate_real",
        "fm_mod",
        "GMSK",
    ] {
        assert!(m.details.contains(word), "fsk_mod details: {word}");
    }
    let d = find("fsk_demod");
    assert_eq!(d.inputs[0].types, [PortType::C32]);
    assert_eq!(d.outputs[0].types, [PortType::F32]);
    assert_eq!(d.required, ["symbol_rate_hz", "deviation_hz"]);
    assert_eq!(
        names(d),
        [
            ("levels", Mutability::Build),
            ("symbol_rate_hz", Mutability::Build),
            ("deviation_hz", Mutability::Build),
            ("loop_bw", Mutability::Build),
        ]
    );
    for word in [
        "quad_demod",
        "symbol_sync",
        "fsk4",
        "frame_decode",
        "4 times",
    ] {
        assert!(d.details.contains(word), "fsk_demod details: {word}");
    }
    let a = find("afc");
    assert_eq!(a.inputs[0].types, [PortType::C32]);
    assert_eq!(a.outputs[0].types, [PortType::C32]);
    assert_eq!(a.required, ["max_offset_hz"]);
    assert_eq!(
        names(a),
        [
            ("time_constant_s", Mutability::Build),
            ("max_offset_hz", Mutability::Build),
            ("hold", Mutability::Runtime),
            ("carrier_hz", Mutability::Build),
        ]
    );
    for word in ["SSB", "offset_hz", "offset_ppm", "256", "hold"] {
        assert!(a.details.contains(word), "afc details: {word}");
    }
}

/// The RDS receive kinds `rds_demod` (`f32` multiplex to `f32` soft bits, `sync_bw` and
/// `carrier_bw` with the default 0.01) and `rds_decode` (`f32` soft bits to packets, `emit_bad`
/// and `max_bad` 0 to 50 with the default 10), all build parameters, none required.
#[test]
fn the_rds_kinds_describe_their_ports_and_parameters() {
    let d = find("rds_demod");
    assert_eq!(d.inputs[0].types, [PortType::F32]);
    assert_eq!(d.outputs[0].types, [PortType::F32]);
    assert!(d.required.is_empty());
    let names: Vec<_> = d.params.iter().map(|p| (p.name, p.mutability)).collect();
    assert_eq!(
        names,
        [
            ("sync_bw", Mutability::Build),
            ("carrier_bw", Mutability::Build)
        ]
    );
    for p in d.params {
        assert!(
            matches!(p.kind, ParamKind::F64 { default: Some(v), .. } if v == 0.01),
            "{}",
            p.name
        );
    }
    for word in [
        "57",
        "2375",
        "floor(fs / 19000)",
        "1.2",
        "-u_k u_k-1",
        "128 kHz",
    ] {
        assert!(d.details.contains(word), "rds_demod details: {word}");
    }
    let g = find("rds_decode");
    assert_eq!(g.inputs[0].types, [PortType::F32]);
    assert_eq!(g.outputs[0].types, [PortType::Packets]);
    assert!(g.required.is_empty());
    let names: Vec<_> = g.params.iter().map(|p| (p.name, p.mutability)).collect();
    assert_eq!(
        names,
        [
            ("emit_bad", Mutability::Build),
            ("max_bad", Mutability::Build)
        ]
    );
    assert_eq!(
        g.param("max_bad").unwrap().kind,
        ParamKind::I64 {
            min: 0,
            max: 50,
            default: Some(10)
        }
    );
    for word in [
        "CRC_OK",
        "CRC_FAIL",
        "C'",
        "16 to 19",
        "bit 20",
        "first bit of block A",
    ] {
        assert!(g.details.contains(word), "rds_decode details: {word}");
    }
}

/// The RDS transmit kinds `rds_encode` (a clock of any stream type at port a, packets at port b,
/// `f32` out; `pi` required, `pty` and `tp` build parameters) and `fm_stereo_rds_mod` (`c32`
/// audio and the `f32` RDS baseband to the `f32` multiplex; `main` 0.87 by default, `pilot` and
/// `rds` at runtime).
#[test]
fn the_rds_tx_kinds_describe_their_ports_and_parameters() {
    let e = find("rds_encode");
    assert_eq!(
        e.inputs[0].types,
        [PortType::C32, PortType::CQ15, PortType::F32, PortType::Q15]
    );
    assert_eq!(e.inputs[1].types, [PortType::Packets]);
    assert_eq!(e.outputs[0].types, [PortType::F32]);
    assert_eq!(e.required, ["pi"]);
    let names: Vec<_> = e.params.iter().map(|p| (p.name, p.mutability)).collect();
    assert_eq!(
        names,
        [
            ("pi", Mutability::Build),
            ("pty", Mutability::Build),
            ("tp", Mutability::Build)
        ]
    );
    assert_eq!(
        e.param("pi").unwrap().kind,
        ParamKind::I64 {
            min: 0,
            max: 65_535,
            default: None
        }
    );
    for word in [
        "0x01",
        "0x02",
        "0x03",
        "ignored_packets",
        "16",
        "4750 Hz",
        "C'",
    ] {
        assert!(e.details.contains(word), "rds_encode details: {word}");
    }
    let m = find("fm_stereo_rds_mod");
    assert_eq!(m.inputs[0].types, [PortType::C32]);
    assert_eq!(m.inputs[1].types, [PortType::F32]);
    assert_eq!(m.outputs[0].types, [PortType::F32]);
    assert!(m.required.is_empty());
    let names: Vec<_> = m.params.iter().map(|p| (p.name, p.mutability)).collect();
    assert_eq!(
        names,
        [
            ("pilot_hz", Mutability::Build),
            ("main", Mutability::Build),
            ("pilot", Mutability::Runtime),
            ("rds", Mutability::Runtime)
        ]
    );
    assert!(matches!(
        m.param("main").unwrap().kind,
        ParamKind::F64 { default: Some(v), .. } if v == 0.87
    ));
    assert!(matches!(
        m.param("rds").unwrap().kind,
        ParamKind::F64 { min, max, default: Some(v) } if min == 0.0 && max == 0.2 && v == 0.04
    ));
    for word in ["sin(3 phi)", "120 kHz", "rds_encode"] {
        assert!(
            m.details.contains(word),
            "fm_stereo_rds_mod details: {word}"
        );
    }
}

/// The PSK kinds: `costas` (`c32` to `c32`, four build parameters; the first is the choice
/// `constellation`), `psk_mod` (`f32` soft bits to `c32`, `samples_per_symbol` required),
/// `psk_demod` (`c32` to `f32` soft bits, `symbol_rate_hz` required) and the parameters
/// `rotations` (build, choice `normal`/`both`/`four`) and `constellation` of `frame_decode`.
#[test]
fn the_psk_kinds_describe_their_ports_and_parameters() {
    let costas = find("costas");
    assert_eq!(costas.inputs[0].types, [PortType::C32]);
    assert_eq!(costas.outputs[0].types, [PortType::C32]);
    assert!(costas.required.is_empty());
    let names: Vec<_> = costas
        .params
        .iter()
        .map(|p| (p.name, p.mutability))
        .collect();
    assert_eq!(
        names,
        [
            ("constellation", Mutability::Build),
            ("loop_bw", Mutability::Build),
            ("damping", Mutability::Build),
            ("max_offset", Mutability::Build),
        ]
    );
    assert_eq!(
        costas.param("constellation").unwrap().kind,
        ParamKind::Choice {
            options: &[
                "bpsk", "qpsk", "8psk", "qam16", "qam64", "qam256", "qam1024"
            ],
            default: 0
        }
    );
    for word in [
        "arg(y conj(d))",
        "constellation_receiver_cb",
        "qam64",
        "qam256",
        "qam1024",
    ] {
        assert!(costas.details.contains(word), "costas details: {word}");
    }
    let m = find("psk_mod");
    assert_eq!(m.inputs[0].types, [PortType::F32]);
    assert_eq!(m.outputs[0].types, [PortType::C32]);
    assert_eq!(m.required, ["samples_per_symbol"]);
    let names: Vec<_> = m.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "constellation",
            "samples_per_symbol",
            "rolloff",
            "span",
            "differential",
            "variant"
        ]
    );
    assert_eq!(
        m.param("samples_per_symbol").unwrap().kind,
        ParamKind::I64 {
            min: 2,
            max: 64,
            default: None
        }
    );
    let d = find("psk_demod");
    assert_eq!(d.inputs[0].types, [PortType::C32]);
    assert_eq!(d.outputs[0].types, [PortType::F32]);
    assert_eq!(d.required, ["symbol_rate_hz"]);
    let names: Vec<_> = d.params.iter().map(|p| p.name).collect();
    assert_eq!(
        names,
        [
            "constellation",
            "symbol_rate_hz",
            "rolloff",
            "span",
            "differential",
            "sync_bw",
            "carrier_bw",
            "max_offset",
            "variant",
            "equalizer_taps",
            "equalizer_feedback_taps"
        ]
    );
    for p in m.params.iter().chain(d.params).chain(costas.params) {
        assert_eq!(p.mutability, Mutability::Build, "{}", p.name);
    }
    // the constellation (the choice of symbol_map, default bpsk) and no `order`; the variant
    // choice (last, build, default plain)
    for desc in [m, d] {
        assert!(desc.param("order").is_none(), "{}", desc.kind);
        assert_eq!(
            desc.param("constellation").unwrap().kind,
            ParamKind::Choice {
                options: &[
                    "bpsk", "qpsk", "8psk", "qam16", "qam64", "qam256", "qam1024"
                ],
                default: 0
            },
            "{}",
            desc.kind
        );
    }
    for desc in [m, d] {
        assert_eq!(
            desc.param("variant").unwrap().kind,
            ParamKind::Choice {
                options: &["plain", "pi4", "offset"],
                default: 0
            },
            "{}",
            desc.kind
        );
    }
    for word in [
        "agc",
        "resample",
        "rotations both or four",
        "differential",
        "symbol_sync",
    ] {
        assert!(d.details.contains(word), "psk_demod details: {word}");
    }
    // `rotations` and `constellation`, no `polarity` and no `bits_per_symbol` (the last two
    // parameters are `rotations` and `constellation`)
    let fd = find("frame_decode");
    assert!(fd.param("polarity").is_none());
    let rot = fd.param("rotations").unwrap();
    assert_eq!(rot.mutability, Mutability::Build);
    assert_eq!(
        rot.kind,
        ParamKind::Choice {
            options: &["normal", "both", "four"],
            default: 0
        }
    );
    assert!(fd.param("bits_per_symbol").is_none());
    let last = fd.params.last().unwrap();
    assert_eq!(last.name, "constellation");
    assert_eq!(last.mutability, Mutability::Build);
    assert_eq!(
        last.kind,
        ParamKind::Choice {
            options: &[
                "bpsk", "qpsk", "8psk", "qam16", "qam64", "qam256", "qam1024"
            ],
            default: 1
        }
    );
    let mut cfg = FrameDecodeConfig::default();
    cfg.set("rotations", ParamValue::Choice(1)).unwrap();
    assert_eq!(cfg.rotations, FrameRotations::Both);
    assert_eq!(cfg.get("rotations"), Ok(ParamValue::Choice(1)));
    cfg.set("rotations", ParamValue::Choice(2)).unwrap();
    assert_eq!(cfg.rotations, FrameRotations::Four);
    cfg.set("constellation", ParamValue::Choice(4)).unwrap();
    assert_eq!(cfg.get("constellation"), Ok(ParamValue::Choice(4)));
    assert_eq!(cfg.bits_per_symbol(), 6);
    assert!(cfg.validate().is_ok());
    for odd in [0, 2] {
        cfg.set("constellation", ParamValue::Choice(odd)).unwrap();
        assert!(matches!(
            cfg.validate(),
            Err(Error::InvalidParameter {
                name: "constellation",
                ..
            })
        ));
    }
    // qam256 and qam1024, symbols of 8 and 10 bits
    for (i, bits) in [(5u16, 8usize), (6, 10)] {
        cfg.set("constellation", ParamValue::Choice(i)).unwrap();
        assert_eq!(cfg.get("constellation"), Ok(ParamValue::Choice(i)));
        assert_eq!(cfg.bits_per_symbol(), bits);
        assert!(cfg.validate().is_ok());
    }
    assert!(cfg.set("constellation", ParamValue::Choice(7)).is_err());
    assert_eq!(
        cfg.set("bits_per_symbol", ParamValue::I64(4)),
        Err(Error::UnknownParameter)
    );
    // qam16 and qam64 lie inside the choice but are no PSK constellations; the old name is
    // gone
    for (kind, r) in [
        (
            "psk_mod",
            PskModConfig::default().set("constellation", ParamValue::Choice(3)),
        ),
        (
            "psk_demod",
            PskDemodConfig::default().set("constellation", ParamValue::Choice(4)),
        ),
    ] {
        assert!(
            matches!(
                r,
                Err(Error::InvalidParameter {
                    name: "constellation",
                    ..
                })
            ),
            "{kind}: {r:?}"
        );
    }
    assert_eq!(
        PskModConfig::default().set("order", ParamValue::I64(4)),
        Err(Error::UnknownParameter)
    );
    assert_eq!(
        PskDemodConfig::default().set("order", ParamValue::I64(4)),
        Err(Error::UnknownParameter)
    );
    // costas takes the constellation as a choice and has no order
    assert_eq!(
        CostasConfig::default().set("order", ParamValue::I64(4)),
        Err(Error::UnknownParameter)
    );
    let b = CostasBlock::new(&CostasConfig::default(), rate(1000), &mut VecStorage).unwrap();
    assert!(std::ptr::eq(b.description(), costas));
}

/// The packet kinds: `hdlc_decode` turns `f32` soft bits into packets and `hdlc_encode`
/// packets into `f32`; `ook_mod` turns `f32` into `c32` and `ook_demod` `c32` into `f32`;
/// `adsb_decode` turns `c32` into packets; all their parameters are build parameters; the
/// details name the line code, the chain and the frame rules.
#[test]
fn the_packet_kinds_describe_their_ports_and_parameters() {
    let names = |d: &BlockDescription| -> Vec<(&str, Mutability)> {
        d.params.iter().map(|p| (p.name, p.mutability)).collect()
    };
    let d = find("hdlc_decode");
    assert_eq!(d.inputs[0].types, [PortType::F32]);
    assert_eq!(d.outputs[0].types, [PortType::Packets]);
    assert!(d.required.is_empty());
    assert_eq!(
        names(d),
        [("nrzi", Mutability::Build), ("emit_bad", Mutability::Build)]
    );
    for word in [
        "0x7E",
        "NRZI",
        "CRC-16/X-25",
        "CRC_OK",
        "CRC_FAIL",
        "first bit after",
    ] {
        assert!(d.details.contains(word), "hdlc_decode details: {word}");
    }
    let e = find("hdlc_encode");
    assert_eq!(e.inputs[0].types, [PortType::Packets]);
    assert_eq!(e.outputs[0].types, [PortType::F32]);
    assert!(e.required.is_empty());
    assert_eq!(
        names(e),
        [
            ("nrzi", Mutability::Build),
            ("preamble_flags", Mutability::Build),
            ("tail_flags", Mutability::Build),
        ]
    );
    assert_eq!(
        e.param("preamble_flags").unwrap().kind,
        ParamKind::I64 {
            min: 1,
            max: 1024,
            default: Some(32)
        }
    );
    for word in ["source", "flags", "stuffed", "rate_hz"] {
        assert!(e.details.contains(word), "hdlc_encode details: {word}");
    }
    let m = find("ook_mod");
    assert_eq!(m.inputs[0].types, [PortType::F32]);
    assert_eq!(m.outputs[0].types, [PortType::C32]);
    assert_eq!(m.required, ["samples_per_symbol"]);
    assert_eq!(
        names(m),
        [
            ("samples_per_symbol", Mutability::Build),
            ("level", Mutability::Build),
        ]
    );
    for word in ["fir_interpolate_real", "interleave", "boxcar"] {
        assert!(m.details.contains(word), "ook_mod details: {word}");
    }
    let o = find("ook_demod");
    assert_eq!(o.inputs[0].types, [PortType::C32]);
    assert_eq!(o.outputs[0].types, [PortType::F32]);
    assert_eq!(o.required, ["symbol_rate_hz"]);
    assert_eq!(
        names(o),
        [
            ("symbol_rate_hz", Mutability::Build),
            ("track_symbols", Mutability::Build),
        ]
    );
    for word in [
        "mag",
        "symbol_sync",
        "Gardner",
        "lo + 0.45 (hi - lo)",
        "frame_decode",
        "4 times",
    ] {
        assert!(o.details.contains(word), "ook_demod details: {word}");
    }
    let a = find("adsb_decode");
    assert_eq!(a.inputs[0].types, [PortType::C32]);
    assert_eq!(a.outputs[0].types, [PortType::Packets]);
    assert!(a.required.is_empty());
    assert_eq!(names(a), [("min_snr_db", Mutability::Build)]);
    assert_eq!(
        a.param("min_snr_db").unwrap().kind,
        ParamKind::F64 {
            min: 0.0,
            max: 60.0,
            default: Some(6.0)
        }
    );
    for word in [
        "2 MHz",
        "CRC-24",
        "DF 17",
        "bit 16",
        "median",
        "rate_unsupported",
    ] {
        assert!(a.details.contains(word), "adsb_decode details: {word}");
    }
}

/// The kind `equalize` (`c32` symbols to `c32`, `taps`, `feedback_taps`,
/// `constellation`, `cma_symbols` and `phase_bw` build, `mu_cma` and `mu_dd` runtime, the chain
/// position in the details) and the options `equalizer_taps` (build, 0 to 63, default 0;
/// 1 and the even counts are `InvalidParameter`) and `equalizer_feedback_taps` (last, build, 0 to
/// 63, default 0, only with `equalizer_taps`) of `psk_demod`.
#[test]
fn the_equalizer_kind_describes_its_ports_and_parameters() {
    let eq = find("equalize");
    assert_eq!(eq.inputs[0].types, [PortType::C32]);
    assert_eq!(eq.outputs[0].types, [PortType::C32]);
    assert!(eq.required.is_empty());
    let names: Vec<_> = eq.params.iter().map(|p| (p.name, p.mutability)).collect();
    assert_eq!(
        names,
        [
            ("taps", Mutability::Build),
            ("feedback_taps", Mutability::Build),
            ("constellation", Mutability::Build),
            ("mu_cma", Mutability::Runtime),
            ("mu_dd", Mutability::Runtime),
            ("cma_symbols", Mutability::Build),
            ("phase_bw", Mutability::Build),
        ]
    );
    assert_eq!(
        eq.param("taps").unwrap().kind,
        ParamKind::I64 {
            min: 3,
            max: 63,
            default: Some(11)
        }
    );
    assert_eq!(
        eq.param("constellation").unwrap().kind,
        ParamKind::Choice {
            options: &[
                "bpsk", "qpsk", "8psk", "qam16", "qam64", "qam256", "qam1024"
            ],
            default: 1
        }
    );
    assert_eq!(
        eq.param("feedback_taps").unwrap().kind,
        ParamKind::I64 {
            min: 0,
            max: 63,
            default: Some(0)
        }
    );
    // `mu_cma` and `cma_symbols` take the blind start of the constellation (B-equalize-5).
    for (name, default) in [("mu_cma", None), ("mu_dd", Some(0.02))] {
        assert_eq!(
            eq.param(name).unwrap().kind,
            ParamKind::F64 {
                min: 1e-5,
                max: 1.0,
                default
            },
            "{name}"
        );
    }
    assert_eq!(
        eq.param("cma_symbols").unwrap().kind,
        ParamKind::I64 {
            min: 0,
            max: i64::from(u32::MAX),
            default: None
        }
    );
    assert_eq!(
        eq.param("phase_bw").unwrap().kind,
        ParamKind::F64 {
            min: 0.0,
            max: 0.2,
            default: Some(0.02)
        }
    );
    // the chain position (B-psk_demod-9)
    for word in [
        "after symbol_sync and before costas",
        "CMA needs no carrier phase",
        "costas after it removes what remains",
    ] {
        assert!(eq.details.contains(word), "equalize details: {word}");
    }
    let mut cfg = EqualizeConfig::default();
    for c in [2u16, 0, 1] {
        cfg.set("constellation", ParamValue::Choice(c)).unwrap();
        assert_eq!(cfg.get("constellation"), Ok(ParamValue::Choice(c)));
    }
    cfg.set("constellation", ParamValue::Choice(2)).unwrap();
    assert_eq!(cfg.constellation, EqConstellation::Psk8);
    for t in [4i64, 10, 62] {
        assert!(
            matches!(
                cfg.set("taps", ParamValue::I64(t)),
                Err(Error::InvalidParameter { name: "taps", .. })
            ),
            "{t}"
        );
    }
    assert!(matches!(
        cfg.set("taps", ParamValue::I64(1)),
        Err(Error::OutOfRange { .. })
    ));
    assert_eq!(cfg.taps, 11);
    cfg.set("cma_symbols", ParamValue::I64(i64::from(u32::MAX)))
        .unwrap();
    assert_eq!(cfg.cma_symbols(), u32::MAX);
    let b = EqualizeBlock::new(&EqualizeConfig::default(), rate(1000), &mut VecStorage).unwrap();
    assert!(std::ptr::eq(b.description(), eq));

    let d = find("psk_demod");
    let last = d.params.last().unwrap();
    assert_eq!(
        (last.name, last.mutability, last.kind),
        (
            "equalizer_feedback_taps",
            Mutability::Build,
            ParamKind::I64 {
                min: 0,
                max: 63,
                default: Some(0)
            }
        )
    );
    assert_eq!(
        d.param("equalizer_taps").unwrap().kind,
        ParamKind::I64 {
            min: 0,
            max: 63,
            default: Some(0)
        }
    );
    assert!(d.details.contains("equalize"), "psk_demod details");
    let mut pd = PskDemodConfig::default();
    for t in [1i64, 2, 4, 62] {
        assert!(
            matches!(
                pd.set("equalizer_taps", ParamValue::I64(t)),
                Err(Error::InvalidParameter {
                    name: "equalizer_taps",
                    ..
                })
            ),
            "{t}"
        );
    }
    assert!(matches!(
        pd.set("equalizer_taps", ParamValue::I64(65)),
        Err(Error::OutOfRange { .. })
    ));
    for t in [0i64, 3, 15, 63] {
        pd.set("equalizer_taps", ParamValue::I64(t)).unwrap();
        assert_eq!(pd.get("equalizer_taps"), Ok(ParamValue::I64(t)));
    }
    // feedback taps: 0 to 63, and only with the equalizer
    pd.set("equalizer_feedback_taps", ParamValue::I64(5))
        .unwrap();
    assert_eq!(pd.get("equalizer_feedback_taps"), Ok(ParamValue::I64(5)));
    assert!(matches!(
        pd.set("equalizer_feedback_taps", ParamValue::I64(64)),
        Err(Error::OutOfRange { .. })
    ));
    let lone = PskDemodConfig {
        symbol_rate_hz: 1000.0,
        equalizer_feedback_taps: 3,
        ..PskDemodConfig::default()
    };
    assert!(matches!(
        lone.validate(rate(4000)),
        Err(Error::InvalidParameter {
            name: "equalizer_feedback_taps",
            ..
        })
    ));
    // validate rejects an even count set directly in the config
    let cfg = PskDemodConfig {
        symbol_rate_hz: 1000.0,
        equalizer_taps: 8,
        ..PskDemodConfig::default()
    };
    assert!(matches!(
        cfg.validate(rate(4000)),
        Err(Error::InvalidParameter {
            name: "equalizer_taps",
            ..
        })
    ));
}

#[test]
fn the_stereo_transmit_kinds_describe_their_ports_and_parameters() {
    let pl = find("preemph_limit");
    let three = [PortType::F32, PortType::Q15, PortType::C32];
    assert_eq!(pl.inputs[0].types, three);
    assert_eq!(pl.outputs[0].types, three);
    assert!(pl.details.contains("fm_stereo_mod"));
    let fsm = find("fm_stereo_mod");
    assert_eq!(fsm.inputs[0].types, [PortType::C32]);
    assert_eq!(fsm.outputs[0].types, [PortType::F32]);
    let names: Vec<_> = fsm.params.iter().map(|p| (p.name, p.mutability)).collect();
    assert_eq!(
        names,
        [
            ("pilot_hz", Mutability::Build),
            ("main", Mutability::Build),
            ("pilot", Mutability::Runtime),
        ]
    );
    assert!(fsm.required.is_empty());
    for word in ["120 kHz", "fm_mod", "75000", "preemph_limit", "resample"] {
        assert!(fsm.details.contains(word), "fm_stereo_mod details: {word}");
    }
    let r = rate(192_000);
    let cfg = PreemphLimitConfig::default();
    let stereo = PreemphLimitBlock::<C32, _>::new(&cfg, r, &mut VecStorage).unwrap();
    let mono = PreemphLimitBlock::<f32, _>::new(&cfg, r, &mut VecStorage).unwrap();
    assert!(std::ptr::eq(stereo.description(), pl));
    assert!(std::ptr::eq(mono.description(), pl));
    let enc = FmStereoModBlock::new(&FmStereoModConfig::default(), r, &mut VecStorage).unwrap();
    assert!(std::ptr::eq(enc.description(), fsm));
}

#[test]
fn a_non_tunable_resampler_rejects_ppm() {
    let cfg = ResampleConfig::default();
    let mut block = ResampleBlock::<C32, _>::new(&cfg, rate(48_000), &mut VecStorage).unwrap();
    assert_eq!(
        block.set_param("ppm", ParamValue::F64(10.0)),
        Err(Error::ReadOnlyParameter)
    );
    assert_eq!(block.param("ppm"), Ok(ParamValue::F64(0.0)));
    let bad = ResampleConfig { ppm: 5.0, ..cfg };
    assert!(matches!(
        bad.validate(rate(48_000)),
        Err(Error::InvalidParameter { name: "ppm", .. })
    ));
}

// ---------------------------------------------------------------------------------------------
// The README of the crate

const BEGIN: &str = "<!-- blocks-table:begin -->";
const END: &str = "<!-- blocks-table:end -->";

fn port_types(ports: &[sdrk_blocks::PortDesc]) -> String {
    let mut out = Vec::new();
    for p in ports {
        let types: Vec<String> = p
            .types
            .iter()
            .map(|t| match t {
                PortType::C32 => "c32".to_string(),
                PortType::CQ15 => "cq15".to_string(),
                PortType::F32 => "f32".to_string(),
                PortType::Q15 => "q15".to_string(),
                PortType::Raw => "raw".to_string(),
                PortType::Frame { len_param } => format!("frame({len_param})"),
                PortType::Packets => "packets".to_string(),
                // Escaped: the table is part of the rustdoc front page, where `<c32>` would be an
                // HTML tag.
                PortType::Lanes { elem, .. } => format!("lanes&lt;{}&gt;", elem.name()),
                _ => "?".to_string(),
            })
            .collect();
        out.push(format!("`{}`: {}", p.name, types.join(", ")));
    }
    out.join("; ")
}

fn kind_text(k: &ParamKind) -> String {
    match k {
        ParamKind::F64 { min, max, default } => format!(
            "f64, {min} to {max}, {}",
            default.map_or("no default".to_string(), |d| format!("default {d}"))
        ),
        ParamKind::I64 {
            min: i64::MIN,
            max: i64::MAX,
            default,
        } => format!(
            "integer, any value, {}",
            default.map_or("no default".to_string(), |d| format!("default {d}"))
        ),
        ParamKind::I64 { min, max, default } => format!(
            "integer, {min} to {max}, {}",
            default.map_or("no default".to_string(), |d| format!("default {d}"))
        ),
        ParamKind::Bool { default } => format!("flag, default {default}"),
        ParamKind::Choice { options, default } => format!(
            "choice {}, default {}",
            options.join(" / "),
            options[usize::from(*default)]
        ),
        ParamKind::Format => "sample format name, no default".to_string(),
        ParamKind::Structured(ParamShape::FrameSegments) => {
            "list of `{len, keep}`, default empty".to_string()
        }
        ParamKind::Structured(ParamShape::CarrierRanges) => {
            "list of `[first, last]`, default empty".to_string()
        }
        ParamKind::Structured(ParamShape::Permutation) => {
            "none / bit_reverse / `{table: [...]}` / `{lcg: {a, c, modulus, keep_min, keep_max, \
             skip}}`, default none"
                .to_string()
        }
        ParamKind::Structured(ParamShape::ComplexValues) => {
            "list of `[re, im]`, default empty".to_string()
        }
        ParamKind::Structured(ParamShape::FrameFields) => {
            "list of `{name, offset, length, every}`, default empty".to_string()
        }
        ParamKind::Structured(ParamShape::Counters) => {
            "list of `{name, modulo}`, default empty".to_string()
        }
        _ => "?".to_string(),
    }
}

fn table() -> String {
    let mut s = String::new();
    s.push_str(
        "| Kind | Summary | Inputs | Outputs | Required |\n| --- | --- | --- | --- | --- |\n",
    );
    for d in all_descriptions() {
        let required = if d.required.is_empty() {
            "-".to_string()
        } else {
            d.required
                .iter()
                .map(|r| format!("`{r}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        writeln!(
            s,
            "| `{}` | {} | {} | {} | {} |",
            d.kind,
            d.summary,
            port_types(d.inputs),
            port_types(d.outputs),
            required
        )
        .unwrap();
    }
    s.push('\n');
    s.push_str("| Block | Parameter | Unit | When | Type, range, default | Typical |\n| --- | --- | --- | --- | --- | --- |\n");
    for d in all_descriptions() {
        for p in d.params {
            let when = match p.mutability {
                Mutability::Build => "build",
                Mutability::Runtime => "runtime",
                _ => "?",
            };
            let unit = if p.unit.symbol().is_empty() {
                "-"
            } else {
                p.unit.symbol()
            };
            writeln!(
                s,
                "| `{}` | `{}` | {} | {} | {} | {} |",
                d.kind,
                p.name,
                unit,
                when,
                kind_text(&p.kind),
                p.typical
            )
            .unwrap();
        }
    }
    s
}

fn readme() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("README.md")
}

#[test]
fn readme_contains_the_generated_table() {
    let text = std::fs::read_to_string(readme())
        .unwrap()
        .replace("\r\n", "\n");
    let begin = text.find(BEGIN).expect("begin marker in README.md") + BEGIN.len();
    let end = text.find(END).expect("end marker in README.md");
    let committed = text[begin..end].trim_matches('\n');
    let generated = table();
    assert_eq!(
        committed,
        generated.trim_matches('\n'),
        "crates/sdrk-blocks/README.md is out of date; regenerate with \
         `cargo test -p sdrk-blocks --test describe -- --ignored print --nocapture`"
    );
}

/// Prints the Markdown table of the README to stdout.
#[test]
#[ignore = "prints the table of the README; run with --ignored print --nocapture"]
#[allow(clippy::print_stdout)]
fn print() {
    println!("{BEGIN}\n\n{}\n{END}", table());
}
