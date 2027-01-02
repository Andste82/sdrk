//! One factory per block kind.
//!
//! Every kind implements the small [`Kind`] trait (default config, `set`, the figures of a
//! configuration, the construction of the node). The generic [`Factory`] turns that into a
//! [`BlockFactory`]: JSON parameters to `ParamValue`, `set` for each given parameter, the
//! required-parameter check, the rate-dependent validation and the cost figures.

use std::any::Any;
use std::marker::PhantomData;

use sdrk_blocks::design::kaiserord;
use sdrk_blocks::{
    AddBlock, AddRealBlock, AdditiveDescrambleBlock, AdditiveDescrambleRealBlock,
    AdditiveScrambleBlock, AdditiveScrambleConfig, AdditiveScrambleRealBlock, AdsbDecodeBlock,
    AdsbDecodeConfig, AdsbParseBlock, AdsbParseConfig, AfcBlock, AfcConfig, AgcBlock, AgcConfig,
    AmDemodBlock, AmDemodConfig, AmModBlock, AmModConfig, AutoNotchConfig, AutoNotchRealBlock,
    BandPulseDetectBlock, BandPulseDetectConfig, BiquadBlock, BiquadConfig, BiquadRealBlock,
    BitDeinterleaveBlock, BitDescrambleBlock, BitInterleaveBlock, BitInterleaveConfig,
    BitScrambleBlock, BitScrambleConfig, BitfieldParseBlock, BitfieldParseConfig, Block,
    BlockDescription, BlockSample, BurstDetectBlock, BurstDetectConfig, CarrierEstimateBlock,
    CarrierEstimateConfig, CarrierRange, ChannelSelectBlock, ChannelSelectConfig, ChannelizeBlock,
    ChannelizeConfig, ConstellationStatsBlock, ConstellationStatsConfig,
    ConstellationStatsLanesBlock, ConvertBlock, ConvertConfig, ConvertOutBlock, ConvertOutConfig,
    ConvertOutRealBlock, ConvertRealBlock, CorrelateBlock, CorrelateConfig, CostasBlock,
    CostasConfig, DAB_FIC_TEXTS_MAX, DabDemodBlock, DabDemodConfig, DabFicDecodeBlock,
    DabFicDecodeConfig, DcBlockBlock, DcBlockConfig, DcBlockRealBlock, DdcBlock, DdcConfig,
    DecimateBlock, DecimateConfig, DecimateRealBlock, DeemphasisBlock, DeemphasisConfig,
    DeemphasisRealBlock, DelayBlock, DelayConfig, DelayRealBlock, DemapOutput, DepunctureBlock,
    DesignSpec, DifferentialDemodBlock, DifferentialDemodConfig, DifferentialDemodLanesBlock,
    DifferentialModBlock, DifferentialModConfig, DifferentialStart, DucBlock, DucConfig,
    EmissionDetectBlock, EmissionDetectConfig, EqualizeBlock, EqualizeConfig, FftBlock, FftConfig,
    FieldDemuxBlock, FieldDemuxConfig, FirBlock, FirConfig, FmDemodBlock, FmDemodConfig,
    FmModBlock, FmModConfig, FmStereoDemodBlock, FmStereoDemodConfig, FmStereoModBlock,
    FmStereoModConfig, FmStereoRdsModBlock, FmStereoRdsModConfig, FrameClockBlock,
    FrameClockConfig, FrameDecodeBlock, FrameDecodeConfig, FrameEncodeBlock, FrameEncodeConfig,
    FrameRotations, FrameSegment, FromLanesBlock, FromLanesConfig, FskDemodBlock, FskDemodConfig,
    FskModBlock, FskModConfig, HalfbandDecimateBlock, HalfbandDecimateConfig,
    HalfbandDecimateRealBlock, HdlcDecodeBlock, HdlcDecodeConfig, HdlcEncodeBlock,
    HdlcEncodeConfig, HistogramConfig, HistogramRealBlock, IfftBlock, IfftConfig, ImagPartBlock,
    InterpolateBlock, InterpolateConfig, InterpolateRealBlock, IntervalStatsBlock,
    IntervalStatsConfig, IqOffsetBlock, IqOffsetConfig, MagBlock, MagConfig, MakeComplexBlock,
    MorseDecodeBlock, MorseDecodeConfig, MorseEncodeBlock, MorseEncodeConfig, MovingSumBlock,
    MovingSumConfig, MulBlock, MulRealBlock, NcoBlock, NcoConfig, NcoRealBlock, NoiseBlankBlock,
    NoiseBlankConfig, NoiseBlock, NoiseConfig, NoiseFloorBlock, NoiseFloorConfig, NoiseRealBlock,
    OfdmDemodBlock, OfdmDemodConfig, OfdmEqualize, OfdmModBlock, OfdmModConfig, OfdmModulation,
    OfdmSyncBlock, OfdmSyncConfig, OokDemodBlock, OokDemodConfig, OokModBlock, OokModConfig,
    ParamKind, ParamValue, PortType, PreemphLimitBlock, PreemphLimitConfig, PskDemodBlock,
    PskDemodConfig, PskModBlock, PskModConfig, PskVariant, PulseKeyBlock, PulseKeyConfig,
    PulseMatchBlock, PulseMatchConfig, PulseShapeBlock, PulseShapeConfig, PunctureBlock,
    PunctureConfig, QamAcquireBlock, QamAcquireConfig, QamDemodBlock, QamDemodConfig,
    QamFrameDecodeBlock, QamFrameDecodeConfig, QamFrameEncodeBlock, QamFrameEncodeConfig,
    QamModBlock, QamModConfig, QuadDemodBlock, QuadDemodConfig, RESAMPLE_TUNED_PHASES,
    RdsDecodeBlock, RdsDecodeConfig, RdsDemodBlock, RdsDemodConfig, RdsEncodeBlock,
    RdsEncodeConfig, RealPartBlock, RealToIqBlock, ResampleBlock, ResampleConfig,
    ResampleRealBlock, RotateBlock, RotateConfig, ScaleBlock, ScaleConfig, ScrambleBlock,
    ScrambleConfig, Scrambler, SensorDecodeBlock, SensorDecodeConfig, SensorEncodeBlock,
    SensorEncodeConfig, SignalStatsBlock, SignalStatsConfig, SnrEstimateBlindBlock,
    SnrEstimateBlock, SnrEstimateConfig, SnrEstimateConstellation, SpectrumBlock, SpectrumConfig,
    SpectrumHoldBlock, SpectrumHoldConfig, SpectrumReduceBlock, SpectrumReduceConfig,
    SpectrumSmoothBlock, SpectrumSmoothConfig, SquelchBlock, SquelchConfig, SsbDemodBlock,
    SsbDemodConfig, SsbModBlock, SsbModConfig, StereoMatrixBlock, StereoPllBlock, StereoPllConfig,
    SubcarrierDemapBlock, SubcarrierDemapConfig, SubcarrierDemapLanesBlock, SubcarrierMapBlock,
    SubcarrierMapConfig, SymbolDemapBlock, SymbolDemapConfig, SymbolDemapConstellation,
    SymbolMapBlock, SymbolMapConfig, SymbolMapConstellation, SymbolRateEstimateBlock,
    SymbolRateEstimateConfig, SymbolSyncBlock, SymbolSyncConfig, ToComplexBlock, ToLanesBlock,
    ToLanesConfig, ViterbiBlock, ViterbiConfig,
};
use sdrk_io::Layout;
use sdrk_kernels::{C32, CQ15, Delay, Q15, Rate, Ratio};
use serde_json::{Map, Value};

use crate::model::Precision;
use crate::node::{
    ClockedNode, FrameInNode, FrameNode, LanesNode, Node, PacketInNode, PacketOutNode, PairNode,
    StreamNode, StreamPacketsNode,
};
use crate::params::{check_params, to_param};
use crate::registry::{BlockFactory, Checked, PortKind, input_port_type, port_accepts};
use crate::storage::VecStorage;
use crate::structured::{self, CounterSpec, FieldSpec, PermutationSpec, Structured};
use crate::validate::{DiagCode, Diagnostic};

type BlockResult<T> = Result<T, sdrk_blocks::Error>;

/// The numbers a configuration yields for a given input rate.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    pub rate_out: Rate,
    pub memory_bytes: usize,
    pub cost: f64,
    pub taps: usize,
    pub delay: Delay,
    pub min_input: usize,
    pub output: PortKind,
}

/// A block kind, as far as the generic factory needs to know it.
pub(crate) trait Kind: Send + Sync + 'static {
    /// The configuration type of the block.
    type Cfg: Clone + Send + Sync + 'static;
    /// The kind name, as in the block description.
    const KIND: &'static str;
    /// Names of the kernels the block calls.
    fn kernels() -> &'static [&'static str];
    /// Names of the kernels a node with these raw params calls (the backend check); by
    /// default [`Kind::kernels`].
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        let _ = params;
        Self::kernels()
    }
    /// The configuration with every default.
    fn default_cfg() -> Self::Cfg;
    /// Sets one parameter (kind and absolute range are checked).
    fn set(cfg: &mut Self::Cfg, name: &str, value: ParamValue) -> BlockResult<()>;
    /// Sets one structured parameter (`ParamKind::Structured`). The default has none.
    fn set_structured(cfg: &mut Self::Cfg, name: &str, value: Structured) -> BlockResult<()> {
        let _ = (cfg, name, value);
        Err(sdrk_blocks::Error::UnknownParameter)
    }
    /// The most packets per second that the node writes to the second output of the description
    /// (`rate` is that of its input), `None` without packets there. The default has none.
    fn packet_rate(cfg: &Self::Cfg, rate: Rate) -> BlockResult<Option<Rate>> {
        let _ = (cfg, rate);
        Ok(None)
    }
    /// Takes the width of the lane stream at port `a` before [`Kind::plan`] (only called for
    /// a kind whose port `a` accepts lanes). The default ignores it.
    fn input_width(cfg: &mut Self::Cfg, width: usize) -> BlockResult<()> {
        let _ = (cfg, width);
        Ok(())
    }
    /// Takes the time steps of a frame of that lane stream, `None` if they are not known; called
    /// with [`Kind::input_width`]. The default ignores them.
    fn input_frame(cfg: &mut Self::Cfg, frame: Option<usize>) {
        let _ = (cfg, frame);
    }
    /// Validates the configuration for the input and computes the figures.
    fn plan(
        cfg: &Self::Cfg,
        input: PortType,
        rate: Rate,
        precision: Precision,
    ) -> BlockResult<Figures>;
    /// Adjusts the diagnostic of a planning error (for example the code of a block error
    /// that is a rate problem); the default keeps it.
    fn adjust(_e: &sdrk_blocks::Error, _d: &mut Diagnostic) {}
    /// Builds the node.
    fn build(
        cfg: &Self::Cfg,
        input: PortType,
        rate: Rate,
        precision: Precision,
        storage: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>>;
}

/// The configuration together with everything `build` needs.
struct Held<C> {
    cfg: C,
    input: PortType,
    rate: Rate,
    precision: Precision,
}

/// The generic factory.
pub(crate) struct Factory<K: Kind> {
    desc: &'static BlockDescription,
    _kind: PhantomData<fn() -> K>,
}

impl<K: Kind> Factory<K> {
    pub(crate) fn boxed(desc: &'static BlockDescription) -> Box<dyn BlockFactory> {
        Box::new(Self {
            desc,
            _kind: PhantomData,
        })
    }
}

fn diag(path: String, code: DiagCode, message: String) -> Diagnostic {
    Diagnostic {
        path,
        code,
        message,
    }
}

/// Diagnostic for an error of `Kind::set` (path relative to the node).
fn set_error(name: &str, e: &sdrk_blocks::Error) -> Diagnostic {
    let path = format!("params.{name}");
    let code = match e {
        sdrk_blocks::Error::OutOfRange { .. } => DiagCode::OutOfRange,
        sdrk_blocks::Error::WrongParamType => DiagCode::WrongType,
        sdrk_blocks::Error::UnknownParameter => DiagCode::UnknownParam,
        _ => DiagCode::InvalidValue,
    };
    diag(path, code, e.to_string())
}

/// Diagnostic for an error of `Kind::plan` (path relative to the node).
fn plan_error(e: &sdrk_blocks::Error) -> Diagnostic {
    use sdrk_blocks::Error as E;
    let (path, code) = match e {
        E::OutOfRange { name, .. } => (format!("params.{name}"), DiagCode::RateUnsupported),
        E::InvalidParameter { name, .. } => (format!("params.{name}"), DiagCode::InvalidValue),
        E::Storage { .. } => (String::new(), DiagCode::LimitExceeded),
        _ => (String::new(), DiagCode::RateUnsupported),
    };
    diag(path, code, e.to_string())
}

/// Reads the parameters of a node into a configuration.
fn parse_params<K: Kind>(
    desc: &'static BlockDescription,
    params: &Map<String, Value>,
) -> Result<K::Cfg, Vec<Diagnostic>> {
    let mut diags = Vec::new();
    check_params(desc, params.iter(), "params", &mut diags);
    if !diags.is_empty() {
        return Err(diags);
    }
    let mut cfg = K::default_cfg();
    for (name, value) in params {
        let Some(p) = desc.param(name) else {
            continue;
        };
        let result = match p.kind {
            ParamKind::Structured(shape) => match structured::parse(shape, value) {
                Ok(v) => K::set_structured(&mut cfg, name, v),
                Err(_) => continue,
            },
            _ => match to_param(p, value) {
                Ok(v) => K::set(&mut cfg, name, v),
                Err(_) => continue,
            },
        };
        if let Err(e) = result {
            diags.push(set_error(name, &e));
        }
    }
    if diags.is_empty() {
        Ok(cfg)
    } else {
        Err(diags)
    }
}

impl<K: Kind> BlockFactory for Factory<K> {
    fn description(&self) -> &'static BlockDescription {
        self.desc
    }

    fn check(
        &self,
        params: &Map<String, Value>,
        input_kind: PortKind,
        rate_in: Rate,
        precision: Precision,
    ) -> Result<Checked, Vec<Diagnostic>> {
        let mut cfg = parse_params::<K>(self.desc, params)?;
        let input = input_port_type(input_kind);
        let accepted = input.filter(|&t| {
            self.desc
                .inputs
                .first()
                .is_some_and(|p| port_accepts(p.types, t))
        });
        let Some(input) = accepted else {
            return Err(vec![diag(
                String::new(),
                DiagCode::TypeMismatch,
                format!("`{}` does not accept {input_kind:?} input", self.desc.kind),
            )]);
        };
        if let PortKind::Lanes { width, frame, .. } = input_kind {
            K::input_frame(&mut cfg, frame);
            K::input_width(&mut cfg, width).map_err(|e| {
                let mut d = plan_error(&e);
                K::adjust(&e, &mut d);
                vec![d]
            })?;
        }
        let figures = K::plan(&cfg, input, rate_in, precision)
            .and_then(|f| Ok((f, K::packet_rate(&cfg, rate_in)?)));
        let (f, packet_rate) = figures.map_err(|e| {
            let mut d = plan_error(&e);
            K::adjust(&e, &mut d);
            vec![d]
        })?;
        Ok(Checked {
            rate_out: f.rate_out,
            memory_bytes: f.memory_bytes,
            cost: f.cost,
            output: f.output,
            taps: f.taps,
            delay: f.delay,
            min_input: f.min_input,
            packet_rate,
            config: Box::new(Held {
                cfg,
                input,
                rate: rate_in,
                precision,
            }) as Box<dyn Any + Send + Sync>,
        })
    }

    fn kernels(&self) -> &'static [&'static str] {
        K::kernels()
    }

    fn kernels_for(&self, params: &Map<String, Value>) -> &'static [&'static str] {
        K::kernels_for(params)
    }

    fn build(
        &self,
        checked: &Checked,
        storage: &mut VecStorage,
    ) -> Result<Box<dyn Node>, Diagnostic> {
        let held = checked
            .config
            .downcast_ref::<Held<K::Cfg>>()
            .ok_or_else(|| {
                diag(
                    String::new(),
                    DiagCode::InvalidValue,
                    "the checked configuration belongs to another kind".to_string(),
                )
            })?;
        K::build(&held.cfg, held.input, held.rate, held.precision, storage).map_err(|e| {
            let mut d = plan_error(&e);
            K::adjust(&e, &mut d);
            if matches!(e, sdrk_blocks::Error::Storage { .. }) {
                d.code = DiagCode::LimitExceeded;
            }
            d
        })
    }
}

/// Runs `$body` with the type alias `$t` set to `C32` or `CQ15`, according to the precision.
macro_rules! with_complex {
    ($prec:expr, $t:ident, $body:expr) => {
        match $prec {
            Precision::F32 => {
                type $t = C32;
                $body
            }
            Precision::Q15 => {
                type $t = CQ15;
                $body
            }
        }
    };
}

/// Runs `$body` with the type alias `$t` set to `f32` or `Q15`.
macro_rules! with_real {
    ($prec:expr, $t:ident, $body:expr) => {
        match $prec {
            Precision::F32 => {
                type $t = f32;
                $body
            }
            Precision::Q15 => {
                type $t = Q15;
                $body
            }
        }
    };
}

pub(crate) fn complex_port(precision: Precision) -> PortType {
    match precision {
        Precision::F32 => PortType::C32,
        Precision::Q15 => PortType::CQ15,
    }
}

pub(crate) fn real_port(precision: Precision) -> PortType {
    match precision {
        Precision::F32 => PortType::F32,
        Precision::Q15 => PortType::Q15,
    }
}

fn is_complex(t: PortType) -> bool {
    matches!(t, PortType::C32 | PortType::CQ15)
}

fn mismatch(what: &'static str) -> sdrk_blocks::Error {
    sdrk_blocks::Error::InvalidParameter {
        name: "input",
        reason: what,
    }
}

fn delay_half(taps: usize) -> Delay {
    Delay::new(taps.saturating_sub(1) as u64, 2).unwrap_or(Delay::ZERO)
}

/// Samples and bytes of the smallest packing group of a streaming format.
fn packing_group(format: &sdrk_io::SampleFormat) -> (usize, usize) {
    (1..=64usize)
        .find_map(|n| format.bytes_for_samples(n).ok().map(|b| (n, b)))
        .unwrap_or((1, 1))
}

fn stream(t: PortType) -> PortKind {
    PortKind::Stream(t)
}

// ---------------------------------------------------------------- convert

pub(crate) struct ConvertKind;

impl Kind for ConvertKind {
    type Cfg = ConvertConfig;

    const KIND: &'static str = "convert";
    fn kernels() -> &'static [&'static str] {
        &["convert"]
    }
    fn default_cfg() -> ConvertConfig {
        ConvertConfig::default()
    }
    fn set(cfg: &mut ConvertConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &ConvertConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Raw {
            return Err(mismatch("convert needs raw bytes"));
        }
        let (rate_out, memory_bytes, cost, output) = if cfg.format.layout() == Layout::Real {
            with_real!(
                p,
                R,
                (
                    ConvertRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    ConvertRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?,
                    1.0,
                    stream(real_port(p))
                )
            )
        } else {
            (
                ConvertBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
                ConvertBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
                2.0,
                stream(complex_port(p)),
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost,
            taps: 0,
            delay: Delay::ZERO,
            min_input: packing_group(&cfg.format).1,
            output,
        })
    }
    fn build(
        cfg: &ConvertConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if cfg.format.layout() == Layout::Real {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(ConvertRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(ConvertBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// ------------------------------------------------------------ convert_out

pub(crate) struct ConvertOutKind;

impl Kind for ConvertOutKind {
    type Cfg = ConvertOutConfig;

    const KIND: &'static str = "convert_out";
    fn kernels() -> &'static [&'static str] {
        &["convert_out"]
    }
    fn default_cfg() -> ConvertOutConfig {
        ConvertOutConfig::default()
    }
    fn set(cfg: &mut ConvertOutConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &ConvertOutConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let (rate_out, memory_bytes, cost) = if cfg.format.layout() == Layout::Real {
            if input != real_port(p) {
                return Err(mismatch(
                    "convert_out with a real format needs real samples",
                ));
            }
            with_real!(
                p,
                R,
                (
                    ConvertOutRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    ConvertOutRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?,
                    1.0
                )
            )
        } else {
            if !is_complex(input) {
                return Err(mismatch("convert_out needs complex samples"));
            }
            (
                ConvertOutBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
                ConvertOutBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
                2.0,
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost,
            taps: 0,
            delay: Delay::ZERO,
            min_input: packing_group(&cfg.format).0,
            output: stream(PortType::Raw),
        })
    }
    fn build(
        cfg: &ConvertOutConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if cfg.format.layout() == Layout::Real {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(ConvertOutRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(ConvertOutBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// ------------------------------------------------------------------ scale

pub(crate) struct ScaleKind;

impl Kind for ScaleKind {
    type Cfg = ScaleConfig;

    const KIND: &'static str = "scale";
    fn kernels() -> &'static [&'static str] {
        &["scale"]
    }
    fn default_cfg() -> ScaleConfig {
        ScaleConfig::default()
    }
    fn set(cfg: &mut ScaleConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &ScaleConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("scale needs complex samples"));
        }
        let max = with_complex!(p, T, <T as BlockSample>::MAX_GAIN_DB);
        if cfg.gain_db > max {
            return Err(sdrk_blocks::Error::OutOfRange {
                name: "gain_db",
                min: -120.0,
                max,
                got: cfg.gain_db,
            });
        }
        Ok(Figures {
            rate_out: ScaleBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: ScaleBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
            cost: 1.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(complex_port(p)),
        })
    }
    fn build(
        cfg: &ScaleConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(ScaleBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ---------------------------------------------------------------- dc_block

pub(crate) struct DcBlockKind;

impl Kind for DcBlockKind {
    type Cfg = DcBlockConfig;

    const KIND: &'static str = "dc_block";
    fn kernels() -> &'static [&'static str] {
        &["dc_block", "dc_block_real"]
    }
    fn default_cfg() -> DcBlockConfig {
        DcBlockConfig::default()
    }
    fn set(cfg: &mut DcBlockConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &DcBlockConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let (rate_out, memory_bytes) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    DcBlockBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    DcBlockBlock::<T, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    DcBlockRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    DcBlockRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost: 3.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(input),
        })
    }
    fn build(
        cfg: &DcBlockConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(DcBlockBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(DcBlockRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// ----------------------------------------------------------------- squelch

pub(crate) struct SquelchKind;

impl Kind for SquelchKind {
    type Cfg = SquelchConfig;

    const KIND: &'static str = "squelch";
    fn kernels() -> &'static [&'static str] {
        &["squelch"]
    }
    fn default_cfg() -> SquelchConfig {
        SquelchConfig::default()
    }
    fn set(cfg: &mut SquelchConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SquelchConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("squelch needs complex samples"));
        }
        Ok(Figures {
            rate_out: SquelchBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: SquelchBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
            cost: 3.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(complex_port(p)),
        })
    }
    fn build(
        cfg: &SquelchConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(SquelchBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------- noise_blank

pub(crate) struct NoiseBlankKind;

impl Kind for NoiseBlankKind {
    type Cfg = NoiseBlankConfig;

    const KIND: &'static str = "noise_blank";
    fn kernels() -> &'static [&'static str] {
        &["noise_blank"]
    }
    fn default_cfg() -> NoiseBlankConfig {
        NoiseBlankConfig::default()
    }
    fn set(cfg: &mut NoiseBlankConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &NoiseBlankConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("noise_blank needs complex samples"));
        }
        let d = cfg.lookahead_samples(rate)?;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: NoiseBlankBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: NoiseBlankBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 8.0,
                taps: 0,
                delay: Delay::new(d as u64, 1).unwrap_or(Delay::ZERO),
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &NoiseBlankConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(NoiseBlankBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// --------------------------------------------------------------------- agc

pub(crate) struct AgcKind;

impl Kind for AgcKind {
    type Cfg = AgcConfig;

    const KIND: &'static str = "agc";
    fn kernels() -> &'static [&'static str] {
        &["agc"]
    }
    fn default_cfg() -> AgcConfig {
        AgcConfig::default()
    }
    fn set(cfg: &mut AgcConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &AgcConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("agc needs complex samples"));
        }
        Ok(Figures {
            rate_out: AgcBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: AgcBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
            cost: 6.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(complex_port(p)),
        })
    }
    fn build(
        cfg: &AgcConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(AgcBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ---------------------------------------------------------------- am_demod

pub(crate) struct AmDemodKind;

impl Kind for AmDemodKind {
    type Cfg = AmDemodConfig;

    const KIND: &'static str = "am_demod";
    fn kernels() -> &'static [&'static str] {
        &["mag", "dc_block_real", "resample_real"]
    }
    fn default_cfg() -> AmDemodConfig {
        AmDemodConfig::default()
    }
    fn set(cfg: &mut AmDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &AmDemodConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("am_demod needs complex samples"));
        }
        let taps = cfg.audio_taps(rate)?;
        let d = cfg.audio_decimation;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: AmDemodBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: AmDemodBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 4.0 + taps as f64 / d as f64,
                taps,
                delay: Delay::new(taps.saturating_sub(1) as u64, 2).unwrap_or(Delay::ZERO),
                min_input: d,
                output: stream(real_port(p)),
            })
        )
    }
    fn build(
        cfg: &AmDemodConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(AmDemodBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// --------------------------------------------------------------- ssb_demod

pub(crate) struct SsbDemodKind;

impl Kind for SsbDemodKind {
    type Cfg = SsbDemodConfig;

    const KIND: &'static str = "ssb_demod";
    fn kernels() -> &'static [&'static str] {
        &["rotate", "fir_decimate"]
    }
    fn default_cfg() -> SsbDemodConfig {
        SsbDemodConfig::default()
    }
    fn set(cfg: &mut SsbDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SsbDemodConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("ssb_demod needs complex samples"));
        }
        let taps = cfg.num_taps(rate)?;
        let d = cfg.audio_decimation;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: SsbDemodBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: SsbDemodBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                // Two oscillators and the complex filter, as ddc.
                cost: 8.0 + 4.0 * taps as f64 / d as f64,
                taps,
                delay: delay_half(taps),
                min_input: d,
                output: stream(real_port(p)),
            })
        )
    }
    fn build(
        cfg: &SsbDemodConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(SsbDemodBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------ biquad

pub(crate) struct BiquadKind;

impl Kind for BiquadKind {
    type Cfg = BiquadConfig;

    const KIND: &'static str = "biquad";
    fn kernels() -> &'static [&'static str] {
        &["biquad", "biquad_real"]
    }
    fn default_cfg() -> BiquadConfig {
        BiquadConfig::default()
    }
    fn set(cfg: &mut BiquadConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &BiquadConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        let sections = cfg.sections() as f64;
        let (rate_out, memory_bytes, cost) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    BiquadBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    BiquadBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                    // Two recursions (re and im) of 5 multiplications per section.
                    10.0 * sections
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    BiquadRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    BiquadRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?,
                    5.0 * sections
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(input),
        })
    }
    fn build(
        cfg: &BiquadConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(BiquadBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(BiquadRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// ----------------------------------------------------------- halfband_decimate

pub(crate) struct HalfbandDecimateKind;

impl Kind for HalfbandDecimateKind {
    type Cfg = HalfbandDecimateConfig;

    const KIND: &'static str = "halfband_decimate";
    fn kernels() -> &'static [&'static str] {
        &["halfband_decimate", "halfband_decimate_real"]
    }
    fn default_cfg() -> HalfbandDecimateConfig {
        HalfbandDecimateConfig::default()
    }
    fn set(cfg: &mut HalfbandDecimateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &HalfbandDecimateConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let taps = cfg.num_taps(rate)?;
        let (rate_out, memory_bytes) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    HalfbandDecimateBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    HalfbandDecimateBlock::<T, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    HalfbandDecimateRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    HalfbandDecimateRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            // The (N + 3) / 2 non-zero taps once per two input samples.
            cost: (taps + 3) as f64 / 4.0,
            taps,
            delay: delay_half(taps),
            min_input: 2,
            output: stream(input),
        })
    }
    fn build(
        cfg: &HalfbandDecimateConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(
                    HalfbandDecimateBlock::<T, _>::new(cfg, rate, st)?
                )))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(
                    HalfbandDecimateRealBlock::<R, _>::new(cfg, rate, st)?
                )))
            )
        }
    }
}

// ------------------------------------------------------------------ real_to_iq

pub(crate) struct RealToIqKind;

impl Kind for RealToIqKind {
    type Cfg = HalfbandDecimateConfig;

    const KIND: &'static str = "real_to_iq";
    fn kernels() -> &'static [&'static str] {
        &["real_to_complex"]
    }
    fn default_cfg() -> HalfbandDecimateConfig {
        HalfbandDecimateConfig::default()
    }
    fn set(cfg: &mut HalfbandDecimateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &HalfbandDecimateConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if is_complex(input) {
            return Err(mismatch("real_to_iq needs real samples"));
        }
        let taps = cfg.num_taps(rate)?;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: RealToIqBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: RealToIqBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: (taps + 3) as f64 / 4.0,
                taps,
                delay: delay_half(taps),
                min_input: 2,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &HalfbandDecimateConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(RealToIqBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// --------------------------------------------------------------------- fir

pub(crate) struct FirKind;

impl Kind for FirKind {
    type Cfg = FirConfig;

    const KIND: &'static str = "fir";
    fn kernels() -> &'static [&'static str] {
        &["fir"]
    }
    fn default_cfg() -> FirConfig {
        FirConfig::default()
    }
    fn set(cfg: &mut FirConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &FirConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("fir needs complex samples"));
        }
        let taps = cfg.num_taps(rate)?;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: FirBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: FirBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: taps as f64,
                taps,
                delay: delay_half(taps),
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &FirConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(FirBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// --------------------------------------------------------------------- ddc

pub(crate) struct DdcKind;

impl Kind for DdcKind {
    type Cfg = DdcConfig;

    const KIND: &'static str = "ddc";
    fn kernels() -> &'static [&'static str] {
        &["rotate", "fir_decimate", "ddc"]
    }
    fn default_cfg() -> DdcConfig {
        DdcConfig::default()
    }
    fn set(cfg: &mut DdcConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &DdcConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("ddc needs complex samples"));
        }
        let taps = cfg.num_taps(rate)?;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: DdcBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: DdcBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 4.0 + 4.0 * taps as f64 / cfg.decimation as f64,
                taps,
                delay: delay_half(taps),
                min_input: cfg.decimation,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &DdcConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(DdcBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// --------------------------------------------------------------------- duc

pub(crate) struct DucKind;

impl Kind for DucKind {
    type Cfg = DucConfig;

    const KIND: &'static str = "duc";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate", "rotate", "duc"]
    }
    fn default_cfg() -> DucConfig {
        DucConfig::default()
    }
    fn set(cfg: &mut DucConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &DucConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("duc needs complex samples"));
        }
        let taps = cfg.num_taps(rate)?;
        let l = cfg.interpolation as u64;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: DucBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: DucBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 4.0 * l as f64 + 4.0 * taps as f64,
                taps,
                delay: Delay::new(taps.saturating_sub(1) as u64, 2 * l).unwrap_or(Delay::ZERO),
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &DucConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(DucBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ---------------------------------------------------------------- fm_demod

pub(crate) struct FmDemodKind;

impl Kind for FmDemodKind {
    type Cfg = FmDemodConfig;

    const KIND: &'static str = "fm_demod";
    fn kernels() -> &'static [&'static str] {
        &["quad_demod", "deemphasis", "resample_real", "fm_demod"]
    }
    fn default_cfg() -> FmDemodConfig {
        FmDemodConfig::default()
    }
    fn set(cfg: &mut FmDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FmDemodConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("fm_demod needs complex samples"));
        }
        let taps = cfg.audio_taps(rate)?;
        let d = cfg.audio_decimation;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: FmDemodBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: FmDemodBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 10.0 + taps as f64 / d as f64,
                taps,
                delay: Delay::new(taps.max(1) as u64, 2).unwrap_or(Delay::ZERO),
                min_input: d,
                output: stream(real_port(p)),
            })
        )
    }
    fn build(
        cfg: &FmDemodConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(FmDemodBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ----------------------------------------------------------- preemph_limit

pub(crate) struct PreemphLimitKind;

impl Kind for PreemphLimitKind {
    type Cfg = PreemphLimitConfig;

    const KIND: &'static str = "preemph_limit";
    fn kernels() -> &'static [&'static str] {
        &["preemph_limit", "preemph_limit_stereo"]
    }
    fn default_cfg() -> PreemphLimitConfig {
        PreemphLimitConfig::default()
    }
    fn set(cfg: &mut PreemphLimitConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PreemphLimitConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        match input {
            // Stereo: two poles, the envelope of both channels and one gain for both.
            PortType::C32 => Ok(Figures {
                rate_out: PreemphLimitBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: PreemphLimitBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 12.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(input),
            }),
            PortType::F32 | PortType::Q15 => with_real!(
                p,
                T,
                Ok(Figures {
                    rate_out: PreemphLimitBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    memory_bytes: PreemphLimitBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                    // One pole (3 multiplications), the envelope and the gain.
                    cost: 6.0,
                    taps: 0,
                    delay: Delay::ZERO,
                    min_input: 1,
                    output: stream(input),
                })
            ),
            _ => Err(mismatch("preemph_limit needs f32, q15 or c32 samples")),
        }
    }
    fn build(
        cfg: &PreemphLimitConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if input == PortType::C32 {
            return Ok(Box::new(StreamNode::new(PreemphLimitBlock::<C32, _>::new(
                cfg, rate, st,
            )?)));
        }
        with_real!(
            p,
            T,
            Ok(Box::new(StreamNode::new(PreemphLimitBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ----------------------------------------------------------- fm_stereo_mod

pub(crate) struct FmStereoModKind;

impl Kind for FmStereoModKind {
    type Cfg = FmStereoModConfig;

    const KIND: &'static str = "fm_stereo_mod";
    fn kernels() -> &'static [&'static str] {
        &["stereo_encode"]
    }
    fn default_cfg() -> FmStereoModConfig {
        FmStereoModConfig::default()
    }
    fn set(cfg: &mut FmStereoModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FmStereoModConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("fm_stereo_mod needs c32 samples"));
        }
        Ok(Figures {
            rate_out: FmStereoModBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: FmStereoModBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Sum and difference, two interpolated table lookups and three products.
            cost: 10.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &FmStereoModConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(FmStereoModBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// --------------------------------------------------------------- quad_demod

pub(crate) struct QuadDemodKind;

impl Kind for QuadDemodKind {
    type Cfg = QuadDemodConfig;

    const KIND: &'static str = "quad_demod";
    fn kernels() -> &'static [&'static str] {
        &["quad_demod"]
    }
    fn default_cfg() -> QuadDemodConfig {
        QuadDemodConfig::default()
    }
    fn set(cfg: &mut QuadDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &QuadDemodConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("quad_demod needs complex samples"));
        }
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: QuadDemodBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: QuadDemodBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 12.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(real_port(p)),
            })
        )
    }
    fn build(
        cfg: &QuadDemodConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(QuadDemodBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// -------------------------------------------------------------- deemphasis

pub(crate) struct DeemphasisKind;

impl Kind for DeemphasisKind {
    type Cfg = DeemphasisConfig;

    const KIND: &'static str = "deemphasis";
    fn kernels() -> &'static [&'static str] {
        &["deemphasis", "biquad"]
    }
    fn default_cfg() -> DeemphasisConfig {
        DeemphasisConfig::default()
    }
    fn set(cfg: &mut DeemphasisConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &DeemphasisConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let (rate_out, memory_bytes, cost) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    DeemphasisBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    DeemphasisBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                    // Two recursions (left and right) of 5 multiplications.
                    10.0
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    DeemphasisRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    DeemphasisRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?,
                    3.0
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(input),
        })
    }
    fn build(
        cfg: &DeemphasisConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(DeemphasisBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(DeemphasisRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// -------------------------------------------------------------- auto_notch

pub(crate) struct AutoNotchKind;

impl Kind for AutoNotchKind {
    type Cfg = AutoNotchConfig;

    const KIND: &'static str = "auto_notch";
    fn kernels() -> &'static [&'static str] {
        &["auto_notch"]
    }
    fn default_cfg() -> AutoNotchConfig {
        AutoNotchConfig::default()
    }
    fn set(cfg: &mut AutoNotchConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &AutoNotchConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        // Only f32: the description rejects other input types with `type_mismatch`; a Q15
        // precision can never carry f32 samples.
        if input != PortType::F32 || p != Precision::F32 {
            return Err(mismatch("auto_notch needs f32 samples"));
        }
        Ok(Figures {
            rate_out: AutoNotchRealBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: AutoNotchRealBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            cost: 2.0 * cfg.taps as f64 + 4.0,
            taps: cfg.taps,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &AutoNotchConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(AutoNotchRealBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------------ rotate

pub(crate) struct RotateKind;

impl Kind for RotateKind {
    type Cfg = RotateConfig;

    const KIND: &'static str = "rotate";
    fn kernels() -> &'static [&'static str] {
        &["rotate"]
    }
    fn default_cfg() -> RotateConfig {
        RotateConfig::default()
    }
    fn set(cfg: &mut RotateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &RotateConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("rotate needs complex samples"));
        }
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: RotateBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: RotateBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 6.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &RotateConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(RotateBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ---------------------------------------------------------------- decimate

pub(crate) struct DecimateKind;

impl Kind for DecimateKind {
    type Cfg = DecimateConfig;

    const KIND: &'static str = "decimate";
    fn kernels() -> &'static [&'static str] {
        &["fir_decimate", "resample_real"]
    }
    fn default_cfg() -> DecimateConfig {
        DecimateConfig::default()
    }
    fn set(cfg: &mut DecimateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &DecimateConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let taps = cfg.num_taps(rate)?;
        let (rate_out, memory_bytes) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    DecimateBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    DecimateBlock::<T, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    DecimateRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    DecimateRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost: taps as f64 / cfg.factor as f64,
            taps,
            delay: delay_half(taps),
            min_input: cfg.factor,
            output: stream(input),
        })
    }
    fn build(
        cfg: &DecimateConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(DecimateBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(DecimateRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// -------------------------------------------------------------- interpolate

pub(crate) struct InterpolateKind;

impl Kind for InterpolateKind {
    type Cfg = InterpolateConfig;

    const KIND: &'static str = "interpolate";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate", "fir_interpolate_real"]
    }
    fn default_cfg() -> InterpolateConfig {
        InterpolateConfig::default()
    }
    fn set(cfg: &mut InterpolateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &InterpolateConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let taps = cfg.num_taps(rate)?;
        let (rate_out, memory_bytes) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    InterpolateBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    InterpolateBlock::<T, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    InterpolateRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    InterpolateRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost: taps as f64,
            taps,
            // The taps run at the output rate, which is `factor` times the input rate.
            delay: Delay::new(taps.saturating_sub(1) as u64, 2 * cfg.factor as u64)
                .unwrap_or(Delay::ZERO),
            min_input: 1,
            output: stream(input),
        })
    }
    fn build(
        cfg: &InterpolateConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(InterpolateBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(
                    InterpolateRealBlock::<R, _>::new(cfg, rate, st)?
                )))
            )
        }
    }
}

// --------------------------------------------------------------------- mag

pub(crate) struct MagKind;

impl Kind for MagKind {
    type Cfg = MagConfig;

    const KIND: &'static str = "mag";
    fn kernels() -> &'static [&'static str] {
        &["mag"]
    }
    fn default_cfg() -> MagConfig {
        MagConfig
    }
    fn set(cfg: &mut MagConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &MagConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("mag needs complex samples"));
        }
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: MagBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: MagBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 4.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(real_port(p)),
            })
        )
    }
    fn build(
        cfg: &MagConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(MagBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------- delay

pub(crate) struct DelayKind;

impl Kind for DelayKind {
    type Cfg = DelayConfig;

    const KIND: &'static str = "delay";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> DelayConfig {
        DelayConfig::default()
    }
    fn set(cfg: &mut DelayConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &DelayConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        let (rate_out, memory_bytes) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    DelayBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    DelayBlock::<T, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    DelayRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    DelayRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost: 1.0,
            taps: 0,
            delay: Delay::new(cfg.samples as u64, 1).unwrap_or(Delay::ZERO),
            min_input: 1,
            output: stream(input),
        })
    }
    fn build(
        cfg: &DelayConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(DelayBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(DelayRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// ------------------------------------------------------------- fm_stereo_demod

pub(crate) struct FmStereoDemodKind;

impl Kind for FmStereoDemodKind {
    type Cfg = FmStereoDemodConfig;

    const KIND: &'static str = "fm_stereo_demod";
    fn kernels() -> &'static [&'static str] {
        &[
            "quad_demod",
            "biquad_real",
            "stereo_pll",
            "fir_decimate",
            "stereo_matrix",
            "biquad",
        ]
    }
    fn default_cfg() -> FmStereoDemodConfig {
        FmStereoDemodConfig::default()
    }
    fn set(cfg: &mut FmStereoDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FmStereoDemodConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("fm_stereo_demod needs complex samples"));
        }
        let taps = cfg.audio_taps(rate)?;
        let d = cfg.audio_decimation;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: FmStereoDemodBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: FmStereoDemodBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 25.0 + (2 * taps + 12) as f64 / d as f64,
                taps,
                delay: Delay::new(taps.max(1) as u64, 2).unwrap_or(Delay::ZERO),
                min_input: d,
                output: stream(complex_port(p)),
            })
        )
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &FmStereoDemodConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(FmStereoDemodBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------ fm_mod

pub(crate) struct FmModKind;

impl Kind for FmModKind {
    type Cfg = FmModConfig;

    const KIND: &'static str = "fm_mod";
    fn kernels() -> &'static [&'static str] {
        &["fm_mod"]
    }
    fn default_cfg() -> FmModConfig {
        FmModConfig::default()
    }
    fn set(cfg: &mut FmModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &FmModConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if is_complex(input) {
            return Err(mismatch("fm_mod needs real samples"));
        }
        Ok(Figures {
            rate_out: FmModBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: FmModBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
            cost: 6.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(complex_port(p)),
        })
    }
    fn build(
        cfg: &FmModConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(FmModBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------ am_mod

pub(crate) struct AmModKind;

impl Kind for AmModKind {
    type Cfg = AmModConfig;

    const KIND: &'static str = "am_mod";
    fn kernels() -> &'static [&'static str] {
        &["am_mod"]
    }
    fn default_cfg() -> AmModConfig {
        AmModConfig::default()
    }
    fn set(cfg: &mut AmModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &AmModConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if is_complex(input) {
            return Err(mismatch("am_mod needs real samples"));
        }
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: AmModBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: AmModBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost: 2.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &AmModConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(AmModBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ----------------------------------------------------------------- ssb_mod

pub(crate) struct SsbModKind;

impl Kind for SsbModKind {
    type Cfg = SsbModConfig;

    const KIND: &'static str = "ssb_mod";
    fn kernels() -> &'static [&'static str] {
        &["interleave", "rotate", "fir"]
    }
    fn default_cfg() -> SsbModConfig {
        SsbModConfig::default()
    }
    fn set(cfg: &mut SsbModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &SsbModConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if is_complex(input) {
            return Err(mismatch("ssb_mod needs real samples"));
        }
        let taps = cfg.num_taps(rate)?;
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: SsbModBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: SsbModBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                // Two oscillators and the complex filter at the audio rate.
                cost: 8.0 + 4.0 * taps as f64,
                taps,
                delay: delay_half(taps),
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &SsbModConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(SsbModBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// -------------------------------------------------------------------- resample

pub(crate) struct ResampleKind;

/// Taps, group delay and smallest input of the `resample` block for a configuration, from the same
/// design rules as the block (`ResampleConfig::validate` has already accepted it).
fn resample_figures(
    cfg: &ResampleConfig,
    rate: Rate,
    rate_out: Rate,
) -> BlockResult<(usize, Delay, usize, f64)> {
    let fin = rate.as_f64();
    let fout = rate_out.as_f64();
    let low = fin.min(fout);
    let spec = DesignSpec {
        cutoff_hz: cfg.cutoff_hz.unwrap_or(0.45 * low),
        transition_hz: cfg.transition_hz.unwrap_or(0.1 * low),
        attenuation_db: cfg.attenuation_db,
    };
    let ratio = Ratio::new(
        rate_out.num().saturating_mul(rate.den()),
        rate.num().saturating_mul(rate_out.den()),
    )?;
    if cfg.tunable {
        let phases = RESAMPLE_TUNED_PHASES as f64;
        let (n_hi, _beta) = kaiserord(spec.attenuation_db, spec.transition_hz, phases * fin)?;
        let k = n_hi.div_ceil(RESAMPLE_TUNED_PHASES);
        let delay = Delay::new(
            (RESAMPLE_TUNED_PHASES * k).saturating_sub(1) as u64,
            2 * RESAMPLE_TUNED_PHASES as u64,
        )
        .unwrap_or(Delay::ZERO);
        // The step is the input per output sample, corrected by up to 1000 ppm.
        let step = fin / fout * 1.002;
        let min_input = step as usize + 4;
        let cost = k as f64 * ratio.num() as f64 / ratio.den() as f64 + 4.0;
        Ok((RESAMPLE_TUNED_PHASES * k, delay, min_input, cost))
    } else {
        let (l, m) = (ratio.num(), ratio.den());
        let taps = spec.num_taps(l as f64 * fin, cfg.max_taps)?;
        let delay = Delay::new(taps.saturating_sub(1) as u64, 2 * l).unwrap_or(Delay::ZERO);
        let cost = taps as f64 / m as f64;
        Ok((taps, delay, m as usize, cost))
    }
}

impl Kind for ResampleKind {
    type Cfg = ResampleConfig;

    const KIND: &'static str = "resample";
    fn kernels() -> &'static [&'static str] {
        &["resample", "resample_real", "dot", "dot_real"]
    }
    fn default_cfg() -> ResampleConfig {
        ResampleConfig::default()
    }
    fn set(cfg: &mut ResampleConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &ResampleConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let complex = is_complex(input);
        let (rate_out, memory_bytes) = if complex {
            with_complex!(
                p,
                T,
                (
                    ResampleBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    ResampleBlock::<T, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    ResampleRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    ResampleRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?
                )
            )
        };
        let (taps, delay, min_input, cost) = resample_figures(cfg, rate, rate_out)?;
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost,
            taps,
            delay,
            min_input,
            output: stream(input),
        })
    }
    fn build(
        cfg: &ResampleConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        match (is_complex(input), p) {
            (true, Precision::F32) => resample_c32(cfg, rate, st),
            (true, Precision::Q15) => resample_cq15(cfg, rate, st),
            (false, Precision::F32) => resample_f32(cfg, rate, st),
            (false, Precision::Q15) => resample_q15(cfg, rate, st),
        }
    }
}

// One function per sample type: the four blocks differ in size, and a single function that
// builds all of them would need the stack of all four at once.

macro_rules! resample_builder {
    ($name:ident, $block:ident, $t:ty) => {
        fn $name(
            cfg: &ResampleConfig,
            rate: Rate,
            st: &mut VecStorage,
        ) -> BlockResult<Box<dyn Node>> {
            Ok(Box::new(StreamNode::new($block::<$t, _>::new(
                cfg, rate, st,
            )?)))
        }
    };
}

resample_builder!(resample_c32, ResampleBlock, C32);
resample_builder!(resample_cq15, ResampleBlock, CQ15);
resample_builder!(resample_f32, ResampleRealBlock, f32);
resample_builder!(resample_q15, ResampleRealBlock, Q15);

// ---------------------------------------------------------------- spectrum

pub(crate) struct SpectrumKind;

impl Kind for SpectrumKind {
    type Cfg = SpectrumConfig;

    const KIND: &'static str = "spectrum";
    fn kernels() -> &'static [&'static str] {
        &["window", "fft", "power_db"]
    }
    fn default_cfg() -> SpectrumConfig {
        SpectrumConfig::default()
    }
    fn set(cfg: &mut SpectrumConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SpectrumConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("spectrum needs complex samples"));
        }
        let n = cfg.fft_size as f64;
        Ok(Figures {
            rate_out: SpectrumBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: with_complex!(
                p,
                T,
                SpectrumBlock::<T, VecStorage>::storage_bytes(cfg, rate)?
            ),
            cost: (2.5 * n * n.log2() + 3.0 * n) / cfg.interval() as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: PortKind::Frames { len: cfg.fft_size },
        })
    }
    fn build(
        cfg: &SpectrumConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(FrameNode::new(SpectrumBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

/// Whether `input` is a frame port (the input of the kinds that read spectrum frames).
fn is_frame(t: PortType) -> bool {
    matches!(t, PortType::Frame { .. })
}

/// Figures of a kind that turns a frame into a frame of `len` values: the rate of the samples
/// the frames came from, one frame per frame, no delay. The cost is about one operation per
/// value of a frame, counted per input sample as for frames one frame length apart.
fn frame_figures(rate: Rate, memory_bytes: usize, len: usize) -> Figures {
    Figures {
        rate_out: rate,
        memory_bytes,
        cost: 1.0,
        taps: 0,
        delay: Delay::ZERO,
        min_input: 1,
        output: PortKind::Frames { len },
    }
}

// ---------------------------------------------------------------- spectrum_reduce

pub(crate) struct SpectrumReduceKind;

impl Kind for SpectrumReduceKind {
    type Cfg = SpectrumReduceConfig;

    const KIND: &'static str = "spectrum_reduce";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SpectrumReduceConfig {
        SpectrumReduceConfig::default()
    }
    fn set(cfg: &mut SpectrumReduceConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SpectrumReduceConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !is_frame(input) {
            return Err(mismatch("spectrum_reduce needs frames"));
        }
        Ok(Figures {
            rate_out: SpectrumReduceBlock::<VecStorage>::rate_out(cfg, rate)?,
            ..frame_figures(
                rate,
                SpectrumReduceBlock::<VecStorage>::storage_bytes(cfg, rate)?,
                cfg.bins,
            )
        })
    }
    fn build(
        cfg: &SpectrumReduceConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(FrameInNode::new(SpectrumReduceBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- spectrum_hold

pub(crate) struct SpectrumHoldKind;

impl Kind for SpectrumHoldKind {
    type Cfg = SpectrumHoldConfig;

    const KIND: &'static str = "spectrum_hold";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SpectrumHoldConfig {
        SpectrumHoldConfig::default()
    }
    fn set(cfg: &mut SpectrumHoldConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SpectrumHoldConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !is_frame(input) {
            return Err(mismatch("spectrum_hold needs frames"));
        }
        Ok(Figures {
            rate_out: SpectrumHoldBlock::<VecStorage>::rate_out(cfg, rate)?,
            ..frame_figures(
                rate,
                SpectrumHoldBlock::<VecStorage>::storage_bytes(cfg, rate)?,
                cfg.fft_size,
            )
        })
    }
    fn build(
        cfg: &SpectrumHoldConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(FrameInNode::new(SpectrumHoldBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- spectrum_smooth

pub(crate) struct SpectrumSmoothKind;

impl Kind for SpectrumSmoothKind {
    type Cfg = SpectrumSmoothConfig;

    const KIND: &'static str = "spectrum_smooth";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SpectrumSmoothConfig {
        SpectrumSmoothConfig::default()
    }
    fn set(cfg: &mut SpectrumSmoothConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SpectrumSmoothConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !is_frame(input) {
            return Err(mismatch("spectrum_smooth needs frames"));
        }
        Ok(Figures {
            rate_out: SpectrumSmoothBlock::<VecStorage>::rate_out(cfg, rate)?,
            ..frame_figures(
                rate,
                SpectrumSmoothBlock::<VecStorage>::storage_bytes(cfg, rate)?,
                cfg.fft_size,
            )
        })
    }
    fn build(
        cfg: &SpectrumSmoothConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(FrameInNode::new(SpectrumSmoothBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- noise_floor

pub(crate) struct NoiseFloorKind;

impl Kind for NoiseFloorKind {
    type Cfg = NoiseFloorConfig;

    const KIND: &'static str = "noise_floor";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> NoiseFloorConfig {
        NoiseFloorConfig::default()
    }
    fn set(cfg: &mut NoiseFloorConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &NoiseFloorConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !is_frame(input) {
            return Err(mismatch("noise_floor needs frames"));
        }
        Ok(Figures {
            rate_out: NoiseFloorBlock::<VecStorage>::rate_out(cfg, rate)?,
            // Relative to `rotate` (6), from the simulated cycles per bin of
            // `noise_floor_block` on the reference models: about 28 times `rotate` at `avx2`
            // (18.6 against 0.66 on `znver3`), per bin, one bin per input sample when a frame
            // follows every `fft_size` samples.
            cost: 170.0,
            ..frame_figures(
                rate,
                NoiseFloorBlock::<VecStorage>::storage_bytes(cfg, rate)?,
                cfg.fft_size,
            )
        })
    }
    fn build(
        cfg: &NoiseFloorConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(FrameInNode::new(NoiseFloorBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- emission_detect

pub(crate) struct EmissionDetectKind;

impl Kind for EmissionDetectKind {
    type Cfg = EmissionDetectConfig;

    const KIND: &'static str = "emission_detect";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> EmissionDetectConfig {
        EmissionDetectConfig::default()
    }
    fn set(cfg: &mut EmissionDetectConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &EmissionDetectConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !is_frame(input) {
            return Err(mismatch("emission_detect needs frames"));
        }
        // The packet stream gets the nominal rate of a frame per fft_size samples, each with
        // its summary and at most max_emissions records.
        let per_frame = Ratio::new(1 + cfg.max_emissions as u64, cfg.floor.fft_size as u64)?;
        Ok(Figures {
            rate_out: rate.scale(per_frame)?,
            memory_bytes: EmissionDetectBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Relative to `rotate` (6), from the simulated cycles per bin of
            // `emission_detect_block` on the reference models: about 110 times `rotate` at
            // `avx2` (72.8 against 0.66 on `znver3`), per bin as for `noise_floor`.
            cost: 660.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &EmissionDetectConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(EmissionDetectBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- burst_detect

pub(crate) struct BurstDetectKind;

impl Kind for BurstDetectKind {
    type Cfg = BurstDetectConfig;

    const KIND: &'static str = "burst_detect";
    fn kernels() -> &'static [&'static str] {
        &["mag_sq", "moving_sum", "differential_detect"]
    }
    fn default_cfg() -> BurstDetectConfig {
        BurstDetectConfig::default()
    }
    fn set(cfg: &mut BurstDetectConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &BurstDetectConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        // `cq15` is refused: the Q15 power of `mag_sq` ends near -45 dBFS, too high for a
        // noise floor.
        if input != PortType::C32 {
            return Err(mismatch("burst_detect needs c32 samples"));
        }
        Ok(Figures {
            rate_out: BurstDetectBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: BurstDetectBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Relative to `rotate` (6): `mag_sq`, `moving_sum` and a scalar detector step per
            // input sample, `differential_detect` in the busy chunks.
            cost: 60.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &BurstDetectConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(BurstDetectBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- signal_stats

pub(crate) struct SignalStatsKind;

impl Kind for SignalStatsKind {
    type Cfg = SignalStatsConfig;

    const KIND: &'static str = "signal_stats";
    fn kernels() -> &'static [&'static str] {
        &["iq_moments", "dot"]
    }
    fn default_cfg() -> SignalStatsConfig {
        SignalStatsConfig::default()
    }
    fn set(cfg: &mut SignalStatsConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SignalStatsConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("signal_stats needs complex samples"));
        }
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: SignalStatsBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: SignalStatsBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                // Relative to `rotate` (6): `iq_moments` per input sample (about 15 operations)
                // and the autocorrelation of the envelope once per interval.
                cost: 8.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(PortType::Packets),
            })
        )
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &SignalStatsConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(PacketOutNode::new(SignalStatsBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ----------------------------------------------------------------- interval_stats

pub(crate) struct IntervalStatsKind;

impl Kind for IntervalStatsKind {
    type Cfg = IntervalStatsConfig;

    const KIND: &'static str = "interval_stats";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> IntervalStatsConfig {
        IntervalStatsConfig::default()
    }
    fn set(cfg: &mut IntervalStatsConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &IntervalStatsConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch(
                "interval_stats needs the pulse trains of burst_detect or band_pulse_detect",
            ));
        }
        Ok(Figures {
            // The packet stream gets the nominal rate `rate * 17` (a summary and 16 classes per
            // train at most, an upper bound).
            rate_out: IntervalStatsBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: IntervalStatsBlock::<VecStorage>::storage_bytes(cfg)?,
            // Per pulse train: two sorts and scans of its widths; the estimate counts every
            // nominal packet.
            cost: 50.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &IntervalStatsConfig,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(IntervalStatsBlock::new(
            cfg, st,
        )?)))
    }
}

// ---------------------------------------------------------------------- histogram

pub(crate) struct HistogramKind;

impl Kind for HistogramKind {
    type Cfg = HistogramConfig;

    const KIND: &'static str = "histogram";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> HistogramConfig {
        HistogramConfig::default()
    }
    fn set(cfg: &mut HistogramConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &HistogramConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !matches!(input, PortType::F32 | PortType::Q15) {
            return Err(mismatch("histogram needs real samples"));
        }
        with_real!(
            p,
            T,
            Ok(Figures {
                rate_out: HistogramRealBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: HistogramRealBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                // Relative to `rotate` (6): the bin index and one increment per sample, the
                // mode search once per window.
                cost: 2.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(PortType::Packets),
            })
        )
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &HistogramConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_real!(
            p,
            T,
            Ok(Box::new(PacketOutNode::new(
                HistogramRealBlock::<T, _>::new(cfg, rate, st)?
            )))
        )
    }
}

// ------------------------------------------------------------------ to_complex

pub(crate) struct ToComplexKind;

/// Parameter-less kinds: every `set` is an unknown parameter.
fn no_params(name: &str) -> BlockResult<()> {
    let _ = name;
    Err(sdrk_blocks::Error::UnknownParameter)
}

/// Figures of a stateless block with ratio 1 and delay 0.
fn unit_figures(rate: Rate, cost: f64, output: PortKind) -> Figures {
    Figures {
        rate_out: rate,
        memory_bytes: 0,
        cost,
        taps: 0,
        delay: Delay::ZERO,
        min_input: 1,
        output,
    }
}

impl Kind for ToComplexKind {
    type Cfg = ();

    const KIND: &'static str = "to_complex";
    fn kernels() -> &'static [&'static str] {
        &["interleave"]
    }
    fn default_cfg() {}
    fn set(_cfg: &mut (), name: &str, _value: ParamValue) -> BlockResult<()> {
        no_params(name)
    }
    fn plan(_cfg: &(), input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if is_complex(input) {
            return Err(mismatch("to_complex needs real samples"));
        }
        with_complex!(
            p,
            T,
            Ok(unit_figures(
                ToComplexBlock::<T, VecStorage>::rate_out(rate)?,
                1.0,
                stream(complex_port(p)),
            ))
        )
    }
    fn build(
        _cfg: &(),
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(ToComplexBlock::<T, _>::new(
                rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------ real_part

pub(crate) struct RealPartKind;

impl Kind for RealPartKind {
    type Cfg = ();

    const KIND: &'static str = "real_part";
    fn kernels() -> &'static [&'static str] {
        &["deinterleave"]
    }
    fn default_cfg() {}
    fn set(_cfg: &mut (), name: &str, _value: ParamValue) -> BlockResult<()> {
        no_params(name)
    }
    fn plan(_cfg: &(), input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("real_part needs complex samples"));
        }
        with_complex!(
            p,
            T,
            Ok(unit_figures(
                RealPartBlock::<T, VecStorage>::rate_out(rate)?,
                1.0,
                stream(real_port(p)),
            ))
        )
    }
    fn build(
        _cfg: &(),
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(RealPartBlock::<T, _>::new(
                rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------ imag_part

pub(crate) struct ImagPartKind;

impl Kind for ImagPartKind {
    type Cfg = ();

    const KIND: &'static str = "imag_part";
    fn kernels() -> &'static [&'static str] {
        &["deinterleave"]
    }
    fn default_cfg() {}
    fn set(_cfg: &mut (), name: &str, _value: ParamValue) -> BlockResult<()> {
        no_params(name)
    }
    fn plan(_cfg: &(), input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("imag_part needs complex samples"));
        }
        with_complex!(
            p,
            T,
            Ok(unit_figures(
                ImagPartBlock::<T, VecStorage>::rate_out(rate)?,
                1.0,
                stream(real_port(p)),
            ))
        )
    }
    fn build(
        _cfg: &(),
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(ImagPartBlock::<T, _>::new(
                rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------- stereo_matrix

pub(crate) struct StereoMatrixKind;

impl Kind for StereoMatrixKind {
    type Cfg = ();

    const KIND: &'static str = "stereo_matrix";
    fn kernels() -> &'static [&'static str] {
        &["stereo_matrix"]
    }
    fn default_cfg() {}
    fn set(_cfg: &mut (), name: &str, _value: ParamValue) -> BlockResult<()> {
        no_params(name)
    }
    fn plan(_cfg: &(), input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("stereo_matrix needs complex samples"));
        }
        with_complex!(
            p,
            T,
            Ok(unit_figures(
                StereoMatrixBlock::<T, VecStorage>::rate_out(rate)?,
                2.0,
                stream(complex_port(p)),
            ))
        )
    }
    fn build(
        _cfg: &(),
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(StreamNode::new(StereoMatrixBlock::<T, _>::new(
                rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------------ nco

pub(crate) struct NcoKind;

impl Kind for NcoKind {
    type Cfg = NcoConfig;

    const KIND: &'static str = "nco";
    fn kernels() -> &'static [&'static str] {
        &["oscillate"]
    }
    fn default_cfg() -> NcoConfig {
        NcoConfig::default()
    }
    fn set(cfg: &mut NcoConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &NcoConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        let (rate_out, memory_bytes) = with_complex!(
            p,
            T,
            if is_complex(input) {
                (
                    NcoBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    NcoBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                )
            } else {
                (
                    NcoRealBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    NcoRealBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                )
            }
        );
        Ok(Figures {
            rate_out,
            memory_bytes,
            // The table lookups, the interpolation and the phase step.
            cost: 6.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(complex_port(p)),
        })
    }
    fn build(
        cfg: &NcoConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            if is_complex(input) {
                Ok(Box::new(StreamNode::new(NcoBlock::<T, _>::new(
                    cfg, rate, st,
                )?)))
            } else {
                Ok(Box::new(StreamNode::new(NcoRealBlock::<T, _>::new(
                    cfg, rate, st,
                )?)))
            }
        )
    }
}

// ---------------------------------------------------------------------- noise

pub(crate) struct NoiseKind;

impl Kind for NoiseKind {
    type Cfg = NoiseConfig;

    const KIND: &'static str = "noise";
    fn kernels() -> &'static [&'static str] {
        &["gauss_noise"]
    }
    fn default_cfg() -> NoiseConfig {
        NoiseConfig::default()
    }
    fn set(cfg: &mut NoiseConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &NoiseConfig, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        // Measured against `nco` (cost 6, the kernel `oscillate`): the `C32` noise of the block
        // takes 1.5 to 6.8 times the simulated cycles of `oscillate` `C32` per sample on the
        // SIMD levels and both core models (median 4.1; the scalars 2.1 to 13, median 4.5).
        // So 4 times `nco`: 24 for a complex sample, 12 per real one (one draw each).
        let (rate_out, memory_bytes, cost) = if is_complex(input) {
            with_complex!(
                p,
                T,
                (
                    NoiseBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                    NoiseBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                    24.0
                )
            )
        } else {
            with_real!(
                p,
                R,
                (
                    NoiseRealBlock::<R, VecStorage>::rate_out(cfg, rate)?,
                    NoiseRealBlock::<R, VecStorage>::storage_bytes(cfg, rate)?,
                    12.0
                )
            )
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(input),
        })
    }
    fn build(
        cfg: &NoiseConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(StreamNode::new(NoiseBlock::<T, _>::new(
                    cfg, rate, st
                )?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(StreamNode::new(NoiseRealBlock::<R, _>::new(
                    cfg, rate, st
                )?)))
            )
        }
    }
}

// ------------------------------------------------------------------- scramble

pub(crate) struct ScrambleKind;

impl Kind for ScrambleKind {
    type Cfg = ScrambleConfig;

    const KIND: &'static str = "scramble";
    fn kernels() -> &'static [&'static str] {
        &["scramble"]
    }
    fn default_cfg() -> ScrambleConfig {
        ScrambleConfig::default()
    }
    fn set(cfg: &mut ScrambleConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &ScrambleConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if !is_complex(input) {
            return Err(mismatch("scramble needs complex samples"));
        }
        // Relative to `rotate` (6), from the simulated cycles per sample on
        // the reference models of the levels with a core model: the kernel costs about 7 at
        // `bits` 1 and 2 (the quadrant map) and 10 at `bits` 3 to 8 (one table phasor and one
        // product), the word-parallel PRBS indices about 1.25 per key bit (`scramble_block` at
        // `bits` 8: 17 to 31, 20 on average).
        let kernel = if cfg.bits <= 2 { 7.0 } else { 10.0 };
        let cost = kernel + 1.25 * f64::from(cfg.bits);
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: ScrambleBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: ScrambleBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                cost,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &ScrambleConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(p, T, scramble_node::<T>(cfg, rate, st))
    }
}

/// The node of `scramble` for the sample type `T` (one function per type keeps the frame of
/// `build` below the stack limit since the block holds the word-parallel index state).
#[inline(never)]
fn scramble_node<T>(
    cfg: &ScrambleConfig,
    rate: Rate,
    st: &mut VecStorage,
) -> BlockResult<Box<dyn Node>>
where
    ScrambleBlock<T, VecStorage>: Block + 'static,
    T: BlockSample,
    StreamNode<ScrambleBlock<T, VecStorage>>: Node,
{
    Ok(Box::new(StreamNode::new(ScrambleBlock::<T, _>::new(
        cfg, rate, st,
    )?)))
}

// ------------------------------------------------------------------ correlate

pub(crate) struct CorrelateKind;

impl Kind for CorrelateKind {
    type Cfg = CorrelateConfig;

    const KIND: &'static str = "correlate";
    fn kernels() -> &'static [&'static str] {
        &["xcorr_fft"]
    }
    fn default_cfg() -> CorrelateConfig {
        CorrelateConfig::default()
    }
    fn set(cfg: &mut CorrelateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &CorrelateConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("correlate needs c32 samples"));
        }
        let bytes = CorrelateBlock::<VecStorage>::storage_bytes(cfg, rate)?;
        let (l, n) = (cfg.reference_len()?, cfg.resolved_fft_size()?);
        let b = n - l + 1;
        let nf = n as f64;
        Ok(Figures {
            rate_out: CorrelateBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: bytes,
            // two N-point FFTs of 2.5 N log2(N) each (as `spectrum` counts one) and the
            // spectral product of 4 N per B = N - L + 1 outputs, per input sample.
            cost: (5.0 * nf * nf.log2() + 4.0 * nf) / b as f64,
            // The filter runs in the frequency domain: its cost is `cost`, its memory
            // `memory_bytes`; it reports no time-domain taps for `max_taps_per_node`.
            taps: 0,
            delay: Delay::new(l as u64 - 1, 1).unwrap_or(Delay::ZERO),
            min_input: b,
            output: stream(PortType::C32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        // The FFT size is too small for the reference: name the required size (the `min` of
        // the error), an `invalid_value` of `fft_size`.
        if let sdrk_blocks::Error::OutOfRange {
            name: "fft_size",
            min,
            max,
            got,
        } = *e
        {
            d.code = DiagCode::InvalidValue;
            d.message = if min > max {
                format!(
                    "the reference of the code needs fft_size {min} or more (a power of two of \
                     at least twice its length), more than the largest {max}: choose a shorter \
                     code or fewer samples_per_chip"
                )
            } else {
                format!(
                    "the reference of the code needs fft_size {min} or more (a power of two of \
                     at least twice its length), got {got}"
                )
            };
        }
    }
    fn build(
        cfg: &CorrelateConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(CorrelateBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------------------ add

pub(crate) struct AddKind;

impl Kind for AddKind {
    type Cfg = ();

    const KIND: &'static str = "add";
    fn kernels() -> &'static [&'static str] {
        &["add", "add_real"]
    }
    fn default_cfg() {}
    fn set(_cfg: &mut (), name: &str, _value: ParamValue) -> BlockResult<()> {
        no_params(name)
    }
    fn plan(_cfg: &(), input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        let rate_out = if is_complex(input) {
            with_complex!(p, T, AddBlock::<T, VecStorage>::rate_out(rate)?)
        } else {
            with_real!(p, R, AddRealBlock::<R, VecStorage>::rate_out(rate)?)
        };
        Ok(unit_figures(rate_out, 1.0, stream(input)))
    }
    fn build(
        _cfg: &(),
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(PairNode::new(AddBlock::<T, _>::new(rate, st)?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(PairNode::new(AddRealBlock::<R, _>::new(
                    rate, st
                )?)))
            )
        }
    }
}

// ------------------------------------------------------------------------ mul

pub(crate) struct MulKind;

impl Kind for MulKind {
    type Cfg = ();

    const KIND: &'static str = "mul";
    fn kernels() -> &'static [&'static str] {
        &["mul", "mul_real"]
    }
    fn default_cfg() {}
    fn set(_cfg: &mut (), name: &str, _value: ParamValue) -> BlockResult<()> {
        no_params(name)
    }
    fn plan(_cfg: &(), input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        let (rate_out, cost) = if is_complex(input) {
            (
                with_complex!(p, T, MulBlock::<T, VecStorage>::rate_out(rate)?),
                4.0,
            )
        } else {
            (
                with_real!(p, R, MulRealBlock::<R, VecStorage>::rate_out(rate)?),
                1.0,
            )
        };
        Ok(unit_figures(rate_out, cost, stream(input)))
    }
    fn build(
        _cfg: &(),
        input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if is_complex(input) {
            with_complex!(
                p,
                T,
                Ok(Box::new(PairNode::new(MulBlock::<T, _>::new(rate, st)?)))
            )
        } else {
            with_real!(
                p,
                R,
                Ok(Box::new(PairNode::new(MulRealBlock::<R, _>::new(
                    rate, st
                )?)))
            )
        }
    }
}

// ---------------------------------------------------------------- make_complex

pub(crate) struct MakeComplexKind;

impl Kind for MakeComplexKind {
    type Cfg = ();

    const KIND: &'static str = "make_complex";
    fn kernels() -> &'static [&'static str] {
        &["interleave"]
    }
    fn default_cfg() {}
    fn set(_cfg: &mut (), name: &str, _value: ParamValue) -> BlockResult<()> {
        no_params(name)
    }
    fn plan(_cfg: &(), input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if is_complex(input) {
            return Err(mismatch("make_complex needs real samples"));
        }
        with_complex!(
            p,
            T,
            Ok(unit_figures(
                MakeComplexBlock::<T, VecStorage>::rate_out(rate)?,
                1.0,
                stream(complex_port(p)),
            ))
        )
    }
    fn build(
        _cfg: &(),
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(PairNode::new(MakeComplexBlock::<T, _>::new(
                rate, st
            )?)))
        )
    }
}

// ------------------------------------------------------------------ stereo_pll

pub(crate) struct StereoPllKind;

impl Kind for StereoPllKind {
    type Cfg = StereoPllConfig;

    const KIND: &'static str = "stereo_pll";
    fn kernels() -> &'static [&'static str] {
        &["stereo_pll"]
    }
    fn default_cfg() -> StereoPllConfig {
        StereoPllConfig::default()
    }
    fn set(cfg: &mut StereoPllConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &StereoPllConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if is_complex(input) {
            return Err(mismatch("stereo_pll needs real samples"));
        }
        with_complex!(
            p,
            T,
            Ok(Figures {
                rate_out: StereoPllBlock::<T, VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: StereoPllBlock::<T, VecStorage>::storage_bytes(cfg, rate)?,
                // The loop filter, the oscillator and the multiplication per sample.
                cost: 12.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(complex_port(p)),
            })
        )
    }
    fn build(
        cfg: &StereoPllConfig,
        _input: PortType,
        rate: Rate,
        p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        with_complex!(
            p,
            T,
            Ok(Box::new(PairNode::new(StereoPllBlock::<T, _>::new(
                cfg, rate, st
            )?)))
        )
    }
}

// ---------------------------------------------------------------- frame_encode

pub(crate) struct FrameEncodeKind;

impl Kind for FrameEncodeKind {
    type Cfg = FrameEncodeConfig;

    const KIND: &'static str = "frame_encode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> FrameEncodeConfig {
        FrameEncodeConfig::default()
    }
    fn set(cfg: &mut FrameEncodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FrameEncodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch("frame_encode needs packets"));
        }
        // `rate` is the `rate_hz` of the packet input: the rate of the encoded stream.
        Ok(Figures {
            rate_out: FrameEncodeBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: FrameEncodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // A table lookup per output sample.
            cost: 1.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &FrameEncodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketInNode::new(FrameEncodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- frame_decode

pub(crate) struct FrameDecodeKind;

impl Kind for FrameDecodeKind {
    type Cfg = FrameDecodeConfig;

    const KIND: &'static str = "frame_decode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> FrameDecodeConfig {
        FrameDecodeConfig::default()
    }
    fn set(cfg: &mut FrameDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FrameDecodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("frame_decode needs real f32 soft bits"));
        }
        // The packet stream gets the nominal rate `rate * max_per_input`, which sizes its
        // buffer: `ceil(max_chunk * max_per_input) + 4` packets.
        let block = FrameDecodeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: FrameDecodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // A shift, a compare and a population count per input sample; the rotations
            // `four` test four shift registers after the inverse rotations of every symbol
            // (B-frame_decode-4).
            cost: if cfg.rotations == FrameRotations::Four {
                4.0
            } else {
                1.0
            },
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &FrameDecodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(FrameDecodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- symbol_sync

pub(crate) struct SymbolSyncKind;

impl Kind for SymbolSyncKind {
    type Cfg = SymbolSyncConfig;

    const KIND: &'static str = "symbol_sync";
    fn kernels() -> &'static [&'static str] {
        &["symbol_sync"]
    }
    fn default_cfg() -> SymbolSyncConfig {
        SymbolSyncConfig::default()
    }
    fn set(cfg: &mut SymbolSyncConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SymbolSyncConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        // `symbol_rate_hz` below 2 samples per symbol is `OutOfRange` of the block, which the
        // factory reports as `rate_unsupported`.
        let (timing, min_input) = match input {
            PortType::C32 => {
                let b = SymbolSyncBlock::<C32, VecStorage>::new(cfg, rate, &mut VecStorage)?;
                (b.timing(), b.min_input())
            }
            PortType::F32 => {
                let b = SymbolSyncBlock::<f32, VecStorage>::new(cfg, rate, &mut VecStorage)?;
                (b.timing(), b.min_input())
            }
            _ => return Err(mismatch("symbol_sync needs c32 or f32 samples")),
        };
        let sps = cfg.sps(rate)?;
        Ok(Figures {
            rate_out: SymbolSyncBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: SymbolSyncBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
            // Two cubic interpolations (12 operations each) and the loop per symbol.
            cost: 2.0 + 24.0 / sps,
            taps: 0,
            delay: timing.delay,
            min_input,
            output: stream(input),
        })
    }
    fn build(
        cfg: &SymbolSyncConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if input == PortType::F32 {
            Ok(Box::new(StreamNode::new(SymbolSyncBlock::<f32, _>::new(
                cfg, rate, st,
            )?)))
        } else {
            Ok(Box::new(StreamNode::new(SymbolSyncBlock::<C32, _>::new(
                cfg, rate, st,
            )?)))
        }
    }
}

// --------------------------------------------------------------- symbol_demap

pub(crate) struct SymbolDemapKind;

impl Kind for SymbolDemapKind {
    type Cfg = SymbolDemapConfig;

    const KIND: &'static str = "symbol_demap";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    /// `qpsk` (`interleaved`) and `qam16` to `qam1024` call the kernel `qam_soft_bits`
    /// (K-qam_soft_bits-1, K-qam_soft_bits-6); the others call no kernel.
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        let text = |name: &str| params.get(name).and_then(Value::as_str);
        // The planar order writes its bits itself.
        let planar = text("bit_order") == Some("planar");
        match text("constellation") {
            Some("qpsk") if planar => Self::kernels(),
            Some("qpsk" | "qam16" | "qam64" | "qam256" | "qam1024") => &["qam_soft_bits"],
            _ => Self::kernels(),
        }
    }
    fn default_cfg() -> SymbolDemapConfig {
        SymbolDemapConfig::default()
    }
    fn set(cfg: &mut SymbolDemapConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SymbolDemapConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        // A constellation that does not take the input type is `InvalidParameter` of
        // `constellation` (`invalid_value`).
        let (rate_out, memory_bytes) = match input {
            PortType::C32 => (
                SymbolDemapBlock::<C32, VecStorage>::rate_out(cfg, rate)?,
                SymbolDemapBlock::<C32, VecStorage>::storage_bytes(cfg, rate)?,
            ),
            PortType::F32 => (
                SymbolDemapBlock::<f32, VecStorage>::rate_out(cfg, rate)?,
                SymbolDemapBlock::<f32, VecStorage>::storage_bytes(cfg, rate)?,
            ),
            _ => return Err(mismatch("symbol_demap needs c32 or f32 samples")),
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            cost: demap_cost(cfg.constellation),
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &SymbolDemapConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if input == PortType::F32 {
            Ok(Box::new(StreamNode::new(SymbolDemapBlock::<f32, _>::new(
                cfg, rate, st,
            )?)))
        } else {
            Ok(Box::new(StreamNode::new(SymbolDemapBlock::<C32, _>::new(
                cfg, rate, st,
            )?)))
        }
    }
}

// -------------------------------------------------------------------- fsk_mod

pub(crate) struct FskModKind;

impl Kind for FskModKind {
    type Cfg = FskModConfig;

    const KIND: &'static str = "fsk_mod";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate_real", "fm_mod"]
    }
    fn default_cfg() -> FskModConfig {
        FskModConfig::default()
    }
    fn set(cfg: &mut FskModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FskModConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("fsk_mod needs f32 soft bits"));
        }
        let block = FskModBlock::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: FskModBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: FskModBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The level map, the pulse filter and the oscillator (the formula).
            cost: 8.0 + (cfg.span * cfg.samples_per_symbol) as f64,
            taps: block.taps().len(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &FskModConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(FskModBlock::new(cfg, rate, st)?)))
    }
}

// ------------------------------------------------------------------ fsk_demod

pub(crate) struct FskDemodKind;

impl Kind for FskDemodKind {
    type Cfg = FskDemodConfig;

    const KIND: &'static str = "fsk_demod";
    fn kernels() -> &'static [&'static str] {
        &["quad_demod", "resample_real", "symbol_sync"]
    }
    fn default_cfg() -> FskDemodConfig {
        FskDemodConfig::default()
    }
    fn set(cfg: &mut FskDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FskDemodConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("fsk_demod needs c32 samples"));
        }
        // Fewer than 4 samples per symbol is `OutOfRange` of `symbol_rate_hz`, which the
        // factory reports as `rate_unsupported`.
        let sps = cfg.sps(rate)?;
        let block = FskDemodBlock::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: FskDemodBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: FskDemodBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Discriminator, boxcar and the timing loop (the formula).
            cost: 12.0 + sps.round() + 24.0 / sps,
            taps: block.num_taps(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &FskDemodConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(FskDemodBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------------------ afc

pub(crate) struct AfcKind;

impl Kind for AfcKind {
    type Cfg = AfcConfig;

    const KIND: &'static str = "afc";
    fn kernels() -> &'static [&'static str] {
        &["rotate", "quad_demod"]
    }
    fn default_cfg() -> AfcConfig {
        AfcConfig::default()
    }
    fn set(cfg: &mut AfcConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(cfg: &AfcConfig, input: PortType, rate: Rate, _p: Precision) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("afc needs c32 samples"));
        }
        Ok(Figures {
            rate_out: AfcBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: AfcBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Rotation, discriminator and the sum (the figure).
            cost: 20.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &AfcConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(AfcBlock::new(cfg, rate, st)?)))
    }
}

// ---------------------------------------------------------------------- costas

/// The kind cost of `costas` per symbol: two table interpolations, the derotation, the
/// detector, the loop filter and the lock detector; the QAM detector adds the grid
/// decision, an arctangent and a second division. `qam_demod` counts its carrier loop
/// with it.
fn costas_cost(c: sdrk_blocks::CostasConstellation) -> f64 {
    if c.qam().is_some() { 45.0 } else { 30.0 }
}

/// The kind cost of `symbol_demap` per symbol: one multiplication per soft bit; `8psk` eight
/// squared distances, six minimum searches over four points and three products; the square QAM of
/// `b` bits per axis (the kernel `qam_soft_bits`) two products by `sqrt(E)`, `2 (b - 1)`
/// magnitudes, `2 (b - 1)` differences and `2 b` products: `qpsk` 4 (K-qam_soft_bits-6), `qam16`
/// 10, `qam64` 18, `qam256` 22 and `qam1024` 28. `qam_demod` counts its soft bits with it.
fn demap_cost(c: SymbolDemapConstellation) -> f64 {
    match c {
        SymbolDemapConstellation::Qpsk => 4.0,
        SymbolDemapConstellation::Psk8 => 16.0,
        SymbolDemapConstellation::Qam16 => 10.0,
        SymbolDemapConstellation::Qam64 => 18.0,
        SymbolDemapConstellation::Qam256 => 22.0,
        SymbolDemapConstellation::Qam1024 => 28.0,
        _ => 1.0,
    }
}

pub(crate) struct CostasKind;

impl Kind for CostasKind {
    type Cfg = CostasConfig;

    const KIND: &'static str = "costas";
    fn kernels() -> &'static [&'static str] {
        &["costas"]
    }
    fn default_cfg() -> CostasConfig {
        CostasConfig::default()
    }
    fn set(cfg: &mut CostasConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &CostasConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("costas needs c32 symbols"));
        }
        Ok(Figures {
            rate_out: rate,
            memory_bytes: CostasBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            cost: costas_cost(cfg.constellation),
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &CostasConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(CostasBlock::new(cfg, rate, st)?)))
    }
}

// -------------------------------------------------------------------- equalize

pub(crate) struct EqualizeKind;

impl Kind for EqualizeKind {
    type Cfg = EqualizeConfig;

    const KIND: &'static str = "equalize";
    fn kernels() -> &'static [&'static str] {
        &["equalize"]
    }
    fn default_cfg() -> EqualizeConfig {
        EqualizeConfig::default()
    }
    fn set(cfg: &mut EqualizeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &EqualizeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("equalize needs c32 symbols"));
        }
        let block = EqualizeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: EqualizeBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: EqualizeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // 8 per weight and symbol (the filter and the update), forward and
            // feedback weights (K-equalize-6).
            cost: 8.0 * (cfg.taps + cfg.feedback_taps) as f64,
            taps: cfg.taps,
            delay: block.timing().delay,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &EqualizeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(EqualizeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------------- psk_mod

pub(crate) struct PskModKind;

impl Kind for PskModKind {
    type Cfg = PskModConfig;

    const KIND: &'static str = "psk_mod";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate"]
    }
    fn default_cfg() -> PskModConfig {
        PskModConfig::default()
    }
    fn set(cfg: &mut PskModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PskModConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("psk_mod needs real f32 soft bits"));
        }
        let block = PskModBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: PskModBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: PskModBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // 4 span per input sample, for every order and variant.
            cost: 4.0 * cfg.span as f64,
            taps: block.num_taps(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &PskModConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(PskModBlock::new(cfg, rate, st)?)))
    }
}

// -------------------------------------------------------------------- psk_demod

pub(crate) struct PskDemodKind;

impl Kind for PskDemodKind {
    type Cfg = PskDemodConfig;

    const KIND: &'static str = "psk_demod";
    fn kernels() -> &'static [&'static str] {
        &["fir", "symbol_sync", "costas"]
    }
    /// `offset` runs its own carrier loop with `rotate` instead of `costas` (B-psk_demod-5), so its
    /// backend check looks at `rotate`; every other variant keeps the kind's list. `equalizer_taps`
    /// above 0 adds `equalize`, before `costas` (B-psk_demod-9). `qpsk` with every variant but
    /// `pi4` takes its soft bits from `qam_soft_bits` (K-qam_soft_bits-6, B-psk_demod-10), after
    /// the carrier loop.
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        let variant = params.get("variant").and_then(Value::as_str);
        let offset = variant == Some("offset");
        let qpsk = params.get("constellation").and_then(Value::as_str) == Some("qpsk")
            && variant != Some("pi4");
        let eq = params
            .get("equalizer_taps")
            .and_then(Value::as_i64)
            .is_some_and(|t| t != 0);
        match (offset, eq, qpsk) {
            (true, true, true) => &["fir", "symbol_sync", "rotate", "equalize", "qam_soft_bits"],
            (true, true, false) => &["fir", "symbol_sync", "rotate", "equalize"],
            (true, false, true) => &["fir", "symbol_sync", "rotate", "qam_soft_bits"],
            (true, false, false) => &["fir", "symbol_sync", "rotate"],
            (false, true, true) => &["fir", "symbol_sync", "equalize", "costas", "qam_soft_bits"],
            (false, true, false) => &["fir", "symbol_sync", "equalize", "costas"],
            (false, false, true) => &["fir", "symbol_sync", "costas", "qam_soft_bits"],
            (false, false, false) => Self::kernels(),
        }
    }
    fn default_cfg() -> PskDemodConfig {
        PskDemodConfig::default()
    }
    fn set(cfg: &mut PskDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PskDemodConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("psk_demod needs c32 samples"));
        }
        // A symbol rate that is not within 1 % of an integer fraction of the input rate is
        // `InvalidParameter` of `symbol_rate_hz`, reported as `rate_unsupported` (`adjust`).
        let block = PskDemodBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        let sps = rate.as_f64() / cfg.symbol_rate_hz;
        Ok(Figures {
            rate_out: PskDemodBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: PskDemodBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // 4 span + 40 / sps per input sample; 8PSK adds the 16 per symbol of
            // its max-log soft bits, `pi4` nothing, `offset` the 6 per sample of
            // the derotation of its carrier loop (the cost of `rotate`, B-psk_demod-5).
            cost: 4.0 * cfg.span as f64
                + if cfg.constellation == SymbolMapConstellation::Psk8 {
                    56.0
                } else {
                    40.0
                } / sps
                + if cfg.variant == PskVariant::Offset {
                    6.0
                } else {
                    0.0
                }
                // The equalizer costs 8 per weight and symbol (K-equalize-6).
                + 8.0 * (cfg.equalizer_taps + cfg.equalizer_feedback_taps) as f64 / sps,
            taps: block.num_taps(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::F32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        if matches!(
            e,
            sdrk_blocks::Error::InvalidParameter {
                name: "symbol_rate_hz",
                ..
            }
        ) {
            d.code = DiagCode::RateUnsupported;
        }
    }
    fn build(
        cfg: &PskDemodConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(PskDemodBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------------- qam_mod

pub(crate) struct QamModKind;

impl Kind for QamModKind {
    type Cfg = QamModConfig;

    const KIND: &'static str = "qam_mod";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate"]
    }
    fn default_cfg() -> QamModConfig {
        QamModConfig::default()
    }
    fn set(cfg: &mut QamModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &QamModConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("qam_mod needs real f32 soft bits"));
        }
        let block = QamModBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: QamModBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: QamModBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The pulse shaping of `psk_mod`, 4 span per input sample; the table lookup
            // of the point is part of it.
            cost: 4.0 * cfg.span as f64,
            taps: block.num_taps(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &QamModConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(QamModBlock::new(cfg, rate, st)?)))
    }
}

// ------------------------------------------------------------------- symbol_map

pub(crate) struct SymbolMapKind;

impl Kind for SymbolMapKind {
    type Cfg = SymbolMapConfig;

    const KIND: &'static str = "symbol_map";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SymbolMapConfig {
        SymbolMapConfig::default()
    }
    fn set(cfg: &mut SymbolMapConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SymbolMapConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("symbol_map needs real f32 soft bits"));
        }
        let bits = cfg.bits_per_symbol();
        Ok(Figures {
            rate_out: SymbolMapBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: SymbolMapBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // One table lookup per output sample (per symbol of `bits` input samples).
            cost: 1.0 / bits as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: cfg.min_input(),
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &SymbolMapConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(SymbolMapBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------------------- iq_offset

pub(crate) struct IqOffsetKind;

impl Kind for IqOffsetKind {
    type Cfg = IqOffsetConfig;

    const KIND: &'static str = "iq_offset";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> IqOffsetConfig {
        IqOffsetConfig::default()
    }
    fn set(cfg: &mut IqOffsetConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &IqOffsetConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("iq_offset needs c32 samples"));
        }
        Ok(Figures {
            rate_out: IqOffsetBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: IqOffsetBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // One exchange with the ring per sample, as `delay`.
            cost: 1.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &IqOffsetConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(IqOffsetBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------- bit_scramble, bit_descramble

pub(crate) struct BitScrambleKind;

impl Kind for BitScrambleKind {
    type Cfg = BitScrambleConfig;

    const KIND: &'static str = "bit_scramble";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> BitScrambleConfig {
        BitScrambleConfig::default()
    }
    fn set(cfg: &mut BitScrambleConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &BitScrambleConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("bit_scramble needs f32 soft bits"));
        }
        Ok(scramble_figures(
            BitScrambleBlock::<VecStorage>::rate_out(cfg, rate)?,
            BitScrambleBlock::<VecStorage>::storage_bytes(cfg, rate)?,
        ))
    }
    fn build(
        cfg: &BitScrambleConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(BitScrambleBlock::new(
            cfg, rate, st,
        )?)))
    }
}

pub(crate) struct BitDescrambleKind;

impl Kind for BitDescrambleKind {
    type Cfg = BitScrambleConfig;

    const KIND: &'static str = "bit_descramble";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> BitScrambleConfig {
        BitScrambleConfig::default()
    }
    fn set(cfg: &mut BitScrambleConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &BitScrambleConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("bit_descramble needs f32 soft bits"));
        }
        Ok(scramble_figures(
            BitDescrambleBlock::<VecStorage>::rate_out(cfg, rate)?,
            BitDescrambleBlock::<VecStorage>::storage_bytes(cfg, rate)?,
        ))
    }
    fn build(
        cfg: &BitScrambleConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(BitDescrambleBlock::new(
            cfg, rate, st,
        )?)))
    }
}

/// The figures of `bit_scramble` and `bit_descramble`: the ring of the register, no delay, one
/// sample in per sample out; cost 2 per bit (a comparison and two `xor`).
fn scramble_figures(rate_out: Rate, memory_bytes: usize) -> Figures {
    Figures {
        rate_out,
        memory_bytes,
        cost: SCRAMBLE_COST,
        taps: 0,
        delay: Delay::ZERO,
        min_input: 1,
        output: stream(PortType::F32),
    }
}

/// The cost per bit of `bit_scramble` and `bit_descramble` (and of the stage in the QAM frame
/// composites).
pub(crate) const SCRAMBLE_COST: f64 = 2.0;

/// The cost per bit of the scrambler stage of a QAM frame composite: [`SCRAMBLE_COST`], 0 for
/// `scrambler` `none`.
fn scrambler_cost(s: Scrambler) -> f64 {
    if s == Scrambler::Off {
        0.0
    } else {
        SCRAMBLE_COST
    }
}

// ------------------------------------------------------------------ pulse_shape

pub(crate) struct PulseShapeKind;

impl Kind for PulseShapeKind {
    type Cfg = PulseShapeConfig;

    const KIND: &'static str = "pulse_shape";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate"]
    }
    fn default_cfg() -> PulseShapeConfig {
        PulseShapeConfig::default()
    }
    fn set(cfg: &mut PulseShapeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PulseShapeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("pulse_shape needs c32 symbols"));
        }
        let block = PulseShapeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        let taps = block.num_taps();
        Ok(Figures {
            rate_out: PulseShapeBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: PulseShapeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // As `interpolate`: every tap once per input symbol.
            cost: taps as f64,
            taps,
            delay: block.timing().delay,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &PulseShapeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(PulseShapeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------------ pulse_match

pub(crate) struct PulseMatchKind;

impl Kind for PulseMatchKind {
    type Cfg = PulseMatchConfig;

    const KIND: &'static str = "pulse_match";
    fn kernels() -> &'static [&'static str] {
        &["fir"]
    }
    fn default_cfg() -> PulseMatchConfig {
        PulseMatchConfig::default()
    }
    fn set(cfg: &mut PulseMatchConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PulseMatchConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("pulse_match needs c32 samples"));
        }
        let block = PulseMatchBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        let taps = block.num_taps();
        Ok(Figures {
            rate_out: PulseMatchBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: PulseMatchBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // As `fir`: every tap once per input sample.
            cost: taps as f64,
            taps,
            delay: block.timing().delay,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        // The rate rule: `InvalidParameter` of `symbol_rate_hz`, the hint to resample.
        if matches!(
            e,
            sdrk_blocks::Error::InvalidParameter {
                name: "symbol_rate_hz",
                ..
            }
        ) {
            d.code = DiagCode::RateUnsupported;
        }
    }
    fn build(
        cfg: &PulseMatchConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(PulseMatchBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------------ qam_acquire

pub(crate) struct QamAcquireKind;

impl Kind for QamAcquireKind {
    type Cfg = QamAcquireConfig;

    const KIND: &'static str = "qam_acquire";
    fn kernels() -> &'static [&'static str] {
        &["fft"]
    }
    fn default_cfg() -> QamAcquireConfig {
        QamAcquireConfig::default()
    }
    fn set(cfg: &mut QamAcquireConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &QamAcquireConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("qam_acquire needs c32 symbols"));
        }
        Ok(Figures {
            rate_out: QamAcquireBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: QamAcquireBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // While searching, the normalized fourth power per symbol (about 10) and a 1024-point
            // `fft` with the peak search per window of 512 symbols (about 10 per symbol); the
            // correction adds a sine, a cosine and the product (B-qam_acquire-2).
            cost: if cfg.correct { 40.0 } else { 20.0 },
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &QamAcquireConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(QamAcquireBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ----------------------------------------------------------------- snr_estimate

pub(crate) struct SnrEstimateKind;

impl Kind for SnrEstimateKind {
    type Cfg = SnrEstimateConfig;

    const KIND: &'static str = "snr_estimate";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SnrEstimateConfig {
        SnrEstimateConfig::default()
    }
    fn set(cfg: &mut SnrEstimateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SnrEstimateConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("snr_estimate needs c32 symbols"));
        }
        if cfg.constellation == SnrEstimateConstellation::Blind {
            return Ok(Figures {
                rate_out: SnrEstimateBlindBlock::<VecStorage>::rate_out(cfg, rate)?,
                memory_bytes: SnrEstimateBlindBlock::<VecStorage>::storage_bytes(cfg, rate)?,
                // The power, its square and the bad count per sample.
                cost: 3.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: 1,
                output: stream(PortType::Packets),
            });
        }
        Ok(Figures {
            rate_out: SnrEstimateBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: SnrEstimateBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The copy, the decision of both axes, the error and five sums per symbol
            // (B-snr_estimate-4).
            cost: 10.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &SnrEstimateConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(if cfg.constellation == SnrEstimateConstellation::Blind {
            Box::new(PacketOutNode::new(SnrEstimateBlindBlock::new(
                cfg, rate, st,
            )?))
        } else {
            Box::new(StreamNode::new(SnrEstimateBlock::new(cfg, rate, st)?))
        })
    }
}

// --------------------------------------------------------- symbol_rate_estimate

pub(crate) struct SymbolRateEstimateKind;

impl Kind for SymbolRateEstimateKind {
    type Cfg = SymbolRateEstimateConfig;

    const KIND: &'static str = "symbol_rate_estimate";
    fn kernels() -> &'static [&'static str] {
        &["mag_sq", "differential_detect", "fft"]
    }
    fn default_cfg() -> SymbolRateEstimateConfig {
        SymbolRateEstimateConfig::default()
    }
    fn set(cfg: &mut SymbolRateEstimateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SymbolRateEstimateConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        // `cq15` is refused: the powers of Q15 values lose their range.
        if input != PortType::C32 {
            return Err(mismatch("symbol_rate_estimate needs c32 samples"));
        }
        Ok(Figures {
            rate_out: SymbolRateEstimateBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: SymbolRateEstimateBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Relative to `rotate` (6): `mag_sq` or `differential_detect`, the forming loop,
            // the FFT and the power per sample.
            cost: 30.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &SymbolRateEstimateConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(SymbolRateEstimateBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------- carrier_estimate

pub(crate) struct CarrierEstimateKind;

impl Kind for CarrierEstimateKind {
    type Cfg = CarrierEstimateConfig;

    const KIND: &'static str = "carrier_estimate";
    fn kernels() -> &'static [&'static str] {
        &["fft", "mag_sq"]
    }
    fn default_cfg() -> CarrierEstimateConfig {
        CarrierEstimateConfig::default()
    }
    fn set(cfg: &mut CarrierEstimateConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &CarrierEstimateConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        // `cq15` is refused: the powers of Q15 values lose their range.
        if input != PortType::C32 {
            return Err(mismatch("carrier_estimate needs c32 samples"));
        }
        Ok(Figures {
            rate_out: CarrierEstimateBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: CarrierEstimateBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Relative to `rotate` (6): the copy, the sums, the power of the forming loop, the
            // FFT and the power per sample.
            cost: 35.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &CarrierEstimateConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(CarrierEstimateBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------- constellation_stats

/// The configuration of `constellation_stats` with the width of a lane input (0: a stream).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ConstellationStatsCfg {
    config: ConstellationStatsConfig,
    width: usize,
}

pub(crate) struct ConstellationStatsKind;

impl Kind for ConstellationStatsKind {
    type Cfg = ConstellationStatsCfg;

    const KIND: &'static str = "constellation_stats";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> ConstellationStatsCfg {
        ConstellationStatsCfg {
            config: ConstellationStatsConfig::default(),
            width: 0,
        }
    }
    fn set(cfg: &mut ConstellationStatsCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn input_width(cfg: &mut ConstellationStatsCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn plan(
        cfg: &ConstellationStatsCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        let c = &cfg.config;
        let (rate_out, memory_bytes, width) = if input.is_lanes() {
            (
                ConstellationStatsLanesBlock::<VecStorage>::rate_out(c, cfg.width, rate)?,
                ConstellationStatsLanesBlock::<VecStorage>::storage_bytes(c, cfg.width)?,
                cfg.width,
            )
        } else if input == PortType::C32 {
            (
                ConstellationStatsBlock::<VecStorage>::rate_out(c, rate)?,
                ConstellationStatsBlock::<VecStorage>::storage_bytes(c, rate)?,
                1,
            )
        } else {
            return Err(mismatch("constellation_stats needs c32 symbols or lanes"));
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            // Relative to `rotate` (6): the decision, the error and nine sums per value, as
            // `snr_estimate`, and the cluster sums of a stream.
            cost: 12.0 * width as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        width_mismatch(e, d);
    }
    fn build(
        cfg: &ConstellationStatsCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        if input.is_lanes() {
            constellation_stats_lanes_node(cfg, st)
        } else {
            constellation_stats_node(cfg, rate, st)
        }
    }
}

/// The node of `constellation_stats` on a stream (one function per block keeps the frame of
/// `build` below the stack limit).
#[inline(never)]
fn constellation_stats_node(
    cfg: &ConstellationStatsCfg,
    rate: Rate,
    st: &mut VecStorage,
) -> BlockResult<Box<dyn Node>> {
    Ok(Box::new(PacketOutNode::new(ConstellationStatsBlock::new(
        &cfg.config,
        rate,
        st,
    )?)))
}

/// The node of `constellation_stats` on lanes.
#[inline(never)]
fn constellation_stats_lanes_node(
    cfg: &ConstellationStatsCfg,
    st: &mut VecStorage,
) -> BlockResult<Box<dyn Node>> {
    Ok(Box::new(PacketOutNode::new(
        ConstellationStatsLanesBlock::new(&cfg.config, cfg.width, st)?,
    )))
}

// -------------------------------------------------------------------- qam_demod

pub(crate) struct QamDemodKind;

impl Kind for QamDemodKind {
    type Cfg = QamDemodConfig;

    const KIND: &'static str = "qam_demod";
    fn kernels() -> &'static [&'static str] {
        &[
            "fir",
            "symbol_sync",
            "fft",
            "equalize",
            "costas",
            "qam_soft_bits",
        ]
    }
    /// `equalizer_taps` 0 leaves out `equalize`; the default (11) and every other count keep it.
    /// The frequency acquisition (`fft`, B-qam_demod-3) and the soft bits (`qam_soft_bits`,
    /// K-qam_soft_bits-1) run in every configuration.
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        let off = params
            .get("equalizer_taps")
            .and_then(Value::as_i64)
            .is_some_and(|t| t == 0);
        if off {
            &["fir", "symbol_sync", "fft", "costas", "qam_soft_bits"]
        } else {
            Self::kernels()
        }
    }
    fn default_cfg() -> QamDemodConfig {
        QamDemodConfig::default()
    }
    fn set(cfg: &mut QamDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &QamDemodConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("qam_demod needs c32 samples"));
        }
        let block = QamDemodBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        let sps = rate.as_f64() / cfg.symbol_rate_hz;
        Ok(Figures {
            rate_out: QamDemodBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: QamDemodBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The matched filter 4 span per input sample; per symbol the timing loop 10 (the 40 of
            // `psk_demod` less the 30 of its `costas`), `costas` and the soft bits of
            // `symbol_demap` of the constellation (the costs of their kinds: `costas` 45 with
            // QAM, 30 for `qpsk`; the soft bits 4, 10, 18, 22 or 28, B-symbol_demap-5) and
            // the equalizer 8 per weight, K-equalize-6.
            cost: 4.0 * cfg.span as f64
                + (10.0
                    + costas_cost(cfg.constellation.into())
                    + demap_cost(cfg.constellation.into()))
                    / sps
                + 8.0 * cfg.equalizer_taps as f64 / sps,
            taps: block.num_taps(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::F32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        if matches!(
            e,
            sdrk_blocks::Error::InvalidParameter {
                name: "symbol_rate_hz",
                ..
            }
        ) {
            d.code = DiagCode::RateUnsupported;
        }
    }
    fn build(
        cfg: &QamDemodConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(QamDemodBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------- qam_frame_encode

pub(crate) struct QamFrameEncodeKind;

impl Kind for QamFrameEncodeKind {
    type Cfg = QamFrameEncodeConfig;

    const KIND: &'static str = "qam_frame_encode";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate"]
    }
    fn default_cfg() -> QamFrameEncodeConfig {
        QamFrameEncodeConfig::default()
    }
    fn set(cfg: &mut QamFrameEncodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &QamFrameEncodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch("qam_frame_encode needs packets"));
        }
        // `rate` is the `rate_hz` of the packet input: the bit rate.
        let block = QamFrameEncodeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: QamFrameEncodeBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: QamFrameEncodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The costs of the chain per bit: `frame_encode` 1, `bit_scramble` (when it is
            // there), `qam_mod` 4 span.
            cost: 1.0 + scrambler_cost(cfg.scrambler) + 4.0 * cfg.qam.span as f64,
            taps: block.modulator().num_taps(),
            delay: block.timing().delay,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &QamFrameEncodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketInNode::new(QamFrameEncodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------- qam_frame_decode

pub(crate) struct QamFrameDecodeKind;

impl Kind for QamFrameDecodeKind {
    type Cfg = QamFrameDecodeConfig;

    const KIND: &'static str = "qam_frame_decode";
    fn kernels() -> &'static [&'static str] {
        QamDemodKind::kernels()
    }
    /// As `qam_demod`: `equalizer_taps` 0 leaves out `equalize`.
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        QamDemodKind::kernels_for(params)
    }
    fn default_cfg() -> QamFrameDecodeConfig {
        QamFrameDecodeConfig::default()
    }
    fn set(cfg: &mut QamFrameDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &QamFrameDecodeConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("qam_frame_decode needs c32 samples"));
        }
        // The figures of the pair: the soft bits of `qam_demod`, at most one packet per
        // `MIN_FRAME_BITS` (56) of them as for `frame_decode`.
        let memory_bytes = QamFrameDecodeBlock::<VecStorage>::storage_bytes(cfg, rate)?;
        let demod = QamDemodKind::plan(&cfg.demod, input, rate, p)?;
        let sps = rate.as_f64() / cfg.demod.symbol_rate_hz;
        Ok(Figures {
            rate_out: demod.rate_out.scale(sdrk_kernels::Ratio::new(1, 56)?)?,
            memory_bytes,
            // The costs of the chain: `qam_demod`, `bit_descramble` (when it is there) and
            // `frame_decode` with the rotations `four`, 4 per soft bit (B-frame_decode-4), `bits /
            // sps` soft bits per input sample.
            cost: demod.cost
                + (scrambler_cost(cfg.scrambler) + 4.0) * cfg.demod.bits_per_symbol() as f64 / sps,
            taps: demod.taps,
            delay: demod.delay,
            min_input: demod.min_input,
            output: stream(PortType::Packets),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        QamDemodKind::adjust(e, d);
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &QamFrameDecodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(QamFrameDecodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------------------- rds_demod

pub(crate) struct RdsDemodKind;

impl Kind for RdsDemodKind {
    type Cfg = RdsDemodConfig;

    const KIND: &'static str = "rds_demod";
    fn kernels() -> &'static [&'static str] {
        &[
            "interleave",
            "rotate",
            "fir_decimate",
            "symbol_sync",
            "costas",
        ]
    }
    fn default_cfg() -> RdsDemodConfig {
        RdsDemodConfig::default()
    }
    fn set(cfg: &mut RdsDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &RdsDemodConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("rds_demod needs the real f32 multiplex"));
        }
        // An input rate below 128 kHz is `OutOfRange` of `sample_rate`: `rate_unsupported`.
        let block = RdsDemodBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: RdsDemodBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: RdsDemodBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // 6 + 60 / d per input sample.
            cost: 6.0 + 60.0 / block.decimation() as f64,
            taps: block.num_taps(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &RdsDemodConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(RdsDemodBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------------------- rds_decode

pub(crate) struct RdsDecodeKind;

impl Kind for RdsDecodeKind {
    type Cfg = RdsDecodeConfig;

    const KIND: &'static str = "rds_decode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> RdsDecodeConfig {
        RdsDecodeConfig::default()
    }
    fn set(cfg: &mut RdsDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &RdsDecodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("rds_decode needs real f32 soft bits"));
        }
        // The packet stream gets the nominal rate `rate / 104`, which sizes its buffer.
        let block = RdsDecodeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: RdsDecodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // a shift, the syndrome update and a compare per input sample.
            cost: 2.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &RdsDecodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(RdsDecodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- hdlc_encode

pub(crate) struct HdlcEncodeKind;

impl Kind for HdlcEncodeKind {
    type Cfg = HdlcEncodeConfig;

    const KIND: &'static str = "hdlc_encode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> HdlcEncodeConfig {
        HdlcEncodeConfig::default()
    }
    fn set(cfg: &mut HdlcEncodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &HdlcEncodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch("hdlc_encode needs packets"));
        }
        // `rate` is the `rate_hz` of the packet input: the rate of the encoded stream.
        Ok(Figures {
            rate_out: HdlcEncodeBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: HdlcEncodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The bit step of the encoder and the NRZI level per output sample.
            cost: 2.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &HdlcEncodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketInNode::new(HdlcEncodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- hdlc_decode

pub(crate) struct HdlcDecodeKind;

impl Kind for HdlcDecodeKind {
    type Cfg = HdlcDecodeConfig;

    const KIND: &'static str = "hdlc_decode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> HdlcDecodeConfig {
        HdlcDecodeConfig::default()
    }
    fn set(cfg: &mut HdlcDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &HdlcDecodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("hdlc_decode needs real f32 soft bits"));
        }
        // The packet stream gets the nominal rate `rate * max_per_input` (1/40).
        let block = HdlcDecodeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: HdlcDecodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The NRZI compare and the bit step of the decoder per input sample.
            cost: 2.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &HdlcDecodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(HdlcDecodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------------------- morse_encode

pub(crate) struct MorseEncodeKind;

impl Kind for MorseEncodeKind {
    type Cfg = MorseEncodeConfig;

    const KIND: &'static str = "morse_encode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> MorseEncodeConfig {
        MorseEncodeConfig::default()
    }
    fn set(cfg: &mut MorseEncodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &MorseEncodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch("morse_encode needs packets"));
        }
        // `rate` is the `rate_hz` of the packet input: the rate of the key envelope. Fewer than
        // 8 samples per unit is `OutOfRange` of `wpm`, which the factory reports as
        // `rate_unsupported`.
        Ok(Figures {
            rate_out: MorseEncodeBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: MorseEncodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The unit counter, the edge and one store per output sample.
            cost: 20.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &MorseEncodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketInNode::new(MorseEncodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------------------- morse_decode

pub(crate) struct MorseDecodeKind;

impl Kind for MorseDecodeKind {
    type Cfg = MorseDecodeConfig;

    const KIND: &'static str = "morse_decode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> MorseDecodeConfig {
        MorseDecodeConfig::default()
    }
    fn set(cfg: &mut MorseDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &MorseDecodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("morse_decode needs the real f32 envelope"));
        }
        // The packet stream gets the nominal rate `rate * max_per_input`.
        let block = MorseDecodeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: MorseDecodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The smoother, the two level trackers, the threshold with hysteresis, the glitch
            // filter and the run counter of the decoder per input sample.
            cost: 69.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &MorseDecodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(MorseDecodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------------------- ook_mod

pub(crate) struct OokModKind;

impl Kind for OokModKind {
    type Cfg = OokModConfig;

    const KIND: &'static str = "ook_mod";
    fn kernels() -> &'static [&'static str] {
        &["fir_interpolate_real", "interleave"]
    }
    fn default_cfg() -> OokModConfig {
        OokModConfig::default()
    }
    fn set(cfg: &mut OokModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &OokModConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("ook_mod needs f32 soft bits"));
        }
        let block = OokModBlock::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: OokModBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: OokModBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The level map, then one tap and one interleave per output sample.
            cost: 1.0 + 2.0 * cfg.samples_per_symbol as f64,
            taps: cfg.samples_per_symbol,
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::C32),
        })
    }
    fn build(
        cfg: &OokModConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(OokModBlock::new(cfg, rate, st)?)))
    }
}

// ------------------------------------------------------------------ ook_demod

pub(crate) struct OokDemodKind;

impl Kind for OokDemodKind {
    type Cfg = OokDemodConfig;

    const KIND: &'static str = "ook_demod";
    fn kernels() -> &'static [&'static str] {
        &["mag", "resample_real", "symbol_sync"]
    }
    fn default_cfg() -> OokDemodConfig {
        OokDemodConfig::default()
    }
    fn set(cfg: &mut OokDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &OokDemodConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("ook_demod needs c32 samples"));
        }
        // Fewer than 4 samples per symbol is `OutOfRange` of `symbol_rate_hz`, which the
        // factory reports as `rate_unsupported`.
        let sps = cfg.sps(rate)?;
        let block = OokDemodBlock::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: OokDemodBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: OokDemodBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Magnitude, boxcar, the gain, the timing loop and the level trackers per symbol
            // (B-ook_demod-3).
            cost: 5.0 + sps.round() + 28.0 / sps,
            taps: block.num_taps(),
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &OokDemodConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(OokDemodBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ---------------------------------------------------------------- adsb_decode

pub(crate) struct AdsbDecodeKind;

impl Kind for AdsbDecodeKind {
    type Cfg = AdsbDecodeConfig;

    const KIND: &'static str = "adsb_decode";
    fn kernels() -> &'static [&'static str] {
        &["mag"]
    }
    fn default_cfg() -> AdsbDecodeConfig {
        AdsbDecodeConfig::default()
    }
    fn set(cfg: &mut AdsbDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &AdsbDecodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("adsb_decode needs c32 samples"));
        }
        // A rate other than 2 MHz is `Unsupported`, which the factory reports as
        // `rate_unsupported`.
        let block = AdsbDecodeBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: AdsbDecodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // Magnitude, the preamble test and the histogram step per input sample.
            cost: 10.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &AdsbDecodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(AdsbDecodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// -------------------------------------------------------------------- rds_encode

pub(crate) struct RdsEncodeKind;

impl Kind for RdsEncodeKind {
    type Cfg = RdsEncodeConfig;

    const KIND: &'static str = "rds_encode";
    fn kernels() -> &'static [&'static str] {
        &["rds_shape"]
    }
    fn default_cfg() -> RdsEncodeConfig {
        RdsEncodeConfig::default()
    }
    fn set(cfg: &mut RdsEncodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &RdsEncodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        // The clock type does not change the figures (its values are not read).
        Ok(Figures {
            rate_out: RdsEncodeBlock::<f32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: RdsEncodeBlock::<f32, VecStorage>::storage_bytes(cfg, rate)?,
            // Four interpolated table lookups and four products per sample (rds_shape).
            cost: 12.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &RdsEncodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        match input {
            PortType::C32 => rds_encode_node::<C32>(*cfg, rate, st),
            PortType::CQ15 => rds_encode_node::<CQ15>(*cfg, rate, st),
            PortType::Q15 => rds_encode_node::<Q15>(*cfg, rate, st),
            PortType::F32 => rds_encode_node::<f32>(*cfg, rate, st),
            _ => Err(mismatch("rds_encode needs a sample stream as its clock")),
        }
    }
}

/// The node of `rds_encode` with the clock type `A` (one function per type keeps the frame of
/// `build` small).
#[inline(never)]
fn rds_encode_node<A: crate::node::NodeSlice>(
    cfg: RdsEncodeConfig,
    rate: Rate,
    st: &mut VecStorage,
) -> BlockResult<Box<dyn Node>> {
    Ok(Box::new(ClockedNode::new(RdsEncodeBlock::<A, _>::new(
        &cfg, rate, st,
    )?)))
}

// ------------------------------------------------------------- fm_stereo_rds_mod

pub(crate) struct FmStereoRdsModKind;

impl Kind for FmStereoRdsModKind {
    type Cfg = FmStereoRdsModConfig;

    const KIND: &'static str = "fm_stereo_rds_mod";
    fn kernels() -> &'static [&'static str] {
        &["stereo_encode_rds"]
    }
    fn default_cfg() -> FmStereoRdsModConfig {
        FmStereoRdsModConfig::default()
    }
    fn set(cfg: &mut FmStereoRdsModConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &FmStereoRdsModConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("fm_stereo_rds_mod needs c32 samples"));
        }
        Ok(Figures {
            rate_out: FmStereoRdsModBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: FmStereoRdsModBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // fm_stereo_mod (10) plus the third table lookup and two products.
            cost: 14.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &FmStereoRdsModConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PairNode::new(FmStereoRdsModBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------------ channelize

pub(crate) struct ChannelizeKind;

impl Kind for ChannelizeKind {
    type Cfg = ChannelizeConfig;

    const KIND: &'static str = "channelize";
    fn kernels() -> &'static [&'static str] {
        &["channelize"]
    }
    fn default_cfg() -> ChannelizeConfig {
        ChannelizeConfig::default()
    }
    fn set(cfg: &mut ChannelizeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &ChannelizeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("channelize needs c32 samples"));
        }
        let (m, l) = (cfg.channels, cfg.taps_per_branch);
        Ok(Figures {
            rate_out: ChannelizeBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: ChannelizeBlock::<VecStorage>::storage_bytes(cfg)?,
            // L for the branch filters plus log2(M) 5/2 for the M-point FFT per
            // M/2 input samples, per input sample.
            cost: l as f64 + f64::from(m.trailing_zeros()) * 2.5,
            taps: m * l,
            delay: delay_half(m * l),
            min_input: m / 2,
            output: PortKind::Lanes {
                elem: PortType::C32,
                width: m,
                frame: None,
            },
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        // The prototype is shorter than the Kaiser estimate: name the required taps per
        // branch (the `min` of the error).
        if let sdrk_blocks::Error::OutOfRange {
            name: "taps_per_branch",
            min,
            max,
            got,
        } = *e
        {
            d.message = if min > max {
                format!(
                    "the passband, stopband and attenuation_db need taps_per_branch {min} \
                     (the Kaiser estimate), more than the largest {max}: widen the transition \
                     band or lower the attenuation (taps_per_branch is {got})"
                )
            } else {
                format!(
                    "the passband, stopband and attenuation_db need taps_per_branch {min} or \
                     more (the Kaiser estimate), got {got}"
                )
            };
        }
    }
    fn build(
        cfg: &ChannelizeConfig,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(LanesNode::new(ChannelizeBlock::new(cfg, st)?)))
    }
}

// -------------------------------------------------------------- channel_select

/// The configuration of `channel_select` with the width of its input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChannelSelectCfg {
    config: ChannelSelectConfig,
    width: usize,
}

pub(crate) struct ChannelSelectKind;

impl Kind for ChannelSelectKind {
    type Cfg = ChannelSelectCfg;

    const KIND: &'static str = "channel_select";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> ChannelSelectCfg {
        ChannelSelectCfg {
            config: ChannelSelectConfig::default(),
            width: 0,
        }
    }
    fn set(cfg: &mut ChannelSelectCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn input_width(cfg: &mut ChannelSelectCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn plan(
        cfg: &ChannelSelectCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !input.is_lanes() {
            return Err(mismatch("channel_select needs a lane stream"));
        }
        cfg.config.lane(cfg.width)?;
        Ok(Figures {
            rate_out: rate,
            memory_bytes: 0,
            // A strided copy: one value per step.
            cost: 1.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        // A channel outside the range of the width of the input (a rate problem of the flow,
        // B-channelize-1): name the width and the range.
        if let sdrk_blocks::Error::OutOfRange {
            name: "channel",
            min,
            max,
            got,
        } = *e
        {
            let width = max - min + 1.0;
            d.message = format!(
                "channel {got} is outside {min} to {max}, the range of an input of {width} lanes"
            );
        }
    }
    fn build(
        cfg: &ChannelSelectCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        _st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(LanesNode::new(ChannelSelectBlock::new(
            &cfg.config,
            cfg.width,
        )?)))
    }
}

// ------------------------------------------------------------------ to_lanes

/// The configuration of `to_lanes` with a frame of its own.
#[derive(Debug, Clone)]
pub(crate) struct ToLanesCfg {
    config: ToLanesConfig<'static>,
    frame: Vec<FrameSegment>,
}

impl ToLanesCfg {
    fn view(&self) -> ToLanesConfig<'_> {
        ToLanesConfig {
            frame: &self.frame,
            ..self.config
        }
    }
}

pub(crate) struct ToLanesKind;

impl Kind for ToLanesKind {
    type Cfg = ToLanesCfg;

    const KIND: &'static str = "to_lanes";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> ToLanesCfg {
        ToLanesCfg {
            config: ToLanesConfig::default(),
            frame: Vec::new(),
        }
    }
    fn set(cfg: &mut ToLanesCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(cfg: &mut ToLanesCfg, name: &str, value: Structured) -> BlockResult<()> {
        match (name, value) {
            ("frame", Structured::Segments(v)) => cfg.frame = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    fn plan(cfg: &ToLanesCfg, input: PortType, rate: Rate, _p: Precision) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("to_lanes needs c32 samples"));
        }
        let cfg = cfg.view();
        Ok(Figures {
            rate_out: ToLanesBlock::<VecStorage>::rate_out(&cfg, rate)?,
            memory_bytes: ToLanesBlock::<VecStorage>::storage_bytes(&cfg)?,
            // One copy per sample.
            cost: 1.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: cfg.min_input(),
            output: PortKind::Lanes {
                elem: PortType::C32,
                width: cfg.fft_size,
                frame: cfg.steps_per_frame(),
            },
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        // The limits follow from other parameters, not from the rate.
        if let sdrk_blocks::Error::OutOfRange { .. } = e {
            d.code = DiagCode::OutOfRange;
        }
    }
    fn build(
        cfg: &ToLanesCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(LanesNode::new(ToLanesBlock::new(
            &cfg.view(),
            st,
        )?)))
    }
}

/// An input whose width the block does not take is a `type_mismatch` of the node.
fn width_mismatch(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
    if let sdrk_blocks::Error::InvalidParameter { name: "width", .. } = e {
        d.path = String::new();
        d.code = DiagCode::TypeMismatch;
    }
}

/// The cost of one transform of `n` values, with one product per value for a scale.
fn transform_cost(n: usize) -> f64 {
    let n = n as f64;
    2.5 * n * n.log2() + n
}

// ----------------------------------------------------------------------- fft

/// The configuration of `fft` with the width and the frame of its input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FftCfg {
    config: FftConfig,
    width: usize,
    frame: Option<usize>,
}

pub(crate) struct FftKind;

impl Kind for FftKind {
    type Cfg = FftCfg;

    const KIND: &'static str = "fft";
    fn kernels() -> &'static [&'static str] {
        &["fft"]
    }
    fn default_cfg() -> FftCfg {
        FftCfg {
            config: FftConfig::default(),
            width: 0,
            frame: None,
        }
    }
    fn set(cfg: &mut FftCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn input_width(cfg: &mut FftCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn input_frame(cfg: &mut FftCfg, frame: Option<usize>) {
        cfg.frame = frame;
    }
    fn plan(cfg: &FftCfg, input: PortType, rate: Rate, _p: Precision) -> BlockResult<Figures> {
        if !input.is_lanes() {
            return Err(mismatch("fft needs a lane stream"));
        }
        Ok(Figures {
            rate_out: rate,
            memory_bytes: FftBlock::<VecStorage>::storage_bytes(cfg.width)?,
            cost: transform_cost(cfg.width),
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: PortKind::Lanes {
                elem: PortType::C32,
                width: cfg.width,
                frame: cfg.frame,
            },
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        width_mismatch(e, d);
    }
    fn build(
        cfg: &FftCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(LanesNode::new(FftBlock::new(
            &cfg.config,
            cfg.width,
            st,
        )?)))
    }
}

// ---------------------------------------------------------------------- ifft

/// The configuration of `ifft` with the width and the frame of its input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IfftCfg {
    config: IfftConfig,
    width: usize,
    frame: Option<usize>,
}

pub(crate) struct IfftKind;

impl Kind for IfftKind {
    type Cfg = IfftCfg;

    const KIND: &'static str = "ifft";
    fn kernels() -> &'static [&'static str] {
        &["fft"]
    }
    fn default_cfg() -> IfftCfg {
        IfftCfg {
            config: IfftConfig::default(),
            width: 0,
            frame: None,
        }
    }
    fn set(cfg: &mut IfftCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn input_width(cfg: &mut IfftCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn input_frame(cfg: &mut IfftCfg, frame: Option<usize>) {
        cfg.frame = frame;
    }
    fn plan(cfg: &IfftCfg, input: PortType, rate: Rate, _p: Precision) -> BlockResult<Figures> {
        if !input.is_lanes() {
            return Err(mismatch("ifft needs a lane stream"));
        }
        Ok(Figures {
            rate_out: rate,
            memory_bytes: IfftBlock::<VecStorage>::storage_bytes(cfg.width)?,
            cost: transform_cost(cfg.width),
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: PortKind::Lanes {
                elem: PortType::C32,
                width: cfg.width,
                frame: cfg.frame,
            },
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        width_mismatch(e, d);
    }
    fn build(
        cfg: &IfftCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(LanesNode::new(IfftBlock::new(
            &cfg.config,
            cfg.width,
            st,
        )?)))
    }
}

// --------------------------------------------------------------- from_lanes

/// The configuration of `from_lanes` with a frame of its own and the width of its input.
#[derive(Debug, Clone)]
pub(crate) struct FromLanesCfg {
    config: FromLanesConfig<'static>,
    frame: Vec<FrameSegment>,
    width: usize,
}

impl FromLanesCfg {
    fn view(&self) -> FromLanesConfig<'_> {
        FromLanesConfig {
            frame: &self.frame,
            ..self.config
        }
    }
}

/// Whether raw params give the symbols edges.
fn has_window(params: &Map<String, Value>) -> bool {
    params
        .get("window_len")
        .and_then(Value::as_f64)
        .is_some_and(|w| w > 0.0)
}

pub(crate) struct FromLanesKind;

impl Kind for FromLanesKind {
    type Cfg = FromLanesCfg;

    const KIND: &'static str = "from_lanes";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    /// The edges of `window_len` take `window` and `add`; a symbol without them is a copy.
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        if has_window(params) {
            &["window", "add"]
        } else {
            Self::kernels()
        }
    }
    fn default_cfg() -> FromLanesCfg {
        FromLanesCfg {
            config: FromLanesConfig::default(),
            frame: Vec::new(),
            width: 0,
        }
    }
    fn set(cfg: &mut FromLanesCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(cfg: &mut FromLanesCfg, name: &str, value: Structured) -> BlockResult<()> {
        match (name, value) {
            ("frame", Structured::Segments(v)) => cfg.frame = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    fn input_width(cfg: &mut FromLanesCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn plan(
        cfg: &FromLanesCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !input.is_lanes() {
            return Err(mismatch("from_lanes needs a lane stream"));
        }
        let config = cfg.view();
        config.validate()?;
        if cfg.width != config.fft_size {
            return Err(sdrk_blocks::Error::InvalidParameter {
                name: "width",
                reason: "from_lanes reads a lane stream of width fft_size",
            });
        }
        Ok(Figures {
            rate_out: FromLanesBlock::<VecStorage>::rate_out(&config, rate)?,
            memory_bytes: FromLanesBlock::<VecStorage>::storage_bytes(&config)?,
            cost: symbol_cost(&config),
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::C32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        width_mismatch(e, d);
        ToLanesKind::adjust(e, d);
    }
    fn build(
        cfg: &FromLanesCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(LanesNode::new(FromLanesBlock::new(
            &cfg.view(),
            st,
        )?)))
    }
}

/// The cost of a symbol of `from_lanes`: one copy per sample, and for each sample of the edges two
/// products of two components and one sum of two.
fn symbol_cost(config: &FromLanesConfig<'_>) -> f64 {
    config.symbol_len() as f64 + 6.0 * config.window_len as f64
}

// ------------------------------------------------------- differential_demod

/// The configuration of `differential_demod` with the width (0: a stream) and the frame of a
/// lane input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DifferentialDemodCfg {
    config: DifferentialDemodConfig,
    width: usize,
    frame: Option<usize>,
}

pub(crate) struct DifferentialDemodKind;

impl Kind for DifferentialDemodKind {
    type Cfg = DifferentialDemodCfg;

    const KIND: &'static str = "differential_demod";
    fn kernels() -> &'static [&'static str] {
        &["differential_detect"]
    }
    fn default_cfg() -> DifferentialDemodCfg {
        DifferentialDemodCfg {
            config: DifferentialDemodConfig::default(),
            width: 0,
            frame: None,
        }
    }
    fn set(cfg: &mut DifferentialDemodCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn input_width(cfg: &mut DifferentialDemodCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn input_frame(cfg: &mut DifferentialDemodCfg, frame: Option<usize>) {
        cfg.frame = frame;
    }
    fn plan(
        cfg: &DifferentialDemodCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        let (rate_out, memory_bytes, output, width) = if input.is_lanes() {
            let steps = usize::from(cfg.config.reset_on_frame);
            (
                DifferentialDemodLanesBlock::<VecStorage>::rate_out(&cfg.config, cfg.frame, rate)?,
                DifferentialDemodLanesBlock::<VecStorage>::storage_bytes(&cfg.config, cfg.width)?,
                PortKind::Lanes {
                    elem: PortType::C32,
                    width: cfg.width,
                    // Without the reference step.
                    frame: cfg.frame.map(|n| n.saturating_sub(steps)),
                },
                cfg.width,
            )
        } else if input == PortType::C32 {
            (
                rate,
                DifferentialDemodBlock::<VecStorage>::storage_bytes(&cfg.config)?,
                stream(PortType::C32),
                1,
            )
        } else {
            return Err(mismatch("differential_demod needs c32 samples or lanes"));
        };
        Ok(Figures {
            rate_out,
            memory_bytes,
            // Four products and two sums per value.
            cost: 4.0 * width as f64,
            taps: 0,
            delay: Delay::ZERO,
            // A step behind a reference step.
            min_input: 1 + usize::from(cfg.config.reset_on_frame),
            output,
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        width_mismatch(e, d);
    }
    fn build(
        cfg: &DifferentialDemodCfg,
        input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(if input.is_lanes() {
            let block = DifferentialDemodLanesBlock::new(&cfg.config, cfg.width, st)?;
            Box::new(LanesNode::new(match cfg.frame {
                Some(steps) => block.with_frame(steps)?,
                None => block,
            }))
        } else {
            Box::new(StreamNode::new(DifferentialDemodBlock::new(
                &cfg.config,
                st,
            )?))
        })
    }
}

// --------------------------------------------------------- differential_mod

/// The configuration of `differential_mod` with a reference of its own and the width and the
/// frame of its input.
#[derive(Debug, Clone)]
pub(crate) struct DifferentialModCfg {
    config: DifferentialModConfig<'static>,
    reference: Vec<C32>,
    width: usize,
    frame: Option<usize>,
}

impl DifferentialModCfg {
    fn view(&self) -> DifferentialModConfig<'_> {
        DifferentialModConfig {
            reference: &self.reference,
            ..self.config
        }
    }
}

pub(crate) struct DifferentialModKind;

impl Kind for DifferentialModKind {
    type Cfg = DifferentialModCfg;

    const KIND: &'static str = "differential_mod";
    fn kernels() -> &'static [&'static str] {
        &["differential_encode"]
    }
    fn default_cfg() -> DifferentialModCfg {
        DifferentialModCfg {
            config: DifferentialModConfig::default(),
            reference: Vec::new(),
            width: 0,
            frame: None,
        }
    }
    fn set(cfg: &mut DifferentialModCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(
        cfg: &mut DifferentialModCfg,
        name: &str,
        value: Structured,
    ) -> BlockResult<()> {
        match (name, value) {
            ("reference", Structured::Complex(v)) => cfg.reference = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    fn input_width(cfg: &mut DifferentialModCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn input_frame(cfg: &mut DifferentialModCfg, frame: Option<usize>) {
        cfg.frame = frame;
    }
    fn plan(
        cfg: &DifferentialModCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !input.is_lanes() {
            return Err(mismatch("differential_mod needs a lane stream"));
        }
        let config = cfg.view();
        let memory_bytes = DifferentialModBlock::<VecStorage>::storage_bytes(&config, cfg.width)?;
        let reference = usize::from(config.start == DifferentialStart::Reference);
        Ok(Figures {
            rate_out: DifferentialModBlock::<VecStorage>::rate_out(&config, cfg.frame, rate)?,
            memory_bytes,
            // Four products and two sums per value.
            cost: 4.0 * cfg.width as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: PortKind::Lanes {
                elem: PortType::C32,
                width: cfg.width,
                // With the reference step.
                frame: cfg.frame.map(|n| n.saturating_add(reference)),
            },
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        width_mismatch(e, d);
    }
    fn build(
        cfg: &DifferentialModCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        let block = DifferentialModBlock::new(&cfg.view(), cfg.width, st)?;
        Ok(Box::new(LanesNode::new(match cfg.frame {
            Some(steps) => block.with_frame(steps)?,
            None => block,
        })))
    }
}

// --------------------------------------------------------- subcarrier_demap

/// The configuration of `subcarrier_demap` with lists of its own and the width and the frame of
/// its input.
#[derive(Debug, Clone)]
pub(crate) struct SubcarrierDemapCfg {
    config: SubcarrierDemapConfig<'static>,
    active: Vec<CarrierRange>,
    permutation: PermutationSpec,
    width: usize,
    frame: Option<usize>,
}

impl SubcarrierDemapCfg {
    fn view(&self) -> SubcarrierDemapConfig<'_> {
        SubcarrierDemapConfig {
            active: &self.active,
            permutation: self.permutation.view(),
            ..self.config
        }
    }
}

pub(crate) struct SubcarrierDemapKind;

impl Kind for SubcarrierDemapKind {
    type Cfg = SubcarrierDemapCfg;

    const KIND: &'static str = "subcarrier_demap";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SubcarrierDemapCfg {
        SubcarrierDemapCfg {
            config: SubcarrierDemapConfig::default(),
            active: Vec::new(),
            permutation: PermutationSpec::None,
            width: 0,
            frame: None,
        }
    }
    fn set(cfg: &mut SubcarrierDemapCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(
        cfg: &mut SubcarrierDemapCfg,
        name: &str,
        value: Structured,
    ) -> BlockResult<()> {
        match (name, value) {
            ("active", Structured::Ranges(v)) => cfg.active = v,
            ("permutation", Structured::Permutation(v)) => cfg.permutation = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    /// One per step.
    fn packet_rate(cfg: &SubcarrierDemapCfg, rate: Rate) -> BlockResult<Option<Rate>> {
        Ok((cfg.config.output == DemapOutput::Stream).then_some(rate))
    }
    fn input_width(cfg: &mut SubcarrierDemapCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn input_frame(cfg: &mut SubcarrierDemapCfg, frame: Option<usize>) {
        cfg.frame = frame;
    }
    fn plan(
        cfg: &SubcarrierDemapCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !input.is_lanes() {
            return Err(mismatch("subcarrier_demap needs a lane stream"));
        }
        let (config, width) = (cfg.view(), cfg.width);
        // The constructors check the permutation on the table they compute.
        let (rate_out, carriers, output) = match config.output {
            DemapOutput::Lanes => {
                let k = SubcarrierDemapLanesBlock::new(&config, width, &mut VecStorage)?.carriers();
                (
                    rate,
                    k,
                    PortKind::Lanes {
                        elem: PortType::C32,
                        width: k,
                        frame: cfg.frame,
                    },
                )
            }
            _ => (
                SubcarrierDemapBlock::<VecStorage>::rate_out(&config, width, rate)?,
                SubcarrierDemapBlock::new(&config, width, &mut VecStorage)?.carriers(),
                stream(PortType::C32),
            ),
        };
        Ok(Figures {
            rate_out,
            memory_bytes: SubcarrierDemapBlock::<VecStorage>::storage_bytes(&config, width)?,
            // One table lookup and copy per carrier.
            cost: carriers as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output,
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        width_mismatch(e, d);
        // The limits follow from the width, not from the rate.
        if let sdrk_blocks::Error::OutOfRange { .. } = e {
            d.code = DiagCode::OutOfRange;
        }
    }
    fn build(
        cfg: &SubcarrierDemapCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        let config = cfg.view();
        Ok(if config.output == DemapOutput::Lanes {
            Box::new(LanesNode::new(SubcarrierDemapLanesBlock::new(
                &config, cfg.width, st,
            )?))
        } else {
            Box::new(StreamPacketsNode::new(SubcarrierDemapBlock::new(
                &config, cfg.width, st,
            )?))
        })
    }
}

// ----------------------------------------------------------- subcarrier_map

/// The configuration of `subcarrier_map` with lists of its own.
#[derive(Debug, Clone)]
pub(crate) struct SubcarrierMapCfg {
    config: SubcarrierMapConfig<'static>,
    active: Vec<CarrierRange>,
    permutation: PermutationSpec,
}

impl SubcarrierMapCfg {
    fn view(&self) -> SubcarrierMapConfig<'_> {
        SubcarrierMapConfig {
            active: &self.active,
            permutation: self.permutation.view(),
            ..self.config
        }
    }
}

pub(crate) struct SubcarrierMapKind;

impl Kind for SubcarrierMapKind {
    type Cfg = SubcarrierMapCfg;

    const KIND: &'static str = "subcarrier_map";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SubcarrierMapCfg {
        SubcarrierMapCfg {
            config: SubcarrierMapConfig::default(),
            active: Vec::new(),
            permutation: PermutationSpec::None,
        }
    }
    fn set(cfg: &mut SubcarrierMapCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(
        cfg: &mut SubcarrierMapCfg,
        name: &str,
        value: Structured,
    ) -> BlockResult<()> {
        match (name, value) {
            ("active", Structured::Ranges(v)) => cfg.active = v,
            ("permutation", Structured::Permutation(v)) => cfg.permutation = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    fn plan(
        cfg: &SubcarrierMapCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("subcarrier_map needs c32 samples"));
        }
        let config = cfg.view();
        // The constructor checks the permutation on the table it computes.
        let block = SubcarrierMapBlock::new(&config, &mut VecStorage)?;
        let carriers = block.carriers();
        Ok(Figures {
            rate_out: SubcarrierMapBlock::<VecStorage>::rate_out(&config, rate)?,
            memory_bytes: SubcarrierMapBlock::<VecStorage>::storage_bytes(&config)?,
            // One table lookup and copy per value, and the zeros of the step.
            cost: 1.0 + block.width() as f64 / carriers as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: carriers,
            output: PortKind::Lanes {
                elem: PortType::C32,
                width: block.width(),
                frame: Some(config.frame_len).filter(|&n| n > 0),
            },
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        ToLanesKind::adjust(e, d);
    }
    fn build(
        cfg: &SubcarrierMapCfg,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(LanesNode::new(SubcarrierMapBlock::new(
            &cfg.view(),
            st,
        )?)))
    }
}

// --------------------------------------------------------------- ofdm_demod

/// The configuration of `ofdm_demod` with lists of its own.
#[derive(Debug, Clone)]
pub(crate) struct OfdmDemodCfg {
    config: OfdmDemodConfig<'static>,
    frame: Vec<FrameSegment>,
    active: Vec<CarrierRange>,
    permutation: PermutationSpec,
}

impl OfdmDemodCfg {
    fn view(&self) -> OfdmDemodConfig<'_> {
        let OfdmDemodConfig {
            to_lanes,
            subcarrier_demap,
            ..
        } = self.config;
        OfdmDemodConfig {
            to_lanes: ToLanesConfig {
                frame: &self.frame,
                ..to_lanes
            },
            subcarrier_demap: SubcarrierDemapConfig {
                active: &self.active,
                permutation: self.permutation.view(),
                ..subcarrier_demap
            },
            ..self.config
        }
    }
}

pub(crate) struct OfdmDemodKind;

impl Kind for OfdmDemodKind {
    type Cfg = OfdmDemodCfg;

    const KIND: &'static str = "ofdm_demod";
    fn kernels() -> &'static [&'static str] {
        &["fft"]
    }
    /// `differential_detect` with `equalize` `differential`, and the kernel that `symbol_demap`
    /// calls with the same parameters.
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        let differential = params.get("equalize").and_then(Value::as_str) != Some("none");
        let soft_bits = !SymbolDemapKind::kernels_for(params).is_empty();
        match (differential, soft_bits) {
            (true, true) => &["fft", "differential_detect", "qam_soft_bits"],
            (true, false) => &["fft", "differential_detect"],
            (false, true) => &["fft", "qam_soft_bits"],
            (false, false) => Self::kernels(),
        }
    }
    fn default_cfg() -> OfdmDemodCfg {
        OfdmDemodCfg {
            config: OfdmDemodConfig::default(),
            frame: Vec::new(),
            active: Vec::new(),
            permutation: PermutationSpec::None,
        }
    }
    fn set(cfg: &mut OfdmDemodCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(cfg: &mut OfdmDemodCfg, name: &str, value: Structured) -> BlockResult<()> {
        match (name, value) {
            ("frame", Structured::Segments(v)) => cfg.frame = v,
            ("active", Structured::Ranges(v)) => cfg.active = v,
            ("permutation", Structured::Permutation(v)) => cfg.permutation = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    /// One per symbol.
    fn packet_rate(cfg: &OfdmDemodCfg, rate: Rate) -> BlockResult<Option<Rate>> {
        let symbol = cfg.config.to_lanes.symbol_len();
        Ok(Some(rate.scale(Ratio::new(1, symbol as u64)?)?))
    }
    fn plan(
        cfg: &OfdmDemodCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("ofdm_demod needs c32 samples"));
        }
        let config = cfg.view();
        // The constructor checks the permutation on the table it computes.
        let block = OfdmDemodBlock::new(&config, rate, &mut VecStorage)?;
        let n = config.to_lanes.fft_size;
        // The transform, the products of the differential, and the active carriers.
        let mut symbol = transform_cost(n);
        if config.equalize == OfdmEqualize::Differential {
            symbol += 4.0 * n as f64;
        }
        let carriers = config.subcarrier_demap.carriers(n)? as f64;
        symbol += carriers * (1.0 + demap_cost(config.symbol_demap.constellation));
        Ok(Figures {
            rate_out: OfdmDemodBlock::<VecStorage>::rate_out(&config, rate)?,
            memory_bytes: OfdmDemodBlock::<VecStorage>::storage_bytes(&config)?,
            // One copy per sample, and the work of a symbol over its samples.
            cost: 1.0 + symbol / config.to_lanes.symbol_len() as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: block.min_input(),
            output: stream(PortType::F32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        ToLanesKind::adjust(e, d);
    }
    fn build(
        cfg: &OfdmDemodCfg,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamPacketsNode::new(OfdmDemodBlock::new(
            &cfg.view(),
            rate,
            st,
        )?)))
    }
}

// ----------------------------------------------------------------- ofdm_mod

/// The configuration of `ofdm_mod` with lists of its own.
#[derive(Debug, Clone)]
pub(crate) struct OfdmModCfg {
    config: OfdmModConfig<'static>,
    frame: Vec<FrameSegment>,
    reference: Vec<C32>,
    active: Vec<CarrierRange>,
    permutation: PermutationSpec,
}

impl OfdmModCfg {
    fn view(&self) -> OfdmModConfig<'_> {
        let OfdmModConfig {
            subcarrier_map,
            differential_mod,
            from_lanes,
            ..
        } = self.config;
        OfdmModConfig {
            subcarrier_map: SubcarrierMapConfig {
                active: &self.active,
                permutation: self.permutation.view(),
                ..subcarrier_map
            },
            differential_mod: DifferentialModConfig {
                reference: &self.reference,
                ..differential_mod
            },
            from_lanes: FromLanesConfig {
                frame: &self.frame,
                ..from_lanes
            },
            ..self.config
        }
    }
}

pub(crate) struct OfdmModKind;

impl Kind for OfdmModKind {
    type Cfg = OfdmModCfg;

    const KIND: &'static str = "ofdm_mod";
    fn kernels() -> &'static [&'static str] {
        &["fft"]
    }
    /// `differential_encode` with `modulation` `differential`, and the kernels of the edges of
    /// `from_lanes`.
    fn kernels_for(params: &Map<String, Value>) -> &'static [&'static str] {
        let differential = params.get("modulation").and_then(Value::as_str) != Some("coherent");
        match (differential, has_window(params)) {
            (true, true) => &["fft", "differential_encode", "window", "add"],
            (true, false) => &["fft", "differential_encode"],
            (false, true) => &["fft", "window", "add"],
            (false, false) => Self::kernels(),
        }
    }
    fn default_cfg() -> OfdmModCfg {
        OfdmModCfg {
            config: OfdmModConfig::default(),
            frame: Vec::new(),
            reference: Vec::new(),
            active: Vec::new(),
            permutation: PermutationSpec::None,
        }
    }
    fn set(cfg: &mut OfdmModCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(cfg: &mut OfdmModCfg, name: &str, value: Structured) -> BlockResult<()> {
        match (name, value) {
            ("frame", Structured::Segments(v)) => cfg.frame = v,
            ("reference", Structured::Complex(v)) => cfg.reference = v,
            ("active", Structured::Ranges(v)) => cfg.active = v,
            ("permutation", Structured::Permutation(v)) => cfg.permutation = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    fn plan(cfg: &OfdmModCfg, input: PortType, rate: Rate, _p: Precision) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("ofdm_mod needs real f32 soft bits"));
        }
        let config = cfg.view();
        // The constructor checks the permutation on the table it computes.
        let block = OfdmModBlock::new(&config, rate, &mut VecStorage)?;
        let bits = block.min_input();
        let n = config.from_lanes.fft_size;
        // The points on their carriers and the zeros of the step, the products of the
        // differential, the transform and the symbol.
        let points = bits as f64 / config.symbol_map.bits_per_symbol() as f64;
        let mut symbol = 2.0 * points + n as f64;
        if config.modulation == OfdmModulation::Differential {
            symbol += 4.0 * n as f64;
        }
        symbol += transform_cost(n) + symbol_cost(&config.from_lanes);
        Ok(Figures {
            rate_out: OfdmModBlock::<VecStorage>::rate_out(&config, rate)?,
            memory_bytes: OfdmModBlock::<VecStorage>::storage_bytes(&config)?,
            // The work of a symbol over its soft bits.
            cost: symbol / bits as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: bits,
            output: stream(PortType::C32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        ToLanesKind::adjust(e, d);
    }
    fn build(
        cfg: &OfdmModCfg,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(OfdmModBlock::new(
            &cfg.view(),
            rate,
            st,
        )?)))
    }
}

// ---------------------------------------------------------------- ofdm_sync

/// The configuration of `ofdm_sync` with lists of its own.
#[derive(Debug, Clone)]
pub(crate) struct OfdmSyncCfg {
    config: OfdmSyncConfig<'static>,
    frame: Vec<FrameSegment>,
    reference: Vec<C32>,
}

impl OfdmSyncCfg {
    fn view(&self) -> OfdmSyncConfig<'_> {
        OfdmSyncConfig {
            frame: &self.frame,
            reference: &self.reference,
            ..self.config
        }
    }
}

pub(crate) struct OfdmSyncKind;

impl Kind for OfdmSyncKind {
    type Cfg = OfdmSyncCfg;

    const KIND: &'static str = "ofdm_sync";
    fn kernels() -> &'static [&'static str] {
        &[
            "rotate",
            "resample",
            "mag_sq",
            "moving_sum",
            "differential_detect",
            "dot_complex",
            "fft",
            "mul",
        ]
    }
    fn default_cfg() -> OfdmSyncCfg {
        OfdmSyncCfg {
            config: OfdmSyncConfig::default(),
            frame: Vec::new(),
            reference: Vec::new(),
        }
    }
    fn set(cfg: &mut OfdmSyncCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(cfg: &mut OfdmSyncCfg, name: &str, value: Structured) -> BlockResult<()> {
        match (name, value) {
            ("frame", Structured::Segments(v)) => cfg.frame = v,
            ("reference", Structured::Complex(v)) => cfg.reference = v,
            _ => return Err(sdrk_blocks::Error::WrongParamType),
        }
        Ok(())
    }
    /// One per frame.
    fn packet_rate(cfg: &OfdmSyncCfg, rate: Rate) -> BlockResult<Option<Rate>> {
        let frame = cfg.view().frame_len().max(1);
        Ok(Some(rate.scale(Ratio::new(1, frame as u64)?)?))
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn plan(cfg: &OfdmSyncCfg, input: PortType, rate: Rate, p: Precision) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("ofdm_sync needs c32 samples"));
        }
        let config = cfg.view();
        let block = OfdmSyncBlock::new(&config, rate, &mut VecStorage)?;
        let resample = ResampleKind::plan(&OfdmSyncConfig::resample(rate), input, rate, p)?;
        let n = config.fft_size;
        // Per frame the guard correlation of its symbols and the analysis of the reference: two
        // transforms, the integer search and the products of the channel and the clock.
        let shifts = 2 * config.max_integer_offset + 1;
        let frame = config.symbols() as f64 * config.guard_len as f64
            + 2.0 * transform_cost(n)
            + (shifts * n) as f64
            + 12.0 * n as f64;
        Ok(Figures {
            rate_out: OfdmSyncBlock::<VecStorage>::rate_out(&config, rate)?,
            memory_bytes: OfdmSyncBlock::<VecStorage>::storage_bytes(&config, rate)?,
            // The rotation, the resampler and the work of a frame over its samples.
            cost: 4.0 + resample.cost + frame / config.frame_len() as f64,
            taps: resample.taps,
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::C32),
        })
    }
    fn adjust(e: &sdrk_blocks::Error, d: &mut Diagnostic) {
        ToLanesKind::adjust(e, d);
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &OfdmSyncCfg,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamPacketsNode::new(OfdmSyncBlock::new(
            &cfg.view(),
            rate,
            st,
        )?)))
    }
}

// --------------------------------------------------------------- moving_sum

pub(crate) struct MovingSumKind;

impl Kind for MovingSumKind {
    type Cfg = MovingSumConfig;

    const KIND: &'static str = "moving_sum";
    fn kernels() -> &'static [&'static str] {
        &["moving_sum"]
    }
    fn default_cfg() -> MovingSumConfig {
        MovingSumConfig::default()
    }
    fn set(cfg: &mut MovingSumConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &MovingSumConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        let (memory_bytes, delay) = match input {
            PortType::C32 => {
                let b = MovingSumBlock::<C32, _>::new(cfg, &mut VecStorage)?;
                (
                    MovingSumBlock::<C32, VecStorage>::storage_bytes(cfg)?,
                    b.timing().delay,
                )
            }
            PortType::F32 => {
                let b = MovingSumBlock::<f32, _>::new(cfg, &mut VecStorage)?;
                (
                    MovingSumBlock::<f32, VecStorage>::storage_bytes(cfg)?,
                    b.timing().delay,
                )
            }
            _ => return Err(mismatch("moving_sum needs c32 or f32 samples")),
        };
        Ok(Figures {
            rate_out: MovingSumBlock::<f32, VecStorage>::rate_out(cfg, rate)?,
            memory_bytes,
            // Two additions per sample and one for the segment starts, per component.
            cost: if input == PortType::C32 { 6.0 } else { 3.0 },
            taps: 0,
            delay,
            min_input: cfg.decimation,
            output: stream(input),
        })
    }
    fn build(
        cfg: &MovingSumConfig,
        input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(if input == PortType::F32 {
            Box::new(StreamNode::new(MovingSumBlock::<f32, _>::new(cfg, st)?))
        } else {
            Box::new(StreamNode::new(MovingSumBlock::<C32, _>::new(cfg, st)?))
        })
    }
}

// ---------------------------------------------------------------- band_pulse_detect

/// The configuration of `band_pulse_detect` with the width of its input.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BandPulseDetectCfg {
    config: BandPulseDetectConfig,
    width: usize,
}

pub(crate) struct BandPulseDetectKind;

impl Kind for BandPulseDetectKind {
    type Cfg = BandPulseDetectCfg;

    const KIND: &'static str = "band_pulse_detect";
    fn kernels() -> &'static [&'static str] {
        &["mag"]
    }
    fn default_cfg() -> BandPulseDetectCfg {
        BandPulseDetectCfg {
            config: BandPulseDetectConfig::default(),
            width: 0,
        }
    }
    fn set(cfg: &mut BandPulseDetectCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn input_width(cfg: &mut BandPulseDetectCfg, width: usize) -> BlockResult<()> {
        cfg.width = width;
        Ok(())
    }
    fn plan(
        cfg: &BandPulseDetectCfg,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if !input.is_lanes() {
            return Err(mismatch("band_pulse_detect needs a lane stream"));
        }
        // A step rate below 100 kHz is `Unsupported`, which the factory reports as
        // `rate_unsupported` at the node.
        let (c, m) = (&cfg.config, cfg.width);
        Ok(Figures {
            // The packet stream gets the nominal rate `rate * max_per_input` (M / 16 per step).
            rate_out: BandPulseDetectBlock::<VecStorage>::rate_out(c, rate, m)?,
            memory_bytes: BandPulseDetectBlock::<VecStorage>::storage_bytes(c, m)?,
            // 12 per lane value, the magnitude, the envelope low-pass, the noise
            // tracker and the trigger of every lane, plus the detectors of the busy lanes.
            cost: 12.0 * m as f64,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &BandPulseDetectCfg,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(BandPulseDetectBlock::new(
            &cfg.config,
            rate,
            cfg.width,
            st,
        )?)))
    }
}

// ------------------------------------------------------------------ adsb_parse

pub(crate) struct AdsbParseKind;

impl Kind for AdsbParseKind {
    type Cfg = AdsbParseConfig;

    const KIND: &'static str = "adsb_parse";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> AdsbParseConfig {
        AdsbParseConfig::default()
    }
    fn set(cfg: &mut AdsbParseConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &AdsbParseConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch("adsb_parse needs the frames of adsb_decode"));
        }
        let block = AdsbParseBlock::<VecStorage>::new(cfg, &mut VecStorage)?;
        Ok(Figures {
            // At most one message per frame: the nominal packet rate stays the same.
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: AdsbParseBlock::<VecStorage>::storage_bytes(cfg)?,
            // The parse and the JSON text per frame, counted at the nominal packet rate
            // (B-adsb_parse-1).
            cost: 60.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &AdsbParseConfig,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(AdsbParseBlock::new(cfg, st)?)))
    }
}

/// The configuration of `field_demux` with a list of its own.
#[derive(Debug, Clone)]
pub(crate) struct FieldDemuxCfg {
    config: FieldDemuxConfig<'static>,
    fields: Vec<FieldSpec>,
}

impl FieldDemuxCfg {
    /// Calls `f` with the configuration on the list.
    fn with<T>(&self, f: impl FnOnce(&FieldDemuxConfig<'_>) -> T) -> T {
        let fields: Vec<_> = self.fields.iter().map(FieldSpec::view).collect();
        f(&FieldDemuxConfig {
            fields: &fields,
            ..self.config
        })
    }
}

// ------------------------------------------------------------- field_demux

pub(crate) struct FieldDemuxKind;

impl Kind for FieldDemuxKind {
    type Cfg = FieldDemuxCfg;

    const KIND: &'static str = "field_demux";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> FieldDemuxCfg {
        FieldDemuxCfg {
            config: FieldDemuxConfig::default(),
            fields: Vec::new(),
        }
    }
    fn set(cfg: &mut FieldDemuxCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(cfg: &mut FieldDemuxCfg, name: &str, value: Structured) -> BlockResult<()> {
        let ("fields", Structured::Fields(v)) = (name, value) else {
            return Err(sdrk_blocks::Error::WrongParamType);
        };
        cfg.fields = v;
        Ok(())
    }
    fn plan(
        cfg: &FieldDemuxCfg,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let _ = p;
        if input != PortType::F32 {
            return Err(mismatch("field_demux needs f32 soft bits"));
        }
        cfg.with(|c| {
            Ok(Figures {
                rate_out: c.rate_out(rate)?,
                memory_bytes: FieldDemuxBlock::<VecStorage>::storage_bytes(c)?,
                // One compare and one copy per soft bit.
                cost: 1.0,
                taps: 0,
                delay: Delay::ZERO,
                min_input: c.period,
                output: stream(PortType::F32),
            })
        })
    }
    fn build(
        cfg: &FieldDemuxCfg,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        let _ = rate;
        let block = cfg.with(|c| FieldDemuxBlock::new(c, st))?;
        Ok(Box::new(ClockedNode::new(block)))
    }
}

// ---------------------------------------------------------- bitfield_parse

pub(crate) struct BitfieldParseKind;

impl Kind for BitfieldParseKind {
    type Cfg = BitfieldParseConfig;

    const KIND: &'static str = "bitfield_parse";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> BitfieldParseConfig {
        BitfieldParseConfig::default()
    }
    fn set(cfg: &mut BitfieldParseConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &BitfieldParseConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let _ = p;
        if input != PortType::Packets {
            return Err(mismatch("bitfield_parse needs packets"));
        }
        let block = BitfieldParseBlock::new(cfg, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: BitfieldParseBlock::<VecStorage>::storage_bytes(cfg)?,
            // The walk over a table and its texts, counted at the nominal packet rate.
            cost: 500.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &BitfieldParseConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        let _ = rate;
        Ok(Box::new(PacketOutNode::new(BitfieldParseBlock::new(
            cfg, st,
        )?)))
    }
}

/// The configuration of `frame_clock` with a list of its own.
#[derive(Debug, Clone)]
pub(crate) struct FrameClockCfg {
    config: FrameClockConfig<'static>,
    counters: Vec<CounterSpec>,
}

impl FrameClockCfg {
    /// Calls `f` with the configuration on the list.
    fn with<T>(&self, f: impl FnOnce(&FrameClockConfig<'_>) -> T) -> T {
        let counters: Vec<_> = self.counters.iter().map(CounterSpec::view).collect();
        f(&FrameClockConfig {
            counters: &counters,
            ..self.config
        })
    }
}

// ------------------------------------------------------------- frame_clock

pub(crate) struct FrameClockKind;

impl Kind for FrameClockKind {
    type Cfg = FrameClockCfg;

    const KIND: &'static str = "frame_clock";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> FrameClockCfg {
        FrameClockCfg {
            config: FrameClockConfig::default(),
            counters: Vec::new(),
        }
    }
    fn set(cfg: &mut FrameClockCfg, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.config.set(name, value)
    }
    fn set_structured(cfg: &mut FrameClockCfg, name: &str, value: Structured) -> BlockResult<()> {
        let ("counters", Structured::Counters(v)) = (name, value) else {
            return Err(sdrk_blocks::Error::WrongParamType);
        };
        cfg.counters = v;
        Ok(())
    }
    fn plan(
        cfg: &FrameClockCfg,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let _ = p;
        if input != PortType::Packets {
            return Err(mismatch("frame_clock needs packets"));
        }
        let block = cfg.with(|c| FrameClockBlock::new(c, &mut VecStorage))?;
        let memory_bytes = cfg.with(FrameClockBlock::<VecStorage>::storage_bytes)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes,
            // The grid and a text, counted at the nominal packet rate.
            cost: 20.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &FrameClockCfg,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        let _ = rate;
        let block = cfg.with(|c| FrameClockBlock::new(c, st))?;
        Ok(Box::new(PacketOutNode::new(block)))
    }
}

// ---------------------------------------------------------- dab_fic_decode

pub(crate) struct DabFicDecodeKind;

impl Kind for DabFicDecodeKind {
    type Cfg = DabFicDecodeConfig;

    const KIND: &'static str = "dab_fic_decode";
    fn kernels() -> &'static [&'static str] {
        &["viterbi", "convert_out_real"]
    }
    fn default_cfg() -> DabFicDecodeConfig {
        DabFicDecodeConfig::default()
    }
    fn set(cfg: &mut DabFicDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn plan(
        cfg: &DabFicDecodeConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        let _ = p;
        if input != PortType::F32 {
            return Err(mismatch("dab_fic_decode needs f32 soft bits"));
        }
        let block = DabFicDecodeBlock::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: DabFicDecodeBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The cut of a frame, and the decoder on the 4 % of it that are the FIC.
            cost: 1.0 + 16.0 * 0.04,
            taps: 0,
            delay: block.timing().delay,
            min_input: block.min_input(),
            output: stream(PortType::Packets),
        })
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &DabFicDecodeConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(ClockedNode::new(DabFicDecodeBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// --------------------------------------------------------------- dab_demod

pub(crate) struct DabDemodKind;

/// The node of `dab_demod`: the block, which has the size of a composite one, goes to the heap in a
/// frame of its own, so that the callers stay below the limit of R061.
#[allow(
    clippy::large_stack_frames,
    reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
)]
#[inline(never)]
fn dab_demod_node(
    cfg: &DabDemodConfig,
    rate: Rate,
    st: &mut VecStorage,
) -> BlockResult<Box<dyn Node>> {
    DabDemodBlock::new(cfg, rate, st)
        .map(|block| Box::new(StreamPacketsNode::new(block)) as Box<dyn Node>)
}

/// The delay and the `min_input` of the block, in a frame of its own like [`dab_demod_node`].
#[inline(never)]
fn dab_demod_figures(cfg: &DabDemodConfig, rate: Rate) -> BlockResult<(Delay, usize)> {
    DabDemodBlock::new(cfg, rate, &mut VecStorage)
        .map(|block| (block.timing().delay, block.min_input()))
}

impl Kind for DabDemodKind {
    type Cfg = DabDemodConfig;

    const KIND: &'static str = "dab_demod";
    fn kernels() -> &'static [&'static str] {
        &[
            "rotate",
            "resample",
            "mag_sq",
            "moving_sum",
            "differential_detect",
            "dot_complex",
            "fft",
            "mul",
            "qam_soft_bits",
            "viterbi",
            "convert_out_real",
        ]
    }
    fn default_cfg() -> DabDemodConfig {
        DabDemodConfig::default()
    }
    fn set(cfg: &mut DabDemodConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    /// The start of a frame and the most texts of its fast information channel.
    fn packet_rate(cfg: &DabDemodConfig, rate: Rate) -> BlockResult<Option<Rate>> {
        let texts = 1 + if cfg.fic { DAB_FIC_TEXTS_MAX } else { 0 };
        let ratio = Ratio::new(texts as u64, cfg.sync.frame_len().max(1) as u64)?;
        Ok(Some(rate.scale(ratio)?))
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn plan(
        cfg: &DabDemodConfig,
        input: PortType,
        rate: Rate,
        p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::C32 {
            return Err(mismatch("dab_demod needs c32 samples"));
        }
        let (delay, min_input) = dab_demod_figures(cfg, rate)?;
        let sync = OfdmSyncCfg {
            config: cfg.sync,
            frame: cfg.sync.frame.to_vec(),
            reference: cfg.sync.reference.to_vec(),
        };
        let sync = OfdmSyncKind::plan(&sync, input, rate, p)?;
        // The transform and the soft bits of a symbol over its samples, and the FIC.
        let n = cfg.sync.fft_size;
        let symbol = transform_cost(n) + 4.0 * n as f64;
        let fic = if cfg.fic { 1.0 } else { 0.0 };
        Ok(Figures {
            rate_out: cfg.rate_out(rate)?,
            memory_bytes: DabDemodBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            cost: sync.cost + 4.0 + symbol / (n + cfg.sync.guard_len) as f64 + fic,
            taps: sync.taps,
            delay,
            min_input,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &DabDemodConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        dab_demod_node(cfg, rate, st)
    }
}

// ------------------------------------------------------------------ sensor_decode

pub(crate) struct SensorDecodeKind;

impl Kind for SensorDecodeKind {
    type Cfg = SensorDecodeConfig;

    const KIND: &'static str = "sensor_decode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SensorDecodeConfig {
        SensorDecodeConfig::default()
    }
    fn set(cfg: &mut SensorDecodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SensorDecodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch(
                "sensor_decode needs the pulse trains of band_pulse_detect",
            ));
        }
        let block = SensorDecodeBlock::<VecStorage>::new(cfg, &mut VecStorage)?;
        Ok(Figures {
            // The packet stream gets the nominal rate `rate * max_per_input` (4 readings per
            // train at most, an upper bound).
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: SensorDecodeBlock::<VecStorage>::storage_bytes(cfg)?,
            // 50 per pulse train; the estimate counts every nominal packet.
            cost: 50.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &SensorDecodeConfig,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(SensorDecodeBlock::new(
            cfg, st,
        )?)))
    }
}

// ------------------------------------------------------------------ sensor_encode

pub(crate) struct SensorEncodeKind;

impl Kind for SensorEncodeKind {
    type Cfg = SensorEncodeConfig;

    const KIND: &'static str = "sensor_encode";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> SensorEncodeConfig {
        SensorEncodeConfig::default()
    }
    fn set(cfg: &mut SensorEncodeConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &SensorEncodeConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::Packets {
            return Err(mismatch(
                "sensor_encode needs the JSON text packets of readings",
            ));
        }
        let block = SensorEncodeBlock::<VecStorage>::new(cfg, &mut VecStorage)?;
        Ok(Figures {
            // The packet stream gets the nominal rate `rate * max_per_input` (at most 40
            // packets per reading, an upper bound, B-sensor_encode-1).
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: SensorEncodeBlock::<VecStorage>::storage_bytes(cfg)?,
            // 200 per reading plus 1 per pair; the estimate counts every nominal packet
            // (B-sensor_encode-1).
            cost: 200.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &SensorEncodeConfig,
        _input: PortType,
        _rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(SensorEncodeBlock::new(
            cfg, st,
        )?)))
    }
}

// ----------------------------------------------------------------------- pulse_key

pub(crate) struct PulseKeyKind;

impl Kind for PulseKeyKind {
    type Cfg = PulseKeyConfig;

    const KIND: &'static str = "pulse_key";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> PulseKeyConfig {
        PulseKeyConfig::default()
    }
    fn set(cfg: &mut PulseKeyConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PulseKeyConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("pulse_key needs an f32 stream as its clock"));
        }
        Ok(Figures {
            rate_out: PulseKeyBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: PulseKeyBlock::<VecStorage>::storage_bytes(cfg)?,
            // One compare and one store per sample (B-pulse_key-1).
            cost: 2.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &PulseKeyConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(ClockedNode::new(PulseKeyBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// --------------------------------------------------------------------- puncture, depuncture

pub(crate) struct PunctureKind;

impl Kind for PunctureKind {
    type Cfg = PunctureConfig;

    const KIND: &'static str = "puncture";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> PunctureConfig {
        PunctureConfig::default()
    }
    fn set(cfg: &mut PunctureConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PunctureConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("puncture needs f32 mother-code bits"));
        }
        Ok(Figures {
            rate_out: PunctureBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: PunctureBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The pattern bit, the copy and the step of the cursor per mother bit.
            cost: 3.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &PunctureConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(PunctureBlock::new(
            cfg, rate, st,
        )?)))
    }
}

pub(crate) struct DepunctureKind;

impl Kind for DepunctureKind {
    type Cfg = PunctureConfig;

    const KIND: &'static str = "depuncture";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> PunctureConfig {
        PunctureConfig::default()
    }
    fn set(cfg: &mut PunctureConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &PunctureConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("depuncture needs f32 soft bits"));
        }
        Ok(Figures {
            rate_out: DepunctureBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: DepunctureBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The pattern bit, the copy or the erasure and the step of the cursor per mother bit,
            // up to 4 mother bits per received one.
            cost: 12.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    fn build(
        cfg: &PunctureConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(DepunctureBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------ bit_interleave, bit_deinterleave

pub(crate) struct BitInterleaveKind;

impl Kind for BitInterleaveKind {
    type Cfg = BitInterleaveConfig;

    const KIND: &'static str = "bit_interleave";
    fn kernels() -> &'static [&'static str] {
        &["convert_out_real"]
    }
    fn default_cfg() -> BitInterleaveConfig {
        BitInterleaveConfig::default()
    }
    fn set(cfg: &mut BitInterleaveConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &BitInterleaveConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("bit_interleave needs f32 soft bits"));
        }
        cfg.validate()?;
        Ok(Figures {
            rate_out: BitInterleaveBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: BitInterleaveBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The quantiser, the exchange with the line and the step of the branch per value.
            cost: 4.0,
            taps: 0,
            delay: Delay::new(cfg.delay(false) as u64, 1)?,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &BitInterleaveConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(BitInterleaveBlock::new(
            cfg, rate, st,
        )?)))
    }
}

pub(crate) struct BitDeinterleaveKind;

impl Kind for BitDeinterleaveKind {
    type Cfg = BitInterleaveConfig;

    const KIND: &'static str = "bit_deinterleave";
    fn kernels() -> &'static [&'static str] {
        &["convert_out_real"]
    }
    fn default_cfg() -> BitInterleaveConfig {
        BitInterleaveConfig::default()
    }
    fn set(cfg: &mut BitInterleaveConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &BitInterleaveConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("bit_deinterleave needs f32 soft bits"));
        }
        cfg.validate()?;
        Ok(Figures {
            rate_out: BitDeinterleaveBlock::<VecStorage>::rate_out(cfg, rate)?,
            memory_bytes: BitDeinterleaveBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The quantiser, the exchange with the line and the step of the branch per value.
            cost: 4.0,
            taps: 0,
            delay: Delay::new(cfg.delay(true) as u64, 1)?,
            min_input: 1,
            output: stream(PortType::F32),
        })
    }
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the block and the node separately; the real frame is small"
    )]
    fn build(
        cfg: &BitInterleaveConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(StreamNode::new(BitDeinterleaveBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------------------------------ viterbi

pub(crate) struct ViterbiKind;

impl Kind for ViterbiKind {
    type Cfg = ViterbiConfig;

    const KIND: &'static str = "viterbi";
    fn kernels() -> &'static [&'static str] {
        &["viterbi", "convert_out_real"]
    }
    fn default_cfg() -> ViterbiConfig {
        ViterbiConfig::default()
    }
    fn set(cfg: &mut ViterbiConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &ViterbiConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 {
            return Err(mismatch("viterbi needs f32 soft bits"));
        }
        cfg.validate()?;
        let code = cfg.code.code()?;
        let block = ViterbiBlock::<VecStorage>::new(cfg, rate, &mut VecStorage)?;
        Ok(Figures {
            rate_out: rate.scale(block.timing().ratio)?,
            memory_bytes: ViterbiBlock::<VecStorage>::storage_bytes(cfg, rate)?,
            // The add-compare-select of every state per step, shared by the n soft bits of the
            // step, and the traceback and the re-encoding.
            cost: code.states() as f64 / code.outputs() as f64 + 4.0,
            taps: 0,
            delay: Delay::ZERO,
            min_input: cfg.block_bits,
            output: stream(PortType::Packets),
        })
    }
    fn build(
        cfg: &ViterbiConfig,
        _input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(Box::new(PacketOutNode::new(ViterbiBlock::new(
            cfg, rate, st,
        )?)))
    }
}

// ------------------------------------------------------ additive_scramble, additive_descramble

/// The figures of the additive scramblers: no storage, the rate and the type of the input; 9
/// register steps and an `xor` per byte, one step and a select per soft bit.
fn additive_figures(rate: Rate, input: PortType) -> Figures {
    Figures {
        rate_out: rate,
        memory_bytes: 0,
        cost: if input == PortType::Packets {
            100.0
        } else {
            3.0
        },
        taps: 0,
        delay: Delay::ZERO,
        min_input: 1,
        output: stream(input),
    }
}

pub(crate) struct AdditiveScrambleKind;

impl Kind for AdditiveScrambleKind {
    type Cfg = AdditiveScrambleConfig;

    const KIND: &'static str = "additive_scramble";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> AdditiveScrambleConfig {
        AdditiveScrambleConfig::default()
    }
    fn set(cfg: &mut AdditiveScrambleConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &AdditiveScrambleConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 && input != PortType::Packets {
            return Err(mismatch(
                "additive_scramble needs byte packets or f32 soft bits",
            ));
        }
        cfg.validate()?;
        Ok(additive_figures(rate, input))
    }
    fn build(
        cfg: &AdditiveScrambleConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(if input == PortType::Packets {
            Box::new(PacketOutNode::new(AdditiveScrambleBlock::new(
                cfg, rate, st,
            )?))
        } else {
            Box::new(StreamNode::new(AdditiveScrambleRealBlock::new(
                cfg, rate, st,
            )?))
        })
    }
}

pub(crate) struct AdditiveDescrambleKind;

impl Kind for AdditiveDescrambleKind {
    type Cfg = AdditiveScrambleConfig;

    const KIND: &'static str = "additive_descramble";
    fn kernels() -> &'static [&'static str] {
        &[]
    }
    fn default_cfg() -> AdditiveScrambleConfig {
        AdditiveScrambleConfig::default()
    }
    fn set(cfg: &mut AdditiveScrambleConfig, name: &str, value: ParamValue) -> BlockResult<()> {
        cfg.set(name, value)
    }
    fn plan(
        cfg: &AdditiveScrambleConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
    ) -> BlockResult<Figures> {
        if input != PortType::F32 && input != PortType::Packets {
            return Err(mismatch(
                "additive_descramble needs byte packets or f32 soft bits",
            ));
        }
        cfg.validate()?;
        Ok(additive_figures(rate, input))
    }
    fn build(
        cfg: &AdditiveScrambleConfig,
        input: PortType,
        rate: Rate,
        _p: Precision,
        st: &mut VecStorage,
    ) -> BlockResult<Box<dyn Node>> {
        Ok(if input == PortType::Packets {
            Box::new(PacketOutNode::new(AdditiveDescrambleBlock::new(
                cfg, rate, st,
            )?))
        } else {
            Box::new(StreamNode::new(AdditiveDescrambleRealBlock::new(
                cfg, rate, st,
            )?))
        })
    }
}
