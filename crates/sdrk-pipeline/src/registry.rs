//! The block registry: kinds, factories and the entry points of validation and build.

use std::any::Any;
use std::collections::BTreeMap;

use sdrk_blocks::{BlockDescription, LaneElem, PortType, all_descriptions};
use sdrk_kernels::{Delay, Rate};
use serde_json::{Map, Value};

use crate::analysis;
use crate::error::{Error, Result};
use crate::kinds::{
    AddKind, AdditiveDescrambleKind, AdditiveScrambleKind, AdsbDecodeKind, AdsbParseKind, AfcKind,
    AgcKind, AmDemodKind, AmModKind, AutoNotchKind, BandPulseDetectKind, BiquadKind,
    BitDeinterleaveKind, BitDescrambleKind, BitInterleaveKind, BitScrambleKind, BitfieldParseKind,
    BurstDetectKind, CarrierEstimateKind, ChannelSelectKind, ChannelizeKind,
    ConstellationStatsKind, ConvertKind, ConvertOutKind, CorrelateKind, CostasKind, DabDemodKind,
    DabFicDecodeKind, DcBlockKind, DdcKind, DecimateKind, DeemphasisKind, DelayKind,
    DepunctureKind, DifferentialDemodKind, DifferentialModKind, DucKind, EmissionDetectKind,
    EqualizeKind, Factory, FftKind, FieldDemuxKind, FirKind, FmDemodKind, FmModKind,
    FmStereoDemodKind, FmStereoModKind, FmStereoRdsModKind, FrameClockKind, FrameDecodeKind,
    FrameEncodeKind, FromLanesKind, FskDemodKind, FskModKind, HalfbandDecimateKind, HdlcDecodeKind,
    HdlcEncodeKind, HistogramKind, IfftKind, ImagPartKind, InterpolateKind, IntervalStatsKind,
    IqOffsetKind, Kind, MagKind, MakeComplexKind, MorseDecodeKind, MorseEncodeKind, MovingSumKind,
    MulKind, NcoKind, NoiseBlankKind, NoiseFloorKind, NoiseKind, OfdmDemodKind, OfdmModKind,
    OfdmSyncKind, OokDemodKind, OokModKind, PreemphLimitKind, PskDemodKind, PskModKind,
    PulseKeyKind, PulseMatchKind, PulseShapeKind, PunctureKind, QamAcquireKind, QamDemodKind,
    QamFrameDecodeKind, QamFrameEncodeKind, QamModKind, QuadDemodKind, RdsDecodeKind, RdsDemodKind,
    RdsEncodeKind, RealPartKind, RealToIqKind, ResampleKind, RotateKind, ScaleKind, ScrambleKind,
    SensorDecodeKind, SensorEncodeKind, SignalStatsKind, SnrEstimateKind, SpectrumHoldKind,
    SpectrumKind, SpectrumReduceKind, SpectrumSmoothKind, SquelchKind, SsbDemodKind, SsbModKind,
    StereoMatrixKind, StereoPllKind, SubcarrierDemapKind, SubcarrierMapKind, SymbolDemapKind,
    SymbolMapKind, SymbolRateEstimateKind, SymbolSyncKind, ToComplexKind, ToLanesKind, ViterbiKind,
};
use crate::model::{PipelineSpec, PortName, Precision};
use crate::node::Node;
use crate::runner::Pipeline;
use crate::storage::VecStorage;
use crate::validate::{Diagnostic, Report};

/// What a node produces (and what arrives at a node): a stream of one sample type, frames of
/// `f32` values or a lane stream (M streams side by side).
///
/// ```
/// use sdrk_blocks::PortType;
/// use sdrk_pipeline::PortKind;
/// assert_ne!(PortKind::Stream(PortType::C32), PortKind::Frames { len: 1024 });
/// let lanes = PortKind::Lanes { elem: PortType::C32, width: 16, frame: None };
/// assert_ne!(lanes, PortKind::Stream(PortType::C32));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortKind {
    /// A stream of the given sample type.
    Stream(PortType),
    /// Frames of `len` `f32` values.
    Frames {
        /// Number of values in a frame.
        len: usize,
    },
    /// A lane stream: time steps of `width` values of `elem` (`C32` in this version). Rates,
    /// delays, buffer sizes and counts of a lane stream are in time steps.
    Lanes {
        /// The element type of every lane.
        elem: PortType,
        /// Number of lanes (values per time step).
        width: usize,
        /// The time steps of a frame, if the producer cuts its input into frames of a fixed
        /// length and marks the first step of each one in its tag; the first step after a
        /// start or a reset begins a frame.
        frame: Option<usize>,
    },
}

/// True if a port that accepts `types` takes `input`. A lane port matches a lane stream of
/// the same element whatever the names of their width parameters (no port requires a width
/// in this version); a frame port matches frames whatever the name of its length parameter
/// (the analysis checks the length itself against the feeding node).
pub(crate) fn port_accepts(types: &[PortType], input: PortType) -> bool {
    types.iter().any(|t| match (*t, input) {
        (PortType::Lanes { elem: a, .. }, PortType::Lanes { elem: b, .. }) => a == b,
        (PortType::Frame { .. }, PortType::Frame { .. }) => true,
        (a, b) => a == b,
    })
}

/// The port type that stands for `kind` at the input of a node: the sample type of a stream,
/// [`PortType::Lanes`] (with no width parameter) for a lane stream, [`PortType::Frame`] (with no
/// length parameter) for frames; `None` for lanes of an element that has no lane type.
pub(crate) fn input_port_type(kind: PortKind) -> Option<PortType> {
    match kind {
        PortKind::Stream(t) => Some(t),
        PortKind::Lanes { elem, .. } => LaneElem::of(elem).map(|elem| PortType::Lanes {
            elem,
            width_param: "",
        }),
        PortKind::Frames { .. } => Some(PortType::Frame { len_param: "" }),
    }
}

/// An input port of a block kind: its name in the flow (`a` or `b`) and the port types it
/// accepts.
///
/// The ports come from the description of the block: the first input of the description is
/// port `a`, the second (the two-input kinds `add`, `mul`, `make_complex` and `stereo_pll`) is
/// port `b`.
///
/// ```
/// use sdrk_blocks::PortType;
/// use sdrk_pipeline::{PortName, Registry};
/// let registry = Registry::standard();
/// let ports = registry.factory("stereo_pll").unwrap().inputs();
/// assert_eq!(ports.len(), 2);
/// assert_eq!(ports[1].name, PortName::B);
/// assert!(ports[1].accepts.contains(&PortType::F32));
/// assert_eq!(registry.factory("ddc").unwrap().inputs().len(), 1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortInfo {
    /// The name of the port in the flow.
    pub name: PortName,
    /// The port types the port accepts.
    pub accepts: &'static [PortType],
}

/// The result of checking the parameters of one node: the figures the build needs and the
/// parsed configuration (opaque).
///
/// ```
/// use sdrk_kernels::Rate;
/// use sdrk_blocks::PortType;
/// use sdrk_pipeline::{PortKind, Precision, Registry};
/// let registry = Registry::standard();
/// let factory = registry.factory("ddc").unwrap();
/// let params = serde_json::json!({ "decimation": 10 });
/// let input = PortKind::Stream(PortType::C32);
/// let checked = factory
///     .check(params.as_object().unwrap(), input, Rate::hz(2_400_000)?, Precision::F32)
///     .unwrap();
/// assert_eq!(checked.rate_out, Rate::hz(240_000)?);
/// assert!(checked.cost > 0.0);
/// # Ok::<(), sdrk_kernels::Error>(())
/// ```
pub struct Checked {
    /// Output rate of the node.
    pub rate_out: Rate,
    /// Bytes of block storage (`storage_bytes`).
    pub memory_bytes: usize,
    /// Estimated multiply-accumulates per input sample of the node.
    pub cost: f64,
    /// What the node produces.
    pub output: PortKind,
    /// Number of filter taps the node uses (0 if it has none); limited by
    /// `Limits::max_taps_per_node`.
    pub taps: usize,
    /// Group delay in input samples of the node.
    pub delay: Delay,
    /// Smallest input count that is guaranteed to produce an output (sizes the buffers).
    pub min_input: usize,
    /// The most packets per second that the node writes to the second output of its description,
    /// beside the samples of `output` (`tags` of `subcarrier_demap`); `None` without packets there.
    pub packet_rate: Option<Rate>,
    pub(crate) config: Box<dyn Any + Send + Sync>,
}

impl core::fmt::Debug for Checked {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Checked")
            .field("rate_out", &self.rate_out)
            .field("memory_bytes", &self.memory_bytes)
            .field("cost", &self.cost)
            .field("output", &self.output)
            .field("taps", &self.taps)
            .field("delay", &self.delay)
            .field("min_input", &self.min_input)
            .field("packet_rate", &self.packet_rate)
            .finish_non_exhaustive()
    }
}

/// Creates the nodes of one block kind.
pub trait BlockFactory: Send + Sync {
    /// The description of the block kind.
    fn description(&self) -> &'static BlockDescription;
    /// Parses the params (already JSON-checked) into a config and validates it for this input
    /// rate and precision. `input` is what arrives at port `a` of this node: a stream (its
    /// sample type lets `resample` choose the complex or the real block) or a lane stream (its
    /// width is the width of the reading block). The paths of the diagnostics are relative to
    /// the node, e.g. `params.frequency_hz`; an empty path means the node itself.
    fn check(
        &self,
        params: &Map<String, Value>,
        input: PortKind,
        rate_in: Rate,
        precision: Precision,
    ) -> Result<Checked, Vec<Diagnostic>>;
    /// The input ports of the kind, `a` first. A one-input kind has the port `a` only.
    fn inputs(&self) -> Vec<PortInfo> {
        self.description()
            .inputs
            .iter()
            .zip([PortName::A, PortName::B])
            .map(|(port, name)| PortInfo {
                name,
                accepts: port.types,
            })
            .collect()
    }
    /// Names of the kernels the block calls (used by backend preferences in a later milestone).
    fn kernels(&self) -> &'static [&'static str];
    /// Names of the kernels a node with these params calls, for the backend check of
    /// `backend.require` and `backend.prefer`. The default is [`BlockFactory::kernels`]; a kind
    /// whose kernels depend on a parameter (`psk_demod` with `variant` `offset`)
    /// overrides it. The params are the raw ones of the node; an invalid value falls back to
    /// the default list (the params check reports it).
    fn kernels_for(&self, params: &Map<String, Value>) -> &'static [&'static str] {
        let _ = params;
        self.kernels()
    }
    /// Builds the node from a checked configuration.
    fn build(
        &self,
        checked: &Checked,
        storage: &mut VecStorage,
    ) -> Result<Box<dyn Node>, Diagnostic>;
}

/// Limits that `validate` and `build` enforce.
///
/// ```
/// use sdrk_pipeline::Limits;
/// let l = Limits::default();
/// assert_eq!(l.max_nodes, 256);
/// assert_eq!(l.max_taps_per_node, 16_383);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// Most nodes (automatic ones included). Default 256.
    pub max_nodes: usize,
    /// Most bytes of memory (buffers, queues and block storage). Default 256 MiB.
    pub max_memory_bytes: usize,
    /// Largest estimated multiply-accumulates per pipeline input sample. Default infinite.
    pub max_cost_per_input_sample: f64,
    /// Most filter taps in one node. Default 16 383.
    pub max_taps_per_node: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_nodes: 256,
            max_memory_bytes: 256 * 1024 * 1024,
            max_cost_per_input_sample: f64::INFINITY,
            max_taps_per_node: 16_383,
        }
    }
}

/// Options of `validate` and `build`.
///
/// ```
/// use sdrk_pipeline::{BuildOptions, Limits};
/// let opts = BuildOptions { limits: Limits { max_nodes: 8, ..Limits::default() } };
/// assert_eq!(opts.limits.max_nodes, 8);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BuildOptions {
    /// The resource limits.
    pub limits: Limits,
}

/// All block kinds that a description can use.
///
/// ```
/// use sdrk_pipeline::Registry;
/// let registry = Registry::standard();
/// assert_eq!(registry.descriptions().count(), 121);
/// assert!(registry.factory("fm_demod").is_some());
/// ```
pub struct Registry {
    factories: BTreeMap<&'static str, Box<dyn BlockFactory>>,
}

impl core::fmt::Debug for Registry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.factories.keys()).finish()
    }
}

/// Adds the factory of kind `K` if `sdrk-blocks` has a description for it.
fn register<K: Kind>(factories: &mut BTreeMap<&'static str, Box<dyn BlockFactory>>) {
    if let Some(desc) = all_descriptions()
        .iter()
        .copied()
        .find(|d| d.kind == K::KIND)
    {
        factories.insert(desc.kind, Factory::<K>::boxed(desc));
    }
}

impl Registry {
    /// A registry with every block of `sdrk-blocks`.
    #[allow(clippy::too_many_lines, reason = "one line per kind")]
    pub fn standard() -> Self {
        let mut factories: BTreeMap<&'static str, Box<dyn BlockFactory>> = BTreeMap::new();
        register::<ConvertKind>(&mut factories);
        register::<ConvertOutKind>(&mut factories);
        register::<ScaleKind>(&mut factories);
        register::<DcBlockKind>(&mut factories);
        register::<FirKind>(&mut factories);
        register::<DdcKind>(&mut factories);
        register::<DucKind>(&mut factories);
        register::<FmDemodKind>(&mut factories);
        register::<FmStereoDemodKind>(&mut factories);
        register::<FmStereoModKind>(&mut factories);
        register::<PreemphLimitKind>(&mut factories);
        register::<QuadDemodKind>(&mut factories);
        register::<DeemphasisKind>(&mut factories);
        register::<RotateKind>(&mut factories);
        register::<DecimateKind>(&mut factories);
        register::<InterpolateKind>(&mut factories);
        register::<MagKind>(&mut factories);
        register::<DelayKind>(&mut factories);
        register::<FmModKind>(&mut factories);
        register::<ResampleKind>(&mut factories);
        register::<SpectrumKind>(&mut factories);
        register::<SpectrumReduceKind>(&mut factories);
        register::<SpectrumHoldKind>(&mut factories);
        register::<SpectrumSmoothKind>(&mut factories);
        register::<NoiseFloorKind>(&mut factories);
        register::<EmissionDetectKind>(&mut factories);
        register::<BurstDetectKind>(&mut factories);
        register::<SignalStatsKind>(&mut factories);
        register::<IntervalStatsKind>(&mut factories);
        register::<HistogramKind>(&mut factories);
        register::<SquelchKind>(&mut factories);
        register::<AgcKind>(&mut factories);
        register::<AmDemodKind>(&mut factories);
        register::<SsbDemodKind>(&mut factories);
        register::<BiquadKind>(&mut factories);
        register::<HalfbandDecimateKind>(&mut factories);
        register::<RealToIqKind>(&mut factories);
        register::<ToComplexKind>(&mut factories);
        register::<RealPartKind>(&mut factories);
        register::<ImagPartKind>(&mut factories);
        register::<NcoKind>(&mut factories);
        register::<StereoMatrixKind>(&mut factories);
        register::<AddKind>(&mut factories);
        register::<MulKind>(&mut factories);
        register::<MakeComplexKind>(&mut factories);
        register::<StereoPllKind>(&mut factories);
        register::<NoiseBlankKind>(&mut factories);
        register::<AutoNotchKind>(&mut factories);
        register::<AmModKind>(&mut factories);
        register::<SsbModKind>(&mut factories);
        register::<FrameEncodeKind>(&mut factories);
        register::<FrameDecodeKind>(&mut factories);
        register::<SymbolSyncKind>(&mut factories);
        register::<SymbolDemapKind>(&mut factories);
        register::<FskModKind>(&mut factories);
        register::<FskDemodKind>(&mut factories);
        register::<AfcKind>(&mut factories);
        register::<CostasKind>(&mut factories);
        register::<PskModKind>(&mut factories);
        register::<PskDemodKind>(&mut factories);
        register::<QamModKind>(&mut factories);
        register::<QamDemodKind>(&mut factories);
        register::<RdsDemodKind>(&mut factories);
        register::<RdsDecodeKind>(&mut factories);
        register::<HdlcDecodeKind>(&mut factories);
        register::<HdlcEncodeKind>(&mut factories);
        register::<OokModKind>(&mut factories);
        register::<OokDemodKind>(&mut factories);
        register::<AdsbDecodeKind>(&mut factories);
        register::<EqualizeKind>(&mut factories);
        register::<RdsEncodeKind>(&mut factories);
        register::<FmStereoRdsModKind>(&mut factories);
        register::<MorseEncodeKind>(&mut factories);
        register::<MorseDecodeKind>(&mut factories);
        register::<ChannelizeKind>(&mut factories);
        register::<ChannelSelectKind>(&mut factories);
        register::<ToLanesKind>(&mut factories);
        register::<FftKind>(&mut factories);
        register::<DifferentialDemodKind>(&mut factories);
        register::<SubcarrierDemapKind>(&mut factories);
        register::<OfdmDemodKind>(&mut factories);
        register::<MovingSumKind>(&mut factories);
        register::<SubcarrierMapKind>(&mut factories);
        register::<DifferentialModKind>(&mut factories);
        register::<IfftKind>(&mut factories);
        register::<FromLanesKind>(&mut factories);
        register::<OfdmModKind>(&mut factories);
        register::<OfdmSyncKind>(&mut factories);
        register::<BandPulseDetectKind>(&mut factories);
        register::<AdsbParseKind>(&mut factories);
        register::<BitfieldParseKind>(&mut factories);
        register::<DabDemodKind>(&mut factories);
        register::<DabFicDecodeKind>(&mut factories);
        register::<FieldDemuxKind>(&mut factories);
        register::<FrameClockKind>(&mut factories);
        register::<SensorDecodeKind>(&mut factories);
        register::<SensorEncodeKind>(&mut factories);
        register::<PulseKeyKind>(&mut factories);
        register::<SymbolMapKind>(&mut factories);
        register::<IqOffsetKind>(&mut factories);
        register::<QamAcquireKind>(&mut factories);
        register::<QamFrameEncodeKind>(&mut factories);
        register::<QamFrameDecodeKind>(&mut factories);
        register::<PulseShapeKind>(&mut factories);
        register::<PulseMatchKind>(&mut factories);
        register::<NoiseKind>(&mut factories);
        register::<ScrambleKind>(&mut factories);
        register::<CorrelateKind>(&mut factories);
        register::<BitScrambleKind>(&mut factories);
        register::<BitDescrambleKind>(&mut factories);
        register::<SnrEstimateKind>(&mut factories);
        register::<PunctureKind>(&mut factories);
        register::<DepunctureKind>(&mut factories);
        register::<BitInterleaveKind>(&mut factories);
        register::<BitDeinterleaveKind>(&mut factories);
        register::<ViterbiKind>(&mut factories);
        register::<AdditiveScrambleKind>(&mut factories);
        register::<AdditiveDescrambleKind>(&mut factories);
        register::<SymbolRateEstimateKind>(&mut factories);
        register::<CarrierEstimateKind>(&mut factories);
        register::<ConstellationStatsKind>(&mut factories);
        Self { factories }
    }

    /// Adds a factory (tests of node shapes that no standard kind has yet).
    #[cfg(test)]
    pub(crate) fn insert_factory(&mut self, factory: Box<dyn BlockFactory>) {
        self.factories.insert(factory.description().kind, factory);
    }

    /// The factory of a kind.
    pub fn factory(&self, kind: &str) -> Option<&dyn BlockFactory> {
        self.factories.get(kind).map(|f| &**f)
    }

    /// The descriptions of all registered kinds, sorted by kind.
    pub fn descriptions(&self) -> impl Iterator<Item = &'static BlockDescription> + '_ {
        self.factories.values().map(|f| f.description())
    }

    /// The versioned JSON Schema (draft 2020-12) of the pipeline description.
    pub fn json_schema(&self) -> Value {
        crate::schema::json_schema(self)
    }

    /// Validates a description in two stages (structure, then graph and rates) and reports
    /// every problem found. Nothing is built; the figures of the report are estimates from
    /// the configurations.
    pub fn validate(&self, spec: &PipelineSpec, opts: &BuildOptions) -> Report {
        analysis::analyze(self, spec, opts).report
    }

    /// Parse and validate in one step. Syntax errors, unknown fields and a wrong schema version
    /// become diagnostics (`Syntax` with line and column, `UnknownField`, `SchemaVersion`)
    /// with their path.
    pub fn validate_json(&self, json: &str, opts: &BuildOptions) -> Report {
        match crate::structure::parse(json) {
            Ok(spec) => self.validate(&spec, opts),
            Err(report) => report,
        }
    }

    /// Validates and builds the pipeline. All memory is allocated here.
    ///
    /// # Errors
    /// The report, if validation found errors or a block cannot be built.
    pub fn build(&self, spec: &PipelineSpec, opts: &BuildOptions) -> Result<Pipeline, Report> {
        let analysis = analysis::analyze(self, spec, opts);
        match analysis.plan {
            Some(plan) if analysis.report.errors.is_empty() => {
                crate::build::build(self, spec, plan, analysis.report)
            }
            _ => Err(analysis.report),
        }
    }

    /// Parses, validates and builds a JSON description in one step.
    ///
    /// # Errors
    /// [`Error::Build`] with the report if anything is wrong.
    pub fn build_json(&self, json: &str, opts: &BuildOptions) -> Result<Pipeline> {
        match crate::structure::parse(json) {
            Ok(spec) => self.build(&spec, opts).map_err(Error::Build),
            Err(report) => Err(Error::Build(report)),
        }
    }
}
