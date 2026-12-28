//! `ofdm_demod`: synchronised OFDM samples to soft bits, the composite `to_lanes` -> `fft` ->
//! `differential_demod` -> `subcarrier_demap` -> `symbol_demap`.

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::Packet;

use super::differential_demod::{DifferentialDemodConfig, DifferentialDemodLanesBlock};
use super::fft::{self, FftBlock, FftConfig};
use super::subcarrier_demap::{
    ACTIVE_PARAM, DemapOutput, PERMUTATION_PARAM, SKIP_DC_PARAM, SubcarrierDemapBlock,
    SubcarrierDemapConfig,
};
use super::symbol_demap::{
    self, BIT_ORDER_PARAM, BitOrder, INVERT_PARAM, PLANAR_BLOCK_PARAM, SymbolDemapBlock,
    SymbolDemapConfig, SymbolDemapConstellation,
};
use super::symbol_map::CONSTELLATION_OPTIONS;
use super::to_lanes::{
    FFT_SIZE_PARAM, FRAME_PARAM, FRAME_START_PARAM, GUARD_LEN_PARAM, GUARD_PARAM, ToLanesBlock,
    ToLanesConfig, WINDOW_OFFSET_PARAM,
};
use super::{PRESET_DAB_MODE1, PRESET_OPTIONS, head, head_mut, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue, check_runtime};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::param_map::{
    ParamMap, Stages, check_composite_param, composite_param, composite_set_param, stage_of,
};
use crate::ports::{Clocked, LanesMut, LanesRef, Packets};
use crate::storage::{Plan, Storage};

/// The configuration of `differential_demod` for `equalize` `differential`.
const DIFFERENTIAL: DifferentialDemodConfig = DifferentialDemodConfig {
    lag: 1,
    reset_on_frame: true,
};

const EQUALIZE_OPTIONS: &[&str] = &["differential", "none"];

/// The `preset` parameter.
pub(crate) const PRESET_PARAM: ParamDesc = ParamDesc {
    name: "preset",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: PRESET_OPTIONS,
        default: 0,
    },
    typical: "dab_mode1 for DAB",
    mutability: Mutability::Build,
    description: "Sets what the presets of to_lanes, subcarrier_demap and symbol_demap set, and \
        equalize: none, or dab_mode1 (DAB transmission mode I at 2.048 MS/s, differential). A \
        parameter given beside it wins.",
};

/// The `equalize` parameter.
pub(crate) const EQUALIZE_PARAM: ParamDesc = ParamDesc {
    name: "equalize",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: EQUALIZE_OPTIONS,
        default: 0,
    },
    typical: "differential",
    mutability: Mutability::Build,
    description: "How the phase of every carrier becomes known: differential (each symbol against \
        the one before it, the first symbol of a frame is only the reference) or none (the \
        carriers as they are).",
};

/// The flat parameter names of `ofdm_demod` and the building blocks they reach: `0` is `to_lanes`,
/// `1` `fft` (its `shift` is `false`, the order that `subcarrier_demap` reads), `2` the structure
/// of the composite, `3` `subcarrier_demap` (its `output` is `stream`) and `4` `symbol_demap`.
/// `differential_demod` has `lag` 1 and `reset_on_frame`, both fixed.
pub const OFDM_DEMOD_PARAMS: ParamMap = ParamMap::new(&[
    ("preset", "2.preset"),
    ("fft_size", "0.fft_size"),
    ("guard", "0.guard"),
    ("guard_len", "0.guard_len"),
    ("frame", "0.frame"),
    ("window_offset", "0.window_offset"),
    ("frame_start", "0.frame_start"),
    ("fft_scale", "1.scale"),
    ("equalize", "2.equalize"),
    ("active", "3.active"),
    ("skip_dc", "3.skip_dc"),
    ("permutation", "3.permutation"),
    ("constellation", "4.constellation"),
    ("soft_scale", "4.scale"),
    ("bit_order", "4.bit_order"),
    ("planar_block", "4.planar_block"),
    ("invert", "4.invert"),
]);

/// Description of the `ofdm_demod` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "ofdm_demod",
    summary: "OFDM demodulator: synchronised samples to the soft bits of the active carriers.",
    details: "A composite of to_lanes (cuts the stream into symbols, drops the guard intervals and \
        follows the frame), fft, differential_demod (equalize differential: every symbol against \
        the one before it, the first symbol of a frame is the reference and gives no bits; \
        equalize none leaves it out), subcarrier_demap (the active carriers in the order of the \
        frequency interleaver) and symbol_demap (soft bits, above 0 is a 1), with their \
        parameters. The input is synchronised: frame_start names the sample at which a frame \
        starts, and a synchroniser writes it while the block runs. Every symbol gives its active \
        carriers times the bits per symbol of the constellation as soft bits. The output tags \
        sends a packet per frame (without a frame, one per symbol): its index is the first soft \
        bit of the first symbol with bits, its data the tag of that symbol as four bytes, the \
        least significant first (bit 31 frame start, bits 0 to 15 the index of the symbol in the \
        frame). Delay 0. The preset dab_mode1 demodulates DAB transmission mode I: 75 symbols of \
        3072 soft bits per frame of 96 ms.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "Complex baseband at the sample rate of the transmission, synchronised in \
            time and frequency.",
    }],
    outputs: &[
        PortDesc {
            name: "out",
            types: &[PortType::F32],
            description: "Soft bits, symbol by symbol; above 0 is a 1.",
        },
        PortDesc {
            name: "tags",
            types: &[PortType::Packets],
            description: "One packet per frame: the index of its first soft bit, and the tag of \
                the symbol.",
        },
    ],
    params: &[
        PRESET_PARAM,
        FFT_SIZE_PARAM,
        GUARD_PARAM,
        GUARD_LEN_PARAM,
        FRAME_PARAM,
        WINDOW_OFFSET_PARAM,
        FRAME_START_PARAM,
        ParamDesc {
            name: "fft_scale",
            ..fft::SCALE_PARAM
        },
        EQUALIZE_PARAM,
        ACTIVE_PARAM,
        SKIP_DC_PARAM,
        PERMUTATION_PARAM,
        ParamDesc {
            name: "constellation",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: CONSTELLATION_OPTIONS,
                default: 0,
            },
            typical: "qpsk with equalize differential",
            mutability: Mutability::Build,
            description: "The symbol alphabet of the carriers behind equalize: bpsk (1 bit), qpsk \
                (2 bits), 8psk (3 bits) or the square QAM qam16 to qam1024 (4 to 10 bits), as in \
                symbol_demap.",
        },
        ParamDesc {
            name: "soft_scale",
            ..symbol_demap::SCALE_PARAM
        },
        BIT_ORDER_PARAM,
        PLANAR_BLOCK_PARAM,
        INVERT_PARAM,
    ],
    required: &[],
};

/// The equalisation of [`OfdmDemodBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum OfdmEqualize {
    /// Every symbol against the one before it; the first symbol of a frame is only a reference.
    #[default]
    Differential,
    /// The carriers as they are.
    None,
}

impl OfdmEqualize {
    const fn index(self) -> u16 {
        match self {
            Self::Differential => 0,
            Self::None => 1,
        }
    }
}

/// Configuration of [`OfdmDemodBlock`]: those of its building blocks. `fft.shift` and
/// `subcarrier_demap.output` are replaced by `false` and `stream`.
///
/// ```
/// use sdrk_blocks::{OfdmDemodConfig, OfdmEqualize, ParamValue};
/// use sdrk_kernels::Rate;
/// let mut cfg = OfdmDemodConfig::dab_mode1();
/// assert_eq!((cfg.to_lanes.fft_size, cfg.equalize), (2048, OfdmEqualize::Differential));
/// cfg.set("window_offset", ParamValue::I64(-252))?;
/// cfg.set("soft_scale", ParamValue::F64(0.5))?;
/// assert_eq!((cfg.to_lanes.window_offset, cfg.symbol_demap.scale), (-252, 0.5));
/// // 75 symbols of 3072 soft bits in 196 608 samples.
/// assert_eq!(cfg.rate_out(Rate::hz(2_048_000)?)?, Rate::hz(2_400_000)?);
/// // No default for the size of a symbol.
/// assert!(OfdmDemodConfig::default().validate().is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OfdmDemodConfig<'a> {
    /// The symbols and the frame.
    pub to_lanes: ToLanesConfig<'a>,
    /// The factor of the transform.
    pub fft: FftConfig,
    /// The equalisation.
    pub equalize: OfdmEqualize,
    /// The active carriers and their order.
    pub subcarrier_demap: SubcarrierDemapConfig<'a>,
    /// The mapping of the carriers to soft bits.
    pub symbol_demap: SymbolDemapConfig,
}

impl OfdmDemodConfig<'_> {
    /// DAB transmission mode I at 2.048 MS/s (the preset `dab_mode1`).
    pub fn dab_mode1() -> Self {
        Self {
            to_lanes: ToLanesConfig::dab_mode1(),
            fft: FftConfig::default(),
            equalize: OfdmEqualize::Differential,
            subcarrier_demap: SubcarrierDemapConfig::dab_mode1(),
            symbol_demap: SymbolDemapConfig::dab_mode1(),
        }
    }

    fn fft(&self) -> FftConfig {
        FftConfig {
            shift: false,
            ..self.fft
        }
    }

    fn carriers(&self) -> SubcarrierDemapConfig<'_> {
        SubcarrierDemapConfig {
            output: DemapOutput::Stream,
            ..self.subcarrier_demap
        }
    }

    /// The symbols of a frame that are only a reference.
    fn references(&self) -> u64 {
        u64::from(self.equalize == OfdmEqualize::Differential && !self.to_lanes.frame.is_empty())
    }

    /// The active carriers of a symbol.
    fn active(&self) -> Result<usize> {
        match self.carriers().carriers(self.to_lanes.fft_size) {
            // The width is the checked fft size; only the lcg asks for another.
            Err(Error::InvalidParameter { name: "width", .. }) => Err(Error::InvalidParameter {
                name: "permutation",
                reason: "the modulus of the lcg is the fft size",
            }),
            other => other,
        }
    }

    /// Soft bits per symbol.
    fn step_bits(&self) -> Result<usize> {
        let k = self.active()?;
        Ok(k.saturating_mul(self.symbol_demap.constellation.bits_per_symbol()))
    }

    /// Soft bits per input sample.
    fn ratio(&self) -> Result<Ratio> {
        let (len, kept) = self.to_lanes.period();
        let symbols = kept.saturating_sub(self.references());
        Ok(Ratio::new(
            symbols.saturating_mul(self.step_bits()? as u64),
            len,
        )?)
    }

    /// Checks the building blocks and that they fit together.
    ///
    /// # Errors
    /// As [`ToLanesConfig::validate`], [`SubcarrierDemapConfig::validate`] for `fft_size` lanes and
    /// [`SymbolDemapConfig::validate`]; `InvalidParameter` for a frame with one kept symbol beside
    /// `equalize` `differential` (`frame`), for a constellation of real symbols (`constellation`)
    /// and for a `planar_block` that does not divide the active carriers (`planar_block`).
    pub fn validate(&self) -> Result<()> {
        let invalid = |name, reason| Err(Error::InvalidParameter { name, reason });
        self.to_lanes.validate()?;
        if self.to_lanes.period().1 <= self.references() {
            return invalid(
                "frame",
                "differential needs a symbol behind the reference symbol of a frame",
            );
        }
        let k = self.active()?;
        self.symbol_demap.validate()?;
        if self.symbol_demap.constellation.input_type() != PortType::C32 {
            return invalid("constellation", "the carriers of OFDM are complex");
        }
        if self.symbol_demap.bit_order == BitOrder::Planar
            && self.symbol_demap.constellation == SymbolDemapConstellation::Qpsk
            && !k.is_multiple_of(self.symbol_demap.planar_block)
        {
            return invalid(
                "planar_block",
                "the planar blocks divide the active carriers of a symbol",
            );
        }
        Ok(())
    }

    /// The rate of the soft bits: `rate_in` times the soft bits of a frame divided by its length.
    ///
    /// # Errors
    /// As [`OfdmDemodConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(&self, rate_in: Rate) -> Result<Rate> {
        self.validate()?;
        Ok(rate_in.scale(self.ratio()?)?)
    }

    /// Sets a parameter by its flat name ([`OFDM_DEMOD_PARAMS`]); checks kind and range. `preset`
    /// `dab_mode1` sets the parameters it names, `none` changes nothing. `frame`, `active` and
    /// `permutation` are structured parameters (`WrongParamType`): assign the fields.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        DESCRIPTION
            .param(name)
            .ok_or(Error::UnknownParameter)?
            .check(&value)?;
        match OFDM_DEMOD_PARAMS.path(name).and_then(|p| p.split_once('.')) {
            Some(("0", n)) => self.to_lanes.set(n, value),
            Some(("1", n)) => self.fft.set(n, value),
            Some(("2", "preset")) => {
                if value.as_choice()? == PRESET_DAB_MODE1 {
                    self.to_lanes.set(name, value)?;
                    self.subcarrier_demap.set(name, value)?;
                    self.symbol_demap.set(name, value)?;
                    self.equalize = OfdmEqualize::Differential;
                }
                Ok(())
            }
            Some(("2", "equalize")) => {
                self.equalize = if value.as_choice()? == OfdmEqualize::None.index() {
                    OfdmEqualize::None
                } else {
                    OfdmEqualize::Differential
                };
                Ok(())
            }
            Some(("3", n)) => self.subcarrier_demap.set(n, value),
            Some(("4", n)) => self.symbol_demap.set(n, value),
            _ => unknown(),
        }
    }

    /// Current value of a parameter by its flat name; `preset` is the preset whose values the
    /// configuration holds.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for the structured parameters.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match OFDM_DEMOD_PARAMS.path(name).and_then(|p| p.split_once('.')) {
            Some(("0", n)) => self.to_lanes.get(n),
            Some(("1", n)) => self.fft.get(n),
            Some(("2", "preset")) => {
                let dab = ParamValue::Choice(PRESET_DAB_MODE1);
                let held = self.equalize == OfdmEqualize::Differential
                    && self.to_lanes.get(name)? == dab
                    && self.subcarrier_demap.get(name)? == dab
                    && self.symbol_demap.get(name)? == dab;
                Ok(if held { dab } else { ParamValue::Choice(0) })
            }
            Some(("2", "equalize")) => Ok(ParamValue::Choice(self.equalize.index())),
            Some(("3", n)) => self.subcarrier_demap.get(n),
            Some(("4", n)) => self.symbol_demap.get(n),
            _ => unknown(),
        }
    }
}

/// Where the symbol in progress stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// No complete symbol.
    None,
    /// Its carriers are in the first or, without equalisation, the second step buffer.
    Equalised,
    /// The active carriers from this one on wait for `symbol_demap`.
    Gathered(usize),
}

/// OFDM demodulator: `C32` in, `f32` soft bits out, with the tag packets of `subcarrier_demap`
/// counted in soft bits.
///
/// A composite block: it drives [`ToLanesBlock`], [`FftBlock`], [`DifferentialDemodLanesBlock`]
/// (`lag` 1, `reset_on_frame`; left out for `equalize` `none`), [`SubcarrierDemapBlock`] and
/// [`SymbolDemapBlock`] one symbol at a time and equals their chain. The sample that completes a
/// symbol stays in the input until the last soft bit of the symbol is written, so nothing waits
/// in the block. Storage: that of the building blocks, two steps of `fft_size` samples and the
/// active carriers of one.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, OfdmDemodBlock, OfdmDemodConfig, Packet};
/// use sdrk_kernels::{C32, Rate};
/// let cfg = OfdmDemodConfig::dab_mode1();
/// let rate = Rate::hz(2_048_000)?;
/// let mut mem = vec![0u8; OfdmDemodBlock::<ArenaStorage<'_>>::storage_bytes(&cfg)? + 15];
/// let mut demod = OfdmDemodBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // The null symbol, the phase reference symbol and one symbol of data.
/// let input = vec![C32::default(); 2656 + 2 * 2552];
/// let (mut bits, mut tags) = (vec![0.0; 3072], [Packet::default(); 1]);
/// let p = demod.process(&input, (&mut bits, &mut tags))?;
/// assert_eq!((p.consumed, p.produced, demod.produced_packets()), (input.len(), 3072, 1));
/// assert_eq!((tags[0].index, tags[0].data()), (0, &[1, 0, 0, 0x80][..]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct OfdmDemodBlock<S: Storage> {
    cut: ToLanesBlock<S>,
    fft: FftBlock<S>,
    differential: Option<DifferentialDemodLanesBlock<S>>,
    gather: SubcarrierDemapBlock<S>,
    demap: SymbolDemapBlock<C32, S>,
    /// Two steps.
    a: S::Buf<C32>,
    b: S::Buf<C32>,
    /// The active carriers of a step.
    carriers: S::Buf<C32>,
    preset: u16,
    ratio: Ratio,
    kind: RatioKind,
    min_input: usize,
    step: Step,
    /// The tag of the symbol in progress.
    tag: u32,
    packets: usize,
}

impl<S: Storage> core::fmt::Debug for OfdmDemodBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OfdmDemodBlock")
            .field("to_lanes", &self.cut)
            .field("subcarrier_demap", &self.gather)
            .field("symbol_demap", &self.demap)
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> OfdmDemodBlock<S> {
    /// Creates the block for an input at `rate_in`.
    ///
    /// # Errors
    /// As [`OfdmDemodConfig::validate`]; `InvalidParameter` (`permutation`) for a permutation that
    /// does not name every active carrier once; `Storage` if the storage is too small.
    pub fn new(config: &OfdmDemodConfig<'_>, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let n = config.to_lanes.fft_size;
        let cut = ToLanesBlock::new(&config.to_lanes, storage)?;
        let fft = FftBlock::new(&config.fft(), n, storage)?;
        let differential = match config.equalize {
            OfdmEqualize::Differential => {
                Some(DifferentialDemodLanesBlock::new(&DIFFERENTIAL, n, storage)?)
            }
            OfdmEqualize::None => None,
        };
        let demap = SymbolDemapBlock::new(&config.symbol_demap, rate_in, storage)?;
        let a = storage.alloc::<C32>(n)?;
        let b = storage.alloc::<C32>(n)?;
        let carriers = storage.alloc::<C32>(config.carriers().carriers(n)?)?;
        let gather = SubcarrierDemapBlock::new(&config.carriers(), n, storage)?;
        // The symbol behind a reference symbol may need a second run of dropped samples.
        let symbols = 1 + usize::try_from(config.references()).unwrap_or(0);
        Ok(Self {
            preset: config.get("preset")?.as_choice()?,
            ratio: config.ratio()?,
            kind: cut.timing().kind,
            min_input: cut.min_input().saturating_mul(symbols),
            cut,
            fft,
            differential,
            gather,
            demap,
            a,
            b,
            carriers,
            step: Step::None,
            tag: 0,
            packets: 0,
        })
    }

    /// Bytes of storage that [`OfdmDemodBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// As [`OfdmDemodConfig::validate`].
    pub fn storage_bytes(config: &OfdmDemodConfig<'_>) -> Result<usize> {
        config.validate()?;
        let n = config.to_lanes.fft_size;
        let rate = Rate::hz(1)?;
        let carriers = config.carriers();
        let mut plan = Plan::default();
        // Every part but the last one, the table of `subcarrier_demap`, is a multiple of 4 bytes.
        plan.add::<u8>(ToLanesBlock::<S>::storage_bytes(&config.to_lanes)?)?;
        plan.add::<u8>(FftBlock::<S>::storage_bytes(n)?)?;
        if config.equalize == OfdmEqualize::Differential {
            plan.add::<u8>(DifferentialDemodLanesBlock::<S>::storage_bytes(
                &DIFFERENTIAL,
                n,
            )?)?;
        }
        plan.add::<u8>(SymbolDemapBlock::<C32, S>::storage_bytes(
            &config.symbol_demap,
            rate,
        )?)?;
        plan.add::<C32>(n)?;
        plan.add::<C32>(n)?;
        plan.add::<C32>(carriers.carriers(n)?)?;
        plan.add::<u8>(SubcarrierDemapBlock::<S>::storage_bytes(&carriers, n)?)?;
        Ok(plan.bytes())
    }

    /// The rate of the soft bits ([`OfdmDemodConfig::rate_out`]).
    ///
    /// # Errors
    /// As [`OfdmDemodConfig::rate_out`].
    pub fn rate_out(config: &OfdmDemodConfig<'_>, rate_in: Rate) -> Result<Rate> {
        config.rate_out(rate_in)
    }

    /// The number of input samples read since the construction or the last reset: the smallest
    /// `frame_start` that is not yet in the past.
    pub fn position(&self) -> u64 {
        self.cut.position()
    }

    /// The soft bits of a carrier.
    fn bits(&self) -> u64 {
        self.demap.config().constellation.bits_per_symbol() as u64
    }

    /// Reads `input` up to the end of a symbol and returns the samples consumed. The sample that
    /// completes a symbol with bits is read but not counted: it stays in the input until they are
    /// written.
    fn next_symbol(&mut self, input: &[C32]) -> Result<usize> {
        let width = self.fft.width();
        // Without room for a step, up to the sample that completes one.
        let full = LanesMut::new(&mut [], &mut [], width)?;
        let n = self.cut.process(input, full)?.consumed;
        let rest = tail(input, n)?;
        let last = head(rest, rest.len().min(1))?;
        let mut tag = [0];
        let step = LanesMut::new(self.a.as_mut(), &mut tag, width)?;
        if self.cut.process(last, step)?.produced == 0 {
            return Ok(n);
        }
        [self.tag] = tag;
        if self.equalise()? {
            self.step = Step::Equalised;
            Ok(n)
        } else {
            Ok(n + 1)
        }
    }

    /// Transforms and equalises the step that `to_lanes` wrote to the first buffer. Whether it has
    /// bits: a reference symbol has none.
    fn equalise(&mut self) -> Result<bool> {
        let n = self.fft.width();
        let mut tags = [self.tag];
        let mut out = [0];
        self.fft.process(
            LanesRef::new(self.a.as_ref(), &tags, n)?,
            LanesMut::new(self.b.as_mut(), &mut out, n)?,
        )?;
        let Some(differential) = &mut self.differential else {
            return Ok(true);
        };
        let p = differential.process(
            LanesRef::new(self.b.as_ref(), &out, n)?,
            LanesMut::new(self.a.as_mut(), &mut tags, n)?,
        )?;
        [self.tag] = tags;
        Ok(p.produced > 0)
    }

    /// Gathers the carriers of the step in progress and sends its packet into the first of `tags`;
    /// `false` if the packet has no room.
    fn gather(&mut self, tags: &mut [Packet]) -> Result<bool> {
        let step = if self.differential.is_some() {
            self.a.as_ref()
        } else {
            self.b.as_ref()
        };
        let tag = [self.tag];
        let step = LanesRef::new(step, &tag, self.fft.width())?;
        let p = self
            .gather
            .process(step, (self.carriers.as_mut(), &mut *tags))?;
        let sent = self.gather.produced_packets();
        let bits = self.bits();
        for packet in head_mut(tags, sent)? {
            packet.index = packet.index.saturating_mul(bits);
        }
        self.packets += sent;
        Ok(p.consumed > 0)
    }
}

impl<S: Storage> Block for OfdmDemodBlock<S> {
    type In = C32;
    type Out = Clocked<f32, Packets>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: (&mut [f32], &mut [Packet])) -> Result<Progress> {
        self.packets = 0;
        let (out, tags) = output;
        let (mut consumed, mut produced) = (0, 0);
        // The sample that completed the symbol in progress is still the first of the input.
        while consumed < input.len() {
            match self.step {
                Step::None => consumed += self.next_symbol(tail(input, consumed)?)?,
                Step::Equalised => {
                    let room = tail_mut(tags, self.packets)?;
                    if produced == out.len() || !self.gather(room)? {
                        break;
                    }
                    self.step = Step::Gathered(0);
                }
                Step::Gathered(at) => {
                    let waiting = tail(self.carriers.as_ref(), at)?;
                    let p = self.demap.process(waiting, tail_mut(out, produced)?)?;
                    produced += p.produced;
                    if p.consumed == waiting.len() {
                        self.step = Step::None;
                        consumed += 1;
                    } else {
                        self.step = Step::Gathered(at + p.consumed);
                        break;
                    }
                }
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: self.ratio,
            kind: self.kind,
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.cut.reset();
        self.fft.reset();
        if let Some(d) = &mut self.differential {
            d.reset();
        }
        self.gather.reset();
        self.demap.reset();
        self.step = Step::None;
        self.packets = 0;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        composite_set_param(self, name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        composite_param(self, name)
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        check_composite_param(self, name, value)
    }

    fn min_input(&self) -> usize {
        self.min_input
    }

    /// The soft bits of the symbols before the first one that holds sample `rel_in`, without the
    /// reference symbols.
    fn map_index(&self, rel_in: u64) -> u64 {
        let steps = self.cut.map_steps(rel_in);
        let references = if self.differential.is_some() {
            steps.starts
        } else {
            0
        };
        (steps.all.saturating_sub(references))
            .saturating_mul(self.gather.carriers() as u64)
            .saturating_mul(self.bits())
    }

    fn produced_packets(&self) -> usize {
        self.packets
    }
}

impl<S: Storage> Stages for OfdmDemodBlock<S> {
    const PARAMS: ParamMap = OFDM_DEMOD_PARAMS;

    fn stage_param(&self, path: &str) -> Result<ParamValue> {
        match stage_of(path)? {
            ("0", n) => self.cut.param(n),
            ("1", n) => self.fft.param(n),
            ("2", "preset") => Ok(ParamValue::Choice(self.preset)),
            ("2", "equalize") => Ok(ParamValue::Choice(
                if self.differential.is_some() {
                    OfdmEqualize::Differential
                } else {
                    OfdmEqualize::None
                }
                .index(),
            )),
            ("3", n) => self.gather.param(n),
            ("4", n) => self.demap.param(n),
            _ => unknown(),
        }
    }

    fn check_stage_param(&self, path: &str, value: &ParamValue) -> Result<()> {
        match stage_of(path)? {
            ("0", n) => self.cut.check_param(n, value),
            ("1", n) => self.fft.check_param(n, value),
            ("2", "preset") => check_runtime(&PRESET_PARAM, value),
            ("2", "equalize") => check_runtime(&EQUALIZE_PARAM, value),
            ("3", n) => self.gather.check_param(n, value),
            ("4", n) => self.demap.check_param(n, value),
            _ => unknown(),
        }
    }

    fn set_stage_param(&mut self, path: &str, value: ParamValue) -> Result<()> {
        match stage_of(path)? {
            ("0", n) => self.cut.set_param(n, value),
            ("1", n) => self.fft.set_param(n, value),
            ("2", _) => Err(Error::ReadOnlyParameter),
            ("3", n) => self.gather.set_param(n, value),
            ("4", n) => self.demap.set_param(n, value),
            _ => unknown(),
        }
    }
}
