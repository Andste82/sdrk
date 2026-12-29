//! `ofdm_mod`: soft bits to OFDM samples, the composite `symbol_map` -> `subcarrier_map` ->
//! `differential_mod` -> `ifft` -> `from_lanes`; the transmit side of `ofdm_demod`.

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};

use super::differential_mod::{
    DifferentialModBlock, DifferentialModConfig, DifferentialStart, REFERENCE_PARAM, References,
    START_PARAM,
};
use super::from_lanes::{FromLanesBlock, FromLanesConfig, SEGMENTS_PARAM, WINDOW_LEN_PARAM};
use super::ifft::{self, IfftBlock, IfftConfig};
use super::subcarrier_demap::{ACTIVE_PARAM, PERMUTATION_PARAM, SKIP_DC_PARAM};
use super::subcarrier_map::{SubcarrierMapBlock, SubcarrierMapConfig};
use super::symbol_demap::{BIT_ORDER_PARAM, BitOrder, PLANAR_BLOCK_PARAM};
use super::symbol_map::{
    CONSTELLATION_OPTIONS, INVERT_PARAM, SymbolMapBlock, SymbolMapConfig, SymbolMapConstellation,
    SymbolMapVariant,
};
use super::to_lanes::{FFT_SIZE_PARAM, GUARD_LEN_PARAM, GUARD_PARAM};
use super::{head, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue, check_runtime};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::param_map::{
    ParamMap, Stages, check_composite_param, composite_param, composite_set_param, stage_of,
};
use crate::ports::{LanesMut, LanesRef};
use crate::storage::{Plan, Storage};

const MODULATION_OPTIONS: &[&str] = &["differential", "coherent"];

/// The `modulation` parameter.
pub(crate) const MODULATION_PARAM: ParamDesc = ParamDesc {
    name: "modulation",
    unit: Unit::None,
    kind: ParamKind::Choice {
        options: MODULATION_OPTIONS,
        default: 0,
    },
    typical: "differential",
    mutability: Mutability::Build,
    description: "How a carrier carries its symbols: differential (each one is the phase step from \
        the OFDM symbol before it) or coherent (the carrier has the value of the symbol).",
};

/// The flat parameter names of `ofdm_mod` and the building blocks they reach: `0` is `symbol_map`
/// (its `differential` is `false` and its `variant` `plain`), `1` `subcarrier_map` (its
/// `frame_len` follows from `frame`), `2` the structure of the composite, `3` `differential_mod`,
/// `4` `ifft` (its `shift` is `false`, the order that `subcarrier_map` writes) and `5`
/// `from_lanes`.
pub const OFDM_MOD_PARAMS: ParamMap = ParamMap::new(&[
    ("fft_size", "5.fft_size"),
    ("fft_size", "1.fft_size"),
    ("guard", "5.guard"),
    ("guard_len", "5.guard_len"),
    ("frame", "5.frame"),
    ("window_len", "5.window_len"),
    ("scale", "4.scale"),
    ("modulation", "2.modulation"),
    ("start", "3.start"),
    ("reference", "3.reference"),
    ("active", "1.active"),
    ("skip_dc", "1.skip_dc"),
    ("permutation", "1.permutation"),
    ("constellation", "0.constellation"),
    ("bit_order", "0.bit_order"),
    ("planar_block", "0.planar_block"),
    ("invert", "0.invert"),
]);

/// Description of the `ofdm_mod` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "ofdm_mod",
    summary: "OFDM modulator: soft bits on the active carriers to the samples of the transmission.",
    details: "A composite of symbol_map (soft bits, above 0 is a 1, to symbols), subcarrier_map (the \
        symbols on the active carriers in the order of the frequency interleaver), \
        differential_mod (modulation differential: every OFDM symbol times the one before it, from \
        the start step of the frame on; modulation coherent leaves it out), ifft and from_lanes \
        (the guard intervals, the silence of the frame and the edges of the symbols), with their \
        parameters. It is the transmit side of ofdm_demod, which gives the bits back with the \
        same parameters. Every OFDM symbol takes its active carriers times the bits per symbol of \
        the constellation as soft bits. With start reference the first kept symbol of every frame \
        is the reference and takes no bits, the symbol that ofdm_demod with equalize differential \
        reads as such; with start ones it carries bits, which that receiver does not give. \
        Without a frame there is one start step, at the first symbol, and that receiver knows no \
        reference: its soft bits of the first symbol say nothing. Modulation differential needs \
        bpsk, qpsk or 8psk, because the magnitudes of a QAM multiply up from symbol to symbol. \
        The samples of a symbol, \
        with the silence and the reference symbol in front of it, come out once its last soft bit \
        is there. Delay 0. resample, rotate or duc bring the signal to the rate and the frequency \
        of the transmitter.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "Soft bits, symbol by symbol; above 0 is a 1.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::C32],
        description: "Complex baseband at the sample rate of the transmission.",
    }],
    params: &[
        FFT_SIZE_PARAM,
        GUARD_PARAM,
        GUARD_LEN_PARAM,
        SEGMENTS_PARAM,
        WINDOW_LEN_PARAM,
        ifft::SCALE_PARAM,
        MODULATION_PARAM,
        START_PARAM,
        REFERENCE_PARAM,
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
            typical: "qpsk with modulation differential",
            mutability: Mutability::Build,
            description: "The symbol alphabet of the carriers: bpsk (1 bit), qpsk (2 bits), 8psk \
                (3 bits) or, with modulation coherent, the square QAM qam16 to qam1024 (4 to 10 \
                bits), as in symbol_map.",
        },
        BIT_ORDER_PARAM,
        PLANAR_BLOCK_PARAM,
        INVERT_PARAM,
    ],
    required: &["fft_size"],
};

/// The modulation of the carriers of [`OfdmModBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum OfdmModulation {
    /// The symbols are the phase steps from one OFDM symbol to the next.
    #[default]
    Differential,
    /// The carriers have the values of the symbols.
    Coherent,
}

impl OfdmModulation {
    const fn index(self) -> u16 {
        match self {
            Self::Differential => 0,
            Self::Coherent => 1,
        }
    }
}

/// Configuration of [`OfdmModBlock`]: those of its building blocks.
///
/// `fft_size` is the one of `from_lanes`; that of `subcarrier_map` and its `frame_len` are
/// replaced by what `from_lanes` says. `differential` and `variant` of `symbol_map` and `shift`
/// of `ifft` are replaced by `false`, `plain` and `false`.
///
/// ```
/// use sdrk_blocks::{
///     CarrierRange, DifferentialModConfig, DifferentialStart, FrameSegment, OfdmModConfig,
///     OfdmModulation, ParamValue, SymbolMapConstellation,
/// };
/// use sdrk_kernels::{C32, Rate};
/// // A null symbol, a reference symbol and one of data, 52 carriers.
/// let symbol = FrameSegment { len: 80, keep: true };
/// let frame = [FrameSegment { len: 100, keep: false }, symbol, symbol];
/// let reference = [C32::new(1.0, 0.0); 64];
/// let mut cfg = OfdmModConfig::default();
/// cfg.set("fft_size", ParamValue::I64(64))?;
/// cfg.set("guard_len", ParamValue::I64(16))?;
/// cfg.set("window_len", ParamValue::I64(4))?;
/// cfg.from_lanes.frame = &frame;
/// cfg.differential_mod =
///     DifferentialModConfig { start: DifferentialStart::Reference, reference: &reference };
/// cfg.subcarrier_map.active = &[CarrierRange { first: -26, last: 26 }];
/// cfg.symbol_map.constellation = SymbolMapConstellation::Qpsk;
/// assert_eq!(cfg.modulation, OfdmModulation::Differential);
/// // 260 samples of 104 soft bits.
/// assert_eq!(cfg.rate_out(Rate::hz(400_000)?)?, Rate::hz(1_000_000)?);
/// // No default for the size of a symbol.
/// assert!(OfdmModConfig::default().validate().is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OfdmModConfig<'a> {
    /// The mapping of the soft bits to symbols.
    pub symbol_map: SymbolMapConfig,
    /// The active carriers and their order.
    pub subcarrier_map: SubcarrierMapConfig<'a>,
    /// The modulation of the carriers.
    pub modulation: OfdmModulation,
    /// The start step of the frames, for `modulation` `differential`.
    pub differential_mod: DifferentialModConfig<'a>,
    /// The factor of the transform.
    pub ifft: IfftConfig,
    /// The symbols, the frame and the edges.
    pub from_lanes: FromLanesConfig<'a>,
}

impl<'a> OfdmModConfig<'a> {
    fn symbols(&self) -> SymbolMapConfig {
        SymbolMapConfig {
            differential: false,
            variant: SymbolMapVariant::Plain,
            ..self.symbol_map
        }
    }

    fn carriers(&self) -> SubcarrierMapConfig<'a> {
        SubcarrierMapConfig {
            fft_size: self.from_lanes.fft_size,
            frame_len: self.steps_per_frame().unwrap_or(0),
            ..self.subcarrier_map
        }
    }

    fn ifft(&self) -> IfftConfig {
        IfftConfig {
            shift: false,
            ..self.ifft
        }
    }

    /// Whether a frame begins with a reference symbol.
    fn has_reference(&self) -> bool {
        self.modulation == OfdmModulation::Differential
            && self.differential_mod.start == DifferentialStart::Reference
    }

    /// The symbols with bits in a frame; `None` without a frame.
    fn steps_per_frame(&self) -> Option<usize> {
        let kept = self.from_lanes.steps_per_frame()?;
        Some(kept.saturating_sub(usize::from(self.has_reference())))
    }

    /// Soft bits per symbol.
    fn step_bits(&self) -> Result<usize> {
        let k = self.carriers().carriers()?;
        Ok(k.saturating_mul(self.symbol_map.bits_per_symbol()))
    }

    /// Output samples per soft bit; without a frame a reference symbol at the start does not count.
    fn ratio(&self) -> Result<Ratio> {
        let (len, steps) = match self.steps_per_frame() {
            Some(steps) => {
                let len = self.from_lanes.frame.iter();
                (len.map(|s| u64::from(s.len)).sum(), steps as u64)
            }
            None => (self.from_lanes.symbol_len() as u64, 1),
        };
        let bits = steps.saturating_mul(self.step_bits()? as u64);
        Ok(Ratio::new(len, bits)?)
    }

    /// Checks the building blocks and that they fit together.
    ///
    /// # Errors
    /// As [`FromLanesConfig::validate`], [`DifferentialModConfig::validate`],
    /// [`SubcarrierMapConfig::validate`] and [`SymbolMapConfig::validate`]; `InvalidParameter` for
    /// `start` `reference` beside `modulation` `coherent` (`start`), for a reference without one
    /// value per lane (`reference`), for a frame whose one kept symbol is the reference (`frame`),
    /// for a QAM beside `modulation` `differential` (`constellation`) and for a `planar_block` that
    /// does not divide the active carriers (`planar_block`).
    pub fn validate(&self) -> Result<()> {
        let invalid = |name, reason| Err(Error::InvalidParameter { name, reason });
        self.from_lanes.validate()?;
        self.differential_mod.validate()?;
        if self.differential_mod.start == DifferentialStart::Reference {
            if self.modulation == OfdmModulation::Coherent {
                return invalid("start", "only modulation differential has a start step");
            }
            if self.differential_mod.reference.len() != self.from_lanes.fft_size {
                return invalid("reference", "the reference has fft_size values");
            }
        }
        if self.steps_per_frame() == Some(0) {
            return invalid(
                "frame",
                "start reference needs a symbol behind the reference symbol of a frame",
            );
        }
        self.carriers().validate()?;
        self.symbols().validate()?;
        if self.modulation == OfdmModulation::Differential
            && !self.symbol_map.constellation.is_psk()
        {
            return invalid(
                "constellation",
                "modulation differential needs bpsk, qpsk or 8psk",
            );
        }
        if self.symbol_map.bit_order == BitOrder::Planar
            && self.symbol_map.constellation == SymbolMapConstellation::Qpsk
            && !self
                .carriers()
                .carriers()?
                .is_multiple_of(self.symbol_map.planar_block)
        {
            return invalid(
                "planar_block",
                "the planar blocks divide the active carriers of a symbol",
            );
        }
        Ok(())
    }

    /// The rate of the samples: `rate_in` times the length of a frame divided by its soft bits.
    ///
    /// # Errors
    /// As [`OfdmModConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(&self, rate_in: Rate) -> Result<Rate> {
        self.validate()?;
        Ok(rate_in.scale(self.ratio()?)?)
    }

    /// Sets a parameter by its flat name ([`OFDM_MOD_PARAMS`]); checks kind and range. `frame`,
    /// `reference`, `active` and `permutation` are structured parameters (`WrongParamType`): assign
    /// the fields.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        DESCRIPTION
            .param(name)
            .ok_or(Error::UnknownParameter)?
            .check(&value)?;
        for path in OFDM_MOD_PARAMS.paths(name) {
            match stage_of(path)? {
                ("0", n) => self.symbol_map.set(n, value)?,
                ("1", n) => self.subcarrier_map.set(n, value)?,
                ("2", "modulation") => {
                    self.modulation = if value.as_choice()? == OfdmModulation::Coherent.index() {
                        OfdmModulation::Coherent
                    } else {
                        OfdmModulation::Differential
                    };
                }
                ("3", n) => self.differential_mod.set(n, value)?,
                ("4", n) => self.ifft.set(n, value)?,
                ("5", n) => self.from_lanes.set(n, value)?,
                _ => return unknown(),
            }
        }
        Ok(())
    }

    /// Current value of a parameter by its flat name.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for the structured parameters.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match stage_of(OFDM_MOD_PARAMS.path(name).ok_or(Error::UnknownParameter)?)? {
            ("0", n) => self.symbol_map.get(n),
            ("1", n) => self.subcarrier_map.get(n),
            ("2", "modulation") => Ok(ParamValue::Choice(self.modulation.index())),
            ("3", n) => self.differential_mod.get(n),
            ("4", n) => self.ifft.get(n),
            ("5", n) => self.from_lanes.get(n),
            _ => unknown(),
        }
    }
}

/// Where the symbol in progress stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Its soft bits are not complete.
    Bits,
    /// Its carriers are complete; the next OFDM symbol is to be computed from them.
    Mapped,
    /// An OFDM symbol is computed and is being written.
    Symbol {
        /// It is that of the carriers, not a reference symbol in front of it.
        last: bool,
    },
}

/// OFDM modulator: `f32` soft bits in, `C32` samples out.
///
/// A composite block: it drives [`SymbolMapBlock`], [`SubcarrierMapBlock`],
/// [`DifferentialModBlock`] (left out for `modulation` `coherent`), [`IfftBlock`] and
/// [`FromLanesBlock`] one OFDM symbol at a time and equals their chain. The last soft bit of a
/// symbol stays in the input until the last sample of the symbol is written, so nothing waits in
/// the block but the falling edge of `window_len`. Storage: that of the building blocks, the
/// active carriers of one symbol and two steps of `fft_size` samples, three with `modulation`
/// `differential`.
///
/// ```
/// use sdrk_blocks::{
///     ArenaStorage, Block, FrameSegment, FromLanesConfig, OfdmModBlock, OfdmModConfig,
///     OfdmModulation,
/// };
/// use sdrk_kernels::{C32, Rate};
/// // A null symbol and one of data; 63 carriers of one bit (bpsk).
/// let frame = [FrameSegment { len: 100, keep: false }, FrameSegment { len: 80, keep: true }];
/// let from_lanes =
///     FromLanesConfig { fft_size: 64, guard_len: 16, frame: &frame, ..FromLanesConfig::default() };
/// let cfg =
///     OfdmModConfig { from_lanes, modulation: OfdmModulation::Coherent, ..OfdmModConfig::default() };
/// let rate = Rate::hz(350_000)?;
/// let mut mem = vec![0u8; OfdmModBlock::<ArenaStorage<'_>>::storage_bytes(&cfg)? + 15];
/// let mut block = OfdmModBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// let mut out = [C32::default(); 180];
/// let p = block.process(&[1.0; 63], &mut out)?;
/// assert_eq!((p.consumed, p.produced), (63, 180));
/// assert_eq!(out[99], C32::default());
/// // The guard interval repeats the end of the symbol; 63 carriers of 1 add up at its start.
/// assert_eq!(out[100..116], out[164..]);
/// assert!((out[116].re * 64.0 - 63.0).abs() < 1e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct OfdmModBlock<S: Storage> {
    map: SymbolMapBlock<S>,
    scatter: SubcarrierMapBlock<S>,
    differential: Option<DifferentialModBlock<S>>,
    ifft: IfftBlock<S>,
    write: FromLanesBlock<S>,
    /// The symbols of the active carriers.
    symbols: S::Buf<C32>,
    /// The carriers of a step; behind `differential_mod`; its samples.
    mapped: S::Buf<C32>,
    encoded: S::Buf<C32>,
    samples: S::Buf<C32>,
    ratio: Ratio,
    kind: RatioKind,
    /// The reference symbols among the OFDM symbols.
    references: Option<References>,
    /// Soft bits of a symbol, and those of the symbol in progress that are read.
    step_bits: usize,
    bits: usize,
    step: Step,
    /// The tag of the symbol in progress.
    tag: u32,
}

impl<S: Storage> core::fmt::Debug for OfdmModBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OfdmModBlock")
            .field("symbol_map", &self.map)
            .field("subcarrier_map", &self.scatter)
            .field("differential_mod", &self.differential)
            .field("from_lanes", &self.write)
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> OfdmModBlock<S> {
    /// Creates the block for soft bits at `rate_in`.
    ///
    /// # Errors
    /// As [`OfdmModConfig::validate`]; `InvalidParameter` for ranges that overlap (`active`) and
    /// for a permutation that does not name every active carrier once (`permutation`); `Storage`
    /// if the storage is too small.
    pub fn new(config: &OfdmModConfig<'_>, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let n = config.from_lanes.fft_size;
        let carriers = config.carriers();
        let map = SymbolMapBlock::new(&config.symbols(), rate_in, storage)?;
        let differential = match config.modulation {
            OfdmModulation::Differential => Some(DifferentialModBlock::new(
                &config.differential_mod,
                n,
                storage,
            )?),
            OfdmModulation::Coherent => None,
        };
        let ifft = IfftBlock::new(&config.ifft(), n, storage)?;
        let write = FromLanesBlock::new(&config.from_lanes, storage)?;
        let symbols = storage.alloc::<C32>(carriers.carriers()?)?;
        let mapped = storage.alloc::<C32>(n)?;
        let encoded = storage.alloc::<C32>(if differential.is_some() { n } else { 0 })?;
        let samples = storage.alloc::<C32>(n)?;
        let scatter = SubcarrierMapBlock::new(&carriers, storage)?;
        let steps = config.steps_per_frame().map(|n| n as u64);
        let references = config.has_reference().then_some(References { steps });
        Ok(Self {
            ratio: config.ratio()?,
            kind: match references {
                Some(_) => RatioKind::Variable,
                None => write.timing().kind,
            },
            map,
            scatter,
            differential,
            ifft,
            write,
            symbols,
            mapped,
            encoded,
            samples,
            references,
            step_bits: config.step_bits()?,
            bits: 0,
            step: Step::Bits,
            tag: 0,
        })
    }

    /// Bytes of storage that [`OfdmModBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// As [`OfdmModConfig::validate`].
    pub fn storage_bytes(config: &OfdmModConfig<'_>) -> Result<usize> {
        config.validate()?;
        let n = config.from_lanes.fft_size;
        let carriers = config.carriers();
        let mut plan = Plan::default();
        // Every part but the last one, the table of `subcarrier_map`, is a multiple of 4 bytes.
        plan.add::<u8>(SymbolMapBlock::<S>::storage_bytes(
            &config.symbols(),
            Rate::hz(1)?,
        )?)?;
        if config.modulation == OfdmModulation::Differential {
            plan.add::<u8>(DifferentialModBlock::<S>::storage_bytes(
                &config.differential_mod,
                n,
            )?)?;
            plan.add::<C32>(n)?;
        }
        plan.add::<u8>(IfftBlock::<S>::storage_bytes(n)?)?;
        plan.add::<u8>(FromLanesBlock::<S>::storage_bytes(&config.from_lanes)?)?;
        plan.add::<C32>(carriers.carriers()?)?;
        plan.add::<C32>(n)?;
        plan.add::<C32>(n)?;
        plan.add::<u8>(SubcarrierMapBlock::<S>::storage_bytes(&carriers)?)?;
        Ok(plan.bytes())
    }

    /// The rate of the samples ([`OfdmModConfig::rate_out`]).
    ///
    /// # Errors
    /// As [`OfdmModConfig::rate_out`].
    pub fn rate_out(config: &OfdmModConfig<'_>, rate_in: Rate) -> Result<Rate> {
        config.rate_out(rate_in)
    }

    /// Reads soft bits up to the end of a symbol and returns their number. The last one of a symbol
    /// is read but not counted: it stays in the input until the samples are written. 0 without the
    /// end of a symbol: the input is less than one point of the constellation.
    fn read(&mut self, input: &[f32]) -> Result<usize> {
        let x = head(input, input.len().min(self.step_bits - self.bits))?;
        let p = self.map.process(x, self.symbols.as_mut())?;
        self.bits += p.consumed;
        let mut tag = [0];
        let step = LanesMut::new(self.mapped.as_mut(), &mut tag, self.write.width())?;
        let symbols = head(self.symbols.as_ref(), p.produced)?;
        if self.scatter.process(symbols, step)?.produced == 0 {
            return Ok(p.consumed);
        }
        [self.tag] = tag;
        self.bits = 0;
        self.step = Step::Mapped;
        Ok(p.consumed.saturating_sub(1))
    }

    /// Computes the next OFDM symbol: that of the carriers read last, or the reference symbol in
    /// front of it.
    fn modulate(&mut self) -> Result<()> {
        let n = self.write.width();
        let tag = [self.tag];
        let (mut tag_b, mut tag_c) = ([0], [0]);
        let mut step = LanesRef::new(self.mapped.as_ref(), &tag, n)?;
        let mut last = true;
        if let Some(differential) = &mut self.differential {
            let out = LanesMut::new(self.encoded.as_mut(), &mut tag_b, n)?;
            last = differential.process(step, out)?.consumed > 0;
            step = LanesRef::new(self.encoded.as_ref(), &tag_b, n)?;
        }
        let out = LanesMut::new(self.samples.as_mut(), &mut tag_c, n)?;
        self.ifft.process(step, out)?;
        self.step = Step::Symbol { last };
        Ok(())
    }
}

impl<S: Storage> Block for OfdmModBlock<S> {
    type In = f32;
    type Out = C32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [C32]) -> Result<Progress> {
        let (mut consumed, mut produced) = (0, 0);
        // The last soft bit of the symbol in progress is still the first of the input.
        while consumed < input.len() {
            match self.step {
                Step::Bits => {
                    let n = self.read(tail(input, consumed)?)?;
                    consumed += n;
                    if n == 0 && self.step == Step::Bits {
                        break;
                    }
                }
                Step::Mapped => self.modulate()?,
                Step::Symbol { last } => {
                    let step = LanesRef::new(self.samples.as_ref(), &[0], self.write.width())?;
                    let p = self.write.process(step, tail_mut(output, produced)?)?;
                    produced += p.produced;
                    if p.consumed == 0 {
                        break;
                    }
                    if last {
                        self.step = Step::Bits;
                        consumed += 1;
                    } else {
                        self.step = Step::Mapped;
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
        self.map.reset();
        self.scatter.reset();
        if let Some(d) = &mut self.differential {
            d.reset();
        }
        self.ifft.reset();
        self.write.reset();
        self.bits = 0;
        self.step = Step::Bits;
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
        self.step_bits
    }

    /// The first sample of the OFDM symbol of the soft bit, that of its guard interval.
    fn map_index(&self, rel_in: u64) -> u64 {
        let step = rel_in / (self.step_bits as u64).max(1);
        let symbol = self.references.map_or(step, |r| r.output_of(step));
        self.write.map_index(symbol)
    }

    /// The soft bits of the OFDM symbol of the sample, spread over its length; the silence and the
    /// reference symbol lie at the first soft bit of the symbol behind them.
    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        let (symbol, at) = self.write.symbol_at(rel_out)?;
        let (step, at) = match self.references.map(|r| r.input_of(symbol)) {
            Some((step, true)) => (step, 0),
            Some((step, false)) => (step, at),
            None => (symbol, at),
        };
        let len = self.write.symbol_len() as u64;
        let bits = step.checked_mul(len)?.checked_add(at)?;
        Delay::new(bits.checked_mul(self.step_bits as u64)?, len).ok()
    }
}

impl<S: Storage> Stages for OfdmModBlock<S> {
    const PARAMS: ParamMap = OFDM_MOD_PARAMS;

    fn stage_param(&self, path: &str) -> Result<ParamValue> {
        match stage_of(path)? {
            ("0", n) => self.map.param(n),
            ("1", n) => self.scatter.param(n),
            ("2", "modulation") => Ok(ParamValue::Choice(
                if self.differential.is_some() {
                    OfdmModulation::Differential
                } else {
                    OfdmModulation::Coherent
                }
                .index(),
            )),
            // Without the building block the start step is the one that it has to be then.
            ("3", n) => match &self.differential {
                Some(d) => d.param(n),
                None => DifferentialModConfig::default().get(n),
            },
            ("4", n) => self.ifft.param(n),
            ("5", n) => self.write.param(n),
            _ => unknown(),
        }
    }

    fn check_stage_param(&self, path: &str, value: &ParamValue) -> Result<()> {
        match stage_of(path)? {
            ("0", n) => self.map.check_param(n, value),
            ("1", n) => self.scatter.check_param(n, value),
            ("2", "modulation") => check_runtime(&MODULATION_PARAM, value),
            ("3", "start") => check_runtime(&START_PARAM, value),
            ("3", "reference") => check_runtime(&REFERENCE_PARAM, value),
            ("4", n) => self.ifft.check_param(n, value),
            ("5", n) => self.write.check_param(n, value),
            _ => unknown(),
        }
    }

    fn set_stage_param(&mut self, path: &str, value: ParamValue) -> Result<()> {
        match stage_of(path)? {
            ("0", n) => self.map.set_param(n, value),
            ("1", n) => self.scatter.set_param(n, value),
            ("2" | "3", _) => Err(Error::ReadOnlyParameter),
            ("4", n) => self.ifft.set_param(n, value),
            ("5", n) => self.write.set_param(n, value),
            _ => unknown(),
        }
    }
}
