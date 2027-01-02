//! `dab_demod`: the soft bits and the fast information channel of a DAB ensemble (ETSI EN 300 401,
//! transmission mode I) from its samples, the composite `ofdm_sync` -> `ofdm_demod` ->
//! `dab_fic_decode`.

use core::fmt::Write as _;

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::dab::{FRAME_BITS, MODE_I, PRS, SAMPLE_RATE_HZ};
use sdrk_proto::sensors::JsonBuf;
use sdrk_proto::{Packet, PacketFlags};

use super::{head, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue, runtime_param};
use crate::blocks::dab_fic_decode::{FicDecoder, hold, unheld};
use crate::blocks::ofdm_demod::{OfdmDemodBlock, OfdmDemodConfig, OfdmEqualize};
use crate::blocks::ofdm_sync::{
    self, OFDM_SYNC_CHUNK, OfdmSyncBlock, OfdmSyncConfig, OfdmSyncFrame, OfdmSyncState,
};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Clocked, Packets};
use crate::storage::{Plan, Storage};
use crate::{
    BitOrder, CarrierRange, FrameSegment, Guard, Lcg, Permutation, SubcarrierDemapConfig,
    SymbolDemapConfig, SymbolDemapConstellation, ToLanesConfig,
};

/// The soft bits of a symbol, the piece in which the block passes them on.
const PIECE: usize = 2 * MODE_I.carriers;
/// The frames that `ofdm_sync` announces before they begin: one, and a second one when the
/// output waits.
const AHEAD: usize = 2;

/// The null symbol and the symbols behind it (clause 14.3).
static FRAME: [FrameSegment; MODE_I.symbols_per_frame + 1] = {
    let symbol = FrameSegment {
        len: MODE_I.symbol_len() as u32,
        keep: true,
    };
    let mut frame = [symbol; MODE_I.symbols_per_frame + 1];
    let [null, ..] = &mut frame;
    *null = FrameSegment {
        len: MODE_I.null_len as u32,
        keep: false,
    };
    frame
};

/// The carriers -768 to 768 (clause 14.2); `skip_dc` leaves out the one at 0.
static ACTIVE: [CarrierRange; 1] = [CarrierRange {
    first: -(MODE_I.carriers as i32 / 2),
    last: MODE_I.carriers as i32 / 2,
}];

/// The phase reference symbol on the lanes of the transform (clause 14.3.2).
static REFERENCE: [C32; MODE_I.fft_size] = {
    let mut step = [C32 { re: 0.0, im: 0.0 }; MODE_I.fft_size];
    let mut lanes: &mut [C32] = &mut step;
    let mut lane = 0;
    while let [v, rest @ ..] = lanes {
        let [re, im] = PRS.lane(lane);
        *v = C32 { re, im };
        lanes = rest;
        lane += 1;
    }
    step
};

/// Description of the `dab_demod` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "dab_demod",
    summary: "Synchronises to a DAB ensemble and gives its soft bits and the groups of its fast \
        information channel.",
    details: "Reads the samples of one DAB ensemble in transmission mode I (ETSI EN 300 401) at \
        2.048 MS/s, its centre within a few kHz of 0 Hz. ofdm_sync corrects the frequency and the \
        sample clock and finds the frames, ofdm_demod gives the soft bits of their 75 data \
        symbols in the order of the transmission (230400 per frame, positive for the bit 1). The \
        bits begin with the first frame found. The packets beside them are JSON texts whose index \
        counts the soft bits: at every frame start {\"frame\":n,...} with the count of the frames, \
        locked, and when it is true cfo_hz, clock_ppm and quality; with fic (the default) also the \
        groups (FIGs) of the fast information channel, as dab_fic_decode gives them. Without a \
        lock the frames go on by their length, and their bits mean nothing; a new lock cuts the \
        frame in progress short. Readings: cfo_hz, \
        clock_ppm, quality and state of ofdm_sync, fibs and fib_crc_ok_rate of dab_fic_decode. \
        Pitfalls: the input must have exactly 2.048 MS/s; put a ddc or resample in front. Only with fic false are the packets frame starts alone, as field_demux and dab_fic_decode need them. Cost: \
        about that of ofdm_sync and ofdm_demod together.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The samples of the ensemble at 2.048 MS/s.",
    }],
    outputs: &[
        PortDesc {
            name: "bits",
            types: &[PortType::F32],
            description: "The soft bits of the data symbols, frame by frame.",
        },
        PortDesc {
            name: "fic",
            types: &[PortType::Packets],
            description: "JSON texts: the start of every frame, and the groups of the fast \
                information channel.",
        },
    ],
    params: PARAMS,
    required: &[],
};

const PARAMS: &[ParamDesc] = &[
    ParamDesc {
        name: "fic",
        unit: Unit::None,
        kind: ParamKind::Bool { default: true },
        typical: "true",
        mutability: Mutability::Build,
        description: "Decodes the fast information channel; false gives the frame starts only.",
    },
    ofdm_sync::NULL_RATIO_DB_PARAM,
    ofdm_sync::MAX_INTEGER_OFFSET_PARAM,
    ofdm_sync::PATH_THRESHOLD_DB_PARAM,
    ofdm_sync::GUARD_MARGIN_PARAM,
    ofdm_sync::FREQ_LOOP_GAIN_PARAM,
    ofdm_sync::CLOCK_LOOP_GAIN_PARAM,
    ofdm_sync::LOCK_RATIO_DB_PARAM,
    ofdm_sync::MAX_MISSES_PARAM,
];

/// Configuration of [`DabDemodBlock`].
///
/// ```
/// use sdrk_blocks::{DabDemodConfig, ParamValue};
/// let mut cfg = DabDemodConfig::default();
/// cfg.set("fic", ParamValue::Bool(false))?;
/// cfg.set("max_misses", ParamValue::I64(5))?;
/// assert_eq!((cfg.fic, cfg.sync.max_misses), (false, 5));
/// // The standard fixes the numbers of the symbols.
/// assert!(cfg.set("fft_size", ParamValue::I64(1024)).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DabDemodConfig {
    /// The FIC is decoded.
    pub fic: bool,
    /// The synchronisation, set up for mode I.
    pub sync: OfdmSyncConfig<'static>,
}

impl Default for DabDemodConfig {
    fn default() -> Self {
        Self {
            fic: true,
            sync: OfdmSyncConfig {
                fft_size: MODE_I.fft_size,
                guard_len: MODE_I.guard_len,
                frame: &FRAME,
                reference: &REFERENCE,
                ..OfdmSyncConfig::default()
            },
        }
    }
}

impl DabDemodConfig {
    /// The demodulation of mode I: differential QPSK (clause 14.5 to 14.7).
    fn demod() -> OfdmDemodConfig<'static> {
        let i = MODE_I.interleaving;
        OfdmDemodConfig {
            to_lanes: ToLanesConfig {
                fft_size: MODE_I.fft_size,
                guard: Guard::Cp,
                guard_len: MODE_I.guard_len,
                frame: &FRAME,
                ..ToLanesConfig::default()
            },
            equalize: OfdmEqualize::Differential,
            subcarrier_demap: SubcarrierDemapConfig {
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
            },
            // The bits of the real parts of a symbol come before those of the imaginary parts,
            // and a positive value is the bit 0.
            symbol_demap: SymbolDemapConfig {
                constellation: SymbolDemapConstellation::Qpsk,
                bit_order: BitOrder::Planar,
                planar_block: MODE_I.carriers,
                invert: true,
                ..SymbolDemapConfig::default()
            },
            ..OfdmDemodConfig::default()
        }
    }

    /// Checks the parameters.
    ///
    /// # Errors
    /// As [`OfdmSyncConfig::validate`].
    pub fn validate(&self) -> Result<()> {
        self.sync.validate()
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        if p.name == "fic" {
            self.fic = value.as_bool()?;
            return Ok(());
        }
        self.sync.set(name, value)
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match DESCRIPTION.param(name) {
            Some(p) if p.name == "fic" => Ok(ParamValue::Bool(self.fic)),
            Some(_) => self.sync.get(name),
            None => unknown(),
        }
    }

    /// The rate of the soft bits.
    ///
    /// # Errors
    /// `InvalidParameter` (`rate`) for another rate than 2.048 MS/s.
    pub fn rate_out(&self, rate_in: Rate) -> Result<Rate> {
        if rate_in != Rate::hz(u64::from(SAMPLE_RATE_HZ))? {
            return Err(Error::InvalidParameter {
                name: "rate",
                reason: "dab_demod needs samples at 2.048 MS/s",
            });
        }
        Ok(rate_in.scale(ratio())?)
    }
}

/// The soft bits per sample.
fn ratio() -> Ratio {
    Ratio::new(FRAME_BITS as u64, MODE_I.frame_len() as u64).unwrap_or(Ratio::ONE)
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("dab_demod"))
}

/// A frame that `ofdm_sync` has announced.
#[derive(Debug, Clone, Copy)]
struct Announced {
    /// The sample of the synchronised stream at which it begins.
    start: u64,
    window_offset: i16,
    cfo_hz: f32,
    clock_ppm: f32,
    quality: f32,
}

impl Announced {
    /// The window of `f` lies behind the null symbol and the guard interval of the reference
    /// symbol.
    fn new(f: &OfdmSyncFrame) -> Self {
        let window = (MODE_I.null_len + MODE_I.guard_len) as i64 + i64::from(f.window_offset);
        Self {
            start: f.index.saturating_add_signed(-window),
            window_offset: f.window_offset,
            cfo_hz: f.cfo_hz,
            clock_ppm: f.clock_ppm,
            quality: f.quality,
        }
    }
}

/// DAB demodulator: `C32` samples in, `f32` soft bits out, with [`Packets`] of JSON text beside
/// them.
///
/// ```
/// use sdrk_blocks::{Block, DabDemodBlock, DabDemodConfig, ArenaStorage};
/// use sdrk_kernels::Rate;
/// let (cfg, rate) = (DabDemodConfig::default(), Rate::hz(2_048_000)?);
/// let mut mem = vec![0u8; DabDemodBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)? + 16];
/// let b = DabDemodBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// // 230 400 soft bits in 96 ms.
/// assert_eq!(DabDemodBlock::<ArenaStorage<'_>>::rate_out(&cfg, rate)?, Rate::hz(2_400_000)?);
/// assert_eq!(b.reading(5), Some(("fib_crc_ok_rate", 0.0)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DabDemodBlock<S: Storage> {
    sync: OfdmSyncBlock<S>,
    demod: OfdmDemodBlock<S>,
    fic: Option<FicDecoder<S>>,
    /// The synchronised samples `used` to `filled` wait for the demodulation; `used` is the sample
    /// `at` of the synchronised stream.
    samples: S::Buf<C32>,
    used: usize,
    filled: usize,
    at: u64,
    /// The samples that the demodulation has read; `None` before the first frame.
    read: Option<u64>,
    /// The frames that are announced, the next one first.
    ahead: [Option<Announced>; AHEAD],
    /// The announcement of the frame that begins.
    begun: Option<Announced>,
    frames: u64,
    /// The soft bits of a piece: `passed` are written, `decoded` have gone to the FIC.
    soft: S::Buf<f32>,
    bits: usize,
    passed: usize,
    decoded: usize,
    /// The piece begins a frame whose packet is not written yet.
    starts: bool,
    /// The last sample read is not reported as consumed: packets or bits wait behind it.
    held: bool,
    consumed: u64,
    produced: u64,
    packets: usize,
}

impl<S: Storage> core::fmt::Debug for DabDemodBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DabDemodBlock")
            .field("sync", &self.sync)
            .field("frames", &self.frames)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> DabDemodBlock<S> {
    /// Creates the block for samples at `rate_in`, which must be 2.048 MS/s.
    ///
    /// # Errors
    /// As [`DabDemodConfig::validate`] and [`DabDemodConfig::rate_out`]; `Storage` if `storage` is
    /// too small.
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporaries of the building blocks separately; the real frame is small"
    )]
    pub fn new(config: &DabDemodConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate()?;
        config.rate_out(rate_in)?;
        // The order of `storage_bytes`.
        let fic = if config.fic {
            Some(FicDecoder::new(storage)?)
        } else {
            None
        };
        let sync = OfdmSyncBlock::new(&config.sync, rate_in, storage)?;
        let samples = storage.alloc::<C32>(OFDM_SYNC_CHUNK)?;
        let soft = storage.alloc::<f32>(PIECE)?;
        Ok(Self {
            sync,
            demod: OfdmDemodBlock::new(&DabDemodConfig::demod(), rate_in, storage)?,
            fic,
            samples,
            used: 0,
            filled: 0,
            at: 0,
            read: None,
            ahead: [None; AHEAD],
            begun: None,
            frames: 0,
            soft,
            bits: 0,
            passed: 0,
            decoded: 0,
            starts: false,
            held: false,
            consumed: 0,
            produced: 0,
            packets: 0,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    ///
    /// # Errors
    /// As [`DabDemodBlock::new`], without `Storage`.
    pub fn storage_bytes(config: &DabDemodConfig, rate_in: Rate) -> Result<usize> {
        config.rate_out(rate_in)?;
        let mut plan = Plan::default();
        if config.fic {
            FicDecoder::<S>::plan(&mut plan)?;
        }
        plan.add::<u8>(OfdmSyncBlock::<S>::storage_bytes(&config.sync, rate_in)?)?;
        plan.add::<C32>(OFDM_SYNC_CHUNK)?;
        plan.add::<f32>(PIECE)?;
        // The last part, the table of `subcarrier_demap`, is no multiple of 4 bytes.
        plan.add::<u8>(OfdmDemodBlock::<S>::storage_bytes(&DabDemodConfig::demod())?)?;
        Ok(plan.bytes())
    }

    /// The rate of the soft bits, 2.4 Mbit/s.
    ///
    /// # Errors
    /// As [`DabDemodConfig::rate_out`].
    pub fn rate_out(config: &DabDemodConfig, rate_in: Rate) -> Result<Rate> {
        config.rate_out(rate_in)
    }

    /// The state of the synchronisation.
    pub fn state(&self) -> OfdmSyncState {
        self.sync.state()
    }

    /// The fast information blocks decoded since the construction or the last reset.
    pub fn fibs(&self) -> u64 {
        self.fic.as_ref().map_or(0, FicDecoder::fibs)
    }

    /// The blocks of [`fibs`](Self::fibs) with a correct CRC.
    pub fn fibs_ok(&self) -> u64 {
        self.fic.as_ref().map_or(0, FicDecoder::fibs_ok)
    }

    /// Passes the piece on: the packet of a frame start, the soft bits and the groups of the FIC;
    /// true when nothing of it is left.
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the copies of the packets separately; the real frame is small"
    )]
    fn pass(
        &mut self,
        bits: &mut [f32],
        written: &mut usize,
        packets: &mut [Packet],
    ) -> Result<bool> {
        if self.starts {
            let Some(slot) = packets.get_mut(self.packets) else {
                return Ok(false);
            };
            *slot = self.frame_packet(self.produced)?;
            self.packets += 1;
            self.starts = false;
            self.begun = None;
            self.frames += 1;
            if let Some(fic) = &mut self.fic {
                fic.begin(self.produced);
            }
        }
        let soft = head(self.soft.as_ref(), self.bits)?;
        let rest = tail(soft, self.passed)?;
        let room = tail_mut(bits, *written)?;
        let n = rest.len().min(room.len());
        for (o, v) in room.iter_mut().zip(rest) {
            *o = *v;
        }
        self.passed += n;
        self.produced += n as u64;
        *written += n;
        while let Some(fic) = &mut self.fic {
            let (texts, done) = fic.texts(tail_mut(packets, self.packets)?)?;
            self.packets += texts;
            if !done {
                return Ok(false);
            }
            let rest = tail(soft, self.decoded)?;
            let room = fic.room()?;
            let n = rest.len().min(room.len());
            if n == 0 {
                break;
            }
            for (o, v) in room.iter_mut().zip(rest.iter().take(n)) {
                *o = *v;
            }
            fic.filled(n)?;
            self.decoded += n;
        }
        Ok(self.passed == self.bits)
    }

    /// The text of the frame that begins at the soft bit `index`.
    fn frame_packet(&self, index: u64) -> Result<Packet> {
        let mut j = JsonBuf::new();
        let mut write = || {
            write!(j, "{{\"frame\":{}", self.frames)?;
            match &self.begun {
                Some(f) => write!(
                    j,
                    ",\"locked\":true,\"cfo_hz\":{:.1},\"clock_ppm\":{:.3},\"quality\":{:.3}}}",
                    f.cfo_hz, f.clock_ppm, f.quality
                ),
                None => write!(j, ",\"locked\":false}}"),
            }
        };
        write().map_err(|_| internal())?;
        Ok(Packet::new(index, PacketFlags::NONE, j.as_bytes())?)
    }

    /// Fills `samples` and the announcements from the input; the samples read.
    fn synchronise(&mut self, input: &[C32]) -> Result<usize> {
        let mut packets = [Packet::EMPTY; 1];
        let p = self
            .sync
            .process(input, (self.samples.as_mut(), &mut packets))?;
        (self.used, self.filled) = (0, p.produced);
        if let (1, Some(f)) = (
            self.sync.produced_packets(),
            OfdmSyncFrame::from_packet(&packets[0]),
        ) && matches!(f.state, OfdmSyncState::FineTiming | OfdmSyncState::Tracking)
        {
            let slot = self.ahead.iter_mut().find(|a| a.is_none());
            *slot.ok_or(internal())? = Some(Announced::new(&f));
        }
        self.consumed += p.consumed as u64;
        Ok(p.consumed)
    }

    /// Demodulates the waiting samples up to the next announced frame into a piece.
    fn demodulate(&mut self) -> Result<()> {
        let waiting = head(self.samples.as_ref(), self.filled)?;
        let mut waiting = tail(waiting, self.used)?;
        if let Some(f) = self.ahead[0] {
            match f.start.checked_sub(self.at) {
                Some(0) => {
                    let read = self.read.unwrap_or(0);
                    let value = ParamValue::I64(read.cast_signed());
                    self.demod.set_param("frame_start", value)?;
                    let value = ParamValue::I64(f.window_offset.into());
                    self.demod.set_param("window_offset", value)?;
                    self.read = Some(read);
                    self.begun = Some(f);
                    self.ahead.rotate_left(1);
                    self.ahead[AHEAD - 1] = None;
                }
                Some(n) => {
                    let n = usize::try_from(n).unwrap_or(usize::MAX).min(waiting.len());
                    waiting = head(waiting, n)?;
                }
                // Only a frame that began before its announcement.
                None => {
                    self.ahead.rotate_left(1);
                    self.ahead[AHEAD - 1] = None;
                    return Ok(());
                }
            }
        }
        let n = if let Some(read) = &mut self.read {
            // At most one frame start fits into a piece.
            let mut tags = [Packet::EMPTY; 1];
            let p = self
                .demod
                .process(waiting, (self.soft.as_mut(), &mut tags))?;
            (self.bits, self.passed, self.decoded) = (p.produced, 0, 0);
            self.starts = self.demod.produced_packets() == 1;
            // A piece is a whole symbol, so a frame begins at its first soft bit.
            if self.starts && tags[0].index != self.produced {
                return Err(internal());
            }
            *read += p.consumed as u64;
            p.consumed
        } else {
            waiting.len()
        };
        self.used += n;
        self.at += n as u64;
        Ok(())
    }
}

impl<S: Storage> Block for DabDemodBlock<S> {
    type In = C32;
    type Out = Clocked<f32, Packets>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], output: (&mut [f32], &mut [Packet])) -> Result<Progress> {
        let (bits, packets) = output;
        let (input, held) = unheld(input, self.held);
        let (mut consumed, mut produced) = (0, 0);
        self.packets = 0;
        let waits = loop {
            if !self.pass(bits, &mut produced, packets)? {
                break true;
            }
            (self.bits, self.passed, self.decoded, self.starts) = (0, 0, 0, false);
            if self.used == self.filled {
                let n = self.synchronise(tail(input, consumed)?)?;
                consumed += n;
                if n == 0 && self.filled == 0 {
                    break false;
                }
            }
            if self.used < self.filled {
                self.demodulate()?;
            }
        };
        let consumed = hold(&mut self.held, consumed + held, waits);
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: ratio(),
            kind: RatioKind::Variable,
            delay: self.sync.timing().delay,
        }
    }

    fn reset(&mut self) {
        self.sync.reset();
        self.demod.reset();
        if let Some(fic) = &mut self.fic {
            fic.reset();
        }
        (self.used, self.filled, self.at, self.read) = (0, 0, 0, None);
        (self.ahead, self.begun, self.frames) = ([None; AHEAD], None, 0);
        (self.bits, self.passed, self.decoded, self.starts) = (0, 0, 0, false);
        (self.held, self.consumed, self.produced, self.packets) = (false, 0, 0, 0);
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let name = runtime_param(&DESCRIPTION, name, &value)?;
        self.sync.set_param(name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        match DESCRIPTION.param(name) {
            Some(p) if p.name == "fic" => Ok(ParamValue::Bool(self.fic.is_some())),
            Some(_) => self.sync.param(name),
            None => unknown(),
        }
    }

    fn min_input(&self) -> usize {
        // A symbol, and the null symbol and the reference symbol before the first one of a frame.
        self.sync.min_input() + MODE_I.null_len + 2 * MODE_I.symbol_len()
    }

    fn produced_packets(&self) -> usize {
        self.packets
    }

    /// The bits go on evenly from those written.
    fn map_index(&self, rel_in: u64) -> u64 {
        let r = ratio();
        let scale = |n: u64| {
            let v = (u128::from(n) * u128::from(r.num())).div_ceil(u128::from(r.den()));
            u64::try_from(v).unwrap_or(u64::MAX)
        };
        match rel_in.checked_sub(self.consumed) {
            Some(ahead) => self.produced.saturating_add(scale(ahead)),
            None => self.produced.saturating_sub(scale(self.consumed - rel_in)),
        }
    }

    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        let r = ratio();
        let scale = |n: u64| n.checked_mul(r.den()).map(|v| v / r.num());
        let at = match rel_out.checked_sub(self.produced) {
            Some(ahead) => self.consumed.checked_add(scale(ahead)?)?,
            None => (self.consumed).saturating_sub(scale(self.produced - rel_out)?),
        };
        Delay::new(at, 1).ok()
    }

    /// Those of `ofdm_sync`, then those of `dab_fic_decode` (0 with `fic` false).
    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        match index {
            0..4 => self.sync.reading(index),
            4 | 5 => match &self.fic {
                Some(fic) => fic.reading(index - 4),
                None => [("fibs", 0.0), ("fib_crc_ok_rate", 0.0)]
                    .get(index - 4)
                    .copied(),
            },
            _ => None,
        }
    }
}
