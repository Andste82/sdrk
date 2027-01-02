//! `dab_fic_decode`: the fast information channel of DAB (ETSI EN 300 401) from the soft bits of
//! the transmission frames to the texts of its groups, the composite `field_demux` ->
//! `depuncture` -> `viterbi` -> `additive_descramble` -> CRC -> `bitfield_parse`. The steps
//! behind `field_demux` run here on whole FIC blocks, without the blocks of the other kinds
//! (B-dab_fic_decode-1).

use sdrk_core::kernels::conv::{ConvCode, Viterbi};
use sdrk_core::kernels::convert::ConvertOutReal;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::crc::crc_bits;
use sdrk_proto::dab::{
    self, CIFS_PER_FRAME, FIB_BYTES, FIB_CRC, FIB_DATA_BYTES, FIBS_PER_FIC_BLOCK, FIC_FIELD,
    FRAME_BITS,
};
use sdrk_proto::{Packet, PacketFlags};

use super::{head_mut, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::blocks::bitfield_parse::{BitfieldParseBlock, BitfieldParseConfig};
use crate::blocks::field_demux::{FieldDemuxBlock, FieldDemuxConfig, FrameField};
use crate::blocks::viterbi::{SCALE, quantiser};
use crate::describe::{BlockDescription, PortDesc, PortType};
use crate::error::{Error, Result};
use crate::ports::{Clocked, Packets};
use crate::storage::{Plan, Storage};

/// The coded bits of a FIC block, the FIC of one CIF.
const CODED: usize = FIC_FIELD.length / CIFS_PER_FRAME;
/// The decoded bytes of a FIC block.
const BLOCK_BYTES: usize = FIBS_PER_FIC_BLOCK * FIB_BYTES;
/// The decoded bits of a FIC block with the tail, the steps of the decoder.
const STEPS: usize = BLOCK_BYTES * 8 + dab::TAIL_BITS;
/// The mother bits of a FIC block, the tail included.
const MOTHER: usize = dab::OUTPUTS * STEPS;
/// The most texts of a transmission frame: every one has at least a byte of its own.
pub const DAB_FIC_TEXTS_MAX: usize = CIFS_PER_FRAME * FIBS_PER_FIC_BLOCK * FIB_DATA_BYTES;

static FIC: [FrameField<'static>; 1] = [FrameField {
    name: "fic",
    offset: FIC_FIELD.offset,
    length: FIC_FIELD.length,
    every: 1,
}];

/// Description of the `dab_fic_decode` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "dab_fic_decode",
    summary: "Decodes the fast information channel of DAB into the groups of its blocks as JSON \
        text packets.",
    details: "Reads the soft bits of the transmission frames of DAB mode I (230400 per frame, \
        ETSI EN 300 401) with the frame starts beside them, as ofdm_demod gives them, and decodes \
        the fast information channel: the first 9216 bits of a frame as 4 blocks, depunctured, \
        decoded by viterbi and descrambled. Each block holds 3 fast information blocks (FIBs) of 32 \
        bytes; the groups (FIGs) of every FIB whose CRC is correct leave as JSON text by the \
        table dab_fib of bitfield_parse, a FIB with a wrong CRC gives nothing. The index of a \
        packet is the soft bit at which its FIC block begins. Readings: fibs (decoded since the \
        start), fib_crc_ok_rate (the part of them with a correct CRC). Pitfall: a broadcast \
        repeats its groups many times a second; the controller DabService keeps the ensemble. \
        Cost: 16 per soft bit of the channel.",
    inputs: &[
        PortDesc {
            name: "a",
            types: &[PortType::F32],
            description: "The soft bits of the data symbols of the frames.",
        },
        PortDesc {
            name: "b",
            types: &[PortType::Packets],
            description: "The frame starts (the output tags of ofdm_demod).",
        },
    ],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "One packet of JSON text per element of a group.",
    }],
    params: &[],
    required: &[],
};

/// Configuration of [`DabFicDecodeBlock`]: the standard fixes everything.
///
/// ```
/// let cfg = sdrk_blocks::DabFicDecodeConfig::default();
/// assert!(cfg.get("period").is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct DabFicDecodeConfig {}

impl DabFicDecodeConfig {
    /// There is no parameter to set.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn set(&mut self, _name: &str, _value: ParamValue) -> Result<()> {
        unknown()
    }

    /// There is no parameter to read.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, _name: &str) -> Result<ParamValue> {
        unknown()
    }

    fn demux() -> FieldDemuxConfig<'static> {
        FieldDemuxConfig {
            period: FRAME_BITS,
            fields: &FIC,
            ..FieldDemuxConfig::default()
        }
    }
}

/// The code of the decoder (EN 300 401 clause 11.1).
fn code() -> Result<ConvCode> {
    Ok(ConvCode::new(
        dab::MOTHER_CODE_K,
        &dab::MOTHER_CODE_GENERATORS,
        0,
    )?)
}

/// The input behind the sample that the call before has read but not reported, and its length (0
/// or 1).
pub(crate) fn unheld<T>(input: &[T], held: bool) -> (&[T], usize) {
    (input.get(held.into()..)).map_or((&[], 0), |rest| (rest, held.into()))
}

/// What a call reports of the `read` samples: all of them, or one less while packets wait, so that
/// the caller comes again at the end of a stream.
pub(crate) fn hold(held: &mut bool, read: usize, waits: bool) -> usize {
    if read > 0 {
        *held = waits;
        read - usize::from(waits)
    } else {
        0
    }
}

/// The decoder behind the cut of the frames: soft bits of the FIC in, texts out.
pub(crate) struct FicDecoder<S: Storage> {
    parse: BitfieldParseBlock<S>,
    coded: S::Buf<f32>,
    decisions: S::Buf<u32>,
    /// The quantised soft bits, the mother bits, the decoded bits and the data fields of the FIBs
    /// with a correct CRC, one behind the other.
    bytes: S::Buf<u8>,
    /// The soft bits in `coded`.
    filled: usize,
    /// The frame `frame` and its FIC blocks that are decoded; all of them before the first frame.
    block: usize,
    frame: u64,
    /// The soft bit at which the FIC block of the waiting FIBs begins; `next` to `ready` of them
    /// are unwritten.
    index: u64,
    next: usize,
    ready: usize,
    total: u64,
    correct: u64,
}

const BYTES: usize = CODED + MOTHER + STEPS + FIBS_PER_FIC_BLOCK * FIB_DATA_BYTES;

impl<S: Storage> FicDecoder<S> {
    pub(crate) fn new(storage: &mut S) -> Result<Self> {
        Ok(Self {
            parse: BitfieldParseBlock::new(&BitfieldParseConfig { table: &dab::FIB }, storage)?,
            coded: storage.alloc::<f32>(CODED)?,
            decisions: storage.alloc::<u32>(STEPS * code()?.decision_words())?,
            bytes: storage.alloc::<u8>(BYTES)?,
            filled: 0,
            block: CIFS_PER_FRAME,
            frame: 0,
            index: 0,
            next: 0,
            ready: 0,
            total: 0,
            correct: 0,
        })
    }

    pub(crate) fn plan(plan: &mut Plan) -> Result<()> {
        plan.add::<f32>(CODED)?;
        plan.add::<u32>(STEPS * code()?.decision_words())?;
        plan.add::<u8>(BYTES)
    }

    pub(crate) fn reset(&mut self) {
        self.parse.reset();
        (self.filled, self.block, self.frame) = (0, CIFS_PER_FRAME, 0);
        (self.index, self.next, self.ready) = (0, 0, 0);
        (self.total, self.correct) = (0, 0);
    }

    pub(crate) fn fibs(&self) -> u64 {
        self.total
    }

    pub(crate) fn fibs_ok(&self) -> u64 {
        self.correct
    }

    pub(crate) fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        let rate = self.correct as f64 / self.total.max(1) as f64;
        match index {
            0 => Some(("fibs", self.total as f64)),
            1 => Some(("fib_crc_ok_rate", rate)),
            _ => None,
        }
    }

    /// A frame begins at the soft bit `start`: what is left of the one before it is dropped.
    pub(crate) fn begin(&mut self, start: u64) {
        (self.frame, self.block, self.filled) = (start, 0, 0);
    }

    /// The room for the next soft bits of the FIC up to the end of its block, empty behind the
    /// last block of a frame.
    pub(crate) fn room(&mut self) -> Result<&mut [f32]> {
        if self.block < CIFS_PER_FRAME {
            self.coded_room()
        } else {
            Ok(&mut [])
        }
    }

    /// The room without a look at the frame.
    fn coded_room(&mut self) -> Result<&mut [f32]> {
        tail_mut(head_mut(self.coded.as_mut(), CODED)?, self.filled)
    }

    /// Takes `n` soft bits that were written into the room; a full block is decoded. The texts
    /// of the block before it are written.
    pub(crate) fn filled(&mut self, n: usize) -> Result<()> {
        self.filled += n;
        if self.filled == CODED {
            self.decode()?;
        }
        Ok(())
    }

    /// Writes the waiting texts; their number and whether none is left.
    pub(crate) fn texts(&mut self, output: &mut [Packet]) -> Result<(usize, bool)> {
        let fibs = tail(self.bytes.as_ref(), CODED + MOTHER + STEPS)?;
        let mut produced = 0;
        for fib in fibs
            .chunks_exact(FIB_DATA_BYTES)
            .take(self.ready)
            .skip(self.next)
        {
            let fib = [Packet::new(self.index, PacketFlags::CRC_OK, fib)?];
            let p = self.parse.process(&fib, tail_mut(output, produced)?)?;
            self.next += p.consumed;
            produced += p.produced;
            if p.consumed == 0 {
                return Ok((produced, false));
            }
        }
        Ok((produced, true))
    }

    /// Decodes the full block in `coded`; its correct FIBs wait for [`texts`](Self::texts).
    #[allow(
        clippy::large_stack_frames,
        reason = "clippy counts the temporary of every `?` separately; the real frame is small"
    )]
    fn decode(&mut self) -> Result<()> {
        self.index = self.frame + (self.block * CODED) as u64;
        self.block += 1;
        (self.next, self.ready, self.filled) = (0, 0, 0);
        let bytes = self.bytes.as_mut();
        let (soft, rest) = bytes.split_at_mut_checked(CODED).ok_or(internal())?;
        let (mother, rest) = rest.split_at_mut_checked(MOTHER).ok_or(internal())?;
        let (bits, fibs) = rest.split_at_mut_checked(STEPS).ok_or(internal())?;
        Sdrk.convert_out_real(&quantiser(SCALE)?, self.coded.as_ref(), soft)?;
        let (soft, mother) = (
            bytemuck::cast_slice::<u8, i8>(soft),
            bytemuck::cast_slice_mut::<u8, i8>(mother),
        );
        dab::fic()?.depuncture(soft, mother)?;
        Sdrk.viterbi_zero_tail(&code()?, mother, self.decisions.as_mut(), bits)?;
        // The energy dispersal begins anew in every block (clause 10).
        let mut register = dab::energy_dispersal()?;
        for b in bits.iter_mut() {
            *b ^= register.next_bit();
        }
        let mut slots = fibs.chunks_exact_mut(FIB_DATA_BYTES);
        for fib in bits.chunks_exact(FIB_BYTES * 8) {
            self.total += 1;
            let (data, crc) = (fib.split_at_checked(FIB_DATA_BYTES * 8)).ok_or(internal())?;
            let number = |bits: &[u8]| bits.iter().fold(0u32, |v, &b| v << 1 | u32::from(b));
            if crc_bits(&FIB_CRC, data) != number(crc) {
                continue;
            }
            self.correct += 1;
            self.ready += 1;
            let slot = slots.next().ok_or(internal())?;
            for (to, byte) in slot.iter_mut().zip(data.chunks_exact(8)) {
                *to = number(byte) as u8;
            }
        }
        Ok(())
    }
}

/// FIC decoder of DAB: `f32` soft bits with frame-start [`Packets`] in, [`Packets`] of JSON text
/// out.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, Block, DabFicDecodeBlock, DabFicDecodeConfig};
/// use sdrk_kernels::Rate;
/// let (cfg, rate) = (DabFicDecodeConfig::default(), Rate::hz(2_400_000)?);
/// let mut mem = vec![0u8; DabFicDecodeBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, rate)? + 16];
/// let b = DabFicDecodeBlock::new(&cfg, rate, &mut ArenaStorage::new(&mut mem))?;
/// assert_eq!(b.reading(0), Some(("fibs", 0.0)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct DabFicDecodeBlock<S: Storage> {
    demux: FieldDemuxBlock<S>,
    decoder: FicDecoder<S>,
    /// The frame in the decoder.
    frame: Option<u64>,
    taken: usize,
    /// The last soft bit read is not reported as consumed: texts wait behind it.
    held: bool,
}

impl<S: Storage> core::fmt::Debug for DabFicDecodeBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DabFicDecodeBlock")
            .field("fibs", &self.fibs())
            .field("fibs_ok", &self.fibs_ok())
            .finish_non_exhaustive()
    }
}

fn internal() -> Error {
    Error::Core(sdrk_core::Error::Internal("dab_fic_decode"))
}

impl<S: Storage> DabFicDecodeBlock<S> {
    /// Creates the block.
    ///
    /// # Errors
    /// `Storage` if `storage` is too small.
    pub fn new(_config: &DabFicDecodeConfig, _rate_in: Rate, storage: &mut S) -> Result<Self> {
        Ok(Self {
            demux: FieldDemuxBlock::new(&DabFicDecodeConfig::demux(), storage)?,
            decoder: FicDecoder::new(storage)?,
            frame: None,
            taken: 0,
            held: false,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    ///
    /// # Errors
    /// None in practice.
    pub fn storage_bytes(_config: &DabFicDecodeConfig, _rate_in: Rate) -> Result<usize> {
        let mut plan = Plan::default();
        plan.add::<u8>(FieldDemuxBlock::<S>::storage_bytes(
            &DabFicDecodeConfig::demux(),
        )?)?;
        FicDecoder::<S>::plan(&mut plan)?;
        Ok(plan.bytes())
    }

    /// The FIBs decoded since the construction or the last reset.
    pub fn fibs(&self) -> u64 {
        self.decoder.fibs()
    }

    /// The FIBs of [`fibs`](Self::fibs) with a correct CRC.
    pub fn fibs_ok(&self) -> u64 {
        self.decoder.fibs_ok()
    }
}

impl<S: Storage> Block for DabFicDecodeBlock<S> {
    type In = Clocked<f32, Packets>;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: (&[f32], &[Packet]), output: &mut [Packet]) -> Result<Progress> {
        let (soft, starts) = input;
        let (soft, held) = unheld(soft, self.held);
        let (mut consumed, mut produced) = (0, 0);
        self.taken = 0;
        let waits = loop {
            let (texts, done) = self.decoder.texts(tail_mut(output, produced)?)?;
            produced += texts;
            if !done {
                break true;
            }
            let rest = (
                tail(soft, consumed)?,
                starts.get(self.taken..).unwrap_or_default(),
            );
            let p = self.demux.process(rest, self.decoder.coded_room()?)?;
            self.taken += self.demux.consumed_packets();
            consumed += p.consumed;
            if p.produced == 0 {
                break false;
            }
            // `field_demux` fills a frame that is cut short, so a block lies in one frame, and
            // the frame of the last output is that of all of them when the room is full.
            self.decoder.filled += p.produced;
            if self.decoder.filled < CODED {
                break false;
            }
            let frame = self.demux.frame_start();
            if frame != self.frame {
                self.frame = frame;
                self.decoder.frame = frame.ok_or(internal())?;
                self.decoder.block = 0;
            }
            self.decoder.decode()?;
        };
        let consumed = hold(&mut self.held, consumed + held, waits);
        Ok(Progress { consumed, produced })
    }

    /// At most one text per byte of the FIBs of a frame.
    fn timing(&self) -> BlockTiming {
        let most = Ratio::new(DAB_FIC_TEXTS_MAX as u64, FRAME_BITS as u64).unwrap_or(Ratio::ONE);
        BlockTiming {
            ratio: most,
            kind: RatioKind::Packets {
                max_per_input: most,
            },
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.demux.reset();
        self.decoder.reset();
        self.frame = None;
        self.taken = 0;
        self.held = false;
    }

    fn set_param(&mut self, _name: &str, _value: ParamValue) -> Result<()> {
        unknown()
    }

    fn param(&self, _name: &str) -> Result<ParamValue> {
        unknown()
    }

    fn min_input(&self) -> usize {
        FRAME_BITS
    }

    fn consumed_packets(&self) -> usize {
        self.taken
    }

    fn set_packet_origin(&mut self, origin: u64) {
        self.demux.set_packet_origin(origin);
    }

    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        self.decoder.reading(index)
    }
}
