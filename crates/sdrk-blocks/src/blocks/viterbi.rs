//! `viterbi`: soft bits in blocks to the decoded bytes as packets, around the kernel `viterbi`
//! (B-viterbi-1 to B-viterbi-3).

use sdrk_core::kernels::conv::{ConvCode, ConvolutionalEncode, Viterbi};
use sdrk_core::kernels::convert::ConvertOutReal;
use sdrk_io::{FullScale, SampleFormat, formats};
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::{MAX_PACKET_BYTES, Packet, PacketFlags};

use super::{head_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue, check_runtime};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The options of `code`, in index order.
const CODE_OPTIONS: &[&str] = &["k5_r4", "k7_r2", "k7_r4"];
/// The options of `termination`, in index order.
const TERMINATION_OPTIONS: &[&str] = &["zero_tail"];

/// The largest block of soft bits.
pub const VITERBI_MAX_BLOCK_BITS: usize = 1 << 20;

/// Description of the `viterbi` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "viterbi",
    summary: "Soft-decision Viterbi decoder: blocks of soft bits of a convolutional code to packets of bytes.",
    details: "Cuts the stream of soft bits (counted from the start or the last reset) into \
        blocks of block_bits values, the n outputs of every step of the code in order; a block \
        is a whole terminated code word (zero start and the k - 1 zero tail bits of \
        termination zero_tail). Every block is quantised once to signed 8 bits with the full \
        scale scale (convert_out_real, an erasure 0.0 stays 0) and decoded by one call of the \
        kernel viterbi. The decoded bits without the tail leave as one packet per block, bytes \
        most significant bit first (the last byte filled with 0 bits), with the index of the \
        first soft bit of the block; a payload above 256 bytes goes as fragments of the same \
        index, every one but the last with CONTINUED. CORRECTED is set when the re-encoded bits \
        differ from the signs of the received soft bits that are not erasures. The reading \
        margin is the margin of the last block (the metric of state 0 minus the best other). \
        code: k5_r4 (k = 5, rate 1/4: 1 + D + D^4, 1 + D^2 + D^3 + D^4, 1 + D + D^2 + D^4, 1 + \
        D + D^3 + D^4), k7_r2 (171, 133 octal) or k7_r4 (k = 7, rate 1/4: 1 + D^2 + D^3 + D^5 \
        + D^6, 1 + D + D^2 + D^3 + D^6, 1 + D + D^4 + D^6, 1 + D^2 + D^3 + D^5 + D^6). \
        block_bits is a runtime parameter; a change takes the next block. After depuncture, block_bits \
        is the mother length of its profile.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "Soft bits of the mother code; above 0 is a 1, 0.0 an erasure.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "One packet per block with the decoded bits as bytes (fragments above 256 \
            bytes).",
    }],
    params: &[
        ParamDesc {
            name: "code",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: CODE_OPTIONS,
                default: 1,
            },
            typical: "k7_r2 or k7_r4",
            mutability: Mutability::Build,
            description: "The convolutional code by constraint length and rate: k5_r4, k7_r2 \
                (ConvCode::K7_R2) or k7_r4, the generators as in the details.",
        },
        ParamDesc {
            name: "termination",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: TERMINATION_OPTIONS,
                default: 0,
            },
            typical: "zero_tail",
            mutability: Mutability::Build,
            description: "zero_tail: every block starts in state 0 and ends with k - 1 zero \
                tail bits, which are dropped.",
        },
        ParamDesc {
            name: "block_bits",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: VITERBI_MAX_BLOCK_BITS as i64,
                default: Some(2060),
            },
            typical: "the mother bits of a punctured block with its tail, 4 (2304 + 6) = 9240",
            mutability: Mutability::Runtime,
            description: "The soft bits of a block, n times the steps (the decoded bits and the \
                k - 1 tail bits); at most max_block_bits. A change takes the next block.",
        },
        ParamDesc {
            name: "max_block_bits",
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: VITERBI_MAX_BLOCK_BITS as i64,
                default: Some(0),
            },
            typical: "0 for block_bits; the largest block of a run",
            mutability: Mutability::Build,
            description: "The largest block_bits of a run (the storage is sized for it); 0 for \
                block_bits.",
        },
        ParamDesc {
            name: "scale",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 1.0,
                max: 2_147_483_647.0,
                default: Some(32.0),
            },
            typical: "32 for soft bits of magnitude up to 4",
            mutability: Mutability::Runtime,
            description: "The full scale of the quantiser, an integer: q = sat8(round(x \
                scale)). A change takes the next block.",
        },
    ],
    required: &[],
};

/// The generators of `k5_r4`, bit `j` the coefficient of `D^j`.
const K5_R4_GENERATORS: [u16; 4] = [0b10011, 0b11101, 0b10111, 0b11011];
/// The generators of `k7_r4`, bit `j` the coefficient of `D^j`.
const K7_R4_GENERATORS: [u16; 4] = [0b110_1101, 0b100_1111, 0b101_0011, 0b110_1101];

/// The code choice of [`ViterbiConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ViterbiCode {
    /// `k = 5`, rate 1/4: `1 + D + D^4`, `1 + D^2 + D^3 + D^4`, `1 + D + D^2 + D^4`,
    /// `1 + D + D^3 + D^4`.
    K5R4,
    /// `ConvCode::K7_R2`.
    K7R2,
    /// `k = 7`, rate 1/4: `1 + D^2 + D^3 + D^5 + D^6`, `1 + D + D^2 + D^3 + D^6`,
    /// `1 + D + D^4 + D^6`, `1 + D^2 + D^3 + D^5 + D^6`.
    K7R4,
}

impl ViterbiCode {
    /// The code.
    ///
    /// # Errors
    /// None in practice (the generators are valid).
    pub fn code(self) -> Result<ConvCode> {
        Ok(match self {
            Self::K5R4 => ConvCode::new(5, &K5_R4_GENERATORS, 0)?,
            Self::K7R2 => ConvCode::K7_R2,
            Self::K7R4 => ConvCode::new(7, &K7_R4_GENERATORS, 0)?,
        })
    }

    fn index(self) -> u16 {
        match self {
            Self::K5R4 => 0,
            Self::K7R2 => 1,
            Self::K7R4 => 2,
        }
    }
}

/// The default of `scale`.
pub(crate) const SCALE: f64 = 32.0;

/// Configuration of [`ViterbiBlock`].
///
/// ```
/// use sdrk_blocks::{ParamValue, ViterbiConfig};
/// let mut cfg = ViterbiConfig::default();
/// cfg.set("code", ParamValue::Choice(2))?; // k7_r4
/// cfg.set("block_bits", ParamValue::I64(9240))?;
/// assert_eq!(cfg.decoded_bits()?, 2304);
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViterbiConfig {
    /// The code.
    pub code: ViterbiCode,
    /// The soft bits of a block.
    pub block_bits: usize,
    /// The largest block (0: `block_bits`).
    pub max_block_bits: usize,
    /// The full scale of the quantiser (an integer).
    pub scale: f64,
}

impl Default for ViterbiConfig {
    fn default() -> Self {
        Self {
            code: ViterbiCode::K7R2,
            block_bits: 2060,
            max_block_bits: 0,
            scale: SCALE,
        }
    }
}

fn invalid(name: &'static str, reason: &'static str) -> Error {
    Error::InvalidParameter { name, reason }
}

impl ViterbiConfig {
    /// Sets a parameter by its description name; checks kind and range (the combination is
    /// checked by [`validate`](Self::validate)).
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "code" => {
                self.code = match value.as_choice()? {
                    0 => ViterbiCode::K5R4,
                    2 => ViterbiCode::K7R4,
                    _ => ViterbiCode::K7R2,
                };
            }
            "termination" => {}
            "block_bits" => self.block_bits = value.as_usize()?,
            "max_block_bits" => self.max_block_bits = value.as_usize()?,
            "scale" => self.scale = value.as_f64()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        Ok(match name {
            "code" => ParamValue::Choice(self.code.index()),
            "termination" => ParamValue::Choice(0),
            "block_bits" => ParamValue::I64(self.block_bits as i64),
            "max_block_bits" => ParamValue::I64(self.max_block_bits as i64),
            "scale" => ParamValue::F64(self.scale),
            _ => return unknown(),
        })
    }

    /// The largest block: `max_block_bits`, or `block_bits` when it is 0.
    pub fn capacity(&self) -> usize {
        if self.max_block_bits == 0 {
            self.block_bits
        } else {
            self.max_block_bits
        }
    }

    /// The steps of a block of `bits` soft bits.
    fn steps_of(code: &ConvCode, bits: usize) -> Result<usize> {
        let n = code.outputs();
        let tail = code.constraint_length() as usize - 1;
        if !bits.is_multiple_of(n) || bits / n <= tail {
            return Err(invalid(
                "block_bits",
                "a multiple of the outputs of the code with more steps than the tail",
            ));
        }
        Ok(bits / n)
    }

    /// The decoded bits of a block, the tail dropped.
    ///
    /// # Errors
    /// The errors of [`validate`](Self::validate).
    pub fn decoded_bits(&self) -> Result<usize> {
        let code = self.code.code()?;
        let steps = Self::steps_of(&code, self.block_bits)?;
        Ok(steps - (code.constraint_length() as usize - 1))
    }

    /// Checks the combination.
    ///
    /// # Errors
    /// `InvalidParameter` when `block_bits` is no multiple of the outputs of the code, has no
    /// more steps than the tail, or exceeds `max_block_bits`, or when `scale` is no integer.
    pub fn validate(&self) -> Result<()> {
        let code = self.code.code()?;
        Self::steps_of(&code, self.block_bits)?;
        Self::steps_of(&code, self.capacity())?;
        if self.block_bits > self.capacity() {
            return Err(invalid(
                "block_bits",
                "block_bits may not exceed max_block_bits",
            ));
        }
        quantiser(self.scale)?;
        Ok(())
    }
}

/// The format of the quantiser with the full scale `scale` (an integer at least 1, K-viterbi-4).
pub(crate) fn quantiser(scale: f64) -> Result<SampleFormat> {
    if !(1.0..=2_147_483_647.0).contains(&scale) || f64::from(scale as u32) != scale {
        return Err(invalid("scale", "the full scale is an integer"));
    }
    formats::RS8
        .with_full_scale(FullScale::Explicit(scale as u32))
        .map_err(|_| invalid("scale", "the full scale is an integer"))
}

/// The packets of a payload of `bytes` bytes.
fn fragments_of(bytes: usize) -> usize {
    bytes.div_ceil(MAX_PACKET_BYTES).max(1)
}

/// The soft-decision Viterbi decoder of a stream of blocks ([`ViterbiConfig`]): `f32` soft bits
/// in, [`Packets`](crate::Packets) out.
///
/// The soft bits of a block are quantised into the storage as they arrive; the full block is
/// decoded by one call of `Viterbi::viterbi_zero_tail` on `sdrk_kernels::Sdrk`, re-encoded by
/// `convolutional_encode` to set `CORRECTED`, and its decoded bits (the tail dropped) are packed
/// into bytes, most significant bit first. The packets of a block (one, or the fragments of a
/// payload above 256 bytes) carry the input index of the first soft bit of the block, counted
/// since construction or the last reset. While packets of a block wait for room, no input is
/// consumed. Reading 0: `margin` of the last block. Storage: the `i8` soft bits, the decisions,
/// the decoded bits, the re-encoded bits and the bytes of the largest block.
///
/// ```
/// use sdrk_core::kernels::conv::{ConvCode, ConvolutionalEncode};
/// use sdrk_kernels::{Rate, Sdrk};
/// use sdrk_blocks::{ArenaStorage, Block, Packet, ParamValue, ViterbiBlock, ViterbiConfig};
/// let mut cfg = ViterbiConfig::default(); // k7_r2
/// cfg.set("block_bits", ParamValue::I64(2 * (16 + 6)))?;
/// let mut mem = vec![0u8; 1024];
/// let mut st = ArenaStorage::new(&mut mem);
/// let mut v = ViterbiBlock::new(&cfg, Rate::hz(1000)?, &mut st)?;
/// let mut bits = vec![0u8; 16 + 6];
/// bits[..16].copy_from_slice(&[1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
/// let mut coded = vec![0u8; 44];
/// Sdrk.convolutional_encode(&ConvCode::K7_R2, &bits, &mut coded)?;
/// let soft: Vec<f32> = coded.iter().map(|&c| if c == 1 { 1.0 } else { -1.0 }).collect();
/// let mut out = [Packet::default(); 2];
/// let p = v.process(&soft, &mut out)?;
/// assert_eq!((p.consumed, p.produced), (44, 1));
/// assert_eq!(out[0].data(), &[0xA5, 0xF0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ViterbiBlock<S: Storage> {
    config: ViterbiConfig,
    /// The largest block, fixed at construction.
    capacity: usize,
    code: ConvCode,
    /// The quantiser of the block in progress.
    format: SampleFormat,
    /// The quantiser of `scale` now, taken by the next block.
    next_format: SampleFormat,
    /// The `block_bits` of the block in progress.
    block: usize,
    soft: S::Buf<i8>,
    decisions: S::Buf<u32>,
    bits: S::Buf<u8>,
    coded: S::Buf<u8>,
    bytes: S::Buf<u8>,
    /// Soft bits of the block in progress.
    pos: usize,
    /// The input index of the first soft bit of the block in progress.
    start: u64,
    /// Input soft bits since construction or reset.
    count: u64,
    /// The payload of the decoded block that still has packets to send: its length, the bytes
    /// sent, its index and flags.
    pending: Option<(usize, usize, u64, PacketFlags)>,
    margin: i32,
}

impl<S: Storage> core::fmt::Debug for ViterbiBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ViterbiBlock")
            .field("config", &self.config)
            .field("pos", &self.pos)
            .field("margin", &self.margin)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> ViterbiBlock<S> {
    /// Creates the block; its buffers come from `storage`.
    ///
    /// # Errors
    /// `InvalidParameter` for an invalid combination, `Storage` when the storage is too small.
    pub fn new(config: &ViterbiConfig, _rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let code = config.code.code()?;
        let (soft, steps, words) = Self::sizes(config, &code)?;
        Ok(Self {
            config: *config,
            capacity: config.capacity(),
            code,
            format: quantiser(config.scale)?,
            next_format: quantiser(config.scale)?,
            block: config.block_bits,
            soft: storage.alloc::<i8>(soft)?,
            decisions: storage.alloc::<u32>(words)?,
            bits: storage.alloc::<u8>(steps)?,
            coded: storage.alloc::<u8>(soft)?,
            bytes: storage.alloc::<u8>(steps.div_ceil(8))?,
            pos: 0,
            start: 0,
            count: 0,
            pending: None,
            margin: 0,
        })
    }

    /// The soft bits, steps and decision words of the largest block.
    fn sizes(config: &ViterbiConfig, code: &ConvCode) -> Result<(usize, usize, usize)> {
        let soft = config.capacity();
        let steps = soft / code.outputs();
        let words = steps
            .checked_mul(code.decision_words())
            .ok_or_else(|| invalid("max_block_bits", "the decisions exceed the address space"))?;
        Ok((soft, steps, words))
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    ///
    /// # Errors
    /// The errors of the configuration.
    pub fn storage_bytes(config: &ViterbiConfig, _rate_in: Rate) -> Result<usize> {
        config.validate()?;
        let code = config.code.code()?;
        let (soft, steps, words) = Self::sizes(config, &code)?;
        let mut plan = Plan::default();
        plan.add::<i8>(soft)?;
        plan.add::<u32>(words)?;
        plan.add::<u8>(steps)?;
        plan.add::<u8>(soft)?;
        plan.add::<u8>(steps.div_ceil(8))?;
        Ok(plan.bytes())
    }

    /// The configuration of the block.
    pub fn config(&self) -> ViterbiConfig {
        self.config
    }

    /// The configuration with `name` set to `value`, checked against the storage.
    fn checked(&self, name: &str, value: ParamValue) -> Result<ViterbiConfig> {
        let mut next = self.config;
        next.set(name, value)?;
        next.validate()?;
        if next.block_bits > self.capacity {
            return Err(invalid(
                "block_bits",
                "block_bits may not exceed max_block_bits",
            ));
        }
        Ok(next)
    }

    /// The margin of the last decoded block.
    pub fn margin(&self) -> i32 {
        self.margin
    }

    /// The packets per input soft bit: the fragments of the payload of a block of the current
    /// `block_bits` per `block_bits`. After a change to a smaller block the rate is higher until
    /// the queues follow; no packet is lost, as packets wait in the block while there is no
    /// output room and no input is taken then.
    fn max_per_input(&self) -> Ratio {
        let decoded = self.config.decoded_bits().unwrap_or(1);
        let frags = fragments_of(decoded.div_ceil(8)) as u64;
        Ratio::new(frags, self.config.block_bits.max(1) as u64).unwrap_or(Ratio::ONE)
    }

    /// Decodes the full block; leaves its payload pending.
    fn decode(&mut self) -> Result<()> {
        let n = self.code.outputs();
        let steps = self.block / n;
        let words = steps * self.code.decision_words();
        let tail = self.code.constraint_length() as usize - 1;
        let soft = self.soft.as_ref().get(..self.block).unwrap_or(&[]);
        let bits = head_mut(self.bits.as_mut(), steps)?;
        let decisions = head_mut(self.decisions.as_mut(), words)?;
        let info = Sdrk.viterbi_zero_tail(&self.code, soft, decisions, bits)?;
        self.margin = info.margin;
        // The decoded path re-encoded: a difference to a received sign is a corrected bit.
        let coded = head_mut(self.coded.as_mut(), self.block)?;
        Sdrk.convolutional_encode(&self.code, bits, coded)?;
        let corrected = soft
            .iter()
            .zip(coded.iter())
            .any(|(&q, &c)| q != 0 && (q > 0) != (c == 1));
        let decoded = steps - tail;
        let len = decoded.div_ceil(8);
        let bytes = head_mut(self.bytes.as_mut(), len)?;
        bytes.fill(0);
        for (byte, chunk) in bytes
            .iter_mut()
            .zip(bits.get(..decoded).unwrap_or(&[]).chunks(8))
        {
            let mut v = 0u8;
            for (k, &b) in chunk.iter().enumerate() {
                v |= (b & 1) << (7 - k);
            }
            *byte = v;
        }
        let flags = if corrected {
            PacketFlags::CORRECTED
        } else {
            PacketFlags::NONE
        };
        self.pending = Some((len, 0, self.start, flags));
        Ok(())
    }

    /// Writes the waiting packets into `out`; returns their number and whether all went.
    fn drain(&mut self, out: &mut [Packet]) -> Result<(usize, bool)> {
        let Some((len, mut sent, index, flags)) = self.pending else {
            return Ok((0, true));
        };
        let mut produced = 0;
        let payload = self.bytes.as_ref().get(..len).unwrap_or(&[]);
        for slot in out.iter_mut() {
            let end = (sent + MAX_PACKET_BYTES).min(len);
            let part = payload.get(sent..end).unwrap_or(&[]);
            let mut f = flags;
            if end < len {
                f |= PacketFlags::CONTINUED;
            }
            *slot = Packet::new(index, f, part)?;
            produced += 1;
            sent = end;
            if sent == len {
                self.pending = None;
                return Ok((produced, true));
            }
        }
        self.pending = Some((len, sent, index, flags));
        Ok((produced, false))
    }
}

impl<S: Storage> Block for ViterbiBlock<S> {
    type In = f32;
    type Out = crate::Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [Packet]) -> Result<Progress> {
        let (mut consumed, mut produced) = (0usize, 0usize);
        loop {
            let (p, done) = self.drain(output.get_mut(produced..).unwrap_or(&mut []))?;
            produced += p;
            if !done {
                break;
            }
            let rest = input.get(consumed..).unwrap_or(&[]);
            if rest.is_empty() {
                break;
            }
            if self.pos == 0 {
                // A block starts: it takes the block_bits and the scale of now.
                self.block = self.config.block_bits;
                self.format = self.next_format;
                self.start = self.count;
            }
            let take = (self.block - self.pos).min(rest.len());
            let dst = self
                .soft
                .as_mut()
                .get_mut(self.pos..self.pos + take)
                .ok_or(Error::Core(sdrk_core::Error::Internal("viterbi block")))?;
            let src = rest.get(..take).unwrap_or(&[]);
            <Sdrk as ConvertOutReal<f32>>::convert_out_real(
                &Sdrk,
                &self.format,
                src,
                bytemuck::cast_slice_mut(dst),
            )?;
            self.pos += take;
            consumed += take;
            self.count = self.count.wrapping_add(take as u64);
            if self.pos == self.block {
                self.pos = 0;
                self.decode()?;
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let r = self.max_per_input();
        BlockTiming {
            ratio: r,
            kind: RatioKind::Packets { max_per_input: r },
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.start = 0;
        self.count = 0;
        self.pending = None;
        self.margin = 0;
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        check_runtime(p, &value)?;
        let next = self.checked(p.name, value)?;
        self.next_format = quantiser(next.scale)?;
        self.config = next;
        Ok(())
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        check_runtime(p, value)?;
        self.checked(p.name, *value).map(|_| ())
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        self.config.block_bits
    }

    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        (index == 0).then(|| ("margin", f64::from(self.margin)))
    }
}
