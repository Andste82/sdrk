//! `additive_scramble`: the additive (LFSR) scrambler of byte packets or of a soft-bit stream,
//! the transmit side of `additive_descramble` (B-additive_scramble-1, B-additive_scramble-2).

use core::marker::PhantomData;

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::lfsr::Lfsr;
use sdrk_proto::{Packet, PacketFlags, dab, dvb};

use super::{unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The options of `sequence`, in index order.
const SEQUENCE_OPTIONS: &[&str] = &["dab", "dvb", "explicit"];
/// The options of `restart`, in index order.
const RESTART_OPTIONS: &[&str] = &["block", "never"];

/// The parameters of `additive_scramble` and `additive_descramble`, in the order of the
/// description.
pub(crate) const ADDITIVE_PARAMS: &[ParamDesc] = &[
    ParamDesc {
        name: "sequence",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: SEQUENCE_OPTIONS,
            default: 0,
        },
        typical: "dab for the energy dispersal of DAB, dvb for DVB-T",
        mutability: Mutability::Build,
        description: "The register: dab (x^9 + x^5 + 1, all ones, EN 300 401 clause 10, \
            sdrk_proto::dab::energy_dispersal), dvb (1 + x^14 + x^15, 100101010000000, EN 300 \
            744 clause 4.3.1, sdrk_proto::dvb::energy_dispersal) or explicit (degree, taps, \
            seed of sdrk_proto::lfsr::Lfsr).",
    },
    ParamDesc {
        name: "degree",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 32,
            default: Some(9),
        },
        typical: "the degree of the polynomial",
        mutability: Mutability::Build,
        description: "The degree n of the register of sequence explicit.",
    },
    ParamDesc {
        name: "taps",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 2,
            max: 1 << 33,
            default: Some(0b10_0010_0000),
        },
        typical: "bit i for the coefficient of x^i, bit degree set",
        mutability: Mutability::Build,
        description: "The connection polynomial of sequence explicit: bit i for c_i of 1 + sum \
            c_i x^i, i = 1 to degree.",
    },
    ParamDesc {
        name: "seed",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: u32::MAX as i64,
            default: Some(0x1FF),
        },
        typical: "all ones",
        mutability: Mutability::Build,
        description: "The history of sequence explicit at a restart: bit i - 1 for p(k - i).",
    },
    ParamDesc {
        name: "restart",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: RESTART_OPTIONS,
            default: 0,
        },
        typical: "block",
        mutability: Mutability::Build,
        description: "block: the register restarts at every block (block_bytes, block_bits); \
            never: it runs from the start or the last reset on.",
    },
    ParamDesc {
        name: "block_bytes",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: 1 << 30,
            default: Some(0),
        },
        typical: "0 (every payload) for DAB, 1504 (8 packets of 188 bytes) for DVB-T",
        mutability: Mutability::Build,
        description: "Byte packets: the bytes of a block, counted across the packets; 0 for one \
            block per payload (the fragments of a payload, CONTINUED, are one block).",
    },
    ParamDesc {
        name: "block_bits",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: 1 << 30,
            default: Some(0),
        },
        typical: "the bits of a logical frame (DAB)",
        mutability: Mutability::Build,
        description: "Soft-bit streams: the bits of a block; 0 for no restart.",
    },
    ParamDesc {
        name: "skip_bytes",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: 1 << 30,
            default: Some(0),
        },
        typical: "0; 1 for the sync byte of DVB-T",
        mutability: Mutability::Build,
        description: "Byte packets: in every skip_period bytes of a block the first skip_bytes \
            pass unchanged. The register starts with the first byte it scrambles and runs over \
            every byte after it, passed or not (the sync bytes of EN 300 744 clause 4.3.1).",
    },
    ParamDesc {
        name: "skip_period",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 1 << 30,
            default: Some(188),
        },
        typical: "188 for DVB-T",
        mutability: Mutability::Build,
        description: "Byte packets: the period of skip_bytes.",
    },
];

/// Description of the `additive_scramble` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "additive_scramble",
    summary: "Adds the sequence of a shift register to byte packets or soft bits (DAB, DVB-T energy dispersal).",
    details: "Adds the sequence of the register (sequence) modulo 2 to the bits: on byte \
        packets 8 bits per byte, the first sequence bit to the most significant bit; on a \
        soft-bit stream the sign of every value whose sequence bit is 1 flips (0 - v, so an \
        erasure stays 0.0 and a bit given as +1.0 or -1.0 is the hard bit). The register \
        restarts at every block (restart block: block_bytes bytes counted across packets, or \
        each payload with its fragments for block_bytes 0; block_bits values of a stream), and \
        at a reset. skip_bytes of every skip_period bytes of a block pass unchanged while the \
        register runs. The same operation as additive_descramble: the inverse of itself with \
        the same parameters. Packets keep their index and flags; the rate does not change.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Packets, PortType::F32],
        description: "Byte packets, or soft bits (above 0 is a 1).",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets, PortType::F32],
        description: "The scrambled packets or soft bits, the type of the input.",
    }],
    params: ADDITIVE_PARAMS,
    required: &[],
};

/// The register choice of [`AdditiveScrambleConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AdditiveSequence {
    /// `sdrk_proto::dab::energy_dispersal`.
    Dab,
    /// `sdrk_proto::dvb::energy_dispersal`.
    Dvb,
    /// `degree`, `taps`, `seed`.
    Explicit,
}

/// Configuration of the additive scramblers ([`AdditiveScrambleBlock`],
/// [`AdditiveScrambleRealBlock`] and their descramblers).
///
/// ```
/// use sdrk_blocks::{AdditiveScrambleConfig, ParamValue};
/// let mut cfg = AdditiveScrambleConfig::default(); // dab, a restart per payload
/// let mut l = cfg.register()?;
/// assert_eq!((0..6).map(|_| l.next_bit()).collect::<Vec<_>>(), [0, 0, 0, 0, 0, 1]);
/// cfg.set("sequence", ParamValue::Choice(1))?; // dvb
/// assert_eq!(cfg.register()?.degree(), 15);
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdditiveScrambleConfig {
    /// The register.
    pub sequence: AdditiveSequence,
    /// The degree of sequence explicit.
    pub degree: u32,
    /// Its taps (bit `i` for `c_i`).
    pub taps: u64,
    /// Its history at a restart.
    pub seed: u32,
    /// Whether the register restarts at every block.
    pub restart: bool,
    /// The bytes of a block of packets (0: every payload).
    pub block_bytes: usize,
    /// The values of a block of a stream (0: no restart).
    pub block_bits: usize,
    /// The bytes that pass unchanged in every `skip_period`.
    pub skip_bytes: usize,
    /// The period of `skip_bytes`.
    pub skip_period: usize,
}

impl Default for AdditiveScrambleConfig {
    fn default() -> Self {
        Self {
            sequence: AdditiveSequence::Dab,
            degree: 9,
            taps: 0b10_0010_0000,
            seed: 0x1FF,
            restart: true,
            block_bytes: 0,
            block_bits: 0,
            skip_bytes: 0,
            skip_period: 188,
        }
    }
}

impl AdditiveScrambleConfig {
    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = ADDITIVE_PARAMS
            .iter()
            .find(|p| p.name == name)
            .ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "sequence" => {
                self.sequence = match value.as_choice()? {
                    0 => AdditiveSequence::Dab,
                    1 => AdditiveSequence::Dvb,
                    _ => AdditiveSequence::Explicit,
                };
            }
            "degree" => {
                self.degree = u32::try_from(value.as_i64()?).map_err(|_| Error::WrongParamType)?;
            }
            "taps" => {
                self.taps = u64::try_from(value.as_i64()?).map_err(|_| Error::WrongParamType)?;
            }
            "seed" => {
                self.seed = u32::try_from(value.as_i64()?).map_err(|_| Error::WrongParamType)?;
            }
            "restart" => self.restart = value.as_choice()? == 0,
            "block_bytes" => self.block_bytes = value.as_usize()?,
            "block_bits" => self.block_bits = value.as_usize()?,
            "skip_bytes" => self.skip_bytes = value.as_usize()?,
            "skip_period" => self.skip_period = value.as_usize()?,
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
            "sequence" => ParamValue::Choice(match self.sequence {
                AdditiveSequence::Dab => 0,
                AdditiveSequence::Dvb => 1,
                AdditiveSequence::Explicit => 2,
            }),
            "degree" => ParamValue::I64(i64::from(self.degree)),
            "taps" => ParamValue::I64(i64::try_from(self.taps).unwrap_or(i64::MAX)),
            "seed" => ParamValue::I64(i64::from(self.seed)),
            "restart" => ParamValue::Choice(u16::from(!self.restart)),
            "block_bytes" => ParamValue::I64(self.block_bytes as i64),
            "block_bits" => ParamValue::I64(self.block_bits as i64),
            "skip_bytes" => ParamValue::I64(self.skip_bytes as i64),
            "skip_period" => ParamValue::I64(self.skip_period as i64),
            _ => return unknown(),
        })
    }

    /// The register at a restart.
    ///
    /// # Errors
    /// `InvalidParameter` when the explicit register is invalid.
    pub fn register(&self) -> Result<Lfsr> {
        match self.sequence {
            AdditiveSequence::Dab => Ok(dab::energy_dispersal()?),
            AdditiveSequence::Dvb => Ok(dvb::energy_dispersal()?),
            AdditiveSequence::Explicit => {
                Lfsr::new(self.degree, self.taps, self.seed).map_err(|_| Error::InvalidParameter {
                    name: "taps",
                    reason: "bit degree set, no bit 0 and nothing above degree",
                })
            }
        }
    }

    /// Checks the combination.
    ///
    /// # Errors
    /// `InvalidParameter` when the register is invalid or `skip_bytes` is not below
    /// `skip_period`.
    pub fn validate(&self) -> Result<()> {
        self.register()?;
        if self.skip_bytes >= self.skip_period {
            return Err(Error::InvalidParameter {
                name: "skip_bytes",
                reason: "skip_bytes must be below skip_period",
            });
        }
        Ok(())
    }
}

/// The scrambler of both kinds and both inputs: the register, the position in the block and
/// whether the register has started in it.
#[derive(Debug, Clone)]
pub(crate) struct Additive {
    config: AdditiveScrambleConfig,
    start: Lfsr,
    lfsr: Lfsr,
    /// Bytes or values of the block so far.
    pos: usize,
    /// Whether the register runs in the block (it starts with the first scrambled byte).
    running: bool,
    /// The index of the payload in progress: the last packet had `CONTINUED`. A packet with
    /// another index starts a new payload, so a lost last fragment drops only its own payload
    /// (R128), as in `sdrk_proto::packet::Assembler`.
    open: Option<u64>,
}

impl Additive {
    pub(crate) fn new(config: &AdditiveScrambleConfig) -> Result<Self> {
        config.validate()?;
        let start = config.register()?;
        Ok(Self {
            config: *config,
            lfsr: start.clone(),
            start,
            pos: 0,
            running: false,
            open: None,
        })
    }

    pub(crate) fn config(&self) -> AdditiveScrambleConfig {
        self.config
    }

    pub(crate) fn reset(&mut self) {
        self.restart();
        self.open = None;
    }

    fn restart(&mut self) {
        self.lfsr = self.start.clone();
        self.pos = 0;
        self.running = false;
    }

    /// The 8 next sequence bits, the first the most significant.
    fn next_byte(&mut self) -> u8 {
        let mut v = 0u8;
        for _ in 0..8 {
            v = v << 1 | self.lfsr.next_bit();
        }
        v
    }

    /// Scrambles the bytes of one packet.
    fn bytes(&mut self, data: &mut [u8]) {
        let (skip, period) = (self.config.skip_bytes, self.config.skip_period);
        for b in data {
            if self.config.restart
                && self.config.block_bytes != 0
                && self.pos == self.config.block_bytes
            {
                self.restart();
            }
            let passes = skip != 0 && self.pos % period < skip;
            if passes {
                if self.running {
                    self.next_byte();
                }
            } else {
                self.running = true;
                *b ^= self.next_byte();
            }
            self.pos += 1;
        }
    }

    /// Scrambles one packet.
    pub(crate) fn packet(&mut self, p: &Packet) -> Result<Packet> {
        if self.config.restart && self.config.block_bytes == 0 && self.open != Some(p.index) {
            self.restart();
        }
        let mut buf = [0u8; sdrk_proto::MAX_PACKET_BYTES];
        let len = p.len();
        let data = buf.get_mut(..len).unwrap_or(&mut []);
        data.copy_from_slice(p.data());
        self.bytes(data);
        self.open = p.flags.contains(PacketFlags::CONTINUED).then_some(p.index);
        Ok(Packet::new(p.index, p.flags, data)?)
    }

    /// Scrambles soft bits: the sign of a value flips where the sequence bit is 1.
    pub(crate) fn soft(&mut self, input: &[f32], output: &mut [f32]) {
        let block = if self.config.restart {
            self.config.block_bits
        } else {
            0
        };
        for (o, &x) in output.iter_mut().zip(input) {
            if block != 0 && self.pos == block {
                self.restart();
            }
            *o = if self.lfsr.next_bit() == 1 {
                0.0 - x
            } else {
                x
            };
            self.pos += 1;
        }
    }
}

/// The packet block of both kinds.
pub(crate) fn process_packets(
    s: &mut Additive,
    input: &[Packet],
    output: &mut [Packet],
) -> Result<Progress> {
    let n = input.len().min(output.len());
    for (o, p) in output.iter_mut().zip(input).take(n) {
        *o = s.packet(p)?;
    }
    Ok(Progress {
        consumed: n,
        produced: n,
    })
}

/// The timing of the packet blocks: one packet out per packet in.
pub(crate) fn packet_timing() -> BlockTiming {
    BlockTiming {
        ratio: Ratio::ONE,
        kind: RatioKind::Packets {
            max_per_input: Ratio::ONE,
        },
        delay: Delay::ZERO,
    }
}

macro_rules! additive_block {
    ($name:ident, $desc:path, $in:ty, $doc:literal, $process:expr, $timing:expr) => {
        #[doc = $doc]
        #[derive(Debug)]
        pub struct $name<S: Storage> {
            inner: Additive,
            _storage: PhantomData<fn() -> S>,
        }

        impl<S: Storage> $name<S> {
            /// Creates the block; it needs no storage.
            ///
            /// # Errors
            /// `InvalidParameter` for an invalid register or skip.
            pub fn new(
                config: &AdditiveScrambleConfig,
                _rate_in: Rate,
                _storage: &mut S,
            ) -> Result<Self> {
                Ok(Self {
                    inner: Additive::new(config)?,
                    _storage: PhantomData,
                })
            }

            /// Exact bytes of storage the block needs (zero).
            ///
            /// # Errors
            /// None in practice.
            pub fn storage_bytes(
                _config: &AdditiveScrambleConfig,
                _rate_in: Rate,
            ) -> Result<usize> {
                Ok(Plan::default().bytes())
            }

            /// Output rate: the input rate.
            ///
            /// # Errors
            /// None today.
            pub fn rate_out(_config: &AdditiveScrambleConfig, rate_in: Rate) -> Result<Rate> {
                Ok(rate_in)
            }

            /// The configuration of the block.
            pub fn config(&self) -> AdditiveScrambleConfig {
                self.inner.config()
            }
        }

        impl<S: Storage> Block for $name<S> {
            type In = $in;
            type Out = $in;

            fn description(&self) -> &'static BlockDescription {
                &$desc
            }

            fn process(
                &mut self,
                input: <$in as crate::ports::Ports>::Ref<'_>,
                output: <$in as crate::ports::Ports>::Mut<'_>,
            ) -> Result<Progress> {
                $process(&mut self.inner, input, output)
            }

            fn timing(&self) -> BlockTiming {
                $timing
            }

            fn reset(&mut self) {
                self.inner.reset();
            }

            fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
                match $desc.param(name) {
                    Some(_) => Err(Error::ReadOnlyParameter),
                    None => unknown(),
                }
            }

            fn param(&self, name: &str) -> Result<ParamValue> {
                self.inner.config().get(name)
            }

            fn min_input(&self) -> usize {
                1
            }
        }
    };
}

/// The soft-bit block of both kinds.
pub(crate) fn process_soft(
    s: &mut Additive,
    input: &[f32],
    output: &mut [f32],
) -> Result<Progress> {
    let n = input.len().min(output.len());
    s.soft(super::head(input, n)?, super::head_mut(output, n)?);
    Ok(Progress {
        consumed: n,
        produced: n,
    })
}

additive_block!(
    AdditiveScrambleBlock,
    DESCRIPTION,
    crate::Packets,
    "The additive scrambler of byte packets ([`AdditiveScrambleConfig`]): every byte XOR 8 bits \
     of the register, the first the most significant; index and flags stay.\n\n\
     ```\n\
     use sdrk_kernels::Rate;\n\
     use sdrk_blocks::{AdditiveScrambleBlock, AdditiveScrambleConfig, ArenaStorage, Block, Packet};\n\
     use sdrk_proto::PacketFlags;\n\
     let mut arena = ArenaStorage::new(&mut []);\n\
     let cfg = AdditiveScrambleConfig::default(); // dab: 0000 0111 1011 1110 ...\n\
     let mut s = AdditiveScrambleBlock::new(&cfg, Rate::hz(1)?, &mut arena)?;\n\
     let p = Packet::new(5, PacketFlags::NONE, &[0, 0])?;\n\
     let mut out = [Packet::default(); 1];\n\
     s.process(&[p], &mut out)?;\n\
     assert_eq!((out[0].index, out[0].data()), (5, &[0x07, 0xBE][..]));\n\
     # Ok::<(), Box<dyn std::error::Error>>(())\n\
     ```",
    process_packets,
    packet_timing()
);

additive_block!(
    AdditiveScrambleRealBlock,
    DESCRIPTION,
    f32,
    "The additive scrambler of a soft-bit stream ([`AdditiveScrambleConfig`]): the sign of \
     every value whose sequence bit is 1 flips (`0 - v`).\n\n\
     ```\n\
     use sdrk_kernels::Rate;\n\
     use sdrk_blocks::{AdditiveScrambleConfig, AdditiveScrambleRealBlock, ArenaStorage, Block};\n\
     let mut arena = ArenaStorage::new(&mut []);\n\
     let cfg = AdditiveScrambleConfig::default();\n\
     let mut s = AdditiveScrambleRealBlock::new(&cfg, Rate::hz(1000)?, &mut arena)?;\n\
     let mut out = [0.0f32; 8];\n\
     s.process(&[-1.0; 8], &mut out)?;\n\
     assert_eq!(out, [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);\n\
     # Ok::<(), Box<dyn std::error::Error>>(())\n\
     ```",
    process_soft,
    unit_timing()
);

pub(crate) use additive_block;
