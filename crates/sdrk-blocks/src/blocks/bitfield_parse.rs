//! `bitfield_parse`: byte packets to JSON text packets by a description table of
//! [`sdrk_proto::bit_fields`].

use core::marker::PhantomData;

use sdrk_kernels::{Delay, Progress, Ratio, RatioKind};
use sdrk_proto::bit_fields::{TABLE_NAMES, TABLES, Table, parse};
use sdrk_proto::{MAX_PACKET_BYTES, Packet, PacketFlags};

use super::unknown;
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// Description of the `bitfield_parse` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "bitfield_parse",
    summary: "Parses the bit fields of byte packets by a description table into JSON text packets.",
    details: "Reads the bytes of every packet, the most significant bit first, by the \
        description table and writes one packet of JSON text per element of the innermost \
        repetition, with the fields of the levels around it, so that every text can be read alone. \
        A packet of the output has the index of its input packet and the flag CRC_OK when the \
        input has it. What the table does not know leaves as the field raw in hexadecimal; an \
        element that ends before its last bit or goes beyond the bytes around it leaves as raw \
        with the field error. Input packets with the flag CRC_FAIL are skipped. Readings: parsed \
        (texts written), errors (texts with error), ignored (packets skipped). Pitfall: every \
        element is written each time it arrives; a transmission that repeats its tables gives \
        the same texts again. Cost: 60 per text, about 500 per packet.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Packets],
        description: "The messages, each in one packet without its checksum.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "One packet per element: the JSON text, the index of the message.",
    }],
    params: &[ParamDesc {
        name: "table",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: TABLE_NAMES,
            default: 0,
        },
        typical: "the table of the transmission",
        mutability: Mutability::Build,
        description: "The description table: the fields of the messages.",
    }],
    required: &[],
};

/// Configuration of [`BitfieldParseBlock`]. In Rust any table serves, also one that is not in
/// [`TABLES`].
///
/// ```
/// use sdrk_blocks::{BitfieldParseConfig, ParamValue};
/// let mut cfg = BitfieldParseConfig::default();
/// assert_eq!(cfg.table.name, sdrk_proto::bit_fields::TABLE_NAMES[0]);
/// cfg.set("table", ParamValue::Choice(0))?;
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BitfieldParseConfig {
    /// The description table.
    pub table: &'static Table,
}

impl Default for BitfieldParseConfig {
    fn default() -> Self {
        Self {
            table: TABLES.first().copied().unwrap_or(&Table {
                name: "",
                elements: &[],
            }),
        }
    }
}

impl BitfieldParseConfig {
    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        let table = TABLES.get(usize::from(value.as_choice()?));
        self.table = table.ok_or(Error::WrongParamType)?;
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for a table that is not in [`TABLES`].
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        if name != "table" {
            return unknown();
        }
        TABLES
            .iter()
            .position(|t| *t == self.table)
            .and_then(|i| u16::try_from(i).ok())
            .map(ParamValue::Choice)
            .ok_or(Error::WrongParamType)
    }
}

/// Bit-field parser: byte [`Packets`] in, [`Packets`] of JSON text out.
///
/// ```
/// use sdrk_blocks::{ArenaStorage, BitfieldParseBlock, BitfieldParseConfig, Block, Packet};
/// use sdrk_proto::{PacketFlags, dab};
/// let cfg = BitfieldParseConfig { table: &dab::FIB };
/// let mut arena = ArenaStorage::new(&mut []);
/// let mut b = BitfieldParseBlock::new(&cfg, &mut arena)?;
/// // FIG 0/19: one announcement in the cluster 1, sub-channel 5.
/// let fib = [0x05, 0x13, 0x01, 0x00, 0x02, 0x85, 0xFF, 0x00];
/// let input = [Packet::new(77, PacketFlags::CRC_OK, &fib)?];
/// let mut out = [Packet::default(); 4];
/// let p = b.process(&input, &mut out)?;
/// assert_eq!((p.consumed, p.produced, out[0].index), (1, 1, 77));
/// assert!(out[0].data().ends_with(br#""cluster":1,"asw":2,"new":true,"subchid":5}"#));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct BitfieldParseBlock<S: Storage> {
    config: BitfieldParseConfig,
    /// Texts of the first packet of the input that are already written.
    written: usize,
    parsed: u64,
    errors: u64,
    ignored: u64,
    _storage: PhantomData<fn() -> S>,
}

impl<S: Storage> BitfieldParseBlock<S> {
    /// Creates the block; it needs no storage.
    ///
    /// # Errors
    /// None in practice.
    pub fn new(config: &BitfieldParseConfig, _storage: &mut S) -> Result<Self> {
        Ok(Self {
            config: *config,
            written: 0,
            parsed: 0,
            errors: 0,
            ignored: 0,
            _storage: PhantomData,
        })
    }

    /// Exact bytes of storage the block needs (zero).
    ///
    /// # Errors
    /// None in practice.
    pub fn storage_bytes(_config: &BitfieldParseConfig) -> Result<usize> {
        Ok(Plan::default().bytes())
    }

    /// Texts written so far.
    pub fn parsed(&self) -> u64 {
        self.parsed
    }

    /// Texts with the field `error`.
    pub fn errors(&self) -> u64 {
        self.errors
    }

    /// Packets skipped for their flag `CRC_FAIL`.
    pub fn ignored(&self) -> u64 {
        self.ignored
    }

    /// Writes the texts of `packet` that are not written yet into `out`; their number and whether
    /// all are.
    fn texts(&mut self, packet: &Packet, out: &mut [Packet]) -> (usize, bool) {
        let skip = self.written;
        let flags = if packet.flags.contains(PacketFlags::CRC_OK) {
            PacketFlags::CRC_OK
        } else {
            PacketFlags::NONE
        };
        let (mut seen, mut errors) = (0usize, 0);
        parse(self.config.table, packet.data(), &mut |json| {
            let slot = seen.checked_sub(skip).and_then(|i| out.get_mut(i));
            seen += 1;
            // A text has at most the size of a packet.
            if let (Some(slot), Ok(p)) = (slot, Packet::new(packet.index, flags, json.as_bytes())) {
                errors += u64::from(has_error(json.as_bytes()));
                *slot = p;
            }
        });
        let all = seen.saturating_sub(skip);
        let n = all.min(out.len());
        self.parsed += n as u64;
        self.errors += errors;
        self.written = if n == all { 0 } else { skip + n };
        (n, n == all)
    }
}

/// Whether the last field of a text is `error`.
fn has_error(text: &[u8]) -> bool {
    core::str::from_utf8(text).is_ok_and(|t| {
        sdrk_proto::bit_fields::Fields::new(t)
            .last()
            .is_some_and(|f| f.0 == "error")
    })
}

impl<S: Storage> Block for BitfieldParseBlock<S> {
    type In = Packets;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[Packet], output: &mut [Packet]) -> Result<Progress> {
        let (mut consumed, mut produced) = (0, 0);
        for packet in input {
            let room = output.get_mut(produced..).unwrap_or_default();
            if room.is_empty() {
                break;
            }
            if packet.flags.contains(PacketFlags::CRC_FAIL) {
                self.ignored += 1;
                consumed += 1;
                continue;
            }
            let (n, done) = self.texts(packet, room);
            produced += n;
            if !done {
                break;
            }
            consumed += 1;
        }
        Ok(Progress { consumed, produced })
    }

    /// At most one text per byte of a packet.
    fn timing(&self) -> BlockTiming {
        let most = Ratio::new(MAX_PACKET_BYTES as u64, 1).unwrap_or(Ratio::ONE);
        BlockTiming {
            ratio: most,
            kind: RatioKind::Packets {
                max_per_input: most,
            },
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.written = 0;
        self.parsed = 0;
        self.errors = 0;
        self.ignored = 0;
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        match DESCRIPTION.param(name) {
            Some(_) => Err(Error::ReadOnlyParameter),
            None => unknown(),
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        1
    }

    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        match index {
            0 => Some(("parsed", self.parsed as f64)),
            1 => Some(("errors", self.errors as f64)),
            2 => Some(("ignored", self.ignored as f64)),
            _ => None,
        }
    }
}
