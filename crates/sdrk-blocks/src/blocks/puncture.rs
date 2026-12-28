//! `puncture`: the puncturing of a mother code by a pattern profile or an index rule, the
//! transmit side of `depuncture` (B-depuncture-1 to B-depuncture-3).

use core::marker::PhantomData;

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::dab::{self, EepProfile};
use sdrk_proto::dvb::{self, CodeRate};
use sdrk_proto::fec::{IndexPuncture, PatternCursor, PatternPuncture, PatternSegment};

use super::unknown;
use crate::block::{Block, BlockTiming, ParamValue, check_runtime};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The options of `rule`, in index order.
const RULE_OPTIONS: &[&str] = &["index", "pattern"];
/// The options of `mode`, in index order.
const MODE_OPTIONS: &[&str] = &["block", "stream"];
/// The options of `profile`, in index order.
const PROFILE_OPTIONS: &[&str] = &[
    "pattern", "dab_fic", "dab_eep", "dab_uep", "dvb_1_2", "dvb_2_3", "dvb_3_4", "dvb_5_6",
    "dvb_7_8",
];
/// The options of `dab_protection`, in index order (the order of [`EepProfile::ALL`]).
const PROTECTION_OPTIONS: &[&str] = &["1a", "2a", "3a", "4a", "1b", "2b", "3b", "4b"];

/// The parameters of `puncture` and `depuncture`, in the order of the description.
pub(crate) const PUNCTURE_PARAMS: &[ParamDesc] = &[
    ParamDesc {
        name: "outputs",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 2,
            max: 4,
            default: Some(4),
        },
        typical: "4 for DAB, 2 for DVB-T and IEEE 802.11",
        mutability: Mutability::Build,
        description: "The outputs of the mother code per input bit (rate 1/outputs); every \
            pattern covers whole steps of the code.",
    },
    ParamDesc {
        name: "rule",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: RULE_OPTIONS,
            default: 1,
        },
        typical: "pattern",
        mutability: Mutability::Build,
        description: "pattern: the profile of bit patterns of profile; index: the index rule of \
            EN 300 392-2 clause 8.2.3.1 (index_mask, index_group, index_extra_every, \
            index_block).",
    },
    ParamDesc {
        name: "mode",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: MODE_OPTIONS,
            default: 0,
        },
        typical: "block for DAB, stream for DVB-T",
        mutability: Mutability::Build,
        description: "block: the whole profile applies to every block of the stream (a block \
            is the sum of the segments in mother bits, then the padding); stream: one pattern \
            repeats on the stream (a profile of one segment; repeat does not matter).",
    },
    ParamDesc {
        name: "profile",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: PROFILE_OPTIONS,
            default: 0,
        },
        typical: "dab_eep with dab_protection and dab_size of the sub-channel",
        mutability: Mutability::Runtime,
        description: "The profile of rule pattern: pattern (the one segment of pattern, \
            pattern_bits and repeat), dab_fic (the FIC of mode I, EN 300 401 clause 11.2), \
            dab_eep (equal error protection dab_protection for dab_size capacity units, \
            clause 11.3.2), dab_uep (unequal error protection, the entry dab_uep_index of table \
            8, clause 11.3.1), dvb_1_2 to dvb_7_8 (EN 300 744 clause 4.3.3, on outputs 2). A \
            change takes effect at the next block start.",
    },
    ParamDesc {
        name: "pattern",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: u32::MAX as i64,
            default: Some(15),
        },
        typical: "0b110110 (rate 3/4 of a code of rate 1/2)",
        mutability: Mutability::Runtime,
        description: "The bit pattern of profile pattern over the mother bits, the first bit the \
            most significant of pattern_bits bits; 1 is sent.",
    },
    ParamDesc {
        name: "pattern_bits",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 32,
            default: Some(4),
        },
        typical: "a multiple of outputs",
        mutability: Mutability::Runtime,
        description: "The length of pattern in mother bits, a multiple of outputs.",
    },
    ParamDesc {
        name: "repeat",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 1 << 24,
            default: Some(1),
        },
        typical: "1",
        mutability: Mutability::Runtime,
        description: "How often pattern is applied per block in mode block.",
    },
    ParamDesc {
        name: "dab_protection",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: PROTECTION_OPTIONS,
            default: 2,
        },
        typical: "3a",
        mutability: Mutability::Runtime,
        description: "The equal error protection of profile dab_eep: 1a to 4a (set A, 8n kbit/s) \
            or 1b to 4b (set B, 32n kbit/s).",
    },
    ParamDesc {
        name: "dab_size",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 864,
            default: Some(72),
        },
        typical: "72 (96 kbit/s at 3a)",
        mutability: Mutability::Runtime,
        description: "The sub-channel size of profile dab_eep in capacity units of 64 bits, a \
            multiple of the units per n of dab_protection (12, 8, 6, 4 for set A; 27, 21, 18, 15 \
            for set B).",
    },
    ParamDesc {
        name: "dab_uep_index",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: 63,
            default: Some(0),
        },
        typical: "the table index of FIG 0/1 short form",
        mutability: Mutability::Runtime,
        description: "The entry of table 8 of EN 300 401 of profile dab_uep.",
    },
    ParamDesc {
        name: "index_mask",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: i64::MAX,
            default: Some(0b1_0011),
        },
        typical: "0b10011 (P = 1, 2, 5: TETRA rate 2/3)",
        mutability: Mutability::Build,
        description: "The coefficients P(1) < ... < P(t) of rule index as a mask: bit p - 1 for \
            the coefficient p (1 to 16 coefficients within index_group).",
    },
    ParamDesc {
        name: "index_group",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 63,
            default: Some(8),
        },
        typical: "8",
        mutability: Mutability::Build,
        description: "The group length of rule index in mother bits.",
    },
    ParamDesc {
        name: "index_extra_every",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: 1 << 30,
            default: Some(0),
        },
        typical: "0; 65 for TETRA rate 292/432",
        mutability: Mutability::Build,
        description: "The extra_every of rule index, i = j + (j - 1) div extra_every; 0 for i = \
            j.",
    },
    ParamDesc {
        name: "index_block",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: 1 << 30,
            default: Some(0),
        },
        typical: "the mother bits of a block; 0 for one rule over the whole stream",
        mutability: Mutability::Build,
        description: "The mother bits of a block of rule index (the rule restarts every \
            index_block mother bits); 0 for no block.",
    },
];

/// Description of the `puncture` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "puncture",
    summary: "Punctures the bits of a mother code by a pattern profile (DAB, DVB-T) or an index rule (TETRA).",
    details: "Takes the coded bits of a mother code of rate 1/outputs (the output of \
        convolutional_encode as values, one per mother bit) and sends the bits a 1 of the \
        pattern selects, in order, with the rule pattern block by block (mode block: the profile \
        of segments, then the padding bits, written as 0.0) or periodically (mode stream); with \
        the rule index the bits of the index rule. The inverse of depuncture with the same \
        parameters. The profile and its arguments are runtime parameters: a change takes \
        effect at the next block start, and an invalid combination is refused and leaves the \
        profile unchanged. A call that reaches a block end starts the next block only when \
        input is at hand. Explicit profiles of several segments are the Rust configuration \
        (PunctureConfig::explicit). The rate falls to the code rate of the profile.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "The mother-code bits, one value per bit (soft or hard).",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::F32],
        description: "The sent bits in order and the padding (0.0).",
    }],
    params: PUNCTURE_PARAMS,
    required: &[],
};

/// The rule of [`PunctureConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PunctureRule {
    /// The index rule of `sdrk_proto::fec::IndexPuncture`.
    Index,
    /// A profile of patterns, `sdrk_proto::fec::PatternPuncture`.
    Pattern,
}

/// The mode of [`PunctureConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PunctureMode {
    /// The whole profile per block.
    Block,
    /// One pattern on the stream.
    Stream,
}

/// The profile choice of [`PunctureConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PunctureProfile {
    /// One segment: `pattern`, `pattern_bits`, `repeat`.
    Pattern,
    /// `sdrk_proto::dab::fic`.
    DabFic,
    /// `sdrk_proto::dab::eep` with `dab_protection` and `dab_size`.
    DabEep,
    /// `sdrk_proto::dab::uep` with `dab_uep_index`.
    DabUep,
    /// `sdrk_proto::dvb::puncture` at a code rate.
    Dvb(CodeRate),
}

impl PunctureProfile {
    fn index(self) -> u16 {
        match self {
            Self::Pattern => 0,
            Self::DabFic => 1,
            Self::DabEep => 2,
            Self::DabUep => 3,
            Self::Dvb(r) => match r {
                CodeRate::R2_3 => 5,
                CodeRate::R3_4 => 6,
                CodeRate::R5_6 => 7,
                CodeRate::R7_8 => 8,
                _ => 4,
            },
        }
    }

    fn from_index(i: u16) -> Self {
        match i {
            1 => Self::DabFic,
            2 => Self::DabEep,
            3 => Self::DabUep,
            4 => Self::Dvb(CodeRate::R1_2),
            5 => Self::Dvb(CodeRate::R2_3),
            6 => Self::Dvb(CodeRate::R3_4),
            7 => Self::Dvb(CodeRate::R5_6),
            8 => Self::Dvb(CodeRate::R7_8),
            _ => Self::Pattern,
        }
    }
}

/// Configuration of [`PunctureBlock`] and [`DepunctureBlock`](crate::DepunctureBlock).
///
/// ```
/// use sdrk_blocks::{ParamValue, PunctureConfig};
/// let mut cfg = PunctureConfig::default();
/// cfg.set("profile", ParamValue::Choice(2))?; // dab_eep, 3a at 72 capacity units
/// assert_eq!(cfg.profile()?.coded_len(), 72 * 64);
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PunctureConfig {
    /// The outputs of the mother code per input bit (2 to 4).
    pub outputs: usize,
    /// The rule.
    pub rule: PunctureRule,
    /// The mode of rule pattern.
    pub mode: PunctureMode,
    /// The profile of rule pattern.
    pub profile: PunctureProfile,
    /// The pattern of profile pattern.
    pub pattern: u32,
    /// Its length in mother bits.
    pub pattern_bits: u32,
    /// Its applications per block.
    pub repeat: u32,
    /// The protection of profile `dab_eep`.
    pub dab_protection: EepProfile,
    /// The sub-channel size of profile `dab_eep` in capacity units.
    pub dab_size: u32,
    /// The table index of profile `dab_uep`.
    pub dab_uep_index: usize,
    /// The coefficients of rule index as a mask (bit `p − 1` for `P = p`).
    pub index_mask: u64,
    /// The group of rule index.
    pub index_group: usize,
    /// The `extra_every` of rule index, 0 for none.
    pub index_extra_every: usize,
    /// The mother bits per block of rule index, 0 for none.
    pub index_block: usize,
    /// An explicit profile that replaces `profile` (the Rust configuration only; the
    /// parameter `profile` then reads `pattern`).
    pub explicit: Option<PatternPuncture>,
}

impl Default for PunctureConfig {
    fn default() -> Self {
        Self {
            outputs: 4,
            rule: PunctureRule::Pattern,
            mode: PunctureMode::Block,
            profile: PunctureProfile::Pattern,
            pattern: 15,
            pattern_bits: 4,
            repeat: 1,
            dab_protection: EepProfile::A3,
            dab_size: 72,
            dab_uep_index: 0,
            index_mask: 0b1_0011,
            index_group: 8,
            index_extra_every: 0,
            index_block: 0,
            explicit: None,
        }
    }
}

fn invalid(name: &'static str, reason: &'static str) -> Error {
    Error::InvalidParameter { name, reason }
}

fn protection_index(p: EepProfile) -> u16 {
    EepProfile::ALL
        .iter()
        .position(|&q| q == p)
        .map_or(0, |i| i as u16)
}

impl PunctureConfig {
    /// Sets a parameter by its description name; checks kind and range. The combination is
    /// checked by [`validate`](Self::validate) at construction; at run time a profile takes
    /// effect once its combination is valid (B-depuncture-1).
    ///
    /// ```
    /// use sdrk_blocks::{ParamValue, PunctureConfig};
    /// let mut cfg = PunctureConfig::default();
    /// cfg.set("pattern_bits", ParamValue::I64(3))?;
    /// assert!(cfg.validate().is_err()); // 3 mother bits are no whole step of 4 outputs
    /// # Ok::<(), sdrk_blocks::Error>(())
    /// ```
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = PUNCTURE_PARAMS
            .iter()
            .find(|p| p.name == name)
            .ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        // The type and the range are checked: the integer or the choice index.
        let (int, choice) = match value {
            ParamValue::I64(v) => (v, 0),
            ParamValue::Choice(c) => (0, c),
            _ => (0, 0),
        };
        let mut next = *self;
        match p.name {
            "outputs" => next.outputs = int as usize,
            "rule" => {
                next.rule = if choice == 0 {
                    PunctureRule::Index
                } else {
                    PunctureRule::Pattern
                };
            }
            "mode" => {
                next.mode = if choice == 0 {
                    PunctureMode::Block
                } else {
                    PunctureMode::Stream
                };
            }
            "profile" => {
                next.profile = PunctureProfile::from_index(choice);
                next.explicit = None;
            }
            "pattern" => next.pattern = int as u32,
            "pattern_bits" => next.pattern_bits = int as u32,
            "repeat" => next.repeat = int as u32,
            "dab_protection" => {
                next.dab_protection = EepProfile::ALL
                    .get(usize::from(choice))
                    .copied()
                    .unwrap_or(EepProfile::A3);
            }
            "dab_size" => next.dab_size = int as u32,
            "dab_uep_index" => next.dab_uep_index = int as usize,
            "index_mask" => next.index_mask = int as u64,
            "index_group" => next.index_group = int as usize,
            "index_extra_every" => next.index_extra_every = int as usize,
            "index_block" => next.index_block = int as usize,
            _ => return unknown(),
        }
        *self = next;
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        Ok(match name {
            "outputs" => ParamValue::I64(self.outputs as i64),
            "rule" => ParamValue::Choice(u16::from(self.rule == PunctureRule::Pattern)),
            "mode" => ParamValue::Choice(u16::from(self.mode == PunctureMode::Stream)),
            "profile" => ParamValue::Choice(self.profile.index()),
            "pattern" => ParamValue::I64(i64::from(self.pattern)),
            "pattern_bits" => ParamValue::I64(i64::from(self.pattern_bits)),
            "repeat" => ParamValue::I64(i64::from(self.repeat)),
            "dab_protection" => ParamValue::Choice(protection_index(self.dab_protection)),
            "dab_size" => ParamValue::I64(i64::from(self.dab_size)),
            "dab_uep_index" => ParamValue::I64(self.dab_uep_index as i64),
            "index_mask" => ParamValue::I64(i64::try_from(self.index_mask).unwrap_or(i64::MAX)),
            "index_group" => ParamValue::I64(self.index_group as i64),
            "index_extra_every" => ParamValue::I64(self.index_extra_every as i64),
            "index_block" => ParamValue::I64(self.index_block as i64),
            _ => return unknown(),
        })
    }

    /// The pattern profile of the configuration (rule pattern): the explicit one or the one
    /// of `profile`; in mode stream a profile of one segment applied once.
    ///
    /// # Errors
    /// `InvalidParameter` when the profile does not fit `outputs`, its arguments are invalid,
    /// or mode stream gets a profile of several segments or with padding.
    pub fn profile(&self) -> Result<PatternPuncture> {
        let p = match self.explicit {
            Some(p) => p,
            None => self.preset()?,
        };
        if p.outputs() != self.outputs {
            return Err(invalid("outputs", "the profile is for another mother code"));
        }
        match self.mode {
            PunctureMode::Block => Ok(p),
            PunctureMode::Stream => one_segment(&p),
        }
    }

    /// The profile of the choice `profile`.
    fn preset(&self) -> Result<PatternPuncture> {
        match self.profile {
            PunctureProfile::Pattern => self.pattern_profile(),
            PunctureProfile::DabFic => Ok(dab::fic()?),
            PunctureProfile::DabEep => eep(self.dab_protection, self.dab_size),
            PunctureProfile::DabUep => Ok(dab::uep(self.dab_uep_index)?),
            PunctureProfile::Dvb(r) => Ok(dvb::puncture(r)?),
        }
    }

    /// The one segment of `pattern`, `pattern_bits` and `repeat`.
    fn pattern_profile(&self) -> Result<PatternPuncture> {
        let seg = PatternSegment::new(self.pattern, self.pattern_bits, self.repeat)
            .map_err(|_| invalid("pattern", "pattern_bits 1 to 32 holding pattern"))?;
        PatternPuncture::new(self.outputs, &[seg], 0)
            .map_err(|_| invalid("pattern_bits", "a pattern of whole steps of the outputs"))
    }

    /// The index rule of the configuration (rule index).
    ///
    /// # Errors
    /// `InvalidParameter` when the mask has bits above `index_group` or more than 16 bits.
    pub fn index_rule(&self) -> Result<IndexPuncture> {
        let mut coeffs = [0u16; 16];
        let mut t = 0usize;
        for p in 1..=64u16 {
            if self.index_mask >> (p - 1) & 1 == 1 {
                let slot = coeffs
                    .get_mut(t)
                    .ok_or_else(|| invalid("index_mask", "1 to 16 coefficients"))?;
                *slot = p;
                t += 1;
            }
        }
        let extra = (self.index_extra_every != 0).then_some(self.index_extra_every);
        IndexPuncture::new(coeffs.get(..t).unwrap_or(&[]), self.index_group, extra)
            .map_err(|_| invalid("index_mask", "1 to 16 coefficients within index_group"))
    }

    /// Checks the configuration of its rule.
    ///
    /// # Errors
    /// The errors of [`profile`](Self::profile) or [`index_rule`](Self::index_rule).
    pub fn validate(&self) -> Result<()> {
        match self.rule {
            PunctureRule::Pattern => self.profile().map(|_| ()),
            PunctureRule::Index => self.index_rule().map(|_| ()),
        }
    }
}

/// The DAB profile of equal error protection.
fn eep(protection: EepProfile, size: u32) -> Result<PatternPuncture> {
    dab::eep(protection, size).map_err(|_| {
        invalid(
            "dab_size",
            "a multiple of the capacity units per n of dab_protection",
        )
    })
}

/// The profile `p` of one segment applied once (mode stream).
fn one_segment(p: &PatternPuncture) -> Result<PatternPuncture> {
    match p.segments() {
        [s] if p.pad() == 0 => {
            let one = PatternSegment::new(s.pattern(), s.bits(), 1)?;
            Ok(PatternPuncture::new(p.outputs(), &[one], 0)?)
        }
        _ => Err(invalid(
            "mode",
            "mode stream needs a profile of one segment without padding",
        )),
    }
}

/// The engine of `puncture` and `depuncture`: the active profile with its cursor and the profile
/// waiting for the next block start, or the index rule with its position.
#[derive(Debug, Clone)]
pub(crate) enum Engine {
    Pattern {
        active: PatternPuncture,
        cursor: PatternCursor,
        pending: Option<PatternPuncture>,
    },
    Index {
        rule: IndexPuncture,
        block: usize,
        /// The mother position in the block and the next kept value `j`.
        at: usize,
        next: usize,
    },
}

impl Engine {
    pub(crate) fn new(config: &PunctureConfig) -> Result<Self> {
        Ok(match config.rule {
            PunctureRule::Pattern => Self::Pattern {
                active: config.profile()?,
                cursor: PatternCursor::default(),
                pending: None,
            },
            PunctureRule::Index => Self::Index {
                rule: config.index_rule()?,
                block: config.index_block,
                at: 0,
                next: 0,
            },
        })
    }

    pub(crate) fn reset(&mut self) {
        match self {
            Self::Pattern {
                active,
                cursor,
                pending,
            } => {
                if let Some(p) = pending.take() {
                    *active = p;
                }
                cursor.restart();
            }
            Self::Index { at, next, .. } => {
                *at = 0;
                *next = 0;
            }
        }
    }

    /// Takes a new profile for the next block start.
    pub(crate) fn set_profile(&mut self, p: PatternPuncture) {
        if let Self::Pattern {
            active,
            cursor,
            pending,
        } = self
        {
            if cursor.at_block_start() {
                *active = p;
                *pending = None;
            } else {
                *pending = Some(p);
            }
        }
    }

    /// The nominal ratio coded / mother of the active profile.
    pub(crate) fn coded_per_mother(&self) -> Result<Ratio> {
        let (coded, mother) = match self {
            Self::Pattern { active, .. } => (active.coded_len(), active.mother_len()),
            Self::Index { rule, .. } => (rule.t(), rule.group()),
        };
        Ok(Ratio::new(coded.max(1) as u64, mother.max(1) as u64)?)
    }

    /// Depunctures (`RECEIVE`) or punctures a piece of the stream.
    pub(crate) fn run<const RECEIVE: bool>(
        &mut self,
        input: &[f32],
        output: &mut [f32],
    ) -> Progress {
        let (mut consumed, mut produced) = (0usize, 0usize);
        match self {
            Self::Pattern {
                active,
                cursor,
                pending,
            } => loop {
                let (src, dst) = (
                    input.get(consumed..).unwrap_or(&[]),
                    output.get_mut(produced..).unwrap_or(&mut []),
                );
                let (i, o) = match (RECEIVE, pending.is_some()) {
                    (true, false) => cursor.depuncture(active, src, dst),
                    (true, true) => cursor.depuncture_block(active, src, dst),
                    (false, false) => cursor.puncture(active, src, dst),
                    (false, true) => cursor.puncture_block(active, src, dst),
                };
                consumed += i;
                produced += o;
                // A block end with input at hand: the waiting profile takes the next block.
                if let Some(p) = *pending
                    && cursor.at_block_end(active)
                    && consumed < input.len()
                {
                    *active = p;
                    *pending = None;
                    cursor.restart();
                    continue;
                }
                break;
            },
            Self::Index {
                rule,
                block,
                at,
                next,
            } => {
                let mut kept = rule.mother_index(*next);
                loop {
                    if *block != 0 && *at == *block {
                        // The block end: the next block only with input at hand.
                        if consumed == input.len() {
                            break;
                        }
                        *at = 0;
                        *next = 0;
                        kept = rule.mother_index(0);
                    }
                    let sent = *at == kept;
                    if RECEIVE {
                        let Some(slot) = output.get_mut(produced) else {
                            break;
                        };
                        if sent {
                            let Some(&v) = input.get(consumed) else { break };
                            *slot = v;
                            consumed += 1;
                        } else {
                            *slot = 0.0;
                        }
                        produced += 1;
                    } else {
                        let Some(&v) = input.get(consumed) else { break };
                        if sent {
                            let Some(slot) = output.get_mut(produced) else {
                                break;
                            };
                            *slot = v;
                            produced += 1;
                        }
                        consumed += 1;
                    }
                    if sent {
                        *next += 1;
                        kept = rule.mother_index(*next);
                    }
                    *at += 1;
                }
            }
        }
        Progress { consumed, produced }
    }
}

/// The parameters that change the profile at run time.
pub(crate) fn is_profile_param(name: &str) -> bool {
    matches!(
        name,
        "profile"
            | "pattern"
            | "pattern_bits"
            | "repeat"
            | "dab_protection"
            | "dab_size"
            | "dab_uep_index"
    )
}

/// The configuration after a runtime change of `name`: kind, range and mutability checked, the
/// combination not (B-depuncture-1). Shared by `set_param` and `check_param` of `puncture` and
/// `depuncture`.
pub(crate) fn runtime_next(
    desc: &'static BlockDescription,
    config: &PunctureConfig,
    name: &str,
    value: ParamValue,
) -> Result<PunctureConfig> {
    let p = desc.param(name).ok_or(Error::UnknownParameter)?;
    check_runtime(p, &value)?;
    let mut next = *config;
    next.set(p.name, value)?;
    Ok(next)
}

/// The shared `set_param` of `puncture` and `depuncture`: the parameter is taken; when the
/// combination of the profile parameters is complete (valid), its profile takes the next block
/// start, otherwise the profile of the last complete combination stays (B-depuncture-1), so that
/// a change such as `dab_protection` and `dab_size` can come in either order.
pub(crate) fn set_runtime(
    desc: &'static BlockDescription,
    config: &mut PunctureConfig,
    engine: &mut Engine,
    name: &str,
    value: ParamValue,
) -> Result<()> {
    let next = runtime_next(desc, config, name, value)?;
    if is_profile_param(name)
        && next.rule == PunctureRule::Pattern
        && let Ok(p) = next.profile()
    {
        engine.set_profile(p);
    }
    *config = next;
    Ok(())
}

/// Puncturing: `f32` mother bits in, the sent bits out (rule pattern or index, see
/// [`PunctureConfig`]). The block needs no storage.
///
/// With rule pattern the stream runs through the profile block after block
/// (`sdrk_proto::fec::PatternCursor`): a mother bit whose pattern bit is 1 is sent, the padding
/// of a block is written as 0.0. A new profile set by [`Block::set_param`] takes the next block
/// start. Timing: `RatioKind::Variable` with the code rate of the profile, delay 0.
///
/// ```
/// use sdrk_kernels::Rate;
/// use sdrk_blocks::{ArenaStorage, Block, ParamValue, PunctureBlock, PunctureConfig};
/// let mut cfg = PunctureConfig::default();
/// cfg.set("outputs", ParamValue::I64(2))?;
/// cfg.set("pattern", ParamValue::I64(0b1101))?; // rate 2/3
/// let mut arena = ArenaStorage::new(&mut []);
/// let mut p = PunctureBlock::new(&cfg, Rate::hz(1000)?, &mut arena)?;
/// let mut out = [0.0f32; 6];
/// let r = p.process(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &mut out)?;
/// assert_eq!((r.consumed, r.produced), (8, 6));
/// assert_eq!(out, [1.0, 2.0, 4.0, 5.0, 6.0, 8.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct PunctureBlock<S: Storage> {
    config: PunctureConfig,
    engine: Engine,
    _storage: PhantomData<fn() -> S>,
}

impl<S: Storage> PunctureBlock<S> {
    /// Creates the block; it needs no storage.
    ///
    /// # Errors
    /// `InvalidParameter` for a configuration without a valid profile or rule.
    pub fn new(config: &PunctureConfig, _rate_in: Rate, _storage: &mut S) -> Result<Self> {
        Ok(Self {
            config: *config,
            engine: Engine::new(config)?,
            _storage: PhantomData,
        })
    }

    /// Exact bytes of storage the block needs (zero).
    ///
    /// # Errors
    /// None in practice.
    pub fn storage_bytes(_config: &PunctureConfig, _rate_in: Rate) -> Result<usize> {
        Ok(Plan::default().bytes())
    }

    /// The output rate: the input rate times the code rate of the profile.
    ///
    /// # Errors
    /// The errors of the configuration.
    pub fn rate_out(config: &PunctureConfig, rate_in: Rate) -> Result<Rate> {
        Ok(rate_in.scale(Engine::new(config)?.coded_per_mother()?)?)
    }

    /// The configuration of the block.
    pub fn config(&self) -> PunctureConfig {
        self.config
    }
}

impl<S: Storage> Block for PunctureBlock<S> {
    type In = f32;
    type Out = f32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Progress> {
        Ok(self.engine.run::<false>(input, output))
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: self.engine.coded_per_mother().unwrap_or(Ratio::ONE),
            kind: RatioKind::Variable,
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.engine.reset();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        set_runtime(
            &DESCRIPTION,
            &mut self.config,
            &mut self.engine,
            name,
            value,
        )
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        runtime_next(&DESCRIPTION, &self.config, name, *value).map(|_| ())
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}
