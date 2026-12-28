//! `puncture`: the puncturing of a mother code by a pattern profile or an index rule, the
//! transmit side of `depuncture` (B-depuncture-1, B-depuncture-2).

use core::marker::PhantomData;

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::fec::{
    IndexPuncture, PATTERN_SEGMENTS_MAX, PatternCursor, PatternPuncture, PatternSegment,
};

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

/// The largest `repeat` of a segment and the largest `pad`.
const REPEAT_MAX: i64 = 1 << 24;

/// The names of the pattern of the segments 1 to 8, in segment order.
const PATTERN_NAMES: [&str; PATTERN_SEGMENTS_MAX] = [
    "pattern",
    "pattern_2",
    "pattern_3",
    "pattern_4",
    "pattern_5",
    "pattern_6",
    "pattern_7",
    "pattern_8",
];
/// The names of the length of the pattern of the segments 1 to 8.
const PATTERN_BITS_NAMES: [&str; PATTERN_SEGMENTS_MAX] = [
    "pattern_bits",
    "pattern_bits_2",
    "pattern_bits_3",
    "pattern_bits_4",
    "pattern_bits_5",
    "pattern_bits_6",
    "pattern_bits_7",
    "pattern_bits_8",
];
/// The names of the repeat of the segments 1 to 8.
const REPEAT_NAMES: [&str; PATTERN_SEGMENTS_MAX] = [
    "repeat", "repeat_2", "repeat_3", "repeat_4", "repeat_5", "repeat_6", "repeat_7", "repeat_8",
];

/// The parameter `pattern_k` of segment `k` (2 to 8).
macro_rules! pattern_param {
    ($k:literal) => {
        ParamDesc {
            name: concat!("pattern_", $k),
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: u32::MAX as i64,
                default: Some(15),
            },
            typical: "a pattern of the profile",
            mutability: Mutability::Runtime,
            description: concat!(
                "The bit pattern of segment ",
                $k,
                " over the mother bits, as pattern."
            ),
        }
    };
}

/// The parameter `pattern_bits_k` of segment `k` (2 to 8).
macro_rules! pattern_bits_param {
    ($k:literal) => {
        ParamDesc {
            name: concat!("pattern_bits_", $k),
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 1,
                max: 32,
                default: Some(4),
            },
            typical: "a multiple of outputs",
            mutability: Mutability::Runtime,
            description: concat!(
                "The length of pattern_",
                $k,
                " in mother bits, a multiple of outputs."
            ),
        }
    };
}

/// The parameter `repeat_k` of segment `k` (2 to 8).
macro_rules! repeat_param {
    ($k:literal) => {
        ParamDesc {
            name: concat!("repeat_", $k),
            unit: Unit::None,
            kind: ParamKind::I64 {
                min: 0,
                max: REPEAT_MAX,
                default: Some(0),
            },
            typical: "0 (no segment)",
            mutability: Mutability::Runtime,
            description: concat!(
                "How often pattern_",
                $k,
                " is applied per block, after the segments before it; 0 leaves segment ",
                $k,
                " out."
            ),
        }
    };
}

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
        typical: "2 or 4",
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
        description: "pattern: the profile of bit patterns of the segments; index: the index \
            rule of EN 300 392-2 clause 8.2.3.1 (index_mask, index_group, index_extra_every, \
            index_block).",
    },
    ParamDesc {
        name: "mode",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: MODE_OPTIONS,
            default: 0,
        },
        typical: "block for a profile per block, stream for one periodic pattern",
        mutability: Mutability::Build,
        description: "block: the whole profile applies to every block of the stream (a block \
            is the sum of the segments in mother bits, then the padding); stream: pattern \
            repeats on the stream (a profile of one segment without padding; repeat does not \
            matter).",
    },
    ParamDesc {
        name: "pattern",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: u32::MAX as i64,
            default: Some(15),
        },
        typical: "0b110110 (rate 3/4 of a code of rate 1/2)",
        mutability: Mutability::Runtime,
        description: "The bit pattern of the first segment over the mother bits, the first bit \
            the most significant of pattern_bits bits; 1 is sent.",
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
            max: REPEAT_MAX,
            default: Some(1),
        },
        typical: "1",
        mutability: Mutability::Runtime,
        description: "How often pattern is applied per block in mode block.",
    },
    pattern_param!(2),
    pattern_bits_param!(2),
    repeat_param!(2),
    pattern_param!(3),
    pattern_bits_param!(3),
    repeat_param!(3),
    pattern_param!(4),
    pattern_bits_param!(4),
    repeat_param!(4),
    pattern_param!(5),
    pattern_bits_param!(5),
    repeat_param!(5),
    pattern_param!(6),
    pattern_bits_param!(6),
    repeat_param!(6),
    pattern_param!(7),
    pattern_bits_param!(7),
    repeat_param!(7),
    pattern_param!(8),
    pattern_bits_param!(8),
    repeat_param!(8),
    ParamDesc {
        name: "pad",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: REPEAT_MAX,
            default: Some(0),
        },
        typical: "0",
        mutability: Mutability::Runtime,
        description: "The padding bits after the sent bits of a block in mode block (written \
            as 0.0 by puncture, skipped by depuncture).",
    },
    ParamDesc {
        name: "index_mask",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: i64::MAX,
            default: Some(0b1_0011),
        },
        typical: "0b10011 (P = 1, 2, 5: rate 2/3 of a code of rate 1/4 over groups of 8)",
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
        typical: "0",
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
    summary: "Punctures the bits of a mother code by a profile of bit patterns or by an index rule.",
    details: "Takes the coded bits of a mother code of rate 1/outputs (the output of \
        convolutional_encode as values, one per mother bit) and sends the bits a 1 of the \
        pattern selects, in order, with the rule pattern block by block (mode block: the \
        profile of up to 8 segments, pattern, pattern_bits and repeat, then pattern_2 to \
        pattern_8 with their pattern_bits and repeat where repeat is not 0, then the pad bits, \
        written as 0.0) or periodically (mode stream: pattern alone); with the rule index the \
        bits of the index rule. The inverse of depuncture with the same parameters. The \
        profile parameters are runtime parameters: a change takes effect at the next block \
        start once the combination is valid; until then the last valid profile keeps running, \
        and the parameters read back as set. A call that reaches a block end starts the next \
        block only when input is at hand. A protocol sets its profile in Rust with \
        PunctureConfig::set_profile (for example the profiles of sdrk_proto). The rate falls \
        to the code rate of the profile.",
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

/// Configuration of [`PunctureBlock`] and [`DepunctureBlock`](crate::DepunctureBlock).
///
/// The profile of rule pattern is up to 8 segments: segment 1 (`pattern`, `pattern_bits`,
/// `repeat`) and the segments 2 to 8 (`pattern_k`, `pattern_bits_k`, `repeat_k`) whose repeat is
/// not 0, in order, then `pad` padding bits. [`set_profile`](Self::set_profile) writes a
/// `PatternPuncture` into these parameters.
///
/// ```
/// use sdrk_blocks::{ParamValue, PunctureConfig};
/// use sdrk_proto::fec::{PatternPuncture, PatternSegment};
/// let mut cfg = PunctureConfig::default();
/// // 2 blocks of rate 8/9 over a code of rate 1/4, then one of rate 1/2, then 4 padding bits.
/// let p = PatternPuncture::new(
///     4,
///     &[PatternSegment::new(0xFF80_0000, 32, 2)?, PatternSegment::new(0xAA, 8, 1)?],
///     4,
/// )?;
/// cfg.set_profile(&p)?;
/// assert_eq!(cfg.get("repeat_2")?, ParamValue::I64(1));
/// assert_eq!(cfg.profile()?, p);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PunctureConfig {
    /// The outputs of the mother code per input bit (2 to 4).
    pub outputs: usize,
    /// The rule.
    pub rule: PunctureRule,
    /// The mode of rule pattern.
    pub mode: PunctureMode,
    /// The patterns of the segments 1 to 8.
    pub pattern: [u32; PATTERN_SEGMENTS_MAX],
    /// Their lengths in mother bits.
    pub pattern_bits: [u32; PATTERN_SEGMENTS_MAX],
    /// Their applications per block; a segment 2 to 8 with 0 is left out (segment 1 needs at
    /// least 1).
    pub repeat: [u32; PATTERN_SEGMENTS_MAX],
    /// The padding bits after the sent bits of a block.
    pub pad: u32,
    /// The coefficients of rule index as a mask (bit `p − 1` for `P = p`).
    pub index_mask: u64,
    /// The group of rule index.
    pub index_group: usize,
    /// The `extra_every` of rule index, 0 for none.
    pub index_extra_every: usize,
    /// The mother bits per block of rule index, 0 for none.
    pub index_block: usize,
}

impl Default for PunctureConfig {
    fn default() -> Self {
        let mut repeat = [0; PATTERN_SEGMENTS_MAX];
        repeat[0] = 1;
        Self {
            outputs: 4,
            rule: PunctureRule::Pattern,
            mode: PunctureMode::Block,
            pattern: [15; PATTERN_SEGMENTS_MAX],
            pattern_bits: [4; PATTERN_SEGMENTS_MAX],
            repeat,
            pad: 0,
            index_mask: 0b1_0011,
            index_group: 8,
            index_extra_every: 0,
            index_block: 0,
        }
    }
}

fn invalid(name: &'static str, reason: &'static str) -> Error {
    Error::InvalidParameter { name, reason }
}

/// The segment field of a parameter name: 0 the pattern, 1 its length, 2 its repeat, with the
/// segment index (0 to 7).
fn segment_field(name: &str) -> Option<(usize, usize)> {
    [PATTERN_NAMES, PATTERN_BITS_NAMES, REPEAT_NAMES]
        .iter()
        .enumerate()
        .find_map(|(f, names)| names.iter().position(|&n| n == name).map(|k| (f, k)))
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
        if let Some((field, k)) = segment_field(p.name) {
            let slot = match field {
                0 => next.pattern.get_mut(k),
                1 => next.pattern_bits.get_mut(k),
                _ => next.repeat.get_mut(k),
            };
            if let Some(s) = slot {
                *s = int as u32;
            }
            *self = next;
            return Ok(());
        }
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
            "pad" => next.pad = int as u32,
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
        if let Some((field, k)) = segment_field(name) {
            let v = match field {
                0 => self.pattern.get(k),
                1 => self.pattern_bits.get(k),
                _ => self.repeat.get(k),
            };
            return Ok(ParamValue::I64(i64::from(v.copied().unwrap_or(0))));
        }
        Ok(match name {
            "outputs" => ParamValue::I64(self.outputs as i64),
            "rule" => ParamValue::Choice(u16::from(self.rule == PunctureRule::Pattern)),
            "mode" => ParamValue::Choice(u16::from(self.mode == PunctureMode::Stream)),
            "pad" => ParamValue::I64(i64::from(self.pad)),
            "index_mask" => ParamValue::I64(i64::try_from(self.index_mask).unwrap_or(i64::MAX)),
            "index_group" => ParamValue::I64(self.index_group as i64),
            "index_extra_every" => ParamValue::I64(self.index_extra_every as i64),
            "index_block" => ParamValue::I64(self.index_block as i64),
            _ => return unknown(),
        })
    }

    /// Writes the profile `p` into the parameters: `outputs`, the segments in order (the
    /// segments after the last with `repeat` 0) and `pad`. A protocol chooses its profile this
    /// way, with a profile of its module in `sdrk_proto`.
    ///
    /// # Errors
    /// `InvalidParameter` when `p` has an `outputs` outside 2 to 4, or a repeat or a padding
    /// above 2^24.
    pub fn set_profile(&mut self, p: &PatternPuncture) -> Result<()> {
        if !(2..=4).contains(&p.outputs()) {
            return Err(invalid(
                "outputs",
                "a profile of a mother code of 2 to 4 outputs",
            ));
        }
        let mut next = *self;
        next.outputs = p.outputs();
        next.pad = u32::try_from(p.pad())
            .ok()
            .filter(|&v| i64::from(v) <= REPEAT_MAX)
            .ok_or_else(|| invalid("pad", "0 to 2^24 padding bits"))?;
        next.repeat = [0; PATTERN_SEGMENTS_MAX];
        for (k, s) in p.segments().iter().enumerate() {
            if i64::from(s.repeat()) > REPEAT_MAX {
                return Err(invalid("repeat", "1 to 2^24 applications of a pattern"));
            }
            if let (Some(a), Some(b), Some(c)) = (
                next.pattern.get_mut(k),
                next.pattern_bits.get_mut(k),
                next.repeat.get_mut(k),
            ) {
                (*a, *b, *c) = (s.pattern(), s.bits(), s.repeat());
            }
        }
        *self = next;
        Ok(())
    }

    /// The pattern profile of the configuration (rule pattern): the segments whose repeat is
    /// not 0 and the padding; in mode stream the one segment applied once.
    ///
    /// # Errors
    /// `InvalidParameter` when a pattern does not fit its length or `outputs`, no bit is sent,
    /// or mode stream gets a profile of several segments or with padding.
    pub fn profile(&self) -> Result<PatternPuncture> {
        let mut segs = [PatternSegment::new(1, 1, 1)?; PATTERN_SEGMENTS_MAX];
        let mut n = 0usize;
        for k in 0..PATTERN_SEGMENTS_MAX {
            let (Some(&pattern), Some(&bits), Some(&repeat), Some(&name)) = (
                self.pattern.get(k),
                self.pattern_bits.get(k),
                self.repeat.get(k),
                PATTERN_NAMES.get(k),
            ) else {
                continue;
            };
            if repeat == 0 {
                if k == 0 {
                    return Err(invalid("repeat", "segment 1 is applied at least once"));
                }
                continue;
            }
            let seg = PatternSegment::new(pattern, bits, repeat)
                .map_err(|_| invalid(name, "a pattern within its length"))?;
            if let Some(s) = segs.get_mut(n) {
                *s = seg;
                n += 1;
            }
        }
        let p = PatternPuncture::new(
            self.outputs,
            segs.get(..n).unwrap_or(&[]),
            self.pad as usize,
        )
        .map_err(|_| {
            invalid(
                "pattern_bits",
                "patterns of whole steps of the outputs, at least one bit sent",
            )
        })?;
        match self.mode {
            PunctureMode::Block => Ok(p),
            PunctureMode::Stream => one_segment(&p),
        }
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
    name == "pad" || segment_field(name).is_some()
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
/// the parameters of a new profile can come in any order.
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

/// The shared `set_profile` of `puncture` and `depuncture`: the profile `p` as the parameters
/// (`PunctureConfig::set_profile`), scheduled for the next block start.
pub(crate) fn set_profile_runtime(
    config: &mut PunctureConfig,
    engine: &mut Engine,
    p: &PatternPuncture,
) -> Result<()> {
    if config.rule != PunctureRule::Pattern {
        return Err(invalid("rule", "a profile needs rule pattern"));
    }
    if p.outputs() != config.outputs {
        return Err(invalid("outputs", "the profile is for another mother code"));
    }
    let mut next = *config;
    next.set_profile(p)?;
    engine.set_profile(next.profile()?);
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

    /// Sets the profile `p` at run time, all its parameters at once: it takes the next block
    /// start (B-depuncture-1). A protocol chooses its profile this way.
    ///
    /// ```
    /// use sdrk_kernels::Rate;
    /// use sdrk_blocks::{ArenaStorage, Block, ParamValue, PunctureBlock, PunctureConfig};
    /// use sdrk_proto::fec::{PatternPuncture, PatternSegment};
    /// let mut arena = ArenaStorage::new(&mut []);
    /// let mut p = PunctureBlock::new(&PunctureConfig::default(), Rate::hz(1000)?, &mut arena)?;
    /// // Rate 1/2 of the code of rate 1/4, 2 steps per block.
    /// p.set_profile(&PatternPuncture::new(4, &[PatternSegment::new(0b1010, 4, 2)?], 0)?)?;
    /// assert_eq!(p.param("pattern")?, ParamValue::I64(0b1010));
    /// let mut out = [0.0f32; 4];
    /// let r = p.process(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &mut out)?;
    /// assert_eq!((r.produced, out), (4, [1.0, 3.0, 5.0, 7.0]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// `InvalidParameter` with rule index, for a profile of another `outputs`, or the errors
    /// of [`PunctureConfig::set_profile`] and [`PunctureConfig::profile`].
    pub fn set_profile(&mut self, p: &PatternPuncture) -> Result<()> {
        set_profile_runtime(&mut self.config, &mut self.engine, p)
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
