//! `bit_interleave`: block or delay-line interleaving of a soft-bit stream, the transmit side of
//! `bit_deinterleave` (B-bit_deinterleave-1 to B-bit_deinterleave-3).

use sdrk_core::kernels::convert::ConvertOutReal;
use sdrk_io::{FullScale, SampleFormat, formats};
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind, Sdrk};
use sdrk_proto::fec::{
    DelayLineInterleaver, DelayLines, MultiplicativeInterleaver, RowColumnInterleaver,
};

use super::{head, head_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue, check_runtime};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::storage::{Plan, Storage};

/// The options of `rule`, in index order.
const RULE_OPTIONS: &[&str] = &["multiplicative", "row_column", "delay_lines"];
/// The options of `delays`, in index order.
const DELAYS_OPTIONS: &[&str] = &["linear", "bit_reverse"];
/// The options of `store`, in index order.
const STORE_OPTIONS: &[&str] = &["i8", "f32"];

/// The largest block of the block rules and the largest `unit`.
const LIMIT: i64 = 1 << 24;

/// The parameters of `bit_interleave` and `bit_deinterleave`, in the order of the description.
pub(crate) const INTERLEAVE_PARAMS: &[ParamDesc] = &[
    ParamDesc {
        name: "rule",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: RULE_OPTIONS,
            default: 2,
        },
        typical: "delay_lines for DAB and the outer interleaver of DVB-T",
        mutability: Mutability::Build,
        description: "multiplicative: the block of k values with the multiplier a, out[(a i) mod \
            k] = in[i - 1] (EN 300 392-2 clause 8.2.4.1); row_column: a block of rows times cols \
            written by rows, read by columns; delay_lines: the convolutional interleaver of \
            branches branches with delays and unit.",
    },
    ParamDesc {
        name: "k",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: LIMIT,
            default: Some(120),
        },
        typical: "120, 216 or 432 for TETRA",
        mutability: Mutability::Build,
        description: "The block length of rule multiplicative.",
    },
    ParamDesc {
        name: "a",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: LIMIT,
            default: Some(11),
        },
        typical: "11 for K = 120, 101 for K = 216, 103 for K = 432",
        mutability: Mutability::Build,
        description: "The multiplier of rule multiplicative, coprime to k.",
    },
    ParamDesc {
        name: "rows",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: LIMIT,
            default: Some(8),
        },
        typical: "8",
        mutability: Mutability::Build,
        description: "The rows of rule row_column.",
    },
    ParamDesc {
        name: "cols",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: LIMIT,
            default: Some(8),
        },
        typical: "8",
        mutability: Mutability::Build,
        description: "The columns of rule row_column.",
    },
    ParamDesc {
        name: "branches",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 64,
            default: Some(16),
        },
        typical: "16 for DAB, 12 for DVB-T",
        mutability: Mutability::Build,
        description: "The branches B of rule delay_lines: the stream is cut into rows of B \
            elements, element b of a row goes through branch b.",
    },
    ParamDesc {
        name: "delays",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: DELAYS_OPTIONS,
            default: 1,
        },
        typical: "bit_reverse for DAB, linear with m 17 for DVB-T",
        mutability: Mutability::Build,
        description: "The delays D[b] of rule delay_lines in units: linear D[b] = b m, \
            bit_reverse D[b] = b with its log2 B bits reversed (B a power of two). Element b of \
            a row leaves D[b] unit rows later; the deinterleaver uses max D - D[b].",
    },
    ParamDesc {
        name: "m",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: LIMIT,
            default: Some(1),
        },
        typical: "17 for DVB-T",
        mutability: Mutability::Build,
        description: "The step of the delays linear.",
    },
    ParamDesc {
        name: "unit",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: LIMIT,
            default: Some(1),
        },
        typical: "the bits of a DAB logical frame / 16; 1 for DVB-T",
        mutability: Mutability::Runtime,
        description: "The rows of one step of the delays (rule delay_lines). A change empties \
            the lines and restarts the fill; it may not exceed max_unit.",
    },
    ParamDesc {
        name: "max_unit",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 0,
            max: LIMIT,
            default: Some(0),
        },
        typical: "3456 for every DAB sub-channel; 0 for unit",
        mutability: Mutability::Build,
        description: "The largest unit of a run (the storage of the lines is sized for it, \
            max_unit times the sum of the delays times group values); 0 for unit.",
    },
    ParamDesc {
        name: "group",
        unit: Unit::None,
        kind: ParamKind::I64 {
            min: 1,
            max: 1024,
            default: Some(1),
        },
        typical: "1 for soft bits, 8 for bytes as 8 soft bits",
        mutability: Mutability::Build,
        description: "The values of one element of rule delay_lines.",
    },
    ParamDesc {
        name: "store",
        unit: Unit::None,
        kind: ParamKind::Choice {
            options: STORE_OPTIONS,
            default: 0,
        },
        typical: "i8 (the quantisation viterbi does anyway)",
        mutability: Mutability::Build,
        description: "The values of the storage: i8 (each value quantised by convert_out_real \
            to signed 8 bits with the full scale scale, q = sat8(round(x scale)), out q / scale; \
            a quarter of the memory) or f32 (exact).",
    },
    ParamDesc {
        name: "scale",
        unit: Unit::None,
        kind: ParamKind::F64 {
            min: 1.0,
            max: 2_147_483_647.0,
            default: Some(32.0),
        },
        typical: "32 for soft bits of magnitude up to 4; the scale of viterbi",
        mutability: Mutability::Build,
        description: "The full scale of the store i8, an integer: the step of the quantiser is \
            1 / scale. A build parameter: the stored values hold the scale they were written \
            with.",
    },
];

/// Description of the `bit_interleave` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "bit_interleave",
    summary: "Interleaves a soft-bit stream by blocks or by delay lines (DAB time interleaving, DVB-T Forney).",
    details: "Rule delay_lines: the stream is cut into rows of branches elements of group values \
        (counted from the start or the last reset); element b of a row leaves D[b] unit rows \
        later at its place in that row. The lines start empty: until every line is full the \
        output holds erasures 0.0 and the reading filled is 0. Rules multiplicative and \
        row_column: the stream is cut into blocks of k or rows times cols values and every block \
        comes out permuted one block later (the first block is erasures). One value out per \
        value in. store i8 keeps the values quantised to 8 bits with the full scale scale (the \
        quantisation of viterbi), f32 exactly. bit_deinterleave with the same parameters is \
        the inverse: the pair delays every value by max D unit rows (block rules: two blocks).",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "Soft bits; above 0 is a 1.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::F32],
        description: "The interleaved soft bits, one per input value.",
    }],
    params: INTERLEAVE_PARAMS,
    required: &[],
};

/// The rule of [`BitInterleaveConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InterleaveRule {
    /// `sdrk_proto::fec::MultiplicativeInterleaver` of `k`, `a`.
    Multiplicative,
    /// `sdrk_proto::fec::RowColumnInterleaver` of `rows`, `cols`.
    RowColumn,
    /// `sdrk_proto::fec::DelayLineInterleaver` of `branches`, `delays`, `m`, `unit`, `group`.
    DelayLines,
}

/// The delays of rule `delay_lines`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DelayRule {
    /// `D[b] = b m`.
    Linear,
    /// `D[b]` = `b` bit-reversed.
    BitReverse,
}

/// The values of the storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InterleaveStore {
    /// Quantised to `i8` with the full scale `scale`.
    I8,
    /// `f32`, exact.
    F32,
}

/// Configuration of [`BitInterleaveBlock`] and
/// [`BitDeinterleaveBlock`](crate::BitDeinterleaveBlock).
///
/// ```
/// use sdrk_blocks::{BitInterleaveConfig, ParamValue};
/// let mut cfg = BitInterleaveConfig::default(); // 16 branches, bit_reverse: DAB
/// cfg.set("unit", ParamValue::I64(24))?; // 384 bits per logical frame
/// assert_eq!(cfg.lines()?.max(), 15);
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BitInterleaveConfig {
    /// The rule.
    pub rule: InterleaveRule,
    /// The block length of rule multiplicative.
    pub k: usize,
    /// Its multiplier.
    pub a: usize,
    /// The rows of rule `row_column`.
    pub rows: usize,
    /// Its columns.
    pub cols: usize,
    /// The branches of rule `delay_lines`.
    pub branches: usize,
    /// Its delays.
    pub delays: DelayRule,
    /// The step of the delays linear.
    pub m: u32,
    /// The rows per step of the delays.
    pub unit: usize,
    /// The largest unit (0: `unit`).
    pub max_unit: usize,
    /// The values per element.
    pub group: usize,
    /// The values of the storage.
    pub store: InterleaveStore,
    /// The full scale of the store `i8` (an integer).
    pub scale: f64,
}

impl Default for BitInterleaveConfig {
    fn default() -> Self {
        Self {
            rule: InterleaveRule::DelayLines,
            k: 120,
            a: 11,
            rows: 8,
            cols: 8,
            branches: 16,
            delays: DelayRule::BitReverse,
            m: 1,
            unit: 1,
            max_unit: 0,
            group: 1,
            store: InterleaveStore::I8,
            scale: 32.0,
        }
    }
}

fn invalid(name: &'static str, reason: &'static str) -> Error {
    Error::InvalidParameter { name, reason }
}

impl BitInterleaveConfig {
    /// Sets a parameter by its description name; checks kind and range (the combination is
    /// checked by [`validate`](Self::validate)).
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = INTERLEAVE_PARAMS
            .iter()
            .find(|p| p.name == name)
            .ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        // The type and the range are checked: the integer or the choice index.
        let (int, choice) = match value {
            ParamValue::I64(v) => (v as usize, 0),
            ParamValue::Choice(c) => (0, c),
            _ => (0, 0),
        };
        match p.name {
            "rule" => {
                self.rule = match choice {
                    0 => InterleaveRule::Multiplicative,
                    1 => InterleaveRule::RowColumn,
                    _ => InterleaveRule::DelayLines,
                };
            }
            "k" => self.k = int,
            "a" => self.a = int,
            "rows" => self.rows = int,
            "cols" => self.cols = int,
            "branches" => self.branches = int,
            "delays" => {
                self.delays = if choice == 0 {
                    DelayRule::Linear
                } else {
                    DelayRule::BitReverse
                };
            }
            "m" => self.m = int as u32,
            "unit" => self.unit = int,
            "max_unit" => self.max_unit = int,
            "group" => self.group = int,
            "store" => {
                self.store = if choice == 0 {
                    InterleaveStore::I8
                } else {
                    InterleaveStore::F32
                };
            }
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
            "rule" => ParamValue::Choice(match self.rule {
                InterleaveRule::Multiplicative => 0,
                InterleaveRule::RowColumn => 1,
                InterleaveRule::DelayLines => 2,
            }),
            "k" => ParamValue::I64(self.k as i64),
            "a" => ParamValue::I64(self.a as i64),
            "rows" => ParamValue::I64(self.rows as i64),
            "cols" => ParamValue::I64(self.cols as i64),
            "branches" => ParamValue::I64(self.branches as i64),
            "delays" => ParamValue::Choice(u16::from(self.delays == DelayRule::BitReverse)),
            "m" => ParamValue::I64(i64::from(self.m)),
            "unit" => ParamValue::I64(self.unit as i64),
            "max_unit" => ParamValue::I64(self.max_unit as i64),
            "group" => ParamValue::I64(self.group as i64),
            "store" => ParamValue::Choice(u16::from(self.store == InterleaveStore::F32)),
            "scale" => ParamValue::F64(self.scale),
            _ => return unknown(),
        })
    }

    /// The delays of rule `delay_lines` (of the interleaver).
    ///
    /// # Errors
    /// `InvalidParameter` when `delays` `bit_reverse` gets no power of two of branches.
    pub fn lines(&self) -> Result<DelayLines> {
        match self.delays {
            DelayRule::Linear => DelayLines::linear(self.branches, self.m)
                .map_err(|_| invalid("m", "the delays exceed 32 bits")),
            DelayRule::BitReverse => DelayLines::bit_reverse(self.branches)
                .map_err(|_| invalid("branches", "bit_reverse needs a power of two")),
        }
    }

    /// The unit the storage is sized for: `max_unit`, or `unit` when it is 0.
    pub fn capacity_unit(&self) -> usize {
        if self.max_unit == 0 {
            self.unit
        } else {
            self.max_unit
        }
    }

    /// The format of the quantiser of the store `i8`.
    ///
    /// # Errors
    /// `InvalidParameter` when `scale` is no integer.
    pub fn format(&self) -> Result<SampleFormat> {
        quantiser(self.scale)
    }

    /// The values of one block of the block rules, or of all lines of rule `delay_lines`.
    fn store_len(&self) -> Result<usize> {
        match self.rule {
            InterleaveRule::Multiplicative => Ok(self.k),
            InterleaveRule::RowColumn => self
                .rows
                .checked_mul(self.cols)
                .ok_or_else(|| invalid("cols", "rows times cols beyond usize")),
            InterleaveRule::DelayLines => DelayLineInterleaver::<f32, ()>::storage_len(
                &self.lines()?,
                self.capacity_unit(),
                self.group,
            )
            .ok_or_else(|| invalid("max_unit", "the lines exceed the address space")),
        }
    }

    /// Checks the combination.
    ///
    /// # Errors
    /// `InvalidParameter` when `a` is not coprime to `k`, the delays are invalid, `unit`
    /// exceeds `max_unit` or `scale` is no integer.
    pub fn validate(&self) -> Result<()> {
        match self.rule {
            InterleaveRule::Multiplicative => {
                MultiplicativeInterleaver::new(self.k, self.a)
                    .map_err(|_| invalid("a", "a must be coprime to k"))?;
            }
            InterleaveRule::RowColumn => {
                RowColumnInterleaver::new(self.rows, self.cols)
                    .map_err(|_| invalid("cols", "rows times cols beyond usize"))?;
            }
            InterleaveRule::DelayLines => {
                self.lines()?;
                if self.max_unit != 0 && self.unit > self.max_unit {
                    return Err(invalid("unit", "unit may not exceed max_unit"));
                }
            }
        }
        self.store_len()?;
        self.format()?;
        Ok(())
    }

    /// The delay of the interleaver (`inverse` false) or the deinterleaver in values: rule
    /// `delay_lines` 0 and `max D · unit · branches · group`, the block rules one block.
    pub fn delay(&self, inverse: bool) -> usize {
        match self.rule {
            InterleaveRule::Multiplicative => self.k,
            InterleaveRule::RowColumn => self.rows.saturating_mul(self.cols),
            InterleaveRule::DelayLines if inverse => self.lines().map_or(0, |l| {
                (l.max() as usize)
                    .saturating_mul(self.unit)
                    .saturating_mul(self.branches)
                    .saturating_mul(self.group)
            }),
            InterleaveRule::DelayLines => 0,
        }
    }
}

/// The format of the quantiser with the full scale `scale` (an integer at least 1).
fn quantiser(scale: f64) -> Result<SampleFormat> {
    if !(1.0..=2_147_483_647.0).contains(&scale) || f64::from(scale as u32) != scale {
        return Err(invalid("scale", "the full scale is an integer"));
    }
    formats::RS8
        .with_full_scale(FullScale::Explicit(scale as u32))
        .map_err(|_| invalid("scale", "the full scale is an integer"))
}

/// The permutation of the block rules.
#[derive(Debug, Clone, Copy)]
enum Permute {
    Multiplicative(MultiplicativeInterleaver),
    RowColumn(RowColumnInterleaver),
}

impl Permute {
    fn apply<T: Copy>(&self, inverse: bool, input: &[T], out: &mut [T]) -> Result<()> {
        match (self, inverse) {
            (Self::Multiplicative(p), false) => p.interleave(input, out)?,
            (Self::Multiplicative(p), true) => p.deinterleave(input, out)?,
            (Self::RowColumn(p), false) => p.interleave(input, out)?,
            (Self::RowColumn(p), true) => p.deinterleave(input, out)?,
        }
        Ok(())
    }
}

/// A block rule: the block being written and the permuted block before it, read while the
/// next one is written.
struct Blocks<B> {
    permute: Permute,
    fill: B,
    ready: B,
    pos: usize,
    filled: bool,
}

/// The core of the interleaver over the values `T` of the store.
// One value per block and no heap to box the lines: the size of the enum does not matter.
#[allow(clippy::large_enum_variant)]
enum Core<T, B> {
    Blocks(Blocks<B>),
    Lines(DelayLineInterleaver<T, B>),
}

impl<T: Copy + Default, B: AsRef<[T]> + AsMut<[T]>> Core<T, B> {
    fn process(&mut self, inverse: bool, input: &[T], out: &mut [T]) -> Result<()> {
        match self {
            Self::Lines(l) => {
                l.process(input, out);
            }
            Self::Blocks(b) => {
                let k = b.fill.as_ref().len();
                let (mut src, mut dst) = (input, out);
                while !src.is_empty() {
                    let take = (k - b.pos).min(src.len());
                    let (s, s_rest) = src.split_at(take);
                    let (d, d_rest) = dst.split_at_mut(take.min(dst.len()));
                    let range = b.pos..b.pos + take;
                    if let (Some(f), Some(r)) = (
                        b.fill.as_mut().get_mut(range.clone()),
                        b.ready.as_ref().get(range),
                    ) {
                        d.copy_from_slice(r);
                        f.copy_from_slice(s);
                    }
                    b.pos += take;
                    if b.pos == k {
                        b.permute
                            .apply(inverse, b.fill.as_ref(), b.ready.as_mut())?;
                        b.pos = 0;
                        b.filled = true;
                    }
                    (src, dst) = (s_rest, d_rest);
                }
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        match self {
            Self::Lines(l) => l.reset(),
            Self::Blocks(b) => {
                b.fill.as_mut().fill(T::default());
                b.ready.as_mut().fill(T::default());
                b.pos = 0;
                b.filled = false;
            }
        }
    }

    fn filled(&self) -> bool {
        match self {
            Self::Lines(l) => l.filled(),
            Self::Blocks(b) => b.filled,
        }
    }

    fn set_unit(&mut self, unit: usize) -> Result<()> {
        if let Self::Lines(l) = self {
            l.set_unit(unit)?;
        }
        Ok(())
    }

    fn build<S>(config: &BitInterleaveConfig, inverse: bool, storage: &mut S) -> Result<Self>
    where
        S: Storage<Buf<T> = B>,
        T: bytemuck::Pod + Send,
    {
        let len = config.store_len()?;
        Ok(match config.rule {
            InterleaveRule::DelayLines => {
                let lines = config.lines()?;
                let lines = if inverse { lines.inverse() } else { lines };
                Self::Lines(DelayLineInterleaver::new(
                    storage.alloc::<T>(len)?,
                    lines,
                    config.unit,
                    config.group,
                )?)
            }
            InterleaveRule::Multiplicative | InterleaveRule::RowColumn => {
                let permute = if config.rule == InterleaveRule::Multiplicative {
                    Permute::Multiplicative(MultiplicativeInterleaver::new(config.k, config.a)?)
                } else {
                    Permute::RowColumn(RowColumnInterleaver::new(config.rows, config.cols)?)
                };
                Self::Blocks(Blocks {
                    permute,
                    fill: storage.alloc::<T>(len)?,
                    ready: storage.alloc::<T>(len)?,
                    pos: 0,
                    filled: false,
                })
            }
        })
    }
}

/// The values of a piece of the store `i8` (two pieces of 512 bytes and the bytes of the
/// quantiser on the stack).
const PIECE: usize = 512;

/// The interleaver of either store.
enum Stored<S: Storage> {
    F32(Core<f32, S::Buf<f32>>),
    I8(Core<i8, S::Buf<i8>>),
}

/// The shared state of `bit_interleave` and `bit_deinterleave`.
pub(crate) struct Interleaver<S: Storage> {
    config: BitInterleaveConfig,
    /// The unit the storage was sized for at construction.
    capacity_unit: usize,
    inverse: bool,
    format: SampleFormat,
    core: Stored<S>,
}

impl<S: Storage> core::fmt::Debug for Interleaver<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Interleaver")
            .field("config", &self.config)
            .field("inverse", &self.inverse)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> Interleaver<S> {
    pub(crate) fn new(
        config: &BitInterleaveConfig,
        inverse: bool,
        storage: &mut S,
    ) -> Result<Self> {
        config.validate()?;
        let core = match config.store {
            InterleaveStore::F32 => Stored::F32(Core::build(config, inverse, storage)?),
            InterleaveStore::I8 => Stored::I8(Core::build(config, inverse, storage)?),
        };
        Ok(Self {
            config: *config,
            capacity_unit: config.capacity_unit(),
            inverse,
            format: config.format()?,
            core,
        })
    }

    pub(crate) fn storage_bytes(config: &BitInterleaveConfig) -> Result<usize> {
        config.validate()?;
        let len = config.store_len()?;
        let copies = match config.rule {
            InterleaveRule::DelayLines => 1,
            _ => 2,
        };
        let mut plan = Plan::default();
        for _ in 0..copies {
            match config.store {
                InterleaveStore::F32 => plan.add::<f32>(len)?,
                InterleaveStore::I8 => plan.add::<i8>(len)?,
            }
        }
        Ok(plan.bytes())
    }

    pub(crate) fn config(&self) -> BitInterleaveConfig {
        self.config
    }

    pub(crate) fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Progress> {
        let n = input.len().min(output.len());
        let (input, output) = (head(input, n)?, head_mut(output, n)?);
        match &mut self.core {
            Stored::F32(c) => c.process(self.inverse, input, output)?,
            Stored::I8(c) => {
                let step = 1.0 / self.config.scale as f32;
                let mut bytes = [0u8; PIECE];
                let mut out = [0i8; PIECE];
                for (src, dst) in input.chunks(PIECE).zip(output.chunks_mut(PIECE)) {
                    let len = src.len();
                    let q = head_mut(&mut bytes, len)?;
                    <Sdrk as ConvertOutReal<f32>>::convert_out_real(&Sdrk, &self.format, src, q)?;
                    let q: &[i8] = bytemuck::cast_slice(q);
                    let o = head_mut(&mut out, len)?;
                    c.process(self.inverse, q, o)?;
                    for (d, &v) in dst.iter_mut().zip(o.iter()) {
                        *d = f32::from(v) * step;
                    }
                }
            }
        }
        Ok(Progress {
            consumed: n,
            produced: n,
        })
    }

    pub(crate) fn reset(&mut self) {
        match &mut self.core {
            Stored::F32(c) => c.reset(),
            Stored::I8(c) => c.reset(),
        }
    }

    pub(crate) fn filled(&self) -> bool {
        match &self.core {
            Stored::F32(c) => c.filled(),
            Stored::I8(c) => c.filled(),
        }
    }

    pub(crate) fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: Ratio::ONE,
            kind: RatioKind::Constant,
            delay: Delay::new(self.config.delay(self.inverse) as u64, 1).unwrap_or(Delay::ZERO),
        }
    }

    pub(crate) fn set_param(
        &mut self,
        desc: &'static BlockDescription,
        name: &str,
        value: ParamValue,
    ) -> Result<()> {
        let p = desc.param(name).ok_or(Error::UnknownParameter)?;
        check_runtime(p, &value)?;
        let mut next = self.config;
        next.set(p.name, value)?;
        next.validate()?;
        if p.name == "unit" {
            if next.unit > self.capacity_unit {
                return Err(invalid("unit", "unit may not exceed max_unit"));
            }
            match &mut self.core {
                Stored::F32(c) => c.set_unit(next.unit)?,
                Stored::I8(c) => c.set_unit(next.unit)?,
            }
        }
        self.config = next;
        Ok(())
    }

    pub(crate) fn check_param(
        &self,
        desc: &'static BlockDescription,
        name: &str,
        value: &ParamValue,
    ) -> Result<()> {
        let p = desc.param(name).ok_or(Error::UnknownParameter)?;
        check_runtime(p, value)?;
        let mut next = self.config;
        next.set(p.name, *value)?;
        next.validate()?;
        if p.name == "unit" && next.unit > self.capacity_unit {
            return Err(invalid("unit", "unit may not exceed max_unit"));
        }
        Ok(())
    }
}

/// The interleaver of a soft-bit stream ([`BitInterleaveConfig`]): `f32` in, `f32` out, one per
/// value.
///
/// Rule `delay_lines` runs `sdrk_proto::fec::DelayLineInterleaver` with the delays `D[b]`; the
/// block rules write a block while they read the permuted block before it. The values are kept
/// in the store `i8` (quantised once by `convert_out_real` with the full scale `scale`, read
/// back as `q / scale`) or `f32`. Reading 0: `filled`, 1 once every line (the first block) is
/// full since the start, a reset or a change of `unit`. Timing: ratio 1; delay 0 for
/// `delay_lines`, one block for the block rules. Storage: the lines, `max_unit · Σ D[b] · group`
/// values, or two blocks.
///
/// ```
/// use sdrk_kernels::Rate;
/// use sdrk_blocks::{ArenaStorage, BitInterleaveBlock, BitInterleaveConfig, Block, ParamValue};
/// let mut cfg = BitInterleaveConfig::default();
/// cfg.set("branches", ParamValue::I64(2))?;
/// cfg.set("store", ParamValue::Choice(1))?; // f32
/// let mut mem = [0u8; 256];
/// let mut st = ArenaStorage::new(&mut mem);
/// let mut il = BitInterleaveBlock::new(&cfg, Rate::hz(1000)?, &mut st)?;
/// let mut out = [0.0f32; 6];
/// il.process(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &mut out)?;
/// assert_eq!(out, [1.0, 0.0, 3.0, 2.0, 5.0, 4.0]); // branch 1 one row later
/// assert_eq!(il.reading(0), Some(("filled", 1.0)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct BitInterleaveBlock<S: Storage> {
    inner: Interleaver<S>,
}

impl<S: Storage> core::fmt::Debug for BitInterleaveBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BitInterleaveBlock")
            .field("inner", &self.inner)
            .finish()
    }
}

impl<S: Storage> BitInterleaveBlock<S> {
    /// Creates the block; the lines or blocks come from `storage`.
    ///
    /// # Errors
    /// `InvalidParameter` for an invalid combination, `Storage` when the storage is too small.
    pub fn new(config: &BitInterleaveConfig, _rate_in: Rate, storage: &mut S) -> Result<Self> {
        Ok(Self {
            inner: Interleaver::new(config, false, storage)?,
        })
    }

    /// Exact bytes of storage the block needs for an arena that starts at a 16-byte aligned
    /// address.
    ///
    /// # Errors
    /// The errors of the configuration.
    pub fn storage_bytes(config: &BitInterleaveConfig, _rate_in: Rate) -> Result<usize> {
        Interleaver::<S>::storage_bytes(config)
    }

    /// Output rate: the input rate.
    ///
    /// # Errors
    /// None today.
    pub fn rate_out(_config: &BitInterleaveConfig, rate_in: Rate) -> Result<Rate> {
        Ok(rate_in)
    }

    /// The configuration of the block.
    pub fn config(&self) -> BitInterleaveConfig {
        self.inner.config()
    }

    /// Whether every line (the first block) is full.
    pub fn filled(&self) -> bool {
        self.inner.filled()
    }
}

impl<S: Storage> Block for BitInterleaveBlock<S> {
    type In = f32;
    type Out = f32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Progress> {
        self.inner.process(input, output)
    }

    fn timing(&self) -> BlockTiming {
        self.inner.timing()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        self.inner.set_param(&DESCRIPTION, name, value)
    }

    fn check_param(&self, name: &str, value: &ParamValue) -> Result<()> {
        self.inner.check_param(&DESCRIPTION, name, value)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.inner.config().get(name)
    }

    fn min_input(&self) -> usize {
        1
    }

    fn reading(&self, index: usize) -> Option<(&'static str, f64)> {
        (index == 0).then(|| ("filled", f64::from(u8::from(self.inner.filled()))))
    }
}
