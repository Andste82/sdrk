//! `subcarrier_demap`: the active carriers of every step of a lane stream in the order of a
//! permutation, as a stream with tag packets or as a lane stream.

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::dab::MODE_I;
use sdrk_proto::{Packet, PacketFlags};

use super::{PRESET_DAB_MODE1, PRESET_OPTIONS, multiply_rate, unit_timing, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, ParamShape, PortDesc, PortType,
    Unit,
};
use crate::error::{Error, Result};
use crate::ports::{
    Clocked, LANE_TAG_FRAME_START, LANE_TAG_INDEX_MASK, Lanes, LanesMut, LanesRef, Packets,
};
use crate::storage::{Plan, Storage};

const OUTPUT_OPTIONS: &[&str] = &["stream", "lanes"];

/// The largest width of the input: a lane fits into 16 bits.
const MAX_WIDTH: usize = 65_536;

/// The `active` parameter.
pub(crate) const ACTIVE_PARAM: ParamDesc = ParamDesc {
    name: "active",
    unit: Unit::None,
    kind: ParamKind::Structured(ParamShape::CarrierRanges),
    typical: "empty by default, all carriers; [[-26, 26]]",
    mutability: Mutability::Build,
    description: "The active carriers as a list of ranges [first, last] of signed carrier \
        numbers, both ends included, within -N / 2 to N / 2 - 1 and without overlap.",
};

/// The `skip_dc` parameter.
pub(crate) const SKIP_DC_PARAM: ParamDesc = ParamDesc {
    name: "skip_dc",
    unit: Unit::None,
    kind: ParamKind::Bool { default: true },
    typical: "true",
    mutability: Mutability::Build,
    description: "Leaves carrier 0 out of active.",
};

/// The `permutation` parameter.
pub(crate) const PERMUTATION_PARAM: ParamDesc = ParamDesc {
    name: "permutation",
    unit: Unit::None,
    kind: ParamKind::Structured(ParamShape::Permutation),
    typical: "none by default; the frequency interleaver of the transmission",
    mutability: Mutability::Build,
    description: "The order of the carriers: none, bit_reverse, a table of K numbers or \
        the recursion lcg. It names every active carrier once.",
};

/// Description of the `subcarrier_demap` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "subcarrier_demap",
    summary: "Reads the active carriers of every fft step in the order of a frequency \
        interleaver.",
    details: "Reads a lane stream of width N in the order of fft without shift (lane k mod N \
        holds the carrier k, -N / 2 to N / 2 - 1) and writes the K active carriers of each step \
        in the order of the permutation: output none of the values is changed, the rest of the \
        lanes (guard carriers, the centre) is dropped. active lists the carriers as ranges, \
        skip_dc leaves carrier 0 out. permutation is none (the order of active), bit_reverse \
        (output i is the active carrier with the bits of i reversed, K a power of two), table \
        (output i is the active carrier number table[i]) or lcg, the recursion P(0) = 0, P(i) = \
        (a P(i - 1) + c) mod N of DAB, whose values from keep_min to keep_max without skip give \
        the carriers P - N / 2 in their order. With output stream the carriers leave one after \
        the other at K times the step rate, and the output tags sends a packet for the first \
        step of every frame (without a frame, for every step whose tag has the index 0): its \
        index is the output sample of the first carrier of the step, its data the tag as four \
        bytes, the least significant first. With output lanes each step of K values keeps its \
        tag, and the output tags sends nothing. The preset dab_mode1 sets the carriers of DAB \
        transmission mode I.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "The carriers of every step in the order of fft without shift.",
    }],
    outputs: &[
        PortDesc {
            name: "out",
            types: &[
                PortType::C32,
                PortType::Lanes {
                    elem: LaneElem::C32,
                    width_param: "",
                },
            ],
            description: "The K active carriers of every step in the order of the permutation: a \
                stream, or a lane stream of width K.",
        },
        PortDesc {
            name: "tags",
            types: &[PortType::Packets],
            description: "With output stream one packet per frame: the output sample at which \
                its first step begins, and the tag of the step.",
        },
    ],
    params: &[
        ParamDesc {
            name: "preset",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: PRESET_OPTIONS,
                default: 0,
            },
            typical: "dab_mode1 for DAB",
            mutability: Mutability::Build,
            description: "Sets active, skip_dc and permutation: none, or dab_mode1 (the carriers \
                -768 to 768 without 0, the interleaver of DAB; the input has 2048 lanes). A \
                parameter given beside it wins.",
        },
        ParamDesc {
            name: "output",
            unit: Unit::None,
            kind: ParamKind::Choice {
                options: OUTPUT_OPTIONS,
                default: 0,
            },
            typical: "stream",
            mutability: Mutability::Build,
            description: "stream (one carrier per sample, with the output tags) or lanes (one \
                step of K lanes per step).",
        },
        ACTIVE_PARAM,
        SKIP_DC_PARAM,
        PERMUTATION_PARAM,
    ],
    required: &[],
};

/// A range of carriers, both ends included.
///
/// ```
/// use sdrk_blocks::CarrierRange;
/// let r = CarrierRange { first: -768, last: 768 };
/// assert!(r.contains(-768) && !r.contains(769));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CarrierRange {
    /// The first carrier.
    pub first: i32,
    /// The last carrier, not below `first`.
    pub last: i32,
}

impl CarrierRange {
    /// Whether `carrier` lies in the range.
    pub const fn contains(&self, carrier: i32) -> bool {
        self.first <= carrier && carrier <= self.last
    }
}

/// The recursion of [`Permutation::Lcg`]: `P(0) = 0`, `P(i) = (a P(i - 1) + c) mod modulus`,
/// `i = 0 .. modulus - 1`. The values from `keep_min` to `keep_max` except `skip` give the
/// carriers `P - modulus / 2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lcg {
    /// The factor.
    pub a: u32,
    /// The increment.
    pub c: u32,
    /// The modulus, equal to the width of the input.
    pub modulus: u32,
    /// The smallest value that is kept.
    pub keep_min: u32,
    /// The largest value that is kept.
    pub keep_max: u32,
    /// The value that is left out.
    pub skip: u32,
}

/// The order in which [`SubcarrierDemapConfig`] gives the `K` active carriers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Permutation<'a> {
    /// The order of the ranges.
    #[default]
    None,
    /// Output `i` is the active carrier `table[i]`, numbered from 0 in the order of the ranges.
    Table(&'a [u16]),
    /// A linear congruential recursion.
    Lcg(Lcg),
    /// Output `i` is the active carrier whose number has the bits of `i` in reverse order.
    BitReverse,
}

/// The form of the output of `subcarrier_demap`: [`SubcarrierDemapBlock`] writes a stream,
/// [`SubcarrierDemapLanesBlock`] lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum DemapOutput {
    /// A `C32` stream with tag packets.
    #[default]
    Stream,
    /// A lane stream of width `K`.
    Lanes,
}

static DAB_MODE1_ACTIVE: [CarrierRange; 1] = [CarrierRange {
    first: -(MODE_I.carriers as i32 / 2),
    last: MODE_I.carriers as i32 / 2,
}];

const DAB_MODE1_LCG: Lcg = Lcg {
    a: MODE_I.interleaving.a,
    c: MODE_I.interleaving.c,
    modulus: MODE_I.interleaving.modulus,
    keep_min: MODE_I.interleaving.keep_min,
    keep_max: MODE_I.interleaving.keep_max,
    skip: MODE_I.interleaving.skip,
};

/// Configuration of [`SubcarrierDemapBlock`] and [`SubcarrierDemapLanesBlock`]. The lists are
/// borrowed; the block computes its table from them once.
///
/// ```
/// use sdrk_blocks::{CarrierRange, SubcarrierDemapConfig};
/// let cfg = SubcarrierDemapConfig::dab_mode1();
/// assert_eq!(cfg.carriers(2048)?, 1536);
/// let active = [CarrierRange { first: -26, last: 26 }];
/// let cfg = SubcarrierDemapConfig { active: &active, ..SubcarrierDemapConfig::default() };
/// assert_eq!(cfg.carriers(64)?, 52); // without carrier 0
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubcarrierDemapConfig<'a> {
    /// The form of the output.
    pub output: DemapOutput,
    /// The active carriers; empty: all of them.
    pub active: &'a [CarrierRange],
    /// Leaves carrier 0 out of `active`.
    pub skip_dc: bool,
    /// The order of the active carriers.
    pub permutation: Permutation<'a>,
}

impl Default for SubcarrierDemapConfig<'_> {
    fn default() -> Self {
        Self {
            output: DemapOutput::Stream,
            active: &[],
            skip_dc: true,
            permutation: Permutation::None,
        }
    }
}

fn invalid<T>(name: &'static str, reason: &'static str) -> Result<T> {
    Err(Error::InvalidParameter { name, reason })
}

/// The lane of `carrier` in a step of `width` lanes: `carrier mod width`.
fn lane_of(carrier: i32, width: i32) -> u16 {
    // Below 65 536, the largest width.
    carrier.rem_euclid(width.max(1)) as u16
}

impl<'a> SubcarrierDemapConfig<'a> {
    /// DAB transmission mode I (the preset `dab_mode1`), the numbers of
    /// [`sdrk_proto::dab::MODE_I`].
    pub fn dab_mode1() -> Self {
        let mut cfg = Self::default();
        cfg.apply_dab_mode1();
        cfg
    }

    fn apply_dab_mode1(&mut self) {
        self.active = &DAB_MODE1_ACTIVE;
        self.skip_dc = true;
        self.permutation = Permutation::Lcg(DAB_MODE1_LCG);
    }

    /// The active carriers in the order of the ranges, for a step of `width` lanes.
    fn active_carriers(&self, width: i32) -> impl Iterator<Item = i32> + use<'a> {
        let all = CarrierRange {
            first: -(width / 2),
            last: width - width / 2 - 1,
        };
        let skip_dc = self.skip_dc;
        let ranges = self.active;
        ranges
            .is_empty()
            .then_some(all)
            .into_iter()
            .chain(ranges.iter().copied())
            .flat_map(|r| r.first..=r.last)
            .filter(move |&k| !(skip_dc && k == 0))
    }

    /// Checks the ranges for an input of `width` lanes and returns that width as `i32`.
    fn check_ranges(&self, width: usize) -> Result<i32> {
        let w = match i32::try_from(width) {
            Ok(w) if (1..=MAX_WIDTH).contains(&width) => w,
            _ => return invalid(WIDTH, "subcarrier_demap reads 1 to 65536 lanes"),
        };
        // First: a preset for another width then names the width, not the carriers.
        if let Permutation::Lcg(g) = self.permutation
            && g.modulus as usize != width
        {
            return invalid(WIDTH, "the modulus of the lcg is the width of the input");
        }
        for r in self.active {
            if r.first > r.last {
                return invalid("active", "a range ends below its first carrier");
            }
            let (min, max) = (-(w / 2), w - w / 2 - 1);
            for k in [r.first, r.last] {
                if !(min..=max).contains(&k) {
                    return Err(Error::OutOfRange {
                        name: "active",
                        min: f64::from(min),
                        max: f64::from(max),
                        got: f64::from(k),
                    });
                }
            }
        }
        Ok(w)
    }

    /// The number `K` of active carriers of an input of `width` lanes.
    ///
    /// # Errors
    /// `InvalidParameter` for `width` 0, above 65 536 or other than the modulus of the lcg, for a
    /// range that ends below its first carrier, for ranges with more carriers than lanes and for no
    /// active carrier; `OutOfRange` (`active`) for a carrier outside `-width / 2` to `width / 2 - 1`.
    pub fn carriers(&self, width: usize) -> Result<usize> {
        self.check_ranges(width)?;
        let k = if self.active.is_empty() {
            width - usize::from(self.skip_dc)
        } else {
            let mut k = 0usize;
            for r in self.active {
                k = k.saturating_add(r.last.abs_diff(r.first) as usize + 1);
                k -= usize::from(self.skip_dc && r.contains(0));
                if k > width {
                    return invalid("active", "the ranges overlap");
                }
            }
            k
        };
        if k == 0 {
            return invalid("active", "there is no active carrier");
        }
        Ok(k)
    }

    /// Writes the lanes of the outputs `0 .. K` into `table`, which has `K` entries. The
    /// permutation has been checked where the caller relies on it.
    fn fill(&self, w: i32, table: &mut [u16]) {
        let len = table.len();
        match self.permutation {
            Permutation::None => {
                for (t, k) in table.iter_mut().zip(self.active_carriers(w)) {
                    *t = lane_of(k, w);
                }
            }
            Permutation::Lcg(g) => {
                let kept = lcg_values(g).map(|p| i64::from(p) - i64::from(g.modulus / 2));
                for (t, k) in table.iter_mut().zip(kept) {
                    // The check of the modulus keeps the carrier inside the width.
                    *t = lane_of(i32::try_from(k).unwrap_or(0), w);
                }
            }
            // The carrier numbered `m` leaves at the output that the permutation gives it.
            Permutation::BitReverse => {
                let bits = len.trailing_zeros();
                for (m, k) in self.active_carriers(w).take(len).enumerate() {
                    // The reversal is its own inverse.
                    let i = m
                        .reverse_bits()
                        .checked_shr(usize::BITS - bits)
                        .unwrap_or(0);
                    if let Some(t) = table.get_mut(i) {
                        *t = lane_of(k, w);
                    }
                }
            }
            Permutation::Table(order) => {
                for (t, &m) in table.iter_mut().zip(order) {
                    *t = lane_of(self.numbered(w, u32::from(m)), w);
                }
            }
        }
    }

    /// The active carrier number `m`, counted from 0 in the order of the ranges.
    fn numbered(&self, w: i32, mut m: u32) -> i32 {
        let all = [CarrierRange {
            first: -(w / 2),
            last: w - w / 2 - 1,
        }];
        let ranges = if self.active.is_empty() {
            &all
        } else {
            self.active
        };
        for r in ranges {
            let dc = self.skip_dc && r.contains(0);
            let len = r.last.abs_diff(r.first) + 1 - u32::from(dc);
            if m < len {
                let k = r.first.saturating_add_unsigned(m);
                return k + i32::from(dc && k >= 0);
            }
            m -= len;
        }
        0
    }

    /// Computes the table of the lanes and checks that it names every active carrier once.
    fn table(&self, width: usize, table: &mut [u16]) -> Result<()> {
        let k = self.carriers(width)?;
        let w = self.check_ranges(width)?;
        if table.len() != k {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: k,
                got: table.len(),
            }));
        }
        // The ranges overlap when two of their carriers share a lane.
        let distinct = |table: &mut [u16]| {
            table.sort_unstable();
            table.windows(2).all(|p| p.first() != p.last())
        };
        Self {
            permutation: Permutation::None,
            ..*self
        }
        .fill(w, table);
        if !distinct(table) {
            return invalid("active", "the ranges overlap");
        }
        match self.permutation {
            Permutation::None => {}
            Permutation::BitReverse => {
                if !k.is_power_of_two() {
                    return invalid(
                        "permutation",
                        "bit_reverse needs a power of two of active carriers",
                    );
                }
            }
            Permutation::Table(order) => {
                if order.len() != k {
                    return invalid("permutation", "the table has one number per active carrier");
                }
                table.copy_from_slice(order);
                // Distinct numbers below K are all of them.
                if !distinct(table) || table.last().is_some_and(|&m| usize::from(m) >= k) {
                    return invalid(
                        "permutation",
                        "the table names every active carrier once, 0 to K - 1",
                    );
                }
            }
            Permutation::Lcg(g) => {
                let half = i64::from(g.modulus / 2);
                let active = |p: u32| {
                    let c = i32::try_from(i64::from(p) - half).unwrap_or(i32::MAX);
                    !(self.skip_dc && c == 0)
                        && (self.active.is_empty() || self.active.iter().any(|r| r.contains(c)))
                };
                if lcg_values(g).count() != k || !lcg_values(g).all(active) {
                    return invalid("permutation", "the lcg keeps other carriers than active");
                }
                self.fill(w, table);
                if !distinct(table) {
                    return invalid("permutation", "the lcg gives a carrier twice");
                }
            }
        }
        self.fill(w, table);
        Ok(())
    }

    /// Checks the configuration for an input of `width` lanes, except that the permutation names
    /// every carrier once, which the constructors check on their table.
    ///
    /// # Errors
    /// As [`SubcarrierDemapConfig::carriers`].
    pub fn validate(&self, width: usize) -> Result<()> {
        self.carriers(width).map(|_| ())
    }

    /// Sets a parameter by its description name; checks kind and range. `preset` `dab_mode1` sets
    /// the parameters it names, `none` changes nothing. `active` and `permutation` are structured
    /// parameters (`WrongParamType`): assign the fields.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "preset" => {
                if value.as_choice()? == PRESET_DAB_MODE1 {
                    self.apply_dab_mode1();
                }
            }
            "output" => {
                self.output = if value.as_choice()? == 1 {
                    DemapOutput::Lanes
                } else {
                    DemapOutput::Stream
                };
            }
            "skip_dc" => self.skip_dc = value.as_bool()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter; `preset` is the preset whose values the configuration holds.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for `active` and `permutation`, which have no
    /// [`ParamValue`].
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "preset" => {
                let mut preset = *self;
                preset.apply_dab_mode1();
                Ok(ParamValue::Choice(if preset == *self {
                    PRESET_DAB_MODE1
                } else {
                    0
                }))
            }
            "output" => Ok(ParamValue::Choice(match self.output {
                DemapOutput::Stream => 0,
                DemapOutput::Lanes => 1,
            })),
            "active" | "permutation" => Err(Error::WrongParamType),
            "skip_dc" => Ok(ParamValue::Bool(self.skip_dc)),
            _ => unknown(),
        }
    }
}

/// The name of the `InvalidParameter` of an input whose width does not fit the configuration.
const WIDTH: &str = "width";

/// The kept values of the recursion in their order.
fn lcg_values(g: Lcg) -> impl Iterator<Item = u32> {
    let mut p = 0u32;
    (0..g.modulus)
        .map(move |_| {
            let v = p;
            let next = (u64::from(g.a) * u64::from(p) + u64::from(g.c)) % u64::from(g.modulus);
            // Below the modulus, which is a u32.
            p = next as u32;
            v
        })
        .filter(move |v| (g.keep_min..=g.keep_max).contains(v) && *v != g.skip)
}

/// The table and what both blocks answer.
struct Gather<S: Storage> {
    width: usize,
    preset: u16,
    skip_dc: bool,
    /// The lane of every output of a step.
    table: S::Buf<u16>,
}

impl<S: Storage> Gather<S> {
    fn new(config: &SubcarrierDemapConfig<'_>, width: usize, storage: &mut S) -> Result<Self> {
        let mut table = storage.alloc::<u16>(config.carriers(width)?)?;
        config.table(width, table.as_mut())?;
        Ok(Self {
            width,
            preset: config.get("preset")?.as_choice()?,
            skip_dc: config.skip_dc,
            table,
        })
    }

    fn storage_bytes(config: &SubcarrierDemapConfig<'_>, width: usize) -> Result<usize> {
        let mut plan = Plan::default();
        plan.add::<u16>(config.carriers(width)?)?;
        Ok(plan.bytes())
    }

    fn check_width(&self, got: usize) -> Result<()> {
        if got == self.width {
            Ok(())
        } else {
            Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: self.width,
                got,
            }))
        }
    }

    fn param(&self, name: &str, output: DemapOutput) -> Result<ParamValue> {
        match name {
            "preset" => Ok(ParamValue::Choice(self.preset)),
            _ => SubcarrierDemapConfig {
                output,
                skip_dc: self.skip_dc,
                ..SubcarrierDemapConfig::default()
            }
            .get(name),
        }
    }
}

/// Copies the lanes `table` of `step` to `out`.
#[inline]
fn gather(table: &[u16], step: &[C32], out: &mut [C32]) {
    for (o, &lane) in out.iter_mut().zip(table) {
        // Every lane of the table is below the width, the length of `step`.
        if let Some(v) = step.get(usize::from(lane)) {
            *o = *v;
        }
    }
}

fn read_only(name: &str) -> Result<()> {
    if DESCRIPTION.param(name).is_some() {
        Err(Error::ReadOnlyParameter)
    } else {
        unknown()
    }
}

/// The active carriers of every step as a `C32` stream (`output` `stream`), `K` samples per step,
/// with a packet for every step whose tag has the frame-start bit or the index 0: `index` is the
/// output sample (counted from the start or the last reset) of the first carrier of the step,
/// `data` the tag in little-endian order.
///
/// A step whose carriers do not all fit into the output stays in the input until the last one is
/// written. A step with a packet does not begin while there is no room for the packet. Storage:
/// `K` table entries of two bytes.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, CarrierRange, LanesRef, Packet, SubcarrierDemapBlock,
///     SubcarrierDemapConfig,
/// };
/// use sdrk_kernels::C32;
/// let active = [CarrierRange { first: -2, last: 2 }];
/// let cfg = SubcarrierDemapConfig { active: &active, ..SubcarrierDemapConfig::default() };
/// let mut mem = AlignedBytes([0u8; 16]);
/// let mut block = SubcarrierDemapBlock::new(&cfg, 8, &mut ArenaStorage::new(&mut mem.0))?;
/// let step: Vec<C32> = (0..8).map(|k| C32::new(k as f32, 0.0)).collect();
/// let (mut out, mut tags) = ([C32::default(); 4], [Packet::default(); 1]);
/// let p = block.process(LanesRef::new(&step, &[0x8000_0000], 8)?, (&mut out, &mut tags))?;
/// assert_eq!((p.consumed, p.produced, block.produced_packets()), (1, 4, 1));
/// assert_eq!(out.map(|v| v.re), [6.0, 7.0, 1.0, 2.0]); // the carriers -2, -1, 1, 2
/// assert_eq!((tags[0].index, tags[0].data()), (0, &[0, 0, 0, 0x80][..]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SubcarrierDemapBlock<S: Storage> {
    gather: Gather<S>,
    /// Carriers of the step at the front of the input that are written.
    at: usize,
    /// Samples written since the last reset.
    written: u64,
    packets: usize,
}

impl<S: Storage> core::fmt::Debug for SubcarrierDemapBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SubcarrierDemapBlock")
            .field("width", &self.gather.width)
            .field("carriers", &self.carriers())
            .field("at", &self.at)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> SubcarrierDemapBlock<S> {
    /// Creates the block for an input of `width` lanes.
    ///
    /// # Errors
    /// See [`SubcarrierDemapConfig::carriers`]; `InvalidParameter` for `output` `lanes`
    /// (`output`), for a modulus of the lcg other than `width` (`width`) and for a permutation
    /// that does not name every active carrier once (`permutation`); `Storage` if the storage is
    /// too small.
    pub fn new(config: &SubcarrierDemapConfig<'_>, width: usize, storage: &mut S) -> Result<Self> {
        if config.output != DemapOutput::Stream {
            return invalid("output", "SubcarrierDemapBlock writes a stream");
        }
        Ok(Self {
            gather: Gather::new(config, width, storage)?,
            at: 0,
            written: 0,
            packets: 0,
        })
    }

    /// Bytes of storage that [`SubcarrierDemapBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`SubcarrierDemapConfig::carriers`].
    pub fn storage_bytes(config: &SubcarrierDemapConfig<'_>, width: usize) -> Result<usize> {
        Gather::<S>::storage_bytes(config, width)
    }

    /// The rate of the carriers: `K` times the step rate.
    ///
    /// # Errors
    /// See [`SubcarrierDemapConfig::carriers`]; `Core` if the rate does not fit.
    pub fn rate_out(
        config: &SubcarrierDemapConfig<'_>,
        width: usize,
        rate_in: Rate,
    ) -> Result<Rate> {
        multiply_rate(rate_in, config.carriers(width)?)
    }

    /// The number `K` of samples per step.
    pub fn carriers(&self) -> usize {
        self.gather.table.as_ref().len()
    }
}

impl<S: Storage> Block for SubcarrierDemapBlock<S> {
    type In = Lanes<C32>;
    type Out = Clocked<C32, Packets>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(
        &mut self,
        input: LanesRef<'_, C32>,
        output: (&mut [C32], &mut [Packet]),
    ) -> Result<Progress> {
        self.packets = 0;
        self.gather.check_width(input.width())?;
        let table = self.gather.table.as_ref();
        let (mut out, tags) = output;
        let (mut consumed, mut produced) = (0, 0);
        for (step, &tag) in input
            .data()
            .chunks_exact(self.gather.width)
            .zip(input.tags())
        {
            if out.is_empty() {
                break;
            }
            let first = tag & LANE_TAG_FRAME_START != 0 || tag & LANE_TAG_INDEX_MASK == 0;
            if self.at == 0 && first {
                let Some(p) = tags.get_mut(self.packets) else {
                    break;
                };
                *p = Packet::new(self.written, PacketFlags::NONE, &tag.to_le_bytes())?;
                self.packets += 1;
            }
            let rest = table.get(self.at..).unwrap_or_default();
            let n = rest.len().min(out.len());
            let (now, later) = out.split_at_mut_checked(n).unwrap_or_default();
            gather(rest, step, now);
            out = later;
            produced += n;
            self.written = self.written.saturating_add(n as u64);
            self.at += n;
            if self.at < table.len() {
                break;
            }
            self.at = 0;
            consumed += 1;
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: Ratio::new(self.carriers() as u64, 1).unwrap_or(Ratio::ONE),
            kind: RatioKind::Constant,
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.at = 0;
        self.written = 0;
        self.packets = 0;
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        read_only(name)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.gather.param(name, DemapOutput::Stream)
    }

    fn min_input(&self) -> usize {
        1
    }

    fn produced_packets(&self) -> usize {
        self.packets
    }
}

/// The active carriers of every step as one step of a lane stream of width `K` (`output`
/// `lanes`), with the tag of the step. Storage: `K` table entries of two bytes.
pub struct SubcarrierDemapLanesBlock<S: Storage> {
    gather: Gather<S>,
}

impl<S: Storage> core::fmt::Debug for SubcarrierDemapLanesBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SubcarrierDemapLanesBlock")
            .field("width", &self.gather.width)
            .field("carriers", &self.carriers())
            .finish_non_exhaustive()
    }
}

impl<S: Storage> SubcarrierDemapLanesBlock<S> {
    /// Creates the block for an input of `width` lanes.
    ///
    /// # Errors
    /// As [`SubcarrierDemapBlock::new`], with `InvalidParameter` for `output` `stream`.
    pub fn new(config: &SubcarrierDemapConfig<'_>, width: usize, storage: &mut S) -> Result<Self> {
        if config.output != DemapOutput::Lanes {
            return invalid("output", "SubcarrierDemapLanesBlock writes lanes");
        }
        Ok(Self {
            gather: Gather::new(config, width, storage)?,
        })
    }

    /// Bytes of storage that [`SubcarrierDemapLanesBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`SubcarrierDemapConfig::carriers`].
    pub fn storage_bytes(config: &SubcarrierDemapConfig<'_>, width: usize) -> Result<usize> {
        Gather::<S>::storage_bytes(config, width)
    }

    /// The width `K` of the output.
    pub fn carriers(&self) -> usize {
        self.gather.table.as_ref().len()
    }
}

impl<S: Storage> Block for SubcarrierDemapLanesBlock<S> {
    type In = Lanes<C32>;
    type Out = Lanes<C32>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(
        &mut self,
        input: LanesRef<'_, C32>,
        mut output: LanesMut<'_, C32>,
    ) -> Result<Progress> {
        self.gather.check_width(input.width())?;
        let table = self.gather.table.as_ref();
        if output.width() != table.len() {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: table.len(),
                got: output.width(),
            }));
        }
        let steps = input.steps().min(output.steps());
        for (i, (step, &tag)) in input
            .data()
            .chunks_exact(self.gather.width)
            .zip(input.tags())
            .take(steps)
            .enumerate()
        {
            if let Some((out, out_tag)) = output.step_and_tag_mut(i) {
                gather(table, step, out);
                *out_tag = tag;
            }
        }
        Ok(Progress {
            consumed: steps,
            produced: steps,
        })
    }

    fn timing(&self) -> BlockTiming {
        unit_timing()
    }

    fn reset(&mut self) {}

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        read_only(name)
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.gather.param(name, DemapOutput::Lanes)
    }

    fn min_input(&self) -> usize {
        1
    }
}
