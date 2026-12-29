//! `subcarrier_map`: a stream of carriers onto the active lanes of a lane stream in the order of a
//! permutation, the transmit side of `subcarrier_demap`.

use sdrk_core::C32;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};

use super::subcarrier_demap::{
    ACTIVE_PARAM, CarrierRange, PERMUTATION_PARAM, Permutation, SKIP_DC_PARAM,
    SubcarrierDemapConfig,
};
use super::to_lanes::{FFT_SIZE_PARAM, MAX_SYMBOLS, check_fft_size, count_value};
use super::{check_count, divide_rate, head, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{LANE_TAG_FRAME_START, Lanes, LanesMut};
use crate::storage::{Plan, Storage};

/// The `frame_len` parameter.
pub(crate) const FRAME_LEN_PARAM: ParamDesc = ParamDesc {
    name: "frame_len",
    unit: Unit::None,
    kind: ParamKind::I64 {
        min: 0,
        max: MAX_SYMBOLS as i64,
        default: Some(0),
    },
    typical: "0; the symbols with data of a transmission frame",
    mutability: Mutability::Build,
    description: "Steps of a frame, counted by the tags: the first one has the frame-start bit. \
        0: there is no frame and every tag is 0.",
};

/// Description of the `subcarrier_map` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "subcarrier_map",
    summary: "Puts symbols on the active carriers of an ifft in the order of a frequency \
        interleaver.",
    details: "Reads the values of K active carriers after each other and writes them as one step \
        of a lane stream of width fft_size, N, in the order that ifft reads without shift: lane k \
        mod N holds the carrier k, -N / 2 to N / 2 - 1; the other lanes (guard carriers, the \
        centre) are 0. It is the transmit side of subcarrier_demap, which reads the values back \
        with the same active, skip_dc and permutation: active lists the carriers as ranges, \
        skip_dc leaves carrier 0 out, and permutation gives the carrier of each value: none (the \
        order of active), bit_reverse (value i goes to the active carrier with the bits of i \
        reversed, K a power of two), table (value i goes to the active carrier number table[i]) or \
        lcg, the recursion P(0) = 0, P(i) = (a P(i - 1) + c) mod N, whose values from keep_min to \
        keep_max without skip give the carriers P - N / 2 in their order. With frame_len every \
        step carries the tag of its place in the frame: the index in the bits 0 to 15, and bit 31 \
        on the first step; the first value after the start or a reset begins a frame. The rate of \
        the steps is the input rate divided by K; delay 0.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::C32],
        description: "The values of the active carriers, step after step, in the order of the \
            permutation.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "fft_size",
        }],
        description: "The carriers of every step in the order of ifft without shift, with the \
            tag of the step.",
    }],
    params: &[
        ParamDesc {
            description: "Width of the lane stream and size of the transform behind it, a power \
                of two.",
            ..FFT_SIZE_PARAM
        },
        ACTIVE_PARAM,
        SKIP_DC_PARAM,
        PERMUTATION_PARAM,
        FRAME_LEN_PARAM,
    ],
    required: &["fft_size"],
};

/// Configuration of [`SubcarrierMapBlock`]. The lists are borrowed; the block computes its table
/// from them once.
///
/// ```
/// use sdrk_blocks::{CarrierRange, SubcarrierMapConfig};
/// let active = [CarrierRange { first: -26, last: 26 }];
/// let cfg = SubcarrierMapConfig { fft_size: 64, active: &active, ..SubcarrierMapConfig::default() };
/// assert_eq!(cfg.carriers()?, 52); // without carrier 0
/// // No default for the size.
/// assert!(SubcarrierMapConfig::default().validate().is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubcarrierMapConfig<'a> {
    /// The width of the output, a power of two from 16 to 65 536 (0: not given).
    pub fft_size: usize,
    /// The active carriers; empty: all of them.
    pub active: &'a [CarrierRange],
    /// Leaves carrier 0 out of `active`.
    pub skip_dc: bool,
    /// The carrier of each value of a step.
    pub permutation: Permutation<'a>,
    /// Steps of a frame, 0 to 65 536; 0: no frame.
    pub frame_len: usize,
}

impl Default for SubcarrierMapConfig<'_> {
    fn default() -> Self {
        Self {
            fft_size: 0,
            active: &[],
            skip_dc: true,
            permutation: Permutation::None,
            frame_len: 0,
        }
    }
}

impl<'a> SubcarrierMapConfig<'a> {
    /// The receive side with the same table.
    fn demap(&self) -> SubcarrierDemapConfig<'a> {
        SubcarrierDemapConfig {
            active: self.active,
            skip_dc: self.skip_dc,
            permutation: self.permutation,
            ..SubcarrierDemapConfig::default()
        }
    }

    /// The number `K` of active carriers.
    ///
    /// # Errors
    /// As [`SubcarrierMapConfig::validate`].
    pub fn carriers(&self) -> Result<usize> {
        check_fft_size(self.fft_size)?;
        self.demap().carriers_of_fft(self.fft_size)
    }

    /// Checks the configuration, except that the permutation names every carrier once, which
    /// [`SubcarrierMapBlock::new`] checks on its table.
    ///
    /// # Errors
    /// `OutOfRange` for `fft_size`, for `frame_len` and for a carrier outside `-fft_size / 2` to
    /// `fft_size / 2 - 1` (`active`); `InvalidParameter` for an `fft_size` that is not a power of
    /// two, for ranges that end below their first carrier or have more carriers than lanes, for no
    /// active carrier (`active`) and for an lcg whose modulus is not `fft_size` (`permutation`).
    pub fn validate(&self) -> Result<()> {
        self.carriers()?;
        check_count("frame_len", self.frame_len, 0, MAX_SYMBOLS)
    }

    /// Sets a parameter by its description name; checks kind and range. `active` and
    /// `permutation` are structured parameters (`WrongParamType`): assign the fields.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "skip_dc" => self.skip_dc = value.as_bool()?,
            "frame_len" => self.frame_len = value.as_usize()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter by its description name.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for `active` and `permutation`, which have no
    /// [`ParamValue`].
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "fft_size" => Ok(count_value(self.fft_size)),
            "active" | "permutation" => Err(Error::WrongParamType),
            "skip_dc" => Ok(ParamValue::Bool(self.skip_dc)),
            "frame_len" => Ok(count_value(self.frame_len)),
            _ => unknown(),
        }
    }
}

/// Copies `values` to the lanes `table` of `step`.
#[inline]
fn scatter(table: &[u16], values: &[C32], step: &mut [C32]) {
    for (v, &lane) in values.iter().zip(table) {
        // Every lane of the table is below the width, the length of `step`.
        if let Some(s) = step.get_mut(usize::from(lane)) {
            *s = *v;
        }
    }
}

/// The values of a `C32` stream on the `K` active carriers of the steps of a lane stream of width
/// `fft_size`, the other lanes 0, with the tag of the step in its frame (see [`Lanes`]).
///
/// The last value of a step is read only when the output has room for the step, so no finished step
/// waits in the block. Storage: `K` samples and `K` table entries of two bytes.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, CarrierRange, LanesMut, SubcarrierMapBlock,
///     SubcarrierMapConfig,
/// };
/// use sdrk_kernels::C32;
/// let active = [CarrierRange { first: -2, last: 2 }];
/// let cfg = SubcarrierMapConfig {
///     fft_size: 16,
///     active: &active,
///     frame_len: 2,
///     ..SubcarrierMapConfig::default()
/// };
/// let mut mem = AlignedBytes([0u8; 48]);
/// let mut block = SubcarrierMapBlock::new(&cfg, &mut ArenaStorage::new(&mut mem.0))?;
/// let input: Vec<C32> = (1..=8).map(|i| C32::new(i as f32, 0.0)).collect();
/// let (mut data, mut tags) = ([C32::default(); 32], [0; 2]);
/// let p = block.process(&input, LanesMut::new(&mut data, &mut tags, 16)?)?;
/// assert_eq!((p.consumed, p.produced, tags), (8, 2, [0x8000_0000, 1]));
/// // The carriers -2, -1, 1, 2 of the first step.
/// assert_eq!([14, 15, 1, 2].map(|lane: usize| data[lane].re), [1.0, 2.0, 3.0, 4.0]);
/// assert_eq!(data[0], C32::default());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct SubcarrierMapBlock<S: Storage> {
    fft_size: usize,
    skip_dc: bool,
    frame_len: usize,
    /// The first values of a step that a call did not complete.
    held: S::Buf<C32>,
    /// Values of the step in progress that are held.
    at: usize,
    /// The lane of every value of a step.
    table: S::Buf<u16>,
    /// The place of the next step in its frame.
    index: usize,
}

impl<S: Storage> core::fmt::Debug for SubcarrierMapBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SubcarrierMapBlock")
            .field("fft_size", &self.fft_size)
            .field("carriers", &self.carriers())
            .field("frame_len", &self.frame_len)
            .field("at", &self.at)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> SubcarrierMapBlock<S> {
    /// Creates the block.
    ///
    /// # Errors
    /// See [`SubcarrierMapConfig::validate`]; `InvalidParameter` for ranges that overlap (`active`)
    /// and for a permutation that does not name every active carrier once (`permutation`);
    /// `Storage` if the storage is too small.
    pub fn new(config: &SubcarrierMapConfig<'_>, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let k = config.carriers()?;
        let held = storage.alloc::<C32>(k)?;
        let mut table = storage.alloc::<u16>(k)?;
        config.demap().table(config.fft_size, table.as_mut())?;
        Ok(Self {
            fft_size: config.fft_size,
            skip_dc: config.skip_dc,
            frame_len: config.frame_len,
            held,
            at: 0,
            table,
            index: 0,
        })
    }

    /// Bytes of storage that [`SubcarrierMapBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`SubcarrierMapConfig::validate`].
    pub fn storage_bytes(config: &SubcarrierMapConfig<'_>) -> Result<usize> {
        config.validate()?;
        let k = config.carriers()?;
        let mut plan = Plan::default();
        plan.add::<C32>(k)?;
        plan.add::<u16>(k)?;
        Ok(plan.bytes())
    }

    /// The rate of the steps: `rate_in` divided by the active carriers.
    ///
    /// # Errors
    /// See [`SubcarrierMapConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &SubcarrierMapConfig<'_>, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        divide_rate(rate_in, config.carriers()?)
    }

    /// The width of the output, `fft_size`.
    pub fn width(&self) -> usize {
        self.fft_size
    }

    /// The number `K` of values per step.
    pub fn carriers(&self) -> usize {
        self.table.as_ref().len()
    }

    /// The tag of the next step; counts it.
    fn next_tag(&mut self) -> u32 {
        if self.frame_len == 0 {
            return 0;
        }
        let i = self.index;
        self.index = if i + 1 >= self.frame_len { 0 } else { i + 1 };
        match u32::try_from(i) {
            Ok(i) if i > 0 => i,
            _ => LANE_TAG_FRAME_START,
        }
    }
}

impl<S: Storage> Block for SubcarrierMapBlock<S> {
    type In = C32;
    type Out = Lanes<C32>;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[C32], mut output: LanesMut<'_, C32>) -> Result<Progress> {
        if output.width() != self.fft_size {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: self.fft_size,
                got: output.width(),
            }));
        }
        let k = self.carriers();
        let (mut pos, mut done) = (0usize, 0usize);
        loop {
            let rest = tail(input, pos)?;
            let missing = k - self.at;
            let step = if rest.len() >= missing {
                output.step_and_tag_mut(done)
            } else {
                None
            };
            let Some((step, tag)) = step else {
                // The last value of a step stays in the input until there is room.
                let n = rest.len().min(missing - 1);
                let held = tail_mut(self.held.as_mut(), self.at)?;
                super::head_mut(held, n)?.copy_from_slice(head(rest, n)?);
                self.at += n;
                pos += n;
                break;
            };
            step.fill(C32::default());
            let table = self.table.as_ref();
            scatter(table, head(self.held.as_ref(), self.at)?, step);
            scatter(tail(table, self.at)?, rest, step);
            *tag = self.next_tag();
            self.at = 0;
            pos += missing;
            done += 1;
        }
        Ok(Progress {
            consumed: pos,
            produced: done,
        })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: Ratio::new(1, self.carriers() as u64).unwrap_or(Ratio::ONE),
            kind: RatioKind::Constant,
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.at = 0;
        self.index = 0;
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        if DESCRIPTION.param(name).is_some() {
            Err(Error::ReadOnlyParameter)
        } else {
            unknown()
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        SubcarrierMapConfig {
            fft_size: self.fft_size,
            skip_dc: self.skip_dc,
            frame_len: self.frame_len,
            ..SubcarrierMapConfig::default()
        }
        .get(name)
    }

    fn min_input(&self) -> usize {
        self.carriers()
    }

    /// The step of the value.
    fn map_index(&self, rel_in: u64) -> u64 {
        rel_in / (self.carriers() as u64).max(1)
    }
}
