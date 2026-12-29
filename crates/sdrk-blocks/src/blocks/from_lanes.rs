//! `from_lanes`: the steps of a lane stream as a stream of symbols with their guard intervals, with a
//! frame pattern and an optional window on the edges of the symbols; the transmit side of
//! `to_lanes`.

use sdrk_core::C32;
use sdrk_core::kernels::math::Add;
use sdrk_core::kernels::spectrum::Window;
use sdrk_kernels::{Delay, Progress, Rate, Ratio, Sdrk};

use super::to_lanes::{
    FFT_SIZE_PARAM, FRAME_PARAM, FrameSegment, GUARD_LEN_PARAM, GUARD_PARAM, Guard, Pattern,
    ToLanesConfig, count_value,
};
use super::{check_count, head, head_mut, tail, tail_mut, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, LaneElem, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::{Lanes, LanesRef};
use crate::storage::{Plan, Storage};

/// Samples of an edge that are computed at a time, on the stack.
const PIECE: usize = 128;

/// The `frame` parameter.
pub(crate) const SEGMENTS_PARAM: ParamDesc = ParamDesc {
    description: "The frame as a list of segments {len, keep} that repeats: a kept segment \
        is one symbol (len = guard_len + fft_size), a dropped one is written as silence. Empty: \
        symbol follows symbol and there is no frame.",
    ..FRAME_PARAM
};

/// The `window_len` parameter.
pub(crate) const WINDOW_LEN_PARAM: ParamDesc = ParamDesc {
    name: "window_len",
    unit: Unit::Samples,
    kind: match GUARD_LEN_PARAM.kind {
        ParamKind::I64 { min, max, .. } => ParamKind::I64 {
            min,
            max,
            default: Some(0),
        },
        other => other,
    },
    typical: "0; guard_len / 16 for less power beside the channel",
    mutability: Mutability::Build,
    description: "Length of the raised-cosine edges of every symbol, 0 to guard_len (needs \
        guard cp): neighbouring symbols overlap by it. 0: the plain cyclic prefix.",
};

/// Description of the `from_lanes` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "from_lanes",
    summary: "Writes the steps of a lane stream as a stream of symbols with their guard intervals.",
    details: "Reads a lane stream of width fft_size, one symbol per step (the output of ifft), and \
        writes each as guard_len + fft_size complex samples: the guard interval, a copy of the last \
        guard_len samples of the symbol (cp) or silence (zp), then the fft_size samples of the \
        step. It is the transmit side of to_lanes, which cuts the symbols out again with the same \
        fft_size, guard, guard_len and frame. frame describes a transmission frame as a list of \
        segments, each kept (one symbol) or dropped (silence: a null symbol, a pause), and \
        repeats; a dropped segment is written in front of the symbol behind it, once the step of \
        that symbol is there. The tags of the steps are not read: the first step after the start \
        or a reset is the first symbol of a frame. window_len smooths the step from symbol to \
        symbol, which lowers the power beside the channel: every symbol is continued by its first \
        window_len samples behind its end, its first window_len samples (in the guard interval) \
        rise and that continuation falls as a raised cosine, and the falling edge is added to the \
        samples that follow the symbol. A receiver whose window leaves out the first window_len \
        samples of the guard interval sees no difference. The output rate is the step rate times \
        the length of a frame divided by its symbols; delay 0.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::Lanes {
            elem: LaneElem::C32,
            width_param: "",
        }],
        description: "The samples of one symbol per step without the guard interval, a lane stream \
            of width fft_size.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::C32],
        description: "Complex samples at the sample rate of the transmission.",
    }],
    params: &[
        FFT_SIZE_PARAM,
        GUARD_PARAM,
        GUARD_LEN_PARAM,
        SEGMENTS_PARAM,
        WINDOW_LEN_PARAM,
    ],
    required: &["fft_size"],
};

/// Configuration of [`FromLanesBlock`]. The frame is borrowed; the block copies it into its
/// storage.
///
/// ```
/// use sdrk_blocks::{FrameSegment, FromLanesConfig};
/// // A null symbol, then two symbols of 16 + 64 samples.
/// let symbol = FrameSegment { len: 80, keep: true };
/// let frame = [FrameSegment { len: 100, keep: false }, symbol, symbol];
/// let cfg = FromLanesConfig { fft_size: 64, guard_len: 16, frame: &frame, ..FromLanesConfig::default() };
/// assert!(cfg.validate().is_ok());
/// // The edges lie in the guard interval.
/// assert!(FromLanesConfig { window_len: 17, ..cfg }.validate().is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FromLanesConfig<'a> {
    /// Length of the useful part, a power of two from 16 to 65 536 (0: not given).
    pub fft_size: usize,
    /// The guard interval.
    pub guard: Guard,
    /// Length of the guard interval, 0 to `fft_size`.
    pub guard_len: usize,
    /// The frame that repeats; empty: symbol follows symbol.
    pub frame: &'a [FrameSegment],
    /// Length of the raised-cosine edges, 0 to `guard_len`.
    pub window_len: usize,
}

impl<'a> FromLanesConfig<'a> {
    /// The receive side with the same symbols and the same frame.
    fn receiver(&self) -> ToLanesConfig<'a> {
        ToLanesConfig {
            fft_size: self.fft_size,
            guard: self.guard,
            guard_len: self.guard_len,
            frame: self.frame,
            ..ToLanesConfig::default()
        }
    }

    /// Samples of one symbol, `guard_len + fft_size`.
    pub const fn symbol_len(&self) -> usize {
        self.guard_len.saturating_add(self.fft_size)
    }

    /// The steps of a frame; `None` without a frame pattern.
    pub fn steps_per_frame(&self) -> Option<usize> {
        self.receiver().steps_per_frame()
    }

    /// Checks the sizes, the frame and the edges.
    ///
    /// # Errors
    /// For `fft_size`, `guard`, `guard_len` and `frame` as [`ToLanesConfig::validate`];
    /// `OutOfRange` for a `window_len` above `guard_len`, `InvalidParameter` for one beside
    /// `guard` `zp`.
    pub fn validate(&self) -> Result<()> {
        self.receiver().validate()?;
        check_count("window_len", self.window_len, 0, self.guard_len)?;
        if self.window_len > 0 && self.guard != Guard::Cp {
            return Err(Error::InvalidParameter {
                name: "window_len",
                reason: "the edges of a symbol are parts of its cyclic extension: guard cp",
            });
        }
        Ok(())
    }

    /// Sets a parameter by its description name; checks kind and range. `frame` is a
    /// structured parameter (`WrongParamType`): assign the field.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "fft_size" => self.fft_size = value.as_usize()?,
            "guard" => self.guard = Guard::from_index(value.as_choice()?),
            "guard_len" => self.guard_len = value.as_usize()?,
            "window_len" => self.window_len = value.as_usize()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter by its description name.
    ///
    /// # Errors
    /// `UnknownParameter`; `WrongParamType` for `frame`, which has no [`ParamValue`].
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "fft_size" => Ok(count_value(self.fft_size)),
            "guard" => Ok(ParamValue::Choice(self.guard.index())),
            "guard_len" => Ok(count_value(self.guard_len)),
            "frame" => Err(Error::WrongParamType),
            "window_len" => Ok(count_value(self.window_len)),
            _ => unknown(),
        }
    }
}

/// Writes every step of a `C32` lane stream of width `fft_size` as one symbol with its guard
/// interval, the dropped segments of the frame in front of the symbol behind them.
///
/// A step stays in the input until the last sample of its symbol is written, so the block runs with
/// any output and holds no symbol. With `window_len` `W` the taper is `w[i] = (1 - cos(pi (2 i + 1)
/// / (2 W))) / 2`, computed in `f64` and rounded once to `f32`: the first `W` samples of a symbol
/// are multiplied by `w` (the kernel `window`), the first `W` samples of its useful part once more
/// by the reverse of `w`, and these are added (the kernel `add`) to the `W` samples behind the
/// symbol. The falling edge of the last symbol waits in the block for the next step. Storage: four
/// bytes per segment, and 16 bytes per sample of `window_len`.
///
/// ```
/// use sdrk_blocks::{
///     AlignedBytes, ArenaStorage, Block, FrameSegment, FromLanesBlock, FromLanesConfig, LanesRef,
/// };
/// use sdrk_kernels::C32;
/// // A null symbol of 10 samples, then one symbol of 4 + 16 samples.
/// let frame = [FrameSegment { len: 10, keep: false }, FrameSegment { len: 20, keep: true }];
/// let cfg = FromLanesConfig { fft_size: 16, guard_len: 4, frame: &frame, ..FromLanesConfig::default() };
/// let mut mem = AlignedBytes([0u8; 16]);
/// let mut block = FromLanesBlock::new(&cfg, &mut ArenaStorage::new(&mut mem.0))?;
/// let step: Vec<C32> = (1..=16).map(|n| C32::new(n as f32, 0.0)).collect();
/// let mut out = [C32::default(); 30];
/// let p = block.process(LanesRef::new(&step, &[0x8000_0000], 16)?, &mut out)?;
/// assert_eq!((p.consumed, p.produced), (1, 30));
/// assert_eq!(out[8..16].iter().map(|v| v.re).collect::<Vec<_>>(), [0., 0., 13., 14., 15., 16., 1., 2.]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct FromLanesBlock<S: Storage> {
    fft_size: usize,
    guard: Guard,
    guard_len: usize,
    window_len: usize,
    pattern: Pattern<S>,
    /// The rising edge, then the falling one.
    taper: S::Buf<f32>,
    /// The falling edge of the last symbol, and the samples of it that are written.
    edge: S::Buf<C32>,
    edge_at: usize,
    /// The segment that begins next.
    next: usize,
    /// The segment in progress and the samples of it that are written.
    segment: Option<FrameSegment>,
    at: usize,
}

impl<S: Storage> core::fmt::Debug for FromLanesBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FromLanesBlock")
            .field("fft_size", &self.fft_size)
            .field("guard", &self.guard)
            .field("guard_len", &self.guard_len)
            .field("window_len", &self.window_len)
            .field("segment", &self.segment)
            .field("at", &self.at)
            .finish_non_exhaustive()
    }
}

/// Writes the falling edge of a symbol plus the rising one of the next, at most [`PIECE`] samples.
fn overlap(falling: &[C32], x: &[C32], taper: &[f32], out: &mut [C32]) -> Result<()> {
    let n = falling.len();
    let mut rising = [C32::default(); PIECE];
    let rising = head_mut(&mut rising, n)?;
    Sdrk.window(head(x, n)?, rising, head(taper, n)?)?;
    Ok(Sdrk.add(falling, rising, out)?)
}

impl<S: Storage> FromLanesBlock<S> {
    /// Creates the block; `config.frame` is copied.
    ///
    /// # Errors
    /// See [`FromLanesConfig::validate`]; `Storage` if the storage is too small.
    pub fn new(config: &FromLanesConfig<'_>, storage: &mut S) -> Result<Self> {
        config.validate()?;
        let w = config.window_len;
        let pattern = Pattern::new(&config.receiver(), storage)?;
        let mut taper = storage.alloc::<f32>(2 * w)?;
        for (i, t) in taper.as_mut().iter_mut().enumerate() {
            // The falling edge is the rising one in reverse order.
            let i = if i < w { i } else { 2 * w - 1 - i };
            let phase = core::f64::consts::PI * (2 * i + 1) as f64 / (2 * w) as f64;
            *t = ((1.0 - libm::cos(phase)) / 2.0) as f32;
        }
        Ok(Self {
            fft_size: config.fft_size,
            guard: config.guard,
            guard_len: config.guard_len,
            window_len: w,
            pattern,
            taper,
            edge: storage.alloc::<C32>(w)?,
            edge_at: w,
            next: 0,
            segment: None,
            at: 0,
        })
    }

    /// Bytes of storage that [`FromLanesBlock::new`] takes from an arena.
    ///
    /// # Errors
    /// See [`FromLanesConfig::validate`].
    pub fn storage_bytes(config: &FromLanesConfig<'_>) -> Result<usize> {
        config.validate()?;
        let mut plan = Plan::default();
        plan.add::<u32>(config.frame.len())?;
        plan.add::<f32>(2 * config.window_len)?;
        plan.add::<C32>(config.window_len)?;
        Ok(plan.bytes())
    }

    /// The rate of the samples: `rate_in` times the length of a frame divided by its symbols.
    ///
    /// # Errors
    /// See [`FromLanesConfig::validate`]; `Core` if the rate does not fit.
    pub fn rate_out(config: &FromLanesConfig<'_>, rate_in: Rate) -> Result<Rate> {
        config.validate()?;
        let (len, kept) = config.receiver().period();
        Ok(rate_in.scale(Ratio::new(len, kept)?)?)
    }

    /// The width of the input, `fft_size`.
    pub fn width(&self) -> usize {
        self.fft_size
    }

    /// Samples of a symbol with its guard interval.
    pub(crate) fn symbol_len(&self) -> usize {
        self.guard_len.saturating_add(self.fft_size)
    }

    /// The symbol of the output sample `n` and the place of the sample in it; for silence the start
    /// of the symbol behind it.
    pub(crate) fn symbol_at(&self, n: u64) -> Option<(u64, u64)> {
        self.pattern.symbol_at(n)
    }

    /// Writes samples of a dropped segment, silence behind what is left of a falling edge.
    fn silence(&mut self, out: &mut [C32]) -> Result<usize> {
        let edge = tail(self.edge.as_ref(), self.edge_at)?;
        if edge.is_empty() {
            out.fill(C32::default());
            return Ok(out.len());
        }
        let n = edge.len().min(out.len());
        head_mut(out, n)?.copy_from_slice(head(edge, n)?);
        self.edge_at += n;
        Ok(n)
    }

    /// Writes the next samples of the symbol of `step`, up to the end of its rising edge, of its
    /// guard interval or of the symbol, and returns their number.
    fn symbol(&mut self, step: &[C32], out: &mut [C32]) -> Result<usize> {
        let (at, guard) = (self.at, self.guard_len);
        if at < self.window_len {
            return self.rise(step, out);
        }
        let from = if at >= guard {
            tail(step, at - guard)?
        } else if self.guard == Guard::Zp {
            let n = (guard - at).min(out.len());
            head_mut(out, n)?.fill(C32::default());
            return Ok(n);
        } else {
            tail(step, self.fft_size - guard + at)?
        };
        let n = from.len().min(out.len());
        head_mut(out, n)?.copy_from_slice(head(from, n)?);
        Ok(n)
    }

    /// Writes samples of the rising edge of the symbol, over the falling edge of the one before
    /// it if that still lasts.
    fn rise(&mut self, step: &[C32], out: &mut [C32]) -> Result<usize> {
        let taper = tail(head(self.taper.as_ref(), self.window_len)?, self.at)?;
        let x = tail(step, self.fft_size - self.guard_len + self.at)?;
        let edge = tail(self.edge.as_ref(), self.edge_at)?;
        let n = taper.len().min(out.len());
        if edge.is_empty() {
            Sdrk.window(head(x, n)?, head_mut(out, n)?, head(taper, n)?)?;
            return Ok(n);
        }
        let n = n.min(edge.len()).min(PIECE);
        overlap(head(edge, n)?, x, taper, head_mut(out, n)?)?;
        self.edge_at += n;
        Ok(n)
    }

    /// Computes the falling edge behind the symbol of `step`.
    fn fall(&mut self, step: &[C32]) -> Result<()> {
        let w = self.window_len;
        if w > 0 {
            let taper = tail(self.taper.as_ref(), w)?;
            Sdrk.window(head(step, w)?, self.edge.as_mut(), taper)?;
            self.edge_at = 0;
        }
        Ok(())
    }
}

impl<S: Storage> Block for FromLanesBlock<S> {
    type In = Lanes<C32>;
    type Out = C32;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: LanesRef<'_, C32>, output: &mut [C32]) -> Result<Progress> {
        if input.width() != self.fft_size {
            return Err(Error::Core(sdrk_core::Error::LengthMismatch {
                expected: self.fft_size,
                got: input.width(),
            }));
        }
        let (mut consumed, mut produced) = (0, 0);
        while let Some(step) = input.step(consumed) {
            let out = tail_mut(output, produced)?;
            if out.is_empty() {
                break;
            }
            let segment = match self.segment {
                Some(s) => s,
                None => self.pattern.enter(&mut self.next).0,
            };
            self.segment = Some(segment);
            let len = segment.len as usize;
            let n = if segment.keep {
                self.symbol(step, out)?
            } else {
                let n = (len - self.at).min(out.len());
                self.silence(head_mut(out, n)?)?
            };
            produced += n;
            self.at += n;
            if self.at == len {
                self.segment = None;
                self.at = 0;
                if segment.keep {
                    self.fall(step)?;
                    consumed += 1;
                }
            }
        }
        Ok(Progress { consumed, produced })
    }

    fn timing(&self) -> BlockTiming {
        let (len, kept) = self.pattern.period();
        BlockTiming {
            ratio: Ratio::new(len, kept).unwrap_or(Ratio::ONE),
            kind: self.pattern.ratio_kind(),
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.edge_at = self.window_len;
        self.next = 0;
        self.segment = None;
        self.at = 0;
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        if DESCRIPTION.param(name).is_some() {
            Err(Error::ReadOnlyParameter)
        } else {
            unknown()
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        FromLanesConfig {
            fft_size: self.fft_size,
            guard: self.guard,
            guard_len: self.guard_len,
            frame: &[],
            window_len: self.window_len,
        }
        .get(name)
    }

    fn min_input(&self) -> usize {
        1
    }

    /// The first sample of the symbol of the step, that of its guard interval.
    fn map_index(&self, rel_in: u64) -> u64 {
        self.pattern.symbol_start(rel_in).unwrap_or(u64::MAX)
    }

    /// The step of the symbol, spread over the length of the symbol; the silence in front of a
    /// symbol lies at its start.
    fn input_position(&self, rel_out: u64) -> Option<Delay> {
        let (step, at) = self.symbol_at(rel_out)?;
        let len = self.symbol_len() as u64;
        Delay::new(step.checked_mul(len)?.checked_add(at)?, len).ok()
    }
}
