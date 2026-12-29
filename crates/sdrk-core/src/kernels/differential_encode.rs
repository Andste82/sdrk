//! Differential encoding: per lane of a lane stream, every output step is the output step before
//! it times the input step.

use sdrk_io::Ratio;

use crate::error::{Error, Result};
use crate::kernels::check_len;
use crate::timing::{Delay, Timing};
use crate::types::C32;

/// The largest width in lanes.
const MAX: usize = 65_536;

/// The sample of every lane of the start step without a table.
const ONE: C32 = C32::new(1.0, 0.0);

/// The bit of a step tag that marks the first step of a frame: bit 31, as in the tags of the lane
/// streams.
///
/// ```
/// use sdrk_core::kernels::differential_encode::FRAME_START;
/// // The first step of a frame, with its index 0 in the other bits.
/// assert_eq!(FRAME_START, 0x8000_0000);
/// ```
pub const FRAME_START: u32 = 1 << 31;

/// State of [`DifferentialEncode`]: the last output step of `W` lanes, in the caller's storage,
/// and the start step, which takes its place at every start of a frame.
///
/// The start step is `1 + 0j` in every lane ([`new`]) or a table of `W` samples
/// ([`with_start`]), in storage `R` that is only read. After the construction and [`reset`] the
/// last output step is the start step.
///
/// [`new`]: DifferentialEncodeState::new
/// [`with_start`]: DifferentialEncodeState::with_start
/// [`reset`]: DifferentialEncodeState::reset
///
/// ```
/// use sdrk_core::{kernels::differential_encode::DifferentialEncodeState, C32};
/// let (one, j) = (C32::new(1.0, 0.0), C32::new(0.0, 1.0));
/// let ones = DifferentialEncodeState::new(4, [C32::default(); 4])?;
/// assert_eq!(ones.last(), [one; 4]);
/// // A reference symbol as the start of every frame.
/// let mut state = DifferentialEncodeState::with_start(2, [j, one], [C32::default(); 2])?;
/// assert_eq!(state.last(), [j, one]);
/// state.load(&[one, one])?;
/// assert_eq!(state.last(), [one, one]);
/// state.reset();
/// assert_eq!(state.last(), [j, one]);
/// assert!(DifferentialEncodeState::new(0, [C32::default(); 0]).is_err());
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct DifferentialEncodeState<S: AsRef<[C32]> + AsMut<[C32]>, R: AsRef<[C32]> = S> {
    /// The last output step, `width` samples.
    last: S,
    /// The start step, `width` samples; `None` for `1 + 0j` in every lane.
    start: Option<R>,
    width: usize,
}

impl<S: AsRef<[C32]> + AsMut<[C32]>> DifferentialEncodeState<S> {
    /// Creates a state whose start step is `1 + 0j` in every lane.
    ///
    /// `width` (1 to 65 536) is the number of lanes `W`; anything else gives `InvalidParameter`.
    /// `storage` holds exactly `width` samples (`LengthMismatch`).
    pub fn new(width: usize, storage: S) -> Result<Self> {
        Self::build(width, None, storage)
    }
}

impl<S: AsRef<[C32]> + AsMut<[C32]>, R: AsRef<[C32]>> DifferentialEncodeState<S, R> {
    /// Creates a state whose start step is `start`, one sample per lane.
    ///
    /// As [`new`](DifferentialEncodeState::new); `start` holds exactly `width` samples too
    /// (`LengthMismatch`).
    pub fn with_start(width: usize, start: R, storage: S) -> Result<Self> {
        Self::build(width, Some(start), storage)
    }

    fn build(width: usize, start: Option<R>, storage: S) -> Result<Self> {
        if !(1..=MAX).contains(&width) {
            return Err(Error::InvalidParameter(
                "differential width must be between 1 and 65536",
            ));
        }
        check_len(width, storage.as_ref().len())?;
        if let Some(start) = &start {
            check_len(width, start.as_ref().len())?;
        }
        let mut state = Self {
            last: storage,
            start,
            width,
        };
        state.reset();
        Ok(state)
    }

    /// Starts a frame: the start step takes the place of the last output step.
    pub fn reset(&mut self) {
        restart(self.last.as_mut(), self.start.as_ref().map(R::as_ref));
    }

    /// The width `W` of a step in lanes.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The last output step, which the next input step multiplies: the start step at the start of
    /// a frame.
    pub fn last(&self) -> &[C32] {
        self.last.as_ref()
    }

    /// The table of the start step; `None` where every lane starts at `1 + 0j`.
    pub fn start(&self) -> Option<&[C32]> {
        self.start.as_ref().map(R::as_ref)
    }

    /// Takes one step of `W` samples as the last output step, as if the kernel had written it.
    /// Another length gives `LengthMismatch`, and nothing is written.
    pub fn load(&mut self, step: &[C32]) -> Result<()> {
        check_len(self.width, step.len())?;
        self.last.as_mut().copy_from_slice(step);
        Ok(())
    }

    /// The steps of a call after the checks of [`DifferentialEncode::differential_encode`], public
    /// for kernel implementations in backend crates.
    pub fn check_call(&self, tags: &[u32], input: usize, output: usize) -> Result<usize> {
        check_len(input, output)?;
        // One step per call is the usual call: no division for it.
        let steps = if input == self.width {
            1
        } else if input.is_multiple_of(self.width) {
            input / self.width
        } else {
            return Err(Error::LengthMismatch {
                expected: input.next_multiple_of(self.width),
                got: input,
            });
        };
        if !tags.is_empty() {
            check_len(steps, tags.len())?;
        }
        Ok(steps)
    }

    /// The loop of [`DifferentialEncode::differential_encode`] around its arithmetic, public for
    /// kernel implementations in backend crates: checks the lengths, puts the start step at the
    /// starts of the frames and forms the products of every input step `x` and the output step
    /// `p` before it, whole steps in order (K-differential_encode-3).
    ///
    /// `product(x, p, output)` forms the products of one step, all three slices of `W` samples.
    /// `replace(x, p, output)` does the same and leaves the products in `p` too: a call of one
    /// step reads the last output step from the state and writes the new one there.
    #[inline]
    pub fn encode_with(
        &mut self,
        tags: &[u32],
        input: &[C32],
        output: &mut [C32],
        mut product: impl FnMut(&[C32], &[C32], &mut [C32]),
        mut replace: impl FnMut(&[C32], &mut [C32], &mut [C32]),
    ) -> Result<()> {
        let steps = self.check_call(tags, input.len(), output.len())?;
        let last = self.last.as_mut();
        let start = self.start.as_ref().map(R::as_ref);
        if steps == 1 {
            if tags.first().is_some_and(|&tag| starts_frame(tag)) {
                restart(last, start);
            }
            replace(input, last, output);
            return Ok(());
        }
        let mut tags = tags.iter();
        // The output step before the next one, where that is an output of this call.
        let mut before: Option<&[C32]> = None;
        for (x, out) in input
            .chunks_exact(self.width)
            .zip(output.chunks_exact_mut(self.width))
        {
            if tags.next().is_some_and(|&tag| starts_frame(tag)) {
                restart(last, start);
                before = None;
            }
            product(x, before.unwrap_or(last), out);
            before = Some(out);
        }
        if let Some(step) = before {
            last.copy_from_slice(step);
        }
        Ok(())
    }
}

/// Whether the step with this tag is the first one of a frame.
fn starts_frame(tag: u32) -> bool {
    tag & FRAME_START != 0
}

/// The start step into `last`, both of one length.
fn restart(last: &mut [C32], start: Option<&[C32]>) {
    match start {
        Some(start) => last.copy_from_slice(start),
        None => last.fill(ONE),
    }
}

impl<S: AsRef<[C32]> + AsMut<[C32]>, R: AsRef<[C32]>> Timing for DifferentialEncodeState<S, R> {
    fn ratio(&self) -> Ratio {
        Ratio::ONE
    }

    /// 0: output step `n` carries input step `n`.
    fn group_delay(&self) -> Delay {
        Delay::ZERO
    }
}

/// Differential encoding, the inverse of
/// [`DifferentialDetect`](crate::kernels::differential::DifferentialDetect) with a lag of 1 on
/// inputs of magnitude 1.
pub trait DifferentialEncode<T> {
    /// `output[n][l] = output[n - 1][l] · input[n][l]` for every step `n` and lane `l`, the output
    /// step before the first one from the state.
    ///
    /// `tags` holds the tag of every step or is empty. A step whose tag has the bit
    /// [`FRAME_START`] starts a frame: the start step of the state takes the place of the output
    /// step before it. The other bits mean nothing here, so the tags of a lane stream go in as they
    /// are; without tags no step of the call starts a frame.
    ///
    /// In `f32`, the four products first, with `p = output[n - 1][l]` and `x = input[n][l]`:
    /// `re = p.re x.re - p.im x.im`, `im = p.re x.im + p.im x.re`, without fused operations, so
    /// every implementation gives the same bits; a NaN is NaN, its sign and payload are not part
    /// of the contract. The magnitude is not renormalised: it drifts with the rounding until the
    /// next start of a frame.
    ///
    /// The lengths of the input and the output must be equal and a multiple of `W`, the number of
    /// tags that of the steps or 0, otherwise `LengthMismatch`, and neither the output nor the
    /// state is written.
    fn differential_encode<S: AsRef<[C32]> + AsMut<[C32]>, R: AsRef<[C32]>>(
        &self,
        state: &mut DifferentialEncodeState<S, R>,
        tags: &[u32],
        input: &[T],
        output: &mut [T],
    ) -> Result<()>;
}
