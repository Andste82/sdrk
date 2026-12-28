//! Differential detection: every sample times the conjugate of the sample `D` before it, on a
//! stream or per lane across the steps of a lane stream.

use sdrk_io::Ratio;

use crate::error::{Error, Result};
use crate::kernels::check_len;
use crate::timing::{Delay, Timing};
use crate::types::C32;

/// The largest lag in samples or steps and the largest width in lanes.
const MAX: usize = 65_536;

/// State of [`DifferentialDetect`]: the last `D · W` inputs, `D` the lag and `W` the width of a
/// step (`W = 1` on a stream).
///
/// The inputs lie in the caller's storage as a ring of `D` steps; [`history`] gives them in
/// order. After `new` and `reset` they are zero, so the first `D` steps of output are zero for a
/// finite input.
///
/// [`history`]: DifferentialState::history
///
/// ```
/// use sdrk_core::{kernels::differential::DifferentialState, C32};
/// // The symbols of an OFDM signal with 4 carriers, each against the symbol before it.
/// let mut state = DifferentialState::new(1, 4, [C32::default(); 4])?;
/// // The phase reference symbol: into the history, without an output.
/// state.load(&[C32::new(1.0, 0.0); 4])?;
/// assert_eq!(state.history().0, [C32::new(1.0, 0.0); 4]);
/// assert!(DifferentialState::new(0, 4, [C32::default(); 0]).is_err());
/// assert!(DifferentialState::new(2, 4, [C32::default(); 4]).is_err());
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct DifferentialState<S: AsRef<[C32]> + AsMut<[C32]>> {
    /// The ring of `lag · width` samples.
    hist: S,
    lag: usize,
    width: usize,
    /// The index of the oldest sample in the ring: a multiple of `width`, below `lag · width`.
    oldest: usize,
}

impl<S: AsRef<[C32]> + AsMut<[C32]>> DifferentialState<S> {
    /// Creates a state with a history of zeros.
    ///
    /// `lag` (1 to 65 536) is the distance `D` in steps, `width` (1 to 65 536) the samples `W` of
    /// a step: 1 on a stream, where the lag is in samples, the number of lanes on a lane stream.
    /// Anything else gives `InvalidParameter`. `storage` holds exactly `lag · width` samples
    /// (`LengthMismatch`).
    pub fn new(lag: usize, width: usize, mut storage: S) -> Result<Self> {
        if !(1..=MAX).contains(&lag) {
            return Err(Error::InvalidParameter(
                "differential lag must be between 1 and 65536",
            ));
        }
        if !(1..=MAX).contains(&width) {
            return Err(Error::InvalidParameter(
                "differential width must be between 1 and 65536",
            ));
        }
        // The product can exceed a 32-bit `usize`; no storage has the saturated length.
        check_len(lag.saturating_mul(width), storage.as_ref().len())?;
        storage.as_mut().fill(C32::default());
        Ok(Self {
            hist: storage,
            lag,
            width,
            oldest: 0,
        })
    }

    /// Clears the history (the lag and the width are kept).
    pub fn reset(&mut self) {
        self.hist.as_mut().fill(C32::default());
        self.oldest = 0;
    }

    /// The lag `D` in steps.
    pub fn lag(&self) -> usize {
        self.lag
    }

    /// The width `W` of a step in samples (1 on a stream).
    pub fn width(&self) -> usize {
        self.width
    }

    /// The last `D · W` inputs, oldest first, in two parts: the first part, then the second,
    /// which may be empty. The first part holds at least one step.
    pub fn history(&self) -> (&[C32], &[C32]) {
        let hist = self.hist.as_ref();
        let (newer, older) = hist.split_at_checked(self.oldest).unwrap_or((&[], hist));
        (older, newer)
    }

    /// Writes one step of `W` samples into the history without an output, as if it had been an
    /// input: the reference of the next steps, for example the phase reference symbol at the
    /// start of a frame. Another length gives `LengthMismatch`, and nothing is written.
    pub fn load(&mut self, step: &[C32]) -> Result<()> {
        check_len(self.width, step.len())?;
        self.push(step)
    }

    /// The loop of [`DifferentialDetect::differential_detect`] around its arithmetic, public for
    /// kernel implementations in backend crates: checks the lengths, calls
    /// `product(x, p, output)` for runs of inputs `x` and the samples `p` one lag before them (all
    /// three of equal length, the runs in order, at most three per call), then takes the input
    /// into the history.
    #[inline]
    pub fn detect_with(
        &mut self,
        input: &[C32],
        output: &mut [C32],
        mut product: impl FnMut(&[C32], &[C32], &mut [C32]),
    ) -> Result<()> {
        const RANGE: Error = Error::Internal("differential history range");
        check_len(input.len(), output.len())?;
        if !input.len().is_multiple_of(self.width) {
            return Err(Error::LengthMismatch {
                expected: input.len().next_multiple_of(self.width),
                got: input.len(),
            });
        }
        let (mut x, mut out) = (input, output);
        let (older, newer) = self.history();
        for p in [older, newer] {
            let n = p.len().min(x.len());
            let (Some((x0, x1)), Some((o0, o1)), Some(p)) = (
                x.split_at_checked(n),
                out.split_at_mut_checked(n),
                p.get(..n),
            ) else {
                return Err(RANGE);
            };
            if n > 0 {
                product(x0, p, o0);
            }
            (x, out) = (x1, o1);
        }
        if !x.is_empty() {
            product(x, input.get(..x.len()).ok_or(RANGE)?, out);
        }
        self.push(input)
    }

    /// Takes the whole steps of `input` into the ring.
    #[inline]
    fn push(&mut self, input: &[C32]) -> Result<()> {
        const RANGE: Error = Error::Internal("differential history range");
        let hist = self.hist.as_mut();
        let len = hist.len();
        if let Some(from) = input.len().checked_sub(len) {
            hist.copy_from_slice(input.get(from..).ok_or(RANGE)?);
            self.oldest = 0;
            return Ok(());
        }
        // Shorter than the ring: over the oldest samples, at most once around its end.
        let (newer, older) = hist.split_at_mut_checked(self.oldest).ok_or(RANGE)?;
        let n = older.len().min(input.len());
        let (first, second) = input.split_at_checked(n).ok_or(RANGE)?;
        older.get_mut(..n).ok_or(RANGE)?.copy_from_slice(first);
        newer
            .get_mut(..second.len())
            .ok_or(RANGE)?
            .copy_from_slice(second);
        self.oldest += input.len();
        if self.oldest >= len {
            self.oldest -= len;
        }
        Ok(())
    }
}

impl<S: AsRef<[C32]> + AsMut<[C32]>> Timing for DifferentialState<S> {
    fn ratio(&self) -> Ratio {
        Ratio::ONE
    }

    /// 0: output `n` is the decision on input `n` against its reference.
    fn group_delay(&self) -> Delay {
        Delay::ZERO
    }
}

/// Differential detection.
pub trait DifferentialDetect<T> {
    /// `output[n] = input[n] · conj(p)` with `p` the input `D` steps before, that is `D · W`
    /// samples (from the state for the first `D` steps of the call): on a stream (`W = 1`) the
    /// sample `D` before, on lanes the sample of the same lane `D` steps before.
    ///
    /// In `f32`, the four products first: `re = x.re p.re + x.im p.im`,
    /// `im = x.im p.re - x.re p.im`, without fused operations, so every implementation gives the
    /// same bits; a NaN is NaN, its sign and payload are not part of the contract.
    ///
    /// The lengths must be equal and a multiple of `W`, otherwise `LengthMismatch`, and neither
    /// the output nor the state is written.
    fn differential_detect<S: AsRef<[C32]> + AsMut<[C32]>>(
        &self,
        state: &mut DifferentialState<S>,
        input: &[T],
        output: &mut [T],
    ) -> Result<()>;
}
