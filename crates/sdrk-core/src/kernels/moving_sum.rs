//! The sliding sum or mean over the last `L` samples, with a drift bounded by a fixed schedule of
//! sums formed anew.

use sdrk_io::Ratio;

use crate::error::{Error, Result};
use crate::kernels::check_len;
use crate::timing::{Delay, Progress, Timing};
use crate::types::Sample;

/// The largest window and the largest decimation in samples.
const MAX: usize = 65_536;

/// What [`MovingSum`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MovingSumOutput {
    /// The sum of the window.
    #[default]
    Sum,
    /// The sum divided by the length of the window, one `f32` division per component.
    Mean,
}

/// State of [`MovingSum`]: the last `L` inputs, the position in the segment of `L` sums, the last
/// sum and the inputs to skip before the next output.
///
/// The inputs lie in the caller's storage as a ring in which the input at position `t` of its
/// segment is value `t`; [`history`] gives them in order. After `new` and `reset` they are zero.
///
/// [`history`]: MovingSumState::history
///
/// ```
/// use sdrk_core::kernels::moving_sum::{MovingSumOutput, MovingSumState};
/// // The mean over 4 samples, one output for every 2 inputs.
/// let state = MovingSumState::new(4, MovingSumOutput::Mean, 2, [0.0f32; 4])?;
/// assert_eq!((state.length(), state.decimation()), (4, 2));
/// // The inputs 1, 3, 5 give the outputs: with room for two, the input 5 is not consumed.
/// assert_eq!(state.max_input_for_output(2), 5);
/// assert!(MovingSumState::new(0, MovingSumOutput::Sum, 1, [0.0f32; 0]).is_err());
/// assert!(MovingSumState::new(4, MovingSumOutput::Sum, 1, [0.0f32; 3]).is_err());
/// # Ok::<(), sdrk_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct MovingSumState<T: Sample, S: AsRef<[T]> + AsMut<[T]>> {
    /// The ring of `L` samples, indexed by the position in the segment.
    hist: S,
    /// The position of the next input in its segment, below `L`.
    position: usize,
    sum: T,
    output: MovingSumOutput,
    decimation: usize,
    countdown: usize,
}

/// Borrowed parts of a [`MovingSumState`] for kernel implementations in backend crates.
pub struct MovingSumParts<'a, T: Sample> {
    /// The last `L` inputs: value `t` is the last input at position `t` of a segment, so
    /// `hist[position]` leaves the window with the next input.
    pub hist: &'a mut [T],
    /// The position of the next input in its segment, below `L`; at 0 its sum is formed anew.
    pub position: &'a mut usize,
    /// The sum after the last input.
    pub sum: &'a mut T,
    /// What the kernel writes.
    pub output: MovingSumOutput,
    /// The decimation `d`.
    pub decimation: usize,
    /// Inputs still to skip before the one that gives the next output, below `d`.
    pub countdown: &'a mut usize,
}

impl<T: Sample, S: AsRef<[T]> + AsMut<[T]>> MovingSumState<T, S> {
    /// Creates a state with a history of zeros.
    ///
    /// `length` (1 to 65 536) is the window `L` in samples, `decimation` (1 to 65 536) the inputs
    /// `d` per output; anything else gives `InvalidParameter`. `storage` holds exactly `length`
    /// samples (`LengthMismatch`).
    pub fn new(
        length: usize,
        output: MovingSumOutput,
        decimation: usize,
        mut storage: S,
    ) -> Result<Self> {
        if !(1..=MAX).contains(&length) {
            return Err(Error::InvalidParameter(
                "moving sum length must be between 1 and 65536",
            ));
        }
        if !(1..=MAX).contains(&decimation) {
            return Err(Error::InvalidParameter(
                "moving sum decimation must be between 1 and 65536",
            ));
        }
        check_len(length, storage.as_ref().len())?;
        storage.as_mut().fill(T::ZERO);
        Ok(Self {
            hist: storage,
            position: 0,
            sum: T::ZERO,
            output,
            decimation,
            countdown: decimation - 1,
        })
    }

    /// Clears the history and restarts the segments and the decimation (the parameters are kept).
    pub fn reset(&mut self) {
        self.hist.as_mut().fill(T::ZERO);
        self.position = 0;
        self.sum = T::ZERO;
        self.countdown = self.decimation - 1;
    }

    /// The length `L` of the window and of a segment.
    pub fn length(&self) -> usize {
        self.hist.as_ref().len()
    }

    /// What the kernel writes.
    pub fn output(&self) -> MovingSumOutput {
        self.output
    }

    /// The decimation `d`.
    pub fn decimation(&self) -> usize {
        self.decimation
    }

    /// The position of the next input in its segment, below `L`; at 0 its sum is formed anew.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The sum after the last input, not divided by `L` (0 before the first input).
    pub fn sum(&self) -> T {
        self.sum
    }

    /// Number of input samples that are skipped before the one that gives the next output.
    pub fn countdown(&self) -> usize {
        self.countdown
    }

    /// The last `L` inputs, oldest first, in two parts: the first part, then the second, which
    /// may be empty.
    pub fn history(&self) -> (&[T], &[T]) {
        let hist = self.hist.as_ref();
        let (newer, older) = hist.split_at_checked(self.position).unwrap_or((&[], hist));
        (older, newer)
    }

    /// The largest number of input samples that [`MovingSum::moving_sum`] consumes while it
    /// produces at most `output_len` outputs, counted from the current state:
    /// `countdown + output_len * d` (saturating).
    pub fn max_input_for_output(&self, output_len: usize) -> usize {
        self.countdown
            .saturating_add(output_len.saturating_mul(self.decimation))
    }

    /// What a call with `input_len` inputs and room for `output_len` outputs consumes and produces,
    /// counted from the current state.
    ///
    /// ```
    /// use sdrk_core::kernels::moving_sum::{MovingSumOutput, MovingSumState};
    /// let state = MovingSumState::new(8, MovingSumOutput::Sum, 5, [0.0f32; 8])?;
    /// let p = state.progress(17, 10);
    /// assert_eq!((p.consumed, p.produced), (17, 3));
    /// let p = state.progress(17, 1);
    /// assert_eq!((p.consumed, p.produced), (9, 1));
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn progress(&self, input_len: usize, output_len: usize) -> Progress {
        let consumed = input_len.min(self.max_input_for_output(output_len));
        Progress {
            consumed,
            produced: consumed
                .saturating_sub(self.countdown)
                .div_ceil(self.decimation),
        }
    }

    /// The borrowed parts of the state, for kernel implementations in backend crates.
    pub fn parts_mut(&mut self) -> MovingSumParts<'_, T> {
        MovingSumParts {
            hist: self.hist.as_mut(),
            position: &mut self.position,
            sum: &mut self.sum,
            output: self.output,
            decimation: self.decimation,
            countdown: &mut self.countdown,
        }
    }
}

impl<T: Sample, S: AsRef<[T]> + AsMut<[T]>> Timing for MovingSumState<T, S> {
    /// `1 / d`.
    fn ratio(&self) -> Ratio {
        Ratio::new(1, self.decimation as u64).unwrap_or(Ratio::ONE)
    }

    /// `(L - 1) / 2` input samples, the delay of a filter of `L` equal taps.
    fn group_delay(&self) -> Delay {
        Delay::new((self.length() as u64).saturating_sub(1), 2).unwrap_or(Delay::ZERO)
    }
}

/// The sliding sum.
pub trait MovingSum<T: Sample> {
    /// `s[n] = x[n] + x[n - 1] + ... + x[n - L + 1]` in `f32`, the inputs before the first one 0,
    /// written for every `n` with `n mod d = d - 1`, as the sum or the mean.
    ///
    /// The order of the additions is fixed by the index `n` since `new` or `reset`, not by the
    /// calls. For `n` a multiple of `L` the sum is formed anew: term `i`, the sample `x[n - i]`,
    /// is added for `i` ascending to partial sum `i mod 8`, each from `+0.0`, and the eight partial
    /// sums are added in the tree of [`dot_complex_tree`](crate::num::dot_complex_tree). For every
    /// other `n` it is `(s[n - 1] + x[n]) - x[n - L]`. So the rounding errors, and a NaN or an
    /// infinity that has left the window, last until the next multiple of `L` at most. Complex
    /// samples do this per component. Every implementation gives the same bits; a NaN is NaN, its
    /// sign and payload are not part of the contract.
    ///
    /// The kernel consumes input as far as the output space allows: an input that would give an
    /// output is not consumed when `output` is full. The caller submits the rest again.
    fn moving_sum<S: AsRef<[T]> + AsMut<[T]>>(
        &self,
        state: &mut MovingSumState<T, S>,
        input: &[T],
        output: &mut [T],
    ) -> Result<Progress>;
}
