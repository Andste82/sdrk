//! Interpolating FIR kernels (transmit side): zero stuffing by `L` followed by a low-pass.

use sdrk_io::Ratio;

use crate::error::Result;
use crate::kernels::decim::{ResampleRealState, ResampleState};
use crate::timing::{Delay, Progress, Timing};
use crate::types::{ComplexSample, RealSample};

macro_rules! interp_state_api {
    () => {
        /// Clears the history and restarts the output counter (taps and factor are kept).
        pub fn reset(&mut self) {
            self.inner.reset();
        }

        /// The interpolation factor `L`.
        pub fn factor(&self) -> usize {
            self.inner.up()
        }

        /// The history of the last `ceil(N / L)` input samples, oldest first.
        pub fn history(&self) -> &[T] {
            self.inner.history()
        }

        /// Output phase of the underlying polyphase structure; it is `0` between whole
        /// input samples and negative while outputs of the last input sample are pending.
        pub fn phase(&self) -> i64 {
            self.inner.phase()
        }
    };
}

/// State of the interpolating FIR for complex signals: real taps designed at the *output*
/// rate (the interpolation gain `L` is included by the caller), the factor `L >= 1` and a
/// history of `ceil(N / L)` input samples, and the work storage of [`work_len`](crate::kernels::decim::work_len) (empty for
/// `C32`).
///
/// The output is `scipy.signal.upfirdn(h, x, up=L, down=1)` restricted to the outputs that
/// depend on received input: every input sample yields exactly `L` outputs. It is the
/// [`Resample`](crate::kernels::decim::Resample) kernel with `up = L` and `down = 1`.
#[derive(Debug, Clone)]
pub struct FirInterpState<
    T: ComplexSample,
    Taps: AsRef<[T::Real]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T::Real]> + AsMut<[T::Real]>,
> {
    inner: ResampleState<T, Taps, Hist, Work>,
}

impl<
    T: ComplexSample,
    Taps: AsRef<[T::Real]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T::Real]> + AsMut<[T::Real]>,
> FirInterpState<T, Taps, Hist, Work>
{
    /// Creates a state: `taps.len() >= 1`, `factor >= 1`,
    /// `history.len() == ceil(taps.len() / factor)` and
    /// `work.len() == work_len::<T>(taps.len(), factor)` ([`work_len`](crate::kernels::decim::work_len)). The history and the
    /// work are zeroed.
    pub fn new(taps: Taps, history: Hist, work: Work, factor: usize) -> Result<Self> {
        Ok(Self {
            inner: ResampleState::new(taps, history, work, factor, 1)?,
        })
    }

    /// The filter taps.
    pub fn taps(&self) -> &[T::Real] {
        self.inner.taps()
    }

    interp_state_api!();

    /// The underlying resampler state (`down = 1`), for kernel implementations in backend crates.
    pub fn inner_mut(&mut self) -> &mut ResampleState<T, Taps, Hist, Work> {
        &mut self.inner
    }
}

impl<
    T: ComplexSample,
    Taps: AsRef<[T::Real]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T::Real]> + AsMut<[T::Real]>,
> Timing for FirInterpState<T, Taps, Hist, Work>
{
    /// `L / 1`.
    fn ratio(&self) -> Ratio {
        self.inner.ratio()
    }

    /// `(N - 1) / (2 L)` input samples for `N` taps, built as `Delay::new(N - 1, 2 * L)`.
    fn group_delay(&self) -> Delay {
        self.inner.group_delay()
    }
}

/// The longest branch (`ceil(N / L)` taps) of the short-branch form of `fir_interpolate` `C32`.
pub const SHORT_MAX_BRANCH: usize = 16;
/// The smallest factor `L` of the short-branch form of `fir_interpolate` `C32`.
pub const SHORT_MIN_FACTOR: usize = 4;

/// Whether `fir_interpolate` `C32` with `n_taps` taps and the factor `factor` runs its
/// short-branch form (K-fir_interpolate-1): `factor >= SHORT_MIN_FACTOR` and at most
/// `SHORT_MAX_BRANCH` taps per branch, the pulse shapers of `psk_mod` and `qam_mod` (81 taps at 8
/// samples per symbol: 11 per branch). The form computes the `L` outputs of every input sample
/// together, so that a tap row `taps[k L .. k L + L]` (contiguous) multiplies one sample for
/// all of them; the polyphase engine computes one branch at a time, whose setup and horizontal
/// sums dominate such short branches. The output is the same definition in both forms.
#[inline]
pub fn short_branches(n_taps: usize, factor: usize) -> bool {
    factor >= SHORT_MIN_FACTOR && n_taps.div_ceil(factor) <= SHORT_MAX_BRANCH
}

/// Interpolating FIR for complex signals with real taps.
///
/// Like [`Resample`](crate::kernels::decim::Resample) it consumes an input sample only
/// while the output has room for its `L` outputs; the caller resubmits unconsumed input.
pub trait FirInterpolate<T: ComplexSample> {
    /// Interpolates by `L`, see [`FirInterpState`] for the definition. Returns the consumed
    /// and produced counts.
    fn fir_interpolate<Taps, Hist, Work>(
        &self,
        state: &mut FirInterpState<T, Taps, Hist, Work>,
        input: &[T],
        output: &mut [T],
    ) -> Result<Progress>
    where
        Taps: AsRef<[T::Real]>,
        Hist: AsRef<[T]> + AsMut<[T]>,
        Work: AsRef<[T::Real]> + AsMut<[T::Real]>;
}

/// State of the interpolating FIR for real signals (`f32` or `Q15` samples and taps).
///
/// The definition is the one of [`FirInterpState`].
#[derive(Debug, Clone)]
pub struct FirInterpRealState<
    T: RealSample,
    Taps: AsRef<[T]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T]> + AsMut<[T]>,
> {
    inner: ResampleRealState<T, Taps, Hist, Work>,
}

impl<T: RealSample, Taps: AsRef<[T]>, Hist: AsRef<[T]> + AsMut<[T]>, Work: AsRef<[T]> + AsMut<[T]>>
    FirInterpRealState<T, Taps, Hist, Work>
{
    /// Creates a state: `taps.len() >= 1`, `factor >= 1`,
    /// `history.len() == ceil(taps.len() / factor)` and
    /// `work.len() == work_len::<T>(taps.len(), factor)` ([`work_len`](crate::kernels::decim::work_len)). The history and the
    /// work are zeroed.
    pub fn new(taps: Taps, history: Hist, work: Work, factor: usize) -> Result<Self> {
        Ok(Self {
            inner: ResampleRealState::new(taps, history, work, factor, 1)?,
        })
    }

    /// The filter taps.
    pub fn taps(&self) -> &[T] {
        self.inner.taps()
    }

    interp_state_api!();

    /// The underlying resampler state (`down = 1`), for kernel implementations in backend crates.
    pub fn inner_mut(&mut self) -> &mut ResampleRealState<T, Taps, Hist, Work> {
        &mut self.inner
    }
}

impl<T: RealSample, Taps: AsRef<[T]>, Hist: AsRef<[T]> + AsMut<[T]>, Work: AsRef<[T]> + AsMut<[T]>>
    Timing for FirInterpRealState<T, Taps, Hist, Work>
{
    /// `L / 1`.
    fn ratio(&self) -> Ratio {
        self.inner.ratio()
    }

    /// `(N - 1) / (2 L)` input samples, built as `Delay::new(N - 1, 2 * L)`.
    fn group_delay(&self) -> Delay {
        self.inner.group_delay()
    }
}

/// Interpolating FIR for real signals.
pub trait FirInterpolateReal<T: RealSample> {
    /// Interpolates by `L` with the definition of [`FirInterpState`].
    fn fir_interpolate_real<Taps, Hist, Work>(
        &self,
        state: &mut FirInterpRealState<T, Taps, Hist, Work>,
        input: &[T],
        output: &mut [T],
    ) -> Result<Progress>
    where
        Taps: AsRef<[T]>,
        Hist: AsRef<[T]> + AsMut<[T]>,
        Work: AsRef<[T]> + AsMut<[T]>;
}
