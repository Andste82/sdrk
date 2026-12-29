//! Rate-changing FIR kernels: decimating FIR and rational polyphase resampler.

use core::marker::PhantomData;

use sdrk_io::Ratio;

use crate::error::{Error, Result};
use crate::timing::{Delay, Progress, Timing};
use crate::types::{ComplexSample, RealSample, Sample, SampleType};

/// Largest decimation or interpolation factor accepted by the states.
const MAX_FACTOR: usize = i32::MAX as usize;

/// State of the decimating FIR: real taps, a history of `taps.len() - 1` samples,
/// the decimation factor `M >= 1` and the number of input samples to skip before
/// the next output.
///
/// With `y_full[n] = sum h[k] x[n-k]` over the whole stream (zero history at the
/// start and after `reset`), the outputs are `y[m] = y_full[m * M]`: the first
/// input sample after a reset produces the first output.
#[derive(Debug, Clone)]
pub struct FirDecimState<T: ComplexSample, Taps: AsRef<[T::Real]>, Hist: AsRef<[T]> + AsMut<[T]>> {
    taps: Taps,
    hist: Hist,
    factor: usize,
    countdown: usize,
    _t: PhantomData<T>,
}

/// Borrowed parts of a [`FirDecimState`] for kernel implementations in backend crates.
pub struct DecimParts<'a, T: ComplexSample> {
    /// The filter taps.
    pub taps: &'a [T::Real],
    /// The history, oldest sample first.
    pub hist: &'a mut [T],
    /// The decimation factor.
    pub factor: usize,
    /// Input samples still to skip before the next output.
    pub countdown: &'a mut usize,
}

impl<T: ComplexSample, Taps: AsRef<[T::Real]>, Hist: AsRef<[T]> + AsMut<[T]>>
    FirDecimState<T, Taps, Hist>
{
    /// Creates a state: `taps.len() >= 1`, `history.len() == taps.len() - 1` and
    /// `factor >= 1`. The history is zeroed.
    pub fn new(taps: Taps, mut history: Hist, factor: usize) -> Result<Self> {
        let n = taps.as_ref().len();
        if n == 0 {
            return Err(Error::InvalidParameter("a filter needs at least one tap"));
        }
        if factor == 0 || factor > MAX_FACTOR {
            return Err(Error::InvalidParameter(
                "decimation factor must be between 1 and 2^31 - 1",
            ));
        }
        let expected = n - 1;
        let got = history.as_ref().len();
        if got != expected {
            return Err(Error::LengthMismatch { expected, got });
        }
        history.as_mut().fill(T::ZERO);
        Ok(Self {
            taps,
            hist: history,
            factor,
            countdown: 0,
            _t: PhantomData,
        })
    }

    /// Clears the history and restarts the decimation phase (the taps and the factor are kept).
    pub fn reset(&mut self) {
        self.hist.as_mut().fill(T::ZERO);
        self.countdown = 0;
    }

    /// The decimation factor `M`.
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// The filter taps.
    pub fn taps(&self) -> &[T::Real] {
        self.taps.as_ref()
    }

    /// The history, oldest sample first (`taps().len() - 1` samples).
    pub fn history(&self) -> &[T] {
        self.hist.as_ref()
    }

    /// Number of input samples that are skipped before the next output is computed.
    pub fn countdown(&self) -> usize {
        self.countdown
    }

    /// The largest number of input samples that [`FirDecimate::fir_decimate`] consumes while
    /// producing at most `output_len` outputs, counted from the current state:
    /// `countdown + output_len * factor` (saturating). Submitting exactly this many samples
    /// (or fewer) with an output of `output_len` samples consumes all of them, which is how
    /// fused kernels keep the oscillator phase exact when the output space is limited.
    ///
    /// ```
    /// use sdrk_core::{kernels::decim::FirDecimState, C32};
    /// let state = FirDecimState::<C32, _, _>::new([1.0f32], [], 4)?;
    /// // Outputs appear at input indices 0, 4, 8: two outputs fit in 8 samples; the sample at
    /// // index 8 would produce a third one.
    /// assert_eq!(state.max_input_for_output(2), 8);
    /// assert_eq!(state.max_input_for_output(0), 0);
    /// # Ok::<(), sdrk_core::Error>(())
    /// ```
    pub fn max_input_for_output(&self, output_len: usize) -> usize {
        self.countdown
            .saturating_add(output_len.saturating_mul(self.factor))
    }

    /// The borrowed parts of the state, for kernel implementations in backend crates.
    pub fn parts_mut(&mut self) -> DecimParts<'_, T> {
        DecimParts {
            taps: self.taps.as_ref(),
            hist: self.hist.as_mut(),
            factor: self.factor,
            countdown: &mut self.countdown,
        }
    }
}

impl<T: ComplexSample, Taps: AsRef<[T::Real]>, Hist: AsRef<[T]> + AsMut<[T]>> Timing
    for FirDecimState<T, Taps, Hist>
{
    /// `1 / M`.
    fn ratio(&self) -> Ratio {
        Ratio::new(1, self.factor as u64).unwrap_or(Ratio::ONE)
    }

    /// `(N - 1) / 2` input samples for `N` taps, built as `Delay::new(N - 1, 2)`.
    fn group_delay(&self) -> Delay {
        let n = self.taps.as_ref().len() as u64;
        Delay::new(n.saturating_sub(1), 2).unwrap_or(Delay::ZERO)
    }
}

/// Complex FIR with real taps followed by decimation by `M`.
///
/// The kernel consumes input only as far as the output space allows: an input
/// sample that would produce an output is not consumed when `output` is full. The
/// caller resubmits the unconsumed input.
pub trait FirDecimate<T: ComplexSample> {
    /// Computes `y[m] = y_full[m * M]` (see [`FirDecimState`]) and returns how many
    /// input samples were consumed and how many outputs were produced.
    /// Accumulation: `C32` in four interleaved `f32` sums per output without FMA (tap `k` of `N`
    /// to sum `(N - 1 - k) mod 4`, each ascending in `k`, combined as `(s0 + s1) + (s2 + s3)`,
    /// K-fir_decimate-9), so `M = 1` does not equal [`Fir`](crate::kernels::filter::Fir) bit for
    /// bit; `CQ15` in `i64` with one rounding and saturation per output, as in `Fir`.
    fn fir_decimate<Taps, Hist>(
        &self,
        state: &mut FirDecimState<T, Taps, Hist>,
        input: &[T],
        output: &mut [T],
    ) -> Result<Progress>
    where
        Taps: AsRef<[T::Real]>,
        Hist: AsRef<[T]> + AsMut<[T]>;
}

/// The most `i16` lanes of prepared taps of one polyphase filter in a backend: a filter whose
/// branches, padded to whole vectors, need more runs on the scalar (`docs/kernels/resample.md`).
pub const POLYPHASE_PREPARED_MAX: usize = 768;

/// The `i16` lanes of the vectors of the backends whose layouts [`work_len`] covers: 8
/// (SSE2, SSE4.2, NEON, SIMD128, the portable level), 16 (AVX2) and 32 (AVX-512).
const POLYPHASE_LANES: [usize; 3] = [8, 16, 32];

/// The length of the work storage of a polyphase state ([`ResampleState`],
/// [`ResampleRealState`], [`FirInterpState`](crate::kernels::interp::FirInterpState),
/// [`FirInterpRealState`](crate::kernels::interp::FirInterpRealState)) for `n_taps` taps and
/// the interpolation factor `up`, in elements of the tap type; `T` is the sample type of the
/// state (`CQ15`, `Q15`, `C32` or `f32`).
///
/// The `CQ15` and `Q15` states keep there the taps as a SIMD backend prepares them (the
/// branches reversed, padded to whole vectors, each tap stored once per component and split
/// into two parts where the level needs it), so that a call does not prepare them on its
/// stack (R061). That is twice the lanes of the padded branches at the widest vector whose
/// branches fit [`POLYPHASE_PREPARED_MAX`], at most 1536 elements (3 KiB), and 0 for a filter
/// that fits at no width (it runs on the scalar). The `C32` and `f32` states need no work:
/// their length is 0. A `const fn`, so that the storage can be a `static` on a
/// microcontroller.
///
/// ```
/// use sdrk_core::kernels::decim::work_len;
/// use sdrk_core::{C32, CQ15, Q15};
/// // 81 taps at 8 samples per symbol: 1 branch of 11 taps and 7 of 10 taps, each padded to
/// // 32 lanes (AVX-512), times 2 for the split parts.
/// assert_eq!(work_len::<CQ15>(81, 8), 2 * 8 * 32);
/// assert_eq!(work_len::<Q15>(81, 8), 2 * 8 * 32);
/// assert_eq!(work_len::<C32>(81, 8), 0);
/// assert_eq!(work_len::<CQ15>(4096, 1), 0);
/// ```
#[allow(
    clippy::many_single_char_names,
    reason = "the letters of `Branches`: c components, g samples per vector, r long branches"
)]
pub const fn work_len<T: Sample>(n_taps: usize, up: usize) -> usize {
    let c = match T::TYPE {
        SampleType::CQ15 => 2,
        SampleType::Q15 => 1,
        SampleType::C32 | SampleType::F32 => return 0,
    };
    if n_taps == 0 || up == 0 {
        return 0;
    }
    let hi = n_taps.div_ceil(up);
    // Branches `0 .. r` have `hi` taps, the others `hi - 1`.
    let r = n_taps - (hi - 1) * up;
    let branches = if up < n_taps { up } else { n_taps };
    let long = if r < branches { r } else { branches };
    let [narrow, middle, wide] = POLYPHASE_LANES;
    let mut most = 0;
    let mut k = 0;
    while k < 3 {
        let width = match k {
            0 => narrow,
            1 => middle,
            _ => wide,
        };
        let g = width / c;
        let lanes = c * (long * hi.div_ceil(g) * g + (branches - long) * (hi - 1).div_ceil(g) * g);
        if lanes <= POLYPHASE_PREPARED_MAX && 2 * lanes > most {
            most = 2 * lanes;
        }
        k += 1;
    }
    most
}

/// Shared state of the rational resamplers.
#[derive(Debug, Clone)]
pub(crate) struct ResampleCore<T, P, Taps, Hist, Work> {
    taps: Taps,
    hist: Hist,
    work: Work,
    /// The layout of the prepared taps in `work`, written by the backend that prepared them;
    /// 0 while nothing is prepared.
    prepared: u32,
    up: usize,
    down: usize,
    /// `j * M - L * c` where `j` outputs were produced and `c` input samples consumed;
    /// an output is ready while it is negative, and it stays in `-L ..`.
    q: i64,
    _t: PhantomData<(T, P)>,
}

/// Borrowed parts of a resampler state for kernel implementations in backend crates.
pub struct ResampleParts<'a, P, T> {
    /// The filter taps.
    pub taps: &'a [P],
    /// The history, oldest sample first.
    pub hist: &'a mut [T],
    /// The work storage of [`work_len`] elements: the taps as the backend prepared them.
    pub work: &'a mut [P],
    /// The layout of the prepared taps in `work`, as the backend that prepared them wrote it;
    /// 0 while nothing is prepared. The taps of a state do not change, so a backend prepares
    /// them on its first call and checks this tag on every later one.
    pub prepared: &'a mut u32,
    /// The interpolation factor `L`.
    pub up: usize,
    /// The decimation factor `M`.
    pub down: usize,
    /// The phase counter `j * M - L * c`.
    pub q: &'a mut i64,
}

impl<
    T: Copy + Default,
    P: Copy + Default,
    Taps: AsRef<[P]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[P]> + AsMut<[P]>,
> ResampleCore<T, P, Taps, Hist, Work>
{
    fn new(
        taps: Taps,
        mut history: Hist,
        mut work: Work,
        work_len: fn(usize, usize) -> usize,
        up: usize,
        down: usize,
    ) -> Result<Self> {
        let n = taps.as_ref().len();
        if n == 0 {
            return Err(Error::InvalidParameter("a filter needs at least one tap"));
        }
        if up == 0 || up > MAX_FACTOR || down == 0 || down > MAX_FACTOR {
            return Err(Error::InvalidParameter(
                "up and down factors must be between 1 and 2^31 - 1",
            ));
        }
        let expected = n.div_ceil(up);
        let got = history.as_ref().len();
        if got != expected {
            return Err(Error::LengthMismatch { expected, got });
        }
        let expected = work_len(n, up);
        let got = work.as_ref().len();
        if got != expected {
            return Err(Error::LengthMismatch { expected, got });
        }
        history.as_mut().fill(T::default());
        work.as_mut().fill(P::default());
        Ok(Self {
            taps,
            hist: history,
            work,
            prepared: 0,
            up,
            down,
            q: 0,
            _t: PhantomData,
        })
    }

    fn reset(&mut self) {
        self.hist.as_mut().fill(T::default());
        self.q = 0;
    }

    fn parts_mut(&mut self) -> ResampleParts<'_, P, T> {
        ResampleParts {
            taps: self.taps.as_ref(),
            hist: self.hist.as_mut(),
            work: self.work.as_mut(),
            prepared: &mut self.prepared,
            up: self.up,
            down: self.down,
            q: &mut self.q,
        }
    }

    fn ratio(&self) -> Ratio {
        Ratio::new(self.up as u64, self.down as u64).unwrap_or(Ratio::ONE)
    }

    fn group_delay(&self) -> Delay {
        let n = self.taps.as_ref().len() as u64;
        Delay::new(n.saturating_sub(1), 2 * self.up as u64).unwrap_or(Delay::ZERO)
    }
}

macro_rules! resample_state_api {
    () => {
        /// Clears the history and restarts the output counter (taps and factors are kept).
        pub fn reset(&mut self) {
            self.core.reset();
        }

        /// The interpolation factor `L`.
        pub fn up(&self) -> usize {
            self.core.up
        }

        /// The decimation factor `M`.
        pub fn down(&self) -> usize {
            self.core.down
        }

        /// The history of the last `ceil(N / L)` input samples, oldest first.
        pub fn history(&self) -> &[T] {
            self.core.hist.as_ref()
        }

        /// Output phase `j * M - L * c` (`j` outputs produced, `c` input samples consumed); an output is
        /// ready while it is negative.
        pub fn phase(&self) -> i64 {
            self.core.q
        }
    };
}

/// State of the rational complex resampler `L / M`.
///
/// The taps `h` are designed at the upsampled rate, the interpolation gain `L` is
/// included by the caller. The output is
/// `scipy.signal.upfirdn(h, x, up=L, down=M)` restricted to the outputs that depend
/// only on received input: `y[j] = sum_k h[k] u[j M - k]` with `u[i] = x[i / L]` for
/// `i mod L == 0` and 0 otherwise. Output `j` is produced as soon as input sample
/// `floor(j M / L)` has been received. For `n` input samples after a reset the kernel
/// produces `K = floor((n L - 1) / M) + 1` outputs.
///
/// The work storage (`work_len::<T>(taps.len(), up)` elements, [`work_len`]) holds the taps
/// as the backend prepares them; it is empty for `C32`.
#[derive(Debug, Clone)]
pub struct ResampleState<
    T: ComplexSample,
    Taps: AsRef<[T::Real]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T::Real]> + AsMut<[T::Real]>,
> {
    core: ResampleCore<T, T::Real, Taps, Hist, Work>,
}

impl<
    T: ComplexSample,
    Taps: AsRef<[T::Real]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T::Real]> + AsMut<[T::Real]>,
> ResampleState<T, Taps, Hist, Work>
{
    /// Creates a state: `taps.len() >= 1`, `up >= 1`, `down >= 1`,
    /// `history.len() == ceil(taps.len() / up)` and
    /// `work.len() == work_len::<T>(taps.len(), up)`. The history and the work are zeroed.
    pub fn new(taps: Taps, history: Hist, work: Work, up: usize, down: usize) -> Result<Self> {
        Ok(Self {
            core: ResampleCore::new(taps, history, work, work_len::<T>, up, down)?,
        })
    }

    /// The filter taps.
    pub fn taps(&self) -> &[T::Real] {
        self.core.taps.as_ref()
    }

    resample_state_api!();

    /// The borrowed parts of the state, for kernel implementations in backend crates.
    pub fn parts_mut(&mut self) -> ResampleParts<'_, T::Real, T> {
        self.core.parts_mut()
    }
}

impl<
    T: ComplexSample,
    Taps: AsRef<[T::Real]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T::Real]> + AsMut<[T::Real]>,
> Timing for ResampleState<T, Taps, Hist, Work>
{
    /// `L / M`.
    fn ratio(&self) -> Ratio {
        self.core.ratio()
    }

    /// `(N - 1) / (2 L)` input samples, built as `Delay::new(N - 1, 2 * L)`.
    fn group_delay(&self) -> Delay {
        self.core.group_delay()
    }
}

/// Rational polyphase resampler for complex signals with real taps.
///
/// Like [`FirDecimate`] it consumes input only as far as the output space allows.
pub trait Resample<T: ComplexSample> {
    /// Resamples by `L / M`, see [`ResampleState`] for the definition. Returns the
    /// consumed and produced counts; the caller resubmits unconsumed input.
    fn resample<Taps, Hist, Work>(
        &self,
        state: &mut ResampleState<T, Taps, Hist, Work>,
        input: &[T],
        output: &mut [T],
    ) -> Result<Progress>
    where
        Taps: AsRef<[T::Real]>,
        Hist: AsRef<[T]> + AsMut<[T]>,
        Work: AsRef<[T::Real]> + AsMut<[T::Real]>;
}

/// State of the rational resampler for real signals (`f32` or `Q15` samples and taps).
///
/// The definition is the one of [`ResampleState`], the work storage too (`work_len::<T>`,
/// empty for `f32`).
#[derive(Debug, Clone)]
pub struct ResampleRealState<
    T: RealSample,
    Taps: AsRef<[T]>,
    Hist: AsRef<[T]> + AsMut<[T]>,
    Work: AsRef<[T]> + AsMut<[T]>,
> {
    core: ResampleCore<T, T, Taps, Hist, Work>,
}

impl<T: RealSample, Taps: AsRef<[T]>, Hist: AsRef<[T]> + AsMut<[T]>, Work: AsRef<[T]> + AsMut<[T]>>
    ResampleRealState<T, Taps, Hist, Work>
{
    /// Creates a state: `taps.len() >= 1`, `up >= 1`, `down >= 1`,
    /// `history.len() == ceil(taps.len() / up)` and
    /// `work.len() == work_len::<T>(taps.len(), up)`. The history and the work are zeroed.
    pub fn new(taps: Taps, history: Hist, work: Work, up: usize, down: usize) -> Result<Self> {
        Ok(Self {
            core: ResampleCore::new(taps, history, work, work_len::<T>, up, down)?,
        })
    }

    /// The filter taps.
    pub fn taps(&self) -> &[T] {
        self.core.taps.as_ref()
    }

    resample_state_api!();

    /// The borrowed parts of the state, for kernel implementations in backend crates.
    pub fn parts_mut(&mut self) -> ResampleParts<'_, T, T> {
        self.core.parts_mut()
    }
}

impl<T: RealSample, Taps: AsRef<[T]>, Hist: AsRef<[T]> + AsMut<[T]>, Work: AsRef<[T]> + AsMut<[T]>>
    Timing for ResampleRealState<T, Taps, Hist, Work>
{
    /// `L / M`.
    fn ratio(&self) -> Ratio {
        self.core.ratio()
    }

    /// `(N - 1) / (2 L)` input samples, built as `Delay::new(N - 1, 2 * L)`.
    fn group_delay(&self) -> Delay {
        self.core.group_delay()
    }
}

/// Rational polyphase resampler for real signals.
pub trait ResampleReal<T: RealSample> {
    /// Resamples by `L / M` with the definition of [`ResampleState`].
    fn resample_real<Taps, Hist, Work>(
        &self,
        state: &mut ResampleRealState<T, Taps, Hist, Work>,
        input: &[T],
        output: &mut [T],
    ) -> Result<Progress>
    where
        Taps: AsRef<[T]>,
        Hist: AsRef<[T]> + AsMut<[T]>,
        Work: AsRef<[T]> + AsMut<[T]>;
}
