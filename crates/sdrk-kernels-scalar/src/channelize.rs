//! Scalar implementation of `channelize`: [`channelize_with`] with the branch sums of
//! [`branch_sums`] (column blocks whose partial sums stay in registers over all rows, in f32
//! without FMA) and the transform of [`channel_fft`] with the scalar FFT.

use crate::Scalar;
use sdrk_core::C32;
use sdrk_core::Result;
use sdrk_core::kernels::channelize::{
    Channelize, ChannelizeState, branch_sums, channel_fft, channelize_with,
};
use sdrk_core::timing::Progress;

impl Channelize<C32> for Scalar {
    fn channelize<Taps, Hist, Tw>(
        &self,
        s: &mut ChannelizeState<C32, Taps, Hist, Tw>,
        input: &[C32],
        output: &mut [C32],
    ) -> Result<Progress>
    where
        Taps: AsRef<[f32]>,
        Hist: AsRef<[C32]> + AsMut<[C32]>,
        Tw: AsRef<[C32]>,
    {
        channelize_with(
            s,
            input,
            output,
            false,
            |taps, window, swap, plan, group, _| {
                branch_sums(taps, window, swap, group)?;
                channel_fft(&Scalar, plan, group)
            },
        )
    }
}
