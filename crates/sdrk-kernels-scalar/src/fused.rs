//! Scalar implementation of the fused kernels: the chaining functions with `self`.

use crate::Scalar;
use sdrk_core::Result;
use sdrk_core::fused::{ddc_chained, duc_chained, fm_demod_chained};
use sdrk_core::kernels::decim::FirDecimState;
use sdrk_core::kernels::demod::{DeemphasisState, QuadDemodState};
use sdrk_core::kernels::fused::{Ddc, Duc, FmDemod};
use sdrk_core::kernels::interp::FirInterpState;
use sdrk_core::kernels::mix::Nco;
use sdrk_core::timing::Progress;
use sdrk_core::{C32, CQ15, ComplexSample};

macro_rules! fused_impl {
    ($t:ty) => {
        impl Ddc<$t> for Scalar {
            fn ddc<Taps, Hist>(
                &self,
                nco: &mut Nco,
                fir: &mut FirDecimState<$t, Taps, Hist>,
                input: &[$t],
                output: &mut [$t],
                scratch: &mut [$t],
            ) -> Result<Progress>
            where
                Taps: AsRef<[<$t as ComplexSample>::Real]>,
                Hist: AsRef<[$t]> + AsMut<[$t]>,
            {
                ddc_chained(self, nco, fir, input, output, scratch)
            }
        }

        impl Duc<$t> for Scalar {
            fn duc<Taps, Hist, Work>(
                &self,
                fir: &mut FirInterpState<$t, Taps, Hist, Work>,
                nco: &mut Nco,
                input: &[$t],
                output: &mut [$t],
                scratch: &mut [$t],
            ) -> Result<Progress>
            where
                Taps: AsRef<[<$t as ComplexSample>::Real]>,
                Hist: AsRef<[$t]> + AsMut<[$t]>,
                Work: AsRef<[<$t as ComplexSample>::Real]> + AsMut<[<$t as ComplexSample>::Real]>,
            {
                duc_chained(self, fir, nco, input, output, scratch)
            }
        }

        impl FmDemod<$t> for Scalar {
            fn fm_demod(
                &self,
                quad: &mut QuadDemodState<$t>,
                deemph: &mut DeemphasisState<<$t as ComplexSample>::Real>,
                input: &[$t],
                output_audio: &mut [<$t as ComplexSample>::Real],
                scratch_real: &mut [<$t as ComplexSample>::Real],
                gain: <$t as ComplexSample>::Real,
            ) -> Result<()> {
                fm_demod_chained(self, quad, deemph, input, output_audio, scratch_real, gain)
            }
        }
    };
}

fused_impl!(C32);
fused_impl!(CQ15);
