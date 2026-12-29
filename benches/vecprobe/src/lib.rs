//! The generic scalar kernels of `sdrk-core`, instantiated with the storage of the measurement
//! binary (`Vec`), for the vectorisation report of `cargo xtask vectorize`.
//!
//! The non-generic scalar kernels are compiled in `sdrk-core` itself; a generic one is compiled
//! only where a caller names its types. Every function here calls one scalar kernel and is
//! never inlined, so that the optimisation remarks of LLVM name the kernel (its own function,
//! or this one where LLVM inlines the kernel). The name of a function is the key of its kernel
//! in the report: the method, two underscores and the sample type. Nothing calls them.
#![allow(non_snake_case, reason = "the sample type is part of the kernel key")]
#![allow(
    clippy::missing_errors_doc,
    reason = "the errors of the kernels, passed through"
)]

use sdrk_core::kernels::auto_notch::{AutoNotch, AutoNotchState};
use sdrk_core::kernels::biquad::{Biquad, BiquadReal, BiquadRealState, BiquadState};
use sdrk_core::kernels::channelize::{Channelize, ChannelizeState};
use sdrk_core::kernels::conv::{ConvCode, Viterbi, ViterbiInfo};
use sdrk_core::kernels::decim::{
    FirDecimState, FirDecimate, Resample, ResampleReal, ResampleRealState, ResampleState,
};
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::differential_encode::{DifferentialEncode, DifferentialEncodeState};
use sdrk_core::kernels::equalize::{Equalize, EqualizeState};
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, FftScale, RealFft, RealFftPlan, Scaling};
use sdrk_core::kernels::filter::{Fir, FirState};
use sdrk_core::kernels::fused::{Ddc, Duc};
use sdrk_core::kernels::halfband::{
    HalfbandDecimate, HalfbandDecimateReal, HalfbandRealState, HalfbandState, RealToComplex,
    RealToComplexState,
};
use sdrk_core::kernels::interp::{
    FirInterpRealState, FirInterpState, FirInterpolate, FirInterpolateReal,
};
use sdrk_core::kernels::mix::Nco;
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumState};
use sdrk_core::kernels::noise_blank::{NoiseBlank, NoiseBlankState};
use sdrk_core::kernels::rds::{RdsShape, RdsShapeState};
use sdrk_core::kernels::xcorr::{XcorrFft, XcorrFftState};
use sdrk_core::{C32, CQ15, Progress, Q15, Result};
use sdrk_kernels_scalar::Scalar;

/// One probe per kernel and sample type: `$name(state, input, output)` calls
/// `Scalar.$method`.
macro_rules! probe {
    ($name:ident, $method:ident, $state:ty, $in:ty, $out:ty, $ret:ty) => {
        #[doc = concat!("`Scalar::", stringify!($method), "` (see the crate documentation).")]
        #[inline(never)]
        pub fn $name(s: &mut $state, input: &[$in], output: &mut [$out]) -> Result<$ret> {
            Scalar.$method(s, input, output)
        }
    };
}

probe!(fir__C32, fir, FirState<C32, Vec<f32>, Vec<C32>>, C32, C32, ());
probe!(fir__CQ15, fir, FirState<CQ15, Vec<Q15>, Vec<CQ15>>, CQ15, CQ15, ());
probe!(biquad__C32, biquad, BiquadState<C32, Vec<[f32; 5]>, Vec<C32>>, C32, C32, ());
probe!(biquad__CQ15, biquad, BiquadState<CQ15, Vec<[i16; 5]>, Vec<CQ15>>, CQ15, CQ15, ());
probe!(biquad_real__f32, biquad_real, BiquadRealState<f32, Vec<[f32; 5]>, Vec<f32>>, f32, f32, ());
probe!(biquad_real__Q15, biquad_real, BiquadRealState<Q15, Vec<[i16; 5]>, Vec<Q15>>, Q15, Q15, ());
probe!(fir_decimate__C32, fir_decimate, FirDecimState<C32, Vec<f32>, Vec<C32>>, C32, C32, Progress);
probe!(fir_decimate__CQ15, fir_decimate, FirDecimState<CQ15, Vec<Q15>, Vec<CQ15>>, CQ15, CQ15, Progress);
probe!(resample__C32, resample, ResampleState<C32, Vec<f32>, Vec<C32>, [f32; 0]>, C32, C32, Progress);
probe!(resample__CQ15, resample, ResampleState<CQ15, Vec<Q15>, Vec<CQ15>, Vec<Q15>>, CQ15, CQ15, Progress);
probe!(resample_real__f32, resample_real, ResampleRealState<f32, Vec<f32>, Vec<f32>, [f32; 0]>, f32, f32, Progress);
probe!(resample_real__Q15, resample_real, ResampleRealState<Q15, Vec<Q15>, Vec<Q15>, Vec<Q15>>, Q15, Q15, Progress);
probe!(fir_interpolate__C32, fir_interpolate, FirInterpState<C32, Vec<f32>, Vec<C32>, [f32; 0]>, C32, C32, Progress);
probe!(fir_interpolate__CQ15, fir_interpolate, FirInterpState<CQ15, Vec<Q15>, Vec<CQ15>, Vec<Q15>>, CQ15, CQ15, Progress);
probe!(fir_interpolate_real__f32, fir_interpolate_real, FirInterpRealState<f32, Vec<f32>, Vec<f32>, [f32; 0]>, f32, f32, Progress);
probe!(fir_interpolate_real__Q15, fir_interpolate_real, FirInterpRealState<Q15, Vec<Q15>, Vec<Q15>, Vec<Q15>>, Q15, Q15, Progress);
probe!(halfband_decimate__C32, halfband_decimate, HalfbandState<C32, Vec<f32>, Vec<C32>>, C32, C32, Progress);
probe!(halfband_decimate__CQ15, halfband_decimate, HalfbandState<CQ15, Vec<Q15>, Vec<CQ15>>, CQ15, CQ15, Progress);
probe!(halfband_decimate_real__f32, halfband_decimate_real, HalfbandRealState<f32, Vec<f32>, Vec<f32>>, f32, f32, Progress);
probe!(halfband_decimate_real__Q15, halfband_decimate_real, HalfbandRealState<Q15, Vec<Q15>, Vec<Q15>>, Q15, Q15, Progress);
probe!(real_to_complex__C32, real_to_complex, RealToComplexState<C32, Vec<f32>, Vec<C32>>, f32, C32, Progress);
probe!(real_to_complex__CQ15, real_to_complex, RealToComplexState<CQ15, Vec<Q15>, Vec<CQ15>>, Q15, CQ15, Progress);
probe!(channelize__C32, channelize, ChannelizeState<C32, Vec<f32>, Vec<C32>, Vec<C32>>, C32, C32, Progress);
probe!(
    differential_detect__C32,
    differential_detect,
    DifferentialState<Vec<C32>>,
    C32,
    C32,
    ()
);
probe!(moving_sum__f32, moving_sum, MovingSumState<f32, Vec<f32>>, f32, f32, Progress);
probe!(moving_sum__C32, moving_sum, MovingSumState<C32, Vec<C32>>, C32, C32, Progress);
probe!(noise_blank__C32, noise_blank, NoiseBlankState<C32, Vec<C32>>, C32, C32, ());
probe!(noise_blank__CQ15, noise_blank, NoiseBlankState<CQ15, Vec<CQ15>>, CQ15, CQ15, ());
probe!(xcorr_fft__C32, xcorr_fft, XcorrFftState<C32, Vec<C32>, Vec<C32>, Vec<C32>, Vec<C32>>, C32, C32, Progress);
probe!(
    auto_notch,
    auto_notch,
    AutoNotchState<Vec<f32>, Vec<f32>>,
    f32,
    f32,
    ()
);
probe!(
    equalize,
    equalize,
    EqualizeState<Vec<C32>, Vec<C32>>,
    C32,
    C32,
    ()
);

/// `Scalar::differential_encode`.
#[inline(never)]
pub fn differential_encode__C32(
    s: &mut DifferentialEncodeState<Vec<C32>>,
    tags: &[u32],
    input: &[C32],
    output: &mut [C32],
) -> Result<()> {
    Scalar.differential_encode(s, tags, input, output)
}

/// `Scalar::fft` `C32`.
#[inline(never)]
pub fn fft__C32(
    plan: &FftPlan<C32, Vec<C32>>,
    data: &mut [C32],
    dir: Direction,
    scaling: Scaling,
) -> Result<FftScale> {
    Scalar.fft(plan, data, dir, scaling)
}

/// `Scalar::fft` `CQ15`.
#[inline(never)]
pub fn fft__CQ15(
    plan: &FftPlan<CQ15, Vec<CQ15>>,
    data: &mut [CQ15],
    dir: Direction,
    scaling: Scaling,
) -> Result<FftScale> {
    Scalar.fft(plan, data, dir, scaling)
}

/// `Scalar::rfft`.
#[inline(never)]
pub fn rfft(
    plan: &RealFftPlan<Vec<C32>, Vec<C32>>,
    input: &[f32],
    output: &mut [C32],
    scratch: &mut [C32],
) -> Result<FftScale> {
    Scalar.rfft(plan, input, output, scratch)
}

/// `Scalar::rds_shape`.
#[inline(never)]
pub fn rds_shape(
    s: &mut RdsShapeState<Vec<f32>>,
    bits: &mut dyn FnMut() -> i8,
    output: &mut [f32],
) -> Result<()> {
    Scalar.rds_shape(s, bits, output)
}

/// `Scalar::viterbi_zero_tail` (not generic, so it is compiled in `sdrk-kernels-scalar` too, as
/// the kernel `viterbi_zero_tail`; this probe gives it the name of the kernel, `viterbi`).
#[inline(never)]
pub fn viterbi(
    code: &ConvCode,
    soft: &[i8],
    decisions: &mut [u32],
    out: &mut [u8],
) -> Result<ViterbiInfo> {
    Scalar.viterbi_zero_tail(code, soft, decisions, out)
}

/// `Scalar::ddc` and `Scalar::duc` per sample type.
macro_rules! fused {
    ($ddc:ident, $duc:ident, $t:ty, $tap:ty) => {
        #[doc = "`Scalar::ddc` (see the crate documentation)."]
        #[inline(never)]
        pub fn $ddc(
            nco: &mut Nco,
            fir: &mut FirDecimState<$t, Vec<$tap>, Vec<$t>>,
            input: &[$t],
            output: &mut [$t],
            scratch: &mut [$t],
        ) -> Result<Progress> {
            Scalar.ddc(nco, fir, input, output, scratch)
        }

        #[doc = "`Scalar::duc` (see the crate documentation)."]
        #[inline(never)]
        pub fn $duc(
            fir: &mut FirInterpState<$t, Vec<$tap>, Vec<$t>, Vec<$tap>>,
            nco: &mut Nco,
            input: &[$t],
            output: &mut [$t],
            scratch: &mut [$t],
        ) -> Result<Progress> {
            Scalar.duc(fir, nco, input, output, scratch)
        }
    };
}

fused!(ddc__C32, duc__C32, C32, f32);
fused!(ddc__CQ15, duc__CQ15, CQ15, Q15);
