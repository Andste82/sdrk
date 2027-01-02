//! The entries of OFDM on lanes. The receiver: the kernels `differential_detect` and `moving_sum`,
//! and the blocks `to_lanes`, `subcarrier_demap` and `ofdm_demod` for DAB transmission mode I. The
//! transmitter: the kernel `differential_encode` and the blocks `subcarrier_map`, `from_lanes` and
//! `ofdm_mod`.
//!
//! | entry | measured | gate | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `differential_detect` | facade, lanes of width 2048, lag 1 | VOLK `volk_32fc_x2_multiply_conjugate_32fc` as VOLK dispatches it, fused at `avx2` and `neon`, its code without fused operations as information; KFR `a * cconj(b)` where that code is below the level | one output value |
//! | `moving_sum`, `moving_sum_c32` | facade, `L` 2656 of `f32`, `L` 504 of `C32`, the sum of every sample | GNU Radio `moving_average_ff` and `moving_average_cc` | one output |
//! | `differential_encode` | facade, lanes of width 2048 | VOLK `volk_32fc_x2_multiply_32fc` as VOLK dispatches it, fused at `avx2` and `neon`, its code without fused operations as information; KFR `a * b` where VOLK's code is below the level | one output value |
//! | `<entry>_scalar` | `Scalar` | VOLK's `generic` protokernel; the same GNU Radio code | as the entry |
//! | `to_lanes_block`, `ofdm_demod_block` | the block | none (`info`) | one input sample |
//! | `ofdm_sync_block` | the block in tracking, calls of [`SYNC_CALL`] samples | none (`info`) | one input sample |
//! | `dab_demod_block` | the block in tracking with the FIC of the golden case `dab/fic`, calls of [`SYNC_CALL`] samples | none (`info`) | one input sample |
//! | `dab_fic_decode_block` | the block on the soft bits of that frame, calls of [`FIC_CALL`] values | none (`info`) | one input soft bit |
//! | `subcarrier_demap_block` | the block | none (`info`) | one lane value of the input (2048 per step) |
//! | `from_lanes_block`, `from_lanes_block_window32`, `ofdm_mod_block` | the block, the second one with `window_len` 32 | none (`info`) | one output sample |
//! | `subcarrier_map_block` | the block | none (`info`) | one lane value of the output (2048 per step) |
//!
//! The call is the one a user of the blocks makes. `differential_detect` gets one step of 2048
//! lanes per call: `ofdm_demod` calls it so, once per symbol, and a step of its own is longer than
//! half of the default `max_chunk` of a flow (4096 samples), which holds one or two symbols. The
//! block `moving_sum` passes the chunk of the flow on, so the entries take 4096 samples per call,
//! as do `to_lanes_block` and `ofdm_demod_block`; `subcarrier_demap_block` takes the two steps
//! which a chunk completes at most. The states are carried across the calls, so the segment starts
//! of `moving_sum` and the symbols of the frame move through the calls as in a stream.
//!
//! `ofdm_sync_block` runs in tracking on a DAB frame sent again and again, locked before the
//! measured calls. Its work of a frame (the analysis of the reference symbol) comes once per
//! frame, so a call takes a sixteenth of a frame ([`SYNC_CALL`]): the 16 counted calls are one
//! frame and hold one analysis wherever they start.
//!
//! `dab_demod_block` and `dab_fic_decode_block` do the work of the FIC once per frame, so their calls
//! are a sixteenth of a frame too.
//!
//! The transmit side is the mirror: `ofdm_mod` calls `differential_encode` with one step per symbol,
//! `from_lanes_block` and `ofdm_mod_block` fill 4096 samples per call and go on in the input where
//! the call before stopped, and `subcarrier_map_block` writes two steps.
//!
//! The opponents do the same work with a history that the caller holds in front of the input, as
//! GNU Radio's scheduler does, so they copy nothing into a state:
//!
//! - VOLK and KFR multiply the input by the conjugate of the input one step before it.
//! - For `differential_encode` they multiply the input by the output step before it, which they read
//!   where the call before wrote it: the output alternates between two steps for every
//!   implementation. Ours also writes the step into its state, which the opponents do not.
//! - GNU Radio's moving average adds the newest sample and subtracts the oldest one from a running
//!   sum, as ours, but forms the sum anew at the start of every call (4096 outputs, its default
//!   `max_iter`) from the `L - 1` samples before it, where ours does so every `L` outputs. It
//!   also multiplies every sum by the scale (1; for complex samples a complex product), which ours
//!   does not.
//!
//! The accuracy is the SNR of one call behind a full history against the products in `f64`, for
//! `moving_sum` that of [`ACCURACY_CALLS`] calls of a stream against the sums in `f64`, for
//! `ofdm_demod_block` that of the soft bits of three symbols against a transform in `f64`;
//! `dab_demod_block` and `dab_fic_decode_block` are exact (999) if every block of the FIC has a
//! correct CRC, else 0;
//! `ofdm_sync_block` is exact (999) if the windows of its packets are those of the frame, else 0;
//! `to_lanes_block` and `subcarrier_demap_block` copy, so they are exact (999) or wrong (0).

#[path = "../../../crates/sdrk-blocks/tests/common/dab.rs"]
mod dab;

use std::f64::consts::PI;
use std::hint::black_box;

use cref_sys::{GrMovingAverageCc, GrMovingAverageFf, volk_generic};
use sdrk_blocks::{
    ArenaStorage, Block, DAB_FIC_TEXTS_MAX, DabDemodBlock, DabDemodConfig, DabFicDecodeBlock,
    DabFicDecodeConfig, FromLanesBlock, LANE_TAG_FRAME_START, LanesMut, LanesRef, OfdmDemodBlock,
    OfdmModBlock, OfdmSyncBlock, OfdmSyncFrame, OfdmSyncState, Packet, PacketFlags,
    SubcarrierDemapBlock, SubcarrierMapBlock, ToLanesBlock,
};
use sdrk_kernels::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_kernels::kernels::differential_encode::{DifferentialEncode, DifferentialEncodeState};
use sdrk_kernels::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_kernels::{C32, Rate, Sample, Scalar, Sdrk};
use sdrk_proto::dab::{FRAME_BITS, MODE_I, PRS};

use super::{
    Aligned, BiquadEntry, Impl, Kernel, Layout, Pcg32, c32_floats, c32_floats_mut, c32_pairs,
    c32_pairs_ref, c32s, describe_kfr_ops, describe_volk_generic, f32s, noise_c32, snr_db,
};

/// The lanes of the differential kernels: the points of a symbol of DAB mode I.
const WIDTH: usize = 2048;
/// The null symbol, the guard interval and the carriers of DAB mode I.
const NULL: usize = MODE_I.null_len;
const GUARD: usize = MODE_I.guard_len;
const CARRIERS: usize = MODE_I.carriers;
/// The samples of a symbol with its guard interval.
const SYMBOL: usize = GUARD + WIDTH;

/// `differential_detect` on lanes of width [`WIDTH`] with lag 1, one step per call.
pub(crate) struct DifferentialK {
    entry: BiquadEntry,
    /// The step before the input, then the input.
    input: Aligned<C32>,
    out: Aligned<C32>,
    state: DifferentialState<Vec<C32>>,
}

impl DifferentialK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let skew = layout.skew(core::mem::size_of::<C32>());
        DifferentialK {
            entry,
            input: noise_c32(rng, 2 * WIDTH, 0.9, skew),
            out: Aligned::skewed(WIDTH, skew),
            state: DifferentialState::new(1, WIDTH, vec![C32::default(); WIDTH]).expect("state"),
        }
    }
}

#[inline(never)]
fn detect<B: DifferentialDetect<C32>>(
    backend: &B,
    state: &mut DifferentialState<Vec<C32>>,
    input: &[C32],
    out: &mut [C32],
) {
    let _ = black_box(backend.differential_detect(state, black_box(input), out));
}

impl Kernel for DifferentialK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            let (before, input) = self.input.split_at(WIDTH);
            match which {
                Impl::Ours => detect(&Sdrk, &mut self.state, input, &mut self.out),
                Impl::Scalar => detect(&Scalar, &mut self.state, input, &mut self.out),
                // SAFETY: all three buffers hold `WIDTH` samples.
                Impl::Volk => unsafe {
                    volk_sys::volk_32fc_x2_multiply_conjugate_32fc(
                        self.out.as_mut_ptr().cast(),
                        input.as_ptr().cast(),
                        before.as_ptr().cast(),
                        WIDTH as u32,
                    );
                },
                Impl::VolkNoFma => {
                    cref_sys::volk_nofma::multiply_conjugate_32fc(
                        c32_pairs_ref(input),
                        c32_pairs_ref(before),
                        c32_pairs(&mut self.out),
                    );
                }
                Impl::VolkGeneric => {
                    volk_generic::multiply_conjugate(
                        c32_pairs_ref(input),
                        c32_pairs_ref(before),
                        c32_pairs(&mut self.out),
                    );
                }
                Impl::Kfr => cref_sys::kfr_ops::multiply_conjugate(
                    c32_floats(input),
                    c32_floats(before),
                    c32_floats_mut(&mut self.out),
                ),
                other => unreachable!("differential_detect has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        self.state
            .load(&self.input[..WIDTH])
            .expect("the step before");
        self.run(which, 1);
        let (before, input) = self.input.split_at(WIDTH);
        let want: Vec<f64> = input
            .iter()
            .zip(before)
            .flat_map(|(x, p)| {
                let [xr, xi, pr, pi] = [x.re, x.im, p.re, p.im].map(f64::from);
                [xr * pr + xi * pi, xi * pr - xr * pi]
            })
            .collect();
        snr_db(&want, &c32s(&self.out))
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (BiquadEntry::Simd, Impl::Ours) | (_, Impl::Scalar) => true,
            (BiquadEntry::Simd, Impl::Volk) => volk_sys::AVAILABLE,
            (BiquadEntry::Simd, Impl::VolkNoFma) => cref_sys::volk_nofma::AVAILABLE,
            (BiquadEntry::Simd, Impl::Kfr) => cref_sys::kfr_ops::AVAILABLE,
            (BiquadEntry::Scalar, Impl::VolkGeneric) => volk_generic::AVAILABLE,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Volk => "volk_32fc_x2_multiply_conjugate_32fc",
            Impl::VolkGeneric => {
                describe_volk_generic("volk_32fc_x2_multiply_conjugate_32fc_generic")
            }
            Impl::VolkNoFma => match cref_sys::volk_nofma::protokernel() {
                Some("u_avx") => {
                    "VOLK 3.3.0 volk_32fc_x2_multiply_conjugate_32fc_u_avx without FMA (benches/refs/volk-nofma.c, -O3 -ffp-contract=off)"
                }
                Some("neon") => {
                    "VOLK 3.3.0 volk_32fc_x2_multiply_conjugate_32fc_neon without FMA (benches/refs/volk-nofma.c, -O3 -ffp-contract=off)"
                }
                _ => {
                    "VOLK 3.3.0 volk_32fc_x2_multiply_conjugate_32fc without FMA (benches/refs/volk-nofma.c)"
                }
            },
            Impl::Kfr => describe_kfr_ops("a * cconj(b)"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        match self.entry {
            BiquadEntry::Simd => &["volk_32fc_x2_multiply_conjugate_32fc"],
            BiquadEntry::Scalar => &[],
        }
    }
}

/// `n` samples of magnitude 1 with random phases.
fn phases(rng: &mut Pcg32, n: usize, skew: usize) -> Aligned<C32> {
    let mut v = Aligned::skewed(n, skew);
    v.fill_with(|| {
        let (s, c) = (PI * f64::from(rng.unit())).sin_cos();
        C32::new(c as f32, s as f32)
    });
    v
}

/// `differential_encode` on lanes of width [`WIDTH`], one step per call. The samples have magnitude
/// 1, so the output keeps its magnitude over the calls.
pub(crate) struct DifferentialEncodeK {
    entry: BiquadEntry,
    input: Aligned<C32>,
    /// Two output steps, which the calls write in turn: the one before is that of the last call.
    out: Aligned<C32>,
    second: bool,
    state: DifferentialEncodeState<Vec<C32>>,
}

impl DifferentialEncodeK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, entry: BiquadEntry) -> Self {
        let skew = layout.skew(core::mem::size_of::<C32>());
        DifferentialEncodeK {
            entry,
            input: phases(rng, WIDTH, skew),
            out: phases(rng, 2 * WIDTH, skew),
            second: false,
            state: DifferentialEncodeState::new(WIDTH, vec![C32::default(); WIDTH]).expect("state"),
        }
    }

    /// The step before the next call and the step that it writes.
    fn steps(&mut self) -> (&mut [C32], &mut [C32]) {
        let (a, b) = self.out.split_at_mut(WIDTH);
        if self.second { (a, b) } else { (b, a) }
    }
}

#[inline(never)]
fn encode<B: DifferentialEncode<C32>>(
    backend: &B,
    state: &mut DifferentialEncodeState<Vec<C32>>,
    input: &[C32],
    out: &mut [C32],
) {
    // The tag of a step inside a frame.
    let tags = black_box([1]);
    let _ = black_box(backend.differential_encode(state, &tags, black_box(input), out));
}

impl Kernel for DifferentialEncodeK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            let (a, b) = self.out.split_at_mut(WIDTH);
            let (before, out) = if self.second { (a, b) } else { (b, a) };
            self.second = !self.second;
            let input: &[C32] = &self.input;
            match which {
                Impl::Ours => encode(&Sdrk, &mut self.state, input, out),
                Impl::Scalar => encode(&Scalar, &mut self.state, input, out),
                // SAFETY: all three buffers hold `WIDTH` samples, the output is apart from both
                // inputs.
                Impl::Volk => unsafe {
                    volk_sys::volk_32fc_x2_multiply_32fc(
                        out.as_mut_ptr().cast(),
                        before.as_ptr().cast(),
                        input.as_ptr().cast(),
                        WIDTH as u32,
                    );
                },
                Impl::VolkNoFma => {
                    cref_sys::volk_nofma::multiply_32fc(
                        c32_pairs_ref(before),
                        c32_pairs_ref(input),
                        c32_pairs(out),
                    );
                }
                Impl::VolkGeneric => {
                    volk_generic::multiply_32fc(
                        c32_pairs_ref(before),
                        c32_pairs_ref(input),
                        c32_pairs(out),
                    );
                }
                Impl::Kfr => cref_sys::kfr_ops::complex_mul(
                    c32_floats(before),
                    c32_floats(input),
                    c32_floats_mut(out),
                ),
                other => unreachable!("differential_encode has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let before = self.steps().0.to_vec();
        self.state.load(&before).expect("the step before");
        self.run(which, 1);
        let want: Vec<f64> = self
            .input
            .iter()
            .zip(&before)
            .flat_map(|(x, p)| {
                let [xr, xi, pr, pi] = [x.re, x.im, p.re, p.im].map(f64::from);
                [pr * xr - pi * xi, pr * xi + pi * xr]
            })
            .collect();
        // The step written is the one before the next call.
        let got = c32s(self.steps().0);
        snr_db(&want, &got)
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (BiquadEntry::Simd, Impl::Ours) | (_, Impl::Scalar) => true,
            (BiquadEntry::Simd, Impl::Volk) => volk_sys::AVAILABLE,
            (BiquadEntry::Simd, Impl::VolkNoFma) => cref_sys::volk_nofma::AVAILABLE,
            (BiquadEntry::Simd, Impl::Kfr) => cref_sys::kfr_ops::AVAILABLE,
            (BiquadEntry::Scalar, Impl::VolkGeneric) => volk_generic::AVAILABLE,
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Volk => "volk_32fc_x2_multiply_32fc",
            Impl::VolkGeneric => describe_volk_generic("volk_32fc_x2_multiply_32fc_generic"),
            Impl::VolkNoFma => match cref_sys::volk_nofma::protokernel() {
                Some("u_avx") => {
                    "VOLK 3.3.0 volk_32fc_x2_multiply_32fc_u_avx without FMA (benches/refs/volk-nofma.c, -O3 -ffp-contract=off)"
                }
                Some("neon") => {
                    "VOLK 3.3.0 volk_32fc_x2_multiply_32fc_neon without FMA (benches/refs/volk-nofma.c, -O3 -ffp-contract=off)"
                }
                _ => {
                    "VOLK 3.3.0 volk_32fc_x2_multiply_32fc without FMA (benches/refs/volk-nofma.c)"
                }
            },
            Impl::Kfr => describe_kfr_ops("a * b on complex<float>"),
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        match self.entry {
            BiquadEntry::Simd => &["volk_32fc_x2_multiply_32fc"],
            BiquadEntry::Scalar => &[],
        }
    }
}

/// The calls of the accuracy of `moving_sum`. The error of a running sum is a random walk that starts
/// again with every sum formed anew, which one call has only once (GNU Radio) or a few times (ours):
/// its power over one call is a matter of the signal, over this many calls that of the algorithm.
const ACCURACY_CALLS: usize = 64;

/// What the two sample types of `moving_sum` differ in.
pub(crate) trait Summand: Sample {
    /// GNU Radio's block for the type.
    type Gr;
    /// The entry and GNU Radio's block in its text.
    const GR: &'static str;
    fn noise(rng: &mut Pcg32) -> Self;
    fn components(x: &[Self]) -> Vec<f64>;
    fn gr(length: usize) -> Option<Self::Gr>;
    fn gr_work(gr: &mut Self::Gr, input: &[Self], out: &mut [Self]);
}

impl Summand for f32 {
    type Gr = GrMovingAverageFf;
    const GR: &'static str = "GNU Radio moving_average_ff (gr-blocks, scale 1, max_iter 4096, generic compiler flags): the sum formed anew every call";
    fn noise(rng: &mut Pcg32) -> f32 {
        rng.unit() * 0.9
    }
    fn components(x: &[f32]) -> Vec<f64> {
        f32s(x)
    }
    fn gr(length: usize) -> Option<GrMovingAverageFf> {
        GrMovingAverageFf::new(length)
    }
    fn gr_work(gr: &mut GrMovingAverageFf, input: &[f32], out: &mut [f32]) {
        gr.work(input, out);
    }
}

impl Summand for C32 {
    type Gr = GrMovingAverageCc;
    const GR: &'static str = "GNU Radio moving_average_cc (gr-blocks, scale 1, max_iter 4096, generic compiler flags): the sum formed anew every call, a complex product with the scale per output";
    fn noise(rng: &mut Pcg32) -> C32 {
        C32::new(rng.unit() * 0.9, rng.unit() * 0.9)
    }
    fn components(x: &[C32]) -> Vec<f64> {
        c32s(x)
    }
    fn gr(length: usize) -> Option<GrMovingAverageCc> {
        GrMovingAverageCc::new(length)
    }
    fn gr_work(gr: &mut GrMovingAverageCc, input: &[C32], out: &mut [C32]) {
        gr.work(c32_pairs_ref(input), c32_pairs(out));
    }
}

/// `moving_sum` of a window of `length` samples, the sum of every sample.
pub(crate) struct MovingSumK<T: Summand> {
    entry: BiquadEntry,
    length: usize,
    /// The `length - 1` samples before the input, then the input.
    input: Aligned<T>,
    out: Aligned<T>,
    state: MovingSumState<T, Vec<T>>,
    gr: Option<T::Gr>,
}

impl<T: Summand + Default> MovingSumK<T> {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, length: usize, entry: BiquadEntry) -> Self {
        let bytes = core::mem::size_of::<T>();
        let before = length - 1;
        let mut input = Aligned::skewed(before + layout.n, layout.skew_before(bytes, before));
        input.fill_with(|| T::noise(rng));
        MovingSumK {
            entry,
            length,
            input,
            out: Aligned::skewed(layout.n, layout.skew(bytes)),
            state: Self::state(length),
            gr: T::gr(length),
        }
    }

    fn state(length: usize) -> MovingSumState<T, Vec<T>> {
        MovingSumState::new(length, MovingSumOutput::Sum, 1, vec![T::ZERO; length]).expect("state")
    }
}

#[inline(never)]
fn sum<T: Sample, B: MovingSum<T>>(
    backend: &B,
    state: &mut MovingSumState<T, Vec<T>>,
    input: &[T],
    out: &mut [T],
) {
    let _ = black_box(backend.moving_sum(state, black_box(input), out));
}

impl<T: Summand + Default> Kernel for MovingSumK<T>
where
    Sdrk: MovingSum<T>,
    Scalar: MovingSum<T>,
{
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            let input = &self.input[self.length - 1..];
            match which {
                Impl::Ours => sum(&Sdrk, &mut self.state, input, &mut self.out),
                Impl::Scalar => sum(&Scalar, &mut self.state, input, &mut self.out),
                Impl::GnuRadio => T::gr_work(
                    self.gr.as_mut().expect("gnuradio"),
                    black_box(&self.input),
                    &mut self.out,
                ),
                other => unreachable!("moving_sum has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    fn accuracy(&mut self, which: Impl) -> f64 {
        let before = self.length - 1;
        let n = self.out.len();
        let mut rng = Pcg32::new(self.length as u64);
        let signal: Vec<T> = (0..before + ACCURACY_CALLS * n)
            .map(|_| T::noise(&mut rng))
            .collect();
        // The samples before the input into the state (GNU Radio's block reads them itself).
        self.state = Self::state(self.length);
        let mut skipped = vec![T::ZERO; before];
        sum(&Scalar, &mut self.state, &signal[..before], &mut skipped);
        let mut got = Vec::with_capacity(ACCURACY_CALLS * n);
        for call in 0..ACCURACY_CALLS {
            self.input
                .copy_from_slice(&signal[call * n..(call + 1) * n + before]);
            self.run(which, 1);
            got.extend_from_slice(&self.out);
        }
        // The running sums in `f64`, whose own drift is far below that of `f32`.
        let x = T::components(&signal);
        let parts = x.len() / signal.len();
        let mut s = vec![0.0f64; parts];
        let mut want = Vec::with_capacity(parts * got.len());
        for i in 0..x.len() {
            let c = i % parts;
            s[c] += x[i];
            if i >= parts * before {
                want.push(s[c]);
                s[c] -= x[i - parts * before];
            }
        }
        snr_db(&want, &T::components(&got))
    }

    fn supports(&self, which: Impl) -> bool {
        match which {
            Impl::Ours => self.entry == BiquadEntry::Simd,
            Impl::Scalar => true,
            Impl::GnuRadio => self.gr.is_some(),
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::GnuRadio => T::GR,
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }
}

/// Storage that lives as long as the measurement (leaked once per entry), with the slack for the
/// alignment of the arena.
fn arena(bytes: usize) -> ArenaStorage<'static> {
    ArenaStorage::new(Box::leak(vec![0u8; bytes + 16].into_boxed_slice()))
}

/// The table of the blocks: `ours` and `scalar` run the same block.
macro_rules! block_impls {
    () => {
        fn supports(&self, which: Impl) -> bool {
            matches!(which, Impl::Ours | Impl::Scalar)
        }

        fn describe(&self, which: Impl) -> &'static str {
            match which {
                Impl::Scalar => "sdrk scalar",
                _ => "sdrk",
            }
        }
    };
}

/// The block `to_lanes` with the frame of DAB mode I.
pub(crate) struct ToLanesBlockK {
    block: ToLanesBlock<ArenaStorage<'static>>,
    input: Aligned<C32>,
    out: Aligned<C32>,
    tags: Vec<u32>,
}

impl ToLanesBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let cfg = dab::to_lanes();
        let bytes = ToLanesBlock::<ArenaStorage<'static>>::storage_bytes(&cfg).expect("bytes");
        let steps = layout.n / SYMBOL + 1;
        ToLanesBlockK {
            block: ToLanesBlock::new(&cfg, &mut arena(bytes)).expect("block"),
            input: noise_c32(rng, layout.n, 0.9, 0),
            out: Aligned::new(steps * WIDTH),
            tags: vec![0; steps],
        }
    }
}

#[inline(never)]
fn to_lanes_call(
    block: &mut ToLanesBlock<ArenaStorage<'static>>,
    input: &[C32],
    out: &mut [C32],
    tags: &mut [u32],
) {
    let out = LanesMut::new(out, tags, WIDTH).expect("lanes");
    let _ = black_box(block.process(black_box(input), out));
}

impl Kernel for ToLanesBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            to_lanes_call(&mut self.block, &self.input, &mut self.out, &mut self.tags);
            black_box((&self.out, &self.tags));
        }
    }

    /// 999 when the second call from the start of the frame gives the symbols of the frame.
    fn accuracy(&mut self, which: Impl) -> f64 {
        self.block.reset();
        self.run(which, 2);
        let n = self.input.len();
        // The symbols that end in the second call.
        let ends = (0..).map(|i| (i, NULL + (i + 1) * SYMBOL));
        let want = ends.skip_while(|s| s.1 <= n).take_while(|s| s.1 <= 2 * n);
        let same = want.enumerate().all(|(step, (i, end))| {
            let tag = if i == 0 {
                LANE_TAG_FRAME_START
            } else {
                i as u32
            };
            self.tags[step] == tag
                && (0..WIDTH)
                    .all(|j| self.out[step * WIDTH + j] == self.input[(end - WIDTH + j) % n])
        });
        if same { 999.0 } else { 0.0 }
    }

    block_impls!();
}

/// The block `subcarrier_demap` with the carriers of DAB mode I, inside a frame.
pub(crate) struct SubcarrierDemapBlockK {
    block: SubcarrierDemapBlock<ArenaStorage<'static>>,
    input: Aligned<C32>,
    /// The tags of the steps: none starts a frame, so no packet is sent (one per 75 symbols).
    tags: Vec<u32>,
    out: Aligned<C32>,
}

impl SubcarrierDemapBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let cfg = dab::subcarrier_demap();
        let bytes = SubcarrierDemapBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, WIDTH)
            .expect("bytes");
        let steps = layout.n / WIDTH;
        SubcarrierDemapBlockK {
            block: SubcarrierDemapBlock::new(&cfg, WIDTH, &mut arena(bytes)).expect("block"),
            input: noise_c32(rng, steps * WIDTH, 0.9, 0),
            tags: (2..).take(steps).collect(),
            out: Aligned::new(steps * CARRIERS),
        }
    }
}

#[inline(never)]
fn subcarrier_demap_call(
    block: &mut SubcarrierDemapBlock<ArenaStorage<'static>>,
    input: &[C32],
    tags: &[u32],
    out: &mut [C32],
) {
    let input = LanesRef::new(black_box(input), tags, WIDTH).expect("lanes");
    let _ = black_box(block.process(input, (out, &mut [])));
}

/// The carriers of DAB mode I in the order of the interleaved data (EN 300 401, 14.6.1), as lanes.
fn dab_lanes() -> Vec<usize> {
    let mut pi = 0;
    (0..WIDTH)
        .filter_map(|i| {
            if i > 0 {
                pi = (13 * pi + 511) % WIDTH;
            }
            // Carrier `pi - 1024`, which is lane `pi - 1024` modulo 2048.
            ((256..=1792).contains(&pi) && pi != 1024).then_some((pi + 1024) % WIDTH)
        })
        .collect()
}

impl Kernel for SubcarrierDemapBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            subcarrier_demap_call(&mut self.block, &self.input, &self.tags, &mut self.out);
            black_box(&self.out);
        }
    }

    /// 999 when the output holds the carriers in the order of the standard.
    fn accuracy(&mut self, which: Impl) -> f64 {
        self.block.reset();
        self.run(which, 1);
        let lanes = dab_lanes();
        let steps = self.input.chunks_exact(WIDTH);
        let want = steps.flat_map(|s| lanes.iter().map(|&k| s[k]));
        if want.eq(self.out.iter().copied()) {
            999.0
        } else {
            0.0
        }
    }

    block_impls!();
}

/// The composite `ofdm_demod` for DAB mode I.
pub(crate) struct OfdmDemodBlockK {
    block: OfdmDemodBlock<ArenaStorage<'static>>,
    input: Aligned<C32>,
    bits: Aligned<f32>,
    tags: [Packet; 1],
}

impl OfdmDemodBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let cfg = dab::ofdm_demod();
        let bytes = OfdmDemodBlock::<ArenaStorage<'static>>::storage_bytes(&cfg).expect("bytes");
        let rate = Rate::hz(2_048_000).expect("rate");
        OfdmDemodBlockK {
            block: OfdmDemodBlock::new(&cfg, rate, &mut arena(bytes)).expect("block"),
            input: noise_c32(rng, layout.n, 0.9, 0),
            bits: Aligned::new((layout.n / SYMBOL + 1) * 2 * CARRIERS),
            tags: [Packet::default(); 1],
        }
    }
}

#[inline(never)]
fn ofdm_demod_call(
    block: &mut OfdmDemodBlock<ArenaStorage<'static>>,
    input: &[C32],
    bits: &mut [f32],
    tags: &mut [Packet],
) -> usize {
    let p = black_box(block.process(black_box(input), (bits, tags)));
    p.map_or(0, |p| p.produced)
}

impl Kernel for OfdmDemodBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            ofdm_demod_call(&mut self.block, &self.input, &mut self.bits, &mut self.tags);
            black_box((&self.bits, &self.tags));
        }
    }

    /// The first three symbols of a frame, two of them with bits, against transforms in `f64`.
    fn accuracy(&mut self, _: Impl) -> f64 {
        self.block.reset();
        let n = self.input.len();
        let mut got = Vec::new();
        while got.len() < 4 * CARRIERS {
            let len = ofdm_demod_call(&mut self.block, &self.input, &mut self.bits, &mut self.tags);
            got.extend_from_slice(&self.bits[..len]);
        }
        let lanes = dab_lanes();
        // The carriers of symbol `i`.
        let symbol = |i: usize| -> Vec<(f64, f64)> {
            let start = NULL + (i + 1) * SYMBOL - WIDTH;
            lanes
                .iter()
                .map(|k| {
                    (0..WIDTH).fold((0.0, 0.0), |(re, im), t| {
                        let x = self.input[(start + t) % n];
                        let (xr, xi) = (f64::from(x.re), f64::from(x.im));
                        let (s, c) =
                            (-2.0 * PI * ((k * t) % WIDTH) as f64 / WIDTH as f64).sin_cos();
                        (re + xr * c - xi * s, im + xr * s + xi * c)
                    })
                })
                .collect()
        };
        let symbols = [symbol(0), symbol(1), symbol(2)];
        let mut want = Vec::new();
        for pair in symbols.windows(2) {
            let products = || pair[1].iter().zip(&pair[0]);
            // The bits of the real parts, then those of the imaginary parts; bit 0 is +1.
            want.extend(products().map(|(x, p)| -(x.0 * p.0 + x.1 * p.1)));
            want.extend(products().map(|(x, p)| -(x.1 * p.0 - x.0 * p.1)));
        }
        // `qpsk` has its soft bits in units of a component of a symbol of power 1.
        want.iter_mut().for_each(|w| *w *= std::f64::consts::SQRT_2);
        snr_db(&want, &f32s(&got[..want.len()]))
    }

    block_impls!();
}

/// The symbols that the entries of the transmitter repeat. A call of 4096 samples touches at most
/// that many.
const POOL: usize = 3;

/// The block `from_lanes` with the frame of DAB mode I.
pub(crate) struct FromLanesBlockK {
    block: FromLanesBlock<ArenaStorage<'static>>,
    window_len: usize,
    /// [`POOL`] steps, twice in a row, so that a call may begin with any of them.
    input: Aligned<C32>,
    /// The step that the next call begins with, still in the input if its symbol is not done.
    at: usize,
    out: Aligned<C32>,
}

impl FromLanesBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout, window_len: usize) -> Self {
        let mut cfg = dab::from_lanes();
        cfg.window_len = window_len;
        let bytes = FromLanesBlock::<ArenaStorage<'static>>::storage_bytes(&cfg).expect("bytes");
        let mut input = noise_c32(rng, 2 * POOL * WIDTH, 0.9, 0);
        input.copy_within(..POOL * WIDTH, POOL * WIDTH);
        FromLanesBlockK {
            block: FromLanesBlock::new(&cfg, &mut arena(bytes)).expect("block"),
            window_len,
            input,
            at: 0,
            out: Aligned::new(layout.n),
        }
    }
}

#[inline(never)]
fn from_lanes_call(
    block: &mut FromLanesBlock<ArenaStorage<'static>>,
    input: &[C32],
    out: &mut [C32],
) -> usize {
    let input = LanesRef::new(black_box(input), &[0; POOL], WIDTH).expect("lanes");
    let p = black_box(block.process(input, out)).expect("process");
    assert_eq!(p.produced, out.len(), "from_lanes: the call is full");
    p.consumed
}

impl Kernel for FromLanesBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            let input = &self.input[self.at * WIDTH..][..POOL * WIDTH];
            self.at += from_lanes_call(&mut self.block, input, &mut self.out);
            self.at %= POOL;
            black_box(&self.out);
        }
    }

    /// The first symbols of a frame, the null symbol in front, against the guard intervals and the
    /// edges in `f64`; without edges the output is a copy (999).
    fn accuracy(&mut self, which: Impl) -> f64 {
        self.block.reset();
        self.at = 0;
        let mut got = Vec::new();
        while got.len() < NULL + (POOL + 1) * SYMBOL {
            self.run(which, 1);
            got.extend_from_slice(&self.out);
        }
        let w = self.window_len;
        let rise = |i: usize| (1.0 - (PI * (2 * i + 1) as f64 / (2 * w) as f64).cos()) / 2.0;
        let mut want = vec![0.0; 2 * (NULL + (POOL + 2) * SYMBOL)];
        for s in 0..=POOL {
            let step = &self.input[s % POOL * WIDTH..][..WIDTH];
            let start = NULL + s * SYMBOL;
            for i in 0..SYMBOL + w {
                let gain = match i {
                    i if i < w => rise(i),
                    i if i >= SYMBOL => rise(w - 1 - (i - SYMBOL)),
                    _ => 1.0,
                };
                let x = step[(WIDTH - GUARD + i) % WIDTH];
                want[2 * (start + i)] += gain * f64::from(x.re);
                want[2 * (start + i) + 1] += gain * f64::from(x.im);
            }
        }
        let n = NULL + (POOL + 1) * SYMBOL;
        snr_db(&want[..2 * n], &c32s(&got[..n]))
    }

    block_impls!();
}

/// The block `subcarrier_map` with the carriers of DAB mode I.
pub(crate) struct SubcarrierMapBlockK {
    block: SubcarrierMapBlock<ArenaStorage<'static>>,
    input: Aligned<C32>,
    out: Aligned<C32>,
    tags: Vec<u32>,
}

impl SubcarrierMapBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let cfg = dab::subcarrier_map();
        let bytes =
            SubcarrierMapBlock::<ArenaStorage<'static>>::storage_bytes(&cfg).expect("bytes");
        let steps = layout.n / WIDTH;
        SubcarrierMapBlockK {
            block: SubcarrierMapBlock::new(&cfg, &mut arena(bytes)).expect("block"),
            input: noise_c32(rng, steps * CARRIERS, 0.9, 0),
            out: Aligned::new(steps * WIDTH),
            tags: vec![0; steps],
        }
    }
}

#[inline(never)]
fn subcarrier_map_call(
    block: &mut SubcarrierMapBlock<ArenaStorage<'static>>,
    input: &[C32],
    out: &mut [C32],
    tags: &mut [u32],
) {
    let out = LanesMut::new(out, tags, WIDTH).expect("lanes");
    let _ = black_box(block.process(black_box(input), out));
}

impl Kernel for SubcarrierMapBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            subcarrier_map_call(&mut self.block, &self.input, &mut self.out, &mut self.tags);
            black_box((&self.out, &self.tags));
        }
    }

    /// 999 when the steps hold the input on the carriers in the order of the standard, 0 on the
    /// other lanes, and the tags of the first steps of a frame.
    fn accuracy(&mut self, which: Impl) -> f64 {
        self.block.reset();
        self.run(which, 1);
        let lanes = dab_lanes();
        let mut want = vec![C32::default(); self.out.len()];
        let steps = want.as_chunks_mut::<WIDTH>().0.iter_mut();
        for (step, x) in steps.zip(self.input.as_chunks::<CARRIERS>().0) {
            for (&lane, x) in lanes.iter().zip(x) {
                step[lane] = *x;
            }
        }
        let tags = [LANE_TAG_FRAME_START, 1];
        if want[..] == self.out[..] && self.tags == tags {
            999.0
        } else {
            0.0
        }
    }

    block_impls!();
}

/// The composite `ofdm_mod` for DAB mode I.
pub(crate) struct OfdmModBlockK {
    block: OfdmModBlock<ArenaStorage<'static>>,
    /// The bits (1.0 and -1.0) of [`POOL`] symbols, twice in a row.
    bits: Aligned<f32>,
    /// The bit that the next call begins with.
    at: usize,
    out: Aligned<C32>,
}

impl OfdmModBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let cfg = dab::ofdm_mod();
        let bytes = OfdmModBlock::<ArenaStorage<'static>>::storage_bytes(&cfg).expect("bytes");
        // The 230 400 bits of a frame of 96 ms.
        let rate = Rate::hz(2_400_000).expect("rate");
        let n = POOL * 2 * CARRIERS;
        let mut bits = Aligned::new(2 * n);
        bits.fill_with(|| 1f32.copysign(rng.unit()));
        bits.copy_within(..n, n);
        OfdmModBlockK {
            block: OfdmModBlock::new(&cfg, rate, &mut arena(bytes)).expect("block"),
            bits,
            at: 0,
            out: Aligned::new(layout.n),
        }
    }
}

#[inline(never)]
fn ofdm_mod_call(
    block: &mut OfdmModBlock<ArenaStorage<'static>>,
    bits: &[f32],
    out: &mut [C32],
) -> usize {
    let p = black_box(block.process(black_box(bits), out)).expect("process");
    assert_eq!(p.produced, out.len(), "ofdm_mod: the call is full");
    p.consumed
}

impl Kernel for OfdmModBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            let n = POOL * 2 * CARRIERS;
            let bits = &self.bits[self.at..][..n];
            self.at = (self.at + ofdm_mod_call(&mut self.block, bits, &mut self.out)) % n;
            black_box(&self.out);
        }
    }

    /// The null symbol, the phase reference symbol and two symbols with bits against transforms in
    /// `f64`.
    fn accuracy(&mut self, which: Impl) -> f64 {
        self.block.reset();
        self.at = 0;
        let n = NULL + 3 * SYMBOL;
        let mut got = Vec::new();
        while got.len() < n {
            self.run(which, 1);
            got.extend_from_slice(&self.out);
        }
        let lanes = dab_lanes();
        let turns: Vec<(f64, f64)> = (0..WIDTH)
            .map(|t| (2.0 * PI * t as f64 / WIDTH as f64).sin_cos())
            .collect();
        let mut carriers: Vec<(f64, f64)> = lanes
            .iter()
            .map(|&k| PRS.lane(k).map(f64::from))
            .map(|[re, im]| (re, im))
            .collect();
        let mut want = vec![0.0; 2 * NULL];
        for symbol in 0..3 {
            if symbol > 0 {
                // The bits of the real parts, then those of the imaginary parts; bit 0 is +1.
                let bits = &self.bits[(symbol - 1) * 2 * CARRIERS..][..2 * CARRIERS];
                let (re, im) = bits.split_at(CARRIERS);
                for ((c, re), im) in carriers.iter_mut().zip(re).zip(im) {
                    let (xr, xi) = (-f64::from(*re), -f64::from(*im));
                    let (pr, pi) = *c;
                    let half = std::f64::consts::FRAC_1_SQRT_2;
                    *c = (half * (pr * xr - pi * xi), half * (pr * xi + pi * xr));
                }
            }
            let samples: Vec<[f64; 2]> = (0..WIDTH)
                .map(|t| {
                    let sum = lanes.iter().zip(&carriers).fold((0.0, 0.0), |a, (k, c)| {
                        let (s, r) = turns[(k * t) % WIDTH];
                        (a.0 + c.0 * r - c.1 * s, a.1 + c.0 * s + c.1 * r)
                    });
                    [sum.0 / WIDTH as f64, sum.1 / WIDTH as f64]
                })
                .collect();
            want.extend(samples[WIDTH - GUARD..].as_flattened());
            want.extend(samples.as_flattened());
        }
        snr_db(&want, &c32s(&got[..n]))
    }

    block_impls!();
}

/// The samples of a call of `ofdm_sync_block`: a sixteenth of a frame of DAB mode I.
pub(crate) const SYNC_CALL: usize = MODE_I.frame_len() / 16;

/// The samples of a frame with the data `bits`, and its first [`SYNC_CALL`] once more behind it.
fn looped_frame(bits: &[f32]) -> Aligned<C32> {
    let frame = MODE_I.frame_len();
    let cfg = dab::ofdm_mod();
    let bytes = OfdmModBlock::<ArenaStorage<'static>>::storage_bytes(&cfg).expect("bytes");
    let rate = Rate::hz(2_048_000).expect("rate");
    let mut modulator = OfdmModBlock::new(&cfg, rate, &mut arena(bytes)).expect("block");
    let mut input = Aligned::new(frame + SYNC_CALL);
    let (mut used, mut done) = (0, 0);
    while done < frame {
        let p = modulator
            .process(&bits[used..], &mut input[done..frame])
            .expect("process");
        assert!(p.produced > 0, "ofdm_mod writes the frame");
        (used, done) = (used + p.consumed, done + p.produced);
    }
    input.copy_within(..SYNC_CALL, frame);
    input
}

/// The composite `ofdm_sync` for DAB mode I in tracking.
pub(crate) struct OfdmSyncBlockK {
    block: OfdmSyncBlock<ArenaStorage<'static>>,
    /// One frame, and its first call once more behind it.
    input: Aligned<C32>,
    /// The sample of the frame that the next call begins with.
    at: usize,
    out: Aligned<C32>,
    frames: [Packet; 2],
}

impl OfdmSyncBlockK {
    /// The calls take [`SYNC_CALL`] samples, the `samples` of the entry in the plan.
    pub(crate) fn new(rng: &mut Pcg32, _: Layout) -> Self {
        let frame = MODE_I.frame_len();
        let rate = Rate::hz(2_048_000).expect("rate");
        let mut bits = vec![0f32; FRAME_BITS];
        bits.fill_with(|| 1f32.copysign(rng.unit()));
        let input = looped_frame(&bits);
        let cfg = dab::ofdm_sync();
        let bytes =
            OfdmSyncBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate).expect("bytes");
        let mut k = OfdmSyncBlockK {
            block: OfdmSyncBlock::new(&cfg, rate, &mut arena(bytes)).expect("block"),
            input,
            at: 0,
            out: Aligned::new(SYNC_CALL),
            frames: [Packet::default(); 2],
        };
        k.lock();
        k
    }

    /// Runs the block from its start until it tracks, then for a frame more.
    fn lock(&mut self) {
        let calls = MODE_I.frame_len().div_ceil(self.out.len());
        let mut left = 8 * calls;
        while self.block.state() != OfdmSyncState::Tracking {
            assert!(left > 0, "ofdm_sync locks within 8 frames");
            left -= 1;
            self.call();
        }
        for _ in 0..calls {
            self.call();
        }
    }

    /// One call; its packets.
    fn call(&mut self) -> &[Packet] {
        let frame = MODE_I.frame_len();
        let input = &self.input[self.at..][..self.out.len()];
        let used = ofdm_sync_call(&mut self.block, input, &mut self.out, &mut self.frames);
        self.at = (self.at + used) % frame;
        &self.frames[..self.block.produced_packets()]
    }
}

#[inline(never)]
fn ofdm_sync_call(
    block: &mut OfdmSyncBlock<ArenaStorage<'static>>,
    input: &[C32],
    out: &mut [C32],
    frames: &mut [Packet],
) -> usize {
    let p = black_box(block.process(black_box(input), (out, frames))).expect("process");
    p.consumed
}

impl Kernel for OfdmSyncBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            self.call();
            black_box((&self.out, &self.frames));
        }
    }

    /// 999 when, from the start, the block tracks within 4 frames and the windows of the next
    /// packets lie a window offset inside the guard interval of the reference symbol of the
    /// frame, with the offset of the resampler and without a frequency offset; else 0.
    fn accuracy(&mut self, _: Impl) -> f64 {
        self.block.reset();
        self.at = 0;
        let frame = MODE_I.frame_len() as u64;
        // The output lags the input by the group delay of the resampler, to the nearest sample.
        let delay = self.block.timing().delay;
        let lag = (2 * delay.num() + delay.den()) / (2 * delay.den());
        let mut got = Vec::new();
        for _ in 0..8 * MODE_I.frame_len().div_ceil(self.out.len()) {
            let frames: Vec<OfdmSyncFrame> = self
                .call()
                .iter()
                .filter_map(OfdmSyncFrame::from_packet)
                .collect();
            got.extend(frames);
        }
        let tracking: Vec<&OfdmSyncFrame> = got
            .iter()
            .filter(|f| f.state == OfdmSyncState::Tracking)
            .collect();
        let exact = tracking.len() >= 3
            && got.iter().position(|f| f.state == OfdmSyncState::Tracking) <= Some(4)
            && tracking.iter().all(|f| {
                let useful = (NULL + GUARD) as u64 + lag;
                let window = useful.checked_add_signed(f.window_offset.into());
                window.is_some_and(|w| f.index % frame == w % frame) && f.cfo_hz.abs() < 1.0
            });
        if exact { 999.0 } else { 0.0 }
    }

    block_impls!();
}

/// The soft bits of a call of `dab_fic_decode_block`: a sixteenth of a frame.
pub(crate) const FIC_CALL: usize = FRAME_BITS / 16;

/// The soft bits of a frame: the FIC of the golden case `dab/fic`, then random bits.
fn dab_bits(rng: &mut Pcg32) -> Aligned<f32> {
    let fic = include_bytes!("../../../tests/golden/vectors/dab/fic.soft.bin");
    let mut bits = Aligned::new(FRAME_BITS);
    bits.fill_with(|| 1f32.copysign(rng.unit()));
    for (bit, &soft) in bits.iter_mut().zip(fic) {
        *bit = 1f32.copysign(f32::from(soft.cast_signed()));
    }
    bits
}

/// The composite `dab_demod` in tracking.
pub(crate) struct DabDemodBlockK {
    block: DabDemodBlock<ArenaStorage<'static>>,
    /// One frame, and its first call once more behind it.
    input: Aligned<C32>,
    /// The sample of the frame that the next call begins with.
    at: usize,
    bits: Aligned<f32>,
    texts: Vec<Packet>,
}

impl DabDemodBlockK {
    /// The calls take [`SYNC_CALL`] samples, the `samples` of the entry in the plan.
    pub(crate) fn new(rng: &mut Pcg32, _: Layout) -> Self {
        let rate = Rate::hz(2_048_000).expect("rate");
        let cfg = DabDemodConfig::default();
        let bytes =
            DabDemodBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate).expect("bytes");
        let mut k = DabDemodBlockK {
            block: DabDemodBlock::new(&cfg, rate, &mut arena(bytes)).expect("block"),
            input: looped_frame(&dab_bits(rng)),
            at: 0,
            // More than the symbols that a call completes.
            bits: Aligned::new(2 * FIC_CALL),
            texts: vec![Packet::default(); DAB_FIC_TEXTS_MAX + 1],
        };
        k.lock();
        k
    }

    /// Runs the block until it tracks, then for two frames more.
    fn lock(&mut self) {
        let calls = MODE_I.frame_len() / SYNC_CALL;
        let mut left = 8 * calls;
        while self.block.state() != OfdmSyncState::Tracking {
            assert!(left > 0, "dab_demod locks within 8 frames");
            left -= 1;
            self.call();
        }
        for _ in 0..2 * calls {
            self.call();
        }
    }

    fn call(&mut self) {
        let input = &self.input[self.at..][..SYNC_CALL];
        let used = dab_demod_call(&mut self.block, input, &mut self.bits, &mut self.texts);
        self.at = (self.at + used) % MODE_I.frame_len();
    }
}

#[inline(never)]
fn dab_demod_call(
    block: &mut DabDemodBlock<ArenaStorage<'static>>,
    input: &[C32],
    bits: &mut [f32],
    texts: &mut [Packet],
) -> usize {
    let p = black_box(block.process(black_box(input), (bits, texts))).expect("process");
    p.consumed
}

impl Kernel for DabDemodBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            self.call();
            black_box((&self.bits, &self.texts));
        }
    }

    /// 999 when every block of the FIC of the next four frames has a correct CRC, else 0.
    fn accuracy(&mut self, _: Impl) -> f64 {
        let before = (self.block.fibs(), self.block.fibs_ok());
        for _ in 0..4 * MODE_I.frame_len() / SYNC_CALL {
            self.call();
        }
        let fibs = self.block.fibs() - before.0;
        let exact = fibs >= 36 && self.block.fibs_ok() - before.1 == fibs;
        if exact { 999.0 } else { 0.0 }
    }

    block_impls!();
}

/// The composite `dab_fic_decode`.
pub(crate) struct DabFicDecodeBlockK {
    block: DabFicDecodeBlock<ArenaStorage<'static>>,
    frame: Aligned<f32>,
    /// The calls since the start; every sixteenth one begins a frame.
    calls: usize,
    texts: Vec<Packet>,
}

impl DabFicDecodeBlockK {
    /// The calls take [`FIC_CALL`] soft bits, the `samples` of the entry in the plan.
    pub(crate) fn new(rng: &mut Pcg32, _: Layout) -> Self {
        let rate = Rate::hz(2_400_000).expect("rate");
        let cfg = DabFicDecodeConfig::default();
        let bytes =
            DabFicDecodeBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate).expect("bytes");
        DabFicDecodeBlockK {
            block: DabFicDecodeBlock::new(&cfg, rate, &mut arena(bytes)).expect("block"),
            frame: dab_bits(rng),
            calls: 0,
            texts: vec![Packet::default(); DAB_FIC_TEXTS_MAX],
        }
    }

    fn call(&mut self) {
        let at = self.calls * FIC_CALL;
        let start = [Packet::new(at as u64, PacketFlags::NONE, &[]).expect("packet")];
        let starts: &[Packet] = if at.is_multiple_of(FRAME_BITS) {
            &start
        } else {
            &[]
        };
        let soft = &self.frame[at % FRAME_BITS..][..FIC_CALL];
        dab_fic_decode_call(&mut self.block, (soft, starts), &mut self.texts);
        self.calls += 1;
    }
}

#[inline(never)]
fn dab_fic_decode_call(
    block: &mut DabFicDecodeBlock<ArenaStorage<'static>>,
    input: (&[f32], &[Packet]),
    texts: &mut [Packet],
) {
    let p = black_box(block.process(black_box(input), texts)).expect("process");
    assert_eq!(p.consumed, input.0.len(), "dab_fic_decode takes the call");
}

impl Kernel for DabFicDecodeBlockK {
    fn run(&mut self, _: Impl, k: usize) {
        for _ in 0..k {
            self.call();
            black_box(&self.texts);
        }
    }

    /// 999 when every block of the FIC of four frames has a correct CRC, else 0.
    fn accuracy(&mut self, _: Impl) -> f64 {
        self.block.reset();
        self.calls = 0;
        for _ in 0..4 * FRAME_BITS / FIC_CALL {
            self.call();
        }
        if (self.block.fibs(), self.block.fibs_ok()) == (48, 48) {
            999.0
        } else {
            0.0
        }
    }

    block_impls!();
}
