//! The Viterbi decoder `viterbi` (`viterbi_zero_tail`) of three codes.
//!
//! | entry | measured | gate | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `viterbi_k5n4` | facade, the TETRA mother code (`sdrk_proto::tetra`), 288 steps | none (`info`) | one decoded bit |
//! | `viterbi_k7n2` | facade, `ConvCode::K7_R2`, 512 steps | VOLK `volk_8u_x4_conv_k7_r2_8u` plus the traceback | one decoded bit |
//! | `viterbi_k7n4` | facade, the DAB mother code (`sdrk_proto::dab`), 774 steps | none (`info`) | one decoded bit |
//! | `<entry>_scalar` | `Scalar` | `viterbi_k7n2_scalar`: VOLK's `generic` protokernel plus the traceback; the others none | one decoded bit |
//!
//! The steps per call are fixed by the entry (as the size of an FFT entry), not taken from the
//! layout: `cargo xtask measure` counts the `samples` of the entry's `KernelSpec` per call
//! (288, 512 and 774), so a call must decode exactly that block.
//!
//! Workload: random bits with the `k − 1` zero tail bits, encoded (`convolutional_encode`),
//! BPSK `±1` plus Gaussian noise at Es/N0 = 2 dB, quantised once (not timed) by
//! `convert_out_real` to signed 8 bits with the full scale 32 (K-viterbi-4). One call decodes
//! the whole block into the decisions buffer and the output bits.
//!
//! VOLK's decoder (the Spiral decoder of GNU Radio's `cc_decoder`, LGPL-3.0) does the
//! add-compare-select only: `u8` path metrics (cost, the minimum wins) with a renormalisation to
//! a minimum of 0 after every step, the branch metric of a step `(1 + Σ_j (B_j ^ s_j)) >> 3` from
//! `u8` symbols (`s = q + 128`, so `0` is a sure 0 and `255` a sure 1). Its decisions have the
//! packing of ours. The comparison per call is what a VOLK user does for one block, as VOLK's own
//! `volk_8u_conv_k7_r2puppet_8u`: the metrics set (state 0 at 0, the others at 63, the largest
//! branch metric: a zero start), the decisions zeroed (the `generic` protokernel ORs them), the
//! call over all steps, then the traceback from state 0 (`sdrk_core::kernels::conv::traceback`,
//! the one of ours). The difference in work is named in the description: `u8` metrics and
//! the renormalisation (ours: `i16` metrics compared modulo `2^16`, no renormalisation, and the
//! `margin`). Accuracy: every entry of ours is exact against the reference decoder (999); VOLK
//! gives 999 when its decoded bits equal those of the reference decoder (its other metrics may
//! decide a close path otherwise), 0 when not.

use std::hint::black_box;

use cref_sys::volk_generic;
use sdrk_core::Reference;
use sdrk_io::{FullScale, formats};
use sdrk_kernels::kernels::conv::{ConvCode, ConvolutionalEncode, Viterbi, traceback};
use sdrk_kernels::kernels::convert::ConvertOutReal;
use sdrk_kernels::{Scalar, Sdrk};

use super::{BiquadEntry, Impl, Kernel, Pcg32};

/// Es/N0 of the workload in dB.
const ES_N0_DB: f64 = 2.0;
/// The full scale of the quantiser: `±1` gives `±32`.
const SOFT_SCALE: u32 = 32;
/// The steps per call of `viterbi_k5n4` (the `samples` of its entry in `cargo xtask measure`).
pub(crate) const STEPS_K5N4: usize = 288;
/// The steps per call of `viterbi_k7n2`.
pub(crate) const STEPS_K7N2: usize = 512;
/// The steps per call of `viterbi_k7n4`.
pub(crate) const STEPS_K7N4: usize = 774;

/// The TETRA mother code (K = 5, rate 1/4) of `sdrk_proto::tetra`.
pub(crate) fn tetra_code() -> ConvCode {
    ConvCode::new(
        sdrk_proto::tetra::MOTHER_CODE_K,
        &sdrk_proto::tetra::MOTHER_CODE_GENERATORS,
        0,
    )
    .expect("the TETRA mother code")
}

/// The DAB mother code (K = 7, rate 1/4) of `sdrk_proto::dab`.
pub(crate) fn dab_code() -> ConvCode {
    ConvCode::new(
        sdrk_proto::dab::MOTHER_CODE_K,
        &sdrk_proto::dab::MOTHER_CODE_GENERATORS,
        0,
    )
    .expect("the DAB mother code")
}
/// The start metric of the states other than 0 in VOLK's metrics (its largest branch metric).
const VOLK_START: u8 = 63;

/// VOLK's buffers: the two metric vectors and the branch table, 32-byte aligned for its SIMD
/// protokernels.
#[repr(C, align(64))]
struct VolkBuffers {
    x: [u8; 64],
    y: [u8; 64],
    branchtab: [u8; 64],
}

/// One `viterbi` entry.
pub(crate) struct ViterbiK {
    entry: BiquadEntry,
    code: ConvCode,
    soft: Vec<i8>,
    decisions: Vec<u32>,
    out: Vec<u8>,
    /// The output of the reference decoder.
    want: Vec<u8>,
    /// The symbols of VOLK (`q + 128`), its decisions (8 bytes per step) and buffers; only for
    /// `viterbi_k7n2`.
    syms: Vec<u8>,
    volk_dec: Vec<u32>,
    volk: Box<VolkBuffers>,
}

/// A standard normal value (Box–Muller over two uniforms of `rng`).
fn normal(rng: &mut Pcg32) -> f64 {
    let u1 = (f64::from(rng.next_u32()) + 1.0) / 4_294_967_296.0;
    let u2 = f64::from(rng.next_u32()) / 4_294_967_296.0;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

impl ViterbiK {
    /// The entry of `code` over `steps` steps per call.
    pub(crate) fn new(rng: &mut Pcg32, steps: usize, code: ConvCode, entry: BiquadEntry) -> Self {
        let n = code.outputs();
        let tail = code.constraint_length() as usize - 1;
        let bits: Vec<u8> = (0..steps)
            .map(|i| {
                if i + tail < steps {
                    (rng.next_u32() & 1) as u8
                } else {
                    0
                }
            })
            .collect();
        let mut coded = vec![0u8; n * steps];
        Scalar
            .convolutional_encode(&code, &bits, &mut coded)
            .expect("encode");
        let sigma = (0.5 / 10f64.powf(ES_N0_DB / 10.0)).sqrt();
        let x: Vec<f32> = coded
            .iter()
            .map(|&c| ((2.0 * f64::from(c) - 1.0) + sigma * normal(rng)) as f32)
            .collect();
        let format = formats::RS8
            .with_full_scale(FullScale::Explicit(SOFT_SCALE))
            .expect("format");
        let mut bytes = vec![0u8; x.len()];
        Scalar
            .convert_out_real(&format, &x, &mut bytes)
            .expect("quantise");
        let soft: Vec<i8> = bytes.iter().map(|&b| b as i8).collect();
        let mut decisions = vec![0u32; steps * code.decision_words()];
        let mut want = vec![0u8; steps];
        Reference
            .viterbi_zero_tail(&code, &soft, &mut decisions, &mut want)
            .expect("reference");
        let mut volk = Box::new(VolkBuffers {
            x: [0; 64],
            y: [0; 64],
            branchtab: [0; 64],
        });
        if code == ConvCode::K7_R2 {
            // `branchtab[i + 32 j]`: output `j` of the branch from state `i` with input 0, the
            // register `2 i` of our convention.
            for i in 0..32u32 {
                let o = code.output_bits(2 * i);
                for j in 0..2 {
                    volk.branchtab[i as usize + 32 * j] = if (o >> j) & 1 == 1 { 255 } else { 0 };
                }
            }
        }
        ViterbiK {
            entry,
            code,
            syms: soft.iter().map(|&q| (q as u8) ^ 0x80).collect(),
            volk_dec: vec![0u32; 2 * steps],
            soft,
            decisions,
            out: vec![0u8; steps],
            want,
            volk,
        }
    }

    fn volk_call(&mut self, generic: bool) {
        let steps = self.out.len() as u32;
        let tail = self.code.constraint_length() - 1;
        let v = &mut *self.volk;
        v.x = [VOLK_START; 64];
        v.x[0] = 0;
        self.volk_dec.fill(0);
        // SAFETY: the bytes of the `u32` words, as VOLK writes them (any byte pattern is a
        // valid `u32`); the slice borrows `volk_dec` mutably until the traceback.
        let dec: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(
                self.volk_dec.as_mut_ptr().cast::<u8>(),
                4 * self.volk_dec.len(),
            )
        };
        if generic {
            volk_generic::conv_k7_r2(
                &mut v.y,
                &mut v.x,
                black_box(&self.syms),
                dec,
                steps - tail,
                tail,
                &v.branchtab,
            );
        } else {
            // SAFETY: the metric vectors and the branch table are 64 bytes, 64-byte aligned;
            // `syms` holds two and `dec` eight bytes per step; VOLK reads `syms` and the table.
            unsafe {
                volk_sys::volk_8u_x4_conv_k7_r2_8u(
                    v.y.as_mut_ptr(),
                    v.x.as_mut_ptr(),
                    black_box(self.syms.as_ptr()).cast_mut(),
                    dec.as_mut_ptr(),
                    steps - tail,
                    tail,
                    v.branchtab.as_mut_ptr(),
                );
            }
        }
        traceback(&self.code, &self.volk_dec, &mut self.out);
    }

    fn volk_entry(&self) -> bool {
        self.code == ConvCode::K7_R2
    }
}

#[inline(never)]
fn decode_call(be: &dyn Viterbi, k: &ConvCode, soft: &[i8], dec: &mut [u32], out: &mut [u8]) {
    let _ = be.viterbi_zero_tail(k, black_box(soft), dec, out);
}

impl Kernel for ViterbiK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours => decode_call(
                    &Sdrk,
                    &self.code,
                    &self.soft,
                    &mut self.decisions,
                    &mut self.out,
                ),
                Impl::Scalar => decode_call(
                    &Scalar,
                    &self.code,
                    &self.soft,
                    &mut self.decisions,
                    &mut self.out,
                ),
                Impl::Volk => self.volk_call(false),
                Impl::VolkGeneric => self.volk_call(true),
                other => unreachable!("viterbi has no {other:?}"),
            }
            black_box((&self.decisions, &self.out, &self.volk_dec));
        }
    }

    /// 999 when one call gives the bits of the reference decoder, 0 otherwise.
    fn accuracy(&mut self, which: Impl) -> f64 {
        if !self.supports(which) {
            return 0.0;
        }
        self.out.fill(2);
        self.run(which, 1);
        if self.out == self.want { 999.0 } else { 0.0 }
    }

    fn supports(&self, which: Impl) -> bool {
        match (self.entry, which) {
            (BiquadEntry::Simd, Impl::Ours) | (_, Impl::Scalar) => true,
            (BiquadEntry::Simd, Impl::Volk) => self.volk_entry() && volk_sys::FULL,
            (BiquadEntry::Scalar, Impl::VolkGeneric) => {
                self.volk_entry() && volk_generic::AVAILABLE
            }
            _ => false,
        }
    }

    fn describe(&self, which: Impl) -> &'static str {
        match which {
            Impl::Volk => {
                "volk_8u_x4_conv_k7_r2_8u (VOLK 3.3.0 dispatcher; u8 metrics with renormalisation, other work than the i16 modulo metrics of ours) + metrics set, decisions zeroed and the traceback from state 0, as volk_8u_conv_k7_r2puppet_8u"
            }
            Impl::VolkGeneric => {
                "VOLK 3.3.0 volk_8u_x4_conv_k7_r2_8u_generic (benches/refs/volk-generic.c, -O3 -ffp-contract=off; u8 metrics with renormalisation, other work than the i16 modulo metrics of ours) + metrics set, decisions zeroed and the traceback from state 0, as volk_8u_conv_k7_r2puppet_8u"
            }
            Impl::Scalar => "sdrk scalar",
            _ => "sdrk",
        }
    }

    fn volk_functions(&self) -> &'static [&'static str] {
        if self.entry == BiquadEntry::Simd && self.volk_entry() && volk_sys::FULL {
            &["volk_8u_x4_conv_k7_r2_8u"]
        } else {
            &[]
        }
    }
}
