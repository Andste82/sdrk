//! The channel-coding blocks of DAB (#367): the receive side of a sub-channel at 96 kbit/s with
//! EEP-3A (72 capacity units, 4608 coded bits and 9240 mother bits per logical frame).
//!
//! | entry | measured | gate | unit of a "sample" |
//! | --- | --- | --- | --- |
//! | `depuncture_block` | `sdrk_blocks::DepunctureBlock`, EEP-3A, 72 capacity units | none (`info`) | one input soft bit |
//! | `bit_deinterleave_block` | `sdrk_blocks::BitDeinterleaveBlock`, the DAB time interleaving, unit 288, `i8` store | none (`info`) | one input soft bit |
//! | `viterbi_block` | `sdrk_blocks::ViterbiBlock`, the DAB mother code, one logical frame (9240 soft bits) per call | none (`info`) | one decoded bit (2304 per call) |
//!
//! No library has these blocks (the kernel `viterbi` is judged in its own entries), so the three
//! entries are information. `ours` and `scalar` run the same blocks (the blocks call the facade
//! `Sdrk`; `depuncture` has no kernel, `bit_deinterleave` quantises through `convert_out_real`).
//!
//! Workloads: the depuncturer and the deinterleaver get `n` soft bits per call (BPSK `±1` plus
//! Gaussian noise) and keep their state across calls, as in a pipeline: the depuncturer goes on
//! through the profile, the deinterleaver through its lines (filled after the warm-up). The
//! decoder gets one logical frame per call: random bits with the 6 zero tail bits, encoded
//! (`convolutional_encode`), BPSK `±1` plus Gaussian noise at Es/N0 2 dB; one call quantises,
//! decodes, re-encodes and packs the frame into its two packets (256 and 32 bytes).

use std::hint::black_box;

use sdrk_blocks::{
    ArenaStorage, BitDeinterleaveBlock, BitInterleaveConfig, Block, DepunctureBlock, ParamValue,
    PunctureConfig, ViterbiBlock, ViterbiConfig,
};
use sdrk_kernels::kernels::conv::ConvolutionalEncode;
use sdrk_kernels::{Rate, Sdrk};
use sdrk_proto::Packet;

use super::{Impl, Kernel, Layout, Pcg32};

/// The decoded bits of a logical frame at 96 kbit/s (the `samples` of `viterbi_block`).
pub(crate) const FRAME_BITS: usize = 96 * 24;
/// The coded bits of a logical frame (72 capacity units of 64 bits).
const CODED_BITS: usize = 72 * 64;
/// The mother bits of a logical frame, the tail included.
const MOTHER_BITS: usize = (FRAME_BITS + 6) * 4;
/// Es/N0 of the workloads in dB.
const ES_N0_DB: f64 = 2.0;

fn rate() -> Rate {
    Rate::hz(192_000).expect("rate")
}

fn leaked_arena(bytes: usize) -> ArenaStorage<'static> {
    // The block lives as long as the measurement binary; its arena is leaked once.
    let mem: &'static mut [u8] = Box::leak(vec![0u8; bytes + 16].into_boxed_slice());
    ArenaStorage::new(mem)
}

/// A random bit.
fn bit(rng: &mut Pcg32) -> u8 {
    (rng.next_u32() >> 31) as u8
}

/// A standard normal value (Box-Muller).
fn gauss(rng: &mut Pcg32) -> f64 {
    let u1 = (f64::from(rng.next_u32()) + 1.0) / 4_294_967_296.0;
    let u2 = f64::from(rng.next_u32()) / 4_294_967_296.0;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// `n` noisy BPSK soft bits of random bits.
fn noisy(rng: &mut Pcg32, n: usize) -> Vec<f32> {
    let sigma = (0.5 / 10f64.powf(ES_N0_DB / 10.0)).sqrt();
    (0..n)
        .map(|_| {
            let s = if bit(rng) == 1 { 1.0 } else { -1.0 };
            (s + sigma * gauss(rng)) as f32
        })
        .collect()
}

fn eep_3a() -> PunctureConfig {
    let mut c = PunctureConfig::default();
    c.set("profile", ParamValue::Choice(2)).expect("profile");
    c.set("dab_protection", ParamValue::Choice(2)).expect("3a");
    c.set("dab_size", ParamValue::I64(72)).expect("size");
    c
}

fn supports(which: Impl) -> bool {
    matches!(which, Impl::Ours | Impl::Scalar)
}

fn describe(which: Impl) -> &'static str {
    match which {
        Impl::Scalar => "sdrk scalar",
        _ => "sdrk",
    }
}

/// `depuncture_block`: `n` soft bits per call.
pub(crate) struct DepunctureBlockK {
    block: DepunctureBlock<ArenaStorage<'static>>,
    input: Vec<f32>,
    out: Vec<f32>,
}

impl DepunctureBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let block =
            DepunctureBlock::new(&eep_3a(), rate(), &mut leaked_arena(0)).expect("depuncture");
        DepunctureBlockK {
            block,
            input: noisy(rng, layout.n),
            // The mother bits of n soft bits are at most 4 n plus the erasures before the next
            // kept bit.
            out: vec![0.0; 4 * layout.n + 64],
        }
    }
}

#[inline(never)]
fn depuncture_call(
    block: &mut DepunctureBlock<ArenaStorage<'static>>,
    input: &[f32],
    out: &mut [f32],
) -> usize {
    match block.process(black_box(input), out) {
        Ok(p) => p.consumed,
        Err(_) => 0,
    }
}

impl Kernel for DepunctureBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    depuncture_call(&mut self.block, &self.input, &mut self.out);
                }
                other => unreachable!("depuncture_block has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    /// 999 when one call from a block start takes every soft bit and gives the mother bits of
    /// the profile: the kept values in order, `0.0` at the punctured positions.
    fn accuracy(&mut self, which: Impl) -> f64 {
        self.block.reset();
        let p = match self.block.process(&self.input, &mut self.out) {
            Ok(p) => p,
            Err(_) => return 0.0,
        };
        let _ = which;
        let profile = eep_3a().profile().expect("profile");
        let mut keep = vec![0u8; profile.mother_len()];
        if profile
            .depuncture(&vec![1u8; profile.coded_len()], &mut keep)
            .is_err()
        {
            return 0.0;
        }
        let mut next = 0;
        let ok = p.consumed == self.input.len()
            && self.out[..p.produced].iter().enumerate().all(|(i, &v)| {
                if keep[i % keep.len()] == 1 {
                    let want = self.input.get(next).copied();
                    next += 1;
                    Some(v) == want
                } else {
                    v == 0.0
                }
            })
            && next == self.input.len();
        self.block.reset();
        if ok { 999.0 } else { 0.0 }
    }

    fn supports(&self, which: Impl) -> bool {
        supports(which)
    }

    fn describe(&self, which: Impl) -> &'static str {
        describe(which)
    }
}

/// `bit_deinterleave_block`: `n` soft bits per call.
pub(crate) struct BitDeinterleaveBlockK {
    block: BitDeinterleaveBlock<ArenaStorage<'static>>,
    input: Vec<f32>,
    out: Vec<f32>,
}

fn dab_interleaving() -> BitInterleaveConfig {
    let mut c = BitInterleaveConfig::default();
    c.set("unit", ParamValue::I64((CODED_BITS / 16) as i64))
        .expect("unit");
    c
}

impl BitDeinterleaveBlockK {
    pub(crate) fn new(rng: &mut Pcg32, layout: Layout) -> Self {
        let cfg = dab_interleaving();
        let bytes = BitDeinterleaveBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate())
            .expect("storage");
        let mut block = BitDeinterleaveBlock::new(&cfg, rate(), &mut leaked_arena(bytes))
            .expect("bit_deinterleave");
        let input = noisy(rng, layout.n);
        let mut out = vec![0.0; layout.n];
        // Fill the lines (15 logical frames) so that the measured calls read stored values.
        for _ in 0..(15 * CODED_BITS).div_ceil(layout.n.max(1)) {
            let _ = block.process(&input, &mut out);
        }
        BitDeinterleaveBlockK { block, input, out }
    }
}

#[inline(never)]
fn deinterleave_call(
    block: &mut BitDeinterleaveBlock<ArenaStorage<'static>>,
    input: &[f32],
    out: &mut [f32],
) -> usize {
    match block.process(black_box(input), out) {
        Ok(p) => p.produced,
        Err(_) => 0,
    }
}

impl Kernel for BitDeinterleaveBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    deinterleave_call(&mut self.block, &self.input, &mut self.out);
                }
                other => unreachable!("bit_deinterleave_block has no {other:?}"),
            }
            black_box(&self.out);
        }
    }

    /// 999 when the deinterleaver of a fresh block gives every value of the first row block of
    /// branch 15 (delay 0) at once, quantised by the `i8` store (`round(32 x) / 32`, clamped),
    /// and erasures for the other branches before their fill.
    fn accuracy(&mut self, which: Impl) -> f64 {
        let _ = which;
        let cfg = dab_interleaving();
        let bytes = match BitDeinterleaveBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate())
        {
            Ok(b) => b,
            Err(_) => return 0.0,
        };
        let mut mem = vec![0u8; bytes + 16];
        let Ok(mut b) = BitDeinterleaveBlock::new(&cfg, rate(), &mut ArenaStorage::new(&mut mem))
        else {
            return 0.0;
        };
        let mut out = vec![0.0f32; self.input.len()];
        if b.process(&self.input, &mut out).is_err() {
            return 0.0;
        }
        // The deinterleaver delays branch b by 15 - D[b]: branch 15 (D = 15) passes at once.
        let ok = self
            .input
            .iter()
            .zip(&out)
            .enumerate()
            .all(|(i, (&x, &y))| {
                if i % 16 == 15 {
                    let q = (x * 32.0).round().clamp(-128.0, 127.0);
                    y == q / 32.0
                } else {
                    y == 0.0
                }
            });
        if ok { 999.0 } else { 0.0 }
    }

    fn supports(&self, which: Impl) -> bool {
        supports(which)
    }

    fn describe(&self, which: Impl) -> &'static str {
        describe(which)
    }
}

/// `viterbi_block`: one logical frame per call.
pub(crate) struct ViterbiBlockK {
    block: ViterbiBlock<ArenaStorage<'static>>,
    soft: Vec<f32>,
    bits: Vec<u8>,
    got: Vec<Packet>,
    produced: usize,
}

fn dab_viterbi() -> ViterbiConfig {
    let mut c = ViterbiConfig::default();
    c.set("code", ParamValue::Choice(2)).expect("k7_r4");
    c.set("block_bits", ParamValue::I64(MOTHER_BITS as i64))
        .expect("block_bits");
    c
}

impl ViterbiBlockK {
    pub(crate) fn new(rng: &mut Pcg32) -> Self {
        let code = super::viterbi_family::dab_code();
        let mut bits: Vec<u8> = (0..FRAME_BITS).map(|_| bit(rng)).collect();
        bits.extend_from_slice(&[0; 6]);
        let mut coded = vec![0u8; MOTHER_BITS];
        Sdrk.convolutional_encode(&code, &bits, &mut coded)
            .expect("encode");
        let sigma = (0.5 / 10f64.powf(ES_N0_DB / 10.0)).sqrt();
        let soft = coded
            .iter()
            .map(|&c| {
                let s = if c == 1 { 1.0 } else { -1.0 };
                (s + sigma * gauss(rng)) as f32
            })
            .collect();
        let cfg = dab_viterbi();
        let bytes =
            ViterbiBlock::<ArenaStorage<'static>>::storage_bytes(&cfg, rate()).expect("storage");
        let block = ViterbiBlock::new(&cfg, rate(), &mut leaked_arena(bytes)).expect("viterbi");
        bits.truncate(FRAME_BITS);
        ViterbiBlockK {
            block,
            soft,
            bits,
            got: vec![Packet::default(); 2],
            produced: 0,
        }
    }
}

#[inline(never)]
fn viterbi_call(
    block: &mut ViterbiBlock<ArenaStorage<'static>>,
    soft: &[f32],
    got: &mut [Packet],
) -> usize {
    match block.process(black_box(soft), got) {
        Ok(p) => p.produced,
        Err(_) => 0,
    }
}

impl Kernel for ViterbiBlockK {
    fn run(&mut self, which: Impl, k: usize) {
        for _ in 0..k {
            match which {
                Impl::Ours | Impl::Scalar => {
                    self.produced = viterbi_call(&mut self.block, &self.soft, &mut self.got);
                }
                other => unreachable!("viterbi_block has no {other:?}"),
            }
            black_box(&self.got);
        }
    }

    /// 999 when one call gives the two packets of the frame with the sent bits.
    fn accuracy(&mut self, which: Impl) -> f64 {
        self.run(which, 1);
        if self.produced != 2 {
            return 0.0;
        }
        let mut bytes = self.got[0].data().to_vec();
        bytes.extend_from_slice(self.got[1].data());
        let want: Vec<u8> = self
            .bits
            .chunks(8)
            .map(|c| c.iter().fold(0u8, |a, &b| a << 1 | b))
            .collect();
        if bytes == want { 999.0 } else { 0.0 }
    }

    fn supports(&self, which: Impl) -> bool {
        supports(which)
    }

    fn describe(&self, which: Impl) -> &'static str {
        describe(which)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Kernel, Layout, Pcg32};
    use super::{BitDeinterleaveBlockK, DepunctureBlockK, Impl, ViterbiBlockK};

    #[test]
    fn the_coding_entries_are_exact() {
        let layout = Layout {
            n: 4096,
            misaligned: false,
        };
        let mut rng = Pcg32::new(367);
        let mut k: Vec<Box<dyn Kernel>> = vec![
            Box::new(DepunctureBlockK::new(&mut rng, layout)),
            Box::new(BitDeinterleaveBlockK::new(&mut rng, layout)),
            Box::new(ViterbiBlockK::new(&mut rng)),
        ];
        for kernel in &mut k {
            for imp in [Impl::Ours, Impl::Scalar] {
                assert_eq!(kernel.accuracy(imp), 999.0, "{}", kernel.describe(imp));
            }
        }
    }
}
