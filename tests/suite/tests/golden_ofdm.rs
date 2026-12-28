//! Golden tests of the OFDM receiver (`tests/golden/sdrk_golden/cases/ofdm.py`).
//!
//! - The kernels `differential_detect` and `moving_sum` through the facade `Sdrk` (the SIMD level
//!   of the build), `Scalar` and `Reference`, bit for bit, whole and in 20 chunk plans (seed 937).
//! - `subcarrier_demap/dab_mode1` and `symbol_demap/qpsk_planar` through their blocks, bit for bit;
//!   the carriers of the model equal the recursion of `sdrk_proto::dab`.
//! - `ofdm_demod/dab_mode1` through the block and through the kernels `fft` and
//!   `differential_detect` of `Sdrk` and `Scalar`: the soft bits within the tolerance of the case,
//!   the hard decisions exact. `Reference` runs the first four symbols, since its transform is the
//!   plain sum.
#![cfg(feature = "std")]
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::large_stack_frames
)]

#[path = "../../../crates/sdrk-blocks/tests/common/dab.rs"]
mod dab;

use sdrk_blocks::{
    BitOrder, Block, LanesRef, OfdmDemodBlock, Packet, SubcarrierDemapBlock, SymbolDemapBlock,
    SymbolDemapConfig, SymbolDemapConstellation,
};
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::{Reference, Sample};
use sdrk_kernels::{C32, Rate, Sdrk};
use sdrk_kernels_scalar::Scalar;
use sdrk_suite::VecStorage;
use sdrk_testkit::golden::{self, Array, GoldenCase, Tolerance};
use sdrk_testkit::{ChunkPlan, bit_exact};

const SEED: u64 = 937;

fn cf32<'a>(c: &'a GoldenCase, name: &str) -> &'a [C32] {
    match c.array(name).unwrap() {
        Array::CF32(v) => v,
        other => panic!("{name}: cf32 expected, got {}", other.dtype()),
    }
}

fn f32s<'a>(c: &'a GoldenCase, name: &str) -> &'a [f32] {
    match c.array(name).unwrap() {
        Array::F32(v) => v,
        other => panic!("{name}: f32 expected, got {}", other.dtype()),
    }
}

fn u8s<'a>(c: &'a GoldenCase, name: &str) -> &'a [u8] {
    match c.array(name).unwrap() {
        Array::U8(v) => v,
        other => panic!("{name}: u8 expected, got {}", other.dtype()),
    }
}

fn i32s<'a>(c: &'a GoldenCase, name: &str) -> &'a [i32] {
    match c.array(name).unwrap() {
        Array::I32(v) => v,
        other => panic!("{name}: i32 expected, got {}", other.dtype()),
    }
}

fn size(c: &GoldenCase, name: &str) -> usize {
    usize::try_from(c.param_u64(name).unwrap()).unwrap()
}

/// The ranges of the chunks of `len` elements.
fn ranges(plan: &ChunkPlan, len: usize) -> Vec<core::ops::Range<usize>> {
    let mut at = 0;
    plan.sizes()
        .map_while(|n| {
            let r = at..(at + n).min(len);
            at = r.end;
            (!r.is_empty()).then_some(r)
        })
        .collect()
}

fn check_differential<K: DifferentialDetect<C32>>(kernel: &K, label: &str) {
    let names = golden::list("differential_detect").unwrap();
    assert_eq!(names, ["lanes_lag1", "stream_lag1", "stream_lag2048"]);
    for name in names {
        let c = golden::load("differential_detect", &name).unwrap();
        assert_eq!(c.tolerance, Tolerance::BitExact);
        let (x, want) = (cf32(&c, "input"), cf32(&c, "expected"));
        let (lag, width) = (size(&c, "lag"), size(&c, "width"));
        assert_eq!(x.len(), width * size(&c, "steps"));
        let state = || DifferentialState::new(lag, width, vec![C32::default(); lag * width]);
        let mut out = vec![C32::default(); x.len()];
        kernel
            .differential_detect(&mut state().unwrap(), x, &mut out)
            .unwrap();
        assert_eq!(bit_exact(&out, want), None, "{label} {name}");
        for k in 0..20 {
            // Whole steps of the lanes.
            let max = if width == 1 { 1 + 97 * k } else { 1 + k % 3 };
            let plan = ChunkPlan::new(SEED + k as u64, max);
            let mut st = state().unwrap();
            out.fill(C32::default());
            for r in ranges(&plan, x.len() / width) {
                let r = r.start * width..r.end * width;
                kernel
                    .differential_detect(&mut st, &x[r.clone()], &mut out[r])
                    .unwrap();
            }
            assert_eq!(bit_exact(&out, want), None, "{label} {name} {plan:?}");
        }
    }
}

#[test]
fn differential_detect_matches_the_model() {
    check_differential(&Sdrk, "sdrk");
    check_differential(&Scalar, "scalar");
    check_differential(&Reference, "reference");
}

fn check_sum<T, K>(kernel: &K, c: &GoldenCase, x: &[T], want: &[T], label: &str)
where
    T: Sample,
    K: MovingSum<T>,
{
    let (length, d) = (size(c, "length"), size(c, "decimation"));
    let x = x.repeat(size(c, "input_repeat"));
    assert_eq!(x.len(), size(c, "samples"));
    for k in 0..21 {
        // The first run is whole.
        let plan = ChunkPlan::new(SEED + k as u64, if k == 0 { x.len() } else { 499 * k });
        let zeros = vec![T::ZERO; length];
        let mut st = MovingSumState::new(length, MovingSumOutput::Sum, d, zeros).unwrap();
        let mut out = vec![T::ZERO; want.len()];
        let mut n = 0;
        for r in ranges(&plan, x.len()) {
            let p = kernel
                .moving_sum(&mut st, &x[r.clone()], &mut out[n..])
                .unwrap();
            assert_eq!(p.consumed, r.len());
            n += p.produced;
        }
        assert_eq!(n, want.len());
        assert_eq!(bit_exact(&out, want), None, "{label} {} {plan:?}", c.case);
    }
}

#[test]
fn moving_sum_matches_the_model() {
    let names = golden::list("moving_sum").unwrap();
    assert_eq!(names, ["c32_l504", "f32_l2656", "f32_l504"]);
    for name in names {
        let c = golden::load("moving_sum", &name).unwrap();
        assert_eq!(c.tolerance, Tolerance::BitExact);
        if name.starts_with("c32") {
            let (x, want) = (cf32(&c, "input"), cf32(&c, "expected"));
            check_sum(&Sdrk, &c, x, want, "sdrk");
            check_sum(&Scalar, &c, x, want, "scalar");
            check_sum(&Reference, &c, x, want, "reference");
        } else {
            let (x, want) = (f32s(&c, "input"), f32s(&c, "expected"));
            check_sum(&Sdrk, &c, x, want, "sdrk");
            check_sum(&Scalar, &c, x, want, "scalar");
            check_sum(&Reference, &c, x, want, "reference");
        }
    }
}

#[test]
fn subcarrier_demap_matches_the_table_of_dab_mode_1() {
    let c = golden::load("subcarrier_demap", "dab_mode1").unwrap();
    assert_eq!(c.tolerance, Tolerance::BitExact);
    let (carrier, lane) = (i32s(&c, "carrier"), i32s(&c, "lane"));
    let i = sdrk_proto::dab::MODE_I.interleaving;
    let mut p = 0;
    let mut carriers = Vec::new();
    for _ in 0..i.modulus {
        if (i.keep_min..=i.keep_max).contains(&p) && p != i.skip {
            carriers.push(p.cast_signed() - i.modulus.cast_signed() / 2);
        }
        p = (i.a * p + i.c) % i.modulus;
    }
    assert_eq!(carriers, carrier);
    let n = size(&c, "fft_size");
    let lanes: Vec<i32> = carrier.iter().map(|k| k.rem_euclid(2048)).collect();
    assert_eq!(lanes, lane);
    let (x, want) = (cf32(&c, "input"), cf32(&c, "expected"));
    let steps = size(&c, "steps");
    let mut block =
        SubcarrierDemapBlock::new(&dab::subcarrier_demap(), n, &mut VecStorage).unwrap();
    let tags = vec![0; steps];
    let mut out = vec![C32::default(); want.len()];
    let mut packets = vec![Packet::default(); steps];
    let p = block
        .process(
            LanesRef::new(x, &tags, n).unwrap(),
            (&mut out, &mut packets),
        )
        .unwrap();
    assert_eq!((p.consumed, p.produced), (steps, want.len()));
    assert_eq!(bit_exact(&out, want), None);
}

#[test]
fn symbol_demap_matches_the_planar_order() {
    let c = golden::load("symbol_demap", "qpsk_planar").unwrap();
    assert_eq!(c.tolerance, Tolerance::BitExact);
    assert_eq!(c.param_str("constellation").unwrap(), "qpsk");
    assert_eq!(c.param_str("bit_order").unwrap(), "planar");
    let (x, want) = (cf32(&c, "input"), f32s(&c, "expected"));
    let cfg = SymbolDemapConfig {
        constellation: SymbolDemapConstellation::Qpsk,
        scale: c.param_f64("scale").unwrap(),
        bit_order: BitOrder::Planar,
        planar_block: size(&c, "planar_block"),
        invert: true,
    };
    let rate = Rate::hz(1000).unwrap();
    for k in 0..20 {
        let mut block = SymbolDemapBlock::<C32, _>::new(&cfg, rate, &mut VecStorage).unwrap();
        let mut sizes = ChunkPlan::new(SEED + k as u64, 1 + 170 * k).sizes();
        let mut out = vec![0.0f32; want.len()];
        // The whole input first.
        let (mut at, mut n) = (0, 0);
        while n < want.len() {
            let len = if k == 0 {
                x.len()
            } else {
                sizes.next().unwrap()
            };
            let end = (at + len).min(x.len());
            let p = block.process(&x[at..end], &mut out[n..]).unwrap();
            assert!(p.consumed + p.produced > 0 || end < x.len());
            at += p.consumed;
            n += p.produced;
        }
        assert_eq!(bit_exact(&out, want), None, "{k}");
    }
}

/// The model of a whole receiver.
struct Dab {
    case: GoldenCase,
    /// The useful parts of the pool, `raw / 32768`.
    pool: Vec<C32>,
    order: Vec<usize>,
    /// The transmitted bits.
    bits: Vec<bool>,
}

impl Dab {
    fn load() -> Self {
        let case = golden::load("ofdm_demod", "dab_mode1").unwrap();
        let Array::CI16(raw) = case.array("symbols").unwrap() else {
            panic!("symbols must be ci16");
        };
        let scaled = |v: i16| f32::from(v) / 32768.0;
        let pool = raw
            .iter()
            .map(|v| C32::new(scaled(v.re.0), scaled(v.im.0)))
            .collect();
        let order = u8s(&case, "order")
            .iter()
            .map(|o| usize::from(*o))
            .collect();
        let bits = u8s(&case, "bits")
            .iter()
            .flat_map(|b| (0..8).rev().map(move |i| b >> i & 1 == 1))
            .collect();
        Self {
            case,
            pool,
            order,
            bits,
        }
    }

    /// The samples of all frames.
    fn samples(&self) -> Vec<C32> {
        let c = &self.case;
        let mut x = Vec::with_capacity(size(c, "samples"));
        for frame in self.order.chunks(size(c, "symbols_per_frame")) {
            x.resize(x.len() + size(c, "null_len"), C32::default());
            for s in frame {
                let symbol = &self.pool[s * 2048..][..2048];
                x.extend_from_slice(&symbol[2048 - size(c, "guard_len")..]);
                x.extend_from_slice(symbol);
            }
        }
        assert_eq!(x.len(), size(c, "samples"));
        x
    }

    /// Checks the first soft bits: every hard decision, and the values of the model.
    fn check(&self, soft: &[f32], label: &str) {
        for (i, (s, b)) in soft.iter().zip(&self.bits).enumerate() {
            assert_eq!(*s > 0.0, *b, "{label}: bit {i}");
        }
        let Array::F64(want) = self.case.array("expected").unwrap() else {
            panic!("expected must be f64");
        };
        let Tolerance::Snr { min_db, .. } = self.case.tolerance else {
            panic!("a tolerance case");
        };
        let (mut signal, mut error) = (0.0, 0.0);
        let stride = size(&self.case, "soft_stride");
        for (s, w) in soft.iter().step_by(stride).zip(want) {
            signal += w * w;
            error += (f64::from(*s) - w).powi(2);
        }
        let snr = 10.0 * (signal / error).log10();
        assert!(snr >= min_db, "{label}: {snr} dB");
    }

    /// The soft bits of the first `symbols` symbols of every frame through the kernels of `K`.
    fn kernels<K: DifferentialDetect<C32>>(
        &self,
        kernel: &K,
        transform: impl Fn(&[C32], &mut [C32]),
        frames: usize,
        symbols: usize,
    ) -> Vec<f32> {
        let mut spectra = vec![None; self.pool.len() / 2048];
        let lanes = golden::load("subcarrier_demap", "dab_mode1").unwrap();
        let lanes: Vec<usize> = i32s(&lanes, "lane").iter().map(|l| *l as usize).collect();
        let mut soft = Vec::new();
        for frame in self
            .order
            .chunks(size(&self.case, "symbols_per_frame"))
            .take(frames)
        {
            let mut st = DifferentialState::new(1, 2048, vec![C32::default(); 2048]).unwrap();
            let mut y = vec![C32::default(); 2048];
            for (l, s) in frame.iter().take(symbols).enumerate() {
                let spectrum = spectra[*s].get_or_insert_with(|| {
                    let mut f = vec![C32::default(); 2048];
                    transform(&self.pool[s * 2048..][..2048], &mut f);
                    f
                });
                kernel
                    .differential_detect(&mut st, spectrum, &mut y)
                    .unwrap();
                if l > 0 {
                    let r = -core::f32::consts::SQRT_2;
                    soft.extend(lanes.iter().map(|k| r * y[*k].re));
                    soft.extend(lanes.iter().map(|k| r * y[*k].im));
                }
            }
        }
        soft
    }
}

/// The kernel `fft` of `K` out of place.
fn fft<K: Fft<C32>>(kernel: &K) -> impl Fn(&[C32], &mut [C32]) {
    let plan = FftPlan::<C32, _>::new(2048, vec![C32::default(); 1024]).unwrap();
    move |x, y| {
        y.copy_from_slice(x);
        kernel
            .fft(&plan, y, Direction::Forward, Scaling::Default)
            .unwrap();
    }
}

#[test]
fn ofdm_demod_matches_the_model_of_dab_mode_1() {
    let dab = Dab::load();
    let x = dab.samples();
    let n = size(&dab.case, "soft_bits");
    let mut block = OfdmDemodBlock::new(
        &dab::ofdm_demod(),
        Rate::hz(2_048_000).unwrap(),
        &mut VecStorage,
    )
    .unwrap();
    let mut soft = vec![0.0f32; n];
    let mut packets = [Packet::default(); 4];
    let p = block.process(&x, (&mut soft, &mut packets)).unwrap();
    assert_eq!((p.consumed, p.produced), (x.len(), n));
    let tags: Vec<_> = packets[..block.produced_packets()]
        .iter()
        .map(|p| (p.index, p.data().to_vec()))
        .collect();
    let tag = vec![1, 0, 0, 0x80];
    assert_eq!(tags, [(0, tag.clone()), (n as u64 / 2, tag)]);
    dab.check(&soft, "block");

    for (label, soft) in [
        ("sdrk", dab.kernels(&Sdrk, fft(&Sdrk), 2, 76)),
        ("scalar", dab.kernels(&Scalar, fft(&Scalar), 2, 76)),
    ] {
        assert_eq!(soft.len(), n);
        dab.check(&soft, label);
    }
    let dft = |x: &[C32], y: &mut [C32]| {
        Reference
            .dft(x, y, Direction::Forward, Scaling::Default)
            .unwrap();
    };
    let soft = dab.kernels(&Reference, dft, 1, 4);
    assert_eq!(soft.len(), 3 * 3072);
    dab.check(&soft, "reference");
}
