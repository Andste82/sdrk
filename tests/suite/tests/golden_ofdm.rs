//! Golden tests of the OFDM receiver and transmitter (`tests/golden/sdrk_golden/cases/ofdm.py`).
//!
//! The receiver:
//!
//! - The kernels `differential_detect` and `moving_sum` through the facade `Sdrk` (the SIMD level
//!   of the build), `Scalar` and `Reference`, bit for bit, whole and in 20 chunk plans (seed 937).
//! - `subcarrier_demap/dab_mode1` and `symbol_demap/qpsk_planar` through their blocks, bit for bit;
//!   the carriers of the model equal the recursion of `sdrk_proto::dab`.
//! - `ofdm_demod/dab_mode1` through the block and through the kernels `fft` and
//!   `differential_detect` of `Sdrk` and `Scalar`: the soft bits within the tolerance of the case,
//!   the hard decisions exact. `Reference` runs the first four symbols, since its transform is the
//!   plain sum.
//!
//! The transmitter:
//!
//! - The kernel `differential_encode` through `Sdrk`, `Scalar` and `Reference`, bit for bit, whole
//!   and in 20 chunk plans (seed 998), with the tags of the frames.
//! - `subcarrier_map/dab_mode1` through its block, `from_lanes/dab_mode1` and
//!   `/dab_mode1_window32` through the block and through the kernels `window` and `add` of the
//!   three implementations, bit for bit.
//! - `ofdm_mod/dab_mode1` through the block and through the kernels `differential_encode` and `fft`
//!   of `Sdrk` and `Scalar` within the tolerance of the case; `Reference` runs the first four
//!   symbols.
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
    BitOrder, Block, FromLanesBlock, FromLanesConfig, LanesMut, LanesRef, OfdmDemodBlock,
    OfdmModBlock, Packet, SubcarrierDemapBlock, SubcarrierMapBlock, SymbolDemapBlock,
    SymbolDemapConfig, SymbolDemapConstellation,
};
use sdrk_core::kernels::differential::{DifferentialDetect, DifferentialState};
use sdrk_core::kernels::differential_encode::{
    DifferentialEncode, DifferentialEncodeState, FRAME_START,
};
use sdrk_core::kernels::fft::{Direction, Fft, FftPlan, Scaling};
use sdrk_core::kernels::math::Add;
use sdrk_core::kernels::moving_sum::{MovingSum, MovingSumOutput, MovingSumState};
use sdrk_core::kernels::spectrum::Window;
use sdrk_core::{Reference, Sample};
use sdrk_kernels::{C32, Rate, Sdrk};
use sdrk_kernels_scalar::Scalar;
use sdrk_suite::VecStorage;
use sdrk_testkit::golden::{self, Array, GoldenCase, Tolerance};
use sdrk_testkit::{ChunkPlan, bit_exact};

const SEED: u64 = 937;
/// The seed of the chunk plans of the transmitter.
const TRANSMIT_SEED: u64 = 998;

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

/// The kernel `fft` of `K` out of place, the inverse with the factor 1/N.
fn fft<K: Fft<C32>>(kernel: &K, direction: Direction) -> impl Fn(&[C32], &mut [C32]) {
    let plan = FftPlan::<C32, _>::new(2048, vec![C32::default(); 1024]).unwrap();
    move |x, y| {
        y.copy_from_slice(x);
        kernel.fft(&plan, y, direction, Scaling::Default).unwrap();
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
        (
            "sdrk",
            dab.kernels(&Sdrk, fft(&Sdrk, Direction::Forward), 2, 76),
        ),
        (
            "scalar",
            dab.kernels(&Scalar, fft(&Scalar, Direction::Forward), 2, 76),
        ),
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

/// The tags of `steps` steps in frames of `frame`.
fn frame_tags(steps: usize, frame: usize) -> Vec<u32> {
    (0..steps)
        .map(|n| match n % frame {
            0 => FRAME_START,
            i => i as u32,
        })
        .collect()
}

fn check_encode<K: DifferentialEncode<C32>>(kernel: &K, label: &str) {
    let names = golden::list("differential_encode").unwrap();
    assert_eq!(names, ["lanes_ones", "lanes_reference"]);
    for name in names {
        let c = golden::load("differential_encode", &name).unwrap();
        assert_eq!(c.tolerance, Tolerance::BitExact);
        let (x, want) = (cf32(&c, "input"), cf32(&c, "expected"));
        let (width, frame) = (size(&c, "width"), size(&c, "steps_per_frame"));
        let steps = frame * size(&c, "frames");
        assert_eq!(x.len(), width * steps);
        let tags = frame_tags(steps, frame);
        let state = || {
            let last = vec![C32::default(); width];
            if name == "lanes_ones" {
                DifferentialEncodeState::new(width, last).unwrap()
            } else {
                let start = cf32(&c, "reference").to_vec();
                DifferentialEncodeState::with_start(width, start, last).unwrap()
            }
        };
        for k in 0..21 {
            // The first run is whole.
            let max = if k == 0 { steps } else { 1 + k % 7 };
            let plan = ChunkPlan::new(TRANSMIT_SEED + k as u64, max);
            let chunks = if k == 0 {
                core::iter::once(0..steps).collect()
            } else {
                ranges(&plan, steps)
            };
            let mut st = state();
            let mut out = vec![C32::default(); x.len()];
            for r in chunks {
                let values = r.start * width..r.end * width;
                kernel
                    .differential_encode(&mut st, &tags[r], &x[values.clone()], &mut out[values])
                    .unwrap();
            }
            assert_eq!(bit_exact(&out, want), None, "{label} {name} {plan:?}");
            assert_eq!(bit_exact(st.last(), &want[x.len() - width..]), None);
        }
    }
}

#[test]
fn differential_encode_matches_the_model() {
    check_encode(&Sdrk, "sdrk");
    check_encode(&Scalar, "scalar");
    check_encode(&Reference, "reference");
}

#[test]
fn subcarrier_map_matches_the_table_of_dab_mode_1() {
    let c = golden::load("subcarrier_map", "dab_mode1").unwrap();
    assert_eq!(c.tolerance, Tolerance::BitExact);
    // The scatter and the gather have one table.
    let demap = golden::load("subcarrier_demap", "dab_mode1").unwrap();
    assert_eq!(i32s(&c, "lane"), i32s(&demap, "lane"));
    let (x, want) = (cf32(&c, "input"), cf32(&c, "expected"));
    let (n, steps) = (size(&c, "fft_size"), size(&c, "steps"));
    let mut block = SubcarrierMapBlock::new(&dab::subcarrier_map(), &mut VecStorage).unwrap();
    let (mut out, mut tags) = (vec![C32::default(); want.len()], vec![0; steps]);
    let p = block
        .process(x, LanesMut::new(&mut out, &mut tags, n).unwrap())
        .unwrap();
    assert_eq!((p.consumed, p.produced), (x.len(), steps));
    assert_eq!(bit_exact(&out, want), None);
    assert_eq!(tags, [FRAME_START, 1]);
}

/// The symbols of a `from_lanes` case.
struct Symbols {
    case: GoldenCase,
    steps: Vec<C32>,
    count: usize,
}

impl Symbols {
    fn load(name: &str) -> Self {
        let case = golden::load("from_lanes", name).unwrap();
        assert_eq!(case.tolerance, Tolerance::BitExact);
        let pool = cf32(&case, "symbols");
        let order = u8s(&case, "order");
        let steps = order
            .iter()
            .flat_map(|s| &pool[usize::from(*s) * 2048..][..2048])
            .copied()
            .collect();
        let count = order.len();
        assert_eq!(count, size(&case, "steps"));
        Self { case, steps, count }
    }

    /// Checks the stored sections of the output.
    fn check(&self, y: &[C32], label: &str) {
        assert_eq!(y.len(), size(&self.case, "samples"), "{label}");
        let mut want = cf32(&self.case, "expected");
        let sections = i32s(&self.case, "section_start")
            .iter()
            .zip(i32s(&self.case, "section_len"));
        for (start, len) in sections {
            let (section, rest) = want.split_at(*len as usize);
            let got = &y[*start as usize..][..section.len()];
            assert_eq!(bit_exact(got, section), None, "{label}: section {start}");
            want = rest;
        }
        assert_eq!(want.len(), 0);
    }

    /// The symbols with the edges of `window` and `add` of `K`.
    fn kernels<K: Window<C32> + Add<C32>>(&self, kernel: &K) -> Vec<C32> {
        let c = &self.case;
        let (guard, null) = (size(c, "guard_len"), size(c, "null_len"));
        let taper = match size(c, "window_len") {
            0 => &[],
            _ => f32s(c, "taper"),
        };
        let w = taper.len();
        assert_eq!(w, size(c, "window_len"));
        let reverse: Vec<f32> = taper.iter().rev().copied().collect();
        let zero = vec![C32::default(); w];
        // The falling edge of the symbol before, or silence.
        let mut tail = zero.clone();
        let mut y = Vec::with_capacity(size(c, "samples"));
        for (n, step) in self.steps.chunks(2048).enumerate() {
            if n.is_multiple_of(size(c, "symbols_per_frame")) {
                y.extend_from_slice(&tail);
                y.resize(y.len() + null - w, C32::default());
                tail.clone_from(&zero);
            }
            let prefix = &step[2048 - guard..];
            let mut rise = zero.clone();
            kernel.window(&prefix[..w], &mut rise, taper).unwrap();
            let mut edge = rise.clone();
            // Behind silence the rising edge stands alone.
            if n % size(c, "symbols_per_frame") > 0 {
                kernel.add(&tail, &rise, &mut edge).unwrap();
            }
            y.extend_from_slice(&edge);
            y.extend_from_slice(&prefix[w..]);
            y.extend_from_slice(step);
            kernel.window(&step[..w], &mut tail, &reverse).unwrap();
        }
        y
    }
}

#[test]
fn from_lanes_matches_the_model_with_and_without_a_window() {
    let names = golden::list("from_lanes").unwrap();
    assert_eq!(names, ["dab_mode1", "dab_mode1_window32"]);
    for name in names {
        let symbols = Symbols::load(&name);
        let cfg = FromLanesConfig {
            window_len: size(&symbols.case, "window_len"),
            ..dab::from_lanes()
        };
        let mut block = FromLanesBlock::new(&cfg, &mut VecStorage).unwrap();
        let mut y = vec![C32::default(); size(&symbols.case, "samples")];
        let tags = frame_tags(symbols.count, 76);
        let p = block
            .process(LanesRef::new(&symbols.steps, &tags, 2048).unwrap(), &mut y)
            .unwrap();
        assert_eq!((p.consumed, p.produced), (symbols.count, y.len()));
        symbols.check(&y, &format!("{name} block"));
        symbols.check(&symbols.kernels(&Sdrk), &format!("{name} sdrk"));
        symbols.check(&symbols.kernels(&Scalar), &format!("{name} scalar"));
        symbols.check(&symbols.kernels(&Reference), &format!("{name} reference"));
    }
}

/// The model of a whole transmitter.
struct Transmitter {
    case: GoldenCase,
    /// 1.0 for bit 1.
    bits: Vec<f32>,
}

impl Transmitter {
    fn load() -> Self {
        let case = golden::load("ofdm_mod", "dab_mode1").unwrap();
        let bits: Vec<f32> = u8s(&case, "bits")
            .iter()
            .flat_map(|b| (0..8).rev().map(move |i| f32::from(b >> i & 1)))
            .collect();
        assert_eq!(bits.len(), size(&case, "soft_bits"));
        Self { case, bits }
    }

    /// Checks the first samples against the stored ones.
    fn check(&self, y: &[C32], label: &str) {
        let Array::CF64(want) = self.case.array("expected").unwrap() else {
            panic!("expected must be cf64");
        };
        let Tolerance::Snr { min_db, .. } = self.case.tolerance else {
            panic!("a tolerance case");
        };
        assert_eq!(size(&self.case, "sample_offset"), 0);
        let (mut signal, mut error) = (0.0, 0.0);
        for (y, w) in y
            .iter()
            .step_by(size(&self.case, "sample_stride"))
            .zip(want)
        {
            signal += w.norm_sqr();
            error += (f64::from(y.re) - w.re).powi(2) + (f64::from(y.im) - w.im).powi(2);
        }
        let snr = 10.0 * (signal / error).log10();
        assert!(snr >= min_db, "{label}: {snr} dB");
    }

    /// The first `symbols` symbols of the first `frames` frames through the kernels of `K`, the
    /// null symbol in front of each.
    fn kernels<K: DifferentialEncode<C32>>(
        &self,
        kernel: &K,
        inverse: impl Fn(&[C32], &mut [C32]),
        frames: usize,
        symbols: usize,
    ) -> Vec<C32> {
        let c = &self.case;
        let table = golden::load("subcarrier_map", "dab_mode1").unwrap();
        let lanes: Vec<usize> = i32s(&table, "lane").iter().map(|l| *l as usize).collect();
        let k = lanes.len();
        let guard = size(c, "guard_len");
        let level = |bit: f32| {
            let r = core::f32::consts::FRAC_1_SQRT_2;
            if bit > 0.0 { -r } else { r }
        };
        let start = dab::differential_mod().reference;
        let mut st =
            DifferentialEncodeState::with_start(2048, start.to_vec(), start.to_vec()).unwrap();
        let mut y = Vec::new();
        let write = |step: &[C32], y: &mut Vec<C32>| {
            let mut u = vec![C32::default(); 2048];
            inverse(step, &mut u);
            y.extend_from_slice(&u[2048 - guard..]);
            y.extend_from_slice(&u);
        };
        for frame in self.bits.chunks(75 * 2 * k).take(frames) {
            y.resize(y.len() + size(c, "null_len"), C32::default());
            write(start, &mut y);
            for (l, bits) in frame.chunks(2 * k).take(symbols - 1).enumerate() {
                let mut step = vec![C32::default(); 2048];
                for (n, lane) in lanes.iter().enumerate() {
                    step[*lane] = C32::new(level(bits[n]), level(bits[k + n]));
                }
                let tag = [if l == 0 { FRAME_START } else { l as u32 }];
                let mut out = vec![C32::default(); 2048];
                kernel
                    .differential_encode(&mut st, &tag, &step, &mut out)
                    .unwrap();
                write(&out, &mut y);
            }
        }
        y
    }
}

#[test]
fn ofdm_mod_matches_the_model_of_dab_mode_1() {
    let tx = Transmitter::load();
    let samples = size(&tx.case, "samples");
    let rate = Rate::hz(2_400_000).unwrap();
    let mut block = OfdmModBlock::new(&dab::ofdm_mod(), rate, &mut VecStorage).unwrap();
    let mut y = vec![C32::default(); samples];
    let p = block.process(&tx.bits, &mut y).unwrap();
    assert_eq!((p.consumed, p.produced), (tx.bits.len(), samples));
    tx.check(&y, "block");

    for (label, y) in [
        (
            "sdrk",
            tx.kernels(&Sdrk, fft(&Sdrk, Direction::Inverse), 2, 76),
        ),
        (
            "scalar",
            tx.kernels(&Scalar, fft(&Scalar, Direction::Inverse), 2, 76),
        ),
    ] {
        assert_eq!(y.len(), samples);
        tx.check(&y, label);
    }
    let dft = |x: &[C32], y: &mut [C32]| {
        Reference
            .dft(x, y, Direction::Inverse, Scaling::Default)
            .unwrap();
    };
    let y = tx.kernels(&Reference, dft, 1, 4);
    assert_eq!(y.len(), 2656 + 4 * 2552);
    tx.check(&y, "reference");
}
