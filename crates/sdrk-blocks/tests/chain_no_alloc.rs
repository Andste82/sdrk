//! `Chain::process` never allocates: a counting global allocator watches 1000 calls.
//!
//! `GlobalAlloc` is an unsafe trait, so this test opts out of the crate-wide ban on unsafe code.
#![allow(
    unsafe_code,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::large_stack_arrays,
    clippy::large_stack_frames,
    clippy::range_plus_one
)]

mod common;
#[path = "common/dab.rs"]
mod dab;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::{Aligned, rate};
use sdrk_blocks::{
    ArenaStorage, Block, Chain, ConvertBlock, ConvertConfig, DdcBlock, DdcConfig,
    DifferentialModBlock, FftBlock, FftConfig, FmDemodBlock, FmDemodConfig, FrameOut,
    FromLanesBlock, IfftBlock, IfftConfig, LanesMut, LanesRef, MovingSumBlock, MovingSumConfig,
    OfdmDemodBlock, OfdmModBlock, Packet, ParamValue, SpectrumBlock, SpectrumConfig,
    SubcarrierDemapBlock, SubcarrierMapBlock, SymbolDemapBlock, SymbolMapBlock, ToLanesBlock,
    chain,
};
use sdrk_kernels::{C32, CQ15};

thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static ON: Cell<bool> = const { Cell::new(false) };
}

struct Counting;

fn note() {
    let _ = ON.try_with(|on| {
        if on.get() {
            let _ = COUNT.try_with(|c| c.set(c.get() + 1));
        }
    });
}

// SAFETY: every call is forwarded unchanged to the system allocator; the bookkeeping only
// touches thread-local `Cell`s and never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        // SAFETY: same contract as the caller's.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn count_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
    COUNT.with(|c| c.set(0));
    ON.with(|on| on.set(true));
    let r = f();
    ON.with(|on| on.set(false));
    (r, COUNT.with(Cell::get))
}

#[test]
fn process_set_param_and_reset_do_not_allocate() {
    let mut mem = Aligned::new(1 << 16);
    let mut arena = ArenaStorage::new(mem.bytes(1 << 16));
    let mut rx = build_receiver(&mut arena).unwrap();
    let bytes: Vec<u8> = (0..4096u32).map(|i| (i * 7 % 251) as u8).collect();
    let mut audio = vec![0.0f32; 512];
    // warm up outside the measurement
    rx.process(&bytes, &mut audio).unwrap();

    let (produced, allocations) = count_allocations(|| {
        let mut produced = 0;
        for i in 0..1000usize {
            let start = (i * 13) % 512;
            let end = start + 1 + (i * 37) % 3000;
            produced += rx
                .process(&bytes[start..end], &mut audio[..1 + i % 500])
                .unwrap()
                .produced;
            if i % 100 == 0 {
                rx.set_param("1.0.frequency_hz", ParamValue::F64(5_000.0 + i as f64))
                    .unwrap();
            }
            if i % 250 == 249 {
                rx.reset();
            }
        }
        produced
    });
    assert!(produced > 1000, "{produced}");
    assert_eq!(allocations, 0);
}

fn build_receiver<'a>(
    arena: &mut ArenaStorage<'a>,
) -> Result<impl Block<In = u8, Out = f32> + 'a, sdrk_blocks::Error> {
    let conv = ConvertBlock::<C32, _>::new(&ConvertConfig::default(), rate(240_000), arena)?;
    let ddc = DdcBlock::<C32, _>::new(
        &DdcConfig {
            frequency_hz: 10_000.0,
            decimation: 4,
            max_chunk: 64,
            ..DdcConfig::default()
        },
        rate(240_000),
        arena,
    )?;
    let fm = FmDemodBlock::<C32, _>::new(&FmDemodConfig::default(), rate(60_000), arena)?;
    Ok(chain!(&mut *arena, 64; conv, ddc, fm))
}

#[test]
fn a_chain_into_a_frame_block_does_not_allocate() {
    let mut mem = Aligned::new(1 << 16);
    let mut arena = ArenaStorage::new(mem.bytes(1 << 16));
    let conv =
        ConvertBlock::<CQ15, _>::new(&ConvertConfig::default(), rate(48_000), &mut arena).unwrap();
    let spec = SpectrumBlock::<CQ15, _>::new(
        &SpectrumConfig {
            fft_size: 64,
            ..SpectrumConfig::default()
        },
        rate(48_000),
        &mut arena,
    )
    .unwrap();
    let mut c: Chain<_, _, ArenaStorage<'_>> = Chain::new(conv, spec, 128, &mut arena).unwrap();
    let bytes: Vec<u8> = (0..2048u32).map(|i| (i * 11 % 253) as u8).collect();
    let mut frame = vec![0.0f32; c.frame_len()];
    let (frames, allocations) = count_allocations(|| {
        let mut frames = 0;
        for _ in 0..200 {
            let mut pending = &bytes[..];
            loop {
                let mut meta = None;
                let p = c
                    .process(
                        pending,
                        FrameOut {
                            values: &mut frame,
                            meta: &mut meta,
                        },
                    )
                    .unwrap();
                frames += usize::from(meta.is_some());
                pending = &pending[p.consumed..];
                if meta.is_none() && p.consumed == 0 {
                    break;
                }
            }
        }
        frames
    });
    assert!(frames > 100);
    assert_eq!(allocations, 0);
}

#[test]
fn ofdm_demod_and_moving_sum_do_not_allocate() {
    let cfg = dab::ofdm_demod();
    let fs = rate(2_048_000);
    let len = OfdmDemodBlock::<ArenaStorage<'_>>::storage_bytes(&cfg).unwrap() + (504 * 8);
    let mut mem = Aligned::new(len);
    let mut arena = ArenaStorage::new(mem.bytes(len));
    let mut demod = OfdmDemodBlock::new(&cfg, fs, &mut arena).unwrap();
    let window = MovingSumConfig {
        length: 504,
        ..MovingSumConfig::default()
    };
    let mut sum = MovingSumBlock::<C32, _>::new(&window, &mut arena).unwrap();
    let input = vec![C32::new(0.5, -0.5); 4000];
    let mut sums = vec![C32::default(); 4000];
    let mut bits = vec![0.0f32; 7000];
    let mut packets = [Packet::default(); 2];
    let (produced, allocations) = count_allocations(|| {
        let mut produced = 0;
        for i in 0..400usize {
            let end = 1 + (i * 37) % 4000;
            sum.process(&input[..end], &mut sums).unwrap();
            let p = demod
                .process(&sums[..end], (&mut bits, &mut packets))
                .unwrap();
            produced += p.produced;
            if i % 100 == 99 {
                let start = i64::try_from(demod.position()).unwrap() + 50;
                demod
                    .set_param("frame_start", ParamValue::I64(start))
                    .unwrap();
            }
        }
        demod.reset();
        sum.reset();
        produced
    });
    assert!(produced > 100_000, "{produced}");
    assert_eq!(allocations, 0);
}

#[test]
fn the_symbols_of_ofdm_do_not_allocate() {
    let mut mem = Aligned::new(1 << 16);
    let mut arena = ArenaStorage::new(mem.bytes(1 << 16));
    let mut cut = ToLanesBlock::new(&dab::to_lanes(), &mut arena).unwrap();
    let mut fft = FftBlock::new(&FftConfig::default(), 2048, &mut arena).unwrap();
    let mut gather = SubcarrierDemapBlock::new(&dab::subcarrier_demap(), 2048, &mut arena).unwrap();
    let mut demap =
        SymbolDemapBlock::<C32, _>::new(&dab::symbol_demap(), rate(1000), &mut arena).unwrap();
    let input = vec![C32::new(0.5, -0.5); 4000];
    let (mut a, mut b) = (vec![C32::default(); 4096], vec![C32::default(); 4096]);
    let (mut tags_a, mut tags_b) = ([0; 2], [0; 2]);
    let mut carriers = vec![C32::default(); 3072];
    let mut bits = vec![0.0f32; 6144];
    let mut packets = [Packet::default(); 2];
    let (produced, allocations) = count_allocations(|| {
        let mut produced = 0;
        for i in 0..400usize {
            let end = 1 + (i * 37) % 4000;
            let out = LanesMut::new(&mut a, &mut tags_a, 2048).unwrap();
            let steps = cut.process(&input[..end], out).unwrap().produced;
            let step = LanesRef::new(&a[..steps * 2048], &tags_a[..steps], 2048).unwrap();
            let out = LanesMut::new(&mut b, &mut tags_b, 2048).unwrap();
            fft.process(step, out).unwrap();
            let step = LanesRef::new(&b[..steps * 2048], &tags_b[..steps], 2048).unwrap();
            let n = gather
                .process(step, (&mut carriers, &mut packets))
                .unwrap()
                .produced;
            produced += demap.process(&carriers[..n], &mut bits).unwrap().produced;
            if i % 100 == 99 {
                let start = i64::try_from(cut.position()).unwrap() + 50;
                cut.set_param("frame_start", ParamValue::I64(start))
                    .unwrap();
            }
        }
        cut.reset();
        gather.reset();
        demap.reset();
        produced
    });
    assert!(produced > 100_000, "{produced}");
    assert_eq!(allocations, 0);
}

/// The transmit side of the symbols, without and with a window on the edges.
#[test]
fn the_transmit_side_of_ofdm_does_not_allocate() {
    let mut mem = Aligned::new(1 << 16);
    let mut arena = ArenaStorage::new(mem.bytes(1 << 16));
    let mut map = SymbolMapBlock::new(&dab::symbol_map(), rate(2000), &mut arena).unwrap();
    let mut scatter = SubcarrierMapBlock::new(&dab::subcarrier_map(), &mut arena).unwrap();
    let mut ifft = IfftBlock::new(&IfftConfig::default(), 2048, &mut arena).unwrap();
    let mut plain = FromLanesBlock::new(&dab::from_lanes(), &mut arena).unwrap();
    let window = sdrk_blocks::FromLanesConfig {
        window_len: 200,
        ..dab::from_lanes()
    };
    let mut edges = FromLanesBlock::new(&window, &mut arena).unwrap();
    let input: Vec<f32> = (0..3072u16).map(|i| f32::from(i % 3 % 2)).collect();
    let mut symbols = vec![C32::default(); 3072];
    let (mut a, mut b) = (vec![C32::default(); 4096], vec![C32::default(); 4096]);
    let (mut tags_a, mut tags_b) = ([0; 2], [0; 2]);
    let mut out = vec![C32::default(); 8192];
    let (produced, allocations) = count_allocations(|| {
        let mut produced = 0;
        for i in 0..400usize {
            let end = 1 + (i * 37) % 3072;
            let n = map.process(&input[..end], &mut symbols).unwrap().produced;
            let steps = LanesMut::new(&mut a, &mut tags_a, 2048).unwrap();
            let steps = scatter.process(&symbols[..n], steps).unwrap().produced;
            let step = LanesRef::new(&a[..steps * 2048], &tags_a[..steps], 2048).unwrap();
            let to = LanesMut::new(&mut b, &mut tags_b, 2048).unwrap();
            ifft.process(step, to).unwrap();
            let step = LanesRef::new(&b[..steps * 2048], &tags_b[..steps], 2048).unwrap();
            for block in [&mut plain, &mut edges] {
                produced += block.process(step, &mut out).unwrap().produced;
            }
        }
        map.reset();
        scatter.reset();
        plain.reset();
        edges.reset();
        produced
    });
    assert!(produced > 100_000, "{produced}");
    assert_eq!(allocations, 0);
}

/// The two blocks with a reference symbol in front of every frame.
#[test]
fn the_differential_transmit_side_of_ofdm_does_not_allocate() {
    let cfg = dab::ofdm_mod();
    let bytes = OfdmModBlock::<ArenaStorage<'_>>::storage_bytes(&cfg).unwrap() + 32 + 2 * 2048 * 8;
    let mut mem = Aligned::new(bytes);
    let mut arena = ArenaStorage::new(mem.bytes(bytes));
    let mut encode = DifferentialModBlock::new(&dab::differential_mod(), 2048, &mut arena).unwrap();
    let mut ofdm = OfdmModBlock::new(&cfg, rate(2_400_000), &mut arena).unwrap();
    let steps = vec![C32::new(0.0, 1.0); 3 * 2048];
    let (mut data, mut tags) = (vec![C32::default(); 5 * 2048], [0; 5]);
    let input: Vec<f32> = (0..5000u16).map(|i| f32::from(i % 3 % 2)).collect();
    let mut out = vec![C32::default(); 8192];
    let (produced, allocations) = count_allocations(|| {
        let mut produced = 0;
        for i in 0..200usize {
            let step = LanesRef::new(&steps, &[1, 0x8000_0000, 1], 2048).unwrap();
            let room = 1 + i % 5;
            let to = LanesMut::new(&mut data[..room * 2048], &mut tags[..room], 2048).unwrap();
            produced += encode.process(step, to).unwrap().produced;
            let end = 1 + (i * 37) % input.len();
            let room = (i * 531) % out.len();
            produced += ofdm
                .process(&input[..end], &mut out[..room])
                .unwrap()
                .produced;
        }
        encode.reset();
        ofdm.reset();
        produced
    });
    assert!(produced > 100_000, "{produced}");
    assert_eq!(allocations, 0);
}
