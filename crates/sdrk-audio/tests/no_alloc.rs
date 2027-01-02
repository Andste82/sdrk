//! After the buffer is made, neither the flow nor the thread of the device allocates (R063).
//!
//! The global allocator makes `unsafe` necessary: `GlobalAlloc` is an unsafe trait.
#![cfg(feature = "std")]
#![allow(unsafe_code)]
#![allow(clippy::unwrap_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use sdrk_audio::{
    AudioFormat, AudioSink, AudioSource, BufferConfig, BufferedSink, BufferedSource, Channels,
    DeviceFormat,
};
use sdrk_io::Rate;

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
fn a_running_buffer_does_not_allocate() {
    for live in [false, true] {
        let flow = AudioFormat {
            rate: Rate::hz(48_000).unwrap(),
            channels: Channels::Stereo,
        };
        let device = DeviceFormat {
            rate: Rate::hz(44_100).unwrap(),
            channels: 2,
            block: 441,
        };
        let config = BufferConfig {
            latency_ms: 20,
            live,
        };
        let (mut sink, mut render) = BufferedSink::new(flow, device, config).unwrap();
        let (mut source, mut capture) = BufferedSource::new(flow, device, config).unwrap();
        let (samples, mut out) = ([0.5; 960], [0.0; 882]);
        let mut back = [0.0; 960];
        let (moved, allocations) = count_allocations(|| {
            let mut moved = 0;
            for i in 0..2000 {
                // Every seventh write is left out: underruns too.
                if i % 7 > 0 {
                    moved += sink.write(&samples).unwrap();
                }
                render.fill(&mut out);
                capture.feed(&out);
                moved += source.read(&mut back).unwrap();
                while sink.poll_event().is_some() || source.poll_event().is_some() {}
            }
            moved
        });
        assert!(moved > 100_000, "{moved}");
        assert_eq!(allocations, 0, "live {live}");
    }
}
