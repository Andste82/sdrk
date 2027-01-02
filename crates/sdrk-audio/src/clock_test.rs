//! Runs of 30 minutes against a device whose clock is off, at a time that the test sets.
#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use std::format;
use std::vec;
use std::vec::Vec;

use sdrk_io::Rate;

use crate::{
    AudioEvent, AudioFormat, AudioSink, AudioSource, BufferConfig, BufferedSink, BufferedSource,
    Channels, DeviceFormat,
};

fn flow(rate: u32, channels: Channels) -> AudioFormat {
    AudioFormat {
        rate: Rate::hz(rate.into()).unwrap(),
        channels,
    }
}

fn device(rate: u32, channels: usize, block: usize) -> DeviceFormat {
    DeviceFormat {
        rate: Rate::hz(rate.into()).unwrap(),
        channels,
        block,
    }
}

/// What a run of 30 minutes shows behind its first minute.
struct Run {
    events: Vec<AudioEvent>,
    levels: (usize, usize),
    ppm: f64,
}

fn ns(at: f64) -> u64 {
    (at * 1e9) as u64
}

/// Calls `near` every `near_s` and `far` every `far_s` seconds in the order of time; `at` gets
/// the time after each call.
fn interleave(setup: Setup, near_s: f64, far_s: f64, mut call: impl FnMut(bool, f64)) {
    let (mut near, mut far) = (0u64, 0u64);
    loop {
        let late = near.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54;
        let late = late as f64 / 1024.0 * setup.jitter_s;
        let (a, b) = (near as f64 * near_s + late, far as f64 * far_s);
        if a.min(b) > setup.seconds {
            return;
        }
        if a <= b {
            call(true, a);
            near += 1;
        } else {
            call(false, b);
            far += 1;
        }
    }
}

/// The flow, the device and the time of a run.
#[derive(Clone, Copy, Debug)]
struct Setup {
    format: AudioFormat,
    dev: DeviceFormat,
    chunk: usize,
    latency_ms: u32,
    ppm: f64,
    seconds: f64,
    /// The flow is late by up to this, at random.
    jitter_s: f64,
}

fn sink_run(setup: Setup) -> Run {
    let Setup {
        format, dev, chunk, ..
    } = setup;
    let config = BufferConfig {
        latency_ms: setup.latency_ms,
        live: true,
    };
    let (mut sink, mut end) = BufferedSink::new(format, dev, config).unwrap();
    let input = vec![0.25; chunk * format.channels.count()];
    let mut out = vec![0.0; dev.block * dev.channels];
    let mut run = Run {
        events: Vec::new(),
        levels: (usize::MAX, 0),
        ppm: 0.0,
    };
    let flow_s = chunk as f64 / format.rate.as_f64();
    let device_s = dev.block as f64 / dev.rate.as_f64() / (1.0 + setup.ppm * 1e-6);
    interleave(setup, flow_s, device_s, |near, at| {
        if near {
            assert_eq!(sink.write_at(&input, ns(at)).unwrap(), chunk);
        } else {
            end.fill_at(&mut out, ns(at));
        }
        run.events.extend(std::iter::from_fn(|| sink.poll_event()));
        if at > 60.0 {
            let level = sink.level();
            run.levels = (run.levels.0.min(level), run.levels.1.max(level));
        }
    });
    run.ppm = sink.ppm();
    run
}

fn source_run(setup: Setup) -> Run {
    let Setup {
        format, dev, chunk, ..
    } = setup;
    let config = BufferConfig {
        latency_ms: setup.latency_ms,
        live: true,
    };
    let (mut source, mut end) = BufferedSource::new(format, dev, config).unwrap();
    let input = vec![0.25; dev.block * dev.channels];
    let mut out = vec![0.0; chunk * format.channels.count()];
    let mut run = Run {
        events: Vec::new(),
        levels: (usize::MAX, 0),
        ppm: 0.0,
    };
    let flow_s = chunk as f64 / format.rate.as_f64();
    let device_s = dev.block as f64 / dev.rate.as_f64() / (1.0 + setup.ppm * 1e-6);
    let mut started = false;
    interleave(setup, flow_s, device_s, |near, at| {
        if near {
            let n = source.read_at(&mut out, ns(at)).unwrap();
            started |= n > 0;
            assert!(n == chunk || !started, "{n} frames at {at} s");
        } else {
            end.feed_at(&input, ns(at));
        }
        run.events
            .extend(std::iter::from_fn(|| source.poll_event()));
        if at > 60.0 {
            let level = source.level();
            run.levels = (run.levels.0.min(level), run.levels.1.max(level));
        }
    });
    run.ppm = source.ppm();
    run
}

#[test]
fn clocks_that_differ_by_100_ppm_lose_nothing_in_30_minutes() {
    type Case = (bool, AudioFormat, DeviceFormat, usize);
    let cases: [Case; 4] = [
        (
            true,
            flow(48_000, Channels::Stereo),
            device(48_000, 2, 480),
            480,
        ),
        (
            true,
            flow(48_000, Channels::Mono),
            device(44_100, 2, 441),
            1024,
        ),
        (
            false,
            flow(48_000, Channels::Mono),
            device(48_000, 1, 480),
            480,
        ),
        (
            false,
            flow(32_000, Channels::Mono),
            device(44_100, 2, 441),
            777,
        ),
    ];
    // Each at 30 simulated minutes.
    std::thread::scope(|s| {
        for ((to_device, format, dev, chunk), ppm) in
            cases.into_iter().zip([-100.0, 100.0].into_iter().cycle())
        {
            s.spawn(move || {
                let run = if to_device { sink_run } else { source_run };
                let r = run(Setup {
                    format,
                    dev,
                    chunk,
                    latency_ms: 100,
                    ppm,
                    seconds: 1800.0,
                    jitter_s: 0.0,
                });
                // A faster device needs more output per input of a sink, and less of a source.
                let want = if to_device { ppm } else { -ppm };
                let name = format!("sink {to_device}, {dev:?}, {ppm} ppm");
                assert_eq!(r.events, [], "{name}");
                assert!((r.ppm - want).abs() < 5.0, "{name}: {}", r.ppm);
                let target = dev.rate.as_f64() * 0.1;
                assert!(r.levels.0 as f64 > 0.4 * target, "{name}: {:?}", r.levels);
                assert!((r.levels.1 as f64) < 1.6 * target, "{name}: {:?}", r.levels);
            });
        }
    });
}

/// Pieces near and beyond the latency, with a flow that is late by up to 2 ms.
#[test]
fn large_pieces_of_the_flow_lose_nothing() {
    let run = |to_device: bool, latency_ms, chunk, ppm| {
        let setup = Setup {
            format: flow(8_000, Channels::Mono),
            dev: device(8_000, 1, 80),
            chunk,
            latency_ms,
            ppm,
            seconds: 600.0,
            jitter_s: 0.002,
        };
        let r = if to_device {
            sink_run(setup)
        } else {
            source_run(setup)
        };
        assert_eq!(r.events, [], "sink {to_device}: {setup:?}");
    };
    std::thread::scope(|s| {
        for to_device in [true, false] {
            for latency_ms in [20, 50, 100] {
                s.spawn(move || {
                    // 5 to 500 ms.
                    for chunk in [40, 85, 171, 341, 800, 873, 1000, 2000, 4000] {
                        for ppm in [-50.0, 50.0] {
                            run(to_device, latency_ms, chunk, ppm);
                        }
                    }
                });
            }
        }
    });
}

/// After a stall of a second the latency is as before at once, not after minutes.
#[test]
fn a_stall_of_the_device_leaves_no_delay() {
    let (format, dev) = (flow(8_000, Channels::Mono), device(8_000, 1, 80));
    let (mut sink, mut end) = BufferedSink::new(format, dev, BufferConfig::default()).unwrap();
    let mut out = [0.0; 80];
    for i in 0..6000u64 {
        let now = i * 10_000_000;
        sink.write_at(&[0.5; 80], now).unwrap();
        if !(3000..3100).contains(&i) {
            end.fill_at(&mut out, now + 1_000_000);
        }
        if i == 3200 {
            assert!(sink.level() < 1200, "{}", sink.level());
        }
    }
    let first = sink.poll_event();
    assert!(
        matches!(first, Some(AudioEvent::Overrun { .. })),
        "{first:?}"
    );
    assert_eq!(sink.poll_event(), None);
}

/// A flow that stops for half a second and then gives all in one piece: after the two windows
/// of a piece the latency is as before.
#[test]
fn one_large_piece_leaves_no_delay() {
    let (format, dev) = (flow(8_000, Channels::Mono), device(8_000, 1, 80));
    let (mut sink, mut end) = BufferedSink::new(format, dev, BufferConfig::default()).unwrap();
    let mut out = [0.0; 80];
    for i in 0..6000u64 {
        let now = i * 10_000_000;
        match i {
            3000..3050 => {}
            3050 => assert_eq!(sink.write_at(&vec![0.5; 51 * 80], now), Ok(51 * 80)),
            _ => assert_eq!(sink.write_at(&[0.5; 80], now), Ok(80)),
        }
        end.fill_at(&mut out, now + 1_000_000);
        if i > 4100 {
            assert!(sink.level() < 1200, "{i}: {}", sink.level());
        }
    }
}

/// A single write of the latency is played without a second one.
#[test]
fn a_single_write_is_played() {
    let (format, dev) = (flow(8_000, Channels::Mono), device(8_000, 1, 80));
    let (mut sink, mut end) = BufferedSink::new(format, dev, BufferConfig::default()).unwrap();
    sink.write_at(&vec![0.5; 1600], 0).unwrap();
    let (mut out, mut played) = ([0.0; 80], 0);
    for i in 0..40 {
        end.fill_at(&mut out, i * 10_000_000);
        played += out.iter().filter(|v| **v > 0.4).count();
    }
    assert!(played > 1400, "{played}");
}
