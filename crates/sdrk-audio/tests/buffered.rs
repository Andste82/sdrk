//! The buffer between a flow and a device, without a device: the test calls the device end as a
//! driver would, at a clock that it chooses.
#![cfg(feature = "std")]
#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use std::f64::consts::TAU;
use std::time::Duration;

use sdrk_audio::{
    AudioEvent, AudioFormat, AudioSink, AudioSource, Backends, BufferConfig, BufferedSink,
    BufferedSource, CaptureEnd, Channels, DeviceFormat, DeviceStatus, Error, RenderEnd, StreamSink,
    StreamSource,
};
use sdrk_io::Rate;
use sdrk_io_files::{RawReader, RawWriter};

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

const WAITS: BufferConfig = BufferConfig {
    latency_ms: 20,
    live: false,
};

fn sine(n: usize, hz: f64, rate: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (0.5 * (TAU * hz * i as f64 / rate).sin()) as f32)
        .collect()
}

/// The SNR in dB of a tone of `hz` in `x`, by the best fit of sine, cosine and mean.
fn snr_db(x: &[f32], hz: f64, rate: f64) -> f64 {
    let n = x.len() as f64;
    let sum = |f: &dyn Fn(f64) -> f64| -> f64 {
        let at = |(i, v): (usize, &f32)| f64::from(*v) * f(TAU * hz * i as f64 / rate);
        x.iter().enumerate().map(at).sum::<f64>() * 2.0 / n
    };
    let (s, c) = (sum(&f64::sin), sum(&f64::cos));
    let (mut signal, mut noise) = (0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let (sin, cos) = (TAU * hz * i as f64 / rate).sin_cos();
        let fit = s * sin + c * cos;
        signal += fit * fit;
        noise += (f64::from(*v) - fit).powi(2);
    }
    10.0 * (signal / noise).log10()
}

#[test]
fn a_file_waits_for_the_device_and_keeps_every_frame() {
    let format = flow(48_000, Channels::Stereo);
    let (mut sink, mut end) = BufferedSink::new(format, device(48_000, 2, 480), WAITS).unwrap();
    let input: Vec<f32> = (0..2 * 20_000u16).map(|i| f32::from(i) + 1.0).collect();
    let (mut at, mut played) = (0, Vec::new());
    let mut out = [0.0; 960];
    let mut waited = 0;
    let mut finished = false;
    while !finished {
        let n = sink.write(&input[2 * at..]).unwrap();
        waited += u32::from(n == 0);
        at += n;
        finished = at * 2 == input.len() && sink.finish().unwrap();
        end.fill(&mut out);
        played.extend_from_slice(&out);
    }
    assert!(waited > 0);
    assert_eq!(sink.poll_event(), None);
    assert_eq!(played[..input.len()], input[..]);
    assert!(played[input.len()..].iter().all(|v| *v == 0.0));
}

#[test]
fn a_tone_keeps_its_quality_over_every_change_of_the_rate() {
    for (from, to, live) in [
        (48_000, 44_100, false),
        (44_100, 48_000, false),
        (32_000, 48_000, false),
        (48_000, 48_000, true),
        (48_000, 44_100, true),
    ] {
        let config = BufferConfig {
            latency_ms: 2000,
            live,
        };
        let (mut sink, mut end) =
            BufferedSink::new(flow(from, Channels::Mono), device(to, 1, 480), config).unwrap();
        let input = sine(from as usize * 3, 1000.0, from.into());
        let n = sink.write(&input).unwrap();
        assert!(n > input.len() * 2 / 3, "{n}");
        let mut out = vec![0.0; to as usize];
        end.fill(&mut out);
        let db = snr_db(&out[4096..], 1000.0, to.into());
        assert!(db > 70.0, "{from} to {to}, live {live}: {db} dB");
    }
}

#[test]
fn channels_are_mapped() {
    let play = |channels, device_channels, frame: &[f32]| {
        let dev = device(48_000, device_channels, 480);
        let (mut sink, mut end) = BufferedSink::new(flow(48_000, channels), dev, WAITS).unwrap();
        sink.write(&frame.repeat(960)).unwrap();
        let mut out = vec![9.0; device_channels];
        end.fill(&mut out);
        out
    };
    assert_eq!(play(Channels::Mono, 2, &[0.5]), [0.5, 0.5]);
    assert_eq!(play(Channels::Stereo, 1, &[0.5, 0.25]), [0.375]);
    assert_eq!(
        play(Channels::Stereo, 4, &[0.5, 0.25]),
        [0.5, 0.25, 0.0, 0.0]
    );
    let record = |channels: Channels, device_channels, frame: &[f32]| {
        let dev = device(48_000, device_channels, 480);
        let (mut source, mut end) =
            BufferedSource::new(flow(48_000, channels), dev, WAITS).unwrap();
        end.feed(frame);
        let mut out = vec![9.0; channels.count()];
        assert_eq!(source.read(&mut out).unwrap(), 1);
        out
    };
    assert_eq!(record(Channels::Mono, 2, &[0.5, 0.25]), [0.375]);
    assert_eq!(record(Channels::Stereo, 1, &[0.5]), [0.5, 0.5]);
    assert_eq!(
        record(Channels::Stereo, 4, &[0.5, 0.25, 7.0, 7.0]),
        [0.5, 0.25]
    );
}

#[test]
fn underrun_overrun_and_a_lost_device_are_events() {
    let format = flow(48_000, Channels::Mono);
    let config = BufferConfig {
        latency_ms: 20,
        live: true,
    };
    let (mut sink, mut end) = BufferedSink::new(format, device(48_000, 1, 480), config).unwrap();
    let mut out = [0.0; 480];
    // Silence before the latency is reached is no underrun.
    end.fill(&mut out);
    sink.write(&[0.5; 480]).unwrap();
    end.fill(&mut out);
    assert_eq!((sink.poll_event(), out), (None, [0.0; 480]));
    for _ in 0..3 {
        sink.write(&[0.5; 480]).unwrap();
    }
    let level = sink.level() as u64;
    for _ in 0..5 {
        end.fill(&mut out);
    }
    let frames = 5 * 480 - level;
    assert_eq!(sink.poll_event(), Some(AudioEvent::Underrun { frames }));
    // One gap: nothing is played before the latency is reached again.
    sink.write(&[0.5; 480]).unwrap();
    end.fill(&mut out);
    assert_eq!((sink.poll_event(), out), (None, [0.0; 480]));
    // Beyond the limit the oldest frames go, down to the latency.
    for _ in 0..50 {
        sink.write(&[0.5; 480]).unwrap();
    }
    for _ in 0..5 {
        sink.write(&[0.25; 480]).unwrap();
    }
    end.fill(&mut out);
    assert!(out[100..].iter().all(|v| (v - 0.25).abs() < 1e-3));
    assert!(matches!(sink.poll_event(), Some(AudioEvent::Overrun { frames }) if frames > 20_000));
    assert_eq!((sink.poll_event(), sink.level()), (None, 960));
    end.status().set_latency(Duration::from_millis(7));
    assert_eq!(
        sink.latency(),
        Duration::from_millis(7) + Duration::from_secs_f64(960.0 / 48_000.0)
    );

    end.status().lost();
    assert_eq!(sink.poll_event(), Some(AudioEvent::DeviceLost));
    assert_eq!(sink.poll_event(), None);
    assert_eq!(sink.write(&[0.0; 4]), Err(Error::DeviceNotFound));
    assert_eq!(sink.finish(), Err(Error::DeviceNotFound));

    let (mut source, mut end) =
        BufferedSource::new(format, device(48_000, 1, 480), config).unwrap();
    assert_eq!(source.read(&mut out), Ok(0));
    assert_eq!(source.poll_event(), None);
    end.feed(&vec![0.5; 24_000]);
    assert_eq!(source.read(&mut out), Ok(480));
    assert!(matches!(source.poll_event(), Some(AudioEvent::Overrun { frames }) if frames > 20_000));
    let mut missing = 0;
    while missing == 0 {
        missing = 480 - source.read(&mut out).unwrap();
    }
    let frames = missing as u64;
    assert_eq!(source.poll_event(), Some(AudioEvent::Underrun { frames }));
    end.status().glitch(3);
    assert_eq!(source.poll_event(), Some(AudioEvent::Overrun { frames: 3 }));
}

#[test]
fn a_source_gives_the_rest_after_the_loss_and_ends() {
    let format = flow(48_000, Channels::Mono);
    for live in [false, true] {
        let config = BufferConfig {
            latency_ms: 20,
            live,
        };
        let (mut source, mut end) =
            BufferedSource::new(format, device(48_000, 1, 480), config).unwrap();
        // Less than the latency.
        end.feed(&[0.5; 480]);
        end.status().lost();
        let (mut got, mut out) = (0, [0.0; 64]);
        for _ in 0..100 {
            if source.is_ended() {
                break;
            }
            got += source.read(&mut out).unwrap();
        }
        assert!(source.is_ended(), "live {live}");
        // A driver that goes on brings nothing back.
        end.feed(&[0.5; 480]);
        assert!(source.is_ended(), "live {live}");
        // The filter of a live source keeps its last samples.
        assert!(got == 480 || (live && got > 300), "live {live}: {got}");
        assert_eq!(source.poll_event(), Some(AudioEvent::DeviceLost));
        assert_eq!(source.poll_event(), None);
    }
}

#[test]
fn the_last_sample_is_played_at_every_rate() {
    for (from, to) in [
        (48_000, 44_100),
        (96_000, 8_000),
        (192_000, 8_000),
        (192_000, 11_025),
        (768_000, 8_000),
        (768_000, 48_000),
        (8_000, 192_000),
    ] {
        let (mut sink, mut end) =
            BufferedSink::new(flow(from, Channels::Mono), device(to, 1, 480), WAITS).unwrap();
        let mut input = vec![0.0; 1000];
        input[999] = 1.0;
        let (mut at, mut sum, mut out) = (0, 0.0, [0.0; 480]);
        loop {
            at += sink.write(&input[at..]).unwrap();
            let done = at == input.len() && sink.finish().unwrap();
            end.fill(&mut out);
            sum += out.iter().sum::<f32>();
            if done {
                break;
            }
        }
        // The sum of an impulse is the ratio of the rates.
        let want = to as f32 / from as f32;
        assert!(
            (sum / want - 1.0).abs() < 0.02,
            "{from} to {to}: {sum} {want}"
        );
    }
}

#[test]
fn a_source_keeps_the_quality_of_a_tone() {
    for (from, to) in [(44_100, 48_000), (48_000, 32_000), (48_000, 48_000)] {
        for live in [false, true] {
            let config = BufferConfig {
                latency_ms: 2000,
                live,
            };
            let (mut source, mut end) =
                BufferedSource::new(flow(to, Channels::Mono), device(from, 1, 480), config)
                    .unwrap();
            end.feed(&sine(from as usize * 5 / 2, 1000.0, from.into()));
            let mut out = vec![0.0; to as usize];
            // In one call: each call steers a live source by the clock of the host.
            assert_eq!(source.read(&mut out).unwrap(), out.len());
            let db = snr_db(&out[4096..], 1000.0, to.into());
            assert!(db > 70.0, "{from} to {to}, live {live}: {db} dB");
        }
    }
}

#[test]
fn the_pieces_of_the_flow_do_not_change_the_samples() {
    let (a, b) = (flow(48_000, Channels::Stereo), device(44_100, 2, 441));
    let input = sine(2 * 9_000, 500.0, 48_000.0);
    let play = |piece: usize| {
        let (mut sink, mut end) = BufferedSink::new(a, b, WAITS).unwrap();
        let (mut at, mut all, mut out) = (0, Vec::new(), [0.0; 882]);
        for _ in 0..30 {
            while at < input.len() {
                let part = &input[at..input.len().min(at + 2 * piece)];
                let n = sink.write(part).unwrap();
                at += 2 * n;
                if 2 * n < part.len() {
                    break;
                }
            }
            if at == input.len() {
                sink.finish().unwrap();
            }
            end.fill(&mut out);
            all.extend_from_slice(&out);
        }
        all
    };
    let record = |piece: usize| {
        let (mut source, mut end) = BufferedSource::new(a, b, WAITS).unwrap();
        let (mut all, mut out) = (Vec::new(), vec![0.0; 2 * piece]);
        for part in input.chunks(882) {
            end.feed(part);
            loop {
                let n = source.read(&mut out).unwrap();
                all.extend_from_slice(&out[..2 * n]);
                if n == 0 {
                    break;
                }
            }
        }
        all
    };
    let (played, recorded) = (play(9_000), record(9_000));
    assert!(recorded.len() > 2 * 9_000);
    for piece in [1, 7, 64, 511, 512, 513, 3000] {
        assert!(play(piece) == played, "play {piece}");
        assert!(record(piece) == recorded, "record {piece}");
    }
}

#[test]
fn values_out_of_range_are_refused() {
    let format = flow(48_000, Channels::Stereo);
    let good = device(48_000, 2, 480);
    let config = |latency_ms| BufferConfig {
        latency_ms,
        live: true,
    };
    for (dev, c) in [
        (good, config(19)),
        (good, config(2001)),
        (device(48_000, 0, 480), config(100)),
        (device(48_000, 2, 0), config(100)),
        (device(1000, 2, 480), config(100)),
        (device(48_000, 2, usize::MAX), config(100)),
    ] {
        let e = BufferedSink::new(format, dev, c).map(|_| ());
        assert!(
            matches!(e, Err(Error::OutOfRange { .. })),
            "{dev:?} {c:?} {e:?}"
        );
        assert!(BufferedSource::new(format, dev, c).is_err());
    }
    let (mut sink, _end) = BufferedSink::new(format, good, config(100)).unwrap();
    assert_eq!(sink.write(&[0.0; 3]), Err(Error::PartialFrame));
}

#[test]
fn the_types_go_to_other_threads() {
    fn send<T: Send>() {}
    fn both<T: Send + Sync>() {}
    send::<BufferedSink>();
    send::<BufferedSource>();
    send::<RenderEnd>();
    send::<CaptureEnd>();
    send::<StreamSink<RawWriter<Vec<u8>>>>();
    send::<StreamSource<RawReader<&[u8]>>>();
    both::<DeviceStatus>();
    both::<Backends>();
    both::<Error>();
    both::<AudioEvent>();
    both::<Channels>();
    both::<AudioFormat>();
    both::<BufferConfig>();
    both::<DeviceFormat>();
}
