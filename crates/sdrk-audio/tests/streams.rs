//! The streams of `sdrk-io` as sources and sinks: files and pipes, whatever the pieces.
#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use std::io::Cursor;

use sdrk_audio::{AudioEvent, AudioSink, AudioSource, Channels, Error, StreamSink, StreamSource};
use sdrk_io::{
    BlockFlags, BlockMeta, Rate, RxStream, SampleFormat, SampleIndex, SdrkError, TxStream, formats,
};
use sdrk_io_files::{RawReader, RawWriter, WavReader, WavWriter};

/// Samples that 16 bits hold exactly.
fn samples(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7919) % 65_536) as f32 / 32_768.0 - 1.0)
        .collect()
}

fn write_all(sink: &mut dyn AudioSink, samples: &[f32], piece: usize) {
    let channels = sink.format().channels.count();
    for part in samples.chunks(piece * channels) {
        assert_eq!(sink.write(part).unwrap(), part.len() / channels);
    }
    assert!(sink.finish().unwrap());
}

fn read_all(source: &mut dyn AudioSource, piece: usize) -> Vec<f32> {
    let channels = source.format().channels.count();
    let (mut out, mut buf) = (Vec::new(), vec![0.0; piece * channels]);
    while !source.is_ended() {
        let n = source.read(&mut buf).unwrap();
        out.extend_from_slice(&buf[..n * channels]);
    }
    out
}

#[test]
fn wav_files_come_back_exactly() {
    let rate = Rate::hz(44_100).unwrap();
    for (format, channels) in [
        (formats::RS16, Channels::Mono),
        (formats::RF32, Channels::Mono),
        (formats::CS16, Channels::Stereo),
        (formats::CF32, Channels::Stereo),
    ] {
        let input = samples(3000 * channels.count());
        for piece in [1, 63, 64, 65, 128, 1000, 5000] {
            let file = WavWriter::new(Cursor::new(Vec::new()), format, rate).unwrap();
            let mut sink = StreamSink::new(file).unwrap();
            assert_eq!(sink.format().channels, channels);
            write_all(&mut sink, &input, piece);
            let bytes = sink.into_inner().finish().unwrap().into_inner();
            let stereo = channels == Channels::Stereo;
            let file = WavReader::new(Cursor::new(bytes), stereo, 4096).unwrap();
            let mut source = StreamSource::new(file).unwrap();
            assert_eq!(source.format().rate, rate);
            assert_eq!(source.format().channels, channels);
            assert_eq!(read_all(&mut source, piece), input, "{format:?} {piece}");
        }
    }
}

#[test]
fn a_pipe_carries_audio() {
    let rate = Rate::hz(48_000).unwrap();
    let (reader, writer) = std::io::pipe().unwrap();
    let input = samples(50_000);
    let sent = input.clone();
    let thread = std::thread::spawn(move || {
        let mut sink = StreamSink::new(RawWriter::new(writer, formats::RS16, rate)).unwrap();
        write_all(&mut sink, &sent, 480);
    });
    let stream = RawReader::new(reader, formats::RS16, rate, SampleIndex(0), 1024).unwrap();
    let got = read_all(&mut StreamSource::new(stream).unwrap(), 333);
    thread.join().unwrap();
    assert_eq!(got, input);
}

#[test]
fn what_is_no_audio_is_refused() {
    let rate = Rate::hz(48_000).unwrap();
    let open = |format: SampleFormat| {
        StreamSink::new(RawWriter::new(Vec::new(), format, rate)).map(|_| ())
    };
    assert_eq!(open(formats::RF32), Ok(()));
    for format in [formats::CS16_PLANAR, formats::PACKED12, formats::PACKED10] {
        assert!(matches!(open(format), Err(Error::UnsupportedFormat(_))));
    }
    let writer = RawWriter::new(Vec::new(), formats::CF32, rate);
    let mut sink = StreamSink::new(writer).unwrap();
    assert_eq!(sink.write(&[0.0; 3]), Err(Error::PartialFrame));
}

/// A mono stream whose calls fail at `fails`, and that takes or gives bytes otherwise.
struct Shaky {
    calls: usize,
    fails: usize,
    bytes: usize,
}

impl Shaky {
    fn call(&mut self, n: usize) -> sdrk_io::Result<usize> {
        self.calls += 1;
        if self.calls == self.fails {
            return Err(Rate::hz(0).unwrap_err());
        }
        self.bytes += n;
        Ok(n)
    }
}

impl RxStream for Shaky {
    type Error = sdrk_io::Error;
    fn format(&self) -> SampleFormat {
        formats::RS16
    }
    fn sample_rate(&self) -> Rate {
        Rate::hz(48_000).unwrap()
    }
    fn read(&mut self, buf: &mut [u8]) -> sdrk_io::Result<(usize, BlockMeta)> {
        buf.fill(1);
        Ok((self.call(buf.len())?, BlockMeta::default()))
    }
}

impl TxStream for Shaky {
    type Error = sdrk_io::Error;
    fn format(&self) -> SampleFormat {
        formats::RS16
    }
    fn sample_rate(&self) -> Rate {
        Rate::hz(48_000).unwrap()
    }
    fn write(&mut self, buf: &[u8], _meta: &BlockMeta) -> sdrk_io::Result<usize> {
        self.call(buf.len())
    }
    fn poll_status(&mut self) -> sdrk_io::Result<Option<BlockMeta>> {
        let flags = BlockFlags::UNDERRUN;
        Ok((self.calls == 4).then(|| BlockMeta {
            flags,
            ..BlockMeta::default()
        }))
    }
}

#[test]
fn an_error_in_the_middle_loses_no_count() {
    let shaky = || Shaky {
        calls: 0,
        fails: 3,
        bytes: 0,
    };
    let error = Err(Error::Stream(Rate::hz(0).unwrap_err().kind()));
    let mut samples = vec![0.0; 2000];
    let mut source = StreamSource::new(shaky()).unwrap();
    let n = source.read(&mut samples).unwrap();
    assert!(n > 0 && n < 2000);
    assert_eq!(source.read(&mut samples), error);
    assert_eq!(source.read(&mut samples), Ok(2000));
    assert_eq!(source.into_inner().bytes, 2 * (n + 2000));

    let mut sink = StreamSink::new(shaky()).unwrap();
    let n = sink.write(&samples).unwrap();
    assert!(n > 0 && n < 2000);
    assert_eq!(sink.poll_event(), None);
    assert_eq!(sink.write(&samples), error);
    let n2 = sink.write(&samples[..1]).unwrap();
    assert_eq!(n2, 1);
    assert_eq!(sink.poll_event(), Some(AudioEvent::Underrun { frames: 1 }));
    assert_eq!(sink.write(&samples), Ok(2000));
    assert_eq!(sink.into_inner().bytes, 2 * (n + 1 + 2000));
}
