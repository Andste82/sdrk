//! `fm-transmitter`: modulates a WAV file with a pipeline flow (pull mode) and writes the
//! baseband as a raw file or a SigMF recording.
//!
//! ```text
//! fm-transmitter --input audio.wav --output out.cs8
//! fm-transmitter --input audio.wav --output out.sigmf-meta \
//!                [--flow examples/flows/fm_transmitter.json] [--set mod.deviation_hz=50000 ...]
//! ```
//!
//! `--audio system` takes the default microphone instead of a file, `--audio system:<device>`
//! another one, for `--seconds <n>` (feature `soundcard`).
//!
//! The summary goes to standard error. Exit code 1 with the diagnostics JSON on standard error
//! for an invalid flow, 2 for a wrong command line.
#![allow(clippy::print_stdout, clippy::print_stderr)]

#[path = "../../common/cli.rs"]
mod cli;

use std::fs::File;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use sdrk::audio::{AudioEvent, AudioFormat, AudioSource, BufferConfig, Channels, StreamSource};
use sdrk::io::{Rate, TxStream};
use sdrk::io_files::{RawWriter, SigmfWriter, WavReader};
use sdrk::pipeline::{
    BuildOptions, InputData, PullError, PullSource, RateHz, Registry, UnderrunPolicy,
};

use cli::{Failure, Options};

const USAGE: &str =
    "usage: fm-transmitter (--input <audio.wav> | --audio <system | system:device> --seconds <n>)
                      --output <out.cs8 | out.sigmf-meta>
                      [--flow <flow.json | flow.yaml>] [--set <node.param=value>]...
                      [--input-name <name>] [--rf-output <name>]

Reads a mono WAV file (16-bit PCM or 32-bit float), pulls the modulated baseband from the
raw stream output `rf` (default) of the flow and writes it to a raw file (any extension) or, for
a name ending in .sigmf-meta or .sigmf-data, to a SigMF recording. The sample rate of the
WAV file replaces the rate of the flow input. The output stops with the end of the audio
(underrun policy `short`). Without --flow the example flow examples/flows/fm_transmitter.json
is used.";

const DEFAULT_FLOW: &str = include_str!("../../flows/fm_transmitter.json");
/// Bytes requested from `pull` per call.
const PULL_BYTES: usize = 1 << 16;
/// The wait for a sound device that has no samples.
const PAUSE: Duration = Duration::from_millis(5);
/// The longest wait for it.
const STALL: Duration = Duration::from_secs(5);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(f) => cli::report_failure(&f, USAGE),
    }
}

/// Supplies the samples of an audio source.
struct Audio {
    source: Box<dyn AudioSource>,
    samples: Vec<f32>,
    /// The samples until the end that `--seconds` sets.
    left: u64,
}

impl PullSource for Audio {
    fn provide(&mut self, _input: &str, max_samples: usize) -> Result<InputData<'_>, PullError> {
        let left = usize::try_from(self.left).unwrap_or(usize::MAX);
        let want = max_samples.max(1).min(self.samples.len()).min(left);
        let samples = self.samples.get_mut(..want).unwrap_or_default();
        let (mut n, begin) = (0, Instant::now());
        // No samples would mean the end of the audio: wait for the sound device.
        while n == 0 && want > 0 && !self.source.is_ended() {
            n = (self.source.read(samples))
                .map_err(|e| PullError::InvalidState(format!("audio source: {e}")))?;
            if n == 0 && !self.source.is_ended() {
                // Some drivers stop without an error.
                if begin.elapsed() > STALL {
                    return Err(PullError::InvalidState(
                        "the sound device gives no samples".into(),
                    ));
                }
                std::thread::sleep(PAUSE);
            }
        }
        self.left -= n as u64;
        Ok(InputData::F32(samples.get(..n).unwrap_or_default()))
    }
}

/// The audio of `--input` or `--audio`.
#[allow(
    clippy::large_stack_frames,
    reason = "clippy counts the temporary of every `?` separately; the real frame is small"
)]
fn open_audio(o: &Options, chunk: usize) -> Result<(String, Box<dyn AudioSource>), Failure> {
    let (name, source): (_, Box<dyn AudioSource>) = match (o.get("input"), o.get("audio")) {
        (Some(path), None) => {
            let file =
                File::open(path).map_err(|e| Failure::Run(format!("cannot open `{path}`: {e}")))?;
            let reader = WavReader::new(std::io::BufReader::new(file), false, chunk)?;
            (path, Box::new(StreamSource::new(reader)?))
        }
        (None, Some(name)) => {
            let format = AudioFormat {
                rate: Rate::hz(48_000)?,
                channels: Channels::Mono,
            };
            // The flow writes a file and has no clock of its own: it waits for the microphone.
            let config = BufferConfig {
                live: false,
                ..BufferConfig::default()
            };
            let source = (cli::backends().open_source(name, format, config))
                .map_err(|e| cli::audio_failure(name, &e))?;
            (name, source)
        }
        _ => {
            return Err(Failure::Usage(
                "one of --input and --audio is needed".into(),
            ));
        }
    };
    if source.format().channels != Channels::Mono {
        return Err(Failure::Usage(format!("`{name}` is not mono")));
    }
    Ok((name.to_string(), source))
}

#[allow(
    clippy::large_stack_frames,
    clippy::too_many_lines,
    reason = "clippy counts the temporary of every `?` separately; the real frame is small"
)]
fn run(args: &[String]) -> Result<(), Failure> {
    let o = Options::parse(
        args,
        &[
            "input",
            "audio",
            "seconds",
            "flow",
            "set",
            "output",
            "input-name",
            "rf-output",
        ],
    )?;
    let output_path = o.required("output")?;
    let registry = Registry::standard();
    let opts = BuildOptions::default();
    let mut spec = cli::load_spec(&registry, o.get("flow"), DEFAULT_FLOW, &opts)?;
    for assignment in o.all("set") {
        cli::apply_set(&mut spec, assignment)?;
    }

    let input_name = cli::input_name(&spec, o.get("input-name"))?;
    let rf_name = o.get("rf-output").unwrap_or("rf").to_string();

    let chunk = spec.settings.max_chunk;
    let (input_path, audio) = open_audio(&o, chunk)?;
    let wav_rate = audio.format().rate;
    let left = match o.get("seconds").map(str::parse::<u32>) {
        Some(Ok(seconds)) => (f64::from(seconds) * wav_rate.as_f64()) as u64,
        Some(Err(_)) => {
            return Err(Failure::Usage(
                "--seconds must be a whole number of seconds".into(),
            ));
        }
        None if o.get("audio").is_some() => o.required("seconds").map(|_| 0)?,
        None => u64::MAX,
    };
    let entry = spec
        .inputs
        .get_mut(&input_name)
        .ok_or_else(|| Failure::Usage(format!("the flow has no input `{input_name}`")))?;
    entry.rate_hz = Some(RateHz(wav_rate));

    // A file has an end; `zeros` would pad the output with silence forever.
    let out_spec = spec
        .outputs
        .get_mut(&rf_name)
        .ok_or_else(|| Failure::Usage(format!("the flow has no output `{rf_name}`")))?;
    out_spec.underrun = Some(UnderrunPolicy::Short);
    let rf_format = out_spec
        .format
        .ok_or_else(|| Failure::Run(format!("the output `{rf_name}` has no raw `format`")))?
        .to_format()
        .map_err(Failure::Run)?;

    let mut pipeline = cli::build(&registry, &spec, &opts)?;
    let rf_rate = pipeline.output_rate(&rf_name)?;
    let mut source = Audio {
        source: audio,
        samples: vec![0.0; chunk],
        left,
    };

    let sigmf = output_path.ends_with(".sigmf-meta") || output_path.ends_with(".sigmf-data");
    let mut sink: Box<dyn TxStream<Error = sdrk::io_files::Error>>;
    let mut sigmf_writer = None;
    if sigmf {
        sigmf_writer = Some(SigmfWriter::create(
            Path::new(output_path),
            rf_format,
            rf_rate,
        )?);
        sink = Box::new(RawWriter::new(std::io::sink(), rf_format, rf_rate));
    } else {
        let f = File::create(output_path)
            .map_err(|e| Failure::Run(format!("cannot create `{output_path}`: {e}")))?;
        sink = Box::new(RawWriter::new(
            std::io::BufWriter::new(f),
            rf_format,
            rf_rate,
        ));
    }

    let granule = cli::granule_samples(&rf_format);
    let granule_bytes = rf_format.bytes_for_samples(granule)?;
    let mut buf = vec![0u8; PULL_BYTES - PULL_BYTES % granule_bytes];
    let mut total: u64 = 0;
    let mut blocks = 0u64;
    loop {
        let (n, meta) = match pipeline.pull(&rf_name, &mut buf, &mut source) {
            Ok(block) => block,
            Err(e) => {
                // What there is stays a valid recording.
                if let Some(w) = sigmf_writer {
                    w.finish()?;
                }
                return Err(e.into());
            }
        };
        if n == 0 {
            break;
        }
        let bytes = buf.get(..n).unwrap_or(&[]);
        match sigmf_writer.as_mut() {
            Some(w) => w.write(bytes, &meta)?,
            None => sink.write(bytes, &meta)?,
        };
        total += rf_format.samples_in_bytes(n) as u64;
        blocks += 1;
    }
    drop(sink);
    if let Some(w) = sigmf_writer {
        w.finish()?;
    }
    eprintln!("input: {input_path} ({} Hz)", wav_rate.as_f64());
    eprintln!(
        "output: {total} samples in {blocks} blocks at {} Hz ({:.3} s) to {output_path}",
        rf_rate.as_f64(),
        total as f64 / rf_rate.as_f64()
    );
    for s in pipeline.stats() {
        eprintln!(
            "node {:<12} calls {:>6}  in {:>10}  out {:>10}",
            s.name, s.calls, s.samples_in, s.samples_out
        );
    }
    while let Some(e) = pipeline.poll_event() {
        eprintln!(
            "event: {} @ {}: {:?}",
            pipeline.output_name(e.output),
            e.index,
            e.kind
        );
    }
    let mut lost = false;
    while let Some(e) = source.source.poll_event() {
        match e {
            AudioEvent::Overrun { frames } => eprintln!("audio: {frames} frames dropped"),
            AudioEvent::Underrun { frames } => eprintln!("audio: {frames} frames missing"),
            _ => lost = true,
        }
    }
    if lost && source.left > 0 {
        return Err(Failure::Run(
            "the sound device is gone; the output is shorter than --seconds".into(),
        ));
    }
    Ok(())
}
