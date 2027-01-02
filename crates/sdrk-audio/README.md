# sdrk-audio

Audio at the edges of a flow: an `AudioSource` (microphone, file, stream) feeds it, an `AudioSink` (speakers, file, stream) takes its output. Blocks and flow files know no devices, so a flow stays the same whatever is connected.

- **Samples** are interleaved `f32`, mono or stereo. A `C32` stream with left in `re` and right in `im` has the same layout (`bytemuck::cast_slice`).
- **Every `sdrk-io` stream is audio**: `StreamSource` and `StreamSink` wrap an `RxStream` or a `TxStream`, such as the WAV and raw readers and writers of `sdrk-io-files`, and with these any `Read` or `Write`: a pipe, standard output, a TCP connection. These parts need no heap and no `std`.
- **Sound devices** (feature `std`) ask for samples on a thread of their own. `BufferedSink` and `BufferedSource` stand between that thread and the flow. `sdrk-audio-soundcard` connects them to the sound of the system.
- **By name** (feature `std`): `Backends` opens `system` or `system:<device>` with the backends that the application has registered.

## Live or not

`BufferConfig::live` says whether the flow has a clock of its own.

- `true` (an SDR): the two clocks differ by some ppm. `DriftController` and the tunable `resample` of `sdrk-blocks` hold the buffer at the set latency. Where it runs over, the oldest samples are dropped down to the latency and reported as an overrun. A live source that is read in large pieces holds more than the latency: the piece and a reserve.
- `false` (a file): the sink takes only what has room, and the caller waits. Nothing is compensated.

`latency()` tells the time from a write to its playing (or from a recording to its reading), with that of the device where its driver knows it.

After an underrun the device plays silence until the buffer is at its latency again: one gap instead of many.

```rust
# #[cfg(feature = "std")] {
use sdrk_audio::{AudioFormat, AudioSink, BufferConfig, BufferedSink, Channels, DeviceFormat};
use sdrk_io::Rate;

let flow = AudioFormat { rate: Rate::hz(48_000)?, channels: Channels::Mono };
let device = DeviceFormat { rate: Rate::hz(44_100)?, channels: 2, block: 441 };
// A file as the flow: it waits for the device.
let config = BufferConfig { live: false, ..BufferConfig::default() };
let (mut sink, mut render) = BufferedSink::new(flow, device, config)?;
// The thread of the flow:
assert_eq!(sink.write(&[0.5; 9600])?, 9600);
// The thread of the device:
let mut out = [0.0; 882];
render.fill(&mut out);
assert!(out.iter().any(|v| *v > 0.4));
# }
# Ok::<(), sdrk_audio::Error>(())
```
