# sdrk-blocks

The blocks of SDRk: self-describing signal-processing blocks for receive and transmit chains, spectra and packets, filter design and the storage abstraction. A block is built from a config, the input sample rate and a `Storage` (an arena from the caller, no heap) and runs every kernel through `sdrk-kernels`, so the SIMD backend speeds up the blocks. Blocks compose into blocks with `Chain` (`chain!`) and `Fork`. `no_std`, heap-free.

Feature `std`: run-time detection of the SIMD level (`sdrk-kernels/std`); the crate stays `no_std`.

```rust
use sdrk_kernels::{Rate, C32};
use sdrk_blocks::{ArenaStorage, Block, DdcBlock, DdcConfig};

// DDC from 2.4 MHz to 240 kHz around a carrier at +600 kHz.
let cfg = DdcConfig { frequency_hz: 600e3, decimation: 10, ..DdcConfig::default() };
let rate = Rate::hz(2_400_000)?;
let bytes = DdcBlock::<C32, ArenaStorage<'_>>::storage_bytes(&cfg, rate)?;
let mut mem = vec![0u8; bytes + 16];
let mut arena = ArenaStorage::new(&mut mem);
let mut ddc = DdcBlock::<C32, _>::new(&cfg, rate, &mut arena)?;
let mut out = vec![C32::default(); 100];
let p = ddc.process(&[C32::new(0.5, 0.0); 1000], &mut out)?;
assert_eq!((p.consumed, p.produced), (1000, 100));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Block kinds

Generated from the descriptions (`all_descriptions()`): `cargo test -p sdrk-blocks --test describe -- --ignored print --nocapture` prints the tables, and the test `readme_contains_the_generated_table` fails when they differ from this file.

<!-- blocks-table:begin -->

| Kind | Summary | Inputs | Outputs | Required |
| --- | --- | --- | --- | --- |
| `convert` | Converts raw device bytes in a sample format to complex or real samples. | `in`: raw | `out`: c32, cq15, f32, q15 | `format` |
| `convert_out` | Converts complex or real samples to raw device bytes in a sample format. | `in`: c32, cq15, f32, q15 | `out`: raw | `format` |
| `scale` | Multiplies a complex signal by a gain given in decibels. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `dc_block` | Removes the DC offset of a complex or real signal with a one-pole high-pass. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `fir` | Low-pass FIR filter designed from cutoff, transition width and attenuation. | `in`: c32, cq15 | `out`: c32, cq15 | `cutoff_hz`, `transition_hz` |
| `ddc` | Shifts a signal to 0 Hz, low-pass filters it and decimates it. | `in`: c32, cq15 | `out`: c32, cq15 | `decimation` |
| `duc` | Interpolates a signal, removes the images and shifts it up to a carrier frequency. | `in`: c32, cq15 | `out`: c32, cq15 | `interpolation` |
| `fm_demod` | Demodulates an FM signal to audio with de-emphasis and decimation. | `in`: c32, cq15 | `audio`: f32, q15 | - |
| `preemph_limit` | Pre-emphasis and peak limiter for the audio of an FM transmitter. | `in`: f32, q15, c32 | `out`: f32, q15, c32 | - |
| `fm_mod` | Frequency-modulates a real signal onto a complex baseband carrier. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `fm_stereo_demod` | Demodulates a broadcast FM signal to stereo audio (left in re, right in im). | `in`: c32, cq15 | `audio`: c32, cq15 | - |
| `resample` | Changes the sample rate by a rational factor, optionally tunable in ppm. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `rate_out_hz` |
| `spectrum` | Computes averaged power spectra in dB relative to full scale as frames. | `in`: c32, cq15 | `frame`: frame(fft_size) | - |
| `squelch` | Passes a complex signal only while its average power is above a threshold. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `agc` | Automatic gain control: scales a complex signal to a constant output amplitude. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `am_demod` | Demodulates an AM signal to audio: envelope, DC removal and decimation. | `in`: c32, cq15 | `audio`: f32, q15 | - |
| `ssb_demod` | Demodulates a single-sideband signal (USB or LSB) to audio. | `in`: c32, cq15 | `audio`: f32, q15 | - |
| `biquad` | Filters with a Butterworth low-pass or high-pass, a band-pass or a notch (IIR). | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `cutoff_hz` |
| `halfband_decimate` | Halfband low-pass filter and decimation by 2. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `real_to_iq` | Turns a real signal into a complex one at half the rate (fs/4 shift and halfband). | `in`: f32, q15 | `out`: c32, cq15 | - |
| `quad_demod` | Quadrature (FM) discriminator: the phase step between consecutive samples. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `deemphasis` | Single-pole low-pass that undoes the pre-emphasis of FM broadcast audio. | `in`: f32, q15, c32, cq15 | `out`: f32, q15, c32, cq15 | - |
| `rotate` | Shifts the spectrum of a complex signal by a frequency. | `in`: c32, cq15 | `out`: c32, cq15 | `frequency_hz` |
| `decimate` | Low-pass filter and decimation by an integer factor. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `factor` |
| `interpolate` | Interpolation by an integer factor with an image-rejection low-pass. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `factor` |
| `mag` | Magnitude (envelope) of complex samples. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `delay` | Delays a signal by a whole number of samples. | `in`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | `samples` |
| `add` | Adds two streams of the same type, sample by sample. | `a`: c32, cq15, f32, q15; `b`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `mul` | Multiplies two streams of the same type, sample by sample. | `a`: c32, cq15, f32, q15; `b`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `make_complex` | Combines a real and an imaginary stream into one complex stream. | `re`: f32, q15; `im`: f32, q15 | `out`: c32, cq15 | - |
| `to_complex` | Turns a real stream into a complex stream with a zero imaginary part. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `real_part` | Outputs the real part of a complex stream as a real stream. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `imag_part` | Outputs the imaginary part of a complex stream as a real stream. | `in`: c32, cq15 | `out`: f32, q15 | - |
| `nco` | Generates a complex tone at frequency_hz, one sample per input sample. | `clock`: c32, cq15, f32, q15 | `out`: c32, cq15 | `frequency_hz` |
| `stereo_pll` | Locks a loop to the 19 kHz stereo pilot and demodulates the 38 kHz difference. | `mpx`: f32, q15; `pilot`: f32, q15 | `out`: c32, cq15 | - |
| `stereo_matrix` | Turns sum and difference (S, D) into left and right: L = S + 2 D, R = S - 2 D. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `noise_blank` | Noise blanker: sets short strong impulses of a complex signal to zero. | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `auto_notch` | Automatic notch: removes steady tones (carriers, heterodynes) from real audio. | `in`: f32 | `out`: f32 | - |
| `am_mod` | Amplitude-modulates a real signal onto a complex baseband carrier at 0 Hz. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `ssb_mod` | Modulates real audio to a single-sideband signal (USB or LSB) at 0 Hz. | `in`: f32, q15 | `out`: c32, cq15 | - |
| `fm_stereo_mod` | Stereo encoder: stereo audio to the FM multiplex signal with 19 kHz pilot and 38 kHz subcarrier. | `in`: c32 | `out`: f32 | - |
| `frame_encode` | Frames packets with preamble, sync word, length and CRC and outputs one +1/-1 sample per bit. | `in`: packets | `out`: f32 | - |
| `frame_decode` | Finds frames of the test framing in a stream of soft bits and outputs their packets. | `in`: f32 | `out`: packets | - |
| `symbol_sync` | Recovers the symbol clock and outputs one interpolated sample per symbol. | `in`: c32, f32 | `out`: c32, f32 | `symbol_rate_hz` |
| `symbol_demap` | Turns symbols into soft bits: f32 values whose sign is the bit and whose size is the confidence. | `in`: c32, f32 | `out`: f32 | - |
| `fsk_mod` | Modulates soft bits to 2-FSK or 4-FSK, with an optional Gaussian pulse for GFSK and GMSK. | `in`: f32 | `out`: c32 | `samples_per_symbol`, `deviation_hz` |
| `fsk_demod` | Demodulates 2-FSK or 4-FSK (also GFSK and GMSK) to soft bits without a carrier lock. | `in`: c32 | `out`: f32 | `symbol_rate_hz`, `deviation_hz` |
| `afc` | Automatic frequency control: measures the carrier offset of a signal and shifts it to 0 Hz. | `in`: c32 | `out`: c32 | `max_offset_hz` |
| `costas` | Recovers the carrier of BPSK, QPSK, 8PSK or square QAM symbols (16 to 1024 points): removes phase and frequency offset. | `in`: c32 | `out`: c32 | - |
| `psk_mod` | Turns soft bits into BPSK, QPSK or 8PSK symbols shaped with a root-raised-cosine pulse. | `in`: f32 | `out`: c32 | `samples_per_symbol` |
| `psk_demod` | Demodulates BPSK, QPSK or 8PSK to soft bits: matched filter, symbol timing and carrier recovery. | `in`: c32 | `out`: f32 | `symbol_rate_hz` |
| `qam_mod` | Turns soft bits into square QAM symbols (4-QAM to 1024-QAM) shaped with a root-raised-cosine pulse. | `in`: f32 | `out`: c32 | `samples_per_symbol` |
| `qam_demod` | Demodulates square QAM (4-QAM to 1024-QAM) to soft bits: matched filter, symbol timing, equalizer and carrier recovery. | `in`: c32 | `out`: f32 | `symbol_rate_hz` |
| `rds_demod` | Demodulates the 57 kHz RDS subcarrier of an FM multiplex to soft data bits at 1187.5 bit/s. | `in`: f32 | `out`: f32 | - |
| `rds_decode` | Finds the blocks of RDS groups in a stream of soft data bits and outputs the groups as packets. | `in`: f32 | `out`: packets | - |
| `hdlc_decode` | Finds HDLC frames (AX.25, APRS) in a stream of soft bits and outputs their packets. | `in`: f32 | `out`: packets | - |
| `hdlc_encode` | Frames packets as HDLC (AX.25, APRS) and outputs one +1/-1 sample per bit. | `in`: packets | `out`: f32 | - |
| `ook_mod` | Modulates soft bits to on-off keying: the carrier on for a 1, off for a 0. | `in`: f32 | `out`: c32 | `samples_per_symbol` |
| `ook_demod` | Demodulates on-off keying to soft bits with an adaptive threshold. | `in`: c32 | `out`: f32 | `symbol_rate_hz` |
| `adsb_decode` | Decodes Mode S and ADS-B downlink frames from complex samples at exactly 2 MHz. | `in`: c32 | `out`: packets | - |
| `equalize` | Adaptive equalizer: removes the inter-symbol interference of multipath and filters from PSK and QAM symbols. | `in`: c32 | `out`: c32 | - |
| `rds_encode` | RDS encoder: the group carousel and control packets to the shaped biphase RDS baseband at the clock rate. | `clock`: c32, cq15, f32, q15; `control`: packets | `out`: f32 | `pi` |
| `fm_stereo_rds_mod` | Stereo encoder with RDS: stereo audio and the RDS baseband to the FM multiplex signal. | `audio`: c32; `rds`: f32 | `out`: f32 | - |
| `morse_encode` | Turns text packets into the keying envelope of Morse code (CW). | `in`: packets | `out`: f32 | - |
| `morse_decode` | Decodes Morse code (CW) from the envelope of a keyed carrier or tone to text packets. | `in`: f32 | `out`: packets | - |
| `channelize` | Polyphase channelizer: splits a complex band into channels lanes of a lane stream at twice the channel spacing. | `in`: c32 | `out`: lanes&lt;c32&gt; | - |
| `channel_select` | Copies one channel of a lane stream into an ordinary complex stream. | `in`: lanes&lt;c32&gt; | `out`: c32 | `channel` |
| `band_pulse_detect` | Detects short-range transmissions in every lane of a channelizer and emits their pulse trains as packets. | `in`: lanes&lt;c32&gt; | `out`: packets | - |
| `adsb_parse` | Parses the frames of adsb_decode into aircraft messages as JSON text packets. | `in`: packets | `out`: packets | - |
| `sensor_decode` | Decodes the pulse trains of band_pulse_detect into sensor readings as JSON text packets. | `in`: packets | `out`: packets | - |
| `sensor_encode` | Encodes sensor readings (JSON text packets) into the pulse trains of the sensor devices. | `in`: packets | `out`: packets | - |
| `pulse_key` | Keys a transmitter: pulse train packets to an on-off envelope or FSK soft bits at the clock rate. | `clock`: f32; `trains`: packets | `out`: f32 | - |
| `symbol_map` | Turns soft bits into the points of a constellation (BPSK to 1024-QAM), one sample per symbol. | `in`: f32 | `out`: c32 | - |
| `iq_offset` | Delays the imaginary or the real part of a complex signal against the other part by half a symbol (the offset of OQPSK). | `in`: c32 | `out`: c32 | `samples_per_symbol` |
| `qam_acquire` | Estimates the carrier offset of square QAM symbols (4-QAM to 1024-QAM) by the fourth power and optionally turns it out. | `in`: c32 | `out`: c32 | - |
| `qam_frame_encode` | Frames packets, scrambles their bits and modulates them as square QAM (4-QAM to 1024-QAM). | `in`: packets | `out`: c32 | `samples_per_symbol` |
| `qam_frame_decode` | Demodulates square QAM (4-QAM to 1024-QAM) and decodes the packets of the test framing, with a watch at frame level. | `in`: c32 | `out`: packets | `symbol_rate_hz` |
| `pulse_shape` | Shapes complex symbols with a root-raised-cosine pulse (interpolation by samples_per_symbol). | `in`: c32 | `out`: c32 | `samples_per_symbol` |
| `pulse_match` | Filters a complex signal with the root-raised-cosine pulse matched to pulse_shape (the receive filter). | `in`: c32 | `out`: c32 | `symbol_rate_hz` |
| `noise` | Generates white Gaussian noise of standard deviation sigma, one sample per input sample. | `clock`: c32, cq15, f32, q15 | `out`: c32, cq15, f32, q15 | - |
| `scramble` | Multiplies a complex stream by unit phasors from a PRBS key, or removes them (inverse). | `in`: c32, cq15 | `out`: c32, cq15 | - |
| `bit_scramble` | Scrambles a soft-bit stream with a self-synchronizing (multiplicative) scrambler so that it looks random on the air. | `in`: f32 | `out`: f32 | - |
| `bit_descramble` | Undoes bit_scramble: the self-synchronizing (multiplicative) descrambler of a soft-bit stream. | `in`: f32 | `out`: f32 | - |
| `snr_estimate` | Estimates Es/N0 of square QAM symbols (4-QAM to 1024-QAM) from the symbols alone; they pass unchanged. | `in`: c32 | `out`: c32 | - |
| `correlate` | Sliding correlation of a complex stream with a PRBS code by FFT fast convolution; the peak marks the end of the code. | `in`: c32 | `out`: c32 | - |

| Block | Parameter | Unit | When | Type, range, default | Typical |
| --- | --- | --- | --- | --- | --- |
| `convert` | `format` | - | build | sample format name, no default | cu8 for RTL-SDR, cs16 for HackRF-class devices |
| `convert_out` | `format` | - | build | sample format name, no default | cs8 for HackRF-class transmitters, cs16 for others, rs16 for real PCM |
| `scale` | `gain_db` | dB | runtime | f64, -120 to 40, default 0 | 0 for unity gain, -6 to halve the amplitude |
| `dc_block` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 10 | 10 for a 2.4 MHz receiver |
| `fir` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 15e3 for an audio-bandwidth filter at 48 kHz |
| `fir` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 0.1 times the cutoff |
| `fir` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `fir` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `ddc` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, default 0 | 600e3 for a carrier 600 kHz above the tuner centre |
| `ddc` | `decimation` | - | build | integer, 1 to 1024, no default | 10 to go from 2.4 MHz to 240 kHz |
| `ddc` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 100e3 for FM broadcast; default 0.4 times the output rate |
| `ddc` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the output rate |
| `ddc` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `ddc` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `ddc` | `max_chunk` | samples | build | integer, 1 to 1048576, default 4096 | 4096 |
| `duc` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, default 0 | 600e3 to transmit 600 kHz above the centre |
| `duc` | `interpolation` | - | build | integer, 1 to 1024, no default | 10 to go from 240 kHz to 2.4 MHz |
| `duc` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 100e3 for FM broadcast; default 0.4 times the input rate |
| `duc` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `duc` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `duc` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `duc` | `max_chunk` | samples | build | integer, 1 to 1048576, default 4096 | 4096 |
| `fm_demod` | `deviation_hz` | Hz | build | f64, 1 to 1000000000000, default 75000 | 75e3 for broadcast FM, 5e3 for narrow-band voice |
| `fm_demod` | `deemphasis_us` | us | build | f64, 0 to 1000000, default 50 | 50 in Europe, 75 in North America, 0 to switch off |
| `fm_demod` | `audio_cutoff_hz` | Hz | build | f64, 1 to 1000000000000, default 15000 | 15e3 for broadcast FM |
| `fm_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 1 | 5 to go from 240 kHz to 48 kHz |
| `preemph_limit` | `preemphasis_us` | us | build | f64, 0 to 1000, default 50 | 50 (Europe), 75 (North America), 530 for two-way radio, 0 for none |
| `preemph_limit` | `limit` | - | runtime | f64, 0.1 to 1, default 1 | 1.0 before fm_mod, 0.85 when a filter follows |
| `preemph_limit` | `hold_s` | s | build | f64, 0 to 1, default 0.02 | 0.02 (covers 50 Hz) |
| `preemph_limit` | `release_s` | s | build | f64, 0.001 to 10, default 0.2 | 0.2 |
| `fm_mod` | `deviation_hz` | Hz | runtime | f64, 0 to 1000000000000, default 75000 | 75e3 for FM broadcast, 5e3 for narrow-band voice |
| `fm_stereo_demod` | `deviation_hz` | Hz | build | f64, 1 to 1000000000000, default 75000 | 75e3 for broadcast FM |
| `fm_stereo_demod` | `deemphasis_us` | us | build | f64, 0 to 1000000, default 50 | 50 in Europe, 75 in North America, 0 to switch off |
| `fm_stereo_demod` | `audio_cutoff_hz` | Hz | build | f64, 1 to 16000, default 15000 | 15e3 for broadcast FM |
| `fm_stereo_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 10 | 10 to go from 480 kHz to 48 kHz |
| `fm_stereo_demod` | `stereo` | - | runtime | choice auto / mono, default auto | auto; mono for a weak station |
| `fm_stereo_demod` | `pll_natural_hz` | Hz | build | f64, 1 to 190, default 20 | 20 |
| `resample` | `rate_out_hz` | Hz | build | f64, 1 to 1000000000000, no default | 48000 for audio |
| `resample` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.45 times the lower of the input and output rates |
| `resample` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the lower of the input and output rates |
| `resample` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `resample` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023; 8192 for 48000 to 44100 in the rational mode |
| `resample` | `tunable` | - | build | flag, default false | false; true to follow a drifting clock |
| `resample` | `ppm` | ppm | runtime | f64, -1000 to 1000, default 0 | 0; +100 makes the output rate 100 ppm higher |
| `spectrum` | `fft_size` | - | build | integer, 16 to 65536, default 1024 | 1024; 4096 for finer resolution |
| `spectrum` | `window` | - | build | choice hann / blackman_harris / kaiser, default hann | hann |
| `spectrum` | `kaiser_beta` | - | build | f64, 0 to 50, default 8.6 | 8.6 |
| `spectrum` | `averaging` | - | runtime | integer, 1 to 1024, default 1 | 1; 10 for a smoother display |
| `spectrum` | `interval_samples` | samples | runtime | integer, 1 to 1073741824, no default | default fft_size; fft_size / 2 for 50 % overlap |
| `squelch` | `threshold_db` | dB | runtime | f64, -150 to 0, default -40 | -40 for a strong local signal, -55 for weak signals |
| `squelch` | `hysteresis_db` | dB | runtime | f64, 0 to 40, default 3 | 3 |
| `squelch` | `tau_s` | s | build | f64, 0.000001 to 100, default 0.01 | 0.01 at 48 kHz |
| `agc` | `reference_db` | dB | runtime | f64, -30 to 0, default -6 | -6 (output amplitude 0.5) |
| `agc` | `attack_s` | s | runtime | f64, 0.000001 to 100, default 0.005 | 0.005 for SSB, 0.1 for AM |
| `agc` | `release_s` | s | runtime | f64, 0.000001 to 100, default 0.2 | 0.2 for SSB, 0.5 for AM |
| `agc` | `min_gain_db` | dB | runtime | f64, -40 to 90, default -20 | -20 |
| `agc` | `max_gain_db` | dB | runtime | f64, -40 to 90, default 60 | 60 |
| `agc` | `initial_gain_db` | dB | build | f64, -40 to 90, default 0 | 0 |
| `am_demod` | `dc_cutoff_hz` | Hz | build | f64, 0 to 1000000000000, default 30 | 30 for broadcast, 0 to switch off |
| `am_demod` | `audio_cutoff_hz` | Hz | build | f64, 1 to 1000000000000, default 5000 | 5e3 for broadcast, 2.5e3 for airband voice |
| `am_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 1 | 1 at 48 kHz, 6 with audio_cutoff_hz 2500 to go to 8 kHz |
| `ssb_demod` | `sideband` | - | runtime | choice usb / lsb, default usb | usb; lsb for amateur radio below 10 MHz |
| `ssb_demod` | `low_hz` | Hz | build | f64, 0 to 1000000000000, default 300 | 300 for voice |
| `ssb_demod` | `high_hz` | Hz | build | f64, 0 to 1000000000000, default 3000 | 3000 for voice |
| `ssb_demod` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 200 | 200 |
| `ssb_demod` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `ssb_demod` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `ssb_demod` | `audio_decimation` | - | build | integer, 1 to 64, default 1 | 1 at 48 kHz, 6 to go to 8 kHz |
| `biquad` | `response` | - | build | choice lowpass / highpass / bandpass / notch, default lowpass | lowpass for hiss, highpass to remove a sub-tone, notch for a whistle |
| `biquad` | `cutoff_hz` | Hz | runtime | f64, 0.000001 to 1000000000000, no default | 4000 for an AM audio low-pass, 300 to remove CTCSS |
| `biquad` | `order` | - | build | integer, 2 to 8, default 2 | 4 |
| `biquad` | `q` | - | runtime | f64, 0.001 to 1000, default 0.7071 | 2 for a band-pass, 10 for a narrow notch |
| `halfband_decimate` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `halfband_decimate` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `halfband_decimate` | `max_taps` | - | build | integer, 3 to 65536, default 1023 | 1023 |
| `real_to_iq` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `real_to_iq` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `real_to_iq` | `max_taps` | - | build | integer, 3 to 65536, default 1023 | 1023 |
| `quad_demod` | `deviation_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 75000 | 75e3 for broadcast FM, 5e3 for narrow-band voice |
| `deemphasis` | `tau_us` | us | build | f64, 1 to 10000, default 50 | 50 in Europe, 75 in North America |
| `rotate` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, no default | -600e3 to bring a carrier 600 kHz above the tuner centre to 0 Hz |
| `decimate` | `factor` | - | build | integer, 1 to 1024, no default | 10 to go from 2.4 MHz to 240 kHz |
| `decimate` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 100e3 for FM broadcast; default 0.4 times the output rate |
| `decimate` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the output rate |
| `decimate` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `decimate` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `interpolate` | `factor` | - | build | integer, 1 to 1024, no default | 10 to go from 240 kHz to 2.4 MHz |
| `interpolate` | `cutoff_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.4 times the input rate |
| `interpolate` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | default 0.1 times the input rate |
| `interpolate` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `interpolate` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `delay` | `samples` | samples | build | integer, 0 to 65536, no default | 63 to match the group delay of a 127-tap linear-phase filter |
| `nco` | `frequency_hz` | Hz | runtime | f64, -1000000000000 to 1000000000000, no default | 19e3 for the stereo pilot at 192 kHz |
| `nco` | `harmonic` | - | build | integer, 1 to 8, default 1 | 1; 2 for the 38 kHz subcarrier of a 19 kHz pilot |
| `nco` | `phase_turns` | - | build | f64, 0 to 1, default 0 | 0; 0.25 starts at +j |
| `stereo_pll` | `pilot_hz` | Hz | build | f64, 1 to 1000000000000, default 19000 | 19e3 for broadcast FM |
| `stereo_pll` | `natural_hz` | Hz | build | f64, 1 to 190, default 20 | 20 |
| `stereo_pll` | `pilot_level` | - | build | f64, 0.000001 to 1, default 0.1 | 0.1; for Q15 0.1 times the scale of the discriminator output |
| `stereo_pll` | `stereo` | - | runtime | choice auto / mono, default auto | auto; mono for a weak station |
| `noise_blank` | `threshold_db` | dB | runtime | f64, 6 to 40, default 15 | 15; lower blanks weaker impulses but also signal peaks |
| `noise_blank` | `tau_s` | s | build | f64, 0.001 to 1, default 0.01 | 0.01 |
| `noise_blank` | `hold_s` | s | build | f64, 0 to 0.01, default 0 | 0 |
| `noise_blank` | `lookahead_s` | s | build | f64, 0 to 0.001, default 0.00001 | 0.00001 |
| `auto_notch` | `taps` | - | build | integer, 8 to 256, default 32 | 32 at 8 to 12 kHz |
| `auto_notch` | `delay` | samples | build | integer, 1 to 64, default 8 | 8 |
| `auto_notch` | `mu` | - | runtime | f64, 0.0001 to 0.1, default 0.01 | 0.01; 0.001 for slow, gentle adaptation |
| `am_mod` | `carrier` | - | build | f64, 0 to 1, default 0.5 | 0.5, so that carrier (1 + depth) stays at most 1 |
| `am_mod` | `depth` | - | runtime | f64, 0 to 1, default 0.8 | 0.8; 0 sends the bare carrier, 1 is 100 % modulation |
| `ssb_mod` | `sideband` | - | runtime | choice usb / lsb, default usb | usb; lsb for amateur radio below 10 MHz |
| `ssb_mod` | `low_hz` | Hz | build | f64, 0 to 1000000000000, default 300 | 300 for voice |
| `ssb_mod` | `high_hz` | Hz | build | f64, 0 to 1000000000000, default 3000 | 3000 for voice |
| `ssb_mod` | `transition_hz` | Hz | build | f64, 0.000001 to 1000000000000, default 200 | 200 |
| `ssb_mod` | `attenuation_db` | dB | build | f64, 8 to 200, default 60 | 60 |
| `ssb_mod` | `max_taps` | - | build | integer, 1 to 65536, default 1023 | 1023 |
| `fm_stereo_mod` | `pilot_hz` | Hz | build | f64, 18000 to 20000, default 19000 | 19000 (broadcast) |
| `fm_stereo_mod` | `main` | - | build | f64, 0 to 1, default 0.9 | 0.9 (with pilot 0.09: peak 0.99) |
| `fm_stereo_mod` | `pilot` | - | runtime | f64, 0 to 0.2, default 0.09 | 0.09 (9 % of the deviation), 0 for mono |
| `frame_encode` | `preamble_bytes` | - | build | integer, 0 to 32, default 4 | 4; more for receivers that need time to settle |
| `frame_encode` | `idle` | - | build | choice zero / preamble / pn9, default zero | zero; preamble to keep a receiver's clock recovery busy; pn9 for QAM and PSK receivers |
| `frame_encode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `frame_decode` | `max_sync_errors` | - | build | integer, 0 to 4, default 0 | 0 for clean links, 2 for noisy ones |
| `frame_decode` | `emit_bad` | - | build | flag, default false | false; true to count or inspect damaged frames |
| `frame_decode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `frame_decode` | `rotations` | - | build | choice normal / both / four, default normal | normal; both behind a coherent BPSK psk_demod, four behind QPSK or qam_demod |
| `frame_decode` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qpsk | qpsk; qam16 to qam1024 behind qam_demod |
| `symbol_sync` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 1187.5 for RDS, 9600 for packet radio |
| `symbol_sync` | `ted` | - | build | choice gardner / mm, default gardner | gardner; mm at 2 samples per symbol with a locked carrier |
| `symbol_sync` | `loop_bw` | - | build | f64, 0.0001 to 0.1, default 0.01 | 0.01; 0.005 for weak signals, 0.02 for fast acquisition |
| `symbol_sync` | `damping` | - | build | f64, 0.1 to 4, default 0.7071 | 0.7071 |
| `symbol_sync` | `max_deviation` | - | build | f64, 0 to 0.05, default 0.005 | 0.005 (5000 ppm) |
| `symbol_sync` | `ted_gain` | - | build | f64, 0.000001 to 1000000, default 1 | 1.0 (the detector slope per symbol: about 1.08 for gardner and 1.78 for mm on a raised-cosine 0.35 input of amplitude 1) |
| `symbol_demap` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024 / real / fsk4, default bpsk | bpsk; real after an FSK discriminator, qpsk for QPSK, fsk4 for 4-FSK, 8psk for 8PSK, qam16 to qam1024 for QAM |
| `symbol_demap` | `scale` | - | runtime | f64, 0.000000001 to 1000000000, default 1 | 1.0; 2 / sigma^2 for log-likelihood ratios |
| `fsk_mod` | `levels` | - | build | integer, 2 to 4, default 2 | 2; 4 for M17 and DMR |
| `fsk_mod` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8; 4 before a duc |
| `fsk_mod` | `deviation_hz` | Hz | runtime | f64, 0 to 1000000000000, no default | symbol rate / 2 for 2-FSK with h = 1, symbol rate / 4 for GMSK |
| `fsk_mod` | `bt` | - | build | f64, 0 to 1, default 0 | 0 for FSK, 0.5 for GFSK and GMSK, 0.3 for GSM |
| `fsk_mod` | `span` | - | build | integer, 2 to 8, default 4 | 4 |
| `fsk_demod` | `levels` | - | build | integer, 2 to 4, default 2 | 2; 4 for M17 and DMR |
| `fsk_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 50000 for a GFSK packet link, 4800 for M17 |
| `fsk_demod` | `deviation_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | the deviation of the transmitter (its outer frequencies) |
| `fsk_demod` | `loop_bw` | - | build | f64, 0.0001 to 0.1, default 0.01 | 0.01; 0.005 for weak signals, 0.02 for fast acquisition |
| `afc` | `time_constant_s` | s | build | f64, 0.000001 to 1000000, default 0.5 | 0.5; 0.05 for fast acquisition |
| `afc` | `max_offset_hz` | Hz | build | f64, 0.000001 to 1000000000000, no default | 20000 for 20 ppm at 868 MHz |
| `afc` | `hold` | - | runtime | flag, default false | false; true while a packet is received |
| `afc` | `carrier_hz` | Hz | build | f64, 0 to 1000000000000, default 0 | 868e6; 0 when the RF frequency is not known |
| `costas` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk; the constellation of the transmitter |
| `costas` | `loop_bw` | - | build | f64, 0.0001 to 0.2, default 0.02 | 0.02; 0.005 for weak signals, 0.05 for fast acquisition |
| `costas` | `damping` | - | build | f64, 0.1 to 4, default 0.7071 | 0.7071 |
| `costas` | `max_offset` | - | build | f64, 0 to 0.25, default 0.05 | 0.05 (5 % of the symbol rate) |
| `psk_mod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk, qpsk or 8psk (qam16 and qam64 are refused: qam_mod) |
| `psk_mod` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `psk_mod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `psk_mod` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `psk_mod` | `differential` | - | build | flag, default false | false; true for a receiver without carrier recovery |
| `psk_mod` | `variant` | - | build | choice plain / pi4 / offset, default plain | plain; pi4 for pi/4-DQPSK (TETRA), offset for OQPSK (IEEE 802.15.4) |
| `psk_demod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk, qpsk or 8psk (qam16 and qam64 are refused: qam_mod) |
| `psk_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 for 50 kbit/s QPSK |
| `psk_demod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `psk_demod` | `span` | - | build | integer, 4 to 32, default 10 | 10 |
| `psk_demod` | `differential` | - | build | flag, default false | false; true for differentially coded signals (no carrier loop) |
| `psk_demod` | `sync_bw` | - | build | f64, 0.0001 to 0.1, default 0.005 | 0.005; up to 0.01 for a faster acquisition |
| `psk_demod` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.02 | 0.02; wider for large frequency offsets |
| `psk_demod` | `max_offset` | - | build | f64, 0 to 0.25, default 0.05 | 0.05; above the largest carrier offset in cycles per symbol |
| `psk_demod` | `variant` | - | build | choice plain / pi4 / offset, default plain | plain; pi4 for pi/4-DQPSK (TETRA), offset for OQPSK (IEEE 802.15.4) |
| `psk_demod` | `equalizer_taps` | - | build | integer, 0 to 63, default 0 | 0 (off); 11 to 15 against multipath |
| `psk_demod` | `equalizer_feedback_taps` | - | build | integer, 0 to 63, default 0 | 0 (linear); 5 for channels with deep spectral nulls |
| `qam_mod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_mod` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `qam_mod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `qam_mod` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `qam_demod` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 |
| `qam_demod` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `qam_demod` | `span` | - | build | integer, 4 to 32, default 10 | 10 (the span of the transmitter) |
| `qam_demod` | `equalizer_taps` | - | build | integer, 0 to 63, default 11 | 11; 15 against stronger multipath |
| `qam_demod` | `sync_bw` | - | build | f64, 0.0001 to 0.1, no default | the default of the constellation; up to 0.01 for a faster acquisition |
| `qam_demod` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.0025 | 0.0025; wider for phase noise |
| `rds_demod` | `sync_bw` | - | build | f64, 0.0001 to 0.1, default 0.01 | 0.01 |
| `rds_demod` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.01 | 0.01 |
| `rds_decode` | `emit_bad` | - | build | flag, default false | false; true to see damaged groups |
| `rds_decode` | `max_bad` | - | build | integer, 0 to 50, default 10 | 10 |
| `hdlc_decode` | `nrzi` | - | build | flag, default true | true for AX.25 and APRS |
| `hdlc_decode` | `emit_bad` | - | build | flag, default false | false; true to count or inspect damaged frames |
| `hdlc_encode` | `nrzi` | - | build | flag, default true | true for AX.25 and APRS |
| `hdlc_encode` | `preamble_flags` | - | build | integer, 1 to 1024, default 32 | 32 (about 210 ms at 1200 Bd); more for slow receivers |
| `hdlc_encode` | `tail_flags` | - | build | integer, 1 to 64, default 4 | 4 |
| `ook_mod` | `samples_per_symbol` | - | build | integer, 1 to 4096, no default | 500 for 2000 bit/s at 1 MHz |
| `ook_mod` | `level` | - | build | f64, 0 to 1, default 0.9 | 0.9 |
| `ook_demod` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 2000 for a 433 MHz sensor |
| `ook_demod` | `track_symbols` | - | build | integer, 1 to 100000, default 32 | 32; 8 for short bursts |
| `adsb_decode` | `min_snr_db` | dB | build | f64, 0 to 60, default 6 | 6; 10 to suppress weak and false preambles |
| `equalize` | `taps` | - | build | integer, 3 to 63, default 11 | 11; 15 to 21 for long echoes |
| `equalize` | `feedback_taps` | - | build | integer, 0 to 63, default 0 | 0; 3 to 5 for channels with deep spectral nulls |
| `equalize` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qpsk | qpsk; the constellation of the transmitter |
| `equalize` | `mu_cma` | - | runtime | f64, 0.00001 to 1, no default | the default of the constellation |
| `equalize` | `mu_dd` | - | runtime | f64, 0.00001 to 1, default 0.02 | 0.02 |
| `equalize` | `cma_symbols` | - | build | integer, 0 to 4294967295, no default | the default of the constellation; 0 for decision mode only, 4294967295 for the blind mode only |
| `equalize` | `phase_bw` | - | build | f64, 0 to 0.2, default 0.02 | 0.02; 0 without a carrier loop after it or for differential detection |
| `rds_encode` | `pi` | - | build | integer, 0 to 65535, no default | 53539 (0xD123) |
| `rds_encode` | `pty` | - | build | integer, 0 to 31, default 0 | 0 (none), 10 (pop music) |
| `rds_encode` | `tp` | - | build | flag, default false | false |
| `fm_stereo_rds_mod` | `pilot_hz` | Hz | build | f64, 18000 to 20000, default 19000 | 19000 (broadcast) |
| `fm_stereo_rds_mod` | `main` | - | build | f64, 0 to 1, default 0.87 | 0.87 (with pilot 0.09 and rds 0.04: sum 1.0, peak about 1.002) |
| `fm_stereo_rds_mod` | `pilot` | - | runtime | f64, 0 to 0.2, default 0.09 | 0.09 (9 % of the deviation), 0 for mono |
| `fm_stereo_rds_mod` | `rds` | - | runtime | f64, 0 to 0.2, default 0.04 | 0.04 (4 % of the deviation, about 3 kHz) |
| `morse_encode` | `wpm` | - | build | f64, 5 to 60, default 20 | 20 |
| `morse_encode` | `char_wpm` | - | build | f64, 0 to 100, default 0 | 0 (same as wpm); 18 with wpm 10 for Farnsworth timing |
| `morse_encode` | `rise_ms` | - | build | f64, 0 to 50, default 5 | 5 |
| `morse_decode` | `wpm` | - | build | f64, 5 to 60, default 20 | 20; near the speed of the sender |
| `morse_decode` | `wpm_max` | - | build | f64, 5 to 100, default 40 | 40 |
| `morse_decode` | `threshold` | - | build | f64, 0 to 1000000, default 0 | 0 (adaptive); a fixed level for a known signal |
| `channelize` | `channels` | - | build | integer, 4 to 256, default 16 | 16 |
| `channelize` | `taps_per_branch` | - | build | integer, 4 to 32, default 8 | 8 for 0.5 / 1.0, 24 for 0.4 / 0.6 |
| `channelize` | `passband` | ratio | build | f64, 0.000001 to 1.5, default 0.5 | 0.5 (search grid), 0.4 (channel plan) |
| `channelize` | `stopband` | ratio | build | f64, 0.000001 to 1.5, default 1 | 1.0 (search grid), 0.6 (channel plan) |
| `channelize` | `attenuation_db` | dB | build | f64, 20 to 120, default 60 | 60 |
| `channel_select` | `channel` | - | build | integer, any value, no default | 0 (the centre channel), -1 the channel below |
| `band_pulse_detect` | `modulation` | - | build | choice ook / fsk / auto, default auto | auto |
| `band_pulse_detect` | `min_snr_db` | dB | runtime | f64, 0 to 60, default 9 | 9 |
| `band_pulse_detect` | `min_pulse_us` | us | build | f64, 0.1 to 100000, default 40 | 40 |
| `band_pulse_detect` | `max_gap_ms` | - | build | f64, 0.01 to 10000, default 10 | 10 |
| `band_pulse_detect` | `gap_ratio` | - | build | f64, 1 to 1000, default 10 | 10 |
| `band_pulse_detect` | `max_pulses` | - | build | integer, 1 to 65536, default 1200 | 1200 |
| `band_pulse_detect` | `center_hz` | Hz | build | f64, -1000000000000 to 1000000000000, default 0 | 433920000 |
| `adsb_parse` | `ref_lat` | - | build | f64, -90 to 90, default 0 | 0 (off); the receiver latitude in degrees, north positive |
| `adsb_parse` | `ref_lon` | - | build | f64, -180 to 180, default 0 | 0 (off); the receiver longitude in degrees, east positive |
| `adsb_parse` | `max_age_s` | s | build | f64, 0.001 to 3600, default 10 | 10; an aircraft moves little in that time |
| `sensor_decode` | `decoders` | - | build | integer, 1 to 65535, default 65535 | 65535 (all); bit 0 wh2, 1 nexus, 2 oregon_v21, 3 wh1080, 4 lacrosse_tx29, 5 bresser_3ch, 6 lacrosse_tx35, 7 ecowitt, 8 wh55, 9 wh51, 10 wn34, 11 wh31e, 12 wh45, 13 ws80, 14 ws90, 15 ws85 |
| `sensor_decode` | `merge_s` | s | build | f64, 0 to 3600, default 2 | 2; the time a sender needs for its repeats |
| `sensor_decode` | `emit_unknown` | - | build | flag, default false | false; true to analyse a new device |
| `sensor_decode` | `center_hz` | Hz | build | integer, 0 to 4000000000, default 0 | 433920000; 0 writes the offset from the band centre |
| `sensor_encode` | `repeats` | - | build | integer, 0 to 64, default 0 | 0 (the figure of the device); 22 for bresser_3ch, 3 for wh2 |
| `pulse_key` | `guard_us` | us | build | integer, 0 to 1000000, default 20000 | 20000; longer than the repeat gap of the devices (8000) |
| `pulse_key` | `mode` | - | build | choice ook / fsk, default ook | ook; fsk for the 868 MHz sensors (lacrosse_tx29, lacrosse_tx35) |
| `symbol_map` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk; qpsk, 8psk or qam16 to qam1024 for more bits per symbol |
| `symbol_map` | `differential` | - | build | flag, default false | false; true for a receiver without carrier recovery |
| `symbol_map` | `variant` | - | build | choice plain / pi4, default plain | plain; pi4 for pi/4-DQPSK (TETRA) |
| `iq_offset` | `samples_per_symbol` | - | build | integer, 2 to 1024, no default | 8 (the samples per symbol of the modulator) |
| `iq_offset` | `part` | - | build | choice imag / real, default imag | imag in a transmitter, real in a receiver |
| `qam_acquire` | `correct` | - | build | flag, default false | false behind a receiver that takes the estimate; true in front of a costas |
| `qam_frame_encode` | `preamble_bytes` | - | build | integer, 0 to 32, default 4 | 4; more for receivers that need time to settle |
| `qam_frame_encode` | `idle` | - | build | choice zero / preamble / pn9, default zero | zero; preamble to keep a receiver's clock recovery busy; pn9 for QAM and PSK receivers |
| `qam_frame_encode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `qam_frame_encode` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_frame_encode` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `qam_frame_encode` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `qam_frame_encode` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `qam_frame_encode` | `scrambler` | - | build | choice multiplicative / none, default multiplicative | multiplicative; none for a link to a receiver without the descrambler |
| `qam_frame_encode` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `qam_frame_decode` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `qam_frame_decode` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 |
| `qam_frame_decode` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `qam_frame_decode` | `span` | - | build | integer, 4 to 32, default 10 | 10 (the span of the transmitter) |
| `qam_frame_decode` | `equalizer_taps` | - | build | integer, 0 to 63, default 11 | 11; 15 against stronger multipath |
| `qam_frame_decode` | `sync_bw` | - | build | f64, 0.0001 to 0.1, no default | the default of the constellation; up to 0.01 for a faster acquisition |
| `qam_frame_decode` | `carrier_bw` | - | build | f64, 0.0001 to 0.2, default 0.0025 | 0.0025; wider for phase noise |
| `qam_frame_decode` | `max_sync_errors` | - | build | integer, 0 to 4, default 0 | 0 for clean links, 2 for noisy ones |
| `qam_frame_decode` | `emit_bad` | - | build | flag, default false | false; true to count or inspect damaged frames |
| `qam_frame_decode` | `whitening` | - | build | choice none / pn9, default none | none; pn9 for links whose data has long runs of equal bits |
| `qam_frame_decode` | `frame_timeout` | - | build | integer, 0 to 1048576, no default | the default of the constellation (four checks of the demodulator); above the longest pause of the sender between frames; 0 for off |
| `qam_frame_decode` | `scrambler` | - | build | choice multiplicative / none, default multiplicative | multiplicative; none for a link to a receiver without the descrambler |
| `qam_frame_decode` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `pulse_shape` | `samples_per_symbol` | - | build | integer, 2 to 64, no default | 8 |
| `pulse_shape` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35; 0.2 for a narrow spectrum, 0.5 to 1 for easy timing recovery |
| `pulse_shape` | `span` | - | build | integer, 4 to 32, default 10 | 10; 16 or more for less intersymbol interference |
| `pulse_match` | `symbol_rate_hz` | Hz | build | f64, 0.001 to 1000000000000, no default | 25000 |
| `pulse_match` | `rolloff` | - | build | f64, 0.05 to 1, default 0.35 | 0.35 (the roll-off of the transmitter) |
| `pulse_match` | `span` | - | build | integer, 4 to 32, default 10 | 10 (the span of the transmitter) |
| `noise` | `sigma` | - | runtime | f64, 0 to 16, default 0.1 | 0.1; 0.01 for a noise floor 40 dB below full scale |
| `noise` | `seed` | - | build | integer, 0 to 9007199254740991, default 0 | 0; any other value gives another sequence |
| `noise` | `stream` | - | build | integer, 0 to 9007199254740991, default 1 | 1; two nodes with the same seed and different streams are independent |
| `scramble` | `bits` | - | build | integer, 1 to 8, default 1 | 1 for sign scrambling; 2 for the four quadrants as DVB-S2 |
| `scramble` | `inverse` | - | build | flag, default false | false at the transmitter; true at the receiver |
| `scramble` | `key` | - | build | choice prbs5 / prbs7 / prbs9 / prbs10 / prbs11 / prbs15, default prbs15 | prbs15; a shorter key repeats after 2^n - 1 bits |
| `scramble` | `seed` | - | build | integer, 1 to 32767, default 1 | 1; any other value starts the key elsewhere |
| `bit_scramble` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `bit_scramble` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk for a plain bit stream; the constellation of the modulator after it |
| `bit_descramble` | `polynomial` | - | build | choice x23_x18 / x23_x5 / x17_x12 / x58_x39, default x23_x18 | x23_x18 (ITU-T V.32 to V.34); x17_x12 for G3RUH packet radio |
| `bit_descramble` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default bpsk | bpsk for a plain bit stream; the constellation of the modulator after it |
| `snr_estimate` | `constellation` | - | build | choice bpsk / qpsk / 8psk / qam16 / qam64 / qam256 / qam1024, default qam16 | qam16; qam64 to qam1024 for a good SNR, qpsk for a weak one (bpsk and 8psk are refused: psk_mod) |
| `snr_estimate` | `window` | - | build | integer, 64 to 1048576, default 4096 | 4096; more for a steadier estimate, fewer to follow a fading signal |
| `correlate` | `code` | - | build | choice prbs5 / prbs7 / prbs9 / prbs10 / prbs11 / prbs15, default prbs7 | prbs7 (127 chips); prbs10 (1023 chips) for more processing gain |
| `correlate` | `seed` | - | build | integer, 1 to 32767, default 1 | 1; the seed of the transmitter |
| `correlate` | `samples_per_chip` | - | build | integer, 1 to 16, default 1 | 1 at the chip rate; 2 or 4 with oversampling |
| `correlate` | `fft_size` | - | build | integer, 0 to 65536, default 0 | 0 (automatic, 4 L); the smallest power of two of at least 2 L to save memory |

<!-- blocks-table:end -->
