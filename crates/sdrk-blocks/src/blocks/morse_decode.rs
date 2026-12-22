//! `morse_decode`: the envelope of a keyed carrier or tone to text packets, with an adaptive
//! threshold and a decoder that estimates the speed.

use sdrk_kernels::{Delay, Progress, Rate, Ratio, RatioKind};
use sdrk_proto::morse::{Decoder, Emit};
use sdrk_proto::{MAX_PACKET_BYTES, Packet, PacketFlags};

use sdrk_core::num::flush_denormal as flush;

use super::{hz, unknown};
use crate::block::{Block, BlockTiming, ParamValue};
use crate::describe::{
    BlockDescription, Mutability, ParamDesc, ParamKind, PortDesc, PortType, Unit,
};
use crate::error::{Error, Result};
use crate::ports::Packets;
use crate::storage::{Plan, Storage};

/// Fewest samples per unit at `wpm_max` (`OutOfRange` of `wpm_max` below; B-morse_decode-1).
const MIN_SAMPLES_PER_UNIT: f64 = 8.0;

/// Where the threshold lies between the noise and the signal level (B-morse_decode-3).
const THRESHOLD_POSITION: f32 = 0.5;

/// Half width of the hysteresis around the threshold, as a part of the span (B-morse_decode-3).
const HYSTERESIS: f32 = 0.05;

/// Time constant of the smoothing in units of the hint speed (B-morse_decode-3).
const SMOOTH_UNITS: f64 = 0.125;

/// Time constant of the slow level trackers in units of the hint speed (B-morse_decode-3).
const TRACK_UNITS: f64 = 20.0;

/// The key is down only above the noise mean plus this many standard deviations of the
/// smoothed noise (B-morse_decode-3).
const NOISE_SIGMAS: f32 = 4.0;

/// Time constant of the noise statistics in units of the hint speed (B-morse_decode-3).
const NOISE_UNITS: f64 = 8.0;

/// A run shorter than this part of a unit at `wpm_max` is merged (B-morse_decode-4).
const GLITCH_FRACTION: f64 = 1.0 / 3.0;

/// Description of the `morse_decode` block.
pub static DESCRIPTION: BlockDescription = BlockDescription {
    kind: "morse_decode",
    summary: "Decodes Morse code (CW) from the envelope of a keyed carrier or tone to text \
        packets.",
    details: "Reads the envelope of a keyed carrier or tone (for example mag after a narrow \
        ddc) as one f32 per sample (a value that is not finite counts as 0). A one-pole smoother with a time constant of 1/8 unit at \
        the speed wpm removes the noise; the level trackers follow the signal level (peak hold, \
        decaying towards the noise level in 20 units) and the noise level (minimum hold, \
        rising in 20 units while the key is up) and the key is down when the smoothed value is \
        above the middle between them plus 5 % of their span, up when it is below the middle \
        minus 5 %; the threshold is at least the mean plus 4 standard deviations of the \
        smoothed envelope while the key is up (learned from the key-up samples, so noise alone \
        gives no key down) and the key is up when the signal level does not exceed that. With \
        threshold above 0 the level is fixed instead (a value above it is key down). A change \
        of the key state counts only after it has lasted a third of a unit at wpm_max (at \
        least 2 samples), shorter changes are merged into the surrounding run. The runs go to the \
        Morse decoder: it keeps the last 16 key-down runs, finds the dot and dash lengths as \
        the two clusters of the 20th and 80th percentile (a window of equal runs follows the \
        previous estimate, at the start the speed wpm), calls a run a dash from half way \
        between them, ends a character after a key-up run of 2 dot lengths and a word after \
        5, forgets the speed after 20 word gaps of silence, and looks the characters up in \
        the table of ITU-R M.1677-1 (a sequence without a code is ?). One packet per word: \
        the characters up to the word gap (or 256 characters), without the space; the index \
        is the input sample index of the first key-down sample of the word, counted since \
        construction or reset. The estimated speed is wpm() and the counters are unknown(), \
        overflow() and uncertain(). Pitfall: a transmission that starts with several equal \
        elements (E, T, 5) is decoded with the speed wpm until the first character with a dot \
        and a dash settles the estimate; start with a preamble such as VVV, or set wpm near \
        the speed of the sender. Pitfall: Farnsworth text (char_wpm above wpm of the sender) with a gap between \
        characters of 5 dot lengths or more comes out as one packet per character, because the \
        decoder takes a key-up run of 5 dots for a word gap. Pitfall: the first block (four \
        after the start or a reset only learns the noise level and gives no key down, so the \
        stream must begin with noise or silence of about a unit; a signal on from the first \
        sample is taken for noise until the key has been up for some blocks. Pitfall: the front end sets the noise bandwidth; \
        100 to 250 Hz is right for CW up to 30 wpm.",
    inputs: &[PortDesc {
        name: "in",
        types: &[PortType::F32],
        description: "The envelope of the keyed signal, at least 8 samples per unit at \
            wpm_max.",
    }],
    outputs: &[PortDesc {
        name: "out",
        types: &[PortType::Packets],
        description: "The decoded words as ASCII text (upper case), one packet per word.",
    }],
    params: &[
        ParamDesc {
            name: "wpm",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 5.0,
                max: 60.0,
                default: Some(20.0),
            },
            typical: "20; near the speed of the sender",
            mutability: Mutability::Build,
            description: "Speed hint in words per minute: the starting estimate of the dot \
                length and the time constant of the smoother.",
        },
        ParamDesc {
            name: "wpm_max",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 5.0,
                max: 100.0,
                default: Some(40.0),
            },
            typical: "40",
            mutability: Mutability::Build,
            description: "Fastest speed expected, at least wpm: the shortest run that counts \
                is a third of a unit at this speed, and a unit at this speed needs 8 samples.",
        },
        ParamDesc {
            name: "threshold",
            unit: Unit::None,
            kind: ParamKind::F64 {
                min: 0.0,
                max: 1.0e6,
                default: Some(0.0),
            },
            typical: "0 (adaptive); a fixed level for a known signal",
            mutability: Mutability::Build,
            description: "Fixed level of the smoothed envelope above which the key is down; 0 \
                is the adaptive threshold.",
        },
    ],
    required: &[],
};

/// Configuration of [`MorseDecodeBlock`].
///
/// ```
/// use sdrk_blocks::MorseDecodeConfig;
/// let cfg = MorseDecodeConfig::default();
/// assert_eq!((cfg.wpm, cfg.wpm_max, cfg.threshold), (20.0, 40.0, 0.0));
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(8000)?).is_ok());
/// // 40 wpm at 200 Hz is 5 samples per unit: too few.
/// assert!(cfg.validate(sdrk_kernels::Rate::hz(200)?).is_err());
/// # Ok::<(), sdrk_blocks::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MorseDecodeConfig {
    /// Speed hint in words per minute (5 to 60).
    pub wpm: f64,
    /// Fastest speed expected in words per minute (`wpm` to 100).
    pub wpm_max: f64,
    /// Fixed threshold (0: adaptive).
    pub threshold: f64,
}

impl Default for MorseDecodeConfig {
    fn default() -> Self {
        Self {
            wpm: 20.0,
            wpm_max: 40.0,
            threshold: 0.0,
        }
    }
}

fn out_of_range(name: &'static str, min: f64, max: f64, got: f64) -> Error {
    Error::OutOfRange {
        name,
        min,
        max,
        got,
    }
}

impl MorseDecodeConfig {
    /// Checks the ranges and that a unit at `wpm_max` has at least 8 samples at `rate`.
    ///
    /// # Errors
    /// `OutOfRange` of `wpm`, `wpm_max` or `threshold`.
    pub fn validate(&self, rate: Rate) -> Result<()> {
        if !(5.0..=60.0).contains(&self.wpm) {
            return Err(out_of_range("wpm", 5.0, 60.0, self.wpm));
        }
        if !(self.wpm..=100.0).contains(&self.wpm_max) {
            return Err(out_of_range("wpm_max", self.wpm, 100.0, self.wpm_max));
        }
        if !(0.0..=1.0e6).contains(&self.threshold) {
            return Err(out_of_range("threshold", 0.0, 1.0e6, self.threshold));
        }
        let fastest = hz(rate) * 1.2 / MIN_SAMPLES_PER_UNIT;
        if self.wpm_max > fastest {
            return Err(out_of_range("wpm_max", self.wpm, fastest, self.wpm_max));
        }
        Ok(())
    }

    /// Sets a parameter by its description name; checks kind and range.
    ///
    /// # Errors
    /// `UnknownParameter`, `WrongParamType`, `OutOfRange`.
    pub fn set(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let p = DESCRIPTION.param(name).ok_or(Error::UnknownParameter)?;
        p.check(&value)?;
        match p.name {
            "wpm" => self.wpm = value.as_f64()?,
            "wpm_max" => self.wpm_max = value.as_f64()?,
            "threshold" => self.threshold = value.as_f64()?,
            _ => return unknown(),
        }
        Ok(())
    }

    /// Current value of a parameter.
    ///
    /// # Errors
    /// `UnknownParameter`.
    pub fn get(&self, name: &str) -> Result<ParamValue> {
        match name {
            "wpm" => Ok(ParamValue::F64(self.wpm)),
            "wpm_max" => Ok(ParamValue::F64(self.wpm_max)),
            "threshold" => Ok(ParamValue::F64(self.threshold)),
            _ => unknown(),
        }
    }
}

/// Morse decoder: the key envelope in (`f32`), [`Packets`] of text out, one per word. The
/// word in progress is in the storage (`MAX_PACKET_BYTES`, 256 bytes), so the block stays
/// within the 512 bytes of a primitive block (B-morse_decode-5).
///
/// ```
/// use sdrk_kernels::Rate;
/// use sdrk_blocks::{ArenaStorage, Block, MorseDecodeBlock, MorseDecodeConfig, Packet};
/// let cfg = MorseDecodeConfig::default();
/// let mut mem = vec![0u8; MorseDecodeBlock::<ArenaStorage<'_>>::storage_bytes(&cfg, Rate::hz(1000)?)?];
/// let mut arena = ArenaStorage::new(&mut mem);
/// let mut dec = MorseDecodeBlock::new(&cfg, Rate::hz(1000)?, &mut arena)?;
/// // "K" (-.-) at 20 wpm and 1000 Hz: units of 60 samples, then silence for the word gap.
/// let mut env = vec![0.0f32; 240];
/// for (on, n) in [(1, 180), (0, 60), (1, 60), (0, 60), (1, 180), (0, 600)] {
///     env.extend(std::iter::repeat_n(on as f32, n));
/// }
/// let mut out = [Packet::default(); 4];
/// let p = dec.process(&env, &mut out)?;
/// assert_eq!(p.consumed, env.len());
/// assert_eq!((p.produced, out[0].data()), (1, &b"K"[..]));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
// The flags are independent states of the detector and the noise blocks.
#[allow(clippy::struct_excessive_bools)]
pub struct MorseDecodeBlock<S: Storage> {
    config: MorseDecodeConfig,
    /// The input sample rate in Hz.
    rate_hz: f64,
    decoder: Decoder,
    /// Smoothing coefficient of the envelope.
    smooth: f32,
    /// Shortest key state that counts, in samples.
    glitch: u32,
    /// The smoothed envelope.
    y: f32,
    /// Whether the first sample has been seen (it starts the smoother and the trackers).
    started: bool,
    /// The signal level must exceed this for a key down: infinity before the first quiet block
    /// has been folded in, then the noise floor (at least 1e-12).
    gate: f32,
    /// Samples between two updates of the levels, the threshold and the noise statistics (the
    /// smoothed value changes slowly).
    stride: u32,
    /// The coefficients of the peak rise and of the slow trackers for one update.
    smooth_s: f32,
    slow_s: f32,
    /// Updates in a block of the noise statistics.
    blk_target: u32,
    /// The smoothed value above which the key goes down and below which it goes up again
    /// (infinity: no key down).
    t_on: f32,
    t_off: f32,
    /// Samples until the next update (counts down from `stride`).
    phase: u32,
    /// Signal level (peak hold).
    sig: f32,
    /// Noise level (minimum hold).
    noise: f32,
    /// Mean of the smoothed envelope in the quiet blocks (key up, away from an edge).
    mu: f64,
    /// Variance of the smoothed envelope in the quiet blocks.
    var: f64,
    /// Quiet blocks folded into `mu` and `var` so far (saturating).
    n_blk: u32,
    /// Key-up samples since the key went up (the tail of the smoother does not count as noise).
    quiet: u32,
    /// Samples after which the tail of the smoother has died away (four time constants); also
    /// the length of a block of the noise statistics.
    settle: u32,
    /// Weight of one block in the one-pole average of the statistics.
    beta: f64,
    /// The block in progress: the updates that entered the sums, the sum and the sum of
    /// squares, and whether it has stayed quiet.
    blk_n: u32,
    blk_sum: f64,
    blk_sq: f64,
    blk_quiet: bool,
    /// The last quiet block, waiting for the next block to be quiet too: samples, sum, sum of
    /// squares (0 samples: none).
    pend_n: u32,
    pend_sum: f64,
    pend_sq: f64,
    /// Whether the key is down according to the threshold.
    raw: bool,
    /// The key state the decoder has been given.
    committed: bool,
    /// Samples since `committed` and `raw` differ.
    pending: u32,
    /// Samples given to the decoder (the index of the next one).
    fed: u64,
    /// The word in progress (`MAX_PACKET_BYTES` bytes of the storage).
    word: S::Buf<u8>,
    wlen: usize,
    wstart: u64,
    /// Input samples since construction or reset.
    count: u64,
    /// At most one packet per this many input samples.
    max_per_input: Ratio,
}

impl<S: Storage> core::fmt::Debug for MorseDecodeBlock<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MorseDecodeBlock")
            .field("config", &self.config)
            .field("rate_hz", &self.rate_hz)
            .field("decoder", &self.decoder)
            .field("word", &self.word.as_ref().get(..self.wlen))
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl<S: Storage> MorseDecodeBlock<S> {
    /// Creates the block; the word in progress is in `storage` ([`Self::storage_bytes`]).
    ///
    /// # Errors
    /// `OutOfRange` for an invalid configuration or a rate with fewer than 8 samples per unit
    /// at `wpm_max`, `Storage` if `storage` is too small.
    pub fn new(config: &MorseDecodeConfig, rate_in: Rate, storage: &mut S) -> Result<Self> {
        config.validate(rate_in)?;
        let word = storage.alloc::<u8>(MAX_PACKET_BYTES)?;
        let fs = hz(rate_in);
        let unit = fs * 1.2 / config.wpm;
        let settle = (4.0 * (1.0 + SMOOTH_UNITS * unit)) as u32;
        let smooth = (1.0 / (1.0 + SMOOTH_UNITS * unit)) as f32;
        let slow = (1.0 / (1.0 + TRACK_UNITS * unit)) as f32;
        let stride = (settle / 32).clamp(1, 4);
        // The small addition keeps a quotient that rounding leaves just below a whole number.
        let unit_min = fs * 1.2 / config.wpm_max;
        let glitch = (libm::floor(GLITCH_FRACTION * unit_min + 1e-6) as u32).max(2);
        Ok(Self {
            config: *config,
            rate_hz: fs,
            decoder: Decoder::new(unit as f32)?,
            smooth,
            glitch,
            y: 0.0,
            started: false,
            sig: 0.0,
            noise: 0.0,
            mu: 0.0,
            var: 0.0,
            n_blk: 0,
            gate: f32::INFINITY,
            stride,
            smooth_s: (1.0 - libm::pow(1.0 - f64::from(smooth), f64::from(stride))) as f32,
            slow_s: (1.0 - libm::pow(1.0 - f64::from(slow), f64::from(stride))) as f32,
            blk_target: (settle / stride).max(1),
            t_on: f32::INFINITY,
            t_off: f32::INFINITY,
            phase: stride,
            quiet: u32::MAX / 2,
            settle,
            beta: f64::from(settle) / (f64::from(settle) + NOISE_UNITS * unit),
            blk_n: 0,
            blk_sum: 0.0,
            blk_sq: 0.0,
            blk_quiet: true,
            pend_n: 0,
            pend_sum: 0.0,
            pend_sq: 0.0,
            raw: false,
            committed: false,
            pending: 0,
            fed: 0,
            word,
            wlen: 0,
            wstart: 0,
            count: 0,
            // A word needs a key-down run of `glitch` samples and a gap of five of them.
            max_per_input: Ratio::new(1, 6 * u64::from(glitch))?,
        })
    }

    /// Exact bytes of storage the block needs: the word in progress, `MAX_PACKET_BYTES` bytes.
    ///
    /// # Errors
    /// `OutOfRange` for an invalid configuration.
    pub fn storage_bytes(config: &MorseDecodeConfig, rate_in: Rate) -> Result<usize> {
        config.validate(rate_in)?;
        let mut plan = Plan::default();
        plan.add::<u8>(MAX_PACKET_BYTES)?;
        Ok(plan.bytes())
    }

    /// Input samples consumed since construction or the last reset.
    pub fn position(&self) -> u64 {
        self.count
    }

    /// The speed now estimated, in words per minute (`wpm` before the first runs).
    pub fn wpm(&self) -> f64 {
        self.rate_hz * 1.2 / f64::from(self.decoder.dot_samples())
    }

    /// Characters returned as `?` (a sequence of dots and dashes without a code).
    pub fn unknown(&self) -> u32 {
        self.decoder.unknown()
    }

    /// Characters discarded for having more than 8 key-down runs.
    pub fn overflow(&self) -> u32 {
        self.decoder.overflow()
    }

    /// Characters with a run within 20 % of the split between dots and dashes.
    pub fn uncertain(&self) -> u32 {
        self.decoder.uncertain()
    }

    /// One update of the level trackers, the threshold and the block of the noise statistics
    /// with the smoothed value `y`, every `stride` samples. A block is folded into the mean and
    /// the variance only if it and the next one were quiet (the key up, the tail of the
    /// smoother gone), so that the rising edge in front of an element, which the threshold
    /// takes some samples to see, does not count as noise.
    // `always`: part of the per-sample loop of `run`, the whole of which is the block.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn update(&mut self, y: f32) {
        self.quiet = if self.raw {
            0
        } else if self.quiet <= self.settle {
            self.quiet + self.stride
        } else {
            self.quiet
        };
        self.blk_quiet = self.blk_quiet && !self.raw && self.quiet > self.settle;
        let yd = f64::from(y);
        self.blk_n += 1;
        self.blk_sum += yd;
        self.blk_sq += yd * yd;
        if self.blk_n >= self.blk_target {
            self.end_block();
        }
        // Peak hold, decaying towards the noise level; minimum hold, rising while the key is up.
        // The peak rises as fast as the smoother, so a burst of a few samples hardly moves it.
        self.sig = if y > self.sig {
            self.sig + self.smooth_s * (y - self.sig)
        } else {
            self.sig - (self.sig - self.noise) * self.slow_s
        };
        if y < self.noise {
            self.noise = y;
        } else if !self.raw {
            self.noise += (y - self.noise) * self.slow_s;
        }
        let span = self.sig - self.noise;
        // The first block after the start or a reset only learns the noise: no key down (the
        // gate is infinite until a quiet block has been folded in).
        if span <= 0.0 || self.sig <= self.gate {
            self.t_on = f32::INFINITY;
            self.t_off = f32::INFINITY;
        } else {
            let t = (self.noise + THRESHOLD_POSITION * span).max(self.gate);
            let h = HYSTERESIS * span;
            self.t_on = t + h;
            self.t_off = t - h;
        }
    }

    /// Ends the block of the noise statistics.
    #[cold]
    #[inline(never)]
    fn end_block(&mut self) {
        self.y = flush(self.y);
        self.sig = flush(self.sig);
        self.noise = flush(self.noise);
        if self.blk_quiet && self.blk_n > 0 {
            if self.n_blk == 0 {
                // The first quiet block is folded at once: the stream starts with noise.
                self.pend_n = self.blk_n;
                self.pend_sum = self.blk_sum;
                self.pend_sq = self.blk_sq;
                self.fold_pending();
            } else {
                if self.pend_n > 0 {
                    self.fold_pending();
                }
                self.pend_n = self.blk_n;
                self.pend_sum = self.blk_sum;
                self.pend_sq = self.blk_sq;
            }
        } else {
            self.pend_n = 0;
        }
        self.blk_n = 0;
        self.blk_sum = 0.0;
        self.blk_sq = 0.0;
        self.blk_quiet = true;
    }

    /// Folds the pending quiet block into the mean and the variance.
    fn fold_pending(&mut self) {
        let count = f64::from(self.pend_n);
        let mean = self.pend_sum / count;
        let spread = (self.pend_sq / count - mean * mean).max(0.0);
        self.n_blk = self.n_blk.saturating_add(1);
        let weight = self.beta.max(1.0 / f64::from(self.n_blk));
        let shift = mean - self.mu;
        self.mu += weight * shift;
        self.var =
            (1.0 - weight) * self.var + weight * spread + weight * (1.0 - weight) * shift * shift;
        let floor = (self.mu + f64::from(NOISE_SIGMAS) * libm::sqrt(self.var.max(0.0))) as f32;
        self.gate = floor.max(1.0e-12);
        self.pend_n = 0;
    }

    /// Starts the smoother and the level trackers at the first sample, so that the rise from
    /// zero to the noise level is not taken for a signal.
    fn start(&mut self, x: f32) {
        let x = if x.is_finite() { x } else { 0.0 };
        self.started = true;
        self.y = x;
        self.sig = x;
        self.noise = x;
    }

    /// The key state of the sample `x`: the smoother, then the fixed threshold or the
    /// threshold of the last update (every `stride` samples) with its hysteresis.
    // `always`: part of the per-sample loop of `run`, the whole of which is the block.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn detect<const ADAPTIVE: bool>(&mut self, x: f32) -> bool {
        // A sample that is not finite counts as 0, so that one bad value does not stay in the
        // smoother.
        let x = if x.is_finite() { x } else { 0.0 };
        let y = self.y + self.smooth * (x - self.y);
        self.y = y;
        if !ADAPTIVE {
            self.y = flush(y);
            let t = self.config.threshold as f32;
            let h = HYSTERESIS * t;
            return if self.raw { y >= t - h } else { y > t + h };
        }
        self.phase -= 1;
        if self.phase == 0 {
            self.phase = self.stride;
            self.update(y);
        }
        y > if self.raw { self.t_off } else { self.t_on }
    }

    /// Gives one sample of key state to the decoder; true when it finished a word, which is
    /// then in `slot`.
    // `always`: part of the per-sample loop of `run`, the whole of which is the block.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn feed(&mut self, on: bool, slot: &mut Packet) -> bool {
        let index = self.fed;
        self.fed = self.fed.wrapping_add(1);
        let Some(Emit { byte, start }) = self.decoder.push(on, index) else {
            return false;
        };
        if byte == b' ' {
            return self.finish_word(slot);
        }
        if self.wlen == 0 {
            self.wstart = start;
        }
        if let Some(cell) = self.word.as_mut().get_mut(self.wlen) {
            *cell = byte;
            self.wlen += 1;
        }
        self.wlen == MAX_PACKET_BYTES && self.finish_word(slot)
    }

    /// Turns the word in progress into the packet `slot` (false for an empty word).
    fn finish_word(&mut self, slot: &mut Packet) -> bool {
        if self.wlen == 0 {
            return false;
        }
        let data = self.word.as_ref().get(..self.wlen).unwrap_or(&[]);
        self.wlen = 0;
        // The word has at most 256 bytes, so `new` cannot fail.
        match Packet::new(self.wstart, PacketFlags::NONE, data) {
            Ok(p) => {
                *slot = p;
                true
            }
            Err(_) => false,
        }
    }

    /// Takes the next input sample; true when the sample finishes a word, which is then in
    /// `slot`.
    // `always`: part of the per-sample loop of `run`, the whole of which is the block.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn step<const ADAPTIVE: bool>(&mut self, x: f32, slot: &mut Packet) -> bool {
        self.raw = self.detect::<ADAPTIVE>(x);
        if self.raw == self.committed && self.pending == 0 {
            let on = self.committed;
            return self.feed(on, slot);
        }
        let mut ready = false;
        if self.raw == self.committed {
            // A change that did not last is merged into the run it interrupted.
            let on = self.committed;
            for _ in 0..self.pending {
                ready |= self.feed(on, slot);
            }
            self.pending = 0;
            ready |= self.feed(on, slot);
        } else {
            self.pending = self.pending.saturating_add(1);
            if self.pending >= self.glitch {
                self.committed = self.raw;
                let on = self.committed;
                for _ in 0..self.pending {
                    ready |= self.feed(on, slot);
                }
                self.pending = 0;
            }
        }
        ready
    }

    /// The per-sample loop; `ADAPTIVE` selects the threshold at compile time.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn run<const ADAPTIVE: bool>(&mut self, input: &[f32], output: &mut [Packet]) -> Progress {
        let mut slots = output.iter_mut();
        let Some(mut slot) = slots.next() else {
            return Progress::default();
        };
        let mut consumed = input.len();
        let mut produced = 0;
        for (i, &x) in input.iter().enumerate() {
            if self.step::<ADAPTIVE>(x, slot) {
                produced += 1;
                let Some(next) = slots.next() else {
                    consumed = i + 1;
                    break;
                };
                slot = next;
            }
        }
        self.count = self.count.wrapping_add(consumed as u64);
        Progress { consumed, produced }
    }
}

impl<S: Storage> Block for MorseDecodeBlock<S> {
    type In = f32;
    type Out = Packets;

    fn description(&self) -> &'static BlockDescription {
        &DESCRIPTION
    }

    fn process(&mut self, input: &[f32], output: &mut [Packet]) -> Result<Progress> {
        if !self.started
            && let Some(&x) = input.first()
        {
            self.start(x);
        }
        Ok(if self.config.threshold > 0.0 {
            self.run::<false>(input, output)
        } else {
            self.run::<true>(input, output)
        })
    }

    fn timing(&self) -> BlockTiming {
        BlockTiming {
            ratio: self.max_per_input,
            kind: RatioKind::Packets {
                max_per_input: self.max_per_input,
            },
            delay: Delay::ZERO,
        }
    }

    fn reset(&mut self) {
        self.decoder.reset();
        self.y = 0.0;
        self.started = false;
        self.sig = 0.0;
        self.noise = 0.0;
        self.mu = 0.0;
        self.var = 0.0;
        self.n_blk = 0;
        self.gate = f32::INFINITY;
        self.t_on = f32::INFINITY;
        self.t_off = f32::INFINITY;
        self.phase = self.stride;
        self.quiet = u32::MAX / 2;
        self.blk_n = 0;
        self.blk_sum = 0.0;
        self.blk_sq = 0.0;
        self.blk_quiet = true;
        self.pend_n = 0;
        self.raw = false;
        self.committed = false;
        self.pending = 0;
        self.fed = 0;
        self.wlen = 0;
        self.wstart = 0;
        self.count = 0;
    }

    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        match DESCRIPTION.param(name) {
            Some(_) => Err(Error::ReadOnlyParameter),
            None => unknown(),
        }
    }

    fn param(&self, name: &str) -> Result<ParamValue> {
        self.config.get(name)
    }

    fn min_input(&self) -> usize {
        1
    }
}
