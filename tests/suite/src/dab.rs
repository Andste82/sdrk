//! The OFDM blocks configured for DAB transmission mode I at 2.048 MS/s, from the numbers of
//! `sdrk_proto::dab` (the configurations that the tests of the blocks share), and
//! [`FrameSource`], the transmitter of random frames for the tests of the synchronisation (feature
//! `std`).

use std::vec;
use std::vec::Vec;

use sdrk_blocks::{Block, OfdmModBlock};
use sdrk_kernels::{C32, Rate};
use sdrk_proto::dab::{MODE_I, SAMPLE_RATE_HZ};
use sdrk_testkit::Pcg32;

use crate::VecStorage;

#[path = "../../../crates/sdrk-blocks/tests/common/dab.rs"]
mod configs;

pub use configs::*;

/// The symbols of a frame that carry bits: all but the phase reference symbol (EN 300 401 clause
/// 14.2).
pub const DATA_SYMBOLS: usize = MODE_I.symbols_per_frame - 1;
/// The bits of a frame: two per carrier and data symbol (clause 14.5).
pub const FRAME_BITS: usize = DATA_SYMBOLS * 2 * MODE_I.carriers;
/// The PCG32 stream of the bits of [`FrameSource`].
const BITS_STREAM: u64 = 0x0064_6162;

/// The sample rate of mode I, `1 / T` (clause 14.2).
///
/// # Panics
/// Never: the rate is positive.
///
/// ```
/// assert_eq!(sdrk_suite::dab::rate().as_f64(), 2_048_000.0);
/// ```
#[allow(clippy::expect_used, reason = "the rate of mode I is positive")]
pub fn rate() -> Rate {
    Rate::hz(u64::from(SAMPLE_RATE_HZ)).expect("a positive rate")
}

/// One frame of [`FrameSource`].
#[derive(Debug, Clone, PartialEq)]
pub struct SourceFrame {
    /// The number of the frame, from 0.
    pub counter: u32,
    /// The bits of the frame, [`FRAME_BITS`] of them, in the order of the input of `ofdm_mod`.
    pub bits: Vec<bool>,
    /// The samples of the frame, the null symbol first.
    pub samples: Vec<C32>,
}

/// Random bits through `ofdm_mod` ([`ofdm_mod`]) in DAB transmission mode I, frame by frame, with
/// a frame counter. The bits come from a [`Pcg32`] with the seed, the top bit of one `next_u32`
/// per bit.
///
/// ```
/// use sdrk_proto::dab::MODE_I;
/// use sdrk_suite::dab::{FRAME_BITS, FrameSource};
/// let mut source = FrameSource::new(942);
/// let frame = source.next_frame();
/// assert_eq!(frame.counter, 0);
/// assert_eq!((frame.bits.len(), frame.samples.len()), (FRAME_BITS, MODE_I.frame_len()));
/// // The null symbol is silence.
/// assert!(frame.samples[..MODE_I.null_len].iter().all(|v| v.norm_sqr() == 0.0));
/// assert_eq!(source.next_frame().counter, 1);
/// ```
#[derive(Debug)]
pub struct FrameSource {
    modulator: OfdmModBlock<VecStorage>,
    rng: Pcg32,
    counter: u32,
}

impl FrameSource {
    /// A source whose bits come from the seed.
    ///
    /// # Panics
    /// Never: the configuration of mode I is valid.
    #[allow(clippy::expect_used, reason = "the configuration of mode I is valid")]
    pub fn new(seed: u64) -> Self {
        Self {
            modulator: OfdmModBlock::new(&ofdm_mod(), rate(), &mut VecStorage)
                .expect("the transmitter of mode I"),
            rng: Pcg32::new(seed, BITS_STREAM),
            counter: 0,
        }
    }

    /// The next frame.
    ///
    /// # Panics
    /// Never: the transmitter turns the bits of a frame into its samples.
    #[allow(clippy::expect_used, reason = "the bits of a frame make one frame")]
    pub fn next_frame(&mut self) -> SourceFrame {
        let bits: Vec<bool> = (0..FRAME_BITS)
            .map(|_| self.rng.next_u32() >> 31 == 1)
            .collect();
        let soft: Vec<f32> = bits.iter().map(|&b| if b { 1.0 } else { -1.0 }).collect();
        let mut samples = vec![C32::default(); MODE_I.frame_len()];
        let mut done = 0;
        let mut used = 0;
        while done < samples.len() {
            let p = self
                .modulator
                .process(&soft[used..], &mut samples[done..])
                .expect("the transmitter of mode I");
            assert!(p.produced > 0, "the transmitter writes the frame");
            used += p.consumed;
            done += p.produced;
        }
        let counter = self.counter;
        self.counter = self.counter.wrapping_add(1);
        SourceFrame {
            counter,
            bits,
            samples,
        }
    }
}
