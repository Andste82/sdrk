//! DAB (ETSI EN 300 401 V2.1.1), each number with its clause: the OFDM numbers of transmission
//! mode I and its phase reference symbol, and the choices of DAB among the generic codes: its convolutional mother code, the
//! puncturing vectors and protection profiles of the FIC and the sub-channels, the time
//! interleaving and the energy dispersal. The OFDM lengths are in samples of the elementary
//! period `T = 1 / 2 048 000 s` (clause 14.2).
//!
//! The mother code is given by its constraint length and generators in the convention of
//! `sdrk_core::kernels::conv::ConvCode` (bit `j` of a generator is the coefficient of `D^j`),
//! for `ConvCode::new(MOTHER_CODE_K, &MOTHER_CODE_GENERATORS, 0)`; this crate does not depend
//! on `sdrk-core`. The profiles are [`PatternPuncture`]s over its 4 outputs: one block is one
//! logical frame of a sub-channel (24 ms) or one FIC block, the tail of 6 bits included.
//!
//! ```
//! use sdrk_proto::dab::{self, EepProfile, MODE_I, SAMPLE_RATE_HZ};
//!
//! assert_eq!(MODE_I.symbol_len(), 2552);
//! // One transmission frame lasts 96 ms.
//! assert_eq!(MODE_I.frame_len() * 1000 / SAMPLE_RATE_HZ as usize, 96);
//!
//! assert_eq!((dab::MOTHER_CODE_K, dab::MOTHER_CODE_GENERATORS.len()), (7, 4));
//! // EEP 3-A at 96 kbit/s: 72 capacity units of 64 bits.
//! let p = dab::eep(EepProfile::A3, 72)?;
//! assert_eq!((p.mother_len(), p.coded_len()), (4 * (96 * 24 + 6), 72 * 64));
//! assert_eq!(dab::fic()?.coded_len(), 2304);
//! # Ok::<(), sdrk_proto::Error>(())
//! ```

use crate::error::{Error, Result};
use crate::fec::{DelayLines, PatternPuncture, PatternSegment};
use crate::lfsr::Lfsr;

mod fig;

pub use fig::{
    CIF_BITS, CIF_COUNT_HIGH, CIF_COUNT_LOW, CIFS_PER_FRAME, EBU_LATIN, FIB, FIB_BYTES, FIB_CRC,
    FIB_DATA_BYTES, FIBS_PER_FIC_BLOCK, FIC_FIELD, FRAME_BITS, FrameField, cif_field,
    programme_type, subchannel_field,
};

/// The sample rate at which the lengths are whole numbers, `1 / T` (clause 14.2).
pub const SAMPLE_RATE_HZ: u32 = 2_048_000;

/// The numbers of a transmission mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mode {
    /// Length `T_U` of the useful part of a symbol, the size of the FFT (clause 14.2, table 22).
    pub fft_size: usize,
    /// Length `Delta` of the guard interval in front of the useful part, a cyclic prefix
    /// (clause 14.2, table 22).
    pub guard_len: usize,
    /// Length `T_NULL` of the null symbol that starts a transmission frame (clause 14.2,
    /// table 22).
    pub null_len: usize,
    /// The number `L` of OFDM symbols of a transmission frame after the null symbol; the first of
    /// them is the phase reference symbol (clause 14.2, table 22).
    pub symbols_per_frame: usize,
    /// The number `K` of transmitted carriers, `-K/2` to `K/2` without 0 (clause 14.2, table 22).
    pub carriers: usize,
    /// The frequency interleaving (clause 14.6.1).
    pub interleaving: Interleaving,
}

impl Mode {
    /// Length `T_S` of an OFDM symbol, guard interval and useful part.
    pub const fn symbol_len(&self) -> usize {
        self.guard_len + self.fft_size
    }

    /// Length `T_F` of a transmission frame, null symbol and OFDM symbols.
    pub const fn frame_len(&self) -> usize {
        self.null_len + self.symbols_per_frame * self.symbol_len()
    }
}

/// The recursion of the frequency interleaving (clause 14.6.1): `P(0) = 0`,
/// `P(i) = (a P(i - 1) + c) mod modulus`. The values from `keep_min` to `keep_max` except `skip`,
/// in the order of `i`, give the carriers `F(n) = P - modulus / 2` of the QPSK symbols
/// `n = 0 .. K - 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interleaving {
    /// The factor.
    pub a: u32,
    /// The increment.
    pub c: u32,
    /// The modulus, equal to the FFT size.
    pub modulus: u32,
    /// The smallest value that is kept.
    pub keep_min: u32,
    /// The largest value that is kept.
    pub keep_max: u32,
    /// The value in the kept range that is left out, the centre carrier.
    pub skip: u32,
}

/// Transmission mode I.
pub const MODE_I: Mode = Mode {
    fft_size: 2048,
    guard_len: 504,
    null_len: 2656,
    symbols_per_frame: 76,
    carriers: 1536,
    interleaving: Interleaving {
        a: 13,
        c: 511,
        modulus: 2048,
        keep_min: 256,
        keep_max: 1792,
        skip: 1024,
    },
};

/// The number of carriers of a range of table 23 (clause 14.3.2).
const PRS_RANGE: usize = 32;

/// The phase reference symbol of a transmission mode (clause 14.3.2), the first OFDM symbol after
/// the null symbol and the reference of the differential modulation: the carrier `k` has the value
/// `exp(j phi_k)` with `phi_k = pi / 2 (h_(i, k - k') + n)`, and the centre and the carriers beyond
/// `-K/2` to `K/2` are 0. Every value is one of `1`, `j`, `-1`, `-j` and exact in `f32`.
///
/// The values are pairs `[re, im]`: this crate has no complex type. The constant is [`PRS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseReference {
    /// `(i, n)` of the ranges of 32 carriers, from the lowest carrier up, the centre left out.
    ranges: [(u8, u8); MODE_I.carriers / PRS_RANGE],
    /// `h_(i, j)` for `j` 0 to 15; the values for `j` 16 to 31 repeat them.
    h: [[u8; 16]; 4],
}

impl PhaseReference {
    /// The phase of the carrier `carrier` in quarter turns, 0 to 3, or `None` where nothing is
    /// sent: carrier 0 and the carriers beyond `-K/2` to `K/2`.
    ///
    /// ```
    /// use sdrk_proto::dab::PRS;
    /// // k = 1 is the first carrier of its range: i = 0, n = 3, h_(0, 0) = 0.
    /// assert_eq!(PRS.quarter_turns(1), Some(3));
    /// assert_eq!((PRS.quarter_turns(0), PRS.quarter_turns(769)), (None, None));
    /// ```
    pub const fn quarter_turns(&self, carrier: i32) -> Option<u8> {
        let half = MODE_I.carriers as i32 / 2;
        if carrier == 0 || carrier < -half || carrier > half {
            return None;
        }
        // The place among the carriers without the centre.
        let place = (if carrier < 0 {
            carrier + half
        } else {
            carrier + half - 1
        }) as usize;
        // `place < K`, the ranges name rows 0 to 3, and the row is read modulo its length.
        #[allow(clippy::indexing_slicing)]
        let phase = {
            let (i, n) = self.ranges[place / PRS_RANGE];
            self.h[i as usize][place % 16] + n
        };
        Some(phase % 4)
    }

    /// The value `[re, im]` of the carrier `carrier`, `[0.0, 0.0]` where nothing is sent.
    ///
    /// ```
    /// use sdrk_proto::dab::PRS;
    /// assert_eq!(PRS.value(-768), [0.0, 1.0]);
    /// assert_eq!(PRS.value(0), [0.0, 0.0]);
    /// ```
    pub const fn value(&self, carrier: i32) -> [f32; 2] {
        match self.quarter_turns(carrier) {
            Some(0) => [1.0, 0.0],
            Some(1) => [0.0, 1.0],
            Some(2) => [-1.0, 0.0],
            Some(_) => [0.0, -1.0],
            None => [0.0, 0.0],
        }
    }

    /// The value `[re, im]` of the lane `lane` of a lane step with one lane per point of the FFT,
    /// where the lane `k mod N` holds the carrier `k` (`N` the FFT size, the order of an FFT
    /// without a shift of its spectrum); `[0.0, 0.0]` from `N` on. The `N` values are the step
    /// with which a differential modulator starts a frame.
    ///
    /// ```
    /// use sdrk_proto::dab::{MODE_I, PRS};
    ///
    /// const N: usize = MODE_I.fft_size;
    /// static START: [[f32; 2]; N] = {
    ///     let mut step = [[0.0; 2]; N];
    ///     let mut lane = 0;
    ///     while lane < N {
    ///         step[lane] = PRS.lane(lane);
    ///         lane += 1;
    ///     }
    ///     step
    /// };
    /// assert_eq!((START[1], START[N - 768]), (PRS.value(1), PRS.value(-768)));
    /// assert_eq!(START.iter().filter(|v| **v != [0.0, 0.0]).count(), MODE_I.carriers);
    /// ```
    pub const fn lane(&self, lane: usize) -> [f32; 2] {
        let n = MODE_I.fft_size;
        if lane >= n {
            [0.0, 0.0]
        } else if lane < n / 2 {
            self.value(lane as i32)
        } else {
            self.value(lane as i32 - n as i32)
        }
    }
}

/// The phase reference symbol of transmission mode I (clause 14.3.2, tables 23 and 24).
///
/// ```
/// use sdrk_proto::dab::{MODE_I, PRS};
/// let half = MODE_I.carriers as i32 / 2;
/// let sent = (-half..=half).filter(|k| PRS.quarter_turns(*k).is_some());
/// assert_eq!(sent.count(), MODE_I.carriers);
/// ```
pub const PRS: PhaseReference = PhaseReference {
    ranges: [
        // k' = -768, -736, ... -32.
        (0, 1),
        (1, 2),
        (2, 0),
        (3, 1),
        (0, 3),
        (1, 2),
        (2, 2),
        (3, 3),
        (0, 2),
        (1, 1),
        (2, 2),
        (3, 3),
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 3),
        (0, 2),
        (1, 2),
        (2, 2),
        (3, 1),
        (0, 1),
        (1, 3),
        (2, 1),
        (3, 2),
        // k' = 1, 33, ... 737.
        (0, 3),
        (3, 1),
        (2, 1),
        (1, 1),
        (0, 2),
        (3, 2),
        (2, 1),
        (1, 0),
        (0, 2),
        (3, 2),
        (2, 3),
        (1, 3),
        (0, 0),
        (3, 2),
        (2, 1),
        (1, 3),
        (0, 3),
        (3, 3),
        (2, 3),
        (1, 0),
        (0, 3),
        (3, 0),
        (2, 1),
        (1, 1),
    ],
    h: [
        [0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 2, 2, 1, 1],
        [0, 3, 2, 3, 0, 1, 3, 0, 2, 1, 2, 3, 2, 3, 3, 0],
        [0, 0, 0, 2, 0, 2, 1, 3, 2, 2, 0, 2, 2, 0, 1, 3],
        [0, 1, 2, 1, 0, 3, 3, 2, 2, 3, 2, 1, 2, 1, 3, 2],
    ],
};

/// The constraint length of the mother code of rate 1/4 (EN 300 401, clause 11.1).
pub const MOTHER_CODE_K: u32 = 7;

/// The generators of the mother code of rate 1/4 (EN 300 401, clause 11.1), bit `j` the
/// coefficient of `D^j`: 133, 171, 145 and 133 octal written with the current input bit as
/// the most significant tap, that is `1 + D^2 + D^3 + D^5 + D^6`, `1 + D + D^2 + D^3 + D^6`,
/// `1 + D + D^4 + D^6` and `1 + D^2 + D^3 + D^5 + D^6`.
pub const MOTHER_CODE_GENERATORS: [u16; 4] = [0b110_1101, 0b100_1111, 0b101_0011, 0b110_1101];

/// The outputs of the mother code per input bit.
pub const OUTPUTS: usize = 4;

/// The tail bits of the mother code (EN 300 401, clause 11.1.1).
pub const TAIL_BITS: usize = 6;

/// The puncturing vectors `PI_1 … PI_24` of 32 bits (EN 300 401, clause 11.1.2, table 29),
/// `PI[i − 1]` for `PI_i`, the first bit the most significant: `PI_i` sends `8 + i` of 32
/// mother bits.
pub const PI: [u32; 24] = [
    0b1100_1000_1000_1000_1000_1000_1000_1000,
    0b1100_1000_1000_1000_1100_1000_1000_1000,
    0b1100_1000_1100_1000_1100_1000_1000_1000,
    0b1100_1000_1100_1000_1100_1000_1100_1000,
    0b1100_1100_1100_1000_1100_1000_1100_1000,
    0b1100_1100_1100_1000_1100_1100_1100_1000,
    0b1100_1100_1100_1100_1100_1100_1100_1000,
    0b1100_1100_1100_1100_1100_1100_1100_1100,
    0b1110_1100_1100_1100_1100_1100_1100_1100,
    0b1110_1100_1100_1100_1110_1100_1100_1100,
    0b1110_1100_1110_1100_1110_1100_1100_1100,
    0b1110_1100_1110_1100_1110_1100_1110_1100,
    0b1110_1110_1110_1100_1110_1100_1110_1100,
    0b1110_1110_1110_1100_1110_1110_1110_1100,
    0b1110_1110_1110_1110_1110_1110_1110_1100,
    0b1110_1110_1110_1110_1110_1110_1110_1110,
    0b1111_1110_1110_1110_1110_1110_1110_1110,
    0b1111_1110_1110_1110_1111_1110_1110_1110,
    0b1111_1110_1111_1110_1111_1110_1110_1110,
    0b1111_1110_1111_1110_1111_1110_1111_1110,
    0b1111_1111_1111_1110_1111_1110_1111_1110,
    0b1111_1111_1111_1110_1111_1111_1111_1110,
    0b1111_1111_1111_1111_1111_1111_1111_1110,
    0b1111_1111_1111_1111_1111_1111_1111_1111,
];

/// The puncturing vector `PI_X` of the 24 mother bits of the tail (EN 300 401, clause 11.1.2):
/// 12 of 24 bits sent.
pub const PI_X: u32 = 0b1100_1100_1100_1100_1100_1100;

/// The length of [`PI_X`] in mother bits.
pub const PI_X_BITS: u32 = 24;

/// A block of the profiles: 4 applications of a vector of 32 bits, 128 mother bits.
const BLOCK_VECTORS: u32 = 4;

/// The segment of `blocks` blocks of 128 mother bits punctured by `PI_i`, or an error when `i` is
/// not 1 to 24.
fn vector_blocks(i: u32, blocks: u32) -> Result<PatternSegment> {
    let v = i
        .checked_sub(1)
        .and_then(|k| PI.get(k as usize))
        .copied()
        .ok_or(Error::InvalidArgument("dab: puncturing vector 1 to 24"))?;
    PatternSegment::new(v, 32, blocks.saturating_mul(BLOCK_VECTORS))
}

/// The tail segment of [`PI_X`].
fn tail() -> Result<PatternSegment> {
    PatternSegment::new(PI_X, PI_X_BITS, 1)
}

/// The vector `PI_i` (1 to 24) as a segment of one application.
///
/// # Errors
/// [`Error::InvalidArgument`] when `i` is not 1 to 24.
///
/// ```
/// use sdrk_proto::dab;
/// assert_eq!(dab::pi(16)?.ones(), 24);
/// assert!(dab::pi(25).is_err());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn pi(i: u32) -> Result<PatternSegment> {
    let v = i
        .checked_sub(1)
        .and_then(|k| PI.get(k as usize))
        .copied()
        .ok_or(Error::InvalidArgument("dab: puncturing vector 1 to 24"))?;
    PatternSegment::new(v, 32, 1)
}

/// The profile of `[(L_1, PI_1), …]` blocks of 128 mother bits, the tail and `pad` padding
/// bits; blocks with `L = 0` are left out.
fn profile(parts: &[(u32, u32)], pad: usize) -> Result<PatternPuncture> {
    let mut segs = [tail()?; 5];
    let mut n = 0usize;
    for &(l, i) in parts {
        if l == 0 {
            continue;
        }
        if let Some(s) = segs.get_mut(n) {
            *s = vector_blocks(i, l)?;
            n += 1;
        }
    }
    if let Some(s) = segs.get_mut(n) {
        *s = tail()?;
        n += 1;
    }
    PatternPuncture::new(OUTPUTS, segs.get(..n).unwrap_or(&[]), pad)
}

/// The profile of an FIC block in transmission mode I (EN 300 401, clause 11.2): 21 blocks of
/// 128 mother bits with `PI_16`, 3 with `PI_15` and the tail with `PI_X`, 3096 mother bits to
/// 2304.
///
/// # Errors
/// None: the profile is valid (the `Result` of the construction is passed on).
///
/// ```
/// use sdrk_proto::dab;
/// let p = dab::fic()?;
/// assert_eq!((p.mother_len(), p.coded_len()), (3096, 2304));
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn fic() -> Result<PatternPuncture> {
    profile(&[(21, 16), (3, 15)], 0)
}

/// The protection profiles of equal error protection (EN 300 401, clause 11.3.2, tables 9 and
/// 10): set A at `8n` kbit/s and set B at `32n` kbit/s, levels 1 to 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EepProfile {
    /// 1-A: `12n` capacity units.
    A1,
    /// 2-A: `8n` capacity units.
    A2,
    /// 3-A: `6n` capacity units.
    A3,
    /// 4-A: `4n` capacity units.
    A4,
    /// 1-B: `27n` capacity units.
    B1,
    /// 2-B: `21n` capacity units.
    B2,
    /// 3-B: `18n` capacity units.
    B3,
    /// 4-B: `15n` capacity units.
    B4,
}

impl EepProfile {
    /// Every profile, 1-A to 4-A, then 1-B to 4-B.
    pub const ALL: [Self; 8] = [
        Self::A1,
        Self::A2,
        Self::A3,
        Self::A4,
        Self::B1,
        Self::B2,
        Self::B3,
        Self::B4,
    ];

    /// The capacity units per `n` (the sub-channel size is a multiple of it).
    pub const fn units_per_n(self) -> u32 {
        match self {
            Self::A1 => 12,
            Self::A2 => 8,
            Self::A3 => 6,
            Self::A4 => 4,
            Self::B1 => 27,
            Self::B2 => 21,
            Self::B3 => 18,
            Self::B4 => 15,
        }
    }

    /// The bit rate per `n` in kbit/s: 8 for set A, 32 for set B.
    pub const fn kbps_per_n(self) -> u32 {
        match self {
            Self::A1 | Self::A2 | Self::A3 | Self::A4 => 8,
            _ => 32,
        }
    }
}

/// The largest sub-channel, in capacity units of 64 bits (EN 300 401, clause 6.2.1).
pub const CAPACITY_UNITS_MAX: u32 = 864;

/// The bits of one capacity unit (EN 300 401, clause 6.2.1).
pub const CAPACITY_UNIT_BITS: usize = 64;

/// The profile of equal error protection `profile` for a sub-channel of `size` capacity units
/// (EN 300 401, clause 11.3.2): with `n = size / units_per_n`, set A 1-A `L1 = 6n − 3` with
/// `PI_24`, `L2 = 3` with `PI_23`; 2-A `L1 = 2n − 3` with `PI_14`, `L2 = 4n + 3` with `PI_13`
/// (`n = 1`: 5 with `PI_13`, 1 with `PI_12`); 3-A `6n − 3` with `PI_8`, 3 with `PI_7`; 4-A
/// `4n − 3` with `PI_3`, `2n + 3` with `PI_2`; set B `L1 = 24n − 3`, `L2 = 3` with `PI_10`,
/// `PI_9` (1-B), `PI_6`, `PI_5` (2-B), `PI_4`, `PI_3` (3-B), `PI_2`, `PI_1` (4-B); then the tail.
///
/// # Errors
/// [`Error::InvalidArgument`] when `size` is 0, above 864 or no multiple of the units per `n`.
///
/// ```
/// use sdrk_proto::dab::{self, EepProfile};
/// let p = dab::eep(EepProfile::B4, 15)?; // 32 kbit/s
/// assert_eq!(p.coded_len(), 15 * 64);
/// assert!(dab::eep(EepProfile::A1, 18).is_err());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn eep(profile_of: EepProfile, size: u32) -> Result<PatternPuncture> {
    let per = profile_of.units_per_n();
    if size == 0 || size > CAPACITY_UNITS_MAX || !size.is_multiple_of(per) {
        return Err(Error::InvalidArgument(
            "dab: sub-channel size no multiple of the capacity units of the profile",
        ));
    }
    let n = size / per;
    let parts: [(u32, u32); 2] = match profile_of {
        EepProfile::A1 => [(6 * n - 3, 24), (3, 23)],
        EepProfile::A2 if n == 1 => [(5, 13), (1, 12)],
        EepProfile::A2 => [(2 * n - 3, 14), (4 * n + 3, 13)],
        EepProfile::A3 => [(6 * n - 3, 8), (3, 7)],
        EepProfile::A4 => [(4 * n - 3, 3), (2 * n + 3, 2)],
        EepProfile::B1 => [(24 * n - 3, 10), (3, 9)],
        EepProfile::B2 => [(24 * n - 3, 6), (3, 5)],
        EepProfile::B3 => [(24 * n - 3, 4), (3, 3)],
        EepProfile::B4 => [(24 * n - 3, 2), (3, 1)],
    };
    profile(&parts, 0)
}

/// One entry of the table of unequal error protection (EN 300 401, clause 11.3.1, table 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UepEntry {
    /// The sub-channel size in capacity units.
    pub size: u16,
    /// The protection level, 1 (strongest) to 5.
    pub level: u8,
    /// The bit rate in kbit/s.
    pub kbps: u16,
    /// The numbers of blocks of 128 mother bits `L1 … L4`.
    pub blocks: [u8; 4],
    /// The puncturing vectors `PI1 … PI4` (`0` where `L` is 0).
    pub vectors: [u8; 4],
    /// The padding bits.
    pub pad: u8,
}

const fn entry(
    size: u16,
    level: u8,
    kbps: u16,
    blocks: [u8; 4],
    vectors: [u8; 4],
    pad: u8,
) -> UepEntry {
    UepEntry {
        size,
        level,
        kbps,
        blocks,
        vectors,
        pad,
    }
}

/// The 64 entries of unequal error protection (EN 300 401, clause 11.3.1, table 8), by the
/// table index of the short form of FIG 0/1.
pub const UEP: [UepEntry; 64] = [
    entry(16, 5, 32, [3, 4, 17, 0], [5, 3, 2, 0], 0),
    entry(21, 4, 32, [3, 3, 18, 0], [11, 6, 5, 0], 0),
    entry(24, 3, 32, [3, 4, 14, 3], [15, 9, 6, 8], 0),
    entry(29, 2, 32, [3, 4, 14, 3], [22, 13, 8, 13], 0),
    entry(35, 1, 32, [3, 5, 13, 3], [24, 17, 12, 17], 4),
    entry(24, 5, 48, [4, 3, 26, 3], [5, 4, 2, 3], 0),
    entry(29, 4, 48, [3, 4, 26, 3], [9, 6, 4, 6], 0),
    entry(35, 3, 48, [3, 4, 26, 3], [15, 10, 6, 9], 4),
    entry(42, 2, 48, [3, 4, 26, 3], [24, 14, 8, 15], 0),
    entry(52, 1, 48, [3, 5, 25, 3], [24, 18, 13, 18], 0),
    entry(29, 5, 56, [6, 10, 23, 3], [5, 4, 2, 3], 0),
    entry(35, 4, 56, [6, 10, 23, 3], [9, 6, 4, 5], 0),
    entry(42, 3, 56, [6, 12, 21, 3], [16, 7, 6, 9], 0),
    entry(52, 2, 56, [6, 10, 23, 3], [23, 13, 8, 13], 8),
    entry(32, 5, 64, [6, 9, 31, 2], [5, 3, 2, 3], 0),
    entry(42, 4, 64, [6, 9, 33, 0], [11, 6, 5, 0], 0),
    entry(48, 3, 64, [6, 12, 27, 3], [16, 8, 6, 9], 0),
    entry(58, 2, 64, [6, 10, 29, 3], [23, 13, 8, 13], 8),
    entry(70, 1, 64, [6, 11, 28, 3], [24, 18, 12, 18], 4),
    entry(40, 5, 80, [6, 10, 41, 3], [6, 3, 2, 3], 0),
    entry(52, 4, 80, [6, 10, 41, 3], [11, 6, 5, 6], 0),
    entry(58, 3, 80, [6, 11, 40, 3], [16, 8, 6, 7], 0),
    entry(70, 2, 80, [6, 10, 41, 3], [23, 13, 8, 13], 8),
    entry(84, 1, 80, [6, 10, 41, 3], [24, 17, 12, 18], 4),
    entry(48, 5, 96, [7, 9, 53, 3], [5, 4, 2, 4], 0),
    entry(58, 4, 96, [7, 10, 52, 3], [9, 6, 4, 6], 0),
    entry(70, 3, 96, [6, 12, 51, 3], [16, 9, 6, 10], 4),
    entry(84, 2, 96, [6, 10, 53, 3], [22, 12, 9, 12], 0),
    entry(104, 1, 96, [6, 13, 50, 3], [24, 18, 13, 19], 0),
    entry(58, 5, 112, [14, 17, 50, 3], [5, 4, 2, 5], 0),
    entry(70, 4, 112, [11, 21, 49, 3], [9, 6, 4, 8], 0),
    entry(84, 3, 112, [11, 23, 47, 3], [16, 8, 6, 9], 0),
    entry(104, 2, 112, [11, 21, 49, 3], [23, 12, 9, 14], 4),
    entry(64, 5, 128, [12, 19, 62, 3], [5, 3, 2, 4], 0),
    entry(84, 4, 128, [11, 21, 61, 3], [11, 6, 5, 7], 0),
    entry(96, 3, 128, [11, 22, 60, 3], [16, 9, 6, 10], 4),
    entry(116, 2, 128, [11, 21, 61, 3], [22, 12, 9, 14], 0),
    entry(140, 1, 128, [11, 20, 62, 3], [24, 17, 13, 19], 8),
    entry(80, 5, 160, [11, 19, 87, 3], [5, 4, 2, 4], 0),
    entry(104, 4, 160, [11, 23, 83, 3], [11, 6, 5, 9], 0),
    entry(116, 3, 160, [11, 24, 82, 3], [16, 8, 6, 11], 0),
    entry(140, 2, 160, [11, 21, 85, 3], [22, 11, 9, 13], 0),
    entry(168, 1, 160, [11, 22, 84, 3], [24, 18, 12, 19], 0),
    entry(96, 5, 192, [11, 20, 110, 3], [6, 4, 2, 5], 0),
    entry(116, 4, 192, [11, 22, 108, 3], [10, 6, 4, 9], 0),
    entry(140, 3, 192, [11, 24, 106, 3], [16, 10, 6, 11], 0),
    entry(168, 2, 192, [11, 20, 110, 3], [22, 13, 9, 13], 8),
    entry(208, 1, 192, [11, 21, 109, 3], [24, 20, 13, 24], 0),
    entry(116, 5, 224, [12, 22, 131, 3], [8, 6, 2, 6], 4),
    entry(140, 4, 224, [12, 26, 127, 3], [12, 8, 4, 11], 0),
    entry(168, 3, 224, [11, 20, 134, 3], [16, 10, 7, 9], 0),
    entry(208, 2, 224, [11, 22, 132, 3], [24, 16, 10, 15], 0),
    entry(232, 1, 224, [11, 24, 130, 3], [24, 20, 12, 20], 4),
    entry(128, 5, 256, [11, 24, 154, 3], [6, 5, 2, 5], 0),
    entry(168, 4, 256, [11, 24, 154, 3], [12, 9, 5, 10], 4),
    entry(192, 3, 256, [11, 27, 151, 3], [16, 10, 7, 10], 0),
    entry(232, 2, 256, [11, 22, 156, 3], [24, 14, 10, 13], 8),
    entry(280, 1, 256, [11, 26, 152, 3], [24, 19, 14, 18], 4),
    entry(160, 5, 320, [11, 26, 200, 3], [8, 5, 2, 6], 4),
    entry(208, 4, 320, [11, 25, 201, 3], [13, 9, 5, 10], 8),
    entry(280, 2, 320, [11, 26, 200, 3], [24, 17, 9, 17], 0),
    entry(192, 5, 384, [11, 27, 247, 3], [8, 6, 2, 7], 0),
    entry(280, 3, 384, [11, 24, 250, 3], [16, 9, 7, 10], 4),
    entry(416, 1, 384, [12, 28, 245, 3], [24, 20, 14, 23], 8),
];

/// The profile of unequal error protection of the table index `index` (0 to 63, EN 300 401,
/// clause 11.3.1): `L1 … L4` blocks of 128 mother bits with `PI1 … PI4`, the tail with `PI_X`
/// and the padding bits.
///
/// # Errors
/// [`Error::InvalidArgument`] when `index` is above 63.
///
/// ```
/// use sdrk_proto::dab;
/// let p = dab::uep(26)?; // 96 kbit/s, level 3, 70 capacity units
/// assert_eq!((p.mother_len(), p.coded_len()), (4 * (96 * 24 + 6), 70 * 64));
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn uep(index: usize) -> Result<PatternPuncture> {
    let e = UEP
        .get(index)
        .ok_or(Error::InvalidArgument("dab: UEP table index 0 to 63"))?;
    let mut parts = [(0u32, 0u32); 4];
    for ((p, &l), &v) in parts.iter_mut().zip(&e.blocks).zip(&e.vectors) {
        *p = (u32::from(l), u32::from(v));
    }
    profile(&parts, usize::from(e.pad))
}

/// The branches of the time interleaving (EN 300 401, clause 12).
pub const TIME_INTERLEAVING_BRANCHES: usize = 16;

/// The delays of the time interleaving in logical frames (EN 300 401, clause 12): bit `i` of a
/// logical frame is delayed by `D[i mod 16]`, the bit-reversed `i mod 16` (0, 8, 4, 12, …).
///
/// # Errors
/// None: the delays are valid (the `Result` of the construction is passed on).
///
/// ```
/// use sdrk_proto::dab;
/// assert_eq!(dab::time_interleaving()?.delays()[1], 8);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn time_interleaving() -> Result<DelayLines> {
    DelayLines::bit_reverse(TIME_INTERLEAVING_BRANCHES)
}

/// The `unit` of the time interleaving for a logical frame of `frame_bits` coded bits: one
/// logical frame is `frame_bits / 16` rows of 16 bits.
///
/// # Errors
/// [`Error::InvalidArgument`] when `frame_bits` is 0 or no multiple of 16.
///
/// ```
/// use sdrk_proto::dab;
/// assert_eq!(dab::time_interleaving_unit(55_296)?, 3456);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn time_interleaving_unit(frame_bits: usize) -> Result<usize> {
    if frame_bits == 0 || !frame_bits.is_multiple_of(TIME_INTERLEAVING_BRANCHES) {
        return Err(Error::InvalidArgument(
            "dab: a logical frame of a multiple of 16 bits",
        ));
    }
    Ok(frame_bits / TIME_INTERLEAVING_BRANCHES)
}

/// The register of the energy dispersal (EN 300 401, clause 10): the PRBS of `x^9 + x^5 + 1`
/// with every one of the 9 stages 1 at the start, restarted at every logical frame and every FIC
/// block. Its sequence begins `0000 0111 1011 1110`. The same polynomial as
/// [`crate::whiten::Pn9`], whose byte order differs.
///
/// # Errors
/// None: the register is valid (the `Result` of the construction is passed on).
///
/// ```
/// use sdrk_proto::dab;
/// let mut l = dab::energy_dispersal()?;
/// let first: Vec<u8> = (0..16).map(|_| l.next_bit()).collect();
/// assert_eq!(first, [0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0]);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn energy_dispersal() -> Result<Lfsr> {
    Lfsr::new(9, 1 << 9 | 1 << 5, 0x1FF)
}

#[cfg(test)]
mod tests {
    use super::MODE_I;

    #[test]
    fn the_numbers_of_mode_i_agree_with_each_other() {
        // Clause 14.2, table 22: T_S = 2552 T, T_F = 196 608 T.
        assert_eq!(MODE_I.symbol_len(), 2552);
        assert_eq!(MODE_I.frame_len(), 196_608);
        let i = MODE_I.interleaving;
        assert_eq!(i.modulus as usize, MODE_I.fft_size);
        assert_eq!((i.keep_max - i.keep_min) as usize, MODE_I.carriers);
        // The recursion keeps every carrier once; the first rows of table 25 with a carrier:
        // F(0) = -513, F(1) = -14, F(2) = 329.
        let mut p = 0u32;
        let mut seen = [false; 2048];
        let mut kept = 0usize;
        let mut first = [0i32; 3];
        for _ in 0..i.modulus {
            if (i.keep_min..=i.keep_max).contains(&p) && p != i.skip {
                if let Some(f) = first.get_mut(kept) {
                    *f = p as i32 - 1024;
                }
                if let Some(s) = seen.get_mut(p as usize) {
                    assert!(!*s);
                    *s = true;
                }
                kept += 1;
            }
            p = (i.a * p + i.c) % i.modulus;
        }
        assert_eq!(kept, MODE_I.carriers);
        assert_eq!(first, [-513, -14, 329]);
    }
}
