//! The choices of DVB-T (EN 300 744 V1.6.1) among the generic codes: the puncturing of its inner
//! code, its outer (Forney) interleaver and its energy dispersal.
//!
//! The inner code is the code of rate 1/2, `K = 7`, generators 171 (`X`) and 133 (`Y`) octal,
//! `sdrk_core::kernels::conv::ConvCode::K7_R2` (EN 300 744, clause 4.3.3); its outputs are
//! sent in the order `X1 Y1 X2 Y2 …`, so the puncturing patterns are bit strings over that
//! order.
//!
//! ```
//! use sdrk_proto::dvb::{self, CodeRate};
//! let p = dvb::puncture(CodeRate::R3_4)?;
//! assert_eq!((p.mother_len(), p.coded_len()), (6, 4)); // X1 Y1 Y2 X3
//! assert_eq!(dvb::outer_interleaving()?.max(), 11 * 17);
//! # Ok::<(), sdrk_proto::Error>(())
//! ```

use crate::error::Result;
use crate::fec::{DelayLines, PatternPuncture, PatternSegment};
use crate::lfsr::Lfsr;

/// The outputs of the inner code per input bit.
pub const OUTPUTS: usize = 2;

/// The code rates of the inner code (EN 300 744, clause 4.3.3, table 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CodeRate {
    /// 1/2: `X 1`, `Y 1`, sent `X1 Y1`.
    R1_2,
    /// 2/3: `X 10`, `Y 11`, sent `X1 Y1 Y2`.
    R2_3,
    /// 3/4: `X 101`, `Y 110`, sent `X1 Y1 Y2 X3`.
    R3_4,
    /// 5/6: `X 10101`, `Y 11010`, sent `X1 Y1 Y2 X3 Y4 X5`.
    R5_6,
    /// 7/8: `X 1000101`, `Y 1111010`, sent `X1 Y1 Y2 Y3 Y4 X5 Y6 X7`.
    R7_8,
}

impl CodeRate {
    /// Every rate, from 1/2 to 7/8.
    pub const ALL: [Self; 5] = [Self::R1_2, Self::R2_3, Self::R3_4, Self::R5_6, Self::R7_8];

    /// The pattern over `X1 Y1 X2 Y2 …` and its length in mother bits.
    pub const fn pattern(self) -> (u32, u32) {
        match self {
            Self::R1_2 => (0b11, 2),
            Self::R2_3 => (0b1101, 4),
            Self::R3_4 => (0b11_0110, 6),
            Self::R5_6 => (0b11_0110_0110, 10),
            Self::R7_8 => (0b11_0101_0110_0110, 14),
        }
    }

    /// The rate as `(input bits, coded bits)` of one period.
    pub const fn ratio(self) -> (u32, u32) {
        match self {
            Self::R1_2 => (1, 2),
            Self::R2_3 => (2, 3),
            Self::R3_4 => (3, 4),
            Self::R5_6 => (5, 6),
            Self::R7_8 => (7, 8),
        }
    }
}

/// The periodic puncturing of the inner code at `rate`: one segment, applied to the stream period
/// after period.
///
/// # Errors
/// None: the patterns are valid (the `Result` of the construction is passed on).
///
/// ```
/// use sdrk_proto::dvb::{self, CodeRate};
/// let p = dvb::puncture(CodeRate::R7_8)?;
/// assert_eq!((p.mother_len(), p.coded_len()), (14, 8));
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn puncture(rate: CodeRate) -> Result<PatternPuncture> {
    let (pattern, bits) = rate.pattern();
    PatternPuncture::new(OUTPUTS, &[PatternSegment::new(pattern, bits, 1)?], 0)
}

/// The branches of the outer interleaver (EN 300 744, clause 4.3.2): `I = 12`.
pub const OUTER_INTERLEAVING_BRANCHES: usize = 12;

/// The depth step of the outer interleaver (EN 300 744, clause 4.3.2): `M = 17` bytes.
pub const OUTER_INTERLEAVING_M: u32 = 17;

/// The delays of the outer interleaver in rows of 12 bytes (EN 300 744, clause 4.3.2): branch
/// `j` is a FIFO of `j · 17` bytes, `D[j] = 17 j`, with `unit` 1 and elements of one byte (or
/// `group` 8 soft bits); the sync byte of every packet goes through branch 0.
///
/// # Errors
/// None: the delays are valid (the `Result` of the construction is passed on).
///
/// ```
/// use sdrk_proto::dvb;
/// assert_eq!(dvb::outer_interleaving()?.delays()[1], 17);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn outer_interleaving() -> Result<DelayLines> {
    DelayLines::linear(OUTER_INTERLEAVING_BRANCHES, OUTER_INTERLEAVING_M)
}

/// The bytes of a transport stream packet, the sync byte included (EN 300 744, clause 4.3.1).
pub const PACKET_BYTES: usize = 188;

/// The packets of one period of the energy dispersal (EN 300 744, clause 4.3.1).
pub const ENERGY_DISPERSAL_PACKETS: usize = 8;

/// The register of the energy dispersal (EN 300 744, clause 4.3.1): the PRBS of
/// `1 + x^14 + x^15` with the initial sequence `100101010000000` in the stages 1 to 15, loaded at
/// the start of every 8 packets. The sync bytes are not scrambled, but the register runs over the
/// sync bytes of the packets 2 to 8 of the period; the first byte it scrambles is the one after
/// the first sync byte.
///
/// # Errors
/// None: the register is valid (the `Result` of the construction is passed on).
///
/// ```
/// use sdrk_proto::dvb;
/// let mut l = dvb::energy_dispersal()?;
/// let first: Vec<u8> = (0..16).map(|_| l.next_bit()).collect();
/// assert_eq!(first, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0]);
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn energy_dispersal() -> Result<Lfsr> {
    // Stage `i` holds `p(k − i)`: the stages 1, 4, 6 and 8 hold a 1.
    Lfsr::new(15, 1 << 15 | 1 << 14, 0b1010_1001)
}
