//! The choices of TETRA among the generic codes: its convolutional mother code and its CRC.
//!
//! The mother code is given by its constraint length and generators in the convention of
//! `sdrk_core::kernels::conv::ConvCode` (bit `j` of a generator is the coefficient of `D^j`),
//! for `ConvCode::new(MOTHER_CODE_K, &MOTHER_CODE_GENERATORS, 0)`; this crate does not depend
//! on `sdrk-core`.
//!
//! ```
//! use sdrk_proto::crc::{crc_bits, CrcSpec};
//! use sdrk_proto::tetra;
//!
//! assert_eq!(tetra::CRC, CrcSpec::CRC16_GENIBUS);
//! let bits: Vec<u8> = b"123456789".iter().flat_map(|&b| tetra::CRC.byte_bits(b)).collect();
//! assert_eq!(crc_bits(&tetra::CRC, &bits), 0xD64E);
//! assert_eq!((tetra::MOTHER_CODE_K, tetra::MOTHER_CODE_GENERATORS[0]), (5, 0b10011));
//! ```

use crate::crc::CrcSpec;

/// The constraint length of the mother code of rate 1/4 (EN 300 392-2 V3.8.1, clause
/// 8.2.3.1.1).
pub const MOTHER_CODE_K: u32 = 5;

/// The generators of the mother code of rate 1/4 (EN 300 392-2 V3.8.1, clause 8.2.3.1.1),
/// bit `j` the coefficient of `D^j`: `G1 = 1 + D + D^4`, `G2 = 1 + D^2 + D^3 + D^4`,
/// `G3 = 1 + D + D^2 + D^4`, `G4 = 1 + D + D^3 + D^4`.
pub const MOTHER_CODE_GENERATORS: [u16; 4] = [0b10011, 0b11101, 0b10111, 0b11011];

/// The CRC of TETRA (EN 300 392-2 V3.8.1, clause 8.2.3.3, formulas 8.14 to 8.18):
/// `G(X) = X^16 + X^12 + X^5 + 1`, the register preset to ones (the term
/// `X^K1 (X^15 + … + 1)`), no reflection, the parity complemented, which are the parameters of
/// CRC-16/GENIBUS; the parity is sent highest coefficient first, bit 15 of the result first.
pub const CRC: CrcSpec = CrcSpec::CRC16_GENIBUS;
