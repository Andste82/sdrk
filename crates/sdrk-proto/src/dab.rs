//! The choices of DAB among the generic codes: its convolutional mother code.
//!
//! The mother code is given by its constraint length and generators in the convention of
//! `sdrk_core::kernels::conv::ConvCode` (bit `j` of a generator is the coefficient of `D^j`),
//! for `ConvCode::new(MOTHER_CODE_K, &MOTHER_CODE_GENERATORS, 0)`; this crate does not depend
//! on `sdrk-core`.
//!
//! ```
//! use sdrk_proto::dab;
//! assert_eq!((dab::MOTHER_CODE_K, dab::MOTHER_CODE_GENERATORS.len()), (7, 4));
//! ```

/// The constraint length of the mother code of rate 1/4 (EN 300 401, clause 11.1).
pub const MOTHER_CODE_K: u32 = 7;

/// The generators of the mother code of rate 1/4 (EN 300 401, clause 11.1), bit `j` the
/// coefficient of `D^j`: 133, 171, 145 and 133 octal written with the current input bit as
/// the most significant tap, that is `1 + D^2 + D^3 + D^5 + D^6`, `1 + D + D^2 + D^3 + D^6`,
/// `1 + D + D^4 + D^6` and `1 + D^2 + D^3 + D^5 + D^6`.
pub const MOTHER_CODE_GENERATORS: [u16; 4] = [0b110_1101, 0b100_1111, 0b101_0011, 0b110_1101];
