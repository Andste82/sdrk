//! Table-driven CRCs, and the bit-serial CRC [`crc_bits`] of a bit string of any length.
//!
//! Each function computes the CRC of a whole message in one call, one table lookup per byte.
//! The tables (256 entries each) are computed at compile time by `const fn`s. Parameters as in
//! the CRC catalogue (width, polynomial, init, reflected input and output, final xor):
//!
//! The functions and the constants of [`CrcSpec`] are named by the CRC catalogue (Greg Cook,
//! "Catalogue of parametrised CRC algorithms"), never by a protocol that uses them;
//! a CRC that the catalogue does not list is named by its width and polynomial. Each protocol
//! module chooses its CRC (for example `crate::tetra::CRC`, `crate::adsb::CRC`).
//!
//! | Function | Constant | Catalogue name | Width | Poly | Init | Reflected | Xor out | Check (`"123456789"`) |
//! | --- | --- | --- | --- | --- | --- | --- | --- | --- |
//! | [`crc16_ibm_3740`] | [`CrcSpec::CRC16_IBM_3740`] | CRC-16/IBM-3740 | 16 | `0x1021` | `0xFFFF` | no | `0` | `0x29B1` |
//! | [`crc16_ibm_sdlc`] | [`CrcSpec::CRC16_IBM_SDLC`] | CRC-16/IBM-SDLC | 16 | `0x1021` | `0xFFFF` | yes | `0xFFFF` | `0x906E` |
//! | — | [`CrcSpec::CRC16_GENIBUS`] | CRC-16/GENIBUS | 16 | `0x1021` | `0xFFFF` | no | `0xFFFF` | `0xD64E` |
//! | [`crc32_iso_hdlc`] | [`CrcSpec::CRC32_ISO_HDLC`] | CRC-32/ISO-HDLC | 32 | `0x04C11DB7` | `0xFFFFFFFF` | yes | `0xFFFFFFFF` | `0xCBF43926` |
//! | [`crc24_fff409`] | [`CrcSpec::CRC24_FFF409`] | not in the catalogue | 24 | `0xFFF409` | `0` | no | `0` | `0x054268` |

use crate::error::{Error, Result};

/// The MSB-first table of a 16-bit polynomial.
const fn table_msb16(poly: u16) -> [u16; 256] {
    let mut t = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000 != 0 {
                (c << 1) ^ poly
            } else {
                c << 1
            };
            k += 1;
        }
        // Evaluated at compile time only: an out-of-range index would fail the build.
        #[allow(clippy::indexing_slicing)]
        {
            t[i] = c;
        }
        i += 1;
    }
    t
}

/// The LSB-first (reflected) table of a 16-bit polynomial given in reflected form, with the
/// 16-bit entries in `u32`: the lookup is then a word load with the index scaled by 4, which
/// takes 4 cycles on the Cortex-A72 where a halfword load scaled by 2 takes 5 (ARM UAN 0016A,
/// load instructions), and the loop of [`crc16_ibm_sdlc`] is one dependency chain through that load.
/// The table is 1 KiB instead of 512 bytes; on the other targets the two loads cost the
/// same.
const fn table_lsb16(poly_reflected: u16) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u16;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ poly_reflected
            } else {
                c >> 1
            };
            k += 1;
        }
        #[allow(clippy::indexing_slicing)]
        {
            t[i] = c as u32;
        }
        i += 1;
    }
    t
}

/// The LSB-first (reflected) table of a 32-bit polynomial given in reflected form.
const fn table_lsb32(poly_reflected: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ poly_reflected
            } else {
                c >> 1
            };
            k += 1;
        }
        #[allow(clippy::indexing_slicing)]
        {
            t[i] = c;
        }
        i += 1;
    }
    t
}

/// The MSB-first table of a 24-bit polynomial (held in the low 24 bits).
const fn table_msb24(poly: u32) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = (i as u32) << 16;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x0080_0000 != 0 {
                ((c << 1) ^ poly) & 0x00FF_FFFF
            } else {
                (c << 1) & 0x00FF_FFFF
            };
            k += 1;
        }
        #[allow(clippy::indexing_slicing)]
        {
            t[i] = c;
        }
        i += 1;
    }
    t
}

static POLY_1021_MSB: [u16; 256] = table_msb16(0x1021);
static POLY_1021_LSB: [u32; 256] = table_lsb16(0x8408);
static POLY_04C11DB7_LSB: [u32; 256] = table_lsb32(0xEDB8_8320);
static POLY_FFF409_MSB: [u32; 256] = table_msb24(0x00FF_F409);

/// The table entry of byte `i` (a `u8` index is always in range of a 256-entry table).
#[inline]
fn entry<T: Copy + Default>(table: &[T; 256], i: u8) -> T {
    table.get(usize::from(i)).copied().unwrap_or_default()
}

/// CRC-16/IBM-3740: polynomial `0x1021`, init `0xFFFF`, MSB first, no final xor. The checksum
/// of the framing of [`crate::frame`].
///
/// ```
/// use sdrk_proto::crc::crc16_ibm_3740;
/// assert_eq!(crc16_ibm_3740(b"123456789"), 0x29B1);
/// ```
pub fn crc16_ibm_3740(d: &[u8]) -> u16 {
    d.iter().fold(0xFFFF_u16, |crc, &b| {
        (crc << 8) ^ entry(&POLY_1021_MSB, (crc >> 8) as u8 ^ b)
    })
}

/// CRC-16/IBM-SDLC (the frame check sequence of [`crate::hdlc`]): polynomial `0x1021`
/// reflected, init `0xFFFF`, final xor `0xFFFF`. Transmitted low byte first.
///
/// ```
/// use sdrk_proto::crc::crc16_ibm_sdlc;
/// assert_eq!(crc16_ibm_sdlc(b"123456789"), 0x906E);
/// ```
pub fn crc16_ibm_sdlc(d: &[u8]) -> u16 {
    // The register is kept in a `u32` (its upper half stays zero: the shift brings in zeros and
    // the entries have 16 bits), so the loop has no 16-bit operations in its dependency chain.
    let crc = d.iter().fold(0xFFFF_u32, |crc, &b| {
        (crc >> 8) ^ entry(&POLY_1021_LSB, crc as u8 ^ b)
    });
    !(crc as u16)
}

/// CRC-32/ISO-HDLC: polynomial `0x04C11DB7` reflected, init and final xor `0xFFFFFFFF`.
///
/// ```
/// use sdrk_proto::crc::crc32_iso_hdlc;
/// assert_eq!(crc32_iso_hdlc(b"123456789"), 0xCBF4_3926);
/// ```
pub fn crc32_iso_hdlc(d: &[u8]) -> u32 {
    !d.iter().fold(0xFFFF_FFFF_u32, |crc, &b| {
        (crc >> 8) ^ entry(&POLY_04C11DB7_LSB, crc as u8 ^ b)
    })
}

/// The CRC-24 of polynomial `0xFFF409`, init 0, MSB first, no final xor (not in the CRC
/// catalogue, named by its polynomial); the result is in the low 24 bits. The parity of Mode S
/// ([`crate::adsb::CRC`]): over a whole frame (message and parity) the result is 0 when the
/// frame has no error.
///
/// ```
/// use sdrk_proto::crc::crc24_fff409;
/// assert_eq!(crc24_fff409(b"123456789"), 0x05_4268);
/// ```
///
/// ```
/// use sdrk_proto::crc::crc24_fff409;
/// let frame = [0x8D, 0x48, 0x40, 0xD6, 0x20, 0x2C, 0xC3, 0x71, 0xC3, 0x2C, 0xE0, 0x57, 0x60, 0x98];
/// assert_eq!(crc24_fff409(&frame), 0);
/// assert_eq!(crc24_fff409(&frame[..11]), 0x57_6098);
/// ```
pub fn crc24_fff409(d: &[u8]) -> u32 {
    d.iter().fold(0_u32, |crc, &b| {
        ((crc << 8) & 0x00FF_FFFF) ^ entry(&POLY_FFF409_MSB, (crc >> 16) as u8 ^ b)
    })
}

/// The parameters of a CRC in the form of the CRC catalogue, for [`crc_bits`].
///
/// `poly` and `init` are in the normal (unreflected) form, in the low `width` bits.
/// `reflect_in` gives the order in which the bits of a byte enter the register (least
/// significant first when set, [`CrcSpec::byte_bits`]); [`crc_bits`] takes its bits already in
/// that order. `reflect_out` reflects the final register before `xor_out`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrcSpec {
    width: u32,
    poly: u32,
    init: u32,
    reflect_in: bool,
    reflect_out: bool,
    xor_out: u32,
}

impl CrcSpec {
    /// CRC-16/IBM-3740, the parameters of [`crc16_ibm_3740`].
    pub const CRC16_IBM_3740: Self = Self::raw(16, 0x1021, 0xFFFF, false, false, 0);
    /// CRC-16/IBM-SDLC, the parameters of [`crc16_ibm_sdlc`].
    pub const CRC16_IBM_SDLC: Self = Self::raw(16, 0x1021, 0xFFFF, true, true, 0xFFFF);
    /// CRC-32/ISO-HDLC, the parameters of [`crc32_iso_hdlc`].
    pub const CRC32_ISO_HDLC: Self =
        Self::raw(32, 0x04C1_1DB7, 0xFFFF_FFFF, true, true, 0xFFFF_FFFF);
    /// The CRC-24 of polynomial `0xFFF409`, the parameters of [`crc24_fff409`].
    pub const CRC24_FFF409: Self = Self::raw(24, 0x00FF_F409, 0, false, false, 0);
    /// CRC-16/GENIBUS: polynomial `0x1021`, init `0xFFFF`, MSB first, final xor `0xFFFF`
    /// (check `0xD64E`); TETRA chooses it ([`crate::tetra::CRC`]).
    pub const CRC16_GENIBUS: Self = Self::raw(16, 0x1021, 0xFFFF, false, false, 0xFFFF);

    const fn raw(
        width: u32,
        poly: u32,
        init: u32,
        reflect_in: bool,
        reflect_out: bool,
        xor_out: u32,
    ) -> Self {
        Self {
            width,
            poly,
            init,
            reflect_in,
            reflect_out,
            xor_out,
        }
    }

    /// A CRC of `width` bits (1 to 32); `poly`, `init` and `xor_out` are taken modulo
    /// `2^width`.
    ///
    /// # Errors
    /// [`Error::InvalidArgument`] when `width` is not 1 to 32.
    ///
    /// ```
    /// use sdrk_proto::crc::{crc_bits, CrcSpec};
    /// let parity = CrcSpec::new(1, 1, 0, false, false, 0)?;
    /// assert_eq!(crc_bits(&parity, &[1, 0, 1, 1]), 1);
    /// assert!(CrcSpec::new(33, 1, 0, false, false, 0).is_err());
    /// # Ok::<(), sdrk_proto::Error>(())
    /// ```
    pub const fn new(
        width: u32,
        poly: u32,
        init: u32,
        reflect_in: bool,
        reflect_out: bool,
        xor_out: u32,
    ) -> Result<Self> {
        if width == 0 || width > 32 {
            return Err(Error::InvalidArgument("crc width must be 1 to 32"));
        }
        let m = mask(width);
        Ok(Self::raw(
            width,
            poly & m,
            init & m,
            reflect_in,
            reflect_out,
            xor_out & m,
        ))
    }

    /// The width in bits.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// The polynomial (normal form, without the term `x^width`).
    pub const fn poly(&self) -> u32 {
        self.poly
    }

    /// The initial register.
    pub const fn init(&self) -> u32 {
        self.init
    }

    /// Whether the bits of a byte enter least significant first.
    pub const fn reflect_in(&self) -> bool {
        self.reflect_in
    }

    /// Whether the final register is reflected.
    pub const fn reflect_out(&self) -> bool {
        self.reflect_out
    }

    /// The final XOR.
    pub const fn xor_out(&self) -> u32 {
        self.xor_out
    }

    /// The eight bits of `byte` in the order they enter the register (one byte per bit).
    ///
    /// ```
    /// use sdrk_proto::crc::CrcSpec;
    /// assert_eq!(CrcSpec::CRC16_IBM_3740.byte_bits(0x80), [1, 0, 0, 0, 0, 0, 0, 0]);
    /// assert_eq!(CrcSpec::CRC16_IBM_SDLC.byte_bits(0x80), [0, 0, 0, 0, 0, 0, 0, 1]);
    /// ```
    pub const fn byte_bits(&self, byte: u8) -> [u8; 8] {
        let mut out = [0u8; 8];
        let mut i = 0;
        while i < 8 {
            let shift = if self.reflect_in { i } else { 7 - i };
            #[allow(clippy::indexing_slicing)]
            {
                out[i] = (byte >> shift) & 1;
            }
            i += 1;
        }
        out
    }
}

/// `2^width − 1` for `width` 1 to 32.
const fn mask(width: u32) -> u32 {
    u32::MAX >> (32 - width)
}

/// The CRC `spec` of a bit string (one byte per bit, bit 0 of each byte) of any length, bit
/// serial: each bit enters the register as the next coefficient of the message, highest
/// first, in the order given. The result is in the low `width` bits; reflected when
/// `reflect_out`, then combined by XOR with `xor_out`.
///
/// ```
/// use sdrk_proto::crc::{crc16_ibm_sdlc, crc_bits, CrcSpec};
/// let bits: Vec<u8> = b"123456789".iter().flat_map(|&b| CrcSpec::CRC16_IBM_SDLC.byte_bits(b)).collect();
/// assert_eq!(crc_bits(&CrcSpec::CRC16_IBM_SDLC, &bits), u32::from(crc16_ibm_sdlc(b"123456789")));
/// // CRC-16/GENIBUS: the register preset to ones and the parity complemented.
/// let spec = CrcSpec::CRC16_GENIBUS;
/// let bits: Vec<u8> = b"123456789".iter().flat_map(|&b| spec.byte_bits(b)).collect();
/// assert_eq!(crc_bits(&spec, &bits), 0xD64E);
/// ```
pub fn crc_bits(spec: &CrcSpec, bits: &[u8]) -> u32 {
    let m = mask(spec.width);
    let top = spec.width - 1;
    let mut reg = spec.init & m;
    for &b in bits {
        let fb = ((reg >> top) ^ u32::from(b & 1)) & 1;
        reg = (reg << 1) & m;
        if fb == 1 {
            reg ^= spec.poly;
        }
    }
    if spec.reflect_out {
        reg = reg.reverse_bits() >> (32 - spec.width);
    }
    (reg ^ spec.xor_out) & m
}
