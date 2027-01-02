//! The fast information channel: the description tables of the fast information block and its
//! groups (FIGs), the character set of the labels, the programme types and the place of the FIC
//! and of the sub-channels in the bits of a transmission frame.

use crate::bit_fields::{Charset, Count, Element, Kind, Length, Table};
use crate::crc::CrcSpec;
use crate::error::{Error, Result};

use super::{CAPACITY_UNIT_BITS, CAPACITY_UNITS_MAX, MODE_I};

/// The bytes of a fast information block, its CRC included (clause 5.2.1).
pub const FIB_BYTES: usize = 32;
/// The bytes of the data field of a fast information block (clause 5.2.1).
pub const FIB_DATA_BYTES: usize = 30;
/// The fast information blocks of a FIC block, the FIC of one CIF, in mode I (clause 5.1).
pub const FIBS_PER_FIC_BLOCK: usize = 3;
/// The CRC of a fast information block: `x^16 + x^12 + x^5 + 1`, the register all ones at the
/// start, the word complemented (clause 5.2.1).
pub const FIB_CRC: CrcSpec = CrcSpec::CRC16_GENIBUS;
/// The common interleaved frames (CIFs) of a transmission frame in mode I (clause 5.1).
pub const CIFS_PER_FRAME: usize = 4;
/// The bits of a CIF (clause 5.3).
pub const CIF_BITS: usize = CAPACITY_UNITS_MAX as usize * CAPACITY_UNIT_BITS;
/// The modulo of the higher part of the CIF count (clause 6.4.1).
pub const CIF_COUNT_HIGH: u32 = 20;
/// The modulo of the lower part of the CIF count (clause 6.4.1).
pub const CIF_COUNT_LOW: u32 = 250;

/// The OFDM symbols of a frame that carry the FIC in mode I (clause 14.4.2).
const FIC_SYMBOLS: usize = 3;
/// The bits of a data symbol.
const SYMBOL_BITS: usize = 2 * MODE_I.carriers;

/// The data bits of a transmission frame in mode I: every symbol but the phase reference.
pub const FRAME_BITS: usize = (MODE_I.symbols_per_frame - 1) * SYMBOL_BITS;

/// A field in the data bits of a transmission frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameField {
    /// The first bit.
    pub offset: usize,
    /// The number of bits.
    pub length: usize,
}

/// The FIC: the first three data symbols, one block of 2304 bits per CIF (clause 14.4.2).
///
/// ```
/// use sdrk_proto::dab::{self, CIFS_PER_FRAME, FIC_FIELD};
/// assert_eq!(FIC_FIELD.length, CIFS_PER_FRAME * dab::fic()?.coded_len());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub const FIC_FIELD: FrameField = FrameField {
    offset: 0,
    length: FIC_SYMBOLS * SYMBOL_BITS,
};

/// The CIF `cif` (0 to 3) of a frame, behind the FIC (clause 14.4.2).
///
/// # Errors
/// `InvalidArgument` for a CIF that a frame does not have.
///
/// ```
/// use sdrk_proto::dab::{CIF_BITS, FRAME_BITS, cif_field};
/// let last = cif_field(3)?;
/// assert_eq!((last.length, last.offset + last.length), (CIF_BITS, FRAME_BITS));
/// assert!(cif_field(4).is_err());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn cif_field(cif: usize) -> Result<FrameField> {
    if cif >= CIFS_PER_FRAME {
        return Err(Error::InvalidArgument("a frame has 4 CIFs"));
    }
    Ok(FrameField {
        offset: FIC_FIELD.length + cif * CIF_BITS,
        length: CIF_BITS,
    })
}

/// The sub-channel of `size` capacity units from the unit `start` within a CIF (clause 5.3).
///
/// # Errors
/// `InvalidArgument` for a size of 0 or an end behind the 864 units of a CIF.
///
/// ```
/// use sdrk_proto::dab::subchannel_field;
/// let f = subchannel_field(54, 72)?;
/// assert_eq!((f.offset, f.length), (54 * 64, 72 * 64));
/// assert!(subchannel_field(800, 72).is_err());
/// # Ok::<(), sdrk_proto::Error>(())
/// ```
pub fn subchannel_field(start: u32, size: u32) -> Result<FrameField> {
    if size == 0 || start > CAPACITY_UNITS_MAX || size > CAPACITY_UNITS_MAX - start {
        return Err(Error::InvalidArgument(
            "a sub-channel lies in the 864 capacity units of a CIF",
        ));
    }
    Ok(FrameField {
        offset: start as usize * CAPACITY_UNIT_BITS,
        length: size as usize * CAPACITY_UNIT_BITS,
    })
}

/// The complete EBU Latin based repertoire (TS 101 756 V2.4.1, annex C, table C.2): the code
/// point of every code, 0 for the four codes that are not defined.
pub static EBU_LATIN: [u16; 256] = [
    0x0000, 0x0118, 0x012E, 0x0172, 0x0102, 0x0116, 0x010E, 0x0218, 0x021A, 0x010A, 0x0000, 0x0000,
    0x0120, 0x0139, 0x017B, 0x0143, 0x0105, 0x0119, 0x012F, 0x0173, 0x0103, 0x0117, 0x010F, 0x0219,
    0x021B, 0x010B, 0x0147, 0x011A, 0x0121, 0x013A, 0x017C, 0x0000, 0x0020, 0x0021, 0x0022, 0x0023,
    0x0142, 0x0025, 0x0026, 0x0027, 0x0028, 0x0029, 0x002A, 0x002B, 0x002C, 0x002D, 0x002E, 0x002F,
    0x0030, 0x0031, 0x0032, 0x0033, 0x0034, 0x0035, 0x0036, 0x0037, 0x0038, 0x0039, 0x003A, 0x003B,
    0x003C, 0x003D, 0x003E, 0x003F, 0x0040, 0x0041, 0x0042, 0x0043, 0x0044, 0x0045, 0x0046, 0x0047,
    0x0048, 0x0049, 0x004A, 0x004B, 0x004C, 0x004D, 0x004E, 0x004F, 0x0050, 0x0051, 0x0052, 0x0053,
    0x0054, 0x0055, 0x0056, 0x0057, 0x0058, 0x0059, 0x005A, 0x005B, 0x016E, 0x005D, 0x0141, 0x005F,
    0x0104, 0x0061, 0x0062, 0x0063, 0x0064, 0x0065, 0x0066, 0x0067, 0x0068, 0x0069, 0x006A, 0x006B,
    0x006C, 0x006D, 0x006E, 0x006F, 0x0070, 0x0071, 0x0072, 0x0073, 0x0074, 0x0075, 0x0076, 0x0077,
    0x0078, 0x0079, 0x007A, 0x00AB, 0x016F, 0x00BB, 0x013D, 0x0126, 0x00E1, 0x00E0, 0x00E9, 0x00E8,
    0x00ED, 0x00EC, 0x00F3, 0x00F2, 0x00FA, 0x00F9, 0x00D1, 0x00C7, 0x015E, 0x00DF, 0x00A1, 0x0178,
    0x00E2, 0x00E4, 0x00EA, 0x00EB, 0x00EE, 0x00EF, 0x00F4, 0x00F6, 0x00FB, 0x00FC, 0x00F1, 0x00E7,
    0x015F, 0x011F, 0x0131, 0x00FF, 0x0136, 0x0145, 0x00A9, 0x0122, 0x011E, 0x011B, 0x0148, 0x0151,
    0x0150, 0x20AC, 0x00A3, 0x0024, 0x0100, 0x0112, 0x012A, 0x016A, 0x0137, 0x0146, 0x013B, 0x0123,
    0x013C, 0x0130, 0x0144, 0x0171, 0x0170, 0x00BF, 0x013E, 0x00B0, 0x0101, 0x0113, 0x012B, 0x016B,
    0x00C1, 0x00C0, 0x00C9, 0x00C8, 0x00CD, 0x00CC, 0x00D3, 0x00D2, 0x00DA, 0x00D9, 0x0158, 0x010C,
    0x0160, 0x017D, 0x00D0, 0x013F, 0x00C2, 0x00C4, 0x00CA, 0x00CB, 0x00CE, 0x00CF, 0x00D4, 0x00D6,
    0x00DB, 0x00DC, 0x0159, 0x010D, 0x0161, 0x017E, 0x0111, 0x0140, 0x00C3, 0x00C5, 0x00C6, 0x0152,
    0x0177, 0x00DD, 0x00D5, 0x00D8, 0x00DE, 0x014A, 0x0154, 0x0106, 0x015A, 0x0179, 0x0164, 0x00F0,
    0x00E3, 0x00E5, 0x00E6, 0x0153, 0x0175, 0x00FD, 0x00F5, 0x00F8, 0x00FE, 0x014B, 0x0155, 0x0107,
    0x015B, 0x017A, 0x0165, 0x0127,
];

/// The character sets of FIG type 1 (TS 101 756, table 1) for 16 bytes of label.
static LABEL_EBU: Table = Table {
    name: "label_ebu",
    elements: &[label(Charset::Bytes(&EBU_LATIN), Length::Fixed(16))],
};
static LABEL_UCS2: Table = Table {
    name: "label_ucs2",
    elements: &[label(Charset::Ucs2, Length::Fixed(16))],
};
static LABEL_UTF8: Table = Table {
    name: "label_utf8",
    elements: &[label(Charset::Utf8, Length::Fixed(16))],
};
static LABEL_RAW: Table = Table {
    name: "label_raw",
    elements: &[Element::new("label_raw", 0, Kind::Bytes(Length::Fixed(16)))],
};
/// The character sets of FIG type 2 (clause 5.2.2.3.2) for the rest of the FIG.
static TEXT_UTF8: Table = Table {
    name: "text_utf8",
    elements: &[label(Charset::Utf8, Length::Rest)],
};
static TEXT_UCS2: Table = Table {
    name: "text_ucs2",
    elements: &[label(Charset::Ucs2, Length::Rest)],
};

const fn label(charset: Charset, length: Length) -> Element {
    Element::new("label", 0, Kind::Text { charset, length })
}

const fn switch(
    on: &'static str,
    cases: &'static [(u32, &'static Table)],
    other: Option<&'static Table>,
) -> Element {
    Element::new("", 0, Kind::Switch { on, cases, other })
}

const fn repeat(count: Count, table: &'static Table) -> Element {
    Element::new("", 0, Kind::Repeat { count, table })
}

/// The elements of another table in this place.
const fn part(table: &'static Table) -> Element {
    Element::new("", 0, Kind::Include(table))
}

const fn optional(when: &'static str, table: &'static Table) -> Element {
    Element::new("", 0, Kind::Optional { when, table })
}

/// A service identifier of a programme service, 16 bits (clause 6.3.1).
static SID16: Table = Table {
    name: "sid16",
    elements: &[Element::uint("sid", 16)],
};

/// A service identifier of a data service, 32 bits (clause 6.3.1).
static SID32: Table = Table {
    name: "sid32",
    elements: &[Element::uint("sid", 32)],
};

/// FIG 0/0, ensemble information (clause 6.4.1, figure 26).
static FIG_0_0: Table = Table {
    name: "fig_0_0",
    elements: &[
        Element::uint("eid", 16),
        Element::uint("change", 2),
        Element::flag("alarm"),
        Element::uint("cif_high", 5),
        Element::uint("cif_low", 8),
        optional("change", &OCCURRENCE),
    ],
};

static OCCURRENCE: Table = Table {
    name: "occurrence",
    elements: &[Element::uint("occurrence", 8)],
};

/// FIG 0/1, sub-channel organization (clause 6.2.1, figure 19).
static FIG_0_1: Table = Table {
    name: "fig_0_1",
    elements: &[repeat(Count::UntilEnd { stop: None }, &SUBCHANNEL)],
};

static SUBCHANNEL: Table = Table {
    name: "subchannel",
    elements: &[
        Element::uint("subchid", 6),
        Element::uint("start_cu", 10),
        Element::flag("long"),
        switch(
            "long",
            &[(0, &SUBCHANNEL_SHORT), (1, &SUBCHANNEL_LONG)],
            None,
        ),
    ],
};

static SUBCHANNEL_SHORT: Table = Table {
    name: "subchannel_short",
    elements: &[
        Element::reserved("table_switch", 1),
        Element::uint("table_index", 6),
    ],
};

static SUBCHANNEL_LONG: Table = Table {
    name: "subchannel_long",
    elements: &[
        Element::uint("option", 3),
        Element::uint("level", 2),
        Element::uint("size_cu", 10),
    ],
};

/// FIG 0/2, service organization (clause 6.3.1, figure 21).
static FIG_0_2: Table = Table {
    name: "fig_0_2",
    elements: &[repeat(Count::UntilEnd { stop: None }, &SERVICE)],
};

static SERVICE: Table = Table {
    name: "service",
    elements: &[
        switch("pd", &[(0, &SID16), (1, &SID32)], None),
        Element::reserved("rfa", 1),
        Element::uint("caid", 3),
        Element::uint("components", 4),
        repeat(Count::Field("components"), &COMPONENT),
    ],
};

static COMPONENT: Table = Table {
    name: "component",
    elements: &[
        Element::uint("tmid", 2),
        switch(
            "tmid",
            &[
                (0, &COMPONENT_AUDIO),
                (1, &COMPONENT_DATA),
                (3, &COMPONENT_PACKET),
            ],
            Some(&COMPONENT_RESERVED),
        ),
    ],
};

static COMPONENT_AUDIO: Table = Table {
    name: "component_audio",
    elements: &[
        Element::uint("ascty", 6),
        Element::uint("subchid", 6),
        Element::flag("primary"),
        Element::flag("ca"),
    ],
};

static COMPONENT_DATA: Table = Table {
    name: "component_data",
    elements: &[
        Element::uint("dscty", 6),
        Element::uint("subchid", 6),
        Element::flag("primary"),
        Element::flag("ca"),
    ],
};

static COMPONENT_PACKET: Table = Table {
    name: "component_packet",
    elements: &[
        Element::uint("scid", 12),
        Element::flag("primary"),
        Element::flag("ca"),
    ],
};

static COMPONENT_RESERVED: Table = Table {
    name: "component_reserved",
    elements: &[Element::uint("reserved", 14)],
};

/// FIG 0/3, service component in packet mode (clause 6.3.2, figure 22).
static FIG_0_3: Table = Table {
    name: "fig_0_3",
    elements: &[repeat(Count::UntilEnd { stop: None }, &PACKET_COMPONENT)],
};

static PACKET_COMPONENT: Table = Table {
    name: "packet_component",
    elements: &[
        Element::uint("scid", 12),
        Element::reserved("rfa", 3),
        Element::flag("caorg_flag"),
        Element::flag("dg"),
        Element::reserved("rfu", 1),
        Element::uint("dscty", 6),
        Element::uint("subchid", 6),
        Element::uint("address", 10),
        optional("caorg_flag", &CAORG),
    ],
};

static CAORG: Table = Table {
    name: "caorg",
    elements: &[Element::uint("caorg", 16)],
};

/// FIG 0/10, date and time in UTC (clause 8.1.3.1, figure 38).
static FIG_0_10: Table = Table {
    name: "fig_0_10",
    elements: &[
        Element::reserved("rfu", 1),
        Element::uint("mjd", 17),
        Element::flag("lsi"),
        Element::reserved("rfa", 1),
        Element::flag("long"),
        Element::uint("hours", 5),
        Element::uint("minutes", 6),
        optional("long", &SECONDS),
    ],
};

static SECONDS: Table = Table {
    name: "seconds",
    elements: &[
        Element::uint("seconds", 6),
        Element::uint("milliseconds", 10),
    ],
};

/// FIG 0/13, user application information (clause 6.3.6, figure 25).
static FIG_0_13: Table = Table {
    name: "fig_0_13",
    elements: &[repeat(Count::UntilEnd { stop: None }, &USER_APPLICATIONS)],
};

static USER_APPLICATIONS: Table = Table {
    name: "user_applications",
    elements: &[
        switch("pd", &[(0, &SID16), (1, &SID32)], None),
        Element::uint("scids", 4),
        Element::uint("applications", 4),
        repeat(Count::Field("applications"), &USER_APPLICATION),
    ],
};

static USER_APPLICATION: Table = Table {
    name: "user_application",
    elements: &[
        Element::uint("application", 11),
        Element::uint("data_len", 5),
        Element::new("data", 0, Kind::Bytes(Length::Field("data_len"))),
    ],
};

/// FIG 0/17, programme type (clause 8.1.5, figure 41).
static FIG_0_17: Table = Table {
    name: "fig_0_17",
    elements: &[repeat(Count::UntilEnd { stop: None }, &PROGRAMME_TYPE)],
};

static PROGRAMME_TYPE: Table = Table {
    name: "programme_type",
    elements: &[
        Element::uint("sid", 16),
        Element::flag("dynamic"),
        Element::reserved("rfa1", 1),
        Element::reserved("rfu1", 2),
        Element::reserved("rfa2", 6),
        Element::reserved("rfu2", 1),
        Element::uint("pty", 5),
    ],
};

/// FIG 0/18, announcement support (clause 8.1.6.1, figure 42).
static FIG_0_18: Table = Table {
    name: "fig_0_18",
    elements: &[repeat(
        Count::UntilEnd { stop: None },
        &ANNOUNCEMENT_SUPPORT,
    )],
};

static ANNOUNCEMENT_SUPPORT: Table = Table {
    name: "announcement_support",
    elements: &[
        Element::uint("sid", 16),
        Element::uint("asu", 16),
        Element::reserved("rfa", 5),
        Element::uint("clusters", 3),
        Element::new("cluster_ids", 0, Kind::Bytes(Length::Field("clusters"))),
    ],
};

/// FIG 0/19, announcement switching (clause 8.1.6.2, figure 43).
static FIG_0_19: Table = Table {
    name: "fig_0_19",
    elements: &[repeat(Count::UntilEnd { stop: None }, &ANNOUNCEMENT)],
};

static ANNOUNCEMENT: Table = Table {
    name: "announcement",
    elements: &[
        Element::uint("cluster", 8),
        Element::uint("asw", 16),
        Element::flag("new"),
        Element::reserved("rfa", 1),
        Element::uint("subchid", 6),
    ],
};

/// FIG type 0 (clause 5.2.2.1, figure 7).
static FIG_0: Table = Table {
    name: "fig_0",
    elements: &[
        Element::flag("cn"),
        Element::flag("oe"),
        Element::flag("pd"),
        Element::uint("ext", 5),
        switch(
            "ext",
            &[
                (0, &FIG_0_0),
                (1, &FIG_0_1),
                (2, &FIG_0_2),
                (3, &FIG_0_3),
                (10, &FIG_0_10),
                (13, &FIG_0_13),
                (17, &FIG_0_17),
                (18, &FIG_0_18),
                (19, &FIG_0_19),
            ],
            None,
        ),
    ],
};

/// FIG type 1, labels (clause 5.2.2.2, figure 8).
static FIG_1: Table = Table {
    name: "fig_1",
    elements: &[
        Element::uint("charset", 4),
        Element::reserved("rfu", 1),
        Element::uint("ext", 3),
        switch(
            "ext",
            &[
                (0, &LABEL_ENSEMBLE),
                (1, &LABEL_PROGRAMME),
                (4, &LABEL_COMPONENT),
                (5, &LABEL_DATA),
                (6, &LABEL_XPAD),
            ],
            None,
        ),
    ],
};

/// Ensemble label (clause 8.1.13).
static ID_ENSEMBLE: Table = Table {
    name: "id_ensemble",
    elements: &[Element::uint("eid", 16)],
};

/// Programme service label (clause 8.1.14.1).
static ID_PROGRAMME: Table = Table {
    name: "id_programme",
    elements: &[Element::uint("sid", 16)],
};

/// Service component label (clause 8.1.14.3).
static ID_COMPONENT: Table = Table {
    name: "id_component",
    elements: &[
        Element::flag("pd"),
        Element::reserved("rfa", 3),
        Element::uint("scids", 4),
        switch("pd", &[(0, &SID16), (1, &SID32)], None),
    ],
};

/// Data service label (clause 8.1.14.2).
static ID_DATA: Table = Table {
    name: "id_data",
    elements: &[Element::uint("sid", 32)],
};

/// X-PAD user application label (clause 8.1.14.4).
static ID_XPAD: Table = Table {
    name: "id_xpad",
    elements: &[
        Element::flag("pd"),
        Element::reserved("rfa", 3),
        Element::uint("scids", 4),
        switch("pd", &[(0, &SID16), (1, &SID32)], None),
        Element::reserved("rfa2", 2),
        Element::reserved("rfu2", 1),
        Element::uint("xpad", 5),
    ],
};

static LABEL_ENSEMBLE: Table = Table {
    name: "label_ensemble",
    elements: &[
        part(&ID_ENSEMBLE),
        switch(
            "charset",
            &[(0, &LABEL_EBU), (6, &LABEL_UCS2), (15, &LABEL_UTF8)],
            Some(&LABEL_RAW),
        ),
        Element::uint("short_mask", 16),
    ],
};

static LABEL_PROGRAMME: Table = Table {
    name: "label_programme",
    elements: &[
        part(&ID_PROGRAMME),
        switch(
            "charset",
            &[(0, &LABEL_EBU), (6, &LABEL_UCS2), (15, &LABEL_UTF8)],
            Some(&LABEL_RAW),
        ),
        Element::uint("short_mask", 16),
    ],
};

static LABEL_COMPONENT: Table = Table {
    name: "label_component",
    elements: &[
        part(&ID_COMPONENT),
        switch(
            "charset",
            &[(0, &LABEL_EBU), (6, &LABEL_UCS2), (15, &LABEL_UTF8)],
            Some(&LABEL_RAW),
        ),
        Element::uint("short_mask", 16),
    ],
};

static LABEL_DATA: Table = Table {
    name: "label_data",
    elements: &[
        part(&ID_DATA),
        switch(
            "charset",
            &[(0, &LABEL_EBU), (6, &LABEL_UCS2), (15, &LABEL_UTF8)],
            Some(&LABEL_RAW),
        ),
        Element::uint("short_mask", 16),
    ],
};

static LABEL_XPAD: Table = Table {
    name: "label_xpad",
    elements: &[
        part(&ID_XPAD),
        switch(
            "charset",
            &[(0, &LABEL_EBU), (6, &LABEL_UCS2), (15, &LABEL_UTF8)],
            Some(&LABEL_RAW),
        ),
        Element::uint("short_mask", 16),
    ],
};

/// FIG type 2, extended labels (clause 5.2.2.3, figures 9 and 10). A label in one segment gives
/// its text, a segment of a longer one its bytes (`part`).
static FIG_2: Table = Table {
    name: "fig_2",
    elements: &[
        Element::uint("toggle", 1),
        Element::uint("segment", 3),
        Element::reserved("rfu", 1),
        Element::uint("ext", 3),
        switch(
            "ext",
            &[
                (0, &TEXT_ENSEMBLE),
                (1, &TEXT_PROGRAMME),
                (4, &TEXT_COMPONENT),
                (5, &TEXT_DATA),
                (6, &TEXT_XPAD),
            ],
            None,
        ),
    ],
};

static TEXT_ENSEMBLE: Table = Table {
    name: "text_ensemble",
    elements: &[
        part(&ID_ENSEMBLE),
        switch("segment", &[(0, &SEGMENT_FIRST)], Some(&SEGMENT_PART)),
    ],
};

static TEXT_PROGRAMME: Table = Table {
    name: "text_programme",
    elements: &[
        part(&ID_PROGRAMME),
        switch("segment", &[(0, &SEGMENT_FIRST)], Some(&SEGMENT_PART)),
    ],
};

static TEXT_COMPONENT: Table = Table {
    name: "text_component",
    elements: &[
        part(&ID_COMPONENT),
        switch("segment", &[(0, &SEGMENT_FIRST)], Some(&SEGMENT_PART)),
    ],
};

static TEXT_DATA: Table = Table {
    name: "text_data",
    elements: &[
        part(&ID_DATA),
        switch("segment", &[(0, &SEGMENT_FIRST)], Some(&SEGMENT_PART)),
    ],
};

static TEXT_XPAD: Table = Table {
    name: "text_xpad",
    elements: &[
        part(&ID_XPAD),
        switch("segment", &[(0, &SEGMENT_FIRST)], Some(&SEGMENT_PART)),
    ],
};

static SEGMENT_FIRST: Table = Table {
    name: "segment_first",
    elements: &[
        Element::flag("ucs2"),
        Element::uint("last_segment", 3),
        Element::reserved("rfa3", 4),
        Element::uint("short_mask", 16),
        switch("last_segment", &[(0, &SEGMENT_WHOLE)], Some(&SEGMENT_PART)),
    ],
};

static SEGMENT_WHOLE: Table = Table {
    name: "segment_whole",
    elements: &[switch("ucs2", &[(0, &TEXT_UTF8), (1, &TEXT_UCS2)], None)],
};

static SEGMENT_PART: Table = Table {
    name: "segment_part",
    elements: &[Element::new("part", 0, Kind::Bytes(Length::Rest))],
};

/// A fast information group: type and length, then its data field (clause 5.2.2.0).
static FIG: Table = Table {
    name: "fig",
    elements: &[
        Element::uint("type", 3),
        Element::uint("len", 5),
        Element::new(
            "",
            0,
            Kind::Nested {
                length: Length::Field("len"),
                table: &FIG_BODY,
            },
        ),
    ],
};

static FIG_BODY: Table = Table {
    name: "fig_body",
    elements: &[switch(
        "type",
        &[(0, &FIG_0), (1, &FIG_1), (2, &FIG_2)],
        None,
    )],
};

/// The data field of a fast information block, [`FIB_DATA_BYTES`] bytes: the groups up to the end
/// marker `0xFF` or the end (clause 5.2.1, figure 6).
///
/// Every object has `type` and `len` of its FIG, those of type 0 `cn`, `oe`, `pd` and `ext`,
/// those of types 1 and 2 `ext`. The reserved bits are written only when they are not zero.
///
/// ```
/// use sdrk_proto::bit_fields::{Fields, parse};
/// use sdrk_proto::dab;
/// // FIG 0/1: sub-channel 5 from unit 54, long form, option 0, level 3-A, 72 units.
/// let fib = [0x05, 0x01, 0x14, 0x36, 0x88, 0x48, 0xFF, 0, 0, 0];
/// let mut seen = Vec::new();
/// parse(&dab::FIB, &fib, &mut |j| {
///     let text = core::str::from_utf8(j.as_bytes()).unwrap_or_default();
///     let f = Fields::new(text);
///     seen.push((f.uint("subchid"), f.uint("start_cu"), f.uint("level"), f.uint("size_cu")));
/// });
/// assert_eq!(seen, [(Some(5), Some(54), Some(2), Some(72))]);
/// ```
pub static FIB: Table = Table {
    name: "dab_fib",
    elements: &[repeat(Count::UntilEnd { stop: Some(0xFF) }, &FIG)],
};

/// The name of a programme type (TS 101 756, table 12, the international table 1, which holds
/// everywhere but in North America); `None` for the codes that are not used.
///
/// ```
/// use sdrk_proto::dab::programme_type;
/// assert_eq!(programme_type(10), Some("Pop Music"));
/// assert_eq!(programme_type(30), None);
/// ```
pub fn programme_type(code: u32) -> Option<&'static str> {
    const NAMES: [&str; 30] = [
        "No programme type",
        "News",
        "Current Affairs",
        "Information",
        "Sport",
        "Education",
        "Drama",
        "Culture",
        "Science",
        "Varied",
        "Pop Music",
        "Rock Music",
        "Easy Listening Music",
        "Light Classical",
        "Serious Classical",
        "Other Music",
        "Weather/meteorology",
        "Finance/Business",
        "Children's programmes",
        "Social Affairs",
        "Religion",
        "Phone In",
        "Travel",
        "Leisure",
        "Jazz Music",
        "Country Music",
        "National Music",
        "Oldies Music",
        "Folk Music",
        "Documentary",
    ];
    NAMES.get(usize::try_from(code).ok()?).copied()
}
