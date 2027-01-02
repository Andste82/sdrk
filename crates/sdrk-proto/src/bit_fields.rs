//! Bit fields described by a table and written as JSON text: a [`Table`] lists the elements of a
//! message in their order, [`parse`] walks over the bytes (the most significant bit first) and
//! gives one flat JSON object per parsed element, [`Fields`] reads such an object back.
//!
//! The tables are `const` data of the protocol modules (for example [`crate::dab::FIB`]), so a
//! new message needs a table and no code.
//!
//! **Objects.** An item of the innermost [`Kind::Repeat`] gives one object; it also holds the
//! fields of the levels around it, so every object can be read alone. A repetition without items
//! gives one object with the fields around it. An object has at most
//! [`JsonBuf::CAPACITY`] bytes, the payload of a packet.
//!
//! **Nothing is dropped.** A value without a case of a [`Kind::Switch`] and bytes behind the last
//! element of a [`Kind::Nested`] give the field `raw` (hexadecimal). An element that ends
//! before its last bit gives `raw` with its bytes and `error`, and the walk goes on behind the
//! [`Kind::Nested`] around it.
//!
//! ```
//! use sdrk_proto::bit_fields::{Count, Element, Fields, Kind, Table, parse};
//!
//! static ITEM: Table = Table {
//!     name: "item",
//!     elements: &[Element::uint("id", 6), Element::uint("start", 10)],
//! };
//! static LIST: Table = Table {
//!     name: "list",
//!     elements: &[
//!         Element::uint("version", 8),
//!         Element::new("items", 0, Kind::Repeat { count: Count::UntilEnd { stop: None }, table: &ITEM }),
//!     ],
//! };
//! let mut lines = Vec::new();
//! parse(&LIST, &[7, 0x04, 0x02, 0x08, 0x03], &mut |json| {
//!     lines.push(String::from_utf8_lossy(json.as_bytes()).into_owned());
//! });
//! assert_eq!(lines, [r#"{"version":7,"id":1,"start":2}"#, r#"{"version":7,"id":2,"start":3}"#]);
//! assert_eq!(Fields::new(&lines[1]).uint("start"), Some(3));
//! ```

use core::fmt::Write as _;

use crate::sensors::JsonBuf;

/// The deepest nesting of tables that [`parse`] follows.
pub const DEPTH_MAX: usize = 12;
/// The most values that [`parse`] keeps for the references by name.
const VALUES_MAX: usize = 32;
/// Room kept at the end of an object for `"error"` and the closing brace.
const TAIL_ROOM: usize = 32;

/// A description table: the elements of a message or of a part of it, in their order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Table {
    /// The name of the table (not written).
    pub name: &'static str,
    /// The elements in their order. Nothing follows a [`Kind::Repeat`] in the same table.
    pub elements: &'static [Element],
}

/// The tables that a flow can name, in the order of [`TABLE_NAMES`]. A protocol adds its table
/// here; its name starts with that of the protocol.
///
/// ```
/// use sdrk_proto::bit_fields::{TABLES, TABLE_NAMES};
/// assert!(TABLES.iter().map(|t| t.name).eq(TABLE_NAMES.iter().copied()));
/// ```
pub const TABLES: &[&Table] = &[&crate::dab::FIB];

/// The names of [`TABLES`].
pub const TABLE_NAMES: &[&str] = &["dab_fib"];

/// One element of a [`Table`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Element {
    /// The name of the field in the JSON text, and the name other elements refer to. Not written
    /// for the kinds that hold a table.
    pub name: &'static str,
    /// The number of bits of a number (1 to 32); 0 for every other kind.
    pub bits: u32,
    /// What the bits are.
    pub kind: Kind,
}

impl Element {
    /// An element.
    pub const fn new(name: &'static str, bits: u32, kind: Kind) -> Self {
        Self { name, bits, kind }
    }

    /// An unsigned number.
    pub const fn uint(name: &'static str, bits: u32) -> Self {
        Self::new(name, bits, Kind::Uint)
    }

    /// Reserved bits ([`Kind::Reserved`]).
    pub const fn reserved(name: &'static str, bits: u32) -> Self {
        Self::new(name, bits, Kind::Reserved)
    }

    /// One bit as `true` or `false`.
    pub const fn flag(name: &'static str) -> Self {
        Self::new(name, 1, Kind::Bool)
    }
}

/// The kind of an [`Element`]. `on`, `when` and the lengths name an element before this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kind {
    /// An unsigned number.
    Uint,
    /// A number in two's complement.
    Int,
    /// `true` unless all bits are zero.
    Bool,
    /// An unsigned number that is zero today: written only when it is not.
    Reserved,
    /// A number with names; one without a name is written as a number.
    Enum(&'static [(u32, &'static str)]),
    /// Bytes in hexadecimal.
    Bytes(Length),
    /// Text in a character set, without the zeros at its end.
    Text {
        /// The character set.
        charset: Charset,
        /// The length in bytes.
        length: Length,
    },
    /// The elements of a table in this place.
    Include(&'static Table),
    /// A table that is there when the element `when` is not zero.
    Optional {
        /// The element that tells.
        when: &'static str,
        /// The table.
        table: &'static Table,
    },
    /// The table of the value of the element `on`.
    Switch {
        /// The element that selects.
        on: &'static str,
        /// The values with their tables.
        cases: &'static [(u32, &'static Table)],
        /// The table of every other value; `None`: the rest of the bytes as `raw`.
        other: Option<&'static Table>,
    },
    /// A table that occupies a number of bytes of its own.
    Nested {
        /// The length in bytes.
        length: Length,
        /// The table.
        table: &'static Table,
    },
    /// A table that repeats.
    Repeat {
        /// How often.
        count: Count,
        /// The table of an item.
        table: &'static Table,
    },
}

/// A length in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Length {
    /// A number of bytes.
    Fixed(usize),
    /// The value of an element.
    Field(&'static str),
    /// All bytes that are left.
    Rest,
}

/// The number of items of a [`Kind::Repeat`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Count {
    /// The value of an element.
    Field(&'static str),
    /// Until the bytes end.
    UntilEnd {
        /// A byte in the place of the first byte of an item that ends the repetition.
        stop: Option<u8>,
    },
}

/// A character set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Charset {
    /// One byte per character: its code point in the table, 0 for a code that is not defined.
    Bytes(&'static [u16; 256]),
    /// Two bytes per character, the high one first (the basic multilingual plane).
    Ucs2,
    /// UTF-8.
    Utf8,
}

impl Charset {
    /// Calls `put` with every character of `bytes`, without the zeros at the end. What is not
    /// defined becomes U+FFFD.
    ///
    /// ```
    /// use sdrk_proto::bit_fields::Charset;
    /// let mut text = String::new();
    /// Charset::Ucs2.chars(&[0x00, 0x41, 0x20, 0xAC, 0, 0], &mut |c| text.push(c));
    /// assert_eq!(text, "A\u{20AC}");
    /// ```
    pub fn chars(self, bytes: &[u8], put: &mut dyn FnMut(char)) {
        const UNKNOWN: char = char::REPLACEMENT_CHARACTER;
        let code = |v: u32| char::from_u32(v).filter(|&c| c != '\0').unwrap_or(UNKNOWN);
        let trim = |b: &[u8], width: usize| {
            let zeros = b
                .rchunks(width)
                .take_while(|c| c.iter().all(|&v| v == 0))
                .count();
            b.len().saturating_sub(zeros.saturating_mul(width))
        };
        match self {
            Self::Bytes(table) => {
                let text = bytes.get(..trim(bytes, 1)).unwrap_or_default();
                for &b in text {
                    put(code(u32::from(
                        table.get(usize::from(b)).copied().unwrap_or(0),
                    )));
                }
            }
            Self::Ucs2 => {
                let (pairs, rest) = bytes.as_chunks::<2>();
                let all = pairs.as_flattened();
                let text = all.get(..trim(all, 2)).unwrap_or_default();
                for c in text.as_chunks::<2>().0 {
                    put(code(u32::from(u16::from_be_bytes(*c))));
                }
                if rest.iter().any(|&b| b != 0) {
                    put(UNKNOWN);
                }
            }
            Self::Utf8 => {
                let text = bytes.get(..trim(bytes, 1)).unwrap_or_default();
                for chunk in text.utf8_chunks() {
                    chunk.valid().chars().for_each(|c| put(code(u32::from(c))));
                    if !chunk.invalid().is_empty() {
                        put(UNKNOWN);
                    }
                }
            }
        }
    }
}

/// Why an element could not be read.
#[derive(Clone, Copy)]
enum Fault {
    /// The bytes end before the element.
    Truncated,
    /// A length goes beyond the bytes around it.
    Length,
    /// The object does not fit.
    TooLong,
    /// A table that refers to a missing element or nests too deep.
    Table,
}

impl Fault {
    const fn text(self) -> &'static str {
        match self {
            Self::Truncated => "truncated",
            Self::Length => "length",
            Self::TooLong => "too_long",
            Self::Table => "table",
        }
    }
}

/// The position in the bytes, in bits.
#[derive(Clone, Copy)]
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    /// The bytes from the one that holds the next bit.
    fn rest(&self) -> &'a [u8] {
        self.data.get(self.pos / 8..).unwrap_or_default()
    }

    fn uint(&mut self, bits: u32) -> Result<u32, Fault> {
        if bits == 0 || bits > 32 {
            return Err(Fault::Table);
        }
        if self.bits_left() < bits as usize {
            return Err(Fault::Truncated);
        }
        let mut v = 0u64;
        for i in self.pos..self.pos + bits as usize {
            let byte = self.data.get(i / 8).copied().unwrap_or(0);
            v = v << 1 | u64::from(byte >> (7 - i % 8) & 1);
        }
        self.pos += bits as usize;
        u32::try_from(v).map_err(|_| Fault::Table)
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], Fault> {
        let b = self.rest().get(..n).ok_or(Fault::Truncated)?;
        self.pos = (self.pos / 8 + n) * 8;
        Ok(b)
    }
}

/// The walk over the bytes: the object written so far and the values for the references.
struct Walk<'e> {
    json: JsonBuf,
    values: [(&'static str, u32); VALUES_MAX],
    used: usize,
    emit: &'e mut dyn FnMut(&JsonBuf),
}

impl Walk<'_> {
    fn mark(&self) -> (usize, usize) {
        (self.json.len(), self.used)
    }

    fn back(&mut self, mark: (usize, usize)) {
        self.json.truncate(mark.0);
        self.used = mark.1;
    }

    fn value(&self, name: &str) -> Result<u32, Fault> {
        let seen = self.values.get(..self.used).ok_or(Fault::Table)?;
        let hit = seen.iter().rev().find(|v| v.0 == name);
        hit.map(|v| v.1).ok_or(Fault::Table)
    }

    fn keep(&mut self, name: &'static str, v: u32) -> Result<(), Fault> {
        *self.values.get_mut(self.used).ok_or(Fault::Table)? = (name, v);
        self.used += 1;
        Ok(())
    }

    fn length(&self, length: Length, at: &Cursor<'_>) -> Result<usize, Fault> {
        match length {
            Length::Fixed(n) => Ok(n),
            Length::Field(name) => Ok(self.value(name)? as usize),
            Length::Rest => Ok(at.rest().len()),
        }
    }

    /// Writes `,"name":` and the value, with room left for the end of the object.
    fn field(&mut self, name: &str, value: core::fmt::Arguments<'_>) -> Result<(), Fault> {
        let sep = if self.json.len() > 1 { "," } else { "" };
        write!(self.json, "{sep}\"{name}\":{value}").map_err(|_| Fault::TooLong)?;
        self.room()
    }

    fn room(&self) -> Result<(), Fault> {
        if self.json.len() + TAIL_ROOM > JsonBuf::CAPACITY {
            return Err(Fault::TooLong);
        }
        Ok(())
    }

    fn hex(&mut self, name: &str, bytes: &[u8]) -> Result<(), Fault> {
        self.field(name, format_args!("\""))?;
        for b in bytes {
            write!(self.json, "{b:02x}").map_err(|_| Fault::TooLong)?;
        }
        self.json.write_char('"').map_err(|_| Fault::TooLong)?;
        self.room()
    }

    fn text(&mut self, name: &str, charset: Charset, bytes: &[u8]) -> Result<(), Fault> {
        self.field(name, format_args!("\""))?;
        let mut ok = Ok(());
        let json = &mut self.json;
        charset.chars(bytes, &mut |c| {
            if ok.is_ok() {
                ok = crate::sensors::write_escaped_char(json, c);
            }
        });
        ok.and_then(|()| self.json.write_char('"'))
            .map_err(|_| Fault::TooLong)?;
        self.room()
    }

    /// Ends the object and gives it.
    fn emit(&mut self) {
        if self.json.len() > 1 && self.json.write_char('}').is_ok() {
            (self.emit)(&self.json);
        }
    }

    /// Gives the object of a part that could not be read: the fields up to `mark`, the bytes as far as they fit and the reason.
    fn emit_fault(&mut self, mark: (usize, usize), bytes: &[u8], fault: Fault) {
        self.back(mark);
        let room = JsonBuf::CAPACITY.saturating_sub(self.json.len() + TAIL_ROOM + 9) / 2;
        let shown = bytes.get(..room).unwrap_or(bytes);
        if self.hex("raw", shown).is_err() {
            // Not even an empty `raw` fits behind the fields around it.
            self.back(mark);
        }
        let _ = write!(self.json, ",\"error\":\"{}\"", fault.text());
        self.emit();
        self.back(mark);
    }

    /// Walks over a table; true when the objects of a repetition have been given, so that the
    /// fields of this table are in them.
    fn table(&mut self, t: &Table, at: &mut Cursor<'_>, depth: usize) -> Result<bool, Fault> {
        if depth == 0 {
            return Err(Fault::Table);
        }
        let mut given = false;
        for e in t.elements {
            given |= self.element(e, at, depth)?;
        }
        Ok(given)
    }

    fn element(&mut self, e: &Element, at: &mut Cursor<'_>, depth: usize) -> Result<bool, Fault> {
        match e.kind {
            Kind::Uint | Kind::Int | Kind::Bool | Kind::Reserved | Kind::Enum(_) => {
                self.number(e, at)?;
                Ok(false)
            }
            Kind::Bytes(length) => {
                let n = self.length(length, at)?;
                self.hex(e.name, at.bytes(n)?)?;
                Ok(false)
            }
            Kind::Text { charset, length } => {
                let n = self.length(length, at)?;
                self.text(e.name, charset, at.bytes(n)?)?;
                Ok(false)
            }
            Kind::Include(table) => self.table(table, at, depth - 1),
            Kind::Optional { when, table } => {
                if self.value(when)? == 0 {
                    return Ok(false);
                }
                self.table(table, at, depth - 1)
            }
            Kind::Switch { on, cases, other } => {
                let v = self.value(on)?;
                if let Some(table) = cases.iter().find(|c| c.0 == v).map(|c| c.1).or(other) {
                    self.table(table, at, depth - 1)
                } else {
                    let n = at.rest().len();
                    self.hex("raw", at.bytes(n)?)?;
                    Ok(false)
                }
            }
            Kind::Nested { length, table } => self.nested(length, table, at, depth),
            Kind::Repeat { count, table } => self.repeat(count, table, at, depth),
        }
    }

    fn number(&mut self, e: &Element, at: &mut Cursor<'_>) -> Result<(), Fault> {
        let v = at.uint(e.bits)?;
        self.keep(e.name, v)?;
        match e.kind {
            Kind::Int => {
                let shift = 32 - e.bits;
                let signed = (v << shift).cast_signed() >> shift;
                self.field(e.name, format_args!("{signed}"))
            }
            Kind::Bool => self.field(e.name, format_args!("{}", v != 0)),
            Kind::Reserved if v == 0 => Ok(()),
            Kind::Enum(names) => match names.iter().find(|n| n.0 == v) {
                Some(n) => self.field(e.name, format_args!("\"{}\"", n.1)),
                None => self.field(e.name, format_args!("{v}")),
            },
            _ => self.field(e.name, format_args!("{v}")),
        }
    }

    fn nested(
        &mut self,
        length: Length,
        table: &Table,
        at: &mut Cursor<'_>,
        depth: usize,
    ) -> Result<bool, Fault> {
        let n = self.length(length, at)?;
        let rest = at.rest();
        let mark = self.mark();
        let Some(data) = rest.get(..n) else {
            at.pos = at.data.len() * 8;
            self.emit_fault(mark, rest, Fault::Length);
            return Ok(true);
        };
        at.bytes(n)?;
        let mut inner = Cursor { data, pos: 0 };
        let given = match self.table(table, &mut inner, depth - 1) {
            Ok(given) => given,
            Err(fault) => {
                self.emit_fault(mark, data, fault);
                return Ok(true);
            }
        };
        let behind = inner.data.get(inner.pos.div_ceil(8)..).unwrap_or_default();
        if behind.is_empty() {
            return Ok(given);
        }
        if given {
            self.back(mark);
        }
        if let Err(fault) = self.hex("raw", behind) {
            self.emit_fault(mark, data, fault);
            return Ok(true);
        }
        if given {
            self.emit();
            self.back(mark);
        }
        Ok(given)
    }

    fn repeat(
        &mut self,
        count: Count,
        table: &Table,
        at: &mut Cursor<'_>,
        depth: usize,
    ) -> Result<bool, Fault> {
        let (items, stop) = match count {
            Count::Field(name) => (self.value(name)? as usize, None),
            Count::UntilEnd { stop } => (usize::MAX, stop),
        };
        let until_end = matches!(count, Count::UntilEnd { .. });
        let mark = self.mark();
        let mut given = false;
        for _ in 0..items {
            let rest = at.rest();
            if until_end && (rest.is_empty() || (stop.is_some() && rest.first().copied() == stop)) {
                at.pos = at.data.len() * 8;
                break;
            }
            let before = at.pos;
            let item = self.table(table, at, depth - 1);
            given = true;
            match item {
                Ok(true) => {}
                Ok(false) if at.pos > before => self.emit(),
                // An item without bits would repeat for ever.
                Ok(false) => return Err(Fault::Table),
                Err(fault) => {
                    at.pos = at.data.len() * 8;
                    self.emit_fault(mark, rest, fault);
                    break;
                }
            }
            self.back(mark);
        }
        Ok(given)
    }
}

/// Reads `data` by `table` and calls `emit` with every JSON object, in the order of the bytes
/// (see the module).
///
/// ```
/// use sdrk_proto::bit_fields::parse;
/// use sdrk_proto::dab;
/// // FIG 1/1: the label of the service 0xD210; then the end marker and the padding.
/// let mut fib = [0u8; 30];
/// fib[..4].copy_from_slice(&[0x35, 0x01, 0xD2, 0x10]);
/// fib[4..20].copy_from_slice(b"Radio 1         ");
/// fib[20..23].copy_from_slice(&[0xFE, 0x00, 0xFF]);
/// let mut lines = Vec::new();
/// parse(&dab::FIB, &fib, &mut |j| lines.push(String::from_utf8_lossy(j.as_bytes()).into_owned()));
/// assert_eq!(lines.len(), 1);
/// assert!(lines[0].contains(r#""sid":53776,"label":"Radio 1         ""#));
/// ```
pub fn parse(table: &Table, data: &[u8], emit: &mut dyn FnMut(&JsonBuf)) {
    let mut walk = Walk {
        json: JsonBuf::new(),
        values: [("", 0); VALUES_MAX],
        used: 0,
        emit,
    };
    if walk.json.write_char('{').is_err() {
        return;
    }
    let mark = walk.mark();
    let mut at = Cursor { data, pos: 0 };
    match walk.table(table, &mut at, DEPTH_MAX) {
        Ok(true) => {}
        Ok(false) => walk.emit(),
        Err(fault) => walk.emit_fault(mark, data, fault),
    }
}

/// The fields of a flat JSON object as [`parse`] writes it, in their order: the name and the text
/// of the value (a string without its quotation marks, its escapes kept).
///
/// ```
/// use sdrk_proto::bit_fields::Fields;
/// let f = Fields::new(r#"{"id":7,"on":true,"label":"a \"b\""}"#);
/// assert_eq!((f.uint("id"), f.flag("on"), f.uint("label")), (Some(7), Some(true), None));
/// let mut label = String::new();
/// assert!(f.text("label", &mut |c| label.push(c)));
/// assert_eq!(label, "a \"b\"");
/// assert_eq!(f.count(), 3);
/// ```
#[derive(Debug, Clone)]
pub struct Fields<'a> {
    rest: &'a str,
}

/// The value of a field of [`Fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldValue<'a> {
    /// A number, `true` or `false`.
    Plain(&'a str),
    /// A string between its quotation marks, its escapes kept.
    Text(&'a str),
}

impl<'a> Fields<'a> {
    /// The fields of `object`.
    pub fn new(object: &'a str) -> Self {
        Self {
            rest: object.strip_prefix('{').unwrap_or_default(),
        }
    }

    /// The value of the field `name`.
    pub fn get(&self, name: &str) -> Option<FieldValue<'a>> {
        let mut fields = self.clone();
        fields.find(|f| f.0 == name).map(|f| f.1)
    }

    /// The field `name` as an unsigned number.
    pub fn uint(&self, name: &str) -> Option<u32> {
        match self.get(name)? {
            FieldValue::Plain(v) => v.parse().ok(),
            FieldValue::Text(_) => None,
        }
    }

    /// The field `name` as a flag.
    pub fn flag(&self, name: &str) -> Option<bool> {
        match self.get(name)? {
            FieldValue::Plain(v) => v.parse().ok(),
            FieldValue::Text(_) => None,
        }
    }

    /// Calls `put` with every character of the string `name`; false when it is no string.
    pub fn text(&self, name: &str, put: &mut dyn FnMut(char)) -> bool {
        let Some(FieldValue::Text(v)) = self.get(name) else {
            return false;
        };
        let mut chars = v.chars();
        while let Some(c) = chars.next() {
            if c != '\\' {
                put(c);
                continue;
            }
            match chars.next() {
                Some('u') => {
                    let code =
                        (0..4).try_fold(0, |v, _| chars.next()?.to_digit(16).map(|d| v << 4 | d));
                    put(code
                        .and_then(char::from_u32)
                        .unwrap_or(char::REPLACEMENT_CHARACTER));
                }
                Some(c) => put(c),
                None => {}
            }
        }
        true
    }

    /// Cuts a string off the front of `text` behind its opening quotation mark.
    fn string(text: &'a str) -> Option<(&'a str, &'a str)> {
        let mut escaped = false;
        let end = text.bytes().position(|b| {
            let end = b == b'"' && !escaped;
            escaped = b == b'\\' && !escaped;
            end
        })?;
        Some((text.get(..end)?, text.get(end + 1..)?))
    }

    fn cut(text: &'a str) -> Option<(&'a str, FieldValue<'a>, &'a str)> {
        let (name, rest) = Self::string(text.strip_prefix('"')?)?;
        let rest = rest.strip_prefix(':')?;
        let (value, rest) = if let Some(s) = rest.strip_prefix('"') {
            let (v, rest) = Self::string(s)?;
            (FieldValue::Text(v), rest)
        } else {
            let (v, rest) = rest.split_at_checked(rest.find([',', '}'])?)?;
            (FieldValue::Plain(v), rest)
        };
        Some((name, value, rest.strip_prefix(',').unwrap_or_default()))
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = (&'a str, FieldValue<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        let (name, value, rest) = Self::cut(self.rest)?;
        self.rest = rest;
        Some((name, value))
    }
}
