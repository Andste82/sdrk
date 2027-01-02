//! The writer of bit fields by the description tables of `sdrk_proto::bit_fields`, the inverse of
//! `parse`: from the fields of a message to its bytes. The tests of the FIG tables and
//! [`EnsembleSource`](crate::dab::EnsembleSource) build the groups of a DAB ensemble with it.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "the writer of the tests stops at a field that does not fit its table"
)]

use std::collections::BTreeMap;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use sdrk_proto::bit_fields::{Charset, Count, Kind, Length, Table};

/// The value of a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    /// A number or a flag.
    Uint(u32),
    /// Bytes, or what no table describes (the field `raw`).
    Bytes(Vec<u8>),
    /// Text, before its conversion to the character set.
    Text(String),
}

/// The fields of a table and the items of its repetition.
///
/// ```
/// use sdrk_proto::bit_fields::{Element, Table};
/// use sdrk_suite::dab_fig::Node;
/// static T: Table = Table { name: "t", elements: &[Element::uint("a", 4), Element::uint("b", 12)] };
/// assert_eq!(Node::new().uint("a", 1).uint("b", 0x234).encode(&T), [0x12, 0x34]);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Node {
    /// The fields by name. Lengths and counts are computed; what is missing is 0.
    pub fields: BTreeMap<String, Value>,
    /// The items.
    pub items: Vec<Node>,
}

impl Node {
    /// No fields.
    pub fn new() -> Self {
        Self::default()
    }

    /// With the number `name`.
    #[must_use]
    pub fn uint(mut self, name: &str, v: u32) -> Self {
        self.fields.insert(name.to_string(), Value::Uint(v));
        self
    }

    /// With the text `name`.
    #[must_use]
    pub fn text(mut self, name: &str, v: &str) -> Self {
        let v = Value::Text(v.to_string());
        self.fields.insert(name.to_string(), v);
        self
    }

    /// With the bytes `name`.
    #[must_use]
    pub fn bytes(mut self, name: &str, v: &[u8]) -> Self {
        self.fields
            .insert(name.to_string(), Value::Bytes(v.to_vec()));
        self
    }

    /// With the item `item`.
    #[must_use]
    pub fn item(mut self, item: Self) -> Self {
        self.items.push(item);
        self
    }

    fn bytes_of(&self, name: &str) -> Vec<u8> {
        match self.fields.get(name) {
            Some(Value::Bytes(v)) => v.clone(),
            None => Vec::new(),
            Some(_) => panic!("{name}: bytes"),
        }
    }

    /// The bytes of the message by `table`.
    ///
    /// # Panics
    /// When a field does not fit its element or the bits do not fill their last byte.
    pub fn encode(&self, table: &Table) -> Vec<u8> {
        let mut w = Writer::default();
        w.table(table, self);
        w.into_bytes()
    }
}

/// A number that is written: its name, its value, its first bit and its bits.
struct Number {
    name: &'static str,
    value: u32,
    at: usize,
    bits: u32,
}

/// The bits, and the numbers for the references by name.
#[derive(Default)]
struct Writer {
    bits: Vec<bool>,
    numbers: Vec<Number>,
}

impl Writer {
    fn into_bytes(self) -> Vec<u8> {
        assert!(self.bits.len().is_multiple_of(8), "whole bytes");
        let byte = |c: &[bool]| c.iter().fold(0, |v, &b| v << 1 | u8::from(b));
        self.bits.chunks(8).map(byte).collect()
    }

    fn number(&mut self, name: &'static str, value: u32, bits: u32) {
        assert!(bits == 32 || value >> bits == 0, "{name}: {value}");
        let at = self.bits.len();
        self.bits
            .extend((0..bits).rev().map(|i| value >> i & 1 == 1));
        self.numbers.push(Number {
            name,
            value,
            at,
            bits,
        });
    }

    fn put(&mut self, bytes: &[u8]) {
        assert!(self.bits.len().is_multiple_of(8), "bytes at a byte");
        for &b in bytes {
            self.bits.extend((0..8).rev().map(|i| b >> i & 1 == 1));
        }
    }

    fn last(&mut self, name: &str) -> &mut Number {
        let mut numbers = self.numbers.iter_mut().rev();
        numbers.find(|n| n.name == name).expect("a field before it")
    }

    /// Writes `value` into the number `name`, a length or a count that is known only now.
    fn patch(&mut self, name: &str, value: usize) {
        let n = self.last(name);
        let value = u32::try_from(value).expect("a length");
        assert!(value >> n.bits == 0, "{name}: {value}");
        n.value = value;
        let (at, bits) = (n.at, n.bits);
        for i in 0..bits {
            self.bits[at + i as usize] = value >> (bits - 1 - i) & 1 == 1;
        }
    }

    fn table(&mut self, table: &Table, node: &Node) {
        for e in table.elements {
            match e.kind {
                Kind::Uint | Kind::Bool | Kind::Reserved => {
                    let value = match node.fields.get(e.name) {
                        Some(Value::Uint(v)) => *v,
                        None => 0,
                        Some(_) => panic!("{}: a number", e.name),
                    };
                    self.number(e.name, value, e.bits);
                }
                Kind::Bytes(length) => {
                    let bytes = node.bytes_of(e.name);
                    self.sized(length, &bytes);
                }
                Kind::Text { charset, length } => {
                    let Some(Value::Text(text)) = node.fields.get(e.name) else {
                        panic!("{}: a text", e.name);
                    };
                    self.sized(length, &encode_text(charset, text));
                }
                Kind::Include(table) => self.table(table, node),
                Kind::Optional { when, table } => {
                    if self.last(when).value != 0 {
                        self.table(table, node);
                    }
                }
                Kind::Switch { on, cases, other } => {
                    let v = self.last(on).value;
                    match cases.iter().find(|c| c.0 == v).map(|c| c.1).or(other) {
                        Some(table) => self.table(table, node),
                        None => self.put(&node.bytes_of("raw")),
                    }
                }
                Kind::Nested { length, table } => {
                    let start = self.bits.len();
                    self.table(table, node);
                    let n = (self.bits.len() - start) / 8;
                    match length {
                        Length::Field(name) => self.patch(name, n),
                        Length::Fixed(m) => assert_eq!(n, m),
                        Length::Rest => {}
                    }
                }
                Kind::Repeat { count, table } => {
                    for item in &node.items {
                        self.table(table, item);
                    }
                    // The items have no number of this name.
                    if let Count::Field(name) = count {
                        self.patch(name, node.items.len());
                    }
                }
                _ => panic!("{}: no table of the suite has this kind", e.name),
            }
        }
    }

    fn sized(&mut self, length: Length, bytes: &[u8]) {
        match length {
            Length::Fixed(n) => {
                assert!(bytes.len() <= n, "{} bytes in {n}", bytes.len());
                self.put(bytes);
                self.put(&vec![0; n - bytes.len()]);
            }
            Length::Field(name) => {
                self.put(bytes);
                self.patch(name, bytes.len());
            }
            Length::Rest => self.put(bytes),
        }
    }
}

/// `text` in `charset`.
///
/// # Panics
/// For a character that the set does not have.
pub fn encode_text(charset: Charset, text: &str) -> Vec<u8> {
    match charset {
        Charset::Bytes(table) => text
            .chars()
            .map(|c| {
                let code = table.iter().position(|&v| u32::from(v) == u32::from(c));
                code.and_then(|c| u8::try_from(c).ok())
                    .unwrap_or_else(|| panic!("{c} is not in the character set"))
            })
            .collect(),
        Charset::Ucs2 => text.encode_utf16().flat_map(u16::to_be_bytes).collect(),
        Charset::Utf8 => text.as_bytes().to_vec(),
        _ => panic!("an unknown character set"),
    }
}
