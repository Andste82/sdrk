//! The groups of the fast information channel of DAB as JSON text (golden case `dab/fig`, seed
//! 960, the model of `tests/golden/sdrk_golden/cases/dab.py`), exact text by text: every FIG of
//! the tables with minimum, maximum and random values, the character sets, FIGs without a table
//! and FIGs with an error. The CRC of the blocks of the case `dab/fic` (seed 961).
#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]

use sdrk_proto::bit_fields::{
    Charset, Count, Element, FieldValue, Fields, Kind, Length, Table, parse,
};
use sdrk_proto::crc::crc_bits;
use sdrk_proto::dab::{self, FIB_BYTES, FIB_CRC, FIB_DATA_BYTES};
use sdrk_testkit::Pcg32;
use sdrk_testkit::golden::{self, Array, GoldenCase};

fn bytes<'a>(c: &'a GoldenCase, name: &str) -> &'a [u8] {
    match c.array(name).unwrap() {
        Array::U8(v) => v,
        other => panic!("{name}: u8 expected, got {}", other.dtype()),
    }
}

fn lines(table: &Table, data: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    parse(table, data, &mut |j| {
        out.push(String::from_utf8(j.as_bytes().to_vec()).unwrap());
    });
    out
}

#[test]
fn every_fig_gives_the_texts_of_the_model() {
    let c = golden::load("dab", "fig").unwrap();
    let want = c.params["lines"].as_array().unwrap();
    let (fibs, rest) = bytes(&c, "fibs").as_chunks::<FIB_DATA_BYTES>();
    assert_eq!(rest, &[] as &[u8]);
    assert_eq!(fibs.len(), want.len());
    let mut count = 0;
    for (k, (fib, want)) in fibs.iter().zip(want).enumerate() {
        let want: Vec<&str> = want
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(lines(&dab::FIB, fib), want, "block {k}");
        count += want.len();
    }
    assert!(count > 1000, "{count}");
}

#[test]
fn the_fields_read_every_text_back() {
    let c = golden::load("dab", "fig").unwrap();
    for line in c.params["lines"].as_array().unwrap() {
        for line in line.as_array().unwrap() {
            let text = line.as_str().unwrap();
            let want: serde_json::Value = serde_json::from_str(text).unwrap();
            let want = want.as_object().unwrap();
            let fields = Fields::new(text);
            assert_eq!(fields.clone().count(), want.len(), "{text}");
            for (name, value) in want {
                match value {
                    serde_json::Value::String(s) => {
                        let mut got = String::new();
                        assert!(fields.text(name, &mut |c| got.push(c)), "{name}: {text}");
                        assert_eq!(&got, s, "{text}");
                    }
                    serde_json::Value::Bool(b) => assert_eq!(fields.flag(name), Some(*b)),
                    v => assert_eq!(fields.uint(name).map(u64::from), v.as_u64(), "{text}"),
                }
            }
        }
    }
}

#[test]
fn the_crc_of_a_block_is_the_one_of_annex_e() {
    let c = golden::load("dab", "fic").unwrap();
    for fib in bytes(&c, "fibs").chunks_exact(FIB_BYTES) {
        let bits: Vec<u8> = fib[..FIB_DATA_BYTES]
            .iter()
            .flat_map(|b| (0..8).rev().map(move |k| b >> k & 1))
            .collect();
        let sent = u32::from(u16::from_be_bytes([fib[30], fib[31]]));
        assert_eq!(crc_bits(&FIB_CRC, &bits), sent);
    }
}

/// Random bytes: every text fits a packet and is valid JSON.
#[test]
fn random_blocks_give_valid_texts_that_fit_a_packet() {
    let mut rng = Pcg32::new(962, 0);
    for _ in 0..50_000 {
        let fib: [u8; FIB_DATA_BYTES] = core::array::from_fn(|_| (rng.next_u32() >> 24) as u8);
        for line in lines(&dab::FIB, &fib) {
            assert!(line.len() <= 256, "{line}");
            let v: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert!(v["type"].is_u64() && v["len"].is_u64(), "{line}");
        }
    }
}

static INNER: Table = Table {
    name: "inner",
    elements: &[Element::uint("x", 8)],
};
static EMPTY: Table = Table {
    name: "empty",
    elements: &[],
};

#[test]
fn numbers_names_and_signs() {
    static T: Table = Table {
        name: "t",
        elements: &[
            Element::new("s", 5, Kind::Int),
            Element::new("mode", 3, Kind::Enum(&[(1, "one"), (2, "two")])),
            Element::new("all", 32, Kind::Int),
            Element::new("n", 8, Kind::Uint),
            Element::new(
                "",
                0,
                Kind::Repeat {
                    count: Count::Field("n"),
                    table: &INNER,
                },
            ),
        ],
    };
    assert_eq!(
        lines(&T, &[0b1111_0010, 0xFF, 0xFF, 0xFF, 0xFE, 2, 5, 6]),
        [
            r#"{"s":-2,"mode":"two","all":-2,"n":2,"x":5}"#,
            r#"{"s":-2,"mode":"two","all":-2,"n":2,"x":6}"#
        ]
    );
    assert_eq!(
        lines(&T, &[0b0111_1111, 0, 0, 0, 1, 0]),
        [r#"{"s":15,"mode":7,"all":1,"n":0}"#]
    );
}

#[test]
fn a_wrong_table_ends_with_an_error_and_never_hangs() {
    static LOOP: Table = Table {
        name: "loop",
        elements: &[Element::new("", 0, Kind::Include(&LOOP))],
    };
    static NO_BITS: Table = Table {
        name: "no_bits",
        elements: &[Element::new(
            "",
            0,
            Kind::Repeat {
                count: Count::UntilEnd { stop: None },
                table: &EMPTY,
            },
        )],
    };
    static NO_NAME: Table = Table {
        name: "no_name",
        elements: &[Element::new("b", 0, Kind::Bytes(Length::Field("n")))],
    };
    static WIDE: Table = Table {
        name: "wide",
        elements: &[Element::uint("b", 33)],
    };
    for t in [&LOOP, &NO_BITS, &NO_NAME, &WIDE] {
        assert_eq!(
            lines(t, &[0xAB]),
            [r#"{"raw":"ab","error":"table"}"#],
            "{}",
            t.name
        );
    }
}

#[test]
fn bytes_that_do_not_fit_are_cut_and_reported() {
    static LONG: Table = Table {
        name: "long",
        elements: &[Element::new("b", 0, Kind::Bytes(Length::Rest))],
    };
    let out = lines(&LONG, &[0x5A; 200]);
    assert_eq!(out.len(), 1);
    assert!(out[0].len() <= 256);
    assert!(out[0].ends_with(r#"5a","error":"too_long"}"#), "{}", out[0]);
}

#[test]
fn character_sets_replace_what_they_do_not_define() {
    let text = |set: Charset, b: &[u8]| {
        let mut s = String::new();
        set.chars(b, &mut |c| s.push(c));
        s
    };
    // A surrogate and an odd byte.
    assert_eq!(text(Charset::Ucs2, &[0xD8, 0, 0, 0x42]), "\u{FFFD}B");
    assert_eq!(text(Charset::Ucs2, &[0, 0x42, 7]), "B\u{FFFD}");
    assert_eq!(text(Charset::Utf8, &[0x41, 0xFF, 0x42]), "A\u{FFFD}B");
    assert_eq!(
        text(Charset::Bytes(&dab::EBU_LATIN), &[0, 0x41, 0]),
        "\u{FFFD}A"
    );
}

#[test]
fn fields_of_a_broken_object_end() {
    for broken in [
        "",
        "{",
        "{}",
        "{\"a\"",
        "{\"a\":",
        "{\"a\":1",
        "{\"a\":\"x",
        "a",
    ] {
        assert_eq!(Fields::new(broken).count(), 0, "{broken}");
    }
    assert_eq!(
        Fields::new(r#"{"a":"x"}"#).get("a"),
        Some(FieldValue::Text("x"))
    );
}
