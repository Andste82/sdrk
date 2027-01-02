//! The JSON forms of the structured parameters (`ParamKind::Structured`).

use sdrk_blocks::{CarrierRange, Counter, FrameField, FrameSegment, Lcg, ParamShape, Permutation};
use sdrk_kernels::C32;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::params::ParamIssue;

/// The value of a structured parameter.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Structured {
    Segments(Vec<FrameSegment>),
    Ranges(Vec<CarrierRange>),
    Permutation(PermutationSpec),
    Complex(Vec<C32>),
    Fields(Vec<FieldSpec>),
    Counters(Vec<CounterSpec>),
}

/// A [`FrameField`] that owns its name.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FieldSpec {
    name: String,
    offset: u32,
    length: u32,
    #[serde(default = "one")]
    every: u32,
}

fn one() -> u32 {
    1
}

impl FieldSpec {
    pub(crate) fn view(&self) -> FrameField<'_> {
        FrameField {
            name: &self.name,
            offset: self.offset as usize,
            length: self.length as usize,
            every: self.every,
        }
    }
}

/// A [`Counter`] that owns its name.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CounterSpec {
    name: String,
    modulo: u32,
}

impl CounterSpec {
    pub(crate) fn view(&self) -> Counter<'_> {
        Counter {
            name: &self.name,
            modulo: self.modulo,
        }
    }
}

/// A [`Permutation`] that owns its table.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PermutationSpec {
    None,
    BitReverse,
    Table(Vec<u16>),
    Lcg(Lcg),
}

impl PermutationSpec {
    pub(crate) fn view(&self) -> Permutation<'_> {
        match self {
            Self::None => Permutation::None,
            Self::BitReverse => Permutation::BitReverse,
            Self::Table(t) => Permutation::Table(t),
            Self::Lcg(g) => Permutation::Lcg(*g),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentForm {
    len: u32,
    keep: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LcgForm {
    a: u32,
    c: u32,
    modulus: u32,
    keep_min: u32,
    keep_max: u32,
    skip: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "lowercase")]
enum PermutationForm {
    Table(Vec<u16>),
    Lcg(LcgForm),
}

fn read<T: DeserializeOwned>(value: &Value) -> Result<T, ParamIssue> {
    serde_json::from_value(value.clone()).map_err(|e| ParamIssue::Invalid(e.to_string()))
}

/// Reads a list of objects; `serde` alone also takes an item as the array of its values.
fn objects<T: DeserializeOwned>(list: &[Value]) -> Result<Vec<T>, ParamIssue> {
    list.iter()
        .map(|item| match item {
            Value::Object(_) => read(item),
            _ => Err(ParamIssue::Invalid("an item is an object".into())),
        })
        .collect()
}

/// Reads the JSON value of a parameter of `shape`.
pub(crate) fn parse(shape: ParamShape, value: &Value) -> Result<Structured, ParamIssue> {
    match (shape, value) {
        (ParamShape::FrameSegments, Value::Array(_)) => {
            let list: Vec<SegmentForm> = read(value)?;
            Ok(Structured::Segments(
                list.iter()
                    .map(|s| FrameSegment {
                        len: s.len,
                        keep: s.keep,
                    })
                    .collect(),
            ))
        }
        (ParamShape::CarrierRanges, Value::Array(_)) => {
            let list: Vec<[i32; 2]> = read(value)?;
            Ok(Structured::Ranges(
                list.iter()
                    .map(|&[first, last]| CarrierRange { first, last })
                    .collect(),
            ))
        }
        (ParamShape::ComplexValues, Value::Array(_)) => {
            let list: Vec<[f32; 2]> = read(value)?;
            Ok(Structured::Complex(
                list.iter().map(|&[re, im]| C32::new(re, im)).collect(),
            ))
        }
        (ParamShape::FrameFields, Value::Array(l)) => Ok(Structured::Fields(objects(l)?)),
        (ParamShape::Counters, Value::Array(l)) => Ok(Structured::Counters(objects(l)?)),
        (
            ParamShape::FrameSegments
            | ParamShape::CarrierRanges
            | ParamShape::ComplexValues
            | ParamShape::FrameFields
            | ParamShape::Counters,
            _,
        ) => Err(ParamIssue::WrongType("an array")),
        (ParamShape::Permutation, Value::String(s)) => match s.as_str() {
            "none" => Ok(Structured::Permutation(PermutationSpec::None)),
            "bit_reverse" => Ok(Structured::Permutation(PermutationSpec::BitReverse)),
            _ => Err(ParamIssue::Invalid(format!(
                "`{s}` is not one of: none, bit_reverse; a table or an lcg is an object"
            ))),
        },
        (ParamShape::Permutation, Value::Object(_)) => {
            Ok(Structured::Permutation(match read(value)? {
                PermutationForm::Table(t) => PermutationSpec::Table(t),
                PermutationForm::Lcg(g) => PermutationSpec::Lcg(Lcg {
                    a: g.a,
                    c: g.c,
                    modulus: g.modulus,
                    keep_min: g.keep_min,
                    keep_max: g.keep_max,
                    skip: g.skip,
                }),
            }))
        }
        (ParamShape::Permutation, _) => Err(ParamIssue::WrongType("a string or an object")),
        _ => Err(ParamIssue::WrongType("a supported value")),
    }
}

/// The JSON Schema of the parameters of `shape`, without the description.
#[allow(
    clippy::large_stack_frames,
    clippy::too_many_lines,
    reason = "clippy counts every temporary of `json!` separately; the forms of all shapes in one place"
)]
pub(crate) fn schema(shape: ParamShape) -> Value {
    let whole = |max: u32| json!({ "type": "integer", "minimum": 0, "maximum": max });
    match shape {
        ParamShape::FrameSegments => json!({
            "type": "array",
            "default": [],
            "items": {
                "type": "object",
                "additionalProperties": false,
                "required": ["len", "keep"],
                "properties": {
                    "len": { "type": "integer", "minimum": 1, "maximum": i32::MAX },
                    "keep": { "type": "boolean" }
                }
            }
        }),
        ParamShape::CarrierRanges => json!({
            "type": "array",
            "default": [],
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "integer", "minimum": -32768, "maximum": 32767 }
            }
        }),
        ParamShape::ComplexValues => json!({
            "type": "array",
            "default": [],
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": { "type": "number" }
            }
        }),
        ParamShape::FrameFields => json!({
            "type": "array",
            "default": [],
            "items": {
                "type": "object",
                "additionalProperties": false,
                "required": ["name", "offset", "length"],
                "properties": {
                    "name": { "type": "string", "minLength": 1 },
                    "offset": { "type": "integer", "minimum": 0, "maximum": 1 << 30 },
                    "length": { "type": "integer", "minimum": 1, "maximum": 1 << 30 },
                    "every": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": u32::MAX,
                        "default": 1
                    }
                }
            }
        }),
        ParamShape::Counters => json!({
            "type": "array",
            "default": [],
            "maxItems": sdrk_blocks::FRAME_CLOCK_COUNTERS_MAX,
            "items": {
                "type": "object",
                "additionalProperties": false,
                "required": ["name", "modulo"],
                "properties": {
                    "name": {
                        "type": "string",
                        "pattern": "^[a-z0-9_]+$",
                        "maxLength": sdrk_blocks::FRAME_CLOCK_NAME_MAX
                    },
                    "modulo": { "type": "integer", "minimum": 1, "maximum": u32::MAX }
                }
            }
        }),
        ParamShape::Permutation => json!({
            "default": "none",
            "anyOf": [
                { "type": "string", "enum": ["none", "bit_reverse"] },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["table"],
                    "properties": {
                        "table": { "type": "array", "items": whole(65_535) }
                    }
                },
                {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["lcg"],
                    "properties": {
                        "lcg": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["a", "c", "modulus", "keep_min", "keep_max", "skip"],
                            "properties": {
                                "a": whole(u32::MAX),
                                "c": whole(u32::MAX),
                                "modulus": { "type": "integer", "minimum": 1, "maximum": 65_536 },
                                "keep_min": whole(u32::MAX),
                                "keep_max": whole(u32::MAX),
                                "skip": whole(u32::MAX)
                            }
                        }
                    }
                }
            ]
        }),
        _ => json!({}),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn the_forms_are_read_strictly() {
        let segments = parse(
            ParamShape::FrameSegments,
            &json!([{ "len": 10, "keep": false }, { "len": 20, "keep": true }]),
        );
        assert_eq!(
            segments.unwrap(),
            Structured::Segments(vec![
                FrameSegment {
                    len: 10,
                    keep: false
                },
                FrameSegment {
                    len: 20,
                    keep: true
                },
            ])
        );
        assert_eq!(
            parse(ParamShape::CarrierRanges, &json!([[-3, -1], [1, 3]])).unwrap(),
            Structured::Ranges(vec![
                CarrierRange {
                    first: -3,
                    last: -1
                },
                CarrierRange { first: 1, last: 3 },
            ])
        );
        assert_eq!(
            parse(ParamShape::ComplexValues, &json!([[1, 0], [-0.25, 0.1]])).unwrap(),
            Structured::Complex(vec![C32::new(1.0, 0.0), C32::new(-0.25, 0.1)])
        );
        let fields = json!([{ "name": "a", "offset": 2, "length": 3 },
            { "name": "b", "offset": 9, "length": 1, "every": 4 }]);
        let Structured::Fields(fields) = parse(ParamShape::FrameFields, &fields).unwrap() else {
            unreachable!()
        };
        assert_eq!((fields[0].view().every, fields[1].view().every), (1, 4));
        assert_eq!((fields[0].view().offset, fields[1].view().length), (2, 1));
        let counters = json!([{ "name": "high", "modulo": 20 }]);
        let Structured::Counters(counters) = parse(ParamShape::Counters, &counters).unwrap() else {
            unreachable!()
        };
        assert_eq!(
            counters[0].view(),
            Counter {
                name: "high",
                modulo: 20
            }
        );
        for (form, want) in [
            (json!("none"), PermutationSpec::None),
            (json!("bit_reverse"), PermutationSpec::BitReverse),
            (
                json!({ "table": [1, 0] }),
                PermutationSpec::Table(vec![1, 0]),
            ),
        ] {
            assert_eq!(
                parse(ParamShape::Permutation, &form).unwrap(),
                Structured::Permutation(want)
            );
        }
        let lcg = json!({ "lcg": { "a": 13, "c": 511, "modulus": 2048, "keep_min": 256,
            "keep_max": 1792, "skip": 1024 } });
        assert!(matches!(
            parse(ParamShape::Permutation, &lcg).unwrap(),
            Structured::Permutation(PermutationSpec::Lcg(Lcg { a: 13, .. }))
        ));
    }

    #[test]
    fn other_forms_are_refused() {
        for (shape, bad) in [
            (ParamShape::FrameSegments, json!([{ "len": 10 }])),
            (
                ParamShape::FrameSegments,
                json!([{ "len": -1, "keep": true }]),
            ),
            (
                ParamShape::FrameSegments,
                json!([{ "len": 1, "keep": true, "count": 2 }]),
            ),
            (ParamShape::CarrierRanges, json!([[1]])),
            (ParamShape::CarrierRanges, json!([1, 2])),
            (ParamShape::ComplexValues, json!([1, 0])),
            (ParamShape::ComplexValues, json!([[1]])),
            (ParamShape::ComplexValues, json!([[1, 0, 0]])),
            (ParamShape::ComplexValues, json!([{ "re": 1, "im": 0 }])),
            (ParamShape::FrameFields, json!([{ "name": "a" }])),
            (
                ParamShape::FrameFields,
                json!([{ "name": "a", "offset": -1, "length": 1 }]),
            ),
            (ParamShape::Counters, json!([{ "name": "a" }])),
            (ParamShape::Counters, json!([["a", 2]])),
            (ParamShape::Permutation, json!("table")),
            (ParamShape::Permutation, json!({ "table": [70_000] })),
            (ParamShape::Permutation, json!({ "table": [0], "lcg": 1 })),
            (ParamShape::Permutation, json!({ "lcg": { "a": 1 } })),
        ] {
            assert!(
                matches!(parse(shape, &bad), Err(ParamIssue::Invalid(_))),
                "{bad}"
            );
        }
        for shape in [
            ParamShape::FrameSegments,
            ParamShape::CarrierRanges,
            ParamShape::ComplexValues,
            ParamShape::FrameFields,
            ParamShape::Counters,
            ParamShape::Permutation,
        ] {
            assert!(matches!(
                parse(shape, &json!(1)),
                Err(ParamIssue::WrongType(_))
            ));
        }
    }
}
