//! The parameters of the OFDM kinds for DAB transmission mode I at 2.048 MS/s, from the numbers
//! of `sdrk_proto::dab`, as a flow writes them.
#![allow(dead_code, reason = "not every test takes every kind")]

use sdrk_proto::dab::{MODE_I, PRS};
use serde_json::{Value, json};

/// `params` with the values of `other`, which win.
pub fn with(mut params: Value, other: Value) -> Value {
    if let (Value::Object(p), Value::Object(o)) = (&mut params, other) {
        p.extend(o);
    }
    params
}

/// The symbols of the transmission frame.
pub fn to_lanes() -> Value {
    let mut frame = vec![json!({ "len": MODE_I.null_len, "keep": false })];
    frame.resize(
        1 + MODE_I.symbols_per_frame,
        json!({ "len": MODE_I.symbol_len(), "keep": true }),
    );
    json!({ "fft_size": MODE_I.fft_size, "guard": "cp", "guard_len": MODE_I.guard_len,
        "frame": frame })
}

/// The carriers in the order of the frequency interleaving.
pub fn subcarrier_demap() -> Value {
    let (last, i) = (MODE_I.carriers as i64 / 2, MODE_I.interleaving);
    json!({ "active": [[-last, last]], "skip_dc": true, "permutation": { "lcg": {
        "a": i.a, "c": i.c, "modulus": i.modulus,
        "keep_min": i.keep_min, "keep_max": i.keep_max, "skip": i.skip } } })
}

/// QPSK whose bit 0 is the positive level (EN 300 401, clause 14.5), the bits of the real parts
/// of a symbol before those of the imaginary parts.
pub fn symbol_demap() -> Value {
    json!({ "constellation": "qpsk", "bit_order": "planar", "planar_block": MODE_I.carriers,
        "invert": true })
}

/// The receiver of synchronised samples.
pub fn ofdm_demod() -> Value {
    let all = with(with(to_lanes(), subcarrier_demap()), symbol_demap());
    with(all, json!({ "equalize": "differential" }))
}

/// The transmit side of [`to_lanes`], without a window on the edges.
pub fn from_lanes() -> Value {
    to_lanes()
}

/// The transmit side of [`subcarrier_demap`], without the frame.
fn carriers() -> Value {
    with(subcarrier_demap(), json!({ "fft_size": MODE_I.fft_size }))
}

/// The transmit side of [`subcarrier_demap`]; the frame counts the symbols with data.
pub fn subcarrier_map() -> Value {
    with(
        carriers(),
        json!({ "frame_len": MODE_I.symbols_per_frame - 1 }),
    )
}

/// The transmit side of [`symbol_demap`], for hard bits too.
pub fn symbol_map() -> Value {
    symbol_demap()
}

/// Every frame begins with the phase reference symbol.
pub fn differential_mod() -> Value {
    let reference: Vec<[f32; 2]> = (0..MODE_I.fft_size).map(|lane| PRS.lane(lane)).collect();
    json!({ "start": "reference", "reference": reference })
}

/// The transmitter of [`ofdm_demod`], without a window on the edges.
pub fn ofdm_mod() -> Value {
    let all = with(with(from_lanes(), carriers()), symbol_map());
    with(
        with(all, differential_mod()),
        json!({ "modulation": "differential" }),
    )
}
