//! What the device offers (`GET_INFO`, 5.2), its settings (`SET`, 5.4), and
//! the choice of the profile from the parameters of `sdrk-io`. Everything
//! comes from the capabilities read while opening: there is no table of
//! boards, and no chip id or profile id has a meaning here.

use crate::wire::{self, i32_at, items, key, u16_at, u32_at, u64_at};
use crate::{Error, Result};
use sdrk_io::{FullScale, Range, Rate, SampleFormat, formats};

/// Sample format `CI16` (5.5).
pub(crate) const CI16: u8 = 0;
/// Sample format `CI8` (5.5).
pub(crate) const CI8: u8 = 1;

/// A continuous profile with a known format (5.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Profile {
    pub id: u16,
    pub num: u32,
    pub den: u32,
    /// Two-sided width of the flat part of the filters, Hz.
    pub bw: u32,
    /// The format the driver uses with it.
    pub format: u8,
}

impl Profile {
    pub(crate) fn hz(&self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    fn same_rate(&self, other: &Profile) -> bool {
        u64::from(self.num) * u64::from(other.den) == u64::from(other.num) * u64::from(self.den)
    }

    pub(crate) fn rate(&self) -> Result<Rate> {
        Rate::new(u64::from(self.num), u64::from(self.den))
            .map_err(|e| Error::Device(format!("profile {}: {e}", self.id)))
    }
}

/// `CAP_GAIN` in cdB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Gain {
    pub min: i32,
    pub max: i32,
    pub step: i32,
    pub default: i32,
    pub agc: bool,
}

/// The capabilities of one stream.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct StreamCaps {
    /// `CAP_FREQ_RANGE`, one per band.
    pub bands: Vec<(u64, u64)>,
    /// The continuous profiles with a known format, in the order of `GET_INFO`.
    pub profiles: Vec<Profile>,
    pub gain: Option<Gain>,
    /// `CAP_LEVEL`: format and full scale.
    pub levels: Vec<(u8, i32)>,
}

/// The device and its capabilities.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Info {
    pub major: u8,
    pub minor: u8,
    pub chip: Option<(u16, u16)>,
    pub firmware: String,
    pub serial: String,
    pub max_payload: u16,
    /// RX (sid 0) and TX (sid 1).
    pub streams: [StreamCaps; 2],
}

/// The format the driver uses of a profile's `formats`: `CI16` where the
/// profile has it, else the known format with the most bits.
fn pick_format(bits: u8) -> Option<u8> {
    [CI16, CI8].into_iter().find(|f| bits & (1 << f) != 0)
}

fn text(v: &[u8]) -> String {
    String::from_utf8_lossy(v).into_owned()
}

fn parse_profile(v: &[u8]) -> Option<Profile> {
    let p = Profile {
        id: u16_at(v, 0)?,
        num: u32_at(v, 2)?,
        den: u32_at(v, 6)?,
        bw: u32_at(v, 10)?,
        format: pick_format(*v.get(14)?)?,
    };
    let continuous = u32_at(v, 15)? == 0;
    (continuous && p.num > 0 && p.den > 0).then_some(p)
}

fn parse_gain(v: &[u8]) -> Option<Gain> {
    Some(Gain {
        min: i32_at(v, 0)?,
        max: i32_at(v, 4)?,
        step: i32_at(v, 8)?,
        default: i32_at(v, 12)?,
        agc: *v.get(16)? == 1,
    })
}

impl Info {
    /// The answer to `GET_INFO`. Unknown keys and bytes behind the known
    /// fields are ignored, and so are profiles of bursts and profiles
    /// without a known format.
    pub(crate) fn parse(bytes: &[u8]) -> Info {
        let mut info = Info::default();
        for it in items(bytes) {
            let v = it.value;
            if it.scope == wire::SCOPE_DEVICE {
                match it.key {
                    key::INFO_PROTO => {
                        if let [major, minor, ..] = *v {
                            (info.major, info.minor) = (major, minor);
                        }
                    }
                    key::INFO_CHIP => info.chip = u16_at(v, 0).zip(u16_at(v, 2)),
                    key::INFO_FW => info.firmware = text(v),
                    key::INFO_SERIAL => info.serial = text(v),
                    key::INFO_MAX_PAYLOAD => info.max_payload = u16_at(v, 0).unwrap_or(0),
                    _ => {}
                }
                continue;
            }
            let Some(s) = info.streams.get_mut(usize::from(it.scope)) else {
                continue;
            };
            match it.key {
                key::CAP_FREQ_RANGE => {
                    if let Some(band) = u64_at(v, 0).zip(u64_at(v, 8)) {
                        s.bands.push(band);
                    }
                }
                key::CAP_PROFILE => s.profiles.extend(parse_profile(v)),
                key::CAP_GAIN => s.gain = parse_gain(v).or(s.gain),
                key::CAP_LEVEL => {
                    if let (Some(f), Some(fs)) = (v.first(), i32_at(v, 1)) {
                        s.levels.push((*f, fs));
                    }
                }
                _ => {}
            }
        }
        info
    }
}

/// A rate as a range with `min == max`.
fn fixed(hz: f64) -> Range {
    Range {
        min: hz,
        max: hz,
        step: 0.0,
    }
}

fn invalid(text: String) -> Error {
    Error::InvalidArgument(text)
}

impl StreamCaps {
    /// Whether the stream has a profile the driver can use.
    pub(crate) fn usable(&self) -> bool {
        !self.profiles.is_empty()
    }

    pub(crate) fn profile(&self, id: u16) -> Option<&Profile> {
        self.profiles.iter().find(|p| p.id == id)
    }

    /// Every rate of the profiles once, ascending.
    pub(crate) fn rates(&self) -> Vec<Range> {
        let mut out: Vec<&Profile> = Vec::new();
        for p in &self.profiles {
            if !out.iter().any(|o| o.same_rate(p)) {
                out.push(p);
            }
        }
        out.sort_by(|a, b| a.hz().total_cmp(&b.hz()));
        out.into_iter().map(|p| fixed(p.hz())).collect()
    }

    /// The `usable_bw` of every profile with the rate of `current`, once.
    pub(crate) fn bandwidths(&self, current: &Profile) -> Vec<Range> {
        let mut out: Vec<Range> = Vec::new();
        for p in self.profiles.iter().filter(|p| p.same_rate(current)) {
            let r = fixed(f64::from(p.bw));
            if !out.contains(&r) {
                out.push(r);
            }
        }
        out
    }

    /// The profile for a rate: the nearest offered rate; of several profiles
    /// with it, the one with the bandwidth of `current`, else the first.
    pub(crate) fn choose_rate(&self, current: Option<&Profile>, hz: f64) -> Result<&Profile> {
        let (min, max) = self
            .profiles
            .iter()
            .map(Profile::hz)
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), r| {
                (lo.min(r), hi.max(r))
            });
        // A whole-hertz rate next to a fractional one at the edge counts.
        let tolerance = (1e-9 * max).max(1.0);
        if !hz.is_finite() || hz < min - tolerance || hz > max + tolerance {
            return Err(invalid(format!(
                "{hz} S/s is outside the offered rates {min} to {max} S/s"
            )));
        }
        let mut nearest: Option<&Profile> = None;
        for p in &self.profiles {
            if nearest.is_none_or(|n| (p.hz() - hz).abs() < (n.hz() - hz).abs()) {
                nearest = Some(p);
            }
        }
        let nearest = nearest.ok_or_else(|| invalid("no rate is offered".to_owned()))?;
        let same = |p: &&Profile| p.same_rate(nearest);
        Ok(self
            .profiles
            .iter()
            .filter(same)
            .find(|p| current.is_some_and(|c| c.bw == p.bw))
            .unwrap_or(nearest))
    }

    /// Of the profiles with the rate of `current`, the one with the nearest
    /// `usable_bw`.
    pub(crate) fn choose_bandwidth(&self, current: &Profile, hz: f64) -> Result<Profile> {
        if !hz.is_finite() || hz < 0.0 {
            return Err(invalid(format!("{hz} Hz is not a bandwidth")));
        }
        let mut best = *current;
        for p in self.profiles.iter().filter(|p| p.same_rate(current)) {
            let d = (f64::from(p.bw) - hz).abs();
            if d < (f64::from(best.bw) - hz).abs() {
                best = *p;
            }
        }
        Ok(best)
    }

    /// The sample format of `format`, with the full scale of `CAP_LEVEL`.
    pub(crate) fn sample_format(&self, format: u8) -> SampleFormat {
        let base = if format == CI8 {
            formats::CS8
        } else {
            formats::CS16
        };
        self.levels
            .iter()
            .find(|(f, _)| *f == format)
            .and_then(|(_, fs)| u32::try_from(*fs).ok())
            .and_then(|fs| base.with_full_scale(FullScale::Explicit(fs)).ok())
            .unwrap_or(base)
    }

    /// Whether `hz` lies in a band.
    pub(crate) fn tunable(&self, hz: u64) -> bool {
        self.bands.iter().any(|(lo, hi)| (*lo..=*hi).contains(&hz))
    }
}

/// The settings of one stream (5.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Settings {
    pub freq: u64,
    pub profile: u16,
    pub format: u8,
    pub agc: bool,
    pub gain: i32,
}

/// Takes the settings of a `SET` answer into `streams`.
pub(crate) fn take_settings(bytes: &[u8], streams: &mut [Settings; 2]) {
    for it in items(bytes) {
        let Some(s) = streams.get_mut(usize::from(it.scope)) else {
            continue;
        };
        let v = it.value;
        match it.key {
            key::FREQ => s.freq = u64_at(v, 0).unwrap_or(s.freq),
            key::PROFILE => s.profile = u16_at(v, 0).unwrap_or(s.profile),
            key::FORMAT => s.format = v.first().copied().unwrap_or(s.format),
            key::GAIN_MODE => s.agc = v.first().is_some_and(|m| *m == 1),
            key::GAIN => s.gain = i32_at(v, 0).unwrap_or(s.gain),
            _ => {}
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::wire::put_item;
    use crate::wire::tests::hex;

    /// A `CAP_PROFILE` of RX: id, rate as a fraction, bandwidth, formats,
    /// `max_samples`.
    fn profile(out: &mut Vec<u8>, id: u16, (num, den): (u32, u32), bw: u32, fmts: u8, max: u32) {
        let mut v = Vec::new();
        v.extend_from_slice(&id.to_le_bytes());
        v.extend_from_slice(&num.to_le_bytes());
        v.extend_from_slice(&den.to_le_bytes());
        v.extend_from_slice(&bw.to_le_bytes());
        v.push(fmts);
        v.extend_from_slice(&max.to_le_bytes());
        // Bytes behind the known fields, as a later minor version may add.
        v.extend_from_slice(&[0xEE, 0xEE, 0xEE]);
        put_item(out, key::CAP_PROFILE, 0, &v);
    }

    /// A device unlike any real board: other rates, ids and order, full
    /// scales, unknown items, flags and formats.
    fn invented() -> Info {
        let mut b = Vec::new();
        put_item(&mut b, key::INFO_PROTO, 0xFF, &[1, 7, 99]);
        put_item(&mut b, 0x7777, 0xFF, &[1, 2, 3]);
        put_item(&mut b, key::INFO_SERIAL, 0xFF, b"invented-1");
        let mut band = Vec::new();
        band.extend_from_slice(&433_000_000u64.to_le_bytes());
        band.extend_from_slice(&435_000_000u64.to_le_bytes());
        put_item(&mut b, key::CAP_FREQ_RANGE, 0, &band);
        // A burst, an unknown format only, then the usable ones out of order.
        profile(&mut b, 901, (3_000_000, 1), 2_000_000, 0b011, 4096);
        profile(&mut b, 902, (50_000, 1), 40_000, 0b1000_0100, 0);
        profile(&mut b, 77, (100_000, 3), 25_000, 0b0000_0110, 0);
        profile(&mut b, 5, (50_000, 1), 30_000, 0b1001, 0);
        profile(&mut b, 6, (50_000, 1), 45_000, 0b0011, 0);
        profile(&mut b, 300, (200_000, 2), 75_000, 0b0001, 0);
        put_item(&mut b, key::CAP_LEVEL, 0, &[0, 0x39, 0x30, 0, 0]);
        put_item(&mut b, key::CAP_LEVEL, 0, &[1, 100, 0, 0, 0]);
        put_item(&mut b, key::CAP_LEVEL, 0, &[6, 1, 0, 0, 0]);
        put_item(&mut b, 0x0099, 0, &[0; 12]);
        // A truncated profile of TX: no TX at all.
        put_item(&mut b, key::CAP_PROFILE, 1, &[1, 0, 0x10]);
        Info::parse(&b)
    }

    #[test]
    fn the_invented_capabilities_parse() {
        let info = invented();
        assert_eq!((info.major, info.minor), (1, 7));
        assert_eq!(info.serial, "invented-1");
        let rx = &info.streams[0];
        let ids: Vec<u16> = rx.profiles.iter().map(|p| p.id).collect();
        assert_eq!(ids, [77, 5, 6, 300]);
        assert_eq!(rx.profiles[0].format, CI8);
        assert_eq!(rx.profiles[1].format, CI16);
        assert!(!info.streams[1].usable());
        let fs = rx.sample_format(CI16).full_scale();
        assert_eq!(fs, FullScale::Explicit(12345));
        assert_eq!(rx.sample_format(CI8).full_scale(), FullScale::Explicit(100));
        assert!(rx.tunable(434_000_000));
        assert!(!rx.tunable(436_000_000));
    }

    #[test]
    fn rates_bandwidths_and_formats_are_chosen_from_the_capabilities() {
        let info = invented();
        let rx = &info.streams[0];
        let rates: Vec<f64> = rx.rates().iter().map(|r| r.min).collect();
        assert_eq!(rates, [100_000.0 / 3.0, 50_000.0, 100_000.0]);
        assert!(rx.rates().iter().all(|r| r.min == r.max));
        // The nearest rate; the first profile with it when nothing else decides.
        assert_eq!(rx.choose_rate(None, 45_000.0).unwrap().id, 5);
        assert_eq!(rx.choose_rate(None, 34_000.0).unwrap().id, 77);
        assert_eq!(rx.choose_rate(None, 90_000.0).unwrap().id, 300);
        // The exact rate, a fraction.
        let p = rx.choose_rate(None, 33_333.0).unwrap();
        assert_eq!(p.rate().unwrap(), Rate::new(100_000, 3).unwrap());
        // Of two profiles with the rate, the one with the current bandwidth.
        let wide = *rx.profile(6).unwrap();
        assert_eq!(rx.choose_rate(Some(&wide), 50_000.0).unwrap().id, 6);
        let other = *rx.profile(77).unwrap();
        assert_eq!(rx.choose_rate(Some(&other), 50_000.0).unwrap().id, 5);
        // Outside the offered range.
        assert!(matches!(
            rx.choose_rate(None, 33_332.0),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            rx.choose_rate(None, 3e6),
            Err(Error::InvalidArgument(_))
        ));
        assert!(rx.choose_rate(None, f64::NAN).is_err());
        // The bandwidths of the current rate, and the nearest one.
        let five = *rx.profile(5).unwrap();
        let bws: Vec<f64> = rx.bandwidths(&five).iter().map(|r| r.min).collect();
        assert_eq!(bws, [30_000.0, 45_000.0]);
        assert_eq!(rx.choose_bandwidth(&five, 40_000.0).unwrap().id, 6);
        assert_eq!(rx.choose_bandwidth(&five, 1.0).unwrap().id, 5);
        assert_eq!(rx.choose_bandwidth(&other, 1e9).unwrap().id, 77);
    }

    #[test]
    fn the_sequence_vectors_give_capabilities_and_settings() {
        let seq = include_str!("../tests/vectors/sequence_rx.txt");
        let frame = |name: &str| {
            let line = seq
                .lines()
                .find(|l| l.split_whitespace().nth(1) == Some(name));
            hex(line.unwrap().split_whitespace().nth(2).unwrap())
        };
        // Header, opcode, status; the CRC behind.
        let info = frame("rsp_get_info");
        let info = Info::parse(&info[12..info.len() - 4]);
        assert_eq!(info.major, wire::PROTO_MAJOR);
        assert!(info.streams[0].usable());
        let set = frame("rsp_set");
        let mut s = [Settings::default(); 2];
        take_settings(&set[12..set.len() - 4], &mut s);
        assert_eq!(s[0].freq, 2_441_000_000);
        assert_eq!(s[0].gain, 6000);
    }
}
