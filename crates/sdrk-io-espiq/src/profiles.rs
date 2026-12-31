//! The choice of the profile from the rate and the bandwidth of the
//! application.

use crate::{Error, Result};
use sdrk_io::{Range, Rate};

/// A continuous profile of the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Profile {
    pub id: u16,
    pub rate: Rate,
    pub bandwidth: u32,
}

/// The continuous profiles of one direction, and what they offer.
#[derive(Debug, Default)]
pub(crate) struct Profiles {
    all: Vec<Profile>,
    rates: Vec<Range>,
    /// The bandwidths at every rate.
    bandwidths: Vec<(Rate, Vec<Range>)>,
}

/// One value as a range.
fn fixed(value: f64) -> Range {
    Range {
        min: value,
        max: value,
        step: 0.0,
    }
}

fn invalid(text: String) -> Error {
    Error(espiq::Error::InvalidArgument(text))
}

impl Profiles {
    pub(crate) fn new(all: Vec<Profile>) -> Profiles {
        let mut bandwidths: Vec<(Rate, Vec<Range>)> = Vec::new();
        for p in &all {
            let b = fixed(f64::from(p.bandwidth));
            match bandwidths.iter_mut().find(|(r, _)| *r == p.rate) {
                Some((_, list)) if list.contains(&b) => {}
                Some((_, list)) => list.push(b),
                None => bandwidths.push((p.rate, vec![b])),
            }
        }
        bandwidths.sort_by(|a, b| a.0.as_f64().total_cmp(&b.0.as_f64()));
        Profiles {
            rates: bandwidths.iter().map(|(r, _)| fixed(r.as_f64())).collect(),
            bandwidths,
            all,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.all.is_empty()
    }

    pub(crate) fn get(&self, id: u16) -> Option<Profile> {
        self.all.iter().find(|p| p.id == id).copied()
    }

    pub(crate) fn rates(&self) -> &[Range] {
        &self.rates
    }

    pub(crate) fn bandwidths(&self, id: u16) -> &[Range] {
        self.get(id)
            .and_then(|p| self.bandwidths.iter().find(|(r, _)| *r == p.rate))
            .map_or(&[], |(_, list)| list)
    }

    /// The profile with the rate nearest to `hz`; of several the one with
    /// the bandwidth of `current`, else the first.
    pub(crate) fn with_rate(&self, current: Option<Profile>, hz: f64) -> Result<Profile> {
        let (min, max) = match (self.rates.first(), self.rates.last()) {
            (Some(a), Some(b)) => (a.min, b.max),
            _ => return Err(invalid("no rate is offered".to_owned())),
        };
        // A whole-hertz rate next to a fractional one at the edge counts.
        let tolerance = (1e-9 * max).max(1.0);
        if !hz.is_finite() || hz < min - tolerance || hz > max + tolerance {
            return Err(invalid(format!(
                "{hz} S/s is outside the offered rates {min} to {max} S/s"
            )));
        }
        let off = |p: &&Profile| {
            let other = current.is_none_or(|c| c.bandwidth != p.bandwidth);
            ((p.rate.as_f64() - hz).abs(), other)
        };
        self.all
            .iter()
            .min_by(|a, b| {
                let (a, b) = (off(a), off(b));
                a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
            })
            .copied()
            .ok_or_else(|| invalid("no rate is offered".to_owned()))
    }

    /// The profile at the rate of `current` with the bandwidth nearest to
    /// `hz`.
    pub(crate) fn with_bandwidth(&self, current: Profile, hz: f64) -> Result<Profile> {
        if !hz.is_finite() || hz < 0.0 {
            return Err(invalid(format!("{hz} Hz is not a bandwidth")));
        }
        let off = |p: &Profile| (f64::from(p.bandwidth) - hz).abs();
        Ok(self
            .all
            .iter()
            .filter(|p| p.rate == current.rate)
            .fold(
                current,
                |best, p| if off(p) < off(&best) { *p } else { best },
            ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn profiles() -> Profiles {
        let p = |id, num, den, bandwidth| Profile {
            id,
            rate: Rate::new(num, den).unwrap(),
            bandwidth,
        };
        Profiles::new(vec![
            p(77, 100_000, 3, 25_000),
            p(5, 50_000, 1, 30_000),
            p(6, 50_000, 1, 45_000),
            p(300, 200_000, 2, 75_000),
        ])
    }

    #[test]
    fn the_rate_picks_the_nearest_profile_and_keeps_the_bandwidth() {
        let all = profiles();
        let rates: Vec<f64> = all.rates().iter().map(|r| r.min).collect();
        assert_eq!(rates, [100_000.0 / 3.0, 50_000.0, 100_000.0]);
        let id = |current, hz| all.with_rate(current, hz).unwrap().id;
        assert_eq!(id(None, 45_000.0), 5);
        assert_eq!(id(None, 34_000.0), 77);
        assert_eq!(id(None, 90_000.0), 300);
        assert_eq!(id(None, 33_333.0), 77);
        assert_eq!(id(all.get(6), 50_000.0), 6);
        assert_eq!(id(all.get(77), 50_000.0), 5);
        for wrong in [33_332.0, 3e6, f64::NAN] {
            assert!(all.with_rate(None, wrong).is_err());
        }
        assert!(Profiles::default().with_rate(None, 1.0).is_err());
    }

    #[test]
    fn the_bandwidth_picks_among_the_profiles_of_the_rate() {
        let all = profiles();
        let widths: Vec<f64> = all.bandwidths(5).iter().map(|r| r.min).collect();
        assert_eq!(widths, [30_000.0, 45_000.0]);
        let id = |id, hz| all.with_bandwidth(all.get(id).unwrap(), hz).unwrap().id;
        assert_eq!(id(5, 40_000.0), 6);
        assert_eq!(id(5, 1.0), 5);
        assert_eq!(id(77, 1e9), 77);
    }
}
