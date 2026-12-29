//! The work storage of the `CQ15` and `Q15` polyphase states (R061) at the level of the build:
//! `work_len` holds the taps as this backend prepares them for every tap count and factor (a
//! work too short would fail the call with an internal error), and one state gives the bits of
//! the scalar while it runs on the backend, on the scalar and again on the backend, and when
//! the layout of its prepared taps is another level's (the tag is checked on every call).
#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::panic
)]

mod common;

use common::{Rng, cq15_noise};
use sdrk_core::kernels::decim::{
    Resample, ResampleReal, ResampleRealState, ResampleState, work_len,
};
use sdrk_core::kernels::interp::{
    FirInterpRealState, FirInterpState, FirInterpolate, FirInterpolateReal,
};
use sdrk_core::{CQ15, Q15};
use sdrk_kernels_scalar::Scalar;
use sdrk_kernels_simd::Simd;

/// Taps of `n` random values, small every other count, so that the full taps of the planar
/// form (K-fir-7) are taken where they fit and the split taps elsewhere.
fn taps(rng: &mut Rng, n: usize) -> Vec<Q15> {
    let shift = if n.is_multiple_of(2) { 2 } else { 7 };
    (0..n)
        .map(|_| Q15((rng.next_u32() as i16) >> shift))
        .collect()
}

fn real_noise(rng: &mut Rng, n: usize) -> Vec<Q15> {
    (0..n).map(|_| Q15(rng.next_u32() as i16)).collect()
}

/// Tap counts every one to 48, then every eleventh to 800: across the limit of the prepared
/// storage at every vector width, for `CQ15` and `Q15`.
fn tap_counts() -> impl Iterator<Item = usize> {
    (1..=48).chain((49..=800).step_by(11))
}

/// Factors every one to 24 and some larger ones.
fn factors() -> impl Iterator<Item = usize> {
    (1..=24).chain([31, 32, 40, 48, 64])
}

#[test]
fn work_len_holds_the_prepared_taps_of_the_level() {
    let mut rng = Rng::new(444);
    for n in tap_counts() {
        for up in factors() {
            let t = taps(&mut rng, n);
            let h = n.div_ceil(up);
            let len = 2 * h + 9;
            for down in [1usize, 3] {
                let room = len * up / down + up;
                let mut a = ResampleState::<CQ15, _, _, _>::new(
                    &t[..],
                    vec![CQ15::default(); h],
                    vec![Q15(0); work_len::<CQ15>(n, up)],
                    up,
                    down,
                )
                .unwrap();
                let mut b = a.clone();
                let x = cq15_noise(&mut rng, len);
                let (mut want, mut got) =
                    (vec![CQ15::default(); room], vec![CQ15::default(); room]);
                let pw = Scalar.resample(&mut a, &x, &mut want).unwrap();
                let pg = Simd
                    .resample(&mut b, &x, &mut got)
                    .unwrap_or_else(|e| panic!("resample CQ15 {n} taps, L {up}, M {down}: {e}"));
                assert_eq!(pw, pg, "resample CQ15 {n} taps, L {up}, M {down}");
                assert_eq!(want, got, "resample CQ15 {n} taps, L {up}, M {down}");

                let mut a = ResampleRealState::<Q15, _, _, _>::new(
                    &t[..],
                    vec![Q15(0); h],
                    vec![Q15(0); work_len::<Q15>(n, up)],
                    up,
                    down,
                )
                .unwrap();
                let mut b = a.clone();
                let x = real_noise(&mut rng, len);
                let (mut want, mut got) = (vec![Q15(0); room], vec![Q15(0); room]);
                let pw = Scalar.resample_real(&mut a, &x, &mut want).unwrap();
                let pg = Simd
                    .resample_real(&mut b, &x, &mut got)
                    .unwrap_or_else(|e| {
                        panic!("resample_real Q15 {n} taps, L {up}, M {down}: {e}")
                    });
                assert_eq!(pw, pg, "resample_real Q15 {n} taps, L {up}, M {down}");
                assert_eq!(want, got, "resample_real Q15 {n} taps, L {up}, M {down}");
            }
        }
    }
}

/// The layout tags a backend writes into `ResampleParts::prepared`: the kind (1 the chunk
/// form, 2 the split taps, 3 the full taps of the planar form) in the bits from 8 on, the
/// `i16` lanes of the level (8, 16 or 32) below.
const TAGS: [u32; 9] = [
    1 << 8 | 8,
    1 << 8 | 16,
    1 << 8 | 32,
    2 << 8 | 8,
    2 << 8 | 16,
    2 << 8 | 32,
    3 << 8 | 8,
    3 << 8 | 16,
    3 << 8 | 32,
];

/// The tags of the layouts another level writes, which this level must not take as its own:
/// another width, or the chunk form against the progressions (the split and the full taps of
/// one width are one level's two layouts, which it tells apart itself). With 0, the tag of a
/// state that nothing prepared.
fn foreign(own: u32) -> Vec<u32> {
    let progression = |t: u32| t >> 8 != 1;
    let mut v: Vec<u32> = TAGS
        .into_iter()
        .filter(|&t| t & 0xff != own & 0xff || progression(t) != progression(own))
        .collect();
    v.push(0);
    v
}

/// Garbage in the work of a state, so that taps that are not prepared again give other bits.
fn spoil(work: &mut [Q15]) {
    for (i, w) in work.iter_mut().enumerate() {
        *w = Q15(0x5a5a_u16.wrapping_add(i as u16) as i16);
    }
}

#[test]
fn one_state_keeps_the_bits_across_backends_and_layouts() {
    let mut rng = Rng::new(445);
    for &(n, up) in &[(31usize, 3usize), (81, 8), (64, 4), (127, 5), (300, 8)] {
        let t = taps(&mut rng, n);
        let h = n.div_ceil(up);
        let len = 50;
        let room = len * up;
        // The reference: the scalar alone. The state under test: the backend, then the
        // scalar, then the backend again, and then the backend on a work that another level
        // (or nothing) prepared, for every such layout.
        let mut want_c = FirInterpState::<CQ15, _, _, _>::new(
            &t[..],
            vec![CQ15::default(); h],
            vec![Q15(0); work_len::<CQ15>(n, up)],
            up,
        )
        .unwrap();
        let mut got_c = want_c.clone();
        let mut want_r = FirInterpRealState::<Q15, _, _, _>::new(
            &t[..],
            vec![Q15(0); h],
            vec![Q15(0); work_len::<Q15>(n, up)],
            up,
        )
        .unwrap();
        let mut got_r = want_r.clone();
        let mut own = (0, 0);
        let rounds = 3 + TAGS.len() + 1;
        for round in 0..rounds {
            if round >= 3 {
                // Rounds 3 .. : one foreign layout each (the CQ15 and the Q15 state each get
                // their own list), then a run on the backend.
                let i = round - 3;
                let fc = foreign(own.0);
                let fr = foreign(own.1);
                if let Some(&tag) = fc.get(i) {
                    let p = got_c.inner_mut().parts_mut();
                    spoil(p.work);
                    *p.prepared = tag;
                }
                if let Some(&tag) = fr.get(i) {
                    let p = got_r.inner_mut().parts_mut();
                    spoil(p.work);
                    *p.prepared = tag;
                }
            }
            let scalar = round == 1;
            let x = cq15_noise(&mut rng, len);
            let (mut want, mut got) = (vec![CQ15::default(); room], vec![CQ15::default(); room]);
            let pw = Scalar.fir_interpolate(&mut want_c, &x, &mut want).unwrap();
            let pg = if scalar {
                Scalar.fir_interpolate(&mut got_c, &x, &mut got)
            } else {
                Simd.fir_interpolate(&mut got_c, &x, &mut got)
            }
            .unwrap();
            assert_eq!(
                pw, pg,
                "fir_interpolate CQ15 {n} taps, L {up}, round {round}"
            );
            assert_eq!(
                want, got,
                "fir_interpolate CQ15 {n} taps, L {up}, round {round}"
            );

            let x = real_noise(&mut rng, len);
            let (mut want, mut got) = (vec![Q15(0); room], vec![Q15(0); room]);
            let pw = Scalar
                .fir_interpolate_real(&mut want_r, &x, &mut want)
                .unwrap();
            let pg = if scalar {
                Scalar.fir_interpolate_real(&mut got_r, &x, &mut got)
            } else {
                Simd.fir_interpolate_real(&mut got_r, &x, &mut got)
            }
            .unwrap();
            assert_eq!(
                pw, pg,
                "fir_interpolate_real Q15 {n} taps, L {up}, round {round}"
            );
            assert_eq!(
                want, got,
                "fir_interpolate_real Q15 {n} taps, L {up}, round {round}"
            );

            if round == 0 {
                // The layout this level wrote (0 where the filter runs on the scalar).
                own = (
                    *got_c.inner_mut().parts_mut().prepared,
                    *got_r.inner_mut().parts_mut().prepared,
                );
                for tag in [own.0, own.1] {
                    assert!(
                        tag == 0 || TAGS.contains(&tag),
                        "unknown layout tag {tag:#x}"
                    );
                }
            }
        }
    }
}
