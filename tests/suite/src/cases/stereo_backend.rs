//! Suite case of the SIMD backend for the kernel `stereo_matrix`, run through the facade:
//! `backend_vs_scalar_stereo_matrix`.
//!
//! Both sample types at the lengths of `backend` (the tails of every vector width), bit for bit
//! against the scalar; `CQ15` with the corner values of the saturation (`-32768`, `32767`)
//! in `s` and `d`. The case uses no files, so it also runs on the emulators of the
//! microcontroller targets, where the facade is the scalar.

use sdrk_core::kernels::stereo::StereoMatrix;
use sdrk_core::{C32, CQ15, Q15};
use sdrk_kernels::Sdrk;
use sdrk_kernels_scalar::Scalar;
use sdrk_testkit::arena::Arena;
use sdrk_testkit::failure::Failure;
use sdrk_testkit::metrics::bit_exact;
use sdrk_testkit::rng::Pcg32;

use super::backend::{fail, lengths};
use super::convert_rotate_fir::{random_c32, random_cq15};
use super::ensure;

const CORNERS: [i16; 6] = [-32768, -32767, -1, 0, 32766, 32767];

fn corner(k: usize) -> Q15 {
    Q15(CORNERS.get(k % CORNERS.len()).copied().unwrap_or(0))
}

pub(super) fn backend_vs_scalar_stereo_matrix(arena: &mut Arena<'_>) -> Result<(), Failure> {
    const CASE: &str = "backend_vs_scalar_stereo_matrix";
    let mut rng = Pcg32::new(2410, 1);
    for n in lengths(arena.remaining(), 3 * 8 + 8) {
        let mut c = arena.carver();
        let x = c.take::<C32>(n)?;
        let (want, got) = (c.take::<C32>(n)?, c.take::<C32>(n)?);
        for s in x.iter_mut() {
            *s = random_c32(&mut rng, 0.9);
        }
        StereoMatrix::<C32>::stereo_matrix(&Scalar, x, want)?;
        StereoMatrix::<C32>::stereo_matrix(&Sdrk, x, got)?;
        ensure(bit_exact(want, got).is_none(), || {
            fail(CASE, "c32 differs from the scalar", n)
        })?;
    }
    for n in lengths(arena.remaining(), 3 * 4 + 4) {
        let mut c = arena.carver();
        let x = c.take::<CQ15>(n)?;
        let (want, got) = (c.take::<CQ15>(n)?, c.take::<CQ15>(n)?);
        for (k, s) in x.iter_mut().enumerate() {
            *s = if k % 3 == 0 {
                CQ15 {
                    re: corner(k / 3),
                    im: corner(k / 3 + k / 18),
                }
            } else {
                random_cq15(&mut rng, 1.0)
            };
        }
        StereoMatrix::<CQ15>::stereo_matrix(&Scalar, x, want)?;
        StereoMatrix::<CQ15>::stereo_matrix(&Sdrk, x, got)?;
        ensure(bit_exact(want, got).is_none(), || {
            fail(CASE, "cq15 differs from the scalar", n)
        })?;
    }
    Ok(())
}
