//! Tests of the work storage of the polyphase states (`ResampleState`, `ResampleRealState`,
//! `FirInterpState`, `FirInterpRealState`, R061): a work of any other length than `work_len`
//! is a length mismatch, and the `C32` and `f32` states take an empty one.

#![allow(clippy::unwrap_used, clippy::panic)]

use sdrk_core::kernels::decim::{ResampleRealState, ResampleState, work_len};
use sdrk_core::kernels::interp::{FirInterpRealState, FirInterpState};
use sdrk_core::{C32, CQ15, Error, Q15};

/// Tap counts and factors: a filter that fits every vector width, one that fits only the
/// narrower ones and one that fits none (its work is empty).
const FILTERS: [(usize, usize); 6] = [(1, 1), (31, 3), (81, 8), (300, 8), (700, 2), (4096, 1)];

fn mismatch<S>(r: Result<S, Error>, expected: usize, got: usize) {
    match r {
        Err(Error::LengthMismatch {
            expected: e,
            got: g,
        }) => {
            assert_eq!((e, g), (expected, got), "the lengths of the mismatch");
        }
        Err(e) => panic!("expected a length mismatch ({expected}, {got}), got {e:?}"),
        Ok(_) => panic!("a work of {got} elements was taken, {expected} expected"),
    }
}

/// The lengths of a wrong work for the right length `len`: shorter by one (if it can be),
/// longer by one and by a whole vector.
fn wrong(len: usize) -> Vec<usize> {
    let mut v = vec![len + 1, len + 32];
    if len > 0 {
        v.insert(0, len - 1);
        v.push(0);
    }
    v
}

#[test]
fn q15_states_take_exactly_the_work_of_work_len() {
    for (n, up) in FILTERS {
        let taps = vec![Q15(0x0100); n];
        let h = n.div_ceil(up);
        let (wc, wr) = (work_len::<CQ15>(n, up), work_len::<Q15>(n, up));
        assert!(
            ResampleState::<CQ15, _, _, _>::new(
                &taps[..],
                vec![CQ15::default(); h],
                vec![Q15(0); wc],
                up,
                3
            )
            .is_ok()
        );
        assert!(
            FirInterpState::<CQ15, _, _, _>::new(
                &taps[..],
                vec![CQ15::default(); h],
                vec![Q15(0); wc],
                up
            )
            .is_ok()
        );
        assert!(
            ResampleRealState::<Q15, _, _, _>::new(
                &taps[..],
                vec![Q15(0); h],
                vec![Q15(0); wr],
                up,
                3
            )
            .is_ok()
        );
        assert!(
            FirInterpRealState::<Q15, _, _, _>::new(
                &taps[..],
                vec![Q15(0); h],
                vec![Q15(0); wr],
                up
            )
            .is_ok()
        );
        for got in wrong(wc) {
            let r = ResampleState::<CQ15, _, _, _>::new(
                &taps[..],
                vec![CQ15::default(); h],
                vec![Q15(0); got],
                up,
                3,
            );
            mismatch(r, wc, got);
            let r = FirInterpState::<CQ15, _, _, _>::new(
                &taps[..],
                vec![CQ15::default(); h],
                vec![Q15(0); got],
                up,
            );
            mismatch(r, wc, got);
        }
        for got in wrong(wr) {
            let r = ResampleRealState::<Q15, _, _, _>::new(
                &taps[..],
                vec![Q15(0); h],
                vec![Q15(0); got],
                up,
                3,
            );
            mismatch(r, wr, got);
            let r = FirInterpRealState::<Q15, _, _, _>::new(
                &taps[..],
                vec![Q15(0); h],
                vec![Q15(0); got],
                up,
            );
            mismatch(r, wr, got);
        }
    }
}

#[test]
fn float_states_take_only_an_empty_work() {
    for (n, up) in FILTERS {
        let taps = vec![0.25f32; n];
        let h = n.div_ceil(up);
        assert_eq!(work_len::<C32>(n, up), 0);
        assert_eq!(work_len::<f32>(n, up), 0);
        assert!(
            ResampleState::<C32, _, _, _>::new(&taps[..], vec![C32::ZERO; h], [0.0f32; 0], up, 3)
                .is_ok()
        );
        assert!(
            FirInterpState::<C32, _, _, _>::new(&taps[..], vec![C32::ZERO; h], [0.0f32; 0], up)
                .is_ok()
        );
        assert!(
            ResampleRealState::<f32, _, _, _>::new(&taps[..], vec![0.0f32; h], [0.0f32; 0], up, 3)
                .is_ok()
        );
        assert!(
            FirInterpRealState::<f32, _, _, _>::new(&taps[..], vec![0.0f32; h], [0.0f32; 0], up)
                .is_ok()
        );
        for got in [1usize, 2, work_len::<CQ15>(n, up).max(3)] {
            let r = ResampleState::<C32, _, _, _>::new(
                &taps[..],
                vec![C32::ZERO; h],
                vec![0.0f32; got],
                up,
                3,
            );
            mismatch(r, 0, got);
            let r = FirInterpState::<C32, _, _, _>::new(
                &taps[..],
                vec![C32::ZERO; h],
                vec![0.0f32; got],
                up,
            );
            mismatch(r, 0, got);
            let r = ResampleRealState::<f32, _, _, _>::new(
                &taps[..],
                vec![0.0f32; h],
                vec![0.0f32; got],
                up,
                3,
            );
            mismatch(r, 0, got);
            let r = FirInterpRealState::<f32, _, _, _>::new(
                &taps[..],
                vec![0.0f32; h],
                vec![0.0f32; got],
                up,
            );
            mismatch(r, 0, got);
        }
    }
}
