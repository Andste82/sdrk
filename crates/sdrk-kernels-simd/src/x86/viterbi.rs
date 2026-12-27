//! The paths of x86-64: SSE2 and SSE4.2 (eight butterflies per vector), AVX2 (sixteen) and
//! AVX-512 (thirty-two). See `generic::viterbi` for the form.

#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers"
)]
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_add_epi16, _mm_min_epi16, _mm_movemask_epi8, _mm_or_si128,
    _mm_packs_epi16, _mm_set1_epi16, _mm_setr_epi16, _mm_setzero_si128, _mm_shuffle_epi8,
    _mm_sign_epi16, _mm_sub_epi16, _mm_unpackhi_epi16, _mm_unpacklo_epi16, _mm_xor_si128,
    _mm256_add_epi16, _mm256_broadcastsi128_si256, _mm256_cmpgt_epi16, _mm256_max_epi16,
    _mm256_movemask_epi8, _mm256_or_si256, _mm256_packs_epi16, _mm256_permute2x128_si256,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sub_epi16, _mm256_unpackhi_epi16,
    _mm256_unpacklo_epi16, _mm512_add_epi16, _mm512_broadcast_i32x4, _mm512_cmpgt_epi16_mask,
    _mm512_max_epi16, _mm512_or_si512, _mm512_permutex2var_epi16, _mm512_setzero_si512,
    _mm512_shuffle_epi8, _mm512_sub_epi16, _pdep_u64,
};

use fearless_simd::prelude::*;
use fearless_simd::{i16x8, i16x16, i16x32, u8x16, u8x32, u8x64};

use crate::generic::viterbi::{BUF, COMBOS, Plan, settle};

/// The signs `2 c_i − 1` of the outputs 0, 1 and 2 in the table lanes `c = 0 … 7`.
const SIGN0: [i16; 8] = [-1, 1, -1, 1, -1, 1, -1, 1];
const SIGN1: [i16; 8] = [-1, -1, 1, 1, -1, -1, 1, 1];
const SIGN2: [i16; 8] = [-1, -1, -1, -1, 1, 1, 1, 1];

/// The soft value `i` of a step (0 beyond the outputs of the code).
#[inline(always)]
fn soft_at(q: &[i8], i: usize) -> i16 {
    i16::from(q.get(i).copied().unwrap_or(0))
}

/// The branch-metric tables `T0` (combinations 0 to 7) and `T1` (8 to 15) of the soft values
/// `q`: `Σ_i ±q_i` lane by lane (`psignw`); `T1 = T0 + 2 q_3`.
#[target_feature(enable = "sse4.2")]
#[inline]
fn tables(q: &[i8], n: usize) -> (__m128i, __m128i) {
    let sign = |s: [i16; 8]| _mm_setr_epi16(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    let v = |i: usize| _mm_set1_epi16(soft_at(q, i));
    let mut x = _mm_add_epi16(
        _mm_sign_epi16(v(0), sign(SIGN0)),
        _mm_sign_epi16(v(1), sign(SIGN1)),
    );
    if n >= 3 {
        x = _mm_add_epi16(x, _mm_sign_epi16(v(2), sign(SIGN2)));
    }
    if n == 4 {
        let v3 = v(3);
        (_mm_sub_epi16(x, v3), _mm_add_epi16(x, v3))
    } else {
        (x, x)
    }
}

// -----------------------------------------------------------------------------------------
// 128 bits: eight butterflies (sixteen states) per vector.

/// One vector of eight butterflies from the old metrics `lo`, `hi` and the branch metrics
/// `bm`: stores the sixteen new metrics in state order, returns their sixteen decision bits.
#[target_feature(enable = "sse2")]
#[inline]
fn block128<S: fearless_simd::Simd>(
    t: S,
    lo: __m128i,
    hi: __m128i,
    bm: __m128i,
    new: &mut [i16],
) -> u32 {
    let z = _mm_setzero_si128();
    let m00 = _mm_add_epi16(lo, bm);
    let m01 = _mm_sub_epi16(lo, bm);
    // `e = m0 − m1`, the negated differences of the path through the upper predecessor:
    // `new = m0 − min(e, 0)` and the decision `e < 0`, its sign bit (`e` never is −2^15 by
    // the bound of the metrics, so `e < 0` is `m1 − m0 > 0` of the scalar).
    let d = _mm_sub_epi16(lo, hi);
    let b2 = _mm_add_epi16(bm, bm);
    let ee = _mm_add_epi16(d, b2);
    let eo = _mm_sub_epi16(d, b2);
    let el = _mm_unpacklo_epi16(ee, eo);
    let eh = _mm_unpackhi_epi16(ee, eo);
    let nl = _mm_sub_epi16(_mm_unpacklo_epi16(m00, m01), _mm_min_epi16(el, z));
    let nh = _mm_sub_epi16(_mm_unpackhi_epi16(m00, m01), _mm_min_epi16(eh, z));
    let (n0, n1) = new.split_at_mut(8);
    i16x8::simd_from(t, nl).store_slice(n0);
    i16x8::simd_from(t, nh).store_slice(n1);
    // The saturating pack keeps the signs, `pmovmskb` takes them in state order.
    _mm_movemask_epi8(_mm_packs_epi16(el, eh)) as u32
}

/// The vectors of eight butterflies of the largest code at 128 bits.
const BLOCKS128: usize = crate::generic::viterbi::COMBOS / 8;

/// The steps at 128 bits. `$pre` holds a value per vector of the call (its shuffle indices or
/// sign masks, formed before the steps), `$tables` forms the tables of a step from its soft
/// values and `$bm` the branch metrics of a vector from its value and the tables. Every bound
/// is checked once before the steps; the value is `false` when one fails (never, by `BUF`,
/// `IDX` and `COMBOS`), `true` when every step is decoded.
macro_rules! steps128 {
    ($t:ident, $plan:ident, $soft:ident, $decisions:ident, $a:ident, $b:ident, $pre:ident,
     |$q:ident| $tables:expr, |$v:ident, $tab:ident| $bm:expr) => {{
        let blocks = $plan.blocks(8);
        let mask = $plan.state_mask() as u32;
        let (lo_end, hi_end, new_end) = (blocks * 8, $plan.half + blocks * 8, blocks * 16);
        let Some(pre) = $pre.get(..blocks) else {
            return false;
        };
        if hi_end > BUF || new_end > BUF {
            return false;
        }
        let (mut old, mut new): (&mut [i16; BUF], &mut [i16; BUF]) = (&mut *$a, &mut *$b);
        let mut steps = 0;
        for ($q, w) in $soft
            .chunks_exact($plan.n)
            .zip($decisions.chunks_exact_mut($plan.words))
        {
            let $tab = $tables;
            let (Some(lo), Some(hi), Some(nw)) = (
                old.get(..lo_end),
                old.get($plan.half..hi_end),
                new.get_mut(..new_end),
            ) else {
                return false;
            };
            let ld = |s: &[i16]| -> __m128i { i16x8::from_slice($t, s).into() };
            if blocks == 1 {
                if let (Some(&$v), Some(w0)) = (pre.first(), w.first_mut()) {
                    *w0 = block128($t, ld(lo), ld(hi), $bm, nw) & mask;
                }
            } else {
                for ((((l, h), o), wd), p) in lo
                    .chunks_exact(16)
                    .zip(hi.chunks_exact(16))
                    .zip(nw.chunks_exact_mut(32))
                    .zip(w.iter_mut())
                    .zip(pre.chunks_exact(2))
                {
                    let (l0, l1) = l.split_at(8);
                    let (h0, h1) = h.split_at(8);
                    let (o0, o1) = o.split_at_mut(16);
                    let [p0, p1] = [p.first().copied(), p.get(1).copied()];
                    let (Some($v), Some(v1)) = (p0, p1) else {
                        return false;
                    };
                    let b0 = block128($t, ld(l0), ld(h0), $bm, o0);
                    let $v = v1;
                    let b1 = block128($t, ld(l1), ld(h1), $bm, o1);
                    *wd = b0 | (b1 << 16);
                }
            }
            (old, new) = (new, old);
            steps += 1;
        }
        settle(steps, $plan.states, $a, $b);
        true
    }};
}

fearless_simd::kernel!(
    /// SSE4.2: the branch metrics from the tables by `pshufb`.
    pub(crate) fn sse4_2(
        t: Sse4_2,
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
    ) -> bool {
        // The shuffle indices of every vector of the call.
        let mut pre = [(_mm_setzero_si128(), _mm_setzero_si128()); BLOCKS128];
        for ((p, xa), xb) in pre
            .iter_mut()
            .zip(plan.idx_a.chunks_exact(16))
            .zip(plan.idx_b.chunks_exact(16))
        {
            *p = (
                u8x16::from_slice(t, xa).into(),
                u8x16::from_slice(t, xb).into(),
            );
        }
        let n = plan.n;
        // Two loops, with and without `T1`, so that no step tests it per vector.
        if plan.two {
            steps128!(
                t,
                plan,
                soft,
                decisions,
                a,
                b,
                pre,
                |q| tables(q, n),
                |v, tab| _mm_or_si128(_mm_shuffle_epi8(tab.0, v.0), _mm_shuffle_epi8(tab.1, v.1))
            )
        } else {
            steps128!(
                t,
                plan,
                soft,
                decisions,
                a,
                b,
                pre,
                |q| tables(q, n),
                |v, tab| _mm_shuffle_epi8(tab.0, v.0)
            )
        }
    }
);

fearless_simd::kernel!(
    /// SSE2, which has no byte shuffle: `b_j = Σ_i (q_i ^ m_ij) − Σ_i m_ij` with the sign masks
    /// `m_ij = 0` where output `i` of the register `2j` is 1 and `−1` where it is 0.
    pub(crate) fn sse2(
        t: Sse2,
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
    ) -> bool {
        // Per vector the sign masks of the four outputs and their sum.
        let mut masks = [[0i16; COMBOS]; 4];
        let mut sums = [0i16; COMBOS];
        for (j, &c) in plan.combo.iter().enumerate().take(plan.half) {
            let mut s = 0i16;
            for (i, m) in masks.iter_mut().enumerate().take(plan.n) {
                let v = if (c >> i) & 1 == 1 { 0 } else { -1 };
                if let Some(x) = m.get_mut(j) {
                    *x = v;
                }
                s += v;
            }
            if let Some(x) = sums.get_mut(j) {
                *x = s;
            }
        }
        let ld = |s: &[i16]| -> __m128i { i16x8::from_slice(t, s).into() };
        let mut pre = [[_mm_setzero_si128(); 5]; BLOCKS128];
        for (k, p) in pre.iter_mut().enumerate() {
            for (x, m) in p.iter_mut().zip(masks.iter().chain([&sums])) {
                if let Some(c) = m.get(k * 8..k * 8 + 8) {
                    *x = ld(c);
                }
            }
        }
        let n = plan.n;
        steps128!(
            t,
            plan,
            soft,
            decisions,
            a,
            b,
            pre,
            |q| [
                _mm_set1_epi16(soft_at(q, 0)),
                _mm_set1_epi16(soft_at(q, 1)),
                _mm_set1_epi16(soft_at(q, 2)),
                _mm_set1_epi16(soft_at(q, 3)),
            ],
            |v, tab| {
                let mut acc = _mm_xor_si128(tab[0], v[0]);
                acc = _mm_add_epi16(acc, _mm_xor_si128(tab[1], v[1]));
                if n >= 3 {
                    acc = _mm_add_epi16(acc, _mm_xor_si128(tab[2], v[2]));
                }
                if n == 4 {
                    acc = _mm_add_epi16(acc, _mm_xor_si128(tab[3], v[3]));
                }
                _mm_sub_epi16(acc, v[4])
            }
        )
    }
);

// -----------------------------------------------------------------------------------------
// AVX2: sixteen butterflies (thirty-two states, one decision word) per vector.

fearless_simd::kernel!(
    pub(crate) fn avx2(
        t: Avx2,
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
    ) -> bool {
        let blocks = plan.blocks(16);
        let mask = plan.state_mask() as u32;
        let z = _mm256_setzero_si256();
        let (Some(ia), Some(ib)) = (plan.idx_a.get(..blocks * 32), plan.idx_b.get(..blocks * 32))
        else {
            return false;
        };
        let (mut old, mut new): (&mut [i16; BUF], &mut [i16; BUF]) = (&mut *a, &mut *b);
        let mut steps = 0;
        for (q, w) in soft
            .chunks_exact(plan.n)
            .zip(decisions.chunks_exact_mut(plan.words))
        {
            let (t0, t1) = tables(q, plan.n);
            let (t0, t1) = (
                _mm256_broadcastsi128_si256(t0),
                _mm256_broadcastsi128_si256(t1),
            );
            let (Some(lo), Some(hi), Some(nw)) = (
                old.get(..blocks * 16),
                old.get(plan.half..plan.half + blocks * 16),
                new.get_mut(..blocks * 32),
            ) else {
                return false;
            };
            for (((((l, h), o), xa), xb), wd) in lo
                .chunks_exact(16)
                .zip(hi.chunks_exact(16))
                .zip(nw.chunks_exact_mut(32))
                .zip(ia.chunks_exact(32))
                .zip(ib.chunks_exact(32))
                .zip(w.iter_mut())
            {
                let lo: __m256i = i16x16::from_slice(t, l).into();
                let hi: __m256i = i16x16::from_slice(t, h).into();
                let mut bm = _mm256_shuffle_epi8(t0, u8x32::from_slice(t, xa).into());
                if plan.two {
                    bm = _mm256_or_si256(
                        bm,
                        _mm256_shuffle_epi8(t1, u8x32::from_slice(t, xb).into()),
                    );
                }
                let m00 = _mm256_add_epi16(lo, bm);
                let m01 = _mm256_sub_epi16(lo, bm);
                let d = _mm256_sub_epi16(hi, lo);
                let b2 = _mm256_add_epi16(bm, bm);
                let de = _mm256_sub_epi16(d, b2);
                let dodd = _mm256_add_epi16(d, b2);
                // Per 128-bit lane: `dl` the states 0 to 7 and 16 to 23 of the vector, `dh`
                // 8 to 15 and 24 to 31.
                let dl = _mm256_unpacklo_epi16(de, dodd);
                let dh = _mm256_unpackhi_epi16(de, dodd);
                let nl = _mm256_add_epi16(_mm256_unpacklo_epi16(m00, m01), _mm256_max_epi16(dl, z));
                let nh = _mm256_add_epi16(_mm256_unpackhi_epi16(m00, m01), _mm256_max_epi16(dh, z));
                let (o0, o1) = o.split_at_mut(16);
                i16x16::simd_from(t, _mm256_permute2x128_si256::<0x20>(nl, nh)).store_slice(o0);
                i16x16::simd_from(t, _mm256_permute2x128_si256::<0x31>(nl, nh)).store_slice(o1);
                // `packsswb` per lane: the states 0 to 15, then 16 to 31.
                let bits = _mm256_movemask_epi8(_mm256_packs_epi16(
                    _mm256_cmpgt_epi16(dl, z),
                    _mm256_cmpgt_epi16(dh, z),
                )) as u32;
                *wd = bits & mask;
            }
            (old, new) = (new, old);
            steps += 1;
        }
        settle(steps, plan.states, a, b);
        true
    }
);

// -----------------------------------------------------------------------------------------
// AVX-512: thirty-two butterflies (sixty-four states, two decision words) per vector.

/// The `vpermt2w` indices that interleave the even (`a`) and odd (`b`) states: the low and the
/// high half.
const ZIP_LO: [i16; 32] = [
    0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44,
    13, 45, 14, 46, 15, 47,
];
const ZIP_HI: [i16; 32] = [
    16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55, 24, 56, 25, 57, 26, 58, 27, 59,
    28, 60, 29, 61, 30, 62, 31, 63,
];

fearless_simd::kernel!(
    pub(crate) fn avx512(
        t: Avx512,
        plan: &Plan,
        soft: &[i8],
        decisions: &mut [u32],
        a: &mut [i16; BUF],
        b: &mut [i16; BUF],
    ) -> bool {
        let blocks = plan.blocks(32);
        let mask = plan.state_mask();
        let z = _mm512_setzero_si512();
        let zip_lo: __m512i = i16x32::from_slice(t, &ZIP_LO).into();
        let zip_hi: __m512i = i16x32::from_slice(t, &ZIP_HI).into();
        let (Some(ia), Some(ib)) = (plan.idx_a.get(..blocks * 64), plan.idx_b.get(..blocks * 64))
        else {
            return false;
        };
        let (mut old, mut new): (&mut [i16; BUF], &mut [i16; BUF]) = (&mut *a, &mut *b);
        let mut steps = 0;
        for (q, w) in soft
            .chunks_exact(plan.n)
            .zip(decisions.chunks_exact_mut(plan.words))
        {
            let (t0, t1) = tables(q, plan.n);
            let (t0, t1) = (_mm512_broadcast_i32x4(t0), _mm512_broadcast_i32x4(t1));
            let (Some(lo), Some(hi), Some(nw)) = (
                old.get(..blocks * 32),
                old.get(plan.half..plan.half + blocks * 32),
                new.get_mut(..blocks * 64),
            ) else {
                return false;
            };
            let mut words = w.iter_mut();
            for ((((l, h), o), xa), xb) in lo
                .chunks_exact(32)
                .zip(hi.chunks_exact(32))
                .zip(nw.chunks_exact_mut(64))
                .zip(ia.chunks_exact(64))
                .zip(ib.chunks_exact(64))
            {
                let lo: __m512i = i16x32::from_slice(t, l).into();
                let hi: __m512i = i16x32::from_slice(t, h).into();
                let mut bm = _mm512_shuffle_epi8(t0, u8x64::from_slice(t, xa).into());
                if plan.two {
                    bm = _mm512_or_si512(
                        bm,
                        _mm512_shuffle_epi8(t1, u8x64::from_slice(t, xb).into()),
                    );
                }
                let m00 = _mm512_add_epi16(lo, bm);
                let m01 = _mm512_sub_epi16(lo, bm);
                let d = _mm512_sub_epi16(hi, lo);
                let b2 = _mm512_add_epi16(bm, bm);
                let de = _mm512_sub_epi16(d, b2);
                let dodd = _mm512_add_epi16(d, b2);
                let ne = _mm512_add_epi16(m00, _mm512_max_epi16(de, z));
                let no = _mm512_add_epi16(m01, _mm512_max_epi16(dodd, z));
                let (o0, o1) = o.split_at_mut(32);
                i16x32::simd_from(t, _mm512_permutex2var_epi16(ne, zip_lo, no)).store_slice(o0);
                i16x32::simd_from(t, _mm512_permutex2var_epi16(ne, zip_hi, no)).store_slice(o1);
                // The decisions of the even states to the even bits, of the odd to the odd.
                let e = u64::from(_mm512_cmpgt_epi16_mask(de, z));
                let od = u64::from(_mm512_cmpgt_epi16_mask(dodd, z));
                let bits = (_pdep_u64(e, 0x5555_5555_5555_5555)
                    | _pdep_u64(od, 0xAAAA_AAAA_AAAA_AAAA))
                    & mask;
                if let Some(w0) = words.next() {
                    *w0 = bits as u32;
                }
                if let Some(w1) = words.next() {
                    *w1 = (bits >> 32) as u32;
                }
            }
            (old, new) = (new, old);
            steps += 1;
        }
        settle(steps, plan.states, a, b);
        true
    }
);
