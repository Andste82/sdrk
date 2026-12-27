//! The paths of x86-64: SSE2 and SSE4.2 (eight butterflies per vector), AVX2 (sixteen) and
//! AVX-512 (thirty-two). See `generic::viterbi` for the form.

#![allow(
    clippy::large_stack_frames,
    reason = "the lint counts the vector temporaries of the unrolled bodies before \
              optimization; the loops keep them in registers"
)]
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_add_epi16, _mm_and_si128, _mm_cvtsi32_si128, _mm_maddubs_epi16,
    _mm_max_epi16, _mm_min_epi16, _mm_movemask_epi8, _mm_or_si128, _mm_packs_epi16, _mm_set1_epi16,
    _mm_setr_epi16, _mm_setzero_si128, _mm_shuffle_epi8, _mm_sign_epi16, _mm_srli_epi16,
    _mm_sub_epi16, _mm_unpackhi_epi16, _mm_unpacklo_epi16, _mm_xor_si128, _mm256_add_epi16,
    _mm256_broadcastsi128_si256, _mm256_cmpgt_epi16, _mm256_max_epi16, _mm256_movemask_epi8,
    _mm256_or_si256, _mm256_packs_epi16, _mm256_permute2x128_si256, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_sub_epi16, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
    _mm512_add_epi16, _mm512_broadcast_i32x4, _mm512_cmpgt_epi16_mask, _mm512_max_epi16,
    _mm512_or_si512, _mm512_permutex2var_epi16, _mm512_setzero_si512, _mm512_shuffle_epi8,
    _mm512_sub_epi16, _pdep_u64,
};

use fearless_simd::prelude::*;
use fearless_simd::{Sse2, Sse4_2, i8x16, i16x8, i16x16, i16x32, u8x16, u8x32, u8x64};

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

// -----------------------------------------------------------------------------------------
// 128 bits, the codes with one, two or four whole vectors of butterflies (`k` 5 to 7): the
// renormalised metrics and their signed maximum (see `generic::viterbi`, the max form).

/// The multipliers of `pmaddubsw`: per `i16` lane `c = 0 … 7` the bytes `(s_0, s_1)` of the
/// signs `s_i = 2 c_i − 1` of combination `c`.
const S01: [i8; 16] = [-1, -1, 1, -1, -1, 1, 1, 1, -1, -1, 1, -1, -1, 1, 1, 1];
/// The bytes `(s_2, s_3)` with `s_3 = −1` (`T0`, the combinations 0 to 7).
const S23_0: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, 1, -1];
/// The bytes `(s_2, s_3)` with `s_3 = 1` (`T1`, the combinations 8 to 15).
const S23_1: [i8; 16] = [-1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
/// The corrections `−128 Σ_i s_i` of the biased bytes `q_i + 128` per lane `c`: two and three
/// outputs, four outputs for `T0` and for `T1`.
const K2: [i16; 8] = [256, 0, 0, -256, 256, 0, 0, -256];
const K3: [i16; 8] = [384, 128, 128, -128, 128, -128, -128, -384];
const K4_0: [i16; 8] = [512, 256, 256, 0, 256, 0, 0, -256];
const K4_1: [i16; 8] = [256, 0, 0, -256, 0, -256, -256, -512];
/// `pshufb` indices: the bytes 0, 1 (and 2, 3) of the soft values into every `i16` lane.
const BC01: [u8; 16] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
const BC23: [u8; 16] = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3];
/// The steps between two renormalisations of the max form (see `generic::viterbi`).
const RENORM: usize = crate::generic::viterbi::RENORM;

/// The branch-metric tables `T0` and `T1` of the `N` soft values `q` at SSE4.2: the bytes
/// `q_i + 128` (one scalar `xor`) multiplied by the signs and summed in pairs by `pmaddubsw`
/// (at most `2 · 255` in magnitude, never saturated), then the bias removed.
#[target_feature(enable = "sse4.2")]
#[inline]
fn tables_n<const N: usize>(t: Sse4_2, q: &[i8; N]) -> (__m128i, __m128i) {
    // The bytes `q_i + 128`, 0 beyond the outputs.
    let b = |i: usize| q.get(i).map_or(0x80, |&v| v as u8);
    let w = if N == 2 {
        u32::from(u16::from_le_bytes([b(0), b(1)])) ^ 0x8080
    } else {
        u32::from_le_bytes([b(0), b(1), b(2), b(3)]) ^ 0x8080_8080
    };
    let x = _mm_cvtsi32_si128(w as i32);
    let ld8 = |s: &[i8; 16]| -> __m128i { i8x16::from_slice(t, s).into() };
    let ldu = |s: &[u8; 16]| -> __m128i { u8x16::from_slice(t, s).into() };
    let ld16 = |s: &[i16; 8]| -> __m128i { i16x8::from_slice(t, s).into() };
    let p01 = _mm_maddubs_epi16(_mm_shuffle_epi8(x, ldu(&BC01)), ld8(&S01));
    if N == 2 {
        let t0 = _mm_add_epi16(p01, ld16(&K2));
        return (t0, t0);
    }
    let x23 = _mm_shuffle_epi8(x, ldu(&BC23));
    if N == 3 {
        // The byte 3 of `w` is 0, so the sign of output 3 multiplies 0.
        let t0 = _mm_add_epi16(
            _mm_add_epi16(p01, _mm_maddubs_epi16(x23, ld8(&S23_0))),
            ld16(&K3),
        );
        return (t0, t0);
    }
    let t0 = _mm_add_epi16(
        _mm_add_epi16(p01, _mm_maddubs_epi16(x23, ld8(&S23_0))),
        ld16(&K4_0),
    );
    let t1 = _mm_add_epi16(
        _mm_add_epi16(p01, _mm_maddubs_epi16(x23, ld8(&S23_1))),
        ld16(&K4_1),
    );
    (t0, t1)
}

/// The steps of the max form at 128 bits in a function generic over `B` (the vectors of eight
/// butterflies, `B` 1, 2 or 4) and `N` (the outputs). `$pre` holds a value per vector (formed
/// before the steps), `$tables` forms the tables of a step from its `N` soft values (one step
/// ahead), `$bm` the branch metrics of a vector from its value and the tables. The metrics
/// alternate between `a` and `b` as in `steps128!`; the final metrics end in `a`. The value is
/// `false` when a bound fails (never, by the dispatch and `BUF`), `true` when every step is
/// decoded.
macro_rules! steps128_max {
    ($t:ident, $plan:ident, $soft:ident, $decisions:ident, $a:ident, $b:ident, $pre:ident,
     |$q:ident| $tables:expr, |$v:ident, $tab:ident| $bm:expr) => {{
        let t = $t;
        let words = B.div_ceil(2);
        let Some(pre) = $pre.get(..B) else {
            return false;
        };
        if words != $plan.words || $plan.half != 8 * B {
            return false;
        }
        let ld = |s: &[i16]| -> __m128i { i16x8::from_slice(t, s).into() };
        let high = _mm_set1_epi16(0xFF00u16 as i16);
        let (mut old, mut new): (&mut [i16; BUF], &mut [i16; BUF]) = (&mut *$a, &mut *$b);
        let mut steps = 0;
        // The tables of a step are formed one step ahead, so that their latency overlaps
        // the vectors of the step before.
        let (qs, _) = $soft.as_chunks::<N>();
        let mut ahead = qs.iter();
        let Some($q) = ahead.next() else {
            return true;
        };
        let mut next = $tables;
        for wc in $decisions.chunks_mut(RENORM * words) {
            for w in wc.chunks_exact_mut(words) {
                let $tab = next;
                if let Some($q) = ahead.next() {
                    next = $tables;
                }
                let (Some(lo), Some(hi), Some(nw)) = (
                    old.get(..8 * B),
                    old.get(8 * B..16 * B),
                    new.get_mut(..16 * B),
                ) else {
                    return false;
                };
                let mut bits = [0u32; B];
                for ((((l, h), &$v), o), bit) in lo
                    .chunks_exact(8)
                    .zip(hi.chunks_exact(8))
                    .zip(pre)
                    .zip(nw.chunks_exact_mut(16))
                    .zip(bits.iter_mut())
                {
                    let (lo, hi) = (ld(l), ld(h));
                    let bm = $bm;
                    let m00 = _mm_add_epi16(lo, bm);
                    let m01 = _mm_sub_epi16(lo, bm);
                    let m10 = _mm_sub_epi16(hi, bm);
                    let m11 = _mm_add_epi16(hi, bm);
                    // The metrics are exact (renormalised), so the signed maximum is the
                    // selection of the scalar, and `e = m00 − max(m00, m10)` is negative
                    // exactly where the path through the upper predecessor is strictly better
                    // (a tie keeps the lower one): its sign is the decision, formed in place
                    // of `m00` with no register copy.
                    let ne = _mm_max_epi16(m10, m00);
                    let ee = _mm_sub_epi16(m00, ne);
                    let no = _mm_max_epi16(m11, m01);
                    let eo = _mm_sub_epi16(m01, no);
                    let (o0, o1) = o.split_at_mut(8);
                    i16x8::simd_from(t, _mm_unpacklo_epi16(ne, no)).store_slice(o0);
                    i16x8::simd_from(t, _mm_unpackhi_epi16(ne, no)).store_slice(o1);
                    // The sign of `ee` into the low byte of each lane, the sign of `eo` stays
                    // in the high byte: `pmovmskb` takes the decisions in state order.
                    let x = _mm_or_si128(_mm_srli_epi16::<8>(ee), _mm_and_si128(eo, high));
                    *bit = _mm_movemask_epi8(x) as u32;
                }
                if B == 1 {
                    if let (Some(w0), Some(&b0)) = (w.first_mut(), bits.first()) {
                        *w0 = b0;
                    }
                } else {
                    for (wd, p) in w.iter_mut().zip(bits.chunks_exact(2)) {
                        if let [b0, b1] = p {
                            *wd = b0 | (b1 << 16);
                        }
                    }
                }
                (old, new) = (new, old);
                steps += 1;
            }
            // The metric of state 0 subtracted from every metric.
            if let Some(m) = old.get_mut(..16 * B) {
                let c = _mm_set1_epi16(m.first().copied().unwrap_or(0));
                for s in m.chunks_exact_mut(8) {
                    let x = _mm_sub_epi16(ld(s), c);
                    i16x8::simd_from(t, x).store_slice(s);
                }
            }
        }
        settle(steps, $plan.states, $a, $b);
        true
    }};
}

/// The max form at SSE4.2: the tables by `pmaddubsw`, the branch metrics by `pshufb`.
#[target_feature(enable = "sse4.2")]
#[inline]
fn sse4_2_max<const B: usize, const N: usize>(
    t: Sse4_2,
    plan: &Plan,
    soft: &[i8],
    decisions: &mut [u32],
    a: &mut [i16; BUF],
    b: &mut [i16; BUF],
) -> bool {
    let mut pre = [(_mm_setzero_si128(), _mm_setzero_si128()); B];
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
    steps128_max!(
        t,
        plan,
        soft,
        decisions,
        a,
        b,
        pre,
        |q| tables_n::<N>(t, q),
        |v, tab| if N == 4 {
            _mm_or_si128(_mm_shuffle_epi8(tab.0, v.0), _mm_shuffle_epi8(tab.1, v.1))
        } else {
            _mm_shuffle_epi8(tab.0, v.0)
        }
    )
}

/// The max form at SSE2: the branch metrics from the sign masks.
#[target_feature(enable = "sse2")]
#[inline]
fn sse2_max<const B: usize, const N: usize>(
    t: Sse2,
    plan: &Plan,
    soft: &[i8],
    decisions: &mut [u32],
    a: &mut [i16; BUF],
    b: &mut [i16; BUF],
    pre: &[[__m128i; 5]],
) -> bool {
    steps128_max!(
        t,
        plan,
        soft,
        decisions,
        a,
        b,
        pre,
        |q| {
            let mut s = [_mm_setzero_si128(); N];
            for (x, &v) in s.iter_mut().zip(q) {
                *x = _mm_set1_epi16(i16::from(v));
            }
            s
        },
        |v, tab| {
            let acc = tab
                .iter()
                .zip(&v)
                .map(|(&s, &m)| _mm_xor_si128(s, m))
                .reduce(|x, y| _mm_add_epi16(x, y))
                .unwrap_or(v[4]);
            _mm_sub_epi16(acc, v[4])
        }
    )
}

/// The max form for the codes it holds (`k` 5 to 7: one, two or four whole vectors of
/// butterflies), `None` for the others.
macro_rules! max128 {
    ($f:ident, $plan:ident, $($arg:expr),*) => {
        match ($plan.half, $plan.n) {
            (8, 2) => Some($f::<1, 2>($($arg),*)),
            (8, 3) => Some($f::<1, 3>($($arg),*)),
            (8, 4) => Some($f::<1, 4>($($arg),*)),
            (16, 2) => Some($f::<2, 2>($($arg),*)),
            (16, 3) => Some($f::<2, 3>($($arg),*)),
            (16, 4) => Some($f::<2, 4>($($arg),*)),
            (32, 2) => Some($f::<4, 2>($($arg),*)),
            (32, 3) => Some($f::<4, 3>($($arg),*)),
            (32, 4) => Some($f::<4, 4>($($arg),*)),
            _ => None,
        }
    };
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
        if let Some(done) = max128!(sse4_2_max, plan, t, plan, soft, decisions, a, b) {
            return done;
        }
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
        if let Some(done) = max128!(sse2_max, plan, t, plan, soft, decisions, a, b, &pre) {
            return done;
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
