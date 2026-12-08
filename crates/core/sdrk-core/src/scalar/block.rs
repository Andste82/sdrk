//! The element-wise loops of the scalar kernels in blocks of `K L` samples (O6c, D3450; O6d,
//! D3483), and the ring of samples of the filters whose windows lie one sample apart ([`ring`],
//! D3455).
//!
//! One form on every target that is fast without vectorisation and that LLVM's loop vectorizer
//! takes. A block of `K L` samples is `K` runs of `L` consecutive samples; the loop over the
//! block takes, for each lane `i` of `0..L`, the sample `i` of every run: `K` independent
//! operations per step, which the compiler writes out (the `K` of O6c, chosen per kernel, which
//! shares the pointer updates and the branch of the step among `K` samples on the
//! microcontroller proxy `scalar-a72`, as CMSIS-DSP's unrolled loops do), while the loop over the
//! `L` lanes stays a loop with a known trip count: its accesses are `K` streams of consecutive
//! samples, which the loop vectorizer turns into whole vectors of each run.
//!
//! Why the runs: O6c took blocks of `K` consecutive samples, which the compiler unrolls before the
//! loop vectorizer sees them. The vectorizer then saw a loop over whole blocks whose accesses
//! are interleaved groups of `K` (of `2 K` for a complex sample) and LLVM forms such groups only
//! up to 8 members (`max-interleave-group-factor`); above, it vectorised the loop with one block
//! per lane, each vector built from single lanes (`add` `CQ15` at `simd128` 0.39 to 5.93 cycles
//! per sample, IO6c-1). `L` is a multiple of the vector width of every level for the kernel's
//! sample type where the proxy allows it (the module documentation of each kernel).
//!
//! The samples after the last whole block of `K L` take the blocks of `K` of O6c, the last ones
//! one by one, so that no length is slower on the proxy than in the form of O6c.
//!
//! The operation is the same function of the same operands in the same order for every sample,
//! so every result keeps its bits (and every NaN its operand). `K` and `L` are chosen per kernel
//! from the cycles of both measures; they are no switch: the same on every target.

/// `L` of the kernels whose blocks stay `K` consecutive samples, the form of O6c (one lane: the
/// block of `K L` samples is one block of `K`). The `f32` and `C32` kernels and the conversions
/// keep it (D3483): in runs, the proxy loses the paired loads of consecutive `f32` values
/// (`ldp`) and the immediate offsets of its loads and stores, and their vector code lost
/// little in O6c.
pub(super) const CONSECUTIVE: usize = 1;

/// `L` of 16 lanes: a whole vector of 16-bit values at `avx512` for a complex `Q15` sample
/// (32 lanes of 16 bits) and two at `avx2`, and few enough samples per block of `K L` that the
/// step from one block to the next costs the proxy less than 0.5 % (D3483).
pub(super) const LANES_16: usize = 16;

/// `L` of 32 lanes, for the kernels whose step of `K` samples is short, so that the step from
/// one block to the next costs the proxy less than 0.5 % (D3483).
pub(super) const LANES_32: usize = 32;

/// `out[i] = f(input[i])` for every `i` below the shorter length, in blocks of `K L` (the module
/// documentation).
#[inline]
pub(super) fn map<A: Copy, B, const K: usize, const L: usize>(
    input: &[A],
    out: &mut [B],
    f: impl Fn(A) -> B,
) {
    let n = input.len().min(out.len());
    let (Some(input), Some(out)) = (input.get(..n), out.get_mut(..n)) else {
        return;
    };
    let blocks = input.as_chunks::<L>().0.as_chunks::<K>().0;
    let out_blocks = out.as_chunks_mut::<L>().0.as_chunks_mut::<K>().0;
    for (o, x) in out_blocks.iter_mut().zip(blocks) {
        // `i < L`, the length of every run: the compiler removes the checks of `get`.
        for i in 0..L {
            for (o, x) in o.iter_mut().zip(x) {
                if let (Some(o), Some(&x)) = (o.get_mut(i), x.get(i)) {
                    *o = f(x);
                }
            }
        }
    }
    let done = blocks.len() * K * L;
    let (Some(rest), Some(out_rest)) = (input.get(done..), out.get_mut(done..)) else {
        return;
    };
    let (rest_blocks, rest_tail) = rest.as_chunks::<K>();
    let (out_rest_blocks, out_rest_tail) = out_rest.as_chunks_mut::<K>();
    for (o, x) in out_rest_blocks.iter_mut().zip(rest_blocks) {
        for (o, &x) in o.iter_mut().zip(x) {
            *o = f(x);
        }
    }
    for (o, &x) in out_rest_tail.iter_mut().zip(rest_tail) {
        *o = f(x);
    }
}

/// `out[i] = f(a[i], b[i])` for every `i` below the shortest length, in blocks of `K L` (the
/// module documentation).
#[inline]
pub(super) fn zip<A: Copy, B: Copy, C, const K: usize, const L: usize>(
    a: &[A],
    b: &[B],
    out: &mut [C],
    f: impl Fn(A, B) -> C,
) {
    let n = a.len().min(b.len()).min(out.len());
    let (Some(a), Some(b), Some(out)) = (a.get(..n), b.get(..n), out.get_mut(..n)) else {
        return;
    };
    let a_blocks = a.as_chunks::<L>().0.as_chunks::<K>().0;
    let b_blocks = b.as_chunks::<L>().0.as_chunks::<K>().0;
    let out_blocks = out.as_chunks_mut::<L>().0.as_chunks_mut::<K>().0;
    for ((o, x), y) in out_blocks.iter_mut().zip(a_blocks).zip(b_blocks) {
        // `i < L`, the length of every run: the compiler removes the checks of `get`.
        for i in 0..L {
            for ((o, x), y) in o.iter_mut().zip(x).zip(y) {
                if let (Some(o), Some(&x), Some(&y)) = (o.get_mut(i), x.get(i), y.get(i)) {
                    *o = f(x, y);
                }
            }
        }
    }
    let done = a_blocks.len() * K * L;
    let (Some(a_rest), Some(b_rest), Some(out_rest)) =
        (a.get(done..), b.get(done..), out.get_mut(done..))
    else {
        return;
    };
    let (a_rest_blocks, a_rest_tail) = a_rest.as_chunks::<K>();
    let (b_rest_blocks, b_rest_tail) = b_rest.as_chunks::<K>();
    let (out_rest_blocks, out_rest_tail) = out_rest.as_chunks_mut::<K>();
    for ((o, x), y) in out_rest_blocks
        .iter_mut()
        .zip(a_rest_blocks)
        .zip(b_rest_blocks)
    {
        for ((o, &x), &y) in o.iter_mut().zip(x).zip(y) {
            *o = f(x, y);
        }
    }
    for ((o, &x), &y) in out_rest_tail.iter_mut().zip(a_rest_tail).zip(b_rest_tail) {
        *o = f(x, y);
    }
}

/// `(first[i], second[i]) = f(input[i])` for every `i` below the shortest length, in blocks of
/// `K L` (the module documentation).
#[inline]
pub(super) fn unzip<A: Copy, B: Copy, const K: usize, const L: usize>(
    input: &[A],
    first: &mut [B],
    second: &mut [B],
    f: impl Fn(A) -> (B, B),
) {
    let n = input.len().min(first.len()).min(second.len());
    let (Some(input), Some(first), Some(second)) =
        (input.get(..n), first.get_mut(..n), second.get_mut(..n))
    else {
        return;
    };
    let blocks = input.as_chunks::<L>().0.as_chunks::<K>().0;
    let first_blocks = first.as_chunks_mut::<L>().0.as_chunks_mut::<K>().0;
    let second_blocks = second.as_chunks_mut::<L>().0.as_chunks_mut::<K>().0;
    for ((p, q), x) in first_blocks.iter_mut().zip(second_blocks).zip(blocks) {
        // `i < L`, the length of every run: the compiler removes the checks of `get`.
        for i in 0..L {
            for ((p, q), x) in p.iter_mut().zip(q.iter_mut()).zip(x) {
                if let (Some(p), Some(q), Some(&x)) = (p.get_mut(i), q.get_mut(i), x.get(i)) {
                    (*p, *q) = f(x);
                }
            }
        }
    }
    let done = blocks.len() * K * L;
    let (Some(rest), Some(first_rest), Some(second_rest)) = (
        input.get(done..),
        first.get_mut(done..),
        second.get_mut(done..),
    ) else {
        return;
    };
    let (rest_blocks, rest_tail) = rest.as_chunks::<K>();
    let (first_rest_blocks, first_rest_tail) = first_rest.as_chunks_mut::<K>();
    let (second_rest_blocks, second_rest_tail) = second_rest.as_chunks_mut::<K>();
    for ((p, q), x) in first_rest_blocks
        .iter_mut()
        .zip(second_rest_blocks)
        .zip(rest_blocks)
    {
        for ((p, q), &x) in p.iter_mut().zip(q.iter_mut()).zip(x) {
            (*p, *q) = f(x);
        }
    }
    for ((p, q), &x) in first_rest_tail
        .iter_mut()
        .zip(second_rest_tail)
        .zip(rest_tail)
    {
        (*p, *q) = f(x);
    }
}

/// The taps `R c .. R c + R` of contiguous taps for [`ring`]; past the last whole block of `R`
/// the taps that remain, the rest of the array at the default (the steps of [`ring`] after the
/// last whole block take only as many taps as there are samples).
#[allow(
    clippy::inline_always,
    reason = "the ring must stay in registers in the hot loops"
)]
#[inline(always)]
pub(super) fn unit_taps<H: Copy + Default, const R: usize>(taps: &[H], c: usize) -> [H; R] {
    let (blocks, rest) = taps.as_chunks::<R>();
    if let Some(h) = blocks.get(c) {
        return *h;
    }
    let mut h = [H::default(); R];
    for (h, t) in h.iter_mut().zip(rest) {
        *h = *t;
    }
    h
}

/// [`unit_taps`] of taps `i` at `taps[i l]` (a polyphase branch, the even taps of a halfband
/// filter).
#[allow(
    clippy::inline_always,
    reason = "the ring must stay in registers in the hot loops"
)]
#[inline(always)]
pub(super) fn strided_taps<H: Copy + Default, const R: usize>(
    taps: &[H],
    l: usize,
    c: usize,
) -> [H; R] {
    // The callers take only the taps below the length; an index past the end reads the last
    // tap instead (a select, not a branch per tap), which they leave unused.
    let mut h = [H::default(); R];
    let Some(last) = taps.len().checked_sub(1) else {
        return h;
    };
    let mut i = c * R * l;
    for h in &mut h {
        if let Some(t) = taps.get(i.min(last)) {
            *h = *t;
        }
        i += l;
    }
    h
}

/// The `R` sums of a filter of `len` taps over windows one sample apart: sum `t` adds
/// `mac(acc, h(i), w[t + len - 1 - i])` for the taps `i` ascending (`h(i)` element `i mod R` of
/// `taps(i / R)`), each sum on its own accumulator, so in the order of one output alone (O6c,
/// D3455). `None` if `w` is shorter than `len + R - 1`.
///
/// The samples of the `R` sums at one tap are `R` consecutive samples, and at the next tap the
/// same samples moved by one: the ring of `R` samples takes one new sample per tap and passes
/// the others on, so a tap loads one sample and its tap value instead of `R` samples (the form
/// of CMSIS-DSP's unrolled `arm_fir_f32` and `arm_fir_q15`). The taps are taken in blocks of
/// `R`, in which the moves of the ring are register names once the compiler has unrolled the
/// block; the taps after the last whole block take the same steps one by one. With the
/// vectorizers on, the products of one tap are `R` products of consecutive samples, which the
/// SLP vectorizer forms from the loads of the ring.
#[allow(
    clippy::inline_always,
    reason = "the ring must stay in registers in the hot loops"
)]
#[inline(always)]
pub(super) fn ring<X: Copy, H: Copy, A: Copy, const R: usize>(
    len: usize,
    w: &[X],
    taps: &impl Fn(usize) -> [H; R],
    zero: A,
    mac: &impl Fn(&mut A, H, X),
) -> Option<[A; R]> {
    let w = w.get(..len + R - 1)?;
    let (head, after) = w.split_at_checked(len)?;
    // Before tap 0 the ring holds `w[len + t]`: the step of tap 0 moves `w[len - 1]` in at the
    // front and the last value (which no sum takes) out.
    let mut ring = [*w.first()?; R];
    for (r, x) in ring.iter_mut().zip(after) {
        *r = *x;
    }
    let mut acc = [zero; R];
    let step = |acc: &mut [A; R], ring: &mut [X; R], h: H, x: X| {
        let mut next = [x; R];
        for (n, r) in next.iter_mut().skip(1).zip(ring.iter()) {
            *n = *r;
        }
        *ring = next;
        for (a, r) in acc.iter_mut().zip(ring.iter()) {
            mac(a, h, *r);
        }
    };
    // Tap `i` takes the sample `w[len - 1 - i]`: the blocks of `R` samples from the end.
    let (rest, blocks) = head.as_rchunks::<R>();
    let mut c = 0;
    for xs in blocks.iter().rev() {
        for (h, x) in taps(c).into_iter().zip(xs.iter().rev()) {
            step(&mut acc, &mut ring, h, *x);
        }
        c += 1;
    }
    if !rest.is_empty() {
        for (h, x) in taps(c).into_iter().zip(rest.iter().rev()) {
            step(&mut acc, &mut ring, h, *x);
        }
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// [`map`], [`zip`] and [`unzip`] with `K` samples per step and `L` lanes, at every length
    /// up to three blocks of `K L` and a rest of blocks of `K` and single samples, with longer
    /// and shorter outputs.
    fn check<const K: usize, const L: usize>() {
        for n in 0..3 * K * L + 2 * K + 3 {
            let a: Vec<u32> = (0..n as u32).collect();
            let b: Vec<u32> = (0..n as u32).map(|v| 1000 + v).collect();
            for extra in [0usize, 3] {
                let mut out = std::vec![u32::MAX; n + extra];
                map::<_, _, K, L>(&a, &mut out, |x| 2 * x);
                assert!(out[..n].iter().zip(&a).all(|(o, x)| *o == 2 * x));
                assert!(out[n..].iter().all(|&o| o == u32::MAX));
                let mut out = std::vec![u32::MAX; n + extra];
                zip::<_, _, _, K, L>(&a, &b, &mut out, |x, y| x + 3 * y);
                assert!(
                    out[..n]
                        .iter()
                        .zip(a.iter().zip(&b))
                        .all(|(o, (x, y))| *o == x + 3 * y)
                );
                assert!(out[n..].iter().all(|&o| o == u32::MAX));
                let (mut p, mut q) = (std::vec![u32::MAX; n + extra], std::vec![u32::MAX; n]);
                unzip::<_, _, K, L>(&a, &mut p, &mut q, |x| (x, x + 7));
                assert!(p[..n].iter().zip(&a).all(|(o, x)| o == x));
                assert!(q.iter().zip(&a).all(|(o, x)| *o == x + 7));
                assert!(p[n..].iter().all(|&o| o == u32::MAX));
            }
            // A shorter output: the input's samples beyond it are not read.
            if n > 0 {
                let mut out = std::vec![0u32; n - 1];
                map::<_, _, K, L>(&a, &mut out, |x| x + 1);
                assert!(out.iter().zip(&a).all(|(o, x)| *o == x + 1));
            }
        }
    }

    #[test]
    fn every_sample_below_the_shortest_length_once_in_order() {
        check::<1, 1>();
        check::<2, 3>();
        check::<4, 8>();
        check::<8, 4>();
        check::<8, 16>();
    }
}
