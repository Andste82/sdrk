//! The element-wise loops of the scalar kernels in blocks of `N` samples (O6c, D3450), and the
//! ring of samples of the filters whose windows lie one sample apart ([`ring`], D3455).
//!
//! One form on every target that is fast without vectorisation and that the compilers still
//! vectorise: the samples are taken in blocks of `N` (a constant of each kernel), whose `N`
//! independent operations are written as a loop over the block's arrays of known length (which
//! the compiler unrolls into `N` operations), loaded and stored as whole blocks without bounds
//! checks; the samples after
//! the last whole block take the same operation one by one, once. On the microcontroller proxy
//! `scalar-a72` (vectorizers off) the plain loop over the samples spent its cycles on the loop
//! itself (a post-incremented load or store per slice and a branch per sample); a block shares
//! them among `N` samples, as CMSIS-DSP's unrolled loops do. With the vectorizers on, the blocks
//! are vectorised by the loop or the SLP vectorizer.
//!
//! The operation is the same function of the same operands in the same order for every sample,
//! so every result keeps its bits (and every NaN its operand). `N` is chosen per kernel from the
//! cycles of both measures (the module documentation of each kernel); it is no switch: the same
//! on every target.

/// `out[i] = f(input[i])` for every `i` below the shorter length, in blocks of `N`.
#[inline]
pub(super) fn map<A: Copy, B, const N: usize>(input: &[A], out: &mut [B], f: impl Fn(A) -> B) {
    let n = input.len().min(out.len());
    let (Some(input), Some(out)) = (input.get(..n), out.get_mut(..n)) else {
        return;
    };
    let (blocks, tail) = input.as_chunks::<N>();
    let (out_blocks, out_tail) = out.as_chunks_mut::<N>();
    for (o, x) in out_blocks.iter_mut().zip(blocks) {
        for (o, &x) in o.iter_mut().zip(x) {
            *o = f(x);
        }
    }
    for (o, &x) in out_tail.iter_mut().zip(tail) {
        *o = f(x);
    }
}

/// `out[i] = f(a[i], b[i])` for every `i` below the shortest length, in blocks of `N`.
#[inline]
pub(super) fn zip<A: Copy, B: Copy, C, const N: usize>(
    a: &[A],
    b: &[B],
    out: &mut [C],
    f: impl Fn(A, B) -> C,
) {
    let n = a.len().min(b.len()).min(out.len());
    let (Some(a), Some(b), Some(out)) = (a.get(..n), b.get(..n), out.get_mut(..n)) else {
        return;
    };
    let (a_blocks, a_tail) = a.as_chunks::<N>();
    let (b_blocks, b_tail) = b.as_chunks::<N>();
    let (out_blocks, out_tail) = out.as_chunks_mut::<N>();
    for ((o, x), y) in out_blocks.iter_mut().zip(a_blocks).zip(b_blocks) {
        for ((o, &x), &y) in o.iter_mut().zip(x).zip(y) {
            *o = f(x, y);
        }
    }
    for ((o, &x), &y) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *o = f(x, y);
    }
}

/// `(first[i], second[i]) = f(input[i])` for every `i` below the shortest length, in blocks of
/// `N`.
#[inline]
pub(super) fn unzip<A: Copy, B: Copy, const N: usize>(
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
    let (blocks, tail) = input.as_chunks::<N>();
    let (first_blocks, first_tail) = first.as_chunks_mut::<N>();
    let (second_blocks, second_tail) = second.as_chunks_mut::<N>();
    for ((p, q), x) in first_blocks.iter_mut().zip(second_blocks).zip(blocks) {
        for ((p, q), &x) in p.iter_mut().zip(q.iter_mut()).zip(x) {
            (*p, *q) = f(x);
        }
    }
    for ((p, q), &x) in first_tail.iter_mut().zip(second_tail).zip(tail) {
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

    #[test]
    fn every_sample_below_the_shortest_length_once_in_order() {
        // Every length up to three blocks and a tail, with longer and shorter outputs.
        for n in 0..40usize {
            let a: Vec<u32> = (0..n as u32).collect();
            let b: Vec<u32> = (0..n as u32).map(|v| 1000 + v).collect();
            for extra in [0usize, 3] {
                let mut out = std::vec![u32::MAX; n + extra];
                map::<_, _, 8>(&a, &mut out, |x| 2 * x);
                assert!(out[..n].iter().zip(&a).all(|(o, x)| *o == 2 * x));
                assert!(out[n..].iter().all(|&o| o == u32::MAX));
                let mut out = std::vec![u32::MAX; n + extra];
                zip::<_, _, _, 8>(&a, &b, &mut out, |x, y| x + 3 * y);
                assert!(
                    out[..n]
                        .iter()
                        .zip(a.iter().zip(&b))
                        .all(|(o, (x, y))| *o == x + 3 * y)
                );
                assert!(out[n..].iter().all(|&o| o == u32::MAX));
                let (mut p, mut q) = (std::vec![u32::MAX; n + extra], std::vec![u32::MAX; n]);
                unzip::<_, _, 4>(&a, &mut p, &mut q, |x| (x, x + 7));
                assert!(p[..n].iter().zip(&a).all(|(o, x)| o == x));
                assert!(q.iter().zip(&a).all(|(o, x)| *o == x + 7));
                assert!(p[n..].iter().all(|&o| o == u32::MAX));
            }
            // A shorter output: the input's samples beyond it are not read.
            if n > 0 {
                let mut out = std::vec![0u32; n - 1];
                map::<_, _, 4>(&a, &mut out, |x| x + 1);
                assert!(out.iter().zip(&a).all(|(o, x)| *o == x + 1));
            }
        }
    }
}
