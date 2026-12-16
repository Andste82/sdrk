//! The element-wise loops of the scalar kernels in blocks of `K L` samples (O6c, D3450; O6d,
//! D3483), and the taps in blocks of the filters whose windows lie one sample apart
//! ([`unit_taps`], [`strided_taps`]; the groups of `tap_blocks` in `scalar/decim.rs`, O6e).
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
/// block of `K L` samples is one block of `K`). Most `f32` and `C32` kernels keep it (D3483):
/// in runs, the proxy loses the paired loads of consecutive `f32` values (`ldp`) and the
/// immediate offsets of its loads and stores, and their vector code lost little in O6c (the
/// runs of pairs of [`map_pairs`] and [`unzip_pairs`] keep the paired loads: `mag` `C32` and
/// the conversions to `f32`, D3507, D3514, D3515; `deinterleave` `C32` until O16, D3518).
/// `interleave`, `deinterleave` and `mul` `C32` take runs of lanes since O16 (D3901): the
/// vectorised levels come first (rule 27).
pub(super) const CONSECUTIVE: usize = 1;

/// `L` of 32 lanes: a multiple of the vector width of every level for 16-bit values (32 lanes at
/// `avx512`), and enough lanes that the step from one block of `K L` samples to the next costs
/// the proxy about 0.1 % (in 16 lanes 0.5 % to 1.8 %, CI run 48040511172, D3483).
pub(super) const LANES_32: usize = 32;

/// `out[i] = f(input[i])` for every `i` below the shorter length, in blocks of `K L` (the module
/// documentation).
#[inline]
pub(super) fn map<A: Copy, B, const K: usize, const L: usize>(
    input: &[A],
    out: &mut [B],
    f: impl Fn(A) -> B,
) {
    map_with::<_, _, K, L>(input, out, |o, &x| *o = f(x));
}

/// [`map`] over pairs of consecutive samples (O6e): a block is `K` runs of `L` lanes of two
/// consecutive samples, so that the two samples of a lane are the two values of one paired load
/// or store of the proxy (`ldp`, `stp`); the last sample of an odd length on its own. Each
/// value of a pair is stored on its own: a pair returned as one array is one 64-bit integer to
/// LLVM, which the proxy then assembles in a general register before a single store.
#[inline]
pub(super) fn map_pairs<A: Copy, B, const K: usize, const L: usize>(
    input: &[A],
    out: &mut [B],
    f: impl Fn(A) -> B,
) {
    let n = input.len().min(out.len());
    let (Some(input), Some(out)) = (input.get(..n), out.get_mut(..n)) else {
        return;
    };
    let (pairs, tail) = input.as_chunks::<2>();
    let (out_pairs, out_tail) = out.as_chunks_mut::<2>();
    map_with::<_, _, K, L>(pairs, out_pairs, |[o0, o1], &[x0, x1]| {
        *o0 = f(x0);
        *o1 = f(x1);
    });
    for (o, &x) in out_tail.iter_mut().zip(tail) {
        *o = f(x);
    }
}

/// The loops of [`map`]: `g(&mut out[i], &input[i])`.
#[inline]
fn map_with<A, B, const K: usize, const L: usize>(
    input: &[A],
    out: &mut [B],
    g: impl Fn(&mut B, &A),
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
                if let (Some(o), Some(x)) = (o.get_mut(i), x.get(i)) {
                    g(o, x);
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
        for (o, x) in o.iter_mut().zip(x) {
            g(o, x);
        }
    }
    for (o, x) in out_rest_tail.iter_mut().zip(rest_tail) {
        g(o, x);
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
    zip_with::<_, _, _, K, L>(a, b, out, |o, &x, &y| *o = f(x, y));
}

/// The loops of [`zip`]: `g(&mut out[i], &a[i], &b[i])`.
#[inline]
fn zip_with<A, B, C, const K: usize, const L: usize>(
    a: &[A],
    b: &[B],
    out: &mut [C],
    g: impl Fn(&mut C, &A, &B),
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
                if let (Some(o), Some(x), Some(y)) = (o.get_mut(i), x.get(i), y.get(i)) {
                    g(o, x, y);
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
        for ((o, x), y) in o.iter_mut().zip(x).zip(y) {
            g(o, x, y);
        }
    }
    for ((o, x), y) in out_rest_tail.iter_mut().zip(a_rest_tail).zip(b_rest_tail) {
        g(o, x, y);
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
    unzip_with::<_, _, K, L>(input, first, second, |p, q, &x| (*p, *q) = f(x));
}

/// [`unzip`] over pairs of consecutive samples (O6e, D3518), as [`map_pairs`]: a block is `K`
/// runs of `L` lanes of two consecutive samples, so that the two samples of a lane are one
/// paired load of the proxy (`ldp`) and the two values of each output one paired store (`stp`);
/// the last sample of an odd length on its own.
#[allow(
    dead_code,
    reason = "a block form of rule 27; since O16 no kernel takes it (`deinterleave` `C32` takes runs of lanes, D3901), its test keeps it"
)]
#[inline]
pub(super) fn unzip_pairs<A: Copy, B: Copy, const K: usize, const L: usize>(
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
    let (pairs, tail) = input.as_chunks::<2>();
    let (first_pairs, first_tail) = first.as_chunks_mut::<2>();
    let (second_pairs, second_tail) = second.as_chunks_mut::<2>();
    unzip_with::<_, _, K, L>(
        pairs,
        first_pairs,
        second_pairs,
        |[p0, p1], [q0, q1], &[x0, x1]| {
            (*p0, *q0) = f(x0);
            (*p1, *q1) = f(x1);
        },
    );
    for ((p, q), &x) in first_tail.iter_mut().zip(second_tail).zip(tail) {
        (*p, *q) = f(x);
    }
}

/// The loops of [`unzip`]: `g(&mut first[i], &mut second[i], &input[i])`.
#[inline]
fn unzip_with<A, B, const K: usize, const L: usize>(
    input: &[A],
    first: &mut [B],
    second: &mut [B],
    g: impl Fn(&mut B, &mut B, &A),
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
                if let (Some(p), Some(q), Some(x)) = (p.get_mut(i), q.get_mut(i), x.get(i)) {
                    g(p, q, x);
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
        for ((p, q), x) in p.iter_mut().zip(q.iter_mut()).zip(x) {
            g(p, q, x);
        }
    }
    for ((p, q), x) in first_rest_tail
        .iter_mut()
        .zip(second_rest_tail)
        .zip(rest_tail)
    {
        g(p, q, x);
    }
}

/// The taps `R c .. R c + R` of contiguous taps; past the last whole block of `R` the taps that
/// remain, the rest of the array at the default (the callers take only the taps below the
/// length).
#[allow(
    clippy::inline_always,
    reason = "the taps of a block must stay in registers in the hot loops"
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
    reason = "the taps of a block must stay in registers in the hot loops"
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    /// [`map`], [`map_pairs`], [`zip`], [`unzip`] and [`unzip_pairs`] with `K` samples (or pairs)
    /// per step and `L` lanes, at every length up to three blocks of pairs of `2 K L` and a rest
    /// of blocks of `K` pairs, single pairs and an odd last sample, with longer and shorter
    /// outputs.
    fn check<const K: usize, const L: usize>() {
        for n in 0..2 * (3 * K * L + 2 * K) + 3 {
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
            for extra in [0usize, 1, 3] {
                let mut out = std::vec![u32::MAX; n + extra];
                map_pairs::<_, _, K, L>(&a, &mut out, |x| 3 * x);
                assert!(out[..n].iter().zip(&a).all(|(o, x)| *o == 3 * x));
                assert!(out[n..].iter().all(|&o| o == u32::MAX));
            }
            if n > 0 {
                let mut out = std::vec![0u32; n - 1];
                map_pairs::<_, _, K, L>(&a, &mut out, |x| x + 2);
                assert!(out.iter().zip(&a).all(|(o, x)| *o == x + 2));
            }
            for (extra_first, extra_second) in [(0usize, 0usize), (1, 0), (0, 3), (3, 1)] {
                let mut p = std::vec![u32::MAX; n + extra_first];
                let mut q = std::vec![u32::MAX; n + extra_second];
                unzip_pairs::<_, _, K, L>(&a, &mut p, &mut q, |x| (x + 5, 2 * x));
                assert!(p[..n].iter().zip(&a).all(|(o, x)| *o == x + 5));
                assert!(q[..n].iter().zip(&a).all(|(o, x)| *o == 2 * x));
                assert!(p[n..].iter().all(|&o| o == u32::MAX));
                assert!(q[n..].iter().all(|&o| o == u32::MAX));
            }
            // A shorter first or second output: the samples beyond the shortest are not read
            // and not written.
            if n > 0 {
                for (short_first, short_second) in [(1usize, 0usize), (0, 1), (1, 2)] {
                    let done = n.saturating_sub(short_first.max(short_second));
                    let mut p = std::vec![u32::MAX; n - short_first.min(n)];
                    let mut q = std::vec![u32::MAX; n - short_second.min(n)];
                    unzip_pairs::<_, _, K, L>(&a, &mut p, &mut q, |x| (x + 5, 2 * x));
                    assert!(p[..done].iter().zip(&a).all(|(o, x)| *o == x + 5));
                    assert!(q[..done].iter().zip(&a).all(|(o, x)| *o == 2 * x));
                    assert!(p[done..].iter().all(|&o| o == u32::MAX));
                    assert!(q[done..].iter().all(|&o| o == u32::MAX));
                }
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
        // The shapes of the pair helpers in use: deinterleave and mag C32 (2, 16), convert
        // F32 (4, 16).
        check::<2, 16>();
        check::<4, 16>();
    }
}
