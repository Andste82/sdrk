//! The element-wise loops of the scalar kernels in blocks of `K L` samples, and the taps in
//! blocks of the filters whose windows lie one sample apart ([`unit_taps`], [`strided_taps`]; the
//! groups of `tap_blocks` in `src/decim.rs`, K-fir-9).
//!
//! One form on every target that is fast without vectorisation and that LLVM's loop vectorizer
//! takes. A block of `K L` samples is `K` runs of `L` consecutive samples; the loop over the
//! block takes, for each lane `i` of `0..L`, the sample `i` of every run: `K` independent
//! operations per step, which the compiler writes out (the `K` chosen per kernel, which shares
//! the pointer updates and the branch of the step among `K` samples on the microcontroller proxy
//! `scalar-a72`, as CMSIS-DSP's unrolled loops do), while the loop over the `L` lanes stays a
//! loop with a known trip count: its accesses are `K` streams of consecutive samples, which the
//! loop vectorizer turns into whole vectors of each run.
//!
//! Why the runs: the compiler unrolls blocks of `K` consecutive samples before the loop
//! vectorizer sees them. The vectorizer then sees a loop over whole blocks whose accesses are
//! interleaved groups of `K` (of `2 K` for a complex sample), and LLVM forms such groups only up
//! to 8 members (`max-interleave-group-factor`); above, it vectorises the loop with one block per
//! lane, each vector built from single lanes. `L` is a multiple of the vector width of every
//! level for the kernel's sample type where the proxy allows it (the module documentation of each
//! kernel).
//!
//! The samples after the last whole block of `K L` take one plain loop, which the loop
//! vectorizer takes contiguously. In blocks of `K` consecutive samples it vectorised the loop over
//! those blocks across blocks: at `avx512` (`sapphirerapids`), where a gather and a scatter are
//! legal and costed cheaply, with a gather of every input and a scatter per member of a block
//! (#400). The proxy takes them one by one; no measured length has them.
//!
//! The operation is the same function of the same operands in the same order for every sample,
//! so every result keeps its bits (and every NaN its operand). `K` and `L` are chosen per kernel
//! from the cycles of both measures; they are no switch: the same on every target.
//!
//! The kernels whose blocks of consecutive samples the SLP vectorizer turns into better code than
//! the loop vectorizer forms from runs end each block with [`end_block`] ([`zip_blocks`]), so
//! that the loop vectorizer leaves the loop over the blocks at every level (#404).

use core::sync::atomic::{Ordering, compiler_fence};

/// `L` of the kernels whose blocks stay `K` consecutive samples (one lane: the block of `K L`
/// samples is one block of `K`): the 8-bit and 16-bit kernels whose vector code was slower in
/// runs (`mag_sq` `CQ15`, the `cu8` and `cs8` conversions to `Q15`, `scramble` `CQ15` of more
/// than two bits). The
/// other element-wise `f32` and `C32` kernels take runs of [`LANES_32`] (K-add-6): in blocks of
/// consecutive `f32` values LLVM vectorised the loop over the blocks at `avx512` with a gather
/// and a scatter per lane of the block (#400); the proxy loses its paired loads (`ldp`) in runs,
/// which the vectorised levels outweigh (R030, R031).
pub(super) const CONSECUTIVE: usize = 1;

/// `L` of 32 lanes: a multiple of the vector width of every level for 16-bit and 32-bit values
/// (32 and 16 lanes at `avx512`), and enough lanes that the step from one block of `K L` samples to the next costs
/// the proxy about 0.1 % (in 16 lanes 0.5 % to 1.8 %, CI run 48040511172).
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

/// [`map`] over pairs of consecutive samples: a block is `K` runs of `L` lanes of two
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
    for (o, x) in out_rest.iter_mut().zip(rest) {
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
    for ((o, x), y) in out_rest.iter_mut().zip(a_rest).zip(b_rest) {
        g(o, x, y);
    }
}

/// `out[i] = f(a[i], b[i])` for every `i` below the shortest length, in blocks of `K`
/// consecutive samples, each block ended by [`end_block`]: for the kernels whose blocks the SLP
/// vectorizer turns into vector code and whose runs the loop vectorizer deinterleaves (`window`
/// `C32`, K-window-4). The samples after the last whole block take one loop of single samples.
#[inline]
pub(super) fn zip_blocks<A: Copy, B: Copy, C, const K: usize>(
    a: &[A],
    b: &[B],
    out: &mut [C],
    f: impl Fn(A, B) -> C,
) {
    let n = a.len().min(b.len()).min(out.len());
    let (Some(a), Some(b), Some(out)) = (a.get(..n), b.get(..n), out.get_mut(..n)) else {
        return;
    };
    let (a_blocks, a_rest) = a.as_chunks::<K>();
    let (b_blocks, b_rest) = b.as_chunks::<K>();
    let (out_blocks, out_rest) = out.as_chunks_mut::<K>();
    for ((o, x), y) in out_blocks.iter_mut().zip(a_blocks).zip(b_blocks) {
        for ((o, x), y) in o.iter_mut().zip(x).zip(y) {
            *o = f(*x, *y);
        }
        end_block();
    }
    for ((o, x), y) in out_rest.iter_mut().zip(a_rest).zip(b_rest) {
        *o = f(*x, *y);
        // Fewer than `K` samples: the loop vectorizer folded this loop into one masked step
        // with gathers and scatters at `avx512`.
        end_block();
    }
}

/// The end of one block in a loop over blocks whose code the SLP vectorizer forms (#404): a
/// compiler fence, which emits no instruction. LLVM's loop vectorizer does not take a loop with
/// a fence (a fence may write memory), so the loop stays a loop over whole blocks, while the SLP
/// vectorizer still turns the operations of a block into vector code (the fence only keeps the
/// accesses of one block from moving past those of the next). Without it the loop vectorizer took
/// such loops at `avx512` (`sapphirerapids`), where a gather and a scatter are legal and costed
/// cheaply, with a gather of every input and a scatter per member of a block: `mul` `C32`
/// (K-mul-2), `window` `C32` (K-window-4) and the steps of the filter groups (K-fir-9). At the
/// other levels the loop vectorizer left these loops already (but `mul` `C32` at `sse2`); there
/// the fence changes the code only where the compiler had merged the loads of two blocks. This
/// relies on how LLVM's loop vectorizer treats a fence, not on a guarantee of the language: a new
/// toolchain can change the code, which the cycle records then show.
#[inline]
pub(super) fn end_block() {
    compiler_fence(Ordering::SeqCst);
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
    for ((p, q), x) in first_rest.iter_mut().zip(second_rest.iter_mut()).zip(rest) {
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

    /// [`map`], [`map_pairs`], [`zip`] and [`unzip`] with `K` samples (or pairs) per step and `L`
    /// lanes, at every length up to three blocks of pairs of `2 K L` and a rest
    /// of `2 K` pairs and an odd last sample, with longer and shorter outputs.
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
        // The shapes of the pair helper in use: mag C32 (2, 16), convert F32 (4, 16).
        check::<2, 16>();
        check::<4, 16>();
        // The runs of the element-wise `f32` and `C32` kernels (K-add-6).
        check::<4, 32>();
    }
}
