use core::arch::wasm32::{
    f32x4_convert_i32x4, f32x4_mul, f32x4_splat, f32x4_sub, i8x16_shuffle, i32x4_extend_high_i16x8,
    i32x4_extend_low_i16x8, u8x16, u8x16_splat, v128, v128_xor,
};
use fearless_simd::f32x4;
use fearless_simd::prelude::*;

use crate::generic::convert::{HIGH_I8, HIGH_U8_I16, I8_MAGIC, INV_32768, Kind, U8_MAGIC};

/// `i8x16.shuffle` of `a` and `b` with the 16 byte indices as a list.
macro_rules! shuffle {
    ($a:expr, $b:expr; $($i:literal)*) => {
        i8x16_shuffle::<$($i),*>($a, $b)
    };
}

/// The second operand of the shuffles: zero, then the upper half-word `high` (indices 16,
/// 17 and 18).
#[inline(always)]
fn second(high: u16) -> v128 {
    let [lo, hi] = high.to_le_bytes();
    u8x16(0, lo, hi, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
}

/// Defines a function that runs `unit` on the units of one block, written out and in a
/// function of its own: LLVM unrolls no loop for wasm32, and in a loop it computes every
/// address with an `i32.add`, whereas here the addresses are constant offsets from the
/// parameters and fold into the `offset` immediates of the loads and stores.
macro_rules! block {
    ($name:ident, $n:literal: $($i:literal)*) => {
        #[doc = concat!("A block of ", $n, " units.")]
        #[inline(never)]
        fn $name<const IN: usize, const OUT: usize>(
            q: &[[u8; IN]; $n],
            p: &mut [[f32; OUT]; $n],
            unit: impl Fn(&[u8; IN], &mut [f32; OUT]),
        ) {
            $(unit(&q[$i], &mut p[$i]);)*
        }
    };
}
block!(block16, 16: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
block!(block4, 4: 0 1 2 3);

/// Runs `unit` (`IN` input bytes to `OUT` values) over all whole units that fit both
/// slices, 16 and then 4 per block, and the rest one by one; returns the number of values
/// done.
#[inline(always)]
fn run<const IN: usize, const OUT: usize>(
    bytes: &[u8],
    out: &mut [f32],
    unit: impl Fn(&[u8; IN], &mut [f32; OUT]) + Copy,
) -> usize {
    let (ib, _) = bytes.as_chunks::<IN>();
    let (ob, _) = out.as_chunks_mut::<OUT>();
    let n = ib.len().min(ob.len());
    let (ib, _) = ib.split_at(n);
    let (ob, _) = ob.split_at_mut(n);
    let (ib, ir) = ib.as_chunks::<16>();
    let (ob, or) = ob.as_chunks_mut::<16>();
    for (b, o) in ib.iter().zip(ob) {
        block16(b, o, unit);
    }
    let (ib, ir) = ir.as_chunks::<4>();
    let (ob, or) = or.as_chunks_mut::<4>();
    for (b, o) in ib.iter().zip(ob) {
        block4(b, o, unit);
    }
    for (b, o) in ir.iter().zip(or) {
        unit(b, o);
    }
    n * OUT
}

fearless_simd::kernel!(
    /// SIMD128 over whole vectors; returns the number of values done. Counted in wasm
    /// operators, `I16` is shortest with the conversion (two vectors per load), `I8` and
    /// `U8` with the float bits built by one shuffle per vector (see the module
    /// documentation).
    #[inline(always)]
    pub(crate) fn simd128(t: WasmSimd128, kind: Kind, bytes: &[u8], out: &mut [f32]) -> usize {
        let load =
            move |q: &[u8; 16]| -> v128 { fearless_simd::u8x16::load_array_ref(t, q).into() };
        let store = move |p: &mut [f32], v: v128| f32x4::simd_from(t, v).store_slice(p);
        match kind {
            Kind::I16 => run(bytes, out, move |q: &[u8; 16], p: &mut [f32; 8]| {
                let v = load(q);
                let scale = f32x4_splat(INV_32768);
                let f = |w| f32x4_mul(f32x4_convert_i32x4(w), scale);
                let (pl, ph) = p.split_at_mut(4);
                store(pl, f(i32x4_extend_low_i16x8(v)));
                store(ph, f(i32x4_extend_high_i16x8(v)));
            }),
            Kind::I8 => run(bytes, out, move |q: &[u8; 16], p: &mut [f32; 16]| {
                // `x + 128` in byte 0, zero in byte 1.
                let u = v128_xor(load(q), u8x16_splat(0x80));
                let c = second(HIGH_I8);
                let d0 = shuffle!(u, c; 0 16 17 18 1 16 17 18 2 16 17 18 3 16 17 18);
                let d1 = shuffle!(u, c; 4 16 17 18 5 16 17 18 6 16 17 18 7 16 17 18);
                let d2 = shuffle!(u, c; 8 16 17 18 9 16 17 18 10 16 17 18 11 16 17 18);
                let d3 = shuffle!(u, c; 12 16 17 18 13 16 17 18 14 16 17 18 15 16 17 18);
                four(p, [d0, d1, d2, d3], I8_MAGIC, store);
            }),
            Kind::U8 => run(bytes, out, move |q: &[u8; 16], p: &mut [f32; 16]| {
                // The byte in byte 1, zero in byte 0.
                let v = load(q);
                let c = second(HIGH_U8_I16);
                let d0 = shuffle!(v, c; 16 0 17 18 16 1 17 18 16 2 17 18 16 3 17 18);
                let d1 = shuffle!(v, c; 16 4 17 18 16 5 17 18 16 6 17 18 16 7 17 18);
                let d2 = shuffle!(v, c; 16 8 17 18 16 9 17 18 16 10 17 18 16 11 17 18);
                let d3 = shuffle!(v, c; 16 12 17 18 16 13 17 18 16 14 17 18 16 15 17 18);
                four(p, [d0, d1, d2, d3], U8_MAGIC, store);
            }),
        }
    }
);

/// Stores the four magic floats `d` minus `magic` to `p`.
#[inline(always)]
fn four(p: &mut [f32; 16], d: [v128; 4], magic: f32, store: impl Fn(&mut [f32], v128)) {
    let m = f32x4_splat(magic);
    let [d0, d1, d2, d3] = d;
    if let [p0, p1, p2, p3] = p.as_chunks_mut::<4>().0 {
        store(p0, f32x4_sub(d0, m));
        store(p1, f32x4_sub(d1, m));
        store(p2, f32x4_sub(d2, m));
        store(p3, f32x4_sub(d3, m));
    }
}
