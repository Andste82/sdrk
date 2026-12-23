//! The path of AArch64: eight samples per step in the planar form of `ld2`/`st2`, the indices
//! and the quadrant masks as bytes (`tbl`), widened to the lanes.

use core::arch::aarch64::{
    float32x4_t, float32x4x2_t, int8x8_t, int16x8_t, int16x8x2_t, uint8x8_t, uint8x16_t,
    uint8x16x4_t, uint16x8_t, uint32x4_t, vaddq_f32, vand_u8, vandq_u32, vbslq_f32, vbslq_s16,
    vcombine_s16, vcombine_u8, vcreate_u8, vdup_n_s8, vdup_n_u8, vdupq_n_u8, vdupq_n_u16,
    vdupq_n_u32, vdupq_n_u64, veor_u8, veorq_s16, veorq_u32, vget_high_s16, vget_low_s16, vld1_u8,
    vld1q_f32, vld1q_lane_u32, vld1q_lane_u64, vld1q_u8, vld2q_f32, vld2q_s16, vmlal_s16,
    vmlsl_s16, vmovl_s8, vmovl_s16, vmull_s16, vmulq_f32, vorrq_u8, vqrshrn_n_s32, vqsubq_s16,
    vqtbl1q_u8, vqtbl4q_u8, vqtbx4q_u8, vreinterpret_s8_u8, vreinterpretq_f32_u8,
    vreinterpretq_f32_u32, vreinterpretq_f32_u64, vreinterpretq_s16_u8, vreinterpretq_s16_u32,
    vreinterpretq_u8_u16, vreinterpretq_u16_s16, vreinterpretq_u32_f32, vreinterpretq_u32_s32,
    vreinterpretq_u32_u8, vshl_n_u8, vshl_u8, vshlq_n_u8, vst1q_f32, vst2q_f32, vst2q_s16, vsub_u8,
    vsubq_f32, vsubq_u8, vtbl1_u8, vuzp1q_f32, vuzp1q_s16, vuzp2q_f32, vuzp2q_s16, vzip1q_u8,
};

use crate::generic::scramble::{CS_C32, CS_Q15, Plan};

/// The index constants of a call (bytes).
#[derive(Clone, Copy)]
struct Idx {
    neg: uint8x8_t,
    /// `+1` for `b = 1`, `−(b − 2)` otherwise: `q = (k << shift) & 3` (`ushl`, `b ≤ 2`).
    qshift: int8x8_t,
    /// `2^b − 1` (`b ≥ 3`).
    mask: uint8x8_t,
    three: uint8x8_t,
}

#[target_feature(enable = "neon")]
#[inline]
fn idx(plan: &Plan) -> Idx {
    let bits = plan.bits;
    let shift = if bits == 1 { 1 } else { -((bits - 2) as i8) };
    Idx {
        neg: vdup_n_u8(plan.neg as u8),
        qshift: vdup_n_s8(shift),
        mask: vdup_n_u8(plan.mask as u8),
        three: vdup_n_u8(3),
    }
}

/// `k = ±p` of eight phase bytes (the bits above `b` are not cleared).
#[target_feature(enable = "neon")]
#[inline]
fn k8(p: &[u8; 8], c: Idx) -> uint8x8_t {
    // SAFETY: `p` is eight bytes.
    let v = unsafe { vld1_u8(p.as_ptr()) };
    vsub_u8(veor_u8(v, c.neg), c.neg)
}

/// The quadrant `q` of eight phase bytes (`b ≤ 2`; the bits of `p` above `b` never reach
/// `q`).
#[target_feature(enable = "neon")]
#[inline]
fn q8(p: [u8; 8], c: Idx) -> uint8x8_t {
    vand_u8(vshl_u8(k8(&p, c), c.qshift), c.three)
}

/// The masks `(swap, neg re, neg im)` of eight quadrants as bytes 0 or 0xFF.
#[target_feature(enable = "neon")]
#[inline]
fn quadrant_bytes(q: uint8x8_t) -> (uint8x8_t, uint8x8_t, uint8x8_t) {
    (
        vtbl1_u8(vcreate_u8(0xFF00_FF00), q),
        vtbl1_u8(vcreate_u8(0x00FF_FF00), q),
        vtbl1_u8(vcreate_u8(0xFFFF_0000), q),
    )
}

/// Up to 256 bytes of a byte-indexed table in `vqtbl4q`/`vqtbx4q` registers.
#[derive(Clone, Copy)]
struct Table {
    t: [uint8x16x4_t; 4],
    /// The number of 64-byte parts in use.
    parts: usize,
}

/// The table of the values `value(e)` of `width` bytes each (2 or 4) of the `entries`
/// entries, `value(e)` little-endian at byte `width · e`.
#[target_feature(enable = "neon")]
#[inline]
fn table(entries: usize, width: usize, value: impl Fn(usize) -> u32) -> Table {
    let mut t = [uint8x16x4_t(vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0)); 4];
    let parts = (entries * width).div_ceil(64).clamp(1, 4);
    for (part, d) in t.iter_mut().enumerate().take(parts) {
        let reg = |i: usize| -> uint8x16_t {
            let a: [u8; 16] = core::array::from_fn(|j| {
                let byte = 64 * part + 16 * i + j;
                let e = byte / width;
                if e < entries {
                    (value(e) >> (8 * (byte % width))) as u8
                } else {
                    0
                }
            });
            // SAFETY: `a` is sixteen bytes.
            unsafe { vld1q_u8(a.as_ptr()) }
        };
        *d = uint8x16x4_t(reg(0), reg(1), reg(2), reg(3));
    }
    Table { t, parts }
}

/// The bytes of the table at the byte indices `i` (each below `64 · parts`).
#[target_feature(enable = "neon")]
#[inline]
fn get(t: &Table, i: uint8x16_t) -> uint8x16_t {
    let [t0, t1, t2, t3] = t.t;
    let mut v = vqtbl4q_u8(t0, i);
    if t.parts > 1 {
        let i = vsubq_u8(i, vdupq_n_u8(64));
        v = vqtbx4q_u8(v, t1, i);
        if t.parts > 2 {
            let i2 = vsubq_u8(i, vdupq_n_u8(64));
            v = vqtbx4q_u8(v, t2, i2);
            let i3 = vsubq_u8(i2, vdupq_n_u8(64));
            v = vqtbx4q_u8(v, t3, i3);
        }
    }
    v
}

/// The largest number of `CQ15` phasors that NEON looks up by `tbl`/`tbx` (128 bytes per
/// table, two parts); above it (`b` 7 and 8) one 32-bit load of `(c, s)` per sample.
const CQ15_TBL_MAX: usize = 64;

/// The largest number of `C32` phasors looked up by `tbl` (one 64-byte part per table);
/// above it one 64-bit load of `(c, s)` per sample.
const C32_TBL_MAX: usize = 16;

/// The constants of a `CQ15` call: the `i16` cosines and sines of the phasors.
struct Cq15 {
    c: Idx,
    tc: Table,
    ts: Table,
}

/// Eight `CQ15` samples (planar `re`, `im`). `FORM`: 0 the quadrant map (`b ≤ 2`), 1 the
/// phasor by `tbl`, 2 the phasor by per-sample loads.
#[target_feature(enable = "neon")]
#[inline]
fn cq15_x8<const FORM: u8>(
    re: int16x8_t,
    im: int16x8_t,
    p: [u8; 8],
    k: &Cq15,
    plan: &Plan,
) -> int16x8x2_t {
    if FORM == 0 {
        let (sw, nre, nim) = quadrant_bytes(q8(p, k.c));
        let sw: uint16x8_t = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(sw)));
        let nre: int16x8_t = vmovl_s8(vreinterpret_s8_u8(nre));
        let nim: int16x8_t = vmovl_s8(vreinterpret_s8_u8(nim));
        let ore = vbslq_s16(sw, im, re);
        let oim = vbslq_s16(sw, re, im);
        return int16x8x2_t(
            vqsubq_s16(veorq_s16(ore, nre), nre),
            vqsubq_s16(veorq_s16(oim, nim), nim),
        );
    }
    let (cv, sv) = if FORM == 1 {
        // Byte indices `[2k, 2k + 1]` per sample.
        let k2 = vshl_n_u8::<1>(vand_u8(k8(&p, k.c), k.c.mask));
        let k2 = vcombine_u8(k2, k2);
        let i = vorrq_u8(vzip1q_u8(k2, k2), vreinterpretq_u8_u16(vdupq_n_u16(0x0100)));
        (
            vreinterpretq_s16_u8(get(&k.tc, i)),
            vreinterpretq_s16_u8(get(&k.ts, i)),
        )
    } else {
        // `c | s << 16` per sample by lane loads (`ld1 {v.s}[i]`), `uzp1`/`uzp2` into the
        // planar `c` and `s`.
        let e = p.map(|v| plan.entry(v));
        let t = CS_Q15.as_ptr();
        // SAFETY: every entry is below 512 (`Plan::entry` masks it), inside `CS_Q15`.
        let (lo, hi) = unsafe {
            let z = vdupq_n_u32(0);
            let lo = vld1q_lane_u32::<0>(t.add(e[0]), z);
            let lo = vld1q_lane_u32::<1>(t.add(e[1]), lo);
            let lo = vld1q_lane_u32::<2>(t.add(e[2]), lo);
            let lo = vld1q_lane_u32::<3>(t.add(e[3]), lo);
            let hi = vld1q_lane_u32::<0>(t.add(e[4]), z);
            let hi = vld1q_lane_u32::<1>(t.add(e[5]), hi);
            let hi = vld1q_lane_u32::<2>(t.add(e[6]), hi);
            let hi = vld1q_lane_u32::<3>(t.add(e[7]), hi);
            (vreinterpretq_s16_u32(lo), vreinterpretq_s16_u32(hi))
        };
        (vuzp1q_s16(lo, hi), vuzp2q_s16(lo, hi))
    };
    let (rl, rh) = (vget_low_s16(re), vget_high_s16(re));
    let (il, ih) = (vget_low_s16(im), vget_high_s16(im));
    let (cl, ch) = (vget_low_s16(cv), vget_high_s16(cv));
    let (sl, sh) = (vget_low_s16(sv), vget_high_s16(sv));
    int16x8x2_t(
        vcombine_s16(
            vqrshrn_n_s32::<15>(vmlsl_s16(vmull_s16(rl, cl), il, sl)),
            vqrshrn_n_s32::<15>(vmlsl_s16(vmull_s16(rh, ch), ih, sh)),
        ),
        vcombine_s16(
            vqrshrn_n_s32::<15>(vmlal_s16(vmull_s16(rl, sl), il, cl)),
            vqrshrn_n_s32::<15>(vmlal_s16(vmull_s16(rh, sh), ih, ch)),
        ),
    )
}

#[target_feature(enable = "neon")]
#[inline]
fn cq15_consts(plan: &Plan) -> Cq15 {
    let tbl = plan.phasor() && plan.entries() <= CQ15_TBL_MAX;
    let cs = if tbl { plan.slice(&CS_Q15) } else { &[] };
    let n = cs.len();
    Cq15 {
        c: idx(plan),
        tc: table(n, 2, |e| cs.get(e).map_or(0, |&w| w & 0xFFFF)),
        ts: table(n, 2, |e| cs.get(e).map_or(0, |&w| w >> 16)),
    }
}

fearless_simd::kernel!(
    pub(crate) fn cq15(t: Neon, x: &[i16], p: &[u8], y: &mut [i16], plan: &Plan) -> usize {
        let _ = t;
        let k = cq15_consts(plan);
        let form = if !plan.phasor() {
            0
        } else if plan.entries() <= CQ15_TBL_MAX {
            1
        } else {
            2
        };
        let (xs, _) = x.as_chunks::<16>();
        let (ps, _) = p.as_chunks::<8>();
        let (ys, _) = y.as_chunks_mut::<16>();
        let mut n = 0;
        for ((xv, pv), yv) in xs.iter().zip(ps).zip(ys) {
            // SAFETY: `xv` is sixteen `i16`.
            let v = unsafe { vld2q_s16(xv.as_ptr()) };
            let out = match form {
                0 => cq15_x8::<0>(v.0, v.1, *pv, &k, plan),
                1 => cq15_x8::<1>(v.0, v.1, *pv, &k, plan),
                _ => cq15_x8::<2>(v.0, v.1, *pv, &k, plan),
            };
            // SAFETY: `yv` is sixteen `i16`.
            unsafe { vst2q_s16(yv.as_mut_ptr(), out) };
            n += 8;
        }
        n
    }
);

/// The 32-bit masks of the four samples `4h .. 4h + 3` of the byte masks `m` (0 or 0xFF).
#[target_feature(enable = "neon")]
#[inline]
fn widen32(m: uint8x8_t, h: usize) -> uint32x4_t {
    let w = vmovl_s8(vreinterpret_s8_u8(m));
    let w = if h == 0 {
        vget_low_s16(w)
    } else {
        vget_high_s16(w)
    };
    vreinterpretq_u32_s32(vmovl_s16(w))
}

/// The constants of a `C32` call: the `f32` cosines and sines of the phasors and the byte
/// controls of the lookups.
struct C32k {
    c: Idx,
    tc: Table,
    ts: Table,
    /// Byte `j` of sample `i` reads index byte `4h + i` (`rep[h]`), plus `j % 4` (`lane`).
    rep: [uint8x16_t; 2],
    lane: uint8x16_t,
}

#[target_feature(enable = "neon")]
#[inline]
fn c32_consts(plan: &Plan) -> C32k {
    let tbl = plan.phasor() && plan.entries() <= C32_TBL_MAX;
    let cs = if tbl { plan.slice(&CS_C32) } else { &[] };
    let n = cs.len();
    let ld = |f: &dyn Fn(usize) -> u8| -> uint8x16_t {
        let a: [u8; 16] = core::array::from_fn(f);
        // SAFETY: `a` is sixteen bytes.
        unsafe { vld1q_u8(a.as_ptr()) }
    };
    C32k {
        c: idx(plan),
        tc: table(n, 4, |e| cs.get(e).map_or(0, |&w| w as u32)),
        ts: table(n, 4, |e| cs.get(e).map_or(0, |&w| (w >> 32) as u32)),
        rep: [ld(&|j| (j / 4) as u8), ld(&|j| 4 + (j / 4) as u8)],
        lane: ld(&|j| (j % 4) as u8),
    }
}

/// Eight `C32` samples (`xv`, sixteen `f32`) into `yv`.
///
/// `MODE`: 0 the quadrant map (`b ≤ 2`), 1 the phasor by `tbl` from the register tables
/// (up to 16 phasors, one 64-byte part per table), 2 one 64-bit load of the pair `(c, s)`
/// per sample and `uzp1`/`uzp2` (more phasors: four `tbl`/`tbx` per table and 32 table
/// registers were slower than the scalar, K-scramble-12).
#[target_feature(enable = "neon")]
#[inline]
fn c32_x8<const MODE: u8>(xv: &[f32; 16], pv: &[u8; 8], yv: &mut [f32; 16], k: &C32k, plan: &Plan) {
    let sign = vdupq_n_u32(0x8000_0000);
    let (sw, nre, nim) = if MODE == 0 {
        quadrant_bytes(q8(*pv, k.c))
    } else {
        let z = vdup_n_u8(0);
        (z, z, z)
    };
    let k4 = if MODE == 1 {
        let k4 = vshl_n_u8::<2>(vand_u8(k8(pv, k.c), k.c.mask));
        vcombine_u8(k4, k4)
    } else {
        vdupq_n_u8(0)
    };
    let (xh, _) = xv.as_chunks::<8>();
    let (yh, _) = yv.as_chunks_mut::<8>();
    for (h, ((xq, yq), rep)) in xh.iter().zip(yh).zip(k.rep).enumerate() {
        // SAFETY: `xq` is eight `f32`.
        let v = unsafe { vld2q_f32(xq.as_ptr()) };
        let (re, im): (float32x4_t, float32x4_t) = (v.0, v.1);
        let out = if MODE != 0 {
            let (cv, sv) = if MODE == 1 {
                let i = vorrq_u8(vqtbl1q_u8(k4, rep), k.lane);
                (
                    vreinterpretq_f32_u8(get(&k.tc, i)),
                    vreinterpretq_f32_u8(get(&k.ts, i)),
                )
            } else {
                let e = |j: usize| plan.entry(pv.get(4 * h + j).copied().unwrap_or(0));
                let t = CS_C32.as_ptr();
                // SAFETY: every entry is below 512 (`Plan::entry` masks it), inside `CS_C32`.
                let (lo, hi) = unsafe {
                    let z = vdupq_n_u64(0);
                    let lo = vld1q_lane_u64::<1>(t.add(e(1)), vld1q_lane_u64::<0>(t.add(e(0)), z));
                    let hi = vld1q_lane_u64::<1>(t.add(e(3)), vld1q_lane_u64::<0>(t.add(e(2)), z));
                    (vreinterpretq_f32_u64(lo), vreinterpretq_f32_u64(hi))
                };
                (vuzp1q_f32(lo, hi), vuzp2q_f32(lo, hi))
            };
            float32x4x2_t(
                vsubq_f32(vmulq_f32(re, cv), vmulq_f32(im, sv)),
                vaddq_f32(vmulq_f32(re, sv), vmulq_f32(im, cv)),
            )
        } else {
            let w = widen32(sw, h);
            let sre = vandq_u32(widen32(nre, h), sign);
            let sim = vandq_u32(widen32(nim, h), sign);
            let ore = vreinterpretq_u32_f32(vbslq_f32(w, im, re));
            let oim = vreinterpretq_u32_f32(vbslq_f32(w, re, im));
            float32x4x2_t(
                vreinterpretq_f32_u32(veorq_u32(ore, sre)),
                vreinterpretq_f32_u32(veorq_u32(oim, sim)),
            )
        };
        // SAFETY: `yq` is eight `f32`.
        unsafe { vst2q_f32(yq.as_mut_ptr(), out) };
    }
}

/// `b = 1`: the sign bit of both components flipped where `p & 1`, sixteen interleaved
/// samples per step (two per register). The phase bytes shifted left by 7 put `p & 1` in
/// bit 7; one `tbl` per register moves the byte of each sample into the top byte of its two
/// lanes (the other bytes are zero), so the mask is bit 31 alone. Returns the number of
/// samples done.
#[target_feature(enable = "neon")]
#[inline]
fn chip_c32(x: &[f32], p: &[u8], y: &mut [f32]) -> usize {
    const Z: u8 = 0xFF;
    let idx: [uint8x16_t; 8] = core::array::from_fn(|j| {
        let (a, b) = (2 * j as u8, 2 * j as u8 + 1);
        let t = [Z, Z, Z, a, Z, Z, Z, a, Z, Z, Z, b, Z, Z, Z, b];
        // SAFETY: `t` is sixteen bytes.
        unsafe { vld1q_u8(t.as_ptr()) }
    });
    let (xs, _) = x.as_chunks::<32>();
    let (ps, _) = p.as_chunks::<16>();
    let (ys, _) = y.as_chunks_mut::<32>();
    let mut n = 0;
    for ((xv, pv), yv) in xs.iter().zip(ps).zip(ys) {
        // SAFETY: `pv` is sixteen bytes.
        let b = vshlq_n_u8::<7>(unsafe { vld1q_u8(pv.as_ptr()) });
        let (xq, _) = xv.as_chunks::<4>();
        let (yq, _) = yv.as_chunks_mut::<4>();
        for ((xq, yq), i) in xq.iter().zip(yq).zip(idx) {
            let m = vreinterpretq_u32_u8(vqtbl1q_u8(b, i));
            // SAFETY: `xq` and `yq` are four `f32`.
            unsafe {
                let v = vreinterpretq_u32_f32(vld1q_f32(xq.as_ptr()));
                vst1q_f32(yq.as_mut_ptr(), vreinterpretq_f32_u32(veorq_u32(v, m)));
            }
        }
        n += 16;
    }
    n
}

fearless_simd::kernel!(
    pub(crate) fn c32(t: Neon, x: &[f32], p: &[u8], y: &mut [f32], plan: &Plan) -> usize {
        let _ = t;
        if plan.bits == 1 {
            return chip_c32(x, p, y);
        }
        let k = c32_consts(plan);
        let mode = if !plan.phasor() {
            0
        } else if plan.entries() <= C32_TBL_MAX {
            1
        } else {
            2
        };
        let (xs, _) = x.as_chunks::<16>();
        let (ps, _) = p.as_chunks::<8>();
        let (ys, _) = y.as_chunks_mut::<16>();
        let it = xs.iter().zip(ps).zip(ys);
        match mode {
            0 => it.for_each(|((xv, pv), yv)| c32_x8::<0>(xv, pv, yv, &k, plan)),
            1 => it.for_each(|((xv, pv), yv)| c32_x8::<1>(xv, pv, yv, &k, plan)),
            _ => it.for_each(|((xv, pv), yv)| c32_x8::<2>(xv, pv, yv, &k, plan)),
        }
        8 * xs.len().min(ps.len()).min(y.len() / 16)
    }
);
