"""Cases for the iq_moments kernel (the moments of a slice of complex samples, K-iq_moments-1).

The kernel is bit-exact: its contract fixes the float32 order (``docs/kernels/iq_moments.md``), so the
expected values come from an exact float32 model of that order (an exception to R093 as R111 makes):
per sample ``p = re * re + im * im`` (the two products rounded, then their sum; ``CQ15``: the raw
values exact in integers, ``pf = float32(p) * 2^-30``), ``d = (p - shift) * scale``, ``d2 = d * d``,
``d3 = d2 * d``, ``d4 = d2 * d2``; each float32 sum has eight partial sums from ``+0.0``, sample ``i``
added to partial sum ``i mod 8`` in ascending order, then ``s[k] = a[k] + a[k + 4]``,
``t[k] = s[k] + s[k + 2]`` and ``t[0] + t[1]``. The model evaluates every operation with NumPy
``float32`` arithmetic element by element (one rounded operation per element, nothing fused, no
reduction function), so it equals Rust ``f32`` code without FMA. The ``CQ15`` sums of the components
are exact integers. ``min_p``, ``max_p`` and ``max_abs`` skip NaN; ``bad`` counts the samples whose power
is not at most the largest float32.

A case holds several slices of ``lengths`` samples, back to back in ``input``. Per slice ``expected``
holds the figures in this order: ``C32`` (float32) ``sum_i, sum_q, sum_ii, sum_qq, sum_iq, sum_d1,
sum_d2, sum_d3, sum_d4, min_p, max_p, max_abs``; ``CQ15`` the float32 ``sum_d1 .. sum_d4`` in
``expected`` and the exact integers ``sum_i, sum_q, sum_ii, sum_qq, sum_iq, min_p, max_p, max_abs`` in
``expected_int`` (float64, exact below 2^53); ``counts`` (int32) ``count, clip, bad`` per slice. A NaN
figure is compared by its class, not by its bits.
"""

import numpy as np

from ..registry import Array, case

PARTIALS = 8
F32 = np.float32
LENGTHS = [0, 1, 7, 8, 9, 1023, 4096]
F32_MAX = np.finfo(np.float32).max


def tree(acc):
    """``(s0 + s2) + (s1 + s3)`` with ``s_k = acc_k + acc_{k + 4}`` (float32)."""
    s = [F32(acc[k] + acc[k + 4]) for k in range(4)]
    return F32(F32(s[0] + s[2]) + F32(s[1] + s[3]))


def partial_sum(v):
    """The float32 sum of ``v`` in the order of the contract."""
    acc = np.zeros(PARTIALS, dtype=F32)
    n = len(v)
    whole = n // PARTIALS * PARTIALS
    with np.errstate(all="ignore"):
        for b in range(0, whole, PARTIALS):
            acc = acc + v[b : b + PARTIALS]
        rest = v[whole:]
        acc[: len(rest)] = acc[: len(rest)] + rest
    return tree(acc)


def moments(pf, shift, scale):
    """The four float32 power moments of the powers ``pf``."""
    with np.errstate(all="ignore"):
        d = (pf - F32(shift)) * F32(scale)
        d2 = d * d
        d3 = d2 * d
        d4 = d2 * d2
    return [partial_sum(v) for v in (d, d2, d3, d4)]


def extreme(v, initial, pick):
    """The smallest or largest non-NaN value of ``v``, ``initial`` for none."""
    v = v[~np.isnan(v)]
    return F32(pick(v, initial=initial)) if len(v) else F32(initial)


def model_c32(x, shift, scale, clip):
    re = x.real.astype(F32)
    im = x.imag.astype(F32)
    with np.errstate(all="ignore"):
        rr = re * re
        qq = im * im
        iq = re * im
        p = rr + qq
        a = np.abs(re)
        b = np.abs(im)
        clipped = int(np.count_nonzero((a >= F32(clip)) | (b >= F32(clip))))
        bad = int(np.count_nonzero(~(p <= F32_MAX)))
    sums = [partial_sum(v) for v in (re, im, rr, qq, iq)]
    figs = sums + moments(p, shift, scale)
    figs += [
        extreme(p, np.inf, np.min),
        extreme(p, 0.0, np.max),
        extreme(np.concatenate([a, b]), 0.0, np.max),
    ]
    return figs, [len(x), clipped, bad]


def model_cq15(x, shift, scale, clip):
    re = x[:, 0].astype(np.int64)
    im = x[:, 1].astype(np.int64)
    p = re * re + im * im
    pf = (p.astype(np.float64).astype(F32) * F32(2.0**-30)).astype(F32)
    a = np.abs(re)
    b = np.abs(im)
    clipped = int(np.count_nonzero((a >= clip) | (b >= clip)))
    ints = [int(re.sum()), int(im.sum()), int((re * re).sum()), int((im * im).sum()), int((re * im).sum())]
    ints += [int(p.min()) if len(p) else 2**32 - 1, int(p.max()) if len(p) else 0]
    ints += [int(max(a.max(), b.max())) if len(p) else 0]
    return moments(pf, shift, scale), ints, [len(x), clipped, 0]


def c32_case(x, lengths, shift, scale, clip, what):
    exp, counts = [], []
    at = 0
    for n in lengths:
        f, c = model_c32(x[at : at + n], shift, scale, clip)
        exp += f
        counts += c
        at += n
    assert at == len(x)
    return dict(
        params={"lengths": lengths, "shift": float(shift), "scale": float(scale), "clip": float(clip), "partials": PARTIALS},
        arrays={
            "input": Array("cf32", x),
            "expected": Array("f32", np.array(exp, dtype=F32)),
            "counts": Array("i32", np.array(counts, dtype=np.int32)),
        },
        tolerance={"class": "bit_exact"},
        model="float32",
        notes=f"{what}; slices of {lengths} samples back to back; per slice expected = sum_i, sum_q, sum_ii, "
        "sum_qq, sum_iq, sum_d1 .. sum_d4, min_p, max_p, max_abs (float32, the order of the contract: 8 partial "
        "sums, sample i to partial i mod 8, then (s0 + s2) + (s1 + s3)), counts = count, clip, bad",
    )


def cq15_case(x, lengths, shift, scale, clip, what):
    exp, ints, counts = [], [], []
    at = 0
    for n in lengths:
        f, i, c = model_cq15(x[at : at + n], shift, scale, clip)
        exp += f
        ints += i
        counts += c
        at += n
    assert at == len(x)
    return dict(
        params={"lengths": lengths, "shift": float(shift), "scale": float(scale), "clip": int(clip), "partials": PARTIALS},
        arrays={
            "input": Array("ci16", x),
            "expected": Array("f32", np.array(exp, dtype=F32)),
            "expected_int": Array("f64", np.array(ints, dtype=np.float64)),
            "counts": Array("i32", np.array(counts, dtype=np.int32)),
        },
        tolerance={"class": "bit_exact"},
        model="float32",
        notes=f"{what}; slices of {lengths} samples back to back; per slice expected = sum_d1 .. sum_d4 (float32, "
        "pf = float32(p) * 2^-30, the order of the contract), expected_int = sum_i, sum_q, sum_ii, sum_qq, sum_iq, "
        "min_p, max_p (Q30), max_abs (exact integers), counts = count, clip, bad",
    )


def noise_c32(rng, n, sigma):
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * sigma).astype(np.complex64)


def tone_c32(n, amp, cycles_per_sample):
    t = np.arange(n, dtype=np.float64)
    return (amp * np.exp(2j * np.pi * cycles_per_sample * t)).astype(np.complex64)


def to_cq15(x):
    v = np.stack([x.real, x.imag], axis=1).astype(np.float64) * 32768.0
    return np.clip(np.floor(v + 0.5), -32768, 32767).astype(np.int16)


@case(kernel="iq_moments", name="c32_noise", seed=1101)
def c32_noise(rng):
    x = noise_c32(rng, sum(LENGTHS), 0.3)
    return c32_case(x, LENGTHS, 0.0, 1.0, 0.99, "complex normal noise, 0.3 per component, shift 0, scale 1")


@case(kernel="iq_moments", name="c32_noise_shift", seed=1102)
def c32_noise_shift(rng):
    x = noise_c32(rng, sum(LENGTHS), 0.03)
    m = F32(2 * 0.03 * 0.03)
    return c32_case(x, LENGTHS, m, F32(1.0) / m, 0.99, "complex normal noise, 0.03 per component, shifted by its mean power")


@case(kernel="iq_moments", name="c32_tone", seed=1103)
def c32_tone(rng):
    x = tone_c32(sum(LENGTHS), 0.5, 0.0123)
    m = F32(0.25)
    return c32_case(x, LENGTHS, m, F32(1.0) / m, 0.49, "a tone of amplitude 0.5, shifted by its power, clip 0.49")


@case(kernel="iq_moments", name="c32_full_scale", seed=1104)
def c32_full_scale(rng):
    n = sum(LENGTHS)
    s = rng.integers(0, 2, size=(n, 2)) * 2 - 1
    x = (s[:, 0] + 1j * s[:, 1]).astype(np.complex64)
    return c32_case(x, LENGTHS, 0.0, 1.0, 1.0, "full scale: |re| = |im| = 1 with random signs, clip 1")


@case(kernel="iq_moments", name="c32_silence", seed=1105)
def c32_silence(rng):
    x = np.zeros(sum(LENGTHS), dtype=np.complex64)
    return c32_case(x, LENGTHS, 0.0, 1.0, 0.99, "silence")


@case(kernel="iq_moments", name="c32_special", seed=1106)
def c32_special(rng):
    n = sum(LENGTHS)
    x = noise_c32(rng, n, 0.3)
    special = np.array([np.nan, np.inf, -np.inf, -0.0, 3e38], dtype=np.float32)
    pos = rng.integers(0, n, size=n // 50)
    comp = rng.integers(0, 2, size=len(pos))
    which = rng.integers(0, len(special), size=len(pos))
    re = x.real.copy()
    im = x.imag.copy()
    for p_, c_, w_ in zip(pos, comp, which):
        if c_ == 0:
            re[p_] = special[w_]
        else:
            im[p_] = special[w_]
    x = np.empty(n, dtype=np.complex64)
    x.real = re
    x.imag = im
    return c32_case(x, LENGTHS, 0.0, 1.0, 0.99, "noise with NaN, +inf, -inf, -0 and 3e38 in random components")


@case(kernel="iq_moments", name="cq15_noise", seed=1107)
def cq15_noise(rng):
    x = to_cq15(noise_c32(rng, sum(LENGTHS), 0.3))
    return cq15_case(x, LENGTHS, 0.0, 1.0, 32440, "complex normal noise, 0.3 per component, as Q15, shift 0, scale 1")


@case(kernel="iq_moments", name="cq15_noise_shift", seed=1108)
def cq15_noise_shift(rng):
    x = to_cq15(noise_c32(rng, sum(LENGTHS), 0.03))
    m = F32(2 * 0.03 * 0.03)
    return cq15_case(x, LENGTHS, m, F32(1.0) / m, 32440, "complex normal noise, 0.03 per component, as Q15, shifted by its mean power")


@case(kernel="iq_moments", name="cq15_tone", seed=1109)
def cq15_tone(rng):
    x = to_cq15(tone_c32(sum(LENGTHS), 0.5, 0.0123))
    m = F32(0.25)
    return cq15_case(x, LENGTHS, m, F32(1.0) / m, 16384, "a tone of amplitude 0.5 as Q15, shifted by its power, clip 16384")


@case(kernel="iq_moments", name="cq15_full_scale", seed=1110)
def cq15_full_scale(rng):
    n = sum(LENGTHS)
    c = rng.integers(0, 4, size=(n, 2))
    vals = np.array([-32768, 32767, -32767, 0], dtype=np.int16)
    x = vals[c]
    return cq15_case(x, LENGTHS, 0.0, 1.0, 32768, "full scale: components of -32768, 32767, -32767 and 0, clip 32768")


@case(kernel="iq_moments", name="cq15_silence", seed=1111)
def cq15_silence(rng):
    x = np.zeros((sum(LENGTHS), 2), dtype=np.int16)
    return cq15_case(x, LENGTHS, 0.0, 1.0, 32440, "silence")
