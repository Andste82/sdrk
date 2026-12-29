/*
 * VOLK's complex products and complex dot product without fused multiply-add: the protokernels
 * of `volk_32fc_x2_multiply_32fc`, `volk_32fc_x2_multiply_conjugate_32fc` and
 * `volk_32fc_x2_dot_prod_32fc` that multiply and add in separate operations, included from the pinned VOLK release unchanged and compiled with
 * `-ffp-contract=off` and the instruction set of the measured level (benches/refs/build.sh, one
 * library per level).
 *
 * - x86-64 (`avx2`, `avx512`): `volk_32fc_x2_multiply_32fc_u_avx` (`_mm256_complexmul_ps`:
 *   `vmovsldup`, `vmovshdup`, `vpermilps`, two `vmulps` and `vaddsubps` per four samples). VOLK
 *   has no AVX-512 implementation of this kernel; on an AVX-512 machine its dispatcher takes
 *   `a_avx2_fma`, the same width as this one.
 * - AArch64 (`neon`): `volk_32fc_x2_multiply_32fc_neon` (`ld2`, four `fmul`, `fsub`, `fadd`,
 *   `st2` per four samples). VOLK's own build compiles it with `-funsafe-math-optimizations`
 *   and the default contraction of GCC, which fuses the products into `fmls` and `fmla`, as in
 *   `neonv8`; VOLK has no NEON kernel without fused operations in that build.
 *
 * The contract of SDRk's `mul` does not fuse the products: these are the same work in the same
 * accuracy class (R006), information next to VOLK's dispatched kernel (fused), which is the opponent
 * at these levels, where the SIMD `mul` fuses as well (K-mul-4).
 *
 * The complex dot product (`sum a[i] b[i]`, not conjugated) is the gate of `dot_complex` at the
 * same levels, whose bit-exact contract forbids fused operations as well:
 *
 * - x86-64: `volk_32fc_x2_dot_prod_32fc_u_avx` (`vmovsldup`, `vmovshdup`, `vshufps`, two
 *   `vmulps`, `vaddsubps` and one accumulating `vaddps` per four samples). VOLK's dispatcher
 *   takes `a_avx_fma` on an AVX2 or AVX-512 machine (VOLK has no AVX-512 implementation).
 * - AArch64: `volk_32fc_x2_dot_prod_32fc_neon` (two `ld2`, four `fmul`, `fsub`, `fadd` and two
 *   accumulating `fadd` per four samples). VOLK's `neonv8` machine takes `neonv8`, which fuses
 *   (`fmla`, `fmls`).
 *
 * The product with the conjugate (`a[i] conj(b[i])`) is information for `differential_detect` at the
 * same levels, as the plain product is for `differential_encode`. Their bit-exact contracts forbid
 * fused operations as well, but VOLK's dispatched kernel is the opponent at `avx2` and `neon`:
 *
 * - x86-64: `volk_32fc_x2_multiply_conjugate_32fc_u_avx`. VOLK's dispatcher takes `a_avx`, the
 *   same code, which the default contraction of GCC fuses in VOLK's own build.
 * - AArch64: `volk_32fc_x2_multiply_conjugate_32fc_neon`. VOLK's `neonv8` machine takes
 *   `neonv8`, which fuses (`fmla`, `fmls`).
 *
 * Copyright 2012, 2014 Free Software Foundation, Inc.
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * Linked only into the measurement binary of benches/kernels, which is never distributed.
 */
#define LV_HAVE_GENERIC 1
#if defined(__AVX__)
#define LV_HAVE_AVX 1
#endif
#if defined(__ARM_NEON)
#define LV_HAVE_NEON 1
#endif

/* volk_common.h declares AVX unions where the level has AVX. */
#if defined(__AVX__)
#include <immintrin.h>
#endif
#include <volk/volk_common.h>
#include <volk/volk_complex.h>
#include <volk/volk_32fc_x2_dot_prod_32fc.h>
#include <volk/volk_32fc_x2_multiply_32fc.h>
#include <volk/volk_32fc_x2_multiply_conjugate_32fc.h>

#if !defined(__AVX__) && !defined(__ARM_NEON)
#error "volk-nofma.c is built for the levels avx2, avx512 and neon only"
#endif

/* `c[i] = a[i] * b[i]` for `n` samples. */
void sdrk_volk_nofma_32fc_x2_multiply_32fc(lv_32fc_t* c,
                                           const lv_32fc_t* a,
                                           const lv_32fc_t* b,
                                           unsigned int n)
{
#if defined(__AVX__)
    volk_32fc_x2_multiply_32fc_u_avx(c, a, b, n);
#else
    volk_32fc_x2_multiply_32fc_neon(c, a, b, n);
#endif
}

/* The name of the protokernel that `sdrk_volk_nofma_32fc_x2_multiply_32fc` runs. */
const char* sdrk_volk_nofma_32fc_x2_multiply_32fc_name(void)
{
#if defined(__AVX__)
    return "u_avx";
#else
    return "neon";
#endif
}

/* `c[i] = a[i] * conj(b[i])` for `n` samples. */
void sdrk_volk_nofma_32fc_x2_multiply_conjugate_32fc(lv_32fc_t* c,
                                                     const lv_32fc_t* a,
                                                     const lv_32fc_t* b,
                                                     unsigned int n)
{
#if defined(__AVX__)
    volk_32fc_x2_multiply_conjugate_32fc_u_avx(c, a, b, n);
#else
    volk_32fc_x2_multiply_conjugate_32fc_neon(c, a, b, n);
#endif
}

/* `*result = sum a[i] * b[i]` (complex, not conjugated) of `n` samples. */
void sdrk_volk_nofma_32fc_x2_dot_prod_32fc(lv_32fc_t* result,
                                           const lv_32fc_t* a,
                                           const lv_32fc_t* b,
                                           unsigned int n)
{
#if defined(__AVX__)
    volk_32fc_x2_dot_prod_32fc_u_avx(result, a, b, n);
#else
    volk_32fc_x2_dot_prod_32fc_neon(result, a, b, n);
#endif
}

/* The name of the protokernel that `sdrk_volk_nofma_32fc_x2_dot_prod_32fc` runs. */
const char* sdrk_volk_nofma_32fc_x2_dot_prod_32fc_name(void)
{
#if defined(__AVX__)
    return "u_avx";
#else
    return "neon";
#endif
}
