/*
 * The work function of GNU Radio's `moving_average_ff` and `moving_average_cc`
 * (gr-blocks/lib/moving_average_impl.{h,cc}, `moving_average_impl<T>::work` for a vector length
 * of 1, GNU Radio main at ec1bf15) translated from C++ to C, member for member:
 *
 * - the members `d_length`, `d_scale` and `d_max_iter` live in the object; the outputs have the
 *   type of `d_scale`, so it is read again for every output, as in C++;
 * - every call forms the running sum anew from the `length - 1` samples before its first input
 *   (`std::accumulate` from zero) and handles at most `max_iter` samples (4096 by default); inside
 *   a call the newest sample is added, the sum is written times the scale, and the oldest sample
 *   is subtracted;
 * - for `gr_complex` the scale is complex, and `sum * d_scale` is the product of `std::complex`
 *   with the C99/C++ rules for infinities and NaNs (the run-time helper `__mulsc3` when the
 *   result is NaN), which `float _Complex` has in C.
 *
 * `in` starts `length - 1` samples before the first new input, as `set_history(length)` lets
 * the scheduler of GNU Radio pass it.
 *
 * Left out: the branch for `d_vlen > 1` (vectors, with VOLK) and the change of the parameters
 * between two calls (`d_updated`, one branch per call).
 *
 * Copyright 2008,2010,2013,2017,2018 Free Software Foundation, Inc.
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Linked only into the measurement binary of benches/kernels, which is never distributed.
 */
#include <complex.h>

#define GR_MOVING_AVERAGE(name, T)                                                                 \
    typedef struct {                                                                               \
        int d_length;                                                                              \
        T d_scale;                                                                                 \
        int d_max_iter;                                                                            \
    } sdrk_gr_moving_average_##name;                                                               \
                                                                                                   \
    int sdrk_gr_moving_average_##name##_work(sdrk_gr_moving_average_##name* self,                  \
                                             int noutput_items,                                    \
                                             const T* in,                                          \
                                             T* out)                                               \
    {                                                                                              \
        const unsigned int num_iter =                                                              \
            noutput_items < self->d_max_iter ? noutput_items : self->d_max_iter;                   \
        T sum = 0.0f;                                                                              \
        for (int i = 0; i < self->d_length - 1; i++) {                                             \
            sum += in[i];                                                                          \
        }                                                                                          \
                                                                                                   \
        for (unsigned int i = 0; i < num_iter; i++) {                                              \
            sum += in[i + self->d_length - 1];                                                     \
            out[i] = sum * self->d_scale;                                                          \
            sum -= in[i];                                                                          \
        }                                                                                          \
        return num_iter;                                                                           \
    }

GR_MOVING_AVERAGE(ff, float)
GR_MOVING_AVERAGE(cc, float _Complex)
