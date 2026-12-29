#include <math.h>
#include <stdint.h>
#include <stddef.h>

int16_t float_to_q15(float x) {
    if (x >= 0.999969f) return 32767;
    if (x <= -1.0f) return -32768;
    return (int16_t)lrintf(x * 32768.0f);
}

float q15_to_float(int16_t q) {
    return (float)q / 32768.0f;
}

int16_t q15_sat_add(int16_t a, int16_t b) {
    int32_t sum = (int32_t)a + (int32_t)b;
    if (sum > 32767) return 32767;
    if (sum < -32768) return -32768;
    return (int16_t)sum;
}

int16_t q15_mul_sat(int16_t a, int16_t b) {
    int32_t acc = ((int32_t)a * (int32_t)b + (1 << 14)) >> 15;
    if (acc > 32767) return 32767;
    if (acc < -32768) return -32768;
    return (int16_t)acc;
}

void fir_f32_c(const float *x, const float *h, float *y, size_t n, size_t taps) {
    for (size_t i = 0; i < n; ++i) {
        float acc = 0.0f;
        size_t max_k = (i + 1 < taps) ? (i + 1) : taps;
        for (size_t k = 0; k < max_k; ++k) {
            acc += h[k] * x[i - k];
        }
        y[i] = acc;
    }
}

void fir_q15_wrap_c(const int16_t *x, const int16_t *h, int16_t *y, size_t n, size_t taps) {
    for (size_t i = 0; i < n; ++i) {
        int16_t acc = 0;
        size_t max_k = (i + 1 < taps) ? (i + 1) : taps;
        for (size_t k = 0; k < max_k; ++k) {
            int16_t prod = (int16_t)(((int32_t)h[k] * (int32_t)x[i - k]) >> 15);
            acc = (int16_t)(acc + prod); /* Deliberate wrap-around overflow */
        }
        y[i] = acc;
    }
}

void fir_q15_sat_c(const int16_t *x, const int16_t *h, int16_t *y, size_t n, size_t taps) {
    for (size_t i = 0; i < n; ++i) {
        int64_t acc = 0;
        size_t max_k = (i + 1 < taps) ? (i + 1) : taps;
        for (size_t k = 0; k < max_k; ++k) {
            acc += (int64_t)h[k] * (int64_t)x[i - k];
        }
        int64_t rounded = (acc + (1LL << 14)) >> 15;
        if (rounded > 32767) rounded = 32767;
        if (rounded < -32768) rounded = -32768;
        y[i] = (int16_t)rounded;
    }
}

/* Simple radix-2 Cooley-Tukey in-place DFT/FFT helper for float32 (N = power of 2) */
void fft_f32_c(float *re, float *im, size_t n) {
    size_t j = 0;
    for (size_t i = 0; i < n; ++i) {
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
        size_t m = n >> 1;
        while (m >= 1 && j >= m) {
            j -= m;
            m >>= 1;
        }
        j += m;
    }
    for (size_t s = 2; s <= n; s <<= 1) {
        size_t half = s >> 1;
        float theta = -2.0f * 3.14159265358979323846f / (float)s;
        float w_step_re = cosf(theta);
        float w_step_im = sinf(theta);
        for (size_t k = 0; k < n; k += s) {
            float w_re = 1.0f;
            float w_im = 0.0f;
            for (size_t idx = 0; idx < half; ++idx) {
                size_t i0 = k + idx;
                size_t i1 = i0 + half;
                float t_re = w_re * re[i1] - w_im * im[i1];
                float t_im = w_re * im[i1] + w_im * re[i1];
                re[i1] = re[i0] - t_re;
                im[i1] = im[i0] - t_im;
                re[i0] = re[i0] + t_re;
                im[i0] = im[i0] + t_im;
                float next_re = w_re * w_step_re - w_im * w_step_im;
                w_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_re;
            }
        }
    }
}