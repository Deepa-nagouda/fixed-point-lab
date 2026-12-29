#include <stddef.h>
#include <stdint.h>

/* Forward declarations from dsp_kernels.c */
void fir_f32_c(const float *x, const float *h, float *y, size_t n, size_t taps);
void fir_q15_sat_c(const int16_t *x, const int16_t *h, int16_t *y, size_t n, size_t taps);

#ifdef USE_CMSIS_DSP
#include "dsp/transform_functions.h"
#include "dsp/filtering_functions.h"

int cmsis_fir_q15_run(const int16_t *x, const int16_t *h, int16_t *y, uint32_t block_size, uint32_t num_taps) {
    arm_fir_instance_q15 S;
    int16_t state[2048] = {0};
    arm_fir_init_q15(&S, (uint16_t)num_taps, (q15_t *)h, state, block_size);
    arm_fir_q15(&S, (q15_t *)x, y, block_size);
    return 0;
}
#else
int cmsis_fir_q15_run(const int16_t *x, const int16_t *h, int16_t *y, uint32_t block_size, uint32_t num_taps) {
    fir_q15_sat_c(x, h, y, (size_t)block_size, (size_t)num_taps);
    return 0;
}
#endif