#pragma once

// Qwen4 norm kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void grouped_rmsnorm_split(const float *x, const float *w, float *xn_out, int8_t *out_q,
                                   uint16_t *out_d, int streams, int dim, float eps, int device,
                                   cudaStream_t stream);
    void silu_div_quantize_split(const float *x, int8_t *out_q, uint16_t *out_d, float divisor,
                                     int n, int device, cudaStream_t stream);
    void swiglu_quantize_split(const float *gate, const float *up, int8_t *out_q, uint16_t *out_d,
                                   int n, int device, cudaStream_t stream);
    void grouped_rmsnorm_split_batch(const float *x, const float *w, float *xn_out,
                                         int8_t *out_q, uint16_t *out_d, int hc, int dim, float eps,
                                         int T, int device, cudaStream_t stream);
    void swiglu_quantize_split_batch(const float *gu, int8_t *out_q, uint16_t *out_d, int T,
                                         int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
