#pragma once

// Qwen4 mtp kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void fwht128_rows(const float *x, float *y, int rows, int dim, int device,
                          cudaStream_t stream);
    void rmsnorm_f32(const float *x, const float *w, float *y, int dim, float eps, int device,
                         cudaStream_t stream);
    void mtp_add_bcast4(const float *h2, const float *e2, float *out, int hc, int dim,
                            int device, cudaStream_t stream);
    void embed_iq4_dequant(const uint8_t *table, size_t row_bytes, const int32_t *tok_dev,
                               float *out, int dim, int device, cudaStream_t stream);
    void mtp_moe_gate_up(const void *experts, const int32_t *ids, const int8_t *xq,
                             const uint16_t *xd, float *gu, int device, cudaStream_t stream);
    void mtp_moe_down_combine(const void *experts, const int32_t *ids, const float *weights,
                                  const int8_t *act_q, const uint16_t *act_d, const float *sg,
                                  const float *shared_out, float *y, int device,
                                  cudaStream_t stream);
    void argmax_f32_rows(const float *x, int rows, int n, int32_t *out_idx, float *out_val,
                             int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
