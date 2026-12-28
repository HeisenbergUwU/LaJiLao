#pragma once

// Qwen4 gdn kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void gdn_conv(const float *qkv, const float *conv_w, float *hist, float *conv_out,
                      int device, cudaStream_t stream);
    void gdn_conv_tp(const float *qkv, const float *conv_w, float *hist, float *conv_out,
                         float *qn, float *kn, int rank, int device, cudaStream_t stream);
    void gdn_prepare(const float *conv_out, float *qn, float *kn, int device,
                         cudaStream_t stream);
    void gdn_prepare_tp(const float *conv_out, float *qn, float *kn, int device,
                            cudaStream_t stream);
    void gdn_step(const float *qn, const float *kn, const float *conv_out,
                      const float *z, const float *ssm_a, const float *dt_bias,
                      const float *ssm_norm, const float *beta, const float *alpha,
                      float *state, float *tmp_o, int8_t *out_q, uint16_t *out_d, int device,
                      cudaStream_t stream);
    void gdn_step_tp(const float *qn, const float *kn, const float *conv_out,
                         const float *z, const float *ssm_a, const float *dt_bias,
                         const float *ssm_norm, const float *beta, const float *alpha,
                         float *state, float *tmp_o, int8_t *out_q, uint16_t *out_d, int rank,
                         int device, cudaStream_t stream);
    void gdn_conv_tp_batch(const float *qkvz, const float *conv_w, float *hist,
                               float *conv_out, float *qn, float *kn, int rank, int T, int device,
                               cudaStream_t stream);
    void gdn_step_tp_batch(const float *qn, const float *kn, const float *conv_out,
                               const float *qkvz, const float *ssm_a, const float *dt_bias,
                               float *state, float *out_o, int rank, int T, int device,
                               cudaStream_t stream);
    void gdn_norm_quant_batch(const float *o, const float *qkvz, const float *ssm_norm,
                                  int8_t *out_q, uint16_t *out_d, int T, int device,
                                  cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
