#pragma once

// Qwen4 ple kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void ple_scores(const float *key, const float *h, const float *norm_key,
                        const float *norm_query, float *s_out, int device, cudaStream_t stream);
    void ple_apply(const float *value, float *h, const float *s,
                       const float *norm_conv, const uint16_t *conv_w_f16, float *hist_ring,
                       int pos, int device, cudaStream_t stream);
    void ple_apply_dyn(const float *value, float *h, const float *s,
                           const float *norm_conv, const uint16_t *conv_w_f16, float *hist_ring,
                           const int32_t *pos_dev, int device, cudaStream_t stream);
    void ple_scores_batch(const float *key, const float *h, const float *norm_key,
                              const float *norm_query, float *s_out, int T, int device,
                              cudaStream_t stream);
    void ple_apply_batch(const float *value, const float *s, const float *norm_conv,
                             const uint16_t *conv_w_f16, float *buf, float *hist_ring, float *h,
                             int base_pos, int T, int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
