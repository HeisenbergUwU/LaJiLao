#pragma once

// Qwen4 misc kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void allreduce_sum2(float *out, const float *local, const float *peer, int n, int device,
                            cudaStream_t stream);
    void argmax_f32(const float *x, int n, int32_t *out_idx, int device, cudaStream_t stream);
    void argmax_f32_val(const float *x, int n, int32_t *out_idx, float *out_val, int device,
                            cudaStream_t stream);
    void init_h_from_emb_batch(const float *emb, float *h, int T, int dim, int device,
                                   cudaStream_t stream);
    void topk_logits_select(const float *logits, int n, int k, float *out_vals,
                            int32_t *out_idx, int32_t *out_count, int max_out, int device,
                            cudaStream_t stream);
    void sample_gumbel_partial(const float *logits, int n, int base_idx, float inv_temp,
                               unsigned int seed_lo, unsigned int seed_hi,
                               float *out_score, int *out_idx, float *out_logit, int blocks,
                               int device, cudaStream_t stream);
    void sample_mass_partial(const float *logits, int n, float inv_temp, float cand_logit,
                             float *out_stats, int blocks, int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
