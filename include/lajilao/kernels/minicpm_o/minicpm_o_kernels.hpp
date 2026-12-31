#pragma once

// MiniCPM-o 5.5 Thinker sm_75 kernels.
// Self-contained kernels; no dependency on other model backends.
#include <cstdint>
#include <cuda_runtime_api.h>

namespace lajilao::models::minicpm_o
{
    constexpr int kLayers = 40;
    constexpr int kHidden = 2048;
    constexpr int kVocab = 248168;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 256;
    constexpr int kRopeDim = 64;

    constexpr int kGdnKHeads = 16;
    constexpr int kGdnVHeads = 32;
    constexpr int kGdnHeadDim = 128;
    constexpr int kGdnKeyDim = kGdnKHeads * kGdnHeadDim;
    constexpr int kGdnValDim = kGdnVHeads * kGdnHeadDim;
    constexpr int kGdnConvDim = 2 * kGdnKeyDim + kGdnValDim;

    constexpr int kExperts = 256;
    constexpr int kTopK = 8;
    constexpr int kExpertFfn = 512;
    constexpr int kSharedFfn = 512;

    constexpr float kEps = 1e-6f;
    constexpr float kRopeTheta = 1.0e7f;

    struct alignas(4) Q81Block
    {
        uint16_t d;
        uint16_t s;
        int8_t qs[32];
    };
    static_assert(sizeof(Q81Block) == 36, "Q8_1 block must be 36 bytes");
} // namespace lajilao::models::minicpm_o

namespace lajilao::models::minicpm_o::kernels
{
    using Q81 = ::lajilao::models::minicpm_o::Q81Block;

    void quantize_q8_1(const float *x, Q81 *out, int n, int device, cudaStream_t stream);
    void argmax_f32(const float *x, int n, int32_t *out_idx, int device, cudaStream_t stream);
    void argmax_f32_val(const float *x, int n, int32_t *out_idx, float *out_val, int device,
                        cudaStream_t stream);
    void gemv_kquant(int quant, const void *w, const Q81 *xq, float *y, int K, int N,
                     int device, cudaStream_t stream);
    void gdn_conv(const float *qkv, const float *conv_w, float *hist, float *conv_out,
                  int device, cudaStream_t stream);
    void gdn_conv_tp(const float *qkv, const float *conv_w, float *hist, float *conv_out,
                     float *qn, float *kn, int rank, int device, cudaStream_t stream);
    void gdn_prepare(const float *conv_out, float *qn, float *kn, int device,
                     cudaStream_t stream);
    void router_gemv_topk(const float *w, const float *x, float *logits, int K, int N,
                          int32_t *ids_out, float *w_out, float *sg_out, int32_t *counter,
                          int device, cudaStream_t stream);
    void moe_expert_gate_up(int quant, const void *gate_exps, const void *up_exps,
                            const Q81 *xq, const int32_t *ids, Q81 *acts_q8, int device,
                            cudaStream_t stream, int split_rank = -1);
    void moe_expert_down(int quant, const void *down_exps, const Q81 *acts_q8,
                         const int32_t *ids, const float *weights, const float *shared_out,
                         const float *sg_out, float *y, int device, cudaStream_t stream,
                         int split_rank = -1, int include_shared = 1);

    void gemv_q4k_fast(const void *weights, const void *xq, float *y, int K, int N, int device,
                       cudaStream_t stream);
    void moe_expert_down_q4k(const void *down_exps, const void *acts_q8, const int32_t *ids,
                             const float *weights, const float *shared_out, const float *sg_out,
                             float *y, int F, int N, int split_rank, int include_shared,
                             int device, cudaStream_t stream);
    void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int device,
                     cudaStream_t stream);
    void rmsnorm_quant_q8_1(const float *x, const float *w, float *y, void *out_q81, int n,
                            float eps, int device, cudaStream_t stream);
    void residual_rmsnorm_q8_1(float *h, const float *delta, const float *w, float *y,
                               void *out_q81, int n, float eps, int device, cudaStream_t stream);
    void swiglu_quant_q8_1(const float *gate_up, void *out_q81, int n, int device,
                           cudaStream_t stream);
    void residual_add(float *h, const float *x, int n, int device, cudaStream_t stream);
    void silu_mul(const float *gate, const float *up, float *out, int n, int device,
                  cudaStream_t stream);

    void fill_rope_inv_freq(float *inv_freq, int rope_dim, float theta, int device,
                            cudaStream_t stream);
    void gdn_recurrence(const float *qn, const float *kn, const float *conv_out,
                        const float *ssm_a, const float *dt_bias, const float *beta_raw,
                        const float *alpha_raw, float *state, float *tmp_o, int device,
                        cudaStream_t stream);
    void gdn_gate_norm(const float *tmp_o, const float *z, const float *ssm_norm, float *out,
                       float eps, int device, cudaStream_t stream);

    void attn_q_prepare(const float *qraw, const float *q_norm_w, const float *inv_freq,
                        int pos, float *q_out, float *gate_sig, float eps, int device,
                        cudaStream_t stream);
    void attn_kv_prepare(const float *kraw, const float *vraw, const float *k_norm_w,
                         const float *inv_freq, int pos, float *k_cache, float *v_cache,
                         float eps, int device, cudaStream_t stream);
    void attn_attend(const float *q, const float *gate_sig, const float *k_cache,
                     const float *v_cache, int pos, float *out, int device,
                     cudaStream_t stream);

    // Tensor-parallel (2 ranks) kernels.
    void gdn_recurrence_tp(const float *qn, const float *kn, const float *conv_out,
                           const float *ssm_a, const float *dt_bias, const float *beta_raw,
                           const float *alpha_raw, float *state, float *tmp_o, int device,
                           cudaStream_t stream);
    void gdn_gate_norm_tp(const float *tmp_o, const float *z, const float *ssm_norm, float *out,
                          float eps, int device, cudaStream_t stream);
    void attn_q_prepare_tp(const float *qraw, const float *q_norm_w, const float *inv_freq,
                           const int32_t *pos_dev, float *q_out, float *gate_sig, float eps,
                           int device, cudaStream_t stream);
    void attn_kv_prepare_tp(const float *kraw, const float *vraw, const float *k_norm_w,
                            const float *inv_freq, const int32_t *pos_dev, float *k_cache,
                            float *v_cache, float eps, int device, cudaStream_t stream);
    void attn_attend_tp(const float *q, const float *gate_sig, const float *k_cache,
                        const float *v_cache, const int32_t *pos_dev, float *out, int device,
                        cudaStream_t stream);

    // Cross-GPU tensor-parallel allreduce primitives (peer UVA pointers).
    void tp_signal_flag(int32_t *flag, const int32_t *epoch_dev, int device,
                        cudaStream_t stream);
    void tp_allreduce_residual_rmsnorm_q8_1(float *h, const float *partial_rank0,
                                            const float *partial_rank1, const float *w, float *y,
                                            void *out_q81, const int32_t *peer_flag,
                                            const int32_t *epoch_dev, int n, float eps,
                                            int device, cudaStream_t stream);
    void tp_allreduce_residual(float *h, const float *partial_rank0,
                               const float *partial_rank1, const int32_t *peer_flag,
                               const int32_t *epoch_dev, int n, int device, cudaStream_t stream);
} // namespace lajilao::models::minicpm_o::kernels
