#pragma once

// Nemotron-Labs Cascade-3 (nemotron_h_moe) sm_75 kernels.
// Reused Qwen4 kernels (Q8_1 quantization, k-quant GEMV, argmax) are linked
// from lajilao_qwen4; this header declares the Cascade-3-specific operators.
#include "lajilao/kernels/cascade3/cascade3_types.hpp"

#include <cstdint>
#include <cuda_runtime_api.h>

namespace lajilao::models::cascade3
{
    using Q81 = ::lajilao::models::cascade3::Q81Block;

    constexpr int kLayers = 52;
    constexpr int kHidden = 2688;
    constexpr int kVocab = 131072;

    constexpr int kMambaHeads = 64;
    constexpr int kMambaHeadDim = 64;
    constexpr int kMambaInner = kMambaHeads * kMambaHeadDim; // 4096
    constexpr int kMambaState = 128;
    constexpr int kMambaGroups = 8;
    constexpr int kMambaConv = 4;
    constexpr int kMambaConvDim = kMambaInner + 2 * kMambaGroups * kMambaState; // 6144
    constexpr int kMambaProj = kMambaInner + kMambaConvDim + kMambaHeads;       // 10304

    constexpr int kAttnHeads = 32;
    constexpr int kAttnKvHeads = 2;
    constexpr int kAttnHeadDim = 128;
    constexpr int kAttnDim = kAttnHeads * kAttnHeadDim; // 4096
    constexpr int kKvDim = kAttnKvHeads * kAttnHeadDim; // 256

    constexpr int kExperts = 128;
    constexpr int kTopK = 6;
    constexpr int kExpertFfn = 1856;
    constexpr int kSharedFfn = 3712;

    constexpr float kEps = 1e-5f;
    constexpr float kRoutedScale = 2.5f;
    constexpr int kAttnDecodeSplits = 32;
    constexpr int kAttnPartialStride = 130; // m, l, acc[128]

    constexpr int kGGUFQ5_0 = 6;
    constexpr int kGGUFQ8_0 = 8;
    constexpr int kGGUFQ4_K = 12;
    constexpr int kGGUFQ5_K = 13;
    constexpr int kGGUFQ6_K = 14;
} // namespace lajilao::models::cascade3

namespace lajilao::models::cascade3::kernels
{
    using Q81 = ::lajilao::models::cascade3::Q81;

    // Model-owned quantization / argmax / attention helpers.
    void quantize_q8_1(const float *x, Q81 *out, int n, int device, cudaStream_t stream);
    void argmax_f32(const float *x, int n, int32_t *out_idx, int device, cudaStream_t stream);
    void gemv_kquant(int quant, const void *w, const Q81 *xq, float *y, int K, int N,
                     int device, cudaStream_t stream);
    void gemv_kquant_signal(int quant, const void *w, const Q81 *xq, float *y, int K,
                            int N, int device, cudaStream_t stream, int32_t *signal_flag,
                            const int32_t *epoch_dev, int32_t epoch_scalar,
                            int32_t *counter);
    void gqa_attention_batch_on_device(const float *q, const void *cache_k,
                                       const void *cache_v, float *out, int pos0, int T,
                                       int n_head, int n_kv, int head_dim, int sliding_window,
                                       float scale, int device, cudaStream_t stream,
                                       float *split_workspace, int cache_cap);
    void gqa_attention_decode_mma_tp_q8(const float *q, const void *cache_k,
                                        const void *cache_v, const int32_t *pos_dev, int pos,
                                        void *out_q8, int splits, float scale, float *workspace,
                                        int device, cudaStream_t stream);

    // Dense GEMV over GGUF Q5_0/Q8_0 raw blocks and Q4_K/Q5_K/Q6_K dispatch.
    void gemv_q5_0(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                   cudaStream_t stream);
    void gemv_q8_0_raw(const void *w, const Q81 *xq, float *y, int K, int N, int device,
                       cudaStream_t stream);

    // Elementwise / normalization.
    void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int device,
                     cudaStream_t stream);
    void rmsnorm_quant_q8_1(const float *x, const float *w, float *y, Q81 *out_q, int n,
                            float eps, int device, cudaStream_t stream);
    void residual_add(float *h, const float *delta, int n, int device, cudaStream_t stream);
    void relu2_quant_q8_1(const float *x, Q81 *out_q, int n, int device, cudaStream_t stream);

    // MoE router (sigmoid gating + correction bias + top-k + normalize/scale).
    void router_logits_f32(const float *w, const float *x, float *logits, int K, int N,
                           int device, cudaStream_t stream);
    void router_logits_topk_f32(const float *w, const float *x, float *logits,
                                const float *bias, int K, int n, int topk, float scale,
                                int norm_topk, int32_t *ids, float *wts,
                                int32_t *counter, int device, cudaStream_t stream);
    void router_topk(const float *logits, const float *bias, int n, int topk, float scale,
                     int norm_topk, int32_t *ids, float *wts, int device,
                     cudaStream_t stream);

    // Routed MoE experts (relu^2 MLP, no gate projection).
    void moe_expert_up(int quant, const void *up_exps, const Q81 *xq, const int32_t *ids,
                       float *out, int K, int F, int topk, int device, cudaStream_t stream);
    void moe_expert_down(int quant, const void *down_exps, const Q81 *acts_q8,
                         const int32_t *ids, const float *wts, const float *shared_out,
                         float *y, int K, int N, int topk, int device,
                         cudaStream_t stream);

    // Mamba2 mixer (conv1d + selective scan + gated grouped RMSNorm).
    void mamba_conv_step(const float *xbc_in, const float *conv_w, const float *conv_b,
                         float *hist, float *conv_out, int conv_dim, int device,
                         cudaStream_t stream);
    void mamba_ssm_step(const float *conv_out, const float *z, const float *dt_raw,
                        const float *dt_bias, const float *ssm_a, const float *ssm_d,
                        float *state, float *yraw, int device, cudaStream_t stream);
    void mamba_gated_norm(const float *yraw, const float *z, const float *ssm_norm,
                          float *out, int group_size, int groups, float eps, int device,
                          cudaStream_t stream);
    void mamba_gated_norm_q8_1(const float *yraw, const float *z, const float *ssm_norm,
                               Q81 *out, int group_size, int groups, float eps, int device,
                               cudaStream_t stream);

    // NoPE causal GQA attention.
    void attn_write_kv(const float *kraw, const float *vraw, float *k_cache,
                       float *v_cache, int pos, int device, cudaStream_t stream);
    void attn_attend_nope(const float *q, const float *k_cache, const float *v_cache,
                          int pos, float *out, int device, cudaStream_t stream);
    // GQA split-key decode attention: 16 query heads share each KV row in shared
    // memory; 32 key splits per KV head combined after the partial softmax.
    void attn_attend_nope_split(const float *q, const float *k_cache, const float *v_cache,
                                const int32_t *pos_dev, int pos, float *partial, float *out,
                                int device, cudaStream_t stream);
    // FP16 KV cache variants used by the model (half cache layout [pos][2][128]).
    void attn_write_kv_half(const float *kraw, const float *vraw, void *k_cache,
                            void *v_cache, const int32_t *pos_dev, int pos, int device,
                            cudaStream_t stream);
    void attn_attend_nope_split_half(const float *q, const void *k_cache,
                                     const void *v_cache, const int32_t *pos_dev, int pos,
                                     float *partial, float *out, int device,
                                     cudaStream_t stream);
    void attn_write_kv_batch_half(const float *kraw, const float *vraw, void *k_cache,
                                  void *v_cache, int pos0, int T, int device,
                                  cudaStream_t stream);
    void convert_f32_to_f16(const float *src, uint16_t *dst, int64_t n, int device,
                            cudaStream_t stream);

    // ---------------- batched prefill kernels ----------------
    // Dequantize n_elements (multiple of 32) of a quantized matrix to FP16.
    void dequant_to_f16(int quant, const void *src, uint16_t *dst, int64_t n_elements,
                        int device, cudaStream_t stream);
    void rmsnorm_batch(const float *x, const float *w, uint16_t *out_f16, float *out_f32,
                       int rows, int n, float eps, int device, cudaStream_t stream);
    void residual_add_batch(float *h, const float *delta, int rows, int n, int device,
                            cudaStream_t stream);
    void relu2_f32_to_f16(const float *src, uint16_t *dst, int64_t n, int device,
                          cudaStream_t stream);
    void mamba_conv_seq(const float *proj, int proj_stride, int xbc_offset,
                        const float *conv_w, const float *conv_b, float *hist,
                        float *conv_out, int conv_dim, int T, int device,
                        cudaStream_t stream);
    void mamba_scan_seq(const float *conv_out, const float *dt_raw, int dt_stride,
                        const float *dt_bias, const float *ssm_a, const float *ssm_d,
                        float *state, float *yraw, int T, int device, cudaStream_t stream);
    void mamba_gated_norm_seq(const float *yraw, const float *z, int z_stride,
                              const float *ssm_norm, uint16_t *out_f16, int T,
                              int group_size, int groups, float eps, int device,
                              cudaStream_t stream);
    void attn_write_kv_batch(const float *kraw, const float *vraw, float *k_cache,
                             float *v_cache, int pos0, int T, int device,
                             cudaStream_t stream);
    void attn_prefill_nope(const float *q, int q_stride, const float *k_cache,
                           const float *v_cache, int pos0, int T, uint16_t *out_f16,
                           int out_stride, int device, cudaStream_t stream);
    void router_topk_batch(const float *logits, const float *bias, int n, int topk,
                           float scale, int norm_topk, int32_t *ids, float *wts, int T,
                           int device, cudaStream_t stream);
    void gather_rows_f16(const uint16_t *src, const int32_t *idx, uint16_t *dst, int m,
                         int n, int device, cudaStream_t stream);
    void scatter_add_weighted(const float *expert_out, const float *weights,
                              const int32_t *tokens, float *out, int m, int n, int device,
                              cudaStream_t stream);

    // ---------------- packed-weight (aligned arrays) fast paths ----------------
    // GGUF Q5_0/Q8_0 blocks are unpacked at load time into separate aligned
    // arrays (same total bytes): Q5_0 = d[NB] u16 | qh[NB] u32 | qs[NB] 16B;
    // Q8_0 = q[NB] 32B | d[NB] u16. This removes unaligned byte loads from the
    // hot GEMV/dequant loops.
    struct MatrixView
    {
        int quant = 0;
        const uint8_t *raw = nullptr;
        const uint8_t *d = nullptr;   // Q5_0 fp16 scale array (2 B/block)
        const uint8_t *qh = nullptr;  // Q5_0 high bits (4 B/block)
        const uint8_t *qs = nullptr;  // Q5_0 low nibbles (16 B/block)
        const int8_t *q = nullptr;    // Q8_0 int8 quants (32 B/block)
        const uint16_t *d8 = nullptr; // Q8_0 fp16 scale array
        int K = 0;
        int N = 0;       // rows per expert (or total rows for dense)
        int experts = 1; // >1 for 3D expert tensors
        size_t stride_d = 0;
        size_t stride_qh = 0;
        size_t stride_qs = 0;
        size_t stride_q = 0;
        size_t stride_d8 = 0;
        size_t stride_raw = 0;
    };

    void repack_q5_0_device(const void *raw, uint8_t *d, uint8_t *qh, uint8_t *qs,
                            int64_t n_blocks, int device, cudaStream_t stream);
    void repack_q8_0_device(const void *raw, int8_t *q, uint16_t *d, int64_t n_blocks,
                            int device, cudaStream_t stream);
    void gemv_attn_qkv_tp(const MatrixView &mq, const MatrixView &mk,
                          const MatrixView &mv, const Q81 *xq, float *qout,
                          float *kout, float *vout, int device, cudaStream_t stream);
    void gemv_matrix(const MatrixView &m, const Q81 *xq, float *y, int device,
                     cudaStream_t stream, int32_t *signal_flag = nullptr,
                     const int32_t *epoch_dev = nullptr, int32_t epoch_scalar = 0,
                     int32_t *signal_counter = nullptr);
    void gemv_up_relu2_q8(const MatrixView &m, const Q81 *xq, Q81 *out_q, int device,
                          cudaStream_t stream);
    void gemv_mamba_in_q5_tp(const MatrixView &m, const Q81 *xq, float *proj,
                             float *conv_out, const float *conv_w, const float *conv_b,
                             float *hist, int inner, int conv_dim, int device,
                             cudaStream_t stream);
    void moe_expert_up_relu2_q8(const MatrixView &m, const Q81 *xq, const int32_t *ids,
                                Q81 *out_q, int topk, int device, cudaStream_t stream);
    // Adds the matrix-vector product into y (Q5_0/Q8_0); returns false if the
    // quant type needs the two-step gemv + residual path.
    bool gemv_matrix_add(const MatrixView &m, const Q81 *xq, float *y, int device,
                         cudaStream_t stream);
    // ---------------- tensor-parallel helpers ----------------
    void repack_q5_0_shard_device(const void *raw, uint8_t *d, uint8_t *qh, uint8_t *qs,
                                  int n_rows_full, int n_rows_shard, int nb_full,
                                  int nb_shard, int experts, int mode, int row_start,
                                  int block_off, const int32_t *row_map, int device,
                                  cudaStream_t stream);
    void repack_q8_0_shard_device(const void *raw, int8_t *q, uint16_t *d8,
                                  int n_rows_full, int n_rows_shard, int nb_full,
                                  int nb_shard, int experts, int mode, int row_start,
                                  int block_off, const int32_t *row_map, int device,
                                  cudaStream_t stream);
    void mamba_ssm_step_tp(const float *conv_out, const float *dt_raw,
                           const float *dt_bias, const float *ssm_a,
                           const float *ssm_d, float *state, float *yraw, int heads,
                           int groups, int inner, int conv_dim, int state_dim,
                           int head_dim, int device, cudaStream_t stream);
    void mamba_scan_seq_tp_split(const float *conv_out, const float *dt_raw,
                                 int dt_stride, const float *dt_bias,
                                 const float *ssm_a, const float *ssm_d, float *state,
                                 float *partial, float *yraw, int T, int heads, int groups,
                                 int inner, int conv_dim, int state_dim, int head_dim,
                                 int device, cudaStream_t stream);
    void attn_write_kv_half_tp(const float *kraw, const float *vraw, void *k_cache,
                               void *v_cache, const int32_t *pos_dev, int pos, int kv_dim,
                               int device, cudaStream_t stream);
    void attn_write_kv_batch_half_tp(const float *kraw, const float *vraw, void *k_cache,
                                     void *v_cache, int pos0, int T, int kv_dim,
                                     int device, cudaStream_t stream);
    void tp_signal_flag(int32_t *flag, const int32_t *epoch_dev, int32_t epoch_scalar,
                        int device, cudaStream_t stream);
    void tp_wait_flag(const int32_t *peer_flag, const int32_t *epoch_dev,
                      int32_t epoch_scalar, int device, cudaStream_t stream);
    void tp_allreduce_residual(float *h, const float *local_delta,
                               const float *peer_delta, int n, const int32_t *peer_flag,
                               const int32_t *epoch_dev, int32_t epoch_scalar, int device,
                               cudaStream_t stream);
    void tp_add_batch(float *h, const float *local_delta, const float *peer_delta,
                      int64_t n, int device, cudaStream_t stream);
    void tp_reduce_rmsnorm_q8_1(float *h, const float *local_delta,
                                 const float *peer_delta, const float *norm_w,
                                 float *xnorm, Q81 *out_q, int n, float eps,
                                 const float *extra_local, const float *extra_peer,
                                 const int32_t *peer_flag, const int32_t *epoch_dev,
                                 int32_t epoch_scalar, int device, cudaStream_t stream);
    void argmax_f32_val(const float *x, int n, float *out_val, int32_t *out_idx,
                        int device, cudaStream_t stream);

    void dequant_matrix_to_f16(const MatrixView &m, int expert, uint16_t *dst, int device,
                               cudaStream_t stream);
    void moe_expert_up_matrix(const MatrixView &m, const Q81 *xq, const int32_t *ids,
                              float *out, int topk, int device, cudaStream_t stream);
    void moe_expert_down_matrix(const MatrixView &m, const Q81 *acts_q8,
                                const int32_t *ids, const float *wts,
                                const float *shared_out, float *y, int topk, int device,
                                cudaStream_t stream, int32_t *signal_flag = nullptr,
                                const int32_t *epoch_dev = nullptr, int32_t epoch_scalar = 0,
                                int32_t *signal_counter = nullptr);
    void moe_expert_down_matrix_add(const MatrixView &m, const Q81 *acts_q8,
                                    const int32_t *ids, const float *wts,
                                    const float *shared_out, float *h, int topk,
                                    int device, cudaStream_t stream);
} // namespace lajilao::models::cascade3::kernels
