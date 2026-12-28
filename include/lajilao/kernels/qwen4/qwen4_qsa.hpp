#pragma once

// Qwen4 qsa kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void qsa_q_prep(const float *qfull, const float *q_norm, int pos, float *q_out,
                        float *gate_sig_out, int device, cudaStream_t stream);
    void qsa_q_prep_tp(const float *qfull, const float *q_norm, int pos, float *q_out,
                           float *gate_sig_out, int device, cudaStream_t stream);
    void qsa_q_prep_tp_dyn(const float *qfull, const float *q_norm, const int32_t *pos_dev,
                               float *q_out, float *gate_sig_out, int device, cudaStream_t stream);
    void qsa_kv_prep(const float *k, const float *v, const float *k_norm, void *cache_k_half,
                         void *cache_v_half, int pos, int context, int device,
                         cudaStream_t stream);
    void qsa_kv_prep_tp(const float *k, const float *v, const float *k_norm, void *cache_k_half,
                            void *cache_v_half, int pos, int context, int device,
                            cudaStream_t stream);
    void qsa_kv_prep_tp_dyn(const float *k, const float *v, const float *k_norm,
                                void *cache_k_half, void *cache_v_half, const int32_t *pos_dev,
                                int context, int device, cudaStream_t stream);
    void qsa_attention_short(const float *q, const float *gate_sig, const void *cache_k_half,
                                 const void *cache_v_half, int pos, int context, int8_t *out_q,
                                 uint16_t *out_d, int device, cudaStream_t stream);
    void qsa_attention_tp(const float *q, const float *gate_sig, const void *cache_k_half,
                              const void *cache_v_half, int pos, int context, int8_t *out_q,
                              uint16_t *out_d, int device, cudaStream_t stream);
    void qsa_attention_tp_dyn(const float *q, const float *gate_sig, const void *cache_k_half,
                                  const void *cache_v_half, const int32_t *pos_dev, int context,
                                  int8_t *out_q, uint16_t *out_d, int device, cudaStream_t stream);
    void qsa_q_prep_batch(const float *qfull, const float *q_norm, int base_pos, float *q_out,
                              float *gate_sig_out, int T, int device, cudaStream_t stream);
    void qsa_kv_prep_batch(const float *qfull, const float *k_norm, void *cache_k_half,
                               void *cache_v_half, int base_pos, int context, int T, int device,
                               cudaStream_t stream);
    void qsa_attention_batch(const float *q, const float *gate_sig, const void *cache_k_half,
                                 const void *cache_v_half, int base_pos, int context, int8_t *out_q,
                                 uint16_t *out_d, int T, int device, cudaStream_t stream);
    void qsa_indexer_append_batch(const float *raw_key, float *tail, float *dead, float *pooled,
                                      const float *k_norm, int base_pos, int T, int max_cells,
                                      int device, cudaStream_t stream);
    void qsa_indexer_q_prep_batch(const float *raw_q, const float *q_norm, int base_pos,
                                      float *q_out, int T, int device, cudaStream_t stream);
    void qsa_indexer_scores_batch(const float *pooled, const float *dead, const float *q_idx,
                                      int base_pos, int max_blocks, float *scores, int T, int device,
                                      cudaStream_t stream);
    void qsa_indexer_topk_batch(const float *scores, int base_pos, int max_blocks, int cap,
                                    int32_t *ids, int T, int device, cudaStream_t stream);
    void qsa_attention_sparse_batch(const float *q, const float *gate_sig, const void *cache_k_half,
                                        const void *cache_v_half, const int32_t *ids, int base_pos,
                                        int cap, int T, int8_t *out_q, uint16_t *out_d,
                                        float *scratch, int device, cudaStream_t stream);
    void qsa_indexer_scores_decode(const float *pooled, const float *dead, const float *q_idx,
                                       int n_kv, int max_blocks, float *scores, int device,
                                       cudaStream_t stream);
    void qsa_attention_sparse_decode(const float *q, const float *gate_sig, const void *cache_k_half,
                                         const void *cache_v_half, const int32_t *ids, int width,
                                         float *part, int8_t *out_q, uint16_t *out_d, int device,
                                         cudaStream_t stream);
    void qsa_attention_dense_multihead_batch(const float *q, const float *gate_sig,
                                                 const void *cache_k_half, const void *cache_v_half,
                                                 int base_pos, int context, int8_t *out_q,
                                                 uint16_t *out_d, int T, int device,
                                                 cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
