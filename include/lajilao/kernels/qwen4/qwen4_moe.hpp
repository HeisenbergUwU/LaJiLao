#pragma once

// Qwen4 moe kernel launch wrappers. Declarations only; implementations live in
// the matching src/kernels/qwen4/*.cu file.
#include "lajilao/models/qwen4/qwen4_internal.hpp"

namespace lajilao::models::qwen4::kernels
{
    using Q81 = ::lajilao::models::qwen4::Q81Block;

    void router_gemv_topk(const float *w, const float *x, float *logits, int K, int N,
                              int32_t *ids_out, float *w_out, float *sg_out, int32_t *counter,
                              int device, cudaStream_t stream);
    void router_q8_gemv_topk(const Q8Packed &w, const int8_t *xq, const uint16_t *xd,
                             float *logits, int32_t *ids_out, float *w_out, float *sg_out,
                             int32_t *counter, int device, cudaStream_t stream);
    void router_topk(const float *logits, const float *x, const float *gate_shexp_w,
                         int32_t *ids_out, float *w_out, float *sg_out, int device,
                         cudaStream_t stream);
    void moe_expert_gate_up(int quant, const void *gate_exps, const void *up_exps,
                                const Q81 *xq, const int32_t *ids, Q81 *acts_q8, int device,
                                cudaStream_t stream, int split_rank = -1);
    void moe_expert_down(int quant, const void *down_exps, const Q81 *acts_q8,
                             const int32_t *ids, const float *weights, const float *shared_out,
                             const float *sg_out, float *y, int device, cudaStream_t stream,
                             int split_rank = -1, int include_shared = 1);
    void moe_expert_down_signal(int quant, const void *down_exps, const Q81 *acts_q8,
                                    const int32_t *ids, const float *weights, const float *shared_out,
                                    const float *sg_out, float *y, int32_t *flag,
                                    const int32_t *epoch, int32_t *counter, int device,
                                    cudaStream_t stream, int split_rank, int include_shared);
    void router_gemv_batch(const float *w, const float *x, float *logits, int K, int N, int T,
                               int device, cudaStream_t stream);
    void router_topk_batch(const float *logits, int32_t *ids_out, float *w_out, float *sg_out,
                               int T, int device, cudaStream_t stream);
    void moe_expert_gate_up_batch(int quant, const void *gate_exps, const void *up_exps,
                                      const Q81 *xq, const int32_t *ids, Q81 *acts_q8, int device,
                                      cudaStream_t stream, int T, int split_rank);
    void moe_expert_down_batch(int quant, const void *down_exps, const Q81 *acts_q8,
                                   const int32_t *ids, const float *weights, const float *shared_out,
                                   const float *sg_out, float *y, int device, cudaStream_t stream,
                                   int T, int split_rank, int include_shared);
    void moe_csr(const int32_t *ids, int32_t *offsets, int32_t *expert_src, int32_t *slot_dest,
                     int T, int device, cudaStream_t stream);
    void moe_expert_gate_up_grouped(int quant, const void *gate_exps, const void *up_exps,
                                        const Q81 *xq, const int32_t *offsets,
                                        const int32_t *expert_src, Q81 *acts_q8, float *gate_tmp,
                                        int device, cudaStream_t stream, int split_rank);
    void moe_act_stats(const Q81 *acts_q8, int slots, int blocks, int32_t *stats, int device,
                           cudaStream_t stream);
    void moe_expert_down_grouped(int quant, const void *down_exps, const Q81 *acts_q8,
                                     const int32_t *offsets, const int32_t *expert_src,
                                     const int32_t *act_stats, float *pair_out, int device,
                                     cudaStream_t stream, int split_rank);
    void moe_pair_reduce(const float *pair_out, const int32_t *slot_dest, const float *weights,
                             const float *shared_out, const float *sg_out, float *y, int N, int T,
                             int include_shared, int device, cudaStream_t stream);
    void moe_slot_reduce(const float *pair_out, const float *weights, const float *shared_out,
                             const float *sg_out, float *y, int N, int T, int include_shared,
                             int device, cudaStream_t stream);

} // namespace lajilao::models::qwen4::kernels
