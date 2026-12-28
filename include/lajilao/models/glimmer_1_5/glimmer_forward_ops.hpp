#pragma once

// Glimmer 1.5 forward stages, ordered like a PyTorch forward:
//   norm -> attention q/k/v -> attention output -> residual+pre-norm ->
//   FFN gate/up -> SwiGLU -> FFN down -> residual+post-norm.
// Dependencies: glimmer_workspace.hpp (DeviceContext/LayerWeights),
// glimmer_internal.hpp (kernel launch APIs). No hidden state: all buffers and
// per-layer weights are passed explicitly.

#include "lajilao/models/glimmer_1_5/glimmer.hpp"
#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"
#include "lajilao/models/glimmer_1_5/glimmer_workspace.hpp"

namespace lajilao::models::glimmer_1_5::forward_ops
{
    void project_q8(DeviceContext &c, const GpuMatrix &w, const void *x_q8, float *y);
    void project_q8_multi(DeviceContext &c, const void *x_q8, const GpuMatrix *const *w,
                          float *const *y, int nseg);
    void project_q8_batch(DeviceContext &c, const GpuMatrix &w, const void *x_q8, float *y, int T);
    void project_q8_batch_multi(DeviceContext &c, int T, const void *x_q8,
                                const GpuMatrix *const *w, float *const *y, int nseg);

    // decode (one token)
    void decode_attention_qkv(DeviceContext &c, LayerWeights &lw,
                              const GlimmerConfig &cfg, int pos, bool dyn, bool sliding,
                              int ring_cap, bool kv_int8, int n_head, int n_kv);
    void decode_attention_out(DeviceContext &c, LayerWeights &lw, int q_dim_local,
                              float *dest);
    void decode_ffn(DeviceContext &c, LayerWeights &lw, const GlimmerConfig &cfg,
                    int ff_local, float *dest);

    // batched prefill
    void batch_attention_qkv(DeviceContext &c, LayerWeights &lw, const GlimmerConfig &cfg,
                             int pos0, int T, bool sliding, int ring_cap, bool kv_int8,
                             int n_head, int n_kv, bool reuse_packed);
    void batch_attention_out(DeviceContext &c, LayerWeights &lw, int T, int q_dim_local,
                             bool reuse_packed, float *dest);
    void batch_ffn(DeviceContext &c, LayerWeights &lw, const GlimmerConfig &cfg, int T,
                   int ff_local, bool reuse_packed, float *dest);
} // namespace lajilao::models::glimmer_1_5::forward_ops
