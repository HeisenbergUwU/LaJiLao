#pragma once

// Plain-function Qwen4 forward stages, ordered like a PyTorch forward:
//   ple -> hc_read -> gdn/qsa mixer -> hc update -> moe/ffn -> hc update -> head
// Dependencies: qwen4_internal.hpp (weights/shapes), qwen4_workspace.hpp
// (Workspace/BatchWorkspace/LayerState), and qwen4_*.hpp kernel declarations.
// No hidden state and no extra wrapper layers: callers pass every buffer.

#include "lajilao/models/qwen4/qwen4_internal.hpp"
#include "lajilao/models/qwen4/qwen4_workspace.hpp"

#include <cuda_runtime_api.h>

namespace lajilao::models::qwen4::forward_ops
{
    // ---- decode (one token) ----
    void launch_ple_decode(const LayerWeights &lw, Workspace &w, int pos, bool dyn_pos,
                           int dev, cudaStream_t s);
    void launch_hc_read_decode(const LayerWeights &lw, Workspace &w, bool attn, int dev,
                               cudaStream_t s);
    void launch_gdn_mixer_decode_pp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int dev, cudaStream_t s);
    void launch_gdn_mixer_decode_tp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int rank, int dev, cudaStream_t s);
    void launch_qsa_mixer_decode_pp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int pos, int context, int dev, cudaStream_t s);
    void launch_qsa_mixer_decode_tp(const LayerWeights &lw, Workspace &w, LayerState &st,
                                    int pos, int context, int dev, cudaStream_t s);
    void launch_router_decode(const LayerWeights &lw, Workspace &w, int dev, cudaStream_t s);
    void launch_shared_ffn_decode(const LayerWeights &lw, Workspace &w, int dev,
                                  cudaStream_t s);
    void launch_moe_experts_decode(const LayerWeights &lw, Workspace &w, int split_rank,
                                   float *out, int include_shared, int dev, cudaStream_t s);

    // ---- batched prefill (TP path) ----
    void launch_ple_batch(const LayerWeights &lw, BatchWorkspace &b, Workspace &w,
                          int base_pos, int T, int dev, cudaStream_t s);
    void launch_hc_read_attn_batch(const LayerWeights &lw, BatchWorkspace &b, bool after_ple,
                                   int T, int dev, cudaStream_t s);
    void launch_hc_read_ffn_batch(const LayerWeights &lw, BatchWorkspace &b, int T, int dev,
                                  cudaStream_t s);
    void launch_gdn_mixer_batch_tp(const LayerWeights &lw, BatchWorkspace &b, LayerState &st,
                                   int rank, int T, int dev, cudaStream_t s);
    void launch_qsa_mixer_batch_tp(const LayerWeights &lw, BatchWorkspace &b, LayerState &st,
                                   int base_pos, int context, int T, int dev, cudaStream_t s);
    void launch_moe_batch_tp(const LayerWeights &lw, BatchWorkspace &b, int rank, int T, int dev,
                             cudaStream_t s);
} // namespace lajilao::models::qwen4::forward_ops
