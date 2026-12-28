#pragma once

// Glimmer 1.5 per-device buffers and layer weight views.
// Dependency: glimmer_internal.hpp (kernel APIs) + core/device.hpp (RAII CUDA).
#include "lajilao/models/glimmer_1_5/glimmer_internal.hpp"
#include "lajilao/core/device.hpp"

#include <cublas_v2.h>
#include <optional>

namespace lajilao::models::glimmer_1_5
{
    // Dependency: glimmer_model.cpp allocates these; glimmer_forward_ops.cpp consumes them.
    struct GpuMatrix
    {
        DeviceBuffer buf;
        uint32_t qtype = 0;
        int k = 0;
        int n = 0;
        int device = 0;
    };

    struct GpuVec
    {
        DeviceBuffer buf;
        int len = 0;
        int device = 0;
    };

    struct LayerWeights
    {
        int device = 0;
        GpuMatrix wq, wk, wv, wgate, wo;
        GpuMatrix wffn_gate, wffn_up, wffn_down;
        GpuVec attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
        GpuVec q_norm, k_norm;
        DeviceBuffer cache_k, cache_v;
        DeviceBuffer cache_k_scale, cache_v_scale;
        int cache_cap = 0; // positions allocated for this layer (ring cap for SWA)
    };

    // Per-context buffers for the batch (T > 1) path. Kept separate from the
    // single-token buffers so the decode path is unchanged.
    struct BatchContext
    {
        DeviceBuffer res, x_norm, branch;
        DeviceBuffer q, k, v, gate, attn_out;
        DeviceBuffer ffn_gate, ffn_up;
        DeviceBuffer q8_buf;
        DeviceBuffer q8_packed;
        DeviceBuffer logits;
        DeviceBuffer argmax;
        DeviceBuffer attn_split;
    };

    struct DeviceContext
    {
        int device = -1;
        int index = 0;
        std::unique_ptr<Stream> stream;
        std::unique_ptr<Event> boundary_event;
        std::unique_ptr<Event> xfer_event;
        cublasHandle_t cublas = nullptr;
        DeviceBuffer res, x_norm, branch;
        DeviceBuffer q, k, v, gate, attn_out;
        DeviceBuffer ffn_gate, ffn_up;
        DeviceBuffer q8_buf;
        DeviceBuffer logits;
        DeviceBuffer argmax;
        DeviceBuffer pos_dev;
        DeviceBuffer token_dev;
        DeviceBuffer out_val;
        DeviceBuffer out_idx;
        DeviceBuffer out_peer_val;
        DeviceBuffer out_peer_idx;
        GraphExec graph;
        BatchContext batch;
        std::optional<DeviceBuffer> tap_local;
        int tap_local_count = 0;
    };
} // namespace lajilao::models::glimmer_1_5
