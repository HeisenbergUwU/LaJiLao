#pragma once

// Per-device scratch buffers shared by the Qwen4 decode/prefill forward stages.
#include "lajilao/models/qwen4/qwen4_internal.hpp"
#include "lajilao/core/device.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace lajilao::models::qwen4
{
    // Dependency: qwen4_internal.hpp (shapes) + core/device.hpp (DeviceBuffer).
    // Workspace of per-device scratch for one decode token.
    struct Workspace
    {
        explicit Workspace(int dev, int context) : device(dev), buffer(dev, 8u << 20)
        {
            const int max_blocks = context / 4 + 2;
            uint8_t *b = static_cast<uint8_t *>(buffer.data());
            size_t off = 0;
            auto alloc = [&](size_t bytes) -> void *
            {
                off = (off + 255u) & ~static_cast<size_t>(255u);
                void *p = b + off;
                off += bytes;
                if (off > (8u << 20))
                    throw std::runtime_error("Qwen4: workspace overflow");
                return p;
            };
            h = static_cast<float *>(alloc(kHcDim * sizeof(float)));
            xn = static_cast<float *>(alloc(kHcDim * sizeof(float)));
            gate = static_cast<float *>(alloc(kHcDim * sizeof(float)));
            x = static_cast<float *>(alloc(kHidden * sizeof(float)));
            y = static_cast<float *>(alloc(kHidden * sizeof(float)));
            xq_xn_q = static_cast<int8_t *>(alloc(kHcDim + (kHcDim / 32) * 2));
            xq_xn_d = reinterpret_cast<uint16_t *>(xq_xn_q + kHcDim);
            xq_x = static_cast<Q81Block *>(alloc((kHidden / 32) * sizeof(Q81Block)));
            xq_x_q = static_cast<int8_t *>(alloc(kHidden + (kHidden / 32) * 2));
            xq_x_d = reinterpret_cast<uint16_t *>(xq_x_q + kHidden);
            lo_raw = static_cast<float *>(alloc(260 * sizeof(float)));
            lo_q = static_cast<int8_t *>(alloc(kHcRank + 16));
            lo_d = reinterpret_cast<uint16_t *>(lo_q + kHcRank);
            qkvz = static_cast<float *>(alloc((kGdnConvDim + kGdnValDim + 64) * sizeof(float)));
            ba = static_cast<float *>(alloc(64 * sizeof(float)));
            conv_out = static_cast<float *>(alloc(kGdnConvDim * sizeof(float)));
            qn = static_cast<float *>(alloc(kGdnKeyDim * sizeof(float)));
            kn = static_cast<float *>(alloc(kGdnKeyDim * sizeof(float)));
            tmp_o = static_cast<float *>(alloc(kGdnValDim * sizeof(float)));
            norm_q = static_cast<int8_t *>(alloc(kGdnValDim + (kGdnValDim / 32) * 2));
            norm_d = reinterpret_cast<uint16_t *>(norm_q + kGdnValDim);
            qfullkv = static_cast<float *>(alloc((8192 + 512 + 512) * sizeof(float)));
            q_out = static_cast<float *>(alloc((kHeads * kHeadDim) * sizeof(float)));
            gate_sig = static_cast<float *>(alloc((kHeads * kHeadDim) * sizeof(float)));
            qsa_act_q = static_cast<int8_t *>(alloc(4096 + 256));
            qsa_act_d = reinterpret_cast<uint16_t *>(qsa_act_q + 4096);
            shared_gu = static_cast<float *>(alloc(1024 * sizeof(float)));
            shared_act_q = static_cast<int8_t *>(alloc(kSharedFfn + 32));
            shared_act_d = reinterpret_cast<uint16_t *>(shared_act_q + kSharedFfn);
            shared_out = static_cast<float *>(alloc(kHidden * sizeof(float)));
            logits = static_cast<float *>(alloc((kExperts + 4) * sizeof(float)));
            head_logits = static_cast<float *>(alloc(kVocab * sizeof(float)));
            ids = static_cast<int32_t *>(alloc(8 * sizeof(int32_t)));
            wts = static_cast<float *>(alloc(8 * sizeof(float)));
            sg = static_cast<float *>(alloc(sizeof(float)));
            act = static_cast<float *>(alloc(kTopK * kExpertFfn * sizeof(float)));
            act_q8 = static_cast<Q81Block *>(alloc(128 * sizeof(Q81Block)));
            ple_emb = static_cast<float *>(alloc(kPleDim * sizeof(float)));
            ple_emb_q = static_cast<int8_t *>(alloc(kPleDim + (kPleDim / 32) * 2));
            ple_emb_d = reinterpret_cast<uint16_t *>(ple_emb_q + kPleDim);
            ple_key = static_cast<float *>(alloc(kHcDim * sizeof(float)));
            ple_val = static_cast<float *>(alloc(kHidden * sizeof(float)));
            ple_s = static_cast<float *>(alloc(kHc * sizeof(float)));
            ple_hist = static_cast<float *>(alloc(kPleHist * kHcDim * sizeof(float)));
            argmax = static_cast<int32_t *>(alloc(sizeof(int32_t)));
            red_a = static_cast<float *>(alloc(kHidden * sizeof(float)));
            red_out = static_cast<float *>(alloc(kHidden * sizeof(float)));
            head_idx = static_cast<int32_t *>(alloc(sizeof(int32_t)));
            head_val = static_cast<float *>(alloc(sizeof(float)));
            meta = static_cast<int32_t *>(alloc(2 * sizeof(int32_t)));
            flags = static_cast<int32_t *>(alloc(96 * sizeof(int32_t)));
            signal_counter = static_cast<int32_t *>(alloc(sizeof(int32_t)));
            router_counter = static_cast<int32_t *>(alloc(sizeof(int32_t)));
            idx_k_raw = static_cast<float *>(alloc(128 * sizeof(float)));
            idx_q_raw = static_cast<float *>(alloc(512 * sizeof(float)));
            idx_q = static_cast<float *>(alloc(512 * sizeof(float)));
            idx_scores = static_cast<float *>(alloc(static_cast<size_t>(max_blocks) * sizeof(float)));
            idx_ids = static_cast<int32_t *>(alloc(kQsaSelectionWidth * sizeof(int32_t)));
            decode_attn_part = static_cast<float *>(alloc((128u * 8u * 258u + 8u * 4u * 258u) * sizeof(float)));
        }

        int device;
        DeviceBuffer buffer;
        float *h = nullptr, *xn = nullptr, *gate = nullptr, *x = nullptr, *y = nullptr;
        int8_t *xq_xn_q = nullptr;
        uint16_t *xq_xn_d = nullptr;
        Q81Block *xq_x = nullptr;
        int8_t *xq_x_q = nullptr;
        uint16_t *xq_x_d = nullptr;
        float *lo_raw = nullptr;
        int8_t *lo_q = nullptr;
        uint16_t *lo_d = nullptr;
        float *qkvz = nullptr, *ba = nullptr, *conv_out = nullptr;
        float *qn = nullptr, *kn = nullptr, *tmp_o = nullptr;
        int8_t *norm_q = nullptr;
        uint16_t *norm_d = nullptr;
        float *qfullkv = nullptr, *q_out = nullptr, *gate_sig = nullptr;
        int8_t *qsa_act_q = nullptr;
        uint16_t *qsa_act_d = nullptr;
        float *shared_gu = nullptr;
        int8_t *shared_act_q = nullptr;
        uint16_t *shared_act_d = nullptr;
        float *shared_out = nullptr, *logits = nullptr, *head_logits = nullptr;
        int32_t *ids = nullptr;
        float *wts = nullptr, *sg = nullptr;
        float *act = nullptr;
        Q81Block *act_q8 = nullptr;
        int8_t *ple_emb_q = nullptr;
        uint16_t *ple_emb_d = nullptr;
        float *ple_emb = nullptr, *ple_key = nullptr, *ple_val = nullptr, *ple_s = nullptr,
              *ple_hist = nullptr;
        int32_t *argmax = nullptr;
        float *red_a = nullptr, *red_out = nullptr;
        int32_t *head_idx = nullptr;
        float *head_val = nullptr;
        int32_t *meta = nullptr; // [0]=pos, [1]=epoch
        int32_t *flags = nullptr; // [96] per-allreduce epoch signals
        int32_t *signal_counter = nullptr; // grid-completion counter for fused signals
        int32_t *router_counter = nullptr;
        float *idx_k_raw = nullptr, *idx_q_raw = nullptr, *idx_q = nullptr, *idx_scores = nullptr;
        int32_t *idx_ids = nullptr;
        float *decode_attn_part = nullptr;
    };

    struct BatchWorkspace
    {
        explicit BatchWorkspace(int dev, int context) : device(dev)
        {
            constexpr int PB = kernels::kPrefillChunk;
            max_blocks = context / 4 + 2;
            capacity =
                static_cast<size_t>(PB) *
                    (389120u + static_cast<size_t>(max_blocks) * sizeof(float)) +
                static_cast<size_t>(4) * PB * kHidden * sizeof(float) +
                (20u << 20);
            buffer = DeviceBuffer(dev, capacity);
            uint8_t *base = static_cast<uint8_t *>(buffer.data());
            size_t off = 0;
            auto alloc = [&](size_t bytes) -> void *
            {
                off = (off + 255u) & ~static_cast<size_t>(255u);
                void *p = base + off;
                off += bytes;
                if (off > capacity)
                    throw std::runtime_error("Qwen4: batch workspace overflow");
                return p;
            };
            h = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHcDim * sizeof(float)));
            xn = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHcDim * sizeof(float)));
            x = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHidden * sizeof(float)));
            red_a = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHidden * sizeof(float)));
            red_b = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHidden * sizeof(float)));
            xq_xn_q = static_cast<int8_t *>(
                alloc(static_cast<size_t>(PB) * kHcDim * sizeof(int8_t)));
            xq_xn_d = static_cast<uint16_t *>(
                alloc(static_cast<size_t>(PB) * (kHcDim / 32) * sizeof(uint16_t)));
            xq_x_q = static_cast<int8_t *>(
                alloc(static_cast<size_t>(PB) * kHidden * sizeof(int8_t)));
            xq_x_d = static_cast<uint16_t *>(
                alloc(static_cast<size_t>(PB) * (kHidden / 32) * sizeof(uint16_t)));
            xq_x = static_cast<Q81Block *>(
                alloc(static_cast<size_t>(PB) * (kHidden / 32) * sizeof(Q81Block)));
            lo_raw = static_cast<float *>(alloc(static_cast<size_t>(PB) * 260 * sizeof(float)));
            qkvz = static_cast<float *>(alloc(static_cast<size_t>(PB) * 6208 * sizeof(float)));
            qfullkv = static_cast<float *>(alloc(static_cast<size_t>(PB) * 4608 * sizeof(float)));
            q_out = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHidden * sizeof(float)));
            gate_sig = static_cast<float *>(
                alloc(static_cast<size_t>(PB) * kHidden * sizeof(float)));
            qsa_act_q = static_cast<int8_t *>(
                alloc(static_cast<size_t>(PB) * kHidden * sizeof(int8_t)));
            qsa_act_d = static_cast<uint16_t *>(
                alloc(static_cast<size_t>(PB) * (kHidden / 32) * sizeof(uint16_t)));
            shared_gu = static_cast<float *>(
                alloc(static_cast<size_t>(PB) * 1024 * sizeof(float)));
            shared_act_q = static_cast<int8_t *>(
                alloc(static_cast<size_t>(PB) * kSharedFfn * sizeof(int8_t)));
            shared_act_d = static_cast<uint16_t *>(
                alloc(static_cast<size_t>(PB) * (kSharedFfn / 32) * sizeof(uint16_t)));
            shared_out = static_cast<float *>(
                alloc(static_cast<size_t>(PB) * kHidden * sizeof(float)));
            logits = static_cast<float *>(
                alloc(static_cast<size_t>(PB) * (kExperts + 4) * sizeof(float)));
            ids = static_cast<int32_t *>(alloc(static_cast<size_t>(PB) * kTopK * sizeof(int32_t)));
            wts = static_cast<float *>(alloc(static_cast<size_t>(PB) * kTopK * sizeof(float)));
            sg = static_cast<float *>(alloc(static_cast<size_t>(PB) * sizeof(float)));
            ple_emb = static_cast<float *>(
                alloc(static_cast<size_t>(PB) * kPleDim * sizeof(float)));
            norm_q = static_cast<int8_t *>(
                alloc(static_cast<size_t>(PB) * kGdnValDim * sizeof(int8_t)));
            norm_d = static_cast<uint16_t *>(
                alloc(static_cast<size_t>(PB) * (kGdnValDim / 32) * sizeof(uint16_t)));
            moe_act_q8 = static_cast<Q81Block *>(
                alloc(static_cast<size_t>(PB) * kTopK * (kExpertFfn / 2 / 32) *
                      sizeof(Q81Block)));
            expert_offsets = static_cast<int32_t *>(alloc(257 * sizeof(int32_t)));
            expert_src = static_cast<int32_t *>(alloc(static_cast<size_t>(PB) * kTopK *
                                                      sizeof(int32_t)));
            slot_dest = static_cast<int32_t *>(alloc(static_cast<size_t>(PB) * kTopK *
                                                     sizeof(int32_t)));
            pair_out = static_cast<float *>(alloc(static_cast<size_t>(PB) * kTopK * kHidden *
                                                  sizeof(float)));
            conv_out = static_cast<float *>(alloc(static_cast<size_t>(PB) * 4096 *
                                                  sizeof(float)));
            qn = static_cast<float *>(alloc(static_cast<size_t>(PB) * 1024 * sizeof(float)));
            kn = static_cast<float *>(alloc(static_cast<size_t>(PB) * 1024 * sizeof(float)));
            tmp_o = static_cast<float *>(alloc(static_cast<size_t>(PB) * 2048 * sizeof(float)));
            idx_k_raw = static_cast<float *>(alloc(static_cast<size_t>(PB) * 128 * sizeof(float)));
            idx_q_raw = static_cast<float *>(alloc(static_cast<size_t>(PB) * 512 * sizeof(float)));
            idx_q = static_cast<float *>(alloc(static_cast<size_t>(PB) * 512 * sizeof(float)));
            idx_scores = static_cast<float *>(alloc(static_cast<size_t>(PB) * max_blocks *
                                                    sizeof(float)));
            idx_ids = static_cast<int32_t *>(alloc(static_cast<size_t>(PB) * kQsaSelectionWidth *
                                                   sizeof(int32_t)));
            ple_key_buf = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHcDim *
                                                     sizeof(float)));
            ple_val_buf = static_cast<float *>(alloc(static_cast<size_t>(PB) * kPleDim *
                                                     sizeof(float)));
            ple_s_buf = static_cast<float *>(alloc(static_cast<size_t>(PB) * 4 *
                                                   sizeof(float)));
            ple_buf = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHcDim *
                                                 sizeof(float)));
            hc_act_q = static_cast<int8_t *>(alloc(static_cast<size_t>(PB) * kHcRank));
            hc_act_d = static_cast<uint16_t *>(alloc(static_cast<size_t>(PB) * (kHcRank / 32) *
                                                     sizeof(uint16_t)));
            act_stats = static_cast<int32_t *>(
                alloc(static_cast<size_t>(PB) * kTopK * (kExpertFfn / 2 / 32) * 3 *
                      sizeof(int32_t)));
            gate_tmp = static_cast<float *>(
                alloc(static_cast<size_t>(PB) * kTopK * (kExpertFfn / 2) * sizeof(float)));
            hc_inv = static_cast<float *>(alloc(static_cast<size_t>(PB) * kHc * sizeof(float)));
            verify_attn_part = static_cast<float *>(alloc(
                static_cast<size_t>(16) * 64u * 8u * 258u * sizeof(float)));
            for (int slot = 0; slot < 2; ++slot)
            {
                input_h[slot] = static_cast<float *>(
                    alloc(static_cast<size_t>(PB) * kHidden * sizeof(float)));
                input_ple[slot] = static_cast<float *>(
                    alloc(static_cast<size_t>(PB) * kPleDim * sizeof(float)));
            }
        }
        int device;
        int max_blocks = 0;
        size_t capacity = 0;
        DeviceBuffer buffer;
        float *h = nullptr, *xn = nullptr, *x = nullptr, *red_a = nullptr, *red_b = nullptr;
        int8_t *xq_xn_q = nullptr;
        uint16_t *xq_xn_d = nullptr;
        int8_t *xq_x_q = nullptr;
        uint16_t *xq_x_d = nullptr;
        Q81Block *xq_x = nullptr;
        float *lo_raw = nullptr;
        float *qkvz = nullptr, *qfullkv = nullptr;
        float *q_out = nullptr, *gate_sig = nullptr;
        int8_t *qsa_act_q = nullptr;
        uint16_t *qsa_act_d = nullptr;
        float *shared_gu = nullptr;
        int8_t *shared_act_q = nullptr;
        uint16_t *shared_act_d = nullptr;
        float *shared_out = nullptr;
        float *logits = nullptr;
        int32_t *ids = nullptr;
        float *wts = nullptr, *sg = nullptr;
        float *ple_emb = nullptr;
        int8_t *norm_q = nullptr;
        uint16_t *norm_d = nullptr;
        Q81Block *moe_act_q8 = nullptr;
        int32_t *expert_offsets = nullptr, *expert_src = nullptr, *slot_dest = nullptr;
        float *pair_out = nullptr;
        float *conv_out = nullptr, *qn = nullptr, *kn = nullptr, *tmp_o = nullptr;
        float *idx_k_raw = nullptr, *idx_q_raw = nullptr, *idx_q = nullptr, *idx_scores = nullptr;
        int32_t *idx_ids = nullptr;
        float *ple_key_buf = nullptr, *ple_val_buf = nullptr, *ple_s_buf = nullptr,
              *ple_buf = nullptr;
        int8_t *hc_act_q = nullptr;
        uint16_t *hc_act_d = nullptr;
        int32_t *act_stats = nullptr;
        float *gate_tmp = nullptr;
        float *hc_inv = nullptr;
        float *verify_attn_part = nullptr;
        float *input_h[2] = {nullptr, nullptr};
        float *input_ple[2] = {nullptr, nullptr};
        float *ple_emb_cur = nullptr;
    };

    struct LayerState
    {
        LayerState(int dev, bool full_attn, int context, int conv_channels = kGdnConvDim,
                   int v_heads = kGdnVHeads, int kv_heads = kKvHeads)
            : device(dev)
        {
            if (!full_attn)
            {
                gdn_hist = std::make_unique<DeviceBuffer>(
                    dev, static_cast<size_t>(3) * conv_channels * sizeof(float));
                gdn_state = std::make_unique<DeviceBuffer>(
                    dev, static_cast<size_t>(v_heads) * 128u * 128u * sizeof(float));
            }
            else
            {
                const size_t bytes =
                    static_cast<size_t>(kv_heads) * context * kHeadDim * sizeof(uint16_t);
                qsa_k = std::make_unique<DeviceBuffer>(dev, bytes);
                qsa_v = std::make_unique<DeviceBuffer>(dev, bytes);
                const size_t idx_rows = static_cast<size_t>(context / 4 + 2);
                idx_tail = std::make_unique<DeviceBuffer>(dev, 3u * 128u * sizeof(float));
                idx_dead = std::make_unique<DeviceBuffer>(dev, 128u * sizeof(float));
                idx_pooled =
                    std::make_unique<DeviceBuffer>(dev, idx_rows * 128u * sizeof(float));
            }
        }
        int device = 0;
        std::unique_ptr<DeviceBuffer> gdn_hist, gdn_state;
        std::unique_ptr<DeviceBuffer> qsa_k, qsa_v;
        std::unique_ptr<DeviceBuffer> idx_tail, idx_dead, idx_pooled;
    };
} // namespace lajilao::models::qwen4
