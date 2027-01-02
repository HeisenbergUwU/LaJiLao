// Qwen4 shared shapes, weight layouts, and domain-split kernel declarations.
// Dependency graph:
//   qwen4_internal.hpp -> include/lajilao/kernels/qwen4/qwen4_*.hpp (launch declarations)
//   qwen4_internal.hpp <- qwen4_workspace.hpp / qwen4_model.cpp / qwen4_mtp.cpp
// Kernel implementations live in the matching .cu files; no logic here.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>

namespace lajilao::models::qwen4
{

    // Qwen4-35B-A3B (qwen4exp, q4_lite geometry) fixed shape constants.
    constexpr int kLayers = 40;
    constexpr int kHidden = 2048;
    constexpr int kVocab = 248320;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 256;
    constexpr int kRopeDim = 64;

    constexpr int kHc = 4;
    constexpr int kHcDim = kHc * kHidden; // 8192
    constexpr int kHcRank = 256;

    constexpr int kGdnKHeads = 16;
    constexpr int kGdnVHeads = 32;
    constexpr int kGdnHeadDim = 128;
    constexpr int kGdnKeyDim = kGdnKHeads * kGdnHeadDim; // 2048
    constexpr int kGdnValDim = kGdnVHeads * kGdnHeadDim; // 4096
    constexpr int kGdnConvDim = 2 * kGdnKeyDim + kGdnValDim; // 8192
    constexpr int kGdnConvK = 4;

    constexpr int kExperts = 256;
    constexpr int kTopK = 8;
    constexpr int kExpertFfn = 512;
    constexpr int kSharedFfn = 512;

    constexpr int kPleLayer = 1;
    constexpr int kPleHeads = 16;
    constexpr int kPleHeadDim = 128;
    constexpr int kPleDim = kPleHeads * kPleHeadDim; // 2048
    constexpr int kPleNgram = 3;
    constexpr int kPleHeadsPerNgram = 8;
    constexpr int kPleConvK = 4;
    constexpr int kPleHist = (kPleConvK - 1) * kPleNgram; // 9
    constexpr int kPleEos = 248044;

    constexpr int kQsaCompress = 4;
    constexpr int kQsaTopK = 2048;
    constexpr int kQsaSelectionWidth = kQsaTopK + kQsaCompress - 1; // 2051
    constexpr int kIndexerHeads = 4;
    constexpr int kIndexerDim = 128;

    constexpr float kEps = 1e-6f;
    constexpr float kRopeTheta = 1.0e7f;

    // 36-byte ggml-style Q8_1 block: fp16 d, fp16 s, int8 qs[32].
    struct alignas(4) Q81Block
    {
        uint16_t d;
        uint16_t s;
        int8_t qs[32];
    };
    static_assert(sizeof(Q81Block) == 36, "Q8_1 block must be 36 bytes");

    // Packed Q8_0 matrix: int8 quants [N][K] followed by fp16 scales [N][K/32].
    struct Q8Packed
    {
        int8_t *q = nullptr;
        uint16_t *d = nullptr;
        uint8_t *tc = nullptr; // TC prefill layout: [rowtile16][K/32][544B]
        uint8_t *q4 = nullptr; // optional Q4_K decode layout: [N][K/256][144B]
        int K = 0;
        int N = 0;
    };

    // Per-layer weight pointers; every pointer is device memory on the layer's
    // owning GPU, inside one slab allocation.
    struct LayerWeights
    {
        // Packed Q8_0 groups (contiguous merged projections use one group).
        Q8Packed hc_attn_down_ni; // down [256] + inject [4], K=8192, N=260
        Q8Packed hc_attn_up_p;    // K=256, N=8192
        Q8Packed hc_ffn_down_ni;
        Q8Packed hc_ffn_up_p;
        Q8Packed gdn_qkv_gate; // qkv [8192] + gate [4096], K=2048, N=12288
        Q8Packed gdn_qkv_tp;   // TP local q+k+vhalf N=6144, K=2048
        Q8Packed gdn_gate_tp;  // TP local gate half N=2048, K=2048
        Q8Packed gdn_ba;       // beta [32] + alpha [32], K=2048, N=64
        Q8Packed gdn_out;      // layer split K=4096,N=2048; TP local K=2048,N=2048
        Q8Packed shared_gu;    // gate [512] + up [512], K=2048, N=1024
        Q8Packed shared_down;  // K=512, N=2048
        Q8Packed qsa_qkv;      // layer split N=9216 or TP local N=4608
        Q8Packed qsa_out;      // layer split K=4096 or TP local K=2048
        Q8Packed router_q8;    // TP prefill: F32 router quantized to packed Q8_0
        int moe_split_rank = -1; // TP: intra-expert split rank (0 or 1); -1 = full experts

        int device = 0;
        bool is_full_attention = false;

        // hyper-connection (two sides: attn and ffn)
        const float *hc_attn_norm = nullptr;
        const float *hc_attn_down = nullptr; // Q8_0 [8192,256]
        const float *hc_attn_inject = nullptr; // Q8_0 [8192,4] immediately after down
        const float *hc_attn_up = nullptr;   // Q8_0 [256,8192]
        const float *hc_ffn_norm = nullptr;
        const float *hc_ffn_down = nullptr;
        const float *hc_ffn_inject = nullptr;
        const float *hc_ffn_up = nullptr;

        // GDN
        const float *attn_qkv = nullptr;  // Q8_0 [2048,8192]
        const float *attn_gate = nullptr; // Q8_0 [2048,4096] immediately after qkv
        const float *ssm_beta = nullptr;  // Q8_0 [2048,32]
        const float *ssm_alpha = nullptr; // Q8_0 [2048,32] immediately after beta
        const float *ssm_out = nullptr;   // Q8_0 [4096,2048]
        const float *ssm_conv1d = nullptr; // F32 [4,8192]
        const float *ssm_a = nullptr;      // F32 [32]
        const float *ssm_dt = nullptr;     // F32 [32]
        const float *ssm_norm = nullptr;   // F32 [128]

        // QSA
        const float *attn_q = nullptr;      // Q8_0 [2048,8192]
        const float *attn_k = nullptr;      // Q8_0 [2048,512] immediately after q
        const float *attn_v = nullptr;      // Q8_0 [2048,512] immediately after k
        const float *attn_output = nullptr; // Q8_0 [4096,2048]
        const float *attn_q_norm = nullptr; // F32 [256]
        const float *attn_k_norm = nullptr; // F32 [256]
        const uint16_t *indexer_q_proj = nullptr; // BF16 [2048,512]
        const uint16_t *indexer_k_proj = nullptr; // BF16 [2048,128]
        Q8Packed indexer_q_p; // prefill Q8_0 + TC copy of indexer_q_proj
        Q8Packed indexer_k_p; // prefill Q8_0 + TC copy of indexer_k_proj
        const float *indexer_q_norm = nullptr;    // F32 [128]
        const float *indexer_k_norm = nullptr;    // F32 [128]

        // MoE
        const float *ffn_gate_inp = nullptr;        // F32 [2048,256]
        const float *ffn_gate_inp_shexp = nullptr;  // F32 [2048]
        const float *ffn_gate_shexp = nullptr;      // Q8_0 [2048,512]
        const float *ffn_up_shexp = nullptr;        // Q8_0 [2048,512] immediately after gate
        const float *ffn_down_shexp = nullptr;      // Q8_0 [512,2048]
        const void *ffn_gate_exps = nullptr;
        const void *ffn_up_exps = nullptr;
        const void *ffn_down_exps = nullptr;
        int gate_up_quant = 12; // Q4_K or Q5_K
        int down_quant = 13;    // Q5_K or Q6_K

        // PLE (layer 1 only)
        const uint16_t *ple_key = nullptr;   // BF16 [2048,8192]
        const uint16_t *ple_value = nullptr; // BF16 [2048,2048]
        Q8Packed ple_key_q;                  // decode Q4_K copy [8192,2048]
        Q8Packed ple_value_q;                // decode Q4_K copy [2048,2048]
        const float *ple_norm_key = nullptr;   // F32 [8192]
        const float *ple_norm_query = nullptr; // F32 [8192]
        const float *ple_norm_conv = nullptr;  // F32 [8192]
        const uint16_t *ple_conv1d = nullptr;  // F16 [4,8192]
    };

} // namespace lajilao::models::qwen4

namespace lajilao::models::qwen4::kernels
{
    // Batched prefill chunk size shared by TP batch kernels.
    constexpr int kPrefillChunk = 2048;
} // namespace lajilao::models::qwen4::kernels

// Domain-split kernel launch declarations (implementations in src/kernels/qwen4/*.cu).
#include "lajilao/kernels/qwen4/qwen4_quant.hpp"
#include "lajilao/kernels/qwen4/qwen4_norm.hpp"
#include "lajilao/kernels/qwen4/qwen4_hc.hpp"
#include "lajilao/kernels/qwen4/qwen4_linear.hpp"
#include "lajilao/kernels/qwen4/qwen4_moe.hpp"
#include "lajilao/kernels/qwen4/qwen4_gdn.hpp"
#include "lajilao/kernels/qwen4/qwen4_qsa.hpp"
#include "lajilao/kernels/qwen4/qwen4_ple.hpp"
#include "lajilao/kernels/qwen4/qwen4_misc.hpp"
#include "lajilao/kernels/qwen4/qwen4_mtp_kernels.hpp"
