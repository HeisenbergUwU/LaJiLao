// Cascade-3 (nemotron_h_moe) model loader + sm_75 forward pass.
// Equations follow NVIDIA NemotronH (HF transformers):
//   - RMSNorm weights are standard (scale only); residual add after each mixer
//   - Mamba2: in_proj split [z(4096), xBC(6144), dt(64)], conv+SiLU on xBC,
//     dt=softplus(raw+bias), state layout [head][state][dim], y = S@C + D*x,
//     grouped RMSNorm(y * SiLU(z)) with weight [8 groups][512]
//   - Attention: NoPE causal GQA 32 Q heads / 2 KV heads, head_dim 128
//   - MoE: sigmoid router + correction bias, top-6, norm_topk_prob, scale 2.5,
//     relu^2 routed experts (128) + relu^2 shared expert (3712)
#include "lajilao/models/cascade3/cascade3.hpp"

#include "lajilao/kernels/cascade3/cascade3_kernels.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"
#include "cascade3_host_dequant.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace lajilao::models::cascade3
{
    namespace
    {
        namespace qk = ::lajilao::models::cascade3::kernels;
        using Q81 = ::lajilao::models::cascade3::Q81;

        [[noreturn]] void fail(const std::string &msg)
        {
            throw std::runtime_error("Cascade-3: " + msg);
        }

        const gguf::Tensor *need_tensor(const gguf::ModelIndex &idx, const std::string &name,
                                        int type, std::initializer_list<int> dims)
        {
            const gguf::Tensor *t = idx.tensor(name);
            if (!t)
                fail("missing tensor '" + name + "'");
            if (type >= 0 && static_cast<int>(t->type) != type)
                fail("tensor '" + name + "' has type " +
                     std::string(gguf::quant_name(t->type)) + ", expected " +
                     std::string(gguf::quant_name(static_cast<uint32_t>(type))));
            std::vector<uint64_t> logical = t->dims;
            while (logical.size() > dims.size() && logical.back() == 1)
                logical.pop_back();
            if (logical.size() != dims.size())
                fail("tensor '" + name + "' has wrong rank");
            int i = 0;
            for (int d : dims)
            {
                if (static_cast<int>(logical[static_cast<size_t>(i)]) != d)
                    fail("tensor '" + name + "' dimension " + std::to_string(i) + " is " +
                         std::to_string(logical[static_cast<size_t>(i)]) + ", expected " +
                         std::to_string(d));
                ++i;
            }
            return t;
        }

        int tensor_quant(const gguf::ModelIndex &idx, const std::string &name)
        {
            const gguf::Tensor *t = idx.tensor(name);
            if (!t)
                fail("missing tensor '" + name + "'");
            return static_cast<int>(t->type);
        }

        void need_matrix_quant(const gguf::ModelIndex &idx, const std::string &name,
                               std::initializer_list<int> dims)
        {
            const gguf::Tensor *t = need_tensor(idx, name, -1, dims);
            const int q = static_cast<int>(t->type);
            const int K = static_cast<int>(t->dims[0]);
            if (q == kGGUFQ5_0 || q == kGGUFQ8_0)
            {
                if (K % 32 != 0)
                    fail("tensor '" + name + "' K is not a multiple of 32");
                return;
            }
            if (q == kGGUFQ4_K || q == kGGUFQ5_K || q == kGGUFQ6_K)
            {
                if (K % 256 != 0)
                    fail("tensor '" + name + "' K is not a multiple of 256 for k-quant");
                return;
            }
            fail("tensor '" + name + "' has unsupported matrix quant type " +
                 std::string(gguf::quant_name(t->type)));
        }

        struct Slab
        {
            std::unique_ptr<DeviceBuffer> buffer;
            std::unordered_map<std::string, void *> ptrs;

            void *get(const std::string &name) const
            {
                const auto it = ptrs.find(name);
                if (it == ptrs.end())
                    fail("tensor '" + name + "' not in slab");
                return it->second;
            }
            template <typename T>
            T *get_as(const std::string &name) const
            {
                return static_cast<T *>(get(name));
            }
        };

        Slab load_slab(const gguf::ModelIndex &idx, const uint8_t *base, int device,
                       const std::vector<std::string> &names)
        {
            Slab slab;
            std::vector<const gguf::Tensor *> tensors;
            std::vector<size_t> offsets;
            size_t cur = 0;
            for (const std::string &name : names)
            {
                const gguf::Tensor *t = idx.tensor(name);
                if (!t)
                    fail("missing tensor '" + name + "'");
                cur = (cur + 255u) & ~static_cast<size_t>(255u);
                offsets.push_back(cur);
                tensors.push_back(t);
                cur += static_cast<size_t>(t->num_bytes);
            }
            cur = (cur + 255u) & ~static_cast<size_t>(255u);
            slab.buffer = std::make_unique<DeviceBuffer>(device, cur);
            Device(device).set_current();
            for (size_t i = 0; i < names.size(); ++i)
            {
                uint8_t *dst = static_cast<uint8_t *>(slab.buffer->data()) + offsets[i];
                const uint8_t *src = base + idx.payload_offset + tensors[i]->offset;
                LAJILAO_CUDA_CHECK(cudaMemcpy(dst, src,
                                              static_cast<size_t>(tensors[i]->num_bytes),
                                              cudaMemcpyHostToDevice));
                slab.ptrs[names[i]] = dst;
            }
            return slab;
        }

        enum class LayerKind
        {
            Mamba,
            Moe,
            Attn
        };

        struct LayerWeights
        {
            LayerKind kind = LayerKind::Mamba;
            int device = 0;
            Slab slab;

            const float *attn_norm = nullptr;

            // Mamba2
            kernels::MatrixView ssm_in;
            const float *ssm_conv_w = nullptr;
            const float *ssm_conv_b = nullptr;
            const float *ssm_dt_bias = nullptr;
            const float *ssm_a = nullptr;
            const float *ssm_d = nullptr;
            const float *ssm_norm = nullptr;
            kernels::MatrixView ssm_out;

            // Attention
            kernels::MatrixView attn_q;
            kernels::MatrixView attn_k;
            kernels::MatrixView attn_v;
            kernels::MatrixView attn_output;

            // MoE
            const float *ffn_gate_inp = nullptr;
            const float *exp_probs_b = nullptr;
            kernels::MatrixView ffn_up_exps;
            kernels::MatrixView ffn_down_exps;
            kernels::MatrixView ffn_up_shexp;
            kernels::MatrixView ffn_down_shexp;
        };

        struct LayerState
        {
            int device = 0;
            DeviceBuffer mamba_state; // [64][128][64] float
            DeviceBuffer conv_hist;   // [3][6144] float
            DeviceBuffer k_cache;     // [context][2][128] float
            DeviceBuffer v_cache;     // [context][2][128] float
        };

        struct DeviceWorkspace
        {
            int device = 0;
            Stream stream;
            Stream aux_stream;
            DeviceBuffer h;
            DeviceBuffer xnorm;
            DeviceBuffer xq; // 84 Q81
            DeviceBuffer proj;       // 10304 floats (Mamba in_proj)
            DeviceBuffer proj_out;   // 2688 floats
            DeviceBuffer conv_out;   // 6144 floats
            DeviceBuffer yraw;       // 4096 floats
            DeviceBuffer mixer;      // 4096 floats
            DeviceBuffer qbuf;       // 4096 floats
            DeviceBuffer kraw;       // 256 floats
            DeviceBuffer vraw;       // 256 floats
            DeviceBuffer attn_out;   // 4096 floats
            DeviceBuffer q8_4096;    // 128 Q81
            DeviceBuffer router_logits; // 128 floats
            DeviceBuffer ids;        // 6 int32
            DeviceBuffer wts;        // 6 floats
            DeviceBuffer shared_up;  // 3712 floats
            DeviceBuffer shared_out; // 2688 floats
            DeviceBuffer q8_shared;  // 116 Q81
            DeviceBuffer expert_up;  // 6*1856 floats
            DeviceBuffer q8_expert;  // 6*58 Q81
            DeviceBuffer moe_out;    // 2688 floats
            DeviceBuffer logits;     // 131072 floats (65536 in TP mode)
            DeviceBuffer argmax_idx; // 1 int32
            DeviceBuffer argmax_val; // 1 float
            DeviceBuffer pos_dev;    // 1 int32 (decode position for graph replay)
            DeviceBuffer epoch_dev;  // 1 int32 (TP graph epoch)
            DeviceBuffer attn_partial; // split-key decode attention partials
            DeviceBuffer delta;      // 2688 floats (TP layer branch partial)
            DeviceBuffer tp_flag;    // kLayers int32 (TP per-layer flags)
            DeviceBuffer router_counter; // 1 int32 for fused router logits+topk

            DeviceWorkspace(int d, bool with_logits, bool tp = false)
                : device(d), stream(d), aux_stream(d)
            {
                const size_t q81 = sizeof(Q81);
                const int mamba_proj = tp ? kMambaProj / 2 : kMambaProj;
                const int mamba_conv = tp ? kMambaConvDim / 2 : kMambaConvDim;
                const int mamba_inner = tp ? kMambaInner / 2 : kMambaInner;
                const int attn_dim = tp ? kAttnDim / 2 : kAttnDim;
                const int kv_dim = tp ? kKvDim / 2 : kKvDim;
                const int shared_ffn = tp ? kSharedFfn / 2 : kSharedFfn;
                const int expert_ffn = tp ? kExpertFfn / 2 : kExpertFfn;
                h = DeviceBuffer(d, kHidden * sizeof(float));
                delta = DeviceBuffer(d, kHidden * sizeof(float));
                xnorm = DeviceBuffer(d, kHidden * sizeof(float));
                xq = DeviceBuffer(d, (kHidden / 32) * q81);
                proj = DeviceBuffer(d, static_cast<size_t>(mamba_proj) * sizeof(float));
                proj_out = DeviceBuffer(d, kHidden * sizeof(float));
                conv_out = DeviceBuffer(d, static_cast<size_t>(mamba_conv) * sizeof(float));
                yraw = DeviceBuffer(d, static_cast<size_t>(mamba_inner) * sizeof(float));
                mixer = DeviceBuffer(d, static_cast<size_t>(mamba_inner) * sizeof(float));
                qbuf = DeviceBuffer(d, static_cast<size_t>(attn_dim) * sizeof(float));
                kraw = DeviceBuffer(d, static_cast<size_t>(kv_dim) * sizeof(float));
                vraw = DeviceBuffer(d, static_cast<size_t>(kv_dim) * sizeof(float));
                attn_out = DeviceBuffer(d, static_cast<size_t>(attn_dim) * sizeof(float));
                q8_4096 = DeviceBuffer(d, static_cast<size_t>(attn_dim / 32) * q81);
                router_logits = DeviceBuffer(d, kExperts * sizeof(float));
                ids = DeviceBuffer(d, kTopK * sizeof(int32_t));
                wts = DeviceBuffer(d, kTopK * sizeof(float));
                shared_up = DeviceBuffer(d, static_cast<size_t>(shared_ffn) * sizeof(float));
                shared_out = DeviceBuffer(d, kHidden * sizeof(float));
                q8_shared = DeviceBuffer(d, static_cast<size_t>(shared_ffn / 32) * q81);
                expert_up =
                    DeviceBuffer(d, static_cast<size_t>(kTopK) * expert_ffn * sizeof(float));
                q8_expert = DeviceBuffer(
                    d, static_cast<size_t>(kTopK) * (expert_ffn / 32) * q81);
                moe_out = DeviceBuffer(d, kHidden * sizeof(float));
                pos_dev = DeviceBuffer(d, sizeof(int32_t));
                epoch_dev = DeviceBuffer(d, sizeof(int32_t));
                tp_flag = DeviceBuffer(d, kLayers * sizeof(int32_t));
                router_counter = DeviceBuffer(d, sizeof(int32_t));
                const size_t partial_elems =
                    tp ? static_cast<size_t>(128) * (kAttnHeads / 2) * kAttnPartialStride
                       : static_cast<size_t>(kAttnDecodeSplits) * kAttnHeads *
                             kAttnPartialStride;
                attn_partial = DeviceBuffer(d, partial_elems * sizeof(float));
                if (with_logits)
                {
                    logits = DeviceBuffer(
                        d, static_cast<size_t>(tp ? kVocab / 2 : kVocab) * sizeof(float));
                    argmax_idx = DeviceBuffer(d, sizeof(int32_t));
                    argmax_val = DeviceBuffer(d, sizeof(float));
                }
            }
        };

    } // namespace

    namespace
    {
        constexpr int kPrefillChunk = 12288;

        void cublas_check(cublasStatus_t st, const char *op)
        {
            if (st != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error(std::string("Cascade-3 cuBLAS error in ") + op +
                                         " (status=" + std::to_string(static_cast<int>(st)) +
                                         ")");
        }

        struct PrefillWorkspace
        {
            int device = 0;
            int max_T = 0;
            cublasHandle_t handle = nullptr;

            DeviceBuffer h;
            DeviceBuffer xnorm;
            DeviceBuffer hnorm;
            DeviceBuffer proj;
            DeviceBuffer conv_out;
            DeviceBuffer yraw;
            DeviceBuffer mixer_h;
            DeviceBuffer proj_out;
            DeviceBuffer q;
            DeviceBuffer kraw;
            DeviceBuffer vraw;
            DeviceBuffer attn_h;
            DeviceBuffer router_logits;
            DeviceBuffer ids;
            DeviceBuffer wts;
            DeviceBuffer sorted_tokens;
            DeviceBuffer sorted_wts;
            DeviceBuffer shared_up;
            DeviceBuffer shared_up_h;
            DeviceBuffer moe_out;
            DeviceBuffer gather;
            DeviceBuffer exp_up;
            DeviceBuffer exp_up_h;
            DeviceBuffer exp_down;
            DeviceBuffer w_scratch;

            PrefillWorkspace(int d, int t, cudaStream_t stream, bool tp = false)
                : device(d), max_T(t)
            {
                const size_t T = static_cast<size_t>(t);
                const int proj_dim = tp ? kMambaProj / 2 : kMambaProj;
                const int conv_dim = tp ? kMambaConvDim / 2 : kMambaConvDim;
                const int inner = tp ? kMambaInner / 2 : kMambaInner;
                const int kv_dim = tp ? kKvDim / 2 : kKvDim;
                const int attn_dim = tp ? kAttnDim / 2 : kAttnDim;
                const int shared_ffn = tp ? kSharedFfn / 2 : kSharedFfn;
                const int expert_ffn = tp ? kExpertFfn / 2 : kExpertFfn;
                h = DeviceBuffer(d, T * kHidden * sizeof(float));
                xnorm = DeviceBuffer(d, T * kHidden * sizeof(float));
                hnorm = DeviceBuffer(d, T * kHidden * sizeof(uint16_t));
                proj = DeviceBuffer(d, T * proj_dim * sizeof(float));
                conv_out = DeviceBuffer(d, T * conv_dim * sizeof(float));
                yraw = DeviceBuffer(d, T * inner * sizeof(float));
                mixer_h = DeviceBuffer(d, T * inner * sizeof(uint16_t));
                proj_out = DeviceBuffer(d, T * kHidden * sizeof(float));
                q = DeviceBuffer(d, T * kAttnDim * sizeof(float));
                kraw = DeviceBuffer(d, T * kv_dim * sizeof(float));
                vraw = DeviceBuffer(d, T * kv_dim * sizeof(float));
                attn_h = DeviceBuffer(d, T * attn_dim * sizeof(uint16_t));
                router_logits = DeviceBuffer(d, T * kExperts * sizeof(float));
                ids = DeviceBuffer(d, T * kTopK * sizeof(int32_t));
                wts = DeviceBuffer(d, T * kTopK * sizeof(float));
                sorted_tokens = DeviceBuffer(d, T * kTopK * sizeof(int32_t));
                sorted_wts = DeviceBuffer(d, T * kTopK * sizeof(float));
                shared_up = DeviceBuffer(d, T * shared_ffn * sizeof(float));
                shared_up_h = DeviceBuffer(d, T * shared_ffn * sizeof(uint16_t));
                moe_out = DeviceBuffer(d, T * kHidden * sizeof(float));
                gather = DeviceBuffer(d, T * kHidden * sizeof(uint16_t));
                exp_up = DeviceBuffer(d, T * expert_ffn * sizeof(float));
                exp_up_h = DeviceBuffer(d, T * expert_ffn * sizeof(uint16_t));
                exp_down = DeviceBuffer(d, T * kHidden * sizeof(float));
                const size_t max_w = tp
                                         ? static_cast<size_t>(kHidden) * (kMambaProj / 2)
                                         : static_cast<size_t>(kMambaProj) * kHidden;
                w_scratch = DeviceBuffer(d, max_w * sizeof(uint16_t));
                Device(d).set_current();
                cublas_check(cublasCreate(&handle), "cublasCreate");
                cublas_check(cublasSetStream(handle, stream), "cublasSetStream");
            }
            ~PrefillWorkspace()
            {
                if (handle)
                    cublasDestroy(handle);
            }
            PrefillWorkspace(const PrefillWorkspace &) = delete;
            PrefillWorkspace &operator=(const PrefillWorkspace &) = delete;
        };

        int quant_row_bytes(int quant, int K)
        {
            if (quant == kGGUFQ5_0)
                return (K / 32) * 22;
            if (quant == kGGUFQ8_0)
                return (K / 32) * 34;
            if (quant == kGGUFQ4_K)
                return (K / 256) * 144;
            if (quant == kGGUFQ5_K)
                return (K / 256) * 176;
            if (quant == kGGUFQ6_K)
                return (K / 256) * 210;
            throw std::runtime_error("Cascade-3: unknown quant type " +
                                     std::to_string(quant));
        }

        struct PackedLayout
        {
            bool packed = false;
            int64_t nblocks = 0;
            size_t off1 = 0; // Q5 qh / Q8 d8
            size_t off2 = 0; // Q5 qs
            size_t total = 0;
        };

        inline size_t align16(size_t v) { return (v + 15u) & ~static_cast<size_t>(15u); }

        PackedLayout packed_layout(const gguf::Tensor &t)
        {
            PackedLayout l;
            if (t.type == kGGUFQ5_0 || t.type == kGGUFQ8_0)
            {
                l.packed = true;
                l.nblocks = static_cast<int64_t>(t.num_elements / 32);
                if (t.type == kGGUFQ5_0)
                {
                    const size_t d_bytes = static_cast<size_t>(l.nblocks) * 2u;
                    const size_t qh_off = align16(d_bytes);
                    const size_t qh_bytes = static_cast<size_t>(l.nblocks) * 4u;
                    const size_t qs_off = align16(qh_off + qh_bytes);
                    l.off1 = qh_off;
                    l.off2 = qs_off;
                    l.total = qs_off + static_cast<size_t>(l.nblocks) * 16u;
                }
                else
                {
                    const size_t q_bytes = static_cast<size_t>(l.nblocks) * 32u;
                    const size_t d_off = align16(q_bytes);
                    l.off1 = d_off;
                    l.total = d_off + static_cast<size_t>(l.nblocks) * 2u;
                }
            }
            return l;
        }

        size_t slab_region_bytes(const gguf::Tensor &t)
        {
            const PackedLayout l = packed_layout(t);
            return l.packed && l.total > t.num_bytes ? l.total
                                                     : static_cast<size_t>(t.num_bytes);
        }

        PackedLayout tp_packed_layout(int type, int experts, int n_rows, int K)
        {
            PackedLayout l;
            l.packed = true;
            l.nblocks = static_cast<int64_t>(experts) * n_rows * (K / 32);
            if (type == kGGUFQ5_0)
            {
                const size_t d_bytes = static_cast<size_t>(l.nblocks) * 2u;
                const size_t qh_off = align16(d_bytes);
                const size_t qh_bytes = static_cast<size_t>(l.nblocks) * 4u;
                const size_t qs_off = align16(qh_off + qh_bytes);
                l.off1 = qh_off;
                l.off2 = qs_off;
                l.total = qs_off + static_cast<size_t>(l.nblocks) * 16u;
            }
            else
            {
                const size_t q_bytes = static_cast<size_t>(l.nblocks) * 32u;
                const size_t d_off = align16(q_bytes);
                l.off1 = d_off;
                l.total = d_off + static_cast<size_t>(l.nblocks) * 2u;
            }
            return l;
        }
    } // namespace

    struct Model::Impl
    {
        Options opt;
        gguf::ModelIndex idx;
        MappedFile file;
        int split_layer = kLayers / 2;
        int last_device = 0;
        bool peer_ok = false;
        bool tp_mode = false;
        bool has_last_argmax = false;
        int32_t last_argmax = 0;
        int position = 0;
        bool norm_topk_prob = true;
        float routed_scale = kRoutedScale;
        int prefill_chunk = kPrefillChunk;

        struct PrefixSnapshot
        {
            int pos = -1;
            uint64_t stamp = 0;
            bool has_logits = false;
            bool has_argmax = false;
            int32_t last_argmax = 0;
            std::array<std::unique_ptr<DeviceBuffer>, 2> mamba;
            std::array<std::unique_ptr<DeviceBuffer>, 2> conv;
            std::array<std::unique_ptr<DeviceBuffer>, 2> logits;
        };
        static constexpr int kPrefixSlots = 8;
        std::array<PrefixSnapshot, kPrefixSlots> prefix_snapshots;
        std::array<size_t, 2> prefix_state_bytes{0, 0};
        std::array<size_t, 2> prefix_conv_bytes{0, 0};
        std::array<size_t, 2> prefix_logits_bytes{0, 0};
        std::vector<int32_t> cache_tokens;
        uint64_t prefix_stamp = 0;

        std::vector<LayerWeights> layers;
        std::vector<LayerState> states;
        std::array<std::unique_ptr<DeviceWorkspace>, 2> ws;
        std::array<std::unique_ptr<PrefillWorkspace>, 2> pfw;
        std::unique_ptr<Event> handoff;
        GraphExec graph0;
        GraphExec graph1;
        std::unique_ptr<PinnedHostBuffer> pos_pin;
        bool use_graph = false;
        // Tensor-parallel state (2 GPUs, per-rank sharded weights).
        std::array<std::vector<LayerWeights>, 2> tp_layers;
        std::array<std::vector<LayerState>, 2> tp_states;
        std::array<std::unique_ptr<GraphExec>, 2> tp_graphs;
        std::array<std::unique_ptr<PinnedHostBuffer>, 2> tp_pin;
        std::array<std::vector<std::unique_ptr<Event>>, 2> tp_fork_ev;
        std::array<std::vector<std::unique_ptr<Event>>, 2> tp_join_ev;
        std::array<std::vector<std::unique_ptr<Event>>, 2> tp_sig_ev;
        std::array<std::vector<std::unique_ptr<Event>>, 2> tp_sig_done_ev;
        std::unique_ptr<PinnedHostBuffer> tp_route_pin;
        std::unique_ptr<Event> tp_route_ev;
        int32_t tp_epoch = 0;
        int tp_rank_dev(int rank) const { return rank == 0 ? opt.device0 : opt.device1; }
        std::vector<float> embed_batch_host;
        std::vector<float> boundary_host;

        PrefillWorkspace &pfws_for(int device, int T)
        {
            const int idx = (ws[0] && ws[0]->device == device) ? 0 : 1;
            if (!pfw[idx])
            {
                const int max_T = std::min(prefill_chunk, opt.context);
                pfw[idx] = std::make_unique<PrefillWorkspace>(
                    device, max_T, ws_for(device).stream.get(), tp_mode);
            }
            if (T > pfw[idx]->max_T)
                fail("prefill chunk exceeds workspace");
            return *pfw[idx];
        }

        void gemm_f16_raw(PrefillWorkspace &pw, int K, int N, const uint16_t *x, int T,
                          float *y, cudaStream_t stream)
        {
            (void)stream;
            Device(pw.device).set_current();
            const float alpha = 1.0f;
            const float beta = 0.0f;
            cublas_check(cublasGemmEx(pw.handle, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                                      pw.w_scratch.as<uint16_t>(), CUDA_R_16F, K, x,
                                      CUDA_R_16F, K, &beta, y, CUDA_R_32F, N,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "cublasGemmEx");
        }

        void gemm_f16_quant(PrefillWorkspace &pw, const kernels::MatrixView &m,
                            const uint16_t *x, int T, float *y, cudaStream_t stream)
        {
            kernels::dequant_matrix_to_f16(m, 0, pw.w_scratch.as<uint16_t>(), pw.device,
                                           stream);
            gemm_f16_raw(pw, m.K, m.N, x, T, y, stream);
        }

        void copy_prefill_hidden(int src_dev, int dst_dev, int T)
        {
            if (src_dev == dst_dev)
                return;
            PrefillWorkspace &src = *pfw[(ws[0] && ws[0]->device == src_dev) ? 0 : 1];
            PrefillWorkspace &dst = *pfw[(ws[0] && ws[0]->device == dst_dev) ? 0 : 1];
            DeviceWorkspace &wds = ws_for(src_dev);
            DeviceWorkspace &wdd = ws_for(dst_dev);
            wds.stream.synchronize();
            wdd.stream.synchronize();
            const size_t bytes = static_cast<size_t>(T) * kHidden * sizeof(float);
            if (peer_ok)
            {
                Device(dst_dev).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(dst.h.data(), dst_dev, src.h.data(),
                                                       src_dev, bytes, wdd.stream.get()));
            }
            else
            {
                if (boundary_host.size() < static_cast<size_t>(T) * kHidden)
                    boundary_host.resize(static_cast<size_t>(T) * kHidden);
                Device(src_dev).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpy(boundary_host.data(), src.h.data(), bytes,
                                              cudaMemcpyDeviceToHost));
                Device(dst_dev).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpy(dst.h.data(), boundary_host.data(), bytes,
                                              cudaMemcpyHostToDevice));
            }
        }

        void forward_prefill_layer(int l, int T, int pos0)
        {
            LayerWeights &lw = layers[l];
            LayerState &st = states[l];
            PrefillWorkspace &pw = pfws_for(lw.device, T);
            DeviceWorkspace &dw = ws_for(lw.device);
            cudaStream_t s = dw.stream.get();
            const int dev = lw.device;
            float *h = pw.h.as<float>();
            uint16_t *hnorm = pw.hnorm.as<uint16_t>();
            float *proj_out = pw.proj_out.as<float>();

            if (lw.kind == LayerKind::Mamba)
            {
                kernels::rmsnorm_batch(h, lw.attn_norm, hnorm, nullptr, T, kHidden, kEps, dev, s);
                float *proj = pw.proj.as<float>();
                gemm_f16_quant(pw, lw.ssm_in, hnorm, T, proj, s);
                kernels::mamba_conv_seq(proj, kMambaProj, kMambaInner, lw.ssm_conv_w,
                                        lw.ssm_conv_b, st.conv_hist.as<float>(),
                                        pw.conv_out.as<float>(), kMambaConvDim, T, dev, s);
                kernels::mamba_scan_seq(pw.conv_out.as<float>(),
                                        proj + kMambaProj - kMambaHeads, kMambaProj,
                                        lw.ssm_dt_bias, lw.ssm_a, lw.ssm_d,
                                        st.mamba_state.as<float>(), pw.yraw.as<float>(), T,
                                        dev, s);
                kernels::mamba_gated_norm_seq(
                    pw.yraw.as<float>(), proj, kMambaProj, lw.ssm_norm,
                    pw.mixer_h.as<uint16_t>(), T, kMambaInner / kMambaGroups, kMambaGroups,
                    kEps, dev, s);
                gemm_f16_quant(pw, lw.ssm_out, pw.mixer_h.as<uint16_t>(), T, proj_out, s);
                kernels::residual_add_batch(h, proj_out, T, kHidden, dev, s);
            }
            else if (lw.kind == LayerKind::Attn)
            {
                kernels::rmsnorm_batch(h, lw.attn_norm, hnorm, nullptr, T, kHidden, kEps, dev, s);
                gemm_f16_quant(pw, lw.attn_q, hnorm, T, pw.q.as<float>(), s);
                gemm_f16_quant(pw, lw.attn_k, hnorm, T, pw.kraw.as<float>(), s);
                gemm_f16_quant(pw, lw.attn_v, hnorm, T, pw.vraw.as<float>(), s);
                kernels::attn_write_kv_batch_half(pw.kraw.as<float>(),
                                                  pw.vraw.as<float>(), st.k_cache.data(),
                                                  st.v_cache.data(), pos0, T, dev, s);
                qk::gqa_attention_batch_on_device(
                    pw.q.as<float>(), st.k_cache.data(), st.v_cache.data(),
                    pw.yraw.as<float>(), pos0, T, kAttnHeads, kAttnKvHeads, kAttnHeadDim, 0,
                    0.08838834764831845f, dev, s, nullptr, 0);
                kernels::convert_f32_to_f16(pw.yraw.as<float>(), pw.attn_h.as<uint16_t>(),
                                            static_cast<int64_t>(T) * kAttnDim, dev, s);
                gemm_f16_quant(pw, lw.attn_output, pw.attn_h.as<uint16_t>(), T, proj_out, s);
                kernels::residual_add_batch(h, proj_out, T, kHidden, dev, s);
            }
            else
            {
                kernels::rmsnorm_batch(h, lw.attn_norm, hnorm, pw.xnorm.as<float>(), T, kHidden,
                                       kEps, dev, s);
                Device(dev).set_current();
                const float alpha = 1.0f;
                const float beta = 0.0f;
                cublas_check(
                    cublasSgemm(pw.handle, CUBLAS_OP_T, CUBLAS_OP_N, kExperts, T, kHidden,
                                &alpha, lw.ffn_gate_inp, kHidden, pw.xnorm.as<float>(),
                                kHidden, &beta, pw.router_logits.as<float>(), kExperts),
                    "cublasSgemm router");
                kernels::router_topk_batch(pw.router_logits.as<float>(), lw.exp_probs_b,
                                           kExperts, kTopK, routed_scale,
                                           norm_topk_prob ? 1 : 0, pw.ids.as<int32_t>(),
                                           pw.wts.as<float>(), T, dev, s);

                // Shared expert.
                gemm_f16_quant(pw, lw.ffn_up_shexp, hnorm, T, pw.shared_up.as<float>(), s);
                kernels::relu2_f32_to_f16(pw.shared_up.as<float>(),
                                          pw.shared_up_h.as<uint16_t>(),
                                          static_cast<int64_t>(T) * kSharedFfn, dev, s);
                gemm_f16_quant(pw, lw.ffn_down_shexp, pw.shared_up_h.as<uint16_t>(), T,
                               pw.moe_out.as<float>(), s);

                // Route tokens to experts on host (small: T*6 entries).
                const int slots = T * kTopK;
                std::vector<int32_t> h_ids(static_cast<size_t>(slots));
                std::vector<float> h_wts(static_cast<size_t>(slots));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), pw.ids.as<int32_t>(),
                                                   static_cast<size_t>(slots) * sizeof(int32_t),
                                                   cudaMemcpyDeviceToHost, s));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(h_wts.data(), pw.wts.as<float>(),
                                                   static_cast<size_t>(slots) * sizeof(float),
                                                   cudaMemcpyDeviceToHost, s));
                s = dw.stream.get();
                dw.stream.synchronize();
                std::array<int, kExperts + 1> offsets{};
                for (int i = 0; i < slots; ++i)
                    offsets[static_cast<size_t>(h_ids[static_cast<size_t>(i)]) + 1]++;
                for (int e = 0; e < kExperts; ++e)
                    offsets[static_cast<size_t>(e) + 1] += offsets[static_cast<size_t>(e)];
                std::array<int, kExperts> cursor{};
                for (int e = 0; e < kExperts; ++e)
                    cursor[static_cast<size_t>(e)] = offsets[static_cast<size_t>(e)];
                std::vector<int32_t> sorted_tokens(static_cast<size_t>(slots));
                std::vector<float> sorted_wts(static_cast<size_t>(slots));
                for (int i = 0; i < slots; ++i)
                {
                    const int e = h_ids[static_cast<size_t>(i)];
                    const int pos = cursor[static_cast<size_t>(e)]++;
                    sorted_tokens[static_cast<size_t>(pos)] = i / kTopK;
                    sorted_wts[static_cast<size_t>(pos)] = h_wts[static_cast<size_t>(i)];
                }
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    pw.sorted_tokens.as<int32_t>(), sorted_tokens.data(),
                    static_cast<size_t>(slots) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(pw.sorted_wts.as<float>(),
                                                   sorted_wts.data(),
                                                   static_cast<size_t>(slots) * sizeof(float),
                                                   cudaMemcpyHostToDevice, s));

                for (int e = 0; e < kExperts; ++e)
                {
                    const int off = offsets[static_cast<size_t>(e)];
                    const int m = offsets[static_cast<size_t>(e) + 1] - off;
                    if (m <= 0)
                        continue;
                    const int32_t *tok_dev = pw.sorted_tokens.as<int32_t>() + off;
                    const float *w_dev = pw.sorted_wts.as<float>() + off;
                    kernels::gather_rows_f16(hnorm, tok_dev, pw.gather.as<uint16_t>(), m,
                                             kHidden, dev, s);
                    kernels::dequant_matrix_to_f16(lw.ffn_up_exps, e,
                                                   pw.w_scratch.as<uint16_t>(), dev, s);
                    gemm_f16_raw(pw, kHidden, kExpertFfn, pw.gather.as<uint16_t>(), m,
                                 pw.exp_up.as<float>(), s);
                    kernels::relu2_f32_to_f16(pw.exp_up.as<float>(),
                                              pw.exp_up_h.as<uint16_t>(),
                                              static_cast<int64_t>(m) * kExpertFfn, dev, s);
                    kernels::dequant_matrix_to_f16(lw.ffn_down_exps, e,
                                                   pw.w_scratch.as<uint16_t>(), dev, s);
                    gemm_f16_raw(pw, kExpertFfn, kHidden, pw.exp_up_h.as<uint16_t>(), m,
                                 pw.exp_down.as<float>(), s);
                    kernels::scatter_add_weighted(pw.exp_down.as<float>(), w_dev, tok_dev,
                                                  pw.moe_out.as<float>(), m, kHidden, dev, s);
                }
                kernels::residual_add_batch(h, pw.moe_out.as<float>(), T, kHidden, dev, s);
            }
        }

        void forward_tp_layer_body(int l, int rank, bool pos_from_dev)
        {
            LayerWeights &lw = tp_layers[static_cast<size_t>(rank)][static_cast<size_t>(l)];
            LayerState &st = tp_states[static_cast<size_t>(rank)][static_cast<size_t>(l)];
            DeviceWorkspace &w = *ws[static_cast<size_t>(rank)];
            DeviceWorkspace &wp = *ws[static_cast<size_t>(1 - rank)];
            const int dev = w.device;
            cudaStream_t s = w.stream.get();
            Q81 *xq = w.xq.as<Q81>();
            const int heads = kMambaHeads / 2;
            const int groups = kMambaGroups / 2;
            const int inner = kMambaInner / 2;
            const int conv_dim = kMambaConvDim / 2;
            const int proj_len = kMambaProj / 2;
            const int kv_dim = kKvDim / 2;

            if (lw.kind == LayerKind::Mamba)
            {
                float *proj = w.proj.as<float>();
                kernels::gemv_mamba_in_q5_tp(
                    lw.ssm_in, xq, proj, w.conv_out.as<float>(), lw.ssm_conv_w,
                    lw.ssm_conv_b, st.conv_hist.as<float>(), inner, conv_dim, dev, s);
                kernels::mamba_ssm_step_tp(w.conv_out.as<float>(), proj + proj_len - heads,
                                           lw.ssm_dt_bias, lw.ssm_a, lw.ssm_d,
                                           st.mamba_state.as<float>(), w.yraw.as<float>(),
                                           heads, groups, inner, conv_dim, kMambaState,
                                           kMambaHeadDim, dev, s);
                kernels::mamba_gated_norm_q8_1(
                    w.yraw.as<float>(), proj, lw.ssm_norm, w.q8_4096.as<Q81>(), 512, groups,
                    kEps, dev, s);
                kernels::gemv_matrix(lw.ssm_out, w.q8_4096.as<Q81>(), w.delta.as<float>(),
                                     dev, s);
            }
            else if (lw.kind == LayerKind::Attn)
            {
                kernels::gemv_attn_qkv_tp(lw.attn_q, lw.attn_k, lw.attn_v, xq,
                                          w.qbuf.as<float>(), w.kraw.as<float>(),
                                          w.vraw.as<float>(), dev, s);
                const int32_t *pdev = pos_from_dev ? w.pos_dev.as<int32_t>() : nullptr;
                kernels::attn_write_kv_half_tp(
                    w.kraw.as<float>(), w.vraw.as<float>(), st.k_cache.data(),
                    st.v_cache.data(), pdev, 0, kv_dim, dev, s);
                qk::gqa_attention_decode_mma_tp_q8(
                    w.qbuf.as<float>(), st.k_cache.data(), st.v_cache.data(), pdev, 0,
                    w.q8_4096.data(), 64, 0.08838834764831845f,
                    w.attn_partial.as<float>(), dev, s);
                kernels::gemv_matrix(lw.attn_output, w.q8_4096.as<Q81>(),
                                     w.delta.as<float>(), dev, s);
            }
            else
            {
                // Shared expert runs on an auxiliary stream concurrently with
                // router + routed experts; join before signaling the delta.
                cudaStream_t sa = w.aux_stream.get();
                tp_fork_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->record(s);
                tp_fork_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->wait(sa);
                kernels::gemv_up_relu2_q8(lw.ffn_up_shexp, xq,
                                          w.q8_shared.as<Q81>(), dev, sa);
                kernels::gemv_matrix(lw.ffn_down_shexp, w.q8_shared.as<Q81>(),
                                     w.shared_out.as<float>(), dev, sa);
                tp_join_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->record(sa);
                kernels::router_logits_topk_f32(
                    lw.ffn_gate_inp, w.xnorm.as<float>(), w.router_logits.as<float>(),
                    lw.exp_probs_b, kHidden, kExperts, kTopK, routed_scale,
                    norm_topk_prob ? 1 : 0, w.ids.as<int32_t>(), w.wts.as<float>(),
                    w.router_counter.as<int32_t>(), dev, s);
                kernels::moe_expert_up_matrix(lw.ffn_up_exps, xq, w.ids.as<int32_t>(),
                                              w.expert_up.as<float>(), kTopK, dev, s);
                kernels::relu2_quant_q8_1(w.expert_up.as<float>(),
                                          w.q8_expert.as<Q81>(),
                                          kTopK * (kExpertFfn / 2), dev, s);
                kernels::moe_expert_down_matrix(
                    lw.ffn_down_exps, w.q8_expert.as<Q81>(), w.ids.as<int32_t>(),
                    w.wts.as<float>(), nullptr, w.delta.as<float>(), kTopK, dev, s);
                tp_join_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->wait(s);
                tp_sig_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->record(s);
                tp_sig_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->wait(sa);
                kernels::tp_signal_flag(w.tp_flag.as<int32_t>() + l,
                                        w.epoch_dev.as<int32_t>(), 0, dev, sa);
                tp_sig_done_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->record(sa);
                (void)wp;
                return;
            }
            {
                cudaStream_t sa = w.aux_stream.get();
                tp_sig_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->record(s);
                tp_sig_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->wait(sa);
                kernels::tp_signal_flag(w.tp_flag.as<int32_t>() + l,
                                        w.epoch_dev.as<int32_t>(), 0, dev, sa);
                tp_sig_done_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->record(sa);
            }
            (void)wp;
            (void)kv_dim;
        }

        void eval_head_tp_enqueue(int rank)
        {
            DeviceWorkspace &w = *ws[static_cast<size_t>(rank)];
            const int dev = w.device;
            cudaStream_t s = w.stream.get();
            kernels::rmsnorm_quant_q8_1(w.h.as<float>(), tp_output_norm[static_cast<size_t>(rank)],
                                        w.xnorm.as<float>(), w.xq.as<Q81>(), kHidden, kEps,
                                        dev, s);
            kernels::gemv_matrix(tp_output_weight[static_cast<size_t>(rank)],
                                 w.xq.as<Q81>(), w.logits.as<float>(), dev, s);
            kernels::argmax_f32_val(w.logits.as<float>(), kVocab / 2,
                                    w.argmax_val.as<float>(), w.argmax_idx.as<int32_t>(), dev,
                                    s);
        }

        void capture_tp_graphs()
        {
            for (int rank = 0; rank < 2; ++rank)
            {
                const int dev = tp_rank_dev(rank);
                Device(dev).set_current();
                DeviceWorkspace &w = *ws[static_cast<size_t>(rank)];
                DeviceWorkspace &wp = *ws[static_cast<size_t>(1 - rank)];
                cudaStream_t s = w.stream.get();
                LAJILAO_CUDA_CHECK(cudaStreamSynchronize(s));
                auto g = std::make_unique<GraphExec>();
                g->begin_capture(s);
                const auto &lw0 = tp_layers[static_cast<size_t>(rank)][0];
                kernels::rmsnorm_quant_q8_1(w.h.as<float>(), lw0.attn_norm,
                                            w.xnorm.as<float>(), w.xq.as<Q81>(), kHidden,
                                            kEps, dev, s);
                for (int l = 0; l < kLayers; ++l)
                {
                    forward_tp_layer_body(l, rank, true);
                    const float *next_norm =
                        (l + 1 < kLayers)
                            ? tp_layers[static_cast<size_t>(rank)]
                                        [static_cast<size_t>(l + 1)]
                                            .attn_norm
                            : tp_output_norm[static_cast<size_t>(rank)];
                    const bool is_moe =
                        tp_layers[static_cast<size_t>(rank)][static_cast<size_t>(l)].kind ==
                        LayerKind::Moe;
                    kernels::tp_reduce_rmsnorm_q8_1(
                        w.h.as<float>(), w.delta.as<float>(), wp.delta.as<float>(), next_norm,
                        w.xnorm.as<float>(), w.xq.as<Q81>(), kHidden, kEps,
                        is_moe ? w.shared_out.as<float>() : nullptr,
                        is_moe ? wp.shared_out.as<float>() : nullptr,
                        wp.tp_flag.as<int32_t>() + l, w.epoch_dev.as<int32_t>(), 0, dev, s);
                    tp_sig_done_ev[static_cast<size_t>(rank)][static_cast<size_t>(l)]->wait(s);
                }
                kernels::gemv_matrix(tp_output_weight[static_cast<size_t>(rank)],
                                     w.xq.as<Q81>(), w.logits.as<float>(), dev, s);
                kernels::argmax_f32_val(w.logits.as<float>(), kVocab / 2,
                                        w.argmax_val.as<float>(), w.argmax_idx.as<int32_t>(),
                                        dev, s);
                g->end_capture(s, dev);
                tp_graphs[static_cast<size_t>(rank)] = std::move(g);
            }
            if (opt.verbose)
                std::fprintf(stderr, "Cascade-3: captured per-GPU TP graphs\n");
        }

        void prefill_tp_layer_host(int l, int T, int pos0, int32_t epoch)
        {
            const int devs[2] = {opt.device0, opt.device1};
            cudaStream_t ss[2];
            LayerWeights *lws[2];
            LayerState *sts[2];
            PrefillWorkspace *pws[2];
            for (int rank = 0; rank < 2; ++rank)
            {
                ss[rank] =
                    ws[static_cast<size_t>(rank)]->stream.get();
                lws[rank] =
                    &tp_layers[static_cast<size_t>(rank)][static_cast<size_t>(l)];
                sts[rank] =
                    &tp_states[static_cast<size_t>(rank)][static_cast<size_t>(l)];
                pws[rank] = &pfws_for(devs[rank], T);
            }
            const int heads = kMambaHeads / 2;
            const int groups = kMambaGroups / 2;
            const int inner = kMambaInner / 2;
            const int conv_dim = kMambaConvDim / 2;
            const int proj_len = kMambaProj / 2;
            const int attn_dim = kAttnDim / 2;
            const int kv_dim = kKvDim / 2;
            const LayerKind kind = lws[0]->kind;

            if (kind == LayerKind::Mamba)
            {
                for (int r = 0; r < 2; ++r)
                    kernels::rmsnorm_batch(pws[r]->h.as<float>(), lws[r]->attn_norm,
                                           pws[r]->hnorm.as<uint16_t>(), nullptr, T, kHidden,
                                           kEps, devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    gemm_f16_quant(*pws[r], lws[r]->ssm_in,
                                   pws[r]->hnorm.as<uint16_t>(), T,
                                   pws[r]->proj.as<float>(), ss[r]);
                for (int r = 0; r < 2; ++r)
                    kernels::mamba_conv_seq(
                        pws[r]->proj.as<float>(), proj_len, inner, lws[r]->ssm_conv_w,
                        lws[r]->ssm_conv_b, sts[r]->conv_hist.as<float>(),
                        pws[r]->conv_out.as<float>(), conv_dim, T, devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    kernels::mamba_scan_seq_tp_split(
                        pws[r]->conv_out.as<float>(),
                        pws[r]->proj.as<float>() + proj_len - heads, proj_len,
                        lws[r]->ssm_dt_bias, lws[r]->ssm_a, lws[r]->ssm_d,
                        sts[r]->mamba_state.as<float>(), pws[r]->q.as<float>(),
                        pws[r]->yraw.as<float>(), T, heads, groups, inner, conv_dim,
                        kMambaState, kMambaHeadDim, devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    kernels::mamba_gated_norm_seq(
                        pws[r]->yraw.as<float>(), pws[r]->proj.as<float>(), proj_len,
                        lws[r]->ssm_norm, pws[r]->mixer_h.as<uint16_t>(), T, 512, groups,
                        kEps, devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    gemm_f16_quant(*pws[r], lws[r]->ssm_out,
                                   pws[r]->mixer_h.as<uint16_t>(), T,
                                   pws[r]->proj_out.as<float>(), ss[r]);
            }
            else if (kind == LayerKind::Attn)
            {
                for (int r = 0; r < 2; ++r)
                    kernels::rmsnorm_batch(pws[r]->h.as<float>(), lws[r]->attn_norm,
                                           pws[r]->hnorm.as<uint16_t>(), nullptr, T, kHidden,
                                           kEps, devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    gemm_f16_quant(*pws[r], lws[r]->attn_q, pws[r]->hnorm.as<uint16_t>(), T,
                                   pws[r]->q.as<float>(), ss[r]);
                for (int r = 0; r < 2; ++r)
                    gemm_f16_quant(*pws[r], lws[r]->attn_k, pws[r]->hnorm.as<uint16_t>(), T,
                                   pws[r]->kraw.as<float>(), ss[r]);
                for (int r = 0; r < 2; ++r)
                    gemm_f16_quant(*pws[r], lws[r]->attn_v, pws[r]->hnorm.as<uint16_t>(), T,
                                   pws[r]->vraw.as<float>(), ss[r]);
                for (int r = 0; r < 2; ++r)
                    kernels::attn_write_kv_batch_half_tp(
                        pws[r]->kraw.as<float>(), pws[r]->vraw.as<float>(),
                        sts[r]->k_cache.data(), sts[r]->v_cache.data(), pos0, T, kv_dim,
                        devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    qk::gqa_attention_batch_on_device(
                        pws[r]->q.as<float>(), sts[r]->k_cache.data(),
                        sts[r]->v_cache.data(), pws[r]->yraw.as<float>(), pos0, T,
                        kAttnHeads / 2, 1, kAttnHeadDim, 0, 0.08838834764831845f, devs[r],
                        ss[r], nullptr, 0);
                for (int r = 0; r < 2; ++r)
                    kernels::convert_f32_to_f16(pws[r]->yraw.as<float>(),
                                                pws[r]->attn_h.as<uint16_t>(),
                                                static_cast<int64_t>(T) * attn_dim, devs[r],
                                                ss[r]);
                for (int r = 0; r < 2; ++r)
                    gemm_f16_quant(*pws[r], lws[r]->attn_output,
                                   pws[r]->attn_h.as<uint16_t>(), T,
                                   pws[r]->proj_out.as<float>(), ss[r]);
            }
            if (kind == LayerKind::Mamba || kind == LayerKind::Attn)
            {
                for (int r = 0; r < 2; ++r)
                    kernels::tp_signal_flag(
                        ws[static_cast<size_t>(r)]->tp_flag.as<int32_t>() + l, nullptr,
                        epoch, devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    kernels::tp_wait_flag(
                        ws[static_cast<size_t>(1 - r)]->tp_flag.as<int32_t>() + l, nullptr,
                        epoch, devs[r], ss[r]);
                for (int r = 0; r < 2; ++r)
                    kernels::tp_add_batch(
                        pws[r]->h.as<float>(), pws[r]->proj_out.as<float>(),
                        pws[1 - r]->proj_out.as<float>(),
                        static_cast<int64_t>(T) * kHidden, devs[r], ss[r]);
                return;
            }

            // MoE: norm + router on both ranks, route once on host, sharded experts.
            for (int r = 0; r < 2; ++r)
                kernels::rmsnorm_batch(pws[r]->h.as<float>(), lws[r]->attn_norm,
                                       pws[r]->hnorm.as<uint16_t>(),
                                       pws[r]->xnorm.as<float>(), T, kHidden, kEps, devs[r],
                                       ss[r]);
            const int slots = T * kTopK;
            int32_t *pin_ids = static_cast<int32_t *>(tp_route_pin->data());
            float *pin_wts = reinterpret_cast<float *>(pin_ids + slots);
            {
                // Router runs on rank 0 only; copy ids/wts asynchronously to
                // pinned host memory while both GPUs compute the shared expert.
                Device(devs[0]).set_current();
                const float alpha = 1.0f, beta = 0.0f;
                cublas_check(
                    cublasSgemm(pws[0]->handle, CUBLAS_OP_T, CUBLAS_OP_N, kExperts, T,
                                kHidden, &alpha, lws[0]->ffn_gate_inp, kHidden,
                                pws[0]->xnorm.as<float>(), kHidden, &beta,
                                pws[0]->router_logits.as<float>(), kExperts),
                    "cublasSgemm router tp");
                kernels::router_topk_batch(
                    pws[0]->router_logits.as<float>(), lws[0]->exp_probs_b, kExperts, kTopK,
                    routed_scale, norm_topk_prob ? 1 : 0, pws[0]->ids.as<int32_t>(),
                    pws[0]->wts.as<float>(), T, devs[0], ss[0]);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    pin_ids, pws[0]->ids.as<int32_t>(),
                    static_cast<size_t>(slots) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                    ss[0]));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    pin_wts, pws[0]->wts.as<float>(),
                    static_cast<size_t>(slots) * sizeof(float), cudaMemcpyDeviceToHost,
                    ss[0]));
                tp_route_ev->record(ss[0]);
            }
            // Shared experts are independent of routing: enqueue before host
            // waits for the router so the GPUs stay busy during sorting.
            for (int r = 0; r < 2; ++r)
                gemm_f16_quant(*pws[r], lws[r]->ffn_up_shexp,
                               pws[r]->hnorm.as<uint16_t>(), T,
                               pws[r]->shared_up.as<float>(), ss[r]);
            for (int r = 0; r < 2; ++r)
                kernels::relu2_f32_to_f16(
                    pws[r]->shared_up.as<float>(), pws[r]->shared_up_h.as<uint16_t>(),
                    static_cast<int64_t>(T) * (kSharedFfn / 2), devs[r], ss[r]);
            for (int r = 0; r < 2; ++r)
                gemm_f16_quant(*pws[r], lws[r]->ffn_down_shexp,
                               pws[r]->shared_up_h.as<uint16_t>(), T,
                               pws[r]->moe_out.as<float>(), ss[r]);
            LAJILAO_CUDA_CHECK(cudaEventSynchronize(tp_route_ev->get()));
            std::vector<int32_t> h_ids(static_cast<size_t>(slots));
            std::vector<float> h_wts(static_cast<size_t>(slots));
            std::memcpy(h_ids.data(), pin_ids,
                        static_cast<size_t>(slots) * sizeof(int32_t));
            std::memcpy(h_wts.data(), pin_wts,
                        static_cast<size_t>(slots) * sizeof(float));
            std::array<int, kExperts + 1> offsets{};
            for (int i = 0; i < slots; ++i)
                offsets[static_cast<size_t>(h_ids[static_cast<size_t>(i)]) + 1]++;
            for (int e = 0; e < kExperts; ++e)
                offsets[static_cast<size_t>(e) + 1] += offsets[static_cast<size_t>(e)];
            std::array<int, kExperts> cursor{};
            for (int e = 0; e < kExperts; ++e)
                cursor[static_cast<size_t>(e)] = offsets[static_cast<size_t>(e)];
            std::vector<int32_t> sorted_tokens(static_cast<size_t>(slots));
            std::vector<float> sorted_wts(static_cast<size_t>(slots));
            for (int i = 0; i < slots; ++i)
            {
                const int e = h_ids[static_cast<size_t>(i)];
                const int pos = cursor[static_cast<size_t>(e)]++;
                sorted_tokens[static_cast<size_t>(pos)] = i / kTopK;
                sorted_wts[static_cast<size_t>(pos)] = h_wts[static_cast<size_t>(i)];
            }
            for (int r = 0; r < 2; ++r)
            {
                Device(devs[r]).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    pws[r]->sorted_tokens.as<int32_t>(), sorted_tokens.data(),
                    static_cast<size_t>(slots) * sizeof(int32_t), cudaMemcpyHostToDevice,
                    ss[r]));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    pws[r]->sorted_wts.as<float>(), sorted_wts.data(),
                    static_cast<size_t>(slots) * sizeof(float), cudaMemcpyHostToDevice,
                    ss[r]));
            }
            for (int e = 0; e < kExperts; ++e)
            {
                const int off = offsets[static_cast<size_t>(e)];
                const int m = offsets[static_cast<size_t>(e) + 1] - off;
                if (m <= 0)
                    continue;
                for (int r = 0; r < 2; ++r)
                {
                    const int32_t *tok_dev = pws[r]->sorted_tokens.as<int32_t>() + off;
                    const float *w_dev = pws[r]->sorted_wts.as<float>() + off;
                    kernels::gather_rows_f16(pws[r]->hnorm.as<uint16_t>(), tok_dev,
                                             pws[r]->gather.as<uint16_t>(), m, kHidden,
                                             devs[r], ss[r]);
                    kernels::dequant_matrix_to_f16(lws[r]->ffn_up_exps, e,
                                                   pws[r]->w_scratch.as<uint16_t>(),
                                                   devs[r], ss[r]);
                    gemm_f16_raw(*pws[r], kHidden, kExpertFfn / 2,
                                 pws[r]->gather.as<uint16_t>(), m,
                                 pws[r]->exp_up.as<float>(), ss[r]);
                    kernels::relu2_f32_to_f16(
                        pws[r]->exp_up.as<float>(), pws[r]->exp_up_h.as<uint16_t>(),
                        static_cast<int64_t>(m) * (kExpertFfn / 2), devs[r], ss[r]);
                    kernels::dequant_matrix_to_f16(lws[r]->ffn_down_exps, e,
                                                   pws[r]->w_scratch.as<uint16_t>(),
                                                   devs[r], ss[r]);
                    gemm_f16_raw(*pws[r], kExpertFfn / 2, kHidden,
                                 pws[r]->exp_up_h.as<uint16_t>(), m,
                                 pws[r]->exp_down.as<float>(), ss[r]);
                    kernels::scatter_add_weighted(
                        pws[r]->exp_down.as<float>(), w_dev, tok_dev,
                        pws[r]->moe_out.as<float>(), m, kHidden, devs[r], ss[r]);
                }
            }
            for (int r = 0; r < 2; ++r)
                kernels::tp_signal_flag(
                    ws[static_cast<size_t>(r)]->tp_flag.as<int32_t>() + l, nullptr, epoch,
                    devs[r], ss[r]);
            for (int r = 0; r < 2; ++r)
                kernels::tp_wait_flag(
                    ws[static_cast<size_t>(1 - r)]->tp_flag.as<int32_t>() + l, nullptr,
                    epoch, devs[r], ss[r]);
            for (int r = 0; r < 2; ++r)
                kernels::tp_add_batch(
                    pws[r]->h.as<float>(), pws[r]->moe_out.as<float>(),
                    pws[1 - r]->moe_out.as<float>(),
                    static_cast<int64_t>(T) * kHidden, devs[r], ss[r]);
        }

        void prefill_tp(const std::vector<int32_t> &tokens, bool want_last_logits,
                        const PrefillProgressCallback &on_progress)
        {
            const int total = static_cast<int>(tokens.size());
            const int max_T = std::min(prefill_chunk, opt.context);
            const int dev0 = opt.device0, dev1 = opt.device1;
            if (static_cast<int>(embed_batch_host.size()) < kHidden)
                embed_batch_host.resize(kHidden);
            int done = 0;
            while (done < total)
            {
                const int T = std::min(max_T, total - done);
                const int pos0 = position;
                if (static_cast<int>(embed_batch_host.size()) < T * kHidden)
                    embed_batch_host.resize(static_cast<size_t>(T) * kHidden);
                for (int i = 0; i < T; ++i)
                {
                    const int32_t tok = tokens[static_cast<size_t>(done + i)];
                    if (tok < 0 || tok >= kVocab)
                        fail("token id out of range: " + std::to_string(tok));
                    host_dequant::dequant_row(
                        embed_quant,
                        embed_base + static_cast<size_t>(tok) * embed_row_bytes,
                        embed_batch_host.data() + static_cast<size_t>(i) * kHidden, kHidden);
                }
                PrefillWorkspace &p0 = pfws_for(dev0, T);
                PrefillWorkspace &p1 = pfws_for(dev1, T);
                const size_t hbytes = static_cast<size_t>(T) * kHidden * sizeof(float);
                p0.h.copy_from_host(embed_batch_host.data(), hbytes, ws[0]->stream.get());
                p1.h.copy_from_host(embed_batch_host.data(), hbytes, ws[1]->stream.get());
                for (int l = 0; l < kLayers; ++l)
                {
                    const int32_t e = ++tp_epoch;
                    prefill_tp_layer_host(l, T, pos0, e);
                }
                if (want_last_logits)
                {
                    for (int rank = 0; rank < 2; ++rank)
                    {
                        const int dev = tp_rank_dev(rank);
                        cudaStream_t s = ws[static_cast<size_t>(rank)]->stream.get();
                        PrefillWorkspace &pw = pfws_for(dev, T);
                        Device(dev).set_current();
                        const float *last_row =
                            pw.h.as<float>() + static_cast<size_t>(T - 1) * kHidden;
                        LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                            ws[static_cast<size_t>(rank)]->h.as<float>(), last_row,
                            kHidden * sizeof(float), cudaMemcpyDeviceToDevice, s));
                        eval_head_tp_enqueue(rank);
                    }
                }
                position += T;
                done += T;
                if (on_progress)
                    on_progress(done, total);
            }
            if (want_last_logits)
            {
                for (int r = 0; r < 2; ++r)
                    ws[static_cast<size_t>(r)]->stream.synchronize();
                int32_t i0 = 0, i1 = 0;
                float v0 = -INFINITY, v1 = -INFINITY;
                Device(dev0).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpy(&i0, ws[0]->argmax_idx.as<int32_t>(),
                                              sizeof(int32_t), cudaMemcpyDeviceToHost));
                LAJILAO_CUDA_CHECK(cudaMemcpy(&v0, ws[0]->argmax_val.as<float>(),
                                              sizeof(float), cudaMemcpyDeviceToHost));
                Device(dev1).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpy(&i1, ws[1]->argmax_idx.as<int32_t>(),
                                              sizeof(int32_t), cudaMemcpyDeviceToHost));
                LAJILAO_CUDA_CHECK(cudaMemcpy(&v1, ws[1]->argmax_val.as<float>(),
                                              sizeof(float), cudaMemcpyDeviceToHost));
                const int32_t g1 = i1 + kVocab / 2;
                last_argmax = (v1 > v0 || (v1 == v0 && g1 < i0)) ? g1 : i0;
                has_last_argmax = true;
            }
        }

        int32_t forward_embedding_tp(const float *host_embedding, bool compute_head)
        {
            if (position >= opt.context)
                fail("context limit reached");
            const int32_t ep = ++tp_epoch;
            const int32_t pos = position;
            for (int rank = 0; rank < 2; ++rank)
            {
                const int dev = tp_rank_dev(rank);
                DeviceWorkspace &w = *ws[static_cast<size_t>(rank)];
                Device(dev).set_current();
                cudaStream_t s = w.stream.get();
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(w.h.data(), host_embedding,
                                                  kHidden * sizeof(float),
                                                  cudaMemcpyHostToDevice, s));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(w.pos_dev.data(), &pos,
                                                  sizeof(int32_t), cudaMemcpyHostToDevice, s));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(w.epoch_dev.data(), &ep,
                                                  sizeof(int32_t), cudaMemcpyHostToDevice, s));
            }
            for (int rank = 0; rank < 2; ++rank)
            {
                const int dev = tp_rank_dev(rank);
                Device(dev).set_current();
                tp_graphs[static_cast<size_t>(rank)]->launch(
                    ws[static_cast<size_t>(rank)]->stream.get());
            }
            for (int r = 0; r < 2; ++r)
                ws[static_cast<size_t>(r)]->stream.synchronize();
            int32_t i0 = 0, i1 = 0;
            float v0 = -INFINITY, v1 = -INFINITY;
            Device(opt.device0).set_current();
            LAJILAO_CUDA_CHECK(cudaMemcpy(&i0, ws[0]->argmax_idx.as<int32_t>(),
                                          sizeof(int32_t), cudaMemcpyDeviceToHost));
            LAJILAO_CUDA_CHECK(cudaMemcpy(&v0, ws[0]->argmax_val.as<float>(),
                                          sizeof(float), cudaMemcpyDeviceToHost));
            Device(opt.device1).set_current();
            LAJILAO_CUDA_CHECK(cudaMemcpy(&i1, ws[1]->argmax_idx.as<int32_t>(),
                                          sizeof(int32_t), cudaMemcpyDeviceToHost));
            LAJILAO_CUDA_CHECK(cudaMemcpy(&v1, ws[1]->argmax_val.as<float>(),
                                          sizeof(float), cudaMemcpyDeviceToHost));
            const int32_t g1 = i1 + kVocab / 2;
            last_argmax = (v1 > v0 || (v1 == v0 && g1 < i0)) ? g1 : i0;
            has_last_argmax = true;
            ++position;
            return compute_head ? last_argmax : -1;
        }

        void prefill_batched(const std::vector<int32_t> &tokens, bool want_last_logits,
                             const PrefillProgressCallback &on_progress)
        {
            const int total = static_cast<int>(tokens.size());
            const int max_T = std::min(prefill_chunk, opt.context);
            const int first_dev = layers[0].device;
            const int last_dev = last_device;
            pfws_for(first_dev, 1);
            if (opt.num_gpus == 2 && last_dev != first_dev)
                pfws_for(last_dev, 1);

            const bool can_pipeline = opt.num_gpus == 2 && peer_ok &&
                                      split_layer > 0 && split_layer < kLayers &&
                                      first_dev != last_dev &&
                                      static_cast<size_t>(total) * kHidden <= 128ull * 1024 * 1024;
            if (can_pipeline)
            {
                // Fill all embeddings up front (bounded by 512 MiB of floats).
                if (embed_batch_host.size() < static_cast<size_t>(total) * kHidden)
                    embed_batch_host.resize(static_cast<size_t>(total) * kHidden);
                for (int i = 0; i < total; ++i)
                {
                    const int32_t tok = tokens[static_cast<size_t>(i)];
                    if (tok < 0 || tok >= kVocab)
                        fail("token id out of range: " + std::to_string(tok));
                    host_dequant::dequant_row(
                        embed_quant,
                        embed_base + static_cast<size_t>(tok) * embed_row_bytes,
                        embed_batch_host.data() + static_cast<size_t>(i) * kHidden, kHidden);
                }
                const int num_chunks = (total + max_T - 1) / max_T;
                const int max_T_used = std::min(max_T, total);
                DeviceBuffer bnd[2] = {
                    DeviceBuffer(last_dev,
                                 static_cast<size_t>(max_T_used) * kHidden * sizeof(float)),
                    DeviceBuffer(last_dev,
                                 static_cast<size_t>(max_T_used) * kHidden * sizeof(float))};
                cudaEvent_t e0[2] = {nullptr, nullptr};
                cudaEvent_t e1[2] = {nullptr, nullptr};
                for (int i = 0; i < 2; ++i)
                {
                    Device(first_dev).set_current();
                    LAJILAO_CUDA_CHECK(
                        cudaEventCreateWithFlags(&e0[i], cudaEventDisableTiming));
                    Device(last_dev).set_current();
                    LAJILAO_CUDA_CHECK(
                        cudaEventCreateWithFlags(&e1[i], cudaEventDisableTiming));
                }
                PrefillWorkspace &pf0 = pfws_for(first_dev, max_T_used);
                PrefillWorkspace &pf1 = pfws_for(last_dev, max_T_used);
                DeviceWorkspace &dw0 = ws_for(first_dev);
                DeviceWorkspace &dw1 = ws_for(last_dev);
                position += total;
                std::atomic<bool> stop{false};
                std::exception_ptr gpu1_error;
                std::mutex sync_mu;
                std::condition_variable sync_cv;
                int produced[2] = {0, 0};
                std::thread t1(
                    [&]()
                    {
                        try
                        {
                            for (int c = 0; c < num_chunks; ++c)
                            {
                                if (stop.load())
                                    break;
                                const int slot = c & 1;
                                const int done_before = c * max_T;
                                const int T = std::min(max_T, total - done_before);
                                const int pos0 = static_cast<int>(position) - total + done_before;
                                {
                                    std::unique_lock<std::mutex> lk(sync_mu);
                                    sync_cv.wait(lk, [&]
                                                 { return produced[slot] > c / 2 || stop.load(); });
                                }
                                if (stop.load())
                                    break;
                                LAJILAO_CUDA_CHECK(cudaEventSynchronize(e0[slot]));
                                Device(last_dev).set_current();
                                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                                    pf1.h.data(), bnd[slot].data(),
                                    static_cast<size_t>(T) * kHidden * sizeof(float),
                                    cudaMemcpyDeviceToDevice, dw1.stream.get()));
                                LAJILAO_CUDA_CHECK(
                                    cudaEventRecord(e1[slot], dw1.stream.get()));
                                for (int l = split_layer; l < kLayers; ++l)
                                    forward_prefill_layer(l, T, pos0);
                            }
                        }
                        catch (...)
                        {
                            gpu1_error = std::current_exception();
                        }
                    });
                try
                {
                    for (int c = 0; c < num_chunks; ++c)
                    {
                        if (stop.load())
                            break;
                        const int slot = c & 1;
                        const int done_before = c * max_T;
                        const int T = std::min(max_T, total - done_before);
                        const int pos0 = static_cast<int>(position) - total + done_before;
                        if (c >= 2)
                            LAJILAO_CUDA_CHECK(cudaEventSynchronize(e1[slot]));
                        Device(first_dev).set_current();
                        pf0.h.copy_from_host(
                            embed_batch_host.data() +
                                static_cast<size_t>(done_before) * kHidden,
                            static_cast<size_t>(T) * kHidden * sizeof(float),
                            dw0.stream.get());
                        for (int l = 0; l < split_layer; ++l)
                            forward_prefill_layer(l, T, pos0);
                        Device(first_dev).set_current();
                        LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                            bnd[slot].data(), last_dev, pf0.h.data(), first_dev,
                            static_cast<size_t>(T) * kHidden * sizeof(float),
                            dw0.stream.get()));
                        LAJILAO_CUDA_CHECK(cudaEventRecord(e0[slot], dw0.stream.get()));
                        {
                            std::lock_guard<std::mutex> lk(sync_mu);
                            ++produced[slot];
                        }
                        sync_cv.notify_all();
                        if (on_progress)
                            on_progress(done_before + T, total);
                    }
                }
                catch (...)
                {
                    stop.store(true);
                    sync_cv.notify_all();
                    if (t1.joinable())
                        t1.join();
                    dw0.stream.synchronize();
                    dw1.stream.synchronize();
                    for (int i = 0; i < 2; ++i)
                    {
                        cudaEventDestroy(e0[i]);
                        cudaEventDestroy(e1[i]);
                    }
                    throw;
                }
                if (t1.joinable())
                    t1.join();
                for (int i = 0; i < 2; ++i)
                {
                    cudaEventDestroy(e0[i]);
                    cudaEventDestroy(e1[i]);
                }
                if (gpu1_error)
                    std::rethrow_exception(gpu1_error);
                if (want_last_logits)
                {
                    const int last_done = (num_chunks - 1) * max_T;
                    const int last_T = total - last_done;
                    const float *last_row =
                        pf1.h.as<float>() + static_cast<size_t>(last_T - 1) * kHidden;
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        dw1.h.as<float>(), last_row, kHidden * sizeof(float),
                        cudaMemcpyDeviceToDevice, dw1.stream.get()));
                    eval_head();
                }
                dw0.stream.synchronize();
                dw1.stream.synchronize();
                return;
            }

            if (embed_batch_host.size() < static_cast<size_t>(max_T) * kHidden)
                embed_batch_host.resize(static_cast<size_t>(max_T) * kHidden);

            int done = 0;
            while (done < total)
            {
                const int T = std::min(max_T, total - done);
                const int pos0 = position;
                for (int i = 0; i < T; ++i)
                {
                    const int32_t tok = tokens[static_cast<size_t>(done + i)];
                    if (tok < 0 || tok >= kVocab)
                        fail("token id out of range: " + std::to_string(tok));
                    host_dequant::dequant_row(
                        embed_quant,
                        embed_base + static_cast<size_t>(tok) * embed_row_bytes,
                        embed_batch_host.data() + static_cast<size_t>(i) * kHidden, kHidden);
                }
                const int fd = layers[0].device;
                PrefillWorkspace &first_pf = pfws_for(fd, T);
                first_pf.h.copy_from_host(embed_batch_host.data(),
                                          static_cast<size_t>(T) * kHidden * sizeof(float),
                                          ws_for(fd).stream.get());
                int cur_dev = fd;
                for (int l = 0; l < kLayers; ++l)
                {
                    if (layers[l].device != cur_dev)
                    {
                        copy_prefill_hidden(cur_dev, layers[l].device, T);
                        cur_dev = layers[l].device;
                    }
                    forward_prefill_layer(l, T, pos0);
                }
                if (want_last_logits)
                {
                    PrefillWorkspace &last_pf = pfws_for(last_device, T);
                    DeviceWorkspace &dw = ws_for(last_device);
                    cudaStream_t s = dw.stream.get();
                    const float *last_row =
                        last_pf.h.as<float>() + static_cast<size_t>(T - 1) * kHidden;
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(dw.h.as<float>(), last_row,
                                                       kHidden * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, s));
                    eval_head();
                }
                position += T;
                done += T;
                if (on_progress)
                    on_progress(done, total);
            }
        }

        Slab out_slab;
        const float *output_norm = nullptr;
        kernels::MatrixView output_weight;
        std::array<Slab, 2> tp_out_slab;
        std::array<const float *, 2> tp_output_norm{};
        std::array<kernels::MatrixView, 2> tp_output_weight;
        std::array<DeviceBuffer, 2> load_tmp;

        const uint8_t *embed_base = nullptr;
        size_t embed_row_bytes = 0;
        int embed_quant = 0;
        std::vector<float> embed_host;

        DeviceWorkspace &ws_for(int device)
        {
            if (ws[0] && ws[0]->device == device)
                return *ws[0];
            if (ws[1] && ws[1]->device == device)
                return *ws[1];
            fail("no workspace for device " + std::to_string(device));
        }

        int prefix_dev_slot(int dev) const { return dev == opt.device0 ? 0 : 1; }
        int prefix_slot_dev(int slot) const { return slot == 0 ? opt.device0 : opt.device1; }

        template <typename Fn>
        void for_each_mamba_state(Fn fn)
        {
            if (tp_mode)
            {
                for (int r = 0; r < 2; ++r)
                    for (int l = 0; l < kLayers; ++l)
                    {
                        LayerState &st =
                            tp_states[static_cast<size_t>(r)][static_cast<size_t>(l)];
                        if (st.mamba_state.data())
                            fn(st);
                    }
            }
            else
            {
                for (int l = 0; l < kLayers; ++l)
                    if (states[static_cast<size_t>(l)].mamba_state.data())
                        fn(states[static_cast<size_t>(l)]);
            }
        }

        void init_prefix_cache()
        {
            prefix_state_bytes = {0, 0};
            prefix_conv_bytes = {0, 0};
            prefix_logits_bytes = {0, 0};
            for_each_mamba_state([&](LayerState &st) {
                const int slot = prefix_dev_slot(st.device);
                prefix_state_bytes[static_cast<size_t>(slot)] += st.mamba_state.bytes();
                prefix_conv_bytes[static_cast<size_t>(slot)] += st.conv_hist.bytes();
            });
            for (int i = 0; i < 2; ++i)
                if (ws[static_cast<size_t>(i)] && ws[static_cast<size_t>(i)]->logits.data())
                {
                    const int slot = prefix_dev_slot(ws[static_cast<size_t>(i)]->device);
                    prefix_logits_bytes[static_cast<size_t>(slot)] =
                        ws[static_cast<size_t>(i)]->logits.bytes();
                }
        }

        void clear_prefix_snapshots()
        {
            for (auto &snap : prefix_snapshots)
            {
                snap.pos = -1;
                snap.stamp = 0;
                snap.has_logits = false;
                snap.has_argmax = false;
            }
            cache_tokens.clear();
        }

        void ensure_prefix_snapshot_buffers(PrefixSnapshot &snap, bool want_logits)
        {
            for (int slot = 0; slot < 2; ++slot)
            {
                const size_t si = static_cast<size_t>(slot);
                const int dev = prefix_slot_dev(slot);
                if (prefix_state_bytes[si] > 0 && !snap.mamba[si])
                    snap.mamba[si] = std::make_unique<DeviceBuffer>(dev, prefix_state_bytes[si]);
                if (prefix_conv_bytes[si] > 0 && !snap.conv[si])
                    snap.conv[si] = std::make_unique<DeviceBuffer>(dev, prefix_conv_bytes[si]);
                if (want_logits && prefix_logits_bytes[si] > 0 && !snap.logits[si])
                    snap.logits[si] = std::make_unique<DeviceBuffer>(dev, prefix_logits_bytes[si]);
            }
        }

        void capture_prefix_snapshot(bool save_logits)
        {
            if (position <= 0)
                return;
            int idx = -1;
            for (int i = 0; i < kPrefixSlots; ++i)
                if (prefix_snapshots[static_cast<size_t>(i)].pos == position)
                {
                    idx = i;
                    break;
                }
            if (idx < 0)
            {
                for (int i = 0; i < kPrefixSlots; ++i)
                    if (prefix_snapshots[static_cast<size_t>(i)].pos < 0)
                    {
                        idx = i;
                        break;
                    }
            }
            if (idx < 0)
            {
                idx = 0;
                for (int i = 1; i < kPrefixSlots; ++i)
                    if (prefix_snapshots[static_cast<size_t>(i)].stamp <
                        prefix_snapshots[static_cast<size_t>(idx)].stamp)
                        idx = i;
            }
            PrefixSnapshot &snap = prefix_snapshots[static_cast<size_t>(idx)];
            const bool save_argmax = save_logits && has_last_argmax;
            ensure_prefix_snapshot_buffers(snap, save_argmax);
            for (int slot = 0; slot < 2; ++slot)
            {
                const size_t si = static_cast<size_t>(slot);
                if (prefix_state_bytes[si] == 0 && prefix_conv_bytes[si] == 0 &&
                    !(save_argmax && snap.logits[si]))
                    continue;
                const int dev = prefix_slot_dev(slot);
                Device(dev).set_current();
                cudaStream_t stream = ws_for(dev).stream.get();
                size_t off_state = 0;
                size_t off_conv = 0;
                for_each_mamba_state([&](LayerState &st) {
                    if (prefix_dev_slot(st.device) != slot)
                        return;
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<uint8_t *>(snap.mamba[si]->data()) + off_state,
                        st.mamba_state.data(), st.mamba_state.bytes(),
                        cudaMemcpyDeviceToDevice, stream));
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<uint8_t *>(snap.conv[si]->data()) + off_conv,
                        st.conv_hist.data(), st.conv_hist.bytes(),
                        cudaMemcpyDeviceToDevice, stream));
                    off_state += st.mamba_state.bytes();
                    off_conv += st.conv_hist.bytes();
                });
                if (save_argmax && snap.logits[si])
                {
                    DeviceWorkspace &w = ws_for(dev);
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(snap.logits[si]->data(),
                                                       w.logits.data(), w.logits.bytes(),
                                                       cudaMemcpyDeviceToDevice, stream));
                }
                LAJILAO_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            snap.pos = position;
            snap.stamp = ++prefix_stamp;
            snap.has_logits = save_argmax;
            snap.has_argmax = save_argmax;
            snap.last_argmax = save_argmax ? last_argmax : 0;
        }

        void restore_prefix_snapshot(PrefixSnapshot &snap)
        {
            for (int slot = 0; slot < 2; ++slot)
            {
                const size_t si = static_cast<size_t>(slot);
                const int dev = prefix_slot_dev(slot);
                Device(dev).set_current();
                cudaStream_t stream = ws_for(dev).stream.get();
                size_t off_state = 0;
                size_t off_conv = 0;
                for_each_mamba_state([&](LayerState &st) {
                    if (prefix_dev_slot(st.device) != slot)
                        return;
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        st.mamba_state.data(),
                        static_cast<const uint8_t *>(snap.mamba[si]->data()) + off_state,
                        st.mamba_state.bytes(), cudaMemcpyDeviceToDevice, stream));
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        st.conv_hist.data(),
                        static_cast<const uint8_t *>(snap.conv[si]->data()) + off_conv,
                        st.conv_hist.bytes(), cudaMemcpyDeviceToDevice, stream));
                    off_state += st.mamba_state.bytes();
                    off_conv += st.conv_hist.bytes();
                });
                if (snap.has_logits && snap.logits[si])
                {
                    DeviceWorkspace &w = ws_for(dev);
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(w.logits.data(),
                                                       snap.logits[si]->data(),
                                                       w.logits.bytes(),
                                                       cudaMemcpyDeviceToDevice, stream));
                }
                LAJILAO_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            position = snap.pos;
            has_last_argmax = snap.has_logits && snap.has_argmax;
            if (has_last_argmax)
                last_argmax = snap.last_argmax;
            snap.stamp = ++prefix_stamp;
        }

        int prepare_prefix(const std::vector<int32_t> &tokens)
        {
            if (tokens.empty())
            {
                reset_state();
                return 0;
            }
            if (static_cast<int>(cache_tokens.size()) != position)
            {
                cache_tokens.clear();
                for (auto &snap : prefix_snapshots)
                    snap.pos = -1;
            }
            size_t common = 0;
            const size_t maxc = std::min(cache_tokens.size(), tokens.size());
            while (common < maxc &&
                   cache_tokens[common] == tokens[static_cast<size_t>(common)])
                ++common;
            const bool current_ok = position == static_cast<int>(cache_tokens.size()) &&
                                    common == cache_tokens.size();
            if (current_ok && common == tokens.size() && has_last_argmax)
                return static_cast<int>(common);
            int best = -1;
            for (int i = 0; i < kPrefixSlots; ++i)
            {
                const PrefixSnapshot &snap = prefix_snapshots[static_cast<size_t>(i)];
                if (snap.pos <= 0 || static_cast<size_t>(snap.pos) > common)
                    continue;
                if (static_cast<size_t>(snap.pos) == tokens.size() &&
                    !(snap.has_logits && snap.has_argmax))
                    continue;
                if (best < 0 ||
                    snap.pos > prefix_snapshots[static_cast<size_t>(best)].pos ||
                    (snap.pos == prefix_snapshots[static_cast<size_t>(best)].pos &&
                     snap.stamp > prefix_snapshots[static_cast<size_t>(best)].stamp))
                    best = i;
            }
            if (current_ok && common < tokens.size() &&
                (best < 0 || cache_tokens.size() >=
                                 static_cast<size_t>(prefix_snapshots[static_cast<size_t>(best)].pos)))
            {
                has_last_argmax = false;
                return static_cast<int>(cache_tokens.size());
            }
            if (best >= 0)
            {
                PrefixSnapshot &snap = prefix_snapshots[static_cast<size_t>(best)];
                const int reused = snap.pos;
                restore_prefix_snapshot(snap);
                cache_tokens.resize(static_cast<size_t>(reused));
                for (auto &other : prefix_snapshots)
                    if (other.pos > reused)
                        other.pos = -1;
                return reused;
            }
            reset_state();
            return 0;
        }

        explicit Impl(const Options &options) : opt(options)
        {
            if (const char *e = std::getenv("LAJILAO_CASCADE3_PREFILL_CHUNK"))
                if (e[0] != '\0' && std::atoi(e) > 0)
                    prefill_chunk = std::atoi(e);
            if (opt.num_gpus < 1 || opt.num_gpus > 2)
                fail("num_gpus must be 1 or 2");
            split_layer = opt.split_layer < 0 ? kLayers / 2 : opt.split_layer;
            if (split_layer < 0 || split_layer > kLayers)
                fail("split_layer out of range");
            if (opt.context <= 0)
                fail("context must be positive");
            last_device = opt.num_gpus == 2 && split_layer < kLayers ? opt.device1 : opt.device0;
            if (opt.num_gpus == 2 && opt.device0 == opt.device1)
                fail("device0 and device1 must differ");

            idx = gguf::load_gguf_index(opt.model_path);
            const auto arch = idx.text("general.architecture");
            if (!arch || *arch != "nemotron_h_moe")
                fail("unsupported architecture (expected nemotron_h_moe)");
            if (idx.u64("nemotron_h_moe.block_count") != kLayers ||
                idx.u64("nemotron_h_moe.embedding_length") != kHidden ||
                idx.u64("nemotron_h_moe.expert_count") != kExperts ||
                idx.u64("nemotron_h_moe.expert_used_count") != kTopK ||
                idx.u64("nemotron_h_moe.ssm.conv_kernel") != kMambaConv ||
                idx.u64("nemotron_h_moe.ssm.state_size") != kMambaState ||
                idx.u64("nemotron_h_moe.ssm.group_count") != kMambaGroups ||
                idx.u64("nemotron_h_moe.ssm.inner_size") != kMambaInner ||
                idx.u64("nemotron_h_moe.ssm.time_step_rank") != kMambaHeads ||
                idx.u64("nemotron_h_moe.attention.head_count") != kAttnHeads ||
                idx.u64("nemotron_h_moe.attention.key_length") != kAttnHeadDim ||
                idx.u64("nemotron_h_moe.attention.value_length") != kAttnHeadDim ||
                idx.u64("nemotron_h_moe.vocab_size") != kVocab)
                fail("unexpected hyperparameters (not Cascade-3 30B-A3B)");
            if (auto *v = idx.attribute("nemotron_h_moe.expert_weights_norm"))
                norm_topk_prob = v->as_bool();
            if (auto *v = idx.attribute("nemotron_h_moe.expert_weights_scale"))
                routed_scale = static_cast<float>(v->as_f64());

            file.open(opt.model_path);
            const uint8_t *base = file.data();

            const gguf::Tensor *embed = need_tensor(idx, "token_embd.weight", -1, {kHidden, kVocab});
            embed_quant = static_cast<int>(embed->type);
            if (embed_quant != kGGUFQ5_0 && embed_quant != kGGUFQ8_0 &&
                embed_quant != kGGUFQ4_K)
                fail("unsupported token_embd quant " +
                     std::string(gguf::quant_name(embed->type)));
            embed_base = base + idx.payload_offset + embed->offset;
            embed_row_bytes = static_cast<size_t>(embed->num_bytes) / static_cast<size_t>(kVocab);
            embed_host.resize(kHidden);

            need_tensor(idx, "output_norm.weight", 0, {kHidden});
            need_matrix_quant(idx, "output.weight", {kHidden, kVocab});

            if (opt.num_gpus == 2 && opt.device0 != opt.device1)
            {
                const bool a = Device(opt.device0).can_access_peer(opt.device1);
                const bool b = Device(opt.device1).can_access_peer(opt.device0);
                if (a && b)
                {
                    Device(opt.device0).enable_peer_access(opt.device1);
                    Device(opt.device1).enable_peer_access(opt.device0);
                    peer_ok = true;
                }
            }
            tp_mode = opt.tensor_parallel && opt.num_gpus == 2 &&
                      opt.device0 != opt.device1 && peer_ok;
            if (tp_mode)
                last_device = opt.device0;

            ws[0] = std::make_unique<DeviceWorkspace>(
                opt.device0, tp_mode ? true : (last_device == opt.device0), tp_mode);
            if (opt.num_gpus == 2)
                ws[1] = std::make_unique<DeviceWorkspace>(
                    opt.device1, tp_mode ? true : (last_device == opt.device1), tp_mode);

            layers.resize(kLayers);
            states.resize(kLayers);
            for (int l = 0; l < kLayers && !tp_mode; ++l)
            {
                const int device =
                    (opt.num_gpus == 2 && l >= split_layer) ? opt.device1 : opt.device0;
                const std::string p = "blk." + std::to_string(l) + ".";
                std::vector<std::string> names = {p + "attn_norm.weight"};
                const bool is_mamba = idx.tensor(p + "ssm_in.weight") != nullptr;
                const bool is_moe = idx.tensor(p + "ffn_gate_inp.weight") != nullptr;
                const bool is_attn = idx.tensor(p + "attn_q.weight") != nullptr;
                if (static_cast<int>(is_mamba) + static_cast<int>(is_moe) +
                        static_cast<int>(is_attn) != 1)
                    fail("layer " + std::to_string(l) + " has ambiguous layer type");

                LayerWeights &lw = layers[l];
                lw.device = device;
                if (is_mamba)
                {
                    lw.kind = LayerKind::Mamba;
                    need_matrix_quant(idx, p + "ssm_in.weight", {kHidden, kMambaProj});
                    need_tensor(idx, p + "ssm_conv1d.weight", 0, {kMambaConv, kMambaConvDim});
                    need_tensor(idx, p + "ssm_conv1d.bias", 0, {kMambaConvDim});
                    need_tensor(idx, p + "ssm_dt.bias", 0, {kMambaHeads});
                    need_tensor(idx, p + "ssm_a", 0, {1, kMambaHeads});
                    need_tensor(idx, p + "ssm_d", 0, {1, kMambaHeads});
                    need_tensor(idx, p + "ssm_norm.weight", 0, {kMambaInner / kMambaGroups,
                                                                   kMambaGroups});
                    need_matrix_quant(idx, p + "ssm_out.weight", {kMambaInner, kHidden});
                    names.insert(names.end(),
                                 {p + "ssm_in.weight", p + "ssm_conv1d.weight",
                                  p + "ssm_conv1d.bias", p + "ssm_dt.bias", p + "ssm_a",
                                  p + "ssm_d", p + "ssm_norm.weight", p + "ssm_out.weight"});
                    lw.slab = load_slab_packed(base, device, names);
                    lw.attn_norm = lw.slab.get_as<float>(p + "attn_norm.weight");
                    lw.ssm_in = make_view(lw.slab, p + "ssm_in.weight", kHidden, kMambaProj,
                                          1);
                    lw.ssm_conv_w = lw.slab.get_as<float>(p + "ssm_conv1d.weight");
                    lw.ssm_conv_b = lw.slab.get_as<float>(p + "ssm_conv1d.bias");
                    lw.ssm_dt_bias = lw.slab.get_as<float>(p + "ssm_dt.bias");
                    lw.ssm_a = lw.slab.get_as<float>(p + "ssm_a");
                    lw.ssm_d = lw.slab.get_as<float>(p + "ssm_d");
                    lw.ssm_norm = lw.slab.get_as<float>(p + "ssm_norm.weight");
                    lw.ssm_out = make_view(lw.slab, p + "ssm_out.weight", kMambaInner,
                                           kHidden, 1);

                    LayerState &st = states[l];
                    st.device = device;
                    st.mamba_state = DeviceBuffer(
                        device, static_cast<size_t>(kMambaHeads) * kMambaState *
                                    kMambaHeadDim * sizeof(float));
                    st.conv_hist =
                        DeviceBuffer(device, 3u * kMambaConvDim * sizeof(float));
                }
                else if (is_attn)
                {
                    lw.kind = LayerKind::Attn;
                    need_matrix_quant(idx, p + "attn_q.weight", {kHidden, kAttnDim});
                    need_matrix_quant(idx, p + "attn_k.weight", {kHidden, kKvDim});
                    need_matrix_quant(idx, p + "attn_v.weight", {kHidden, kKvDim});
                    need_matrix_quant(idx, p + "attn_output.weight", {kAttnDim, kHidden});
                    names.insert(names.end(),
                                 {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight",
                                  p + "attn_output.weight"});
                    lw.slab = load_slab_packed(base, device, names);
                    lw.attn_norm = lw.slab.get_as<float>(p + "attn_norm.weight");
                    lw.attn_q = make_view(lw.slab, p + "attn_q.weight", kHidden, kAttnDim,
                                          1);
                    lw.attn_k = make_view(lw.slab, p + "attn_k.weight", kHidden, kKvDim,
                                          1);
                    lw.attn_v = make_view(lw.slab, p + "attn_v.weight", kHidden, kKvDim,
                                          1);
                    lw.attn_output = make_view(lw.slab, p + "attn_output.weight", kAttnDim,
                                               kHidden, 1);

                    LayerState &st = states[l];
                    st.device = device;
                    const size_t kv_elems =
                        static_cast<size_t>(opt.context) * kKvDim;
                    st.k_cache = DeviceBuffer(device, kv_elems * sizeof(uint16_t));
                    st.v_cache = DeviceBuffer(device, kv_elems * sizeof(uint16_t));
                }
                else
                {
                    lw.kind = LayerKind::Moe;
                    need_tensor(idx, p + "exp_probs_b.bias", 0, {kExperts});
                    need_tensor(idx, p + "ffn_gate_inp.weight", 0, {kHidden, kExperts});
                    need_matrix_quant(idx, p + "ffn_up_exps.weight",
                                      {kHidden, kExpertFfn, kExperts});
                    need_matrix_quant(idx, p + "ffn_down_exps.weight",
                                      {kExpertFfn, kHidden, kExperts});
                    need_matrix_quant(idx, p + "ffn_up_shexp.weight",
                                      {kHidden, kSharedFfn});
                    need_matrix_quant(idx, p + "ffn_down_shexp.weight",
                                      {kSharedFfn, kHidden});
                    names.insert(names.end(),
                                 {p + "exp_probs_b.bias", p + "ffn_gate_inp.weight",
                                  p + "ffn_up_exps.weight", p + "ffn_down_exps.weight",
                                  p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight"});
                    lw.slab = load_slab_packed(base, device, names);
                    lw.attn_norm = lw.slab.get_as<float>(p + "attn_norm.weight");
                    lw.ffn_gate_inp = lw.slab.get_as<float>(p + "ffn_gate_inp.weight");
                    lw.exp_probs_b = lw.slab.get_as<float>(p + "exp_probs_b.bias");
                    lw.ffn_up_exps = make_view(lw.slab, p + "ffn_up_exps.weight", kHidden,
                                               kExpertFfn, kExperts);
                    lw.ffn_down_exps = make_view(lw.slab, p + "ffn_down_exps.weight",
                                                 kExpertFfn, kHidden, kExperts);
                    lw.ffn_up_shexp = make_view(lw.slab, p + "ffn_up_shexp.weight", kHidden,
                                                kSharedFfn, 1);
                    lw.ffn_down_shexp = make_view(lw.slab, p + "ffn_down_shexp.weight",
                                                  kSharedFfn, kHidden, 1);
                }
                last_device = device;
            }

            if (tp_mode)
            {
                load_tp_model(base);
            }
            else
            {
                out_slab = load_slab_packed(base, last_device,
                                            {"output_norm.weight", "output.weight"});
                output_norm = out_slab.get_as<float>("output_norm.weight");
                output_weight = make_view(out_slab, "output.weight", kHidden, kVocab, 1);
            }
            if (opt.num_gpus == 2 && !tp_mode)
                handoff = std::make_unique<Event>(layers[0].device);

            init_prefix_cache();
            reset_state();
            if (!tp_mode && opt.num_gpus == 2 && peer_ok && split_layer > 0 &&
                split_layer < kLayers && last_device != layers[0].device)
            {
                const int dev0 = layers[0].device;
                const int dev1 = last_device;
                pos_pin = std::make_unique<PinnedHostBuffer>(sizeof(int32_t));
                ws_for(dev0).stream.synchronize();
                ws_for(dev1).stream.synchronize();
                Device(dev0).set_current();
                graph0.begin_capture(ws_for(dev0).stream.get());
                for (int l = 0; l < split_layer; ++l)
                    forward_layer(l, 0, true);
                graph0.end_capture(ws_for(dev0).stream.get(), dev0);
                Device(dev1).set_current();
                graph1.begin_capture(ws_for(dev1).stream.get());
                for (int l = split_layer; l < kLayers; ++l)
                    forward_layer(l, 0, true);
                eval_head_enqueue();
                graph1.end_capture(ws_for(dev1).stream.get(), dev1);
                use_graph = true;
            }
            if (tp_mode)
            {
                for (int r = 0; r < 2; ++r)
                {
                    tp_fork_ev[static_cast<size_t>(r)].resize(kLayers);
                    tp_join_ev[static_cast<size_t>(r)].resize(kLayers);
                    tp_sig_ev[static_cast<size_t>(r)].resize(kLayers);
                    tp_sig_done_ev[static_cast<size_t>(r)].resize(kLayers);
                    for (int l = 0; l < kLayers; ++l)
                    {
                        tp_fork_ev[static_cast<size_t>(r)][static_cast<size_t>(l)] =
                            std::make_unique<Event>(tp_rank_dev(r));
                        tp_join_ev[static_cast<size_t>(r)][static_cast<size_t>(l)] =
                            std::make_unique<Event>(tp_rank_dev(r));
                        tp_sig_ev[static_cast<size_t>(r)][static_cast<size_t>(l)] =
                            std::make_unique<Event>(tp_rank_dev(r));
                        tp_sig_done_ev[static_cast<size_t>(r)][static_cast<size_t>(l)] =
                            std::make_unique<Event>(tp_rank_dev(r));
                    }
                    ws[static_cast<size_t>(r)]->router_counter.memset_zero(
                        ws[static_cast<size_t>(r)]->stream.get());
                    ws[static_cast<size_t>(r)]->stream.synchronize();
                }
                tp_route_pin = std::make_unique<PinnedHostBuffer>(
                    static_cast<size_t>(prefill_chunk) * kTopK *
                    (sizeof(int32_t) + sizeof(float)));
                tp_route_ev = std::make_unique<Event>(opt.device0);
                // Pre-allocate TP prefill workspaces and warm up cuBLAS during load.
                for (int r = 0; r < 2; ++r)
                {
                    const int dev = tp_rank_dev(r);
                    Device(dev).set_current();
                    PrefillWorkspace &pw =
                        pfws_for(dev, std::min(prefill_chunk, opt.context));
                    cudaStream_t s = ws[static_cast<size_t>(r)]->stream.get();
                    int ml = 0;
                    for (int l = 0; l < kLayers; ++l)
                        if (tp_layers[static_cast<size_t>(r)][static_cast<size_t>(l)].kind ==
                            LayerKind::Moe)
                        {
                            ml = l;
                            break;
                        }
                    const auto &lw = tp_layers[static_cast<size_t>(r)][static_cast<size_t>(ml)];
                    const float alpha = 1.0f, beta = 0.0f;
                    cublas_check(cublasSgemm(pw.handle, CUBLAS_OP_T, CUBLAS_OP_N, kExperts, 1,
                                             kHidden, &alpha, lw.ffn_gate_inp, kHidden,
                                             pw.xnorm.as<float>(), kHidden, &beta,
                                             pw.router_logits.as<float>(), kExperts),
                                 "cublasSgemm warmup");
                    LAJILAO_CUDA_CHECK(
                        cudaMemsetAsync(pw.w_scratch.data(), 0, 64 * 32 * 2, s));
                    LAJILAO_CUDA_CHECK(cudaMemsetAsync(pw.xnorm.data(), 0, 64 * 2, s));
                    gemm_f16_raw(pw, 64, 32, reinterpret_cast<uint16_t *>(pw.xnorm.data()),
                                 1, pw.proj_out.as<float>(), s);
                    ws[static_cast<size_t>(r)]->stream.synchronize();
                }
                capture_tp_graphs();
            }
            if (opt.verbose)
            {
                std::fprintf(stderr,
                             "Cascade-3 loaded: layers=%d split=%d gpus=%d peer=%s "
                             "context=%d\n",
                             kLayers, split_layer, opt.num_gpus, peer_ok ? "yes" : "host",
                             opt.context);
            }
        }

        void reset_state()
        {
            if (tp_mode)
            {
                for (int r = 0; r < 2; ++r)
                {
                    for (int l = 0; l < kLayers; ++l)
                    {
                        LayerState &st = tp_states[static_cast<size_t>(r)][static_cast<size_t>(l)];
                        if (st.mamba_state.data())
                            st.mamba_state.memset_zero(nullptr);
                        if (st.conv_hist.data())
                            st.conv_hist.memset_zero(nullptr);
                    }
                    ws[static_cast<size_t>(r)]->stream.synchronize();
                    ws[static_cast<size_t>(r)]->tp_flag.memset_zero(nullptr);
                    ws[static_cast<size_t>(r)]->epoch_dev.memset_zero(nullptr);
                    ws[static_cast<size_t>(r)]->router_counter.memset_zero(nullptr);
                    ws[static_cast<size_t>(r)]->stream.synchronize();
                }
                position = 0;
                tp_epoch = 0;
                has_last_argmax = false;
                clear_prefix_snapshots();
                return;
            }
            for (int l = 0; l < kLayers; ++l)
            {
                LayerState &st = states[l];
                if (!st.mamba_state.data() && !st.conv_hist.data())
                    continue;
                DeviceWorkspace &w = ws_for(st.device);
                if (st.mamba_state.data())
                    st.mamba_state.memset_zero(w.stream.get());
                if (st.conv_hist.data())
                    st.conv_hist.memset_zero(w.stream.get());
            }
            for (int i = 0; i < 2; ++i)
                if (ws[i])
                    ws[i]->stream.synchronize();
            position = 0;
            has_last_argmax = false;
            clear_prefix_snapshots();
        }

        void copy_hidden(int src_dev, int dst_dev)
        {
            if (src_dev == dst_dev)
                return;
            DeviceWorkspace &src = ws_for(src_dev);
            DeviceWorkspace &dst = ws_for(dst_dev);
            src.stream.synchronize();
            dst.stream.synchronize();
            if (peer_ok)
            {
                Device(dst_dev).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(dst.h.data(), dst_dev, src.h.data(),
                                                       src_dev, kHidden * sizeof(float),
                                                       dst.stream.get()));
            }
            else
            {
                std::vector<float> host(kHidden);
                Device(src_dev).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpy(host.data(), src.h.data(),
                                              kHidden * sizeof(float),
                                              cudaMemcpyDeviceToHost));
                Device(dst_dev).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpy(dst.h.data(), host.data(),
                                              kHidden * sizeof(float),
                                              cudaMemcpyHostToDevice));
            }
        }

        size_t tp_matrix_bytes(const gguf::Tensor &t, int experts, int n_rows_shard,
                               int K_shard) const
        {
            if (t.type == kGGUFQ5_0 || t.type == kGGUFQ8_0)
                return tp_packed_layout(static_cast<int>(t.type), experts, n_rows_shard,
                                        K_shard).total;
            return static_cast<size_t>(n_rows_shard) *
                   static_cast<size_t>(quant_row_bytes(static_cast<int>(t.type), K_shard));
        }

        void tp_fill_packed(uint8_t *dst, const gguf::Tensor &t, const uint8_t *base,
                            int device, int K_full, int K_shard, int N_full, int N_shard,
                            int experts, int mode, int row_start, int block_off,
                            const std::vector<int32_t> *row_map)
        {
            const int di = (ws[1] && ws[1]->device == device) ? 1 : 0;
            cudaStream_t stream = ws_for(device).stream.get();
            if (load_tmp[di].bytes() < t.num_bytes)
                load_tmp[di] = DeviceBuffer(device, static_cast<size_t>(t.num_bytes));
            Device(device).set_current();
            const uint8_t *src = base + idx.payload_offset + t.offset;
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(load_tmp[di].data(), src,
                                              static_cast<size_t>(t.num_bytes),
                                              cudaMemcpyHostToDevice, stream));
            const int nb_full = K_full / 32;
            const int nb_shard = K_shard / 32;
            const PackedLayout lay =
                tp_packed_layout(static_cast<int>(t.type), experts, N_shard, K_shard);
            std::unique_ptr<DeviceBuffer> mapd;
            const int32_t *map_ptr = nullptr;
            if (row_map)
            {
                mapd = std::make_unique<DeviceBuffer>(
                    device, row_map->size() * sizeof(int32_t));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(mapd->data(), row_map->data(),
                                                  row_map->size() * sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, stream));
                map_ptr = mapd->as<int32_t>();
            }
            if (t.type == kGGUFQ5_0)
            {
                kernels::repack_q5_0_shard_device(
                    load_tmp[di].data(), dst, dst + lay.off1, dst + lay.off2, N_full,
                    N_shard, nb_full, nb_shard, experts, mode, row_start, block_off,
                    map_ptr, device, stream);
            }
            else
            {
                kernels::repack_q8_0_shard_device(
                    load_tmp[di].data(), reinterpret_cast<int8_t *>(dst),
                    reinterpret_cast<uint16_t *>(dst + lay.off1), N_full, N_shard, nb_full,
                    nb_shard, experts, mode, row_start, block_off, map_ptr, device, stream);
            }
            LAJILAO_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        kernels::MatrixView make_tp_view(const Slab &slab, const std::string &name,
                                         int type, int K, int N, int experts) const
        {
            const gguf::Tensor *t = idx.tensor(name);
            if (!t)
                fail("missing tensor '" + name + "'");
            kernels::MatrixView m;
            m.quant = type;
            m.K = K;
            m.N = N;
            m.experts = experts;
            const uint8_t *base = static_cast<const uint8_t *>(slab.get(name));
            const int nb = K / 32;
            if (type == kGGUFQ5_0)
            {
                const PackedLayout lay = tp_packed_layout(type, experts, N, K);
                m.d = base;
                m.qh = base + lay.off1;
                m.qs = base + lay.off2;
                m.stride_d = static_cast<size_t>(N) * nb * 2u;
                m.stride_qh = static_cast<size_t>(N) * nb * 4u;
                m.stride_qs = static_cast<size_t>(N) * nb * 16u;
            }
            else if (type == kGGUFQ8_0)
            {
                const PackedLayout lay = tp_packed_layout(type, experts, N, K);
                m.q = reinterpret_cast<const int8_t *>(base);
                m.d8 = reinterpret_cast<const uint16_t *>(base + lay.off1);
                m.stride_q = static_cast<size_t>(N) * K;
                m.stride_d8 = static_cast<size_t>(N) * nb;
            }
            else
            {
                m.raw = base;
                m.stride_raw =
                    static_cast<size_t>(N) * quant_row_bytes(type, K);
            }
            return m;
        }

        void load_tp_layer_slab(const uint8_t *base, int l, int rank, int device)
        {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool is_mamba = idx.tensor(p + "ssm_in.weight") != nullptr;
            const bool is_moe = idx.tensor(p + "ffn_gate_inp.weight") != nullptr;
            const bool is_attn = idx.tensor(p + "attn_q.weight") != nullptr;
            if (static_cast<int>(is_mamba) + static_cast<int>(is_moe) +
                    static_cast<int>(is_attn) != 1)
                fail("layer " + std::to_string(l) + " has ambiguous layer type");
            LayerWeights &lw = tp_layers[static_cast<size_t>(rank)][static_cast<size_t>(l)];
            lw.device = device;

            std::vector<std::string> names;
            std::vector<size_t> sizes;
            auto add_region = [&](const std::string &nm, size_t bytes)
            {
                names.push_back(nm);
                sizes.push_back(bytes);
            };
            add_region(p + "attn_norm.weight", kHidden * sizeof(float));
            if (is_mamba)
            {
                lw.kind = LayerKind::Mamba;
                const gguf::Tensor *ssm_in = idx.tensor(p + "ssm_in.weight");
                const gguf::Tensor *ssm_out = idx.tensor(p + "ssm_out.weight");
                add_region(p + "ssm_in.weight",
                           tp_matrix_bytes(*ssm_in, 1, kMambaProj / 2, kHidden));
                add_region(p + "ssm_conv1d.weight",
                           static_cast<size_t>(kMambaConvDim / 2) * kMambaConv * 4u);
                add_region(p + "ssm_conv1d.bias",
                           static_cast<size_t>(kMambaConvDim / 2) * 4u);
                add_region(p + "ssm_dt.bias", static_cast<size_t>(kMambaHeads / 2) * 4u);
                add_region(p + "ssm_a", static_cast<size_t>(kMambaHeads / 2) * 4u);
                add_region(p + "ssm_d", static_cast<size_t>(kMambaHeads / 2) * 4u);
                add_region(p + "ssm_norm.weight",
                           static_cast<size_t>(kMambaInner) * 4u); // 8 groups*512 total
                add_region(p + "ssm_out.weight",
                           tp_matrix_bytes(*ssm_out, 1, kHidden, kMambaInner / 2));
            }
            else if (is_attn)
            {
                lw.kind = LayerKind::Attn;
                const gguf::Tensor *q = idx.tensor(p + "attn_q.weight");
                const gguf::Tensor *k = idx.tensor(p + "attn_k.weight");
                const gguf::Tensor *v = idx.tensor(p + "attn_v.weight");
                const gguf::Tensor *o = idx.tensor(p + "attn_output.weight");
                add_region(p + "attn_q.weight", tp_matrix_bytes(*q, 1, kAttnDim / 2, kHidden));
                add_region(p + "attn_k.weight", tp_matrix_bytes(*k, 1, kKvDim / 2, kHidden));
                add_region(p + "attn_v.weight", tp_matrix_bytes(*v, 1, kKvDim / 2, kHidden));
                add_region(p + "attn_output.weight",
                           tp_matrix_bytes(*o, 1, kHidden, kAttnDim / 2));
            }
            else
            {
                lw.kind = LayerKind::Moe;
                const gguf::Tensor *up_e = idx.tensor(p + "ffn_up_exps.weight");
                const gguf::Tensor *dn_e = idx.tensor(p + "ffn_down_exps.weight");
                const gguf::Tensor *up_s = idx.tensor(p + "ffn_up_shexp.weight");
                const gguf::Tensor *dn_s = idx.tensor(p + "ffn_down_shexp.weight");
                add_region(p + "exp_probs_b.bias", static_cast<size_t>(kExperts) * 4u);
                add_region(p + "ffn_gate_inp.weight",
                           static_cast<size_t>(kHidden) * kExperts * 4u);
                add_region(p + "ffn_up_exps.weight",
                           tp_matrix_bytes(*up_e, kExperts, kExpertFfn / 2, kHidden));
                add_region(p + "ffn_down_exps.weight",
                           tp_matrix_bytes(*dn_e, kExperts, kHidden, kExpertFfn / 2));
                add_region(p + "ffn_up_shexp.weight",
                           tp_matrix_bytes(*up_s, 1, kSharedFfn / 2, kHidden));
                add_region(p + "ffn_down_shexp.weight",
                           tp_matrix_bytes(*dn_s, 1, kHidden, kSharedFfn / 2));
            }

            Slab slab;
            std::vector<size_t> offsets;
            size_t cur = 0;
            for (size_t sz : sizes)
            {
                cur = (cur + 255u) & ~static_cast<size_t>(255u);
                offsets.push_back(cur);
                cur += sz;
            }
            cur = (cur + 255u) & ~static_cast<size_t>(255u);
            slab.buffer = std::make_unique<DeviceBuffer>(device, cur);
            Device(device).set_current();
            for (size_t i = 0; i < names.size(); ++i)
                slab.ptrs[names[i]] =
                    static_cast<uint8_t *>(slab.buffer->data()) + offsets[i];

            auto fill_copy = [&](const std::string &nm, const uint8_t *src, size_t bytes)
            {
                LAJILAO_CUDA_CHECK(cudaMemcpy(slab.get(nm), src, bytes,
                                              cudaMemcpyHostToDevice));
            };
            fill_copy(p + "attn_norm.weight",
                      base + idx.payload_offset + idx.tensor(p + "attn_norm.weight")->offset,
                      kHidden * sizeof(float));
            if (is_mamba)
            {
                // ssm_in: gather selected output rows into a compact packed matrix.
                std::vector<int32_t> map;
                map.reserve(kMambaProj / 2);
                const int r = rank;
                // local layout: z[2048] x[2048] B[512] C[512] dt[32]
                for (int i = 0; i < 2048; ++i)
                    map.push_back(r * 2048 + i); // z
                for (int i = 0; i < 2048; ++i)
                    map.push_back(4096 + r * 2048 + i); // x
                for (int i = 0; i < 512; ++i)
                    map.push_back(8192 + r * 512 + i); // B
                for (int i = 0; i < 512; ++i)
                    map.push_back(9216 + r * 512 + i); // C
                for (int i = 0; i < 32; ++i)
                    map.push_back(10240 + r * 32 + i); // dt
                const gguf::Tensor *t = idx.tensor(p + "ssm_in.weight");
                tp_fill_packed(static_cast<uint8_t *>(slab.get(p + "ssm_in.weight")), *t,
                               base, device, kHidden, kHidden, kMambaProj, kMambaProj / 2,
                               1, 1, 0, 0, &map);
                // conv weights/bias: select channel ranges for x, B, C.
                {
                    const gguf::Tensor *cw = idx.tensor(p + "ssm_conv1d.weight");
                    const gguf::Tensor *cb = idx.tensor(p + "ssm_conv1d.bias");
                    const uint8_t *wsrc = base + idx.payload_offset + cw->offset;
                    const uint8_t *bsrc = base + idx.payload_offset + cb->offset;
                    uint8_t *wd = static_cast<uint8_t *>(slab.get(p + "ssm_conv1d.weight"));
                    uint8_t *bd = static_cast<uint8_t *>(slab.get(p + "ssm_conv1d.bias"));
                    const int cx[3] = {r * 2048, 4096 + r * 512, 5120 + r * 512};
                    const int csz[3] = {2048, 512, 512};
                    int dst_ch = 0;
                    for (int part = 0; part < 3; ++part)
                    {
                        const size_t wbytes = static_cast<size_t>(csz[part]) * kMambaConv * 4u;
                        LAJILAO_CUDA_CHECK(cudaMemcpy(
                            wd + static_cast<size_t>(dst_ch) * kMambaConv * 4u,
                            wsrc + static_cast<size_t>(cx[part]) * kMambaConv * 4u, wbytes,
                            cudaMemcpyHostToDevice));
                        const size_t bbytes = static_cast<size_t>(csz[part]) * 4u;
                        LAJILAO_CUDA_CHECK(cudaMemcpy(
                            bd + static_cast<size_t>(dst_ch) * 4u,
                            bsrc + static_cast<size_t>(cx[part]) * 4u, bbytes,
                            cudaMemcpyHostToDevice));
                        dst_ch += csz[part];
                    }
                }
                for (const char *suf : {"ssm_dt.bias", "ssm_a", "ssm_d"})
                {
                    const std::string nm = p + suf;
                    const gguf::Tensor *t = idx.tensor(nm);
                    const uint8_t *src = base + idx.payload_offset + t->offset +
                                         static_cast<size_t>(rank * (kMambaHeads / 2)) * 4u;
                    fill_copy(nm, src, static_cast<size_t>(kMambaHeads / 2) * 4u);
                }
                {
                    const std::string nm = p + "ssm_norm.weight";
                    const gguf::Tensor *t = idx.tensor(nm);
                    const size_t grp_bytes =
                        static_cast<size_t>(kMambaInner / kMambaGroups) * 4u;
                    const uint8_t *src = base + idx.payload_offset + t->offset +
                                         static_cast<size_t>(rank * (kMambaGroups / 2)) *
                                             grp_bytes;
                    fill_copy(nm, src, grp_bytes * (kMambaGroups / 2));
                }
                {
                    const std::string nm = p + "ssm_out.weight";
                    const gguf::Tensor *t = idx.tensor(nm);
                    const uint8_t *src = base + idx.payload_offset + t->offset;
                    if (t->type == kGGUFQ5_0 || t->type == kGGUFQ8_0)
                    {
                        tp_fill_packed(static_cast<uint8_t *>(slab.get(nm)), *t, base,
                                       device, kMambaInner, kMambaInner / 2, kHidden,
                                       kHidden, 1, 2, 0,
                                       rank * ((kMambaInner / 2) / 32), nullptr);
                    }
                    else
                    {
                        const int row_full = quant_row_bytes(static_cast<int>(t->type),
                                                             kMambaInner);
                        const int row_sh = quant_row_bytes(static_cast<int>(t->type),
                                                           kMambaInner / 2);
                        Device(device).set_current();
                        LAJILAO_CUDA_CHECK(cudaMemcpy2D(
                            slab.get(nm), static_cast<size_t>(row_sh),
                            src + static_cast<size_t>(rank) * row_sh,
                            static_cast<size_t>(row_full),
                            static_cast<size_t>(row_sh), static_cast<size_t>(kHidden),
                            cudaMemcpyHostToDevice));
                    }
                }
            }
            else if (is_attn)
            {
                auto fill_row = [&](const std::string &nm, int K, int N_shard,
                                    int row_start)
                {
                    const gguf::Tensor *t = idx.tensor(nm);
                    tp_fill_packed(static_cast<uint8_t *>(slab.get(nm)), *t, base, device,
                                   K, K, t->dims[1], N_shard, 1, 0, row_start, 0, nullptr);
                };
                fill_row(p + "attn_q.weight", kHidden, kAttnDim / 2,
                         rank * (kAttnDim / 2));
                fill_row(p + "attn_k.weight", kHidden, kKvDim / 2, rank * (kKvDim / 2));
                fill_row(p + "attn_v.weight", kHidden, kKvDim / 2, rank * (kKvDim / 2));
                {
                    const std::string nm = p + "attn_output.weight";
                    const gguf::Tensor *t = idx.tensor(nm);
                    const int row_full = quant_row_bytes(static_cast<int>(t->type),
                                                         kAttnDim);
                    const int row_sh = quant_row_bytes(static_cast<int>(t->type),
                                                       kAttnDim / 2);
                    const uint8_t *src = base + idx.payload_offset + t->offset +
                                         static_cast<size_t>(rank) * row_sh;
                    Device(device).set_current();
                    LAJILAO_CUDA_CHECK(cudaMemcpy2D(
                        slab.get(nm), static_cast<size_t>(row_sh), src,
                        static_cast<size_t>(row_full), static_cast<size_t>(row_sh),
                        static_cast<size_t>(kHidden), cudaMemcpyHostToDevice));
                }
            }
            else
            {
                fill_copy(p + "exp_probs_b.bias",
                          base + idx.payload_offset +
                              idx.tensor(p + "exp_probs_b.bias")->offset,
                          static_cast<size_t>(kExperts) * 4u);
                fill_copy(p + "ffn_gate_inp.weight",
                          base + idx.payload_offset +
                              idx.tensor(p + "ffn_gate_inp.weight")->offset,
                          static_cast<size_t>(kHidden) * kExperts * 4u);
                {
                    const std::string nm = p + "ffn_up_exps.weight";
                    const gguf::Tensor *t = idx.tensor(nm);
                    tp_fill_packed(static_cast<uint8_t *>(slab.get(nm)), *t, base, device,
                                   kHidden, kHidden, kExpertFfn, kExpertFfn / 2, kExperts,
                                   0, rank * (kExpertFfn / 2), 0, nullptr);
                }
                {
                    const std::string nm = p + "ffn_down_exps.weight";
                    const gguf::Tensor *t = idx.tensor(nm);
                    tp_fill_packed(static_cast<uint8_t *>(slab.get(nm)), *t, base, device,
                                   kExpertFfn, kExpertFfn / 2, kHidden, kHidden, kExperts,
                                   2, 0, rank * ((kExpertFfn / 2) / 32), nullptr);
                }
                {
                    const std::string nm = p + "ffn_up_shexp.weight";
                    const gguf::Tensor *t = idx.tensor(nm);
                    tp_fill_packed(static_cast<uint8_t *>(slab.get(nm)), *t, base, device,
                                   kHidden, kHidden, kSharedFfn, kSharedFfn / 2, 1, 0,
                                   rank * (kSharedFfn / 2), 0, nullptr);
                }
                {
                    const std::string nm = p + "ffn_down_shexp.weight";
                    const gguf::Tensor *t = idx.tensor(nm);
                    tp_fill_packed(static_cast<uint8_t *>(slab.get(nm)), *t, base, device,
                                   kSharedFfn, kSharedFfn / 2, kHidden, kHidden, 1, 2, 0,
                                   rank * ((kSharedFfn / 2) / 32), nullptr);
                }
            }

            lw.slab = std::move(slab);
            const float *an = lw.slab.get_as<float>(p + "attn_norm.weight");
            lw.attn_norm = an;
            if (is_mamba)
            {
                lw.ssm_in = make_tp_view(lw.slab, p + "ssm_in.weight", kGGUFQ5_0, kHidden,
                                         kMambaProj / 2, 1);
                lw.ssm_conv_w = lw.slab.get_as<float>(p + "ssm_conv1d.weight");
                lw.ssm_conv_b = lw.slab.get_as<float>(p + "ssm_conv1d.bias");
                lw.ssm_dt_bias = lw.slab.get_as<float>(p + "ssm_dt.bias");
                lw.ssm_a = lw.slab.get_as<float>(p + "ssm_a");
                lw.ssm_d = lw.slab.get_as<float>(p + "ssm_d");
                lw.ssm_norm = lw.slab.get_as<float>(p + "ssm_norm.weight");
                const gguf::Tensor *ssm_out = idx.tensor(p + "ssm_out.weight");
                lw.ssm_out = make_tp_view(lw.slab, p + "ssm_out.weight",
                                          static_cast<int>(ssm_out->type),
                                          kMambaInner / 2, kHidden, 1);
            }
            else if (is_attn)
            {
                const gguf::Tensor *q = idx.tensor(p + "attn_q.weight");
                const gguf::Tensor *k = idx.tensor(p + "attn_k.weight");
                const gguf::Tensor *v = idx.tensor(p + "attn_v.weight");
                const gguf::Tensor *o = idx.tensor(p + "attn_output.weight");
                lw.attn_q = make_tp_view(lw.slab, p + "attn_q.weight",
                                         static_cast<int>(q->type), kHidden, kAttnDim / 2,
                                         1);
                lw.attn_k = make_tp_view(lw.slab, p + "attn_k.weight",
                                         static_cast<int>(k->type), kHidden, kKvDim / 2, 1);
                lw.attn_v = make_tp_view(lw.slab, p + "attn_v.weight",
                                         static_cast<int>(v->type), kHidden, kKvDim / 2, 1);
                lw.attn_output = make_tp_view(lw.slab, p + "attn_output.weight",
                                              static_cast<int>(o->type), kAttnDim / 2,
                                              kHidden, 1);
            }
            else
            {
                lw.ffn_gate_inp = lw.slab.get_as<float>(p + "ffn_gate_inp.weight");
                lw.exp_probs_b = lw.slab.get_as<float>(p + "exp_probs_b.bias");
                const gguf::Tensor *up_e = idx.tensor(p + "ffn_up_exps.weight");
                const gguf::Tensor *dn_e = idx.tensor(p + "ffn_down_exps.weight");
                const gguf::Tensor *up_s = idx.tensor(p + "ffn_up_shexp.weight");
                const gguf::Tensor *dn_s = idx.tensor(p + "ffn_down_shexp.weight");
                lw.ffn_up_exps = make_tp_view(
                    lw.slab, p + "ffn_up_exps.weight", static_cast<int>(up_e->type),
                    kHidden, kExpertFfn / 2, kExperts);
                lw.ffn_down_exps = make_tp_view(
                    lw.slab, p + "ffn_down_exps.weight", static_cast<int>(dn_e->type),
                    kExpertFfn / 2, kHidden, kExperts);
                lw.ffn_up_shexp = make_tp_view(
                    lw.slab, p + "ffn_up_shexp.weight", static_cast<int>(up_s->type),
                    kHidden, kSharedFfn / 2, 1);
                lw.ffn_down_shexp = make_tp_view(
                    lw.slab, p + "ffn_down_shexp.weight", static_cast<int>(dn_s->type),
                    kSharedFfn / 2, kHidden, 1);
            }
        }

        void load_tp_model(const uint8_t *base)
        {
            for (int r = 0; r < 2; ++r)
            {
                tp_layers[static_cast<size_t>(r)].resize(kLayers);
                tp_states[static_cast<size_t>(r)].resize(kLayers);
                const int device = tp_rank_dev(r);
                for (int l = 0; l < kLayers; ++l)
                {
                    load_tp_layer_slab(base, l, r, device);
                    const LayerWeights &lw =
                        tp_layers[static_cast<size_t>(r)][static_cast<size_t>(l)];
                    LayerState &st =
                        tp_states[static_cast<size_t>(r)][static_cast<size_t>(l)];
                    st.device = device;
                    if (lw.kind == LayerKind::Mamba)
                    {
                        st.mamba_state = DeviceBuffer(
                            device, static_cast<size_t>(kMambaHeads / 2) * kMambaState *
                                        kMambaHeadDim * sizeof(float));
                        st.conv_hist =
                            DeviceBuffer(device, 3u * (kMambaConvDim / 2) * sizeof(float));
                    }
                    else if (lw.kind == LayerKind::Attn)
                    {
                        const size_t kv_elems =
                            static_cast<size_t>(opt.context) * (kKvDim / 2);
                        st.k_cache = DeviceBuffer(device, kv_elems * sizeof(uint16_t));
                        st.v_cache = DeviceBuffer(device, kv_elems * sizeof(uint16_t));
                    }
                }
                // Output layer: replicated norm + row-sharded Q8_0 head.
                Slab slab;
                const gguf::Tensor *on = idx.tensor("output_norm.weight");
                const gguf::Tensor *ow = idx.tensor("output.weight");
                const size_t on_bytes = static_cast<size_t>(kHidden) * 4u;
                const size_t ow_bytes =
                    tp_matrix_bytes(*ow, 1, kVocab / 2, kHidden);
                const size_t off_ow = (on_bytes + 255u) & ~static_cast<size_t>(255u);
                const size_t total = (off_ow + ow_bytes + 255u) & ~static_cast<size_t>(255u);
                slab.buffer = std::make_unique<DeviceBuffer>(device, total);
                Device(device).set_current();
                void *p_on = slab.buffer->data();
                void *p_ow = static_cast<uint8_t *>(slab.buffer->data()) + off_ow;
                slab.ptrs["output_norm.weight"] = p_on;
                slab.ptrs["output.weight"] = p_ow;
                LAJILAO_CUDA_CHECK(cudaMemcpy(
                    p_on, base + idx.payload_offset + on->offset, on_bytes,
                    cudaMemcpyHostToDevice));
                tp_fill_packed(static_cast<uint8_t *>(p_ow), *ow, base, device, kHidden,
                               kHidden, kVocab, kVocab / 2, 1, 0, r * (kVocab / 2), 0,
                               nullptr);
                tp_out_slab[static_cast<size_t>(r)] = std::move(slab);
                tp_output_norm[static_cast<size_t>(r)] =
                    tp_out_slab[static_cast<size_t>(r)].get_as<float>("output_norm.weight");
                tp_output_weight[static_cast<size_t>(r)] = make_tp_view(
                    tp_out_slab[static_cast<size_t>(r)], "output.weight",
                    static_cast<int>(ow->type), kHidden, kVocab / 2, 1);
            }
            for (auto &b : load_tmp)
                b = DeviceBuffer();
        }

        Slab load_slab_packed(const uint8_t *base, int device,
                              const std::vector<std::string> &names)
        {
            Slab slab;
            std::vector<const gguf::Tensor *> tensors;
            std::vector<size_t> offsets;
            size_t cur = 0;
            for (const std::string &name : names)
            {
                const gguf::Tensor *t = idx.tensor(name);
                if (!t)
                    fail("missing tensor '" + name + "'");
                cur = (cur + 255u) & ~static_cast<size_t>(255u);
                offsets.push_back(cur);
                tensors.push_back(t);
                cur += slab_region_bytes(*t);
            }
            cur = (cur + 255u) & ~static_cast<size_t>(255u);
            slab.buffer = std::make_unique<DeviceBuffer>(device, cur);
            Device(device).set_current();
            const int di = (ws[1] && ws[1]->device == device) ? 1 : 0;
            cudaStream_t stream = ws_for(device).stream.get();
            for (size_t i = 0; i < names.size(); ++i)
            {
                uint8_t *dst = static_cast<uint8_t *>(slab.buffer->data()) + offsets[i];
                const gguf::Tensor *t = tensors[i];
                const uint8_t *src = base + idx.payload_offset + t->offset;
                const PackedLayout layout = packed_layout(*t);
                if (layout.packed)
                {
                    if (load_tmp[di].bytes() < t->num_bytes)
                        load_tmp[di] = DeviceBuffer(device, static_cast<size_t>(t->num_bytes));
                    Device(device).set_current();
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                        load_tmp[di].data(), src, static_cast<size_t>(t->num_bytes),
                        cudaMemcpyHostToDevice, stream));
                    if (t->type == kGGUFQ5_0)
                        kernels::repack_q5_0_device(load_tmp[di].data(), dst, dst + layout.off1,
                                                    dst + layout.off2, layout.nblocks, device,
                                                    stream);
                    else
                        kernels::repack_q8_0_device(
                            load_tmp[di].data(), reinterpret_cast<int8_t *>(dst),
                            reinterpret_cast<uint16_t *>(dst + layout.off1), layout.nblocks,
                            device, stream);
                    LAJILAO_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                else
                {
                    Device(device).set_current();
                    LAJILAO_CUDA_CHECK(cudaMemcpy(dst, src,
                                                  static_cast<size_t>(t->num_bytes),
                                                  cudaMemcpyHostToDevice));
                }
                slab.ptrs[names[i]] = dst;
            }
            return slab;
        }

        kernels::MatrixView make_view(const Slab &slab, const std::string &name, int K, int N,
                                      int experts) const
        {
            const gguf::Tensor *t = idx.tensor(name);
            if (!t)
                fail("missing tensor '" + name + "'");
            kernels::MatrixView m;
            m.quant = static_cast<int>(t->type);
            m.K = K;
            m.N = N;
            m.experts = experts;
            const uint8_t *base = static_cast<const uint8_t *>(slab.get(name));
            const PackedLayout layout = packed_layout(*t);
            const int nb = K / 32;
            if (m.quant == kGGUFQ5_0)
            {
                m.d = base;
                m.qh = base + layout.off1;
                m.qs = base + layout.off2;
                m.stride_d = static_cast<size_t>(N) * nb * 2u;
                m.stride_qh = static_cast<size_t>(N) * nb * 4u;
                m.stride_qs = static_cast<size_t>(N) * nb * 16u;
            }
            else if (m.quant == kGGUFQ8_0)
            {
                m.q = reinterpret_cast<const int8_t *>(base);
                m.d8 = reinterpret_cast<const uint16_t *>(base + layout.off1);
                m.stride_q = static_cast<size_t>(N) * K;
                m.stride_d8 = static_cast<size_t>(N) * nb;
            }
            else
            {
                m.raw = base;
                m.stride_raw = static_cast<size_t>(N) * quant_row_bytes(m.quant, K);
            }
            return m;
        }

        void forward_layer(int l, int pos, bool pos_from_dev = false)
        {
            LayerWeights &lw = layers[l];
            LayerState &st = states[l];
            DeviceWorkspace &w = ws_for(lw.device);
            const int dev = lw.device;
            cudaStream_t s = w.stream.get();
            Q81 *xq = w.xq.as<Q81>();
            float *h = w.h.as<float>();
            float *xnorm = w.xnorm.as<float>();
            float *proj_out = w.proj_out.as<float>();

            kernels::rmsnorm_quant_q8_1(h, lw.attn_norm, xnorm, xq, kHidden, kEps, dev, s);

            if (lw.kind == LayerKind::Mamba)
            {
                float *proj = w.proj.as<float>();
                kernels::gemv_matrix(lw.ssm_in, xq, proj, dev, s);
                kernels::mamba_conv_step(proj + kMambaInner, lw.ssm_conv_w, lw.ssm_conv_b,
                                         st.conv_hist.as<float>(), w.conv_out.as<float>(),
                                         kMambaConvDim, dev, s);
                kernels::mamba_ssm_step(w.conv_out.as<float>(), proj, proj + kMambaProj - kMambaHeads,
                                        lw.ssm_dt_bias, lw.ssm_a, lw.ssm_d,
                                        st.mamba_state.as<float>(), w.yraw.as<float>(), dev, s);
                kernels::mamba_gated_norm_q8_1(w.yraw.as<float>(), proj, lw.ssm_norm,
                                               w.q8_4096.as<Q81>(),
                                               kMambaInner / kMambaGroups, kMambaGroups,
                                               kEps, dev, s);
                if (!kernels::gemv_matrix_add(lw.ssm_out, w.q8_4096.as<Q81>(), h, dev, s))
                {
                    kernels::gemv_matrix(lw.ssm_out, w.q8_4096.as<Q81>(), proj_out, dev, s);
                    kernels::residual_add(h, proj_out, kHidden, dev, s);
                }
            }
            else if (lw.kind == LayerKind::Attn)
            {
                kernels::gemv_matrix(lw.attn_q, xq, w.qbuf.as<float>(), dev, s);
                kernels::gemv_matrix(lw.attn_k, xq, w.kraw.as<float>(), dev, s);
                kernels::gemv_matrix(lw.attn_v, xq, w.vraw.as<float>(), dev, s);
                if (pos_from_dev)
                {
                    const int32_t *pdev = w.pos_dev.as<int32_t>();
                    kernels::attn_write_kv_half(w.kraw.as<float>(), w.vraw.as<float>(),
                                                st.k_cache.data(), st.v_cache.data(), pdev,
                                                0, dev, s);
                    kernels::attn_attend_nope_split_half(
                        w.qbuf.as<float>(), st.k_cache.data(), st.v_cache.data(), pdev, 0,
                        w.attn_partial.as<float>(), w.attn_out.as<float>(), dev, s);
                }
                else
                {
                    kernels::attn_write_kv_half(w.kraw.as<float>(), w.vraw.as<float>(),
                                                st.k_cache.data(), st.v_cache.data(), nullptr,
                                                pos, dev, s);
                    kernels::attn_attend_nope_split_half(
                        w.qbuf.as<float>(), st.k_cache.data(), st.v_cache.data(), nullptr,
                        pos, w.attn_partial.as<float>(), w.attn_out.as<float>(), dev, s);
                }
                qk::quantize_q8_1(w.attn_out.as<float>(), w.q8_4096.as<Q81>(), kAttnDim, dev,
                                  s);
                kernels::gemv_matrix(lw.attn_output, w.q8_4096.as<Q81>(), proj_out, dev, s);
                kernels::residual_add(h, proj_out, kHidden, dev, s);
            }
            else
            {
                kernels::router_logits_f32(lw.ffn_gate_inp, xnorm,
                                           w.router_logits.as<float>(), kHidden, kExperts, dev,
                                           s);
                kernels::router_topk(w.router_logits.as<float>(), lw.exp_probs_b, kExperts,
                                     kTopK, routed_scale, norm_topk_prob ? 1 : 0,
                                     w.ids.as<int32_t>(), w.wts.as<float>(), dev, s);

                kernels::gemv_matrix(lw.ffn_up_shexp, xq, w.shared_up.as<float>(), dev, s);
                kernels::relu2_quant_q8_1(w.shared_up.as<float>(),
                                          w.q8_shared.as<Q81>(), kSharedFfn, dev, s);
                kernels::gemv_matrix(lw.ffn_down_shexp, w.q8_shared.as<Q81>(),
                                     w.shared_out.as<float>(), dev, s);

                kernels::moe_expert_up_matrix(lw.ffn_up_exps, xq, w.ids.as<int32_t>(),
                                              w.expert_up.as<float>(), kTopK, dev, s);
                kernels::relu2_quant_q8_1(w.expert_up.as<float>(),
                                          w.q8_expert.as<Q81>(), kTopK * kExpertFfn, dev, s);
                kernels::moe_expert_down_matrix_add(
                    lw.ffn_down_exps, w.q8_expert.as<Q81>(), w.ids.as<int32_t>(),
                    w.wts.as<float>(), w.shared_out.as<float>(), h, kTopK, dev, s);
            }
        }

        void eval_head_enqueue()
        {
            const int dev = last_device;
            DeviceWorkspace &w = ws_for(dev);
            cudaStream_t s = w.stream.get();
            kernels::rmsnorm_quant_q8_1(w.h.as<float>(), output_norm, w.xnorm.as<float>(),
                                        w.xq.as<Q81>(), kHidden, kEps, dev, s);
            kernels::gemv_matrix(output_weight, w.xq.as<Q81>(), w.logits.as<float>(), dev, s);
            qk::argmax_f32(w.logits.as<float>(), kVocab, w.argmax_idx.as<int32_t>(), dev, s);
        }

        int32_t eval_head()
        {
            const int dev = last_device;
            DeviceWorkspace &w = ws_for(dev);
            eval_head_enqueue();
            int32_t idx_host = 0;
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(&idx_host, w.argmax_idx.as<int32_t>(),
                                               sizeof(int32_t), cudaMemcpyDeviceToHost,
                                               w.stream.get()));
            w.stream.synchronize();
            last_argmax = idx_host;
            has_last_argmax = true;
            return idx_host;
        }

        int32_t forward_embedding(const float *host_embedding, bool compute_head)
        {
            if (tp_mode)
                return forward_embedding_tp(host_embedding, compute_head);
            if (position >= opt.context)
                fail("context limit reached");
            const int first_dev = layers[0].device;
            DeviceWorkspace &first = ws_for(first_dev);
            if (use_graph && compute_head)
            {
                DeviceWorkspace &lastw = ws_for(last_device);
                first.h.copy_from_host(host_embedding, kHidden * sizeof(float),
                                       first.stream.get());
                *static_cast<int32_t *>(pos_pin->data()) = position;
                Device(first_dev).set_current();
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    first.pos_dev.data(), pos_pin->data(), sizeof(int32_t),
                    cudaMemcpyHostToDevice, first.stream.get()));
                graph0.launch(first.stream.get());
                handoff->record(first.stream.get());
                Device(last_device).set_current();
                cudaStream_t s1 = lastw.stream.get();
                LAJILAO_CUDA_CHECK(cudaStreamWaitEvent(s1, handoff->get(), 0));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    lastw.pos_dev.data(), pos_pin->data(), sizeof(int32_t),
                    cudaMemcpyHostToDevice, s1));
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                    lastw.h.data(), last_device, first.h.data(), first_dev,
                    kHidden * sizeof(float), s1));
                graph1.launch(s1);
                int32_t result = 0;
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(&result, lastw.argmax_idx.as<int32_t>(),
                                                   sizeof(int32_t), cudaMemcpyDeviceToHost,
                                                   s1));
                lastw.stream.synchronize();
                last_argmax = result;
                has_last_argmax = true;
                ++position;
                return result;
            }
            first.h.copy_from_host(host_embedding, kHidden * sizeof(float),
                                   first.stream.get());
            int cur_dev = first_dev;
            for (int l = 0; l < kLayers; ++l)
            {
                const int dev = layers[l].device;
                if (dev != cur_dev)
                {
                    if (opt.num_gpus == 2 && peer_ok && handoff)
                    {
                        DeviceWorkspace &src = ws_for(cur_dev);
                        DeviceWorkspace &dst = ws_for(dev);
                        Device(cur_dev).set_current();
                        handoff->record(src.stream.get());
                        Device(dev).set_current();
                        LAJILAO_CUDA_CHECK(
                            cudaStreamWaitEvent(dst.stream.get(), handoff->get(), 0));
                        LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                            dst.h.data(), dev, src.h.data(), cur_dev,
                            kHidden * sizeof(float), dst.stream.get()));
                    }
                    else
                    {
                        copy_hidden(cur_dev, dev);
                    }
                    cur_dev = dev;
                }
                forward_layer(l, position);
            }
            const int32_t result = compute_head ? eval_head() : -1;
            ++position;
            return result;
        }

        int32_t forward_token(int32_t token_id, bool compute_head)
        {
            if (token_id < 0 || token_id >= kVocab)
                fail("token id out of range: " + std::to_string(token_id));
            host_dequant::dequant_row(
                embed_quant,
                embed_base + static_cast<size_t>(token_id) * embed_row_bytes,
                embed_host.data(), kHidden);
            return forward_embedding(embed_host.data(), compute_head);
        }
    };

    Model::Model(const Options &options) : impl_(std::make_unique<Impl>(options)) {}
    Model::~Model() = default;

    int Model::vocab_size() const { return kVocab; }
    int Model::n_layers() const { return kLayers; }
    int Model::context() const { return impl_->opt.context; }

    void Model::reset() { impl_->reset_state(); }

    int Model::prepare_prefix(const std::vector<int32_t> &tokens)
    {
        return impl_->prepare_prefix(tokens);
    }

    void Model::prefill(const std::vector<int32_t> &tokens, bool want_last_logits,
                        const PrefillProgressCallback &on_progress)
    {
        const int old_pos = impl_->position;
        if (impl_->tp_mode)
            impl_->prefill_tp(tokens, want_last_logits, on_progress);
        else
            impl_->prefill_batched(tokens, want_last_logits, on_progress);
        if (static_cast<int>(impl_->cache_tokens.size()) == old_pos)
            impl_->cache_tokens.insert(impl_->cache_tokens.end(), tokens.begin(), tokens.end());
        else
            impl_->cache_tokens.clear();
        impl_->capture_prefix_snapshot(want_last_logits);
    }

    int32_t Model::forward_token(int32_t token_id, bool compute_head)
    {
        const int32_t out = impl_->forward_token(token_id, compute_head);
        if (static_cast<int>(impl_->cache_tokens.size()) == impl_->position - 1)
            impl_->cache_tokens.push_back(token_id);
        else
            impl_->cache_tokens.clear();
        return out;
    }

    int32_t Model::forward_embedding(const float *embedding, bool compute_head)
    {
        const int32_t out = impl_->forward_embedding(embedding, compute_head);
        impl_->cache_tokens.clear();
        for (auto &snap : impl_->prefix_snapshots)
            snap.pos = -1;
        return out;
    }

    std::vector<int32_t> Model::generate(const std::vector<int32_t> &prompt, int max_new)
    {
        std::vector<int32_t> out;
        if (max_new <= 0)
            return out;
        reset();
        prefill(prompt, true);
        int32_t token = last_argmax();
        out.push_back(token);
        for (int i = 1; i < max_new; ++i)
        {
            token = forward_token(token, true);
            out.push_back(token);
        }
        return out;
    }

    int32_t Model::last_argmax() const
    {
        if (!impl_->has_last_argmax)
            fail("no logits computed yet");
        return impl_->last_argmax;
    }

    int32_t Model::sample_last(float temperature, float top_p, uint64_t seed, int top_k)
    {
        if (temperature <= 0.0f)
            return last_argmax();
        std::vector<float> logits = copy_last_logits();
        const int n = static_cast<int>(logits.size());
        std::vector<int32_t> order(static_cast<size_t>(n));
        std::iota(order.begin(), order.end(), 0);
        const int k = (top_k > 0 && top_k < n) ? top_k : n;
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int32_t a, int32_t b) {
                              if (logits[a] != logits[b])
                                  return logits[a] > logits[b];
                              return a < b;
                          });
        const float inv_temp = 1.0f / temperature;
        float max_logit = logits[order[0]] * inv_temp;
        std::vector<float> probs(static_cast<size_t>(k));
        double sum = 0.0;
        for (int i = 0; i < k; ++i)
        {
            const float p = std::exp(logits[order[i]] * inv_temp - max_logit);
            probs[static_cast<size_t>(i)] = p;
            sum += p;
        }
        const float p_limit = top_p > 0.0f ? top_p : 1.0f;
        double acc = 0.0;
        int cutoff = k;
        for (int i = 0; i < k; ++i)
        {
            acc += probs[static_cast<size_t>(i)] / sum;
            if (acc >= p_limit)
            {
                cutoff = i + 1;
                break;
            }
        }
        double keep = 0.0;
        for (int i = 0; i < cutoff; ++i)
            keep += probs[static_cast<size_t>(i)];
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        const double target = dist(rng) * keep;
        double cdf = 0.0;
        for (int i = 0; i < cutoff; ++i)
        {
            cdf += probs[static_cast<size_t>(i)];
            if (cdf >= target)
                return order[static_cast<size_t>(i)];
        }
        return order[static_cast<size_t>(cutoff - 1)];
    }

    std::vector<float> Model::copy_last_logits() const
    {
        std::vector<float> out(kVocab);
        if (impl_->tp_mode)
        {
            for (int r = 0; r < 2; ++r)
                impl_->ws[static_cast<size_t>(r)]->stream.synchronize();
            Device(impl_->opt.device0).set_current();
            LAJILAO_CUDA_CHECK(cudaMemcpy(
                out.data(), impl_->ws[0]->logits.data(),
                static_cast<size_t>(kVocab / 2) * sizeof(float),
                cudaMemcpyDeviceToHost));
            Device(impl_->opt.device1).set_current();
            LAJILAO_CUDA_CHECK(cudaMemcpy(
                out.data() + kVocab / 2, impl_->ws[1]->logits.data(),
                static_cast<size_t>(kVocab / 2) * sizeof(float),
                cudaMemcpyDeviceToHost));
            return out;
        }
        DeviceWorkspace &w = impl_->ws_for(impl_->last_device);
        w.stream.synchronize();
        w.logits.copy_to_host(out.data(), out.size() * sizeof(float));
        return out;
    }

    std::vector<float> Model::copy_last_hidden() const
    {
        DeviceWorkspace &w = impl_->ws_for(impl_->last_device);
        w.stream.synchronize();
        std::vector<float> out(kHidden);
        w.xnorm.copy_to_host(out.data(), out.size() * sizeof(float));
        return out;
    }

    int Model::position() const { return impl_->position; }

} // namespace lajilao::models::cascade3
