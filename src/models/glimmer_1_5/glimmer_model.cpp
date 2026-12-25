#include "lajilao/models/glimmer_1_5/glimmer.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/mmap_file.hpp"
#include "lajilao/core/tokenizer.hpp"
#include "glimmer_internal.hpp"

// 优化版 Glimmer 1.5 模型实现：权重加载、双卡流水线、批量 prefill 与 DFlash2 调度。
// Optimized Glimmer 1.5 implementation: weight loading, dual-GPU pipeline, batched
// prefill, and DFlash2 scheduling.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace lajilao::models::glimmer_1_5
{
    namespace
    {

        void cublas_check(cublasStatus_t st, const char *expr, const char *file, int line)
        {
            if (st == CUBLAS_STATUS_SUCCESS)
                return;
            std::ostringstream msg;
            msg << "cuBLAS error at " << file << ':' << line << " in '" << expr
                << "': status=" << static_cast<int>(st);
            throw CudaError(msg.str());
        }

#define LAJILAO_CUBLAS_CHECK(expr) ::lajilao::models::glimmer_1_5::cublas_check((expr), #expr, __FILE__, __LINE__)

        constexpr uint32_t kTypeF32 = 0;
        constexpr uint32_t kTypeQ4K = 12;
        constexpr int kWeightTileRows = 1024;

        const gguf::Value *require_attribute(const gguf::ModelIndex &index, const std::string &key)
        {
            const gguf::Value *v = index.attribute(key);
            if (!v)
                throw std::runtime_error("missing required GGUF metadata key: " + key);
            return v;
        }

        uint64_t require_u64(const gguf::ModelIndex &index, const std::string &key)
        {
            const gguf::Value *v = require_attribute(index, key);
            if (!v->numeric())
                throw std::runtime_error("GGUF metadata key is not numeric: " + key);
            return v->as_u64();
        }

        float require_f32(const gguf::ModelIndex &index, const std::string &key, float fallback)
        {
            const gguf::Value *v = index.attribute(key);
            if (!v)
                return fallback;
            if (!v->numeric())
                throw std::runtime_error("GGUF metadata key is not numeric: " + key);
            return static_cast<float>(v->as_f64());
        }

        int require_i32(const gguf::ModelIndex &index, const std::string &key, int fallback)
        {
            const gguf::Value *v = index.attribute(key);
            if (!v)
                return fallback;
            if (!v->numeric())
                throw std::runtime_error("GGUF metadata key is not numeric: " + key);
            return static_cast<int>(v->as_i64());
        }

        void validate_tensor_2d(const gguf::Tensor &t, int k, int n)
        {
            if (t.dims.size() != 2 || t.dims[0] != static_cast<uint64_t>(k) ||
                t.dims[1] != static_cast<uint64_t>(n))
            {
                std::ostringstream msg;
                msg << "unexpected shape for tensor " << t.name << ": got [";
                for (size_t i = 0; i < t.dims.size(); ++i)
                {
                    if (i)
                        msg << ',';
                    msg << t.dims[i];
                }
                msg << "], expected [" << k << ',' << n << ']';
                throw std::runtime_error(msg.str());
            }
        }

        void validate_tensor_1d(const gguf::Tensor &t, int n)
        {
            if (t.dims.size() != 1 || t.dims[0] != static_cast<uint64_t>(n))
            {
                std::ostringstream msg;
                msg << "unexpected shape for tensor " << t.name << ": got rank=" << t.dims.size();
                if (t.dims.size() == 1)
                    msg << " dim0=" << t.dims[0];
                msg << ", expected [" << n << ']';
                throw std::runtime_error(msg.str());
            }
        }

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

    } // namespace

    GlimmerConfig GlimmerConfig::from_index(const gguf::ModelIndex &index)
    {
        const auto arch_opt = index.text("general.architecture");
        if (!arch_opt || *arch_opt != "muse-glimmer")
        {
            std::string got = arch_opt ? std::string(*arch_opt) : std::string("<missing>");
            throw std::runtime_error("unsupported GGUF architecture '" + got +
                                     "', expected 'muse-glimmer'");
        }
        GlimmerConfig cfg;
        cfg.n_layers = static_cast<int>(require_u64(index, "muse-glimmer.block_count"));
        cfg.n_embd = static_cast<int>(require_u64(index, "muse-glimmer.embedding_length"));
        cfg.n_ff = static_cast<int>(require_u64(index, "muse-glimmer.feed_forward_length"));
        cfg.n_head = static_cast<int>(require_u64(index, "muse-glimmer.attention.head_count"));
        cfg.n_kv = static_cast<int>(require_u64(index, "muse-glimmer.attention.head_count_kv"));
        cfg.head_dim = static_cast<int>(require_u64(index, "muse-glimmer.attention.key_length"));
        cfg.sliding_window = static_cast<int>(require_u64(index, "muse-glimmer.attention.sliding_window"));
        cfg.rms_eps = require_f32(index, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.post_norm_eps = require_f32(index, "muse-glimmer.attention.post_norm_eps", 1e-8f);
        cfg.rope_base = require_f32(index, "muse-glimmer.rope.freq_base", 500000.0f);
        cfg.logit_scale = require_f32(index, "muse-glimmer.logit_scale", 1.0f);
        cfg.logit_softcap = require_f32(index, "muse-glimmer.final_logit_softcapping", 0.0f);
        cfg.bos_id = require_i32(index, "tokenizer.ggml.bos_token_id", 200000);
        cfg.eos_id = require_i32(index, "tokenizer.ggml.eos_token_id", 200001);

        if (cfg.n_layers <= 0 || cfg.n_embd <= 0 || cfg.n_ff <= 0 || cfg.n_head <= 0 ||
            cfg.n_kv <= 0 || cfg.head_dim <= 0 || cfg.sliding_window <= 0)
            throw std::runtime_error("invalid muse-glimmer hyperparameters in GGUF metadata");
        if (cfg.n_head % cfg.n_kv != 0)
            throw std::runtime_error("invalid muse-glimmer heads: head_count is not divisible by head_count_kv");

        const gguf::Tensor *tok = index.tensor("token_embd.weight");
        if (!tok || tok->dims.size() != 2)
            throw std::runtime_error("GGUF is missing 2D token_embd.weight tensor");
        cfg.vocab_size = static_cast<int>(tok->dims[1]);
        if (tok->dims[0] != static_cast<uint64_t>(cfg.n_embd))
            throw std::runtime_error("token_embd.weight dim0 does not match embedding_length");

        cfg.sw_pattern.assign(static_cast<size_t>(cfg.n_layers), 1);
        const gguf::Value *pat = index.attribute("muse-glimmer.attention.sliding_window_pattern");
        if (pat && pat->kind == gguf::Kind::List && pat->items.size() == static_cast<size_t>(cfg.n_layers))
        {
            for (int i = 0; i < cfg.n_layers; ++i)
                cfg.sw_pattern[static_cast<size_t>(i)] = pat->items[static_cast<size_t>(i)].as_bool() ? 1 : 0;
        }
        else
        {
            for (int i = 0; i < cfg.n_layers; ++i)
                cfg.sw_pattern[static_cast<size_t>(i)] = (i % 4 != 3) ? 1 : 0;
        }
        return cfg;
    }

    struct GlimmerModel::Impl
    {
        GlimmerConfig cfg;
        GlimmerOptions opts;
        int num_gpus = 1;
        int split_layer = 0;
        int max_context = 4096;
        int max_batch = 64;
        int position = 0;
        // Committed token ids corresponding to KV positions [0, position).
        // -1 marks an unknown gap (forces prefix reuse to start at 0).
        std::vector<int32_t> kv_tokens;
        bool dflash_context_valid = false;
        int dflash_context_pos = 0;
        bool kv_int8 = false;
        bool use_p2p = false;
        bool use_direct_peer = false;
        bool prepack_reuse = true;
        std::vector<LayerWeights> layers;
        std::unique_ptr<Tokenizer> tokenizer;
        std::optional<GpuMatrix> token_embd;
        std::optional<GpuMatrix> output_weight;
        std::optional<GpuVec> output_norm;
        // TP mode splits the vocab projection across both GPUs (vocab-parallel
        // lm_head) so GPU0 is not idle while GPU1 runs the whole output head.
        std::optional<GpuMatrix> output_weight0;
        std::optional<GpuVec> output_norm0;
        std::unique_ptr<Event> split_output_event;
        std::optional<PinnedHostBuffer> split_output_host;
        std::array<std::unique_ptr<DeviceContext>, 2> ctx;
        std::optional<PinnedHostBuffer> boundary_host;
        std::optional<PinnedHostBuffer> tp_allreduce_host[2];
        std::optional<PinnedHostBuffer> argmax_host;
        std::optional<PinnedHostBuffer> graph_input_host;
        std::optional<PinnedHostBuffer> batch_boundary_host;
        std::optional<PinnedHostBuffer> batch_argmax_host;
        std::array<std::optional<DeviceBuffer>, 2> pipe_boundary;
        std::array<std::unique_ptr<Event>, 2> pipe_stage0_done;
        std::array<std::unique_ptr<Event>, 2> pipe_copy_done;
        bool pipe_ready = false;
        bool graph_ready = false;
        bool tp_mode = false;
        std::vector<std::array<LayerWeights, 2>> tp_layers;
        std::array<std::array<DeviceBuffer, 2>, 2> tp_recv;
        std::array<std::array<std::unique_ptr<Event>, 2>, 2> tp_send_event;
        std::array<std::array<std::unique_ptr<Event>, 2>, 2> tp_free_event;
        bool tp_recv_used[2][2] = {{false, false}, {false, false}};
        int tp_slot_counter = 0;
        size_t alloc_bytes[2] = {0, 0};

        // Target tap capture state (disabled by default).
        bool tap_enabled = false;
        int tap_device = -1;
        int tap_final_ctx_index = -1;
        int last_taps_rows_ = 0;
        std::vector<int> tap_layers;
        std::vector<int> tap_global_idx_by_layer;
        std::vector<int> tap_local_slot_by_layer;
        std::vector<int> tap_local_global_by_ctx[2];
        std::optional<DeviceBuffer> taps_final;
        size_t tap_final_slot_bytes = 0;
        std::optional<PinnedHostBuffer> taps_staging;
        std::array<std::unique_ptr<Event>, 2> pipe_tap_gather_done;
        std::array<std::unique_ptr<Event>, 2> pipe_tap_ready;
        std::array<std::unique_ptr<Event>, 2> pipe_inject_done;
        bool tap_pipe_events_ready = false;

        // Optional DFlash2 drafter (loaded on demand by enable_dflash()).
        std::unique_ptr<dflash2::DFlash2Drafter> dflash;

        ~Impl()
        {
            for (auto &c : ctx)
            {
                if (c && c->cublas)
                {
                    (void)cudaSetDevice(c->device);
                    (void)cublasDestroy(c->cublas);
                    c->cublas = nullptr;
                }
            }
        }

        DeviceBuffer alloc_device(int ctx_index, int dev, size_t bytes, const char *what)
        {
            alloc_bytes[ctx_index] += bytes;
            try
            {
                return DeviceBuffer(dev, bytes);
            }
            catch (const std::exception &e)
            {
                std::ostringstream msg;
                msg << "allocation failed (" << what << ", device=" << dev << ", bytes=" << bytes
                    << "): " << e.what();
                throw CudaError(msg.str());
            }
        }

        DeviceBuffer alloc(int ctx_index, size_t bytes, const char *what)
        {
            return alloc_device(ctx_index, ctx[static_cast<size_t>(ctx_index)]->device, bytes, what);
        }

        // Full-attention layers keep the whole context; SWA layers use a ring
        // with capacity sliding_window + max_batch so a batch write cannot
        // overwrite keys still needed by an earlier query row in that batch.
        int layer_kv_cap(int layer_idx) const
        {
            if (cfg.sw_pattern[static_cast<size_t>(layer_idx)] == 0)
                return max_context;
            const int64_t want =
                static_cast<int64_t>(cfg.sliding_window) + static_cast<int64_t>(max_batch);
            return static_cast<int>(std::min<int64_t>(max_context, want));
        }

        static int ring_cap_for(const LayerWeights &lw, int max_context)
        {
            return lw.cache_cap > 0 && lw.cache_cap < max_context ? lw.cache_cap : 0;
        }

        size_t kv_cache_bytes() const
        {
            size_t total = 0;
            if (!tp_layers.empty())
            {
                for (const auto &pair : tp_layers)
                {
                    for (const auto &lw : pair)
                    {
                        total += lw.cache_k.bytes() + lw.cache_v.bytes() +
                                 lw.cache_k_scale.bytes() + lw.cache_v_scale.bytes();
                    }
                }
            }
            else
            {
                for (const auto &lw : layers)
                {
                    total += lw.cache_k.bytes() + lw.cache_v.bytes() +
                             lw.cache_k_scale.bytes() + lw.cache_v_scale.bytes();
                }
            }
            return total;
        }

        GpuMatrix load_matrix(const gguf::ModelIndex &index, const MappedFile &file,
                              const std::string &name, int device, int k, int n)
        {
            const gguf::Tensor *t = index.tensor(name);
            if (!t)
                throw std::runtime_error("GGUF is missing tensor: " + name);
            validate_tensor_2d(*t, k, n);
            if (t->type != kTypeQ4K)
            {
                std::ostringstream msg;
                msg << "unsupported matrix tensor type " << t->type << " ("
                    << gguf::quant_name(t->type) << ") for " << name
                    << "; baseline supports Q4_K (12) matrices only";
                throw std::runtime_error(msg.str());
            }
            const size_t expected_row = static_cast<size_t>(k / 256) * 144u;
            const size_t expected_bytes = static_cast<size_t>(n) * expected_row;
            if (t->num_bytes != expected_bytes)
                throw std::runtime_error("Q4_K byte size mismatch for tensor " + name);
            DeviceBuffer buf(device, t->num_bytes);
            const uint8_t *src = file.data() + index.payload_offset + t->offset;
            buf.copy_from_host(src, t->num_bytes);
            return GpuMatrix{std::move(buf), t->type, k, n, device};
        }

        // Load output-row slice [n_begin, n_begin+n_local) of a Q4_K [K, N] matrix.
        GpuMatrix load_matrix_col_slice(const gguf::ModelIndex &index, const MappedFile &file,
                                        const std::string &name, int device, int k, int n_total,
                                        int n_begin, int n_local)
        {
            const gguf::Tensor *t = index.tensor(name);
            if (!t)
                throw std::runtime_error("GGUF is missing tensor: " + name);
            validate_tensor_2d(*t, k, n_total);
            if (t->type != kTypeQ4K)
                throw std::runtime_error("unsupported matrix tensor type for TP slice: " + name);
            if (n_begin < 0 || n_local <= 0 || n_begin + n_local > n_total)
                throw std::runtime_error("invalid column slice for " + name);
            const size_t row_bytes = static_cast<size_t>(k / 256) * 144u;
            const size_t bytes = static_cast<size_t>(n_local) * row_bytes;
            DeviceBuffer buf(device, bytes);
            const uint8_t *src = file.data() + index.payload_offset + t->offset +
                                 static_cast<size_t>(n_begin) * row_bytes;
            buf.copy_from_host(src, bytes);
            return GpuMatrix{std::move(buf), t->type, k, n_local, device};
        }

        // Load input-columns slice [k_begin, k_begin+k_local) of a Q4_K [K, N] matrix.
        GpuMatrix load_matrix_row_slice(const gguf::ModelIndex &index, const MappedFile &file,
                                        const std::string &name, int device, int k_total,
                                        int k_begin, int k_local, int n_total)
        {
            const gguf::Tensor *t = index.tensor(name);
            if (!t)
                throw std::runtime_error("GGUF is missing tensor: " + name);
            validate_tensor_2d(*t, k_total, n_total);
            if (t->type != kTypeQ4K)
                throw std::runtime_error("unsupported matrix tensor type for TP slice: " + name);
            if (k_begin < 0 || (k_begin % 256) != 0 || k_local <= 0 || (k_local % 256) != 0 ||
                k_begin + k_local > k_total)
                throw std::runtime_error("invalid row slice for " + name);
            const size_t src_row = static_cast<size_t>(k_total / 256) * 144u;
            const size_t dst_row = static_cast<size_t>(k_local / 256) * 144u;
            const size_t bytes = static_cast<size_t>(n_total) * dst_row;
            DeviceBuffer buf(device, bytes);
            const uint8_t *src = file.data() + index.payload_offset + t->offset +
                                 static_cast<size_t>(k_begin / 256) * 144u;
            LAJILAO_CUDA_CHECK(cudaSetDevice(device));
            LAJILAO_CUDA_CHECK(cudaMemcpy2D(buf.data(), dst_row, src, src_row, dst_row, n_total,
                                             cudaMemcpyHostToDevice));
            return GpuMatrix{std::move(buf), t->type, k_local, n_total, device};
        }

        GpuVec load_vec_f32(const gguf::ModelIndex &index, const MappedFile &file,
                            const std::string &name, int device, int len)
        {
            const gguf::Tensor *t = index.tensor(name);
            if (!t)
                throw std::runtime_error("GGUF is missing tensor: " + name);
            validate_tensor_1d(*t, len);
            if (t->type != kTypeF32)
            {
                std::ostringstream msg;
                msg << "unsupported vector tensor type " << t->type << " ("
                    << gguf::quant_name(t->type) << ") for " << name
                    << "; baseline supports F32 vector tensors only";
                throw std::runtime_error(msg.str());
            }
            if (t->num_bytes != static_cast<uint64_t>(len) * sizeof(float))
                throw std::runtime_error("F32 byte size mismatch for tensor " + name);
            DeviceBuffer buf(device, t->num_bytes);
            const uint8_t *src = file.data() + index.payload_offset + t->offset;
            buf.copy_from_host(src, t->num_bytes);
            return GpuVec{std::move(buf), len, device};
        }

        void init_context(int idx, int device)
        {
            const int q_dim = cfg.n_head * cfg.head_dim;
            const int kv_dim = cfg.n_kv * cfg.head_dim;
            const int max_k = std::max(cfg.n_embd, cfg.n_ff);
            const size_t hidden_bytes = static_cast<size_t>(cfg.n_embd) * sizeof(float);
            DeviceBuffer res = alloc_device(idx, device, hidden_bytes, "res");
            DeviceBuffer x_norm = alloc_device(idx, device, hidden_bytes, "x_norm");
            DeviceBuffer branch = alloc_device(idx, device, hidden_bytes, "branch");
            DeviceBuffer q = alloc_device(idx, device, static_cast<size_t>(q_dim) * sizeof(float), "q");
            DeviceBuffer k = alloc_device(idx, device, static_cast<size_t>(kv_dim) * sizeof(float), "k");
            DeviceBuffer v = alloc_device(idx, device, static_cast<size_t>(kv_dim) * sizeof(float), "v");
            DeviceBuffer gate = alloc_device(idx, device, static_cast<size_t>(q_dim) * sizeof(float), "gate");
            DeviceBuffer attn_out = alloc_device(idx, device, static_cast<size_t>(q_dim) * sizeof(float), "attn_out");
            DeviceBuffer ffn_gate = alloc_device(idx, device, static_cast<size_t>(cfg.n_ff) * sizeof(float), "ffn_gate");
            DeviceBuffer ffn_up = alloc_device(idx, device, static_cast<size_t>(cfg.n_ff) * sizeof(float), "ffn_up");
            const size_t q8_blocks = static_cast<size_t>(max_k / 32);
            DeviceBuffer q8_buf = alloc_device(idx, device, q8_blocks * 36u, "q8_buf");
            DeviceBuffer logits = alloc_device(idx, device, static_cast<size_t>(cfg.vocab_size) * sizeof(float), "logits");
            DeviceBuffer argmax = alloc_device(idx, device, sizeof(int32_t), "argmax");
            DeviceBuffer pos_dev = alloc_device(idx, device, sizeof(int32_t), "pos_dev");
            DeviceBuffer token_dev = alloc_device(idx, device, sizeof(int32_t), "token_dev");
            const size_t out_split_bytes = static_cast<size_t>(max_batch) * sizeof(float);
            DeviceBuffer out_val = alloc_device(idx, device, out_split_bytes, "out_val");
            DeviceBuffer out_idx = alloc_device(idx, device, out_split_bytes, "out_idx");
            DeviceBuffer out_peer_val = alloc_device(idx, device, out_split_bytes, "out_peer_val");
            DeviceBuffer out_peer_idx = alloc_device(idx, device, out_split_bytes, "out_peer_idx");

            const size_t T = static_cast<size_t>(max_batch);
            const size_t q_dim_bytes = T * static_cast<size_t>(q_dim) * sizeof(float);
            const size_t kv_dim_bytes = T * static_cast<size_t>(kv_dim) * sizeof(float);
            const size_t ff_bytes = T * static_cast<size_t>(cfg.n_ff) * sizeof(float);
            BatchContext batch{
                alloc_device(idx, device, T * hidden_bytes, "batch.res"),
                alloc_device(idx, device, T * hidden_bytes, "batch.x_norm"),
                alloc_device(idx, device, T * hidden_bytes, "batch.branch"),
                alloc_device(idx, device, q_dim_bytes, "batch.q"),
                alloc_device(idx, device, kv_dim_bytes, "batch.k"),
                alloc_device(idx, device, kv_dim_bytes, "batch.v"),
                alloc_device(idx, device, q_dim_bytes, "batch.gate"),
                alloc_device(idx, device, q_dim_bytes, "batch.attn_out"),
                alloc_device(idx, device, ff_bytes, "batch.ffn_gate"),
                alloc_device(idx, device, ff_bytes, "batch.ffn_up"),
                alloc_device(idx, device, T * q8_blocks * 36u, "batch.q8_buf"),
                alloc_device(idx, device,
                             tc_gemm::q8_1_mmq_packed_bytes(max_k, max_batch),
                             "batch.q8_packed"),
                alloc_device(idx, device,
                             T * static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                             "batch.logits"),
                alloc_device(idx, device, T * sizeof(int32_t), "batch.argmax"),
                alloc_device(idx, device,
                             8u * 16u * static_cast<size_t>(cfg.n_kv) * 16u * 130u *
                                 sizeof(float),
                             "batch.attn_split"),
            };

            auto stream = std::make_unique<Stream>(device, true);
            auto boundary_event = std::make_unique<Event>(device);
            auto xfer_event = std::make_unique<Event>(device);
            cublasHandle_t cublas = nullptr;
            LAJILAO_CUDA_CHECK(cudaSetDevice(device));
            LAJILAO_CUBLAS_CHECK(cublasCreate(&cublas));
            LAJILAO_CUBLAS_CHECK(cublasSetStream(cublas, stream->get()));

            ctx[static_cast<size_t>(idx)] = std::make_unique<DeviceContext>(DeviceContext{
                device, idx, std::move(stream), std::move(boundary_event), std::move(xfer_event),
                cublas, std::move(res), std::move(x_norm), std::move(branch), std::move(q),
                std::move(k), std::move(v), std::move(gate), std::move(attn_out),
                std::move(ffn_gate), std::move(ffn_up), std::move(q8_buf),
                std::move(logits), std::move(argmax), std::move(pos_dev), std::move(token_dev),
                std::move(out_val), std::move(out_idx), std::move(out_peer_val),
                std::move(out_peer_idx), GraphExec{}, std::move(batch), std::nullopt, 0});
        }

        void load()
        {
            if (opts.num_gpus != 1 && opts.num_gpus != 2)
                throw std::runtime_error("GlimmerOptions.num_gpus must be 1 or 2");
            num_gpus = opts.num_gpus;
            max_context = opts.max_context;
            if (max_context <= 0)
                throw std::runtime_error("GlimmerOptions.max_context must be positive");
            max_batch = opts.max_batch;
            if (const char *batch_env = std::getenv("LAJILAO_MAX_BATCH"))
            {
                const int batch = std::atoi(batch_env);
                if (batch > 0)
                    max_batch = batch;
            }
            if (max_batch <= 0 || max_batch > tc_gemm::kMaxT)
                throw std::runtime_error("GlimmerOptions.max_batch must be in (0, tc_gemm::kMaxT]");
            if (opts.model_path.empty())
                throw std::runtime_error("GlimmerOptions.model_path is empty");
            if (const char *r = std::getenv("LAJILAO_PREPACK_REUSE"))
                prepack_reuse = std::atoi(r) != 0;
            kv_int8 = opts.kv_int8;
            if (const char *kv_env = std::getenv("LAJILAO_KV_INT8"))
                if (std::atoi(kv_env) != 0)
                    kv_int8 = true;
            tp_mode = num_gpus == 2 && opts.tensor_parallel;
            if (const char *split_env = std::getenv("LAJILAO_SPLIT_MODE"))
            {
                if (std::string(split_env) == "layer")
                    tp_mode = false;
                else if (std::string(split_env) == "tensor")
                    tp_mode = num_gpus == 2;
            }
            if (num_gpus == 2 && opts.device0 == opts.device1)
                throw std::runtime_error("device0 and device1 must differ when num_gpus=2");

            MappedFile file(opts.model_path);
            const gguf::ModelIndex index = gguf::load_gguf_index(file.data(), file.size(), opts.model_path);
            cfg = GlimmerConfig::from_index(index);
            if (kv_int8 && cfg.head_dim <= 4)
                throw std::invalid_argument(
                    "INT8 KV cache requires head_dim > 4 (got " +
                    std::to_string(cfg.head_dim) + ")");
            split_layer = opts.split_layer >= 0 ? opts.split_layer : (cfg.n_layers / 2);
            if (num_gpus == 2 && !tp_mode && (split_layer <= 0 || split_layer >= cfg.n_layers))
                throw std::runtime_error("split_layer must be in (0, n_layers) for 2 GPUs");
            if (tp_mode)
            {
                const int q_dim_tp = cfg.n_head * cfg.head_dim;
                if ((cfg.n_head % 2) != 0 || (cfg.n_kv % 2) != 0 || (cfg.n_ff % 2) != 0 ||
                    (cfg.n_embd % 256) != 0 || ((q_dim_tp / 2) % 256) != 0 ||
                    ((cfg.n_ff / 2) % 256) != 0)
                    throw std::runtime_error(
                        "2-GPU tensor parallel requires even head/kv/FF dimensions and "
                        "256-aligned split GEMM K sizes");
            }

            tokenizer = std::make_unique<Tokenizer>(Tokenizer::from_index(index));

            init_context(0, opts.device0);
            if (num_gpus == 2)
                init_context(1, opts.device1);
            boundary_host.emplace(static_cast<size_t>(cfg.n_embd) * sizeof(float));
            argmax_host.emplace(sizeof(int32_t));
            graph_input_host.emplace(2u * sizeof(int32_t));
            batch_boundary_host.emplace(static_cast<size_t>(max_batch) *
                                        static_cast<size_t>(cfg.n_embd) * sizeof(float));
            batch_argmax_host.emplace(static_cast<size_t>(max_batch) * sizeof(int32_t));

            if (num_gpus == 2)
            {
                Device d0(opts.device0);
                Device d1(opts.device1);
                bool peer_ok = d0.can_access_peer(opts.device1) &&
                               d0.enable_peer_access(opts.device1) &&
                               d1.can_access_peer(opts.device0) &&
                               d1.enable_peer_access(opts.device0);
                if (const char *disable = std::getenv("LAJILAO_DISABLE_P2P"))
                    if (disable[0] != '\0' && disable[0] != '0')
                        peer_ok = false;
                if (!peer_ok)
                    use_p2p = false;
                else
                {
                    // Probe the actual peer copy path once; fall back to pinned host on failure.
                    int src_val = 1, dst_val = 0;
                    LAJILAO_CUDA_CHECK(cudaSetDevice(opts.device0));
                    LAJILAO_CUDA_CHECK(cudaMemcpy(ctx[0]->res.data(), &src_val, sizeof(int), cudaMemcpyHostToDevice));
                    cudaError_t err = cudaMemcpyPeer(ctx[1]->res.data(), opts.device1, ctx[0]->res.data(),
                                                     opts.device0, sizeof(int));
                    use_p2p = (err == cudaSuccess);
                    if (!use_p2p)
                        (void)cudaGetLastError();
                    else
                    {
                        LAJILAO_CUDA_CHECK(cudaSetDevice(opts.device1));
                        LAJILAO_CUDA_CHECK(cudaMemcpy(&dst_val, ctx[1]->res.data(), sizeof(int),
                                                    cudaMemcpyDeviceToHost));
                        use_p2p = (dst_val == src_val);
                    }
                }
                use_direct_peer = use_p2p;
                if (const char *disable_direct = std::getenv("LAJILAO_DISABLE_DIRECT_PEER"))
                    if (disable_direct[0] != '\0' && disable_direct[0] != '0')
                        use_direct_peer = false;
                if (!use_p2p)
                {
                    if (tp_mode)
                    {
                        const size_t allreduce_host_bytes =
                            static_cast<size_t>(max_batch) * static_cast<size_t>(cfg.n_embd) *
                            sizeof(float);
                        tp_allreduce_host[0].emplace(allreduce_host_bytes);
                        tp_allreduce_host[1].emplace(allreduce_host_bytes);
                    }
                    LAJILAO_CUDA_CHECK(cudaSetDevice(opts.device0));
                    (void)cudaDeviceDisablePeerAccess(opts.device1);
                    (void)cudaGetLastError();
                    LAJILAO_CUDA_CHECK(cudaSetDevice(opts.device1));
                    (void)cudaDeviceDisablePeerAccess(opts.device0);
                    (void)cudaGetLastError();
                }
            }

            if (tp_mode)
            {
                const size_t tp_recv_bytes = static_cast<size_t>(max_batch) *
                                             static_cast<size_t>(cfg.n_embd) * sizeof(float);
                for (int ci = 0; ci < 2; ++ci)
                {
                    for (int slot = 0; slot < 2; ++slot)
                    {
                        tp_recv[static_cast<size_t>(ci)][static_cast<size_t>(slot)] =
                            alloc_device(ci, ctx[static_cast<size_t>(ci)]->device, tp_recv_bytes,
                                         "tp_recv");
                        tp_send_event[static_cast<size_t>(ci)][static_cast<size_t>(slot)] =
                            std::make_unique<Event>(ctx[static_cast<size_t>(ci)]->device);
                        tp_free_event[static_cast<size_t>(ci)][static_cast<size_t>(slot)] =
                            std::make_unique<Event>(ctx[static_cast<size_t>(ci)]->device);
                    }
                }
            }

            const int last_ctx = num_gpus - 1;
            const int dev_emb = ctx[0]->device;
            const int dev_out = ctx[static_cast<size_t>(last_ctx)]->device;
            token_embd.emplace(load_matrix(index, file, "token_embd.weight", dev_emb, cfg.n_embd, cfg.vocab_size));
            alloc_bytes[0] += token_embd->buf.bytes();
            if (tp_mode)
            {
                const int v_lo = cfg.vocab_size / 2;
                const int v_hi = cfg.vocab_size - v_lo;
                output_norm0.emplace(load_vec_f32(index, file, "output_norm.weight",
                                                  ctx[0]->device, cfg.n_embd));
                alloc_bytes[0] += output_norm0->buf.bytes();
                output_weight0.emplace(load_matrix_col_slice(
                    index, file, "output.weight", ctx[0]->device, cfg.n_embd, cfg.vocab_size,
                    0, v_lo));
                alloc_bytes[0] += output_weight0->buf.bytes();
                output_norm.emplace(load_vec_f32(index, file, "output_norm.weight", dev_out,
                                                 cfg.n_embd));
                alloc_bytes[last_ctx] += output_norm->buf.bytes();
                output_weight.emplace(load_matrix_col_slice(
                    index, file, "output.weight", dev_out, cfg.n_embd, cfg.vocab_size, v_lo,
                    v_hi));
                alloc_bytes[last_ctx] += output_weight->buf.bytes();
                split_output_event = std::make_unique<Event>(ctx[0]->device);
                split_output_host.emplace(static_cast<size_t>(max_batch) * 2u * sizeof(float));
            }
            else
            {
                output_norm.emplace(load_vec_f32(index, file, "output_norm.weight", dev_out,
                                                 cfg.n_embd));
                alloc_bytes[last_ctx] += output_norm->buf.bytes();
                output_weight.emplace(load_matrix(index, file, "output.weight", dev_out,
                                                  cfg.n_embd, cfg.vocab_size));
                alloc_bytes[last_ctx] += output_weight->buf.bytes();
            }

            const int q_dim = cfg.n_head * cfg.head_dim;
            const int kv_dim = cfg.n_kv * cfg.head_dim;
            if (tp_mode)
            {
                const int q_local = q_dim / 2;
                const int kv_local = kv_dim / 2;
                const int ff_local = cfg.n_ff / 2;
                tp_layers.resize(static_cast<size_t>(cfg.n_layers));
                for (int l = 0; l < cfg.n_layers; ++l)
                {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    const int kv_cap = layer_kv_cap(l);
                    const size_t kv_elems = static_cast<size_t>(kv_cap) *
                                            static_cast<size_t>(cfg.n_kv / 2) *
                                            static_cast<size_t>(cfg.head_dim);
                    const size_t kv_layer_bytes =
                        kv_int8 ? kv_elems : kv_elems * sizeof(__half);
                    const size_t kv_scale_bytes =
                        kv_int8 ? static_cast<size_t>(kv_cap) *
                                      static_cast<size_t>(cfg.n_kv / 2) * sizeof(float)
                                : 0;
                    for (int ci = 0; ci < 2; ++ci)
                    {
                        const int dev = ctx[static_cast<size_t>(ci)]->device;
                        LayerWeights lw{};
                        lw.device = dev;
                        lw.cache_cap = kv_cap;
                        lw.wq = load_matrix_col_slice(index, file, p + "attn_q.weight", dev,
                                                      cfg.n_embd, q_dim, ci * q_local, q_local);
                        lw.wk = load_matrix_col_slice(index, file, p + "attn_k.weight", dev,
                                                      cfg.n_embd, kv_dim, ci * kv_local, kv_local);
                        lw.wv = load_matrix_col_slice(index, file, p + "attn_v.weight", dev,
                                                      cfg.n_embd, kv_dim, ci * kv_local, kv_local);
                        lw.wgate = load_matrix_col_slice(index, file, p + "attn_gate.weight", dev,
                                                         cfg.n_embd, q_dim, ci * q_local, q_local);
                        lw.wo = load_matrix_row_slice(index, file, p + "attn_output.weight", dev,
                                                      q_dim, ci * q_local, q_local, cfg.n_embd);
                        lw.wffn_gate = load_matrix_col_slice(index, file, p + "ffn_gate.weight",
                                                             dev, cfg.n_embd, cfg.n_ff,
                                                             ci * ff_local, ff_local);
                        lw.wffn_up = load_matrix_col_slice(index, file, p + "ffn_up.weight", dev,
                                                           cfg.n_embd, cfg.n_ff,
                                                           ci * ff_local, ff_local);
                        lw.wffn_down = load_matrix_row_slice(index, file, p + "ffn_down.weight",
                                                             dev, cfg.n_ff, ci * ff_local, ff_local,
                                                             cfg.n_embd);
                        lw.attn_norm = load_vec_f32(index, file, p + "attn_norm.weight", dev,
                                                    cfg.n_embd);
                        lw.post_attn_norm = load_vec_f32(
                            index, file, p + "post_attention_norm.weight", dev, cfg.n_embd);
                        lw.ffn_norm = load_vec_f32(index, file, p + "ffn_norm.weight", dev,
                                                   cfg.n_embd);
                        lw.post_ffw_norm = load_vec_f32(
                            index, file, p + "post_ffw_norm.weight", dev, cfg.n_embd);
                        lw.q_norm = load_vec_f32(index, file, p + "attn_q_norm.weight", dev,
                                                 cfg.head_dim);
                        lw.k_norm = load_vec_f32(index, file, p + "attn_k_norm.weight", dev,
                                                 cfg.head_dim);
                        lw.cache_k = alloc(ci, kv_layer_bytes, "cache_k");
                        lw.cache_v = alloc(ci, kv_layer_bytes, "cache_v");
                        if (kv_int8)
                        {
                            lw.cache_k_scale = alloc(ci, kv_scale_bytes, "cache_k_scale");
                            lw.cache_v_scale = alloc(ci, kv_scale_bytes, "cache_v_scale");
                        }
                        alloc_bytes[ci] +=
                            lw.attn_norm.buf.bytes() + lw.post_attn_norm.buf.bytes() +
                            lw.ffn_norm.buf.bytes() + lw.post_ffw_norm.buf.bytes() +
                            lw.q_norm.buf.bytes() + lw.k_norm.buf.bytes() +
                            lw.wq.buf.bytes() + lw.wk.buf.bytes() + lw.wv.buf.bytes() +
                            lw.wgate.buf.bytes() + lw.wo.buf.bytes() +
                            lw.wffn_gate.buf.bytes() + lw.wffn_up.buf.bytes() +
                            lw.wffn_down.buf.bytes();
                        tp_layers[static_cast<size_t>(l)][static_cast<size_t>(ci)] =
                            std::move(lw);
                    }
                }
            }
            else
            {
                layers.clear();
                layers.reserve(static_cast<size_t>(cfg.n_layers));
                for (int l = 0; l < cfg.n_layers; ++l)
                {
                    const int ci = (num_gpus == 2 && l >= split_layer) ? 1 : 0;
                    const int dev = ctx[static_cast<size_t>(ci)]->device;
                    const std::string p = "blk." + std::to_string(l) + ".";
                    const int kv_cap = layer_kv_cap(l);
                    const size_t kv_elems = static_cast<size_t>(kv_cap) *
                                            static_cast<size_t>(cfg.n_kv) *
                                            static_cast<size_t>(cfg.head_dim);
                    const size_t kv_layer_bytes =
                        kv_int8 ? kv_elems : kv_elems * sizeof(__half);
                    const size_t kv_scale_bytes =
                        kv_int8 ? static_cast<size_t>(kv_cap) *
                                      static_cast<size_t>(cfg.n_kv) * sizeof(float)
                                : 0;
                    LayerWeights lw{
                        dev,
                        load_matrix(index, file, p + "attn_q.weight", dev, cfg.n_embd, q_dim),
                        load_matrix(index, file, p + "attn_k.weight", dev, cfg.n_embd, kv_dim),
                        load_matrix(index, file, p + "attn_v.weight", dev, cfg.n_embd, kv_dim),
                        load_matrix(index, file, p + "attn_gate.weight", dev, cfg.n_embd, q_dim),
                        load_matrix(index, file, p + "attn_output.weight", dev, q_dim, cfg.n_embd),
                        load_matrix(index, file, p + "ffn_gate.weight", dev, cfg.n_embd, cfg.n_ff),
                        load_matrix(index, file, p + "ffn_up.weight", dev, cfg.n_embd, cfg.n_ff),
                        load_matrix(index, file, p + "ffn_down.weight", dev, cfg.n_ff, cfg.n_embd),
                        load_vec_f32(index, file, p + "attn_norm.weight", dev, cfg.n_embd),
                        load_vec_f32(index, file, p + "post_attention_norm.weight", dev,
                                     cfg.n_embd),
                        load_vec_f32(index, file, p + "ffn_norm.weight", dev, cfg.n_embd),
                        load_vec_f32(index, file, p + "post_ffw_norm.weight", dev, cfg.n_embd),
                        load_vec_f32(index, file, p + "attn_q_norm.weight", dev, cfg.head_dim),
                        load_vec_f32(index, file, p + "attn_k_norm.weight", dev, cfg.head_dim),
                        alloc(ci, kv_layer_bytes, "cache_k"),
                        alloc(ci, kv_layer_bytes, "cache_v"),
                        DeviceBuffer{},
                        DeviceBuffer{},
                    };
                    lw.cache_cap = kv_cap;
                    if (kv_int8)
                    {
                        lw.cache_k_scale = alloc(ci, kv_scale_bytes, "cache_k_scale");
                        lw.cache_v_scale = alloc(ci, kv_scale_bytes, "cache_v_scale");
                    }
                    alloc_bytes[ci] +=
                        lw.attn_norm.buf.bytes() + lw.post_attn_norm.buf.bytes() +
                        lw.ffn_norm.buf.bytes() + lw.post_ffw_norm.buf.bytes() +
                        lw.q_norm.buf.bytes() + lw.k_norm.buf.bytes() +
                        lw.wq.buf.bytes() + lw.wk.buf.bytes() + lw.wv.buf.bytes() +
                        lw.wgate.buf.bytes() + lw.wo.buf.bytes() +
                        lw.wffn_gate.buf.bytes() + lw.wffn_up.buf.bytes() +
                        lw.wffn_down.buf.bytes();
                    layers.push_back(std::move(lw));
                }
            }
            position = 0;
            if (opts.use_cuda_graph && !tp_mode)
            {
                // Warm up cuBLAS/module init and allocate workspaces before capture.
                (void)forward_token_eager_body(cfg.bos_id, 0, nullptr);
                capture_graphs();
                position = 0;
            }
        }

        void set_device(const DeviceContext &c) const { LAJILAO_CUDA_CHECK(cudaSetDevice(c.device)); }

        void project_q8(DeviceContext &c, const GpuMatrix &w, const void *x_q8, float *y)
        {
            cudaStream_t stream = c.stream->get();
            q4k_dp4a::gemv_q4k_q8_1(w.buf.data(), x_q8, y, w.k, w.n, 1, c.device, stream);
        }

        void project_q8_multi(DeviceContext &c, const void *x_q8,
                              const GpuMatrix *const *w, float *const *y, int nseg)
        {
            q4k_dp4a::GemvT1Segment segs[4];
            for (int i = 0; i < nseg; ++i)
            {
                segs[i].weights = w[i]->buf.data();
                segs[i].y = y[i];
                segs[i].K = w[i]->k;
                segs[i].N = w[i]->n;
            }
            q4k_dp4a::gemv_q4k_q8_1_multi_t1(segs, nseg, x_q8, c.device,
                                            c.stream->get());
        }

        void project_q8_batch_multi(DeviceContext &c, int T, const void *x_q8,
                                    const GpuMatrix *const *w, float *const *y, int nseg)
        {
            tc_gemm::GemmQ4KSegment segs[4];
            for (int i = 0; i < nseg; ++i)
            {
                segs[i].weights = w[i]->buf.data();
                segs[i].y = y[i];
                segs[i].K = w[i]->k;
                segs[i].N = w[i]->n;
            }
            tc_gemm::gemm_q4k_q8_1_multi(segs, nseg, x_q8, T, c.device,
                                         c.stream->get());
        }

        void run_embedding(DeviceContext &d, int token_id, bool dyn)
        {
            set_device(d);
            cudaStream_t stream = d.stream->get();
            // Reuse q8_buf as the FP16 embedding scratch: n_embd*2 = 13312 bytes
            // fits in the 19968/32*36 = 22464-byte q8 workspace.
            if (static_cast<size_t>(cfg.n_embd) * sizeof(__half) > d.q8_buf.bytes())
                throw std::runtime_error("embedding scratch exceeds q8_buf workspace");
            if (dyn)
                glimmer_kernels::q4k_dequant_tile_dyn(token_embd->buf.as<uint8_t>(), d.token_dev.as<int32_t>(),
                                              d.q8_buf.data(), cfg.n_embd, 1, stream);
            else
                glimmer_kernels::q4k_dequant_tile(token_embd->buf.as<uint8_t>(), token_id, d.q8_buf.data(),
                                          cfg.n_embd, 1, stream);
            glimmer_kernels::f16_to_f32(d.q8_buf.data(), d.res.as<float>(), cfg.n_embd, stream);
            glimmer_kernels::unit_rmsnorm_inplace(d.res.as<float>(), cfg.n_embd, cfg.rms_eps, stream);
        }

        void capture_tap(DeviceContext &c, int layer_idx, const float *res, int T,
                         int tap_slot = 0)
        {
            if (!tap_enabled)
                return;
            if (layer_idx < 0 || layer_idx >= static_cast<int>(tap_local_slot_by_layer.size()))
                return;
            const int slot = tap_local_slot_by_layer[static_cast<size_t>(layer_idx)];
            if (slot < 0 || !c.tap_local || c.tap_local_count <= 0)
                return;
            set_device(c);
            const size_t row_bytes = static_cast<size_t>(cfg.n_embd) * sizeof(float);
            const size_t src_pitch = row_bytes;
            const size_t dst_pitch = static_cast<size_t>(c.tap_local_count) * row_bytes;
            const size_t slot_bytes = static_cast<size_t>(max_batch) * dst_pitch;
            uint8_t *base = static_cast<uint8_t *>(c.tap_local->data()) +
                            static_cast<size_t>(tap_slot) * slot_bytes;
            uint8_t *dst = base + static_cast<size_t>(slot) * row_bytes;
            LAJILAO_CUDA_CHECK(cudaMemcpy2DAsync(dst, dst_pitch, res, src_pitch, row_bytes,
                                                 static_cast<size_t>(T),
                                                 cudaMemcpyDeviceToDevice, c.stream->get()));
        }

        void run_layer(DeviceContext &c, int layer_idx, int pos, bool dyn)
        {
            LayerWeights &lw = layers[static_cast<size_t>(layer_idx)];
            set_device(c);
            cudaStream_t stream = c.stream->get();
            const int H = cfg.n_embd;
            const int q_dim = cfg.n_head * cfg.head_dim;
            const bool sliding = cfg.sw_pattern[static_cast<size_t>(layer_idx)] != 0;
            const int ring_cap = ring_cap_for(lw, max_context);

            capture_tap(c, layer_idx, c.res.as<float>(), 1);
            auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.q8_buf.data());
            fused_ops::rmsnorm_q8_1(c.res.as<float>(), lw.attn_norm.buf.as<float>(), q8,
                                    H, cfg.rms_eps, stream);
            {
                const GpuMatrix *ws[4] = {&lw.wq, &lw.wk, &lw.wv, &lw.wgate};
                float *ys[4] = {c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                                c.gate.as<float>()};
                project_q8_multi(c, q8, ws, ys, 4);
            }
            if (dyn)
            {
                if (kv_int8)
                    glimmer_kernels::qk_norm_rope_kv_int8_dyn(
                        c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                        lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                        lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                        lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                        c.pos_dev.as<int32_t>(), cfg.n_head, cfg.n_kv, cfg.head_dim,
                        cfg.rms_eps, cfg.rope_base, sliding, stream, ring_cap);
                else
                    glimmer_kernels::qk_norm_rope_kv_dyn(
                        c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                        lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                        lw.cache_k.data(), lw.cache_v.data(), c.pos_dev.as<int32_t>(),
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base,
                        sliding, stream, ring_cap);
            }
            else
            {
                if (kv_int8)
                    batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                        c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                        lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                        lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                        lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(), pos, 1,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base,
                        sliding, c.device, stream, ring_cap);
                else
                    batch_ops::qk_norm_rope_kv_batch_on_device(
                        c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                        lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                        lw.cache_k.data(), lw.cache_v.data(), pos, 1,
                        cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base,
                        sliding, c.device, stream, ring_cap);
            }
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            if (dyn)
            {
                if (kv_int8)
                    glimmer_kernels::gqa_attention_int8_dyn(
                        c.q.as<float>(), lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                        lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                        c.attn_out.as<float>(), c.pos_dev.as<int32_t>(), cfg.n_head,
                        cfg.n_kv, cfg.head_dim, sliding ? cfg.sliding_window : 0,
                        attn_scale, stream, ring_cap);
                else
                    glimmer_kernels::gqa_attention_dyn(
                        c.q.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                        c.attn_out.as<float>(), c.pos_dev.as<int32_t>(), cfg.n_head,
                        cfg.n_kv, cfg.head_dim, sliding ? cfg.sliding_window : 0,
                        attn_scale, stream, ring_cap);
            }
            else
            {
                if (kv_int8)
                    batch_ops::gqa_attention_batch_int8_on_device(
                        c.q.as<float>(), lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                        lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                        c.attn_out.as<float>(), pos, 1, cfg.n_head, cfg.n_kv,
                        cfg.head_dim, sliding ? cfg.sliding_window : 0, attn_scale,
                        c.device, stream, c.batch.attn_split.as<float>(), ring_cap);
                else
                    batch_ops::gqa_attention_batch_on_device(
                        c.q.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                        c.attn_out.as<float>(), pos, 1, cfg.n_head, cfg.n_kv,
                        cfg.head_dim, sliding ? cfg.sliding_window : 0, attn_scale,
                        c.device, stream, c.batch.attn_split.as<float>(), ring_cap);
            }
            fused_ops::attn_gate_q8_1(c.attn_out.as<float>(), c.gate.as<float>(), q8, q_dim, stream);
            project_q8(c, lw.wo, q8, c.branch.as<float>());
            fused_ops::residual_postnorm_pre_norm(
                c.res.as<float>(), c.branch.as<float>(),
                lw.post_attn_norm.buf.as<float>(), lw.ffn_norm.buf.as<float>(),
                c.res.as<float>(), c.x_norm.as<float>(), H, cfg.post_norm_eps, cfg.rms_eps, stream);
            fused_ops::quantize_q8_1(c.x_norm.as<float>(), q8, H, stream);
            {
                const GpuMatrix *ws[2] = {&lw.wffn_gate, &lw.wffn_up};
                float *ys[2] = {c.ffn_gate.as<float>(), c.ffn_up.as<float>()};
                project_q8_multi(c, q8, ws, ys, 2);
            }
            fused_ops::swiglu_q8_1(c.ffn_gate.as<float>(), c.ffn_up.as<float>(), q8, cfg.n_ff, stream);
            project_q8(c, lw.wffn_down, q8, c.branch.as<float>());
            glimmer_kernels::residual_postnorm(c.res.as<float>(), c.branch.as<float>(),
                                       lw.post_ffw_norm.buf.as<float>(), H, cfg.post_norm_eps, stream);
        }

        void run_output(DeviceContext &last, int pos, bool dyn)
        {
            set_device(last);
            cudaStream_t stream = last.stream->get();
            auto *q8 = static_cast<fused_ops::block_q8_1 *>(last.q8_buf.data());
            fused_ops::rmsnorm_q8_1(last.res.as<float>(), output_norm->buf.as<float>(), q8,
                                    cfg.n_embd, cfg.rms_eps, stream);
            project_q8(last, *output_weight, q8, last.logits.as<float>());
            fused_ops::softcap_scale_argmax(last.logits.as<float>(), last.logits.as<float>(),
                                            cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap,
                                            last.argmax.as<int32_t>(), stream);
            (void)pos;
            (void)dyn;
        }

        int32_t finish_argmax(DeviceContext &last, std::vector<float> *logits_out)
        {
            cudaStream_t stream = last.stream->get();
            if (logits_out)
            {
                if (tp_mode && output_weight0.has_value())
                {
                    copy_split_single_logits(logits_out);
                }
                else
                {
                    logits_out->resize(static_cast<size_t>(cfg.vocab_size));
                    last.stream->synchronize();
                    last.logits.copy_to_host(logits_out->data(),
                                             static_cast<size_t>(cfg.vocab_size) * sizeof(float));
                }
            }
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(argmax_host->data(), last.argmax.data(), sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream));
            last.stream->synchronize();
            int32_t result = 0;
            std::memcpy(&result, argmax_host->data(), sizeof(int32_t));
            return result;
        }

        // -----------------------------------------------------------------
        // TP vocab-parallel output head: GPU0 and GPU1 each project half of
        // the vocabulary, produce a local (value, index) argmax, then GPU1
        // merges the two halves. Fills the previously idle GPU0 during the
        // output projection on both single-token decode and DFlash verify.
        // -----------------------------------------------------------------
        void combine_output_tp(int T, bool batch)
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            cudaStream_t s0 = c0.stream->get();
            cudaStream_t s1 = c1.stream->get();
            const int v_lo = output_weight0->n;
            int32_t *out_ptr =
                batch ? c1.batch.argmax.as<int32_t>() : c1.argmax.as<int32_t>();
            const size_t bytes = static_cast<size_t>(T) * sizeof(float);
            if (use_p2p)
            {
                set_device(c0);
                split_output_event->record(s0);
                set_device(c1);
                split_output_event->wait(s1);
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                    c1.out_peer_val.data(), c1.device, c0.out_val.data(), c0.device, bytes, s1));
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                    c1.out_peer_idx.data(), c1.device, c0.out_idx.data(), c0.device, bytes, s1));
            }
            else
            {
                float *h_val = static_cast<float *>(split_output_host->data());
                int32_t *h_idx =
                    reinterpret_cast<int32_t *>(h_val + static_cast<size_t>(T));
                set_device(c0);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(h_val, c0.out_val.data(), bytes,
                                                   cudaMemcpyDeviceToHost, s0));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(h_idx, c0.out_idx.data(), bytes,
                                                   cudaMemcpyDeviceToHost, s0));
                c0.stream->synchronize();
                set_device(c1);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(c1.out_peer_val.data(), h_val, bytes,
                                                   cudaMemcpyHostToDevice, s1));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(c1.out_peer_idx.data(), h_idx, bytes,
                                                   cudaMemcpyHostToDevice, s1));
            }
            set_device(c1);
            fused_ops::combine_split_argmax(
                c1.out_peer_val.as<float>(), c1.out_peer_idx.as<int32_t>(),
                c1.out_val.as<float>(), c1.out_idx.as<int32_t>(), T, v_lo, out_ptr, s1);
        }

        void run_output_tp(int pos)
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            const int H = cfg.n_embd;
            auto run_local = [&](DeviceContext &c, int ci)
            {
                set_device(c);
                cudaStream_t stream = c.stream->get();
                auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.q8_buf.data());
                const GpuVec &norm = ci == 0 ? *output_norm0 : *output_norm;
                const GpuMatrix &w = ci == 0 ? *output_weight0 : *output_weight;
                fused_ops::rmsnorm_q8_1(c.res.as<float>(), norm.buf.as<float>(), q8, H,
                                        cfg.rms_eps, stream);
                project_q8(c, w, q8, c.logits.as<float>());
                fused_ops::softcap_scale_argmax_val(
                    c.logits.as<float>(), c.logits.as<float>(), w.n, cfg.logit_scale,
                    cfg.logit_softcap, c.out_val.as<float>(), c.out_idx.as<int32_t>(), stream);
            };
            run_local(c0, 0);
            run_local(c1, 1);
            combine_output_tp(1, false);
            (void)pos;
        }

        void run_output_batch_tp(int T)
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            const int H = cfg.n_embd;
            auto run_local = [&](DeviceContext &c, int ci)
            {
                set_device(c);
                cudaStream_t stream = c.stream->get();
                auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.batch.q8_buf.data());
                const GpuVec &norm = ci == 0 ? *output_norm0 : *output_norm;
                const GpuMatrix &w = ci == 0 ? *output_weight0 : *output_weight;
                float *logits = c.batch.logits.as<float>();
                batch_fused_ops::rmsnorm_q8_1_batch(c.batch.res.as<float>(),
                                                    norm.buf.as<float>(), q8, T, H,
                                                    cfg.rms_eps, stream);
                project_q8_batch(c, w, q8, logits, T);
                batch_fused_ops::softcap_scale_argmax_batch_val(
                    logits, logits, T, w.n, cfg.logit_scale, cfg.logit_softcap,
                    c.out_val.as<float>(), c.out_idx.as<int32_t>(), stream);
            };
            run_local(c0, 0);
            run_local(c1, 1);
            combine_output_tp(T, true);
        }

        void run_output_last_row_batch_tp(int T)
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            const int H = cfg.n_embd;
            auto run_local = [&](DeviceContext &c, int ci)
            {
                set_device(c);
                cudaStream_t stream = c.stream->get();
                auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.batch.q8_buf.data());
                const GpuVec &norm = ci == 0 ? *output_norm0 : *output_norm;
                const GpuMatrix &w = ci == 0 ? *output_weight0 : *output_weight;
                const float *res =
                    c.batch.res.as<float>() + static_cast<size_t>(T - 1) * H;
                float *logits = c.batch.logits.as<float>();
                fused_ops::rmsnorm_q8_1(res, norm.buf.as<float>(), q8, H, cfg.rms_eps, stream);
                tc_gemm::gemm_q4k_q8_1(w.buf.data(), q8, logits, w.k, w.n, 1, c.device,
                                       stream);
                fused_ops::softcap_scale_argmax_val(
                    logits, logits, w.n, cfg.logit_scale, cfg.logit_softcap,
                    c.out_val.as<float>(), c.out_idx.as<int32_t>(), stream);
            };
            run_local(c0, 0);
            run_local(c1, 1);
            combine_output_tp(1, true);
        }

        // Gather the two vocab-half logits buffers into c1.logits[0..V) for the
        // GPU sampler (sampling path only; greedy only needs the merged argmax).
        void gather_split_output_full_logits()
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            const int V = cfg.vocab_size;
            const int v_lo = output_weight0->n;
            const int v_hi = output_weight->n;
            cudaStream_t s0 = c0.stream->get();
            cudaStream_t s1 = c1.stream->get();
            // Stage GPU1's high half in batch.logits (allocated >= V floats even
            // for max_batch=1), then assemble [lo | hi] in c1.logits.
            set_device(c1);
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(c1.batch.logits.data(), c1.logits.data(),
                                               static_cast<size_t>(v_hi) * sizeof(float),
                                               cudaMemcpyDeviceToDevice, s1));
            if (use_p2p)
            {
                set_device(c0);
                split_output_event->record(s0);
                set_device(c1);
                split_output_event->wait(s1);
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                    c1.logits.data(), c1.device, c0.logits.data(), c0.device,
                    static_cast<size_t>(v_lo) * sizeof(float), s1));
            }
            else
            {
                float *h = static_cast<float *>(split_output_host->data());
                set_device(c0);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(h, c0.logits.data(),
                                                   static_cast<size_t>(v_lo) * sizeof(float),
                                                   cudaMemcpyDeviceToHost, s0));
                c0.stream->synchronize();
                set_device(c1);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(c1.logits.data(), h,
                                                   static_cast<size_t>(v_lo) * sizeof(float),
                                                   cudaMemcpyHostToDevice, s1));
            }
            set_device(c1);
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                static_cast<float *>(c1.logits.data()) + v_lo, c1.batch.logits.data(),
                static_cast<size_t>(v_hi) * sizeof(float), cudaMemcpyDeviceToDevice, s1));
            (void)V;
        }

        void copy_split_single_logits(std::vector<float> *logits_out)
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            const int v_lo = output_weight0->n;
            const int v_hi = output_weight->n;
            c0.stream->synchronize();
            c1.stream->synchronize();
            logits_out->resize(static_cast<size_t>(cfg.vocab_size));
            c0.logits.copy_to_host(logits_out->data(),
                                   static_cast<size_t>(v_lo) * sizeof(float));
            c1.logits.copy_to_host(logits_out->data() + v_lo,
                                   static_cast<size_t>(v_hi) * sizeof(float));
        }

        void copy_split_batch_logits(DeviceContext &d0, DeviceContext &d1, int T,
                                     float *logits_out)
        {
            const int v_lo = output_weight0->n;
            const int v_hi = output_weight->n;
            const int V = cfg.vocab_size;
            d0.stream->synchronize();
            d1.stream->synchronize();
            std::vector<float> lo(static_cast<size_t>(T) * v_lo);
            std::vector<float> hi(static_cast<size_t>(T) * v_hi);
            d0.batch.logits.copy_to_host(lo.data(),
                                         static_cast<size_t>(T) * v_lo * sizeof(float));
            d1.batch.logits.copy_to_host(hi.data(),
                                         static_cast<size_t>(T) * v_hi * sizeof(float));
            for (int t = 0; t < T; ++t)
            {
                float *dst = logits_out + static_cast<size_t>(t) * V;
                std::memcpy(dst, lo.data() + static_cast<size_t>(t) * v_lo,
                            static_cast<size_t>(v_lo) * sizeof(float));
                std::memcpy(dst + v_lo, hi.data() + static_cast<size_t>(t) * v_hi,
                            static_cast<size_t>(v_hi) * sizeof(float));
            }
        }

        void project_q8_batch(DeviceContext &c, const GpuMatrix &w, const void *x_q8, float *y,
                              int T)
        {
            tc_gemm::gemm_q4k_q8_1(w.buf.data(), x_q8, y, w.k, w.n, T, c.device,
                                   c.stream->get());
        }

        void run_embedding_batch(DeviceContext &d, const int32_t *token_ids, int T)
        {
            set_device(d);
            cudaStream_t stream = d.stream->get();
            const int H = cfg.n_embd;
            if (static_cast<size_t>(H) * sizeof(__half) > d.q8_buf.bytes())
                throw std::runtime_error("embedding scratch exceeds q8_buf workspace");
            float *res = d.batch.res.as<float>();
            for (int t = 0; t < T; ++t)
            {
                glimmer_kernels::q4k_dequant_tile(token_embd->buf.as<uint8_t>(),
                                          token_ids[t], d.q8_buf.data(), H, 1, stream);
                glimmer_kernels::f16_to_f32(d.q8_buf.data(), res + static_cast<size_t>(t) * H, H,
                                    stream);
                glimmer_kernels::unit_rmsnorm_inplace(res + static_cast<size_t>(t) * H, H,
                                              cfg.rms_eps, stream);
            }
        }

        void run_layer_batch(DeviceContext &c, int layer_idx, int pos0, int T,
                             int tap_slot = 0)
        {
            LayerWeights &lw = layers[static_cast<size_t>(layer_idx)];
            set_device(c);
            cudaStream_t stream = c.stream->get();
            const int H = cfg.n_embd;
            const int q_dim = cfg.n_head * cfg.head_dim;
            const int FF = cfg.n_ff;
            const bool sliding = cfg.sw_pattern[static_cast<size_t>(layer_idx)] != 0;
            const int ring_cap = ring_cap_for(lw, max_context);

            capture_tap(c, layer_idx, c.batch.res.as<float>(), T, tap_slot);
            auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.batch.q8_buf.data());
            float *res = c.batch.res.as<float>();
            float *branch = c.batch.branch.as<float>();
            float *x_norm = c.batch.x_norm.as<float>();
            float *q = c.batch.q.as<float>();
            float *k = c.batch.k.as<float>();
            float *v = c.batch.v.as<float>();
            float *gate = c.batch.gate.as<float>();
            float *attn_out = c.batch.attn_out.as<float>();
            float *ffn_gate = c.batch.ffn_gate.as<float>();
            float *ffn_up = c.batch.ffn_up.as<float>();

            const bool reuse_packed = prepack_reuse && T >= 17;
            auto prepack_act = [&](int K)
            {
                if (reuse_packed)
                    tc_gemm::prepack_q8_1_mmq(q8, c.batch.q8_packed.data(), K, T,
                                              c.device, stream);
            };
            auto project_act = [&](const GpuMatrix &w, float *y)
            {
                if (reuse_packed)
                    tc_gemm::gemm_q4k_q8_1_packed(w.buf.data(), c.batch.q8_packed.data(),
                                                  y, w.k, w.n, T, c.device, stream);
                else
                    project_q8_batch(c, w, q8, y, T);
            };

            batch_fused_ops::rmsnorm_q8_1_batch(res, lw.attn_norm.buf.as<float>(), q8, T, H,
                                                cfg.rms_eps, stream);
            if (reuse_packed)
            {
                prepack_act(H);
                project_act(lw.wq, q);
                project_act(lw.wk, k);
                project_act(lw.wv, v);
                project_act(lw.wgate, gate);
            }
            else
            {
                const GpuMatrix *ws[4] = {&lw.wq, &lw.wk, &lw.wv, &lw.wgate};
                float *ys[4] = {q, k, v, gate};
                project_q8_batch_multi(c, T, q8, ws, ys, 4);
            }

            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
            if (kv_int8)
            {
                batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                    q, k, v, lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                    lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                    lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(), pos0, T,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base,
                    sliding, c.device, stream, ring_cap);
                batch_ops::gqa_attention_batch_int8_on_device(
                    q, lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                    lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(), attn_out,
                    pos0, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                    sliding ? cfg.sliding_window : 0, attn_scale, c.device, stream,
                    c.batch.attn_split.as<float>(), ring_cap);
            }
            else
            {
                batch_ops::qk_norm_rope_kv_batch_on_device(
                    q, k, v, lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                    lw.cache_k.data(), lw.cache_v.data(), pos0, T,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base,
                    sliding, c.device, stream, ring_cap);
                batch_ops::gqa_attention_batch_on_device(
                    q, lw.cache_k.data(), lw.cache_v.data(), attn_out, pos0, T,
                    cfg.n_head, cfg.n_kv, cfg.head_dim,
                    sliding ? cfg.sliding_window : 0, attn_scale, c.device, stream,
                    c.batch.attn_split.as<float>(), ring_cap);
            }

            batch_fused_ops::attn_gate_q8_1_batch(attn_out, gate, q8, T, q_dim, stream);
            prepack_act(q_dim);
            project_act(lw.wo, branch);

            (void)x_norm;
            batch_fused_ops::residual_postnorm_pre_norm_q8_1_batch(
                res, branch, lw.post_attn_norm.buf.as<float>(), lw.ffn_norm.buf.as<float>(),
                res, q8, T, H, cfg.post_norm_eps, cfg.rms_eps, stream);
            prepack_act(H);
            if (reuse_packed)
            {
                project_act(lw.wffn_gate, ffn_gate);
                project_act(lw.wffn_up, ffn_up);
            }
            else
            {
                const GpuMatrix *ws[2] = {&lw.wffn_gate, &lw.wffn_up};
                float *ys[2] = {ffn_gate, ffn_up};
                project_q8_batch_multi(c, T, q8, ws, ys, 2);
            }

            batch_fused_ops::swiglu_q8_1_batch(ffn_gate, ffn_up, q8, T, FF, stream);
            prepack_act(FF);
            project_act(lw.wffn_down, branch);
            batch_fused_ops::residual_postnorm_batch(branch, lw.post_ffw_norm.buf.as<float>(),
                                                     res, T, H, cfg.post_norm_eps, stream);
        }

        struct TpAllReduce
        {
            float *peer0 = nullptr;
            float *peer1 = nullptr;
            int slot = -1;
            bool used = false;
        };

        // Start the TP allreduce exchange. With direct peer access, each GPU
        // records a send event after its partial buffer is ready and the peer
        // consumer kernel reads that partial directly over peer memory (no
        // receive copy, no add_inplace). `alt=false` uses branch for the
        // attention partial and `alt=true` uses x_norm for the FFN partial so
        // the two stages never overwrite a buffer the peer is still reading.
        // Without P2P, falls back to pinned-host reduce into the buffer.
        TpAllReduce tp_allreduce_begin(bool use_batch, int rows, bool alt)
        {
            const int count = rows * cfg.n_embd;
            const size_t bytes = static_cast<size_t>(count) * sizeof(float);
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            float *b0 = use_batch
                            ? (alt ? c0.batch.x_norm.as<float>() : c0.batch.branch.as<float>())
                            : (alt ? c0.x_norm.as<float>() : c0.branch.as<float>());
            float *b1 = use_batch
                            ? (alt ? c1.batch.x_norm.as<float>() : c1.batch.branch.as<float>())
                            : (alt ? c1.x_norm.as<float>() : c1.branch.as<float>());
            cudaStream_t s0 = c0.stream->get();
            cudaStream_t s1 = c1.stream->get();
            TpAllReduce h;
            if (!use_p2p)
            {
                float *h0 = static_cast<float *>(tp_allreduce_host[0]->data());
                float *h1 = static_cast<float *>(tp_allreduce_host[1]->data());
                set_device(c0);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(h0, b0, bytes, cudaMemcpyDeviceToHost, s0));
                set_device(c1);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(h1, b1, bytes, cudaMemcpyDeviceToHost, s1));
                set_device(c0);
                c0.stream->synchronize();
                set_device(c1);
                c1.stream->synchronize();
                for (int i = 0; i < count; ++i)
                    h0[i] += h1[i];
                set_device(c0);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(b0, h0, bytes, cudaMemcpyHostToDevice, s0));
                set_device(c1);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(b1, h0, bytes, cudaMemcpyHostToDevice, s1));
                set_device(c0);
                c0.stream->synchronize();
                set_device(c1);
                c1.stream->synchronize();
                return h;
            }
            const int slot = tp_slot_counter++ & 1;
            if (use_direct_peer)
            {
                set_device(c0);
                tp_send_event[0][static_cast<size_t>(slot)]->record(s0);
                set_device(c1);
                tp_send_event[1][static_cast<size_t>(slot)]->record(s1);
                set_device(c0);
                tp_send_event[1][static_cast<size_t>(slot)]->wait(s0);
                set_device(c1);
                tp_send_event[0][static_cast<size_t>(slot)]->wait(s1);
                h.peer0 = b1;
                h.peer1 = b0;
                h.slot = -1;
                h.used = false;
                return h;
            }
            DeviceBuffer &r0 = tp_recv[0][static_cast<size_t>(slot)];
            DeviceBuffer &r1 = tp_recv[1][static_cast<size_t>(slot)];
            // GPU0 -> GPU1 receive buffer.
            set_device(c0);
            if (tp_recv_used[1][slot])
                tp_free_event[1][static_cast<size_t>(slot)]->wait(s0);
            LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(r1.data(), c1.device, b0, c0.device, bytes, s0));
            tp_send_event[0][static_cast<size_t>(slot)]->record(s0);
            tp_recv_used[1][slot] = true;
            // GPU1 -> GPU0 receive buffer.
            set_device(c1);
            if (tp_recv_used[0][slot])
                tp_free_event[0][static_cast<size_t>(slot)]->wait(s1);
            LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(r0.data(), c0.device, b1, c1.device, bytes, s1));
            tp_send_event[1][static_cast<size_t>(slot)]->record(s1);
            tp_recv_used[0][slot] = true;
            // Consumer streams wait for the incoming peer partial.
            set_device(c0);
            tp_send_event[1][static_cast<size_t>(slot)]->wait(s0);
            set_device(c1);
            tp_send_event[0][static_cast<size_t>(slot)]->wait(s1);
            h.peer0 = r0.as<float>();
            h.peer1 = r1.as<float>();
            h.slot = slot;
            h.used = true;
            return h;
        }

        void tp_allreduce_release_one(const TpAllReduce &h, int ci)
        {
            if (!h.used || h.slot < 0)
                return;
            DeviceContext &c = *ctx[static_cast<size_t>(ci)];
            set_device(c);
            tp_free_event[static_cast<size_t>(ci)][static_cast<size_t>(h.slot)]->record(
                c.stream->get());
        }

        void run_layer_tp_pair(int layer_idx, int pos)
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            const int H = cfg.n_embd;
            const int q_dim = cfg.n_head * cfg.head_dim;
            const int q_local = q_dim / 2;
            const int ff_local = cfg.n_ff / 2;
            const int local_head = cfg.n_head / 2;
            const int local_kv = cfg.n_kv / 2;
            const bool sliding = cfg.sw_pattern[static_cast<size_t>(layer_idx)] != 0;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

            auto attn_stage = [&](DeviceContext &c, int ci)
            {
                LayerWeights &lw = tp_layers[static_cast<size_t>(layer_idx)]
                                             [static_cast<size_t>(ci)];
                const int ring_cap = ring_cap_for(lw, max_context);
                set_device(c);
                cudaStream_t stream = c.stream->get();
                capture_tap(c, layer_idx, c.res.as<float>(), 1);
                auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.q8_buf.data());
                fused_ops::rmsnorm_q8_1(c.res.as<float>(), lw.attn_norm.buf.as<float>(), q8, H,
                                        cfg.rms_eps, stream);
                {
                    const GpuMatrix *ws[4] = {&lw.wq, &lw.wk, &lw.wv, &lw.wgate};
                    float *ys[4] = {c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                                    c.gate.as<float>()};
                    project_q8_multi(c, q8, ws, ys, 4);
                }
                if (kv_int8)
                {
                    batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                        c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                        lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                        lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                        lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(), pos, 1,
                        local_head, local_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base,
                        sliding, c.device, stream, ring_cap);
                    batch_ops::gqa_attention_batch_int8_on_device(
                        c.q.as<float>(), lw.cache_k.as<int8_t>(), lw.cache_v.as<int8_t>(),
                        lw.cache_k_scale.as<float>(), lw.cache_v_scale.as<float>(),
                        c.attn_out.as<float>(), pos, 1, local_head, local_kv, cfg.head_dim,
                        sliding ? cfg.sliding_window : 0, attn_scale, c.device, stream,
                        c.batch.attn_split.as<float>(), ring_cap);
                }
                else
                {
                    batch_ops::qk_norm_rope_kv_batch_on_device(
                        c.q.as<float>(), c.k.as<float>(), c.v.as<float>(),
                        lw.q_norm.buf.as<float>(), lw.k_norm.buf.as<float>(),
                        lw.cache_k.data(), lw.cache_v.data(), pos, 1, local_head, local_kv,
                        cfg.head_dim, cfg.rms_eps, cfg.rope_base, sliding, c.device, stream,
                        ring_cap);
                    batch_ops::gqa_attention_batch_on_device(
                        c.q.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                        c.attn_out.as<float>(), pos, 1, local_head, local_kv, cfg.head_dim,
                        sliding ? cfg.sliding_window : 0, attn_scale, c.device, stream,
                        c.batch.attn_split.as<float>(), ring_cap);
                }
                fused_ops::attn_gate_q8_1(c.attn_out.as<float>(), c.gate.as<float>(), q8, q_local,
                                          stream);
                project_q8(c, lw.wo, q8, c.branch.as<float>());
            };
            attn_stage(c0, 0);
            attn_stage(c1, 1);
            TpAllReduce ar_attn = tp_allreduce_begin(false, 1, false);

            auto ffn_stage = [&](DeviceContext &c, int ci)
            {
                LayerWeights &lw = tp_layers[static_cast<size_t>(layer_idx)]
                                             [static_cast<size_t>(ci)];
                set_device(c);
                cudaStream_t stream = c.stream->get();
                auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.q8_buf.data());
                float *peer = ci == 0 ? ar_attn.peer0 : ar_attn.peer1;
                fused_ops::residual_postnorm_pre_norm_add_q8_1(
                    c.res.as<float>(), c.branch.as<float>(), peer,
                    lw.post_attn_norm.buf.as<float>(), lw.ffn_norm.buf.as<float>(),
                    c.res.as<float>(), q8, H, cfg.post_norm_eps, cfg.rms_eps, stream);
                tp_allreduce_release_one(ar_attn, ci);
                {
                    const GpuMatrix *ws[2] = {&lw.wffn_gate, &lw.wffn_up};
                    float *ys[2] = {c.ffn_gate.as<float>(), c.ffn_up.as<float>()};
                    project_q8_multi(c, q8, ws, ys, 2);
                }
                fused_ops::swiglu_q8_1(c.ffn_gate.as<float>(), c.ffn_up.as<float>(), q8,
                                       ff_local, stream);
                project_q8(c, lw.wffn_down, q8, c.x_norm.as<float>());
            };
            ffn_stage(c0, 0);
            ffn_stage(c1, 1);
            TpAllReduce ar_ffn = tp_allreduce_begin(false, 1, true);

            for (int ci = 0; ci < 2; ++ci)
            {
                DeviceContext &c = *ctx[static_cast<size_t>(ci)];
                LayerWeights &lw = tp_layers[static_cast<size_t>(layer_idx)]
                                             [static_cast<size_t>(ci)];
                set_device(c);
                float *peer = ci == 0 ? ar_ffn.peer0 : ar_ffn.peer1;
                glimmer_kernels::residual_postnorm_add(
                    c.res.as<float>(), c.x_norm.as<float>(), peer,
                    lw.post_ffw_norm.buf.as<float>(), H, cfg.post_norm_eps,
                    c.stream->get());
                tp_allreduce_release_one(ar_ffn, ci);
            }
        }

        void run_layer_batch_tp_pair(int layer_idx, int pos0, int T, int tap_slot = 0)
        {
            DeviceContext &c0 = *ctx[0];
            DeviceContext &c1 = *ctx[1];
            const int H = cfg.n_embd;
            const int q_dim = cfg.n_head * cfg.head_dim;
            const int q_local = q_dim / 2;
            const int ff_local = cfg.n_ff / 2;
            const int local_head = cfg.n_head / 2;
            const int local_kv = cfg.n_kv / 2;
            const bool sliding = cfg.sw_pattern[static_cast<size_t>(layer_idx)] != 0;
            const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

            auto stage_attn = [&](DeviceContext &c, int ci)
            {
                LayerWeights &lw = tp_layers[static_cast<size_t>(layer_idx)]
                                             [static_cast<size_t>(ci)];
                const int ring_cap = ring_cap_for(lw, max_context);
                set_device(c);
                cudaStream_t stream = c.stream->get();
                capture_tap(c, layer_idx, c.batch.res.as<float>(), T, tap_slot);
                auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.batch.q8_buf.data());
                const bool reuse_packed = prepack_reuse && T >= 17;
                auto prepack_act = [&](int K)
                {
                    if (reuse_packed)
                        tc_gemm::prepack_q8_1_mmq(q8, c.batch.q8_packed.data(), K, T, c.device,
                                                  stream);
                };
                auto project_act = [&](const GpuMatrix &w, float *y)
                {
                    if (reuse_packed)
                        tc_gemm::gemm_q4k_q8_1_packed(w.buf.data(), c.batch.q8_packed.data(), y,
                                                      w.k, w.n, T, c.device, stream);
                    else
                        project_q8_batch(c, w, q8, y, T);
                };
                batch_fused_ops::rmsnorm_q8_1_batch(c.batch.res.as<float>(),
                                                    lw.attn_norm.buf.as<float>(), q8, T, H,
                                                    cfg.rms_eps, stream);
                if (reuse_packed)
                {
                    prepack_act(H);
                    project_act(lw.wq, c.batch.q.as<float>());
                    project_act(lw.wk, c.batch.k.as<float>());
                    project_act(lw.wv, c.batch.v.as<float>());
                    project_act(lw.wgate, c.batch.gate.as<float>());
                }
                else
                {
                    const GpuMatrix *ws[4] = {&lw.wq, &lw.wk, &lw.wv, &lw.wgate};
                    float *ys[4] = {c.batch.q.as<float>(), c.batch.k.as<float>(),
                                    c.batch.v.as<float>(), c.batch.gate.as<float>()};
                    project_q8_batch_multi(c, T, q8, ws, ys, 4);
                }
                if (kv_int8)
                {
                    batch_ops::qk_norm_rope_kv_batch_int8_on_device(
                        c.batch.q.as<float>(), c.batch.k.as<float>(),
                        c.batch.v.as<float>(), lw.q_norm.buf.as<float>(),
                        lw.k_norm.buf.as<float>(), lw.cache_k.as<int8_t>(),
                        lw.cache_v.as<int8_t>(), lw.cache_k_scale.as<float>(),
                        lw.cache_v_scale.as<float>(), pos0, T, local_head, local_kv,
                        cfg.head_dim, cfg.rms_eps, cfg.rope_base, sliding, c.device,
                        stream, ring_cap);
                    batch_ops::gqa_attention_batch_int8_on_device(
                        c.batch.q.as<float>(), lw.cache_k.as<int8_t>(),
                        lw.cache_v.as<int8_t>(), lw.cache_k_scale.as<float>(),
                        lw.cache_v_scale.as<float>(), c.batch.attn_out.as<float>(), pos0,
                        T, local_head, local_kv, cfg.head_dim,
                        sliding ? cfg.sliding_window : 0, attn_scale, c.device, stream,
                        c.batch.attn_split.as<float>(), ring_cap);
                }
                else
                {
                    batch_ops::qk_norm_rope_kv_batch_on_device(
                        c.batch.q.as<float>(), c.batch.k.as<float>(),
                        c.batch.v.as<float>(), lw.q_norm.buf.as<float>(),
                        lw.k_norm.buf.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                        pos0, T, local_head, local_kv, cfg.head_dim, cfg.rms_eps,
                        cfg.rope_base, sliding, c.device, stream, ring_cap);
                    batch_ops::gqa_attention_batch_on_device(
                        c.batch.q.as<float>(), lw.cache_k.data(), lw.cache_v.data(),
                        c.batch.attn_out.as<float>(), pos0, T, local_head, local_kv,
                        cfg.head_dim, sliding ? cfg.sliding_window : 0, attn_scale,
                        c.device, stream, c.batch.attn_split.as<float>(), ring_cap);
                }
                batch_fused_ops::attn_gate_q8_1_batch(c.batch.attn_out.as<float>(),
                                                      c.batch.gate.as<float>(), q8, T, q_local,
                                                      stream);
                prepack_act(q_local);
                project_act(lw.wo, c.batch.branch.as<float>());
            };
            stage_attn(c0, 0);
            stage_attn(c1, 1);
            TpAllReduce ar_attn = tp_allreduce_begin(true, T, false);

            auto stage_ffn = [&](DeviceContext &c, int ci)
            {
                LayerWeights &lw = tp_layers[static_cast<size_t>(layer_idx)]
                                             [static_cast<size_t>(ci)];
                set_device(c);
                cudaStream_t stream = c.stream->get();
                auto *q8 = static_cast<fused_ops::block_q8_1 *>(c.batch.q8_buf.data());
                const bool reuse_packed = prepack_reuse && T >= 17;
                auto prepack_act = [&](int K)
                {
                    if (reuse_packed)
                        tc_gemm::prepack_q8_1_mmq(q8, c.batch.q8_packed.data(), K, T, c.device,
                                                  stream);
                };
                auto project_act = [&](const GpuMatrix &w, float *y)
                {
                    if (reuse_packed)
                        tc_gemm::gemm_q4k_q8_1_packed(w.buf.data(), c.batch.q8_packed.data(), y,
                                                      w.k, w.n, T, c.device, stream);
                    else
                        project_q8_batch(c, w, q8, y, T);
                };
                float *peer = ci == 0 ? ar_attn.peer0 : ar_attn.peer1;
                batch_fused_ops::residual_postnorm_pre_norm_add_q8_1_batch(
                    c.batch.res.as<float>(), c.batch.branch.as<float>(), peer,
                    lw.post_attn_norm.buf.as<float>(), lw.ffn_norm.buf.as<float>(),
                    c.batch.res.as<float>(), q8, T, H, cfg.post_norm_eps, cfg.rms_eps, stream);
                tp_allreduce_release_one(ar_attn, ci);
                prepack_act(H);
                if (reuse_packed)
                {
                    project_act(lw.wffn_gate, c.batch.ffn_gate.as<float>());
                    project_act(lw.wffn_up, c.batch.ffn_up.as<float>());
                }
                else
                {
                    const GpuMatrix *ws[2] = {&lw.wffn_gate, &lw.wffn_up};
                    float *ys[2] = {c.batch.ffn_gate.as<float>(),
                                    c.batch.ffn_up.as<float>()};
                    project_q8_batch_multi(c, T, q8, ws, ys, 2);
                }
                batch_fused_ops::swiglu_q8_1_batch(c.batch.ffn_gate.as<float>(),
                                                   c.batch.ffn_up.as<float>(), q8, T, ff_local,
                                                   stream);
                prepack_act(ff_local);
                project_act(lw.wffn_down, c.batch.x_norm.as<float>());
            };
            stage_ffn(c0, 0);
            stage_ffn(c1, 1);
            TpAllReduce ar_ffn = tp_allreduce_begin(true, T, true);

            for (int ci = 0; ci < 2; ++ci)
            {
                DeviceContext &c = *ctx[static_cast<size_t>(ci)];
                LayerWeights &lw = tp_layers[static_cast<size_t>(layer_idx)]
                                             [static_cast<size_t>(ci)];
                set_device(c);
                float *peer = ci == 0 ? ar_ffn.peer0 : ar_ffn.peer1;
                batch_fused_ops::residual_postnorm_add_batch(
                    c.batch.x_norm.as<float>(), peer, lw.post_ffw_norm.buf.as<float>(),
                    c.batch.res.as<float>(), T, H, cfg.post_norm_eps, c.stream->get());
                tp_allreduce_release_one(ar_ffn, ci);
            }
        }

        int32_t forward_prefill_chunk_tp(const int32_t *token_ids, int T, int pos0,
                                         bool need_output, std::vector<float> *logits_out)
        {
            DeviceContext &d0 = *ctx[0];
            DeviceContext &d1 = *ctx[1];
            run_embedding_batch(d0, token_ids, T);
            set_device(d0);
            d0.boundary_event->record(d0.stream->get());
            transfer_boundary_batch(T);
            for (int l = 0; l < cfg.n_layers; ++l)
                run_layer_batch_tp_pair(l, pos0, T);
            if (tap_enabled)
                gather_taps(T);
            record_kv_tokens(pos0, token_ids, T);
            position = pos0 + T;
            if (!need_output)
                return 0;
            run_output_last_row_batch_tp(T);
            set_device(d1);
            cudaStream_t s1 = d1.stream->get();
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(batch_argmax_host->data(),
                                               d1.batch.argmax.data(), sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, s1));
            if (logits_out)
            {
                logits_out->resize(static_cast<size_t>(cfg.vocab_size));
                d1.stream->synchronize();
                d0.stream->synchronize();
                const int v_lo = output_weight0->n;
                const int v_hi = output_weight->n;
                d0.batch.logits.copy_to_host(logits_out->data(),
                                             static_cast<size_t>(v_lo) * sizeof(float));
                d1.batch.logits.copy_to_host(logits_out->data() + v_lo,
                                             static_cast<size_t>(v_hi) * sizeof(float));
            }
            else
            {
                d1.stream->synchronize();
            }
            return *static_cast<const int32_t *>(batch_argmax_host->data());
        }

        int32_t forward_token_tp(int32_t token_id, int pos, std::vector<float> *logits_out)
        {
            DeviceContext &d0 = *ctx[0];
            DeviceContext &d1 = *ctx[1];
            run_embedding(d0, token_id, false);
            set_device(d0);
            d0.boundary_event->record(d0.stream->get());
            transfer_boundary();
            for (int l = 0; l < cfg.n_layers; ++l)
                run_layer_tp_pair(l, pos);
            run_output_tp(pos);
            return finish_argmax(d1, logits_out);
        }

        int32_t forward_batch_tp(const int32_t *token_ids, int T, int32_t *argmax_out,
                                 float *logits_out)
        {
            const int pos0 = position;
            DeviceContext &d0 = *ctx[0];
            DeviceContext &d1 = *ctx[1];
            run_embedding_batch(d0, token_ids, T);
            set_device(d0);
            d0.boundary_event->record(d0.stream->get());
            transfer_boundary_batch(T);
            for (int l = 0; l < cfg.n_layers; ++l)
                run_layer_batch_tp_pair(l, pos0, T);
            run_output_batch_tp(T);
            const int32_t result = finish_batch(d1, T, argmax_out, logits_out);
            record_kv_tokens(pos0, token_ids, T);
            position = pos0 + T;
            if (tap_enabled)
                gather_taps(T);
            return result;
        }

        void run_output_batch(DeviceContext &last, int T)
        {
            set_device(last);
            cudaStream_t stream = last.stream->get();
            const int H = cfg.n_embd;
            auto *q8 = static_cast<fused_ops::block_q8_1 *>(last.batch.q8_buf.data());
            float *res = last.batch.res.as<float>();
            float *logits = last.batch.logits.as<float>();
            batch_fused_ops::rmsnorm_q8_1_batch(res, output_norm->buf.as<float>(), q8, T, H,
                                                cfg.rms_eps, stream);
            project_q8_batch(last, *output_weight, q8, logits, T);
            batch_fused_ops::softcap_scale_argmax_batch(
                logits, logits, T, cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap,
                last.batch.argmax.as<int32_t>(), stream);
        }

        void run_output_last_row_batch(DeviceContext &last, int T)
        {
            set_device(last);
            cudaStream_t stream = last.stream->get();
            const int H = cfg.n_embd;
            auto *q8 = static_cast<fused_ops::block_q8_1 *>(last.batch.q8_buf.data());
            const float *res = last.batch.res.as<float>() + static_cast<size_t>(T - 1) * H;
            float *logits = last.batch.logits.as<float>();
            fused_ops::rmsnorm_q8_1(res, output_norm->buf.as<float>(), q8, H, cfg.rms_eps, stream);
            tc_gemm::gemm_q4k_q8_1(output_weight->buf.data(), q8, logits, H, cfg.vocab_size, 1,
                                   last.device, stream);
            fused_ops::softcap_scale_argmax(logits, logits, cfg.vocab_size, cfg.logit_scale,
                                            cfg.logit_softcap,
                                            last.batch.argmax.as<int32_t>(), stream);
        }

        int32_t finish_batch(DeviceContext &last, int T, int32_t *argmax_out, float *logits_out)
        {
            cudaStream_t stream = last.stream->get();
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(batch_argmax_host->data(),
                                               last.batch.argmax.data(),
                                               static_cast<size_t>(T) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream));
            last.stream->synchronize();
            const auto *h = static_cast<const int32_t *>(batch_argmax_host->data());
            if (argmax_out)
                std::memcpy(argmax_out, h, static_cast<size_t>(T) * sizeof(int32_t));
            if (logits_out)
            {
                if (tp_mode && output_weight0.has_value())
                    copy_split_batch_logits(*ctx[0], last, T, logits_out);
                else
                    last.batch.logits.copy_to_host(
                        logits_out,
                        static_cast<size_t>(T) * static_cast<size_t>(cfg.vocab_size) *
                            sizeof(float));
            }
            return h[T - 1];
        }

        void clear_tap_capture_state()
        {
            for (int i = 0; i < 2; ++i)
            {
                if (i < num_gpus && ctx[static_cast<size_t>(i)] && ctx[static_cast<size_t>(i)]->tap_local)
                {
                    const size_t bytes = ctx[static_cast<size_t>(i)]->tap_local->bytes();
                    if (alloc_bytes[i] >= bytes)
                        alloc_bytes[i] -= bytes;
                    else
                        alloc_bytes[i] = 0;
                    ctx[static_cast<size_t>(i)]->tap_local.reset();
                }
                if (i < num_gpus && ctx[static_cast<size_t>(i)])
                    ctx[static_cast<size_t>(i)]->tap_local_count = 0;
                tap_local_global_by_ctx[i].clear();
            }
            if (taps_final)
            {
                if (tap_final_ctx_index >= 0 && tap_final_ctx_index < num_gpus)
                {
                    const size_t bytes = taps_final->bytes();
                    if (alloc_bytes[tap_final_ctx_index] >= bytes)
                        alloc_bytes[tap_final_ctx_index] -= bytes;
                    else
                        alloc_bytes[tap_final_ctx_index] = 0;
                }
                taps_final.reset();
            }
            taps_staging.reset();
            tap_final_slot_bytes = 0;
            for (int i = 0; i < 2; ++i)
            {
                pipe_tap_gather_done[i].reset();
                pipe_tap_ready[i].reset();
                pipe_inject_done[i].reset();
            }
            tap_pipe_events_ready = false;
            tap_enabled = false;
            tap_device = -1;
            tap_final_ctx_index = -1;
            last_taps_rows_ = 0;
            tap_layers.clear();
            tap_global_idx_by_layer.clear();
            tap_local_slot_by_layer.clear();
        }

        void enable_tap_capture_impl(bool enabled, int target_device,
                                     const std::vector<int> &layer_indices)
        {
            if (!enabled)
            {
                if (tap_enabled || taps_final)
                    clear_tap_capture_state();
                return;
            }
            std::vector<int> layers = layer_indices;
            if (layers.empty())
                layers = {2, 14, 26, 38, 50};
            if (layers.empty())
                throw std::runtime_error("enable_tap_capture: layer_indices must not be empty");
            for (size_t i = 0; i < layers.size(); ++i)
            {
                if (layers[i] < 0 || layers[i] >= cfg.n_layers)
                {
                    std::ostringstream msg;
                    msg << "enable_tap_capture: layer index " << layers[i]
                        << " out of range [0," << cfg.n_layers << ')';
                    throw std::runtime_error(msg.str());
                }
                for (size_t j = 0; j < i; ++j)
                    if (layers[j] == layers[i])
                        throw std::runtime_error("enable_tap_capture: duplicate layer index");
            }

            int dev = target_device;
            if (dev < 0)
                dev = ctx[static_cast<size_t>(num_gpus - 1)]->device;
            int tci = -1;
            for (int i = 0; i < num_gpus; ++i)
                if (ctx[static_cast<size_t>(i)]->device == dev)
                    tci = i;
            if (tci < 0)
            {
                std::ostringstream msg;
                msg << "enable_tap_capture: target device " << dev
                    << " is not one of the model devices";
                throw std::runtime_error(msg.str());
            }

            const bool same = tap_enabled && tap_device == dev && tap_final_ctx_index == tci &&
                              tap_layers == layers && taps_final.has_value();
            if (same)
                return;
            if (tap_enabled || taps_final)
                clear_tap_capture_state();

            tap_layers = layers;
            tap_device = dev;
            tap_final_ctx_index = tci;
            last_taps_rows_ = 0;
            const int n_taps = static_cast<int>(layers.size());
            const int H = cfg.n_embd;
            tap_global_idx_by_layer.assign(static_cast<size_t>(cfg.n_layers), -1);
            tap_local_slot_by_layer.assign(static_cast<size_t>(cfg.n_layers), -1);

            for (int g = 0; g < n_taps; ++g)
            {
                const int l = layers[static_cast<size_t>(g)];
                const int ci = tp_mode ? tci : ((num_gpus == 2 && l >= split_layer) ? 1 : 0);
                const int slot = static_cast<int>(tap_local_global_by_ctx[ci].size());
                tap_local_global_by_ctx[ci].push_back(g);
                tap_global_idx_by_layer[static_cast<size_t>(l)] = g;
                tap_local_slot_by_layer[static_cast<size_t>(l)] = slot;
            }

            const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
            for (int i = 0; i < num_gpus; ++i)
            {
                const int nloc = static_cast<int>(tap_local_global_by_ctx[i].size());
                DeviceContext &c = *ctx[static_cast<size_t>(i)];
                c.tap_local_count = nloc;
                if (nloc > 0)
                {
                    const size_t bytes = 2u * static_cast<size_t>(max_batch) *
                                         static_cast<size_t>(nloc) * row_bytes;
                    c.tap_local.emplace(c.device, bytes);
                    alloc_bytes[i] += bytes;
                }
            }
            tap_final_slot_bytes = static_cast<size_t>(max_batch) *
                                   static_cast<size_t>(n_taps) * row_bytes;
            const size_t final_bytes = 2u * tap_final_slot_bytes;
            taps_final.emplace(dev, final_bytes);
            alloc_bytes[tci] += final_bytes;
            tap_enabled = true;
        }

        const float *taps_final_slot_ptr(int tap_slot) const
        {
            return reinterpret_cast<const float *>(taps_final->as<uint8_t>() +
                                                   static_cast<size_t>(tap_slot) *
                                                       tap_final_slot_bytes);
        }

        void gather_taps(int T, int tap_slot = 0, bool async = false)
        {
            if (!tap_enabled)
                return;
            if (!taps_final)
                throw std::runtime_error("gather_taps: tap buffers are not allocated");
            if (T <= 0 || T > max_batch)
                throw std::runtime_error("gather_taps: T out of range");
            if (tap_slot < 0 || tap_slot > 1)
                throw std::runtime_error("gather_taps: tap_slot out of range");
            if (async && !use_p2p)
                throw std::runtime_error("gather_taps: async requires P2P");
            const int H = cfg.n_embd;
            const int n_taps = static_cast<int>(tap_layers.size());
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
            const size_t dst_pitch = static_cast<size_t>(n_taps) * row_bytes;
            DeviceContext &tap_ctx = *ctx[static_cast<size_t>(tap_final_ctx_index)];
            uint8_t *final_ptr = taps_final->as<uint8_t>() +
                                 static_cast<size_t>(tap_slot) * tap_final_slot_bytes;

            bool need_stage = false;
            for (int i = 0; i < num_gpus; ++i)
            {
                DeviceContext &src = *ctx[static_cast<size_t>(i)];
                if (src.tap_local && src.tap_local_count > 0 && src.device != tap_device &&
                    !use_p2p)
                    need_stage = true;
            }
            const size_t stage_bytes = static_cast<size_t>(max_batch) *
                                       static_cast<size_t>(n_taps) * row_bytes;
            if (need_stage && !taps_staging)
                taps_staging.emplace(stage_bytes);

            for (int i = 0; i < num_gpus; ++i)
            {
                DeviceContext &src_ctx = *ctx[static_cast<size_t>(i)];
                if (!src_ctx.tap_local || src_ctx.tap_local_count <= 0)
                    continue;
                const int src_dev = src_ctx.device;
                const int nloc = src_ctx.tap_local_count;
                const size_t src_pitch = static_cast<size_t>(nloc) * row_bytes;
                const size_t local_slot_bytes = static_cast<size_t>(max_batch) * src_pitch;
                const uint8_t *local = src_ctx.tap_local->as<uint8_t>() +
                                       static_cast<size_t>(tap_slot) * local_slot_bytes;
                const auto &global_by_local = tap_local_global_by_ctx[i];
                if (src_dev == tap_device)
                {
                    set_device(tap_ctx);
                    cudaStream_t s = tap_ctx.stream->get();
                    for (int j = 0; j < nloc; ++j)
                    {
                        const int g = global_by_local[static_cast<size_t>(j)];
                        LAJILAO_CUDA_CHECK(cudaMemcpy2DAsync(
                            final_ptr + static_cast<size_t>(g) * row_bytes, dst_pitch,
                            local + static_cast<size_t>(j) * row_bytes, src_pitch, row_bytes,
                            static_cast<size_t>(T), cudaMemcpyDeviceToDevice, s));
                    }
                }
                else if (use_p2p)
                {
                    // In synchronous mode the source stream has finished; in pipelined
                    // mode the caller orders this with stage0 events and avoids the sync.
                    if (!async)
                        src_ctx.stream->synchronize();
                    set_device(tap_ctx);
                    cudaStream_t s = tap_ctx.stream->get();
                    for (int j = 0; j < nloc; ++j)
                    {
                        const int g = global_by_local[static_cast<size_t>(j)];
                        for (int t = 0; t < T; ++t)
                        {
                            const void *src_row = local + static_cast<size_t>(t) * src_pitch +
                                                  static_cast<size_t>(j) * row_bytes;
                            void *dst_row = final_ptr + static_cast<size_t>(t) * dst_pitch +
                                            static_cast<size_t>(g) * row_bytes;
                            LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(dst_row, tap_device, src_row,
                                                                   src_dev, row_bytes, s));
                        }
                    }
                }
                else
                {
                    uint8_t *stage = static_cast<uint8_t *>(taps_staging->data());
                    set_device(src_ctx);
                    cudaStream_t ss = src_ctx.stream->get();
                    for (int j = 0; j < nloc; ++j)
                    {
                        const int g = global_by_local[static_cast<size_t>(j)];
                        LAJILAO_CUDA_CHECK(cudaMemcpy2DAsync(
                            stage + static_cast<size_t>(g) * row_bytes, dst_pitch,
                            local + static_cast<size_t>(j) * row_bytes, src_pitch, row_bytes,
                            static_cast<size_t>(T), cudaMemcpyDeviceToHost, ss));
                    }
                    src_ctx.stream->synchronize();
                    set_device(tap_ctx);
                    cudaStream_t s = tap_ctx.stream->get();
                    for (int j = 0; j < nloc; ++j)
                    {
                        const int g = global_by_local[static_cast<size_t>(j)];
                        LAJILAO_CUDA_CHECK(cudaMemcpy2DAsync(
                            final_ptr + static_cast<size_t>(g) * row_bytes, dst_pitch,
                            stage + static_cast<size_t>(g) * row_bytes, dst_pitch, row_bytes,
                            static_cast<size_t>(T), cudaMemcpyHostToDevice, s));
                    }
                }
            }
            if (!async)
                tap_ctx.stream->synchronize();
            last_taps_rows_ = T;
        }

        void dflash_inject_taps(int n_tokens, int64_t pos0)
        {
            if (!dflash || !taps_final)
                throw std::runtime_error("dflash_inject_taps: DFlash2/taps not initialized");
            dflash->inject_context_device(taps_final->as<float>(), n_tokens, pos0, nullptr);
            // Ensure the drafter finishes reading the taps buffer before the next target
            // forward overwrites it on its own stream.
            LAJILAO_CUDA_CHECK(cudaSetDevice(dflash->device_id()));
            LAJILAO_CUDA_CHECK(cudaStreamSynchronize(dflash->stream()));
        }

        void ensure_tap_pipe_events()
        {
            if (tap_pipe_events_ready)
                return;
            if (!tap_enabled || !dflash)
                throw std::runtime_error("tap pipeline events require DFlash2/taps");
            const int tap_dev = dflash->device_id();
            for (int i = 0; i < 2; ++i)
            {
                pipe_tap_gather_done[i] = std::make_unique<Event>(tap_dev);
                pipe_tap_ready[i] = std::make_unique<Event>(tap_dev);
                pipe_inject_done[i] = std::make_unique<Event>(tap_dev);
            }
            tap_pipe_events_ready = true;
        }

        void enable_dflash_impl(const std::string &draft_path, int drafter_device,
                                const std::string &target_path)
        {
            if (dflash)
                throw std::runtime_error("DFlash2 is already enabled");
            if (draft_path.empty())
                throw std::runtime_error("enable_dflash: draft_gguf_path is empty");
            int dev = drafter_device;
            if (dev < 0)
            {
                if (tp_mode)
                {
                    // TP verify already splits the output head across both GPUs, so
                    // the drafter placement is symmetric for decode. Keep the
                    // historical first-device default when it has enough free VRAM,
                    // and only fall back to the other device when GPU0 is too full
                    // (e.g. another model/server occupies it).
                    dev = ctx[0]->device;
                    constexpr size_t kDrafterHeadroom = 4ull << 30;
                    size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
                    LAJILAO_CUDA_CHECK(cudaSetDevice(ctx[0]->device));
                    cudaError_t e0 = cudaMemGetInfo(&free0, &total0);
                    LAJILAO_CUDA_CHECK(cudaSetDevice(ctx[1]->device));
                    cudaError_t e1 = cudaMemGetInfo(&free1, &total1);
                    if (e0 == cudaSuccess && e1 == cudaSuccess && free0 < kDrafterHeadroom &&
                        free1 > free0 + (1ull << 30))
                        dev = ctx[1]->device;
                    else
                        (void)cudaGetLastError();
                }
                else
                {
                    // Layer-pipeline mode keeps the last-device placement used by
                    // its pipelined tap path.
                    dev = ctx[static_cast<size_t>(num_gpus - 1)]->device;
                }
            }
            bool known_dev = false;
            for (int i = 0; i < num_gpus; ++i)
                if (ctx[static_cast<size_t>(i)]->device == dev)
                    known_dev = true;
            if (!known_dev)
            {
                std::ostringstream msg;
                msg << "enable_dflash: drafter device " << dev
                    << " is not one of the model devices";
                throw std::runtime_error(msg.str());
            }
            auto dr = std::make_unique<dflash2::DFlash2Drafter>();
            dflash2::DFlash2DraftOptions dopts;
            dopts.device_id = dev;
            if (tp_mode && use_p2p)
            {
                const int other = (dev == ctx[0]->device) ? ctx[1]->device : ctx[0]->device;
                dopts.peer_device_id = other;
            }
            dr->load_draft_gguf(draft_path, dopts);
            const auto &dcfg = dr->config();
            if (dcfg.n_embd != cfg.n_embd || dcfg.vocab_size != cfg.vocab_size)
            {
                std::ostringstream msg;
                msg << "enable_dflash: drafter shape mismatch (embd " << dcfg.n_embd << " vs "
                    << cfg.n_embd << ", vocab " << dcfg.vocab_size << " vs " << cfg.vocab_size
                    << ')';
                throw std::runtime_error(msg.str());
            }
            if (dcfg.n_target_layers() <= 0)
                throw std::runtime_error("enable_dflash: drafter has no target_layers");
            for (int l : dcfg.target_layers)
            {
                if (l < 0 || l >= cfg.n_layers)
                    throw std::runtime_error("enable_dflash: drafter target layer out of range");
            }
            if (tp_mode && use_p2p && output_weight0.has_value())
            {
                // Borrow the target's already-loaded tables instead of duplicating
                // ~1.5GB: token_embd on ctx0 and the split output head halves on
                // both GPUs, so the draft output projection + top-k run on both
                // cards concurrently.
                dr->bind_target_tables(
                    token_embd->buf.data(), ctx[0]->device,
                    output_weight0->buf.data(), ctx[0]->device, output_weight0->n, 0,
                    output_weight->buf.data(), ctx[1]->device, output_weight->n,
                    output_weight0->n);
            }
            else
            {
                const std::string tpath = target_path.empty() ? opts.model_path : target_path;
                dr->load_target_gguf(tpath);
            }
            enable_tap_capture_impl(true, dev, dcfg.target_layers);
            dflash = std::move(dr);
            dflash_context_valid = false;
            dflash_context_pos = 0;
        }

        void disable_dflash_impl()
        {
            if (!dflash)
                return;
            dflash_context_valid = false;
            dflash.reset();
            enable_tap_capture_impl(false, -1, {});
        }

        std::vector<int32_t> generate_greedy_dflash2_impl(
            const std::vector<int32_t> &prompt_ids, int max_new_tokens, DFlash2Stats *stats,
            const std::vector<int32_t> *stop_tokens,
            const std::function<bool(int32_t)> &on_token, int reuse_prefix)
        {
            if (!dflash)
                throw std::runtime_error("generate_greedy_dflash2: call enable_dflash() first");
            if (!tap_enabled)
                throw std::runtime_error("generate_greedy_dflash2: tap capture is disabled");
            if (prompt_ids.empty())
                throw std::runtime_error("prompt_ids must not be empty");
            if (max_new_tokens < 0)
                throw std::runtime_error("max_new_tokens must be non-negative");

            using clock = std::chrono::steady_clock;
            DFlash2Stats local_stats;
            DFlash2Stats *st = stats ? stats : &local_stats;
            *st = DFlash2Stats{};
            auto dur_s = [](clock::time_point a, clock::time_point b) {
                return std::chrono::duration<double>(b - a).count();
            };

            const auto t_begin = clock::now();
            const int N = static_cast<int>(prompt_ids.size());
            const bool prev_dflash_valid = dflash_context_valid;
            const int prev_dflash_pos = dflash_context_pos;
            int L = std::min(std::max(0, reuse_prefix), reusable_prefix_len(prompt_ids));
            if (L >= N)
                L = N - 1;
            // The drafter only attends to the last `sliding_window` positions.
            // If the prefix cannot supply that ring window, restart the suffix
            // at the window boundary so it is injected during prefill.
            const int dflash_win = dflash->config().sliding_window;
            const int window_start = std::max(0, N - dflash_win);
            bool keep_ring = false;
            if (L > 0 && L > window_start)
            {
                const bool ring_ok = prev_dflash_valid &&
                                     prev_dflash_pos ==
                                         static_cast<int>(kv_tokens.size()) &&
                                     prev_dflash_pos >= L &&
                                     window_start >=
                                         std::max(0, prev_dflash_pos - dflash_win);
                if (!ring_ok)
                    L = window_start;
                else
                    keep_ring = true;
            }
            dflash_context_valid = false;
            if (L > 0)
            {
                set_position(L);
                if (!keep_ring)
                    dflash->reset();
            }
            else
            {
                reset_sequence();
                dflash->reset();
            }
            st->prefix_reused = L;

            int32_t next = 0;
            const bool can_pipe = num_gpus == 2 && !tp_mode && use_p2p &&
                                  tap_final_ctx_index == 1 &&
                                  dflash->device_id() == ctx[1]->device;
            if (can_pipe)
            {
                next = prefill_dflash_pipelined_impl(prompt_ids.data() + L, N - L);
            }
            else if (tp_mode)
            {
                for (int off = L; off < N; off += max_batch)
                {
                    const int T = std::min(max_batch, N - off);
                    const bool last = (off + T == N);
                    next = forward_prefill_chunk_tp(prompt_ids.data() + off, T, off, last,
                                                    nullptr);
                    if (last_taps_rows_ != T)
                        throw std::runtime_error("generate_greedy_dflash2: missing prefill taps");
                    dflash_inject_taps(T, static_cast<int64_t>(off));
                }
            }
            else
            {
                for (int off = L; off < N; off += max_batch)
                {
                    const int T = std::min(max_batch, N - off);
                    next = forward_batch(prompt_ids.data() + off, T, nullptr, nullptr);
                    if (last_taps_rows_ != T)
                        throw std::runtime_error("generate_greedy_dflash2: missing prefill taps");
                    dflash_inject_taps(T, static_cast<int64_t>(off));
                }
            }
            dflash_context_valid = true;
            dflash_context_pos = position;
            const auto t_prefill_end = clock::now();
            st->prefill_s = dur_s(t_begin, t_prefill_end);

            std::vector<int32_t> out;
            try
            {
            if (max_new_tokens == 0)
            {
                st->decode_s = 0.0;
                st->emitted = 0;
                return out;
            }
            out.reserve(static_cast<size_t>(max_new_tokens));
            auto is_stop = [&](int32_t tok) {
                if (tok == cfg.eos_id)
                    return true;
                if (stop_tokens)
                    for (int32_t s : *stop_tokens)
                        if (tok == s)
                            return true;
                return false;
            };

            int32_t anchor_token = next;
            int64_t anchor_pos = static_cast<int64_t>(position); // == N after prefill
            const auto t_decode_begin = clock::now();

            // The prefill argmax is the first generated token (anchor).
            if (is_stop(anchor_token))
            {
                st->decode_s = dur_s(t_decode_begin, clock::now());
                st->emitted = 0;
                return out;
            }
            out.push_back(anchor_token);
            if (on_token && !on_token(anchor_token))
            {
                st->decode_s = dur_s(t_decode_begin, clock::now());
                st->emitted = static_cast<long long>(out.size());
                return out;
            }

            const int max_draft_rows = std::min(dflash->config().n_draft_rows(), max_batch);
            int draft_row_cap = max_draft_rows;
            if (const char *cap_env = std::getenv("LAJILAO_DFLASH_MAX_DRAFT"))
            {
                const int cap = std::atoi(cap_env);
                if (cap > 0)
                    draft_row_cap = std::min(draft_row_cap, cap);
            }
            const bool adaptive_draft =
                std::getenv("LAJILAO_DFLASH_ADAPTIVE") == nullptr ||
                std::atoi(std::getenv("LAJILAO_DFLASH_ADAPTIVE")) != 0;
            const int low_draft_cap = std::min(7, draft_row_cap);
            int active_draft_cap = adaptive_draft ? low_draft_cap : draft_row_cap;
            int low_accept_streak = 0;
            int high_accept_streak = 0;
            while (static_cast<int>(out.size()) < max_new_tokens)
            {
                const int remaining = max_new_tokens - static_cast<int>(out.size());
                const int64_t ctx_left = static_cast<int64_t>(max_context) - anchor_pos;
                if (ctx_left <= 0)
                {
                    std::ostringstream msg;
                    msg << "generate_greedy_dflash2: context full at anchor_pos=" << anchor_pos
                        << " max_context=" << max_context;
                    throw std::runtime_error(msg.str());
                }
                const int n_draft = static_cast<int>(std::min<int64_t>(
                    std::min(active_draft_cap, remaining), ctx_left));
                if (n_draft <= 0)
                    throw std::runtime_error("generate_greedy_dflash2: invalid draft count");

                const auto td0 = clock::now();
                dflash2::DFlash2DraftResult draft =
                    dflash->draft_block(anchor_pos, anchor_token, n_draft, nullptr);
                const auto td1 = clock::now();
                st->draft_s += dur_s(td0, td1);
                if (static_cast<int>(draft.tokens.size()) != n_draft)
                {
                    std::ostringstream msg;
                    msg << "generate_greedy_dflash2: draft_block returned "
                        << draft.tokens.size() << " tokens, expected " << n_draft;
                    throw std::runtime_error(msg.str());
                }

                // Verify alignment: target batch [anchor, d0..d_{k-2}] at positions
                // anchor_pos..anchor_pos+k-1; target argmax row i predicts draft d_i.
                std::vector<int32_t> verify(static_cast<size_t>(n_draft));
                verify[0] = anchor_token;
                for (int i = 1; i < n_draft; ++i)
                    verify[static_cast<size_t>(i)] = draft.tokens[static_cast<size_t>(i - 1)];
                std::vector<int32_t> argmax(static_cast<size_t>(n_draft), -1);
                set_position(static_cast<int>(anchor_pos));
                const auto tv0 = clock::now();
                forward_batch(verify.data(), n_draft, argmax.data(), nullptr);
                const auto tv1 = clock::now();
                st->verify_s += dur_s(tv0, tv1);
                if (last_taps_rows_ != n_draft)
                    throw std::runtime_error("generate_greedy_dflash2: missing verify taps");

                int matched = 0;
                while (matched < n_draft &&
                       argmax[static_cast<size_t>(matched)] ==
                           draft.tokens[static_cast<size_t>(matched)])
                    ++matched;

                if (adaptive_draft && n_draft == active_draft_cap)
                {
                    if (active_draft_cap <= low_draft_cap)
                    {
                        if (matched * 2 >= n_draft)
                        {
                            ++high_accept_streak;
                            low_accept_streak = 0;
                        }
                        else
                        {
                            low_accept_streak = 0;
                            high_accept_streak = 0;
                        }
                    }
                    else if (matched <= 2)
                    {
                        ++low_accept_streak;
                        high_accept_streak = 0;
                    }
                    else
                    {
                        low_accept_streak = 0;
                        high_accept_streak = 0;
                    }
                    if (active_draft_cap > low_draft_cap && low_accept_streak >= 2)
                    {
                        active_draft_cap = low_draft_cap;
                        low_accept_streak = 0;
                        high_accept_streak = 0;
                    }
                    else if (active_draft_cap < draft_row_cap && high_accept_streak >= 2)
                    {
                        active_draft_cap = draft_row_cap;
                        low_accept_streak = 0;
                        high_accept_streak = 0;
                    }
                }

                std::vector<int32_t> candidates;
                candidates.reserve(static_cast<size_t>(std::min(n_draft, matched + 1)));
                for (int i = 0; i < matched; ++i)
                    candidates.push_back(draft.tokens[static_cast<size_t>(i)]);
                if (matched < n_draft)
                {
                    candidates.push_back(argmax[static_cast<size_t>(matched)]);
                    ++st->corrections;
                }
                const int L = static_cast<int>(candidates.size());
                if (L <= 0 || L > n_draft)
                    throw std::runtime_error("generate_greedy_dflash2: invalid candidate count");

                st->blocks++;
                st->drafted += n_draft;
                st->accepted += matched;

                int emit_count = L;
                bool stop_hit = false;
                for (int r = 0; r < L; ++r)
                {
                    if (is_stop(candidates[static_cast<size_t>(r)]))
                    {
                        emit_count = r;
                        stop_hit = true;
                        break;
                    }
                }
                int emitted_this_block = 0;
                bool callback_stopped = false;
                for (int r = 0; r < emit_count; ++r)
                {
                    const int32_t candidate = candidates[static_cast<size_t>(r)];
                    out.push_back(candidate);
                    emitted_this_block = r + 1;
                    if (on_token && !on_token(candidate))
                    {
                        callback_stopped = true;
                        break;
                    }
                }

                // Committed target rows: anchor + accepted drafts (or up to the row that
                // produced a stop token). Rows beyond this are rolled back logically.
                const int committed_rows =
                    callback_stopped ? emitted_this_block : (stop_hit ? emit_count + 1 : L);
                if (committed_rows > n_draft || committed_rows <= 0)
                    throw std::runtime_error("generate_greedy_dflash2: invalid commit count");
                const int64_t next_pos = anchor_pos + committed_rows;
                set_position(static_cast<int>(next_pos));
                dflash_inject_taps(committed_rows, anchor_pos);
                dflash_context_pos = static_cast<int>(next_pos);

                if (stop_hit || callback_stopped)
                    break;
                anchor_token = candidates[static_cast<size_t>(L - 1)];
                anchor_pos = next_pos;
            }
            st->decode_s = dur_s(t_decode_begin, clock::now());
            st->emitted = static_cast<long long>(out.size());
            return out;
            }
            catch (...)
            {
                dflash_context_valid = false;
                throw;
            }
        }

        void transfer_boundary_batch(int T)
        {
            DeviceContext &d0 = *ctx[0];
            DeviceContext &d1 = *ctx[1];
            const size_t bytes = static_cast<size_t>(T) * static_cast<size_t>(cfg.n_embd) *
                                 sizeof(float);
            if (use_p2p)
            {
                set_device(d1);
                d0.boundary_event->wait(d1.stream->get());
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                    d1.batch.res.data(), d1.device, d0.batch.res.data(), d0.device, bytes,
                    d1.stream->get()));
            }
            else
            {
                set_device(d0);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(batch_boundary_host->data(),
                                                   d0.batch.res.data(), bytes,
                                                   cudaMemcpyDeviceToHost, d0.stream->get()));
                d0.xfer_event->record(d0.stream->get());
                set_device(d1);
                d0.xfer_event->wait(d1.stream->get());
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(d1.batch.res.data(),
                                                   batch_boundary_host->data(), bytes,
                                                   cudaMemcpyHostToDevice, d1.stream->get()));
            }
        }

        void ensure_pipe_buffers()
        {
            if (pipe_ready)
                return;
            if (num_gpus != 2 || !use_p2p)
                throw std::runtime_error("pipeline buffers require 2 GPUs with P2P");
            const int dev0 = ctx[0]->device;
            const int dev1 = ctx[1]->device;
            const size_t bytes = static_cast<size_t>(max_batch) *
                                 static_cast<size_t>(cfg.n_embd) * sizeof(float);
            for (int i = 0; i < 2; ++i)
            {
                pipe_boundary[i].emplace(dev0, bytes);
                alloc_bytes[0] += bytes;
                pipe_stage0_done[i] = std::make_unique<Event>(dev0);
                pipe_copy_done[i] = std::make_unique<Event>(dev1);
            }
            pipe_ready = true;
        }

        int32_t prefill_batch_impl(const int32_t *token_ids, int N,
                                   std::vector<float> *last_logits)
        {
            if (!token_ids)
                throw std::runtime_error("prefill_batch: token_ids is null");
            if (N <= 0)
                throw std::runtime_error("prefill_batch: N must be positive");
            if (position + N > max_context)
                throw std::runtime_error("prefill_batch: exceeds max_context");
            for (int t = 0; t < N; ++t)
                if (token_ids[t] < 0 || token_ids[t] >= cfg.vocab_size)
                    throw std::runtime_error("prefill_batch: token_id out of range");

            // Non-DFlash prefill does not refresh the drafter ring context.
            dflash_context_valid = false;
            const int pos_start = position;
            const int n_chunks = (N + max_batch - 1) / max_batch;
            if (tp_mode)
            {
                int32_t next = 0;
                for (int off = 0; off < N; off += max_batch)
                {
                    const int T = std::min(max_batch, N - off);
                    const bool last = (off + T == N);
                    next = forward_prefill_chunk_tp(token_ids + off, T, pos_start + off, last,
                                                    last ? last_logits : nullptr);
                }
                position = pos_start + N;
                return next;
            }

            // Tap capture needs per-chunk host-side gather/injection; keep the
            // synchronous path for that case and for non-P2P fallback.
            if (num_gpus != 2 || !use_p2p || tap_enabled)
            {
                if (last_logits)
                {
                    int32_t next = 0;
                    for (int off = 0; off < N - 1; off += max_batch)
                    {
                        const int T = std::min(max_batch, N - 1 - off);
                        next = forward_batch(token_ids + off, T, nullptr, nullptr);
                    }
                    (void)next;
                    return forward_token(token_ids[N - 1], last_logits);
                }
                int32_t next = 0;
                for (int off = 0; off < N; off += max_batch)
                {
                    const int T = std::min(max_batch, N - off);
                    next = forward_batch(token_ids + off, T, nullptr, nullptr);
                }
                return next;
            }

            ensure_pipe_buffers();
            DeviceContext &d0 = *ctx[0];
            DeviceContext &d1 = *ctx[1];
            const int H = cfg.n_embd;
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
            auto launch_stage0 = [&](int c) {
                const int slot = c & 1;
                const int off = c * max_batch;
                const int T = std::min(max_batch, N - off);
                set_device(d0);
                cudaStream_t s0 = d0.stream->get();
                if (c >= 2)
                    pipe_copy_done[slot]->wait(s0);
                run_embedding_batch(d0, token_ids + off, T);
                for (int l = 0; l < split_layer; ++l)
                    run_layer_batch(d0, l, pos_start + off, T);
                const size_t bytes = static_cast<size_t>(T) * row_bytes;
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(pipe_boundary[slot]->data(),
                                                   d0.batch.res.data(), bytes,
                                                   cudaMemcpyDeviceToDevice, s0));
                pipe_stage0_done[slot]->record(s0);
            };

            auto launch_stage1 = [&](int c) {
                const int slot = c & 1;
                const int off = c * max_batch;
                const int T = std::min(max_batch, N - off);
                set_device(d1);
                cudaStream_t s1 = d1.stream->get();
                pipe_stage0_done[slot]->wait(s1);
                const size_t bytes = static_cast<size_t>(T) * row_bytes;
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(d1.batch.res.data(), d1.device,
                                                       pipe_boundary[slot]->data(), d0.device,
                                                       bytes, s1));
                pipe_copy_done[slot]->record(s1);
                for (int l = split_layer; l < cfg.n_layers; ++l)
                    run_layer_batch(d1, l, pos_start + off, T);
                if (c == n_chunks - 1)
                    run_output_last_row_batch(d1, T);
            };

            for (int c = 0; c < n_chunks; ++c)
            {
                launch_stage0(c);
                if (c > 0)
                    launch_stage1(c - 1);
            }
            launch_stage1(n_chunks - 1);

            set_device(d1);
            cudaStream_t s1 = d1.stream->get();
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(batch_argmax_host->data(),
                                               d1.batch.argmax.data(), sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, s1));
            if (last_logits)
            {
                last_logits->resize(static_cast<size_t>(cfg.vocab_size));
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    last_logits->data(), d1.batch.logits.data(),
                    static_cast<size_t>(cfg.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost,
                    s1));
            }
            d1.stream->synchronize();
            const int32_t result = *static_cast<const int32_t *>(batch_argmax_host->data());
            record_kv_tokens(pos_start, token_ids, N);
            position = pos_start + N;
            return result;
        }

        int32_t prefill_dflash_pipelined_impl(const int32_t *token_ids, int N)
        {
            if (!dflash || !tap_enabled || !taps_final)
                throw std::runtime_error("prefill_dflash_pipelined: DFlash/taps not initialized");
            ensure_pipe_buffers();
            ensure_tap_pipe_events();
            DeviceContext &d0 = *ctx[0];
            DeviceContext &d1 = *ctx[1];
            const int H = cfg.n_embd;
            const int pos_start = position;
            const int n_chunks = (N + max_batch - 1) / max_batch;
            const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
            cudaStream_t sd = dflash->stream();
            const int drafter_dev = dflash->device_id();
            auto launch_stage0 = [&](int c) {
                const int slot = c & 1;
                const int off = c * max_batch;
                const int T = std::min(max_batch, N - off);
                set_device(d0);
                cudaStream_t s0 = d0.stream->get();
                if (c >= 2)
                {
                    pipe_copy_done[slot]->wait(s0);
                    pipe_tap_gather_done[slot]->wait(s0);
                }
                run_embedding_batch(d0, token_ids + off, T);
                for (int l = 0; l < split_layer; ++l)
                    run_layer_batch(d0, l, pos_start + off, T, slot);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(pipe_boundary[slot]->data(),
                                                   d0.batch.res.data(),
                                                   static_cast<size_t>(T) * row_bytes,
                                                   cudaMemcpyDeviceToDevice, s0));
                pipe_stage0_done[slot]->record(s0);
            };

            auto launch_stage1 = [&](int c) {
                const int slot = c & 1;
                const int off = c * max_batch;
                const int T = std::min(max_batch, N - off);
                set_device(d1);
                cudaStream_t s1 = d1.stream->get();
                pipe_stage0_done[slot]->wait(s1);
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(
                    d1.batch.res.data(), d1.device, pipe_boundary[slot]->data(), d0.device,
                    static_cast<size_t>(T) * row_bytes, s1));
                pipe_copy_done[slot]->record(s1);
                if (c >= 2)
                    pipe_inject_done[slot]->wait(s1);
                for (int l = split_layer; l < cfg.n_layers; ++l)
                    run_layer_batch(d1, l, pos_start + off, T, slot);
                if (c == n_chunks - 1)
                    run_output_last_row_batch(d1, T);

                // Gather taps for this chunk on GPU1's stream, then queue the
                // drafter injection on the drafter stream without host sync.
                gather_taps(T, slot, true);
                pipe_tap_gather_done[slot]->record(s1);
                pipe_tap_ready[slot]->record(s1);
                pipe_tap_ready[slot]->wait(sd);
                dflash->inject_context_device(taps_final_slot_ptr(slot), T, pos_start + off, sd);
                pipe_inject_done[slot]->record(sd);
                (void)drafter_dev;
            };

            for (int c = 0; c < n_chunks; ++c)
            {
                launch_stage0(c);
                if (c > 0)
                    launch_stage1(c - 1);
            }
            launch_stage1(n_chunks - 1);

            set_device(d1);
            cudaStream_t s1 = d1.stream->get();
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(batch_argmax_host->data(),
                                               d1.batch.argmax.data(), sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, s1));
            d1.stream->synchronize();
            LAJILAO_CUDA_CHECK(cudaSetDevice(drafter_dev));
            LAJILAO_CUDA_CHECK(cudaStreamSynchronize(sd));
            const int last_off = (n_chunks - 1) * max_batch;
            last_taps_rows_ = std::min(max_batch, N - last_off);
            const int32_t result = *static_cast<const int32_t *>(batch_argmax_host->data());
            record_kv_tokens(pos_start, token_ids, N);
            position = pos_start + N;
            return result;
        }

        int32_t forward_batch(int32_t const *token_ids, int T, int32_t *argmax_out,
                              float *logits_out)
        {
            if (!token_ids)
                throw std::runtime_error("forward_batch: token_ids is null");
            if (T <= 0 || T > max_batch)
            {
                std::ostringstream msg;
                msg << "forward_batch: T=" << T << " out of range (max_batch=" << max_batch << ')';
                throw std::runtime_error(msg.str());
            }
            if (position + T > max_context)
            {
                std::ostringstream msg;
                msg << "forward_batch: positions " << position << ".." << (position + T - 1)
                    << " exceed max_context " << max_context;
                throw std::runtime_error(msg.str());
            }
            for (int t = 0; t < T; ++t)
            {
                if (token_ids[t] < 0 || token_ids[t] >= cfg.vocab_size)
                {
                    std::ostringstream msg;
                    msg << "forward_batch: token_id out of range at row " << t << ": "
                        << token_ids[t] << " (vocab_size=" << cfg.vocab_size << ')';
                    throw std::runtime_error(msg.str());
                }
            }
            if (tp_mode)
                return forward_batch_tp(token_ids, T, argmax_out, logits_out);
            const int pos0 = position;
            DeviceContext &d0 = *ctx[0];
            run_embedding_batch(d0, token_ids, T);

            for (int l = 0; l < cfg.n_layers; ++l)
            {
                if (num_gpus == 2 && l == split_layer)
                {
                    set_device(d0);
                    d0.boundary_event->record(d0.stream->get());
                    transfer_boundary_batch(T);
                }
                const int ci = (num_gpus == 2 && l >= split_layer) ? 1 : 0;
                DeviceContext &dc = *ctx[static_cast<size_t>(ci)];
                run_layer_batch(dc, l, pos0, T);
            }

            DeviceContext &last = *ctx[static_cast<size_t>(num_gpus - 1)];
            run_output_batch(last, T);
            const int32_t result = finish_batch(last, T, argmax_out, logits_out);
            record_kv_tokens(pos0, token_ids, T);
            position = pos0 + T;
            if (tap_enabled)
                gather_taps(T);
            return result;
        }

        void transfer_boundary()
        {
            DeviceContext &d0 = *ctx[0];
            DeviceContext &d1 = *ctx[1];
            const size_t bytes = static_cast<size_t>(cfg.n_embd) * sizeof(float);
            if (use_p2p)
            {
                set_device(d1);
                d0.boundary_event->wait(d1.stream->get());
                LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(d1.res.data(), d1.device,
                                                  d0.res.data(), d0.device, bytes, d1.stream->get()));
            }
            else
            {
                set_device(d0);
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(boundary_host->data(), d0.res.data(), bytes,
                                              cudaMemcpyDeviceToHost, d0.stream->get()));
                d0.xfer_event->record(d0.stream->get());
                set_device(d1);
                d0.xfer_event->wait(d1.stream->get());
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(d1.res.data(), boundary_host->data(), bytes,
                                              cudaMemcpyHostToDevice, d1.stream->get()));
            }
        }

        int32_t forward_token_eager_body(int32_t token_id, int pos, std::vector<float> *logits_out)
        {
            if (tp_mode)
                return forward_token_tp(token_id, pos, logits_out);
            DeviceContext &d0 = *ctx[0];
            run_embedding(d0, token_id, false);

            for (int l = 0; l < cfg.n_layers; ++l)
            {
                if (num_gpus == 2 && l == split_layer)
                {
                    set_device(d0);
                    d0.boundary_event->record(d0.stream->get());
                    transfer_boundary();
                }
                const int ci = (num_gpus == 2 && l >= split_layer) ? 1 : 0;
                DeviceContext &dc = *ctx[static_cast<size_t>(ci)];
                run_layer(dc, l, pos, false);
            }

            DeviceContext &last = *ctx[static_cast<size_t>(num_gpus - 1)];
            run_output(last, pos, false);
            return finish_argmax(last, logits_out);
        }

        void capture_graphs()
        {
            DeviceContext &d0 = *ctx[0];
            d0.graph.begin_capture(d0.stream->get());
            run_embedding(d0, 0, true);
            if (num_gpus == 1)
            {
                for (int l = 0; l < cfg.n_layers; ++l)
                    run_layer(d0, l, 0, true);
                run_output(d0, 0, true);
                d0.graph.end_capture(d0.stream->get(), d0.device);
            }
            else
            {
                for (int l = 0; l < split_layer; ++l)
                    run_layer(d0, l, 0, true);
                d0.graph.end_capture(d0.stream->get(), d0.device);

                DeviceContext &d1 = *ctx[1];
                set_device(d1);
                d1.graph.begin_capture(d1.stream->get());
                for (int l = split_layer; l < cfg.n_layers; ++l)
                    run_layer(d1, l, 0, true);
                run_output(d1, 0, true);
                d1.graph.end_capture(d1.stream->get(), d1.device);
            }
            graph_ready = true;
        }

        int32_t forward_token_graph(int32_t token_id, int pos, std::vector<float> *logits_out)
        {
            int32_t *h = static_cast<int32_t *>(graph_input_host->data());
            h[0] = token_id;
            h[1] = pos;

            DeviceContext &d0 = *ctx[0];
            set_device(d0);
            cudaStream_t s0 = d0.stream->get();
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(d0.token_dev.data(), h + 0, sizeof(int32_t),
                                          cudaMemcpyHostToDevice, s0));
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(d0.pos_dev.data(), h + 1, sizeof(int32_t),
                                          cudaMemcpyHostToDevice, s0));
            d0.graph.launch(s0);

            if (num_gpus == 2)
            {
                DeviceContext &d1 = *ctx[1];
                const size_t bytes = static_cast<size_t>(cfg.n_embd) * sizeof(float);
                if (use_p2p)
                {
                    set_device(d0);
                    d0.boundary_event->record(s0);
                    set_device(d1);
                    cudaStream_t s1 = d1.stream->get();
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(d1.pos_dev.data(), h + 1, sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, s1));
                    d0.boundary_event->wait(s1);
                    LAJILAO_CUDA_CHECK(cudaMemcpyPeerAsync(d1.res.data(), d1.device, d0.res.data(),
                                                      d0.device, bytes, s1));
                }
                else
                {
                    set_device(d0);
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(boundary_host->data(), d0.res.data(), bytes,
                                                  cudaMemcpyDeviceToHost, s0));
                    d0.xfer_event->record(s0);
                    set_device(d1);
                    cudaStream_t s1 = d1.stream->get();
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(d1.pos_dev.data(), h + 1, sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, s1));
                    d0.xfer_event->wait(s1);
                    LAJILAO_CUDA_CHECK(cudaMemcpyAsync(d1.res.data(), boundary_host->data(), bytes,
                                                  cudaMemcpyHostToDevice, s1));
                }
                set_device(d1);
                d1.graph.launch(d1.stream->get());
            }

            DeviceContext &last = *ctx[static_cast<size_t>(num_gpus - 1)];
            set_device(last);
            return finish_argmax(last, logits_out);
        }

        int32_t forward_token_impl(int32_t token_id, int pos, std::vector<float> *logits_out)
        {
            // Taps are captured on the eager path; fall back to eager when enabled.
            if (opts.use_cuda_graph && graph_ready && !tap_enabled)
                return forward_token_graph(token_id, pos, logits_out);
            return forward_token_eager_body(token_id, pos, logits_out);
        }

        int32_t finish_sampled(DeviceContext &last, float temperature, float top_p, uint64_t seed,
                               std::vector<float> *logits_out)
        {
            cudaStream_t stream = last.stream->get();
            fused_ops::sample_token_gpu(last.logits.as<float>(), cfg.vocab_size, temperature,
                                        top_p, seed, last.argmax.as<int32_t>(), stream);
            if (logits_out)
            {
                logits_out->resize(static_cast<size_t>(cfg.vocab_size));
                last.stream->synchronize();
                last.logits.copy_to_host(logits_out->data(),
                                         static_cast<size_t>(cfg.vocab_size) * sizeof(float));
            }
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(argmax_host->data(), last.argmax.data(),
                                               sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            last.stream->synchronize();
            int32_t result = 0;
            std::memcpy(&result, argmax_host->data(), sizeof(int32_t));
            return result;
        }

        int32_t forward_token_sampled_impl(int32_t token_id, int pos, float temperature,
                                           float top_p, uint64_t seed, std::vector<float> *logits_out)
        {
            if (tp_mode)
            {
                DeviceContext &d0 = *ctx[0];
                DeviceContext &d1 = *ctx[1];
                run_embedding(d0, token_id, false);
                set_device(d0);
                d0.boundary_event->record(d0.stream->get());
                transfer_boundary();
                for (int l = 0; l < cfg.n_layers; ++l)
                    run_layer_tp_pair(l, pos);
                run_output_tp(pos);
                gather_split_output_full_logits();
                return finish_sampled(d1, temperature, top_p, seed, logits_out);
            }
            DeviceContext &d0 = *ctx[0];
            run_embedding(d0, token_id, false);
            for (int l = 0; l < cfg.n_layers; ++l)
            {
                if (num_gpus == 2 && l == split_layer)
                {
                    set_device(d0);
                    d0.boundary_event->record(d0.stream->get());
                    transfer_boundary();
                }
                const int ci = (num_gpus == 2 && l >= split_layer) ? 1 : 0;
                DeviceContext &dc = *ctx[static_cast<size_t>(ci)];
                run_layer(dc, l, pos, false);
            }
            DeviceContext &last = *ctx[static_cast<size_t>(num_gpus - 1)];
            run_output(last, pos, false);
            return finish_sampled(last, temperature, top_p, seed, logits_out);
        }

        int32_t forward_token_sampled(int32_t token_id, float temperature, float top_p,
                                      uint64_t seed, std::vector<float> *logits_out = nullptr)
        {
            if (token_id < 0 || token_id >= cfg.vocab_size)
            {
                std::ostringstream msg;
                msg << "token_id out of range: " << token_id << " (vocab_size=" << cfg.vocab_size << ')';
                throw std::runtime_error(msg.str());
            }
            if (position >= max_context)
            {
                std::ostringstream msg;
                msg << "position " << position << " exceeds max_context " << max_context;
                throw std::runtime_error(msg.str());
            }
            const int pos = position;
            const int32_t result = forward_token_sampled_impl(token_id, pos, temperature, top_p,
                                                              seed, logits_out);
            record_kv_tokens(pos, &token_id, 1);
            position = pos + 1;
            if (tap_enabled)
                gather_taps(1);
            return result;
        }

        int32_t forward_token(int32_t token_id, std::vector<float> *logits_out = nullptr)
        {
            if (token_id < 0 || token_id >= cfg.vocab_size)
            {
                std::ostringstream msg;
                msg << "token_id out of range: " << token_id << " (vocab_size=" << cfg.vocab_size << ')';
                throw std::runtime_error(msg.str());
            }
            if (position >= max_context)
            {
                std::ostringstream msg;
                msg << "position " << position << " exceeds max_context " << max_context;
                throw std::runtime_error(msg.str());
            }
            const int pos = position;
            const int32_t result = forward_token_impl(token_id, pos, logits_out);
            record_kv_tokens(pos, &token_id, 1);
            position = pos + 1;
            if (tap_enabled)
                gather_taps(1);
            return result;
        }

        void record_kv_tokens(int pos0, const int32_t *ids, int T)
        {
            if (!ids || T <= 0 || pos0 < 0)
                return;
            const size_t need = static_cast<size_t>(pos0) + static_cast<size_t>(T);
            if (kv_tokens.size() < need)
                kv_tokens.resize(need, -1);
            for (int t = 0; t < T; ++t)
                kv_tokens[static_cast<size_t>(pos0 + t)] = ids[t];
        }

        int reusable_prefix_len(const std::vector<int32_t> &tokens) const
        {
            if (tokens.empty())
                return 0;
            const size_t n = std::min(kv_tokens.size(), tokens.size());
            size_t l = 0;
            while (l < n && kv_tokens[l] == tokens[l])
                ++l;
            if (l >= tokens.size())
                l = tokens.size() - 1;
            // SWA ring caches only retain the newest cap positions. If the
            // previous sequence ran past the ring cap, reusing an earlier
            // prefix would miss the sliding-window history, so force a full
            // restart instead of returning an unsafe prefix.
            if (l > 0)
            {
                const bool has_swa =
                    std::any_of(cfg.sw_pattern.begin(), cfg.sw_pattern.end(),
                                [](uint8_t v) { return v != 0; });
                if (has_swa)
                {
                    const int swa_cap = static_cast<int>(std::min<int64_t>(
                        max_context, static_cast<int64_t>(cfg.sliding_window) + max_batch));
                    const int old_len = static_cast<int>(kv_tokens.size());
                    const int oldest = std::max(0, old_len - swa_cap);
                    const int win_start =
                        std::max(0, static_cast<int>(l) + 1 - cfg.sliding_window);
                    if (oldest > win_start)
                        return 0;
                }
            }
            return static_cast<int>(l);
        }

        void reset_sequence()
        {
            position = 0;
            kv_tokens.clear();
            dflash_context_valid = false;
            dflash_context_pos = 0;
        }

        void set_position(int pos)
        {
            if (pos < 0 || pos > max_context)
            {
                std::ostringstream msg;
                msg << "set_position: pos " << pos << " out of range [0, max_context="
                    << max_context << ']';
                throw std::runtime_error(msg.str());
            }
            if (pos <= static_cast<int>(kv_tokens.size()))
                kv_tokens.resize(static_cast<size_t>(pos));
            else
                kv_tokens.resize(static_cast<size_t>(pos), -1);
            position = pos;
        }
    };

    GlimmerModel::GlimmerModel(const GlimmerOptions &options) : impl_(std::make_unique<Impl>())
    {
        impl_->opts = options;
        impl_->load();
    }

    GlimmerModel::~GlimmerModel() = default;
    GlimmerModel::GlimmerModel(GlimmerModel &&) noexcept = default;

    const GlimmerConfig &GlimmerModel::config() const { return impl_->cfg; }
    const Tokenizer &GlimmerModel::tokenizer() const { return *impl_->tokenizer; }
    int GlimmerModel::position() const { return impl_->position; }
    bool GlimmerModel::kv_int8() const { return impl_->kv_int8; }
    size_t GlimmerModel::kv_cache_bytes() const { return impl_->kv_cache_bytes(); }
    void GlimmerModel::reset_sequence() { impl_->reset_sequence(); }
    int GlimmerModel::reusable_prefix_length(const std::vector<int32_t> &tokens) const
    {
        return impl_->reusable_prefix_len(tokens);
    }
    void GlimmerModel::set_position(int pos) { impl_->set_position(pos); }
    int32_t GlimmerModel::forward_token(int32_t token_id, std::vector<float> *logits_out)
    {
        return impl_->forward_token(token_id, logits_out);
    }

    int32_t GlimmerModel::forward_token_sampled(int32_t token_id, float temperature, float top_p,
                                                uint64_t seed, std::vector<float> *logits_out)
    {
        return impl_->forward_token_sampled(token_id, temperature, top_p, seed, logits_out);
    }

    // 批量 prefill 入口；内部分块大小与双卡流水线由 Impl 管理。
    // Public batch-prefill entry point; chunking and dual-GPU pipelining live in Impl.
    int32_t GlimmerModel::prefill_batch(const int32_t *token_ids, int N,
                                        std::vector<float> *last_logits)
    {
        return impl_->prefill_batch_impl(token_ids, N, last_logits);
    }

    void GlimmerModel::enable_dflash(const std::string &draft_gguf_path, int drafter_device,
                                     const std::string &target_gguf_path)
    {
        impl_->enable_dflash_impl(draft_gguf_path, drafter_device, target_gguf_path);
    }

    void GlimmerModel::disable_dflash() { impl_->disable_dflash_impl(); }
    bool GlimmerModel::dflash_enabled() const { return impl_->dflash != nullptr; }
    int GlimmerModel::dflash_device() const
    {
        return impl_->dflash ? impl_->dflash->device_id() : -1;
    }
    size_t GlimmerModel::dflash_vram_bytes() const
    {
        return impl_->dflash ? impl_->dflash->vram_bytes() : 0;
    }

    std::vector<int32_t> GlimmerModel::generate_greedy_dflash2(
        const std::vector<int32_t> &prompt_ids, int max_new_tokens, DFlash2Stats *stats,
        const std::vector<int32_t> *stop_tokens, const DFlash2TokenCallback &on_token,
        int reuse_prefix)
    {
        return impl_->generate_greedy_dflash2_impl(prompt_ids, max_new_tokens, stats,
                                                   stop_tokens, on_token, reuse_prefix);
    }

    void GlimmerModel::print_memory_usage(std::ostream &os) const
    {
        for (int i = 0; i < impl_->num_gpus; ++i)
        {
            const auto &c = *impl_->ctx[static_cast<size_t>(i)];
            size_t free_b = 0, total_b = 0;
            (void)cudaSetDevice(c.device);
            (void)cudaMemGetInfo(&free_b, &total_b);
            os << "device " << c.device << ": allocated " << (impl_->alloc_bytes[i] >> 20)
               << " MiB, free " << (free_b >> 20) << " MiB, total " << (total_b >> 20)
               << " MiB, p2p=" << (impl_->use_p2p ? "on" : "off") << '\n';
        }
    }

} // namespace lajilao::models::glimmer_1_5
