// Qwen4 model facade / lifecycle / generation orchestration.
// Dependency graph:
//   qwen4_model.cpp -> qwen4_load/weights (Impl::load, load_tp, allocate_runtime)
//                  -> qwen4_forward_ops.cpp (plain stage launches)
//                  -> qwen4_workspace.hpp (scratch buffers)
//                  -> qwen4_mtp.cpp (optional speculative drafter)
// Forward order per layer:
//   norm/PLE -> HC read -> GDN/QSA mixer -> HC allreduce update -> HC read ->
//   router/shared/MoE -> HC update -> LM head.
#include "lajilao/models/qwen4/qwen4.hpp"
#include "lajilao/models/qwen4/qwen4_forward_ops.hpp"
#include "lajilao/models/qwen4/qwen4_host_dequant.hpp"
#include "lajilao/models/qwen4/qwen4_internal.hpp"
#include "lajilao/models/qwen4/qwen4_mtp.hpp"
#include "lajilao/models/qwen4/qwen4_workspace.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lajilao::models::qwen4
{
    namespace
    {

        [[noreturn]] void fail(const std::string &msg) { throw std::runtime_error("Qwen4: " + msg); }

        void check_cuda(cudaError_t err, const char *expr, const char *op, int device,
                        const char *file, int line)
        {
            if (err == cudaSuccess)
                return;
            std::ostringstream msg;
            msg << "Qwen4 CUDA error in " << op << " (device=" << device << ", expr='" << expr
                << "', " << file << ':' << line << "): " << cudaGetErrorString(err);
            throw std::runtime_error(msg.str());
        }

#define QWEN4_MODEL_CHECK(expr, op, device)                                                        \
    do                                                                                             \
    {                                                                                              \
        const cudaError_t _q4m_err = (expr);                                                       \
        if (_q4m_err != cudaSuccess)                                                               \
            check_cuda(_q4m_err, #expr, (op), (device), __FILE__, __LINE__);                        \
    } while (0)

        int64_t value_i64(const gguf::Value &v, const std::string &key)
        {
            if (!v.numeric())
                fail("metadata '" + key + "' is not numeric");
            return v.as_i64();
        }

        uint64_t need_u64(const gguf::ModelIndex &idx, const std::string &key)
        {
            const gguf::Value *v = idx.attribute(key);
            if (!v)
                fail("missing metadata '" + key + "'");
            const uint64_t x = static_cast<uint64_t>(value_i64(*v, key));
            return x;
        }

        float need_f32(const gguf::ModelIndex &idx, const std::string &key)
        {
            const gguf::Value *v = idx.attribute(key);
            if (!v)
                fail("missing metadata '" + key + "'");
            if (!v->numeric())
                fail("metadata '" + key + "' is not numeric");
            return static_cast<float>(v->as_f64());
        }

        std::vector<int64_t> need_list_i64(const gguf::ModelIndex &idx, const std::string &key)
        {
            const gguf::Value *v = idx.attribute(key);
            if (!v || v->kind != gguf::Kind::List)
                fail("missing list metadata '" + key + "'");
            std::vector<int64_t> out;
            out.reserve(v->items.size());
            for (const auto &item : v->items)
                out.push_back(value_i64(item, key));
            return out;
        }

        struct TensorSlice
        {
            const gguf::Tensor *t = nullptr;
            int row_start = 0;
            int rows = 0;
        };

        TensorSlice resolve_layer_slice(const gguf::ModelIndex &idx, const std::string &name,
                                        bool direct_merged)
        {
            if (const gguf::Tensor *t = idx.tensor(name))
            {
                const int rows = t->dims.size() > 1 ? static_cast<int>(t->dims[1]) : 1;
                return {t, 0, rows};
            }
            if (!direct_merged || name.rfind("blk.", 0) != 0)
                return {};
            const size_t dot = name.find('.', 4);
            if (dot == std::string::npos)
                return {};
            const std::string pfx = name.substr(0, dot + 1);
            const std::string suffix = name.substr(dot + 1);
            auto merged = [&](const char *src_suffix, int r0, int rows) -> TensorSlice
            {
                const gguf::Tensor *t = idx.tensor(pfx + src_suffix);
                if (!t)
                    return {};
                return {t, r0, rows};
            };
            if (suffix == "hc_attn_down.weight")
                return merged("hc_attn_down_inject.weight", 0, kHcRank);
            if (suffix == "hc_attn_inject.weight")
                return merged("hc_attn_down_inject.weight", kHcRank, kHc);
            if (suffix == "hc_ffn_down.weight")
                return merged("hc_ffn_down_inject.weight", 0, kHcRank);
            if (suffix == "hc_ffn_inject.weight")
                return merged("hc_ffn_down_inject.weight", kHcRank, kHc);
            if (suffix == "attn_qkv.weight")
                return merged("attn_qkv_gate.weight", 0, kGdnConvDim);
            if (suffix == "attn_gate.weight")
                return merged("attn_qkv_gate.weight", kGdnConvDim, kGdnValDim);
            if (suffix == "ssm_beta.weight")
                return merged("ssm_beta_alpha.weight", 0, kGdnVHeads);
            if (suffix == "ssm_alpha.weight")
                return merged("ssm_beta_alpha.weight", kGdnVHeads, kGdnVHeads);
            return {};
        }

        void copy_tensor_to_device(const gguf::Tensor *t, const std::string &name,
                                   const uint8_t *host, size_t bytes, void *dst, int device,
                                   const char *op)
        {
            if (t->type == 30 && name.find("ple_conv1d.weight") != std::string::npos)
            {
                const size_t count = bytes / 2u;
                std::vector<uint16_t> converted(count);
                for (size_t i = 0; i < count; ++i)
                {
                    uint16_t bits = 0;
                    std::memcpy(&bits, host + i * 2u, 2u);
                    converted[i] = host_dequant::float_to_half(host_dequant::bf16_to_float(bits));
                }
                QWEN4_MODEL_CHECK(cudaMemcpy(dst, converted.data(), bytes,
                                             cudaMemcpyHostToDevice),
                                  op, device);
                return;
            }
            QWEN4_MODEL_CHECK(cudaMemcpy(dst, host, bytes, cudaMemcpyHostToDevice), op, device);
        }

        struct SlabLoad
        {
            std::unique_ptr<DeviceBuffer> buffer;
            std::unordered_map<std::string, size_t> offsets;
            std::unordered_map<std::string, size_t> bytes;
        };

        // Loads the named tensors into one device slab in order, 256-byte aligned.
        SlabLoad load_slab(const gguf::ModelIndex &idx, const uint8_t *base, int device,
                           const std::vector<std::string> &names, bool direct_merged = false)
        {
            SlabLoad out;
            std::vector<std::pair<std::string, size_t>> plan;
            std::vector<TensorSlice> metas;
            std::vector<size_t> host_offsets;
            std::vector<size_t> item_bytes;
            size_t cur = 0;
            for (const auto &name : names)
            {
                const TensorSlice rs = resolve_layer_slice(idx, name, direct_merged);
                if (!rs.t)
                    fail("missing tensor '" + name + "'");
                const int full_rows =
                    rs.t->dims.size() > 1 ? static_cast<int>(rs.t->dims[1]) : 1;
                const size_t full_bytes = static_cast<size_t>(rs.t->num_bytes);
                const size_t row_bytes = full_bytes / static_cast<size_t>(full_rows);
                const size_t host_off = static_cast<size_t>(rs.row_start) * row_bytes;
                const size_t bytes = static_cast<size_t>(rs.rows) * row_bytes;
                cur = (cur + 255u) & ~static_cast<size_t>(255u);
                plan.emplace_back(name, cur);
                metas.push_back(rs);
                host_offsets.push_back(host_off);
                item_bytes.push_back(bytes);
                out.offsets[name] = cur;
                out.bytes[name] = bytes;
                cur += bytes;
            }
            cur = (cur + 255u) & ~static_cast<size_t>(255u);
            out.buffer = std::make_unique<DeviceBuffer>(device, cur);
            Device(device).set_current();
            for (size_t i = 0; i < names.size(); ++i)
            {
                const TensorSlice &rs = metas[i];
                const uint8_t *host = base + idx.payload_offset + rs.t->offset + host_offsets[i];
                void *dst = static_cast<uint8_t *>(out.buffer->data()) + plan[i].second;
                copy_tensor_to_device(rs.t, names[i], host, item_bytes[i], dst, device,
                                      "load_slab memcpy");
            }
            return out;
        }

        void require_type(const gguf::Tensor *t, uint32_t type, const char *what)
        {
            if (t->type != type)
                fail(std::string("tensor '") + t->name + "' has GGUF type " +
                     std::to_string(t->type) + ", expected " + std::to_string(type) + " (" + what +
                     ")");
        }

        // Per-layer tensor suffixes shared by the layer-split and TP loaders.
        std::vector<std::string> layer_tensor_suffixes(int l, bool full)
        {
            std::vector<std::string> names;
            auto add = [&](const char *s) { names.emplace_back(s); };
            add("hc_attn_down.weight");
            add("hc_attn_inject.weight");
            add("hc_attn_up.weight");
            add("hc_attn_norm.weight");
            add("hc_ffn_down.weight");
            add("hc_ffn_inject.weight");
            add("hc_ffn_up.weight");
            add("hc_ffn_norm.weight");
            if (!full)
            {
                add("attn_qkv.weight");
                add("attn_gate.weight");
                add("ssm_beta.weight");
                add("ssm_alpha.weight");
                add("ssm_out.weight");
                add("ssm_conv1d.weight");
                add("ssm_a");
                add("ssm_dt.bias");
                add("ssm_norm.weight");
            }
            else
            {
                add("attn_q.weight");
                add("attn_k.weight");
                add("attn_v.weight");
                add("attn_output.weight");
                add("attn_q_norm.weight");
                add("attn_k_norm.weight");
                add("indexer.q_proj.weight");
                add("indexer.k_proj.weight");
                add("indexer.q_norm.weight");
                add("indexer.k_norm.weight");
            }
            add("ffn_gate_inp.weight");
            add("ffn_gate_inp_shexp.weight");
            add("ffn_gate_shexp.weight");
            add("ffn_up_shexp.weight");
            add("ffn_down_shexp.weight");
            add("ffn_gate_exps.weight");
            add("ffn_up_exps.weight");
            add("ffn_down_exps.weight");
            if (l == kPleLayer)
            {
                add("ple_key.weight");
                add("ple_value.weight");
                add("ple_conv1d.weight");
                add("ple_norm_key.weight");
                add("ple_norm_query.weight");
                add("ple_norm_conv.weight");
            }
            return names;
        }

    } // namespace

    struct Model::Impl
    {
        Options opt;
        int split_layer = 20;
        int n_devices = 1;
        std::vector<int> layer_device;

        std::unique_ptr<MappedFile> ple_file;
        const uint8_t *ple_table = nullptr;
        size_t ple_table_bytes = 0;
        size_t ple_row_bytes = 72;
        uint64_t ple_rows = 0;
        int ple_table_quant = 20; // IQ4_NL or Q5_0

        std::vector<uint8_t> embed_table; // host copy of token_embd (IQ4_NL or Q8_0)
        size_t embed_row_bytes = 1152;
        int embed_quant = 20; // IQ4_NL or Q8_0

        int64_t ple_mult[3] = {0, 0, 0};
        int64_t ple_head_off[kPleHeads] = {};
        int64_t ple_head_vocab[kPleHeads] = {};

        float eps = kEps;

        std::vector<LayerWeights> layers;
        std::vector<std::unique_ptr<DeviceBuffer>> layer_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> layer_packed_slabs;
        std::vector<std::unique_ptr<LayerState>> states;
        std::unique_ptr<DeviceBuffer> head_slab;
        std::unique_ptr<DeviceBuffer> out_weight_slab;
        std::unique_ptr<DeviceBuffer> head_packed_slab;
        Q8Packed out_hc_down_p;
        Q8Packed out_hc_up_p;
        const float *out_hc_norm = nullptr;
        const float *out_hc_down = nullptr;
        const float *out_hc_up = nullptr;
        const void *out_weight = nullptr;
        Q8Packed out_weight_q8;
        int output_quant = 14; // Q6_K or Q8_0

        // Tensor-parallel (2 GPU) shards: [layer][rank].
        bool tp_mode = false;
        std::vector<std::array<LayerWeights, 2>> tp_layers;
        std::vector<std::unique_ptr<DeviceBuffer>> tp_raw_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> tp_pack_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> tp_router_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> tp_tc_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> tp_q4_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> ple_q4_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> ple_q8_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> ple_tc_slabs;
        std::vector<std::unique_ptr<DeviceBuffer>> tp_aux_slabs;
        std::vector<std::unique_ptr<LayerState>> tp_states;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_head_raw_slabs;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_head_pack_slabs;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_head_logits;
        std::array<Q8Packed, 2> tp_out_hc_down_p;
        std::array<Q8Packed, 2> tp_out_hc_up_p;
        std::array<const float *, 2> tp_out_hc_norm{};
        std::array<const void *, 2> tp_out_weight{};
        std::array<const void *, 2> tp_out_weight_q4{};
        std::array<Q8Packed, 2> tp_out_weight_q8;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_head_q4_slabs;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_head_q8_slabs;
        std::array<std::unique_ptr<GraphExec>, 2> tp_graphs;
        bool tp_graph_on = false;
        std::array<std::vector<std::unique_ptr<GraphExec>>, 2> layer_graph_a;
        std::array<std::vector<std::unique_ptr<GraphExec>>, 2> layer_graph_b;
        std::array<std::vector<std::unique_ptr<GraphExec>>, 2> gdn_mixer_graph;
        std::array<std::vector<char>, 2> gdn_mixer_ok;
        std::array<std::vector<char>, 2> layer_graph_a_ok;
        std::array<std::vector<char>, 2> layer_graph_b_ok;
        std::array<std::vector<std::unique_ptr<Event>>, 2> layer_fork_ev;
        std::array<std::vector<std::unique_ptr<Event>>, 2> layer_join_ev;
        std::map<int, std::unique_ptr<Stream>> aux_streams;
        std::array<std::unique_ptr<Event>, 2> eager_fork_ev;
        std::array<std::unique_ptr<Event>, 2> eager_join_ev;
        std::array<std::unique_ptr<Event>, 2> eager_qsa_fork_ev;
        std::array<std::unique_ptr<Event>, 2> eager_qsa_join_ev;
        bool layer_graphs_on = false;
        std::array<std::vector<std::unique_ptr<Event>>, 2> tp_reduce_events;
        int tp_reduce_event_idx = 0;
        std::unique_ptr<PinnedHostBuffer> tp_meta_stage;
        int32_t tp_epoch = 0;
        std::map<int, std::unique_ptr<DeviceBuffer>> tp_logits_bufs;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_verify_logits;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_verify_idx;
        std::array<std::unique_ptr<DeviceBuffer>, 2> tp_verify_val;

        // MTP speculative decoder (TP path only; single-device drafter on device0).
        std::unique_ptr<MtpRuntime> mtp;
        bool mtp_ready = false;
        bool mtp_warned = false;
        int mtp_ctx = 0;
        bool mtp_prime_active = false;
        bool mtp_sequence_primed = false;
        int mtp_prime_total = 0;
        struct SnapEntry
        {
            int dev = 0;
            void *src = nullptr;
            size_t bytes = 0;
            size_t off = 0;
        };
        std::vector<SnapEntry> snap_entries;
        std::array<std::unique_ptr<DeviceBuffer>, 2> snap_buffers;

        struct PrefixSnapEntry
        {
            int dev = 0;
            void *src = nullptr;
            size_t bytes = 0;
            size_t off = 0;
        };
        struct PrefixCheckpoint
        {
            int pos = 0;
            bool prompt_end = false;
            uint64_t stamp = 0;
            std::vector<int32_t> tokens;
            bool has_head = false;
            int32_t argmax = -1;
            std::vector<float> logits;
            std::array<std::unique_ptr<DeviceBuffer>, 2> buffers;
        };
        std::vector<PrefixSnapEntry> prefix_entries;
        std::array<size_t, 2> prefix_slot_bytes{0, 0};
        std::vector<PrefixCheckpoint> prefix_checkpoints;
        uint64_t prefix_stamp = 0;
        int prefix_max_slots = 0;
        bool prefix_cache_enabled = false;
        bool prefix_restore_active = false;
        bool restored_head = false;
        std::vector<float> restored_logits;

        std::map<int, std::unique_ptr<Workspace>> workspaces;
        std::map<int, std::unique_ptr<BatchWorkspace>> batch_workspaces;
        std::map<int, std::unique_ptr<DeviceBuffer>> sample_scratch;
        std::map<int, std::unique_ptr<Stream>> streams;
        std::map<int, std::unique_ptr<Stream>> copy_streams;
        std::unique_ptr<Event> copy_done_ev[2][2];
        std::unique_ptr<PinnedHostBuffer> batch_h_stage;
        std::unique_ptr<PinnedHostBuffer> batch_ple_stage;
        std::unique_ptr<PinnedHostBuffer> batch_h_stage_b;
        std::unique_ptr<PinnedHostBuffer> batch_ple_stage_b;
        bool p2p = false;
        std::unique_ptr<PinnedHostBuffer> xfer_host;
        std::unique_ptr<PinnedHostBuffer> ple_stage;
        std::unique_ptr<PinnedHostBuffer> embed_stage;
        std::unique_ptr<PinnedHostBuffer> mtp_tok_stage;

        std::vector<int32_t> token_hist;
        std::vector<int32_t> all_tokens;
        int pos = 0;
        std::vector<float> last_logits;
        int32_t last_argmax = -1;
        int head_device = 0;
        FILE *dump_layers_fp = nullptr;
        std::vector<float> dump_layers_host;
        bool no_ple = false;
        std::string debug_dir;

        explicit Impl(const Options &o) : opt(o)
        {
            if (opt.model_path.empty())
                fail("model_path is required");
            if (opt.ple_path.empty())
                fail("ple_path is required");
            if (opt.num_gpus != 1 && opt.num_gpus != 2)
                fail("num_gpus must be 1 or 2");
            if (opt.context <= 0 || opt.context > 1048576)
                fail("invalid context");
            split_layer = opt.split_layer > 0 ? opt.split_layer : 20;
            if (opt.num_gpus == 2 && (split_layer <= 0 || split_layer >= kLayers))
                fail("split_layer out of range");
            if (opt.num_gpus == 1)
                split_layer = kLayers;
            n_devices = opt.num_gpus;
            layer_device.resize(kLayers);
            for (int l = 0; l < kLayers; ++l)
                layer_device[l] = (opt.num_gpus == 2 && l >= split_layer) ? opt.device1 : opt.device0;

            head_device = layer_device[kLayers - 1];
            const char *nople_env = std::getenv("QWEN4_NO_PLE");
            no_ple = nople_env && nople_env[0] == '1';
            if (const char *dd = std::getenv("QWEN4_DEBUG_DIR"))
                debug_dir = dd;
            if (const char *ls = std::getenv("QWEN4_LAYER_SPLIT"))
                if (ls[0] == '1')
                    opt.tensor_parallel = false;
            if (opt.num_gpus == 2)
            {
                Device d0(opt.device0), d1(opt.device1);
                p2p = d0.can_access_peer(opt.device1) && d1.can_access_peer(opt.device0);
                if (p2p)
                    p2p = d0.enable_peer_access(opt.device1) && d1.enable_peer_access(opt.device0);
            }
            tp_mode = opt.num_gpus == 2 && opt.tensor_parallel && p2p;
            if (const char *g = std::getenv("QWEN4_GRAPH"))
                if (g[0] == '1')
                {
                    // QSA indexer append/selection carries per-token host positions; keep the eager
                    // event-synchronized path (also faster in earlier measurements).
                    if (opt.verbose)
                        std::cerr << "Qwen4: QWEN4_GRAPH requested but disabled for long-context QSA\n";
                    tp_graph_on = false;
                }
            if (tp_mode)
                load_tp();
            else
                load();
            {
                // Drop clean page-cache pages of the trunk mapping after upload so the
                // PLE table stays resident and decode does not fault from disk.
                const int fd = ::open(opt.model_path.c_str(), O_RDONLY);
                if (fd >= 0)
                {
                    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                    ::close(fd);
                }
            }
            allocate_runtime();
            setup_prefix_cache();
            if (!opt.mtp_path.empty())
                setup_mtp();
            else if (tp_mode && opt.lookup)
                setup_snapshots();
            reset();
            if (tp_mode && tp_graph_on)
                capture_tp_graphs();
            if (tp_mode)
            {
                const char *lg = std::getenv("QWEN4_LAYER_GRAPH");
                layer_graphs_on = (lg && lg[0] == '1');
                if (layer_graphs_on)
                    capture_layer_graphs();
                capture_gdn_mixer_graphs();
            }
        }

        ~Impl()
        {
            // Let device buffers destruct before streams/workspaces? They are all RAII;
            // synchronize to avoid frees while kernels are in flight.
            for (auto &kv : streams)
            {
                if (kv.second)
                {
                    try
                    {
                        kv.second->synchronize();
                    }
                    catch (...)
                    {
                    }
                }
            }
        }

        void load_ple_metadata(const gguf::ModelIndex &idx)
        {
            const auto mult = need_list_i64(idx, "qwen4exp.ple.layer_multipliers");
            const auto head_off = need_list_i64(idx, "qwen4exp.ple.head_offsets");
            const auto head_vocab = need_list_i64(idx, "qwen4exp.ple.head_vocab_sizes");
            if (mult.size() < 3 || head_off.size() < kPleHeads || head_vocab.size() < kPleHeads)
                fail("bad PLE metadata arrays");
            for (int i = 0; i < 3; ++i)
                ple_mult[i] = mult[i];
            for (int i = 0; i < kPleHeads; ++i)
            {
                ple_head_off[i] = head_off[i];
                ple_head_vocab[i] = head_vocab[i];
            }
        }

        void load_embed_table(const gguf::ModelIndex &idx, const MappedFile &file,
                              bool check_shape)
        {
            // Keep token embedding table in a host copy so the model mapping can be closed.
            const gguf::Tensor *te = idx.tensor("token_embd.weight");
            if (!te)
                fail("missing token_embd.weight");
            if (te->type != 20 && te->type != 8)
                fail("token_embd.weight has GGUF type " + std::to_string(te->type) +
                     ", expected IQ4_NL or Q8_0");
            if (check_shape &&
                (te->dims.size() != 2 || te->dims[0] != kHidden || te->dims[1] != kVocab))
                fail("unexpected token_embd shape");
            embed_quant = static_cast<int>(te->type);
            embed_row_bytes =
                static_cast<size_t>(kHidden / 32) * (te->type == 20 ? 18u : 34u);
            embed_table.resize(static_cast<size_t>(te->num_bytes));
            std::memcpy(embed_table.data(), file.data() + idx.payload_offset + te->offset,
                        static_cast<size_t>(te->num_bytes));
        }

        void load_ple_table()
        {
            ple_file = std::make_unique<MappedFile>(opt.ple_path);
            const gguf::ModelIndex pidx =
                gguf::load_gguf_index(ple_file->data(), ple_file->size(), opt.ple_path);
            const gguf::Tensor *pt = pidx.tensor("per_layer_token_embd.weight");
            if (!pt)
                fail("PLE shard has no per_layer_token_embd.weight");
            if (pt->type != 20 && pt->type != 6)
                fail("per_layer_token_embd.weight has GGUF type " +
                     std::to_string(pt->type) + ", expected IQ4_NL or Q5_0");
            if (pt->dims.size() != 2 || pt->dims[0] != kPleHeadDim)
                fail("unexpected PLE table shape");
            ple_rows = pt->dims[1];
            ple_table_quant = static_cast<int>(pt->type);
            ple_row_bytes =
                static_cast<size_t>(kPleHeadDim / 32) * (pt->type == 20 ? 18u : 22u);
            ple_table = ple_file->data() + pidx.payload_offset + pt->offset;
            ple_table_bytes = static_cast<size_t>(pt->num_bytes);
            for (int h = 0; h < kPleHeads; ++h)
            {
                const uint64_t need = static_cast<uint64_t>(ple_head_off[h]) +
                                      static_cast<uint64_t>(ple_head_vocab[h]);
                if (need > ple_rows)
                    fail("PLE head ranges exceed table rows");
            }
            if (!opt.preload_ple)
                return;
            const auto p0 = std::chrono::steady_clock::now();
            (void)madvise(const_cast<uint8_t *>(ple_table), ple_table_bytes, MADV_WILLNEED);
            volatile uint8_t sink = 0;
            for (size_t off = 0; off < ple_table_bytes; off += 4096u)
                sink ^= ple_table[off];
            (void)sink;
            if (opt.verbose)
            {
                const double sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
                std::cerr << "Qwen4: PLE table preloaded (" << ple_table_bytes / (1u << 20)
                          << " MiB) in " << sec << " s\n";
            }
        }

        void load()
        {
            auto t0 = std::chrono::steady_clock::now();
            MappedFile model_file(opt.model_path);
            const gguf::ModelIndex idx = gguf::load_gguf_index(
                model_file.data(), model_file.size(), opt.model_path);
            const std::string arch(idx.text("general.architecture").value_or(std::string_view{}));
            if (arch != "qwen4exp")
                fail("unsupported architecture '" + arch + "' (expected qwen4exp)");
            const uint64_t block_count = need_u64(idx, "qwen4exp.block_count");
            int n_mtp = 0;
            if (const gguf::Value *nv = idx.attribute("qwen4exp.nextn_predict_layers"))
                if (nv->numeric())
                    n_mtp = static_cast<int>(nv->as_i64());
            if (!(block_count == kLayers ||
                  (n_mtp > 0 && block_count == static_cast<uint64_t>(kLayers + n_mtp))))
                fail("unexpected block_count");
            if (need_u64(idx, "qwen4exp.embedding_length") != kHidden)
                fail("embedding_length is not 2048");
            if (need_u64(idx, "qwen4exp.expert_count") != kExperts ||
                need_u64(idx, "qwen4exp.expert_used_count") != kTopK)
                fail("unexpected MoE geometry");
            if (need_u64(idx, "qwen4exp.hyper_connection.count") != kHc ||
                need_u64(idx, "qwen4exp.hyper_connection.low_rank") != kHcRank)
                fail("unexpected hyper-connection geometry");
            eps = need_f32(idx, "qwen4exp.attention.layer_norm_rms_epsilon");

            load_ple_metadata(idx);
            const bool direct_merged = idx.tensor("blk.0.attn_qkv_gate.weight") != nullptr;
            const auto rec = need_list_i64(idx, "qwen4exp.attention.recurrent_layers");
            if (static_cast<int>(rec.size()) < kLayers)
                fail("recurrent_layers length mismatch");
            load_embed_table(idx, model_file, true);

            layers.resize(kLayers);
            states.resize(kLayers);
            for (int l = 0; l < kLayers; ++l)
            {
                const bool full = rec[l] == 0;
                const int dev = layer_device[l];
                const std::string p = "blk." + std::to_string(l) + ".";
                std::vector<std::string> names;
                for (const auto &suffix : layer_tensor_suffixes(l, full))
                    names.push_back(p + suffix);

                SlabLoad slab = load_slab(idx, model_file.data(), dev, names, direct_merged);
                auto get = [&](const std::string &n) -> uint8_t *
                {
                    return static_cast<uint8_t *>(slab.buffer->data()) + slab.offsets.at(n);
                };
                auto tget = [&](const std::string &n) -> const gguf::Tensor *
                {
                    const TensorSlice rs = resolve_layer_slice(idx, n, direct_merged);
                    if (!rs.t)
                        fail("missing tensor '" + n + "'");
                    return rs.t;
                };

                // Validate adjacency assumptions for fused GEMVs.
                auto require_adjacent = [&](const std::string &a, const std::string &b)
                {
                    if (slab.offsets.at(b) != slab.offsets.at(a) + slab.bytes.at(a))
                        fail("internal slab layout: " + a + " and " + b + " are not contiguous");
                };
                require_adjacent(p + "hc_attn_down.weight", p + "hc_attn_inject.weight");
                require_adjacent(p + "hc_ffn_down.weight", p + "hc_ffn_inject.weight");
                if (!full)
                {
                    require_adjacent(p + "attn_qkv.weight", p + "attn_gate.weight");
                    require_adjacent(p + "ssm_beta.weight", p + "ssm_alpha.weight");
                }
                else
                {
                    require_adjacent(p + "attn_q.weight", p + "attn_k.weight");
                    require_adjacent(p + "attn_k.weight", p + "attn_v.weight");
                }
                require_adjacent(p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight");

                LayerWeights &lw = layers[l];
                lw.device = dev;
                lw.is_full_attention = full;
                lw.hc_attn_norm = reinterpret_cast<const float *>(get(p + "hc_attn_norm.weight"));
                lw.hc_attn_down = reinterpret_cast<const float *>(get(p + "hc_attn_down.weight"));
                lw.hc_attn_inject =
                    reinterpret_cast<const float *>(get(p + "hc_attn_inject.weight"));
                lw.hc_attn_up = reinterpret_cast<const float *>(get(p + "hc_attn_up.weight"));
                lw.hc_ffn_norm = reinterpret_cast<const float *>(get(p + "hc_ffn_norm.weight"));
                lw.hc_ffn_down = reinterpret_cast<const float *>(get(p + "hc_ffn_down.weight"));
                lw.hc_ffn_inject =
                    reinterpret_cast<const float *>(get(p + "hc_ffn_inject.weight"));
                lw.hc_ffn_up = reinterpret_cast<const float *>(get(p + "hc_ffn_up.weight"));

                require_type(tget(p + "hc_attn_norm.weight"), 0, "F32");
                require_type(tget(p + "hc_attn_down.weight"), 8, "Q8_0");
                require_type(tget(p + "hc_attn_inject.weight"), 8, "Q8_0");
                require_type(tget(p + "hc_attn_up.weight"), 8, "Q8_0");
                require_type(tget(p + "hc_ffn_norm.weight"), 0, "F32");
                require_type(tget(p + "hc_ffn_down.weight"), 8, "Q8_0");
                require_type(tget(p + "hc_ffn_inject.weight"), 8, "Q8_0");
                require_type(tget(p + "hc_ffn_up.weight"), 8, "Q8_0");

                if (!full)
                {
                    lw.attn_qkv = reinterpret_cast<const float *>(get(p + "attn_qkv.weight"));
                    lw.attn_gate = reinterpret_cast<const float *>(get(p + "attn_gate.weight"));
                    lw.ssm_beta = reinterpret_cast<const float *>(get(p + "ssm_beta.weight"));
                    lw.ssm_alpha = reinterpret_cast<const float *>(get(p + "ssm_alpha.weight"));
                    lw.ssm_out = reinterpret_cast<const float *>(get(p + "ssm_out.weight"));
                    lw.ssm_conv1d = reinterpret_cast<const float *>(get(p + "ssm_conv1d.weight"));
                    lw.ssm_a = reinterpret_cast<const float *>(get(p + "ssm_a"));
                    lw.ssm_dt = reinterpret_cast<const float *>(get(p + "ssm_dt.bias"));
                    lw.ssm_norm = reinterpret_cast<const float *>(get(p + "ssm_norm.weight"));
                    require_type(tget(p + "attn_qkv.weight"), 8, "Q8_0");
                    require_type(tget(p + "attn_gate.weight"), 8, "Q8_0");
                    require_type(tget(p + "ssm_beta.weight"), 8, "Q8_0");
                    require_type(tget(p + "ssm_alpha.weight"), 8, "Q8_0");
                    require_type(tget(p + "ssm_out.weight"), 8, "Q8_0");
                    require_type(tget(p + "ssm_conv1d.weight"), 0, "F32");
                    require_type(tget(p + "ssm_a"), 0, "F32");
                    require_type(tget(p + "ssm_dt.bias"), 0, "F32");
                    require_type(tget(p + "ssm_norm.weight"), 0, "F32");
                }
                else
                {
                    lw.attn_q = reinterpret_cast<const float *>(get(p + "attn_q.weight"));
                    lw.attn_k = reinterpret_cast<const float *>(get(p + "attn_k.weight"));
                    lw.attn_v = reinterpret_cast<const float *>(get(p + "attn_v.weight"));
                    lw.attn_output = reinterpret_cast<const float *>(get(p + "attn_output.weight"));
                    lw.attn_q_norm = reinterpret_cast<const float *>(get(p + "attn_q_norm.weight"));
                    lw.attn_k_norm = reinterpret_cast<const float *>(get(p + "attn_k_norm.weight"));
                    lw.indexer_q_proj =
                        reinterpret_cast<const uint16_t *>(get(p + "indexer.q_proj.weight"));
                    lw.indexer_k_proj =
                        reinterpret_cast<const uint16_t *>(get(p + "indexer.k_proj.weight"));
                    lw.indexer_q_norm =
                        reinterpret_cast<const float *>(get(p + "indexer.q_norm.weight"));
                    lw.indexer_k_norm =
                        reinterpret_cast<const float *>(get(p + "indexer.k_norm.weight"));
                    require_type(tget(p + "attn_q.weight"), 8, "Q8_0");
                    require_type(tget(p + "attn_k.weight"), 8, "Q8_0");
                    require_type(tget(p + "attn_v.weight"), 8, "Q8_0");
                    require_type(tget(p + "attn_output.weight"), 8, "Q8_0");
                    require_type(tget(p + "attn_q_norm.weight"), 0, "F32");
                    require_type(tget(p + "attn_k_norm.weight"), 0, "F32");
                    require_type(tget(p + "indexer.q_proj.weight"), 30, "BF16");
                    require_type(tget(p + "indexer.k_proj.weight"), 30, "BF16");
                    require_type(tget(p + "indexer.q_norm.weight"), 0, "F32");
                    require_type(tget(p + "indexer.k_norm.weight"), 0, "F32");
                }

                lw.ffn_gate_inp =
                    reinterpret_cast<const float *>(get(p + "ffn_gate_inp.weight"));
                lw.ffn_gate_inp_shexp =
                    reinterpret_cast<const float *>(get(p + "ffn_gate_inp_shexp.weight"));
                lw.ffn_gate_shexp =
                    reinterpret_cast<const float *>(get(p + "ffn_gate_shexp.weight"));
                lw.ffn_up_shexp = reinterpret_cast<const float *>(get(p + "ffn_up_shexp.weight"));
                lw.ffn_down_shexp =
                    reinterpret_cast<const float *>(get(p + "ffn_down_shexp.weight"));
                lw.ffn_gate_exps = get(p + "ffn_gate_exps.weight");
                lw.ffn_up_exps = get(p + "ffn_up_exps.weight");
                lw.ffn_down_exps = get(p + "ffn_down_exps.weight");
                require_type(tget(p + "ffn_gate_inp.weight"), 0, "F32");
                require_type(tget(p + "ffn_gate_inp_shexp.weight"), 0, "F32");
                require_type(tget(p + "ffn_gate_shexp.weight"), 8, "Q8_0");
                require_type(tget(p + "ffn_up_shexp.weight"), 8, "Q8_0");
                require_type(tget(p + "ffn_down_shexp.weight"), 8, "Q8_0");
                const uint32_t gq = tget(p + "ffn_gate_exps.weight")->type;
                const uint32_t uq = tget(p + "ffn_up_exps.weight")->type;
                const uint32_t dq = tget(p + "ffn_down_exps.weight")->type;
                if (gq != uq || (gq != 12 && gq != 13) || (dq != 13 && dq != 14))
                    fail("unexpected routed expert quant types in layer " + std::to_string(l));
                lw.gate_up_quant = static_cast<int>(gq);
                lw.down_quant = static_cast<int>(dq);

                if (l == kPleLayer)
                {
                    const gguf::Tensor *tple_key = tget(p + "ple_key.weight");
                    const gguf::Tensor *tple_value = tget(p + "ple_value.weight");
                    const gguf::Tensor *tple_conv = tget(p + "ple_conv1d.weight");
                    lw.ple_conv1d =
                        reinterpret_cast<const uint16_t *>(get(p + "ple_conv1d.weight"));
                    lw.ple_norm_key =
                        reinterpret_cast<const float *>(get(p + "ple_norm_key.weight"));
                    lw.ple_norm_query =
                        reinterpret_cast<const float *>(get(p + "ple_norm_query.weight"));
                    lw.ple_norm_conv =
                        reinterpret_cast<const float *>(get(p + "ple_norm_conv.weight"));
                    require_type(tget(p + "ple_norm_key.weight"), 0, "F32");
                    require_type(tget(p + "ple_norm_query.weight"), 0, "F32");
                    require_type(tget(p + "ple_norm_conv.weight"), 0, "F32");
                    if (tple_conv->type != 1 && tple_conv->type != 30)
                        fail("ple_conv1d.weight has unsupported GGUF type " +
                             std::to_string(tple_conv->type));
                    if (tple_key->type == 8 && tple_value->type == 8)
                    {
                        lw.ple_key = nullptr;
                        lw.ple_value = nullptr;
                        build_ple_q8(lw, get(p + "ple_key.weight"), get(p + "ple_value.weight"),
                                     dev);
                    }
                    else
                    {
                        require_type(tple_key, 30, "BF16");
                        require_type(tple_value, 30, "BF16");
                        lw.ple_key =
                            reinterpret_cast<const uint16_t *>(get(p + "ple_key.weight"));
                        lw.ple_value =
                            reinterpret_cast<const uint16_t *>(get(p + "ple_value.weight"));
                        build_ple_q4(lw, dev);
                    }
                }

                // Build packed Q8_0 weight groups from the raw slab on the GPU.
                struct PGroup
                {
                    const void *raw;
                    int K;
                    int N;
                    Q8Packed *dst;
                };
                std::vector<PGroup> groups;
                auto add_group = [&](const void *raw, int K, int N, Q8Packed *dst)
                { groups.push_back(PGroup{raw, K, N, dst}); };
                add_group(lw.hc_attn_down, kHcDim, kHcRank + kHc, &lw.hc_attn_down_ni);
                add_group(lw.hc_attn_up, kHcRank, kHcDim, &lw.hc_attn_up_p);
                add_group(lw.hc_ffn_down, kHcDim, kHcRank + kHc, &lw.hc_ffn_down_ni);
                add_group(lw.hc_ffn_up, kHcRank, kHcDim, &lw.hc_ffn_up_p);
                if (!full)
                {
                    add_group(lw.attn_qkv, kHidden, kGdnConvDim + kGdnValDim, &lw.gdn_qkv_gate);
                    add_group(lw.ssm_beta, kHidden, 2 * kGdnVHeads, &lw.gdn_ba);
                    add_group(lw.ssm_out, kGdnValDim, kHidden, &lw.gdn_out);
                }
                else
                {
                    add_group(lw.attn_q, kHidden, kHidden * 4 + 2 * kKvHeads * kHeadDim,
                              &lw.qsa_qkv);
                    add_group(lw.attn_output, kGdnValDim, kHidden, &lw.qsa_out);
                }
                add_group(lw.ffn_gate_shexp, kHidden, 2 * kSharedFfn, &lw.shared_gu);
                add_group(lw.ffn_down_shexp, kSharedFfn, kHidden, &lw.shared_down);
                size_t pcur = 0;
                std::vector<size_t> poff(groups.size());
                for (size_t gi = 0; gi < groups.size(); ++gi)
                {
                    pcur = (pcur + 255u) & ~static_cast<size_t>(255u);
                    poff[gi] = pcur;
                    const size_t blocks = static_cast<size_t>(groups[gi].K / 32);
                    pcur += static_cast<size_t>(groups[gi].N) * groups[gi].K +
                            static_cast<size_t>(groups[gi].N) * blocks * 2u;
                }
                pcur = (pcur + 255u) & ~static_cast<size_t>(255u);
                auto pbuf = std::make_unique<DeviceBuffer>(dev, pcur);
                uint8_t *pbase = static_cast<uint8_t *>(pbuf->data());
                for (size_t gi = 0; gi < groups.size(); ++gi)
                {
                    const PGroup &g = groups[gi];
                    const size_t blocks = static_cast<size_t>(g.K / 32);
                    int8_t *qptr = reinterpret_cast<int8_t *>(pbase + poff[gi]);
                    uint16_t *dptr =
                        reinterpret_cast<uint16_t *>(qptr + static_cast<size_t>(g.N) * g.K);
                    g.dst->q = qptr;
                    g.dst->d = dptr;
                    g.dst->K = g.K;
                    g.dst->N = g.N;
                    kernels::repack_q8_0(g.raw, qptr, dptr, g.K, g.N, dev, nullptr);
                    (void)blocks;
                }
                layer_packed_slabs.push_back(std::move(pbuf));

                layer_slabs.push_back(std::move(slab.buffer));
                states[l] = std::make_unique<LayerState>(dev, full, opt.context);
                if (opt.verbose && ((l + 1) % 10 == 0 || l == 0))
                    std::cerr << "Qwen4: loaded layer " << (l + 1) << "/40 on gpu " << dev
                              << "\n";
            }

            // Final hyper-connection + LM head on the last layer's GPU.
            {
                const int dev = layer_device[kLayers - 1];
                const gguf::Tensor *tw = idx.tensor("output.weight");
                if (!tw)
                    fail("missing output.weight");
                if (tw->type != 14 && tw->type != 8)
                    fail("output.weight has GGUF type " + std::to_string(tw->type) +
                         ", expected Q6_K or Q8_0");
                output_quant = static_cast<int>(tw->type);
                std::vector<std::string> names = {"output_hc_down.weight", "output_hc_up.weight",
                                                  "output_hc_norm.weight"};
                if (tw->type == 14)
                    names.push_back("output.weight");
                SlabLoad slab = load_slab(idx, model_file.data(), dev, names);
                auto get = [&](const std::string &n) -> uint8_t *
                {
                    return static_cast<uint8_t *>(slab.buffer->data()) + slab.offsets.at(n);
                };
                out_hc_down = reinterpret_cast<const float *>(get("output_hc_down.weight"));
                out_hc_up = reinterpret_cast<const float *>(get("output_hc_up.weight"));
                out_hc_norm = reinterpret_cast<const float *>(get("output_hc_norm.weight"));
                require_type(idx.tensor("output_hc_down.weight"), 8, "Q8_0");
                require_type(idx.tensor("output_hc_up.weight"), 8, "Q8_0");
                require_type(idx.tensor("output_hc_norm.weight"), 0, "F32");
                if (tw->type == 14)
                {
                    require_type(tw, 14, "Q6_K");
                    out_weight = get("output.weight");
                }
                else
                {
                    if (tw->dims.size() != 2 || tw->dims[0] != kHidden ||
                        tw->dims[1] != kVocab)
                        fail("unexpected output.weight shape");
                    Device(dev).set_current();
                    auto raw = std::make_unique<DeviceBuffer>(dev, tw->num_bytes + 256u);
                    QWEN4_MODEL_CHECK(
                        cudaMemcpy(raw->data(), model_file.data() + idx.payload_offset + tw->offset,
                                   static_cast<size_t>(tw->num_bytes), cudaMemcpyHostToDevice),
                        "load head q8 raw", dev);
                    const size_t qbytes = static_cast<size_t>(kVocab) * kHidden;
                    const size_t dbytes = static_cast<size_t>(kVocab) * (kHidden / 32) * 2u;
                    const size_t off_d = (qbytes + 255u) & ~static_cast<size_t>(255u);
                    auto packed = std::make_unique<DeviceBuffer>(dev, off_d + dbytes + 256u);
                    uint8_t *base = static_cast<uint8_t *>(packed->data());
                    int8_t *q = reinterpret_cast<int8_t *>(base);
                    uint16_t *d = reinterpret_cast<uint16_t *>(base + off_d);
                    kernels::repack_q8_0(raw->data(), q, d, kHidden, kVocab, dev, nullptr);
                    QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "head q8 build sync", dev);
                    out_weight_q8.q = q;
                    out_weight_q8.d = d;
                    out_weight_q8.q4 = nullptr;
                    out_weight_q8.K = kHidden;
                    out_weight_q8.N = kVocab;
                    out_weight_slab = std::move(packed);
                }
                head_slab = std::move(slab.buffer);

                const size_t bytes_down = static_cast<size_t>(256) * 8192 +
                                          static_cast<size_t>(256) * (8192 / 32) * 2;
                const size_t bytes_up = static_cast<size_t>(8192) * 256 +
                                        static_cast<size_t>(8192) * (256 / 32) * 2;
                const size_t off_up = (bytes_down + 255u) & ~static_cast<size_t>(255u);
                const size_t total = (off_up + bytes_up + 255u) & ~static_cast<size_t>(255u);
                head_packed_slab = std::make_unique<DeviceBuffer>(dev, total);
                uint8_t *hb = static_cast<uint8_t *>(head_packed_slab->data());
                out_hc_down_p.q = reinterpret_cast<int8_t *>(hb);
                out_hc_down_p.d =
                    reinterpret_cast<uint16_t *>(out_hc_down_p.q + static_cast<size_t>(256) * 8192);
                out_hc_down_p.K = 8192;
                out_hc_down_p.N = 256;
                out_hc_up_p.q = reinterpret_cast<int8_t *>(hb + off_up);
                out_hc_up_p.d = reinterpret_cast<uint16_t *>(
                    out_hc_up_p.q + static_cast<size_t>(8192) * 256);
                out_hc_up_p.K = 256;
                out_hc_up_p.N = 8192;
                kernels::repack_q8_0(out_hc_down, out_hc_down_p.q, out_hc_down_p.d, 8192, 256,
                                     dev, nullptr);
                kernels::repack_q8_0(out_hc_up, out_hc_up_p.q, out_hc_up_p.d, 256, 8192, dev,
                                     nullptr);
            }

            load_ple_table();

            for (int l = 0; l < kLayers; ++l)
            {
                Device(layers[l].device).set_current();
                QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "repack sync", layers[l].device);
            }
            if (opt.verbose)
            {
                const double sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cerr << "Qwen4: model loaded in " << sec << " s (trunk split "
                          << split_layer << "/" << (kLayers - split_layer) << ")\n";
            }
            // model_file mapping is closed here; embed_table and PLE mapping remain.
        }

        void build_ple_q8(LayerWeights &lw, const uint8_t *key_raw, const uint8_t *val_raw,
                          int dev)
        {
            struct Mat
            {
                const uint8_t *raw;
                int K;
                int N;
                Q8Packed *dst;
            };
            Mat mats[2] = {
                {key_raw, kPleDim, kHcDim, &lw.ple_key_q},
                {val_raw, kPleDim, kHidden, &lw.ple_value_q},
            };
            size_t off_q[2]{}, off_d[2]{};
            size_t total = 0;
            for (int i = 0; i < 2; ++i)
            {
                total = (total + 255u) & ~static_cast<size_t>(255u);
                off_q[i] = total;
                total += static_cast<size_t>(mats[i].N) * mats[i].K;
                off_d[i] = total;
                total += static_cast<size_t>(mats[i].N) * (mats[i].K / 32) * 2u;
            }
            auto slab = std::make_unique<DeviceBuffer>(dev, total + 256u);
            uint8_t *base = static_cast<uint8_t *>(slab->data());
            Device(dev).set_current();
            for (int i = 0; i < 2; ++i)
            {
                const int K = mats[i].K;
                const int N = mats[i].N;
                int8_t *q = reinterpret_cast<int8_t *>(base + off_q[i]);
                uint16_t *d = reinterpret_cast<uint16_t *>(base + off_d[i]);
                kernels::repack_q8_0(mats[i].raw, q, d, K, N, dev, nullptr);
                mats[i].dst->q = q;
                mats[i].dst->d = d;
                mats[i].dst->K = K;
                mats[i].dst->N = N;
                mats[i].dst->tc = nullptr;
                mats[i].dst->q4 = nullptr;
            }
            QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "PLE Q8 build sync", dev);
            ple_q8_slabs.push_back(std::move(slab));
        }

        void build_ple_q4(LayerWeights &lw, int dev)
        {
            if (lw.ple_key == nullptr || lw.ple_value == nullptr)
                return;
            struct Mat
            {
                const uint16_t *src;
                int K;
                int N;
                Q8Packed *dst;
            };
            Mat mats[2] = {
                {lw.ple_key, kPleDim, kHcDim, &lw.ple_key_q},
                {lw.ple_value, kPleDim, kHidden, &lw.ple_value_q},
            };
            size_t q8_total = 0, tc_total = 0, q4_total = 0;
            size_t q_off[2]{}, d_off[2]{}, tc_off[2]{}, q4_off[2]{};
            for (int i = 0; i < 2; ++i)
            {
                const int K = mats[i].K;
                const int N = mats[i].N;
                q8_total = (q8_total + 255u) & ~static_cast<size_t>(255u);
                q_off[i] = q8_total;
                q8_total += static_cast<size_t>(N) * K;
                q8_total = (q8_total + 255u) & ~static_cast<size_t>(255u);
                d_off[i] = q8_total;
                q8_total += static_cast<size_t>(N) * (K / 32) * 2u;
                const int rt_count = (N + 15) / 16;
                tc_total = (tc_total + 255u) & ~static_cast<size_t>(255u);
                tc_off[i] = tc_total;
                tc_total += static_cast<size_t>(rt_count) * (K / 32) * 544u;
                q4_total = (q4_total + 255u) & ~static_cast<size_t>(255u);
                q4_off[i] = q4_total;
                q4_total += static_cast<size_t>(N) * (K / 256) * 144u;
            }
            auto q8slab = std::make_unique<DeviceBuffer>(dev, q8_total + 256u);
            auto tcslab = std::make_unique<DeviceBuffer>(dev, tc_total + 256u);
            auto q4slab = std::make_unique<DeviceBuffer>(dev, q4_total + 256u);
            uint8_t *q8base = static_cast<uint8_t *>(q8slab->data());
            uint8_t *tcbase = static_cast<uint8_t *>(tcslab->data());
            uint8_t *q4base = static_cast<uint8_t *>(q4slab->data());
            Device(dev).set_current();
            for (int i = 0; i < 2; ++i)
            {
                const int K = mats[i].K;
                const int N = mats[i].N;
                int8_t *q8 = reinterpret_cast<int8_t *>(q8base + q_off[i]);
                uint16_t *d8 = reinterpret_cast<uint16_t *>(q8base + d_off[i]);
                uint8_t *tc = tcbase + tc_off[i];
                uint8_t *q4 = q4base + q4_off[i];
                kernels::quantize_bf16_q8_0_packed(mats[i].src, q8, d8, K, N, dev, nullptr);
                kernels::repack_q8_0_tc_layout(q8, d8, tc, K, N, dev, nullptr);
                kernels::quantize_q8_to_q4k(q8, d8, q4, K, N, dev, nullptr);
                mats[i].dst->q = q8;
                mats[i].dst->d = d8;
                mats[i].dst->tc = tc;
                mats[i].dst->q4 = q4;
                mats[i].dst->K = K;
                mats[i].dst->N = N;
            }
            QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "PLE quant sync", dev);
            ple_q8_slabs.push_back(std::move(q8slab));
            ple_tc_slabs.push_back(std::move(tcslab));
            ple_q4_slabs.push_back(std::move(q4slab));
        }

        void build_indexer_q8(LayerWeights &lw, int dev)
        {
            if (lw.indexer_q_proj == nullptr || lw.indexer_k_proj == nullptr)
                return;
            struct Mat
            {
                const uint16_t *src;
                int K;
                int N;
                Q8Packed *dst;
            };
            Mat mats[2] = {
                {lw.indexer_q_proj, kHidden, kIndexerHeads * kIndexerDim, &lw.indexer_q_p},
                {lw.indexer_k_proj, kHidden, kIndexerDim, &lw.indexer_k_p},
            };
            size_t total = 0;
            size_t q_off[2]{}, d_off[2]{}, tc_off[2]{};
            for (int i = 0; i < 2; ++i)
            {
                const int K = mats[i].K;
                const int N = mats[i].N;
                total = (total + 255u) & ~static_cast<size_t>(255u);
                q_off[i] = total;
                total += static_cast<size_t>(N) * K;
                total = (total + 255u) & ~static_cast<size_t>(255u);
                d_off[i] = total;
                total += static_cast<size_t>(N) * (K / 32) * 2u;
                const int rt_count = (N + 15) / 16;
                total = (total + 255u) & ~static_cast<size_t>(255u);
                tc_off[i] = total;
                total += static_cast<size_t>(rt_count) * (K / 32) * 544u;
            }
            auto slab = std::make_unique<DeviceBuffer>(dev, total + 256u);
            uint8_t *base = static_cast<uint8_t *>(slab->data());
            Device(dev).set_current();
            for (int i = 0; i < 2; ++i)
            {
                const int K = mats[i].K;
                const int N = mats[i].N;
                int8_t *q8 = reinterpret_cast<int8_t *>(base + q_off[i]);
                uint16_t *d8 = reinterpret_cast<uint16_t *>(base + d_off[i]);
                uint8_t *tc = base + tc_off[i];
                kernels::quantize_bf16_q8_0_packed(mats[i].src, q8, d8, K, N, dev, nullptr);
                kernels::repack_q8_0_tc_layout(q8, d8, tc, K, N, dev, nullptr);
                mats[i].dst->q = q8;
                mats[i].dst->d = d8;
                mats[i].dst->tc = tc;
                mats[i].dst->q4 = nullptr;
                mats[i].dst->K = K;
                mats[i].dst->N = N;
            }
            QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "indexer Q8 sync", dev);
            tp_aux_slabs.push_back(std::move(slab));
        }

        void load_tp()
        {
            auto t0 = std::chrono::steady_clock::now();
            const int devs[2] = {opt.device0, opt.device1};
            MappedFile model_file(opt.model_path);
            const gguf::ModelIndex idx =
                gguf::load_gguf_index(model_file.data(), model_file.size(), opt.model_path);
            const std::string arch(idx.text("general.architecture").value_or(std::string_view{}));
            if (arch != "qwen4exp")
                fail("unsupported architecture '" + arch + "' (expected qwen4exp)");
            const uint64_t tp_block_count = need_u64(idx, "qwen4exp.block_count");
            int tp_n_mtp = 0;
            if (const gguf::Value *nv = idx.attribute("qwen4exp.nextn_predict_layers"))
                if (nv->numeric())
                    tp_n_mtp = static_cast<int>(nv->as_i64());
            const bool tp_direct_unsloth =
                idx.tensor("blk.0.attn_qkv_gate.weight") != nullptr;
            if (!(tp_block_count == kLayers ||
                  (tp_n_mtp > 0 && tp_block_count == static_cast<uint64_t>(kLayers + tp_n_mtp))) ||
                need_u64(idx, "qwen4exp.embedding_length") != kHidden ||
                need_u64(idx, "qwen4exp.expert_count") != kExperts ||
                need_u64(idx, "qwen4exp.expert_used_count") != kTopK ||
                need_u64(idx, "qwen4exp.hyper_connection.count") != kHc)
                fail("unexpected model geometry");
            eps = need_f32(idx, "qwen4exp.attention.layer_norm_rms_epsilon");
            load_ple_metadata(idx);
            const auto rec = need_list_i64(idx, "qwen4exp.attention.recurrent_layers");
            if (static_cast<int>(rec.size()) < kLayers)
                fail("recurrent_layers length mismatch");
            load_embed_table(idx, model_file, false);

            tp_layers.resize(kLayers);
            tp_states.resize(static_cast<size_t>(kLayers) * 2);
            tp_raw_slabs.reserve(static_cast<size_t>(kLayers) * 2);
            tp_pack_slabs.reserve(static_cast<size_t>(kLayers) * 2);
            tp_router_slabs.reserve(static_cast<size_t>(kLayers) * 2);
            tp_tc_slabs.reserve(static_cast<size_t>(kLayers) * 2);
            tp_q4_slabs.reserve(static_cast<size_t>(kLayers) * 2);

            for (int l = 0; l < kLayers; ++l)
            {
                const bool full = rec[l] == 0;
                const std::string p = "blk." + std::to_string(l) + ".";
                struct ResolvedTensor
                {
                    const gguf::Tensor *t = nullptr;
                    int row_start = 0;
                    int rows = 0;
                };
                auto resolve_tensor = [&](const std::string &n) -> ResolvedTensor
                {
                    const TensorSlice rs = resolve_layer_slice(idx, n, tp_direct_unsloth);
                    return {rs.t, rs.row_start, rs.rows};
                };
                std::vector<std::string> names;
                for (const auto &suffix : layer_tensor_suffixes(l, full))
                    names.push_back(p + suffix);

                std::vector<std::string> q8_names, full_raw_names, exp_names;
                for (const auto &n : names)
                {
                    const ResolvedTensor vt = resolve_tensor(n);
                    if (!vt.t)
                        fail("missing tensor '" + n + "'");
                    if (vt.t->type == 8)
                        q8_names.push_back(n);
                    else if (n.find("_exps.weight") != std::string::npos)
                        exp_names.push_back(n);
                    else
                        full_raw_names.push_back(n);
                }
                SlabLoad qraw;
                {
                    struct Q8Plan
                    {
                        std::string name;
                        const gguf::Tensor *t;
                        int row_start;
                        int rows;
                        size_t off;
                        size_t bytes;
                        size_t row_bytes;
                    };
                    std::vector<Q8Plan> plan;
                    size_t cur = 0;
                    for (const auto &n : q8_names)
                    {
                        const ResolvedTensor vt = resolve_tensor(n);
                        const size_t full_rows = static_cast<size_t>(vt.t->dims[1]);
                        const size_t row_bytes = static_cast<size_t>(vt.t->num_bytes) / full_rows;
                        cur = (cur + 255u) & ~static_cast<size_t>(255u);
                        const size_t bytes = row_bytes * static_cast<size_t>(vt.rows);
                        qraw.offsets[n] = cur;
                        qraw.bytes[n] = bytes;
                        plan.push_back(Q8Plan{n, vt.t, vt.row_start, vt.rows, cur, bytes,
                                              row_bytes});
                        cur += bytes;
                    }
                    cur = (cur + 255u) & ~static_cast<size_t>(255u);
                    qraw.buffer = std::make_unique<DeviceBuffer>(devs[0], cur);
                    Device(devs[0]).set_current();
                    for (const auto &pl : plan)
                    {
                        const uint8_t *host =
                            model_file.data() + idx.payload_offset + pl.t->offset +
                            static_cast<size_t>(pl.row_start) * pl.row_bytes;
                        void *dst =
                            static_cast<uint8_t *>(qraw.buffer->data()) + pl.off;
                        QWEN4_MODEL_CHECK(cudaMemcpy(dst, host, pl.bytes,
                                                     cudaMemcpyHostToDevice),
                                          "load_tp q8 slice", devs[0]);
                    }
                }

                for (int rank = 0; rank < 2; ++rank)
                {
                    const int dev = devs[rank];
                    LayerWeights &lw = tp_layers[l][rank];
                    lw.device = dev;
                    lw.is_full_attention = full;
                    lw.moe_split_rank = rank;

                    // permanent slab: non-Q8 tensors full, experts half
                    struct PermItem
                    {
                        const uint8_t *host;
                        size_t bytes;
                    };
                    std::unordered_map<std::string, size_t> poff;
                    std::vector<PermItem> pitem;
                    size_t cur = 0;
                    for (const auto &n : full_raw_names)
                    {
                        const gguf::Tensor *t = idx.tensor(n);
                        cur = (cur + 255u) & ~static_cast<size_t>(255u);
                        poff[n] = cur;
                        const uint8_t *host =
                            model_file.data() + idx.payload_offset + t->offset;
                        pitem.push_back(PermItem{host, static_cast<size_t>(t->num_bytes)});
                        cur += static_cast<size_t>(t->num_bytes);
                    }
                    for (const auto &n : exp_names)
                    {
                        const gguf::Tensor *t = idx.tensor(n);
                        cur = (cur + 255u) & ~static_cast<size_t>(255u);
                        poff[n] = cur;
                        cur += static_cast<size_t>(t->num_bytes) / 2u;
                    }
                    cur = (cur + 255u) & ~static_cast<size_t>(255u);
                    auto rawbuf = std::make_unique<DeviceBuffer>(dev, cur);
                    Device(dev).set_current();
                    {
                        size_t ci = 0;
                        for (const auto &n : full_raw_names)
                        {
                            const PermItem &pi = pitem[ci++];
                            void *dst = static_cast<uint8_t *>(rawbuf->data()) + poff[n];
                            const gguf::Tensor *t = idx.tensor(n);
                            copy_tensor_to_device(t, n, pi.host, pi.bytes, dst, dev,
                                                  "load_tp raw");
                        }
                        for (const auto &n : exp_names)
                        {
                            const gguf::Tensor *t = idx.tensor(n);
                            uint8_t *dst = static_cast<uint8_t *>(rawbuf->data()) + poff[n];
                            const uint8_t *host =
                                model_file.data() + idx.payload_offset + t->offset;
                            if (n.find("ffn_down_exps.weight") != std::string::npos)
                            {
                                const size_t block_bytes = t->type == 13 ? 176u : 210u;
                                const size_t full_row = 2u * block_bytes;
                                const size_t total_rows =
                                    static_cast<size_t>(kExperts) * static_cast<size_t>(kHidden);
                                constexpr size_t kChunkRows = 32768u;
                                for (size_t r = 0; r < total_rows; r += kChunkRows)
                                {
                                    const size_t h =
                                        std::min(kChunkRows, total_rows - r);
                                    const uint8_t *src =
                                        host + static_cast<size_t>(rank) * block_bytes +
                                        r * full_row;
                                    QWEN4_MODEL_CHECK(
                                        cudaMemcpy2D(dst + r * block_bytes, block_bytes, src,
                                                     full_row, block_bytes, h,
                                                     cudaMemcpyHostToDevice),
                                        "load_tp expert down", dev);
                                }
                            }
                            else
                            {
                                const size_t block_bytes = t->type == 12 ? 144u : 176u;
                                const size_t row_bytes =
                                    static_cast<size_t>(kHidden / 256) * block_bytes;
                                const size_t half_bytes =
                                    static_cast<size_t>(kExpertFfn / 2) * row_bytes;
                                const size_t expert_bytes =
                                    static_cast<size_t>(kExpertFfn) * row_bytes;
                                const uint8_t *src =
                                    host + static_cast<size_t>(rank) * half_bytes;
                                QWEN4_MODEL_CHECK(
                                    cudaMemcpy2D(dst, half_bytes, src, expert_bytes,
                                                 half_bytes, static_cast<size_t>(kExperts),
                                                 cudaMemcpyHostToDevice),
                                    "load_tp expert gate/up", dev);
                            }
                        }
                    }
                    auto rget = [&](const std::string &n) -> uint8_t *
                    {
                        return static_cast<uint8_t *>(rawbuf->data()) + poff.at(n);
                    };
                    lw.hc_attn_norm = reinterpret_cast<const float *>(rget(p + "hc_attn_norm.weight"));
                    lw.hc_ffn_norm = reinterpret_cast<const float *>(rget(p + "hc_ffn_norm.weight"));
                    if (!full)
                    {
                        lw.ssm_conv1d = reinterpret_cast<const float *>(rget(p + "ssm_conv1d.weight"));
                        lw.ssm_a = reinterpret_cast<const float *>(rget(p + "ssm_a"));
                        lw.ssm_dt = reinterpret_cast<const float *>(rget(p + "ssm_dt.bias"));
                        lw.ssm_norm = reinterpret_cast<const float *>(rget(p + "ssm_norm.weight"));
                    }
                    else
                    {
                        lw.attn_q_norm =
                            reinterpret_cast<const float *>(rget(p + "attn_q_norm.weight"));
                        lw.attn_k_norm =
                            reinterpret_cast<const float *>(rget(p + "attn_k_norm.weight"));
                        lw.indexer_q_proj =
                            reinterpret_cast<const uint16_t *>(rget(p + "indexer.q_proj.weight"));
                        lw.indexer_k_proj =
                            reinterpret_cast<const uint16_t *>(rget(p + "indexer.k_proj.weight"));
                        lw.indexer_q_norm =
                            reinterpret_cast<const float *>(rget(p + "indexer.q_norm.weight"));
                        lw.indexer_k_norm =
                            reinterpret_cast<const float *>(rget(p + "indexer.k_norm.weight"));
                        build_indexer_q8(lw, dev);
                    }
                    lw.ffn_gate_inp =
                        reinterpret_cast<const float *>(rget(p + "ffn_gate_inp.weight"));
                    lw.ffn_gate_inp_shexp =
                        reinterpret_cast<const float *>(rget(p + "ffn_gate_inp_shexp.weight"));
                    lw.ffn_gate_exps = rget(p + "ffn_gate_exps.weight");
                    lw.ffn_up_exps = rget(p + "ffn_up_exps.weight");
                    lw.ffn_down_exps = rget(p + "ffn_down_exps.weight");
                    const uint32_t gq = idx.tensor(p + "ffn_gate_exps.weight")->type;
                    const uint32_t dq = idx.tensor(p + "ffn_down_exps.weight")->type;
                    if (gq != 12 && gq != 13)
                        fail("unexpected expert gate/up type");
                    if (dq != 13 && dq != 14)
                        fail("unexpected expert down type");
                    lw.gate_up_quant = static_cast<int>(gq);
                    lw.down_quant = static_cast<int>(dq);
                    if (l == kPleLayer)
                    {
                        const gguf::Tensor *tple_key = idx.tensor(p + "ple_key.weight");
                        const gguf::Tensor *tple_value = idx.tensor(p + "ple_value.weight");
                        const gguf::Tensor *tple_conv = idx.tensor(p + "ple_conv1d.weight");
                        const bool ple_q8 = tple_key && tple_value &&
                                            tple_key->type == 8 && tple_value->type == 8;
                        if (!tple_conv || (tple_conv->type != 1 && tple_conv->type != 30))
                            fail("ple_conv1d.weight has unsupported GGUF type");
                        lw.ple_conv1d =
                            reinterpret_cast<const uint16_t *>(rget(p + "ple_conv1d.weight"));
                        lw.ple_norm_key =
                            reinterpret_cast<const float *>(rget(p + "ple_norm_key.weight"));
                        lw.ple_norm_query =
                            reinterpret_cast<const float *>(rget(p + "ple_norm_query.weight"));
                        lw.ple_norm_conv =
                            reinterpret_cast<const float *>(rget(p + "ple_norm_conv.weight"));
                        if (!ple_q8)
                        {
                            lw.ple_key =
                                reinterpret_cast<const uint16_t *>(rget(p + "ple_key.weight"));
                            lw.ple_value =
                                reinterpret_cast<const uint16_t *>(rget(p + "ple_value.weight"));
                            build_ple_q4(lw, dev);
                        }
                    }
                    tp_raw_slabs.push_back(std::move(rawbuf));

                    // packed Q8_0 shards
                    struct Seg
                    {
                        std::string name;
                        int row_start;
                        int rows;
                        int Kout;
                        int src_block_start;
                        int dst_row;
                        int src2 = -1;
                        int bsplit = 0;
                    };
                    struct Group
                    {
                        int K;
                        int N;
                        Q8Packed *dst;
                        size_t off;
                        std::vector<Seg> segs;
                    };
                    std::vector<Group> groups;
                    auto add_group = [&](Q8Packed *dst, int K, int N,
                                         std::vector<Seg> segs)
                    { groups.push_back(Group{K, N, dst, 0, std::move(segs)}); };
                    const std::string pfx = p;
                    add_group(&lw.hc_attn_down_ni, kHcDim, kHcRank + kHc,
                              {{pfx + "hc_attn_down.weight", 0, 256, kHcDim, 0, 0},
                               {pfx + "hc_attn_inject.weight", 0, 4, kHcDim, 0, 256}});
                    add_group(&lw.hc_attn_up_p, kHcRank, kHcDim,
                              {{pfx + "hc_attn_up.weight", 0, kHcDim, kHcRank, 0, 0}});
                    add_group(&lw.hc_ffn_down_ni, kHcDim, kHcRank + kHc,
                              {{pfx + "hc_ffn_down.weight", 0, 256, kHcDim, 0, 0},
                               {pfx + "hc_ffn_inject.weight", 0, 4, kHcDim, 0, 256}});
                    add_group(&lw.hc_ffn_up_p, kHcRank, kHcDim,
                              {{pfx + "hc_ffn_up.weight", 0, kHcDim, kHcRank, 0, 0}});
                    if (!full)
                    {
                        add_group(&lw.gdn_qkv_tp, kHidden, 6208,
                                  {{pfx + "attn_qkv.weight", rank * 1024, 1024, kHidden, 0, 0},
                                   {pfx + "attn_qkv.weight", 2048 + rank * 1024, 1024, kHidden,
                                    0, 1024},
                                   {pfx + "attn_qkv.weight", 4096 + rank * 1024, 1024, kHidden,
                                    0, 2048},
                                   {pfx + "attn_qkv.weight", 4096 + (rank + 2) * 1024, 1024,
                                    kHidden, 0, 3072},
                                   {pfx + "attn_gate.weight", rank * 1024, 1024, kHidden, 0,
                                    4096},
                                   {pfx + "attn_gate.weight", (rank + 2) * 1024, 1024, kHidden,
                                    0, 5120},
                                   {pfx + "ssm_beta.weight", 0, 32, kHidden, 0, 6144},
                                   {pfx + "ssm_alpha.weight", 0, 32, kHidden, 0, 6176}});
                        add_group(&lw.gdn_out, 2048, kHidden,
                                  {{pfx + "ssm_out.weight", 0, kHidden, 2048, rank * 32, 0,
                                    rank * 32 + 64, 32}});
                    }
                    else
                    {
                        add_group(&lw.qsa_qkv, kHidden, 4608,
                                  {{pfx + "attn_q.weight", rank * 4096, 4096, kHidden, 0, 0},
                                   {pfx + "attn_k.weight", rank * 256, 256, kHidden, 0, 4096},
                                   {pfx + "attn_v.weight", rank * 256, 256, kHidden, 0, 4352}});
                        add_group(&lw.qsa_out, 2048, kHidden,
                                  {{pfx + "attn_output.weight", 0, kHidden, 2048, rank * 64, 0}});
                    }
                    add_group(&lw.shared_gu, kHidden, 1024,
                              {{pfx + "ffn_gate_shexp.weight", 0, 512, kHidden, 0, 0},
                               {pfx + "ffn_up_shexp.weight", 0, 512, kHidden, 0, 512}});
                    add_group(&lw.shared_down, kSharedFfn, kHidden,
                              {{pfx + "ffn_down_shexp.weight", 0, kHidden, kSharedFfn, 0, 0}});
                    if (l == kPleLayer && idx.tensor(p + "ple_key.weight") &&
                        idx.tensor(p + "ple_value.weight") &&
                        idx.tensor(p + "ple_key.weight")->type == 8 &&
                        idx.tensor(p + "ple_value.weight")->type == 8)
                    {
                        add_group(&lw.ple_key_q, kPleDim, kHcDim,
                                  {{pfx + "ple_key.weight", 0, kHcDim, kPleDim, 0, 0}});
                        add_group(&lw.ple_value_q, kPleDim, kHidden,
                                  {{pfx + "ple_value.weight", 0, kHidden, kPleDim, 0, 0}});
                    }
                    size_t pcur = 0;
                    for (auto &g : groups)
                    {
                        pcur = (pcur + 255u) & ~static_cast<size_t>(255u);
                        g.off = pcur;
                        pcur += static_cast<size_t>(g.N) * g.K +
                                static_cast<size_t>(g.N) * (g.K / 32) * 2u;
                    }
                    pcur = (pcur + 255u) & ~static_cast<size_t>(255u);
                    auto packbuf = std::make_unique<DeviceBuffer>(dev, pcur);
                    uint8_t *pbase = static_cast<uint8_t *>(packbuf->data());
                    for (auto &g : groups)
                    {
                        g.dst->q = reinterpret_cast<int8_t *>(pbase + g.off);
                        g.dst->d = reinterpret_cast<uint16_t *>(
                            g.dst->q + static_cast<size_t>(g.N) * g.K);
                        g.dst->K = g.K;
                        g.dst->N = g.N;
                    }
                    {
                        size_t tcur = 0;
                        std::vector<size_t> toff(groups.size());
                        for (size_t gi = 0; gi < groups.size(); ++gi)
                        {
                            auto &g = groups[gi];
                            tcur = (tcur + 255u) & ~static_cast<size_t>(255u);
                            const int rt_count = (g.N + 15) / 16;
                            const size_t bytes = static_cast<size_t>(rt_count) *
                                                 static_cast<size_t>(g.K / 32) * 544u;
                            toff[gi] = tcur;
                            tcur += bytes;
                        }
                        auto tcslab = std::make_unique<DeviceBuffer>(dev, tcur + 256u);
                        uint8_t *tcbase = static_cast<uint8_t *>(tcslab->data());
                        for (size_t gi = 0; gi < groups.size(); ++gi)
                            groups[gi].dst->tc = tcbase + toff[gi];
                        tp_tc_slabs.push_back(std::move(tcslab));
                    }
                    for (auto &g : groups)
                    {
                        for (const auto &seg : g.segs)
                        {
                            const ResolvedTensor vt = resolve_tensor(seg.name);
                            const gguf::Tensor *t = vt.t;
                            const int Ksrc = static_cast<int>(t->dims[0]);
                            const uint8_t *raw0 =
                                static_cast<uint8_t *>(qraw.buffer->data()) +
                                qraw.offsets.at(seg.name);
                            const uint8_t *raw = raw0 +
                                static_cast<size_t>(seg.row_start) * (Ksrc / 32) * 34u;
                            if (seg.src2 >= 0)
                                kernels::repack_q8_0_slice2(raw, g.dst->q, g.dst->d, seg.rows,
                                                            seg.Kout, Ksrc, seg.src_block_start,
                                                            seg.src2, seg.bsplit, seg.dst_row,
                                                            devs[0], nullptr);
                            else
                                kernels::repack_q8_0_slice(raw, g.dst->q, g.dst->d, seg.rows,
                                                           seg.Kout, Ksrc, seg.src_block_start,
                                                           seg.dst_row, devs[0], nullptr);
                        }
                    }
                    for (auto &g : groups)
                    {
                        kernels::repack_q8_0_tc_layout(g.dst->q, g.dst->d, g.dst->tc, g.K, g.N,
                                                       devs[0], nullptr);
                    }
                    tp_pack_slabs.push_back(std::move(packbuf));
                    {
                        size_t qcur = 0;
                        std::vector<size_t> qoff(groups.size());
                        for (size_t gi = 0; gi < groups.size(); ++gi)
                        {
                            auto &g = groups[gi];
                            qcur = (qcur + 255u) & ~static_cast<size_t>(255u);
                            qoff[gi] = qcur;
                            qcur += static_cast<size_t>(g.N) *
                                    static_cast<size_t>(g.K / 256) * 144u;
                        }
                        auto q4slab = std::make_unique<DeviceBuffer>(dev, qcur + 256u);
                        uint8_t *q4base = static_cast<uint8_t *>(q4slab->data());
                        Device(devs[0]).set_current();
                        QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "q4 pre sync", devs[0]);
                        Device(dev).set_current();
                        QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "q4 pre sync rank",
                                          dev);
                        const bool ple_q8_layer =
                            l == kPleLayer && idx.tensor(p + "ple_key.weight") &&
                            idx.tensor(p + "ple_value.weight") &&
                            idx.tensor(p + "ple_key.weight")->type == 8 &&
                            idx.tensor(p + "ple_value.weight")->type == 8;
                        for (size_t gi = 0; gi < groups.size(); ++gi)
                        {
                            auto &g = groups[gi];
                            if (ple_q8_layer &&
                                (g.dst == &lw.ple_key_q || g.dst == &lw.ple_value_q))
                            {
                                g.dst->q4 = nullptr;
                                continue;
                            }
                            uint8_t *dst = q4base + qoff[gi];
                            kernels::quantize_q8_to_q4k(g.dst->q, g.dst->d, dst, g.K, g.N, dev,
                                                        nullptr);
                            g.dst->q4 = dst;
                        }
                        Device(dev).set_current();
                        QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "q4 quant sync", dev);
                        tp_q4_slabs.push_back(std::move(q4slab));
                    }
                    {
                        const int RK = kHidden;
                        const int RN = kExperts + 1;
                        const size_t rq = static_cast<size_t>(RN) * RK;
                        const size_t rd = static_cast<size_t>(RN) * (RK / 32) * 2u;
                        auto rb = std::make_unique<DeviceBuffer>(dev, rq + rd + 256u);
                        uint8_t *rbase = static_cast<uint8_t *>(rb->data());
                        Q8Packed &rp = lw.router_q8;
                        rp.q = reinterpret_cast<int8_t *>(rbase);
                        rp.d = reinterpret_cast<uint16_t *>(rp.q + rq);
                        rp.K = RK;
                        rp.N = RN;
                        Device(dev).set_current();
                        kernels::quantize_f32_q8_0_packed(lw.ffn_gate_inp, rp.q, rp.d, RK, RN, dev,
                                                          nullptr);
                        const int rt_count = (RN + 15) / 16;
                        const size_t tcb = static_cast<size_t>(rt_count) * (RK / 32) * 544u;
                        auto tcbuf = std::make_unique<DeviceBuffer>(dev, tcb + 256u);
                        rp.tc = static_cast<uint8_t *>(tcbuf->data());
                        kernels::repack_q8_0_tc_layout(rp.q, rp.d, rp.tc, RK, RN, dev, nullptr);
                        tp_router_slabs.push_back(std::move(rb));
                        tp_tc_slabs.push_back(std::move(tcbuf));
                    }
                    tp_states[static_cast<size_t>(l) * 2 + rank] =
                        std::make_unique<LayerState>(dev, full, opt.context, 4096, 16, 1);
                }
                Device(devs[0]).set_current();
                QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "tp layer sync", devs[0]);
                Device(devs[1]).set_current();
                QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "tp layer sync", devs[1]);
                if (opt.verbose && ((l + 1) % 10 == 0 || l == 0))
                    std::cerr << "Qwen4 TP: loaded layer " << (l + 1) << "/40\n";
            }

            // Final head shards.
            {
                std::vector<std::string> hnames = {"output_hc_down.weight", "output_hc_up.weight"};
                SlabLoad hraw = load_slab(idx, model_file.data(), devs[0], hnames);
                auto hptr = [&](const std::string &n) -> const void *
                {
                    return static_cast<uint8_t *>(hraw.buffer->data()) + hraw.offsets.at(n);
                };
                for (int rank = 0; rank < 2; ++rank)
                {
                    const int dev = devs[rank];
                    const size_t bd = static_cast<size_t>(kHcRank) * kHcDim +
                                      static_cast<size_t>(kHcRank) * (kHcDim / 32) * 2;
                    const size_t bu = static_cast<size_t>(kHcDim) * kHcRank +
                                      static_cast<size_t>(kHcDim) * (kHcRank / 32) * 2;
                    const size_t off_u = (bd + 255u) & ~static_cast<size_t>(255u);
                    const size_t total = (off_u + bu + 255u) & ~static_cast<size_t>(255u);
                    auto pb = std::make_unique<DeviceBuffer>(dev, total);
                    uint8_t *base = static_cast<uint8_t *>(pb->data());
                    Q8Packed &dp = tp_out_hc_down_p[rank];
                    dp.q = reinterpret_cast<int8_t *>(base);
                    dp.d = reinterpret_cast<uint16_t *>(dp.q + static_cast<size_t>(kHcRank) * kHcDim);
                    dp.K = kHcDim;
                    dp.N = kHcRank;
                    Q8Packed &up = tp_out_hc_up_p[rank];
                    up.q = reinterpret_cast<int8_t *>(base + off_u);
                    up.d = reinterpret_cast<uint16_t *>(up.q + static_cast<size_t>(kHcDim) * kHcRank);
                    up.K = kHcRank;
                    up.N = kHcDim;
                    kernels::repack_q8_0_slice(hptr("output_hc_down.weight"), dp.q, dp.d, kHcRank,
                                               kHcDim, kHcDim, 0, 0, devs[0], nullptr);
                    kernels::repack_q8_0_slice(hptr("output_hc_up.weight"), up.q, up.d, kHcDim,
                                               kHcRank, kHcRank, 0, 0, devs[0], nullptr);
                    tp_head_pack_slabs[rank] = std::move(pb);

                    const gguf::Tensor *tn = idx.tensor("output_hc_norm.weight");
                    const gguf::Tensor *tw = idx.tensor("output.weight");
                    if (!tn || !tw)
                        fail("missing head tensors");
                    require_type(tn, 0, "F32");
                    if (tw->type != 14 && tw->type != 8)
                        fail("output.weight has GGUF type " + std::to_string(tw->type) +
                             ", expected Q6_K or Q8_0");
                    output_quant = static_cast<int>(tw->type);
                    const size_t norm_b = static_cast<size_t>(tn->num_bytes);
                    const int head_rows = kVocab / 2;
                    const int head_nb = kHidden / 256;
                    Device(dev).set_current();
                    if (tw->type == 14)
                    {
                        const size_t half_w = static_cast<size_t>(tw->num_bytes) / 2u;
                        const size_t padded_half =
                            static_cast<size_t>(head_rows) * static_cast<size_t>(head_nb) * 224u;
                        const size_t off_w = (norm_b + 255u) & ~static_cast<size_t>(255u);
                        const size_t total_h =
                            (off_w + padded_half + 255u) & ~static_cast<size_t>(255u);
                        auto hb = std::make_unique<DeviceBuffer>(dev, total_h);
                        uint8_t *hbase = static_cast<uint8_t *>(hb->data());
                        QWEN4_MODEL_CHECK(
                            cudaMemcpy(hbase,
                                       model_file.data() + idx.payload_offset + tn->offset,
                                       norm_b, cudaMemcpyHostToDevice),
                            "load_tp head norm", dev);
                        const uint8_t *whost = model_file.data() + idx.payload_offset + tw->offset +
                                               static_cast<size_t>(rank) * half_w;
                        {
                            std::vector<uint8_t> hpad(padded_half);
                            const size_t nblk = static_cast<size_t>(head_rows) *
                                                static_cast<size_t>(head_nb);
                            for (size_t b = 0; b < nblk; ++b)
                                std::memcpy(hpad.data() + b * 224u, whost + b * 210u, 210u);
                            QWEN4_MODEL_CHECK(cudaMemcpy(hbase + off_w, hpad.data(), padded_half,
                                                         cudaMemcpyHostToDevice),
                                              "load_tp head weight", dev);
                        }
                        tp_out_hc_norm[rank] = reinterpret_cast<const float *>(hbase);
                        tp_out_weight[rank] = hbase + off_w;
                        tp_head_raw_slabs[rank] = std::move(hb);
                        {
                            const size_t q6bytes = static_cast<size_t>(head_rows) *
                                                   static_cast<size_t>(head_nb) * 210u;
                            const size_t q4bytes = static_cast<size_t>(head_rows) *
                                                   static_cast<size_t>(head_nb) * 144u;
                            auto rawq6 = std::make_unique<DeviceBuffer>(dev, q6bytes + 256u);
                            auto q4slab = std::make_unique<DeviceBuffer>(dev, q4bytes + 256u);
                            Device(dev).set_current();
                            QWEN4_MODEL_CHECK(cudaMemcpy(rawq6->data(), whost, q6bytes,
                                                         cudaMemcpyHostToDevice),
                                              "load_tp head q6 raw", dev);
                            kernels::convert_q6k_to_q4k(
                                rawq6->data(), static_cast<uint8_t *>(q4slab->data()), kHidden,
                                head_rows, dev, nullptr);
                            QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "head q4 convert sync",
                                              dev);
                            tp_out_weight_q4[rank] = q4slab->data();
                            tp_head_q4_slabs[rank] = std::move(q4slab);
                        }
                    }
                    else
                    {
                        if (tw->dims.size() != 2 || tw->dims[0] != kHidden ||
                            tw->dims[1] != kVocab)
                            fail("unexpected output.weight shape");
                        auto normbuf = std::make_unique<DeviceBuffer>(dev, norm_b + 256u);
                        QWEN4_MODEL_CHECK(
                            cudaMemcpy(normbuf->data(),
                                       model_file.data() + idx.payload_offset + tn->offset,
                                       norm_b, cudaMemcpyHostToDevice),
                            "load_tp head norm", dev);
                        tp_out_hc_norm[rank] = reinterpret_cast<const float *>(normbuf->data());
                        tp_head_raw_slabs[rank] = std::move(normbuf);

                        const size_t row_bytes = static_cast<size_t>(kHidden / 32) * 34u;
                        const size_t raw_half =
                            static_cast<size_t>(head_rows) * row_bytes;
                        const size_t qbytes = static_cast<size_t>(head_rows) * kHidden;
                        const size_t dbytes =
                            static_cast<size_t>(head_rows) * (kHidden / 32) * 2u;
                        const size_t off_d = (qbytes + 255u) & ~static_cast<size_t>(255u);
                        auto packslab =
                            std::make_unique<DeviceBuffer>(dev, off_d + dbytes + 256u);
                        uint8_t *pbase = static_cast<uint8_t *>(packslab->data());
                        int8_t *q = reinterpret_cast<int8_t *>(pbase);
                        uint16_t *d = reinterpret_cast<uint16_t *>(pbase + off_d);
                        auto rawtmp = std::make_unique<DeviceBuffer>(dev, raw_half + 256u);
                        const uint8_t *whost =
                            model_file.data() + idx.payload_offset + tw->offset +
                            static_cast<size_t>(rank) * raw_half;
                        QWEN4_MODEL_CHECK(cudaMemcpy(rawtmp->data(), whost, raw_half,
                                                     cudaMemcpyHostToDevice),
                                          "load_tp head q8 raw", dev);
                        kernels::repack_q8_0(rawtmp->data(), q, d, kHidden, head_rows, dev,
                                             nullptr);
                        QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "head q8 build sync", dev);
                        Q8Packed &hp = tp_out_weight_q8[rank];
                        hp.q = q;
                        hp.d = d;
                        hp.q4 = nullptr;
                        hp.K = kHidden;
                        hp.N = head_rows;
                        tp_head_q8_slabs[rank] = std::move(packslab);
                        {
                            const size_t q4bytes = static_cast<size_t>(head_rows) *
                                                   static_cast<size_t>(kHidden / 256) * 144u;
                            auto q4slab = std::make_unique<DeviceBuffer>(dev, q4bytes + 256u);
                            Device(dev).set_current();
                            kernels::quantize_q8_to_q4k(
                                q, d, static_cast<uint8_t *>(q4slab->data()), kHidden,
                                head_rows, dev, nullptr);
                            QWEN4_MODEL_CHECK(cudaDeviceSynchronize(),
                                              "head q8->q4 convert sync", dev);
                            tp_out_weight_q4[rank] = q4slab->data();
                            tp_head_q4_slabs[rank] = std::move(q4slab);
                        }
                    }
                    tp_head_logits[rank] = std::make_unique<DeviceBuffer>(
                        dev, static_cast<size_t>(kVocab / 2) * sizeof(float));
                }
            }

            load_ple_table();
            for (int d = 0; d < 2; ++d)
            {
                Device(devs[d]).set_current();
                QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "tp load sync", devs[d]);
            }
            if (opt.verbose)
            {
                const double sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cerr << "Qwen4: TP model loaded in " << sec << " s (2 GPUs)\n";
            }
        }

        void allocate_runtime()
        {
            const int dev0 = opt.device0;
            const int dev1 = opt.num_gpus == 2 ? opt.device1 : opt.device0;
            std::vector<int> devs = {dev0};
            if (opt.num_gpus == 2 && dev1 != dev0)
                devs.push_back(dev1);
            for (int d : devs)
            {
                workspaces.emplace(d, std::make_unique<Workspace>(d, opt.context));
                batch_workspaces.emplace(d, std::make_unique<BatchWorkspace>(d, opt.context));
                sample_scratch.emplace(d, std::make_unique<DeviceBuffer>(d, 65536));
                streams.emplace(d, std::make_unique<Stream>(d, true));
                copy_streams.emplace(d, std::make_unique<Stream>(d, true));
                aux_streams.emplace(d, std::make_unique<Stream>(d, true));
                if (d == dev0 || (opt.num_gpus == 2 && d == dev1))
                {
                    const int slot = (d == dev0) ? 0 : 1;
                    eager_fork_ev[slot] = std::make_unique<Event>(d);
                    eager_join_ev[slot] = std::make_unique<Event>(d);
                    eager_qsa_fork_ev[slot] = std::make_unique<Event>(d);
                    eager_qsa_join_ev[slot] = std::make_unique<Event>(d);
                }
                if (tp_mode)
                    workspaces[d]->ba = workspaces[d]->qkvz + 6144;
            }
            if (opt.num_gpus == 2 && !p2p)
            {
                if (opt.verbose)
                    std::cerr << "Qwen4: P2P unavailable, using pinned host fallback\n";
                xfer_host = std::make_unique<PinnedHostBuffer>(kHcDim * sizeof(float));
            }
            ple_stage = std::make_unique<PinnedHostBuffer>(kPleDim * sizeof(float));
            embed_stage = std::make_unique<PinnedHostBuffer>(kHcDim * sizeof(float));
            batch_h_stage = std::make_unique<PinnedHostBuffer>(
                static_cast<size_t>(kernels::kPrefillChunk) * kHidden * sizeof(float));
            batch_ple_stage = std::make_unique<PinnedHostBuffer>(
                static_cast<size_t>(kernels::kPrefillChunk) * kPleDim * sizeof(float));
            batch_h_stage_b = std::make_unique<PinnedHostBuffer>(
                static_cast<size_t>(kernels::kPrefillChunk) * kHidden * sizeof(float));
            batch_ple_stage_b = std::make_unique<PinnedHostBuffer>(
                static_cast<size_t>(kernels::kPrefillChunk) * kPleDim * sizeof(float));
            mtp_tok_stage = std::make_unique<PinnedHostBuffer>(64 * sizeof(int32_t));
            if (tp_mode && (opt.lookup || !opt.mtp_path.empty()))
            {
                for (int rank = 0; rank < 2; ++rank)
                {
                    const int dev = rank == 0 ? dev0 : dev1;
                    tp_verify_logits[rank] = std::make_unique<DeviceBuffer>(
                        dev, static_cast<size_t>(16) * (kVocab / 2) * sizeof(float));
                    tp_verify_idx[rank] =
                        std::make_unique<DeviceBuffer>(dev, 16 * sizeof(int32_t));
                    tp_verify_val[rank] =
                        std::make_unique<DeviceBuffer>(dev, 16 * sizeof(float));
                }
            }
            if (tp_mode)
            {
                for (int r = 0; r < 2; ++r)
                    for (int sl = 0; sl < 2; ++sl)
                        copy_done_ev[r][sl] = std::make_unique<Event>(r == 0 ? dev0 : dev1);
                tp_meta_stage = std::make_unique<PinnedHostBuffer>(16);
                if (!tp_graph_on)
                {
                    for (int ev = 0; ev < 96; ++ev)
                    {
                        tp_reduce_events[0].push_back(std::make_unique<Event>(dev0));
                        tp_reduce_events[1].push_back(std::make_unique<Event>(dev1));
                    }
                }
            }
            for (int d : devs)
            {
                Device(d).set_current();
                QWEN4_MODEL_CHECK(cudaMemset(static_cast<void *>(workspaces[d]->argmax), 0,
                                             sizeof(int32_t)),
                                  "argmax init", d);
            }
        }

        Workspace &ws(int dev) { return *workspaces.at(dev); }
        Stream &aux_stream(int dev) { return *aux_streams.at(dev); }
        BatchWorkspace &bws(int dev) { return *batch_workspaces.at(dev); }
        Stream &stream(int dev) { return *streams.at(dev); }

        void copy_h_cross(int src_dev, int dst_dev)
        {
            if (src_dev == dst_dev)
                return;
            Workspace &src = ws(src_dev);
            Workspace &dst = ws(dst_dev);
            Stream &ss = stream(src_dev);
            Stream &ds = stream(dst_dev);
            const size_t bytes = kHcDim * sizeof(float);
            if (p2p)
            {
                Event ev(src_dev);
                ev.record(ss.get());
                ev.wait(ds.get());
                Device(dst_dev).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpyPeerAsync(dst.h, dst_dev, src.h, src_dev, bytes,
                                                      ds.get()),
                                  "copy_h peer", dst_dev);
            }
            else
            {
                ss.synchronize();
                Device(src_dev).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpy(xfer_host->data(), src.h, bytes,
                                             cudaMemcpyDeviceToHost),
                                  "copy_h d2h", src_dev);
                Device(dst_dev).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpyAsync(dst.h, xfer_host->data(), bytes,
                                                  cudaMemcpyHostToDevice, ds.get()),
                                  "copy_h h2d", dst_dev);
                ds.synchronize();
            }
        }

        void reset()
        {
            for (auto &kv : streams)
                kv.second->synchronize();
            if (tp_mode)
            {
                for (auto &stp : tp_states)
                {
                    if (!stp)
                        continue;
                    LayerState &st = *stp;
                    if (st.gdn_hist)
                    {
                        st.gdn_hist->memset_zero();
                        st.gdn_state->memset_zero();
                    }
                    if (st.qsa_k)
                    {
                        st.qsa_k->memset_zero();
                        st.qsa_v->memset_zero();
                        st.idx_tail->memset_zero();
                        st.idx_dead->memset_zero();
                        st.idx_pooled->memset_zero();
                    }
                }
            }
            else
            {
                for (int l = 0; l < kLayers; ++l)
                {
                    LayerState &st = *states[l];
                    if (st.gdn_hist)
                    {
                        st.gdn_hist->memset_zero();
                        st.gdn_state->memset_zero();
                    }
                }
            }
            for (auto &kv : workspaces)
            {
                Device(kv.first).set_current();
                kv.second->buffer.memset_zero();
                QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "reset sync", kv.first);
            }
            if (tp_mode)
            {
                tp_epoch = 0;
                for (auto &kv : workspaces)
                {
                    Device(kv.first).set_current();
                    QWEN4_MODEL_CHECK(cudaMemset(kv.second->flags, 0, 96 * sizeof(int32_t)),
                                      "flags reset", kv.first);
                    QWEN4_MODEL_CHECK(cudaMemset(kv.second->meta, 0, 2 * sizeof(int32_t)),
                                      "meta reset", kv.first);
                    QWEN4_MODEL_CHECK(cudaDeviceSynchronize(), "reset sync2", kv.first);
                }
            }
            token_hist.clear();
            all_tokens.clear();
            pos = 0;
            last_logits.clear();
            last_argmax = -1;
            restored_head = false;
            restored_logits.clear();
            mtp_prime_active = false;
            mtp_sequence_primed = false;
            if (mtp)
            {
                Device(opt.device0).set_current();
                mtp->reset(stream(opt.device0).get());
                stream(opt.device0).synchronize();
            }
        }

        void compute_ple_embedding_ctx(int32_t token, int32_t prev1, int32_t prev2,
                                       float *out)
        {
            int32_t ctx[3];
            ctx[0] = token;
            bool cut = false;
            const int32_t prev[2] = {prev1, prev2};
            for (int s = 1; s < kPleNgram; ++s)
            {
                const int32_t t = prev[s - 1];
                cut = cut || (t < 0) || (t == kPleEos);
                ctx[s] = cut ? kPleEos : t;
            }
            for (int n = 2; n <= kPleNgram; ++n)
            {
                uint64_t mixed = static_cast<uint64_t>(static_cast<uint32_t>(ctx[0])) *
                                 static_cast<uint64_t>(ple_mult[0]);
                for (int j = 1; j < n; ++j)
                    mixed ^= static_cast<uint64_t>(static_cast<uint32_t>(ctx[j])) *
                             static_cast<uint64_t>(ple_mult[j]);
                const int base = (n - 2) * kPleHeadsPerNgram;
                for (int g = 0; g < kPleHeadsPerNgram; ++g)
                {
                    const int h = base + g;
                    const uint64_t row = mixed % static_cast<uint64_t>(ple_head_vocab[h]) +
                                         static_cast<uint64_t>(ple_head_off[h]);
                    const uint8_t *src = ple_table + row * ple_row_bytes;
                    if (ple_table_quant == 6)
                        host_dequant::q5_0_row(src, kPleHeadDim, out + h * kPleHeadDim);
                    else
                        host_dequant::iq4_nl_row(src, kPleHeadDim, out + h * kPleHeadDim);
                }
            }
        }

        void compute_ple_embedding(int32_t token, std::vector<float> &out)
        {
            if (out.size() != static_cast<size_t>(kPleDim))
                out.resize(kPleDim);
            int32_t prev1 = -1, prev2 = -1;
            const int sz = static_cast<int>(token_hist.size());
            if (sz >= 1)
                prev1 = token_hist[static_cast<size_t>(sz - 1)];
            if (sz >= 2)
                prev2 = token_hist[static_cast<size_t>(sz - 2)];
            compute_ple_embedding_ctx(token, prev1, prev2, out.data());
        }

        void compute_token_embedding(int32_t token, float *out)
        {
            const uint8_t *row = embed_table.data() + static_cast<size_t>(token) * embed_row_bytes;
            if (embed_quant == 8)
                host_dequant::q8_0_row(row, kHidden, out);
            else
                host_dequant::iq4_nl_row(row, kHidden, out);
        }

        void init_residual_from_token(int32_t token, float *h_host)
        {
            float emb[kHidden];
            compute_token_embedding(token, emb);
            for (int c = 0; c < kHc; ++c)
                std::memcpy(h_host + c * kHidden, emb, kHidden * sizeof(float));
        }

        static constexpr float kInvHc = 0.25f;

        void debug_dump(const std::string &name, int dev, const void *ptr, size_t bytes)
        {
            if (debug_dir.empty())
                return;
            stream(dev).synchronize();
            std::vector<uint8_t> buf(bytes);
            Device(dev).set_current();
            QWEN4_MODEL_CHECK(cudaMemcpy(buf.data(), ptr, bytes, cudaMemcpyDeviceToHost),
                              "debug dump", dev);
            FILE *f = std::fopen((debug_dir + "/" + name).c_str(), "wb");
            if (f)
            {
                std::fwrite(buf.data(), 1, bytes, f);
                std::fclose(f);
            }
        }

        // PP decode one layer. Dependency: norm -> HC read -> GDN/QSA -> HC update
        // -> router/shared/MoE -> HC update (all stages in qwen4_forward_ops.cpp).
        void run_layer(const LayerWeights &lw, Workspace &w, LayerState &st, int pos_now,
                       const float *ple_emb_dev, int layer_index)
        {
            (void)ple_emb_dev;
            const int dev = lw.device;
            cudaStream_t s = stream(dev).get();
            const float epsf = eps;
            const bool dbg = !debug_dir.empty() && layer_index == 0 && pos_now == 0;

            // HC read (attn) -> mixer.
            if (layer_index == 0 || layer_index == kPleLayer ||
                layer_device[layer_index] != layer_device[layer_index - 1])
                kernels::grouped_rmsnorm_split(w.h, lw.hc_attn_norm, w.xn, w.xq_xn_q, w.xq_xn_d,
                                               kHc, kHidden, epsf, dev, s);
            if (dbg) debug_dump("hc_xn.bin", dev, w.xn, kHcDim * sizeof(float));
            forward_ops::launch_hc_read_decode(lw, w, true, dev, s);
            if (dbg) {
                debug_dump("hc_down_inject.bin", dev, w.lo_raw, 260 * sizeof(float));
                debug_dump("hc_x.bin", dev, w.x, kHidden * sizeof(float));
            }
            if (!lw.is_full_attention)
            {
                forward_ops::launch_gdn_mixer_decode_pp(lw, w, st, dev, s);
                if (dbg) {
                    debug_dump("gdn_qkvz.bin", dev, w.qkvz,
                               (kGdnConvDim + kGdnValDim) * sizeof(float));
                    debug_dump("gdn_ba.bin", dev, w.ba, 64 * sizeof(float));
                    debug_dump("gdn_convout.bin", dev, w.conv_out, kGdnConvDim * sizeof(float));
                    debug_dump("gdn_qn.bin", dev, w.qn, kGdnKeyDim * sizeof(float));
                    debug_dump("gdn_kn.bin", dev, w.kn, kGdnKeyDim * sizeof(float));
                    debug_dump("gdn_o.bin", dev, w.tmp_o, kGdnValDim * sizeof(float));
                    debug_dump("gdn_y.bin", dev, w.y, kHidden * sizeof(float));
                }
            }
            else
            {
                forward_ops::launch_qsa_mixer_decode_pp(lw, w, st, pos_now, opt.context, dev, s);
            }
            kernels::hc_update_norm_local(w.h, w.y, w.lo_raw + kHcRank, lw.hc_ffn_norm, w.xn,
                                          w.xq_xn_q, w.xq_xn_d, kHc, kHidden, epsf, kInvHc, dev,
                                          s);
            if (dbg) debug_dump("hc_after_attn.bin", dev, w.h, kHcDim * sizeof(float));

            // HC read (ffn) -> MoE -> HC update.
            forward_ops::launch_hc_read_decode(lw, w, false, dev, s);
            if (dbg) {
                debug_dump("ffn_down_inject.bin", dev, w.lo_raw, 260 * sizeof(float));
                debug_dump("ffn_x.bin", dev, w.x, kHidden * sizeof(float));
            }
            forward_ops::launch_router_decode(lw, w, dev, s);
            if (dbg) {
                debug_dump("moe_logits.bin", dev, w.logits, kExperts * sizeof(float));
                debug_dump("moe_ids.bin", dev, w.ids, 8 * sizeof(int32_t));
                debug_dump("moe_wts.bin", dev, w.wts, 8 * sizeof(float));
                debug_dump("moe_sg.bin", dev, w.sg, sizeof(float));
            }
            forward_ops::launch_shared_ffn_decode(lw, w, dev, s);
            forward_ops::launch_moe_experts_decode(lw, w, -1, w.y, 1, dev, s);
            if (dbg) {
                debug_dump("moe_shared.bin", dev, w.shared_out, kHidden * sizeof(float));
                debug_dump("moe_y.bin", dev, w.y, kHidden * sizeof(float));
            }
            if (layer_index == 0)
                kernels::hc_write(w.h, w.y, w.lo_raw + kHcRank, kHc, kHidden, kInvHc, dev, s);
            else if (layer_index == kLayers - 1)
                kernels::hc_update_norm_local(w.h, w.y, w.lo_raw + kHcRank, out_hc_norm, w.xn,
                                              w.xq_xn_q, w.xq_xn_d, kHc, kHidden, epsf, kInvHc,
                                              dev, s);
            else
                kernels::hc_update_norm_local(w.h, w.y, w.lo_raw + kHcRank,
                                              layers[layer_index + 1].hc_attn_norm, w.xn,
                                              w.xq_xn_q, w.xq_xn_d, kHc, kHidden, epsf, kInvHc,
                                              dev, s);
            if (dbg) debug_dump("hc_after_ffn.bin", dev, w.h, kHcDim * sizeof(float));
        }

        // PP layer-1 PLE injection. Dependency: PLE weights + ple_emb -> h.
        void run_ple_before_layer1()
        {
            LayerWeights &lw = layers[kPleLayer];
            const int dev = lw.device;
            forward_ops::launch_ple_decode(lw, ws(dev), pos, false, dev, stream(dev).get());
        }

        // TP decode PLE stage; position comes from device meta (graph-safe).
        void enqueue_ple_tp(const LayerWeights &lw, Workspace &w, int dev, cudaStream_t s)
        {
            forward_ops::launch_ple_decode(lw, w, 0, true, dev, s);
        }

        // TP decode HC read stage (attn=true) or FFN read stage (attn=false).
        void enqueue_hc_rest(const LayerWeights &lw, Workspace &w, int dev, cudaStream_t s,
                             bool attn)
        {
            forward_ops::launch_hc_read_decode(lw, w, attn, dev, s);
        }

        int enqueue_pos = 0;


        // Capture-only TP decode composition (graph path): one rank, all 40 layers.
        void enqueue_layer_rank(int l, int rank)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            const int pdev = rank == 0 ? opt.device1 : opt.device0;
            Workspace &w = ws(dev);
            Workspace &wp = ws(pdev);
            const LayerWeights &lw = tp_layers[l][rank];
            LayerState &st = *tp_states[static_cast<size_t>(l) * 2 + rank];
            cudaStream_t s = stream(dev).get();
            const int32_t *epoch = w.meta + 1;

            if (l == 0)
                kernels::grouped_rmsnorm_split(w.h, lw.hc_attn_norm, w.xn, w.xq_xn_q, w.xq_xn_d,
                                               kHc, kHidden, eps, dev, s);
            else if (l == kPleLayer)
            {
                if (!no_ple)
                    enqueue_ple_tp(lw, w, dev, s);
                kernels::grouped_rmsnorm_split(w.h, lw.hc_attn_norm, w.xn, w.xq_xn_q, w.xq_xn_d,
                                               kHc, kHidden, eps, dev, s);
            }
            enqueue_hc_rest(lw, w, dev, s, true);
            if (!lw.is_full_attention)
                forward_ops::launch_gdn_mixer_decode_tp(lw, w, st, rank, dev, s);
            else
                forward_ops::launch_qsa_mixer_decode_tp(lw, w, st, enqueue_pos, opt.context, dev,
                                                        s);
            {
                const int seq = 2 * l;
                kernels::signal_flag(w.flags + seq, epoch, dev, s);
                kernels::hc_update_norm(w.h, w.red_a, wp.red_a, w.lo_raw + kHcRank,
                                        lw.hc_ffn_norm, w.xn, w.xq_xn_q, w.xq_xn_d, kHc,
                                        kHidden, eps, kInvHc, dev, s, wp.flags + seq,
                                        w.meta + 1);
            }
            enqueue_hc_rest(lw, w, dev, s, false);
            forward_ops::launch_router_decode(lw, w, dev, s);
            forward_ops::launch_shared_ffn_decode(lw, w, dev, s);
            forward_ops::launch_moe_experts_decode(lw, w, rank, w.red_out, rank == 0 ? 1 : 0, dev,
                                                   s);
            {
                const int seq = 2 * l + 1;
                kernels::signal_flag(w.flags + seq, epoch, dev, s);
                if (l == kLayers - 1)
                    kernels::hc_update_norm(w.h, w.red_out, wp.red_out, w.lo_raw + kHcRank,
                                            tp_out_hc_norm[rank], w.xn, w.xq_xn_q, w.xq_xn_d,
                                            kHc, kHidden, eps, kInvHc, dev, s, wp.flags + seq,
                                            w.meta + 1);
                else if (l == 0)
                    kernels::hc_update_only(w.h, w.red_out, wp.red_out, w.lo_raw + kHcRank, kHc,
                                            kHidden, kInvHc, dev, s, wp.flags + seq, w.meta + 1);
                else
                    kernels::hc_update_norm(w.h, w.red_out, wp.red_out, w.lo_raw + kHcRank,
                                            tp_layers[l + 1][rank].hc_attn_norm, w.xn,
                                            w.xq_xn_q, w.xq_xn_d, kHc, kHidden, eps, kInvHc,
                                            dev, s, wp.flags + seq, w.meta + 1);
            }
        }

        void sync_events_tp()
        {
            const int dev0 = opt.device0, dev1 = opt.device1;
            cudaStream_t s0 = stream(dev0).get();
            cudaStream_t s1 = stream(dev1).get();
            if (tp_reduce_event_idx >= static_cast<int>(tp_reduce_events[0].size()))
                fail("allreduce event pool exhausted");
            Event &e0 = *tp_reduce_events[0][tp_reduce_event_idx];
            Event &e1 = *tp_reduce_events[1][tp_reduce_event_idx];
            ++tp_reduce_event_idx;
            e0.record(s0);
            e1.record(s1);
            e1.wait(s0);
            e0.wait(s1);
        }

        // Eager/decode phase A: norm/PLE -> HC read -> GDN/QSA mixer -> red_a.
        void enqueue_phase_a(int l, int rank, bool hc_done = false)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            Workspace &w = ws(dev);
            const LayerWeights &lw = tp_layers[l][rank];
            LayerState &st = *tp_states[static_cast<size_t>(l) * 2 + rank];
            cudaStream_t s = stream(dev).get();
            if (l == 0)
                kernels::grouped_rmsnorm_split(w.h, lw.hc_attn_norm, w.xn, w.xq_xn_q, w.xq_xn_d,
                                               kHc, kHidden, eps, dev, s);
            else if (l == kPleLayer)
            {
                if (!no_ple)
                    enqueue_ple_tp(lw, w, dev, s);
                kernels::grouped_rmsnorm_split(w.h, lw.hc_attn_norm, w.xn, w.xq_xn_q, w.xq_xn_d,
                                               kHc, kHidden, eps, dev, s);
            }
            if (!hc_done)
                enqueue_hc_rest(lw, w, dev, s, true);
            if (!lw.is_full_attention)
                forward_ops::launch_gdn_mixer_decode_tp(lw, w, st, rank, dev, s);
            else
                enqueue_qsa_mixer_overlap(l, rank);
        }

        void enqueue_qsa_mixer_overlap(int l, int rank)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            Workspace &w = ws(dev);
            LayerWeights &lw = tp_layers[l][rank];
            LayerState &st = *tp_states[static_cast<size_t>(l) * 2 + rank];
            cudaStream_t s = stream(dev).get();
            cudaStream_t aux = aux_stream(dev).get();
            const int pos = enqueue_pos;
            const int context = opt.context;
            Event *fork = eager_qsa_fork_ev[rank].get();
            Event *join = eager_qsa_join_ev[rank].get();
            fork->record(s);
            fork->wait(aux);
            kernels::gemm_bf16_pair_decode(lw.indexer_q_proj, lw.indexer_k_proj, w.x,
                                           w.idx_q_raw, w.idx_k_raw, kHidden,
                                           kIndexerHeads * kIndexerDim, kIndexerDim, dev, aux);
            kernels::qsa_indexer_q_prep_batch(w.idx_q_raw, lw.indexer_q_norm, pos, w.idx_q, 1,
                                              dev, aux);
            kernels::qsa_indexer_append_batch(w.idx_k_raw, st.idx_tail->as<float>(),
                                              st.idx_dead->as<float>(),
                                              st.idx_pooled->as<float>(), lw.indexer_k_norm, pos,
                                              1, context, dev, aux);
            join->record(aux);
            kernels::gemv_q8_0(lw.qsa_qkv, w.xq_x_q, w.xq_x_d, w.qfullkv, dev, s);
            kernels::qsa_q_prep_tp_dyn(w.qfullkv, lw.attn_q_norm, w.meta, w.q_out, w.gate_sig,
                                       dev, s);
            kernels::qsa_kv_prep_tp_dyn(w.qfullkv + 4096, w.qfullkv + 4352, lw.attn_k_norm,
                                        st.qsa_k->data(), st.qsa_v->data(), w.meta, context, dev,
                                        s);
            join->wait(s);
            int8_t *aq = w.qsa_act_q;
            uint16_t *ad = reinterpret_cast<uint16_t *>(w.qsa_act_q + 2048);
            if (pos + 1 <= 64)
            {
                kernels::qsa_attention_tp_dyn(w.q_out, w.gate_sig, st.qsa_k->data(),
                                              st.qsa_v->data(), w.meta, context, aq, ad, dev,
                                              s);
            }
            else if (pos + 1 <= kQsaSelectionWidth)
            {
                kernels::qsa_attention_sparse_decode(w.q_out, w.gate_sig, st.qsa_k->data(),
                                                     st.qsa_v->data(), nullptr, pos + 1,
                                                     w.decode_attn_part, aq, ad, dev, s);
            }
            else
            {
                const int max_blocks = context / 4 + 2;
                kernels::qsa_indexer_scores_decode(st.idx_pooled->as<float>(),
                                                   st.idx_dead->as<float>(), w.idx_q, pos + 1,
                                                   max_blocks, w.idx_scores, dev, s);
                kernels::qsa_indexer_topk_batch(w.idx_scores, pos, max_blocks,
                                                kQsaSelectionWidth, w.idx_ids, 1, dev, s);
                kernels::qsa_attention_sparse_decode(w.q_out, w.gate_sig, st.qsa_k->data(),
                                                     st.qsa_v->data(), w.idx_ids,
                                                     kQsaSelectionWidth, w.decode_attn_part, aq,
                                                     ad, dev, s);
            }
            kernels::gemv_q8_0(lw.qsa_out, aq, ad, w.red_a, dev, s);
        }

        // Eager/decode phase B: HC update -> HC read -> router/shared/MoE -> red_out.
        // When aux is non-null, shared expert (shared_gu+shared_down) runs on the auxiliary
        // stream while router+moe_gate_up run on the main stream; moe_down joins both.
        void enqueue_phase_b(int l, int rank, cudaStream_t aux = nullptr,
                             const Event *fork_ev = nullptr, const Event *join_ev = nullptr)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            const int pdev = rank == 0 ? opt.device1 : opt.device0;
            Workspace &w = ws(dev);
            Workspace &wp = ws(pdev);
            const LayerWeights &lw = tp_layers[l][rank];
            cudaStream_t s = stream(dev).get();
            if (!layer_graphs_on && !tp_graph_on && lw.hc_ffn_up_p.q4 != nullptr)
            {
                kernels::hc_update_read_fused(
                    w.h, w.red_a, wp.red_a, w.lo_raw + kHcRank, lw.hc_ffn_norm, w.xn,
                    w.xq_xn_q, w.xq_xn_d, w.ba, lw.hc_ffn_down_ni,
                    lw.hc_ffn_down_ni.q4, lw.hc_ffn_up_p, w.lo_raw, w.x, w.xq_x_q, w.xq_x_d,
                    w.xq_x, kHc, kHidden, eps, kInvHc, dev, s);
            }
            else
            {
                kernels::hc_update_norm(w.h, w.red_a, wp.red_a, w.lo_raw + kHcRank,
                                        lw.hc_ffn_norm, w.xn, w.xq_xn_q, w.xq_xn_d, kHc,
                                        kHidden, eps, kInvHc, dev, s);
                enqueue_hc_rest(lw, w, dev, s, false);
            }
            if (aux != nullptr && fork_ev != nullptr && join_ev != nullptr)
            {
                fork_ev->record(s);
                fork_ev->wait(aux);
                forward_ops::launch_shared_ffn_decode(lw, w, dev, aux);
                join_ev->record(aux);
                forward_ops::launch_router_decode(lw, w, dev, s);
                kernels::moe_expert_gate_up(lw.gate_up_quant, lw.ffn_gate_exps, lw.ffn_up_exps,
                                            w.xq_x, w.ids, w.act_q8, dev, s, rank);
                join_ev->wait(s);
                kernels::moe_expert_down(lw.down_quant, lw.ffn_down_exps, w.act_q8, w.ids, w.wts,
                                         w.shared_out, w.sg, w.red_out, dev, s, rank,
                                         rank == 0 ? 1 : 0);
            }
            else
            {
                forward_ops::launch_router_decode(lw, w, dev, s);
                forward_ops::launch_shared_ffn_decode(lw, w, dev, s);
                forward_ops::launch_moe_experts_decode(lw, w, rank, w.red_out,
                                                       rank == 0 ? 1 : 0, dev, s);
            }
        }

        void enqueue_phase_c(int l, int rank)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            const int pdev = rank == 0 ? opt.device1 : opt.device0;
            Workspace &w = ws(dev);
            Workspace &wp = ws(pdev);
            cudaStream_t s = stream(dev).get();
            if (l == kLayers - 1)
                kernels::hc_update_norm(w.h, w.red_out, wp.red_out, w.lo_raw + kHcRank,
                                        tp_out_hc_norm[rank], w.xn, w.xq_xn_q, w.xq_xn_d, kHc,
                                        kHidden, eps, kInvHc, dev, s);
            else if (l == 0)
                kernels::hc_update_only(w.h, w.red_out, wp.red_out, w.lo_raw + kHcRank, kHc, kHidden,
                                        kInvHc, dev, s);
            else
                kernels::hc_update_norm(w.h, w.red_out, wp.red_out, w.lo_raw + kHcRank,
                                        tp_layers[l + 1][rank].hc_attn_norm, w.xn, w.xq_xn_q,
                                        w.xq_xn_d, kHc, kHidden, eps, kInvHc, dev, s);
        }

        void enqueue_head_rank(int rank, bool with_argmax = true)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            Workspace &w = ws(dev);
            cudaStream_t s = stream(dev).get();
            kernels::gemv_q8_0(tp_out_hc_down_p[rank], w.xq_xn_q, w.xq_xn_d, w.lo_raw, dev, s);
            kernels::hc_up_finalize(tp_out_hc_up_p[rank], w.lo_raw, w.xn, w.x, w.xq_x_q,
                                    w.xq_x_d, w.xq_x, kHidden, dev, s);
            float *dst = tp_head_logits[rank]->as<float>();
            if (tp_out_weight_q4[rank] != nullptr)
            {
                Q8Packed hp;
                hp.q4 = const_cast<uint8_t *>(static_cast<const uint8_t *>(tp_out_weight_q4[rank]));
                hp.K = kHidden;
                hp.N = kVocab / 2;
                kernels::gemv_q8_0(hp, w.xq_x_q, w.xq_x_d, dst, dev, s);
            }
            else if (tp_out_weight_q8[rank].q != nullptr)
            {
                kernels::gemv_q8_0(tp_out_weight_q8[rank], w.xq_x_q, w.xq_x_d, dst, dev, s);
            }
            else
                kernels::gemv_q6_k_padded(tp_out_weight[rank], w.xq_x, dst, kHidden, kVocab / 2,
                                          dev, s);
            if (with_argmax)
                kernels::argmax_f32_val(dst, kVocab / 2, w.head_idx, w.head_val, dev, s);
        }

        void capture_tp_graphs()
        {
            for (int rank = 0; rank < 2; ++rank)
            {
                const int dev = rank == 0 ? opt.device0 : opt.device1;
                Device(dev).set_current();
                cudaStream_t s = stream(dev).get();
                auto g = std::make_unique<GraphExec>();
                g->begin_capture(s);
                for (int l = 0; l < kLayers; ++l)
                    enqueue_layer_rank(l, rank);
                enqueue_head_rank(rank);
                g->end_capture(s, dev);
                tp_graphs[rank] = std::move(g);
            }
            if (opt.verbose)
                std::cerr << "Qwen4: captured per-GPU TP graphs\n";
        }

        void capture_gdn_mixer_graphs()
        {
            for (int rank = 0; rank < 2; ++rank)
            {
                const int dev = rank == 0 ? opt.device0 : opt.device1;
                Device(dev).set_current();
                cudaStream_t s = stream(dev).get();
                gdn_mixer_graph[rank].resize(kLayers);
                gdn_mixer_ok[rank].assign(kLayers, 0);
                for (int l = 0; l < kLayers; ++l)
                {
                    if (tp_layers[l][rank].is_full_attention)
                        continue;
                    QWEN4_MODEL_CHECK(cudaStreamSynchronize(s), "gdn graph sync before", dev);
                    auto g = std::make_unique<GraphExec>();
                    g->begin_capture(s);
                    LayerState &st = *tp_states[static_cast<size_t>(l) * 2 + rank];
                    forward_ops::launch_gdn_mixer_decode_tp(tp_layers[l][rank], ws(dev), st, rank,
                                                            dev, s);
                    g->end_capture(s, dev);
                    gdn_mixer_graph[rank][l] = std::move(g);
                    gdn_mixer_ok[rank][l] = 1;
                }
            }
        }

        void capture_layer_graphs()
        {
            for (int rank = 0; rank < 2; ++rank)
            {
                const int dev = rank == 0 ? opt.device0 : opt.device1;
                Device(dev).set_current();
                cudaStream_t s = stream(dev).get();
                layer_graph_a[rank].resize(kLayers);
                layer_graph_b[rank].resize(kLayers);
                layer_graph_a_ok[rank].assign(kLayers, 0);
                layer_graph_b_ok[rank].assign(kLayers, 0);
                layer_fork_ev[rank].resize(kLayers);
                layer_join_ev[rank].resize(kLayers);
                for (int l = 0; l < kLayers; ++l)
                {
                    if (!tp_layers[l][rank].is_full_attention)
                    {
                        QWEN4_MODEL_CHECK(cudaStreamSynchronize(s),
                                          "layer graph a sync before capture", dev);
                        auto ga = std::make_unique<GraphExec>();
                        ga->begin_capture(s);
                        enqueue_phase_a(l, rank);
                        ga->end_capture(s, dev);
                        layer_graph_a[rank][l] = std::move(ga);
                        layer_graph_a_ok[rank][l] = 1;
                    }
                    QWEN4_MODEL_CHECK(cudaStreamSynchronize(s),
                                      "layer graph b sync before capture", dev);
                    layer_fork_ev[rank][l] = std::make_unique<Event>(dev);
                    layer_join_ev[rank][l] = std::make_unique<Event>(dev);
                    auto gb = std::make_unique<GraphExec>();
                    gb->begin_capture(s);
                    enqueue_phase_b(l, rank, aux_stream(dev).get(),
                                    layer_fork_ev[rank][l].get(),
                                    layer_join_ev[rank][l].get());
                    gb->end_capture(s, dev);
                    layer_graph_b[rank][l] = std::move(gb);
                    layer_graph_b_ok[rank][l] = 1;
                }
            }
            if (opt.verbose)
                std::cerr << "Qwen4: captured per-layer decode graphs (A GDN layers + B all layers)\n";
        }

        // Batched prefill phase A: norm/PLE -> HC read -> GDN/QSA mixer -> red_a.
        void batch_phase_a(int l, int rank, int T, int base_pos)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            Workspace &w = ws(dev);
            BatchWorkspace &b = bws(dev);
            const LayerWeights &lw = tp_layers[l][rank];
            LayerState &st = *tp_states[static_cast<size_t>(l) * 2 + rank];
            cudaStream_t s = stream(dev).get();
            if (l == 0)
                kernels::grouped_rmsnorm_split_batch(b.h, lw.hc_attn_norm, b.xn, b.xq_xn_q,
                                                     b.xq_xn_d, kHc, kHidden, eps, T, dev, s);
            else if (l == kPleLayer)
            {
                if (!no_ple)
                    forward_ops::launch_ple_batch(lw, b, w, base_pos, T, dev, s);
                kernels::grouped_rmsnorm_split_batch(b.h, lw.hc_attn_norm, b.xn, b.xq_xn_q,
                                                     b.xq_xn_d, kHc, kHidden, eps, T, dev, s);
            }
            forward_ops::launch_hc_read_attn_batch(lw, b, l > kPleLayer, T, dev, s);
            if (!lw.is_full_attention)
                forward_ops::launch_gdn_mixer_batch_tp(lw, b, st, rank, T, dev, s);
            else
                forward_ops::launch_qsa_mixer_batch_tp(lw, b, st, base_pos, opt.context, T, dev,
                                                       s);
        }

        // Batched prefill phase B: HC update -> HC read -> shared/MoE -> red_b.
        void batch_phase_b(int l, int rank, int T)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            const int pdev = rank == 0 ? opt.device1 : opt.device0;
            BatchWorkspace &b = bws(dev);
            BatchWorkspace &pb = bws(pdev);
            const LayerWeights &lw = tp_layers[l][rank];
            cudaStream_t s = stream(dev).get();
            kernels::hc_update_norm_batch(b.h, b.red_a, pb.red_a, b.lo_raw, lw.hc_ffn_norm, b.xn,
                                          b.xq_xn_q, b.xq_xn_d, b.hc_inv, 0, T, kHc, kHidden, eps,
                                          kInvHc, 260, kHcRank, dev, s);
            forward_ops::launch_hc_read_ffn_batch(lw, b, T, dev, s);
            forward_ops::launch_moe_batch_tp(lw, b, rank, T, dev, s);
        }

        void batch_phase_c(int l, int rank, int T)
        {
            const int dev = rank == 0 ? opt.device0 : opt.device1;
            const int pdev = rank == 0 ? opt.device1 : opt.device0;
            BatchWorkspace &b = bws(dev);
            BatchWorkspace &pb = bws(pdev);
            cudaStream_t s = stream(dev).get();
            if (l == kLayers - 1)
                kernels::hc_update_norm_batch(b.h, b.red_b, pb.red_b, b.lo_raw,
                                              tp_out_hc_norm[rank], b.xn, b.xq_xn_q, b.xq_xn_d,
                                              b.hc_inv, 1, T, kHc, kHidden, eps, kInvHc, 260,
                                              kHcRank, dev, s);
            else if (l == 0)
                kernels::hc_update_only_batch(b.h, b.red_b, pb.red_b, b.lo_raw, T, kHc, kHidden,
                                              kInvHc, 260, kHcRank, dev, s);
            else
                kernels::hc_update_norm_batch(b.h, b.red_b, pb.red_b, b.lo_raw,
                                              tp_layers[l + 1][rank].hc_attn_norm, b.xn,
                                              b.xq_xn_q, b.xq_xn_d, b.hc_inv, 0, T, kHc, kHidden,
                                              eps, kInvHc, 260, kHcRank, dev, s);
        }

        void mtp_warn_once(const std::string &msg)
        {
            if (!mtp_warned)
            {
                std::cerr << "Qwen4: " << msg << "\n";
                mtp_warned = true;
            }
        }

        int snap_slot(int dev) const
        {
            if (dev == opt.device0)
                return 0;
            if (opt.num_gpus == 2 && dev == opt.device1)
                return 1;
            fail("snapshot device mismatch");
        }

        void setup_snapshots()
        {
            auto add = [&](int dev, const void *ptr, size_t bytes)
            {
                if (!ptr || bytes == 0)
                    return;
                SnapEntry e;
                e.dev = dev;
                e.src = const_cast<void *>(ptr);
                e.bytes = bytes;
                snap_entries.push_back(e);
            };
            for (auto &kv : workspaces)
            {
                Workspace &w = *kv.second;
                add(kv.first, w.ple_hist,
                    static_cast<size_t>(kPleHist) * kHcDim * sizeof(float));
            }
            for (auto &stp : tp_states)
            {
                if (!stp)
                    continue;
                LayerState &st = *stp;
                if (st.gdn_hist)
                {
                    add(st.device, st.gdn_hist->data(), st.gdn_hist->bytes());
                    add(st.device, st.gdn_state->data(), st.gdn_state->bytes());
                }
                if (st.qsa_k)
                {
                    add(st.device, st.idx_tail->data(), st.idx_tail->bytes());
                    add(st.device, st.idx_dead->data(), st.idx_dead->bytes());
                    add(st.device, st.idx_pooled->data(), st.idx_pooled->bytes());
                }
            }
            size_t totals[2] = {0, 0};
            for (auto &e : snap_entries)
            {
                const int slot = snap_slot(e.dev);
                totals[slot] = (totals[slot] + 255u) & ~static_cast<size_t>(255u);
                e.off = totals[slot];
                totals[slot] += e.bytes;
            }
            for (int slot = 0; slot < 2; ++slot)
            {
                if (totals[slot] == 0)
                    continue;
                const int dev = slot == 0 ? opt.device0 : opt.device1;
                snap_buffers[slot] = std::make_unique<DeviceBuffer>(
                    dev, (totals[slot] + 255u) & ~static_cast<size_t>(255u));
            }
        }

        void setup_mtp()
        {
            if (!tp_mode)
            {
                mtp_warn_once(
                    "MTP speculative decoding requires the 2-GPU TP path; falling back to "
                    "normal decode");
                return;
            }
            if (opt.spec < 1 || opt.spec > 15)
                fail("spec depth must be in [1, 15]");
            if (embed_table.empty())
                fail("MTP: token embedding table is empty");
            if (embed_quant != 20 || output_quant != 14)
            {
                mtp_warn_once("MTP sidecar requires IQ4_NL token_embd + Q6_K output; falling back "
                              "to normal decode");
                if (tp_mode && opt.lookup)
                    setup_snapshots();
                return;
            }
            const int ctx = std::min(opt.context, kQsaSelectionWidth);
            try
            {
                mtp = std::make_unique<MtpRuntime>();
                mtp->load(opt.model_path, opt.mtp_path, embed_table.data(), embed_table.size(),
                          embed_row_bytes, opt.device0, ctx, eps);
            }
            catch (const std::exception &e)
            {
                fail(std::string("MTP load failed: ") + e.what());
            }
            mtp_ctx = ctx;
            mtp_ready = true;

            setup_snapshots();
            if (opt.verbose)
                std::cerr << "Qwen4: MTP loaded (" << opt.mtp_path << ", dense ctx " << mtp_ctx
                          << ", spec " << opt.spec << ")\n";
        }

        void snapshot_target_states()
        {
            for (int slot = 0; slot < 2; ++slot)
            {
                if (!snap_buffers[slot])
                    continue;
                const int dev = slot == 0 ? opt.device0 : opt.device1;
                Device(dev).set_current();
                cudaStream_t s = stream(dev).get();
                uint8_t *base = static_cast<uint8_t *>(snap_buffers[slot]->data());
                for (const auto &e : snap_entries)
                {
                    if (snap_slot(e.dev) != slot)
                        continue;
                    QWEN4_MODEL_CHECK(cudaMemcpyAsync(base + e.off, e.src, e.bytes,
                                                      cudaMemcpyDeviceToDevice, s),
                                      "mtp snapshot", dev);
                }
            }
        }

        void restore_target_states()
        {
            for (int slot = 0; slot < 2; ++slot)
            {
                if (!snap_buffers[slot])
                    continue;
                const int dev = slot == 0 ? opt.device0 : opt.device1;
                Device(dev).set_current();
                cudaStream_t s = stream(dev).get();
                const uint8_t *base =
                    static_cast<const uint8_t *>(snap_buffers[slot]->data());
                for (const auto &e : snap_entries)
                {
                    if (snap_slot(e.dev) != slot)
                        continue;
                    QWEN4_MODEL_CHECK(cudaMemcpyAsync(e.src, base + e.off, e.bytes,
                                                      cudaMemcpyDeviceToDevice, s),
                                      "mtp restore", dev);
                }
            }
        }

        bool mtp_prime_begin(const std::vector<int32_t> &tokens)
        {
            mtp_sequence_primed = false;
            if (!mtp_ready)
            {
                if (!opt.mtp_path.empty())
                    mtp_warn_once("MTP unavailable; falling back to normal decode");
                return false;
            }
            if (pos != 0 || tokens.empty() ||
                tokens.size() > static_cast<size_t>(mtp_ctx))
            {
                mtp_warn_once("MTP dense context/sequence limit reached; falling back to "
                              "normal decode");
                return false;
            }
            const int dev = opt.device0;
            Device(dev).set_current();
            QWEN4_MODEL_CHECK(cudaMemcpy(mtp->tok_dev(), tokens.data(),
                                         tokens.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice),
                              "mtp prompt tokens H2D", dev);
            mtp->reset(stream(dev).get());
            mtp_prime_active = true;
            mtp_sequence_primed = true;
            mtp_prime_total = static_cast<int>(tokens.size());
            return true;
        }

        void mtp_launch_row(const float *d_R, const int32_t *d_tok, int pos_now,
                            int32_t *d_out)
        {
            const int dev = opt.device0;
            Device(dev).set_current();
            mtp->forward(d_R, d_tok, pos_now, d_out, stream(dev).get());
        }

        void mtp_store_last_prompt_token(int tok)
        {
            const int dev = opt.device0;
            int32_t *stage = static_cast<int32_t *>(mtp_tok_stage->data());
            stage[0] = tok;
            Device(dev).set_current();
            QWEN4_MODEL_CHECK(
                cudaMemcpyAsync(mtp->tok_dev() + mtp_prime_total, stage, sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream(dev).get()),
                "mtp t0 H2D", dev);
        }

        void prefill_tp_batch(const std::vector<int32_t> &tokens, bool want_last_logits,
                              bool all_rows_argmax = false,
                              std::vector<int32_t> *row_argmax = nullptr,
                              bool compute_head = true, bool mtp_prime = false,
                              bool save_checkpoints = false,
                              const PrefillProgressCallback &on_progress = {})
        {
            if (tokens.empty())
                throw std::invalid_argument("Qwen4::prefill: empty prompt");
            if (static_cast<size_t>(pos) + tokens.size() > static_cast<size_t>(opt.context))
                fail("context exhausted");
            restored_head = false;
            restored_logits.clear();
            const int dev0 = opt.device0, dev1 = opt.device1;
            float *hstage = static_cast<float *>(batch_h_stage->data());
            float *plestage = static_cast<float *>(batch_ple_stage->data());
            float *hstage_b = static_cast<float *>(batch_h_stage_b->data());
            float *plestage_b = static_cast<float *>(batch_ple_stage_b->data());
            std::vector<float> ple_tmp;
            size_t done = 0;
            last_argmax = -1;
            auto prepare_chunk_host = [&](size_t start, int T, bool use_b, int max_threads)
            {
                float *hs = use_b ? hstage_b : hstage;
                float *ps = use_b ? plestage_b : plestage;
                auto host_row = [&](int i)
                {
                    const size_t g = start + static_cast<size_t>(i);
                    const int32_t token = tokens[g];
                    if (!no_ple)
                    {
                        int32_t p[2] = {-1, -1};
                        for (int back = 1; back <= 2; ++back)
                        {
                            if (g >= static_cast<size_t>(back))
                                p[back - 1] = tokens[g - static_cast<size_t>(back)];
                            else
                            {
                                const int k = back - static_cast<int>(g);
                                const int sz = static_cast<int>(token_hist.size());
                                if (k >= 1 && k <= sz)
                                    p[back - 1] = token_hist[static_cast<size_t>(sz - k)];
                            }
                        }
                        compute_ple_embedding_ctx(
                            token, p[0], p[1],
                            ps + static_cast<size_t>(i) * kPleDim);
                    }
                    compute_token_embedding(token, hs + static_cast<size_t>(i) * kHidden);
                };
                const int host_threads =
                    (T >= 64) ? std::min(max_threads, std::max(1, T / 32)) : 1;
                if (host_threads <= 1)
                {
                    for (int i = 0; i < T; ++i)
                        host_row(i);
                }
                else
                {
                    std::vector<std::thread> workers;
                    workers.reserve(static_cast<size_t>(host_threads - 1));
                    const int per = (T + host_threads - 1) / host_threads;
                    for (int w = 1; w < host_threads; ++w)
                    {
                        const int b = std::min(T, w * per);
                        const int e = std::min(T, b + per);
                        if (b < e)
                            workers.emplace_back([&, b, e]
                                                 {
                                                     for (int i = b; i < e; ++i)
                                                         host_row(i);
                                                 });
                    }
                    const int e0 = std::min(T, per);
                    for (int i = 0; i < e0; ++i)
                        host_row(i);
                    for (auto &th : workers)
                        th.join();
                }
            };
            const int t0 = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(kernels::kPrefillChunk), tokens.size()));
            prepare_chunk_host(0, t0, false, 8);
            bool chunk_use_b = false;
            {
                const size_t emb_bytes = static_cast<size_t>(t0) * kHidden * sizeof(float);
                const size_t ple_bytes = static_cast<size_t>(t0) * kPleDim * sizeof(float);
                for (int rank = 0; rank < 2; ++rank)
                {
                    const int dev = rank == 0 ? dev0 : dev1;
                    BatchWorkspace &b = bws(dev);
                    cudaStream_t s = stream(dev).get();
                    Device(dev).set_current();
                    QWEN4_MODEL_CHECK(
                        cudaMemcpyAsync(b.input_h[0], hstage, emb_bytes,
                                        cudaMemcpyHostToDevice, s),
                        "upload batch emb", dev);
                    if (!no_ple)
                        QWEN4_MODEL_CHECK(
                            cudaMemcpyAsync(b.input_ple[0], plestage, ple_bytes,
                                            cudaMemcpyHostToDevice, s),
                            "upload batch ple", dev);
                }
            }
            while (done < tokens.size())
            {
                const int T = static_cast<int>(
                    std::min<size_t>(static_cast<size_t>(kernels::kPrefillChunk), tokens.size() - done));
                const int base_pos = pos;
                hstage = chunk_use_b ? hstage_b : hstage;
                plestage = chunk_use_b ? plestage_b : plestage;
                for (int i = 0; i < T; ++i)
                {
                    const int32_t token = tokens[done + static_cast<size_t>(i)];
                    token_hist.push_back(token);
                    if (token_hist.size() > 2)
                        token_hist.erase(token_hist.begin());
                    all_tokens.push_back(token);
                }
                std::future<void> prefetch;
                const int slot = chunk_use_b ? 1 : 0;
                {
                    BatchWorkspace &b0 = bws(dev0);
                    BatchWorkspace &b1 = bws(dev1);
                    cudaStream_t s0 = stream(dev0).get();
                    cudaStream_t s1 = stream(dev1).get();
                    if (done > 0)
                    {
                        copy_done_ev[0][slot]->wait(s0);
                        copy_done_ev[1][slot]->wait(s1);
                    }
                    b0.ple_emb_cur = b0.input_ple[slot];
                    b1.ple_emb_cur = b1.input_ple[slot];
                    Device(dev0).set_current();
                    kernels::init_h_from_emb_batch(b0.input_h[slot], b0.h, T, kHidden, dev0, s0);
                    Device(dev1).set_current();
                    kernels::init_h_from_emb_batch(b1.input_h[slot], b1.h, T, kHidden, dev1, s1);
                }
                const size_t next_done = done + static_cast<size_t>(T);
                if (next_done < tokens.size())
                {
                    const int next_T = static_cast<int>(std::min<size_t>(
                        static_cast<size_t>(kernels::kPrefillChunk), tokens.size() - next_done));
                    const bool next_b = !chunk_use_b;
                    prefetch = std::async(std::launch::async,
                                          [&, next_done, next_T, next_b]
                                          { prepare_chunk_host(next_done, next_T, next_b, 2); });
                }
                tp_reduce_event_idx = 0;
                for (int l = 0; l < kLayers; ++l)
                {
                    batch_phase_a(l, 0, T, base_pos);
                    batch_phase_a(l, 1, T, base_pos);
                    sync_events_tp();
                    batch_phase_b(l, 0, T);
                    batch_phase_b(l, 1, T);
                    sync_events_tp();
                    batch_phase_c(l, 0, T);
                    batch_phase_c(l, 1, T);
                }
                if (prefetch.valid())
                    prefetch.wait();
                if (next_done < tokens.size())
                {
                    const int next_T = static_cast<int>(std::min<size_t>(
                        static_cast<size_t>(kernels::kPrefillChunk), tokens.size() - next_done));
                    const int next_slot = slot ^ 1;
                    float *nh = chunk_use_b ? hstage : hstage_b;
                    float *np = chunk_use_b ? plestage : plestage_b;
                    const size_t emb_bytes = static_cast<size_t>(next_T) * kHidden * sizeof(float);
                    const size_t ple_bytes = static_cast<size_t>(next_T) * kPleDim * sizeof(float);
                    for (int rank = 0; rank < 2; ++rank)
                    {
                        const int dev = rank == 0 ? dev0 : dev1;
                        BatchWorkspace &b = bws(dev);
                        cudaStream_t cs = copy_streams.at(dev)->get();
                        Device(dev).set_current();
                        QWEN4_MODEL_CHECK(
                            cudaMemcpyAsync(b.input_h[next_slot], nh, emb_bytes,
                                            cudaMemcpyHostToDevice, cs),
                            "prefetch batch emb", dev);
                        if (!no_ple)
                            QWEN4_MODEL_CHECK(
                                cudaMemcpyAsync(b.input_ple[next_slot], np, ple_bytes,
                                                cudaMemcpyHostToDevice, cs),
                                "prefetch batch ple", dev);
                        copy_done_ev[rank][next_slot]->record(cs);
                    }
                }
                chunk_use_b = !chunk_use_b;
                const bool is_last_chunk = (done + static_cast<size_t>(T) == tokens.size());
                if (is_last_chunk && all_rows_argmax)
                {
                    if (T > 16)
                        fail("all_rows_argmax supports at most 16 rows");
                    for (int rank = 0; rank < 2; ++rank)
                    {
                        const int dev = rank == 0 ? dev0 : dev1;
                        BatchWorkspace &b = bws(dev);
                        cudaStream_t s = stream(dev).get();
                        kernels::gemv_q8_0_batch(tp_out_hc_down_p[rank], b.xq_xn_q, b.xq_xn_d,
                                                 b.lo_raw, T, dev, s);
                        kernels::hc_up_act_quant_batch(b.lo_raw, kHcRank, b.hc_act_q, b.hc_act_d,
                                                       T, dev, s);
                        kernels::gemv_q8_0_batch(tp_out_hc_up_p[rank], b.hc_act_q, b.hc_act_d,
                                                 b.ple_buf, T, dev, s);
                        kernels::hc_finalize_batch(b.ple_buf, b.xn, b.x, b.xq_x_q, b.xq_x_d,
                                                   b.xq_x, kHidden, T, dev, s);
                        float *logits_b = tp_verify_logits[rank]->as<float>();
                        if (tp_out_weight_q8[rank].q != nullptr)
                            kernels::gemv_q8_0_batch(tp_out_weight_q8[rank], b.xq_x_q,
                                                     b.xq_x_d, logits_b, T, dev, s);
                        else
                            kernels::gemv_q6_k_rows_padded(tp_out_weight[rank], b.xq_x,
                                                           logits_b, kHidden, kVocab / 2, T,
                                                           dev, s);
                        kernels::argmax_f32_rows(logits_b, T, kVocab / 2,
                                                 tp_verify_idx[rank]->as<int32_t>(),
                                                 tp_verify_val[rank]->as<float>(), dev, s);
                    }
                }
                else if (is_last_chunk && want_last_logits && compute_head)
                {
                    for (int rank = 0; rank < 2; ++rank)
                    {
                        const int dev = rank == 0 ? dev0 : dev1;
                        Workspace &w = ws(dev);
                        BatchWorkspace &b = bws(dev);
                        cudaStream_t s = stream(dev).get();
                        const int tt = T - 1;
                        kernels::gemv_q8_0(tp_out_hc_down_p[rank],
                                           b.xq_xn_q + static_cast<size_t>(tt) * kHcDim,
                                           b.xq_xn_d + static_cast<size_t>(tt) * (kHcDim / 32),
                                           w.lo_raw, dev, s);
                        kernels::hc_up_finalize(
                            tp_out_hc_up_p[rank], w.lo_raw,
                            b.xn + static_cast<size_t>(tt) * kHcDim, w.x, w.xq_x_q, w.xq_x_d,
                            w.xq_x, kHidden, dev, s);
                        if (tp_out_weight_q8[rank].q != nullptr)
                            kernels::gemv_q8_0(tp_out_weight_q8[rank], w.xq_x_q, w.xq_x_d,
                                               tp_head_logits[rank]->as<float>(), dev, s);
                        else
                            kernels::gemv_q6_k_padded(tp_out_weight[rank], w.xq_x,
                                                      tp_head_logits[rank]->as<float>(),
                                                      kHidden, kVocab / 2, dev, s);
                        kernels::argmax_f32_val(tp_head_logits[rank]->as<float>(), kVocab / 2,
                                                w.head_idx, w.head_val, dev, s);
                    }
                }
                stream(dev0).synchronize();
                stream(dev1).synchronize();
                if (is_last_chunk && all_rows_argmax)
                {
                    int32_t i0[16] = {}, i1[16] = {};
                    float v0[16] = {}, v1[16] = {};
                    Device(dev0).set_current();
                    QWEN4_MODEL_CHECK(
                        cudaMemcpy(i0, tp_verify_idx[0]->data(), T * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost),
                        "batch verify idx0", dev0);
                    QWEN4_MODEL_CHECK(
                        cudaMemcpy(v0, tp_verify_val[0]->data(), T * sizeof(float),
                                   cudaMemcpyDeviceToHost),
                        "batch verify val0", dev0);
                    Device(dev1).set_current();
                    QWEN4_MODEL_CHECK(
                        cudaMemcpy(i1, tp_verify_idx[1]->data(), T * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost),
                        "batch verify idx1", dev1);
                    QWEN4_MODEL_CHECK(
                        cudaMemcpy(v1, tp_verify_val[1]->data(), T * sizeof(float),
                                   cudaMemcpyDeviceToHost),
                        "batch verify val1", dev1);
                    if (!row_argmax)
                        fail("all_rows_argmax requires row_argmax output");
                    row_argmax->resize(static_cast<size_t>(T));
                    for (int t = 0; t < T; ++t)
                        (*row_argmax)[static_cast<size_t>(t)] =
                            (v1[t] > v0[t]) ? (i1[t] + kVocab / 2) : i0[t];
                    last_argmax = row_argmax->back();
                }
                else if (is_last_chunk && want_last_logits && compute_head)
                {
                    Workspace &w0 = ws(dev0);
                    Workspace &w1 = ws(dev1);
                    int32_t i0 = 0, i1 = 0;
                    float v0 = 0.0f, v1 = 0.0f;
                    Device(dev0).set_current();
                    QWEN4_MODEL_CHECK(cudaMemcpy(&i0, w0.head_idx, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost),
                                      "batch head idx0", dev0);
                    QWEN4_MODEL_CHECK(cudaMemcpy(&v0, w0.head_val, sizeof(float),
                                                 cudaMemcpyDeviceToHost),
                                      "batch head val0", dev0);
                    Device(dev1).set_current();
                    QWEN4_MODEL_CHECK(cudaMemcpy(&i1, w1.head_idx, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost),
                                      "batch head idx1", dev1);
                    QWEN4_MODEL_CHECK(cudaMemcpy(&v1, w1.head_val, sizeof(float),
                                                 cudaMemcpyDeviceToHost),
                                      "batch head val1", dev1);
                    last_argmax = (v1 > v0) ? (i1 + kVocab / 2) : i0;
                }
                if (mtp_prime && mtp_prime_active)
                {
                    const int dev = dev0;
                    BatchWorkspace &b0 = bws(dev);
                    Device(dev).set_current();
                    for (int i = 0; i < T; ++i)
                    {
                        const int p = base_pos + i;
                        const int32_t *tokptr = nullptr;
                        if (p + 1 < mtp_prime_total)
                            tokptr = mtp->tok_dev() + (p + 1);
                        else
                        {
                            if (last_argmax < 0)
                                fail("MTP priming needs the first generated token");
                            mtp_store_last_prompt_token(last_argmax);
                            tokptr = mtp->tok_dev() + mtp_prime_total;
                        }
                        int32_t *d_out =
                            (p == mtp_prime_total - 1) ? mtp->draft_dev() : nullptr;
                        mtp_launch_row(b0.h + static_cast<size_t>(i) * kHcDim, tokptr, p,
                                       d_out);
                    }
                }
                pos += T;
                done += static_cast<size_t>(T);
                if (on_progress)
                    on_progress(static_cast<int>(done), static_cast<int>(tokens.size()));
                if (save_checkpoints && !prefix_restore_active &&
                    is_geometric_checkpoint(pos))
                    save_prefix_checkpoint(pos, false, false);
            }
            if (save_checkpoints && !prefix_restore_active)
            {
                const bool capture_head =
                    want_last_logits && compute_head && !all_rows_argmax && last_argmax >= 0;
                save_prefix_checkpoint(pos, true, capture_head);
            }
        }

        int32_t forward_step_tp(int32_t token, bool compute_head, bool wait_head = true)
        {
            restored_head = false;
            restored_logits.clear();
            if (pos >= opt.context)
                fail("context exhausted");
            if (token < 0 || token >= kVocab)
                fail("token id out of range");
            const int dev0 = opt.device0, dev1 = opt.device1;
            Workspace &w0 = ws(dev0);
            Workspace &w1 = ws(dev1);
            cudaStream_t s0 = stream(dev0).get();
            cudaStream_t s1 = stream(dev1).get();
            ++tp_epoch;
            if (tp_epoch <= 0)
            {
                tp_epoch = 1;
                for (auto &kv : workspaces)
                {
                    Device(kv.first).set_current();
                    QWEN4_MODEL_CHECK(cudaMemset(kv.second->flags, 0, 96 * sizeof(int32_t)),
                                      "flags wrap reset", kv.first);
                }
            }
            enqueue_pos = pos;
            int32_t *mstage = static_cast<int32_t *>(tp_meta_stage->data());
            mstage[0] = pos;
            mstage[1] = tp_epoch;
            mstage[2] = pos;
            mstage[3] = tp_epoch;

            if (!no_ple)
            {
                std::vector<float> ple_emb_host;
                compute_ple_embedding(token, ple_emb_host);
                std::memcpy(ple_stage->data(), ple_emb_host.data(), kPleDim * sizeof(float));
            }
            {
                float *hh = static_cast<float *>(const_cast<void *>(embed_stage->data()));
                float tmp[kHcDim];
                init_residual_from_token(token, tmp);
                std::memcpy(hh, tmp, kHcDim * sizeof(float));
            }

            for (int rank = 0; rank < 2; ++rank)
            {
                const int dev = rank == 0 ? dev0 : dev1;
                Workspace &w = rank == 0 ? w0 : w1;
                cudaStream_t s = rank == 0 ? s0 : s1;
                Device(dev).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpyAsync(w.meta, mstage + rank * 2,
                                                  2 * sizeof(int32_t), cudaMemcpyHostToDevice, s),
                                  "upload meta", dev);
                QWEN4_MODEL_CHECK(cudaMemcpyAsync(w.h, embed_stage->data(),
                                                  kHcDim * sizeof(float), cudaMemcpyHostToDevice, s),
                                  "upload emb", dev);
                if (!no_ple)
                    QWEN4_MODEL_CHECK(cudaMemcpyAsync(w.ple_emb, ple_stage->data(),
                                                      kPleDim * sizeof(float),
                                                      cudaMemcpyHostToDevice, s),
                                      "upload ple", dev);
                if (tp_graph_on && pos + 1 <= kQsaSelectionWidth)
                    tp_graphs[rank]->launch(s);
            }
            if (!tp_graph_on || pos + 1 > kQsaSelectionWidth)
            {
                tp_reduce_event_idx = 0;
                bool hc_attn_ready = false;
                for (int l = 0; l < kLayers; ++l)
                {
                    if (layer_graphs_on && layer_graph_a_ok[0][l] && layer_graph_a_ok[1][l])
                    {
                        layer_graph_a[0][l]->launch(s0);
                        layer_graph_a[1][l]->launch(s1);
                    }
                    else
                    {
                        const bool use_gdn_graph =
                            hc_attn_ready && gdn_mixer_ok[0][l] && gdn_mixer_ok[1][l];
                        if (use_gdn_graph)
                        {
                            gdn_mixer_graph[0][l]->launch(s0);
                            gdn_mixer_graph[1][l]->launch(s1);
                        }
                        else
                        {
                            enqueue_phase_a(l, 0, hc_attn_ready);
                            enqueue_phase_a(l, 1, hc_attn_ready);
                        }
                    }
                    hc_attn_ready = false;
                    sync_events_tp();
                    if (layer_graphs_on && layer_graph_b_ok[0][l] && layer_graph_b_ok[1][l])
                    {
                        layer_graph_b[0][l]->launch(s0);
                        layer_graph_b[1][l]->launch(s1);
                    }
                    else
                    {
                        const int d0 = opt.device0, d1 = opt.device1;
                        enqueue_phase_b(l, 0, aux_stream(d0).get(), eager_fork_ev[0].get(),
                                        eager_join_ev[0].get());
                        enqueue_phase_b(l, 1, aux_stream(d1).get(), eager_fork_ev[1].get(),
                                        eager_join_ev[1].get());
                    }
                    sync_events_tp();
                    const bool fuse_next =
                        !layer_graphs_on && !tp_graph_on && l >= 1 && l + 1 < kLayers &&
                        tp_layers[l + 1][0].hc_attn_up_p.q4 != nullptr &&
                        tp_layers[l + 1][1].hc_attn_up_p.q4 != nullptr;
                    if (fuse_next)
                    {
                        for (int rank = 0; rank < 2; ++rank)
                        {
                            const int dev = rank == 0 ? dev0 : dev1;
                            const int pdev = rank == 0 ? dev1 : dev0;
                            Workspace &w = ws(dev);
                            Workspace &wp = ws(pdev);
                            const LayerWeights &nlw = tp_layers[l + 1][rank];
                            cudaStream_t s = stream(dev).get();
                            kernels::hc_update_read_fused(
                                w.h, w.red_out, wp.red_out, w.lo_raw + kHcRank,
                                nlw.hc_attn_norm, w.xn, w.xq_xn_q, w.xq_xn_d, w.ba,
                                nlw.hc_attn_down_ni, nlw.hc_attn_down_ni.q4, nlw.hc_attn_up_p,
                                w.lo_raw, w.x, w.xq_x_q, w.xq_x_d, w.xq_x, kHc, kHidden, eps,
                                kInvHc, dev, s);
                        }
                        hc_attn_ready = true;
                    }
                    else
                    {
                        enqueue_phase_c(l, 0);
                        enqueue_phase_c(l, 1);
                    }
                }
                if (compute_head)
                {
                    enqueue_head_rank(0, wait_head);
                    enqueue_head_rank(1, wait_head);
                }
            }
            int32_t result = -1;
            if (wait_head)
            {
                stream(dev0).synchronize();
                stream(dev1).synchronize();
                if (compute_head)
                {
                    int32_t i0 = 0, i1 = 0;
                    float v0 = 0.0f, v1 = 0.0f;
                    Device(dev0).set_current();
                    QWEN4_MODEL_CHECK(cudaMemcpy(&i0, w0.head_idx, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost),
                                      "head idx0", dev0);
                    QWEN4_MODEL_CHECK(cudaMemcpy(&v0, w0.head_val, sizeof(float),
                                                 cudaMemcpyDeviceToHost),
                                      "head val0", dev0);
                    Device(dev1).set_current();
                    QWEN4_MODEL_CHECK(cudaMemcpy(&i1, w1.head_idx, sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost),
                                      "head idx1", dev1);
                    QWEN4_MODEL_CHECK(cudaMemcpy(&v1, w1.head_val, sizeof(float),
                                                 cudaMemcpyDeviceToHost),
                                      "head val1", dev1);
                    result = (v1 > v0) ? (i1 + kVocab / 2) : i0;
                }
            }
            token_hist.push_back(token);
            if (token_hist.size() > 2)
                token_hist.erase(token_hist.begin());
            all_tokens.push_back(token);
            ++pos;
            last_argmax = result;
            return result;
        }

        int32_t forward_step(int32_t token, bool compute_head, bool wait_head = true)
        {
            restored_head = false;
            restored_logits.clear();
            if (tp_mode)
                return forward_step_tp(token, compute_head, wait_head);
            if (pos >= opt.context)
                fail("context exhausted");
            if (token < 0 || token >= kVocab)
                fail("token id out of range");
            if (pos >= kQsaTopK)
                fail("context beyond 2048 is not implemented yet (QSA indexer pending)");

            if (!no_ple)
            {
                std::vector<float> ple_emb_host;
                compute_ple_embedding(token, ple_emb_host);
                // Upload PLE embedding on layer 1's device.
                const int pd = layers[kPleLayer].device;
                Workspace &pw = ws(pd);
                std::memcpy(ple_stage->data(), ple_emb_host.data(), kPleDim * sizeof(float));
                Device(pd).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpyAsync(pw.ple_emb, ple_stage->data(),
                                                  kPleDim * sizeof(float),
                                                  cudaMemcpyHostToDevice, stream(pd).get()),
                                  "upload ple emb", pd);
            }

            // Embedding -> 4 residual streams on layer 0's device.
            {
                const int d0 = layer_device[0];
                Workspace &w0 = ws(d0);
                float *hh = static_cast<float *>(const_cast<void *>(embed_stage->data()));
                float tmp[kHcDim];
                init_residual_from_token(token, tmp);
                std::memcpy(hh, tmp, kHcDim * sizeof(float));
                Device(d0).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpyAsync(w0.h, embed_stage->data(),
                                                  kHcDim * sizeof(float),
                                                  cudaMemcpyHostToDevice, stream(d0).get()),
                                  "upload embedding", d0);
            }

            int prev_dev = layer_device[0];
            if (dump_layers_fp)
            {
                Workspace &w0 = ws(layer_device[0]);
                stream(layer_device[0]).synchronize();
                dump_layers_host.resize(kHcDim);
                Device(layer_device[0]).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpy(dump_layers_host.data(), w0.h,
                                             kHcDim * sizeof(float), cudaMemcpyDeviceToHost),
                                  "dump layer 0", layer_device[0]);
                std::fwrite(dump_layers_host.data(), sizeof(float), kHcDim, dump_layers_fp);
            }
            for (int l = 0; l < kLayers; ++l)
            {
                const int dev = layer_device[l];
                if (dev != prev_dev)
                {
                    copy_h_cross(prev_dev, dev);
                    prev_dev = dev;
                }
                if (l == kPleLayer && !no_ple)
                    run_ple_before_layer1();
                run_layer(layers[l], ws(dev), *states[l], pos,
                          ws(layers[kPleLayer].device).ple_emb, l);
                if (dump_layers_fp)
                {
                    Workspace &wl = ws(dev);
                    stream(dev).synchronize();
                    dump_layers_host.resize(kHcDim);
                    Device(dev).set_current();
                    QWEN4_MODEL_CHECK(cudaMemcpy(dump_layers_host.data(), wl.h,
                                                 kHcDim * sizeof(float), cudaMemcpyDeviceToHost),
                                      "dump layer", dev);
                    std::fwrite(dump_layers_host.data(), sizeof(float), kHcDim, dump_layers_fp);
                }
            }

            const int dev = layer_device[kLayers - 1];
            Workspace &w = ws(dev);
            cudaStream_t s = stream(dev).get();
            int32_t result = -1;
            if (compute_head)
            {
                kernels::gemv_q8_0(out_hc_down_p, w.xq_xn_q, w.xq_xn_d, w.lo_raw, dev, s);
                kernels::hc_up_finalize(out_hc_up_p, w.lo_raw, w.xn, w.x, w.xq_x_q, w.xq_x_d,
                                        w.xq_x, kHidden, dev, s);
                if (out_weight_q8.q != nullptr)
                    kernels::gemv_q8_0(out_weight_q8, w.xq_x_q, w.xq_x_d, w.head_logits, dev,
                                       s);
                else
                    kernels::gemv_q6_k(out_weight, w.xq_x, w.head_logits, kHidden, kVocab, dev,
                                       s);
                kernels::argmax_f32(w.head_logits, kVocab, w.argmax, dev, s);
            }
            stream(dev).synchronize();
            if (compute_head)
            {
                Device(dev).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpy(&result, w.argmax, sizeof(int32_t),
                                             cudaMemcpyDeviceToHost),
                                  "read argmax", dev);
            }
            // Update PLE token history (last 2 tokens) and position.
            token_hist.push_back(token);
            if (token_hist.size() > 2)
                token_hist.erase(token_hist.begin());
            all_tokens.push_back(token);
            ++pos;
            last_argmax = result;
            return result;
        }

        std::vector<int32_t> lookup_drafts(int32_t cur, int K) const
        {
            std::vector<int32_t> seq;
            seq.reserve(all_tokens.size() + 1);
            seq.insert(seq.end(), all_tokens.begin(), all_tokens.end());
            seq.push_back(cur);
            const int n = static_cast<int>(seq.size());
            if (K <= 0 || n < 3)
                return {};
            const int kmax = std::min(K, n - 2);
            const int max_l = std::min(16, n - 1);
            if (max_l < 16)
                return {};
            const int min_end = std::max(2, n - 1 - 512);
            for (int L = max_l; L >= 16; --L)
            {
                const int tail_start = n - L;
                const int max_end = n - 1 - kmax;
                for (int e = max_end; e >= std::max(L - 1, min_end); --e)
                {
                    bool ok = true;
                    for (int i = 0; i < L; ++i)
                        if (seq[e - L + 1 + i] != seq[tail_start + i])
                        {
                            ok = false;
                            break;
                        }
                    if (!ok)
                        continue;
                    std::vector<int32_t> out(static_cast<size_t>(kmax));
                    for (int i = 0; i < kmax; ++i)
                        out[static_cast<size_t>(i)] = seq[e + 1 + i];
                    return out;
                }
            }
            return {};
        }

        bool can_spec_decode() const
        {
            return tp_mode && opt.spec >= 1 &&
                   (opt.lookup || (mtp_ready && mtp_sequence_primed));
        }

        std::vector<int32_t> spec_decode_continue(
            int max_new, SpecStats *stats, double *decode_seconds,
            const std::function<bool(int32_t)> &on_token = {})
        {
            using clk = std::chrono::steady_clock;
            const auto t_start = clk::now();
            SpecStats local_stats;
            std::vector<int32_t> out;
            auto emit = [&](int32_t tok) -> bool
            {
                out.push_back(tok);
                return !on_token || on_token(tok);
            };
            if (max_new <= 0)
            {
                if (stats)
                    *stats = local_stats;
                if (decode_seconds)
                    *decode_seconds = 0.0;
                return out;
            }
            int32_t cur = last_argmax;
            if (cur < 0)
                fail("spec decode requires a prompt head result");
            out.reserve(static_cast<size_t>(max_new));
            bool warned_fallback = false;
            const bool use_lookup = opt.lookup && tp_mode;
            while (true)
            {
                if (!emit(cur))
                    break;
                if (static_cast<int>(out.size()) >= max_new)
                    break;

                const bool use_mtp = tp_mode && mtp_ready && mtp_sequence_primed && !opt.lookup;
                bool can_spec = tp_mode && (use_lookup || use_mtp);
                int max_k = 0;
                if (can_spec)
                {
                    const int P = pos;
                    max_k = std::min({opt.spec, opt.context - P - 1,
                                      use_mtp ? (mtp_ctx - P - 1) : (opt.context - P - 1)});
                    if (max_k < 1)
                        can_spec = false;
                }
                if (!can_spec)
                {
                    if (!warned_fallback && !opt.mtp_path.empty())
                    {
                        if (!tp_mode || !mtp_ready)
                            mtp_warn_once("MTP unavailable; falling back to normal decode");
                        else
                            mtp_warn_once("MTP dense context limit reached; falling back to "
                                          "normal decode");
                        warned_fallback = true;
                    }
                    cur = forward_step(cur, true);
                    continue;
                }
                const int dev0 = opt.device0;
                const int P = pos;
                cudaStream_t s0 = stream(dev0).get();
                Device(dev0).set_current();
                int K = std::min(max_k, 15);
                int32_t drafts[16] = {};
                int32_t *stage = static_cast<int32_t *>(mtp_tok_stage->data());
                if (use_lookup)
                {
                    std::vector<int32_t> lk = lookup_drafts(cur, K);
                    if (lk.empty())
                    {
                        cur = forward_step(cur, true);
                        continue;
                    }
                    K = static_cast<int>(std::min<size_t>(lk.size(), 15));
                    for (int j = 0; j < K; ++j)
                        drafts[j] = lk[static_cast<size_t>(j)];
                }
                else
                {
                    // Draft chain: draft_dev[0] was produced by the last MTP row.
                    for (int j = 1; j < K; ++j)
                    {
                        mtp->forward(mtp->Rm_dev(), mtp->draft_dev() + (j - 1), P - 1 + j,
                                     mtp->draft_dev() + j, s0);
                    }
                    QWEN4_MODEL_CHECK(
                        cudaMemcpyAsync(stage, mtp->draft_dev(),
                                        static_cast<size_t>(K) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, s0),
                        "mtp draft D2H", dev0);
                    QWEN4_MODEL_CHECK(cudaStreamSynchronize(s0), "mtp draft sync", dev0);
                    for (int j = 0; j < K; ++j)
                        drafts[j] = stage[j];
                }

                // Snapshot target state and verify the window.
                snapshot_target_states();
                const int pos_before = pos;
                const std::vector<int32_t> hist_before = token_hist;
                const std::vector<int32_t> all_before = all_tokens;
                std::vector<int32_t> win(static_cast<size_t>(K + 1));
                win[0] = cur;
                for (int j = 0; j < K; ++j)
                    win[static_cast<size_t>(1 + j)] = drafts[j];
                std::vector<int32_t> am;
                prefill_tp_batch(win, false, true, &am, true, false);
                int a = 0;
                while (a < K && am[static_cast<size_t>(a)] == drafts[a])
                    ++a;
                local_stats.rounds += 1;
                local_stats.drafted += K;
                local_stats.tried += std::min(a + 1, K);
                local_stats.accepted += a;
                const int n_keep = a + 1;
                if (a < K)
                {
                    // Roll back target state and replay the accepted prefix.
                    restore_target_states();
                    pos = pos_before;
                    token_hist = hist_before;
                    all_tokens = all_before;
                    last_argmax = -1;
                    std::vector<int32_t> keep(win.begin(), win.begin() + n_keep);
                    prefill_tp_batch(keep, false, false, nullptr, false, false);
                }
                bool emit_stopped = false;
                for (int j = 0; j < a && static_cast<int>(out.size()) < max_new; ++j)
                {
                    if (!emit(drafts[j]))
                    {
                        emit_stopped = true;
                        break;
                    }
                }
                cur = am[static_cast<size_t>(a)];
                last_argmax = cur;
                if (emit_stopped || static_cast<int>(out.size()) >= max_new)
                    break;

                if (!use_mtp)
                    continue;
                // Refresh the drafter's KV with the true residual rows of the kept
                // tokens and produce draft 0 for the next round.
                std::vector<int32_t> nt(static_cast<size_t>(n_keep));
                for (int i = 0; i < n_keep - 1; ++i)
                    nt[static_cast<size_t>(i)] = win[static_cast<size_t>(i + 1)];
                nt[static_cast<size_t>(n_keep - 1)] = cur;
                std::memcpy(stage, nt.data(), static_cast<size_t>(n_keep) * sizeof(int32_t));
                Device(dev0).set_current();
                QWEN4_MODEL_CHECK(cudaMemcpyAsync(mtp->tok_dev(), stage,
                                                  static_cast<size_t>(n_keep) * sizeof(int32_t),
                                                  cudaMemcpyHostToDevice, s0),
                                  "mtp refresh tokens H2D", dev0);
                BatchWorkspace &b0 = bws(dev0);
                for (int i = 0; i < n_keep; ++i)
                {
                    int32_t *d_out =
                        (i == n_keep - 1) ? mtp->draft_dev() : nullptr;
                    mtp->forward(b0.h + static_cast<size_t>(i) * kHcDim,
                                 mtp->tok_dev() + i, P + i, d_out, s0);
                }
            }
            local_stats.emitted = static_cast<long>(out.size());
            const double sec = std::chrono::duration<double>(clk::now() - t_start).count();
            local_stats.decode_seconds = sec;
            if (stats)
                *stats = local_stats;
            if (decode_seconds)
                *decode_seconds = sec;
            return out;
        }

        int32_t sample_last(float temperature, float top_p, uint64_t seed, int top_k)
        {
            if (temperature <= 0.0f)
                return last_argmax;
            if (top_p <= 0.0f || top_p > 1.0f)
                top_p = 1.0f;
            if (restored_head)
            {
                if (tp_mode)
                {
                    const size_t half = static_cast<size_t>(kVocab) / 2u;
                    for (int rank = 0; rank < 2; ++rank)
                    {
                        const int dev = rank == 0 ? opt.device0 : opt.device1;
                        Device(dev).set_current();
                        QWEN4_MODEL_CHECK(
                            cudaMemcpy(tp_head_logits[rank]->data(),
                                       restored_logits.data() + rank * half,
                                       half * sizeof(float), cudaMemcpyHostToDevice),
                            "sample restored logits", dev);
                    }
                }
                else
                {
                    const int dev = head_device;
                    Device(dev).set_current();
                    QWEN4_MODEL_CHECK(
                        cudaMemcpy(ws(dev).head_logits, restored_logits.data(),
                                   static_cast<size_t>(kVocab) * sizeof(float),
                                   cudaMemcpyHostToDevice),
                        "sample restored logits", dev);
                }
                restored_head = false;
            }
            const float inv_temp = 1.0f / temperature;
            constexpr int kBlocks = 64;
            auto combine = [&](float ma, float sa, float mb, float sb)
                -> std::pair<float, float>
            {
                if (sa <= 0.0f)
                    return {mb, sb};
                if (sb <= 0.0f)
                    return {ma, sa};
                if (ma >= mb)
                    return {ma, sa + sb * std::exp((mb - ma) * inv_temp)};
                return {mb, sb + sa * std::exp((ma - mb) * inv_temp)};
            };
            auto scratch_base = [&](int dev) -> uint8_t *
            { return static_cast<uint8_t *>(sample_scratch.at(dev)->data()); };
            struct SampleCand
            {
                float score = -INFINITY;
                int32_t idx = -1;
                float logit = -INFINITY;
            };
            auto run_candidate = [&](uint64_t draw_seed) -> SampleCand
            {
                const uint32_t slo = static_cast<uint32_t>(draw_seed);
                const uint32_t shi = static_cast<uint32_t>(draw_seed >> 32);
                SampleCand best;
                auto consider = [&](int rank, int base, int dev, const float *logits,
                                    int n)
                {
                    Device(dev).set_current();
                    uint8_t *basep = scratch_base(dev);
                    float *d_score = reinterpret_cast<float *>(basep);
                    int32_t *d_idx = reinterpret_cast<int32_t *>(basep + 256);
                    float *d_logit = reinterpret_cast<float *>(basep + 512);
                    cudaStream_t s = stream(dev).get();
                    kernels::sample_gumbel_partial(logits, n, base, inv_temp, slo, shi,
                                                   d_score, d_idx, d_logit, kBlocks, dev, s);
                    stream(dev).synchronize();
                    float sc[kBlocks];
                    int32_t ix[kBlocks];
                    float lg[kBlocks];
                    QWEN4_MODEL_CHECK(cudaMemcpy(sc, d_score, sizeof(sc),
                                                 cudaMemcpyDeviceToHost),
                                      "sample score D2H", dev);
                    QWEN4_MODEL_CHECK(cudaMemcpy(ix, d_idx, sizeof(ix),
                                                 cudaMemcpyDeviceToHost),
                                      "sample idx D2H", dev);
                    QWEN4_MODEL_CHECK(cudaMemcpy(lg, d_logit, sizeof(lg),
                                                 cudaMemcpyDeviceToHost),
                                      "sample logit D2H", dev);
                    for (int b = 0; b < kBlocks; ++b)
                    {
                        const int32_t gi = base + ix[b];
                        if (sc[b] > best.score ||
                            (sc[b] == best.score && gi >= 0 &&
                             (best.idx < 0 || gi < best.idx)))
                        {
                            best.score = sc[b];
                            best.idx = gi;
                            best.logit = lg[b];
                        }
                    }
                    (void)rank;
                };
                if (tp_mode)
                {
                    const int half = kVocab / 2;
                    consider(0, 0, opt.device0, tp_head_logits[0]->as<float>(), half);
                    consider(1, half, opt.device1, tp_head_logits[1]->as<float>(), half);
                }
                else
                {
                    const int dev = head_device;
                    consider(0, 0, dev, ws(dev).head_logits, kVocab);
                }
                return best;
            };
            auto mass_stats = [&](float cand_logit) -> std::pair<float, float>
            {
                // returns (total_mass, mass_of_logits_strictly_greater)
                auto add_rank = [&](int dev, const float *logits, int n,
                                    float &ma, float &sa, float &mg, float &sg)
                {
                    Device(dev).set_current();
                    uint8_t *basep = scratch_base(dev);
                    float *d_stats = reinterpret_cast<float *>(basep);
                    cudaStream_t s = stream(dev).get();
                    kernels::sample_mass_partial(logits, n, inv_temp, cand_logit, d_stats,
                                                 kBlocks, dev, s);
                    stream(dev).synchronize();
                    float stats[kBlocks * 4];
                    QWEN4_MODEL_CHECK(cudaMemcpy(stats, d_stats, sizeof(stats),
                                                 cudaMemcpyDeviceToHost),
                                      "sample stats D2H", dev);
                    float lma = -INFINITY, lsa = 0.0f, lmg = -INFINITY, lsg = 0.0f;
                    for (int b = 0; b < kBlocks; ++b)
                    {
                        auto ra = combine(lma, lsa, stats[b * 4 + 0], stats[b * 4 + 1]);
                        lma = ra.first;
                        lsa = ra.second;
                        auto rg = combine(lmg, lsg, stats[b * 4 + 2], stats[b * 4 + 3]);
                        lmg = rg.first;
                        lsg = rg.second;
                    }
                    auto na = combine(ma, sa, lma, lsa);
                    ma = na.first;
                    sa = na.second;
                    auto ng = combine(mg, sg, lmg, lsg);
                    mg = ng.first;
                    sg = ng.second;
                };
                float ma = -INFINITY, sa = 0.0f, mg = -INFINITY, sg = 0.0f;
                if (tp_mode)
                {
                    const int half = kVocab / 2;
                    add_rank(opt.device0, tp_head_logits[0]->as<float>(), half, ma, sa, mg,
                             sg);
                    add_rank(opt.device1, tp_head_logits[1]->as<float>(), half, ma, sa, mg,
                             sg);
                }
                else
                {
                    const int dev = head_device;
                    add_rank(dev, ws(dev).head_logits, kVocab, ma, sa, mg, sg);
                }
                // Both accumulated sums are relative to their own max; rescale to a
                // common max before comparing the ratio.
                const float total = sa;
                const float gt = sg > 0.0f ? sg * std::exp((mg - ma) * inv_temp) : 0.0f;
                return {total, gt};
            };
            if (top_k > 0)
            {
                const int kk = top_k > kVocab ? kVocab : top_k;
                constexpr int kMaxGather = 1536;
                const int max_out = std::min(kMaxGather, kk + 512);
                struct TopCand
                {
                    float logit;
                    int32_t idx;
                };
                std::vector<TopCand> cands;
                cands.reserve(static_cast<size_t>(max_out) * 2);
                struct TopkSrc
                {
                    int base = 0;
                    int dev = 0;
                    const float *logits = nullptr;
                    int n = 0;
                };
                TopkSrc srcs[2];
                int nsrc = 0;
                if (tp_mode)
                {
                    const int half = kVocab / 2;
                    srcs[nsrc++] = TopkSrc{0, opt.device0, tp_head_logits[0]->as<float>(),
                                           half};
                    srcs[nsrc++] = TopkSrc{half, opt.device1, tp_head_logits[1]->as<float>(),
                                           half};
                }
                else
                {
                    const int dev = head_device;
                    srcs[nsrc++] = TopkSrc{0, dev, ws(dev).head_logits, kVocab};
                }
                // Launch on both devices first so the two select passes overlap.
                for (int si = 0; si < nsrc; ++si)
                {
                    const TopkSrc &src = srcs[si];
                    Device(src.dev).set_current();
                    uint8_t *basep = scratch_base(src.dev);
                    float *d_vals = reinterpret_cast<float *>(basep);
                    int32_t *d_idx = reinterpret_cast<int32_t *>(basep + max_out * 4);
                    int32_t *d_cnt = reinterpret_cast<int32_t *>(basep + max_out * 8);
                    cudaStream_t s = stream(src.dev).get();
                    kernels::topk_logits_select(src.logits, src.n, kk, d_vals, d_idx, d_cnt,
                                                max_out, src.dev, s);
                }
                for (int si = 0; si < nsrc; ++si)
                    stream(srcs[si].dev).synchronize();
                for (int si = 0; si < nsrc; ++si)
                {
                    const TopkSrc &src = srcs[si];
                    Device(src.dev).set_current();
                    uint8_t *basep = scratch_base(src.dev);
                    alignas(8) uint8_t hbuf[kMaxGather * 8 + 4];
                    const size_t copy_bytes = static_cast<size_t>(max_out) * 8u + 4u;
                    QWEN4_MODEL_CHECK(cudaMemcpy(hbuf, basep, copy_bytes,
                                                 cudaMemcpyDeviceToHost),
                                      "topk result D2H", src.dev);
                    const int32_t cnt = *reinterpret_cast<const int32_t *>(
                        hbuf + static_cast<size_t>(max_out) * 8u);
                    const int ncopy = (cnt > max_out) ? max_out : cnt;
                    const float *vals = reinterpret_cast<const float *>(hbuf);
                    const int32_t *idx = reinterpret_cast<const int32_t *>(
                        hbuf + static_cast<size_t>(max_out) * 4u);
                    for (int i = 0; i < ncopy; ++i)
                        cands.push_back(TopCand{vals[i], src.base + idx[i]});
                }
                if (cands.empty())
                    return last_argmax;
                std::sort(cands.begin(), cands.end(),
                          [](const TopCand &a, const TopCand &b)
                          {
                              if (a.logit != b.logit)
                                  return a.logit > b.logit;
                              return a.idx < b.idx;
                          });
                if (cands.size() > static_cast<size_t>(kk))
                    cands.resize(static_cast<size_t>(kk));
                const float max_l = cands[0].logit;
                double total = 0.0;
                std::vector<double> probs(cands.size());
                for (size_t i = 0; i < cands.size(); ++i)
                {
                    probs[i] = std::exp(static_cast<double>(cands[i].logit - max_l) * inv_temp);
                    total += probs[i];
                }
                double cumulative = 0.0;
                size_t kept = 0;
                for (; kept < probs.size(); ++kept)
                {
                    cumulative += probs[kept] / total;
                    if (cumulative >= top_p)
                    {
                        ++kept;
                        break;
                    }
                }
                if (kept == 0)
                    kept = 1;
                double kept_total = 0.0;
                for (size_t i = 0; i < kept; ++i)
                    kept_total += probs[i];
                uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z = z ^ (z >> 31);
                const double r =
                    static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) * kept_total;
                double acc = 0.0;
                for (size_t i = 0; i < kept; ++i)
                {
                    acc += probs[i];
                    if (r <= acc)
                        return cands[i].idx;
                }
                return cands[kept - 1].idx;
            }
            if (top_p >= 1.0f - 1e-6f)
            {
                auto cand = run_candidate(seed);
                return cand.idx >= 0 ? cand.idx : last_argmax;
            }
            const int max_attempts =
                std::min(128, std::max(8, static_cast<int>(std::ceil(8.0 / top_p))));
            int32_t last_idx = -1;
            for (int attempt = 0; attempt < max_attempts; ++attempt)
            {
                const uint64_t ds = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(attempt + 1);
                auto cand = run_candidate(ds);
                if (cand.idx < 0)
                    break;
                last_idx = cand.idx;
                auto masses = mass_stats(cand.logit);
                const float total = masses.first;
                const float gt = masses.second;
                if (total > 0.0f && gt < top_p * total)
                    return cand.idx;
            }
            return last_idx >= 0 ? last_idx : last_argmax;
        }

        void copy_logits(std::vector<float> &out)
        {
            if (restored_head)
            {
                out = restored_logits;
                return;
            }
            out.resize(kVocab);
            if (tp_mode)
            {
                const int dev0 = opt.device0, dev1 = opt.device1;
                stream(dev0).synchronize();
                stream(dev1).synchronize();
                const int half = kVocab / 2;
                Device(dev0).set_current();
                QWEN4_MODEL_CHECK(
                    cudaMemcpy(out.data(), tp_head_logits[0]->data(),
                               static_cast<size_t>(half) * sizeof(float), cudaMemcpyDeviceToHost),
                    "copy logits0", dev0);
                Device(dev1).set_current();
                QWEN4_MODEL_CHECK(
                    cudaMemcpy(out.data() + half, tp_head_logits[1]->data(),
                               static_cast<size_t>(half) * sizeof(float), cudaMemcpyDeviceToHost),
                    "copy logits1", dev1);
                return;
            }
            const int dev = head_device;
            stream(dev).synchronize();
            Workspace &w = ws(dev);
            Device(dev).set_current();
            QWEN4_MODEL_CHECK(cudaMemcpy(out.data(), w.head_logits, kVocab * sizeof(float),
                                         cudaMemcpyDeviceToHost),
                              "copy logits", dev);
        }
        int prefix_slot_for_dev(int dev) const
        {
            if (dev == opt.device0)
                return 0;
            if (opt.num_gpus == 2 && dev == opt.device1)
                return 1;
            return -1;
        }

        void setup_prefix_cache()
        {
            const char *env = std::getenv("QWEN4_PREFIX_CACHE");
            if (env && env[0] == '0')
                return;
            auto add = [&](int dev, const void *ptr, size_t bytes)
            {
                if (!ptr || bytes == 0)
                    return;
                PrefixSnapEntry e;
                e.dev = dev;
                e.src = const_cast<void *>(ptr);
                e.bytes = bytes;
                prefix_entries.push_back(e);
            };
            auto add_state = [&](const std::unique_ptr<LayerState> &stp)
            {
                if (!stp)
                    return;
                const LayerState &st = *stp;
                if (st.gdn_hist)
                {
                    add(st.device, st.gdn_hist->data(), st.gdn_hist->bytes());
                    add(st.device, st.gdn_state->data(), st.gdn_state->bytes());
                }
                if (st.idx_tail)
                {
                    add(st.device, st.idx_tail->data(), st.idx_tail->bytes());
                    add(st.device, st.idx_dead->data(), st.idx_dead->bytes());
                }
            };
            for (const auto &stp : tp_states)
                add_state(stp);
            for (const auto &stp : states)
                add_state(stp);
            for (const auto &kv : workspaces)
                add(kv.first, kv.second->ple_hist,
                    static_cast<size_t>(kPleHist) * kHcDim * sizeof(float));
            if (prefix_entries.empty())
                return;
            std::array<size_t, 2> totals{0, 0};
            for (auto &e : prefix_entries)
            {
                const int slot = prefix_slot_for_dev(e.dev);
                if (slot < 0)
                    continue;
                totals[static_cast<size_t>(slot)] =
                    (totals[static_cast<size_t>(slot)] + 255u) & ~static_cast<size_t>(255u);
                e.off = totals[static_cast<size_t>(slot)];
                totals[static_cast<size_t>(slot)] += e.bytes;
            }
            prefix_slot_bytes = totals;
            size_t budget = 256ull << 20;
            if (const char *mb = std::getenv("QWEN4_PREFIX_CACHE_MB"))
            {
                const int v = std::atoi(mb);
                if (v > 0)
                    budget = static_cast<size_t>(v) << 20;
            }
            const size_t worst = std::max(totals[0], totals[1]);
            int slots = 0;
            if (worst > 0)
                slots = static_cast<int>(budget / worst);
            if (const char *sc = std::getenv("QWEN4_PREFIX_CACHE_SLOTS"))
            {
                const int v = std::atoi(sc);
                if (v > 0)
                    slots = v;
            }
            slots = std::max(0, std::min(slots, 32));
            prefix_max_slots = slots;
            prefix_cache_enabled = slots > 0;
            if (opt.verbose && prefix_cache_enabled)
                std::cerr << "Qwen4: prefix cache enabled (" << slots << " slots, "
                          << (prefix_slot_bytes[0] >> 20) << "/"
                          << (prefix_slot_bytes[1] >> 20) << " MiB per GPU)\n";
        }

        bool is_geometric_checkpoint(int p) const
        {
            const int step = kernels::kPrefillChunk;
            if (p < step || (p % step) != 0)
                return false;
            const int k = p / step;
            return k > 0 && (k & (k - 1)) == 0;
        }

        void save_prefix_checkpoint(int p, bool prompt_end, bool capture_head)
        {
            if (!prefix_cache_enabled || prefix_restore_active || p <= 0 ||
                p > opt.context || static_cast<int>(all_tokens.size()) < p)
                return;
            int idx = -1;
            for (size_t i = 0; i < prefix_checkpoints.size(); ++i)
                if (prefix_checkpoints[i].pos == p)
                {
                    idx = static_cast<int>(i);
                    break;
                }
            if (idx < 0)
            {
                if (static_cast<int>(prefix_checkpoints.size()) >= prefix_max_slots)
                {
                    for (size_t i = 0; i < prefix_checkpoints.size(); ++i)
                    {
                        if (prefix_checkpoints[i].prompt_end)
                            continue;
                        if (idx < 0 ||
                            prefix_checkpoints[i].stamp <
                                prefix_checkpoints[static_cast<size_t>(idx)].stamp)
                            idx = static_cast<int>(i);
                    }
                    if (idx < 0)
                        for (size_t i = 0; i < prefix_checkpoints.size(); ++i)
                            if (idx < 0 ||
                                prefix_checkpoints[i].stamp <
                                    prefix_checkpoints[static_cast<size_t>(idx)].stamp)
                                idx = static_cast<int>(i);
                }
                if (idx < 0)
                {
                    prefix_checkpoints.emplace_back();
                    idx = static_cast<int>(prefix_checkpoints.size()) - 1;
                }
            }
            PrefixCheckpoint &cp = prefix_checkpoints[static_cast<size_t>(idx)];
            cp.pos = p;
            cp.prompt_end = prompt_end;
            cp.stamp = ++prefix_stamp;
            cp.tokens.assign(all_tokens.begin(), all_tokens.begin() + p);
            cp.has_head = false;
            cp.argmax = -1;
            cp.logits.clear();
            if (capture_head && last_argmax >= 0)
            {
                try
                {
                    std::vector<float> logits;
                    copy_logits(logits);
                    cp.logits = std::move(logits);
                    cp.argmax = last_argmax;
                    cp.has_head = cp.logits.size() == static_cast<size_t>(kVocab);
                }
                catch (...)
                {
                    cp.has_head = false;
                    cp.logits.clear();
                }
            }
            try
            {
                for (int slot = 0; slot < 2; ++slot)
                {
                    if (prefix_slot_bytes[static_cast<size_t>(slot)] == 0)
                        continue;
                    const int dev = slot == 0 ? opt.device0 : opt.device1;
                    Device(dev).set_current();
                    if (!cp.buffers[static_cast<size_t>(slot)])
                        cp.buffers[static_cast<size_t>(slot)] =
                            std::make_unique<DeviceBuffer>(
                                dev, prefix_slot_bytes[static_cast<size_t>(slot)]);
                    cudaStream_t s = stream(dev).get();
                    uint8_t *base = static_cast<uint8_t *>(
                        cp.buffers[static_cast<size_t>(slot)]->data());
                    for (const auto &e : prefix_entries)
                    {
                        if (prefix_slot_for_dev(e.dev) != slot)
                            continue;
                        QWEN4_MODEL_CHECK(
                            cudaMemcpyAsync(base + e.off, e.src, e.bytes,
                                            cudaMemcpyDeviceToDevice, s),
                            "prefix checkpoint save", dev);
                    }
                }
            }
            catch (const std::exception &e)
            {
                prefix_cache_enabled = false;
                prefix_checkpoints.clear();
                if (opt.verbose)
                    std::cerr << "Qwen4: prefix cache disabled: " << e.what() << "\n";
            }
        }

        void restore_prefix_checkpoint(PrefixCheckpoint &cp)
        {
            cp.stamp = ++prefix_stamp;
            for (int slot = 0; slot < 2; ++slot)
            {
                if (prefix_slot_bytes[static_cast<size_t>(slot)] == 0 ||
                    !cp.buffers[static_cast<size_t>(slot)])
                    continue;
                const int dev = slot == 0 ? opt.device0 : opt.device1;
                Device(dev).set_current();
                cudaStream_t s = stream(dev).get();
                QWEN4_MODEL_CHECK(cudaStreamSynchronize(s), "prefix restore sync", dev);
                const uint8_t *base = static_cast<const uint8_t *>(
                    cp.buffers[static_cast<size_t>(slot)]->data());
                for (const auto &e : prefix_entries)
                {
                    if (prefix_slot_for_dev(e.dev) != slot)
                        continue;
                    QWEN4_MODEL_CHECK(
                        cudaMemcpyAsync(e.src, base + e.off, e.bytes,
                                        cudaMemcpyDeviceToDevice, s),
                        "prefix checkpoint restore", dev);
                }
                QWEN4_MODEL_CHECK(cudaStreamSynchronize(s), "prefix restore done", dev);
            }
        }

        void replay_prefix_tokens(const std::vector<int32_t> &tokens)
        {
            if (tokens.empty())
                return;
            prefix_restore_active = true;
            try
            {
                bool use_batch = tp_mode && tokens.size() > 8;
                if (const char *bp = std::getenv("QWEN4_BATCH_PREFILL"))
                {
                    if (bp[0] == '0')
                        use_batch = false;
                    else if (bp[0] == '1' && tp_mode)
                        use_batch = true;
                }
                if (use_batch)
                {
                    prefill_tp_batch(tokens, false, false, nullptr, false, false, false);
                }
                else
                {
                    for (int32_t t : tokens)
                        (void)forward_step(t, false);
                }
            }
            catch (...)
            {
                prefix_restore_active = false;
                throw;
            }
            prefix_restore_active = false;
        }

        int prepare_prefix(const std::vector<int32_t> &tokens)
        {
            if (tokens.empty())
                return 0;
            if (!prefix_cache_enabled || all_tokens.empty())
            {
                reset();
                return 0;
            }
            const int n = static_cast<int>(tokens.size());
            const int max_lcp = std::min(n, static_cast<int>(all_tokens.size()));
            int lcp = 0;
            while (lcp < max_lcp &&
                   tokens[static_cast<size_t>(lcp)] == all_tokens[static_cast<size_t>(lcp)])
                ++lcp;
            if (lcp <= 0)
            {
                reset();
                return 0;
            }
            int best = -1;
            int best_pos = -1;
            for (size_t i = 0; i < prefix_checkpoints.size(); ++i)
            {
                const PrefixCheckpoint &cp = prefix_checkpoints[i];
                if (cp.pos <= 0 || cp.pos > lcp ||
                    static_cast<int>(cp.tokens.size()) < cp.pos)
                    continue;
                bool live_ok = true;
                for (int k = 0; k < cp.pos; ++k)
                {
                    if (cp.tokens[static_cast<size_t>(k)] !=
                        all_tokens[static_cast<size_t>(k)])
                    {
                        live_ok = false;
                        break;
                    }
                }
                if (!live_ok)
                    continue;
                const bool full = (cp.pos == n && cp.has_head);
                if (!full && cp.pos > n - 1)
                    continue;
                if (cp.pos > best_pos ||
                    (cp.pos == best_pos && best >= 0 && cp.prompt_end &&
                     !prefix_checkpoints[static_cast<size_t>(best)].prompt_end))
                {
                    best = static_cast<int>(i);
                    best_pos = cp.pos;
                }
            }
            if (best < 0)
            {
                reset();
                return 0;
            }
            PrefixCheckpoint &cp = prefix_checkpoints[static_cast<size_t>(best)];
            const bool full_reuse = (cp.pos == n && cp.has_head);
            const int target = full_reuse ? n : std::min(lcp, n - 1);
            restore_prefix_checkpoint(cp);
            all_tokens.assign(cp.tokens.begin(), cp.tokens.begin() + cp.pos);
            pos = cp.pos;
            token_hist.clear();
            for (int k = std::max(0, pos - 2); k < pos; ++k)
                token_hist.push_back(all_tokens[static_cast<size_t>(k)]);
            last_argmax = -1;
            last_logits.clear();
            restored_head = false;
            restored_logits.clear();
            mtp_prime_active = false;
            mtp_sequence_primed = false;
            if (!full_reuse)
            {
                if (target > pos)
                {
                    std::vector<int32_t> replay(tokens.begin() + pos, tokens.begin() + target);
                    replay_prefix_tokens(replay);
                }
                if (const char *dbg = std::getenv("QWEN4_PREFIX_DEBUG"))
                    if (dbg[0] == '1')
                        std::cerr << "Qwen4 prefix: reused " << target << "/" << n
                                  << " from checkpoint " << cp.pos << "\n";
                return target;
            }
            last_argmax = cp.argmax;
            restored_logits = cp.logits;
            restored_head = true;
            if (const char *dbg = std::getenv("QWEN4_PREFIX_DEBUG"))
                if (dbg[0] == '1')
                    std::cerr << "Qwen4 prefix: full reuse " << n << "\n";
            return n;
        }
    };

    // -------------------- public Model facade --------------------

    Model::Model(const Options &options) : impl_(std::make_unique<Impl>(options)) {}
    Model::~Model() = default;

    int Model::vocab_size() const { return kVocab; }
    int Model::n_layers() const { return kLayers; }
    int Model::context() const { return impl_->opt.context; }
    int Model::position() const { return impl_->pos; }

    void Model::reset()
    {
        impl_->reset();
    }

    int Model::prepare_prefix(const std::vector<int32_t> &tokens)
    {
        return impl_->prepare_prefix(tokens);
    }

    void Model::prefill(const std::vector<int32_t> &tokens, bool want_last_logits,
                        const PrefillProgressCallback &on_progress)
    {
        if (tokens.empty())
            throw std::invalid_argument("Qwen4::prefill: empty prompt");
        impl_->restored_head = false;
        impl_->restored_logits.clear();
        bool use_batch = impl_->tp_mode && tokens.size() > 8;
        if (const char *bp = std::getenv("QWEN4_BATCH_PREFILL"))
        {
            if (bp[0] == '0')
                use_batch = false;
            else if (bp[0] == '1' && impl_->tp_mode)
                use_batch = true;
        }
        bool mtp_prime = false;
        if (!impl_->opt.mtp_path.empty() && want_last_logits && impl_->pos == 0)
            mtp_prime = impl_->mtp_prime_begin(tokens);
        if (use_batch)
        {
            impl_->prefill_tp_batch(tokens, want_last_logits, false, nullptr, true, mtp_prime,
                                    true, on_progress);
            if (mtp_prime)
            {
                impl_->mtp_prime_active = false;
                impl_->stream(impl_->opt.device0).synchronize();
            }
            return;
        }
        const size_t mtp_total = tokens.size();
        for (size_t i = 0; i < tokens.size(); ++i)
        {
            const bool head = want_last_logits && (i + 1 == tokens.size());
            const int32_t res = impl_->forward_step(tokens[i], head);
            if (mtp_prime)
            {
                const int dev = impl_->opt.device0;
                Device(dev).set_current();
                const int32_t *tokptr = nullptr;
                if (i + 1 < mtp_total)
                    tokptr = impl_->mtp->tok_dev() + (i + 1);
                else
                {
                    if (res < 0)
                        fail("MTP priming needs the first generated token");
                    impl_->mtp_store_last_prompt_token(res);
                    tokptr = impl_->mtp->tok_dev() + mtp_total;
                }
                int32_t *d_out =
                    (i + 1 == mtp_total) ? impl_->mtp->draft_dev() : nullptr;
                impl_->mtp_launch_row(impl_->ws(dev).h, tokptr, static_cast<int>(i), d_out);
            }
            if (!impl_->prefix_restore_active &&
                impl_->is_geometric_checkpoint(impl_->pos))
                impl_->save_prefix_checkpoint(impl_->pos, false, false);
            if (on_progress &&
                (((i + 1) % 16 == 0) || (i + 1 == tokens.size())))
                on_progress(static_cast<int>(i + 1), static_cast<int>(tokens.size()));
        }
        if (mtp_prime)
        {
            impl_->mtp_prime_active = false;
            impl_->stream(impl_->opt.device0).synchronize();
        }
        if (!impl_->prefix_restore_active)
        {
            const bool capture_head = want_last_logits && impl_->last_argmax >= 0;
            impl_->save_prefix_checkpoint(impl_->pos, true, capture_head);
        }
    }

    int32_t Model::forward_token(int32_t token_id, bool compute_head, bool wait_head)
    {
        return impl_->forward_step(token_id, compute_head, wait_head);
    }

    std::vector<int32_t> Model::generate(const std::vector<int32_t> &prompt, int max_new)
    {
        if (prompt.empty())
            throw std::invalid_argument("Qwen4::generate: empty prompt");
        if (max_new <= 0)
            return {};
        if (!impl_->opt.mtp_path.empty() || impl_->opt.lookup)
            return generate_spec(prompt, max_new);
        const int reused = impl_->prepare_prefix(prompt);
        if (reused < static_cast<int>(prompt.size()))
        {
            std::vector<int32_t> suffix(prompt.begin() + reused, prompt.end());
            prefill(suffix, true);
        }
        std::vector<int32_t> out;
        out.reserve(static_cast<size_t>(max_new));
        int32_t token = impl_->last_argmax;
        for (int i = 0; i < max_new; ++i)
        {
            out.push_back(token);
            if (i + 1 < max_new)
                token = impl_->forward_step(token, true);
        }
        return out;
    }

    std::vector<int32_t> Model::generate_spec(const std::vector<int32_t> &prompt, int max_new,
                                              SpecStats *stats, double *prefill_seconds,
                                              double *decode_seconds)
    {
        if (prompt.empty())
            throw std::invalid_argument("Qwen4::generate_spec: empty prompt");
        if (max_new <= 0)
        {
            if (stats)
                *stats = SpecStats{};
            if (prefill_seconds)
                *prefill_seconds = 0.0;
            if (decode_seconds)
                *decode_seconds = 0.0;
            return {};
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int reused = impl_->prepare_prefix(prompt);
        if (reused < static_cast<int>(prompt.size()))
        {
            std::vector<int32_t> suffix(prompt.begin() + reused, prompt.end());
            prefill(suffix, true);
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (prefill_seconds)
            *prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
        return impl_->spec_decode_continue(max_new, stats, decode_seconds);
    }

    bool Model::can_spec_decode() const { return impl_->can_spec_decode(); }

    void Model::decode_spec_stream(int max_new,
                                   const std::function<bool(int32_t)> &on_token,
                                   SpecStats *stats)
    {
        (void)impl_->spec_decode_continue(max_new, stats, nullptr, on_token);
    }

    int32_t Model::last_argmax() const { return impl_->last_argmax; }

    int32_t Model::sample_last(float temperature, float top_p, uint64_t seed, int top_k)
    {
        return impl_->sample_last(temperature, top_p, seed, top_k);
    }

    std::vector<float> Model::copy_last_logits() const
    {
        std::vector<float> out;
        impl_->copy_logits(out);
        return out;
    }

    std::vector<int32_t> Model::history() const
    {
        return impl_->token_hist;
    }

    void Model::prefill_dump_layers(const std::vector<int32_t> &tokens, const std::string &path)
    {
        if (impl_->tp_mode)
            throw std::runtime_error("Qwen4: layer dump is only implemented in layer-split mode");
        FILE *f = std::fopen(path.c_str(), "wb");
        if (!f)
            throw std::runtime_error("Qwen4: cannot open layer dump path");
        impl_->reset();
        impl_->dump_layers_fp = f;
        try
        {
            for (int32_t t : tokens)
                (void)impl_->forward_step(t, false);
        }
        catch (...)
        {
            impl_->dump_layers_fp = nullptr;
            std::fclose(f);
            throw;
        }
        impl_->dump_layers_fp = nullptr;
        std::fclose(f);
    }

} // namespace lajilao::models::qwen4
