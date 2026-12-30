// MiniCPM-o 5.5 Thinker model: GGUF Q4_K_M loader + sm_75 forward pass.
// Equations follow Qwen3.5-MoE (HF transformers) with GGUF pre-processing:
//   - RMSNorm weights already include the +1 shift; ssm_a is -exp(A_log)
//   - GDN V heads are in tiled order (value head h uses k head h % 16)
// Reused kernels come from lajilao_qwen4 (see ./reused symlink).
#include "lajilao/models/minicpm_o/minicpm_o.hpp"
#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "lajilao/kernels/qwen4/qwen4_gdn.hpp"
#include "lajilao/kernels/qwen4/qwen4_linear.hpp"
#include "lajilao/kernels/qwen4/qwen4_misc.hpp"
#include "lajilao/kernels/qwen4/qwen4_moe.hpp"
#include "lajilao/kernels/qwen4/qwen4_quant.hpp"
#include "minicpm_o_host_dequant.hpp"
#include "minicpm_o_tp.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lajilao::models::minicpm_o
{
    namespace
    {
        namespace qk = ::lajilao::models::qwen4::kernels;
        using Q81 = ::lajilao::models::qwen4::Q81Block;

        [[noreturn]] void fail(const std::string &msg)
        {
            throw std::runtime_error("MiniCPM-o: " + msg);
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
            if (t->dims.size() != dims.size())
                fail("tensor '" + name + "' has wrong rank");
            int i = 0;
            for (int d : dims)
            {
                if (static_cast<int>(t->dims[i]) != d)
                    fail("tensor '" + name + "' dimension " + std::to_string(i) + " is " +
                         std::to_string(t->dims[i]) + ", expected " + std::to_string(d));
                ++i;
            }
            return t;
        }

        const gguf::Tensor *need_quant(const gguf::ModelIndex &idx, const std::string &name,
                                       std::initializer_list<int> dims)
        {
            const gguf::Tensor *t = need_tensor(idx, name, -1, dims);
            if (t->type != 12 && t->type != 13 && t->type != 14)
                fail("tensor '" + name + "' has unsupported quant type " +
                     std::string(gguf::quant_name(t->type)));
            return t;
        }

        int tensor_quant(const gguf::ModelIndex &idx, const std::string &name)
        {
            const gguf::Tensor *t = idx.tensor(name);
            if (!t)
                fail("missing tensor '" + name + "'");
            return static_cast<int>(t->type);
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

        struct LayerWeights
        {
            bool full_attention = false;
            int device = 0;
            Slab slab;

            const float *attn_norm = nullptr;
            const float *post_attn_norm = nullptr;

            // GDN
            const void *attn_qkv = nullptr;
            const void *attn_gate = nullptr;
            const void *ssm_beta = nullptr;
            const void *ssm_alpha = nullptr;
            const float *ssm_conv1d = nullptr;
            const float *ssm_a = nullptr;
            const float *ssm_dt = nullptr;
            const float *ssm_norm = nullptr;
            const void *ssm_out = nullptr;
            int qkv_quant = 0, gate_quant = 0, ba_quant = 0, ssm_out_quant = 0;

            // Full attention
            const void *attn_q = nullptr;
            const void *attn_k = nullptr;
            const void *attn_v = nullptr;
            const void *attn_output = nullptr;
            const float *attn_q_norm = nullptr;
            const float *attn_k_norm = nullptr;
            int q_quant = 0, k_quant = 0, v_quant = 0, o_quant = 0;

            // MoE (ffn_gate_inp is followed contiguously by ffn_gate_inp_shexp)
            const float *ffn_gate_inp = nullptr;
            const float *ffn_gate_inp_shexp = nullptr;
            const void *ffn_gate_exps = nullptr;
            const void *ffn_up_exps = nullptr;
            const void *ffn_down_exps = nullptr;
            const void *ffn_gate_shexp = nullptr;
            const void *ffn_up_shexp = nullptr;
            const void *ffn_down_shexp = nullptr;
            int gate_up_quant = 0, down_quant = 0;
            int shexp_gu_quant = 0, shexp_down_quant = 0;
        };

        struct LayerState
        {
            int device = 0;
            DeviceBuffer gdn_state; // [32][128][128] float
            DeviceBuffer gdn_hist;  // [3][8192] float
            DeviceBuffer k_cache;   // [context][2][256] float
            DeviceBuffer v_cache;   // [context][2][256] float
        };

        struct DeviceWorkspace
        {
            int device = 0;
            Stream stream;
            DeviceBuffer h;
            DeviceBuffer xnorm;
            DeviceBuffer xq;       // 64 Q81 blocks
            DeviceBuffer buf8k;    // 8192 floats
            DeviceBuffer buf4k;    // 4096 floats
            DeviceBuffer conv_out; // 8192 floats
            DeviceBuffer qn;       // 2048 floats
            DeviceBuffer kn;       // 2048 floats
            DeviceBuffer tmp_o;    // 4096 floats
            DeviceBuffer mixer;    // 4096 floats
            DeviceBuffer proj;     // 2048 floats
            DeviceBuffer ba;       // beta[32] + alpha[32]
            DeviceBuffer attn_q;   // 4096 floats
            DeviceBuffer gate_sig; // 4096 floats
            DeviceBuffer kraw;     // 512 floats
            DeviceBuffer vraw;     // 512 floats
            DeviceBuffer attn_out; // 4096 floats
            DeviceBuffer q8_4096;  // 128 Q81 blocks
            DeviceBuffer router_logits;
            DeviceBuffer ids;
            DeviceBuffer wts;
            DeviceBuffer sg;
            DeviceBuffer router_counter;
            DeviceBuffer shared_gu; // gate[512] + up[512]
            DeviceBuffer shared_out;
            DeviceBuffer moe_act_q8;
            DeviceBuffer moe_out;
            DeviceBuffer inv_freq;
            DeviceBuffer logits;
            DeviceBuffer argmax_idx;

            DeviceWorkspace(int d, bool with_logits) : device(d), stream(d)
            {
                const size_t q81 = sizeof(Q81);
                h = DeviceBuffer(d, kHidden * sizeof(float));
                xnorm = DeviceBuffer(d, kHidden * sizeof(float));
                xq = DeviceBuffer(d, 64 * q81);
                buf8k = DeviceBuffer(d, 8192 * sizeof(float));
                buf4k = DeviceBuffer(d, 4096 * sizeof(float));
                conv_out = DeviceBuffer(d, kGdnConvDim * sizeof(float));
                qn = DeviceBuffer(d, kGdnKeyDim * sizeof(float));
                kn = DeviceBuffer(d, kGdnKeyDim * sizeof(float));
                tmp_o = DeviceBuffer(d, kGdnValDim * sizeof(float));
                mixer = DeviceBuffer(d, kGdnValDim * sizeof(float));
                proj = DeviceBuffer(d, kHidden * sizeof(float));
                ba = DeviceBuffer(d, 2 * kGdnVHeads * sizeof(float));
                attn_q = DeviceBuffer(d, kHeads * kHeadDim * sizeof(float));
                gate_sig = DeviceBuffer(d, kHeads * kHeadDim * sizeof(float));
                kraw = DeviceBuffer(d, kKvHeads * kHeadDim * sizeof(float));
                vraw = DeviceBuffer(d, kKvHeads * kHeadDim * sizeof(float));
                attn_out = DeviceBuffer(d, kHeads * kHeadDim * sizeof(float));
                q8_4096 = DeviceBuffer(d, 128 * q81);
                router_logits = DeviceBuffer(d, (kExperts + 1) * sizeof(float));
                ids = DeviceBuffer(d, kTopK * sizeof(int32_t));
                wts = DeviceBuffer(d, kTopK * sizeof(float));
                sg = DeviceBuffer(d, sizeof(float));
                router_counter = DeviceBuffer(d, sizeof(int32_t));
                shared_gu = DeviceBuffer(d, 2 * kSharedFfn * sizeof(float));
                shared_out = DeviceBuffer(d, kHidden * sizeof(float));
                moe_act_q8 = DeviceBuffer(d, kTopK * (kExpertFfn / 32) * q81);
                moe_out = DeviceBuffer(d, kHidden * sizeof(float));
                inv_freq = DeviceBuffer(d, (kRopeDim / 2) * sizeof(float));
                if (with_logits)
                {
                    logits = DeviceBuffer(d, kVocab * sizeof(float));
                    argmax_idx = DeviceBuffer(d, sizeof(int32_t));
                }
            }
        };

    } // namespace

    struct Model::Impl
    {
        Options opt;
        gguf::ModelIndex idx;
        MappedFile file;
        int split_layer = 20;
        int last_device = 0;
        bool peer_ok = false;
        bool has_last_argmax = false;
        int32_t last_argmax = 0;
        int position = 0;

        std::vector<LayerWeights> layers;
        std::vector<LayerState> states;
        std::array<std::unique_ptr<DeviceWorkspace>, 2> ws;

        Slab out_slab;
        const float *output_norm = nullptr;
        const void *output_weight = nullptr;
        int output_quant = 0;

        const uint8_t *embed_base = nullptr;
        size_t embed_row_bytes = 0;
        std::vector<float> embed_host;

        DeviceWorkspace &ws_for(int device)
        {
            if (ws[0] && ws[0]->device == device)
                return *ws[0];
            if (ws[1] && ws[1]->device == device)
                return *ws[1];
            fail("no workspace for device " + std::to_string(device));
        }

        explicit Impl(const Options &options) : opt(options)
        {
            if (opt.num_gpus < 1 || opt.num_gpus > 2)
                fail("num_gpus must be 1 or 2");
            split_layer = opt.split_layer < 0 ? kLayers / 2 : opt.split_layer;
            if (split_layer < 0 || split_layer > kLayers)
                fail("split_layer out of range");
            last_device = opt.num_gpus == 2 && split_layer < kLayers ? opt.device1 : opt.device0;
            if (opt.num_gpus == 2 && opt.device0 == opt.device1)
                fail("device0 and device1 must differ");

            idx = gguf::load_gguf_index(opt.model_path);
            const auto arch = idx.text("general.architecture");
            if (!arch || *arch != "qwen35moe")
                fail("unsupported architecture (expected qwen35moe)");
            if (idx.u64("qwen35moe.block_count") != kLayers ||
                idx.u64("qwen35moe.embedding_length") != kHidden ||
                idx.u64("qwen35moe.expert_count") != kExperts ||
                idx.u64("qwen35moe.expert_used_count") != kTopK)
                fail("unexpected hyperparameters");

            file.open(opt.model_path);
            const uint8_t *base = file.data();

            constexpr int q_embed = 12;

            const gguf::Tensor *embed =
                need_tensor(idx, "token_embd.weight", q_embed, {kHidden, kVocab});
            embed_base = base + idx.payload_offset + embed->offset;
            embed_row_bytes = static_cast<size_t>(embed->num_bytes) / static_cast<size_t>(kVocab);
            embed_host.resize(kHidden);

            need_tensor(idx, "output_norm.weight", 0, {kHidden});
            need_quant(idx, "output.weight", {kHidden, kVocab});

            layers.resize(kLayers);
            states.resize(kLayers);
            for (int l = 0; l < kLayers; ++l)
            {
                const int device =
                    (opt.num_gpus == 2 && l >= split_layer) ? opt.device1 : opt.device0;
                const std::string p = "blk." + std::to_string(l) + ".";
                const bool full = ((l + 1) % 4) == 0;
                std::vector<std::string> names = {p + "attn_norm.weight",
                                                  p + "post_attention_norm.weight"};
                if (!full)
                {
                    need_quant(idx, p + "attn_qkv.weight", {kHidden, kGdnConvDim});
                    need_quant(idx, p + "attn_gate.weight", {kHidden, kGdnValDim});
                    need_quant(idx, p + "ssm_beta.weight", {kHidden, kGdnVHeads});
                    need_quant(idx, p + "ssm_alpha.weight", {kHidden, kGdnVHeads});
                    need_tensor(idx, p + "ssm_conv1d.weight", 0, {4, kGdnConvDim});
                    need_tensor(idx, p + "ssm_a", 0, {kGdnVHeads});
                    need_tensor(idx, p + "ssm_dt.bias", 0, {kGdnVHeads});
                    need_tensor(idx, p + "ssm_norm.weight", 0, {kGdnHeadDim});
                    need_quant(idx, p + "ssm_out.weight", {kGdnValDim, kHidden});
                    names.insert(names.end(),
                                 {p + "attn_qkv.weight", p + "attn_gate.weight",
                                  p + "ssm_beta.weight", p + "ssm_alpha.weight",
                                  p + "ssm_conv1d.weight", p + "ssm_a", p + "ssm_dt.bias",
                                  p + "ssm_norm.weight", p + "ssm_out.weight"});
                }
                else
                {
                    need_quant(idx, p + "attn_q.weight", {kHidden, 2 * kHeads * kHeadDim});
                    need_quant(idx, p + "attn_k.weight", {kHidden, kKvHeads * kHeadDim});
                    need_quant(idx, p + "attn_v.weight", {kHidden, kKvHeads * kHeadDim});
                    need_quant(idx, p + "attn_output.weight", {kHeads * kHeadDim, kHidden});
                    need_tensor(idx, p + "attn_q_norm.weight", 0, {kHeadDim});
                    need_tensor(idx, p + "attn_k_norm.weight", 0, {kHeadDim});
                    names.insert(names.end(),
                                 {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight",
                                  p + "attn_output.weight", p + "attn_q_norm.weight",
                                  p + "attn_k_norm.weight"});
                }
                // Keep ffn_gate_inp and ffn_gate_inp_shexp adjacent: router kernel reads
                // row 256 of the concatenated matrix as the shared-expert gate.
                need_tensor(idx, p + "ffn_gate_inp.weight", 0, {kHidden, kExperts});
                need_tensor(idx, p + "ffn_gate_inp_shexp.weight", 0, {kHidden});
                need_quant(idx, p + "ffn_gate_exps.weight", {kHidden, kExpertFfn, kExperts});
                need_quant(idx, p + "ffn_up_exps.weight", {kHidden, kExpertFfn, kExperts});
                need_quant(idx, p + "ffn_down_exps.weight", {kExpertFfn, kHidden, kExperts});
                need_quant(idx, p + "ffn_gate_shexp.weight", {kHidden, kSharedFfn});
                need_quant(idx, p + "ffn_up_shexp.weight", {kHidden, kSharedFfn});
                need_quant(idx, p + "ffn_down_shexp.weight", {kSharedFfn, kHidden});
                names.insert(names.end(),
                             {p + "ffn_gate_inp.weight", p + "ffn_gate_inp_shexp.weight",
                              p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight",
                              p + "ffn_down_exps.weight", p + "ffn_gate_shexp.weight",
                              p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight"});

                LayerWeights &lw = layers[l];
                lw.full_attention = full;
                lw.device = device;
                lw.slab = load_slab(idx, base, device, names);
                lw.attn_norm = lw.slab.get_as<float>(p + "attn_norm.weight");
                lw.post_attn_norm = lw.slab.get_as<float>(p + "post_attention_norm.weight");
                if (!full)
                {
                    lw.attn_qkv = lw.slab.get(p + "attn_qkv.weight");
                    lw.attn_gate = lw.slab.get(p + "attn_gate.weight");
                    lw.ssm_beta = lw.slab.get(p + "ssm_beta.weight");
                    lw.ssm_alpha = lw.slab.get(p + "ssm_alpha.weight");
                    lw.ssm_conv1d = lw.slab.get_as<float>(p + "ssm_conv1d.weight");
                    lw.ssm_a = lw.slab.get_as<float>(p + "ssm_a");
                    lw.ssm_dt = lw.slab.get_as<float>(p + "ssm_dt.bias");
                    lw.ssm_norm = lw.slab.get_as<float>(p + "ssm_norm.weight");
                    lw.ssm_out = lw.slab.get(p + "ssm_out.weight");
                    lw.qkv_quant = tensor_quant(idx, p + "attn_qkv.weight");
                    lw.gate_quant = tensor_quant(idx, p + "attn_gate.weight");
                    lw.ba_quant = tensor_quant(idx, p + "ssm_beta.weight");
                    lw.ssm_out_quant = tensor_quant(idx, p + "ssm_out.weight");
                    if (reinterpret_cast<const uint8_t *>(lw.ssm_alpha) !=
                        reinterpret_cast<const uint8_t *>(lw.ssm_beta) + 36864u)
                        fail("ssm_beta and ssm_alpha are not adjacent");
                }
                else
                {
                    lw.attn_q = lw.slab.get(p + "attn_q.weight");
                    lw.attn_k = lw.slab.get(p + "attn_k.weight");
                    lw.attn_v = lw.slab.get(p + "attn_v.weight");
                    lw.attn_output = lw.slab.get(p + "attn_output.weight");
                    lw.attn_q_norm = lw.slab.get_as<float>(p + "attn_q_norm.weight");
                    lw.attn_k_norm = lw.slab.get_as<float>(p + "attn_k_norm.weight");
                    lw.q_quant = tensor_quant(idx, p + "attn_q.weight");
                    lw.k_quant = tensor_quant(idx, p + "attn_k.weight");
                    lw.v_quant = tensor_quant(idx, p + "attn_v.weight");
                    lw.o_quant = tensor_quant(idx, p + "attn_output.weight");
                }
                lw.ffn_gate_inp = lw.slab.get_as<float>(p + "ffn_gate_inp.weight");
                lw.ffn_gate_inp_shexp = lw.slab.get_as<float>(p + "ffn_gate_inp_shexp.weight");
                if (reinterpret_cast<const uint8_t *>(lw.ffn_gate_inp_shexp) !=
                    reinterpret_cast<const uint8_t *>(lw.ffn_gate_inp) +
                        static_cast<size_t>(kHidden) * kExperts * sizeof(float))
                    fail("router and shared-expert gate weights are not adjacent");
                lw.ffn_gate_exps = lw.slab.get(p + "ffn_gate_exps.weight");
                lw.ffn_up_exps = lw.slab.get(p + "ffn_up_exps.weight");
                lw.ffn_down_exps = lw.slab.get(p + "ffn_down_exps.weight");
                lw.ffn_gate_shexp = lw.slab.get(p + "ffn_gate_shexp.weight");
                lw.ffn_up_shexp = lw.slab.get(p + "ffn_up_shexp.weight");
                lw.ffn_down_shexp = lw.slab.get(p + "ffn_down_shexp.weight");
                lw.gate_up_quant = tensor_quant(idx, p + "ffn_gate_exps.weight");
                lw.down_quant = tensor_quant(idx, p + "ffn_down_exps.weight");
                lw.shexp_gu_quant = tensor_quant(idx, p + "ffn_gate_shexp.weight");
                lw.shexp_down_quant = tensor_quant(idx, p + "ffn_down_shexp.weight");
                if (reinterpret_cast<const uint8_t *>(lw.ffn_up_shexp) !=
                    reinterpret_cast<const uint8_t *>(lw.ffn_gate_shexp) + 589824u)
                    fail("shared expert gate/up weights are not adjacent");

                LayerState &st = states[l];
                st.device = device;
                last_device = device;
                if (!full)
                {
                    st.gdn_state =
                        DeviceBuffer(device, static_cast<size_t>(kGdnVHeads) * kGdnHeadDim *
                                                 kGdnHeadDim * sizeof(float));
                    st.gdn_hist = DeviceBuffer(device, 3 * kGdnConvDim * sizeof(float));
                }
                else
                {
                    const size_t kv_floats =
                        static_cast<size_t>(opt.context) * kKvHeads * kHeadDim;
                    st.k_cache = DeviceBuffer(device, kv_floats * sizeof(float));
                    st.v_cache = DeviceBuffer(device, kv_floats * sizeof(float));
                }
            }

            out_slab = load_slab(idx, base, last_device,
                                 {"output_norm.weight", "output.weight"});
            output_norm = out_slab.get_as<float>("output_norm.weight");
            output_weight = out_slab.get("output.weight");
            const gguf::Tensor *ow = idx.tensor("output.weight");
            output_quant = static_cast<int>(ow->type);

            if (opt.num_gpus == 2)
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

            ws[0] = std::make_unique<DeviceWorkspace>(opt.device0,
                                                      last_device == opt.device0);
            if (opt.num_gpus == 2)
                ws[1] = std::make_unique<DeviceWorkspace>(opt.device1,
                                                          last_device == opt.device1);

            for (int i = 0; i < 2; ++i)
            {
                if (!ws[i])
                    continue;
                DeviceWorkspace &w = *ws[i];
                kernels::fill_rope_inv_freq(w.inv_freq.as<float>(), kRopeDim, kRopeTheta,
                                            w.device, w.stream.get());
                w.stream.synchronize();
            }
            reset_state();
            if (opt.verbose)
            {
                std::fprintf(stderr,
                             "MiniCPM-o loaded: layers=%d split=%d gpus=%d peer=%s "
                             "context=%d\n",
                             kLayers, split_layer, opt.num_gpus, peer_ok ? "yes" : "host",
                             opt.context);
            }
        }

        void reset_state()
        {
            for (int l = 0; l < kLayers; ++l)
            {
                if (states[l].gdn_state.data())
                {
                    DeviceWorkspace &w = ws_for(states[l].device);
                    states[l].gdn_state.memset_zero(w.stream.get());
                    states[l].gdn_hist.memset_zero(w.stream.get());
                }
            }
            for (int i = 0; i < 2; ++i)
            {
                if (!ws[i])
                    continue;
                ws[i]->router_counter.memset_zero(ws[i]->stream.get());
            }
            for (int i = 0; i < 2; ++i)
                if (ws[i])
                    ws[i]->stream.synchronize();
            position = 0;
            has_last_argmax = false;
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

        void gemv_dense(int quant, const void *w, const Q81 *xq, float *y, int K, int N,
                        int dev, cudaStream_t s)
        {
            if (quant == 12)
                kernels::gemv_q4k_fast(w, xq, y, K, N, dev, s);
            else
                qk::gemv_kquant(quant, w, xq, y, K, N, dev, s);
        }

        void forward_layer(int l, int pos)
        {
            LayerWeights &lw = layers[l];
            LayerState &st = states[l];
            DeviceWorkspace &w = ws_for(lw.device);
            const int dev = lw.device;
            cudaStream_t s = w.stream.get();
            Q81 *xq = w.xq.as<Q81>();
            Q81 *q8_4096 = w.q8_4096.as<Q81>();
            float *h = w.h.as<float>();
            float *xnorm = w.xnorm.as<float>();
            float *buf8k = w.buf8k.as<float>();
            float *buf4k = w.buf4k.as<float>();
            float *proj = w.proj.as<float>();

            kernels::rmsnorm_quant_q8_1(h, lw.attn_norm, xnorm, xq, kHidden, kEps, dev, s);

            if (!lw.full_attention)
            {
                gemv_dense(lw.qkv_quant, lw.attn_qkv, xq, buf8k, kHidden, kGdnConvDim,
                           dev, s);
                gemv_dense(lw.gate_quant, lw.attn_gate, xq, buf4k, kHidden, kGdnValDim,
                           dev, s);
                gemv_dense(lw.ba_quant, lw.ssm_beta, xq, w.ba.as<float>(), kHidden,
                           2 * kGdnVHeads, dev, s);
                qk::gdn_conv(buf8k, lw.ssm_conv1d, st.gdn_hist.as<float>(),
                             w.conv_out.as<float>(), dev, s);
                qk::gdn_prepare(w.conv_out.as<float>(), w.qn.as<float>(), w.kn.as<float>(), dev,
                                s);
                kernels::gdn_recurrence(w.qn.as<float>(), w.kn.as<float>(),
                                        w.conv_out.as<float>(), lw.ssm_a, lw.ssm_dt,
                                        w.ba.as<float>(), w.ba.as<float>() + kGdnVHeads,
                                        st.gdn_state.as<float>(), w.tmp_o.as<float>(), dev, s);
                kernels::gdn_gate_norm(w.tmp_o.as<float>(), buf4k, lw.ssm_norm,
                                       w.mixer.as<float>(), kEps, dev, s);
                qk::quantize_q8_1(w.mixer.as<float>(), q8_4096, kGdnValDim, dev, s);
                gemv_dense(lw.ssm_out_quant, lw.ssm_out, q8_4096, proj, kGdnValDim,
                           kHidden, dev, s);
                kernels::residual_rmsnorm_q8_1(h, proj, lw.post_attn_norm, xnorm, xq,
                                              kHidden, kEps, dev, s);
            }
            else
            {
                gemv_dense(lw.q_quant, lw.attn_q, xq, buf8k, kHidden,
                           2 * kHeads * kHeadDim, dev, s);
                gemv_dense(lw.k_quant, lw.attn_k, xq, w.kraw.as<float>(), kHidden,
                           kKvHeads * kHeadDim, dev, s);
                gemv_dense(lw.v_quant, lw.attn_v, xq, w.vraw.as<float>(), kHidden,
                           kKvHeads * kHeadDim, dev, s);
                kernels::attn_q_prepare(buf8k, lw.attn_q_norm, w.inv_freq.as<float>(), pos,
                                        w.attn_q.as<float>(), w.gate_sig.as<float>(), kEps,
                                        dev, s);
                kernels::attn_kv_prepare(w.kraw.as<float>(), w.vraw.as<float>(),
                                         lw.attn_k_norm, w.inv_freq.as<float>(), pos,
                                         st.k_cache.as<float>(), st.v_cache.as<float>(), kEps,
                                         dev, s);
                kernels::attn_attend(w.attn_q.as<float>(), w.gate_sig.as<float>(),
                                     st.k_cache.as<float>(), st.v_cache.as<float>(), pos,
                                     w.attn_out.as<float>(), dev, s);
                qk::quantize_q8_1(w.attn_out.as<float>(), q8_4096, kHeads * kHeadDim, dev, s);
                gemv_dense(lw.o_quant, lw.attn_output, q8_4096, proj,
                           kHeads * kHeadDim, kHidden, dev, s);
                kernels::residual_rmsnorm_q8_1(h, proj, lw.post_attn_norm, xnorm, xq,
                                              kHidden, kEps, dev, s);
            }
            qk::router_gemv_topk(lw.ffn_gate_inp, xnorm, w.router_logits.as<float>(), kHidden,
                                 kExperts + 1, w.ids.as<int32_t>(), w.wts.as<float>(),
                                 w.sg.as<float>(), w.router_counter.as<int32_t>(), dev, s);
            gemv_dense(lw.shexp_gu_quant, lw.ffn_gate_shexp, xq,
                       w.shared_gu.as<float>(), kHidden, 2 * kSharedFfn, dev, s);
            kernels::swiglu_quant_q8_1(w.shared_gu.as<float>(), q8_4096, kSharedFfn, dev, s);
            gemv_dense(lw.shexp_down_quant, lw.ffn_down_shexp, q8_4096,
                       w.shared_out.as<float>(), kSharedFfn, kHidden, dev, s);
            qk::moe_expert_gate_up(lw.gate_up_quant, lw.ffn_gate_exps, lw.ffn_up_exps, xq,
                                   w.ids.as<int32_t>(), w.moe_act_q8.as<Q81>(), dev, s, -1);
            if (lw.down_quant == 12)
                kernels::moe_expert_down_q4k(lw.ffn_down_exps, w.moe_act_q8.as<Q81>(),
                                             w.ids.as<int32_t>(), w.wts.as<float>(),
                                             w.shared_out.as<float>(), w.sg.as<float>(),
                                             w.moe_out.as<float>(), kExpertFfn, kHidden, -1, 1,
                                             dev, s);
            else
                qk::moe_expert_down(lw.down_quant, lw.ffn_down_exps, w.moe_act_q8.as<Q81>(),
                                    w.ids.as<int32_t>(), w.wts.as<float>(),
                                    w.shared_out.as<float>(), w.sg.as<float>(),
                                    w.moe_out.as<float>(), dev, s, -1, 1);
            kernels::residual_add(h, w.moe_out.as<float>(), kHidden, dev, s);
        }

        int32_t eval_head()
        {
            const int dev = last_device;
            DeviceWorkspace &w = ws_for(dev);
            cudaStream_t s = w.stream.get();
            kernels::rmsnorm_quant_q8_1(w.h.as<float>(), output_norm, w.xnorm.as<float>(),
                                        w.xq.as<Q81>(), kHidden, kEps, dev, s);
            qk::gemv_kquant(output_quant, output_weight, w.xq.as<Q81>(),
                            w.logits.as<float>(), kHidden, kVocab, dev, s);
            qk::argmax_f32(w.logits.as<float>(), kVocab, w.argmax_idx.as<int32_t>(), dev, s);
            Device(dev).set_current();
            int32_t idx_host = 0;
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(&idx_host, w.argmax_idx.as<int32_t>(),
                                               sizeof(int32_t), cudaMemcpyDeviceToHost,
                                               s));
            w.stream.synchronize();
            last_argmax = idx_host;
            has_last_argmax = true;
            return idx_host;
        }

        int32_t forward_embedding(const float *host_embedding, bool compute_head)
        {
            if (position >= opt.context)
                fail("context limit reached");
            const int first_dev = layers[0].device;
            DeviceWorkspace &first = ws_for(first_dev);
            first.h.copy_from_host(host_embedding, kHidden * sizeof(float),
                                   first.stream.get());
            int cur_dev = first_dev;
            for (int l = 0; l < kLayers; ++l)
            {
                if (layers[l].device != cur_dev)
                {
                    copy_hidden(cur_dev, layers[l].device);
                    cur_dev = layers[l].device;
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
            host_dequant::q4_k_row(embed_base + static_cast<size_t>(token_id) * embed_row_bytes,
                                   embed_host.data(), kHidden);
            return forward_embedding(embed_host.data(), compute_head);
        }
    };

    Model::Model(const Options &options)
    {
        bool use_tp = options.tensor_parallel && options.num_gpus == 2 &&
                      options.device0 != options.device1;
        if (const char *e = std::getenv("LAJILAO_MINICPM_O_NO_TP"); e && e[0] == '1')
            use_tp = false;
        if (use_tp)
        {
            use_tp = Device(options.device0).can_access_peer(options.device1) &&
                     Device(options.device1).can_access_peer(options.device0);
        }
        if (use_tp)
            tp_ = std::make_unique<TpEngine>(options);
        else
            impl_ = std::make_unique<Impl>(options);
    }
    Model::~Model() = default;

    int Model::vocab_size() const { return kVocab; }
    int Model::n_layers() const { return kLayers; }
    int Model::context() const { return tp_ ? tp_->context() : impl_->opt.context; }

    void Model::reset()
    {
        if (tp_)
            tp_->reset();
        else
            impl_->reset_state();
    }

    void Model::prefill(const std::vector<int32_t> &tokens, bool want_last_logits,
                        const PrefillProgressCallback &on_progress)
    {
        if (tp_)
        {
            tp_->prefill(tokens, want_last_logits, on_progress);
            return;
        }
        for (size_t i = 0; i < tokens.size(); ++i)
        {
            const bool last = (i + 1 == tokens.size());
            impl_->forward_token(tokens[i], want_last_logits && last);
            if (on_progress)
                on_progress(static_cast<int>(i + 1), static_cast<int>(tokens.size()));
        }
    }

    int32_t Model::forward_token(int32_t token_id, bool compute_head)
    {
        if (tp_)
            return tp_->forward_token(token_id, compute_head);
        return impl_->forward_token(token_id, compute_head);
    }

    int32_t Model::forward_embedding(const float *embedding, bool compute_head)
    {
        if (tp_)
            return tp_->forward_embedding(embedding, compute_head);
        return impl_->forward_embedding(embedding, compute_head);
    }

    std::vector<int32_t> Model::generate(const std::vector<int32_t> &prompt, int max_new)
    {
        if (tp_)
            return tp_->generate(prompt, max_new);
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
        if (tp_)
            return tp_->last_argmax();
        if (!impl_->has_last_argmax)
            fail("no logits computed yet");
        return impl_->last_argmax;
    }

    std::vector<float> Model::copy_last_logits() const
    {
        if (tp_)
            return tp_->copy_last_logits();
        DeviceWorkspace &w = impl_->ws_for(impl_->last_device);
        w.stream.synchronize();
        std::vector<float> out(kVocab);
        w.logits.copy_to_host(out.data(), out.size() * sizeof(float));
        return out;
    }

    std::vector<float> Model::copy_last_hidden() const
    {
        if (tp_)
            return tp_->copy_last_hidden();
        DeviceWorkspace &w = impl_->ws_for(impl_->last_device);
        w.stream.synchronize();
        std::vector<float> out(kHidden);
        w.xnorm.copy_to_host(out.data(), out.size() * sizeof(float));
        return out;
    }

    int Model::position() const { return tp_ ? tp_->position() : impl_->position; }

} // namespace lajilao::models::minicpm_o
