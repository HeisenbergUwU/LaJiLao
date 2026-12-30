// MiniCPM-o 5.5 Thinker: 2-rank tensor-parallel engine (P2P peer memory +
// per-layer fused allreduce). Used when both GPUs can access each other;
// otherwise Model falls back to the layer-split path in minicpm_o_model.cpp.
#include "minicpm_o_tp.hpp"

#include "lajilao/kernels/minicpm_o/minicpm_o_kernels.hpp"
#include "lajilao/kernels/qwen4/qwen4_gdn.hpp"
#include "lajilao/kernels/qwen4/qwen4_linear.hpp"
#include "lajilao/kernels/qwen4/qwen4_misc.hpp"
#include "lajilao/kernels/qwen4/qwen4_moe.hpp"
#include "lajilao/kernels/qwen4/qwen4_quant.hpp"
#include "minicpm_o_host_dequant.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

        constexpr int kHalfVocab = kVocab / 2; // 124084
        constexpr int kFlags = 2 * kLayers;    // one flag per half-layer allreduce
        constexpr int kTpSlots = 64;           // topk * (F/2 / 32) = 8 * 8

        [[noreturn]] void fail(const std::string &msg)
        {
            throw std::runtime_error("MiniCPM-o TP: " + msg);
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

        uint32_t block_bytes(uint32_t type)
        {
            const gguf::QuantSpec *spec = gguf::quant_spec(type);
            if (!spec)
                fail("unknown quant type " + std::to_string(type));
            return spec->bytes;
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
            size_t offset_of(const std::string &name) const
            {
                return static_cast<size_t>(reinterpret_cast<uint8_t *>(get(name)) -
                                           static_cast<uint8_t *>(buffer->data()));
            }
        };

        struct CopyOp
        {
            size_t dst_off = 0;
            const uint8_t *src = nullptr;
            size_t src_pitch = 0;
            size_t dst_pitch = 0;
            size_t width = 0;
            size_t height = 0;
        };

        // Collects named device-memory entries and host->device copies into one slab.
        struct SlabBuilder
        {
            int device;
            size_t cur = 0;
            std::unordered_map<std::string, size_t> offsets;
            std::vector<CopyOp> ops;

            explicit SlabBuilder(int d) : device(d) {}

            size_t add(const std::string &name, size_t bytes)
            {
                cur = (cur + 255u) & ~static_cast<size_t>(255u);
                offsets[name] = cur;
                cur += bytes;
                return offsets[name];
            }

            void copy1(size_t dst_off, const uint8_t *src, size_t bytes)
            {
                ops.push_back(CopyOp{dst_off, src, bytes, bytes, bytes, 1});
            }

            void copy2(size_t dst_off, const uint8_t *src, size_t src_pitch, size_t dst_pitch,
                       size_t width, size_t height)
            {
                ops.push_back(CopyOp{dst_off, src, src_pitch, dst_pitch, width, height});
            }

            Slab finish()
            {
                cur = (cur + 255u) & ~static_cast<size_t>(255u);
                Slab slab;
                slab.buffer = std::make_unique<DeviceBuffer>(device, cur);
                Device(device).set_current();
                for (const auto &name : offsets)
                    slab.ptrs[name.first] = static_cast<uint8_t *>(slab.buffer->data()) + name.second;
                for (const CopyOp &op : ops)
                {
                    uint8_t *dst = static_cast<uint8_t *>(slab.buffer->data()) + op.dst_off;
                    if (op.height == 1)
                    {
                        LAJILAO_CUDA_CHECK(cudaMemcpy(dst, op.src, op.width,
                                                      cudaMemcpyHostToDevice));
                    }
                    else
                    {
                        LAJILAO_CUDA_CHECK(cudaMemcpy2D(dst, op.dst_pitch, op.src, op.src_pitch,
                                                        op.width, op.height,
                                                        cudaMemcpyHostToDevice));
                    }
                }
                return slab;
            }
        };

        struct RankLayerWeights
        {
            bool full = false;
            int rank = 0;
            int device = 0;
            Slab slab;

            const float *attn_norm = nullptr;
            const float *post_attn_norm = nullptr;
            // GDN (local rank half)
            const void *attn_qkv = nullptr;
            const void *attn_gate = nullptr;
            const void *ssm_ba = nullptr;
            const float *ssm_conv1d = nullptr;
            const float *ssm_a = nullptr;
            const float *ssm_dt = nullptr;
            const float *ssm_norm = nullptr;
            const void *ssm_out = nullptr;
            int qkv_quant = 0, gate_quant = 0, ba_quant = 0, ssm_out_quant = 0;
            // Full attention (local rank half)
            const void *attn_q = nullptr;
            const void *attn_k = nullptr;
            const void *attn_v = nullptr;
            const void *attn_output = nullptr;
            const float *attn_q_norm = nullptr;
            const float *attn_k_norm = nullptr;
            int q_quant = 0, k_quant = 0, v_quant = 0, o_quant = 0;
            // MoE
            const float *ffn_gate_inp = nullptr;
            const void *ffn_gate_exps = nullptr;
            const void *ffn_up_exps = nullptr;
            const void *ffn_down_exps = nullptr;
            const void *ffn_gate_shexp = nullptr;
            const void *ffn_up_shexp = nullptr;
            const void *ffn_down_shexp = nullptr;
            int gate_up_quant = 0, down_quant = 0;
            int shexp_gu_quant = 0, shexp_down_quant = 0;
        };

        struct RankLayerState
        {
            DeviceBuffer gdn_state;
            DeviceBuffer gdn_hist;
            DeviceBuffer k_cache;
            DeviceBuffer v_cache;
        };

        struct Workspace
        {
            int device = 0;
            int rank = 0;
            Stream stream;

            DeviceBuffer h;
            DeviceBuffer xnorm;
            DeviceBuffer xq;       // 64 Q81 (hidden 2048)
            DeviceBuffer q8_mix;   // 64 Q81 (mixer/shared activation)
            DeviceBuffer buf4k;    // 4096 floats (local qkv / qraw)
            DeviceBuffer z;        // 2048 floats
            DeviceBuffer ba;       // beta[16] + alpha[16]
            DeviceBuffer conv_out; // 4096 floats
            DeviceBuffer qn;       // 1024 floats
            DeviceBuffer kn;       // 1024 floats
            DeviceBuffer tmp_o;    // 2048 floats
            DeviceBuffer q_out;    // 2048 floats
            DeviceBuffer gate_sig; // 2048 floats
            DeviceBuffer attn_out; // 2048 floats
            DeviceBuffer kraw;     // 256 floats
            DeviceBuffer vraw;     // 256 floats
            DeviceBuffer router_logits;
            DeviceBuffer ids;
            DeviceBuffer wts;
            DeviceBuffer sg;
            DeviceBuffer router_counter;
            DeviceBuffer shared_gu; // 1024 floats
            DeviceBuffer shared_out;
            DeviceBuffer moe_act_q8;
            DeviceBuffer partial; // local partial hidden [2048]
            DeviceBuffer flags;   // kFlags int32 epoch signals
            DeviceBuffer inv_freq;
            DeviceBuffer logits;  // local half vocab
            DeviceBuffer argmax_idx;
            DeviceBuffer argmax_val;
            DeviceBuffer step; // [0]=pos, [1]=epoch

            Workspace(int d, int r) : device(d), rank(r), stream(d)
            {
                const size_t q81 = sizeof(Q81);
                const size_t f4 = sizeof(float);
                h = DeviceBuffer(d, kHidden * f4);
                xnorm = DeviceBuffer(d, kHidden * f4);
                xq = DeviceBuffer(d, 64 * q81);
                q8_mix = DeviceBuffer(d, 64 * q81);
                buf4k = DeviceBuffer(d, 4096 * f4);
                z = DeviceBuffer(d, 2048 * f4);
                ba = DeviceBuffer(d, 32 * f4);
                conv_out = DeviceBuffer(d, 4096 * f4);
                qn = DeviceBuffer(d, 1024 * f4);
                kn = DeviceBuffer(d, 1024 * f4);
                tmp_o = DeviceBuffer(d, 2048 * f4);
                q_out = DeviceBuffer(d, 2048 * f4);
                gate_sig = DeviceBuffer(d, 2048 * f4);
                attn_out = DeviceBuffer(d, 2048 * f4);
                kraw = DeviceBuffer(d, 256 * f4);
                vraw = DeviceBuffer(d, 256 * f4);
                router_logits = DeviceBuffer(d, (kExperts + 1) * f4);
                ids = DeviceBuffer(d, kTopK * sizeof(int32_t));
                wts = DeviceBuffer(d, kTopK * f4);
                sg = DeviceBuffer(d, f4);
                router_counter = DeviceBuffer(d, sizeof(int32_t));
                shared_gu = DeviceBuffer(d, 2 * kSharedFfn * f4);
                shared_out = DeviceBuffer(d, kHidden * f4);
                moe_act_q8 = DeviceBuffer(d, kTpSlots * q81);
                partial = DeviceBuffer(d, kHidden * f4);
                flags = DeviceBuffer(d, kFlags * sizeof(int32_t));
                inv_freq = DeviceBuffer(d, (kRopeDim / 2) * f4);
                logits = DeviceBuffer(d, kHalfVocab * f4);
                argmax_idx = DeviceBuffer(d, sizeof(int32_t));
                argmax_val = DeviceBuffer(d, f4);
                step = DeviceBuffer(d, 2 * sizeof(int32_t));
            }
        };

    } // namespace

    struct TpEngine::Impl
    {
        Options opt;
        gguf::ModelIndex idx;
        MappedFile file;
        int context = 4096;
        int devices[2] = {0, 1};
        bool peer_ok = false;
        int position = 0;
        int epoch = 0;
        int32_t last_argmax = 0;
        bool has_last_argmax = false;

        std::vector<RankLayerWeights> layers[2];
        std::vector<RankLayerState> states[2];
        std::array<std::unique_ptr<Workspace>, 2> ws;
        Slab out_slab[2];
        const float *output_norm[2] = {nullptr, nullptr};
        const void *output_weight[2] = {nullptr, nullptr};
        int output_quant = 0;

        const uint8_t *embed_base = nullptr;
        size_t embed_row_bytes = 0;
        std::vector<float> embed_host;
        PinnedHostBuffer step_stage;
        PinnedHostBuffer embed_stage;
        std::array<GraphExec, 2> graphs;
        bool graphs_ready = false;

        Workspace &w(int r) { return *ws[r]; }

        void load_layer(int l, int r, const uint8_t *base)
        {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool full = ((l + 1) % 4) == 0;
            RankLayerWeights &lw = layers[r][l];
            lw.full = full;
            lw.rank = r;
            lw.device = devices[r];
            SlabBuilder sb(devices[r]);

            const gguf::Tensor *tn_an = need_tensor(idx, p + "attn_norm.weight", 0, {kHidden});
            const gguf::Tensor *tn_pan =
                need_tensor(idx, p + "post_attention_norm.weight", 0, {kHidden});
            const size_t an_off = sb.add("attn_norm", tn_an->num_bytes);
            sb.copy1(an_off, base + idx.payload_offset + tn_an->offset, tn_an->num_bytes);
            const size_t pan_off = sb.add("post_attn_norm", tn_pan->num_bytes);
            sb.copy1(pan_off, base + idx.payload_offset + tn_pan->offset, tn_pan->num_bytes);

            auto src = [&](const gguf::Tensor *t) -> const uint8_t *
            { return base + idx.payload_offset + t->offset; };
            auto row_bytes_of = [&](const gguf::Tensor *t, size_t total_rows) -> size_t
            { return static_cast<size_t>(t->num_bytes) / total_rows; };

            if (!full)
            {
                const gguf::Tensor *tqkv =
                    need_quant(idx, p + "attn_qkv.weight", {kHidden, 8192});
                const gguf::Tensor *tgate =
                    need_quant(idx, p + "attn_gate.weight", {kHidden, 4096});
                const gguf::Tensor *tbeta =
                    need_quant(idx, p + "ssm_beta.weight", {kHidden, 32});
                const gguf::Tensor *talpha =
                    need_quant(idx, p + "ssm_alpha.weight", {kHidden, 32});
                const gguf::Tensor *tconv =
                    need_tensor(idx, p + "ssm_conv1d.weight", 0, {4, 8192});
                const gguf::Tensor *ta = need_tensor(idx, p + "ssm_a", 0, {32});
                const gguf::Tensor *tdt = need_tensor(idx, p + "ssm_dt.bias", 0, {32});
                const gguf::Tensor *tnorm =
                    need_tensor(idx, p + "ssm_norm.weight", 0, {kGdnHeadDim});
                const gguf::Tensor *tout =
                    need_quant(idx, p + "ssm_out.weight", {4096, kHidden});

                // qkv local rows: q(1024), k(1024), v_slot0(1024), v_slot1(1024)
                const size_t qkv_rb = row_bytes_of(tqkv, 8192);
                const size_t qkv_off = sb.add("attn_qkv", 4096 * qkv_rb);
                const size_t qkv_rows[4] = {
                    static_cast<size_t>(r) * 1024, static_cast<size_t>(2048 + r * 1024),
                    static_cast<size_t>(4096 + r * 1024), static_cast<size_t>(6144 + r * 1024)};
                for (int s = 0; s < 4; ++s)
                    sb.copy1(qkv_off + static_cast<size_t>(s) * 1024 * qkv_rb,
                             src(tqkv) + qkv_rows[s] * qkv_rb, 1024 * qkv_rb);

                const size_t gate_rb = row_bytes_of(tgate, 4096);
                const size_t gate_off = sb.add("attn_gate", 2048 * gate_rb);
                sb.copy1(gate_off, src(tgate) + static_cast<size_t>(r) * 1024 * gate_rb,
                         1024 * gate_rb);
                sb.copy1(gate_off + 1024 * gate_rb,
                         src(tgate) + static_cast<size_t>(2048 + r * 1024) * gate_rb,
                         1024 * gate_rb);

                // local beta(16) + alpha(16) rows, each split into slot0/slot1 groups
                const size_t ba_rb = row_bytes_of(tbeta, 32);
                if (row_bytes_of(talpha, 32) != ba_rb)
                    fail("ssm_beta/ssm_alpha row size mismatch");
                const size_t ba_off = sb.add("ssm_ba", 32 * ba_rb);
                sb.copy1(ba_off + 0 * ba_rb, src(tbeta) + static_cast<size_t>(r) * 8 * ba_rb,
                         8 * ba_rb);
                sb.copy1(ba_off + 8 * ba_rb,
                         src(tbeta) + static_cast<size_t>(16 + r * 8) * ba_rb, 8 * ba_rb);
                sb.copy1(ba_off + 16 * ba_rb, src(talpha) + static_cast<size_t>(r) * 8 * ba_rb,
                         8 * ba_rb);
                sb.copy1(ba_off + 24 * ba_rb,
                         src(talpha) + static_cast<size_t>(16 + r * 8) * ba_rb, 8 * ba_rb);

                const size_t conv_off = sb.add("ssm_conv1d", tconv->num_bytes);
                sb.copy1(conv_off, src(tconv), tconv->num_bytes);

                const size_t a_off = sb.add("ssm_a", 16 * sizeof(float));
                sb.copy1(a_off, src(ta) + static_cast<size_t>(r) * 8 * sizeof(float),
                         8 * sizeof(float));
                sb.copy1(a_off + 8 * sizeof(float),
                         src(ta) + static_cast<size_t>(16 + r * 8) * sizeof(float),
                         8 * sizeof(float));

                const size_t dt_off = sb.add("ssm_dt", 16 * sizeof(float));
                sb.copy1(dt_off, src(tdt) + static_cast<size_t>(r) * 8 * sizeof(float),
                         8 * sizeof(float));
                sb.copy1(dt_off + 8 * sizeof(float),
                         src(tdt) + static_cast<size_t>(16 + r * 8) * sizeof(float),
                         8 * sizeof(float));

                const size_t norm_off = sb.add("ssm_norm", tnorm->num_bytes);
                sb.copy1(norm_off, src(tnorm), tnorm->num_bytes);

                // ssm_out local K=2048: two 4-block column groups per row
                const uint32_t out_bb = block_bytes(tout->type);
                const size_t out_rb = row_bytes_of(tout, kHidden);
                const size_t out_row_bytes = 8 * out_bb;
                const size_t out_off = sb.add("ssm_out", kHidden * out_row_bytes);
                sb.copy2(out_off, src(tout) + static_cast<size_t>(r) * 4 * out_bb, out_rb,
                         out_row_bytes, 4 * out_bb, kHidden);
                sb.copy2(out_off + 4 * out_bb,
                         src(tout) + static_cast<size_t>(8 + r * 4) * out_bb, out_rb,
                         out_row_bytes, 4 * out_bb, kHidden);

                lw.qkv_quant = static_cast<int>(tqkv->type);
                lw.gate_quant = static_cast<int>(tgate->type);
                lw.ba_quant = static_cast<int>(tbeta->type);
                lw.ssm_out_quant = static_cast<int>(tout->type);
            }
            else
            {
                const gguf::Tensor *tq =
                    need_quant(idx, p + "attn_q.weight", {kHidden, 2 * kHeads * kHeadDim});
                const gguf::Tensor *tk =
                    need_quant(idx, p + "attn_k.weight", {kHidden, kKvHeads * kHeadDim});
                const gguf::Tensor *tv =
                    need_quant(idx, p + "attn_v.weight", {kHidden, kKvHeads * kHeadDim});
                const gguf::Tensor *to =
                    need_quant(idx, p + "attn_output.weight", {kHeads * kHeadDim, kHidden});
                const gguf::Tensor *tqn =
                    need_tensor(idx, p + "attn_q_norm.weight", 0, {kHeadDim});
                const gguf::Tensor *tkn =
                    need_tensor(idx, p + "attn_k_norm.weight", 0, {kHeadDim});

                // local q: 8 heads * 512 rows contiguous
                const size_t q_rb = row_bytes_of(tq, 8192);
                const size_t q_off = sb.add("attn_q", 4096 * q_rb);
                sb.copy1(q_off, src(tq) + static_cast<size_t>(r) * 4096 * q_rb, 4096 * q_rb);

                const size_t k_rb = row_bytes_of(tk, 512);
                const size_t k_off = sb.add("attn_k", 256 * k_rb);
                sb.copy1(k_off, src(tk) + static_cast<size_t>(r) * 256 * k_rb, 256 * k_rb);
                const size_t v_rb = row_bytes_of(tv, 512);
                const size_t v_off = sb.add("attn_v", 256 * v_rb);
                sb.copy1(v_off, src(tv) + static_cast<size_t>(r) * 256 * v_rb, 256 * v_rb);

                const uint32_t obb = block_bytes(to->type);
                const size_t o_rb = row_bytes_of(to, kHidden);
                const size_t o_local_rb = 8 * obb;
                const size_t o_off = sb.add("attn_output", kHidden * o_local_rb);
                sb.copy2(o_off, src(to) + static_cast<size_t>(r) * 8 * obb, o_rb, o_local_rb,
                         8 * obb, kHidden);

                const size_t qn_off = sb.add("attn_q_norm", tqn->num_bytes);
                sb.copy1(qn_off, src(tqn), tqn->num_bytes);
                const size_t kn_off = sb.add("attn_k_norm", tkn->num_bytes);
                sb.copy1(kn_off, src(tkn), tkn->num_bytes);

                lw.q_quant = static_cast<int>(tq->type);
                lw.k_quant = static_cast<int>(tk->type);
                lw.v_quant = static_cast<int>(tv->type);
                lw.o_quant = static_cast<int>(to->type);
            }

            // MoE router (gate_inp + shared gate row adjacent)
            const gguf::Tensor *tgi =
                need_tensor(idx, p + "ffn_gate_inp.weight", 0, {kHidden, kExperts});
            const gguf::Tensor *tgis =
                need_tensor(idx, p + "ffn_gate_inp_shexp.weight", 0, {kHidden});
            const size_t router_off = sb.add("router", tgi->num_bytes + tgis->num_bytes);
            sb.copy1(router_off, src(tgi), tgi->num_bytes);
            sb.copy1(router_off + tgi->num_bytes, src(tgis), tgis->num_bytes);

            if (r == 0)
            {
                const gguf::Tensor *tgs =
                    need_quant(idx, p + "ffn_gate_shexp.weight", {kHidden, kSharedFfn});
                const gguf::Tensor *tus =
                    need_quant(idx, p + "ffn_up_shexp.weight", {kHidden, kSharedFfn});
                const gguf::Tensor *tds =
                    need_quant(idx, p + "ffn_down_shexp.weight", {kSharedFfn, kHidden});
                const size_t shexp_off = sb.add("shexp_gu", tgs->num_bytes + tus->num_bytes);
                sb.copy1(shexp_off, src(tgs), tgs->num_bytes);
                sb.copy1(shexp_off + tgs->num_bytes, src(tus), tus->num_bytes);
                const size_t shexp_down_off = sb.add("shexp_down", tds->num_bytes);
                sb.copy1(shexp_down_off, src(tds), tds->num_bytes);
                lw.shexp_gu_quant = static_cast<int>(tgs->type);
                lw.shexp_down_quant = static_cast<int>(tds->type);
            }

            // Routed experts split by FFN width: gate/up rows [rank*256, +256);
            // down input blocks rank 0/1.
            const gguf::Tensor *tge =
                need_quant(idx, p + "ffn_gate_exps.weight", {kHidden, kExpertFfn, kExperts});
            const gguf::Tensor *tue =
                need_quant(idx, p + "ffn_up_exps.weight", {kHidden, kExpertFfn, kExperts});
            const gguf::Tensor *tde =
                need_quant(idx, p + "ffn_down_exps.weight", {kExpertFfn, kHidden, kExperts});

            const size_t ge_rb = row_bytes_of(tge, static_cast<size_t>(kExpertFfn) * kExperts);
            const size_t ge_off = sb.add("gate_exps", static_cast<size_t>(kExperts) *
                                                            (kExpertFfn / 2) * ge_rb);
            sb.copy2(ge_off, src(tge) + static_cast<size_t>(r) * (kExpertFfn / 2) * ge_rb,
                     kExpertFfn * ge_rb, (kExpertFfn / 2) * ge_rb, (kExpertFfn / 2) * ge_rb,
                     kExperts);

            const size_t ue_rb = row_bytes_of(tue, static_cast<size_t>(kExpertFfn) * kExperts);
            const size_t ue_off = sb.add("up_exps", static_cast<size_t>(kExperts) *
                                                          (kExpertFfn / 2) * ue_rb);
            sb.copy2(ue_off, src(tue) + static_cast<size_t>(r) * (kExpertFfn / 2) * ue_rb,
                     kExpertFfn * ue_rb, (kExpertFfn / 2) * ue_rb, (kExpertFfn / 2) * ue_rb,
                     kExperts);

            const uint32_t dbb = block_bytes(tde->type);
            const size_t de_expert_bytes = static_cast<size_t>(kHidden) * 2 * dbb;
            const size_t de_local_expert = static_cast<size_t>(kHidden) * dbb;
            const size_t de_off =
                sb.add("down_exps", static_cast<size_t>(kExperts) * de_local_expert);
            for (int e = 0; e < kExperts; ++e)
            {
                sb.copy2(de_off + static_cast<size_t>(e) * de_local_expert,
                         src(tde) + static_cast<size_t>(e) * de_expert_bytes +
                             static_cast<size_t>(r) * dbb,
                         2 * dbb, dbb, dbb, kHidden);
            }
            lw.gate_up_quant = static_cast<int>(tge->type);
            lw.down_quant = static_cast<int>(tde->type);

            lw.slab = sb.finish();
            lw.attn_norm = lw.slab.get_as<float>("attn_norm");
            lw.post_attn_norm = lw.slab.get_as<float>("post_attn_norm");
            if (!full)
            {
                lw.attn_qkv = lw.slab.get("attn_qkv");
                lw.attn_gate = lw.slab.get("attn_gate");
                lw.ssm_ba = lw.slab.get("ssm_ba");
                lw.ssm_conv1d = lw.slab.get_as<float>("ssm_conv1d");
                lw.ssm_a = lw.slab.get_as<float>("ssm_a");
                lw.ssm_dt = lw.slab.get_as<float>("ssm_dt");
                lw.ssm_norm = lw.slab.get_as<float>("ssm_norm");
                lw.ssm_out = lw.slab.get("ssm_out");
            }
            else
            {
                lw.attn_q = lw.slab.get("attn_q");
                lw.attn_k = lw.slab.get("attn_k");
                lw.attn_v = lw.slab.get("attn_v");
                lw.attn_output = lw.slab.get("attn_output");
                lw.attn_q_norm = lw.slab.get_as<float>("attn_q_norm");
                lw.attn_k_norm = lw.slab.get_as<float>("attn_k_norm");
            }
            lw.ffn_gate_inp = lw.slab.get_as<float>("router");
            lw.ffn_gate_exps = lw.slab.get("gate_exps");
            lw.ffn_up_exps = lw.slab.get("up_exps");
            lw.ffn_down_exps = lw.slab.get("down_exps");
            if (r == 0)
            {
                const size_t shexp_gu_bytes =
                    static_cast<size_t>(idx.tensor(p + "ffn_gate_shexp.weight")->num_bytes);
                lw.ffn_gate_shexp = lw.slab.get("shexp_gu");
                lw.ffn_up_shexp = static_cast<const uint8_t *>(lw.ffn_gate_shexp) +
                                  shexp_gu_bytes;
                lw.ffn_down_shexp = lw.slab.get("shexp_down");
            }
        }

        void load_global(const uint8_t *base)
        {
            const gguf::Tensor *embed =
                need_tensor(idx, "token_embd.weight", 12, {kHidden, kVocab});
            embed_base = base + idx.payload_offset + embed->offset;
            embed_row_bytes = static_cast<size_t>(embed->num_bytes) / static_cast<size_t>(kVocab);
            embed_host.resize(kHidden);

            need_tensor(idx, "output_norm.weight", 0, {kHidden});
            const gguf::Tensor *ow = need_quant(idx, "output.weight", {kHidden, kVocab});
            output_quant = static_cast<int>(ow->type);
            const size_t orows = kVocab;
            const size_t o_rb = static_cast<size_t>(ow->num_bytes) / orows;
            for (int r = 0; r < 2; ++r)
            {
                SlabBuilder sb(devices[r]);
                const gguf::Tensor *on = idx.tensor("output_norm.weight");
                const size_t on_off = sb.add("output_norm", on->num_bytes);
                sb.copy1(on_off, base + idx.payload_offset + on->offset, on->num_bytes);
                const size_t ow_off = sb.add("output", static_cast<size_t>(kHalfVocab) * o_rb);
                sb.copy1(ow_off,
                         base + idx.payload_offset + ow->offset +
                             static_cast<size_t>(r) * kHalfVocab * o_rb,
                         static_cast<size_t>(kHalfVocab) * o_rb);
                out_slab[r] = sb.finish();
                output_norm[r] = out_slab[r].get_as<float>("output_norm");
                output_weight[r] = out_slab[r].get("output");
            }
        }

        explicit Impl(const Options &options)
            : opt(options), step_stage(2 * sizeof(int32_t)),
              embed_stage(kHidden * sizeof(float))
        {
            if (opt.num_gpus != 2 || opt.device0 == opt.device1)
                fail("TP requires two devices");
            context = opt.context;
            devices[0] = opt.device0;
            devices[1] = opt.device1;
            const bool a = Device(devices[0]).can_access_peer(devices[1]);
            const bool b = Device(devices[1]).can_access_peer(devices[0]);
            if (!a || !b)
                fail("P2P unavailable");
            if (!Device(devices[0]).enable_peer_access(devices[1]) ||
                !Device(devices[1]).enable_peer_access(devices[0]))
                fail("failed to enable peer access");
            peer_ok = true;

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

            for (int r = 0; r < 2; ++r)
            {
                layers[r].resize(kLayers);
                states[r].resize(kLayers);
                for (int l = 0; l < kLayers; ++l)
                    load_layer(l, r, base);
            }
            load_global(base);

            for (int r = 0; r < 2; ++r)
            {
                ws[r] = std::make_unique<Workspace>(devices[r], r);
                Workspace &wr = *ws[r];
                kernels::fill_rope_inv_freq(wr.inv_freq.as<float>(), kRopeDim, kRopeTheta,
                                            devices[r], wr.stream.get());
                wr.flags.memset_zero(wr.stream.get());
                wr.router_counter.memset_zero(wr.stream.get());
                for (int l = 0; l < kLayers; ++l)
                {
                    RankLayerState &st = states[r][l];
                    if (((l + 1) % 4) == 0)
                    {
                        const size_t cache_n =
                            static_cast<size_t>(context) * kHeadDim;
                        st.k_cache = DeviceBuffer(devices[r], cache_n * sizeof(float));
                        st.v_cache = DeviceBuffer(devices[r], cache_n * sizeof(float));
                    }
                    else
                    {
                        st.gdn_state = DeviceBuffer(
                            devices[r],
                            16 * kGdnHeadDim * kGdnHeadDim * sizeof(float));
                        st.gdn_hist = DeviceBuffer(devices[r], 3 * 4096 * sizeof(float));
                    }
                }
                wr.stream.synchronize();
            }
            reset();
            try
            {
                if (std::getenv("LAJILAO_MINICPM_O_NO_GRAPH") == nullptr ||
                    std::getenv("LAJILAO_MINICPM_O_NO_GRAPH")[0] == '\0')
                    capture_graphs();
            }
            catch (const std::exception &e)
            {
                graphs_ready = false;
                if (opt.verbose)
                    std::fprintf(stderr, "MiniCPM-o TP: graph capture unavailable (%s); eager mode\n",
                                 e.what());
            }
            if (opt.verbose)
                std::fprintf(stderr, "MiniCPM-o TP loaded: 2 ranks, peer=yes, context=%d\n",
                             context);
        }

        void gemv_dense(int quant, const void *weights, const Q81 *xq_in, float *y, int K, int N,
                        int dev, cudaStream_t s)
        {
            if (quant == 12)
                kernels::gemv_q4k_fast(weights, xq_in, y, K, N, dev, s);
            else
                qk::gemv_kquant(quant, weights, xq_in, y, K, N, dev, s);
        }

        void reset()
        {
            for (int r = 0; r < 2; ++r)
            {
                Workspace &wr = w(r);
                for (int l = 0; l < kLayers; ++l)
                {
                    RankLayerState &st = states[r][l];
                    if (st.gdn_state.data())
                    {
                        st.gdn_state.memset_zero(wr.stream.get());
                        st.gdn_hist.memset_zero(wr.stream.get());
                    }
                }
                wr.flags.memset_zero(wr.stream.get());
                wr.router_counter.memset_zero(wr.stream.get());
            }
            for (int r = 0; r < 2; ++r)
                w(r).stream.synchronize();
            position = 0;
            epoch = 0;
            has_last_argmax = false;
        }

        void mixer_half(int l, int r)
        {
            RankLayerWeights &lw = layers[r][l];
            RankLayerState &st = states[r][l];
            Workspace &wr = w(r);
            const int dev = devices[r];
            cudaStream_t s = wr.stream.get();
            Q81 *xq = wr.xq.as<Q81>();
            Q81 *q8 = wr.q8_mix.as<Q81>();

            if (!lw.full)
            {
                // GDN local half: qkv(q1024,k1024,v1024,v1024), gate local 2048 rows
                gemv_dense(lw.qkv_quant, lw.attn_qkv, xq, wr.buf4k.as<float>(), kHidden, 4096,
                           dev, s);
                gemv_dense(lw.gate_quant, lw.attn_gate, xq, wr.z.as<float>(), kHidden, 2048,
                           dev, s);
                gemv_dense(lw.ba_quant, lw.ssm_ba, xq, wr.ba.as<float>(), kHidden, 32, dev, s);
                qk::gdn_conv_tp(wr.buf4k.as<float>(), lw.ssm_conv1d, st.gdn_hist.as<float>(),
                                wr.conv_out.as<float>(), wr.qn.as<float>(), wr.kn.as<float>(), r,
                                dev, s);
                kernels::gdn_recurrence_tp(wr.qn.as<float>(), wr.kn.as<float>(),
                                           wr.conv_out.as<float>(), lw.ssm_a, lw.ssm_dt,
                                           wr.ba.as<float>(), wr.ba.as<float>() + 16,
                                           st.gdn_state.as<float>(), wr.tmp_o.as<float>(), dev,
                                           s);
                kernels::gdn_gate_norm_tp(wr.tmp_o.as<float>(), wr.z.as<float>(), lw.ssm_norm,
                                          wr.attn_out.as<float>(), kEps, dev, s);
                qk::quantize_q8_1(wr.attn_out.as<float>(), q8, 2048, dev, s);
                gemv_dense(lw.ssm_out_quant, lw.ssm_out, q8, wr.partial.as<float>(), 2048,
                           kHidden, dev, s);
            }
            else
            {
                gemv_dense(lw.q_quant, lw.attn_q, xq, wr.buf4k.as<float>(), kHidden, 4096, dev,
                           s);
                gemv_dense(lw.k_quant, lw.attn_k, xq, wr.kraw.as<float>(), kHidden, kHeadDim,
                           dev, s);
                gemv_dense(lw.v_quant, lw.attn_v, xq, wr.vraw.as<float>(), kHidden, kHeadDim,
                           dev, s);
                const int32_t *pos_dev = wr.step.as<int32_t>();
                kernels::attn_q_prepare_tp(wr.buf4k.as<float>(), lw.attn_q_norm,
                                           wr.inv_freq.as<float>(), pos_dev,
                                           wr.q_out.as<float>(), wr.gate_sig.as<float>(), kEps,
                                           dev, s);
                kernels::attn_kv_prepare_tp(wr.kraw.as<float>(), wr.vraw.as<float>(),
                                            lw.attn_k_norm, wr.inv_freq.as<float>(), pos_dev,
                                            st.k_cache.as<float>(), st.v_cache.as<float>(),
                                            kEps, dev, s);
                kernels::attn_attend_tp(wr.q_out.as<float>(), wr.gate_sig.as<float>(),
                                        st.k_cache.as<float>(), st.v_cache.as<float>(), pos_dev,
                                        wr.attn_out.as<float>(), dev, s);
                qk::quantize_q8_1(wr.attn_out.as<float>(), q8, 2048, dev, s);
                gemv_dense(lw.o_quant, lw.attn_output, q8, wr.partial.as<float>(), 2048,
                           kHidden, dev, s);
            }
        }

        void moe_half(int l, int r)
        {
            RankLayerWeights &lw = layers[r][l];
            Workspace &wr = w(r);
            const int dev = devices[r];
            cudaStream_t s = wr.stream.get();
            Q81 *xq = wr.xq.as<Q81>();
            Q81 *q8 = wr.q8_mix.as<Q81>();

            qk::router_gemv_topk(lw.ffn_gate_inp, wr.xnorm.as<float>(),
                                 wr.router_logits.as<float>(), kHidden, kExperts + 1,
                                 wr.ids.as<int32_t>(), wr.wts.as<float>(), wr.sg.as<float>(),
                                 wr.router_counter.as<int32_t>(), dev, s);
            if (r == 0)
            {
                gemv_dense(lw.shexp_gu_quant, lw.ffn_gate_shexp, xq,
                           wr.shared_gu.as<float>(), kHidden, 2 * kSharedFfn, dev, s);
                kernels::swiglu_quant_q8_1(wr.shared_gu.as<float>(), q8, kSharedFfn, dev, s);
                gemv_dense(lw.shexp_down_quant, lw.ffn_down_shexp, q8,
                           wr.shared_out.as<float>(), kSharedFfn, kHidden, dev, s);
            }
            qk::moe_expert_gate_up(lw.gate_up_quant, lw.ffn_gate_exps, lw.ffn_up_exps, xq,
                                   wr.ids.as<int32_t>(), wr.moe_act_q8.as<Q81>(), dev, s, r);
            if (lw.down_quant == 12)
                kernels::moe_expert_down_q4k(lw.ffn_down_exps, wr.moe_act_q8.as<Q81>(),
                                             wr.ids.as<int32_t>(), wr.wts.as<float>(),
                                             wr.shared_out.as<float>(), wr.sg.as<float>(),
                                             wr.partial.as<float>(), kExpertFfn, kHidden, r,
                                             r == 0 ? 1 : 0, dev, s);
            else
                qk::moe_expert_down(lw.down_quant, lw.ffn_down_exps, wr.moe_act_q8.as<Q81>(),
                                    wr.ids.as<int32_t>(), wr.wts.as<float>(),
                                    wr.shared_out.as<float>(), wr.sg.as<float>(),
                                    wr.partial.as<float>(), dev, s, r, r == 0 ? 1 : 0);
        }

        void launch_layer_rank(int l, int r)
        {
            const int32_t *epoch_dev = w(r).step.as<int32_t>() + 1;
            const int slot_mix = 2 * l;
            const int slot_moe = 2 * l + 1;
            mixer_half(l, r);
            kernels::tp_signal_flag(w(r).flags.as<int32_t>() + slot_mix, epoch_dev,
                                    devices[r], w(r).stream.get());
            {
                Workspace &wr = w(r);
                const Workspace &wp = w(1 - r);
                const float *p0 = (r == 0)
                                      ? wr.partial.as<float>()
                                      : static_cast<const float *>(wp.partial.as<float>());
                const float *p1 = (r == 0)
                                      ? static_cast<const float *>(wp.partial.as<float>())
                                      : wr.partial.as<float>();
                const int32_t *peer_flag = wp.flags.as<int32_t>() + slot_mix;
                kernels::tp_allreduce_residual_rmsnorm_q8_1(
                    wr.h.as<float>(), p0, p1, layers[r][l].post_attn_norm,
                    wr.xnorm.as<float>(), wr.xq.as<Q81>(), peer_flag, epoch_dev, kHidden, kEps,
                    devices[r], wr.stream.get());
            }
            moe_half(l, r);
            kernels::tp_signal_flag(w(r).flags.as<int32_t>() + slot_moe, epoch_dev, devices[r],
                                    w(r).stream.get());
            {
                Workspace &wr = w(r);
                const Workspace &wp = w(1 - r);
                const float *p0 = (r == 0)
                                      ? wr.partial.as<float>()
                                      : static_cast<const float *>(wp.partial.as<float>());
                const float *p1 = (r == 0)
                                      ? static_cast<const float *>(wp.partial.as<float>())
                                      : wr.partial.as<float>();
                const int32_t *peer_flag = wp.flags.as<int32_t>() + slot_moe;
                if (l + 1 < kLayers)
                {
                    kernels::tp_allreduce_residual_rmsnorm_q8_1(
                        wr.h.as<float>(), p0, p1, layers[r][l + 1].attn_norm,
                        wr.xnorm.as<float>(), wr.xq.as<Q81>(), peer_flag, epoch_dev, kHidden,
                        kEps, devices[r], wr.stream.get());
                }
                else
                {
                    kernels::tp_allreduce_residual(wr.h.as<float>(), p0, p1, peer_flag,
                                                   epoch_dev, kHidden, devices[r],
                                                   wr.stream.get());
                }
            }
        }

        void launch_layer_pair(int l)
        {
            const int slot_mix = 2 * l;
            const int slot_moe = 2 * l + 1;
            for (int r = 0; r < 2; ++r)
                mixer_half(l, r);
            for (int r = 0; r < 2; ++r)
                kernels::tp_signal_flag(w(r).flags.as<int32_t>() + slot_mix,
                                        w(r).step.as<int32_t>() + 1, devices[r],
                                        w(r).stream.get());
            for (int r = 0; r < 2; ++r)
            {
                Workspace &wr = w(r);
                const Workspace &wp = w(1 - r);
                const float *p0 = (r == 0)
                                      ? wr.partial.as<float>()
                                      : static_cast<const float *>(wp.partial.as<float>());
                const float *p1 = (r == 0)
                                      ? static_cast<const float *>(wp.partial.as<float>())
                                      : wr.partial.as<float>();
                const int32_t *peer_flag = wp.flags.as<int32_t>() + slot_mix;
                kernels::tp_allreduce_residual_rmsnorm_q8_1(
                    wr.h.as<float>(), p0, p1, layers[r][l].post_attn_norm,
                    wr.xnorm.as<float>(), wr.xq.as<Q81>(), peer_flag,
                    wr.step.as<int32_t>() + 1, kHidden, kEps, devices[r], wr.stream.get());
            }
            for (int r = 0; r < 2; ++r)
                moe_half(l, r);
            for (int r = 0; r < 2; ++r)
                kernels::tp_signal_flag(w(r).flags.as<int32_t>() + slot_moe,
                                        w(r).step.as<int32_t>() + 1, devices[r],
                                        w(r).stream.get());
            for (int r = 0; r < 2; ++r)
            {
                Workspace &wr = w(r);
                const Workspace &wp = w(1 - r);
                const float *p0 = (r == 0)
                                      ? wr.partial.as<float>()
                                      : static_cast<const float *>(wp.partial.as<float>());
                const float *p1 = (r == 0)
                                      ? static_cast<const float *>(wp.partial.as<float>())
                                      : wr.partial.as<float>();
                const int32_t *peer_flag = wp.flags.as<int32_t>() + slot_moe;
                if (l + 1 < kLayers)
                {
                    kernels::tp_allreduce_residual_rmsnorm_q8_1(
                        wr.h.as<float>(), p0, p1, layers[r][l + 1].attn_norm,
                        wr.xnorm.as<float>(), wr.xq.as<Q81>(), peer_flag,
                        wr.step.as<int32_t>() + 1, kHidden, kEps, devices[r],
                        wr.stream.get());
                }
                else
                {
                    kernels::tp_allreduce_residual(wr.h.as<float>(), p0, p1, peer_flag,
                                                   wr.step.as<int32_t>() + 1, kHidden,
                                                   devices[r], wr.stream.get());
                }
            }
        }

        void launch_layers(int r)
        {
            for (int l = 0; l < kLayers; ++l)
                launch_layer_rank(l, r);
        }

        void capture_graphs()
        {
            for (int r = 0; r < 2; ++r)
            {
                Device(devices[r]).set_current();
                cudaStream_t s = w(r).stream.get();
                graphs[r].begin_capture(s);
                launch_layers(r);
                graphs[r].end_capture(s, devices[r]);
            }
            graphs_ready = true;
        }

        void launch_head(int r)
        {
            Workspace &wr = w(r);
            kernels::rmsnorm_quant_q8_1(wr.h.as<float>(), output_norm[r], wr.xnorm.as<float>(),
                                        wr.xq.as<Q81>(), kHidden, kEps, devices[r],
                                        wr.stream.get());
            gemv_dense(output_quant, output_weight[r], wr.xq.as<Q81>(), wr.logits.as<float>(),
                       kHidden, kHalfVocab, devices[r], wr.stream.get());
            qk::argmax_f32_val(wr.logits.as<float>(), kHalfVocab, wr.argmax_idx.as<int32_t>(),
                               wr.argmax_val.as<float>(), devices[r], wr.stream.get());
        }

        int32_t forward_embedding(const float *host_embedding, bool compute_head)
        {
            if (position >= context)
                fail("context limit reached");
            const float *embed_ptr = host_embedding;
            ++epoch;
            int32_t *step_vals = static_cast<int32_t *>(step_stage.data());
            step_vals[0] = position;
            step_vals[1] = epoch;
            for (int r = 0; r < 2; ++r)
            {
                Workspace &wr = w(r);
                wr.step.copy_from_host(step_vals, 2 * sizeof(int32_t), wr.stream.get());
                wr.h.copy_from_host(embed_ptr, kHidden * sizeof(float), wr.stream.get());
                kernels::rmsnorm_quant_q8_1(wr.h.as<float>(), layers[r][0].attn_norm,
                                            wr.xnorm.as<float>(), wr.xq.as<Q81>(), kHidden, kEps,
                                            devices[r], wr.stream.get());
            }
            if (graphs_ready)
            {
                for (int r = 0; r < 2; ++r)
                {
                    Device(devices[r]).set_current();
                    graphs[r].launch(w(r).stream.get());
                }
            }
            else
            {
                for (int l = 0; l < kLayers; ++l)
                {
                    launch_layer_pair(l);
                }
            }
            int32_t result = -1;
            if (!compute_head)
            {
                // Non-head steps (prefill) keep the pinned staging buffers alive
                // until their async copies have executed.
                for (int r = 0; r < 2; ++r)
                    w(r).stream.synchronize();
            }
            if (compute_head)
            {
                for (int r = 0; r < 2; ++r)
                    launch_head(r);
                float vals[2] = {0.0f, 0.0f};
                int32_t idxs[2] = {0, 0};
                for (int r = 0; r < 2; ++r)
                {
                    Workspace &wr = w(r);
                    wr.stream.synchronize();
                    Device(devices[r]).set_current();
                    LAJILAO_CUDA_CHECK(cudaMemcpy(&idxs[r], wr.argmax_idx.data(),
                                                  sizeof(int32_t), cudaMemcpyDeviceToHost));
                    LAJILAO_CUDA_CHECK(cudaMemcpy(&vals[r], wr.argmax_val.data(), sizeof(float),
                                                  cudaMemcpyDeviceToHost));
                }
                if (vals[0] >= vals[1])
                    result = idxs[0];
                else
                    result = kHalfVocab + idxs[1];
                last_argmax = result;
                has_last_argmax = true;
            }
            ++position;
            return result;
        }

        int32_t forward_token(int32_t token_id, bool compute_head)
        {
            if (token_id < 0 || token_id >= kVocab)
                fail("token id out of range");
            embed_host.resize(kHidden);
            host_dequant::q4_k_row(embed_base + static_cast<size_t>(token_id) * embed_row_bytes,
                                   embed_host.data(), kHidden);
            return forward_embedding(embed_host.data(), compute_head);
        }
    };

    TpEngine::TpEngine(const Options &options)
        : impl_(std::make_unique<Impl>(options))
    {
    }
    TpEngine::~TpEngine() = default;

    int TpEngine::vocab_size() const { return kVocab; }
    int TpEngine::n_layers() const { return kLayers; }
    int TpEngine::context() const { return impl_->context; }
    void TpEngine::reset() { impl_->reset(); }
    void TpEngine::prefill(const std::vector<int32_t> &tokens, bool want_last_logits,
                           const PrefillProgressCallback &on_progress)
    {
        for (size_t i = 0; i < tokens.size(); ++i)
        {
            const bool last = (i + 1 == tokens.size());
            impl_->forward_token(tokens[i], want_last_logits && last);
            if (on_progress)
                on_progress(static_cast<int>(i + 1), static_cast<int>(tokens.size()));
        }
    }
    int32_t TpEngine::forward_token(int32_t token_id, bool compute_head)
    {
        return impl_->forward_token(token_id, compute_head);
    }
    int32_t TpEngine::forward_embedding(const float *embedding, bool compute_head)
    {
        return impl_->forward_embedding(embedding, compute_head);
    }
    std::vector<int32_t> TpEngine::generate(const std::vector<int32_t> &prompt, int max_new)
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
    int32_t TpEngine::last_argmax() const
    {
        if (!impl_->has_last_argmax)
            throw std::runtime_error("MiniCPM-o TP: no logits computed yet");
        return impl_->last_argmax;
    }
    std::vector<float> TpEngine::copy_last_logits() const
    {
        std::vector<float> out(kVocab);
        for (int r = 0; r < 2; ++r)
        {
            Workspace &wr = *impl_->ws[r];
            wr.stream.synchronize();
            wr.logits.copy_to_host(out.data() + static_cast<size_t>(r) * kHalfVocab,
                                   static_cast<size_t>(kHalfVocab) * sizeof(float));
        }
        return out;
    }
    std::vector<float> TpEngine::copy_last_hidden() const
    {
        Workspace &wr = *impl_->ws[0];
        wr.stream.synchronize();
        std::vector<float> out(kHidden);
        wr.xnorm.copy_to_host(out.data(), out.size() * sizeof(float));
        return out;
    }
    int TpEngine::position() const { return impl_->position; }
} // namespace lajilao::models::minicpm_o
