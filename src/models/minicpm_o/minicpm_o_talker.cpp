// MiniCPM-o 5.5 Talker implementation (pure C++17/CUDA, sm_75).
// Weight loading follows the official llama.cpp-omni layout: GGUF linear
// tensors are row-major [out, in] (dims[0] = in, dims[1] = out). All matvec
// kernels read F16 weights and accumulate in FP32.
#include "lajilao/models/minicpm_o/minicpm_o_talker.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lajilao::models::minicpm_o
{
    namespace talker_kernels
    {
        void gemv_f16(const void *w_f16, const float *x, const float *bias, float *y, int K, int N,
                      bool relu, int device, cudaStream_t stream);
        void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int device,
                         cudaStream_t stream);
        void l2norm_inplace(float *x, int n, float eps, int device, cudaStream_t stream);
        void silu_mul(const float *gate, const float *up, float *out, int n, int device,
                      cudaStream_t stream);
        void residual_add(float *h, const float *x, int n, int device, cudaStream_t stream);
        void embed_f16_row(const void *table_f16, int32_t id, const float *add, float *out,
                           int dim, int device, cudaStream_t stream);
        void rope_qk(float *q, float *k, int pos, const float *inv_freq, int heads, int head_dim,
                     int device, cudaStream_t stream);
        void store_kv(float *k_base, float *v_base, const float *k, const float *v, int pos,
                      int heads, int head_dim, int capacity, int device, cudaStream_t stream);
        void attention(const float *q, const float *k_base, const float *v_base, int pos,
                       int heads, int head_dim, int capacity, float scale, float *out, int device,
                       cudaStream_t stream);
        void grow_kv(const float *old_k, const float *old_v, float *new_k, float *new_v,
                     int layers, int heads, int old_cap, int new_cap, int head_dim, int device,
                     cudaStream_t stream);
    } // namespace talker_kernels

    namespace
    {
        using namespace talker_constants;

        constexpr int kGgmlF32 = 0;
        constexpr int kGgmlF16 = 1;

        [[noreturn]] void fail(const std::string &msg)
        {
            throw std::runtime_error("MiniCPM-o Talker: " + msg);
        }

        struct TensorRef
        {
            void *ptr = nullptr;
            uint32_t type = 0;
            std::vector<uint64_t> dims;
        };

        using TensorMap = std::unordered_map<std::string, TensorRef>;

        TensorMap load_gguf_slab(const std::string &path, int device, DeviceBuffer &slab)
        {
            MappedFile mapped(path);
            std::string tag = "file '" + path + "'";
            try
            {
                gguf::ModelIndex idx = gguf::load_gguf_index(path);
                std::vector<size_t> offsets(idx.tensors.size(), 0);
                size_t total = 0;
                for (size_t i = 0; i < idx.tensors.size(); ++i)
                {
                    const gguf::Tensor &t = idx.tensors[i];
                    if (t.type != kGgmlF32 && t.type != kGgmlF16)
                        fail("unsupported tensor type for '" + t.name + "' in " + tag + " (" +
                             std::string(gguf::quant_name(t.type)) + ")");
                    total = (total + 255u) & ~static_cast<size_t>(255u);
                    offsets[i] = total;
                    total += static_cast<size_t>(t.num_bytes);
                }
                total = (total + 255u) & ~static_cast<size_t>(255u);
                Device(device).set_current();
                slab = DeviceBuffer(device, total);
                TensorMap out;
                uint8_t *slab_base = static_cast<uint8_t *>(slab.data());
                const uint8_t *file_base = mapped.data();
                if (!file_base || idx.payload_offset > idx.file_size)
                    fail("corrupt mmap payload for " + tag);
                for (size_t i = 0; i < idx.tensors.size(); ++i)
                {
                    const gguf::Tensor &t = idx.tensors[i];
                    if (t.offset > idx.file_size - idx.payload_offset ||
                        t.num_bytes > idx.file_size - idx.payload_offset - t.offset)
                        fail("tensor '" + t.name + "' exceeds " + tag);
                    uint8_t *dst = slab_base + offsets[i];
                    const uint8_t *src = file_base + idx.payload_offset + t.offset;
                    constexpr size_t kChunk = 8u << 20;
                    size_t done = 0;
                    while (done < static_cast<size_t>(t.num_bytes))
                    {
                        const size_t n = std::min(kChunk, static_cast<size_t>(t.num_bytes) - done);
                        LAJILAO_CUDA_CHECK(cudaMemcpy(dst + done, src + done, n,
                                                      cudaMemcpyHostToDevice));
                        done += n;
                    }
                    TensorRef ref;
                    ref.ptr = dst;
                    ref.type = t.type;
                    ref.dims = t.dims;
                    out.emplace(t.name, std::move(ref));
                }
                return out;
            }
            catch (const std::exception &e)
            {
                if (dynamic_cast<const gguf::Error *>(&e))
                    fail("failed to parse " + tag + ": " + e.what());
                throw;
            }
        }

        const TensorRef &require_tensor(const TensorMap &map, const std::string &name,
                                        uint32_t type, std::initializer_list<uint64_t> dims)
        {
            const auto it = map.find(name);
            if (it == map.end())
                fail("missing tensor '" + name + "'");
            if (it->second.type != type)
                fail("tensor '" + name + "' has wrong type");
            if (it->second.dims.size() != dims.size())
                fail("tensor '" + name + "' has wrong rank");
            size_t i = 0;
            for (uint64_t d : dims)
            {
                if (it->second.dims[i] != d)
                    fail("tensor '" + name + "' has wrong shape at dim " + std::to_string(i));
                ++i;
            }
            return it->second;
        }
    } // namespace

    struct Talker::Impl
    {
        struct LayerWeights
        {
            const float *attn_norm = nullptr;
            const float *ffn_norm = nullptr;
            const void *attn_q = nullptr;
            const void *attn_k = nullptr;
            const void *attn_v = nullptr;
            const void *attn_o = nullptr;
            const void *ffn_gate = nullptr;
            const void *ffn_up = nullptr;
            const void *ffn_down = nullptr;
        };

        int device_ = 0;
        Stream stream_;
        DeviceBuffer tts_slab_;
        DeviceBuffer proj_slab_;
        TensorMap tts_tensors_;
        TensorMap proj_tensors_;

        LayerWeights layers_[kLayers];
        const float *output_norm_ = nullptr;
        const void *emb_text_ = nullptr;
        const void *emb_code_ = nullptr;
        const void *head_code_ = nullptr;
        const void *proj_l1_w_ = nullptr;
        const float *proj_l1_b_ = nullptr;
        const void *proj_l2_w_ = nullptr;
        const float *proj_l2_b_ = nullptr;

        DeviceBuffer inv_freq_;
        DeviceBuffer kv_k_;
        DeviceBuffer kv_v_;
        DeviceBuffer h_;
        DeviceBuffer xn_;
        DeviceBuffer q_;
        DeviceBuffer k_;
        DeviceBuffer v_;
        DeviceBuffer attn_out_;
        DeviceBuffer delta_;
        DeviceBuffer gate_;
        DeviceBuffer up_;
        DeviceBuffer mid_;
        DeviceBuffer final_h_;
        DeviceBuffer logits_;
        DeviceBuffer proj_x_;
        DeviceBuffer proj_tmp_;
        DeviceBuffer proj_out_;

        int kv_capacity_ = 0;
        int position_ = 0;
        std::mt19937 rng_{1234u};

        Impl(const std::string &tts_gguf, const std::string &projector_gguf, int device)
            : device_(device), stream_(device)
        {
            if (device < 0)
                fail("invalid device id");
            Device(device).set_current();
            tts_tensors_ = load_gguf_slab(tts_gguf, device, tts_slab_);
            proj_tensors_ = load_gguf_slab(projector_gguf, device, proj_slab_);

            for (int i = 0; i < kLayers; ++i)
            {
                const std::string p = "blk." + std::to_string(i) + ".";
                LayerWeights &lw = layers_[i];
                lw.attn_norm =
                    static_cast<const float *>(require_tensor(tts_tensors_, p + "attn_norm.weight",
                                                               kGgmlF32, {768})
                                                   .ptr);
                lw.ffn_norm =
                    static_cast<const float *>(require_tensor(tts_tensors_, p + "ffn_norm.weight",
                                                               kGgmlF32, {768})
                                                   .ptr);
                lw.attn_q =
                    require_tensor(tts_tensors_, p + "attn_q.weight", kGgmlF16, {768, 768}).ptr;
                lw.attn_k =
                    require_tensor(tts_tensors_, p + "attn_k.weight", kGgmlF16, {768, 768}).ptr;
                lw.attn_v =
                    require_tensor(tts_tensors_, p + "attn_v.weight", kGgmlF16, {768, 768}).ptr;
                lw.attn_o = require_tensor(tts_tensors_, p + "attn_output.weight", kGgmlF16,
                                           {768, 768})
                                .ptr;
                lw.ffn_gate =
                    require_tensor(tts_tensors_, p + "ffn_gate.weight", kGgmlF16, {768, 3072}).ptr;
                lw.ffn_up =
                    require_tensor(tts_tensors_, p + "ffn_up.weight", kGgmlF16, {768, 3072}).ptr;
                lw.ffn_down =
                    require_tensor(tts_tensors_, p + "ffn_down.weight", kGgmlF16, {3072, 768}).ptr;
            }
            output_norm_ = static_cast<const float *>(
                require_tensor(tts_tensors_, "output_norm.weight", kGgmlF32, {768}).ptr);
            emb_text_ =
                require_tensor(tts_tensors_, "emb_text.weight", kGgmlF16, {768, 248144}).ptr;
            emb_code_ =
                require_tensor(tts_tensors_, "emb_code.0.weight", kGgmlF16, {768, 6562}).ptr;
            head_code_ =
                require_tensor(tts_tensors_, "head_code.0.weight", kGgmlF16, {768, 6562}).ptr;

            // Projector from the dedicated projector GGUF (linear1/linear2).
            proj_l1_w_ =
                require_tensor(proj_tensors_, "linear1.weight", kGgmlF16, {2048, 768}).ptr;
            proj_l1_b_ = static_cast<const float *>(
                require_tensor(proj_tensors_, "linear1.bias", kGgmlF32, {768}).ptr);
            proj_l2_w_ =
                require_tensor(proj_tensors_, "linear2.weight", kGgmlF16, {768, 768}).ptr;
            proj_l2_b_ = static_cast<const float *>(
                require_tensor(proj_tensors_, "linear2.bias", kGgmlF32, {768}).ptr);

            // RoPE inv_freq (HF Llama: 1 / theta^(2i/head_dim), FP32).
            std::vector<float> inv(kHeadDim / 2);
            for (int i = 0; i < kHeadDim / 2; ++i)
            {
                const float exponent = static_cast<float>(2 * i) / static_cast<float>(kHeadDim);
                inv[i] = 1.0f / std::pow(kRopeTheta, exponent);
            }
            inv_freq_ = DeviceBuffer(device_, inv.size() * sizeof(float));
            inv_freq_.copy_from_host(inv.data(), inv.size() * sizeof(float));

            auto alloc_f32 = [&](DeviceBuffer &buf, size_t count) {
                buf = DeviceBuffer(device_, count * sizeof(float));
            };
            alloc_f32(h_, kHidden);
            alloc_f32(xn_, kHidden);
            alloc_f32(q_, kHidden);
            alloc_f32(k_, kHidden);
            alloc_f32(v_, kHidden);
            alloc_f32(attn_out_, kHidden);
            alloc_f32(delta_, kHidden);
            alloc_f32(gate_, kFfn);
            alloc_f32(up_, kFfn);
            alloc_f32(mid_, kFfn);
            alloc_f32(final_h_, kHidden);
            alloc_f32(logits_, kAudioVocab);
            alloc_f32(proj_x_, kLlmDim);
            alloc_f32(proj_tmp_, kHidden);
            alloc_f32(proj_out_, kHidden);
            ensure_capacity(256);
        }

        void ensure_capacity(int needed)
        {
            if (needed <= kv_capacity_)
                return;
            if (needed > kMaxContext)
                fail("context length " + std::to_string(needed) + " exceeds max " +
                     std::to_string(kMaxContext));
            int new_cap = kv_capacity_ > 0 ? kv_capacity_ : 256;
            while (new_cap < needed)
                new_cap <<= 1;
            if (new_cap > kMaxContext)
                new_cap = kMaxContext;
            const size_t floats = static_cast<size_t>(kLayers) * kHeads * new_cap * kHeadDim;
            DeviceBuffer new_k(device_, floats * sizeof(float));
            DeviceBuffer new_v(device_, floats * sizeof(float));
            if (kv_capacity_ > 0)
            {
                talker_kernels::grow_kv(kv_k_.as<float>(), kv_v_.as<float>(), new_k.as<float>(),
                                         new_v.as<float>(), kLayers, kHeads, kv_capacity_,
                                         new_cap, kHeadDim, device_, stream_.get());
                stream_.synchronize();
            }
            kv_k_ = std::move(new_k);
            kv_v_ = std::move(new_v);
            kv_capacity_ = new_cap;
        }

        void build_condition_row(int32_t token, const float *hidden_row)
        {
            if (token < 0 || token >= kTextVocab)
                fail("text token id " + std::to_string(token) + " out of range [0, " +
                     std::to_string(kTextVocab) + ")");
            Device(device_).set_current();
            if (hidden_row)
            {
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    proj_x_.as<float>(), hidden_row, static_cast<size_t>(kLlmDim) * sizeof(float),
                    cudaMemcpyHostToDevice, stream_.get()));
                talker_kernels::gemv_f16(proj_l1_w_, proj_x_.as<float>(), proj_l1_b_,
                                         proj_tmp_.as<float>(), kLlmDim, kHidden, true, device_,
                                         stream_.get());
                talker_kernels::gemv_f16(proj_l2_w_, proj_tmp_.as<float>(), proj_l2_b_,
                                         proj_out_.as<float>(), kHidden, kHidden, false, device_,
                                         stream_.get());
                talker_kernels::l2norm_inplace(proj_out_.as<float>(), kHidden, 1e-12f, device_,
                                               stream_.get());
                talker_kernels::embed_f16_row(emb_text_, token, proj_out_.as<float>(),
                                              h_.as<float>(), kHidden, device_, stream_.get());
            }
            else
            {
                talker_kernels::embed_f16_row(emb_text_, token, nullptr, h_.as<float>(), kHidden,
                                              device_, stream_.get());
            }
        }

        void run_forward_from_h(int pos)
        {
            const int dev = device_;
            cudaStream_t st = stream_.get();
            const float scale = 0.125f; // 1 / sqrt(64)
            for (int l = 0; l < kLayers; ++l)
            {
                const LayerWeights &lw = layers_[l];
                talker_kernels::rmsnorm_f32(h_.as<float>(), lw.attn_norm, xn_.as<float>(),
                                            kHidden, kRmsNormEps, dev, st);
                talker_kernels::gemv_f16(lw.attn_q, xn_.as<float>(), nullptr, q_.as<float>(),
                                         kHidden, kHidden, false, dev, st);
                talker_kernels::gemv_f16(lw.attn_k, xn_.as<float>(), nullptr, k_.as<float>(),
                                         kHidden, kHidden, false, dev, st);
                talker_kernels::gemv_f16(lw.attn_v, xn_.as<float>(), nullptr, v_.as<float>(),
                                         kHidden, kHidden, false, dev, st);
                talker_kernels::rope_qk(q_.as<float>(), k_.as<float>(), pos,
                                        inv_freq_.as<float>(), kHeads, kHeadDim, dev, st);

                const size_t layer_kv = static_cast<size_t>(l) * kHeads * kv_capacity_ * kHeadDim;
                float *k_base = kv_k_.as<float>() + layer_kv;
                float *v_base = kv_v_.as<float>() + layer_kv;
                talker_kernels::store_kv(k_base, v_base, k_.as<float>(), v_.as<float>(), pos,
                                         kHeads, kHeadDim, kv_capacity_, dev, st);
                talker_kernels::attention(q_.as<float>(), k_base, v_base, pos, kHeads, kHeadDim,
                                          kv_capacity_, scale, attn_out_.as<float>(), dev, st);
                talker_kernels::gemv_f16(lw.attn_o, attn_out_.as<float>(), nullptr,
                                         delta_.as<float>(), kHidden, kHidden, false, dev, st);
                talker_kernels::residual_add(h_.as<float>(), delta_.as<float>(), kHidden, dev, st);

                talker_kernels::rmsnorm_f32(h_.as<float>(), lw.ffn_norm, xn_.as<float>(), kHidden,
                                            kRmsNormEps, dev, st);
                talker_kernels::gemv_f16(lw.ffn_gate, xn_.as<float>(), nullptr, gate_.as<float>(),
                                         kHidden, kFfn, false, dev, st);
                talker_kernels::gemv_f16(lw.ffn_up, xn_.as<float>(), nullptr, up_.as<float>(),
                                         kHidden, kFfn, false, dev, st);
                talker_kernels::silu_mul(gate_.as<float>(), up_.as<float>(), mid_.as<float>(),
                                         kFfn, dev, st);
                talker_kernels::gemv_f16(lw.ffn_down, mid_.as<float>(), nullptr,
                                         delta_.as<float>(), kFfn, kHidden, false, dev, st);
                talker_kernels::residual_add(h_.as<float>(), delta_.as<float>(), kHidden, dev, st);
            }
            talker_kernels::rmsnorm_f32(h_.as<float>(), output_norm_, final_h_.as<float>(),
                                        kHidden, kRmsNormEps, dev, st);
        }

        std::vector<float> compute_logits_host()
        {
            if (position_ <= 0)
                fail("no hidden state yet (prefill_condition first)");
            Device(device_).set_current();
            talker_kernels::gemv_f16(head_code_, final_h_.as<float>(), nullptr,
                                     logits_.as<float>(), kHidden, kAudioVocab, false, device_,
                                     stream_.get());
            std::vector<float> host(kAudioVocab);
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(host.data(), logits_.as<float>(),
                                               static_cast<size_t>(kAudioVocab) * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream_.get()));
            stream_.synchronize();
            return host;
        }
    };

    Talker::Talker(const std::string &tts_gguf, const std::string &projector_gguf, int device)
        : impl_(std::make_unique<Impl>(tts_gguf, projector_gguf, device))
    {
    }

    Talker::~Talker() = default;

    void Talker::reset()
    {
        impl_->position_ = 0;
    }

    void Talker::prefill_condition(const std::vector<int32_t> &text_tokens,
                                   const std::vector<float> &hidden_2048_per_token,
                                   bool end_of_turn, bool append_text_eos)
    {
        if (hidden_2048_per_token.size() !=
            text_tokens.size() * static_cast<size_t>(kLlmDim))
            fail("hidden_2048_per_token size must be text_tokens.size() * 2048");
        const int cond_len = static_cast<int>(text_tokens.size()) +
                             ((end_of_turn && append_text_eos) ? 1 : 0) + 1;
        impl_->ensure_capacity(impl_->position_ + cond_len);
        for (size_t i = 0; i < text_tokens.size(); ++i)
        {
            impl_->build_condition_row(text_tokens[i],
                                       hidden_2048_per_token.data() + i * kLlmDim);
            impl_->run_forward_from_h(impl_->position_);
            impl_->position_++;
        }
        if (end_of_turn && append_text_eos)
        {
            impl_->build_condition_row(kTextEosTokenId, nullptr);
            impl_->run_forward_from_h(impl_->position_);
            impl_->position_++;
        }
        impl_->build_condition_row(kAudioBosTokenId, nullptr);
        impl_->run_forward_from_h(impl_->position_);
        impl_->position_++;
    }

    void Talker::append_audio_code(int32_t code)
    {
        if (code < 0 || code >= kAudioVocab)
            fail("audio code " + std::to_string(code) + " out of range [0, " +
                 std::to_string(kAudioVocab) + ")");
        impl_->ensure_capacity(impl_->position_ + 1);
        Device(impl_->device_).set_current();
        talker_kernels::embed_f16_row(impl_->emb_code_, code, nullptr, impl_->h_.as<float>(),
                                      kHidden, impl_->device_, impl_->stream_.get());
        impl_->run_forward_from_h(impl_->position_);
        impl_->position_++;
    }

    int32_t Talker::sample_next(bool greedy, const std::vector<int32_t> &history,
                                bool force_no_eos)
    {
        std::vector<float> lg = impl_->compute_logits_host();

        // CustomRepetitionPenaltyLogitsProcessorRepeat (penalty=1.05, window=16).
        if (!history.empty())
        {
            constexpr float kPenalty = 1.05f;
            constexpr int kWindow = 16;
            const size_t start = history.size() > kWindow ? history.size() - kWindow : 0;
            std::vector<int> freq(kAudioVocab, 0);
            for (size_t i = start; i < history.size(); ++i)
            {
                const int id = history[i];
                if (id >= 0 && id < kAudioVocab)
                    freq[static_cast<size_t>(id)]++;
            }
            for (int i = 0; i < kAudioVocab; ++i)
            {
                if (freq[static_cast<size_t>(i)] == 0)
                    continue;
                const float alpha =
                    std::pow(kPenalty, static_cast<float>(freq[static_cast<size_t>(i)]));
                if (lg[static_cast<size_t>(i)] < 0.0f)
                    lg[static_cast<size_t>(i)] *= alpha;
                else
                    lg[static_cast<size_t>(i)] /= alpha;
            }
        }
        if (force_no_eos)
            lg[static_cast<size_t>(kAudioEosTokenId)] =
                -std::numeric_limits<float>::infinity();

        if (greedy)
        {
            int best_idx = 0;
            float best_val = lg[0];
            for (int i = 1; i < kAudioVocab; ++i)
            {
                if (lg[static_cast<size_t>(i)] > best_val)
                {
                    best_val = lg[static_cast<size_t>(i)];
                    best_idx = i;
                }
            }
            return best_idx;
        }

        // Sampling fallback matching TTSSamplingParams:
        // temperature=0.8, top_p=0.85, top_k=25, min_tokens_to_keep=3.
        constexpr float kTemperature = 0.8f;
        constexpr float kTopP = 0.85f;
        constexpr int kTopK = 25;
        constexpr int kMinKeep = 3;
        std::vector<float> probs(static_cast<size_t>(kAudioVocab), 0.0f);
        float max_logit = -std::numeric_limits<float>::infinity();
        for (float &v : lg)
        {
            if (v == -std::numeric_limits<float>::infinity())
                continue;
            v /= kTemperature;
            max_logit = std::max(max_logit, v);
        }
        double sum_exp = 0.0;
        for (int i = 0; i < kAudioVocab; ++i)
        {
            const float v = lg[static_cast<size_t>(i)];
            if (!std::isfinite(v))
                continue;
            const double e = std::exp(static_cast<double>(v - max_logit));
            probs[static_cast<size_t>(i)] = static_cast<float>(e);
            sum_exp += e;
        }
        if (sum_exp <= 0.0)
            return 0;
        for (float &p : probs)
            p = static_cast<float>(static_cast<double>(p) / sum_exp);

        std::vector<int> order(static_cast<size_t>(kAudioVocab));
        std::iota(order.begin(), order.end(), 0);
        const int k_eff = std::min(kTopK, kAudioVocab);
        std::partial_sort(order.begin(), order.begin() + k_eff, order.end(),
                          [&](int a, int b) {
                              return probs[static_cast<size_t>(a)] >
                                     probs[static_cast<size_t>(b)];
                          });
        std::vector<int> kept;
        kept.reserve(static_cast<size_t>(k_eff));
        double cumulative = 0.0;
        for (int i = 0; i < k_eff; ++i)
        {
            const int id = order[static_cast<size_t>(i)];
            kept.push_back(id);
            cumulative += probs[static_cast<size_t>(id)];
            if (static_cast<int>(kept.size()) >= kMinKeep && cumulative >= kTopP)
                break;
        }
        double kept_sum = 0.0;
        for (int id : kept)
            kept_sum += probs[static_cast<size_t>(id)];
        if (kept_sum <= 0.0)
            return kept[0];
        std::uniform_real_distribution<double> dist(0.0, kept_sum);
        const double r = dist(impl_->rng_);
        double acc = 0.0;
        for (int id : kept)
        {
            acc += probs[static_cast<size_t>(id)];
            if (r <= acc)
                return id;
        }
        return kept.back();
    }

    std::vector<int32_t> Talker::generate_codes(const std::vector<int32_t> &text_tokens,
                                                const std::vector<float> &hidden_2048_per_token,
                                                int max_codes, bool greedy)
    {
        reset();
        return generate_codes(text_tokens, hidden_2048_per_token, max_codes, greedy, true, true);
    }

    std::vector<int32_t> Talker::generate_codes(const std::vector<int32_t> &text_tokens,
                                                const std::vector<float> &hidden_2048_per_token,
                                                int max_codes, bool greedy, bool end_of_turn,
                                                bool append_text_eos)
    {
        if (max_codes < 1)
            fail("max_codes must be >= 1");
        if (max_codes > kMaxContext)
            fail("max_codes exceeds context limit");
        const int start_pos = impl_->position_;
        const bool turn_start = (start_pos == 0);
        const int cond_len = static_cast<int>(text_tokens.size()) +
                             ((end_of_turn && append_text_eos) ? 1 : 0) + 1;
        impl_->ensure_capacity(start_pos + cond_len + max_codes);
        prefill_condition(text_tokens, hidden_2048_per_token, end_of_turn, append_text_eos);

        // Python: min_new_tokens = 0 if end_of_turn or text_start_pos == 0 else max_new_token.
        const int min_new = (end_of_turn || turn_start) ? 0 : max_codes;
        std::vector<int32_t> codes;
        codes.reserve(static_cast<size_t>(std::max(0, max_codes - 1)));
        for (int t = 0; t < max_codes; ++t)
        {
            const int32_t code = sample_next(greedy, codes, t < min_new);
            if (code == kAudioEosTokenId || t == max_codes - 1)
                break;
            codes.push_back(code);
            append_audio_code(code);
        }
        if (end_of_turn)
            reset();
        return codes;
    }

    int Talker::position() const
    {
        return impl_->position_;
    }

    int Talker::device() const
    {
        return impl_->device_;
    }

    std::vector<float> Talker::last_hidden() const
    {
        if (impl_->position_ <= 0)
            fail("no hidden state yet (prefill_condition first)");
        std::vector<float> out(static_cast<size_t>(kHidden));
        impl_->final_h_.copy_to_host(out.data(), out.size() * sizeof(float), impl_->stream_.get());
        impl_->stream_.synchronize();
        return out;
    }

    std::vector<float> Talker::last_logits() const
    {
        return impl_->compute_logits_host();
    }
} // namespace lajilao::models::minicpm_o
