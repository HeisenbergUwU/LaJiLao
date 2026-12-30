// MiniCPM-o 5.5 audio encoder host side: GGUF weight loading, Whisper mel
// frontend (80 bins, 25 ms window / 10 ms hop, (log10_mel + 4) / 4 with fixed
// -10 floor), and orchestration of the sm_75 CUDA encoder/projector.
#include "lajilao/models/minicpm_o/minicpm_o_audio.hpp"

#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"
#include "lajilao/kernels/minicpm_o/minicpm_o_audio_kernels.hpp"

#include <algorithm>
#include <cmath>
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
        namespace ak = audio_kernels;

        constexpr int kSampleRate = 16000;
        constexpr int kUnitSamples = 16000;
        constexpr int kFftSize = 400;
        constexpr int kHopLength = 160;
        constexpr int kUnitMelFrames = 100;
        constexpr int kNmels = ak::kMels;
        constexpr int kNBins = ak::kMelFreqBins;
        constexpr int kHidden = ak::kHidden;
        constexpr int kLayers = 24;
        constexpr int kFfn = ak::kFfn;
        constexpr int kOutDim = ak::kOutDim;

        [[noreturn]] void fail(const std::string &msg)
        {
            throw std::runtime_error("MiniCPM-o audio encoder: " + msg);
        }

        std::vector<uint64_t> dims_of(std::initializer_list<uint64_t> d) { return std::vector<uint64_t>(d); }

        const gguf::Tensor *require_tensor(const gguf::ModelIndex &idx, const std::string &name,
                                           int expected_type,
                                           std::initializer_list<uint64_t> expected_dims,
                                           const std::string &where)
        {
            const gguf::Tensor *t = idx.tensor(name);
            if (!t)
                fail("missing tensor '" + name + "' in " + where);
            if (static_cast<int>(t->type) != expected_type)
            {
                std::ostringstream msg;
                msg << "tensor '" << name << "' in " << where << " has type "
                    << gguf::quant_name(t->type) << ", expected "
                    << gguf::quant_name(static_cast<uint32_t>(expected_type));
                fail(msg.str());
            }
            const std::vector<uint64_t> want(expected_dims);
            if (t->dims != want)
            {
                std::ostringstream msg;
                msg << "tensor '" << name << "' in " << where << " has dims [";
                for (size_t i = 0; i < t->dims.size(); ++i)
                    msg << (i ? "," : "") << t->dims[i];
                msg << "], expected [";
                for (size_t i = 0; i < want.size(); ++i)
                    msg << (i ? "," : "") << want[i];
                msg << "]";
                fail(msg.str());
            }
            return t;
        }

        const uint8_t *mapped_tensor(const MappedFile &file, const gguf::ModelIndex &idx,
                                     const gguf::Tensor *t)
        {
            const uint64_t begin = idx.payload_offset + t->offset;
            if (begin > file.size() || t->num_bytes > file.size() - begin)
                fail("tensor '" + t->name + "' data is out of file bounds");
            return file.data() + begin;
        }

        bool sample_nonzero(const uint8_t *p, size_t bytes)
        {
            auto scan = [&](size_t off, size_t len)
            {
                for (size_t i = 0; i < len; ++i)
                    if (p[off + i] != 0)
                        return true;
                return false;
            };
            if (bytes == 0)
                return false;
            const size_t len = std::min<size_t>(bytes, 2048);
            if (scan(0, len))
                return true;
            if (bytes > len && scan(bytes / 2, std::min(len, bytes - bytes / 2)))
                return true;
            if (bytes > 2 * len && scan(bytes - len, len))
                return true;
            return false;
        }

        std::string dims_string(const gguf::Tensor *t)
        {
            std::ostringstream ss;
            ss << "[";
            for (size_t i = 0; i < t->dims.size(); ++i)
                ss << (i ? "," : "") << t->dims[i];
            ss << "]";
            return ss.str();
        }

        struct MelFrontend
        {
            std::vector<float> filters; // [kNmels][kNBins]
            std::vector<float> window;  // [kFftSize]
            std::vector<float> cos_tab; // [kNBins][kFftSize]
            std::vector<float> sin_tab; // [kNBins][kFftSize]

            void init(const gguf::ModelIndex &idx)
            {
                const gguf::Value *fv = idx.attribute("filters");
                if (!fv || fv->kind != gguf::Kind::List || fv->item_kind != gguf::Kind::F32)
                    fail("GGUF metadata 'filters' (F32 mel filterbank) is missing");
                if (fv->items.size() != static_cast<size_t>(kNmels * kNBins))
                    fail("GGUF metadata 'filters' has " + std::to_string(fv->items.size()) +
                         " values, expected " + std::to_string(kNmels * kNBins));
                filters.resize(fv->items.size());
                for (size_t i = 0; i < fv->items.size(); ++i)
                {
                    float f = 0.0f;
                    std::memcpy(&f, fv->items[i].raw.data(), sizeof(float));
                    filters[i] = f;
                }

                window.resize(kFftSize);
                const double pi = 3.141592653589793238462643383279502884;
                for (int i = 0; i < kFftSize; ++i)
                {
                    window[i] = static_cast<float>(
                        0.5 * (1.0 - std::cos(2.0 * pi * static_cast<double>(i) / kFftSize)));
                }
                cos_tab.resize(static_cast<size_t>(kNBins) * kFftSize);
                sin_tab.resize(static_cast<size_t>(kNBins) * kFftSize);
                for (int k = 0; k < kNBins; ++k)
                {
                    for (int n = 0; n < kFftSize; ++n)
                    {
                        const double angle =
                            2.0 * pi * static_cast<double>(k) * static_cast<double>(n) / kFftSize;
                        cos_tab[static_cast<size_t>(k) * kFftSize + n] =
                            static_cast<float>(std::cos(angle));
                        sin_tab[static_cast<size_t>(k) * kFftSize + n] =
                            static_cast<float>(std::sin(angle));
                    }
                }
            }

            // Returns T_mel = n_samples / kHopLength, writes mel [kNmels, T_mel].
            int compute(const float *samples, int n_samples, std::vector<float> &mel) const
            {
                if (!samples || n_samples <= 0)
                    return 0;
                const int T = n_samples / kHopLength;
                if (T <= 0)
                {
                    mel.clear();
                    return 0;
                }
                mel.resize(static_cast<size_t>(kNmels) * T);
                double frame[kFftSize];
                float power[kNBins];
                for (int t = 0; t < T; ++t)
                {
                    const int center = t * kHopLength;
                    for (int j = 0; j < kFftSize; ++j)
                    {
                        int idx = center - kFftSize / 2 + j;
                        float xv = 0.0f;
                        if (idx < 0)
                        {
                            const int r = -idx;
                            if (r < n_samples)
                                xv = samples[r];
                        }
                        else if (idx < n_samples)
                        {
                            xv = samples[idx];
                        }
                        frame[j] = static_cast<double>(xv) *
                                   static_cast<double>(window[j]);
                    }
                    for (int k = 0; k < kNBins; ++k)
                    {
                        const float *ct = &cos_tab[static_cast<size_t>(k) * kFftSize];
                        const float *st = &sin_tab[static_cast<size_t>(k) * kFftSize];
                        double re = 0.0;
                        double im = 0.0;
                        for (int j = 0; j < kFftSize; ++j)
                        {
                            re += frame[j] * static_cast<double>(ct[j]);
                            im -= frame[j] * static_cast<double>(st[j]);
                        }
                        power[k] = static_cast<float>(re * re + im * im);
                    }
                    for (int m = 0; m < kNmels; ++m)
                    {
                        const float *filt = &filters[static_cast<size_t>(m) * kNBins];
                        double sum = 0.0;
                        for (int k = 0; k < kNBins; ++k)
                            sum += static_cast<double>(filt[k]) * static_cast<double>(power[k]);
                        double log_mel = std::log10(std::max(sum, 1e-10));
                        if (log_mel < -10.0)
                            log_mel = -10.0;
                        mel[static_cast<size_t>(m) * T + t] =
                            static_cast<float>((log_mel + 4.0) / 4.0);
                    }
                }
                return T;
            }
        };
    } // namespace

    struct AudioEncoder::Impl
    {
        int device = 0;
        int max_positions = ak::kMaxPositions;
        MelFrontend mel;
        DeviceBuffer weight_slab;
        std::vector<ak::AudioLayerWeights> layers;
        ak::AudioWeights weights;
        ak::AudioGpuContext *gpu = nullptr;

        Impl(const std::string &audio_gguf_path, const std::string &projector_gguf_path, int dev)
            : device(dev)
        {
            if (dev < 0)
                fail("invalid CUDA device id");
            Device(dev).set_current();

            MappedFile audio_file(audio_gguf_path);
            const gguf::ModelIndex audio_idx =
                gguf::load_gguf_index(audio_file.data(), audio_file.size(), audio_gguf_path);

            if (const auto arch = audio_idx.text("general.architecture"))
            {
                if (*arch != "whisper")
                    fail("audio GGUF architecture is '" + std::string(*arch) +
                         "', expected 'whisper'");
            }
            auto check_meta = [&](const char *key, uint64_t expected)
            {
                if (const auto v = audio_idx.u64(key))
                {
                    if (*v != expected)
                        fail(std::string("audio GGUF metadata '") + key + "' is " +
                             std::to_string(*v) + ", expected " + std::to_string(expected));
                }
            };
            check_meta("encoder_layers", kLayers);
            check_meta("num_hidden_layers", kLayers);
            check_meta("d_model", kHidden);
            check_meta("encoder_ffn_dim", kFfn);
            check_meta("encoder_attention_heads", ak::kHeads);
            check_meta("n_mel", kNmels);
            check_meta("n_fft", kNBins);
            check_meta("audio_pool_step", ak::kPoolStep);

            mel.init(audio_idx);

            struct UploadItem
            {
                std::string name;
                const uint8_t *src = nullptr;
                size_t bytes = 0;
            };
            std::vector<UploadItem> uploads;

            auto add_audio_tensor = [&](const std::string &name, int type,
                                        std::initializer_list<uint64_t> dims)
            {
                const gguf::Tensor *t =
                    require_tensor(audio_idx, name, type, dims, audio_gguf_path);
                uploads.push_back(
                    {name, mapped_tensor(audio_file, audio_idx, t), static_cast<size_t>(t->num_bytes)});
            };

            add_audio_tensor("encoder.conv1.weight", 1, {3, kNmels, kHidden});
            add_audio_tensor("encoder.conv1.bias", 0, {1, kHidden});
            add_audio_tensor("encoder.conv2.weight", 1, {3, kHidden, kHidden});
            add_audio_tensor("encoder.conv2.bias", 0, {1, kHidden});
            const gguf::Tensor *pos_t = require_tensor(
                audio_idx, "encoder.positional_embedding", 0, {kHidden, ak::kMaxPositions},
                audio_gguf_path);
            uploads.push_back({"encoder.positional_embedding",
                               mapped_tensor(audio_file, audio_idx, pos_t),
                               static_cast<size_t>(pos_t->num_bytes)});
            max_positions = static_cast<int>(pos_t->dims[1]);
            add_audio_tensor("encoder.ln_post.weight", 0, {kHidden});
            add_audio_tensor("encoder.ln_post.bias", 0, {kHidden});

            for (int i = 0; i < kLayers; ++i)
            {
                const std::string p = "encoder.blocks." + std::to_string(i) + ".";
                add_audio_tensor(p + "attn.query.weight", 1, {kHidden, kHidden});
                add_audio_tensor(p + "attn.query.bias", 0, {kHidden});
                add_audio_tensor(p + "attn.key.weight", 1, {kHidden, kHidden});
                add_audio_tensor(p + "attn.value.weight", 1, {kHidden, kHidden});
                add_audio_tensor(p + "attn.value.bias", 0, {kHidden});
                add_audio_tensor(p + "attn.out.weight", 1, {kHidden, kHidden});
                add_audio_tensor(p + "attn.out.bias", 0, {kHidden});
                add_audio_tensor(p + "attn_ln.weight", 0, {kHidden});
                add_audio_tensor(p + "attn_ln.bias", 0, {kHidden});
                add_audio_tensor(p + "mlp.0.weight", 1, {kHidden, kFfn});
                add_audio_tensor(p + "mlp.0.bias", 0, {kFfn});
                add_audio_tensor(p + "mlp.2.weight", 1, {kFfn, kHidden});
                add_audio_tensor(p + "mlp.2.bias", 0, {kHidden});
                add_audio_tensor(p + "mlp_ln.weight", 0, {kHidden});
                add_audio_tensor(p + "mlp_ln.bias", 0, {kHidden});
            }

            // Audio projector: normally embedded in the audio GGUF. Fall back to
            // projector_gguf_path only if the embedded tensors are missing or
            // entirely zero (e.g. an incomplete/placeholder audio GGUF).
            MappedFile projector_file;
            std::unique_ptr<gguf::ModelIndex> projector_idx;
            const std::string canon_w1 = "audio_projector.linear1.weight";
            const std::string canon_b1 = "audio_projector.linear1.bias";
            const std::string canon_w2 = "audio_projector.linear2.weight";
            const std::string canon_b2 = "audio_projector.linear2.bias";

            bool proj_ok = true;
            {
                const struct
                {
                    const char *name;
                    int type;
                    std::vector<uint64_t> dims;
                } specs[] = {
                    {"audio_projector.linear1.weight", 1, dims_of({kHidden, kOutDim})},
                    {"audio_projector.linear1.bias", 0, dims_of({kOutDim})},
                    {"audio_projector.linear2.weight", 1, dims_of({kOutDim, kOutDim})},
                    {"audio_projector.linear2.bias", 0, dims_of({kOutDim})},
                };
                for (const auto &spec : specs)
                {
                    const gguf::Tensor *t = audio_idx.tensor(spec.name);
                    if (!t || static_cast<int>(t->type) != spec.type || t->dims != spec.dims)
                    {
                        proj_ok = false;
                        break;
                    }
                    const uint8_t *src = mapped_tensor(audio_file, audio_idx, t);
                    if (!sample_nonzero(src, static_cast<size_t>(t->num_bytes)))
                    {
                        proj_ok = false;
                        break;
                    }
                }
            }
            if (proj_ok)
            {
                add_audio_tensor(canon_w1, 1, {kHidden, kOutDim});
                add_audio_tensor(canon_b1, 0, {kOutDim});
                add_audio_tensor(canon_w2, 1, {kOutDim, kOutDim});
                add_audio_tensor(canon_b2, 0, {kOutDim});
            }
            else
            {
                if (projector_gguf_path.empty())
                    fail("audio GGUF contains no usable audio_projector tensors and "
                         "projector_gguf_path was not provided");
                projector_file.open(projector_gguf_path);
                projector_idx = std::make_unique<gguf::ModelIndex>(gguf::load_gguf_index(
                    projector_file.data(), projector_file.size(), projector_gguf_path));
                auto find_proj = [&](const std::string &canon,
                                     std::initializer_list<const char *> names, int type,
                                     std::initializer_list<uint64_t> dims) -> const gguf::Tensor *
                {
                    for (const char *n : names)
                    {
                        const gguf::Tensor *t = projector_idx->tensor(n);
                        if (!t)
                            continue;
                        if (static_cast<int>(t->type) != type)
                            fail("projector tensor '" + std::string(n) + "' in " +
                                 projector_gguf_path + " has type " +
                                 std::string(gguf::quant_name(t->type)) + ", expected " +
                                 std::string(gguf::quant_name(static_cast<uint32_t>(type))));
                        const std::vector<uint64_t> want(dims);
                        if (t->dims != want)
                            fail("projector tensor '" + std::string(n) + "' in " +
                                 projector_gguf_path + " has dims " + dims_string(t) +
                                 ", expected the audio projector (" + canon + ") dims");
                        const uint8_t *src = mapped_tensor(projector_file, *projector_idx, t);
                        if (!sample_nonzero(src, static_cast<size_t>(t->num_bytes)))
                            fail("projector tensor '" + std::string(n) + "' in " +
                                 projector_gguf_path + " is all zero");
                        return t;
                    }
                    fail("projector GGUF '" + projector_gguf_path + "' is missing tensor for " +
                         canon);
                };
                const gguf::Tensor *w1 = find_proj(canon_w1,
                                                   {"audio_projector.linear1.weight",
                                                    "linear1.weight"},
                                                   1, {kHidden, kOutDim});
                const gguf::Tensor *b1 =
                    find_proj(canon_b1, {"audio_projector.linear1.bias", "linear1.bias"}, 0,
                              {kOutDim});
                const gguf::Tensor *w2 = find_proj(canon_w2,
                                                   {"audio_projector.linear2.weight",
                                                    "linear2.weight"},
                                                   1, {kOutDim, kOutDim});
                const gguf::Tensor *b2 =
                    find_proj(canon_b2, {"audio_projector.linear2.bias", "linear2.bias"}, 0,
                              {kOutDim});
                uploads.push_back({canon_w1, mapped_tensor(projector_file, *projector_idx, w1),
                                   static_cast<size_t>(w1->num_bytes)});
                uploads.push_back({canon_b1, mapped_tensor(projector_file, *projector_idx, b1),
                                   static_cast<size_t>(b1->num_bytes)});
                uploads.push_back({canon_w2, mapped_tensor(projector_file, *projector_idx, w2),
                                   static_cast<size_t>(w2->num_bytes)});
                uploads.push_back({canon_b2, mapped_tensor(projector_file, *projector_idx, b2),
                                   static_cast<size_t>(b2->num_bytes)});
            }

            // Allocate a single aligned device slab and stream every tensor once.
            std::vector<size_t> offsets(uploads.size());
            size_t slab_bytes = 0;
            for (size_t i = 0; i < uploads.size(); ++i)
            {
                slab_bytes = (slab_bytes + 255u) & ~static_cast<size_t>(255u);
                offsets[i] = slab_bytes;
                slab_bytes += uploads[i].bytes;
            }
            slab_bytes = (slab_bytes + 255u) & ~static_cast<size_t>(255u);
            weight_slab = DeviceBuffer(device, std::max<size_t>(slab_bytes, 256));
            Stream upload_stream(device);
            for (size_t i = 0; i < uploads.size(); ++i)
            {
                LAJILAO_CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<char *>(weight_slab.data()) + offsets[i], uploads[i].src,
                    uploads[i].bytes, cudaMemcpyHostToDevice, upload_stream.get()));
            }
            upload_stream.synchronize();

            std::unordered_map<std::string, uint8_t *> dev_ptr;
            dev_ptr.reserve(uploads.size());
            for (size_t i = 0; i < uploads.size(); ++i)
            {
                dev_ptr.emplace(uploads[i].name,
                                static_cast<uint8_t *>(weight_slab.data()) + offsets[i]);
            }
            auto get_ptr = [&](const std::string &name) -> void *
            {
                const auto it = dev_ptr.find(name);
                if (it == dev_ptr.end())
                    fail("internal error: tensor '" + name + "' missing from weight slab");
                return it->second;
            };
            auto get_f32 = [&](const std::string &name) -> const float *
            {
                return static_cast<const float *>(get_ptr(name));
            };

            layers.resize(kLayers);
            for (int i = 0; i < kLayers; ++i)
            {
                const std::string p = "encoder.blocks." + std::to_string(i) + ".";
                ak::AudioLayerWeights &lw = layers[static_cast<size_t>(i)];
                lw.q_w = get_ptr(p + "attn.query.weight");
                lw.q_b = get_f32(p + "attn.query.bias");
                lw.k_w = get_ptr(p + "attn.key.weight");
                lw.v_w = get_ptr(p + "attn.value.weight");
                lw.v_b = get_f32(p + "attn.value.bias");
                lw.out_w = get_ptr(p + "attn.out.weight");
                lw.out_b = get_f32(p + "attn.out.bias");
                lw.attn_ln_w = get_f32(p + "attn_ln.weight");
                lw.attn_ln_b = get_f32(p + "attn_ln.bias");
                lw.fc1_w = get_ptr(p + "mlp.0.weight");
                lw.fc1_b = get_f32(p + "mlp.0.bias");
                lw.fc2_w = get_ptr(p + "mlp.2.weight");
                lw.fc2_b = get_f32(p + "mlp.2.bias");
                lw.mlp_ln_w = get_f32(p + "mlp_ln.weight");
                lw.mlp_ln_b = get_f32(p + "mlp_ln.bias");
            }

            weights.num_layers = kLayers;
            weights.layers = layers.data();
            weights.conv1_w = get_ptr("encoder.conv1.weight");
            weights.conv1_b = get_f32("encoder.conv1.bias");
            weights.conv2_w = get_ptr("encoder.conv2.weight");
            weights.conv2_b = get_f32("encoder.conv2.bias");
            weights.pos_emb = get_f32("encoder.positional_embedding");
            weights.ln_post_w = get_f32("encoder.ln_post.weight");
            weights.ln_post_b = get_f32("encoder.ln_post.bias");
            weights.proj1_w = get_ptr(canon_w1);
            weights.proj1_b = get_f32(canon_b1);
            weights.proj2_w = get_ptr(canon_w2);
            weights.proj2_b = get_f32(canon_b2);

            gpu = audio_kernels::audio_gpu_create(device, max_positions, weights);
        }

        ~Impl()
        {
            if (gpu)
            {
                audio_kernels::audio_gpu_destroy(gpu);
                gpu = nullptr;
            }
        }
    };

    AudioEncoder::AudioEncoder(const std::string &audio_gguf_path,
                               const std::string &projector_gguf_path, int device)
        : impl_(std::make_unique<Impl>(audio_gguf_path, projector_gguf_path, device))
    {
    }

    AudioEncoder::~AudioEncoder() = default;

    bool AudioEncoder::encode_unit(const float *pcm32, int num_samples,
                                   std::vector<float> &out_10x2048)
    {
        if (!pcm32 || num_samples <= 0 || num_samples > kUnitSamples)
            return false;
        std::vector<float> unit(kUnitSamples, 0.0f);
        std::memcpy(unit.data(), pcm32, static_cast<size_t>(num_samples) * sizeof(float));
        std::vector<float> mel;
        const int T_mel = impl_->mel.compute(unit.data(), kUnitSamples, mel);
        if (T_mel != kUnitMelFrames)
            return false;
        out_10x2048.resize(10 * kOutDim);
        const int got = audio_kernels::audio_gpu_forward(impl_->gpu, mel.data(), T_mel,
                                                         out_10x2048.data(), 10);
        if (got != 10)
        {
            out_10x2048.clear();
            return false;
        }
        return true;
    }

    bool AudioEncoder::encode_unit(const int16_t *pcm16, int num_samples,
                                   std::vector<float> &out_10x2048)
    {
        if (!pcm16 || num_samples <= 0 || num_samples > kUnitSamples)
            return false;
        std::vector<float> f(static_cast<size_t>(num_samples));
        for (int i = 0; i < num_samples; ++i)
            f[static_cast<size_t>(i)] = static_cast<float>(pcm16[i]) * (1.0f / 32768.0f);
        return encode_unit(f.data(), num_samples, out_10x2048);
    }

    bool AudioEncoder::encode_offline(const float *pcm32, int num_samples,
                                      std::vector<float> &out_tokens)
    {
        if (!pcm32 || num_samples < kHopLength)
            return false;
        std::vector<float> mel;
        const int T_mel = impl_->mel.compute(pcm32, num_samples, mel);
        if (T_mel <= 0)
            return false;
        const int T_conv = (T_mel + 1) / 2;
        if (T_conv < ak::kPoolStep)
            return false;
        const int n_out = T_conv / ak::kPoolStep;
        out_tokens.resize(static_cast<size_t>(n_out) * kOutDim);
        reset();
        bool ok = false;
        try
        {
            const int got = audio_kernels::audio_gpu_forward(impl_->gpu, mel.data(), T_mel,
                                                             out_tokens.data(), n_out);
            ok = (got == n_out);
        }
        catch (...)
        {
            reset();
            throw;
        }
        reset();
        if (!ok)
            out_tokens.clear();
        return ok;
    }

    bool AudioEncoder::encode_offline(const int16_t *pcm16, int num_samples,
                                      std::vector<float> &out_tokens)
    {
        if (!pcm16 || num_samples < kHopLength)
            return false;
        std::vector<float> f(static_cast<size_t>(num_samples));
        for (int i = 0; i < num_samples; ++i)
            f[static_cast<size_t>(i)] = static_cast<float>(pcm16[i]) * (1.0f / 32768.0f);
        return encode_offline(f.data(), num_samples, out_tokens);
    }

    void AudioEncoder::reset()
    {
        if (impl_ && impl_->gpu)
            audio_kernels::audio_gpu_reset(impl_->gpu);
    }

    int AudioEncoder::device() const { return impl_->device; }
    int AudioEncoder::position() const
    {
        return impl_ && impl_->gpu ? audio_kernels::audio_gpu_position(impl_->gpu) : 0;
    }
    int AudioEncoder::layers() const { return impl_->weights.num_layers; }
    int AudioEncoder::hidden_dim() const { return kHidden; }
    int AudioEncoder::output_dim() const { return kOutDim; }
    int AudioEncoder::pool_step() const { return ak::kPoolStep; }
    int AudioEncoder::max_positions() const { return impl_->max_positions; }
} // namespace lajilao::models::minicpm_o
