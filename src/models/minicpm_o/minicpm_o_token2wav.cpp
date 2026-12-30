// MiniCPM-o 5.5 Token2Wav (O5) standalone implementation.
// Encoder (UpsampleConformerEncoderV2) + DiT flow matching + causal HiFT.
// All compute runs in FP32 on one explicit CUDA device (sm_75).

#include "lajilao/models/minicpm_o/minicpm_o_token2wav.hpp"
#include "lajilao/kernels/minicpm_o/minicpm_o_t2w.hpp"
#include "lajilao/core/device.hpp"
#include "lajilao/core/gguf.hpp"
#include "lajilao/core/mmap_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace lajilao::models::minicpm_o
{
    namespace
    {
        namespace gpu = ::lajilao::models::minicpm_o::t2w;

        [[noreturn]] void fail(const std::string &msg)
        {
            throw std::runtime_error("MiniCPM-o Token2Wav: " + msg);
        }

        struct DevBuf
        {
            gpu::GpuCore *core = nullptr;
            void *ptr = nullptr;
            size_t bytes = 0;

            DevBuf() = default;
            DevBuf(gpu::GpuCore *c, size_t b) : core(c) { allocate(b); }
            ~DevBuf() { reset(); }
            DevBuf(const DevBuf &) = delete;
            DevBuf &operator=(const DevBuf &) = delete;
            DevBuf(DevBuf &&o) noexcept : core(o.core), ptr(o.ptr), bytes(o.bytes)
            {
                o.core = nullptr;
                o.ptr = nullptr;
                o.bytes = 0;
            }
            DevBuf &operator=(DevBuf &&o) noexcept
            {
                if (this != &o)
                {
                    reset();
                    core = o.core;
                    ptr = o.ptr;
                    bytes = o.bytes;
                    o.core = nullptr;
                    o.ptr = nullptr;
                    o.bytes = 0;
                }
                return *this;
            }
            void reset()
            {
                if (ptr && core)
                    gpu::gpu_free(core, ptr, bytes);
                ptr = nullptr;
                bytes = 0;
            }
            void allocate(size_t b)
            {
                reset();
                bytes = b;
                ptr = gpu::gpu_alloc(core, b);
            }
            void allocate(gpu::GpuCore *c, size_t b)
            {
                reset();
                core = c;
                bytes = b;
                ptr = gpu::gpu_alloc(core, b);
            }
            float *f() { return static_cast<float *>(ptr); }
            const float *f() const { return static_cast<const float *>(ptr); }
            float *f(size_t off_floats) { return static_cast<float *>(ptr) + off_floats; }
            const float *f(size_t off_floats) const { return static_cast<const float *>(ptr) + off_floats; }
        };

        struct Weight
        {
            DevBuf buf;
            std::array<int, 4> ne{1, 1, 1, 1};
            int ndims = 0;
        };

        struct Scratch
        {
            gpu::GpuCore *core = nullptr;
            DevBuf buf;
            size_t capacity = 0;
            void ensure(size_t floats)
            {
                if (floats > capacity)
                {
                    capacity = floats;
                    buf.allocate(core, capacity * sizeof(float));
                }
            }
            float *f() { return buf.f(); }
        };

        inline float span_value(int i, int steps)
        {
            constexpr float pi = 3.14159265358979323846f;
            const float u = static_cast<float>(i) / static_cast<float>(steps);
            return 1.0f - std::cos(u * 0.5f * pi);
        }

        void make_relpos_table(int size, std::vector<float> &out)
        {
            const int C = 512;
            const int half = C / 2;
            const int Tp = 2 * size - 1;
            out.assign(static_cast<size_t>(Tp) * C, 0.0f);
            const float log10000 = std::log(10000.0f);
            std::array<float, 256> div{};
            for (int k = 0; k < half; ++k)
                div[k] = std::exp(-(log10000 / static_cast<float>(C)) * static_cast<float>(2 * k));
            for (int idx = 0; idx < Tp; ++idx)
            {
                const int d = idx - (size - 1);
                const int ad = d < 0 ? -d : d;
                float *row = out.data() + static_cast<size_t>(idx) * C;
                for (int k = 0; k < half; ++k)
                {
                    const float angle = static_cast<float>(ad) * div[k];
                    const float sn = std::sin(angle);
                    const float cs = std::cos(angle);
                    row[2 * k] = (d < 0) ? sn : ((d > 0) ? -sn : 0.0f);
                    if (2 * k + 1 < C)
                        row[2 * k + 1] = cs;
                }
            }
        }

        void make_timestep_embedding(float t_scaled, std::array<float, 256> &out)
        {
            const int half = 128;
            const int max_period = 10000;
            for (int j = 0; j < half; ++j)
            {
                const float freq = std::exp(-std::log(static_cast<float>(max_period)) *
                                            static_cast<float>(j) / static_cast<float>(half));
                const float arg = t_scaled * freq;
                out[j] = std::cos(arg);
                out[j + half] = std::sin(arg);
            }
        }
    } // namespace

    struct Token2Wav::Impl
    {
        std::string dir;
        int device = 0;
        gpu::GpuCore *core = nullptr;

        std::unordered_map<std::string, Weight> weights;

        // Flow state
        int prompt_frames = 0;
        int prompt_tokens = 0;
        int steps = 5;
        int tok_valid = 0;
        int mel_valid = 0;
        int est_frames = 0;
        int noise_frames = 0;
        std::vector<float> noise_bct;
        std::vector<float> spk_host;
        DevBuf spk_proj;
        DevBuf conf_cnn; // [6][512]
        struct ConfLayer
        {
            DevBuf k, v; // [max_cap][512]
            int max_cap = 0;
        };
        std::array<ConfLayer, 10> conf_layers;
        struct DitSlot
        {
            DevBuf cnn; // [2][2][1024]
            DevBuf k, v; // [2][max_cap][512]
            int max_cap = 0;
        };
        std::vector<DitSlot> dit_slots;
        DevBuf dsp_tables; // 336 floats
        Scratch scratch;

        // Streaming/decode state
        std::vector<int32_t> pending;
        bool finalized = false;
        bool any_window = false;
        bool prefix_need = false;
        bool prefix_done = false;
        int emitted_frames = 0;
        std::vector<float> mel_all; // time-major [frames*80]

        Impl(const std::string &token2wav_dir, int dev) : dir(token2wav_dir), device(dev)
        {
            core = gpu::gpu_create(device);
            scratch.core = core;
            try
            {
                load_gguf(dir + "/encoder.gguf");
                load_gguf(dir + "/flow_matching.gguf");
                load_gguf(dir + "/flow_extra.gguf");
                load_gguf(dir + "/causal_hift.gguf");
                build_dsp_tables();
            }
            catch (...)
            {
                weights.clear();
                conf_cnn.reset();
                for (auto &l : conf_layers) { l.k.reset(); l.v.reset(); }
                dit_slots.clear();
                spk_proj.reset();
                dsp_tables.reset();
                scratch.buf.reset();
                gpu::gpu_destroy(core);
                core = nullptr;
                throw;
            }
        }

        ~Impl()
        {
            if (core)
            {
                gpu::gpu_sync(core);
                weights.clear();
                conf_cnn.reset();
                for (auto &l : conf_layers) { l.k.reset(); l.v.reset(); }
                dit_slots.clear();
                spk_proj.reset();
                dsp_tables.reset();
                scratch.buf.reset();
                gpu::gpu_destroy(core);
                core = nullptr;
            }
        }

        void build_dsp_tables()
        {
            std::array<float, 336> tab{};
            constexpr float pi = 3.14159265358979323846f;
            for (int n = 0; n < 16; ++n)
                tab[n] = 0.5f - 0.5f * std::cos(2.0f * pi * static_cast<float>(n) / 16.0f);
            for (int n = 0; n < 16; ++n)
            {
                tab[16 + n] = tab[n] * tab[n];
                tab[32 + n] = std::cos(pi * static_cast<float>(n));
            }
            for (int k = 0; k < 9; ++k)
            {
                for (int n = 0; n < 16; ++n)
                {
                    const float ang = (2.0f * pi / 16.0f) * static_cast<float>(k * n);
                    tab[48 + k * 16 + n] = std::cos(ang);
                    tab[48 + 144 + k * 16 + n] = std::sin(ang);
                }
            }
            dsp_tables.allocate(core, tab.size() * sizeof(float));
            gpu::gpu_upload(core, dsp_tables.ptr, tab.data(), tab.size() * sizeof(float));
        }

        void load_gguf(const std::string &path)
        {
            gguf::ModelIndex idx = gguf::load_gguf_index(path);
            MappedFile map(path);
            for (const auto &t : idx.tensors)
            {
                if (t.type != 0)
                    fail("non-F32 tensor '" + t.name + "' in " + path);
                if (t.dims.empty() || t.dims.size() > 4)
                    fail("bad rank for tensor '" + t.name + "'");
                size_t nbytes = static_cast<size_t>(gguf::tensor_nbytes(t.type, t.dims));
                if (nbytes != t.num_bytes)
                    fail("size mismatch for tensor '" + t.name + "'");
                Weight w;
                w.ndims = static_cast<int>(t.dims.size());
                for (int i = 0; i < 4; ++i)
                    w.ne[i] = (i < w.ndims) ? static_cast<int>(t.dims[i]) : 1;
                w.buf.allocate(core, nbytes);
                const uint8_t *src = map.data() + idx.payload_offset + t.offset;
                gpu::gpu_upload(core, w.buf.ptr, src, nbytes);
                weights.emplace(t.name, std::move(w));
            }
        }

        const Weight &getw(const std::string &name) const
        {
            auto it = weights.find(name);
            if (it == weights.end())
                fail("missing weight '" + name + "'");
            return it->second;
        }
        const float *w(const std::string &name) const { return getw(name).buf.f(); }
        const float *wb(const std::string &name) const { return getw(name).buf.f(); }
        int wdim(const std::string &name, int i) const
        {
            const Weight &x = getw(name);
            return (i < x.ndims) ? x.ne[i] : 1;
        }

        DevBuf linear_dev(const DevBuf &x, const std::string &wn, const std::string &bn,
                          int rows, int K, int N)
        {
            DevBuf y(core, static_cast<size_t>(rows) * N * sizeof(float));
            gpu::linear(core, y.f(), x.f(), w(wn), wb(bn), rows, K, N);
            return y;
        }

        DevBuf conv_dev(const DevBuf &x, int T, const std::string &wn, const std::string &bn,
                        int stride, int dilation, int left, int right, int pad_mode,
                        int *out_T = nullptr)
        {
            const Weight &wt = getw(wn);
            const int K = wt.ne[0];
            const int Cin = wt.ne[1];
            const int Cout = wt.ne[2];
            const int Tout = gpu::conv1d_out_len(T, K, stride, dilation, left, right);
            if (Tout <= 0)
                fail("empty conv output for " + wn);
            DevBuf y(core, static_cast<size_t>(Tout) * Cout * sizeof(float));
            gpu::conv1d(core, y.f(), x.f(), wt.buf.f(), wb(bn), T, Cin, Cout, K, stride,
                        dilation, left, right, pad_mode, Tout);
            if (out_T)
                *out_T = Tout;
            return y;
        }

        // ---------- cache helpers ----------
        void copy_rows(DevBuf &dst, int dst_row, const DevBuf &src, int src_row, int rows, int cols)
        {
            if (rows <= 0)
                return;
            const size_t bytes = static_cast<size_t>(rows) * cols * sizeof(float);
            gpu::gpu_copy(core, dst.f(static_cast<size_t>(dst_row) * cols),
                          src.f(static_cast<size_t>(src_row) * cols), bytes);
        }

        void crop_rows(DevBuf &buf, int old_len, int prompt_len, int keep, int cols)
        {
            const int src_row = old_len - keep;
            if (src_row <= prompt_len)
                return;
            const size_t floats = static_cast<size_t>(keep) * cols;
            scratch.ensure(floats);
            gpu::gpu_copy(core, scratch.f(), buf.f(static_cast<size_t>(src_row) * cols),
                          floats * sizeof(float));
            gpu::gpu_copy(core, buf.f(static_cast<size_t>(prompt_len) * cols), scratch.f(),
                          floats * sizeof(float));
        }

        void crop_kv_pair(DevBuf &k, DevBuf &v, int old_len, int prompt_len, int keep, int cols)
        {
            if (old_len <= prompt_len + keep)
                return;
            const int src_row = old_len - keep;
            const size_t floats = static_cast<size_t>(keep) * cols;
            scratch.ensure(floats);
            gpu::gpu_copy(core, scratch.f(), k.f(static_cast<size_t>(src_row) * cols), floats * sizeof(float));
            gpu::gpu_copy(core, k.f(static_cast<size_t>(prompt_len) * cols), scratch.f(), floats * sizeof(float));
            gpu::gpu_copy(core, scratch.f(), v.f(static_cast<size_t>(src_row) * cols), floats * sizeof(float));
            gpu::gpu_copy(core, v.f(static_cast<size_t>(prompt_len) * cols), scratch.f(), floats * sizeof(float));
        }

        // ---------- prompt cache ----------
        bool reset_voice_cache(const std::string &ref)
        {
            std::string path;
            if (ref.empty() || ref == "default" || ref == "prompt_cache" || ref == "prompt_cache.gguf")
                path = dir + "/prompt_cache.gguf";
            else
            {
                path = ref;
                if (path.size() >= 4 && path.substr(path.size() - 4) == ".wav")
                    return false;
            }

            gguf::ModelIndex idx;
            MappedFile map;
            try
            {
                idx = gguf::load_gguf_index(path);
                map.open(path);
            }
            catch (...) { return false; }

            auto tensor_raw = [&](const std::string &name) -> const float * {
                const gguf::Tensor *t = idx.tensor(name);
                if (!t || t->type != 0)
                    fail("missing/invalid prompt cache tensor " + name);
                return reinterpret_cast<const float *>(map.data() + idx.payload_offset + t->offset);
            };
            auto tensor_ne = [&](const std::string &name, int i) -> int {
                const gguf::Tensor *t = idx.tensor(name);
                if (!t || i >= static_cast<int>(t->dims.size()))
                    fail("missing prompt cache tensor " + name);
                return static_cast<int>(t->dims[i]);
            };

            const float *spk = tensor_raw("prompt_cache.spk_cb");
            spk_host.assign(spk, spk + 192);

            const int conf_att_T = tensor_ne("prompt_cache.conformer_att_cache", 1);
            const int conf_att_H = tensor_ne("prompt_cache.conformer_att_cache", 2);
            const int conf_att_L = tensor_ne("prompt_cache.conformer_att_cache", 3);
            const int est_cnn_slots = tensor_ne("prompt_cache.estimator_cnn_cache", 2);
            const int est_att_T = tensor_ne("prompt_cache.estimator_att_cache", 1);
            const int est_att_planes = tensor_ne("prompt_cache.estimator_att_cache", 2);
            const int est_att_B = tensor_ne("prompt_cache.estimator_att_cache", 3);
            if (conf_att_H != 8 || conf_att_L != 10 || est_att_B != 2 ||
                conf_att_T != est_att_T || (conf_att_T % 2) != 0 ||
                tensor_ne("prompt_cache.conformer_att_cache", 0) != 128 ||
                tensor_ne("prompt_cache.estimator_cnn_cache", 0) != 1024 ||
                tensor_ne("prompt_cache.estimator_cnn_cache", 1) != 2 ||
                tensor_ne("prompt_cache.estimator_cnn_cache", 3) != 2 ||
                tensor_ne("prompt_cache.estimator_att_cache", 0) != 128)
                return false;
            steps = est_cnn_slots / 16;
            if (steps < 1 || steps > 16 || est_cnn_slots != steps * 16 || steps != 5)
                return false;
            if (est_att_planes != steps * 16 * 8)
                return false;
            prompt_frames = conf_att_T;
            prompt_tokens = conf_att_T / 2;

            // reset state
            conf_cnn.allocate(core, 6 * 512 * sizeof(float));
            gpu::gpu_upload(core, conf_cnn.ptr, tensor_raw("prompt_cache.conformer_cnn_cache"),
                            6 * 512 * sizeof(float));

            const int max_tok = prompt_tokens + 50 + 64;
            const int max_mel = prompt_frames + 100 + 64;
            {
                const float *raw = tensor_raw("prompt_cache.conformer_att_cache");
                std::vector<float> kbuf, vbuf;
                for (int l = 0; l < 10; ++l)
                {
                    const bool tok = l < 6;
                    const int valid = tok ? prompt_tokens : prompt_frames;
                    const int cap = tok ? max_tok : max_mel;
                    conf_layers[l].max_cap = cap;
                    conf_layers[l].k.allocate(core, static_cast<size_t>(cap) * 512 * sizeof(float));
                    conf_layers[l].v.allocate(core, static_cast<size_t>(cap) * 512 * sizeof(float));
                    kbuf.assign(static_cast<size_t>(valid) * 512, 0.0f);
                    vbuf.assign(static_cast<size_t>(valid) * 512, 0.0f);
                    for (int t = 0; t < valid; ++t)
                    {
                        for (int h = 0; h < 8; ++h)
                        {
                            const float *base = raw + static_cast<size_t>(128) *
                                                          (t + static_cast<size_t>(conf_att_T) *
                                                                   (h + 8 * l));
                            float *kd = kbuf.data() + static_cast<size_t>(t) * 512 + h * 64;
                            float *vd = vbuf.data() + static_cast<size_t>(t) * 512 + h * 64;
                            for (int d = 0; d < 64; ++d)
                            {
                                kd[d] = base[d];
                                vd[d] = base[64 + d];
                            }
                        }
                    }
                    gpu::gpu_upload(core, conf_layers[l].k.ptr, kbuf.data(), kbuf.size() * sizeof(float));
                    gpu::gpu_upload(core, conf_layers[l].v.ptr, vbuf.data(), vbuf.size() * sizeof(float));
                }
            }

            dit_slots.clear();
            dit_slots.resize(static_cast<size_t>(steps) * 16);
            {
                const float *raw_cnn = tensor_raw("prompt_cache.estimator_cnn_cache");
                const float *raw_att = tensor_raw("prompt_cache.estimator_att_cache");
                const int max_cap = prompt_frames + 100 + 64;
                std::vector<float> cbuf(2 * 2 * 1024);
                std::vector<float> kbuf, vbuf;
                for (int s = 0; s < steps * 16; ++s)
                {
                    DitSlot &slot = dit_slots[s];
                    slot.max_cap = max_cap;
                    slot.cnn.allocate(core, 2 * 2 * 1024 * sizeof(float));
                    slot.k.allocate(core, static_cast<size_t>(2) * max_cap * 512 * sizeof(float));
                    slot.v.allocate(core, static_cast<size_t>(2) * max_cap * 512 * sizeof(float));
                    for (int b = 0; b < 2; ++b)
                    {
                        for (int t = 0; t < 2; ++t)
                        {
                            for (int c = 0; c < 1024; ++c)
                            {
                                const size_t ridx = static_cast<size_t>(c) +
                                                    1024ull * (t + 2ull * (s + static_cast<size_t>(est_cnn_slots) * b));
                                cbuf[(b * 2 + t) * 1024 + c] = raw_cnn[ridx];
                            }
                        }
                    }
                    gpu::gpu_upload(core, slot.cnn.ptr, cbuf.data(), cbuf.size() * sizeof(float));

                    for (int b = 0; b < 2; ++b)
                    {
                        kbuf.assign(static_cast<size_t>(prompt_frames) * 512, 0.0f);
                        vbuf.assign(static_cast<size_t>(prompt_frames) * 512, 0.0f);
                        for (int t = 0; t < prompt_frames; ++t)
                        {
                            for (int h = 0; h < 8; ++h)
                            {
                                const float *base = raw_att + static_cast<size_t>(128) *
                                                                (t + static_cast<size_t>(est_att_T) *
                                                                         ((s * 8 + h) + static_cast<size_t>(est_att_planes) * b));
                                float *kd = kbuf.data() + static_cast<size_t>(t) * 512 + h * 64;
                                float *vd = vbuf.data() + static_cast<size_t>(t) * 512 + h * 64;
                                for (int d = 0; d < 64; ++d)
                                {
                                    kd[d] = base[d];
                                    vd[d] = base[64 + d];
                                }
                            }
                        }
                        gpu::gpu_upload(core, slot.k.f(static_cast<size_t>(b) * max_cap * 512), kbuf.data(),
                                        kbuf.size() * sizeof(float));
                        gpu::gpu_upload(core, slot.v.f(static_cast<size_t>(b) * max_cap * 512), vbuf.data(),
                                        vbuf.size() * sizeof(float));
                    }
                }
            }

            tok_valid = prompt_tokens;
            mel_valid = prompt_frames;
            est_frames = prompt_frames;
            // noise buffer (matches llama.cpp-omni O5Session::init_noise)
            noise_frames = prompt_frames + 100 + 56;
            noise_bct.resize(static_cast<size_t>(80) * noise_frames);
            {
                std::mt19937 rng{42};
                std::normal_distribution<float> dist(0.0f, 1.0f);
                for (float &v : noise_bct)
                    v = dist(rng);
            }

            // speaker projection: l2norm(spk, eps=1e-12) @ spk_affine(192->80)
            {
                DevBuf spk_dev(core, 192 * sizeof(float));
                gpu::gpu_upload(core, spk_dev.ptr, spk_host.data(), 192 * sizeof(float));
                DevBuf spk_norm(core, 192 * sizeof(float));
                gpu::l2_normalize(core, spk_norm.f(), spk_dev.f(), 192, 1e-12f);
                spk_proj.allocate(core, 80 * sizeof(float));
                gpu::linear(core, spk_proj.f(), spk_norm.f(), w("spk_embed_affine_layer.weight"),
                            wb("spk_embed_affine_layer.bias"), 1, 192, 80);
            }

            pending.clear();
            finalized = false;
            any_window = false;
            prefix_need = false;
            prefix_done = false;
            emitted_frames = 0;
            mel_all.clear();
            gpu::gpu_sync(core);
            return true;
        }

        // ---------- conformer layer ----------
        void conformer_layer(DevBuf &x, ConfLayer &cache, int Tq, int L_old, int layer,
                             const DevBuf &pos_table, bool mel_layer)
        {
            const std::string prefix = mel_layer ? ("up_encoders." + std::to_string(layer - 6) + ".")
                                                 : ("encoders." + std::to_string(layer) + ".");
            const int Tk = L_old + Tq;
            const int Tp = 2 * Tk - 1;

            // pre-norm attention
            DevBuf xn(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            gpu::layernorm_rows(core, xn.f(), x.f(), w(prefix + "norm_mha.weight"),
                                wb(prefix + "norm_mha.bias"), Tq, 512, 1e-12f);
            DevBuf q(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            DevBuf k(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            DevBuf v(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            gpu::linear(core, q.f(), xn.f(), w(prefix + "self_attn.linear_q.weight"),
                        wb(prefix + "self_attn.linear_q.bias"), Tq, 512, 512);
            gpu::linear(core, k.f(), xn.f(), w(prefix + "self_attn.linear_k.weight"),
                        wb(prefix + "self_attn.linear_k.bias"), Tq, 512, 512);
            gpu::linear(core, v.f(), xn.f(), w(prefix + "self_attn.linear_v.weight"),
                        wb(prefix + "self_attn.linear_v.bias"), Tq, 512, 512);

            DevBuf kt(core, static_cast<size_t>(Tk) * 512 * sizeof(float));
            DevBuf vt(core, static_cast<size_t>(Tk) * 512 * sizeof(float));
            if (L_old > 0)
            {
                gpu::gpu_copy(core, kt.f(), cache.k.f(), static_cast<size_t>(L_old) * 512 * sizeof(float));
                gpu::gpu_copy(core, vt.f(), cache.v.f(), static_cast<size_t>(L_old) * 512 * sizeof(float));
            }
            gpu::gpu_copy(core, kt.f(static_cast<size_t>(L_old) * 512), k.f(),
                          static_cast<size_t>(Tq) * 512 * sizeof(float));
            gpu::gpu_copy(core, vt.f(static_cast<size_t>(L_old) * 512), v.f(),
                          static_cast<size_t>(Tq) * 512 * sizeof(float));

            DevBuf p(core, static_cast<size_t>(Tp) * 512 * sizeof(float));
            gpu::linear(core, p.f(), pos_table.f(), w(prefix + "self_attn.linear_pos.weight"), nullptr,
                        Tp, 512, 512);
            DevBuf att(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            gpu::attention_relpos(core, att.f(), q.f(), kt.f(), vt.f(), p.f(),
                                  w(prefix + "self_attn.pos_bias_u"),
                                  w(prefix + "self_attn.pos_bias_v"), Tq, Tk, 8, 64);
            DevBuf att_out(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            gpu::linear(core, att_out.f(), att.f(), w(prefix + "self_attn.linear_out.weight"),
                        wb(prefix + "self_attn.linear_out.bias"), Tq, 512, 512);
            gpu::add_inplace(core, x.f(), att_out.f(), static_cast<size_t>(Tq) * 512);

            // update cache (append new K/V at L_old; crop happens later)
            if (L_old + Tq <= cache.max_cap)
            {
                gpu::gpu_copy(core, cache.k.f(static_cast<size_t>(L_old) * 512), k.f(),
                              static_cast<size_t>(Tq) * 512 * sizeof(float));
                gpu::gpu_copy(core, cache.v.f(static_cast<size_t>(L_old) * 512), v.f(),
                              static_cast<size_t>(Tq) * 512 * sizeof(float));
            }

            // pre-norm FFN
            DevBuf xf(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            gpu::layernorm_rows(core, xf.f(), x.f(), w(prefix + "norm_ff.weight"),
                                wb(prefix + "norm_ff.bias"), Tq, 512, 1e-12f);
            DevBuf ff1(core, static_cast<size_t>(Tq) * 2048 * sizeof(float));
            gpu::linear(core, ff1.f(), xf.f(), w(prefix + "feed_forward.w_1.weight"),
                        wb(prefix + "feed_forward.w_1.bias"), Tq, 512, 2048);
            gpu::silu_out(core, ff1.f(), ff1.f(), static_cast<size_t>(Tq) * 2048);
            DevBuf ff2(core, static_cast<size_t>(Tq) * 512 * sizeof(float));
            gpu::linear(core, ff2.f(), ff1.f(), w(prefix + "feed_forward.w_2.weight"),
                        wb(prefix + "feed_forward.w_2.bias"), Tq, 2048, 512);
            gpu::add_inplace(core, x.f(), ff2.f(), static_cast<size_t>(Tq) * 512);
        }

        // ---------- DiT estimator ----------
        void update_dit_cache(DitSlot &slot, int L_old, const DevBuf &knew, const DevBuf &vnew,
                              int T, int cap, int prompt_len)
        {
            const int max_cap = slot.max_cap;
            const int C = 512;
            auto append_or_shift = [&](DevBuf &cache, const DevBuf &nw) {
                if (L_old + T <= cap)
                {
                    for (int b = 0; b < 2; ++b)
                    {
                        gpu::gpu_copy(core,
                                      cache.f((static_cast<size_t>(b) * max_cap + L_old) * C),
                                      nw.f(static_cast<size_t>(b) * T * C),
                                      static_cast<size_t>(T) * C * sizeof(float));
                    }
                }
                else
                {
                    const int drop = L_old + T - cap;
                    const int old_hist = L_old - prompt_len;
                    const int aft = old_hist - drop;
                    if (aft > 0)
                    {
                        const size_t floats = static_cast<size_t>(aft) * C;
                        scratch.ensure(floats);
                        for (int b = 0; b < 2; ++b)
                        {
                            const size_t base = static_cast<size_t>(b) * max_cap * C;
                            gpu::gpu_copy(core, scratch.f(), cache.f(base + static_cast<size_t>(prompt_len + drop) * C),
                                          floats * sizeof(float));
                            gpu::gpu_copy(core, cache.f(base + static_cast<size_t>(prompt_len) * C),
                                          scratch.f(), floats * sizeof(float));
                        }
                    }
                    const int dst = cap - T;
                    for (int b = 0; b < 2; ++b)
                    {
                        gpu::gpu_copy(core,
                                      cache.f((static_cast<size_t>(b) * max_cap + dst) * C),
                                      nw.f(static_cast<size_t>(b) * T * C),
                                      static_cast<size_t>(T) * C * sizeof(float));
                    }
                }
            };
            append_or_shift(slot.k, knew);
            append_or_shift(slot.v, vnew);
        }

        void dit_forward(DevBuf &x, const DevBuf &mu, int T)
        {
            const int steps_n = steps;
            const int B = 2;
            const int hidden = 512;
            const int L_old = est_frames;
            const int cap = prompt_frames + 100;
            const int Tk = L_old + T;

            for (int step = 0; step < steps_n; ++step)
            {
                const float t_scalar = span_value(step, steps_n);
                const float dt = span_value(step + 1, steps_n) - t_scalar;
                std::array<float, 256> temb{};
                make_timestep_embedding(t_scalar * 1000.0f, temb);
                DevBuf temb_d(core, 256 * sizeof(float));
                gpu::gpu_upload(core, temb_d.ptr, temb.data(), temb.size() * sizeof(float));
                DevBuf c0(core, hidden * sizeof(float));
                gpu::linear(core, c0.f(), temb_d.f(), w("estimator.t_embedder.mlp.0.weight"),
                            wb("estimator.t_embedder.mlp.0.bias"), 1, 256, hidden);
                gpu::silu_out(core, c0.f(), c0.f(), hidden);
                DevBuf c(core, hidden * sizeof(float));
                gpu::linear(core, c.f(), c0.f(), w("estimator.t_embedder.mlp.2.weight"),
                            wb("estimator.t_embedder.mlp.2.bias"), 1, hidden, hidden);
                DevBuf c_silu(core, hidden * sizeof(float));
                gpu::silu_out(core, c_silu.f(), c.f(), hidden);

                DevBuf xin(core, static_cast<size_t>(B) * T * 320 * sizeof(float));
                gpu::build_dit_input(core, xin.f(), x.f(), mu.f(), spk_proj.f(), T);
                DevBuf h(core, static_cast<size_t>(B) * T * hidden * sizeof(float));
                gpu::linear(core, h.f(), xin.f(), w("estimator.in_proj.weight"),
                            wb("estimator.in_proj.bias"), B * T, 320, hidden);
                const int rows = B * T;

                for (int blk = 0; blk < 16; ++blk)
                {
                    const std::string bp = "estimator.blocks." + std::to_string(blk) + ".";
                    DevBuf ada(core, 4608 * sizeof(float));
                    gpu::linear(core, ada.f(), c_silu.f(), w(bp + "adaLN_modulation.1.weight"),
                                wb(bp + "adaLN_modulation.1.bias"), 1, hidden, 4608);
                    const float *shift_msa = ada.f(0);
                    const float *scale_msa = ada.f(512);
                    const float *gate_msa = ada.f(1024);
                    const float *shift_mlp = ada.f(1536);
                    const float *scale_mlp = ada.f(2048);
                    const float *gate_mlp = ada.f(2560);
                    const float *shift_conv = ada.f(3072);
                    const float *scale_conv = ada.f(3584);
                    const float *gate_conv = ada.f(4096);

                    DevBuf norm1(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::layernorm_rows(core, norm1.f(), h.f(), nullptr, nullptr, rows, hidden, 1e-6f);
                    DevBuf mod1(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::modulate_rows(core, mod1.f(), norm1.f(), shift_msa, scale_msa, rows, hidden);

                    DevBuf q(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    DevBuf k(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    DevBuf v(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::linear(core, q.f(), mod1.f(), w(bp + "attn.to_q.weight"),
                                wb(bp + "attn.to_q.bias"), rows, hidden, hidden);
                    gpu::linear(core, k.f(), mod1.f(), w(bp + "attn.to_k.weight"),
                                wb(bp + "attn.to_k.bias"), rows, hidden, hidden);
                    gpu::linear(core, v.f(), mod1.f(), w(bp + "attn.to_v.weight"),
                                wb(bp + "attn.to_v.bias"), rows, hidden, hidden);
                    gpu::layernorm_rows(core, q.f(), q.f(), w(bp + "attn.q_norm.weight"),
                                        wb(bp + "attn.q_norm.bias"), rows * 8, 64, 1e-5f);
                    gpu::layernorm_rows(core, k.f(), k.f(), w(bp + "attn.k_norm.weight"),
                                        wb(bp + "attn.k_norm.bias"), rows * 8, 64, 1e-5f);

                    DitSlot &slot = dit_slots[static_cast<size_t>(step) * 16 + blk];
                    DevBuf kt(core, static_cast<size_t>(B) * Tk * hidden * sizeof(float));
                    DevBuf vt(core, static_cast<size_t>(B) * Tk * hidden * sizeof(float));
                    for (int b = 0; b < B; ++b)
                    {
                        const size_t base_old = static_cast<size_t>(b) * slot.max_cap * hidden;
                        gpu::gpu_copy(core, kt.f(static_cast<size_t>(b) * Tk * hidden),
                                      slot.k.f(base_old), static_cast<size_t>(L_old) * hidden * sizeof(float));
                        gpu::gpu_copy(core, vt.f(static_cast<size_t>(b) * Tk * hidden),
                                      slot.v.f(base_old), static_cast<size_t>(L_old) * hidden * sizeof(float));
                        gpu::gpu_copy(core, kt.f((static_cast<size_t>(b) * Tk + L_old) * hidden),
                                      k.f(static_cast<size_t>(b) * T * hidden),
                                      static_cast<size_t>(T) * hidden * sizeof(float));
                        gpu::gpu_copy(core, vt.f((static_cast<size_t>(b) * Tk + L_old) * hidden),
                                      v.f(static_cast<size_t>(b) * T * hidden),
                                      static_cast<size_t>(T) * hidden * sizeof(float));
                    }
                    DevBuf ctx(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::attention_plain(core, ctx.f(), q.f(), kt.f(), vt.f(), B, T, Tk, 8, 64);
                    DevBuf proj(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::linear(core, proj.f(), ctx.f(), w(bp + "attn.proj.weight"),
                                wb(bp + "attn.proj.bias"), rows, hidden, hidden);
                    gpu::add_scaled_rowvec(core, h.f(), proj.f(), gate_msa, rows, hidden);
                    update_dit_cache(slot, L_old, k, v, T, cap, prompt_frames);

                    DevBuf norm3(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::layernorm_rows(core, norm3.f(), h.f(), nullptr, nullptr, rows, hidden, 1e-6f);
                    DevBuf mod3(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::modulate_rows(core, mod3.f(), norm3.f(), shift_conv, scale_conv, rows, hidden);

                    DevBuf conv1(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    // conv1 + cache1 (per batch)
                    {
                        const int K = 3;
                        const int Tin = 2 + T;
                        DevBuf joined(core, static_cast<size_t>(Tin) * hidden * sizeof(float));
                        for (int b = 0; b < B; ++b)
                        {
                            const size_t cbase = static_cast<size_t>(b) * 2 * 1024;
                            // cache row0, row1 conv1 part
                            gpu::gpu_copy(core, joined.f(0), slot.cnn.f(cbase + 0 * 1024),
                                          512 * sizeof(float));
                            gpu::gpu_copy(core, joined.f(512), slot.cnn.f(cbase + 1 * 1024),
                                          512 * sizeof(float));
                            gpu::gpu_copy(core, joined.f(2 * 512),
                                          mod3.f(static_cast<size_t>(b) * T * hidden),
                                          static_cast<size_t>(T) * hidden * sizeof(float));
                            gpu::conv1d(core, conv1.f(static_cast<size_t>(b) * T * hidden),
                                        joined.f(), w(bp + "conv.block.1.weight"),
                                        wb(bp + "conv.block.1.bias"), Tin, hidden, hidden, K, 1, 1, 0, 0, 0, T);
                            // update cache1 = last 2 rows of mod3
                            gpu::gpu_copy(core, slot.cnn.f(cbase + 0 * 1024),
                                          mod3.f((static_cast<size_t>(b) * T + (T - 2)) * hidden),
                                          512 * sizeof(float));
                            gpu::gpu_copy(core, slot.cnn.f(cbase + 1 * 1024),
                                          mod3.f((static_cast<size_t>(b) * T + (T - 1)) * hidden),
                                          512 * sizeof(float));
                        }
                    }
                    DevBuf lnc(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::layernorm_rows(core, lnc.f(), conv1.f(), w(bp + "conv.block.3.weight"),
                                        wb(bp + "conv.block.3.bias"), rows, hidden, 1e-5f);
                    gpu::mish_out(core, lnc.f(), lnc.f(), static_cast<size_t>(rows) * hidden);
                    DevBuf conv2(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    {
                        const int K = 3;
                        const int Tin = 2 + T;
                        DevBuf joined(core, static_cast<size_t>(Tin) * hidden * sizeof(float));
                        for (int b = 0; b < B; ++b)
                        {
                            const size_t cbase = static_cast<size_t>(b) * 2 * 1024;
                            gpu::gpu_copy(core, joined.f(0), slot.cnn.f(cbase + 0 * 1024 + 512),
                                          512 * sizeof(float));
                            gpu::gpu_copy(core, joined.f(512), slot.cnn.f(cbase + 1 * 1024 + 512),
                                          512 * sizeof(float));
                            gpu::gpu_copy(core, joined.f(2 * 512),
                                          lnc.f(static_cast<size_t>(b) * T * hidden),
                                          static_cast<size_t>(T) * hidden * sizeof(float));
                            gpu::conv1d(core, conv2.f(static_cast<size_t>(b) * T * hidden),
                                        joined.f(), w(bp + "conv.block.6.weight"),
                                        wb(bp + "conv.block.6.bias"), Tin, hidden, hidden, K, 1, 1, 0, 0, 0, T);
                            gpu::gpu_copy(core, slot.cnn.f(cbase + 0 * 1024 + 512),
                                          lnc.f((static_cast<size_t>(b) * T + (T - 2)) * hidden),
                                          512 * sizeof(float));
                            gpu::gpu_copy(core, slot.cnn.f(cbase + 1 * 1024 + 512),
                                          lnc.f((static_cast<size_t>(b) * T + (T - 1)) * hidden),
                                          512 * sizeof(float));
                        }
                    }
                    gpu::add_scaled_rowvec(core, h.f(), conv2.f(), gate_conv, rows, hidden);

                    DevBuf norm2(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::layernorm_rows(core, norm2.f(), h.f(), nullptr, nullptr, rows, hidden, 1e-6f);
                    DevBuf mod2(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::modulate_rows(core, mod2.f(), norm2.f(), shift_mlp, scale_mlp, rows, hidden);
                    DevBuf fc1(core, static_cast<size_t>(rows) * 2048 * sizeof(float));
                    gpu::linear(core, fc1.f(), mod2.f(), w(bp + "mlp.fc1.weight"),
                                wb(bp + "mlp.fc1.bias"), rows, hidden, 2048);
                    gpu::gelu_out(core, fc1.f(), fc1.f(), static_cast<size_t>(rows) * 2048);
                    DevBuf fc2(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                    gpu::linear(core, fc2.f(), fc1.f(), w(bp + "mlp.fc2.weight"),
                                wb(bp + "mlp.fc2.bias"), rows, 2048, hidden);
                    gpu::add_scaled_rowvec(core, h.f(), fc2.f(), gate_mlp, rows, hidden);
                }

                DevBuf normf(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                gpu::layernorm_rows(core, normf.f(), h.f(), nullptr, nullptr, rows, hidden, 1e-6f);
                DevBuf ada_f(core, 1024 * sizeof(float));
                gpu::linear(core, ada_f.f(), c_silu.f(), w("estimator.final_layer.adaLN_modulation.1.weight"),
                            wb("estimator.final_layer.adaLN_modulation.1.bias"), 1, hidden, 1024);
                DevBuf modf(core, static_cast<size_t>(rows) * hidden * sizeof(float));
                gpu::modulate_rows(core, modf.f(), normf.f(), ada_f.f(0), ada_f.f(512), rows, hidden);
                DevBuf dphi(core, static_cast<size_t>(rows) * 80 * sizeof(float));
                gpu::linear(core, dphi.f(), modf.f(), w("estimator.final_layer.linear.weight"),
                            wb("estimator.final_layer.linear.bias"), rows, hidden, 80);
                gpu::cfg_update(core, x.f(), dphi.f(), T, 0.7f, dt);
            }
            est_frames = std::min(L_old + T, prompt_frames + 100);
        }

        // ---------- one flow chunk ----------
        bool infer_chunk(const std::vector<int32_t> &tokens, bool is_final,
                         std::vector<float> &mel_out)
        {
            mel_out.clear();
            const int n = static_cast<int>(tokens.size());
            if (n == 0)
            {
                if (is_final)
                {
                    finalized = true;
                    return true;
                }
                return false;
            }
            if (n > 28)
                return false;
            if (!is_final && n <= 3)
                return false;
            for (int32_t id : tokens)
                if (id < 0 || id >= 6561)
                    return false;

            // token embedding
            DevBuf ids(core, static_cast<size_t>(n) * sizeof(int32_t));
            gpu::gpu_upload(core, ids.ptr, tokens.data(), static_cast<size_t>(n) * sizeof(int32_t));
            DevBuf emb(core, static_cast<size_t>(n) * 512 * sizeof(float));
            gpu::gather_rows(core, emb.f(), w("input_embedding.weight"),
                             static_cast<const int32_t *>(ids.ptr), n, 512);
            DevBuf e0(core, static_cast<size_t>(n) * 512 * sizeof(float));
            gpu::linear(core, e0.f(), emb.f(), w("embed.out.0.weight"), wb("embed.out.0.bias"),
                        n, 512, 512);
            DevBuf e1(core, static_cast<size_t>(n) * 512 * sizeof(float));
            gpu::layernorm_rows(core, e1.f(), e0.f(), w("embed.out.1.weight"),
                                wb("embed.out.1.bias"), n, 512, 1e-5f);
            gpu::scale_inplace(core, e1.f(), std::sqrt(512.0f), static_cast<size_t>(n) * 512);

            DevBuf ypad;
            if (is_final)
            {
                ypad.allocate(core, static_cast<size_t>(n + 3) * 512 * sizeof(float));
                gpu::gpu_zero(core, ypad.ptr, static_cast<size_t>(n + 3) * 512 * sizeof(float));
                gpu::gpu_copy(core, ypad.f(), e1.f(), static_cast<size_t>(n) * 512 * sizeof(float));
            }
            else
            {
                ypad = std::move(e1);
            }
            const int Lin = is_final ? n + 3 : n;
            // pre-lookahead conv1 (K=4, no pad)
            DevBuf y1(core, static_cast<size_t>(Lin - 3) * 512 * sizeof(float));
            gpu::conv1d(core, y1.f(), ypad.f(), w("pre_lookahead_layer.conv1.weight"),
                        wb("pre_lookahead_layer.conv1.bias"), Lin, 512, 512, 4, 1, 1, 0, 0, 0, Lin - 3);
            gpu::leaky_relu_out(core, y1.f(), y1.f(), static_cast<size_t>(Lin - 3) * 512, 0.01f);
            const int len = Lin - 3;
            DevBuf joined(core, static_cast<size_t>(2 + len) * 512 * sizeof(float));
            gpu::gpu_copy(core, joined.f(), conf_cnn.f(), 2 * 512 * sizeof(float));
            gpu::gpu_copy(core, joined.f(2 * 512), y1.f(), static_cast<size_t>(len) * 512 * sizeof(float));
            DevBuf y2(core, static_cast<size_t>(len) * 512 * sizeof(float));
            gpu::conv1d(core, y2.f(), joined.f(), w("pre_lookahead_layer.conv2.weight"),
                        wb("pre_lookahead_layer.conv2.bias"), 2 + len, 512, 512, 3, 1, 1, 0, 0, 0, len);
            // residual add first len rows of ypad
            gpu::add_inplace(core, y2.f(), ypad.f(), static_cast<size_t>(len) * 512);
            // update prelook cache rows 0..1 with last two y1 rows
            if (len >= 2)
                gpu::gpu_copy(core, conf_cnn.f(), y1.f(static_cast<size_t>(len - 2) * 512), 2 * 512 * sizeof(float));
            else
            {
                gpu::gpu_zero(core, conf_cnn.f(), 512 * sizeof(float));
                gpu::gpu_copy(core, conf_cnn.f(512), y1.f(), 512 * sizeof(float));
            }
            DevBuf x = std::move(y2);

            // token-rate conformer layers
            const int Tk_tok = tok_valid + len;
            {
                std::vector<float> table;
                make_relpos_table(Tk_tok, table);
                DevBuf pos(core, table.size() * sizeof(float));
                gpu::gpu_upload(core, pos.ptr, table.data(), table.size() * sizeof(float));
                for (int l = 0; l < 6; ++l)
                    conformer_layer(x, conf_layers[l], len, tok_valid, l, pos, false);
            }
            tok_valid = Tk_tok;

            // upsample x2 + conv (cache 4 rows at conf_cnn rows 2..5)
            const int T0 = len;
            DevBuf upx(core, static_cast<size_t>(T0 * 2) * 512 * sizeof(float));
            gpu::upsample_nearest(core, upx.f(), x.f(), T0, 512, 2);
            DevBuf upj(core, static_cast<size_t>(4 + T0 * 2) * 512 * sizeof(float));
            gpu::gpu_copy(core, upj.f(), conf_cnn.f(2 * 512), 4 * 512 * sizeof(float));
            gpu::gpu_copy(core, upj.f(4 * 512), upx.f(), static_cast<size_t>(T0 * 2) * 512 * sizeof(float));
            DevBuf xup(core, static_cast<size_t>(T0 * 2) * 512 * sizeof(float));
            gpu::conv1d(core, xup.f(), upj.f(), w("up_layer.conv.weight"), wb("up_layer.conv.bias"),
                        4 + T0 * 2, 512, 512, 5, 1, 1, 0, 0, 0, T0 * 2);
            {
                const int total_rows = 4 + T0 * 2;
                gpu::gpu_copy(core, conf_cnn.f(2 * 512),
                              upj.f(static_cast<size_t>(total_rows - 4) * 512), 4 * 512 * sizeof(float));
            }
            // up_embed
            DevBuf u0(core, static_cast<size_t>(T0 * 2) * 512 * sizeof(float));
            gpu::linear(core, u0.f(), xup.f(), w("up_embed.out.0.weight"), wb("up_embed.out.0.bias"),
                        T0 * 2, 512, 512);
            DevBuf u1(core, static_cast<size_t>(T0 * 2) * 512 * sizeof(float));
            gpu::layernorm_rows(core, u1.f(), u0.f(), w("up_embed.out.1.weight"),
                                wb("up_embed.out.1.bias"), T0 * 2, 512, 1e-5f);
            gpu::scale_inplace(core, u1.f(), std::sqrt(512.0f), static_cast<size_t>(T0 * 2) * 512);
            DevBuf x2 = std::move(u1);

            const int Tmel = T0 * 2;
            const int Tk_mel = mel_valid + Tmel;
            {
                std::vector<float> table;
                make_relpos_table(Tk_mel, table);
                DevBuf pos(core, table.size() * sizeof(float));
                gpu::gpu_upload(core, pos.ptr, table.data(), table.size() * sizeof(float));
                for (int l = 6; l < 10; ++l)
                    conformer_layer(x2, conf_layers[l], Tmel, mel_valid, l, pos, true);
            }
            mel_valid = Tk_mel;

            DevBuf xnorm(core, static_cast<size_t>(Tmel) * 512 * sizeof(float));
            gpu::layernorm_rows(core, xnorm.f(), x2.f(), w("after_norm.weight"), wb("after_norm.bias"),
                                Tmel, 512, 1e-5f);
            DevBuf mu(core, static_cast<size_t>(Tmel) * 80 * sizeof(float));
            gpu::linear(core, mu.f(), xnorm.f(), w("encoder_proj.weight"), wb("encoder_proj.bias"),
                        Tmel, 512, 80);

            // trim conformer caches if history overflows
            if (Tk_mel > prompt_frames + 100)
            {
                const int tok_len = tok_valid;
                const int mel_len = mel_valid;
                for (int l = 0; l < 10; ++l)
                {
                    if (l < 6)
                    {
                        crop_kv_pair(conf_layers[l].k, conf_layers[l].v, tok_len, prompt_tokens, 50, 512);
                    }
                    else
                    {
                        crop_kv_pair(conf_layers[l].k, conf_layers[l].v, mel_len, prompt_frames, 100, 512);
                    }
                }
                tok_valid = prompt_tokens + 50;
                mel_valid = prompt_frames + 100;
            }

            // DiT noise input
            DevBuf x_noise(core, static_cast<size_t>(Tmel) * 80 * sizeof(float));
            {
                std::vector<float> xh(static_cast<size_t>(Tmel) * 80);
                for (int c = 0; c < 80; ++c)
                {
                    for (int t = 0; t < Tmel; ++t)
                        xh[static_cast<size_t>(t) * 80 + c] =
                            noise_bct[static_cast<size_t>(c) * noise_frames + est_frames + t];
                }
                gpu::gpu_upload(core, x_noise.ptr, xh.data(), xh.size() * sizeof(float));
            }

            dit_forward(x_noise, mu, Tmel);
            mel_out.resize(static_cast<size_t>(Tmel) * 80);
            gpu::gpu_download(core, mel_out.data(), x_noise.f(), mel_out.size() * sizeof(float));
            return true;
        }

        // ---------- vocoder ----------
        void vocode_offline(const std::vector<float> &mel, int T, std::vector<float> &pcm)
        {
            DevBuf mel_d(core, static_cast<size_t>(T) * 80 * sizeof(float));
            gpu::gpu_upload(core, mel_d.ptr, mel.data(), static_cast<size_t>(T) * 80 * sizeof(float));

            // F0 predictor
            {
                DevBuf cur(core, static_cast<size_t>(T) * 80 * sizeof(float));
                gpu::gpu_copy(core, cur.ptr, mel_d.ptr, static_cast<size_t>(T) * 80 * sizeof(float));
                int cin = 80;
                for (int l = 0; l < 5; ++l)
                {
                    const std::string prefix = "f0_predictor.condnet." + std::to_string(l * 2);
                    const int K = (l == 0) ? 4 : 3;
                    const int left = (l == 0) ? 0 : 2;
                    const int right = (l == 0) ? 3 : 0;
                    const int Cout = 512;
                    DevBuf nxt(core, static_cast<size_t>(T) * Cout * sizeof(float));
                    gpu::conv1d(core, nxt.f(), cur.f(), w(prefix + ".weight"), wb(prefix + ".bias"),
                                T, cin, Cout, K, 1, 1, left, right, 0, T);
                    gpu::elu_out(core, nxt.f(), nxt.f(), static_cast<size_t>(T) * Cout);
                    cur = std::move(nxt);
                    cin = Cout;
                }
                DevBuf f0raw(core, static_cast<size_t>(T) * sizeof(float));
                gpu::linear(core, f0raw.f(), cur.f(), w("f0_predictor.classifier.weight"),
                            wb("f0_predictor.classifier.bias"), T, 512, 1);
                std::vector<float> f0(T);
                gpu::gpu_download(core, f0.data(), f0raw.f(), static_cast<size_t>(T) * sizeof(float));
                for (float &v : f0)
                    v = std::fabs(v);

                // source excitation (host, matches causal-vocoder.cpp / reference)
                float lw[9], lb = 0.0f;
                gpu::gpu_download(core, lw, w("m_source.l_linear.weight"), 9 * sizeof(float));
                gpu::gpu_download(core, &lb, wb("m_source.l_linear.bias"), sizeof(float));
                std::vector<float> noise(static_cast<size_t>(T) * 480 * 9);
                {
                    std::mt19937 rng{42};
                    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                    for (float &v : noise)
                        v = uniform(rng);
                }
                std::vector<float> source(static_cast<size_t>(T) * 480);
                std::array<float, 9> phase{};
                const float inv_sr = 1.0f / 24000.0f;
                for (int t = 0; t < T; ++t)
                {
                    std::array<float, 9> sine{};
                    for (int hh = 0; hh < 9; ++hh)
                    {
                        float inc = f0[t] * static_cast<float>(hh + 1) * inv_sr;
                        inc -= std::floor(inc);
                        const float cyc = inc * 480.0f + phase[hh];
                        const float fr = cyc - std::floor(cyc);
                        phase[hh] = fr;
                        sine[hh] = std::sin(fr * 2.0f * 3.14159265358979323846f);
                    }
                    const bool voiced = f0[t] > 10.0f;
                    const float amp = voiced ? 0.003f : (0.1f / 3.0f);
                    for (int j = 0; j < 480; ++j)
                    {
                        const size_t nidx = (static_cast<size_t>(t) * 480 + j) * 9;
                        float acc = lb;
                        for (int hh = 0; hh < 9; ++hh)
                        {
                            float exc = noise[nidx + hh] * amp;
                            if (voiced)
                                exc += sine[hh] * 0.1f;
                            acc += exc * lw[hh];
                        }
                        source[static_cast<size_t>(t) * 480 + j] = std::tanh(acc);
                    }
                }
                DevBuf src_d(core, source.size() * sizeof(float));
                gpu::gpu_upload(core, src_d.ptr, source.data(), source.size() * sizeof(float));

                // decoder
                const int Ts = T * 480;
                const int TT = Ts / 4 + 1;
                DevBuf spec(core, static_cast<size_t>(TT) * 18 * sizeof(float));
                gpu::stft16(core, spec.f(), src_d.f(), Ts, TT, dsp_tables.f());

                DevBuf x(core, static_cast<size_t>(T) * 512 * sizeof(float));
                gpu::conv1d(core, x.f(), mel_d.f(), w("conv_pre.weight"), wb("conv_pre.bias"),
                            T, 80, 512, 5, 1, 1, 0, 4, 0, T);
                const int rates[3] = {8, 5, 3};
                const int strides[3] = {15, 3, 1};
                for (int i = 0; i < 3; ++i)
                {
                    const int CinStage = (i == 0) ? 512 : (i == 1 ? 256 : 128);
                    const int Tin = (i == 0) ? T : (i == 1 ? T * 8 : T * 40);
                    gpu::leaky_relu_out(core, x.f(), x.f(), static_cast<size_t>(Tin) * CinStage, 0.1f);
                    DevBuf upx(core, static_cast<size_t>(Tin) * rates[i] * CinStage * sizeof(float));
                    gpu::upsample_nearest(core, upx.f(), x.f(), Tin, CinStage, rates[i]);
                    const int Tup = Tin * rates[i];
                    // ups conv
                    const std::string uw = "ups." + std::to_string(i) + ".weight";
                    const std::string ub = "ups." + std::to_string(i) + ".bias";
                    const int K = wdim(uw, 0);
                    const int Cout = wdim(uw, 2);
                    DevBuf xup(core, static_cast<size_t>(Tup) * Cout * sizeof(float));
                    gpu::conv1d(core, xup.f(), upx.f(), w(uw), wb(ub), Tup, CinStage, Cout, K, 1, 1,
                                K - 1, 0, 0, Tup);
                    if (i == 2)
                    {
                        DevBuf xr(core, static_cast<size_t>(Tup + 1) * Cout * sizeof(float));
                        gpu::gpu_copy(core, xr.f(Cout), xup.f(), static_cast<size_t>(Tup) * Cout * sizeof(float));
                        gpu::gpu_copy(core, xr.f(), xup.f(Cout), Cout * sizeof(float));
                        xup = std::move(xr);
                    }
                    const int Tcur = (i == 0 ? Tup : (i == 1 ? Tup : Tup + 1));
                    const int Ccur = Cout;

                    // source branch
                    const std::string dw = "source_downs." + std::to_string(i) + ".weight";
                    const std::string db = "source_downs." + std::to_string(i) + ".bias";
                    const int sK = wdim(dw, 0);
                    const int sCout = wdim(dw, 2);
                    const int sTout = gpu::conv1d_out_len(TT, sK, strides[i], 1, strides[i] - 1, 0);
                    DevBuf srcb(core, static_cast<size_t>(sTout) * sCout * sizeof(float));
                    gpu::conv1d(core, srcb.f(), spec.f(), w(dw), wb(db), TT, 18, sCout, sK,
                                strides[i], 1, strides[i] - 1, 0, 0, sTout);
                    // source resblock
                    auto residual = [&](DevBuf &in, const std::string &prefix, int channels, int len) {
                        DevBuf cur;
                        cur.allocate(core, static_cast<size_t>(len) * channels * sizeof(float));
                        gpu::gpu_copy(core, cur.ptr, in.ptr, static_cast<size_t>(len) * channels * sizeof(float));
                        const int dils[3] = {1, 3, 5};
                        for (int p = 0; p < 3; ++p)
                        {
                            DevBuf h1(core, static_cast<size_t>(len) * channels * sizeof(float));
                            gpu::snake_out(core, h1.f(), cur.f(),
                                           w(prefix + ".activations1." + std::to_string(p) + ".alpha"),
                                           len, channels);
                            const int K = wdim(prefix + ".convs1." + std::to_string(p) + ".weight", 0);
                            DevBuf h2(core, static_cast<size_t>(len) * channels * sizeof(float));
                            gpu::conv1d(core, h2.f(), h1.f(),
                                        w(prefix + ".convs1." + std::to_string(p) + ".weight"),
                                        wb(prefix + ".convs1." + std::to_string(p) + ".bias"),
                                        len, channels, channels, K, 1, dils[p], (K - 1) * dils[p], 0, 0, len);
                            DevBuf h3(core, static_cast<size_t>(len) * channels * sizeof(float));
                            gpu::snake_out(core, h3.f(), h2.f(),
                                           w(prefix + ".activations2." + std::to_string(p) + ".alpha"),
                                           len, channels);
                            DevBuf h4(core, static_cast<size_t>(len) * channels * sizeof(float));
                            gpu::conv1d(core, h4.f(), h3.f(),
                                        w(prefix + ".convs2." + std::to_string(p) + ".weight"),
                                        wb(prefix + ".convs2." + std::to_string(p) + ".bias"),
                                        len, channels, channels, K, 1, 1, K - 1, 0, 0, len);
                            gpu::add_inplace(core, cur.f(), h4.f(), static_cast<size_t>(len) * channels);
                        }
                        in = std::move(cur);
                    };
                    residual(srcb, "source_resblocks." + std::to_string(i), sCout, sTout);

                    if (sTout != Tcur)
                        fail("vocoder source length mismatch");
                    gpu::add_inplace(core, xup.f(), srcb.f(), static_cast<size_t>(Tcur) * Ccur);

                    // resblocks average of 3
                    DevBuf sum(core, static_cast<size_t>(Tcur) * Ccur * sizeof(float));
                    for (int j = 0; j < 3; ++j)
                    {
                        DevBuf rb(core, static_cast<size_t>(Tcur) * Ccur * sizeof(float));
                        gpu::gpu_copy(core, rb.ptr, xup.ptr, static_cast<size_t>(Tcur) * Ccur * sizeof(float));
                        residual(rb, "resblocks." + std::to_string(i * 3 + j), Ccur, Tcur);
                        if (j == 0)
                            gpu::gpu_copy(core, sum.ptr, rb.ptr, static_cast<size_t>(Tcur) * Ccur * sizeof(float));
                        else
                            gpu::add_inplace(core, sum.f(), rb.f(), static_cast<size_t>(Tcur) * Ccur);
                    }
                    gpu::scale_inplace(core, sum.f(), 1.0f / 3.0f, static_cast<size_t>(Tcur) * Ccur);
                    x = std::move(sum);
                }
                const int Tfin = TT;
                gpu::leaky_relu_out(core, x.f(), x.f(), static_cast<size_t>(Tfin) * 64, 0.01f);
                DevBuf post(core, static_cast<size_t>(TT) * 18 * sizeof(float));
                gpu::conv1d(core, post.f(), x.f(), w("conv_post.weight"), wb("conv_post.bias"),
                            Tfin, 64, 18, 7, 1, 1, 6, 0, 0, TT);
                pcm.resize(static_cast<size_t>(T) * 480);
                gpu::post_istft16(core, pcm.data(), post.f(), TT, T * 480, dsp_tables.f());
                gpu::gpu_sync(core);
            }
        }
    };

    Token2Wav::Token2Wav(const std::string &token2wav_dir, int device)
        : impl_(std::make_unique<Impl>(token2wav_dir, device))
    {
    }

    Token2Wav::~Token2Wav() = default;

    bool Token2Wav::reset_voice_cache(const std::string &ref_wav_or_default)
    {
        return impl_->reset_voice_cache(ref_wav_or_default);
    }

    bool Token2Wav::finalized() const noexcept { return impl_->finalized; }

    bool Token2Wav::decode(const std::vector<int32_t> &codes, bool flush,
                           std::vector<int16_t> &out_pcm24k)
    {
        out_pcm24k.clear();
        Impl &s = *impl_;
        if (s.finalized)
        {
            if (!flush || !codes.empty())
                return false;
            return true;
        }
        for (int32_t id : codes)
            if (id < 0 || id >= 6561)
                return false;
        s.pending.insert(s.pending.end(), codes.begin(), codes.end());

        auto append_mel = [&](const std::vector<float> &mel, bool window_final) {
            if (!mel.empty())
            {
                if (!s.any_window && !window_final)
                    s.prefix_need = true;
                s.any_window = true;
                s.mel_all.insert(s.mel_all.end(), mel.begin(), mel.end());
            }
        };

        while (s.pending.size() >= 28)
        {
            std::vector<int32_t> win(s.pending.begin(), s.pending.begin() + 28);
            std::vector<float> mel;
            if (!s.infer_chunk(win, false, mel))
                return false;
            append_mel(mel, false);
            s.pending.erase(s.pending.begin(), s.pending.begin() + 25);
        }
        if (flush)
        {
            if (!s.pending.empty())
            {
                std::vector<int32_t> tail = s.pending;
                std::vector<float> mel;
                if (!s.infer_chunk(tail, true, mel))
                    return false;
                append_mel(mel, true);
                s.pending.clear();
            }
            else
            {
                std::vector<float> none;
                if (!s.infer_chunk({}, true, none))
                    return false;
                s.finalized = true;
            }
            s.finalized = true;
        }

        const int T = static_cast<int>(s.mel_all.size() / 80);
        const int emit_frames = flush ? T : std::max(0, T - 8);
        if (emit_frames <= s.emitted_frames)
            return true;

        std::vector<float> pcm;
        s.vocode_offline(s.mel_all, T, pcm);
        const int start_sample = s.emitted_frames * 480;
        const int end_sample = emit_frames * 480;
        std::vector<int16_t> out;
        if (s.emitted_frames == 0 && s.prefix_need && !s.prefix_done)
        {
            out.insert(out.end(), 3840, 0);
            s.prefix_done = true;
        }
        for (int i = start_sample; i < end_sample; ++i)
        {
            float x = pcm[static_cast<size_t>(i)];
            if (!std::isfinite(x))
                x = 0.0f;
            x = std::max(-1.0f, std::min(1.0f, x));
            const float y = x * 32767.0f;
            if (y >= 32767.0f)
                out.push_back(32767);
            else if (y <= -32768.0f)
                out.push_back(-32768);
            else
                out.push_back(static_cast<int16_t>(y));
        }
        s.emitted_frames = emit_frames;
        out_pcm24k.swap(out);
        return true;
    }
} // namespace lajilao::models::minicpm_o
