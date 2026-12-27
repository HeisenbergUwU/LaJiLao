// Dependency: glimmer_dflash.cpp -> glimmer_internal.hpp + glimmer_dflash_io.cpp
//                               -> src/kernels/glimmer_1_5/glimmer_dflash.cu
// Called by glimmer_model.cpp when DFlash2 is enabled.
// 优化版 DFlash2 草稿模型加载与前向实现（GGUF/GGML 兼容）。
// DFlash2 drafter loading and forward implementation for the optimized model
// (GGUF/GGML-compatible).
#include "glimmer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime.h>





namespace dflash2
{
    namespace
    {

        constexpr int kContextChunk = 16;

        inline void cuda_check(cudaError_t err, const char *expr, const char *op, int device)
        {
            if (err == cudaSuccess)
                return;
            std::ostringstream os;
            os << "DFlash2 CUDA error in " << op << " (device=" << device << ", expr='" << expr
               << "'): " << cudaGetErrorString(err);
            throw std::runtime_error(os.str());
        }

#define DF2_CUDA_CHECK(expr, op, device) cuda_check((expr), #expr, (op), (device))

        class DeviceGuard
        {
        public:
            explicit DeviceGuard(int device) : device_(device)
            {
                DF2_CUDA_CHECK(cudaGetDevice(&previous_), "cudaGetDevice", device_);
                if (previous_ != device_)
                    DF2_CUDA_CHECK(cudaSetDevice(device_), "cudaSetDevice", device_);
                changed_ = previous_ != device_;
            }
            ~DeviceGuard()
            {
                if (changed_)
                    cudaSetDevice(previous_);
            }
            DeviceGuard(const DeviceGuard &) = delete;
            DeviceGuard &operator=(const DeviceGuard &) = delete;

        private:
            int device_;
            int previous_ = 0;
            bool changed_ = false;
        };

        struct DevTensor
        {
            const void *ptr = nullptr;
            size_t bytes = 0;
            uint32_t type = 0;
            int64_t K = 0;
            int64_t N = 0;
            bool q6k_i8 = false;
            bool valid() const noexcept { return ptr != nullptr; }
        };

        std::vector<uint64_t> normalized_shape(const gguf::TensorInfo &t)
        {
            std::vector<uint64_t> s = t.dims;
            while (s.size() > 1 && s.back() == 1)
                s.pop_back();
            return s;
        }

        std::string shape_to_string(const std::vector<uint64_t> &s)
        {
            std::ostringstream os;
            os << '[';
            for (size_t i = 0; i < s.size(); ++i)
            {
                if (i)
                    os << ',';
                os << s[i];
            }
            os << ']';
            return os.str();
        }

        void validate_shape(const gguf::TensorInfo &t, const std::vector<uint64_t> &expected)
        {
            const auto got = normalized_shape(t);
            if (got != expected)
                throw std::runtime_error("DFlash2 tensor '" + t.name + "' has shape " +
                                         shape_to_string(got) + ", expected " +
                                         shape_to_string(expected));
        }

        void validate_qmat(const gguf::TensorInfo &t, int64_t expected_k, int64_t expected_n)
        {
            validate_shape(t, {static_cast<uint64_t>(expected_k), static_cast<uint64_t>(expected_n)});
            if (t.type != 12 && t.type != 14)
                throw std::runtime_error("DFlash2 tensor '" + t.name +
                                         "' has unsupported matrix type " +
                                         std::to_string(t.type) + " (expected Q4_K=12 or Q6_K=14)");
            if (t.dims[0] % 256 != 0)
                throw std::runtime_error("DFlash2 tensor '" + t.name + "' K=" +
                                         std::to_string(t.dims[0]) +
                                         " is not a multiple of 256 for DP4A GEMV");
        }

        void validate_f32(const gguf::TensorInfo &t, const std::vector<uint64_t> &expected)
        {
            validate_shape(t, expected);
            if (t.type != 0)
                throw std::runtime_error("DFlash2 tensor '" + t.name + "' must be F32(0), got type " +
                                         std::to_string(t.type));
        }

    } // namespace

    struct DFlash2Drafter::Impl
    {
        DFlash2Config cfg;
        std::unique_ptr<DFlash2ModelIndex> model_idx;
        int device_id = -1;
        cudaStream_t stream = nullptr;
        int mask_token = -1;
        int ring_cap = 0;
        float logit_scale = 1.0f;
        float logit_softcap = 0.0f;
        bool softcap_after = false;

        std::vector<void *> allocations;
        void *pinned_upload = nullptr;
        size_t pinned_upload_bytes = 0;
        size_t vram_bytes = 0;

        DevTensor enc_output_norm;
        DevTensor fc;
        DevTensor output_norm;
        DevTensor selector_hidden;
        DevTensor selector_pred;
        DevTensor selector_succ;

        struct Layer
        {
            DevTensor attn_norm;
            DevTensor attn_conv_base;
            DevTensor attn_conv_proj;
            DevTensor attn_q;
            DevTensor attn_k;
            DevTensor attn_v;
            DevTensor attn_output;
            DevTensor attn_q_norm;
            DevTensor attn_k_norm;
            DevTensor ffn_norm;
            DevTensor ffn_conv_base;
            DevTensor ffn_conv_proj;
            DevTensor ffn_gate;
            DevTensor ffn_up;
            DevTensor ffn_down;
            // Optional peer-device halves when layer GEMMs are column-split.
            DevTensor attn_conv_proj_hi;
            DevTensor attn_q_hi;
            DevTensor attn_k_hi;
            DevTensor attn_v_hi;
            DevTensor attn_output_hi;
            DevTensor ffn_conv_proj_hi;
            DevTensor ffn_gate_hi;
            DevTensor ffn_up_hi;
            DevTensor ffn_down_hi;
        };
        std::vector<Layer> layers;

        // Target tables (borrowed or owned)
        bool target_bound = false;
        bool target_owned = false;
        const void *target_token_embd = nullptr;
        const void *target_output = nullptr;
        DevTensor target_emb_tensor;
        DevTensor target_out_tensor;
        int target_vocab = 0;
        int target_hidden = 0;
        int target_emb_device = -1;
        // Optional second-device split (layer GEMMs and/or output head halves).
        int peer_device_id = -1;
        bool layer_peer = false;
        bool peer_infra_ready = false;
        static constexpr int kPeerEventRing = 16;
        cudaStream_t peer_stream = nullptr;
        cudaEvent_t peer_in_ev[kPeerEventRing] = {};
        cudaEvent_t peer_out_ev[kPeerEventRing] = {};
        int peer_ev_counter = 0;
        std::vector<void *> peer_allocations;
        size_t peer_vram_bytes = 0;
        void *peer_q8 = nullptr;
        float *peer_out[3] = {nullptr, nullptr, nullptr};
        float *local_out[3] = {nullptr, nullptr, nullptr};
        float *peer_logits = nullptr;
        int32_t *peer_top_tok = nullptr;
        float *peer_top_val = nullptr;
        int32_t *local_top_tok = nullptr;
        float *local_top_val = nullptr;
        const void *target_out_local = nullptr;
        int local_out_n = 0;
        int local_out_offset = 0;
        const void *target_out_peer = nullptr;
        int peer_out_n = 0;
        int peer_out_offset = 0;

        // Workspace
        int ws_rows = 0;
        int n_draft_max = 0;
        int projected = 0;
        int q_dim = 0;
        int kv_dim = 0;
        int hd = 0;
        int q_heads = 0;
        int kv_heads = 0;
        int hidden = 0;
        int ffn = 0;
        int top_k = 0;
        int rank = 0;
        int n_taps = 0;
        int enc_in = 0;

        float *x = nullptr;      // [ws_rows][H]
        float *x2 = nullptr;     // [ws_rows][H]
        float *xn = nullptr;     // [ws_rows][H]
        float *conv = nullptr;   // [ws_rows][H]
        float *dyn = nullptr;    // [ws_rows][projected]
        float *q = nullptr;      // [ws_rows][q_dim]
        float *k = nullptr;      // [ws_rows][kv_dim]
        float *v = nullptr;      // [ws_rows][kv_dim]
        float *q_norm = nullptr; // [ws_rows][q_dim]
        float *k_norm = nullptr; // [ws_rows][kv_dim]
        float *attn_out = nullptr; // [ws_rows][q_dim]
        float *proj_out = nullptr; // [ws_rows][H]
        float *gate = nullptr;   // [ws_rows][ffn]
        float *up = nullptr;     // [ws_rows][ffn]
        float *mlp = nullptr;    // [ws_rows][ffn]
        float *final_hidden = nullptr; // [ws_rows][H]
        uint8_t *q8 = nullptr;   // [ws_rows][max_K/32*36]
        size_t q8_bytes = 0;
        double *rope_inv = nullptr; // [hd/2]
        int32_t *row_ids = nullptr; // [ws_rows]
        float *ring_k = nullptr; // [n_layers][kv][ring_cap][hd]
        float *ring_v = nullptr; // [n_layers][kv][ring_cap][hd]
        int32_t *ring_tags = nullptr; // [n_layers][ring_cap]
        float *logits = nullptr; // [n_draft_max][vocab]
        int32_t *top_tok = nullptr; // [n_draft_max][top_k]
        float *top_val = nullptr;   // [n_draft_max][top_k]
        float *selector_gate = nullptr; // [n_draft_max][rank]
        float *selector_scores = nullptr; // [n_draft_max][top_k*top_k]
        int32_t *out_tok = nullptr; // [n_draft_max]
        int32_t *out_idx = nullptr; // [n_draft_max]
        float *out_prob = nullptr;  // [n_draft_max]

        int last_n_draft = 0;

        void *alloc(size_t bytes, const char *what)
        {
            void *p = nullptr;
            const cudaError_t err = cudaMalloc(&p, bytes);
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("DFlash2 cudaMalloc failed for ") + what +
                                         " (" + std::to_string(bytes) + " bytes): " +
                                         cudaGetErrorString(err));
            allocations.push_back(p);
            vram_bytes += bytes;
            return p;
        }

        void *peer_alloc(size_t bytes, const char *what)
        {
            int prev = -1;
            DF2_CUDA_CHECK(cudaGetDevice(&prev), "peer_alloc get device", peer_device_id);
            DF2_CUDA_CHECK(cudaSetDevice(peer_device_id), "peer_alloc set device", peer_device_id);
            void *p = nullptr;
            const cudaError_t err = cudaMalloc(&p, bytes);
            if (prev != peer_device_id)
                (void)cudaSetDevice(prev);
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("DFlash2 peer cudaMalloc failed for ") +
                                         what + " (" + std::to_string(bytes) + " bytes): " +
                                         cudaGetErrorString(err));
            peer_allocations.push_back(p);
            peer_vram_bytes += bytes;
            return p;
        }

        void upload_chunked(void *dst, const uint8_t *src, size_t bytes, const char *what)
        {
            if (bytes == 0)
                return;
            constexpr size_t kChunk = 8ull << 20;
            if (pinned_upload != nullptr && pinned_upload_bytes < std::min(bytes, kChunk))
            {
                cudaFreeHost(pinned_upload);
                pinned_upload = nullptr;
                pinned_upload_bytes = 0;
            }
            if (pinned_upload == nullptr)
            {
                DF2_CUDA_CHECK(cudaMallocHost(&pinned_upload, kChunk), "cudaMallocHost", device_id);
                pinned_upload_bytes = kChunk;
            }
            uint8_t *d = static_cast<uint8_t *>(dst);
            size_t off = 0;
            while (off < bytes)
            {
                const size_t n = std::min(kChunk, bytes - off);
                std::memcpy(pinned_upload, src + off, n);
                DF2_CUDA_CHECK(cudaMemcpyAsync(d + off, pinned_upload, n, cudaMemcpyHostToDevice,
                                               stream),
                               what, device_id);
                DF2_CUDA_CHECK(cudaStreamSynchronize(stream), "upload sync", device_id);
                off += n;
            }
        }

        void upload_chunked_dev(void *dst, const uint8_t *src, size_t bytes, const char *what,
                                int dev, cudaStream_t st)
        {
            if (bytes == 0)
                return;
            constexpr size_t kChunk = 8ull << 20;
            if (pinned_upload != nullptr && pinned_upload_bytes < std::min(bytes, kChunk))
            {
                cudaFreeHost(pinned_upload);
                pinned_upload = nullptr;
                pinned_upload_bytes = 0;
            }
            if (pinned_upload == nullptr)
            {
                DF2_CUDA_CHECK(cudaMallocHost(&pinned_upload, kChunk), "cudaMallocHost", dev);
                pinned_upload_bytes = kChunk;
            }
            int prev = -1;
            DF2_CUDA_CHECK(cudaGetDevice(&prev), "upload get device", dev);
            DF2_CUDA_CHECK(cudaSetDevice(dev), "upload set device", dev);
            uint8_t *d = static_cast<uint8_t *>(dst);
            size_t off = 0;
            while (off < bytes)
            {
                const size_t n = std::min(kChunk, bytes - off);
                std::memcpy(pinned_upload, src + off, n);
                DF2_CUDA_CHECK(cudaMemcpyAsync(d + off, pinned_upload, n, cudaMemcpyHostToDevice,
                                               st),
                               what, dev);
                DF2_CUDA_CHECK(cudaStreamSynchronize(st), "upload sync", dev);
                off += n;
            }
            if (prev >= 0 && prev != dev)
                (void)cudaSetDevice(prev);
        }

        void ensure_peer_infra(int dev)
        {
            if (peer_infra_ready)
            {
                if (dev != peer_device_id)
                    throw std::runtime_error("DFlash2: peer device already initialized differently");
                return;
            }
            if (dev < 0 || dev == device_id)
                throw std::invalid_argument("DFlash2: invalid peer device");
            int prev = -1;
            DF2_CUDA_CHECK(cudaGetDevice(&prev), "peer infra get device", dev);
            peer_device_id = dev;
            DF2_CUDA_CHECK(cudaSetDevice(device_id), "peer infra set primary", device_id);
            for (int i = 0; i < kPeerEventRing; ++i)
                DF2_CUDA_CHECK(cudaEventCreateWithFlags(&peer_in_ev[i], cudaEventDisableTiming),
                               "peer in event create", device_id);
            DF2_CUDA_CHECK(cudaSetDevice(dev), "peer infra set peer", dev);
            DF2_CUDA_CHECK(cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking),
                           "peer stream create", dev);
            for (int i = 0; i < kPeerEventRing; ++i)
                DF2_CUDA_CHECK(cudaEventCreateWithFlags(&peer_out_ev[i], cudaEventDisableTiming),
                               "peer out event create", dev);
            if (prev >= 0 && prev != dev)
                (void)cudaSetDevice(prev);
            peer_infra_ready = true;
            peer_ev_counter = 0;
        }

        void destroy_peer_infra()
        {
            if (!peer_infra_ready)
                return;
            int prev = -1;
            (void)cudaGetDevice(&prev);
            if (peer_stream)
                (void)cudaSetDevice(peer_device_id);
            if (peer_stream)
                (void)cudaStreamDestroy(peer_stream);
            peer_stream = nullptr;
            if (peer_device_id >= 0)
            {
                (void)cudaSetDevice(peer_device_id);
                for (int i = 0; i < kPeerEventRing; ++i)
                    if (peer_out_ev[i])
                        cudaEventDestroy(peer_out_ev[i]);
                for (void *p : peer_allocations)
                    if (p)
                        cudaFree(p);
                peer_allocations.clear();
                peer_vram_bytes = 0;
                (void)cudaSetDevice(device_id);
                for (int i = 0; i < kPeerEventRing; ++i)
                    if (peer_in_ev[i])
                        cudaEventDestroy(peer_in_ev[i]);
            }
            for (int i = 0; i < kPeerEventRing; ++i)
            {
                peer_out_ev[i] = nullptr;
                peer_in_ev[i] = nullptr;
            }
            peer_q8 = nullptr;
            for (int i = 0; i < 3; ++i)
                peer_out[i] = nullptr;
            peer_device_id = -1;
            peer_infra_ready = false;
            if (prev >= 0)
                (void)cudaSetDevice(prev);
        }

        DevTensor load_tensor(const gguf::Index &index, const std::string &name)
        {
            const gguf::TensorInfo *t = index.tensor(name);
            if (!t)
                throw std::runtime_error("DFlash2 GGUF missing tensor '" + name + "'");
            DevTensor dt;
            dt.type = t->type;
            dt.bytes = static_cast<size_t>(t->num_bytes);
            dt.K = t->dims.empty() ? 0 : static_cast<int64_t>(t->dims[0]);
            dt.N = t->dims.size() > 1 ? static_cast<int64_t>(t->dims[1]) : 1;
            const uint8_t *src = index.tensor_data(*t);
            if (dt.type == 14)
            {
                // Repack Q6_K once into an aligned lossless int8 layout so the
                // draft GEMV avoids per-element bit unpacking and redundant
                // 16-bit loads; free the raw 210-byte-per-block copy afterwards.
                const size_t packed_bytes =
                    q6k::q6k_packed_i8_bytes(static_cast<int>(dt.N), static_cast<int>(dt.K));
                void *raw = nullptr;
                DF2_CUDA_CHECK(cudaMalloc(&raw, dt.bytes), "cudaMalloc q6k raw", device_id);
                upload_chunked(raw, src, dt.bytes, name.c_str());
                void *packed = alloc(packed_bytes, name.c_str());
                q6k::repack_q6k_to_i8_cuda(static_cast<const uint8_t *>(raw),
                                           static_cast<uint8_t *>(packed),
                                           static_cast<int>(dt.N), static_cast<int>(dt.K),
                                           device_id, stream);
                DF2_CUDA_CHECK(cudaStreamSynchronize(stream), "q6k repack sync", device_id);
                DF2_CUDA_CHECK(cudaFree(raw), "cudaFree q6k raw", device_id);
                dt.ptr = packed;
                dt.bytes = packed_bytes;
                dt.q6k_i8 = true;
                return dt;
            }
            void *p = alloc(dt.bytes, name.c_str());
            upload_chunked(p, src, dt.bytes, name.c_str());
            dt.ptr = p;
            return dt;
        }

        DevTensor load_tensor_n_slice(const gguf::Index &index, const std::string &name,
                                      int n_begin, int n_local, bool on_peer)
        {
            const gguf::TensorInfo *t = index.tensor(name);
            if (!t)
                throw std::runtime_error("DFlash2 GGUF missing tensor '" + name + "'");
            if (t->dims.size() < 2)
                throw std::runtime_error("DFlash2 tensor '" + name + "' is not 2D");
            const int K = static_cast<int>(t->dims[0]);
            const int N_total = static_cast<int>(t->dims[1]);
            if (t->type != 12 && t->type != 14)
                throw std::runtime_error("DFlash2 slice expects Q4_K/Q6_K tensor '" + name + "'");
            if (n_begin < 0 || n_local <= 0 || n_begin + n_local > N_total)
                throw std::runtime_error("DFlash2 invalid N slice for '" + name + "'");
            if ((K % 256) != 0)
                throw std::runtime_error("DFlash2 tensor '" + name + "' K not multiple of 256");
            const size_t row_bytes = static_cast<size_t>(K / 256) *
                                     (t->type == 12 ? 144u : 210u);
            const size_t slice_bytes = static_cast<size_t>(n_local) * row_bytes;
            const uint8_t *src = index.tensor_data(*t) + static_cast<size_t>(n_begin) * row_bytes;
            int dev = on_peer ? peer_device_id : device_id;
            cudaStream_t st = on_peer ? peer_stream : stream;
            int prev = -1;
            DF2_CUDA_CHECK(cudaGetDevice(&prev), "slice get device", dev);
            DF2_CUDA_CHECK(cudaSetDevice(dev), "slice set device", dev);
            DevTensor dt;
            dt.type = t->type;
            dt.K = K;
            dt.N = n_local;
            if (t->type == 14)
            {
                void *raw = nullptr;
                DF2_CUDA_CHECK(cudaMalloc(&raw, slice_bytes), "slice raw alloc", dev);
                upload_chunked_dev(raw, src, slice_bytes, name.c_str(), dev, st);
                const size_t packed_bytes = q6k::q6k_packed_i8_bytes(n_local, K);
                void *packed = on_peer ? peer_alloc(packed_bytes, name.c_str())
                                       : alloc(packed_bytes, name.c_str());
                DF2_CUDA_CHECK(cudaSetDevice(dev), "slice set device", dev);
                q6k::repack_q6k_to_i8_cuda(static_cast<const uint8_t *>(raw),
                                           static_cast<uint8_t *>(packed), n_local, K, dev, st);
                DF2_CUDA_CHECK(cudaStreamSynchronize(st), "slice repack sync", dev);
                DF2_CUDA_CHECK(cudaFree(raw), "slice raw free", dev);
                dt.ptr = packed;
                dt.bytes = packed_bytes;
                dt.q6k_i8 = true;
            }
            else
            {
                void *p = on_peer ? peer_alloc(slice_bytes, name.c_str())
                                  : alloc(slice_bytes, name.c_str());
                upload_chunked_dev(p, src, slice_bytes, name.c_str(), dev, st);
                dt.ptr = p;
                dt.bytes = slice_bytes;
            }
            if (prev >= 0 && prev != dev)
                (void)cudaSetDevice(prev);
            return dt;
        }

        void load_target_tensor(const gguf::Index &index, const std::string &name,
                                const std::vector<uint64_t> &shape, DevTensor &dt)
        {
            const gguf::TensorInfo *t = index.tensor(name);
            if (!t)
                throw std::runtime_error("target GGUF missing tensor '" + name + "'");
            validate_shape(*t, shape);
            if (t->type != 12)
                throw std::runtime_error("target tensor '" + name +
                                         "' must be Q4_K(12) for this prototype, got type " +
                                         std::to_string(t->type));
            dt.type = t->type;
            dt.bytes = static_cast<size_t>(t->num_bytes);
            dt.K = static_cast<int64_t>(t->dims[0]);
            dt.N = static_cast<int64_t>(t->dims[1]);
            void *p = alloc(dt.bytes, name.c_str());
            upload_chunked(p, index.tensor_data(*t), dt.bytes, name.c_str());
            dt.ptr = p;
        }

        void quantize_rows(const float *src, int rows, int k, uint8_t *dst)
        {
            q4k_dp4a::quantize_f32_to_q8_1(src, dst, static_cast<int64_t>(rows) * k, device_id,
                                           stream);
        }

        void gemv(const DevTensor &w, const uint8_t *q8buf, int rows, float *out)
        {
            if (!w.valid())
                throw std::runtime_error("DFlash2 gemv called on unloaded tensor");
            if (rows <= 0 || rows > 16)
                throw std::invalid_argument("DFlash2 gemv rows must be in [1,16]");
            if (w.type == 12)
            {
                // For >4 rows the bm32 Tensor-Core path beats DP4A GEMV on all
                // drafter shapes (e.g. N=202048: 1.9 ms vs 2.7 ms at T=8).
                if (rows >= 5)
                    tc_gemm::gemm_q4k_q8_1(w.ptr, q8buf, out, static_cast<int>(w.K),
                                           static_cast<int>(w.N), rows, device_id, stream);
                else
                    q4k_dp4a::gemv_q4k_q8_1(w.ptr, q8buf, out, static_cast<int>(w.K),
                                            static_cast<int>(w.N), rows, device_id, stream);
            }
            else if (w.type == 14)
            {
                if (w.K % 256 != 0)
                    throw std::runtime_error("DFlash2 Q6_K K must be multiple of 256");
                if (w.q6k_i8)
                    q6k::gemv_q6k_q8_1_rows_i8_cuda(
                        static_cast<const uint8_t *>(w.ptr),
                        reinterpret_cast<const q6k::Q8_1Block *>(q8buf), out,
                        static_cast<int>(w.N), static_cast<int>(w.K), rows, device_id, stream);
                else
                    q6k::gemv_q6k_q8_1_rows_cuda(
                        static_cast<const uint8_t *>(w.ptr),
                        reinterpret_cast<const q6k::Q8_1Block *>(q8buf), out,
                        static_cast<int>(w.N), static_cast<int>(w.K), rows, device_id, stream);
            }
            else
            {
                throw std::runtime_error("DFlash2 gemv unsupported weight type " +
                                         std::to_string(w.type));
            }
        }

        void gemv_q4k_multi(const DevTensor *const *w, float *const *out, int nseg,
                            const uint8_t *q8buf, int rows)
        {
            tc_gemm::GemmQ4KSegment segs[4];
            for (int i = 0; i < nseg; ++i)
            {
                if (w[i]->type != 12)
                    throw std::runtime_error("DFlash2 gemv_q4k_multi expects Q4_K tensors");
                segs[i].weights = w[i]->ptr;
                segs[i].y = out[i];
                segs[i].K = static_cast<int>(w[i]->K);
                segs[i].N = static_cast<int>(w[i]->N);
            }
            tc_gemm::gemm_q4k_q8_1_multi(segs, nseg, q8buf, rows, device_id, stream);
        }

        void gemv_dev(const DevTensor &w, const uint8_t *q8buf, int rows, float *out, int dev,
                      cudaStream_t st)
        {
            if (!w.valid())
                throw std::runtime_error("DFlash2 gemv_dev called on unloaded tensor");
            if (rows <= 0 || rows > 16)
                throw std::invalid_argument("DFlash2 gemv_dev rows must be in [1,16]");
            if (w.type == 12)
            {
                if (rows >= 5)
                    tc_gemm::gemm_q4k_q8_1(w.ptr, q8buf, out, static_cast<int>(w.K),
                                           static_cast<int>(w.N), rows, dev, st);
                else
                    q4k_dp4a::gemv_q4k_q8_1(w.ptr, q8buf, out, static_cast<int>(w.K),
                                            static_cast<int>(w.N), rows, dev, st);
            }
            else if (w.type == 14)
            {
                if (!w.q6k_i8)
                    throw std::runtime_error("DFlash2 gemv_dev expects packed Q6_K");
                q6k::gemv_q6k_q8_1_rows_i8_cuda(
                    static_cast<const uint8_t *>(w.ptr),
                    reinterpret_cast<const q6k::Q8_1Block *>(q8buf), out,
                    static_cast<int>(w.N), static_cast<int>(w.K), rows, dev, st);
            }
            else
            {
                throw std::runtime_error("DFlash2 gemv_dev unsupported weight type");
            }
        }

        // Column-split one or more linear projections sharing one Q8_1 input:
        // copy activation to the peer, run local + peer halves concurrently,
        // then gather full row-major outputs [rows][N_total] on the primary.
        void split_gemm_group(const DevTensor *const *lo, const DevTensor *const *hi,
                              int nseg, const uint8_t *q8buf, int rows,
                              float *const *outs)
        {
            if (!layer_peer || !peer_infra_ready)
                throw std::runtime_error("DFlash2 split_gemm_group without peer");
            if (nseg <= 0 || nseg > 3)
                throw std::invalid_argument("DFlash2 split_gemm_group nseg must be in [1,3]");
            const int K = static_cast<int>(lo[0]->K);
            const size_t q8_bytes = static_cast<size_t>(rows) *
                                    static_cast<size_t>(K / 32) * 36u;
            const int ev = peer_ev_counter++ & (kPeerEventRing - 1);
            DF2_CUDA_CHECK(cudaEventRecord(peer_in_ev[ev], stream), "split in event", device_id);
            DF2_CUDA_CHECK(cudaStreamWaitEvent(peer_stream, peer_in_ev[ev], 0), "split peer wait",
                           peer_device_id);
            DF2_CUDA_CHECK(cudaMemcpyPeerAsync(peer_q8, peer_device_id, q8buf, device_id, q8_bytes,
                                               peer_stream),
                           "split q8 copy", peer_device_id);

            auto run_side = [&](bool peer, const DevTensor *const *w, float **dst)
            {
                int dev = peer ? peer_device_id : device_id;
                cudaStream_t st = peer ? peer_stream : stream;
                const uint8_t *xq = peer ? static_cast<const uint8_t *>(peer_q8) : q8buf;
                // Fuse all Q4_K segments into one multi-GEMM launch per side.
                tc_gemm::GemmQ4KSegment segs[3];
                int count = 0;
                for (int i = 0; i < nseg; ++i)
                {
                    if (w[i]->type == 12)
                    {
                        segs[count].weights = w[i]->ptr;
                        segs[count].y = dst[i];
                        segs[count].K = static_cast<int>(w[i]->K);
                        segs[count].N = static_cast<int>(w[i]->N);
                        ++count;
                    }
                }
                if (count > 0)
                    tc_gemm::gemm_q4k_q8_1_multi(segs, count, xq, rows, dev, st);
                for (int i = 0; i < nseg; ++i)
                    if (w[i]->type != 12)
                        gemv_dev(*w[i], xq, rows, dst[i], dev, st);
            };
            float *lo_dst[3] = {local_out[0], local_out[1], local_out[2]};
            float *hi_dst[3] = {peer_out[0], peer_out[1], peer_out[2]};
            run_side(false, lo, lo_dst);
            run_side(true, hi, hi_dst);
            DF2_CUDA_CHECK(cudaEventRecord(peer_out_ev[ev], peer_stream), "split out event",
                           peer_device_id);
            DF2_CUDA_CHECK(cudaStreamWaitEvent(stream, peer_out_ev[ev], 0), "split local wait",
                           device_id);
            for (int i = 0; i < nseg; ++i)
            {
                const int n_total = static_cast<int>(lo[i]->N + hi[i]->N);
                const int n_local = static_cast<int>(lo[i]->N);
                dflash2::cuda::gather_cols(local_out[i], peer_out[i], outs[i], rows, n_total,
                                       n_local, stream);
            }
        }

        void rmsnorm(const float *src, const DevTensor &w, float *dst, int rows, int width)
        {
            draftkern::rmsnorm_rows(src, static_cast<const float *>(w.ptr), dst, rows, width,
                                    cfg.rms_eps, stream);
        }

        void release()
        {
            if (device_id >= 0)
            {
                int prev = 0;
                if (cudaGetDevice(&prev) == cudaSuccess)
                {
                    if (peer_infra_ready)
                        destroy_peer_infra();
                    cudaSetDevice(device_id);
                    if (stream)
                        cudaStreamDestroy(stream);
                    stream = nullptr;
                    if (pinned_upload)
                        cudaFreeHost(pinned_upload);
                    pinned_upload = nullptr;
                    for (void *p : allocations)
                        if (p)
                            cudaFree(p);
                    allocations.clear();
                    if (prev != device_id)
                        cudaSetDevice(prev);
                }
            }
            device_id = -1;
            peer_device_id = -1;
            target_bound = false;
            target_owned = false;
            target_out_peer = nullptr;
            target_out_local = nullptr;
            model_idx.reset();
        }
    };

    DFlash2Drafter::DFlash2Drafter() : impl_(new Impl()) {}
    DFlash2Drafter::~DFlash2Drafter()
    {
        if (impl_)
            impl_->release();
    }

    const DFlash2Config &DFlash2Drafter::config() const { return impl_->cfg; }
    int DFlash2Drafter::device_id() const { return impl_->device_id; }
    cudaStream_t DFlash2Drafter::stream() const { return impl_->stream; }
    size_t DFlash2Drafter::vram_bytes() const
    {
        return impl_->vram_bytes + impl_->peer_vram_bytes;
    }

    void DFlash2Drafter::load_draft_gguf(const std::string &path,
                                         const DFlash2DraftOptions &opts)
    {
        if (impl_->device_id >= 0)
            throw std::runtime_error("DFlash2Drafter is already loaded");
        int count = 0;
        DF2_CUDA_CHECK(cudaGetDeviceCount(&count), "cudaGetDeviceCount", opts.device_id);
        if (count <= 0)
            throw std::runtime_error("DFlash2Drafter: no CUDA device available");
        if (opts.device_id < 0 || opts.device_id >= count)
            throw std::invalid_argument("DFlash2Drafter: device_id out of range");
        impl_->device_id = opts.device_id;
        DeviceGuard guard(impl_->device_id);

        DF2_CUDA_CHECK(cudaStreamCreate(&impl_->stream), "cudaStreamCreate", impl_->device_id);
        impl_->model_idx.reset(new DFlash2ModelIndex(load_dflash2_model_index(path)));
        impl_->cfg = impl_->model_idx->config;
        const DFlash2Config &cfg = impl_->cfg;

        if (cfg.n_layers <= 0 || cfg.block_size <= 1 || cfg.block_size > 16)
            throw std::runtime_error("DFlash2Drafter: block_size must be in [2,16], got " +
                                     std::to_string(cfg.block_size));
        if (cfg.head_dim_k != cfg.head_dim_v || cfg.head_dim_k <= 0 || cfg.head_dim_k > 256 ||
            (cfg.head_dim_k % 2) != 0)
            throw std::runtime_error("DFlash2Drafter: head_dim must be even in [2,256]");
        impl_->hidden = cfg.n_embd;
        impl_->ffn = cfg.n_ff;
        impl_->q_heads = cfg.n_head;
        impl_->kv_heads = cfg.n_kv_head;
        impl_->hd = cfg.head_dim_k;
        impl_->q_dim = cfg.n_head * cfg.head_dim_k;
        impl_->kv_dim = cfg.n_kv_head * cfg.head_dim_k;
        impl_->projected = cfg.conv_projected();
        impl_->top_k = cfg.selector_top_k;
        impl_->rank = cfg.selector_rank;
        impl_->n_taps = cfg.n_target_layers();
        impl_->enc_in = cfg.n_embd_inp_enc();
        impl_->n_draft_max = cfg.n_draft_rows();
        impl_->ws_rows = std::max(cfg.block_size, kContextChunk);
        impl_->mask_token = opts.mask_token_id >= 0 ? opts.mask_token_id : cfg.mask_token_id;
        if (impl_->mask_token < 0 || impl_->mask_token >= cfg.vocab_size)
            throw std::runtime_error("DFlash2Drafter: mask_token_id out of range");
        impl_->ring_cap = opts.ring_cap > 0 ? opts.ring_cap
                                           : cfg.sliding_window + cfg.block_size;
        if (impl_->ring_cap < cfg.sliding_window || impl_->ring_cap > 1 << 20)
            throw std::runtime_error("DFlash2Drafter: ring_cap must be >= sliding_window and sane");
        impl_->logit_scale = opts.override_logit_transform ? opts.logit_scale : cfg.logit_scale;
        impl_->logit_softcap =
            opts.override_logit_transform ? opts.logit_softcap : cfg.final_logit_softcapping;
        impl_->softcap_after = opts.override_logit_transform ? opts.softcap_after_correction
                                                             : cfg.softcap_after_correction;

        // Optional peer device for column-parallel layer GEMMs; fall back to
        // single-GPU weights if the peer has insufficient free VRAM.
        impl_->layer_peer = false;
        if (opts.peer_device_id >= 0 && opts.peer_device_id != impl_->device_id)
        {
            if (opts.peer_device_id >= count)
                throw std::invalid_argument("DFlash2Drafter: peer_device_id out of range");
            size_t free_b = 0, total_b = 0;
            int prev = -1;
            (void)cudaGetDevice(&prev);
            cudaSetDevice(opts.peer_device_id);
            cudaError_t qerr = cudaMemGetInfo(&free_b, &total_b);
            if (prev >= 0)
                (void)cudaSetDevice(prev);
            constexpr size_t kMinPeerLayerBytes = 1200ull << 20;
            if (qerr == cudaSuccess && free_b >= kMinPeerLayerBytes)
            {
                impl_->ensure_peer_infra(opts.peer_device_id);
                impl_->layer_peer = true;
            }
            else
            {
                (void)cudaGetLastError();
            }
        }

        const gguf::Index &idx = impl_->model_idx->gguf;
        auto load = [&](const std::string &name) { return impl_->load_tensor(idx, name); };
        auto load_split = [&](const std::string &name, int K, int N_total, DevTensor &lo,
                              DevTensor &hi)
        {
            if (!impl_->layer_peer)
            {
                lo = impl_->load_tensor(idx, name);
                return;
            }
            validate_qmat(*idx.tensor(name), K, N_total);
            const int n_lo = N_total / 2;
            const int n_hi = N_total - n_lo;
            lo = impl_->load_tensor_n_slice(idx, name, 0, n_lo, false);
            hi = impl_->load_tensor_n_slice(idx, name, n_lo, n_hi, true);
        };

        {
            const gguf::TensorInfo *t = idx.tensor("enc.output_norm.weight");
            validate_f32(*t, {static_cast<uint64_t>(impl_->hidden)});
            impl_->enc_output_norm = load("enc.output_norm.weight");
            validate_qmat(*idx.tensor("fc.weight"), impl_->enc_in, impl_->hidden);
            impl_->fc = load("fc.weight");
            validate_f32(*idx.tensor("output_norm.weight"), {static_cast<uint64_t>(impl_->hidden)});
            impl_->output_norm = load("output_norm.weight");
            validate_qmat(*idx.tensor("selector_hidden.weight"), impl_->hidden, impl_->rank);
            impl_->selector_hidden = load("selector_hidden.weight");
            validate_qmat(*idx.tensor("selector_predecessor.weight"), impl_->rank, cfg.vocab_size);
            impl_->selector_pred = load("selector_predecessor.weight");
            validate_qmat(*idx.tensor("selector_successor.weight"), impl_->rank, cfg.vocab_size);
            impl_->selector_succ = load("selector_successor.weight");
        }

        impl_->layers.resize(static_cast<size_t>(cfg.n_layers));
        for (int l = 0; l < cfg.n_layers; ++l)
        {
            const std::string p = "blk." + std::to_string(l) + ".";
            Impl::Layer &L = impl_->layers[static_cast<size_t>(l)];
            const uint64_t H = static_cast<uint64_t>(impl_->hidden);
            const uint64_t HD = static_cast<uint64_t>(impl_->hd);
            validate_f32(*idx.tensor(p + "attn_norm.weight"), {H});
            L.attn_norm = load(p + "attn_norm.weight");
            validate_f32(*idx.tensor(p + "attn_conv_base"), {H, 2, 2});
            L.attn_conv_base = load(p + "attn_conv_base");
            validate_qmat(*idx.tensor(p + "attn_conv_proj.weight"), impl_->hidden, impl_->projected);
            L.attn_conv_proj = load(p + "attn_conv_proj.weight");
            validate_qmat(*idx.tensor(p + "attn_q.weight"), impl_->hidden, impl_->q_dim);
            load_split(p + "attn_q.weight", impl_->hidden, impl_->q_dim, L.attn_q, L.attn_q_hi);
            validate_qmat(*idx.tensor(p + "attn_k.weight"), impl_->hidden, impl_->kv_dim);
            load_split(p + "attn_k.weight", impl_->hidden, impl_->kv_dim, L.attn_k, L.attn_k_hi);
            validate_qmat(*idx.tensor(p + "attn_v.weight"), impl_->hidden, impl_->kv_dim);
            load_split(p + "attn_v.weight", impl_->hidden, impl_->kv_dim, L.attn_v, L.attn_v_hi);
            validate_qmat(*idx.tensor(p + "attn_output.weight"), impl_->q_dim, impl_->hidden);
            L.attn_output = load(p + "attn_output.weight");
            validate_f32(*idx.tensor(p + "attn_q_norm.weight"), {HD});
            L.attn_q_norm = load(p + "attn_q_norm.weight");
            validate_f32(*idx.tensor(p + "attn_k_norm.weight"), {HD});
            L.attn_k_norm = load(p + "attn_k_norm.weight");
            validate_f32(*idx.tensor(p + "ffn_norm.weight"), {H});
            L.ffn_norm = load(p + "ffn_norm.weight");
            validate_f32(*idx.tensor(p + "ffn_conv_base"), {H, 2, 2});
            L.ffn_conv_base = load(p + "ffn_conv_base");
            validate_qmat(*idx.tensor(p + "ffn_conv_proj.weight"), impl_->hidden, impl_->projected);
            L.ffn_conv_proj = load(p + "ffn_conv_proj.weight");
            validate_qmat(*idx.tensor(p + "ffn_gate.weight"), impl_->hidden, impl_->ffn);
            load_split(p + "ffn_gate.weight", impl_->hidden, impl_->ffn, L.ffn_gate,
                       L.ffn_gate_hi);
            validate_qmat(*idx.tensor(p + "ffn_up.weight"), impl_->hidden, impl_->ffn);
            load_split(p + "ffn_up.weight", impl_->hidden, impl_->ffn, L.ffn_up, L.ffn_up_hi);
            validate_qmat(*idx.tensor(p + "ffn_down.weight"), impl_->ffn, impl_->hidden);
            load_split(p + "ffn_down.weight", impl_->ffn, impl_->hidden, L.ffn_down,
                       L.ffn_down_hi);
        }

        // Workspace allocations.
        const size_t rows = static_cast<size_t>(impl_->ws_rows);
        const size_t H = static_cast<size_t>(impl_->hidden);
        const size_t FF = static_cast<size_t>(impl_->ffn);
        const size_t Q = static_cast<size_t>(impl_->q_dim);
        const size_t KV = static_cast<size_t>(impl_->kv_dim);
        const size_t PR = static_cast<size_t>(impl_->projected);
        impl_->x = static_cast<float *>(impl_->alloc(rows * H * sizeof(float), "x"));
        impl_->x2 = static_cast<float *>(impl_->alloc(rows * H * sizeof(float), "x2"));
        impl_->xn = static_cast<float *>(impl_->alloc(rows * H * sizeof(float), "xn"));
        impl_->conv = static_cast<float *>(impl_->alloc(rows * H * sizeof(float), "conv"));
        impl_->dyn = static_cast<float *>(impl_->alloc(rows * PR * sizeof(float), "dyn"));
        impl_->q = static_cast<float *>(impl_->alloc(rows * Q * sizeof(float), "q"));
        impl_->k = static_cast<float *>(impl_->alloc(rows * KV * sizeof(float), "k"));
        impl_->v = static_cast<float *>(impl_->alloc(rows * KV * sizeof(float), "v"));
        impl_->q_norm = static_cast<float *>(impl_->alloc(rows * Q * sizeof(float), "q_norm"));
        impl_->k_norm = static_cast<float *>(impl_->alloc(rows * KV * sizeof(float), "k_norm"));
        impl_->attn_out = static_cast<float *>(impl_->alloc(rows * Q * sizeof(float), "attn_out"));
        impl_->proj_out = static_cast<float *>(impl_->alloc(rows * H * sizeof(float), "proj_out"));
        impl_->gate = static_cast<float *>(impl_->alloc(rows * FF * sizeof(float), "gate"));
        impl_->up = static_cast<float *>(impl_->alloc(rows * FF * sizeof(float), "up"));
        impl_->mlp = static_cast<float *>(impl_->alloc(rows * FF * sizeof(float), "mlp"));
        impl_->final_hidden =
            static_cast<float *>(impl_->alloc(rows * H * sizeof(float), "final_hidden"));

        const int max_k = std::max({impl_->enc_in, impl_->ffn, impl_->hidden, impl_->q_dim,
                                    impl_->kv_dim, impl_->projected});
        impl_->q8_bytes = rows * static_cast<size_t>((max_k / 32) * 36);
        impl_->q8 = static_cast<uint8_t *>(impl_->alloc(impl_->q8_bytes, "q8"));
        if (impl_->layer_peer)
        {
            impl_->peer_q8 = impl_->peer_alloc(impl_->q8_bytes, "peer_q8");
            const int max_local_n = std::max(
                {impl_->ffn / 2, impl_->hidden / 2, impl_->q_dim / 2, impl_->kv_dim / 2,
                 impl_->projected / 2});
            const size_t out_bytes = rows * static_cast<size_t>(max_local_n) * sizeof(float);
            for (int i = 0; i < 3; ++i)
            {
                impl_->peer_out[i] =
                    static_cast<float *>(impl_->peer_alloc(out_bytes, "peer_out"));
                impl_->local_out[i] =
                    static_cast<float *>(impl_->alloc(out_bytes, "local_out"));
            }
        }

        impl_->rope_inv = static_cast<double *>(
            impl_->alloc(static_cast<size_t>(impl_->hd / 2) * sizeof(double), "rope_inv"));
        std::vector<double> rope_host(static_cast<size_t>(impl_->hd / 2));
        for (int i = 0; i < impl_->hd / 2; ++i)
            rope_host[static_cast<size_t>(i)] =
                std::pow(static_cast<double>(cfg.rope_freq_base),
                         -2.0 * static_cast<double>(i) / static_cast<double>(impl_->hd));
        DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->rope_inv, rope_host.data(),
                                       rope_host.size() * sizeof(double), cudaMemcpyHostToDevice,
                                       impl_->stream),
                       "rope_inv upload", impl_->device_id);
        impl_->row_ids = static_cast<int32_t *>(
            impl_->alloc(rows * sizeof(int32_t), "row_ids"));

        const size_t ring_floats = static_cast<size_t>(cfg.n_layers) * impl_->kv_heads *
                                   impl_->ring_cap * impl_->hd;
        impl_->ring_k = static_cast<float *>(
            impl_->alloc(ring_floats * sizeof(float), "ring_k"));
        impl_->ring_v = static_cast<float *>(
            impl_->alloc(ring_floats * sizeof(float), "ring_v"));
        impl_->ring_tags = static_cast<int32_t *>(
            impl_->alloc(static_cast<size_t>(cfg.n_layers) * impl_->ring_cap * sizeof(int32_t),
                         "ring_tags"));

        impl_->logits = static_cast<float *>(impl_->alloc(
            static_cast<size_t>(impl_->n_draft_max) * cfg.vocab_size * sizeof(float), "logits"));
        impl_->top_tok = static_cast<int32_t *>(impl_->alloc(
            static_cast<size_t>(impl_->n_draft_max) * impl_->top_k * sizeof(int32_t), "top_tok"));
        impl_->top_val = static_cast<float *>(impl_->alloc(
            static_cast<size_t>(impl_->n_draft_max) * impl_->top_k * sizeof(float), "top_val"));
        impl_->selector_gate = static_cast<float *>(impl_->alloc(
            static_cast<size_t>(impl_->n_draft_max) * impl_->rank * sizeof(float), "selector_gate"));
        impl_->selector_scores = static_cast<float *>(impl_->alloc(
            static_cast<size_t>(impl_->n_draft_max) * impl_->top_k * impl_->top_k * sizeof(float),
            "selector_scores"));
        impl_->out_tok = static_cast<int32_t *>(
            impl_->alloc(static_cast<size_t>(impl_->n_draft_max) * sizeof(int32_t), "out_tok"));
        impl_->out_idx = static_cast<int32_t *>(
            impl_->alloc(static_cast<size_t>(impl_->n_draft_max) * sizeof(int32_t), "out_idx"));
        impl_->out_prob = static_cast<float *>(
            impl_->alloc(static_cast<size_t>(impl_->n_draft_max) * sizeof(float), "out_prob"));

        impl_->last_n_draft = 0;
        DF2_CUDA_CHECK(cudaMemsetAsync(impl_->ring_tags, 0xFF,
                                       static_cast<size_t>(cfg.n_layers) * impl_->ring_cap *
                                           sizeof(int32_t),
                                       impl_->stream),
                       "ring_tags init", impl_->device_id);
        DF2_CUDA_CHECK(cudaStreamSynchronize(impl_->stream), "load_draft_gguf sync",
                       impl_->device_id);
    }

    void DFlash2Drafter::load_target_gguf(const std::string &path)
    {
        if (impl_->device_id < 0)
            throw std::runtime_error("DFlash2Drafter: call load_draft_gguf() before "
                                     "load_target_gguf()");
        if (impl_->target_bound)
            throw std::runtime_error("DFlash2Drafter: target tables already bound");
        DeviceGuard guard(impl_->device_id);
        gguf::Index idx = gguf::load_gguf_index(path);
        const int V = impl_->cfg.vocab_size;
        const int H = impl_->cfg.n_embd;
        const gguf::TensorInfo *te = idx.tensor("token_embd.weight");
        const gguf::TensorInfo *ow = idx.tensor("output.weight");
        if (!te || !ow)
            throw std::runtime_error("target GGUF is missing token_embd.weight or output.weight");
        impl_->load_target_tensor(idx, "token_embd.weight",
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(V)},
                                  impl_->target_emb_tensor);
        impl_->load_target_tensor(idx, "output.weight",
                                  {static_cast<uint64_t>(H), static_cast<uint64_t>(V)},
                                  impl_->target_out_tensor);
        impl_->target_token_embd = impl_->target_emb_tensor.ptr;
        impl_->target_output = impl_->target_out_tensor.ptr;
        impl_->target_vocab = V;
        impl_->target_hidden = H;
        impl_->target_bound = true;
        impl_->target_owned = true;
        DF2_CUDA_CHECK(cudaStreamSynchronize(impl_->stream), "load_target_gguf sync",
                       impl_->device_id);
    }

    void DFlash2Drafter::bind_target_tables(const void *token_embd, int token_embd_device,
                                            const void *out0, int out0_device, int out0_n,
                                            int out0_offset, const void *out1, int out1_device,
                                            int out1_n, int out1_offset)
    {
        if (impl_->device_id < 0)
            throw std::runtime_error(
                "DFlash2Drafter: call load_draft_gguf() before bind_target_tables()");
        if (impl_->target_bound)
            throw std::runtime_error("DFlash2Drafter: target tables already bound");
        if (token_embd == nullptr || out0 == nullptr || out1 == nullptr)
            throw std::invalid_argument("bind_target_tables: null table pointer");
        const int V = impl_->cfg.vocab_size;
        const int H = impl_->cfg.n_embd;
        if (out0_n <= 0 || out1_n <= 0 || out0_offset < 0 || out1_offset < 0 ||
            out0_offset + out0_n > V || out1_offset + out1_n > V ||
            (out0_offset == out1_offset))
            throw std::invalid_argument("bind_target_tables: invalid output split");
        DeviceGuard guard(impl_->device_id);
        impl_->target_token_embd = token_embd;
        impl_->target_emb_device = token_embd_device;
        impl_->target_vocab = V;
        impl_->target_hidden = H;
        impl_->target_bound = true;
        impl_->target_owned = false;

        const bool local0 = (out0_device == impl_->device_id);
        const bool local1 = (out1_device == impl_->device_id);
        if (local0 == local1)
            throw std::invalid_argument(
                "bind_target_tables: expected exactly one output half on the drafter device");
        int peer_dev = -1;
        if (local0)
        {
            impl_->target_out_local = out0;
            impl_->local_out_n = out0_n;
            impl_->local_out_offset = out0_offset;
            impl_->target_out_peer = out1;
            impl_->peer_out_n = out1_n;
            impl_->peer_out_offset = out1_offset;
            peer_dev = out1_device;
        }
        else
        {
            impl_->target_out_local = out1;
            impl_->local_out_n = out1_n;
            impl_->local_out_offset = out1_offset;
            impl_->target_out_peer = out0;
            impl_->peer_out_n = out0_n;
            impl_->peer_out_offset = out0_offset;
            peer_dev = out0_device;
        }
        if (peer_dev == impl_->device_id)
            throw std::invalid_argument("bind_target_tables: peer must be a different device");
        impl_->ensure_peer_infra(peer_dev);

        const int max_rows = std::max(1, impl_->n_draft_max);
        const int top_k = impl_->top_k;
        const size_t top_bytes = static_cast<size_t>(max_rows) * static_cast<size_t>(top_k);
        if (impl_->peer_q8 == nullptr)
        {
            const size_t q8_bytes =
                static_cast<size_t>(max_rows) * static_cast<size_t>(H / 32) * 36u;
            impl_->peer_q8 = impl_->peer_alloc(q8_bytes, "peer_q8");
        }
        impl_->peer_logits = static_cast<float *>(impl_->peer_alloc(
            static_cast<size_t>(max_rows) * static_cast<size_t>(impl_->peer_out_n) *
                sizeof(float),
            "peer_logits"));
        impl_->peer_top_tok = static_cast<int32_t *>(
            impl_->peer_alloc(top_bytes * sizeof(int32_t), "peer_top_tok"));
        impl_->peer_top_val = static_cast<float *>(
            impl_->peer_alloc(top_bytes * sizeof(float), "peer_top_val"));
        impl_->local_top_tok = static_cast<int32_t *>(
            impl_->alloc(top_bytes * sizeof(int32_t), "local_top_tok"));
        impl_->local_top_val = static_cast<float *>(
            impl_->alloc(top_bytes * sizeof(float), "local_top_val"));
        (void)V;
    }



    void DFlash2Drafter::reset()
    {
        if (impl_->device_id < 0)
            return;
        DeviceGuard guard(impl_->device_id);
        const size_t bytes = static_cast<size_t>(impl_->cfg.n_layers) * impl_->ring_cap *
                             sizeof(int32_t);
        DF2_CUDA_CHECK(cudaMemsetAsync(impl_->ring_tags, 0xFF, bytes, impl_->stream), "reset tags",
                       impl_->device_id);
        DF2_CUDA_CHECK(cudaStreamSynchronize(impl_->stream), "reset sync", impl_->device_id);
    }

    void DFlash2Drafter::inject_context_device(const float *d_taps, int n_tokens, int64_t pos0,
                                               cudaStream_t external_stream)
    {
        if (impl_->device_id < 0)
            throw std::runtime_error("DFlash2Drafter: not loaded");
        if (!d_taps || n_tokens <= 0 || pos0 < 0)
            throw std::invalid_argument("DFlash2Drafter::inject_context_device: invalid args");
        DeviceGuard guard(impl_->device_id);
        cudaStream_t use_stream = external_stream ? external_stream : impl_->stream;
        // Sibling kernels and our kernels need stream consistency; replace internal stream use
        // in Impl methods by temporarily pointing impl_->stream at the active stream.
        const cudaStream_t saved_stream = impl_->stream;
        impl_->stream = use_stream;
        try
        {
            const int H = impl_->hidden;
            const int taps_width = impl_->enc_in;
            for (int off = 0; off < n_tokens; off += kContextChunk)
            {
                const int rows = std::min(kContextChunk, n_tokens - off);
                const float *taps = d_taps + static_cast<size_t>(off) * taps_width;
                impl_->quantize_rows(taps, rows, taps_width, impl_->q8);
                impl_->gemv(impl_->fc, impl_->q8, rows, impl_->x);
                impl_->rmsnorm(impl_->x, impl_->enc_output_norm, impl_->xn, rows, H);
                impl_->quantize_rows(impl_->xn, rows, H, impl_->q8);
                for (int l = 0; l < impl_->cfg.n_layers; ++l)
                {
                    const Impl::Layer &L = impl_->layers[static_cast<size_t>(l)];
                    if (impl_->layer_peer)
                    {
                        const DevTensor *lo[2] = {&L.attn_k, &L.attn_v};
                        const DevTensor *hi[2] = {&L.attn_k_hi, &L.attn_v_hi};
                        float *outs[2] = {impl_->k, impl_->v};
                        impl_->split_gemm_group(lo, hi, 2, impl_->q8, rows, outs);
                    }
                    else
                    {
                        impl_->gemv(L.attn_k, impl_->q8, rows, impl_->k);
                        impl_->gemv(L.attn_v, impl_->q8, rows, impl_->v);
                    }
                    draftkern::norm_rope(impl_->k, static_cast<const float *>(L.attn_k_norm.ptr),
                                         impl_->rope_inv, rows, impl_->kv_heads, impl_->hd,
                                         pos0 + off, impl_->cfg.rms_eps, impl_->k_norm,
                                         impl_->stream);
                    float *rk = impl_->ring_k +
                                static_cast<size_t>(l) * impl_->kv_heads * impl_->ring_cap *
                                    impl_->hd;
                    float *rv = impl_->ring_v +
                                static_cast<size_t>(l) * impl_->kv_heads * impl_->ring_cap *
                                    impl_->hd;
                    int32_t *rt = impl_->ring_tags +
                                  static_cast<size_t>(l) * impl_->ring_cap;
                    draftkern::ring_write_k(impl_->k_norm, rows, impl_->kv_heads, impl_->hd,
                                            impl_->ring_cap, pos0 + off, rk, rt, impl_->stream);
                    draftkern::ring_write_v(impl_->v, rows, impl_->kv_heads, impl_->hd,
                                            impl_->ring_cap, pos0 + off, rv, impl_->stream);
                }
            }
        }
        catch (...)
        {
            impl_->stream = saved_stream;
            throw;
        }
        impl_->stream = saved_stream;
    }

    DFlash2DraftResult DFlash2Drafter::draft_block(int64_t anchor_pos, int32_t anchor_token,
                                                   int n_draft_arg, cudaStream_t external_stream)
    {
        if (impl_->device_id < 0)
            throw std::runtime_error("DFlash2Drafter: not loaded");
        if (!impl_->target_bound)
            throw std::runtime_error("DFlash2Drafter: target token_embd/output not bound");
        if (anchor_pos < 0 || anchor_token < 0 || anchor_token >= impl_->cfg.vocab_size)
            throw std::invalid_argument("DFlash2Drafter::draft_block: invalid anchor pos/token");
        int rows_use = n_draft_arg > 0 ? n_draft_arg : impl_->n_draft_max;
        if (rows_use < 1 || rows_use > impl_->n_draft_max)
            throw std::invalid_argument("DFlash2Drafter::draft_block: invalid n_draft");

        DeviceGuard guard(impl_->device_id);
        const cudaStream_t saved_stream = impl_->stream;
        impl_->stream = external_stream ? external_stream : impl_->stream;
        try
        {
            const int T = rows_use + 1;
            const int H = impl_->hidden;
            const int FF = impl_->ffn;
            const int QD = impl_->q_dim;
            const int PR = impl_->projected;
            const float eps = impl_->cfg.rms_eps;
            const float kq_scale = 1.0f / std::sqrt(static_cast<float>(impl_->hd));

            // 1. Token embeddings for anchor (row 0) + masks (rows 1..T-1).
            std::vector<int32_t> row_host(static_cast<size_t>(T), impl_->mask_token);
            row_host[0] = anchor_token;
            DF2_CUDA_CHECK(cudaMemcpyAsync(impl_->row_ids, row_host.data(),
                                           row_host.size() * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, impl_->stream),
                           "row_ids upload", impl_->device_id);
            draftkern::dequant_q4k_rows(static_cast<const uint8_t *>(impl_->target_token_embd),
                                        impl_->row_ids, impl_->x, T, H, impl_->stream);

            for (int l = 0; l < impl_->cfg.n_layers; ++l)
            {
                const Impl::Layer &L = impl_->layers[static_cast<size_t>(l)];
                // Attention branch.
                impl_->rmsnorm(impl_->x, L.attn_norm, impl_->xn, T, H);
                impl_->quantize_rows(impl_->xn, T, H, impl_->q8);
                impl_->gemv(L.attn_conv_proj, impl_->q8, T, impl_->dyn);
                dflash2::cuda::dynamic_conv2(
                    impl_->xn, impl_->dyn, PR, static_cast<const float *>(L.attn_conv_base.ptr),
                    nullptr, impl_->conv, T, H, impl_->cfg.conv_group_size, T, 0,
                    impl_->stream);
                impl_->quantize_rows(impl_->conv, T, H, impl_->q8);
                if (impl_->layer_peer)
                {
                    const DevTensor *lo[3] = {&L.attn_q, &L.attn_k, &L.attn_v};
                    const DevTensor *hi[3] = {&L.attn_q_hi, &L.attn_k_hi, &L.attn_v_hi};
                    float *outs[3] = {impl_->q, impl_->k, impl_->v};
                    impl_->split_gemm_group(lo, hi, 3, impl_->q8, T, outs);
                }
                else if (T >= 5 && L.attn_v.type == 12)
                {
                    const DevTensor *ws[3] = {&L.attn_q, &L.attn_k, &L.attn_v};
                    float *ys[3] = {impl_->q, impl_->k, impl_->v};
                    impl_->gemv_q4k_multi(ws, ys, 3, impl_->q8, T);
                }
                else if (T >= 5)
                {
                    const DevTensor *ws[2] = {&L.attn_q, &L.attn_k};
                    float *ys[2] = {impl_->q, impl_->k};
                    impl_->gemv_q4k_multi(ws, ys, 2, impl_->q8, T);
                    impl_->gemv(L.attn_v, impl_->q8, T, impl_->v);
                }
                else
                {
                    impl_->gemv(L.attn_q, impl_->q8, T, impl_->q);
                    impl_->gemv(L.attn_k, impl_->q8, T, impl_->k);
                    impl_->gemv(L.attn_v, impl_->q8, T, impl_->v);
                }
                draftkern::norm_rope(impl_->q, static_cast<const float *>(L.attn_q_norm.ptr),
                                     impl_->rope_inv, T, impl_->q_heads, impl_->hd, anchor_pos, eps,
                                     impl_->q_norm, impl_->stream);
                draftkern::norm_rope(impl_->k, static_cast<const float *>(L.attn_k_norm.ptr),
                                     impl_->rope_inv, T, impl_->kv_heads, impl_->hd, anchor_pos, eps,
                                     impl_->k_norm, impl_->stream);
                const float *rk = impl_->ring_k +
                                  static_cast<size_t>(l) * impl_->kv_heads * impl_->ring_cap *
                                      impl_->hd;
                const float *rv = impl_->ring_v +
                                  static_cast<size_t>(l) * impl_->kv_heads * impl_->ring_cap *
                                      impl_->hd;
                const int32_t *rt = impl_->ring_tags +
                                    static_cast<size_t>(l) * impl_->ring_cap;
                draftkern::attention(impl_->q_norm, rk, rv, rt, impl_->k_norm, impl_->v,
                                     impl_->attn_out, T, impl_->q_heads, impl_->kv_heads,
                                     impl_->hd, anchor_pos, impl_->cfg.sliding_window,
                                     impl_->ring_cap, kq_scale, impl_->stream);
                impl_->quantize_rows(impl_->attn_out, T, QD, impl_->q8);
                impl_->gemv(L.attn_output, impl_->q8, T, impl_->proj_out);
                dflash2::cuda::dynamic_conv2(
                    impl_->proj_out, impl_->dyn, PR,
                    static_cast<const float *>(L.attn_conv_base.ptr), impl_->x, impl_->x2, T, H,
                    impl_->cfg.conv_group_size, T, 1, impl_->stream);
                std::swap(impl_->x, impl_->x2);

                // FFN branch.
                impl_->rmsnorm(impl_->x, L.ffn_norm, impl_->xn, T, H);
                impl_->quantize_rows(impl_->xn, T, H, impl_->q8);
                impl_->gemv(L.ffn_conv_proj, impl_->q8, T, impl_->dyn);
                dflash2::cuda::dynamic_conv2(
                    impl_->xn, impl_->dyn, PR,
                    static_cast<const float *>(L.ffn_conv_base.ptr), nullptr, impl_->conv, T, H,
                    impl_->cfg.conv_group_size, T, 0, impl_->stream);
                impl_->quantize_rows(impl_->conv, T, H, impl_->q8);
                if (impl_->layer_peer)
                {
                    const DevTensor *lo[2] = {&L.ffn_gate, &L.ffn_up};
                    const DevTensor *hi[2] = {&L.ffn_gate_hi, &L.ffn_up_hi};
                    float *outs[2] = {impl_->gate, impl_->up};
                    impl_->split_gemm_group(lo, hi, 2, impl_->q8, T, outs);
                }
                else if (T >= 5 && L.ffn_gate.type == 12 && L.ffn_up.type == 12)
                {
                    const DevTensor *ws[2] = {&L.ffn_gate, &L.ffn_up};
                    float *ys[2] = {impl_->gate, impl_->up};
                    impl_->gemv_q4k_multi(ws, ys, 2, impl_->q8, T);
                }
                else
                {
                    impl_->gemv(L.ffn_gate, impl_->q8, T, impl_->gate);
                    impl_->gemv(L.ffn_up, impl_->q8, T, impl_->up);
                }
                draftkern::swiglu_rows(impl_->gate, impl_->up, impl_->mlp,
                                       static_cast<int64_t>(T) * FF, impl_->stream);
                impl_->quantize_rows(impl_->mlp, T, FF, impl_->q8);
                if (impl_->layer_peer)
                {
                    const DevTensor *lo[1] = {&L.ffn_down};
                    const DevTensor *hi[1] = {&L.ffn_down_hi};
                    float *outs[1] = {impl_->proj_out};
                    impl_->split_gemm_group(lo, hi, 1, impl_->q8, T, outs);
                }
                else
                {
                    impl_->gemv(L.ffn_down, impl_->q8, T, impl_->proj_out);
                }
                dflash2::cuda::dynamic_conv2(
                    impl_->proj_out, impl_->dyn, PR,
                    static_cast<const float *>(L.ffn_conv_base.ptr), impl_->x, impl_->x2, T, H,
                    impl_->cfg.conv_group_size, T, 1, impl_->stream);
                std::swap(impl_->x, impl_->x2);
            }

            impl_->rmsnorm(impl_->x, impl_->output_norm, impl_->final_hidden, T, H);

            // Head + selector for rows 1..rows_use.
            const float *draft_rows = impl_->final_hidden + static_cast<size_t>(H);
            impl_->quantize_rows(draft_rows, rows_use, H, impl_->q8);
            const float eff_scale = impl_->logit_scale != 0.0f ? impl_->logit_scale : 1.0f;
            const float head_softcap = impl_->softcap_after ? 0.0f : impl_->logit_softcap;
            if (impl_->target_out_peer != nullptr)
            {
                const size_t q8_bytes = static_cast<size_t>(rows_use) *
                                        static_cast<size_t>(H / 32) * 36u;
                {
                    DevTensor out_local;
                    out_local.ptr = impl_->target_out_local;
                    out_local.type = 12;
                    out_local.K = H;
                    out_local.N = impl_->local_out_n;
                    if (rows_use >= 5 && impl_->selector_hidden.type == 12)
                    {
                        const DevTensor *ws[2] = {&impl_->selector_hidden, &out_local};
                        float *ys[2] = {impl_->selector_gate, impl_->logits};
                        impl_->gemv_q4k_multi(ws, ys, 2, impl_->q8, rows_use);
                    }
                    else
                    {
                        impl_->gemv(impl_->selector_hidden, impl_->q8, rows_use,
                                    impl_->selector_gate);
                        impl_->gemv(out_local, impl_->q8, rows_use, impl_->logits);
                    }
                }
                const int ev = impl_->peer_ev_counter++ & (Impl::kPeerEventRing - 1);
                DF2_CUDA_CHECK(cudaEventRecord(impl_->peer_in_ev[ev], impl_->stream),
                               "head peer in event", impl_->device_id);
                DF2_CUDA_CHECK(cudaStreamWaitEvent(impl_->peer_stream, impl_->peer_in_ev[ev], 0),
                               "head peer wait in", impl_->peer_device_id);
                DF2_CUDA_CHECK(cudaMemcpyPeerAsync(
                                   impl_->peer_q8, impl_->peer_device_id, impl_->q8,
                                   impl_->device_id, q8_bytes, impl_->peer_stream),
                               "head q8 peer copy", impl_->peer_device_id);
                tc_gemm::gemm_q4k_q8_1(impl_->target_out_peer, impl_->peer_q8,
                                       impl_->peer_logits, H, impl_->peer_out_n, rows_use,
                                       impl_->peer_device_id, impl_->peer_stream);
                if (eff_scale != 1.0f || head_softcap > 0.0f)
                {
                    draftkern::logit_transform(
                        impl_->logits,
                        static_cast<int64_t>(rows_use) * impl_->local_out_n, eff_scale,
                        head_softcap, impl_->stream);
                    draftkern::logit_transform(
                        impl_->peer_logits,
                        static_cast<int64_t>(rows_use) * impl_->peer_out_n, eff_scale,
                        head_softcap, impl_->peer_stream);
                }
                dflash2::cuda::topk(impl_->logits, impl_->local_out_n, impl_->top_k, nullptr,
                                    rows_use, impl_->local_top_tok, impl_->local_top_val,
                                    impl_->stream);
                dflash2::cuda::topk(impl_->peer_logits, impl_->peer_out_n, impl_->top_k, nullptr,
                                    rows_use, impl_->peer_top_tok, impl_->peer_top_val,
                                    impl_->peer_stream);
                DF2_CUDA_CHECK(cudaEventRecord(impl_->peer_out_ev[ev], impl_->peer_stream),
                               "head peer out event", impl_->peer_device_id);
                DF2_CUDA_CHECK(cudaStreamWaitEvent(impl_->stream, impl_->peer_out_ev[ev], 0),
                               "head local wait out", impl_->device_id);
                dflash2::cuda::merge_two_topk(
                    impl_->local_top_tok, impl_->local_top_val, impl_->local_out_offset,
                    impl_->peer_top_tok, impl_->peer_top_val, impl_->peer_out_offset, rows_use,
                    impl_->top_k, impl_->top_tok, impl_->top_val, impl_->stream);
            }
            else
            {
                DevTensor out_w;
                out_w.ptr = impl_->target_output;
                out_w.type = 12;
                out_w.K = H;
                out_w.N = impl_->cfg.vocab_size;
                if (rows_use >= 5 && impl_->selector_hidden.type == 12)
                {
                    const DevTensor *ws[2] = {&impl_->selector_hidden, &out_w};
                    float *ys[2] = {impl_->selector_gate, impl_->logits};
                    impl_->gemv_q4k_multi(ws, ys, 2, impl_->q8, rows_use);
                }
                else
                {
                    impl_->gemv(impl_->selector_hidden, impl_->q8, rows_use,
                                impl_->selector_gate);
                    impl_->gemv(out_w, impl_->q8, rows_use, impl_->logits);
                }
                if (eff_scale != 1.0f || head_softcap > 0.0f)
                    draftkern::logit_transform(
                        impl_->logits,
                        static_cast<int64_t>(rows_use) * impl_->cfg.vocab_size, eff_scale,
                        head_softcap, impl_->stream);
                dflash2::cuda::topk(impl_->logits, impl_->cfg.vocab_size, impl_->top_k, nullptr,
                                    rows_use, impl_->top_tok, impl_->top_val, impl_->stream);
            }
            draftkern::selector_scores_q4k(
                impl_->selector_gate, impl_->top_tok, impl_->top_val, anchor_token, rows_use,
                impl_->top_k, impl_->rank,
                static_cast<const uint8_t *>(impl_->selector_pred.ptr),
                static_cast<const uint8_t *>(impl_->selector_succ.ptr),
                impl_->softcap_after ? impl_->logit_softcap : 0.0f, impl_->selector_scores,
                impl_->stream);
            dflash2::cuda::walk_selector_lattice(impl_->top_tok, impl_->selector_scores, rows_use,
                                                 impl_->top_k, impl_->out_tok, impl_->out_idx,
                                                 impl_->out_prob, impl_->stream);
            DF2_CUDA_CHECK(cudaStreamSynchronize(impl_->stream), "draft_block sync",
                           impl_->device_id);

            DFlash2DraftResult result;
            result.tokens.resize(static_cast<size_t>(rows_use));
            result.candidate_indices.resize(static_cast<size_t>(rows_use));
            result.probs.resize(static_cast<size_t>(rows_use));
            DF2_CUDA_CHECK(cudaMemcpy(result.tokens.data(), impl_->out_tok,
                                      result.tokens.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost),
                           "draft tokens copy", impl_->device_id);
            DF2_CUDA_CHECK(cudaMemcpy(result.candidate_indices.data(), impl_->out_idx,
                                      result.candidate_indices.size() * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost),
                           "draft idx copy", impl_->device_id);
            DF2_CUDA_CHECK(cudaMemcpy(result.probs.data(), impl_->out_prob,
                                      result.probs.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost),
                           "draft probs copy", impl_->device_id);
            impl_->last_n_draft = rows_use;
            impl_->stream = saved_stream;
            return result;
        }
        catch (...)
        {
            impl_->stream = saved_stream;
            throw;
        }
    }


} // namespace dflash2